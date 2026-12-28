"""Run one DeepSeek-V4.1-Flash MoE layer, MoE TP4, with the static-schedule compiler.

The layer is the MoE of a decode step (inference/model.py MoE.forward): x [8, 5120] bf16 (the ffn_norm output) -> y [8, 5120]
bf16. Every V4.1 layer has the same MoE: 384 routed experts (MXFP4: e2m1 values, an e8m0 scale per 32), top 6 by sqrt(softplus)
scores, 1 shared expert (e4m3, 32 x 32 block scales), intermediate 2304, SwiGLU clamped at 10. MoE TP divides every expert's
intermediate across the GPUs: with --tp 4 each GPU holds 576 columns. This process controls all GPUs. With --gpus 1 one GPU
computes one rank's part (--rank), not the full layer.

  0. download_layer  --checkpoint: a local snapshot, or deepseek-ai/DeepSeek-V4.1-Flash (then only the shards of --layer)
  1. load_weights    GPU g's tensors: rank g's columns (weights.py: the routed experts packed in swiglu_moe_experts' pieces, the
                     shared expert sliced and padded). x: --x (bf16 [8, 5120] raw file) or random (seed 1), the same on every GPU
  2. build_graph     8 nodes:
                       router              gemm_tile: logits = x . gate.weight^T, fp32 K parts
                       topk_route          the sqrtsoftplus gate: the top 6 of scores + bias, weights = scores / (sum + 1e-20)
                                           x 1.5, a token's pairs sorted by expert id
                       act_quant           x -> x_q: e4m3, a power-of-2 scale per 32 columns
                       gemm_fp8_tile       the shared expert's gate | up, fp32 K parts
                       act_quant           SwiGLU: gate and up rounded to bf16, clamped, h = bf16(silu(gate) up) -> hs_q,
                                           zero-padded to shared down's K (TP4: 576 -> 768)
                       gemm_fp8_tile       shared down, fp32 K parts
                       swiglu_moe_experts  the routed experts, one task per SM: h_q = act_quant(bf16(silu(gate) up)), then
                                           R = weight x (h_q . w2), rows (t, k) [48, 5120] fp32 (the weight multiplies W2's
                                           result, as SGLang's and vLLM's trtllm-gen MoE do)
                       sum_store           y = bf16(the token's 6 R rows, then shared down's parts); with --gpus 4 each GPU
                                           sends that bf16 partial to every GPU and adds the 4 in fp32 in rank order (as
                                           SGLang's all-reduce): y on every GPU
  3. compile_plan    --plan: hand (hand_plan below) or a plan file. The plan files are for one GPU of TP4 on a 148-SM B200 (with
                     --gpus 4 every GPU gets the same lists):
                       hand_plan.json    the hand plan
                       solver_plan.json  search.search_plan on cost records of the hand plan, started from it
                     kernels/<plan>_layer.cu is the layer each one gives (a serving build).
                     --search COSTS: the solver's plan instead, from --plan (search.search_plan with the cost record files
                     COSTS; needs OR-Tools; one GPU) -> <out>/plan.json; --save-plan FILE writes the plan the layer was built with
  4. compile_static  <out>/build/layer.cu, built and loaded (--nvcc-flag=-DSTATIC_RESET_IN_KERNEL: the serving build, whose
                     kernel resets its own buffers)
  5. check_launch    one launch: y the same on all GPUs; --compare-y: y vs a reference y file (bf16 [8, 5120], e.g. SGLang's),
                     relRMS and max |d|. Not in a serving build (its readers re-arm the buffers they read): each GPU's fp32
                     partial (the R rows and shared down's parts as sum_store adds them) vs fp64 from its own h_q and hs_q
                     (relRMS < 1e-3), and y vs the partials as sum_store adds them (one GPU: bf16 of its partial; --gpus 4: the
                     GPUs' bf16 partials added in fp32 in rank order), bit for bit
  6. timed launches  --reps launches, 512 MB read on every GPU before each (empties L2); the span of each (and the CUDA events
                     around the kernel in a serving build). --record FILE: the timing build; a per-node table, and the per-task
                     times appended to FILE as cost records (cost_records.py)
Steps 5-6 run the layer through the test harness (python/mirage/mpk/static_harness.py).

python demo.py --layer 3 --gpus 4 [--checkpoint DIR|REPO] [--plan hand|FILE] [--x x.bin] [--compare-y y.bin]   (TP4 on 4 GPUs)
python demo.py --layer 3 [--rank 0] [--x x.bin] [--compare-y y.bin]   (one GPU: rank 0's part; compare with that rank's part)
python demo.py --layer 3 --plan solver_plan.json --nvcc-flag=-DSTATIC_RESET_IN_KERNEL --reps 50   (serving build)
python demo.py --layer 3 --record costs.json              (cost records of this GPU)
python demo.py --layer 3 --search costs.json              (the solver's plan from these records)
"""
import argparse
import os
import copy
import json
import os
import os
import statistics

import numpy as np
import torch
from mirage.core import bfloat16, float32, int64, uint8
from mirage.mpk import compiler
from mirage.mpk.static_harness import Harness
from mirage.mpk.static_megakernel import StaticMegakernel, _flag_int, _w2_pair_box2_enabled, _w13_mt4_tma1_enabled, _w2_tail_tma1_enabled

try:
    from .weights import (checkpoint_reader, download_layer, layer_tensors, model_config, routed_tensors, unpack_pieces,
                          w2_tail_tma, mega_w13_pack_enabled, mega_w2_pack_enabled, mega_w2_logical_rows,
                          mega_finalize_enabled)
except ImportError:   # as a script
    from weights import (checkpoint_reader, download_layer, layer_tensors, model_config, routed_tensors, unpack_pieces,
                         w2_tail_tma, mega_w13_pack_enabled, mega_w2_pack_enabled, mega_w2_logical_rows,
                         mega_finalize_enabled)

T = int(os.environ.get("STATIC_TOKENS", "8"))   # tokens (rows) per step: the kernel's T (8, 16, 32 or 64)
HID, E, K, INTER = 5120, 384, 6, 2304   # dim, routed experts, experts per token, expert intermediate
ROUTE_SCALE, SWIGLU_LIMIT = 1.5, 10.0          # model.py Gate.forward's route_scale; Expert's clamp
ROUTER_PARTS = 8   # the router's K parts: 5 K tiles of 128 each, a task's K fits the ring's 5 stages
HQ, HQ_SF = "swiglu_moe_experts.h_q", "swiglu_moe_experts.h_q_scales"   # the expert node's scratch (given: the check reads h_q)
# (K3MOE, DSV41_MOE_XQ_PREWAIT_WARM=1; default off) extend K3's x_q prewait warm stand-in pass to the MoE x_q
# act_quant node (graph input [T, 5120], 6 tasks): dry=True makes static_schedule.xq_prewait_dry true, so the node is
# PDL prewait-safe and its generated case calls run_act_quant_prewait (tasks/act_quant.cuh ACT_XQ_PREWAIT): the first
# task per SM runs a no-load stand-in pass before the deferred griddepcontrol.wait, then the real pass. Same bytes,
# stores and arithmetic; read at graph build so the schedule carries the node's dry flag.
XQ_PREWAIT_WARM_MOE = os.environ.get("DSV41_MOE_XQ_PREWAIT_WARM", "0") not in ("", "0")
# (ar726 DRAFT_MOE_XQ_PREWAIT_T5, DSV41_DRAFT_MOE_XQ_PREWAIT_T5=1, default OFF) enable the same
# graph-input x_q prewait warm stand-in pass on the draft T=5/E=128/TP8 MoE stages' act_quant
# node (5 tasks, K=5120): dry=True -> xq_prewait_dry -> run_act_quant_prewait; identical
# bytes/stores, only the instruction-cache warm-up before the deferred PDL wait changes.
XQ_PREWAIT_WARM_MOE_T5 = os.environ.get("DSV41_DRAFT_MOE_XQ_PREWAIT_T5", "1") == "1"


def build_graph(mpk: StaticMegakernel, w: dict, valid_rows: int = None, bind=None, mhc: bool = True,
                *, mega_w2_pack: bool = False, runtime_rows: bool = False) -> None:
    """Declare the layer calls on the tensors of w (load_weights and the inputs). valid_rows < T (11-21): a decode build of
    that many live rows (the others idle: not routed, their pairs row 0's experts at weight 0).

    bind, mhc (fusing an attention and this MoE into one kernel, FINDINGS 12.49): bind(k, w[k]) -> a DTensor (the tensor is
    a graph tensor, e.g. this layer's x produced by that attention's post; None falls back to attach_input), and mhc=False
    leaves the residual's post to the caller (the fused graph has one mHC post per layer, not one per sublayer)."""
    if _w2_pair_box2_enabled() or _w13_mt4_tma1_enabled() or _w2_tail_tma1_enabled():
        # (SWIGLU_W2_PAIR_BOX2, default ON since ar.717 combo; explicit -D...=0 or
        # DSV41_SWIGLU_W2_PAIR_BOX2=0 disables) the two extra W2 tile-pair maps (node map slots 15, 16) push
        # moe39's graph from 31 to 33 map slots, past config.cuh's default 32; the optional w13mt4 map
        # (SWIGLU_W13_MT4_TMA1) adds one more and the two w2tail maps (SWIGLU_W2_TAIL_TMA1) two more.
        mpk.max_maps = max(getattr(mpk, "max_maps", 32), 36)
    t = {}
    def a(k):   # one tensor per name: writers and readers
        if k in t:
            return t[k]
        g = bind(k, w[k]) if bind is not None else None
        t[k] = g if g is not None else mpk.attach_input(torch_tensor=w[k], name=k)
        return t[k]
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    I, KO = w["sgu_weight"].shape[0] // 2, w["sd_weight"].shape[1]
    # (13.ar.293) the routed-expert count from the gate's shape: the DSpark draft stages have 128, the main layers 384
    E_ = int(w["gate_weight"].shape[0])
    # (tpshard-next10) MoE hc_mix TP8 shard (same proven protocol as the attention hc_mix shard): grid y (32 K
    # parts) split over the GPUs (4 tasks/rank); each task multicasts its [T][N] fp32 tile into hc_mix_x and
    # hc_coef gathers all 32 parts into the local hc_mix buffer before its unchanged math. Target main MoE
    # (T=6, E=384) only; draft/hop shapes keep the baseline.
    _shard_moe = (os.environ.get("DSV41_TP_SHARD_MOE", "1") not in ("", "0") and mpk.num_gpus > 1
                  and T == 6 and E_ == 384 and "streams" in w and "h_comb" not in w)
    # (13.ar.333) the activated-expert count is per build too: the DSpark draft's dspark_num_experts_per_tok = 3.
    # pop: the weight dict becomes the kernel's tensor table (compile_static walks its values as tensors).
    K_ = int(w.pop("topk", K))
    logit_part, pairs = nt((T, E_), float32, "logit_part"), nt((T, K_), int64, "pairs")
    mpk.gemm_tile_layer(input=a("x"), weight=a("gate_weight"), output=logit_part)                    # logits, fp32 K parts
    rows = valid_rows if valid_rows is not None and valid_rows < T else None
    if runtime_rows:   # (DSV41_ADAPT_RUNTIME_ROWS) live rows from the device scalar w["valid_rows"] (RT_ROWS/COPY0)
        mpk.topk_route_layer(input=logit_part, bias=a("gate_bias"), output=pairs, routed_scaling_factor=ROUTE_SCALE,
                             score_func="sqrtsoftplus", runtime_rows=True, rows=a("valid_rows"))   # top 6, sorted by id
    else:
        mpk.topk_route_layer(input=logit_part, bias=a("gate_bias"), output=pairs, routed_scaling_factor=ROUTE_SCALE,
                             score_func="sqrtsoftplus", valid_rows=rows, idle_row0=rows is not None)   # top 6, sorted by id
    x_q = nt((T, HID), uint8, "x_q")
    _xq_ghost = bool(w.pop("xq_ghost", False))
    # (K3MOE, DSV41_MOE_XQ_PREWAIT_WARM, default off) prewait_warm only on the standalone main-shape MoE's graph-input
    # x_q (not a ghost, not a fused bound x, T6/E384): the attention-layer K3 path's pre-PDL stand-in pass, applied
    # to MoE node 8's 6 tasks (act_quant_layer asserts prewait_warm needs the graph-input act_quant).
    # (ar726 DRAFT_MOE_XQ_PREWAIT_T5) the draft T5/E128/TP8 stages get the same prewait when enabled.
    mpk.act_quant_layer(input=a("x"), output=x_q, ghost=_xq_ghost,   # x -> e4m3, per 32 (popped: w becomes the kernel's tensors; xq_ghost: the kernel before's post wrote it)
                        prewait_warm=(not _xq_ghost and bind is None
                                      and ((XQ_PREWAIT_WARM_MOE and T == 6 and E_ == 384)
                                           or (XQ_PREWAIT_WARM_MOE_T5 and T == 5 and E_ == 128
                                               and mpk.num_gpus == 8))))
    sgu_part = nt((T, 2 * I), float32, "sgu_part")
    mpk.gemm_fp8_tile_layer(input=x_q, weight=a("sgu_weight"), weight_scales=a("sgu_scales"), output=sgu_part)
    shared_fold = os.environ.get("DSV41_MOE_MEGA_SHARED_FOLD", "0") == "1"
    if shared_fold:
        if (T, mpk.num_gpus) != (1, 8) or (I, KO) not in ((320, 512), (576, 768)) or not mega_w2_pack:
            raise ValueError("Mega shared fold requires B=1, eight GPUs, TP8 or TP4 shared weights, and packed W2")
        # The down CTA reduces gate/up and writes its MXFP8 operand into its ring.
        hs = sgu_part
    else:
        hs = nt((T, KO), uint8, "hs_q")
        mpk.act_quant_layer(input=sgu_part, output=hs, swiglu_limit=SWIGLU_LIMIT)
    sd_part = nt((T, HID), float32, "sd_part")
    mpk.gemm_fp8_tile_layer(input=hs, weight=a("sd_weight"), weight_scales=a("sd_scales"), output=sd_part,
                           swiglu_limit=SWIGLU_LIMIT if shared_fold else None,
                           weight_valid_k=384 if w["sd_weight"].shape[1] == 512 else None)
    routed = nt((T * K_, HID), float32, "routed_rows")
    # (E4, default off) TP8's true intermediate I = 288 is padded to IP = 320 for the
    # 64-row W13 items; pass the 32 zero-pad features so the flagged kernel can skip
    # their epilogue warps and write the same zero h_q bytes + zero-safe scales.
    _pad_features = 0
    if ((_flag_int("SWIGLU_W13_PAD_SKIP", 1)
         or _flag_int("SWIGLU_W13_PAD_SKIP", 1, env="DSV41_MOE_STATIC_FLAGS"))
            and T == 6 and E_ == 384 and mpk.num_gpus == 8 and not mega_w2_pack):
        _I_real = INTER // mpk.num_gpus
        _IP = -(-_I_real // 64) * 64
        if int(w["w13"].shape[1]) // 2 == _IP and _IP - _I_real == 32:
            _pad_features = _IP - _I_real
    # (SWIGLU_W2_TAIL_TMA1, default OFF) derived UINT8 W2 residual tensor: built
    # once per weights dict (w["w2_tail"]), standard TP8 pad shape only; passed
    # as the optional w2_tail graph input so the builder adds its two maps.
    _w2_tail_dt = None
    if _w2_tail_tma1_enabled() and _pad_features == 32 and not mega_w2_pack:
        _IP = int(w["w13"].shape[1]) // 2
        _L = int(w["w2"].shape[1])
        _IRP = -(-_IP // 128) * 128
        _KT2 = _IRP // 128
        if _IP == 320 and _KT2 == 3 and _IP - _pad_features - (_KT2 - 1) * 128 == 32:
            if "w2_tail" not in w:
                w["w2_tail"] = w2_tail_tma(w["w2"])
            _w2_tail_dt = a("w2_tail")
    mpk.swiglu_moe_experts_layer(x_q=x_q, pairs=pairs, w13=a("w13"), w13_scales=a("w13_scales"), w2=a("w2"),
                                 w2_scales=a("w2_scales"), output=routed, swiglu_limit=SWIGLU_LIMIT,
                                 mega_w2_pack=mega_w2_pack, pad_features=_pad_features, w2_tail=_w2_tail_dt)
    if mhc and "streams" in w and "h_comb" not in w:     # the sublayer's end in the kernel: the sums land in mHC's post (StaticMegakernel.dsv41_mhc_nodes)
        # (FINDINGS 12.59.2) the head layer too: with NO_MOE_POST its post is the HOP's and its head_nodes move to a
        # standalone StaticHead kernel after the hop (the guard kept head_w on the static post and, with it, the barrier).
        # (FINDINGS 12.59.3) the Engram hosts too: with NO_MOE_POST their post is the HOP's; the gate leaves this
        # kernel (the next Engram layer's attention runs it on the hop's streams/x) and only the kv stays here.
        if os.environ.get("DSV41_NO_MOE_POST", "0") == "0":
            fp32_mailbox = os.environ.get("DSV41_MOE_FP32_MAILBOX", "0") == "1"
            # (DSV41_MOE_FOLD_SEND_HCP, default on) fold the MoE sum_store send half into hc_post_combine: the
            # shared-down and routed-row reads, the ordered fp32 add, bf16 pack and the 16-B multicast into the same
            # mailbox slot become the first phase of each hc_post_combine task (tasks/hc_post_combine.cuh), and the
            # separate sum_store node is not added. Only the standalone T6 TP8 H5120 HC4 main-shape MoE build (not a
            # draft/different shape, no fused bind, no hop, no fp32/Lamport mailbox, no rows-poll/ready-send/MoE-slot);
            # every other build keeps the existing sum_store node unchanged.
            # (L39FOLD / H-1, audit ar713 03 sec.3/5.3; DSV41_L39_FOLD_SKIP default ON, 0 disables) skip the fold on the
            # head layer (L39, "head_w" in w) only: restore the pre-F1 40-task sum_store node (SMs 0-39) and the
            # unfolded hc_post_combine (SMs 40-63), so L39's last head_part tiles (x=124-126) no longer queue behind
            # the folded hc_post on SMs 40-42. The other 39 layers keep F1. Same mailbox bytes, fp32 sum order, bf16
            # pack and post arithmetic (the pre-F1 paths, bit-identical to ar706).
            l39_fold_skip = os.environ.get("DSV41_L39_FOLD_SKIP", "1") not in ("", "0") and "head_w" in w
            fold_send = (os.environ.get("DSV41_MOE_FOLD_SEND_HCP", "1") == "1" and bind is None
                         and T == 6 and mpk.num_gpus == 8 and E_ == 384 and K_ == 6
                         and "streams" in w and "h_comb" not in w
                         and not l39_fold_skip
                         and not fp32_mailbox
                         and os.environ.get("DSV41_MOE_LAMPORT", "0") != "1"
                         and not getattr(mpk, "moe_rows_poll", False)
                         and not getattr(mpk, "moe_ready_send", False)
                         and not getattr(mpk, "moe_stage_slot", False)
                         and os.environ.get("DSV41_X_FLAG", "0") in ("", "0"))
            sent = nt((mpk.num_gpus * T, HID), float32 if fp32_mailbox else bfloat16, "y_sent")
            if fold_send:
                mpk.dsv41_mhc_nodes(a, w, sent, shard_mix=_shard_moe,
                                    fold_part=sd_part, fold_routed=routed, fold_rk=K_)
            else:
                mpk.sum_store_layer(input=sd_part, routed=routed, output=None, sent=sent)
                mpk.dsv41_mhc_nodes(a, w, sent, shard_mix=_shard_moe)
        else:
            # DSV41_E2E_HOP: the MoE post runs outside the kernel (AllReduceMHC): a fixed local partial +
            # hc_coef; the Engram hosts (eg_wkv/eg_kv) keep the static post, which also writes streams_eg.
            partial_dt = nt((T, HID), bfloat16, "partial")
            w["partial"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=w["x"].device)
            mpk.sum_store_layer(input=sd_part, routed=routed, output=None, partial=partial_dt)
            mb = getattr(mpk, "max_bufs", 24)
            mpk.max_bufs = 64
            mix = mpk.new_tensor(dims=(T, 128), dtype=float32, name="hc_mix")
            mpk.gemm_tile_layer(input=a("streams"), weight=a("hc_fn_w"), output=mix)
            coef = mpk.new_tensor(dims=(T, 32), dtype=float32, name="hc_coef")
            mpk.hc_coef_layer(mix=mix, residual=a("streams"), hc_small=a("hc_small"), h_pre=a("h_pre"), output=coef)
            mpk.max_bufs = max(mb, len(mpk._bufs))
    elif mpk.num_gpus > 1:   # y = the GPUs' parts added (each sum_store task sends its bf16 sums to every GPU, then adds them)
        sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")
        mpk.sum_store_layer(input=sd_part, routed=routed, output=a("y"), sent=sent)                 # y on every GPU
    else:
        mpk.sum_store_layer(input=sd_part, routed=routed, output=a("y"))                            # y = routed + shared
    # (mhc=False, the fused layer of 12.49) the caller's mHC post reads this y and the sent partials: it is a sum_store
    # node itself, which is what hc_post_combine_layer requires of its `sent`
    if not mhc:
        return sent
    if "h_comb" in w:      # only mHC's coefficients beside the sublayer (the framework runs the all-reduce and the post)
        mpk.dsv41_mhc_stats_nodes(a, w)
    if "eg_wkv" in w or "eg_kv" in w:   # (11-20) the next layer's Engram on this post's streams (engram_nodes)
        # 12.59.3: with NO_MOE_POST only the kv is built here; the gate moves to the next Engram layer's attention
        engram_nodes(mpk, a, w, gate=os.environ.get("DSV41_NO_MOE_POST", "0") == "0")
    if "head_w" in w and os.environ.get("DSV41_NO_MOE_POST", "0") == "0":   # (12.59.2: else StaticHead after the hop)
        mb = mpk.max_bufs
        mpk.max_bufs = 64
        head_nodes(mpk, a, w, "x_out")
        mpk.max_bufs = max(mb, len(mpk._bufs))


EG_KP = int(os.environ.get("DSV41_EG_KP", 3))       # the wkv GEMM's K parts (6144 = 24 pieces of 256)
EG_SEND = int(os.environ.get("DSV41_EG_SEND", 25))  # the gathering sends' tasks


HEAD_KP = int(os.environ.get("DSV41_HEAD_KP", 1))        # (head_nodes) the GEMM's K parts (5120 = 40 pieces of 128)
HEAD_SEND = int(os.environ.get("DSV41_HEAD_SEND", 148))  # the sends' tasks
HEAD_GQ = int(os.environ.get("DSV41_HEAD_GQ", 20))       # the gather's tasks a token
# (I3 1b, default off) DSV41_HEAD_EPI_EXCH=1: the head_part GEMM epilogue writes the bf16 rows directly into the head_sent
# exchange buffer ([GPUS][T][Vp], the node buffer) and the allreduce_send node is not built; gather_f32 reads that buffer
# unchanged. Needs the bf16 head, HEAD_KP = 1. Bit-identical logits/ids: same fp32 tile values, one pack_bf16x8 rounding,
# same exchange layout and re-arm.
HEAD_EPI_EXCH = os.environ.get("DSV41_HEAD_EPI_EXCH", "1") != "0"


def head_nodes(mpk: StaticMegakernel, a, w: dict, x: str = "x") -> None:
    """(11-20) DeepSeek-V4.1's LM head (deepseek_v4_1_sglang/head_demo.py): a(x) [T, 5120] bf16 (the final norm of the streams'
    collapse) -> gemm_tile x . head_w^T (this GPU's vocab rows, padded to whole 128-row blocks; fp32 K parts in slots) ->
    allreduce_send (each GPU's row, bf16) -> gather_f32 -> a("logits") [T, vocab] fp32 on every GPU (with head_ids in w, also
    each token's greedy next token: a("head_ids") [T] int32, as torch.argmax of its logits)."""
    from mirage.core import bfloat16 as bf16, float32 as f32, uint8 as u8
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    Vp = w["head_w"].shape[0]
    if x == "x_out":   # the post writes x through a buffer slot: the GEMM waits for the post (its output streams_out)
        compiler.PRODUCER_ALIAS[a("x_out").guid] = a("streams_out").guid
    if HEAD_EPI_EXCH:
        if "head_w_q" in w:
            raise ValueError("DSV41_HEAD_EPI_EXCH: the bf16 head GEMM (DSV41_HEAD_FP8=0), not the fp8 tile")
        if HEAD_KP != 1:
            raise ValueError(f"DSV41_HEAD_EPI_EXCH: one K part (DSV41_HEAD_KP=1), not {HEAD_KP}")
        part = nt((T, Vp), bf16, "head_part")
        mpk.gemm_tile_layer(input=a(x), weight=a("head_w"), output=part, exchange_bf16=True)
        mpk.gather_f32_layer(input=part, output=a("logits"), parts=HEAD_GQ,
                             ids=a("head_ids") if "head_ids" in w else None)
        return
    part = nt((T, Vp), f32, "head_part")
    if "head_w_q" in w:   # (12.62.109) the shard at 8 bits + its scale chunks: half the bytes, one act_quant ahead
        hx = nt((T, HID), u8, "hx_q")
        mpk.act_quant_layer(input=a(x), output=hx)
        mpk.gemm_fp8_tile_layer(input=hx, weight=a("head_w_q"), weight_scales=a("head_w_scales"), output=part)
    else:
        mpk.gemm_tile_layer(input=a(x), weight=a("head_w"), output=part)
    sent = nt((T, Vp), bf16, "head_sent")
    mpk.allreduce_send_layer(input=part, output=sent, num_tasks=HEAD_SEND)
    mpk.gather_f32_layer(input=sent, output=a("logits"), parts=HEAD_GQ, ids=a("head_ids") if "head_ids" in w else None)


EG_ROWS_STRIDE = 48   # (11-20, DSV41_EG_ROWS=1) the hash ids' row stride: [T, Engram layers 2, columns 24] int64


def engram_kv_nodes(mpk: StaticMegakernel, a, w: dict):
    """(11-20) Engram's kv: eg_emb (bf16 [T, 6144]) -> act_quant -> the wkv GEMM on this GPU's W columns (EG_KP K parts) ->
    allreduce_send: into the exchange region (returns its output, for a gate in this kernel), or with eg_kv in w
    (DSV41_ENGRAM=2: an attention kernel before the gate's MoE kernel) into the graph tensor eg_kv [GPUs T, W] through
    its multicast address eg_kv_mc (returns None). With eg_tw in w (DSV41_EG_ROWS=1): eg_emb is looked up in this kernel
    (engram_rows: eg_ids, the table's rows eg_tw and scales eg_ts, into eg_emb by its multicast address eg_emb_mc), the
    act_quant polls it."""
    from mirage.core import bfloat16 as bf16, float32 as f32, uint8 as u8
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    W, KE = w["eg_wkv"].shape[0], w["eg_emb"].shape[1]
    eg_q = nt((T, KE), u8, "eg_q")
    if "eg_tw" in w:
        peer = w["eg_tw"].shape[0] if w["eg_tw"].dtype == torch.int64 else 0   # (SGLang's PEER_READ layout: w_bias [P])
        mpk.engram_rows_layer(ids=a("eg_ids"), weight=a("eg_tw"), scale=a("eg_ts"), output=a("eg_emb"), output_mc=a("eg_emb_mc"),
                              starts=a("eg_starts"), ids_stride=EG_ROWS_STRIDE, peer=peer)
    mpk.act_quant_layer(input=a("eg_emb"), output=eg_q, poll="eg_tw" in w)
    eg_part = nt((T, W), f32, "eg_part")
    mpk.gemm_fp8_tile_layer(input=eg_q, weight=a("eg_wkv"), weight_scales=a("eg_wkv_scales"), output=eg_part)
    # (FINDINGS 12.59.6) the 3-generation kv: the store lands in generation step_gen % 3, the one its reader polls.
    # Only with step_gen in w -- the reader must agree, so both take it from the same dict.
    genarg = dict(gen=a("step_gen")) if "step_gen" in w else {}
    if "eg_kv" in w:
        mpk.allreduce_send_layer(input=eg_part, output=a("eg_kv"), num_tasks=EG_SEND, dest_mc=a("eg_kv_mc"), **genarg)
        return None
    eg_sent = nt((T, W), bf16, "eg_sent")   # (its buffer: [GPUs][T][W] in the exchange region)
    mpk.allreduce_send_layer(input=eg_part, output=eg_sent, num_tasks=EG_SEND, **genarg)
    return eg_sent


def engram_nodes(mpk: StaticMegakernel, a, w: dict, gate: bool = True) -> None:
    """(11-20) DeepSeek-V4.1's Engram of the next layer (inference/model.py Engram.forward), in this MoE kernel after its mHC
    post: eg_emb (the layer's n-gram rows, bf16 [T, 6144], SGLang's gather) -> act_quant -> the wkv GEMM on this GPU's W
    columns of the 25600 (TP: W = 25600 / GPUs, the whole K: each column as the official computes it, in EG_KP K parts) ->
    allreduce_send (each GPU's columns to every GPU: kv gathered) -> engram_gate (token t: R' of the post and kv -> R'' =
    streams_eg). SGLang then reads R'' instead of running its Engram (wkv replicated: 157 MB a GPU)."""
    mpk.max_bufs = 64   # (until the slots are known, below)
    # DSV41_ENGRAM=2: kv gathered by the attention kernel before this one (eg_kv, a graph tensor), only the gate here
    kv = engram_kv_nodes(mpk, a, w) if "eg_wkv" in w else a("eg_kv")
    if not gate:   # (12.59.3) the gate runs in the next Engram layer's attention kernel, on the hop's streams/x
        return
    nx = {"pre": a("h_pre"), "gamma": a("eg_gamma"), "x": a("x_out")} if "eg_gamma" in w else {}   # (DSV41_EG_X=1)
    # (FINDINGS 12.59.6) the reader's generation, the same counter engram_kv_nodes' store takes
    genarg = dict(gen=a("step_gen")) if "step_gen" in w else {}
    mpk.engram_gate_layer(kv=kv, streams=a("streams_out"), weight=a("eg_qk"), output=a("streams_eg"), **nx, **genarg)
    mpk.max_bufs = len(mpk._bufs)


def hand_plan(mpk: StaticMegakernel, sms: int) -> dict:
    """One task per SM. The router in 3 row blocks x ROUTER_PARTS K parts; shared gate_up in about 36 tasks (its row blocks x K
    parts: TP4 9 x 4, 5 stages of 256 each, a task's K fits the ring); shared down one K part (TP4: 3 stages). topk_route's and
    the SwiGLU act_quant's tasks first, on SMs of their own (their dry pass runs while their inputs are computed), then x's
    act_quant, the router, gate_up, shared down. The routed experts on every SM (task x on SM x), then sum_store's tasks (one
    per 128 columns), one on each of SMs 0, 1, ..."""
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: (compiler.tname(mpk, n.outputs[0]) if n.outputs else "y_sent") for n in nodes}
    blocks = next(n.inputs[1].dim(0) for n in nodes
                  if n.outputs and compiler.tname(mpk, n.outputs[0]) == "sgu_part") // 128
    # sgu_part's y: whole K stages of 256, so a divisor of the K tiles; 36 columns a stage's share, at most (TP8's 5 row
    # blocks: 36 // 5 = 7 is not one, 5 is). DSV41_MOE_SGU_Y: raise the cap (e.g. 10) so each tile does less K;
    # act_quant after sgu allows at most 10 K parts. Profile: gemm_fp8 on the critical SM is dominated by these tiles.
    kdiv = HID // 256
    _kg_cap = int(os.environ["DSV41_MOE_SGU_Y"]) if os.environ.get("DSV41_MOE_SGU_Y") else max(1, 36 // blocks)
    kg = max(d for d in range(1, kdiv + 1) if kdiv % d == 0 and d <= _kg_cap)
    # (12.62.110) DSV41_MOE_XQ_Y: x_q's column slices. act_quant_layer's `changeable` already lets dim 1 split into whole
    # 512-column units of K, so this is a plan choice, not a kernel one: each 32-column scale group is independent, so any
    # split writes the same bytes (bit-exact). Measured motivation: STATIC_SWIGLU_PHASE=2 at 40 layers puts the mean
    # wait_xq at 7.01 us and 24 SMs at 33-36 us against 7.7 us of MMA work, i.e. the MoE half idles on a 1-CTA producer.
    _xq_y = int(os.environ.get("DSV41_MOE_XQ_Y", "1"))
    assert 1 <= _xq_y and HID % (512 * _xq_y) == 0, "DSV41_MOE_XQ_Y: whole 512-column slices of HID"
    # routed_rows is the expert node's output: its plan grid is that node's grid. One task per SM normally; with the
    # dedicated MoE stage (DSV41_MOE_SLOT) the node's grid is the plan's entry upper bound, which the routing's shape (and
    # not the GPU) bounds -- min(E, T K) experts x (MT13 + OT2) entries.
    ex_grid = next(tuple(n.grid) for n in nodes if n.name == "swiglu_moe_experts")
    _E = next(int(n.inputs[0].dim(1)) for n in nodes if n.name == "topk_route")   # (13.ar.293) 384 main, 128 draft
    # (G4 / 02_router_front Idea 3) 64-row gate tiles: grid x = E / 64 (6 x 8 = 48 tasks on the main
    # T=6 E=384 layer; the weight map's 64-row box and the MMA M=64 epilogue already exist). Bit-exact
    # row split: the per-row K accumulation order and the p=0..7 partial order are unchanged. Off by
    # default; DSV41_MOE_GATE64=1 enables it on the measured main shape only (other shapes keep 128).
    _gate64 = os.environ.get("DSV41_MOE_GATE64", "1") == "1" and T == 6 and _E == 384
    _gate_rows = 64 if _gate64 else 128
    grid = {"logit_part": (_E // _gate_rows, ROUTER_PARTS, 1), "pairs": (T, 1, 1), "x_q": (T, _xq_y, 1), "sgu_part": (blocks, kg, 1),
            "hs_q": (T, 1, 1), "sd_part": (HID // 128, 1, 1), "routed_rows": ex_grid, "y": (HID // 128, 1, 1),
            "y_sent": (HID // 128, 1, 1)}
    grid.update({names[n.graph_idx]: n.grid for n in nodes if n.name in ("hc_coef", "hc_post_combine")})
    # the mixes as a gemm_tile: K 20480 in 32 parts of 5 K tiles. 32 CTAs cover 32 of the SMs and each task is ~69 us,
    # which after the swiglu / wo_b NOP projections is most of the layer's remaining span; x = 2 halves each task's
    # weight rows (ROWS 128 -> 64, the task body's own 64-row path with the weight map's next slot) and doubles the
    # CTAs. Only x may move: y IS the split count, and hc_coef sums the split parts in fp32, so a different y is a
    # different summation order. DSV41_HC_MIX_GRID="2:32:1".
    grid["hc_mix"] = tuple(int(v) for v in os.environ.get("DSV41_HC_MIX_GRID", "1:32:1").split(":"))
    eg = "eg_part" in names.values()   # (11-20) Engram's nodes (engram_nodes)
    if eg:
        egw = next(n.inputs[1].dim(0) for n in nodes if n.outputs and compiler.tname(mpk, n.outputs[0]) == "eg_part")
        grid.update({"eg_q": (T, 1, 1), "eg_part": (egw // 128, EG_KP, 1), "eg_sent": (EG_SEND, 1, 1)})
    if "streams_eg" in names.values():
        grid["streams_eg"] = (4, T, 1)
    hd = "head_part" in names.values()   # (11-20, DSV41_HEAD=2) the LM head's nodes (head_nodes)
    if hd:
        vp = next(n.inputs[1].dim(0) for n in nodes if n.outputs and compiler.tname(mpk, n.outputs[0]) == "head_part")
        grid.update({"head_part": (vp // 128, HEAD_KP, 1), "head_sent": (HEAD_SEND, 1, 1), "logits": (HEAD_GQ, T, 1),
                     "logits_am": (HEAD_GQ, T, 1)})   # (logits_am: the gather with the argmax)
        if "hx_q" in names.values():   # (12.62.109) DSV41_HEAD_FP8: the head's act_quant, one task a token
            grid["hx_q"] = (T, 1, 1)
    grids = {idx: grid[name] for idx, name in names.items()}
    # T > 8 (11-21): a node whose tasks of one token run at once (concurrent along x: the post with the next input, the
    # Engram gate) dealt token by token, so that a token's tasks land on different SMs in the same order on every SM
    conc = {n.graph_idx for n in nodes if n.info.get("concurrent_along_axis") == 0} if T > 8 else set()

    _ghost = {n.graph_idx for n in nodes if n.info.get("ghost")}   # no task in this kernel (its buffer is the kernel before's)
    def tasks(name):
        ts = [(idx, (x, y, 0)) for idx in grids if names[idx] == name and idx not in _ghost for x in range(grids[idx][0]) for y in range(grids[idx][1])]
        return sorted(ts, key=lambda tk: (tk[1][1], tk[1][0])) if ts and ts[0][0] in conc else ts
    # (A02 ar718, DSV41_MOE_SD_LATE=1, default off) shared-down after swiglu: on the 40 SM lists that served
    # sd_part before swiglu, keep swiglu first and append sd_part after it. Those SMs enter the routed-expert
    # ticket at the normal front join instead of after the sgu->hs_q->sd chain; sd still waits hs_q's counter and
    # fold still polls sd_part, so the task graph, arithmetic and counters are unchanged (schedule-only). Main
    # T6/TP8/E384/H5120 hand plan only; head layer (L39) keeps the old order unless DSV41_MOE_SD_LATE_HEAD=1;
    # L0/L13 keep their M3 dedicated Engram-gate lists (dedicated gate tasks stay after the sd task, no cycle).
    _sd_late = (os.environ.get("DSV41_MOE_SD_LATE", "0") not in ("", "0")
                and T == 6 and _E == 384 and HID == 5120 and sms == 148 and ex_grid[0] == sms)
    if _sd_late and hd and os.environ.get("DSV41_MOE_SD_LATE_HEAD", "0") in ("", "0"):
        _sd_late = False
    _sd_tasks = tasks("sd_part") if _sd_late else []
    _front_names = ("pairs", "hs_q", "x_q", "logit_part", "sgu_part") if _sd_late else \
                   ("pairs", "hs_q", "x_q", "logit_part", "sgu_part", "sd_part")
    order = [tk for name in _front_names for tk in tasks(name)]
    _front_len = len(order) + len(_sd_tasks)   # the historical front length (131 in the main shape)
    _sd_base = _front_len - len(_sd_tasks)     # base lists that held sd_part before swiglu (91..130)
    if T > 8 and len(order) > sms + (sms - 16):   # (11-21, T = 64: the front's tasks fill more than two rounds) round robin
        from mirage.mpk import plan_gen
        return plan_gen.round_robin_plan(mpk, grids)
    # more tasks than SMs (STATIC_FREE_SMS_MOE): the last ones behind the first short tasks that do not wait for them (x_q's, the router's)
    assert len(order) <= sms + (sms - 16), f"{len(order)} tasks, {sms} SMs"
    ex = next(idx for idx, name in names.items() if name == "routed_rows")
    ys = tasks("y_sent" if mpk.num_gpus > 1 else "y")
    # (DSV41_MOE_FOLD_SEND_HCP) with the sum_store node folded into hc_post_combine there are no y_sent tasks: keep the
    # post tasks on the SMs they had (after the 40 SMs sum_store used to occupy) and keep busy's old value for the
    # Engram / head placement below. (L39FOLD, DSV41_L39_FOLD_SKIP=1) the head layer keeps sum_store, so its 40
    # y_sent tasks return y_pos to 40 and restore the pre-F1 head placement (sum_store SMs 0-39, hc_post 40-63).
    y_pos = len(ys) if ys else min(HID // 128, sms)
    lists = [([order[sm]] if sm < len(order) else []) for sm in range(sms)]
    for i, tk in enumerate(order[sms:]):
        lists[16 + i].append(tk)
    # mHC's coefficients before the experts' queue opens; the sublayer's end after sum_store's tasks
    idle = max(sms - _front_len, 1)   # the SMs with no task before the experts: the mixes run there first (their input is ready)
    for i, tk in enumerate(tasks("hc_mix")):
        lists[_front_len % sms + i % idle].append(tk)
    for i, tk in enumerate(tasks("hc_coef")):
        lists[sms - 1 - i].append(tk)
    # (DSV41_MOE_SLOT) the expert node can be bigger than the GPU: with its own launch its grid is the plan's entry upper
    # bound (294 for the decode shape, against 148 SMs), so the tasks past the SM count have no SM of their own. Their place
    # in these lists is bookkeeping only -- both cut kernels skip the node by index, and the node's own kernel takes its
    # CTA's work from blockIdx -- but they still have to sit before their consumers in their SM's list, or the plan reads as
    # a circle: y_sent waits for the node's counter, so no node task may come after it on the same SM. One per SM.
    more = [[] for _ in range(sms)]
    for k in range(sms, grids[ex][0]):
        more[k % sms].append((ex, (k, 0, 0)))
    lists = [lists[sm] + [(ex, (sm, 0, 0))] + more[sm] + ys[sm:sm + 1] for sm in range(sms)]
    if _sd_late:
        assert len(_sd_tasks) <= sms - _sd_base, (_sd_base, len(_sd_tasks), sms)
        for i, tk in enumerate(_sd_tasks):   # after this SM's swiglu task (and any sum_store/ys slot; disjoint lists)
            lists[_sd_base + i].append(tk)
    for i, tk in enumerate(tasks("streams_out")):
        lists[(y_pos + i) % sms].append(tk)
    if eg or "streams_eg" in names.values():   # (11-20) Engram: eg_emb's act_quant before the experts on SMs with no front task of their own (their experts wait
        # for the router anyway); the wkv GEMM after the experts, first on the SMs with no sum_store or post task (then the
        # others, behind theirs); the sends after the GEMM tasks, the gate last (it needs the post and every GPU's kv)
        busy = y_pos + len(tasks("streams_out"))
        for i, tk in enumerate(tasks("eg_q")):
            sm = (len(order) + i) % sms
            lists[sm].insert(lists[sm].index((ex, (sm, 0, 0))), tk)
        free = list(range(busy, sms)) or list(range(sms))   # the SMs with nothing after their expert task (T > 8: maybe
        # none: then all, the gate's tasks last on them)
        for i, tk in enumerate(tasks("eg_part")):
            lists[free[i % len(free)]].append(tk)
        for i, tk in enumerate(tasks("eg_sent")):
            lists[free[i % len(free)]].append(tk)
        posts = sorted({sm for sm in range(sms) for tk in lists[sm] if tk in set(tasks("streams_out"))})
        # the gate: with the wkv GEMM here (DSV41_ENGRAM=1) behind a post task (the free SMs run the GEMM, which it waits for);
        # kv from the attention kernel (DSV41_ENGRAM=2) on free SMs behind their expert task: its dry pass (its code's first
        # fetch) runs while the post is still on its way
        gsms = posts if eg else free
        gate_tasks = tasks("streams_eg")
        # (M3, 14-3; DSV41_EG_GATE_DEDICATED=1, default off) L0/L13 (ENGRAM=2, gate 24 tasks, T=6): put the
        # gate tasks on the last 24 SM lists (base SMs sms-24..sms-1) -- the routed-expert CTAs that serve no plan
        # entry under -DSWIGLU_CTA_CAP=sms-24 -DSWIGLU_SKIP_UNSERVED_FRONT=1 (they only count the node and return).
        # static_schedule._pdl_first_rank keeps the hs_q lists at their base blockIdx under the same env, so the
        # non-serving blockIdx sms-24.. are exactly these lists (with or without DSV41_PDL_ORDER). Those lists are
        # the expert-only SMs 124..141 and hc_coef+expert 142..147: gate starts at attention end or after hc_coef,
        # never behind an expert task. Each token's 4 copies go to 4 distinct SMs (x=0..3 blocks of 6).
        dedicated = (os.environ.get("DSV41_EG_GATE_DEDICATED", "1") not in ("", "0")
                     and not eg and T == 6 and len(gate_tasks) == 24 and sms > 24)
        if dedicated:
            gate_sms = list(range(sms - len(gate_tasks), sms))
            for i, tk in enumerate(gate_tasks):
                lists[gate_sms[i]].append(tk)
        else:
            for i, tk in enumerate(gate_tasks):
                lists[gsms[i % len(gsms)]].append(tk)
    if hd:   # the head behind everything else: its GEMM tasks first on the SMs free after their expert task (their weights
        # stream while the post computes x: build with -DGEMM_RELAID_PREFILL), then over all SMs in turn; the sends, the gathers
        busy = y_pos + len(tasks("streams_out"))
        turn = list(range(busy, sms)) + list(range(busy))
        k = 0
        for name in ("hx_q", "head_part", "head_sent", "logits", "logits_am"):
            for tk in tasks(name):
                lists[turn[k % sms]].append(tk)
                k += 1
    route = next(n for n in nodes if n.name == "topk_route")
    if len(route.params) >= 8 and route.params[7] == 1:   # (topk_route COPY0) an idle row's task polls row 0's pairs: a wait
        # inside the node that the plan's dependency check does not see, so row 0's task must not come after another routing
        # task on its SM (row 0 waits for nothing in the node: it then always runs)
        idx = next(i for i, name in names.items() if name == "pairs")
        for sm, lst in enumerate(lists):
            ours = [tk[1][0] for tk in lst if tk[0] == idx]
            assert 0 not in ours or ours[0] == 0, f"topk_route COPY0: row 0's task after row {ours[0]}'s on SM {sm}"
    # (ar737; H100 draft-schedule-next port; default OFF) DSV41_STATIC_PLAN_DRAFT_STACK=1: draft T=5/E=128/TP8
    # MoE shared-down stack.  Schedule-only: same tasks, grids, params, deps and kernel bytes.  Move the 40
    # slot-0 sd_part gemm_fp8 tasks off their 40 [sd, swiglu, ...] lists onto the 25 sgu + 5 hs_q lists just
    # before swiglu (10 sgu lists get 2), so the freed 40 SMs run swiglu from the route gate instead of after
    # the sgu->hs_q->sd chain.  Bit-exact (placement only); deadlock-free (sgu is slot0 on its lists and hs_q
    # waits all sgu; sd waits all hs_q and sits after sgu / hs_q on its targets).
    if (os.environ.get("DSV41_STATIC_PLAN_DRAFT_STACK", "1") not in ("", "0")
            and T == 5 and _E == 128 and HID == 5120 and sms == 148 and not eg and not _sd_late):
        _sd_idx = next((i for i, nm in names.items() if nm == "sd_part"), None)
        _sgu_idx = next((i for i, nm in names.items() if nm == "sgu_part"), None)
        _hsq_idx = next((i for i, nm in names.items() if nm == "hs_q"), None)
        _sd_t = list(tasks("sd_part")) if _sd_idx is not None else []
        _sgu_t = list(tasks("sgu_part")) if _sgu_idx is not None else []
        _hsq_t = list(tasks("hs_q")) if _hsq_idx is not None else []
        if len(_sd_t) == 40 and len(_sgu_t) == 25 and len(_hsq_t) == 5:
            _sd_set = set(_sd_t)
            _sgu_sms = [sm for sm, lst in enumerate(lists) if lst and lst[0] in set(_sgu_t)]
            _hsq_sms = [sm for sm, lst in enumerate(lists) if lst and lst[0] in set(_hsq_t)]
            _sd_sms = [sm for sm, lst in enumerate(lists) if lst and lst[0] in _sd_set]
            if (len(_sgu_sms) == 25 and len(_hsq_sms) == 5 and len(_sd_sms) == 40
                    and not (set(_sgu_sms) & set(_sd_sms)) and not (set(_hsq_sms) & set(_sd_sms))):
                _targets = sorted(_sgu_sms) + sorted(_hsq_sms)
                _assign = {}
                for _k, _tk in enumerate(sorted(_sd_t, key=lambda x: (tuple(x[1]), x[0]))):
                    _assign.setdefault(_targets[_k % len(_targets)], []).append(_tk)
                _out = [[tk for tk in lst if tk not in _sd_set] for lst in lists]
                _ok = True
                for _sm, _tks in _assign.items():
                    _q = _out[_sm]
                    _pos = next((i for i, tk in enumerate(_q) if tk[0] == ex), None)
                    if _pos is None:
                        _ok = False
                        break
                    _q[_pos:_pos] = sorted(_tks, key=lambda x: (tuple(x[1]), x[0]))
                if _ok and sorted(tk for q_ in _out for tk in q_) == sorted(tk for q_ in lists for tk in q_):
                    lists = _out
                    print(f"[plan] draft moe sd stack: {len(_sd_t)} sd tasks -> {len(_targets)} sgu/hs_q lists "
                          f"({len(_sd_t) - len(_targets)} doubled)", flush=True)
                else:
                    print("[plan] draft moe sd stack skipped (layout check)", flush=True)
    # parts_split_over_gpus nodes: each GPU's lists keep only its owned grid-y positions (compiler.gpu_tasks
    # computes the same ranges via owned_row_blocks); the base lists carry every grid position once.
    split_nodes = {n.graph_idx for n in nodes if n.info.get("parts_split_over_gpus")}
    lists_gpu = [copy.deepcopy(lists) for _ in range(mpk.num_gpus)]
    if split_nodes:
        for idx in sorted(split_nodes):
            gy = grids[idx][1]
            for gpu in range(mpk.num_gpus):
                lo, hi = compiler.owned_row_blocks(gy, gpu, mpk.num_gpus)
                lists_gpu[gpu] = [[tk for tk in lst if not (tk[0] == idx and not (lo <= tk[1][1] < hi))]
                                  for lst in lists_gpu[gpu]]
    return {"grids": grids, "lists": lists_gpu}


def x_flag_modes(mpk: StaticMegakernel, prefill: bool = False) -> dict:
    """H1 stage A (docs/h1_design.md; build with -DSTATIC_X_FLAG): the kernel loop's mode per node. The front (the readers of x
    and the nodes that read only weights, x and this kernel's own outputs) polls the attention post's flag ("poll"): it starts
    when x is stored instead of when the attention's grid has ended (each CTA polls once); every other node waits for the grid
    first ("wait": the streams' readers, sum_store, the post). prefill (DSV41_X_FLAG=2, a separate switch, the user 11-19):
    only x's readers poll, the other front nodes start as their CTA enters (their weights load during the attention's end)."""
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: (compiler.tname(mpk, n.outputs[0]) if n.outputs else "y_sent") for n in nodes}
    readers = {n.graph_idx for n in nodes if any(compiler.tname(mpk, t) == "x" for t in n.inputs)}
    if sorted(names[i] for i in readers) != ["logit_part", "x_q"]:
        raise ValueError(f"x_flag_modes: x's readers are {sorted(names[i] for i in readers)}, not the router and x_q")
    safe = {"pairs", "sgu_part", "hs_q", "sd_part", "routed_rows"}
    return {i: "poll" if i in readers or (nm in safe and not prefill) else "wait" for i, nm in names.items()
            if i in readers or nm not in safe or not prefill}


def build(ws: list, out: str, profile: bool = False, extra_flags: list = None, plan: str = "hand", search: list = None,
          costs_code: str = "current", time_limit_s: float = 300, device: int = 0, num_gpus: int = None, rank: int = None,
          exchange_pool=None, x_flag: bool = False, x_flag_prefill: bool = False, valid_rows: int = None,
          runtime_rows: bool = False):
    """Build the graph on len(ws) GPUs (ws: each GPU's tensors), compile its plan (plan "hand": hand_plan; else a plan file;
    search: the solver's plan from these cost record files, starting from that plan -> <out>/plan.json) and load the kernel.
    Return the kernel, each GPU's node buffers (by output tensor name) and the information from compile_plan, with "paths",
    "mpk" and "plan"."""
    ready = "-DDSV41_MOE_READY_SEND=1" in (extra_flags or [])
    if ready:
        required = {"-DSTATIC_RESET_IN_KERNEL", "-DSTATIC_NO_START_BARRIER", "-DSWIGLU_FRONT_WARP=1"}
        unsupported = ("MOE_ROWS_POLL", "DSV41_MOE_BALANCED_EP", "STATIC_SWIGLU_NOP", "DSV41_MOE_MEGA")
        if (T != 6 or profile or valid_rows is not None or runtime_rows or x_flag or plan != "hand" or search
                or not required.issubset(extra_flags or [])
                or any(any(k in f for k in unsupported) for f in (extra_flags or []))
                or os.environ.get("DSV41_MOE_SLOT", "0") != "0"
                or os.environ.get("DSV41_SHARE_MODULES", "0") != "0"):
            raise ValueError("MoE ready-send requires unshared main T6, hand resident plan, FRONT_WARP=1, NBAR serving; no variants/profile/Mega/EP")
    gpus, w = num_gpus or len(ws), ws[0]   # (num_gpus, rank, exchange_pool: this process is GPU rank of a layer on num_gpus)
    if ready and (int(w["gate_weight"].shape[0]) != 384 or int(w.get("topk", K)) != 6):
        raise ValueError("MoE ready-send does not support draft expert/topk shapes")
    # STATIC_FREE_SMS_MOE: SMs left out of the launch (no CTA there): a framework's side stream runs on them meanwhile
    sms = torch.cuda.get_device_properties(0).multi_processor_count - int(os.environ.get("STATIC_FREE_SMS_MOE", 0))
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    if ready:
        mpk.moe_ready_send = True
        mpk.max_bufs = 64  # head/Engram graphs may already fill the default 24 slots
    split = os.environ.get("DSV41_MEGA_HOP_B_SPLIT", "0") == "1"
    projection_slots = os.environ.get("DSV41_MEGA_PROJECTION_SLOTS", "0") == "1"
    if split and (not projection_slots or gpus != 8 or T != 1 or profile
                  or os.environ.get("DSV41_MOE_LAMPORT", "0") != "1"):
        raise ValueError("Hop B slots require Mega projection slots, B=1 TP8 Lamport MoE and profiling off")
    if projection_slots:
        if x_flag or "-DSTATIC_RESET_IN_KERNEL" not in (extra_flags or []):
            raise ValueError("Mega MoE Graph slots require in-kernel resets and XFLAG off")
        mpk.static_kernel_name = "mega_slot_moe"
        mpk.static_kernel_signal_dependents = os.environ.get("DSV41_MEGA_XLAYER_PDL", "0") == "1"
    if T > 8:   # (11-21) the expert node's counter per expert slot (T K of them) and the per-token counters: T = 64 needs
        mpk.max_counter_lines = 32   # more than config.cuh's default 16 (the generated layer defines STATIC_NODE_COUNTER_LINES)
    mpk.moe_rows_poll = "-DMOE_ROWS_POLL" in (extra_flags or [])   # (C12, 11-18: sum_store polls the routed rows; default off)
    # (DSV41_MOE_SLOT) the expert node becomes a launch of its own: the layer is cut at it, and its grid is the plan's
    # entry upper bound (static_megakernel.swiglu_moe_experts_layer: min(E, T K) x (MT13 + OT2)), so the grid follows the
    # routing's shape and can be wider than the GPU. The kernel before it is stream-ordered against it and the kernel
    # after it stream-ordered after it, which is why the mode needs PDL off. Graphs without the node are unchanged: the
    # attention stages each generate their own layer.cu.
    mpk.moe_stage_slot = os.environ.get("DSV41_MOE_SLOT", "0") == "1"
    if mpk.moe_stage_slot and (x_flag or "-DSTATIC_RESET_IN_KERNEL" not in (extra_flags or [])):
        raise ValueError("a dedicated MoE stage requires in-kernel resets and XFLAG off")
    if runtime_rows and ("-DDSV41_MOE_READY_SEND=1" in (extra_flags or []) or split or projection_slots
                         or mpk.moe_stage_slot):
        raise ValueError("runtime_rows: not with MoE ready-send, Hop B split, projection slots or MoE slot")
    build_graph(mpk, w, valid_rows=valid_rows, mega_w2_pack=mega_w2_pack_enabled(extra_flags or []),
                runtime_rows=runtime_rows)
    if "w2_tail" in w:   # (SWIGLU_W2_TAIL_TMA1) every GPU's gpu_tensors needs the derived tensor
        for wg in ws:
            if "w2_tail" not in wg:
                wg["w2_tail"] = w2_tail_tma(wg["w2"])
    mpk._la_w = w  # (13.ar.213) lookahead prefetch sees _la_experts
    if split:
        # The Lamport mailbox is read by mHC (or by an explicit graph
        # collector, when registered). Codegen follows its downstream edges.
        root = getattr(mpk, "hop_b_collect_node", None)
        if root is None:
            posts = [n.graph_idx for n in compiler.graph_nodes(mpk) if n.name == "hc_post_combine"]
            if len(posts) != 1:
                raise ValueError("Hop B slots require a single in-kernel MoE mHC post")
            root = posts[0]
        mpk.static_collect_slot = ("mega_slot_moe_collect", root)
    if x_flag:   # H1 stage A: x's flag and the deferred wait (x_flag_modes)
        mpk.x_flag_modes = x_flag_modes(mpk, x_flag_prefill)
    p = hand_plan(mpk, sms) if plan == "hand" \
        else compiler.plan_from_file(plan)
    if len(p["lists"]) == 1 and gpus > 1:   # a plan file of one GPU: the same lists on every GPU
        p = dict(p, lists=[copy.deepcopy(p["lists"][0]) for _ in range(gpus)])
    if search and gpus > 1:
        raise ValueError("--search: one GPU only")
    if search:
        from mirage.mpk import plan_viewer, search as solver, static_schedule
        code = {"current": static_schedule.code_tag(), "any": None}.get(costs_code, costs_code)
        costs = solver.Costs(search, code=code, gpu=torch.cuda.get_device_name(0))
        p, summary = solver.search_plan(mpk, costs, time_limit_s=time_limit_s, start_from=p)
        os.makedirs(out, exist_ok=True)
        compiler.write_plan_file(os.path.join(out, "plan.json"), p)
        plan_viewer.save(os.path.join(out, "plan_view.json"), p, summary, f"searched from {plan}")
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    ex = next(n for n in nodes if n.name == "swiglu_moe_experts")
    bufs = []
    for wg in ws:   # each GPU's node buffers (not the exchange region's) and the expert node's scratch, on that GPU
        d = wg["x"].device
        # STATIC_NO_START_BARRIER: the host allocates the buffers reset at each launch (two sets)
        nb = any("STATIC_NO_START_BARRIER" in f for f in (extra_flags or []))
        bg = {compiler.tname(mpk, n.outputs[0]): torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8, device=d)
              for n in nodes if n.info["out_buffer"] is not None and not n.info["exchange"] and
              not (nb and n.info["out_buffer"](n)[1] >= 0 and not n.info["out_buffer"](n)[2])}
        for slot, name in zip(ex.info["buf_slots"], (HQ, HQ_SF)):   # zeros, as the host allocates them (h_q's padding stays 0)
            bg[name] = torch.zeros(mpk._bufs[slot]["fill"](ex)[0], dtype=torch.uint8, device=d)
        bufs.append(bg)
    # (SWIGLU_W2_PAIR_BOX2, default ON since ar.717 combo): include -DSWIGLU_W2_PAIR_BOX2=1 in this layer's build
    # flags unless the CLI flags already name it (e.g. =0) or the env/flag default is disabled.
    _compile_flags = list(extra_flags or [])
    if (_w2_pair_box2_enabled()
            and not any(f.startswith("-DSWIGLU_W2_PAIR_BOX2=") for f in _compile_flags)):
        _compile_flags.append("-DSWIGLU_W2_PAIR_BOX2=1")
    # (SWIGLU_W13_MT4_TMA1, default OFF): include -DSWIGLU_W13_MT4_TMA1=1 when enabled
    # unless the CLI flags already name it (e.g. =0).
    if (_w13_mt4_tma1_enabled()
            and not any(f.startswith("-DSWIGLU_W13_MT4_TMA1=") for f in _compile_flags)):
        _compile_flags.append("-DSWIGLU_W13_MT4_TMA1=1")
    # (SWIGLU_W2_TAIL_TMA1, default OFF): include -DSWIGLU_W2_TAIL_TMA1=1 when
    # enabled unless the CLI flags already name it (e.g. =0).
    if (_w2_tail_tma1_enabled()
            and not any(f.startswith("-DSWIGLU_W2_TAIL_TMA1=") for f in _compile_flags)):
        _compile_flags.append("-DSWIGLU_W2_TAIL_TMA1=1")
    try:
        sk = mpk.compile_static(paths, gpu_tensors=[{**wg, **bg} for wg, bg in zip(ws, bufs)], out_dir=os.path.join(out, "build"),
                                extra_flags=_compile_flags, profile=profile, device=device,
                                **({} if rank is None else {"rank": rank, "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    finally:   # (head_nodes' alias holds for this graph only: guids are per process, other graphs must not see it)
        compiler.PRODUCER_ALIAS.clear()
    # every GPU's init stores (host.cuh: the exchange region's zero-fill and the buffers' first values, cudaMemset on the
    # legacy stream, asynchronous) land before any launch: at the first launch the serving-mode harness's align kernel
    # (static_host_prelude) stores into the other GPUs' hello slots, and a zero-fill still queued on a GPU would wipe the
    # hello (that GPU's align then waits for ever and its layer never starts; seen 11-18 with and without
    # -DSTATIC_NO_START_BARRIER)
    for wg in ws:
        torch.cuda.synchronize(wg["x"].device)
    print(f"grids {info['grids']}")
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)


# ---- reading the node buffers, the reference ----

def pairs_of(bufs: dict):
    """topk_route's pairs (expert << 32 | weight bits) -> ids [T, K] int32, weights [T, K] fp32 (CPU)."""
    words = bufs["pairs"].cpu().numpy().view(np.uint32).reshape(T, K, 2)   # little-endian: [weight bits, expert]
    return torch.from_numpy(words[..., 1].astype(np.int32)), torch.from_numpy(words[..., 0].copy().view(np.float32))


def from_buffer(buf: torch.Tensor, n: int):
    """act_quant's layout: e4m3 bytes [T, n], then per 128 columns a 512-B scale chunk -> bytes [T, n], scale bytes [T, n / 32]
    (CPU)."""
    o = buf.cpu()
    # (a chunk's row r: line r % 32, word r / 32; T <= 32: word 0)
    return o[:T * n].view(T, n), o[T * n:].view(-1, 32, 4, 4).permute(0, 2, 1, 3).reshape(-1, 128, 4)[:, :T].permute(1, 0, 2).reshape(T, n // 32)


def w8_dequant(wb: torch.Tensor, chunks: torch.Tensor) -> torch.Tensor:
    """An e4m3 weight [N, K] (bytes) and its scale chunks [N / 128, K / 128, 512] (w8_scale_chunks: the scale of row r and K
    columns 32 j .. + 31 of a tile at byte 16 (r % 32) + 4 (r // 32) + j) -> the weight's values, fp64 [N, K] (on wb's device)."""
    N, Kw = wb.shape
    n, k32 = torch.arange(N, device=wb.device), torch.arange(Kw // 32, device=wb.device)
    byte = 16 * (n % 32)[:, None] + 4 * ((n % 128) // 32)[:, None] + (k32 % 4)[None, :]
    sc = chunks[(n // 128)[:, None], (k32 // 4)[None, :], byte].double() - 127
    return wb.view(torch.float8_e4m3fn).double() * torch.exp2(sc).repeat_interleave(32, 1)


def relrms(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    return ((a - b).norm() / b.norm()).item()


def partial_reference(bufs: dict, w: dict, I: int, *, mega_w2_pack: bool = False,
                      mega_finalize: bool = False) -> torch.Tensor:
    """This GPU's partial of y in fp64 from its own h_q and hs_q (what sum_store adds, without its fp32 roundings): per token
    its K routed rows (dequantized h_q x the packed w2 of the expert) and shared down (hs_q x its w2 columns) [T, HID]."""
    IRP, KT2, OT2, KO = -(-I // 128) * 128, -(-I // 128), HID // 128, w["sd_weight"].shape[1]
    dev = w["x"].device
    ids, wts = pairs_of(bufs)
    hq_all, hsf_all = bufs[HQ].view(T * K * T, IRP), bufs[HQ_SF].view(T * K, KT2, 32, 16)
    ref = torch.zeros(T, HID, dtype=torch.float64, device=dev)
    for si, e in enumerate(torch.unique(ids).tolist()):   # build_table's slots: the experts used, in ascending id
        packed_w2 = w["w2"][e]
        if mega_w2_pack:
            pieces = packed_w2.view(OT2, 128, KT2, 64).transpose(1, 2)
        else:
            pieces = packed_w2.view(OT2, KT2, 128, 64)
        W2 = unpack_pieces(pieces, w["w2_scales"][e].view(OT2, KT2, 512)).transpose(1, 2)
        if mega_w2_pack:
            W2 = W2.index_select(1, mega_w2_logical_rows(W2.device).argsort())
        W2 = W2.reshape(HID, IRP)
        for t, k in (ids == e).nonzero().tolist():
            q, sc = hq_all[si * T + t], hsf_all[si, :, t % 32, 4 * (t // 32):4 * (t // 32) + 4].reshape(-1)
            v = W2 @ (q.view(torch.float8_e4m3fn).double() * torch.exp2(sc.double() - 127).repeat_interleave(32))
            if mega_finalize:
                v = v.float().bfloat16().double()
            ref[t] += float(wts[t, k]) * v
    q, sc = from_buffer(bufs["hs_q"], KO)
    hs = (q.view(torch.float8_e4m3fn).double() * torch.exp2(sc.double() - 127).repeat_interleave(32, 1)).to(dev)
    return ref + hs @ w8_dequant(w["sd_weight"], w["sd_scales"]).T


def node_table(info: dict, launches: list) -> None:
    """--record: per node, the median over its tasks and the launches of a task's own time (cost_records.launch_durations: its end
    minus the later of the previous task's end on its SM and its inputs' latest end); the expert node, whose SMs share a queue: its
    work per launch (the sum over the SMs from the queue's opening) and that per SM."""
    from mirage.mpk.compiler import producer_of
    from mirage.mpk.cost_records import launch_durations
    mpk = info["mpk"]
    schedules = [json.load(open(p)) for p in info["paths"]]
    nodes = {n.graph_idx: n for n in compiler.graph_nodes(mpk)}
    pool = next(k for k, n in nodes.items() if n.info["one_task_per_sm"])
    gating = {q.graph_idx for q in (producer_of(t, list(nodes.values())) for t in nodes[pool].inputs) if q}
    per, work = {}, []
    for times, timing in launches:
        placed, w, *_ = launch_durations(schedules, times, [b for b, _ in timing], pool, gating)
        work.append(w[0])
        for t, us in placed[0].items():
            per.setdefault(schedules[0]["all_tasks"][t]["node"], []).append(us)
    print(f"per node, timing build, {len(launches)} launches (a task's time excludes its wait for its inputs):")
    for k in sorted(nodes):
        n = nodes[k]
        name = compiler.tname(mpk, n.outputs[0])
        if k == pool:
            wk = statistics.median(work)
            print(f"  {n.name:<20} {name:<12} {n.grid[0]} SMs share a queue: {wk:.0f} us of work per launch, {wk / n.grid[0]:.1f} per SM")
        elif k in per:
            print(f"  {n.name:<20} {name:<12} grid {str(tuple(n.grid)):<12} {statistics.median(per[k]):5.1f} us (median task)")


def read_bf16(path: str) -> torch.Tensor:
    """A bf16 [T, HID] tensor from a raw file (CPU)."""
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).reshape(T, HID)).view(torch.bfloat16)


def gpu_partial(bufs: dict) -> torch.Tensor:
    """This GPU's fp32 partial of y, in sum_store's order: a token's K routed rows in order, then shared down's K parts."""
    R = bufs["routed_rows"].view(torch.float32).view(T, K, HID)
    sd = bufs["sd_part"].view(torch.float32).view(-1, T, HID)
    p = R[:, 0].clone()
    for k in range(1, K):
        p += R[:, k]
    for part in sd:
        p += part
    return p


def check_launch(ws: list, h: Harness, bufs: list, serving: bool, compare_y: str = None,
                 *, mega_w2_pack: bool = False, mega_finalize: bool = False) -> bool:
    """Step 5 (the module comment). Returns whether the checks pass (y vs --compare-y is reported, not judged)."""
    h.launch(timeout_s=60)
    y = ws[0]["y"].cpu()
    ok = True
    if len(ws) > 1:
        same = sum(torch.equal(wg["y"].cpu().view(torch.int16), y.view(torch.int16)) for wg in ws[1:])
        ok &= same == len(ws) - 1
        print(f"y bit-identical to GPU 0's on {same}/{len(ws) - 1} other GPUs")
    if compare_y:
        ref = read_bf16(compare_y)
        print(f"y vs {compare_y}: relRMS {relrms(y, ref):.2e}, max |d| {(y.double() - ref.double()).abs().max().item():.2e}")
    if serving:
        print("a serving build: the partial checks are skipped (its readers re-arm the buffers they read)")
    else:
        I = ws[0]["sgu_weight"].shape[0] // 2
        parts = [gpu_partial(b) for b in bufs]
        rel = [relrms(p, partial_reference(b, wg, I, mega_w2_pack=mega_w2_pack, mega_finalize=mega_finalize))
               for p, b, wg in zip(parts, bufs, ws)]
        acc = parts[0].bfloat16().float().cpu()   # the exchange: each GPU's partial sent as bf16, added in fp32 in rank order
        for p in parts[1:]:
            acc += p.bfloat16().float().cpu()
        exact = torch.equal(acc.bfloat16().view(torch.int16), y.view(torch.int16))
        ok &= max(rel) < 1e-3 and exact
        print(f"each GPU's fp32 partial vs fp64 from its own h_q and hs_q: relRMS {', '.join(f'{r:.1e}' for r in rel)} (< 1e-3) | "
              f"y vs the partials as sum_store adds them: {'bit-identical' if exact else 'DIFFERENT'}")
    print(f"check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="deepseek-ai/DeepSeek-V4.1-Flash",
                    help="a local snapshot, or the repo id (then only the shards of --layer are downloaded)")
    ap.add_argument("--revision", help="with a repo id: a branch, tag or commit (default: main)")
    ap.add_argument("--layer", type=int, default=0, help="a layer of the backbone (0..39)")
    ap.add_argument("--gpus", type=int, default=1, help="1 (one rank's part: --rank), or 4 with --tp 4: rank g on GPU g, the "
                    "all-reduce in the layer (sum_store's exchange)")
    ap.add_argument("--tp", type=int, default=4, help="MoE TP size: 4 (576 intermediate columns per GPU); with --gpus 1 also 2 or 1")
    ap.add_argument("--rank", type=int, default=0, help="with --gpus 1: the rank whose columns the GPU holds")
    ap.add_argument("--x", help="the input x, bf16 [T, 5120] raw file (default: random, seed 1)")
    ap.add_argument("--compare-y", help="a reference y, bf16 [T, 5120] raw file (with --gpus 1: the same rank's part)")
    ap.add_argument("--save-y", help="write the first launch's y (GPU 0) to this raw bf16 [T, 5120] file")
    ap.add_argument("--out", default="build/dsv41_moe")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--plan", default="hand", help="'hand' (hand_plan) or a plan file")
    ap.add_argument("--search", nargs="+", default=None, metavar="COSTS", help="cost record files: the solver's plan, from --plan")
    ap.add_argument("--costs-code", default="current", help="with --search: the records of these kernel templates: current "
                    "(static_schedule.code_tag), any, or a tag")
    ap.add_argument("--time", type=float, default=300, help="with --search: the solver's time limit (s)")
    ap.add_argument("--record", default=None, metavar="FILE", help="the timing build; this run's cost records appended to FILE, "
                    "and a per-node table")
    ap.add_argument("--save-plan", default=None, metavar="FILE", help="write the plan the layer was built with to FILE")
    ap.add_argument("--nvcc-flag", action="append", default=[], help="an nvcc flag for the layer (repeatable), e.g. "
                    "--nvcc-flag=-DSTATIC_RESET_IN_KERNEL (the serving build; note the '='), or "
                    "--nvcc-flag=-DDSV41_MOE_MEGA_GEMM2_PIPE=1 (split W2 operand loaders; "
                    "requires packed W2 on SM103 with T <= 8)")
    args = ap.parse_args()
    if not (args.gpus == 1 or (args.gpus == args.tp and args.tp in (4, 8))) or args.gpus > torch.cuda.device_count():
        raise ValueError(f"--gpus {args.gpus} --tp {args.tp}: --gpus 1, or --gpus == a --tp of 4 or 8 (the GPUs visible: "
                         f"{torch.cuda.device_count()})")
    if args.tp not in (1, 2, 4, 8) or not 0 <= args.rank < args.tp:
        raise ValueError(f"--tp {args.tp} --rank {args.rank}: tp 1, 2 or 4 (whole 128-row blocks of gate | up)")
    snapshot = download_layer(args.checkpoint, args.layer, revision=args.revision)
    cfg = model_config(snapshot)
    assert (cfg["n_routed_experts"], cfg["n_activated_experts"], cfg["score_func"], cfg["route_scale"], cfg["moe_inter_dim"],
            cfg["swiglu_limit"]) == (E, K, "sqrtsoftplus", ROUTE_SCALE, INTER, SWIGLU_LIMIT), \
        "the checkpoint's MoE is not the one this demo builds"
    read = checkpoint_reader(snapshot)
    ranks = list(range(args.gpus)) if args.gpus > 1 else [args.rank]
    devs = [torch.device("cuda", g) for g in range(len(ranks))]
    ws = [layer_tensors(read, args.layer, args.tp, r, d) for r, d in zip(ranks, devs)]
    w13_pack = mega_w13_pack_enabled(args.nvcc_flag or [])
    w2_pack = mega_w2_pack_enabled(args.nvcc_flag)
    for wg, rt in zip(ws, routed_tensors(read, args.layer, args.tp, ranks, devs,
                                         mega_w13_pack=w13_pack, mega_w2_pack=w2_pack)):
        wg.update(rt)
    x = read_bf16(args.x) if args.x else torch.randn(T, HID, generator=torch.Generator().manual_seed(1)).bfloat16()
    for wg, d in zip(ws, devs):   # the same x on every GPU
        wg["x"] = x.to(d).contiguous()
        wg["y"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=d)
    sk, bufs, info = build(ws, args.out, profile=args.record is not None, extra_flags=args.nvcc_flag, plan=args.plan,
                           search=args.search, costs_code=args.costs_code, time_limit_s=args.time)
    if args.save_plan:
        compiler.write_plan_file(args.save_plan, info["plan"])
    h = Harness(sk)
    serving = bool(h.layout.get("serving"))
    ok = check_launch(ws, h, bufs, serving, args.compare_y, mega_w2_pack=w2_pack,
                      mega_finalize=mega_finalize_enabled(args.nvcc_flag))
    if args.save_y:
        ws[0]["y"].cpu().contiguous().view(torch.int16).numpy().tofile(args.save_y)
    if not ok:
        sk.finalize()
        raise SystemExit(1)
    spans, launches, events = [], [], []
    for _ in range(args.reps):
        h.launch(512 << 20, timeout_s=60)     # 512 MB read first: L2 emptied
        spans.append(h.span_us())
        if serving:   # the kernel's time as a server sees it (CUDA events around the launch)
            events.append(max(h.elapsed_us()))
        if args.record:
            launches.append((h.task_times(), h.timing()))
    who = f"{args.gpus} GPUs" if args.gpus > 1 else f"rank {args.rank}"
    print(f"L{args.layer}, tp {args.tp} {who}: median span {statistics.median(spans):.1f} us over {args.reps} launches"
          + (f"; serving build, events median {statistics.median(events):.1f} us" if serving else ""))
    if args.record:   # the timing build's per-task times -> a per-node table and cost records (search.search_plan reads them)
        node_table(info, launches)
        import subprocess
        from mirage.mpk import cost_records
        nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
        machine = {"gpu": torch.cuda.get_device_name(0), "cuda": nvcc}
        records = cost_records.records_of_run(info["mpk"], info["paths"], launches, os.path.basename(os.path.normpath(args.out)),
                                              machine)
        cost_records.append_records(args.record, records)
        print(f"cost records: {len(records)} added to {args.record}")
    sk.finalize()


if __name__ == "__main__":
    main()
