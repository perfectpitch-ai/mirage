"""Run one DeepSeek-V4.1-Flash attention layer with the static-schedule compiler, as one GPU of attention TP.

The layer is the official Attention.forward of a decode step (inference/model.py L766-792): x [8, 5120] bf16 and one position per
token -> y [8, 5120] bf16. Each of the 8 tokens is its own sequence with its own caches. --tp 4 is SGLang's B200 recipe (TP4 +
EP4): the GPU holds 16 of the 64 heads, its y is a partial sum, and the all-reduce that adds the 4 GPUs' parts is not part of
the layer. --tp 1 is the DP-attention shape (all 64 heads on the GPU). --gpus 4 (with --tp 4): this process runs the layer on 4
GPUs, shard r on GPU r, and the all-reduce is in the layer (sum_store_layer with num_gpus 4: each sum_store task sends its
columns of this GPU's y to every GPU in bf16, then adds the 4 GPUs' parts in GPU order in fp32): every GPU's y is the layer's
output, and the demo checks that it is bit-identical on the 4 GPUs.

The variant follows from --layer (weights.variant_of; the nodes at TP4, one more at TP2 / TP1: act_quant before wo_b):
  swa      L0, 1             the window: sparse_attn over 128 keys                                           11 nodes
  reuse    30 layers         + the compressed KV of the group's source layer at its top-k (128 + 512 keys)   10 nodes
  reindex  L24, 28, 32, 36   + the indexer: its q and weights against L20's index K, inside L20's candidate
                             blocks -> the top-k                                                              15 nodes
  full_r2  L2, 8, 14         + the compressor (2-token pooling with state), the compressed KV and index K
                             writes, the indexer over the layer's own index K                                20 nodes
  full_r1  L20               the same with ratio 1; L20 also writes the candidate blocks                    20 nodes
What a layer reads from other layers' launches (Reuse: the compressed KV and the top-k; Reindex: L20's index K, compressed KV
and candidate blocks) are graph tensors set before the launch. The layer's own caches (the window; Full layers: the compressed
KV, the index K and the compressor state) are graph tensors kept across launches.

  0. download_layer  --checkpoint: a local snapshot, or deepseek-ai/DeepSeek-V4.1-Flash (then only the shards of --layer)
  1. load_weights    the layer's tensors for GPU --rank of attention TP --tp (weights.layer_tensors; the RoPE table is computed
                     on the GPU, as the official code does)
  2. build_graph     the variant's layer calls (grids and placement come from the plan)
  3. compile_plan    --plan: "hand" (default: hand_plan below) or a plan file; --search COSTS: the solver's plan from cost
                     records, starting from that plan (search.search_plan; OR-Tools) -> <out>/plan.json
  4. compile_static  <out>/build/layer.cu, built and loaded
  5. inputs          x random (seed 1) at position --pos for all 8 tokens; the caches filled with valid random values
  6. timed launches  --reps launches, 512 MB read on the GPU before each (empties L2); the span of each. --nvcc-flag
                     -DSTATIC_RESET_IN_KERNEL: serving mode (the kernel resets its buffers itself, no host memsets).
                     --record FILE: the timing build; the per-task times are appended to FILE as cost records
  --golden DIR       instead of 5-6: golden cases of the official implementation (DeepSeek's inference/ code on random
                     inputs, one GPU, world_size 1): L<l>_<case>/case.json (steps, state and tensor names, positions),
                     shared.safetensors (the state before the first step), step<k>.safetensors (inputs, y, intermediates,
                     the state after the step; the caches also in the kernel's quantized layout). Per case and step, the --tp
                     shards run one after another on this GPU, each from the step's state: o_q byte for byte against the
                     golden's heads, y = bf16(the shards' wo_b K parts added in fp32) against the golden y, and the state
                     each shard leaves (the window cache; the compressed KV, the index K and the compressor state; the
                     caches a Reuse or Reindex layer reads, unchanged) against the golden's state after the step. A host-reset
                     build only (a serving build's readers re-arm the node buffers the checks read)
Steps 5-6 run the layer through the test harness (python/mirage/mpk/static_harness.py).

The plan files are for one TP4 GPU at --pos 4096 on a B200 (148 SMs), per variant (--layer 0, 3, 24, 2, 20):
  plans/<variant>_tp4_hand.json     hand_plan's (--plan hand, the default, plans for any position)
  plans/<variant>_tp4_solver.json   search.search_plan on cost records of the hand plan's tasks measured on a B200, started from
                                    the hand plan (the same grids; its own placement). Measured on a B200: as fast as the hand
                                    plan on swa, reuse and reindex, slower on full_r2 and full_r1
kernels/<variant>_tp4_<plan>_layer.cu is the layer each one gives. The indexer's grid follows the context (indexer_score: chunks
of 256 compressed positions or more, score_chunks), so other positions take --plan hand.

python demo.py --layer 3 [--checkpoint DIR|REPO] [--tp 4] [--rank 0] [--pos 4096] [--plan hand|FILE] [--out DIR] [--reps 20]
python demo.py --layer 3 --tp 4 --plan hand --record costs.json             (cost records of this GPU)
python demo.py --layer 3 --tp 4 --plan hand --search costs.json             (the solver's plan from these records)
python demo.py --layer 2 --tp 4 --golden /path/to/dsv4_1_golden [--cases L2_p2047 L2_mixed]
python demo.py --layer 3 --tp 4 --gpus 4 [--golden DIR]                   (4 GPUs, the all-reduce in the layer)
python demo.py --layer 3 --tp 4 --gpus 4 --cupti --nvcc-flag=-DSTATIC_RESET_IN_KERNEL
                                                          (kernel time: the serving build lines the 4 GPUs up before each launch)
"""
import argparse
import copy
import glob
import json
import os
import statistics
import subprocess

import torch
from safetensors import safe_open
from mirage.core import bfloat16, float32, uint8
from mirage.mpk import compiler
from mirage.mpk.static_harness import Harness
from mirage.mpk.static_megakernel import MAX_BUFS, StaticMegakernel, ring_stages, zq_bytes

try:
    from .weights import checkpoint_reader, download_layer, layer_tensors, model_config, variant_of   # as a package
except ImportError:
    from weights import checkpoint_reader, download_layer, layer_tensors, model_config, variant_of    # as a script

T = int(os.environ.get("STATIC_TOKENS", "8"))   # tokens (rows) per step: the kernel's T (8, 16, 32 or 64)
HID, QL, D, W, OL, NC = 5120, 1280, 512, 128, 1024, 512   # dim, q_lora_rank, head_dim, window, o_lora_rank, top-k
ROW, CROW, IROW = D + D // 32, D // 2 + D // 16, 64 + 4          # bytes per row: window cache, compressed KV, index K
# the variants whose wo_b quantizes wo_a's output itself (no act_quant node between them; build_graph); the SWA layer keeps the
# node (faster there)
OA_Q_FUSED_IN = ("reuse", "reindex", "full_r2", "full_r1")
# (K3, DSV41_XQ_PREWAIT_WARM=1; default off) x_q's graph-input act_quant is marked dry: its first task on an SM runs a
# no-load stand-in pass before the deferred PDL wait, then the real pass after it (warm instruction cache;
# tasks/act_quant.cuh ACT_XQ_PREWAIT, static_schedule.xq_prewait_dry). Read at graph build, so the schedule carries
# the node's dry flag and the generated layer defines ACT_XQ_PREWAIT.
XQ_PREWAIT_WARM = os.environ.get("DSV41_XQ_PREWAIT_WARM", "1") not in ("", "0")


def mega_dsm_enabled() -> bool:
    return os.environ.get("DSV41_SA_MEGA_DSM", "0") == "1"


def state_tensors(variant: str, ratio: int, csrc: bool, cap: int, dev) -> dict:
    """The layer's inputs, output and state as graph tensors (zeros; set by inputs() or golden_step())."""
    s = {"x": torch.zeros(T, HID, dtype=torch.bfloat16, device=dev), "positions": torch.zeros(T, dtype=torch.int32, device=dev),
         "y": torch.zeros(T, HID, dtype=torch.bfloat16, device=dev),
         "window_cache": torch.zeros(T, W, ROW, dtype=torch.uint8, device=dev),
         "window_loc": torch.zeros(T, dtype=torch.int32, device=dev), "window_rows": torch.zeros(T, W, dtype=torch.int32, device=dev)}
    mega_dsm = mega_dsm_enabled()
    mega_kv = mega_dsm or os.environ.get("DSV41_SA_MEGA_NATIVE_KV", "0") == "1"
    if mega_kv:
        # (13.ar.476) T > 1: one window slice per row, the same 584-byte page at every T
        assert W == 128 and (mega_dsm or T == 1 or os.environ.get("DSV41_E2E_T_ALLOW", "0") != "0")
        s["window_cache"] = torch.zeros(T, W, 584, dtype=torch.uint8, device=dev)
    if variant != "swa":
        if mega_dsm:
            # Reserve physical page 0, keeping the graph tensor's logical capacity unchanged.
            backing = torch.zeros(T * cap + 128, 584, dtype=torch.uint8, device=dev)
            s["compress_cache"] = backing[:T * cap].view(T, cap, 584)
            s["compress_cache_data"] = backing[128:].view(T, cap, 584)
        else:
            s["compress_cache"] = torch.zeros(T, cap, 584 if mega_kv else CROW, dtype=torch.uint8, device=dev)
        s["compress_idx"] = torch.full((T, NC), -1, dtype=torch.int32, device=dev)
        # the page table of compress_cache [T][cap][CROW] as one list of rows (a serving layer: the framework's, expanded to
        # pages of 128 rows)
        s["compress_pages"] = (torch.arange(T, device=dev)[:, None] * (cap // 128) +
                               torch.arange(cap // 128, device=dev)).to(torch.int32)
        if mega_dsm:
            s["dsm_compress_pages"] = s["compress_pages"] + 1
    if mega_dsm:
        s["window_lengths"] = torch.zeros_like(s["positions"])
        if variant != "swa":
            s["compress_lengths"] = torch.zeros_like(s["positions"])
    if variant in ("reindex", "full_r2", "full_r1"):
        s["index_k"] = torch.zeros(T, cap, IROW, dtype=torch.uint8, device=dev)
    if variant == "reindex" or csrc:
        s["candidates"] = torch.zeros(T, cap // 8, dtype=torch.uint8, device=dev)
    if variant.startswith("full") and ratio == 2:
        s["cmp_state"] = torch.zeros(T, ratio, 2, D, dtype=torch.float32, device=dev)   # per token, ring row: kv | score
        s["req_slots"] = torch.arange(T, dtype=torch.int64, device=dev)
        # (13.ar.285) the pool's other-slot source: a verify block stages one state copy per position and sets this
        # to the previous row (row 0 -> 0, the committed ring); serving leaves it as the arange too (row t reads
        # copy t-1 -- the harness sets req/prev per purpose before each launch, this is only the initial value)
        s["state_prev"] = torch.arange(T, dtype=torch.int64, device=dev)   # serving: the ring, the row reads its own copy
    return s


def mega_kv_from_legacy(rows: torch.Tensor) -> torch.Tensor:
    """Import historical Mirage rows into V4 pages once, outside decode."""
    width = rows.shape[-1]
    raw = rows.reshape(-1, width)
    assert raw.shape[0] % 128 == 0
    if width == ROW:
        codes = raw[:, :D].contiguous().view(torch.float8_e4m3fn).float().view(-1, 16, 32)
        scales = torch.exp2(raw[:, D:].float() - 127)
    elif width == CROW:
        packed = raw[:, :D // 2]
        lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                            0., -.5, -1., -1.5, -2., -3., -4., -6.], device=raw.device)
        codes = lut[torch.stack((packed & 15, packed >> 4), dim=-1).view(-1, 32, 16).long()]
        scales = raw[:, D // 2:].contiguous().view(torch.float8_e4m3fn).float()
    else:
        raise ValueError(f"Unsupported legacy KV row width {width}")
    kv = (codes * scales[..., None]).reshape(-1, D)
    nope = kv[:, :448].reshape(-1, 7, 64)
    exp = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / 448.0))
    fp8 = (nope * torch.exp2(-exp)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    rope = kv[:, 448:].to(torch.bfloat16).contiguous().view(torch.uint8)
    data = torch.cat((fp8.view(torch.uint8).reshape(-1, 448), rope), dim=-1)
    sf = torch.nn.functional.pad((exp + 127).to(torch.uint8), (0, 1))
    return torch.cat((data.reshape(-1, 128 * 576), sf.reshape(-1, 128 * 8)), dim=-1).view(*rows.shape[:-1], 584)


def index_k_pages(rows: torch.Tensor) -> torch.Tensor:
    """The index K cache [T][cap][IROW] by rows -> the same bytes in the kernel's layout: pages of 128 positions, a page's value
    bytes, then their scale bytes (tasks/indexer_common.cuh; SGLang's pool)."""
    n, cap = rows.shape[:2]
    pg = rows.view(n, cap // 128, 128, IROW)
    return torch.cat([pg[..., :64].flatten(2), pg[..., 64:].flatten(2)], -1).view(n, cap, IROW)


def index_k_rows(pages: torch.Tensor) -> torch.Tensor:
    """index_k_pages' inverse."""
    n, cap = pages.shape[:2]
    pg = pages.view(n, cap // 128, 128 * IROW)
    return torch.cat([pg[..., :128 * 64].view(n, cap // 128, 128, 64), pg[..., 128 * 64:].view(n, cap // 128, 128, 4)],
                     -1).view(n, cap, IROW)


# (rebuild 2026-12-10, spec verify) DSV41_SA_SHARED_RING=1: every row addresses the SAME ring by its own position
# (loc = p % W, rows = (p - j) % W) instead of the per-row block t*W + ... -- the layout a speculative verify needs,
# six consecutive positions of one sequence attending to each other's KV. Pairs with -DSA_SHARED_RING in the kernels
# (sparse_attn then waits for every row's kv_post before reading the ring).
_SHARED_RING = os.environ.get("DSV41_SA_SHARED_RING", "0") != "0"


def window_tables(w: dict):
    """The window's rows for the positions in w: window_cache [T][W][ROW] as one list of rows, row t W + p % W of position p of
    token t (a serving layer rebinds the tensors to the framework's pool and its tables: the kernel reads only these)."""
    p, t = w["positions"].long(), torch.arange(T, device=w["positions"].device)
    if _SHARED_RING:
        w["window_loc"].copy_(p % W)
        w["window_rows"].copy_((p[:, None] - torch.arange(W, device=p.device)) % W)
    else:
        w["window_loc"].copy_(t * W + p % W)
        w["window_rows"].copy_(t[:, None] * W + (p[:, None] - torch.arange(W, device=p.device)) % W)
    if "window_lengths" in w:
        w["window_lengths"].copy_((p + 1).clamp(0, W))


def compress_lengths(w: dict, ratio: int):
    if "compress_lengths" in w:
        # Match indexer_topk's prefix; invalid candidate-filtered entries are still -1.
        limit = min(w["compress_idx"].shape[1], w["compress_cache"].shape[1])
        w["compress_lengths"].copy_(((w["positions"] + 1) // ratio).clamp(0, limit))


def build_graph(mpk: StaticMegakernel, w: dict, variant: str, ratio: int, csrc: bool, heads: int, bind=None):
    """Declare the variant's layer calls on the tensors of w (load_weights and state_tensors). num_gpus > 1: sum_store does the
    all-reduce.

    bind (fusing two sublayers, FINDINGS 12.49): called as bind(k, w[k]) instead of attach_input when the tensor is a graph
    tensor, e.g. this layer's x made by the previous sublayer's post, so that the reader has a real dependency edge
    instead of a stub. Returning None falls back to attach_input. Only mpk is a StaticMegakernel either way."""
    compressed, full, reindex = variant != "swa", variant.startswith("full"), variant == "reindex"
    mpk.poll_ns = int(os.environ.get("DSV41_POLL_NS", "0"))   # the waits' sleep between polls, ns (0: spin)
    xb = int(mpk.num_gpus > 1)   # sum_store's exchange buffer
    if full or reindex:   # the indexer's tensors need more than config.cuh's default 24 slots (the layer defines STATIC_MAX_BUFS):
        mpk.max_bufs = (36 if full else 30) + xb   # exactly the slots the graph uses (each one more costs every launch)
    elif compressed and xb:
        mpk.max_bufs = 25   # a Reuse layer: config.cuh's default 24 and sum_store's exchange buffer
    draft_full_context = "draft_rows" in w or "draft_history_len" in w
    if draft_full_context:
        if "draft_rows" not in w or "draft_history_len" not in w:
            raise ValueError("draft full context requires both draft tables")
        if compressed:
            raise ValueError("draft full context is window-only")
        # Only draft graphs attach the two additional tables. Target ws need not contain them.
        mpk.max_bufs = getattr(mpk, "max_bufs", MAX_BUFS) + 2
    # TP8 shard of the replicated hc_mix GEMM (H100 struct-tpshard port; default on since 13.ar.666):
    # grid y (32 K parts) split over the 8 GPUs (4 tasks/rank), peers' fp32 parts exchanged and mirrored
    # into the local hc_mix buffer. "all" (default since 13.ar.698): every target attention variant;
    # "1": reuse/swa target layers; "0" disables. Draft stages stay unsharded.
    _tp_shard = os.environ.get("DSV41_TP_SHARD", "all")
    shard_mix = (_tp_shard not in ("", "0") and not draft_full_context and mpk.num_gpus > 1
                 and (variant in ("reuse", "swa") or _tp_shard == "all"))
    NQ, G = heads * D, heads // 8
    t = {}
    def a(k):   # one tensor per name: writers and readers
        if k in t:
            return t[k]
        g = bind(k, w[k]) if bind is not None else None
        t[k] = g if g is not None else mpk.attach_input(torch_tensor=w[k], name=k)
        return t[k]
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    x_q, qr_q = nt((T, HID), uint8, "x_q"), nt((T, QL), uint8, "qr_q")
    mpk.act_quant_layer(input=a("x"), output=x_q, ghost=bool(w.pop("xq_ghost", False)),
                        prewait_warm=XQ_PREWAIT_WARM)   # x -> e4m3, per 32 (popped: w becomes the kernel's tensors; xq_ghost: the kernel before's post wrote it)
    wq_a_part = nt((T, QL), float32, "wq_a_part")
    mpk.gemm_fp8_tile_layer(input=x_q, weight=a("wq_a_weight"), weight_scales=a("wq_a_scales"), output=wq_a_part)
    mpk.q_norm_layer(input=wq_a_part, gamma=a("q_norm_weight"), output=qr_q)                       # qr -> e4m3
    wq_b_part = nt((T, NQ), float32, "wq_b_part")                                                  # this GPU's heads
    mpk.gemm_fp8_tile_layer(input=qr_q, weight=a("wq_b_weight"), weight_scales=a("wq_b_scales"), output=wq_b_part,
                            weights_after=x_q)       # its weight loads start after x_q's first task (the start's HBM)
    pos, freqs = a("positions"), a("freqs_cis")
    wkv_part = nt((T, D), float32, "wkv_part")
    mpk.gemm_fp8_tile_layer(input=x_q, weight=a("wkv_weight"), weight_scales=a("wkv_scales"), output=wkv_part)
    mpk.kv_post_layer(input=wkv_part, gamma=a("kv_norm_weight"), positions=pos, freqs=freqs, output=a("window_cache"),
                      window_loc=a("window_loc"))
    cx = {}
    mega_dsm = mega_dsm_enabled()
    kv_pages = "dsm_compress_pages" if mega_dsm else "compress_pages"
    # (C4) DSV41_CKV_FUSED=1: the compressor task writes the compressed KV row
    # from its own bf16 norm values (RoPE + fp4 quant, same arithmetic and bytes
    # as ckv_post), and ckv_post only waits for the compressor's counter and
    # releases its per-token counter. Flags default off; graph nodes, counters and
    # the schedule are unchanged.
    ckv_fused = full and os.environ.get("DSV41_CKV_FUSED", "1") == "1"
    if full:   # the compressor -> latent -> the compressed KV row and the index K row
        cmp_part, latent = nt((T, w["cmp_weight"].shape[0]), float32, "cmp_part"), nt((T, D), bfloat16, "latent")
        mpk.gemm_tile_layer(input=a("x"), weight=a("cmp_weight"), output=cmp_part)
        mpk.compressor_layer(input=cmp_part, gamma=a("cmp_norm_weight"), positions=pos, output=latent, ratio=ratio,
                             state=a("cmp_state") if ratio == 2 else None, req_slots=a("req_slots") if ratio == 2 else None,
                             state_prev=a("state_prev") if ratio == 2 else None,
                             **({"ckv_freqs": freqs, "ckv_output": a("compress_cache"), "ckv_pages": a(kv_pages)}
                                if ckv_fused else {}))
        mpk.ckv_post_layer(input=latent, positions=pos, freqs=freqs, output=a("compress_cache"), ratio=ratio,
                           pages=a(kv_pages), fused=ckv_fused)
        wk_part = nt((T, 128), float32, "wk_part")
        mpk.gemm_tile_layer(input=latent, weight=a("wk"), output=wk_part)
        mpk.index_k_post_layer(input=wk_part, gamma=a("k_norm_weight"), positions=pos, freqs=freqs, output=a("index_k"),
                               ratio=ratio, pages=a("compress_pages"))
    if full or reindex:   # the indexer: q, weights, scores, top-k (every GPU computes all of it: no reduction)
        iq_part, q_idx = nt((T, 4096), float32, "iq_part"), nt((T, 4096), bfloat16, "q_idx")
        mpk.gemm_fp8_tile_layer(input=qr_q, weight=a("iwq_b_weight"), weight_scales=a("iwq_b_scales"), output=iq_part)
        mpk.indexer_q_layer(input=iq_part, positions=pos, freqs=freqs, output=q_idx)
        wp_part = nt((T, 128), float32, "wp_part")
        mpk.gemm_tile_layer(input=a("x"), weight=a("wproj"), output=wp_part)
        scores = nt((T, w["index_k"].shape[1]), bfloat16, "scores")
        sms = mpk._num_sms()
        # the mask producer's candidate blocks per token (indexer_topk_layer
        # top_blocks); the candidate-packed score (IS_CAND_PACK) packs at most
        # this many 8-position blocks per token and must use the same bound.
        top_blocks = 2048
        mpk.indexer_score_layer(q=q_idx, weights=wp_part, index_k=a("index_k"), positions=pos, output=scores, ratio=ratio,
                                candidates=a("candidates") if reindex else None, pages=a("compress_pages"),
                                chunks=score_chunks(heads, w["index_k"].shape[1], sms), top_blocks=top_blocks)
        # (C3) DSV41_IT_CAND=1: Reindex layers pass the same candidate mask
        # indexer_score read to the top-k, which prunes the -inf positions
        # (candidate-pruned bit-exact top-k; flags default off).
        mpk.indexer_topk_layer(scores=scores, positions=pos, output=a("compress_idx"), ratio=ratio,
                               candidates_out=a("candidates") if csrc else None,
                               candidates=a("candidates") if (reindex and os.environ.get("DSV41_IT_CAND", "1") == "1") else None,
                               top_blocks=top_blocks)
    if compressed:
        cx = {"compress_cache": a("compress_cache"), "compress_idx": a("compress_idx"), "compress_pages": a(kv_pages)}
    # DSV41_SA_FLASHMLA=1: stop before sparse_attn. Host runs FlashMLA + mega fused_rope_wo_a
    # (MXFP8 FlashInfer layout) + mxfp8_ll wo_b; static kernel only keeps projections + hc_coef.
    # Fused codes/scales are NOT mirage oa_q/zq_bytes — do not feed gemm_fp8_tile (FINDINGS 12.62.95).
    producer_quant_requested = os.environ.get("DSV41_WOA_PRODUCER_QUANT", "0") == "1"
    # draft_full_context is explicit MTP ownership (draft_rows/history tables),
    # not a token-count inference: the current baseline draft is T6 as well.
    if producer_quant_requested and not draft_full_context and T not in (1, 5, 6):
        raise ValueError("producer quant supports target T6; unsupported target token count")
    producer_quant = producer_quant_requested and T == 6 and not draft_full_context
    if producer_quant:
        from mirage.mpk.static_megakernel import _flag_int
        if _flag_int("WOA_PRODUCER_QUANT", 0) != 1:
            raise ValueError("producer quant requires -DWOA_PRODUCER_QUANT=1 in DSV41_STATIC_FLAGS")
        if type(mpk) is not StaticMegakernel or (T, heads, mpk.num_gpus) != (6, 8, 8) or \
                w["wo_a_weight"].dtype != torch.uint8 or mega_dsm or draft_full_context or \
                any(os.environ.get(k, "0") != "0" for k in
                    ("DSV41_SA_FLASHMLA", "DSV41_SA_FLASHMLA_OQ", "DSV41_WO_B_LL",
                     "DSV41_WO_B_WARP_MXFP8", "DSV41_WO_A_MX_EPILOGUE", "DSV41_WO_B_NOP",
                     "DSV41_SHARE_MODULES", "DSV41_X_FLAG")):
            raise ValueError("producer quant requires native T6 TP8 checkpoint FP8 wo_a and fused wo_b")
        mpk.max_bufs = getattr(mpk, "max_bufs", MAX_BUFS) + 1
    SA_FLASHMLA_OQ = os.environ.get("DSV41_SA_FLASHMLA_OQ", "0") != "0"
    SA_FLASHMLA = os.environ.get("DSV41_SA_FLASHMLA", "0") != "0" or SA_FLASHMLA_OQ
    # DSV41_WO_B_LL=1 (B=1, TP8): no static wo_b / in-kernel attn post. Host runs
    if mega_dsm:
        if SA_FLASHMLA or heads != 8 or w["wo_a_weight"].dtype != torch.bfloat16:
            raise ValueError("DSV41_SA_MEGA_DSM requires internal attention and the 8-head BF16 wo_a path")
        mpk.max_bufs = getattr(mpk, "max_bufs", MAX_BUFS) + (3 if compressed else 1)
        cx["window_lengths"] = a("window_lengths")
        if compressed:
            cx["compress_lengths"] = a("compress_lengths")
    # FlashInfer mxfp8_ll on summed wo_a_part (or SA_FLASHMLA fused MXFP8), then AR+mHC.
    # SA_FLASHMLA_OQ keeps mirage wo_a/wo_b in attn_tail — do not force WO_B_LL.
    WO_B_LL = (os.environ.get("DSV41_WO_B_LL", "0") != "0" or SA_FLASHMLA) and not SA_FLASHMLA_OQ
    if draft_full_context and SA_FLASHMLA:
        raise ValueError("draft full context requires internal sparse attention")
    if not SA_FLASHMLA:
        # wo_a dtype follows the loaded weight (checkpoint e4m3 by default; DSV41_WO_A_BF16=1 -> bf16).
        # bf16: o stays bf16, gemm_tile. e4m3: sparse_attn writes oa-style o_q, gemm_fp8_tile (groups=G).
        wo_a_bf16 = w["wo_a_weight"].dtype == torch.bfloat16 and G == 1
        if draft_full_context:
            cx.update(draft_rows=a("draft_rows"), draft_history_len=a("draft_history_len"))
        o_q = nt((T, NQ), bfloat16 if wo_a_bf16 else uint8, "o_q")
        mpk.sparse_attn_layer(q=wq_b_part, window_cache=a("window_cache"), positions=pos, freqs=freqs, attn_sink=a("attn_sink"),
                              output=o_q, window_rows=a("window_rows"), output_bf16=wo_a_bf16, **cx)   # q from wq_b's K parts (its RoPE done there)
        wo_a_mx = mega_dsm or os.environ.get("DSV41_WO_A_MX_EPILOGUE", "0") == "1"
        if wo_a_mx:
            assert (T == 1 or (os.environ.get("DSV41_MXA_TANY", "0") == "1" and T <= 16)) and heads == 8 and wo_a_bf16 and not WO_B_LL
            if not mega_dsm:
                mpk.max_bufs = getattr(mpk, "max_bufs", MAX_BUFS) + 1
        wo_a_part = nt((T, G * OL), uint8 if wo_a_mx or producer_quant else float32, "wo_a_part")
        if wo_a_bf16:
            rope_in_woa = not mega_dsm and os.environ.get("DSV41_WOA_INVERSE_ROPE", "0") == "1"
            assert not rope_in_woa or wo_a_mx
            mpk.gemm_tile_layer(input=o_q, weight=a("wo_a_weight"), output=wo_a_part,
                                output_mxfp8=wo_a_mx, input_polled=rope_in_woa,
                                inverse_rope=(pos, freqs) if rope_in_woa else None, staged_rotated=mega_dsm)
        else:
            mpk.gemm_fp8_tile_layer(input=o_q, weight=a("wo_a_weight"), weight_scales=a("wo_a_scales"), output=wo_a_part, groups=G, producer_quant=producer_quant)
    if WO_B_LL or SA_FLASHMLA_OQ:
        if "streams" not in w or "h_comb" in w:
            raise ValueError("DSV41_WO_B_LL/OQ: needs mHC streams path without h_comb stats-only mode")
        mb = getattr(mpk, "max_bufs", 24)
        mpk.max_bufs = 64
        mix = mpk.new_tensor(dims=(T, 128), dtype=float32, name="hc_mix")
        mpk.gemm_tile_layer(input=a("streams"), weight=a("hc_fn_w"), output=mix)
        coef = mpk.new_tensor(dims=(T, 32), dtype=float32, name="hc_coef")
        mpk.hc_coef_layer(mix=mix, residual=a("streams"), hc_small=a("hc_small"), h_pre=a("h_pre"), output=coef)
        mpk.max_bufs = max(mb, len(mpk._bufs))
        w.setdefault("partial", torch.zeros(T, HID, dtype=torch.bfloat16, device=w["x"].device))
        w.setdefault("x_out", torch.zeros(T, HID, dtype=torch.bfloat16, device=w["x"].device))
        w.setdefault("streams_out", torch.zeros(T, 4 * HID, dtype=torch.bfloat16, device=w["x"].device))
    else:
        # fused only when each of wo_b's 4 K parts (hand_grids) is at most half the ring's stages (T <= 16: 5, 32: 4, 64: 3):
        # TP4 (K 2048) at T <= 32, not TP2 / TP1
        warp_mxfp8 = (os.environ.get("DSV41_WO_B_WARP_MXFP8", "0") == "1" and
                      T == 1 and G * OL == 1024 and mpk.num_gpus == 8 and
                      "streams" in w and "h_comb" not in w and
                      os.environ.get("DSV41_NO_ATTN_POST", "0") == "0" and
                      os.environ.get("DSV41_ATTN_HOP_EPILOGUE", "0") == "1")
        if warp_mxfp8:
            # Separate quant output plus two pointer-backed weight tensors.
            mpk.max_bufs = getattr(mpk, "max_bufs", MAX_BUFS) + 3
        fused = not producer_quant and not wo_a_mx and not warp_mxfp8 and variant in OA_Q_FUSED_IN and G * OL // 4 // 256 <= ring_stages(T) // 2
        if wo_a_mx or producer_quant:
            oa_q = wo_a_part
        elif fused:   # wo_b's tasks quantize wo_a's K parts themselves (gemm_fp8_tile.cuh fp8_fused_act): no oa_q hop
            oa_q = wo_a_part
            # x_q still lands in "oa_q" (act_quant's layout; build returns it with the node buffers): wo_b's row block 0 copies it
            w.setdefault("oa_q", torch.zeros(zq_bytes(T, G * OL), dtype=torch.uint8, device=w["x"].device))
        else:
            oa_q = nt((T, G * OL), uint8, "oa_q")
            mpk.act_quant_layer(input=wo_a_part, output=oa_q)
        # DSV41_WO_B_NOP=1 (B26b ceiling): no wo_b GEMM; host-bound zero wo_b_part + EXTERNAL sum_store.
        # Correctness off; measures FUSE wall without wo_b MMA vs A=3.69.
        _wob_nop = os.environ.get("DSV41_WO_B_NOP", "0") != "0"
        in_kernel_post = "streams" in w and "h_comb" not in w and os.environ.get("DSV41_NO_ATTN_POST", "0") == "0"
        # (13.ar.602) DSV41_WOB_EPI_PUBLISH=1: the T=6 native verify chain's wo_b publishes
        # the mailbox from its last K split's epilogue (the hop's 12.62.112 path, sum_store's
        # bits) instead of a sum_store send node after the GEMM: the partials reach the peers'
        # mailboxes at each tile's end, and hc_post_combine's land finds them ~2-3 us sooner.
        # Default off; the T=1 hop gate is unchanged.
        publish = ((os.environ.get("DSV41_ATTN_HOP_EPILOGUE", "0") == "1" and
                    in_kernel_post and not _wob_nop and T == 1 and mpk.num_gpus == 8) or
                   (os.environ.get("DSV41_WOB_EPI_PUBLISH", "0") == "1" and
                    in_kernel_post and not _wob_nop and T == 6 and mpk.num_gpus == 8))
        fp32_publish = publish and os.environ.get("DSV41_ATTN_FP32_MAILBOX", "0") == "1"
        if fp32_publish and (not warp_mxfp8 or os.environ.get("DSV41_WOB_CLUSTER") != "2"):
            raise ValueError("FP32 attention mailbox requires native four-split wo_b")
        sent = nt((mpk.num_gpus * T, HID), float32 if fp32_publish else bfloat16, "y_sent") if publish else None
        if _wob_nop:
            w["wo_b_part"] = torch.zeros(T, HID, dtype=torch.float32, device=w["x"].device)
            wo_b_part = a("wo_b_part")
        else:
            wo_b_part = sent if publish else nt((T, HID), float32, "wo_b_part")
            if warp_mxfp8:
                if "wo_b_warp_weight" not in w:
                    k = G * OL
                    # Mega/muLLM fragment layout: [N/16, K/64, lane, 32 bytes].
                    raw = w["wo_b_weight"].contiguous()
                    w["wo_b_warp_weight"] = (raw.view(HID // 16, 2, 8, k // 64, 2, 4, 2, 4)
                                             .permute(0, 3, 2, 5, 4, 1, 6, 7).contiguous().view(HID, k))
                weight = a("wo_b_warp_weight")
            else:
                weight = a("wo_b_weight")
            mpk.gemm_fp8_tile_layer(input=oa_q, weight=weight, weight_scales=a("wo_b_scales"), output=wo_b_part,
                                    tap=a("oa_q") if fused else None, publish=publish, warp_mxfp8=warp_mxfp8)
        if "streams" in w and "h_comb" not in w:
            if in_kernel_post:
                if not publish:
                    sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")
                    mpk.sum_store_layer(input=wo_b_part, output=None, sent=sent, external=_wob_nop)
                mpk.dsv41_mhc_nodes(a, w, sent,
                                    cluster=publish and os.environ.get("DSV41_ATTN_HCP_CLUSTER", "0") == "1",
                                    shard_mix=shard_mix)
            else:
                # the graph tensor (`nt`, what sum_store_layer's _dtypes/plan need) and the torch tensor the host binds
                # a `tensor` buf_slot to, under the same name (like `y` / its `w` entry).
                partial_dt = nt((T, HID), bfloat16, "partial")
                w["partial"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=w["x"].device)
                mpk.sum_store_layer(input=wo_b_part, output=None, partial=partial_dt)
                # DSV41_E2E_HOP: the mHC post runs outside the kernel (sgl-nvidia-mega's AllReduceMHC reads the exchange
                # partial and hc_coef). Keep only the coefficients; the in-kernel post (and its x_out/streams_out) is
                # skipped. (Not dsv41_mhc_stats_nodes: it needs h_post/h_comb in w, which would then enable the later
                # "only coefficients" branch and add the stats twice.)
                mb = getattr(mpk, "max_bufs", 24)
                mpk.max_bufs = 64
                mix = mpk.new_tensor(dims=(T, 128), dtype=float32, name="hc_mix")
                mpk.gemm_tile_layer(input=a("streams"), weight=a("hc_fn_w"), output=mix)
                coef = mpk.new_tensor(dims=(T, 32), dtype=float32, name="hc_coef")
                mpk.hc_coef_layer(mix=mix, residual=a("streams"), hc_small=a("hc_small"), h_pre=a("h_pre"), output=coef)
                mpk.max_bufs = max(mb, len(mpk._bufs))
        elif mpk.num_gpus > 1:   # y = the GPUs' parts added (sum_store's tasks send theirs to every GPU, then add)
            sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")
            mpk.sum_store_layer(input=wo_b_part, output=a("y"), sent=sent)                             # y on every GPU
        else:
            mpk.sum_store_layer(input=wo_b_part, output=a("y"))                                        # this GPU's y
    if "h_comb" in w:      # only mHC's coefficients beside the sublayer (the framework runs the all-reduce and the post)
        mpk.dsv41_mhc_stats_nodes(a, w)
    if "eg_wkv" in w:      # (11-20, DSV41_ENGRAM=2) the next layer's Engram kv, gathered into eg_kv for the MoE kernel's gate
        from deepseek_v4_1_moe.demo import engram_kv_nodes
        mb = mpk.max_bufs
        mpk.max_bufs = 64   # (until the slots are known, below)
        engram_kv_nodes(mpk, a, w)
        mpk.max_bufs = max(mb, len(mpk._bufs))





def build_attn_tail_graph(mpk, w: dict, heads: int):
    """External o_q (host FlashMLA bf16 [T,H*D]) -> wo_a -> wo_b -> AR+mHC.

    Replaces sparse_attn inside the static attn without FlashInfer MXFP8 (FINDINGS 12.62.105).
    """
    from mirage.mpk.static_megakernel import float32, bfloat16, uint8, zq_bytes
    mpk.poll_ns = int(os.environ.get("DSV41_POLL_NS", "0"))
    mpk.max_bufs = 64
    t = {}
    def a(k):
        if k in t:
            return t[k]
        t[k] = mpk.attach_input(torch_tensor=w[k], name=k)
        return t[k]
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    G = heads // 8
    NQ = heads * D
    # OL is module const 1024 (o_lora_rank), not HID//G
    assert "o_q" in w and w["o_q"].dtype == torch.bfloat16
    o_q = a("o_q")
    wo_a_part = nt((T, G * OL), float32, "wo_a_part")
    if w["wo_a_weight"].dtype == torch.bfloat16:
        assert G == 1
        mpk.gemm_tile_layer(input=o_q, weight=a("wo_a_weight"), output=wo_a_part)
    else:
        # (13.ar.501) the shipped wo_a arithmetic: o quantized to e4m3 by the kernel's own
        # act_quant, then the fp8 wo_a -- the nodes the shipped layer runs after its attention
        oa_in = nt((T, NQ), uint8, "oa_in")
        mpk.act_quant_layer(input=o_q, output=oa_in)
        mpk.gemm_fp8_tile_layer(input=oa_in, weight=a("wo_a_weight"), weight_scales=a("wo_a_scales"),
                                output=wo_a_part, groups=G)
    fused = True
    if fused:
        oa_q = wo_a_part
        w.setdefault("oa_q", torch.zeros(zq_bytes(T, G * OL), dtype=torch.uint8, device=w["o_q"].device))
    else:
        oa_q = nt((T, G * OL), uint8, "oa_q")
        mpk.act_quant_layer(input=wo_a_part, output=oa_q)
    wo_b_part = nt((T, HID), float32, "wo_b_part")
    mpk.gemm_fp8_tile_layer(input=oa_q, weight=a("wo_b_weight"), weight_scales=a("wo_b_scales"),
                            output=wo_b_part, tap=a("oa_q") if fused else None)
    sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")
    mpk.sum_store_layer(input=wo_b_part, output=None, sent=sent, external=False)
    mpk.dsv41_mhc_nodes(a, w, sent)


def build_attn_tail(ws: list, heads: int, out: str, extra_flags: list = None, device: int = 0,
                    num_gpus: int = None, rank: int = None, exchange_pool=None, profile: bool = False):
    """Compile attn_tail megakernel (external o_q -> wo_a -> wo_b -> mHC)."""
    from mirage.mpk import compiler, plan_gen
    from mirage.mpk.static_megakernel import ring_stages
    gpus, w = num_gpus or len(ws), ws[0]
    sms = torch.cuda.get_device_properties(0).multi_processor_count - int(
        os.environ.get("STATIC_FREE_SMS_ATTN", 0))
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    build_attn_tail_graph(mpk, w, heads)
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: (compiler.tname(mpk, n.outputs[0]) if n.outputs else n.name) for n in nodes}
    G = heads // 8
    wap = min(4, max(2, heads * D // 2048))
    grids = {}
    for n in nodes:
        nm = names[n.graph_idx]
        if n.name == "sum_store":
            grids[n.graph_idx] = (HID // 128, 1, 1)
        elif n.name == "hc_coef":
            grids[n.graph_idx] = (T, 1, 1)
        elif n.name == "hc_post_combine":
            # DSV41_HC_ONE_TASK=1 (default off): the fallback post's grid (1, T, 1), one task per token (hc_post_combine_layer)
            grids[n.graph_idx] = (1 if (os.environ.get("DSV41_HC_ONE_TASK", "0") == "1"
                                        and not compiler.in_cluster_pairs(n))
                                  else int(os.environ.get("HC_PARTS", 4)), T, 1)
        elif nm == "wo_a_part":
            grids[n.graph_idx] = (G * OL // 128, wap, 1)
        elif nm == "hc_mix":
            grids[n.graph_idx] = (1, 32, 1)
        elif nm == "wo_b_part":
            # The external-OQ tail uses its own tensor maps and K split.
            grids[n.graph_idx] = (HID // 128, min(4, max(2, G * OL // 512)), 1)
        else:
            grids[n.graph_idx] = tuple(n.grid)
    p = plan_gen.round_robin_plan(mpk, grids)
    from mirage.mpk.static_megakernel import _flag_int
    if _flag_int("IS_FUSED_TOPK", 0) and (os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
            or any(f.startswith("-DIT_TMEM=") and f != "-DIT_TMEM=0" for f in (extra_flags or []))):
        raise ValueError("IS_FUSED_TOPK cannot satisfy IT_TMEM topk-only queues; disable IT_TMEM explicitly")
    # Private IT_TMEM contract: validate the final plan, not just hand_plan.
    _tm_flags = [f for f in (extra_flags or []) if f.startswith("-DIT_TMEM=")]
    _tm_requested = os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
    topk_nodes = {node.graph_idx for node in compiler.graph_nodes(mpk) if node.name == "indexer_topk"}
    if topk_nodes and (_tm_requested or any(f != "-DIT_TMEM=0" for f in _tm_flags)):
        if "-DIT_TMEM=1" not in (extra_flags or []) or "-DIT_TMEM_TOPK_ONLY_QUEUES=1" not in (extra_flags or []):
            raise ValueError("IT_TMEM requires both build flags and a checked final plan")
        bad = [(gpu, sm, len(lst)) for gpu, lists in enumerate(p["lists"]) for sm, lst in enumerate(lists)
               if any(tk[0] in topk_nodes for tk in lst) and len(lst) != 1]
        if bad:
            raise ValueError(f"IT_TMEM requires topk-only CTA queues; unsupported plan {bad}")
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    nb = any("STATIC_NO_START_BARRIER" in f for f in (extra_flags or []))

    def given(n):
        if n.info["out_buffer"] is None or n.info["exchange"]:
            return False
        fill = n.info["out_buffer"](n)
        if nb and fill[1] >= 0 and not fill[2]:
            return False
        return True

    bufs = []
    for wg in ws:
        bg = {}
        for n in nodes:
            if not n.outputs or n.info.get("out_buffer") is None:
                continue
            nm = compiler.tname(mpk, n.outputs[0])
            if given(n):
                bg[nm] = torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8,
                                     device=wg["o_q"].device)
            # (13.ar.602) the epilogue-publish path's K-part slots scratch keeps the
            # legacy wo_b_part name and bits (host.cuh binds scratch slots to a given
            # tensor of the same name), so the dump tree still covers it byte-exactly.
            if n.name == "gemm_fp8_tile" and n.info.get("publish_split_k") and not n.info.get("producer_quant"):
                bg["wo_b_part"] = torch.zeros(n.grid[1] * T * HID * 4, dtype=torch.uint8,
                                              device=wg["o_q"].device)
        bufs.append(bg)

    sk = mpk.compile_static(
        paths, gpu_tensors=[{**bg, **wg} for wg, bg in zip(ws, bufs)],
        out_dir=os.path.join(out, "build"), extra_flags=extra_flags, profile=profile,
        device=device,
        **({} if rank is None else {"rank": rank,
                                    "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    for wg in ws:
        torch.cuda.synchronize(wg["o_q"].device)
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)


def build_attn_post_graph(mpk, w: dict):
    """B24: in-kernel AR + mHC after host mxfp8_ll. wo_b_part is a graph input
    (host fills fp32 [T,HID]); sum_store(external) does TP AR into y_sent, then mHC.
    EXTERNAL is flagged by buf_slots[1]; params stay [N] so y_sent is a real output.
    """
    from mirage.mpk.static_megakernel import float32, bfloat16
    mpk.poll_ns = int(os.environ.get("DSV41_POLL_NS", "0"))
    mpk.max_bufs = 64
    t = {}
    def a(k):
        if k in t:
            return t[k]
        t[k] = mpk.attach_input(torch_tensor=w[k], name=k)
        return t[k]
    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    assert "wo_b_part" in w
    sent = nt((mpk.num_gpus * T, HID), bfloat16, "y_sent")
    mpk.sum_store_layer(input=a("wo_b_part"), output=None, sent=sent, external=True)
    mpk.dsv41_mhc_nodes(a, w, sent)


def build_attn_post(ws: list, out: str, extra_flags: list = None, device: int = 0,
                    num_gpus: int = None, rank: int = None, exchange_pool=None, profile: bool = False):
    """Compile attn_post megakernel (external wo_b_part -> sum_store AR -> mHC)."""
    from mirage.mpk import compiler, plan_gen
    gpus, w = num_gpus or len(ws), ws[0]
    sms = torch.cuda.get_device_properties(0).multi_processor_count - int(
        os.environ.get("STATIC_FREE_SMS_ATTN", 0))
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    build_attn_post_graph(mpk, w)
    nodes = compiler.graph_nodes(mpk)
    grids = {}
    for n in nodes:
        if n.name == "sum_store":
            grids[n.graph_idx] = (HID // 128, 1, 1)
        elif n.name == "hc_coef":
            grids[n.graph_idx] = (T, 1, 1)
        elif n.name == "hc_post_combine":
            # DSV41_HC_ONE_TASK=1 (default off): the fallback post's grid (1, T, 1), one task per token (hc_post_combine_layer)
            grids[n.graph_idx] = (1 if (os.environ.get("DSV41_HC_ONE_TASK", "0") == "1"
                                        and not compiler.in_cluster_pairs(n))
                                  else int(os.environ.get("HC_PARTS", 4)), T, 1)
        elif n.name == "gemm_tile":
            grids[n.graph_idx] = (1, 32, 1)
        else:
            grids[n.graph_idx] = tuple(n.grid)
    p = plan_gen.round_robin_plan(mpk, grids)
    from mirage.mpk.static_megakernel import _flag_int
    if _flag_int("IS_FUSED_TOPK", 0) and (os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
            or any(f.startswith("-DIT_TMEM=") and f != "-DIT_TMEM=0" for f in (extra_flags or []))):
        raise ValueError("IS_FUSED_TOPK cannot satisfy IT_TMEM topk-only queues; disable IT_TMEM explicitly")
    # Private IT_TMEM contract: validate the final plan, not just hand_plan.
    _tm_flags = [f for f in (extra_flags or []) if f.startswith("-DIT_TMEM=")]
    _tm_requested = os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
    topk_nodes = {node.graph_idx for node in compiler.graph_nodes(mpk) if node.name == "indexer_topk"}
    if topk_nodes and (_tm_requested or any(f != "-DIT_TMEM=0" for f in _tm_flags)):
        if "-DIT_TMEM=1" not in (extra_flags or []) or "-DIT_TMEM_TOPK_ONLY_QUEUES=1" not in (extra_flags or []):
            raise ValueError("IT_TMEM requires both build flags and a checked final plan")
        bad = [(gpu, sm, len(lst)) for gpu, lists in enumerate(p["lists"]) for sm, lst in enumerate(lists)
               if any(tk[0] in topk_nodes for tk in lst) and len(lst) != 1]
        if bad:
            raise ValueError(f"IT_TMEM requires topk-only CTA queues; unsupported plan {bad}")
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    nb = any("STATIC_NO_START_BARRIER" in f for f in (extra_flags or []))

    def given(n):
        if n.info["out_buffer"] is None or n.info["exchange"]:
            return False
        fill = n.info["out_buffer"](n)
        if nb and fill[1] >= 0 and not fill[2]:
            return False
        return True

    bufs = []
    for wg in ws:
        bg = {}
        for n in nodes:
            if not n.outputs or n.info.get("out_buffer") is None:
                continue
            nm = compiler.tname(mpk, n.outputs[0])
            if given(n):
                bg[nm] = torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8,
                                     device=wg["x"].device)
        bufs.append(bg)

    sk = mpk.compile_static(
        paths, gpu_tensors=[{**bg, **wg} for wg, bg in zip(ws, bufs)],
        out_dir=os.path.join(out, "build"), extra_flags=extra_flags, profile=profile,
        device=device,
        **({} if rank is None else {"rank": rank,
                                    "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    for wg in ws:
        torch.cuda.synchronize(wg["x"].device)
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)



def score_chunks(heads: int, cap: int, sms: int) -> int:
    """indexer_score's tasks a token: chunks of 256 x the fewest halves that fit its tasks in one round on the SMs without a
    sparse_attn task (H < 64: a task per pair) or an indexer_topk task. TP4 at 4096 positions: 2 halves, 9 chunks, 72 tasks on
    100 SMs, instead of 136 in 2 rounds; full_r2 there: 9 chunks of 256."""
    ov = os.environ.get("INDEXER_CHUNKS")   # (13.ar.101) measurement: force the task count a token
    if ov:
        # the kernel's is_ch requires NCH == ceil((cap/256) / ceil((cap/256)/NCH)); a wrong value trips its
        # static_assert at build time, so this does not need its own check
        return int(ov)
    ch, free = cap // 256, sms - T * max(1, heads // 16) * (1 + NC // 128 if heads < 64 else 1) - T
    n = -(-ch // -(-T * ch // free)) if free > 0 else ch
    # T > 8 (11-21): fewer free SMs a token, so larger chunks: at most 2048 positions a task (8 halves; its index K in shared
    # memory: 68 B a position, 2048 -> 148 KB of the 227)
    return max(n, -(-ch // 8)) if T > 8 else n


# the hand plan's grids, by output tensor name
def hand_grids(heads: int, cap: int, cmp_rows: int = 0) -> dict:
    G = heads // 8
    wkvp = int(os.environ.get("WKV_PARTS", 2))   # wkv's K parts (C7a WKV_PARTS=4, measurement 11-18)
    if not cmp_rows and os.environ.get("WKV_PARTS_NOCMP"):   # (C7c, 11-18) on the layers without a compressor only
        wkvp = int(os.environ["WKV_PARTS_NOCMP"])
    # wo_a's K is heads D, wo_b's G OL (TP4: 8192 / 2048, TP8: 4096 / 1024): 512 columns a K part keeps 4 parts at TP4 and 2 at
    # TP8, which is also the fused path's limit (RING_STAGES / 2 stages a task at T = 8)
    legacy_eight = os.environ.get("DSV41_WOA_INVERSE_ROPE", "0") == "1"
    wap = 8 if mega_dsm_enabled() or legacy_eight else min(4, max(2, heads * D // 2048))
    # WO_B_PARTS: force K-part count (B26: 1 = full K=1024/task on TP8, fewer critical-SM waves)
    wbp = int(os.environ["WO_B_PARTS"]) if os.environ.get("WO_B_PARTS") else min(4, max(2, G * OL // 512))
    from mirage.mpk.static_megakernel import _flag_int
    it_ctas = _flag_int("IT_CTAS", 1)
    return {"x_q": (T, 2, 1), "wq_a_part": (QL // 128, 4, 1), "qr_q": (T, 1, 1), "wq_b_part": (heads * D // 128, 1, 1),
            "wkv_part": (D // 128, wkvp, 1),
            "window_cache": (T, 1, 1), "o_q": (T, max(1, heads // 16), 1),
            "wo_a_part": (G * OL // 128, wap, 1),
            "oa_q": (T, max(1, G * OL // 2048), 1),
            "wo_b_part": (HID // 128, wbp, 1), "y": (HID // 128, 1, 1), "y_sent": (HID // 128, 1, 1), "cmp_part": (max(cmp_rows, 128) // 128, 4, 1), "latent": (T, 1, 1),
            "compress_cache": (T, 1, 1), "wk_part": (1, 1, 1), "index_k": (T, 1, 1), "iq_part": (4096 // 128, 1, 1),
            "q_idx": (T, 1, 1), "wp_part": (1, 4, 1), "compress_idx": (T, it_ctas, 1)}


# the nodes before sparse_attn, in the order the hand plan deals them (a topological order: the window's kv chain and the
# compressor's before wq_b and the indexer, which wait for q_norm)
BEFORE = ["x_q", "wq_a_part", "wkv_part", "cmp_part", "wp_part", "qr_q", "window_cache", "latent", "compress_cache", "wk_part",
          "index_k", "iq_part", "wq_b_part", "q_idx", "scores", "compress_idx"]


def hand_plan(mpk: StaticMegakernel, heads: int, cap: int, cmp_rows: int, sms: int) -> dict:
    """sparse_attn's tasks first, one on each of SMs 0..; the nodes before it dealt round robin over the other SMs in the order
    BEFORE; the nodes after it round robin over all SMs from the first SM without a sparse_attn task (wo_a's tasks not behind
    sparse_attn's: their weights load while it runs). The grids: hand_grids (wo_a in about 64 tasks, at least 2 K parts: TP4 4,
    so that a task's 1024 K of weights fit its ring before o_q is there; x's act_quant in 2 column slices per token). The same
    lists on every GPU (sum_store_layer with num_gpus > 1 needs that)."""
    nodes = compiler.graph_nodes(mpk)
    _no_post = os.environ.get("DSV41_NO_ATTN_POST", "0") != "0"
    bad = [(n.name, len(n.inputs), len(n.outputs), [compiler.tname(mpk, t) for t in n.inputs]) for n in nodes
           if not n.outputs and not (_no_post and n.name == "sum_store")]
    if bad:
        raise ValueError(f"hand_plan: nodes with no outputs: {bad}")
    # DSV41_NO_ATTN_POST: the local-only sum_store has no graph output; it reuses y_sent's grid (same shape).
    names = {n.graph_idx: (compiler.tname(mpk, n.outputs[0]) if n.outputs else "y_sent") for n in nodes}
    grid = hand_grids(heads, cap, cmp_rows)
    _sa_node = next((n for n in nodes if n.name == "sparse_attn"), None)
    if _sa_node is not None:
        grid["o_q"] = _sa_node.grid   # (T, heads / 16, 1 or a task per pair: the layer's)
    grid["scores"] = next((n.grid for n in nodes if n.name == "indexer_score"), None)   # (T, score_chunks: the layer's)
    _itk = next((n for n in nodes if n.name == "indexer_topk"), None)
    if _itk is not None:
        grid["compress_idx"] = _itk.grid   # (T, IT_CTAS, 1)
    grid.update({names[n.graph_idx]: n.grid for n in nodes if n.name in ("hc_coef", "hc_post_combine")})
    grid["hc_mix"] = (1, 32, 1)   # the mixes as a gemm_tile: K 20480 in 32 parts of 5 K tiles
    egn = ("eg_q", "eg_part", "eg_kv")   # (11-20, DSV41_ENGRAM=2) Engram's kv nodes (moe_demo.engram_kv_nodes)
    if "eg_part" in names.values():
        from deepseek_v4_1_moe.demo import EG_KP, EG_SEND
        egw = next(n.inputs[1].dim(0) for n in nodes if names[n.graph_idx] == "eg_part")
        grid.update({"eg_q": (T, 1, 1), "eg_part": (egw // 128, EG_KP, 1), "eg_kv": (EG_SEND, 1, 1)})
        if "eg_emb" in names.values():   # (DSV41_EG_ROWS=1) the table lookup (engram_rows: its output eg_emb)
            grid["eg_emb"] = (T, 1, 1)
    rows = [(idx, (x, 0, 0)) for idx, name in names.items() if name == "eg_emb" for x in range(T)]
    # GRID_OVERRIDE ("wq_a_part=10,8;wkv_part=4,4"): a measurement knob, one node's grid per entry, by tensor name; the lists
    # below are built from the grids, so an override moves the tasks too. compile_plan still checks them (candidate_grids)
    for spec in filter(None, os.environ.get("GRID_OVERRIDE", "").split(";")):
        node_name, dims = spec.split("=")
        d3 = [int(d) for d in dims.split(",")]
        grid[node_name] = tuple(d3 + [1] * (3 - len(d3)))
    publishers = {n.graph_idx for n in nodes if n.info.get("publish_split_k") and not n.info.get("producer_quant")}
    grids = {idx: grid["wo_b_part" if idx in publishers else name] for idx, name in names.items()}
    for node in nodes:
        if node.graph_idx in publishers and not node.info["changeable_grid_dims"]:
            grids[node.graph_idx] = node.grid
    # T > 8 (11-21): a node whose tasks of one token run at once along x (the post with the next input, the Engram gate)
    # token by token, so that a token's tasks land on different SMs (as moe_demo.hand_plan)
    conc = {n.graph_idx for n in nodes if n.info.get("concurrent_along_axis") == 0} if T > 8 else set()
    # IT_CTAS>1: indexer_topk CTAs must co-reside (scratch barrier); sort by y so plan deals them as a wave
    conc |= {n.graph_idx for n in nodes if n.info.get("concurrent_along_axis") == 1}
    tasks = [(idx, (x, y, z)) for idx in sorted(grids) for x in range(grids[idx][0]) for y in range(grids[idx][1])
             for z in range(grids[idx][2])]
    _ghost = {n.graph_idx for n in nodes if n.info.get("ghost")}   # no task in this kernel (its buffer is the kernel before's)
    tasks = [tk for tk in tasks if tk[0] not in _ghost]
    tasks = sorted(tasks, key=lambda tk: (tk[0], tk[1][1], tk[1][0], tk[1][2])
                   if tk[0] in conc or tk[0] in publishers else (tk[0],) + tk[1])
    sa = next((idx for idx, name in names.items() if name == "o_q"), None)
    if sa is None:
        # DSV41_SA_FLASHMLA: no sparse_attn; round-robin the projection + hc_coef graph.
        from mirage.mpk import plan_gen
        return plan_gen.round_robin_plan(mpk, grids)
    own = [tk for tk in tasks if tk[0] == sa]
    before = sorted((tk for tk in tasks if tk[0] < sa), key=lambda tk: BEFORE.index(names[tk[0]]))
    mix = [tk for tk in tasks if names[tk[0]] == "hc_mix"]
    coef = [tk for tk in tasks if names[tk[0]] == "hc_coef"]
    egt = [tk for name in egn for tk in tasks if names[tk[0]] == name]   # (in the order act_quant, GEMM, sends)
    tasks = [tk for tk in tasks if tk not in rows]
    after = [tk for tk in tasks if tk[0] > sa and tk not in mix and tk not in coef and tk not in egt]
    n = len(own)
    # more than 8 score chunks a token (above 2048 compressed positions): indexer_topk's tasks (one per token) next, each first
    # on an SM of its own, so that its dry pass (the first fetch of its code) runs while the scores are computed
    topk_first = cap > 2048
    first = [tk for tk in before if topk_first and names[tk[0]] == "compress_idx"]
    before = [tk for tk in before if tk not in first]
    m = n + len(first)
    if T > 8 and m >= sms:   # (11-21: sparse_attn's tasks leave no SM for the nodes before it) round robin with these grids
        from mirage.mpk import plan_gen
        return plan_gen.round_robin_plan(mpk, grids)
    lists = [[own[sm]] if sm < n else [first[sm - n]] if sm < m else before[sm - m::sms - m] for sm in range(sms)]
    # (DSV41_ENGRAM=2) Engram's kv tasks behind the nodes before sparse_attn, round robin over the SMs without a sparse_attn
    # task, ahead of the nodes after it: they run while sparse_attn's inputs and o_q are computed (wo_a / wo_b wait for o_q).
    # DSV41_EG_PLACE=wob: instead just ahead of each SM's first wo_b task (wo_a's weights load first; wo_b waits for oa_q)
    eg_mode = os.environ.get("DSV41_EG_PLACE", "window")
    eg_wob = eg_mode == "wob"
    egq = [tk for tk in egt if names[tk[0]] == "eg_q"]   # (act_quant of the n-gram rows: always early)
    # (H1, 13-2) DSV41_EG_PLACE=window: L13 reuse (n == m == 60, 148 SMs, T == 6) windowed Engram-kv
    # placement, done after the after-chain is placed (see below); other shapes keep the existing modes.
    eg_window = (eg_mode == "window" and egt and m == n and n == 60 and sms == 148 and T == 6)
    # (ar.717 sched2; DSV41_EG_L0_FREE=1, default ON; 0 disables) L0 swa+Engram (n == m == 12, T == 6,
    # 148 SMs, no indexer): use the 32 free high SMs 116..147 (only sum_store) and the early
    # x_q/wq_a/wkv fronts for the Engram kv chain instead of the round-robin that puts 21
    # eg_part behind q_norm/kv_post/wq_b and all eg_kv behind wq_b (SMs 93..115).  Schedule
    # only: same tasks, grids, params, deps and arithmetic.
    eg_l0_free = (os.environ.get("DSV41_EG_L0_FREE", "1") == "1" and eg_mode == "window"
                  and egt and m == n and n == 12 and sms == 148 and T == 6 and not rows)
    if eg_mode in ("sparse", "hybrid") and egt and m == n and n >= 32:
        # H100 EG placement: Engram's kv chain reads only graph tensors; run it at
        # the head of the sparse_attn SMs (which poll wq_b), instead of behind the
        # before-tasks on SMs m...  hybrid: at most one task per sparse SM before
        # sparse_attn, leftovers and sends after the after-chain.
        egk = [tk for tk in egt if names[tk[0]] == "eg_kv"]
        egb = [tk for tk in egt if names[tk[0]] != "eg_kv"]
        front = [[] for _ in range(n)]
        if eg_mode == "hybrid":
            for i, tk in enumerate(egb[:n]):
                front[i].append(tk)
        else:
            for i, tk in enumerate(egb):
                front[i % n].append(tk)
        for sm in range(n):
            lists[sm] = front[sm] + lists[sm]
        if eg_mode == "sparse":
            for i, tk in enumerate(egk):
                lists[i % n].append(tk)
    elif not eg_window and not eg_l0_free:
        for i, tk in enumerate(egq if eg_wob else egt):
            lists[m + i % (sms - m)].append(tk)
    for i, tk in enumerate(rows):   # (DSV41_EG_ROWS=1) the lookup first on its SMs: it waits for nothing, the act_quant polls
        lists[sms - 1 - i].insert(0, tk)   # its rows from every GPU (the last SMs: no sparse_attn task)
    # mHC's coefficients between the nodes before sparse_attn and those after it, on the SMs that wait for o_q anyway
    # (the SMs after wo_a's tasks: they have nothing to do between the nodes before sparse_attn and wo_b)
    nwo = sum(1 for tk in after if names[tk[0]] in ("wo_a_part", "oa_q"))
    # (measurement: HC_SMS = the first SM list of mHC's coefficient tasks instead; 0 = behind sparse_attn's tasks, on their SMs)
    # (HC_SMS=fit, 2026-11-17: when n + nwo + the mHC tasks pass the last SM, the list wraps onto sparse_attn's SMs and hc_coef
    # starts only after o_q, delaying the wo_b tasks behind it (TP2 reuse +4, full_r2 +5 to +6 us in SGLang): start so that
    # the mHC tasks end at the last SM instead, never on sparse_attn's SMs)
    hc = os.environ.get("HC_SMS", "")
    hc_light = hc == "min"
    off = (max(n, min(n + nwo, sms - len(mix) - len(coef))) if hc == "fit"
           else int(hc) if hc and not hc_light else n + nwo)
    if not hc_light:
        for i, tk in enumerate(mix):
            lists[(off + i) % sms].append(tk)
        for i, tk in enumerate(coef):
            lists[(off + len(mix) + i) % sms].append(tk)
    # (measurement: HCP_SMS = the first SM list of hc_post_combine's tasks, behind everything else on those SMs, instead of
    # their place in the round-robin of the nodes after sparse_attn)
    cluster_nodes = {node.graph_idx: node for node in nodes
                     if node.info.get("cluster_rank_axes") or compiler.wo_a_cluster_requested(node)}
    # (13.ar.156, default) min: the 4 CTAs go on the SM lists that hold the fewest tasks once everything else is
    # placed, last on those lists, instead of the round-robin below. Measured: 40 layers, three paired runs, median
    # 2134.7 -> 2067.1 us and mean 2144.9 -> 2077.8, 3 of 3 pairs, bit-exact. A number pins the first SM list instead,
    # 0 restoring the round-robin.
    hcp_env = os.environ.get("HCP_SMS", "min")
    # (rebuild 2026-12-10, 13.ar.268) T > 1: leave hc_post_combine's tasks to the normal round-robin below. A token's
    # four parts are then four consecutive lists (four distinct SMs, the concurrent-group rule) and each list keeps
    # graph order because they are appended. The 13.ar.156 "lightest list" placement is a T = 1 shape (one task a
    # token) and re-deriving it per token put the four parts on lists that wait across nodes (the checker's cycle).
    hcp = [tk for tk in after if names[tk[0]] == "streams_out" and tk[0] not in cluster_nodes] \
        if (hcp_env and T == 1) else []
    cluster_bases = {}
    placed_groups = {}
    # A cluster-8 node cannot have more resident clusters than the device allows (15 on B300: the occupancy API
    # reports it, so 120 CTA lists), whatever the plan's own width is. Confining the clustered nodes to that
    # budget lets the plan carry more lists for the unclustered slots (Mega attention) instead of holding the
    # whole plan at the narrowest slot's ceiling (STATIC_CLUSTER_CTAS overrides the budget for measurement).
    cluster_sms = min(sms, int(os.environ.get("STATIC_CLUSTER_CTAS", 120)))
    a_off, a_mod = (m, sms - m) if os.environ.get("TOPK_SM_EXCL") else (n, sms - n)
    # DSV41_HAND_PLAN_ATTN=1 (default on since 13.ar.651; 0 disables; T=6 verify reuse layers only): use the SMs idle after sparse_attn for
    # the overflow after-sparse tasks instead of queuing them behind wo_a / wo_b on the same SM: wo_b's 80 tasks go
    # to SMs 76..147 (72) plus sparse SMs 0..7; sum_store's 40 tasks go to sparse SMs 8..47; hc_post_combine keeps
    # its round-robin slots (108..131). Only SM-list placement changes; same tasks, same graph order per SM.
    hp_attn = os.environ.get("DSV41_HAND_PLAN_ATTN", "1") == "1"
    # DSV41_HAND_PLAN_S1=1 (default off; audit 18-3, T=6 verify reuse layers): reuse-layer tail/list
    # decoupling. hc_post_combine's 24 tasks (grid (4,6)) leave the 4-task stacks 108..113 (with hc_coef)
    # and the PDL-demoted q_norm-first lists 120..125; they sit on 114..119, 126..131 and the light
    # 2-task lists 132..143 instead (same tasks/order/deps; every token's 4 parts stay on 4 distinct
    # non-sparse SMs; no hc_post on a q_norm-first or sparse-only list).
    hp_s1 = os.environ.get("DSV41_HAND_PLAN_S1", "1") == "1"
    _after_nodes = sorted({idx for idx, _ in after})
    _after_counts = [sum(1 for i2, _ in after if i2 == idx) for idx in _after_nodes]
    _hp_ok = (hp_attn and T == 6 and n == 60 and m == 60 and not hcp
              and not any(node.name == "indexer_score" for node in nodes)
              and _after_counts == [16, 80, 40, 24] and not cluster_nodes)
    for i, tk in enumerate(tk for tk in after if tk not in hcp):
        idx, pos = tk
        if idx in cluster_nodes:
            key, rank = compiler.cluster_group_rank(cluster_nodes[idx], pos)
            if key not in placed_groups:
                # Each node starts at an aligned CTA. Groups of the same node occupy distinct clusters.
                base = cluster_bases.get(idx, ((n + i + 7) // 8) * 8)
                if compiler.wo_a_cluster_requested(cluster_nodes[idx]) and base + 8 > cluster_sms:
                    raise ValueError(f"wo_a group {key} needs eight CTA lists disjoint from attention")
                placed_groups[key] = base % cluster_sms
                cluster_bases[idx] = base + 8
            lists[placed_groups[key] + rank].append(tk)
        elif _hp_ok:
            if i < 16:
                sm = 60 + i
            elif i < 96:
                j = i - 16
                sm = 76 + j if j < 72 else (j - 72)
            elif i < 136:
                sm = 8 + (i - 96)
            else:
                sm = 108 + (i - 136)
                if hp_s1:
                    hx, hy = tk[1][0], tk[1][1]
                    sm = (132 + hy) if hx == 0 else (114 + hy) if hx == 1 else (138 + hy) if hx == 2 else (126 + hy)
            lists[sm].append(tk)
        else:
            # indexer_topk holds its own SM for the whole layer (it waits for every score chunk), so a node placed
            # behind it waits for that hold. TOPK_SM_EXCL keeps the nodes after sparse_attn off its SMs: measured,
            # L20s last gemm_tile was queued behind it and set the layer span at topk_end + 5 us.
            lists[a_off + (i % a_mod)].append(tk)
    if egt and eg_window:
        # (H1, 13-2) L13 Engram-kv placement in the front->wo_b idle windows (only the SM lists change: the same
        # tasks, grids, deps and arithmetic). eg_q (6) goes on SMs 80..85 between wq_a and wo_b; eg_part (75)
        # one each on SMs 72..146, inserted after that SM's front tasks (after hc_mix on 76..79, after hc_coef on
        # 108..113, after eg_q on 80..85) and before its first after-chain task (wo_a/wo_b); eg_kv (25) on the
        # sparse-only SMs 48..59 after sparse_attn (12) and on SMs 60..72 after wo_a (13). Falls back to the
        # old round-robin if this is not the expected reuse layout.
        egk = [tk for tk in egt if names[tk[0]] == "eg_kv"]
        egp = [tk for tk in egt if names[tk[0]] == "eg_part"]
        after_nodes = {idx for idx, _ in after}
        # (ar.717 sched2; DSV41_EG_WINDOW_HC default ON, 0 disables) DSV41_EG_WINDOW_HC=1: insert eg_part before hc_coef
        # (SMs 108..113) instead of after it; deliberately NOT before hc_mix, because on
        # ranks whose hc_mix sits on SMs 80..85 eg_q is behind hc_mix and eg_part before
        # mix would precede its dependency eg_q (a list cycle).  DSV41_EG_WINDOW_KV=1 (default off):
        # move the 13 eg_kv sends appended behind wo_a (SMs 60..72) to sparse SMs 13..25,
        # after sparse_attn and before sum_store (those lists are [SA, sum_store]).
        eg_hc = os.environ.get("DSV41_EG_WINDOW_HC", "1") == "1"
        eg_kv_mv = os.environ.get("DSV41_EG_WINDOW_KV", "0") == "1"
        coef_nodes = {tk[0] for tk in coef}
        egp_hide = (after_nodes | coef_nodes) if eg_hc else after_nodes
        wob = next((idx for idx, name in names.items() if idx in publishers or name == "wo_b_part"), None)
        ok = (_hp_ok and len(egq) == 6 and len(egp) == 75 and len(egk) == 25 and wob is not None)
        # validate the whole layout before mutating any list, then place all tasks
        if ok:
            ok = all(any(t[0] == wob for t in lists[80 + i]) for i in range(6))
        if ok:
            ok = all(any(t[0] in after_nodes for t in lists[72 + i]) for i in range(75))
        kvok = ok and (not eg_kv_mv or all(
            lists[sm] and lists[sm][0][0] == sa and any(t[0] in after_nodes for t in lists[sm])
            for sm in range(13, 26)))
        if ok:
            for i, tk in enumerate(egq):
                sm = 80 + i
                j = next(k for k, t in enumerate(lists[sm]) if t[0] == wob)
                lists[sm].insert(j, tk)
            for i, tk in enumerate(egp):
                sm = 72 + i   # 72..146 (75 SMs)
                j = next(k for k, t in enumerate(lists[sm]) if t[0] in egp_hide)
                lists[sm].insert(j, tk)
            for i, tk in enumerate(egk):
                if eg_kv_mv and kvok and i >= 12:
                    sm = 13 + (i - 12)   # 13..25: [SA, eg_kv, sum_store]
                    j = next(k for k, t in enumerate(lists[sm]) if t[0] in after_nodes)
                    lists[sm].insert(j, tk)
                else:
                    sm = (48 + i) if i < 12 else (60 + (i - 12))   # 48..59 (12), 60..72 (13)
                    lists[sm].append(tk)
        else:
            # unexpected list shape: leave every task on the old non-sparse round-robin
            for i, tk in enumerate(egt):
                lists[m + i % (sms - m)].append(tk)
    if egt and eg_l0_free:
        # (ar.717 sched2; DSV41_EG_L0_FREE=1, default off) L0 swa+Engram window placement.
        # Only the SM lists change: the same 106 Engram tasks, grids, deps and arithmetic.
        # 32 free high SMs 116..147 (only sum_store at this point on all 8 ranks) get:
        #   eg_q 6 at pos0 on 116..121; eg_part 75 keep 54 on 18..71 (after x_q/wq_a/wkv)
        #   plus 21 on 116..136; eg_kv 25 on 116..140 (after local eg_part where present),
        #   all inserted before the SM's first hide/after-chain task (sum_store/hc_mix/coef).
        # SMs 72..92 lose eg_part and 93..115 lose eg_kv; the sparse SMs 0..11, mix 34..65,
        # hc_coef 66..71, hc_post 18..41 and sum_store lists otherwise stay unchanged.
        # Falls back to the old round-robin if the expected L0 layout is not present.
        egk = [tk for tk in egt if names[tk[0]] == "eg_kv"]
        egp = [tk for tk in egt if names[tk[0]] == "eg_part"]
        after_nodes = {idx for idx, _ in after}
        mix_nodes = {tk[0] for tk in mix}
        coef_nodes = {tk[0] for tk in coef}
        ss = next((idx for idx, nm in names.items() if nm == "y_sent"), None)
        hide = after_nodes | mix_nodes | coef_nodes
        ok = (len(egq) == 6 and len(egp) == 75 and len(egk) == 25 and ss is not None
              and _after_counts == [16, 6, 80, 40, 24])
        if ok:
            ok = all(len(lists[sm]) == 1 and lists[sm][0][0] == ss for sm in range(116, 148))
        if ok:
            ok = all(any(t[0] in hide for t in lists[18 + i]) for i in range(54))
        if ok:
            def _ins_before_hide(tk, sm):
                j = next(k for k, t in enumerate(lists[sm]) if t[0] in hide)
                lists[sm].insert(j, tk)
            for i, tk in enumerate(egq):
                _ins_before_hide(tk, 116 + i)              # 116..121, before sum_store
            for i, tk in enumerate(egp):
                sm = (18 + i) if i < 54 else (116 + (i - 54))   # 18..71, 116..136
                _ins_before_hide(tk, sm)
            for i, tk in enumerate(egk):
                _ins_before_hide(tk, 116 + i)              # 116..140
        else:
            for i, tk in enumerate(egq if eg_wob else egt):
                lists[m + i % (sms - m)].append(tk)
    if egt and eg_mode == "hybrid" and m == n and n >= 32:
        egk = [tk for tk in egt if names[tk[0]] == "eg_kv"]
        egb = [tk for tk in egt if names[tk[0]] != "eg_kv"]
        over = egb[n:]
        if over:
            pool = sorted(range(n, sms), key=lambda x: (len(lists[x]), x))
            for i, tk in enumerate(over):
                lists[pool[i % len(pool)]].append(tk)
        for i, tk in enumerate(egk):
            lists[i % n].append(tk)
    if egt and eg_wob:
        wob = next(idx for idx, name in names.items() if idx in publishers or name == "wo_b_part")
        cand = [sm for sm in range(m, sms) if any(t[0] == wob for t in lists[sm])]
        for i, tk in enumerate(tk for tk in egt if tk not in egq):
            sm = cand[i % len(cand)]
            j = next(k for k, t in enumerate(lists[sm]) if t[0] == wob)
            lists[sm].insert(j, tk)
    # (13.ar.156) the lightest lists, for a placement that has to take a slot nobody else needs. Ties break on the SM
    # index; the tasks are appended, so each is the LAST entry of its list and never sits in front of a GEMM.
    # Only the SMs without a sparse_attn task: those lists are one long poll-bound task, light in count and the worst
    # place to put anything behind (measured: placing hc_post_combine there takes attn2 from 27.6 to 42.1 us).
    def _lightest(k):
        order = sorted(range(m, sms), key=lambda x: (len(lists[x]), x))
        return order[k % len(order)]

    # (13.ar.157) insert in graph order. A list's order is the SM's execution order, and graph order is a topological
    # order of the DAG, so appending a node anywhere breaks it: HC_SMS=min appended hc_coef (node 42) behind wo_b (34)
    # and the checker found 6 of 368 tasks in a circle.
    def _place(tk, sm):
        idx = tk[0]
        j = len(lists[sm])
        for k, t in enumerate(lists[sm]):
            if t[0] > idx:
                j = k
                break
        lists[sm].insert(j, tk)

    hcmin = hcp_env == "min"
    for i, tk in enumerate(hcp):
        if hcmin:
            _place(tk, _lightest(i))
        else:
            lists[(int(hcp_env) + i) % sms].append(tk)
    if hc_light:
        for i, tk in enumerate(mix):
            _place(tk, _lightest(len(hcp) + i))
        for i, tk in enumerate(coef):
            _place(tk, _lightest(len(hcp) + len(mix) + i))
    # DSV41_STATIC_INDEXER_ONE_WAVE=1 (off unless set; the driver e2e_decode.py sets it): the indexer score tasks that sit behind another score task of their SM
    # (the second wave: on the default TP8 T = 6 build 26 of the 102, on 26 SMs) move, one each, to the SMs whose list holds
    # only sparse_attn's task, ahead of it, so that every score task runs in one wave and indexer_topk (it waits for all of
    # them) starts about one score task earlier. Only the order on an SM's list changes: the same tasks and positions, inputs
    # and arithmetic, so the outputs are bit-identical. A score task depends on the nodes before sparse_attn only (q_idx,
    # wp_part, index_k, all on the SMs after sparse_attn's), and everything that waits for sparse_attn is behind its score
    # task there, so no wait closes a circle (compile_plan's check_deadlock_free runs as for any plan). sparse_attn's task
    # on these SMs starts about one score task later; its start (the window rows' L2 prefetch, the early window rounds, the
    # dry pass) and its polls of the counters move with it. A layer without an indexer keeps today's lists.
    if os.environ.get("DSV41_STATIC_INDEXER_ONE_WAVE", "0") == "1":
        score = next((n.graph_idx for n in nodes if n.name == "indexer_score"), None)
        if score is not None:
            by_idx = {n.graph_idx: n for n in nodes}
            waiting = [sm for sm in range(sms) if len(lists[sm]) == 1 and lists[sm][0][0] == sa]
            second = []
            for sm, lst in enumerate(lists):
                hit = [k for k, tk in enumerate(lst) if tk[0] == score]
                for k in reversed(hit[1:]):   # the later ones of an SM, in SM order
                    second.append((sm, k))
            # No more tasks move than there are waiting SMs; at a longer context the rest stay on their SM.
            second = second[:len(waiting)]
            moved = [lists[sm].pop(k) for sm, k in second]
            for sm, tk in zip(waiting, moved):
                lists[sm].insert(0, tk)
            # C1 (audit 09-1 / 18-1): finish the indexer one-wave schedule. Only the order of
            # tasks on the SMs' lists changes: the same tasks, grid positions, inputs, params and arithmetic.
            # (a) indexer_q: it sat behind the compressor/ckv_post prefix on its SM; put it at the front of a
            #     sparse-only SM whose sparse_attn task is a compressed split (grid z > 1, task z > 0: it waits
            #     for indexer_topk, which waits for every score chunk, which waits for this q). Such a CTA has
            #     no useful work before top-k, so the delay is free; window splits (z == 0) run from t = 0 and
            #     are not used while a compressed split SM is free. Prefer a split of the same token.
            # (b) indexer_score: move each score task ahead of every task before it on its SM whose node is not
            #     an ancestor of indexer_score in the graph (wq_b, wkv/kv_proj, kv_post, ckv_post, another
            #     token's indexer_q/index_k_post ...), keeping its true ancestors before it (act_quant -> wq_a
            #     -> q_norm -> iwq_b -> indexer_q, wp's gemm_tile, and on full layers cmp_part's gemm_tile ->
            #     compressor -> wk's gemm_tile -> index_k_post). The moved non-ancestors follow the score task in
            #     their relative order; score tasks keep theirs. compile_plan's check_deadlock_free validates
            #     every resulting list (and the ancestors kept before each score task keep every dep edge).
            iq = next((n.graph_idx for n in nodes if n.name == "indexer_q"), None)
            sa_grid = by_idx[sa].grid if sa in by_idx else None
            if iq is not None and sa_grid is not None and sa_grid[2] > 1:
                split_of = lambda tk: tk[1][2] if len(tk[1]) > 2 else 0
                iq_tasks = sorted((tk for lst in lists for tk in lst if tk[0] == iq),
                                  key=lambda tk: (tk[1][0], tk[1][1], tk[1][2]))
                free = [sm for sm in range(sms) if len(lists[sm]) == 1 and lists[sm][0][0] == sa
                        and split_of(lists[sm][0]) > 0]   # compressed, topk-gated splits only
                used = set()
                for tk in iq_tasks:
                    tok = tk[1][0]
                    pick = next((sm for sm in free if sm not in used and lists[sm][0][1][0] == tok), None)
                    if pick is None:
                        pick = next((sm for sm in free if sm not in used), None)
                    if pick is None:
                        break
                    used.add(pick)
                    src = next((sm for sm in range(sms) if tk in lists[sm]), None)
                    if src is not None:
                        lists[src].remove(tk)
                    lists[pick].insert(0, tk)
            if score in by_idx:
                prod = {t.guid: n.graph_idx for n in nodes for t in n.outputs}
                anc, stack = set(), [prod[t.guid] for t in by_idx[score].inputs if t.guid in prod]
                while stack:
                    g = stack.pop()
                    if g in anc or g == score:
                        continue
                    anc.add(g)
                    stack.extend(prod[t.guid] for t in by_idx[g].inputs if t.guid in prod)
                for sm, lst in enumerate(lists):
                    if not any(tk[0] == score for tk in lst):
                        continue
                    cur = list(lst)
                    for tk in [t for t in lst if t[0] == score]:
                        k = cur.index(tk)
                        before = cur[:k]
                        keep = [t for t in before if t[0] in anc or t[0] == score]
                        move = [t for t in before if t[0] not in anc and t[0] != score]
                        cur = keep + [tk] + move + cur[k + 1:]
                    lists[sm] = cur
    # (ar.717 sched2; DSV41_HC_MIX_RANK_SYMMETRIC=1, default off) Index layers: the 32 hc_mix
    # shard tasks are placed cyclically on 4 compressed z>0 single-sparse SMs at list pos0,
    # so after parts_split_over_gpus every rank's 4 tasks land one per SM on the same 4 SMs
    # (hc_coef polls all 32 exchange parts with ld16_poll; previously rank r's mix sat on
    # SMs 76+4r..79+4r behind different front chains, e.g. compressor/index_k_post on r4/r7).
    # SA of a compressed split waits topk, so hc_mix at pos0 does not delay SA.  Run before
    # the prefix move so the two flags compose; same tasks, grids, params, deps, arithmetic.
    if (os.environ.get("DSV41_HC_MIX_RANK_SYMMETRIC", "0") == "1" and T == 6 and n == 60
            and sa is not None and any(nd.name == "indexer_score" for nd in nodes)):
        _mixset = set(mix)
        _free4 = [sm for sm in range(n) if len(lists[sm]) == 1 and lists[sm][0][0] == sa
                  and len(lists[sm][0][1]) > 2 and lists[sm][0][1][2] > 0]
        if len(_free4) >= 4 and len(mix) == 32:
            _base = _free4[:4]
            for lst in lists:
                if any(t in _mixset for t in lst):
                    lst[:] = [t for t in lst if t not in _mixset]
            for i, tk in enumerate(mix):
                lists[_base[i % 4]].insert(0, tk)
    # (ar.717 sched2; DSV41_INDEX_PREFIX_MOVE=1|2, default 1; explicit "0" disables) Index full layers: move
    # the blocked compressor prefix tasks off their front SMs to list pos0 of compressed
    # z>0 single-sparse SMs (len==1, first sparse_attn, z>0); window z=0 SMs, score/
    # indexer_q/indexer_topk lists and all C1 ordering stay untouched.  No hoist loop on
    # the remaining tasks; if fewer free SMs than blocked tasks, the rest stay in place.
    # Priority: cmp_part, compressor, wk, index_k_post, ckv_post; =2 skips ckv_post.
    # Same tasks, grids, params, deps and arithmetic; compile_plan still checks deadlock.
    _pfe = os.environ.get("DSV41_INDEX_PREFIX_MOVE", "1")
    if _pfe not in ("", "0") and T == 6 and n == 60 and sa is not None:
        _mode = int(_pfe)
        _by = {nd.graph_idx: nd for nd in nodes}
        _prod = {t.guid: nd.graph_idx for nd in nodes for t in nd.outputs}
        _anc = {}
        def _ancestors(g):
            if g not in _anc:
                a, st = set(), [_prod[t.guid] for t in _by[g].inputs if t.guid in _prod]
                while st:
                    q = st.pop()
                    if q in a or q == g:
                        continue
                    a.add(q)
                    st.extend(_prod[t.guid] for t in _by[q].inputs if t.guid in _prod)
                _anc[g] = a
            return _anc[g]
        _pref_prio = {}
        for nd in nodes:
            nm = names.get(nd.graph_idx)
            if nd.name == "compressor":
                _pref_prio[nd.graph_idx] = 1
            elif nd.name == "ckv_post":
                _pref_prio[nd.graph_idx] = 4
            elif nd.name == "index_k_post":
                _pref_prio[nd.graph_idx] = 3
            elif nd.name == "gemm_tile" and nm in ("cmp_part", "wk_part"):
                _pref_prio[nd.graph_idx] = 0 if nm == "cmp_part" else 2
        if _pref_prio and any(nd.name == "indexer_score" for nd in nodes):
            _blocked = []
            for sm, lst in enumerate(lists):
                for j, tk in enumerate(lst):
                    if tk[0] not in _pref_prio:
                        continue
                    if _mode == 2 and _pref_prio[tk[0]] == 4:
                        continue
                    a = _ancestors(tk[0])
                    if any(t[0] != tk[0] and t[0] not in a for t in lst[:j]):
                        _blocked.append((_pref_prio[tk[0]], tk[0], tk[1], sm, tk))
            _free = [sm for sm in range(n)
                     if len(lists[sm]) == 1 and lists[sm][0][0] == sa
                     and len(lists[sm][0][1]) > 2 and lists[sm][0][1][2] > 0]
            _blocked.sort(key=lambda x: (x[0], x[1], x[2]))
            for sm, item in zip(_free, _blocked):
                _, _, _, src, tk = item
                lists[src].remove(tk)
                lists[sm].insert(0, tk)
    # (ar718 WIN_HOST, default off; DSV41_WIN_HOST=1|2; 0 disables)
    # Index full layers: move the blocked prefix tasks that INDEX_PREFIX_MOVE left on front
    # SMs to list position 0 of the single window-split sparse SMs (z == 0; a window split
    # waits kv_post, not top-k, and has slack before its first window round).  =1 moves
    # wp_part (4 graph-input gemm_tile tasks; wp_part was omitted from _pref_prio above,
    # leaving two of its tasks behind wq_a in full_r2); =2 also moves the remaining
    # index_k_post / ckv_post tasks in priority order with DSV41_WIN_HOST_BUDGET tasks per
    # window SM (default 2 for mode 2, 1 for mode 1); tasks are inserted before the window
    # sparse task, never after score, and a rank with fewer window SMs than wp_part tasks
    # leaves the plan unchanged.  Only the SM lists change: same tasks, grids, params,
    # counters, deps and arithmetic; compile_plan's check_deadlock_free validates every rank.
    _wh = os.environ.get("DSV41_WIN_HOST", "0")
    if (_wh not in ("", "0") and T == 6 and n == 60 and sa is not None
            and any(nd.name == "indexer_score" for nd in nodes)):
        _wh_mode = int(_wh)
        assert _wh_mode in (1, 2), "DSV41_WIN_HOST must be 0, 1 (wp_part) or 2 (+index_k_post/ckv_post)"
        _wh_budget = int(os.environ.get("DSV41_WIN_HOST_BUDGET", "2" if _wh_mode == 2 else "1"))
        assert _wh_budget >= 1
        _wh_split = lambda tk: tk[1][2] if len(tk[1]) > 2 else 0
        _wh_win = [sm for sm in range(n) if len(lists[sm]) == 1
                   and lists[sm][0][0] == sa and _wh_split(lists[sm][0]) == 0]
        _wh_prio = {}
        for nd in nodes:
            nm = names.get(nd.graph_idx)
            if nd.name == "gemm_tile" and nm == "wp_part":
                _wh_prio[nd.graph_idx] = 0
            elif nd.name == "index_k_post":
                _wh_prio[nd.graph_idx] = 1
            elif nd.name == "ckv_post":
                _wh_prio[nd.graph_idx] = 2
        _wh_allowed = {k for k, v in _wh_prio.items() if v == 0 or _wh_mode == 2}
        _wh_cand = []
        for sm, lst in enumerate(lists):
            for j, tk in enumerate(lst):
                if j > 0 and tk[0] in _wh_allowed:
                    _wh_cand.append((_wh_prio[tk[0]], tk[1], tk[0], sm, tk))
        _wh_cand.sort(key=lambda x: (x[0], x[1], x[2]))
        _wh_wp = [x for x in _wh_cand if x[0] == 0]
        # one wp task per window SM: skip wp if there are more wp tasks than window SMs
        if _wh_wp and len(_wh_win) < len(_wh_wp):
            _wh_cand = []
        # slots task-major so the first len(win) prefix tasks land on distinct window SMs
        _wh_slots = [(sm, k) for k in range(_wh_budget) for sm in _wh_win]
        _wh_ins = {sm: 0 for sm in _wh_win}
        for (sm, k), item in zip(_wh_slots, _wh_cand):
            _, _, _, src, tk = item
            lists[src].remove(tk)
            lists[sm].insert(_wh_ins[sm], tk)
            _wh_ins[sm] += 1
    # parts_split_over_gpus nodes: each GPU's lists keep only its owned grid-y positions.
    split_nodes = {n.graph_idx for n in nodes if n.info.get("parts_split_over_gpus")}
    lists_gpu = [copy.deepcopy(lists) for _ in range(mpk.num_gpus)]
    if split_nodes:
        for idx in sorted(split_nodes):
            gy = grids[idx][1]
            for gpu in range(mpk.num_gpus):
                lo, hi = compiler.owned_row_blocks(gy, gpu, mpk.num_gpus)
                lists_gpu[gpu] = [[tk for tk in sm if not (tk[0] == idx and not (lo <= tk[1][1] < hi))]
                                  for sm in lists_gpu[gpu]]
    return {"grids": grids, "lists": lists_gpu}


# H1 stage B: the nodes that read only weights, x and this kernel's own outputs (docs/h1_design.md 3.3)
X_FLAG_SAFE = ("wq_a_part", "qr_q", "wq_b_part", "wkv_part", "iq_part", "wk_part", "wo_a_part", "oa_q", "wo_b_part")


def x_flag_modes(mpk: StaticMegakernel, prefill: bool = False) -> dict:
    """H1 stage B (docs/h1_design.md; build with -DSTATIC_X_FLAG): the kernel loop's mode per node, as the MoE's
    (deepseek_v4_1_moe.demo.x_flag_modes): the front (x's readers and X_FLAG_SAFE) polls the MoE post's flag ("poll"); the
    nodes that read the step tables, the caches or the streams, sum_store and the post wait for the MoE's grid ("wait").
    prefill (DSV41_X_FLAG=2): only x's readers poll, X_FLAG_SAFE starts as its CTA enters."""
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: compiler.tname(mpk, n.outputs[0]) for n in nodes}
    readers = {n.graph_idx for n in nodes if any(compiler.tname(mpk, t) == "x" for t in n.inputs)}
    rn = {names[i] for i in readers}
    if "x_q" not in rn or not rn <= {"x_q", "cmp_part", "wp_part"}:
        raise ValueError(f"x_flag_modes: x's readers are {sorted(rn)}")
    return {i: "poll" if i in readers or (nm in X_FLAG_SAFE and not prefill) else "wait" for i, nm in names.items()
            if i in readers or nm not in X_FLAG_SAFE or not prefill}


def build(ws: list, variant: str, ratio: int, csrc: bool, heads: int, out: str, plan: str = "hand", search: list = None,
          costs_code: str = "current", time_limit_s: float = 300, profile: bool = False, extra_flags: list = None, device: int = 0,
          num_gpus: int = None, rank: int = None, exchange_pool=None, x_flag: bool = False, x_flag_prefill: bool = False):
    """Build the graph on len(ws) GPUs (ws: each GPU's tensors), compile its plan and load the kernel. Return the kernel, each
    GPU's node buffers (by output tensor name) and the information from compile_plan, with "paths" and "mpk"."""
    gpus, w = num_gpus or len(ws), ws[0]   # (num_gpus, rank, exchange_pool: this process is GPU rank of a layer on num_gpus)
    # STATIC_FREE_SMS_ATTN: SMs left out of the launch (no CTA there): a framework's side stream runs on them meanwhile
    sms = torch.cuda.get_device_properties(0).multi_processor_count - int(os.environ.get("STATIC_FREE_SMS_ATTN", 0))
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    if T > 8:   # (11-21) the per-token counters of T = 64: more than config.cuh's default 16 lines
        mpk.max_counter_lines = 32
    build_graph(mpk, w, variant, ratio, csrc, heads)
    if os.environ.get("DSV41_MEGA_PROJECTION_SLOTS", "0") == "1":
        if T != 1 or gpus != 8 or x_flag or mega_dsm_enabled():
            raise ValueError("Mega projection slots require B=1 TP8, native in-kernel attention and XFLAG off")
        clustered = [n for n in compiler.graph_nodes(mpk)
                     if compiler.wo_a_cluster_requested(n) or n.info.get("cluster_rank_axes")]
        names = {"gemm_tile": "mega_slot_wo_a", "gemm_fp8_tile": "mega_slot_wo_b",
                 "hc_post_combine": "mega_slot_mhc"}
        nodes = compiler.graph_nodes(mpk)
        wo_a = [n for n in clustered if compiler.wo_a_cluster_requested(n)]
        wo_b = [n for n in nodes if n.name == "gemm_fp8_tile" and n.info.get("publish_split_k")]
        mhc = [n for n in nodes if n.name == "hc_post_combine"]
        if len(wo_a) != 1 or len(wo_b) != 1 or len(mhc) != 1:
            raise ValueError("Mega projection slots require clustered wo_a, publishing wo_b and one mHC")
        stages = (wo_a[0], wo_b[0], mhc[0])
        if any(n.graph_idx not in {stage.graph_idx for stage in stages} for n in clustered):
            raise ValueError("Unexpected clustered node outside Mega projection slots")
        mpk.mega_projection_nodes = tuple((names[n.name], n.graph_idx) for n in stages)
        mpk.mega_projection_scalar_nodes = {n.graph_idx for n in stages[1:] if not n.info.get("cluster_rank_axes")}
    if x_flag:   # H1 stage B: x's flag and the deferred wait (x_flag_modes)
        mpk.x_flag_modes = x_flag_modes(mpk, x_flag_prefill)
    for wg in ws[1:]:   # the fused act_quant's tap (build_graph made it on GPU 0)
        if "oa_q" in w:
            wg.setdefault("oa_q", torch.zeros_like(w["oa_q"], device=wg["x"].device))
    cap = w["compress_cache"].shape[1] if "compress_cache" in w else 256
    p = hand_plan(mpk, heads, cap, w["cmp_weight"].shape[0] if "cmp_weight" in w else 0, sms) if plan == "hand" \
        else compiler.plan_from_file(plan)
    if len(p["lists"]) == 1 and gpus > 1:   # a plan file of one GPU: the same lists on every GPU
        p = dict(p, lists=[copy.deepcopy(p["lists"][0]) for _ in range(gpus)])
    if search:
        if gpus > 1:
            raise ValueError("--search: one GPU only")
        from mirage.mpk import plan_viewer, search as solver, static_schedule
        code = {"current": static_schedule.code_tag(), "any": None}.get(costs_code, costs_code)
        costs = solver.Costs(search, code=code, gpu=torch.cuda.get_device_name(0))
        p, summary = solver.search_plan(mpk, costs, time_limit_s=time_limit_s, start_from=p)
        os.makedirs(out, exist_ok=True)
        compiler.write_plan_file(os.path.join(out, "plan.json"), p)
        plan_viewer.save(os.path.join(out, "plan_view.json"), p, summary, f"searched from {plan}")
    _pq_nodes = [n for n in compiler.graph_nodes(mpk) if n.info.get("producer_quant")]
    if _pq_nodes:
        if "-DWOA_PRODUCER_QUANT=1" not in (extra_flags or []) or any(
                f.startswith("-DSTATIC_REARM") for f in (extra_flags or [])):
            raise ValueError("producer quant requires WOA_PRODUCER_QUANT=1 and launch-owned resets")
        if plan != "hand" or search or x_flag or any(
                n.info.get("cluster_rank_axes") or compiler.wo_a_cluster_requested(n)
                for n in compiler.graph_nodes(mpk)):
            raise ValueError("producer quant supports only the checked native hand plan")
        from mirage.mpk import static_schedule
        checked = compiler.apply_grids(mpk, {int(k): v for k, v in p["grids"].items()})
        if any(tuple(n.grid) != (8, 2, 1) for n in checked if n.info.get("producer_quant")):
            raise ValueError("producer quant must preserve the wo_a two-way split")
        for gpu, queues in enumerate(p["lists"]):
            tasks = compiler.gpu_tasks(mpk, checked, gpu, gpus)
            compiler.add_dependencies(tasks)
            qids = compiler.lists_of_gpu(tasks, checked, queues, sms, gpu, 1)
            static_schedule.check_deadlock_free(
                [{"deps": t.deps} for t in tasks], qids, compiler.concurrent_groups(tasks, checked))
    from mirage.mpk.static_megakernel import _flag_int
    if _flag_int("IS_FUSED_TOPK", 0) and (os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
            or any(f.startswith("-DIT_TMEM=") and f != "-DIT_TMEM=0" for f in (extra_flags or []))):
        raise ValueError("IS_FUSED_TOPK cannot satisfy IT_TMEM topk-only queues; disable IT_TMEM explicitly")
    # Private IT_TMEM contract: validate the final plan, not just hand_plan.
    _tm_flags = [f for f in (extra_flags or []) if f.startswith("-DIT_TMEM=")]
    _tm_requested = os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1"
    topk_nodes = {node.graph_idx for node in compiler.graph_nodes(mpk) if node.name == "indexer_topk"}
    if topk_nodes and (_tm_requested or any(f != "-DIT_TMEM=0" for f in _tm_flags)):
        if "-DIT_TMEM=1" not in (extra_flags or []) or "-DIT_TMEM_TOPK_ONLY_QUEUES=1" not in (extra_flags or []):
            raise ValueError("IT_TMEM requires both build flags and a checked final plan")
        bad = [(gpu, sm, len(lst)) for gpu, lists in enumerate(p["lists"]) for sm, lst in enumerate(lists)
               if any(tk[0] in topk_nodes for tk in lst) and len(lst) != 1]
        if bad:
            raise ValueError(f"IT_TMEM requires topk-only CTA queues; unsupported plan {bad}")
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    # STATIC_NO_START_BARRIER: the host allocates the buffers reset at each launch (two sets)
    nb = any("STATIC_NO_START_BARRIER" in f for f in (extra_flags or []))
    given = lambda n: n.info["out_buffer"] is not None and not n.info["exchange"] and \
        not (nb and n.info["out_buffer"](n)[1] >= 0 and not n.info["out_buffer"](n)[2])
    bufs = [{compiler.tname(mpk, n.outputs[0]): torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8, device=wg["x"].device)
             for n in nodes if given(n)} for wg in ws]
    # (13.ar.602) the epilogue-publish path's K-part slots scratch keeps the legacy
    # wo_b_part name and bits (host.cuh binds a scratch slot to a given tensor of the
    # same name), so the dump tree still covers it byte-exactly.
    _pub = [n for n in nodes if n.name == "gemm_fp8_tile" and n.info.get("publish_split_k")
            and not n.info.get("producer_quant")]
    for wg, bg in zip(ws, bufs):
        if "oa_q" in wg and "oa_q" not in bg:   # fused act_quant: wo_b's x_q tap (build_graph), with the node buffers
            bg["oa_q"] = wg["oa_q"]
        if _pub:
            bg["wo_b_part"] = torch.zeros(_pub[0].grid[1] * T * HID * 4, dtype=torch.uint8, device=wg["x"].device)
    sk = mpk.compile_static(paths, gpu_tensors=[{**bg, **wg} for wg, bg in zip(ws, bufs)], out_dir=os.path.join(out, "build"),
                            extra_flags=extra_flags, profile=profile, device=device,
                            **({} if rank is None else {"rank": rank, "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    # every GPU's init stores (host.cuh: the exchange region's zero-fill and the buffers' first values, cudaMemset on the
    # legacy stream, asynchronous) land before any launch: at the first launch the serving-mode harness's align kernel
    # (static_host_prelude) stores into the other GPUs' hello slots, and a zero-fill still queued on a GPU would wipe the
    # hello (that GPU's align then waits for ever and its layer never starts; seen 11-18 with and without
    # -DSTATIC_NO_START_BARRIER)
    for wg in ws:
        torch.cuda.synchronize(wg["x"].device)
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)


def random_inputs(w: dict, variant: str, ratio: int, pos: int, seed: int = 1):
    """x random, every token at position pos, the caches and state filled with valid random values (no NaN encodings).

    Every tensor draws from a generator of its own and is filled in row order, so row t gets the same values at every T
    (the T = 1 check: --save-y). One shared generator would not do: it advances by a T-dependent count, and every later
    tensor -- window_cache's scales, cmp_state -- would then start from another state at another T."""
    dev = w["x"].device
    calls = [0]
    def gen():   # the n-th tensor's generator
        calls[0] += 1
        return torch.Generator().manual_seed(seed + 1 + calls[0])
    rnd = lambda *shape: torch.randint(0, 256, shape, generator=gen(), dtype=torch.uint8).to(dev)
    w["x"].copy_(torch.randn(T, HID, generator=torch.Generator().manual_seed(seed)).bfloat16())
    w["positions"].fill_(pos)
    window_tables(w)
    compress_lengths(w, ratio)
    e4m3 = rnd(T, W, D) & 0xFE                       # e4m3 bytes, never 0x7F / 0xFF (NaN)
    mega = w["window_cache"].shape[-1] == 584
    win = torch.cat([e4m3, 118 + rnd(T, W, D // 32) % 8], -1)  # scales 2^-9 .. 2^-2
    w["window_cache"].copy_(mega_kv_from_legacy(win) if mega else win)
    n = (pos + 1) // max(ratio, 1)
    if "compress_cache" in w:
        cap = w["compress_cache"].shape[1]
        codes = rnd(T, cap, D // 2)
        cc = torch.cat([codes & 0xFE if mega else codes, 0x18 + rnd(T, cap, D // 16) % 0x20], -1)
        w.get("compress_cache_data", w["compress_cache"]).copy_(mega_kv_from_legacy(cc) if mega else cc)
    if "index_k" in w:
        cap = w["index_k"].shape[1]
        w["index_k"].copy_(index_k_pages(torch.cat([rnd(T, cap, 64), 120 + rnd(T, cap, 4) % 8], -1)))
    if "candidates" in w:
        w["candidates"].fill_(1)
    if "cmp_state" in w:
        w["cmp_state"].copy_(torch.randn(*w["cmp_state"].shape, generator=gen()))
    if variant == "reuse":   # the source layer's top-k: 512 distinct positions below n, in order
        idx = torch.full((T, NC), -1, dtype=torch.int32)
        for t in range(T):
            k = min(NC, n)
            idx[t, :k] = torch.randperm(n, generator=gen())[:k].sort().values.int()
        w["compress_idx"].copy_(idx)


def from_buffer(buf: torch.Tensor, K: int):
    """act_quant's layout (o_q, oa_q): e4m3 bytes [T, K], then per 128 columns a 512-B scale chunk -> bytes, scales [T, K / 32]."""
    o = buf.cpu()
    # (a chunk's row r: line r % 32, word r / 32; T <= 32: word 0)
    return o[:T * K].view(T, K), o[T * K:].view(-1, 32, 4, 4).permute(0, 2, 1, 3).reshape(-1, 128, 4)[:, :T].permute(1, 0, 2).reshape(T, K // 32)


def added(buf: torch.Tensor, n: int) -> torch.Tensor:
    """A GEMM's K parts in slots [P][T][n] fp32 -> added in part order [T, n]."""
    s = buf.view(torch.float32).view(-1, T, n)
    out = s[0].clone()
    for i in range(1, s.shape[0]):
        out += s[i]
    return out


GOLDEN_T = 8   # the golden cases' rows (8 requests a step)


def rep(v: torch.Tensor) -> torch.Tensor:
    """A golden tensor of GOLDEN_T rows as T rows (T > 8, 11-21: the step's 8 requests T / 8 times, each copy its own cache
    rows; every row is checked against the golden)."""
    return v if v.shape[0] == T else v.repeat((T // v.shape[0],) + (1,) * (v.dim() - 1))


def golden_state(w: dict, g, src, pre: str, variant: str, ratio: int, csrc: bool):
    """Set the graph tensors to golden step g's inputs and the state before it: src's tensors named pre + name (the case's
    shared state, pre "", before its first step; the step before's, pre "state_after."). T > 8: rep."""
    cat = lambda src, name, row: rep(torch.cat([src.get_tensor(name + (".fp8" if row == D else ".fp4")).view(torch.uint8)
                                                .reshape(GOLDEN_T, -1, row), src.get_tensor(name + ".scale").view(torch.uint8)], -1))
    w["x"].copy_(rep(g.get_tensor("x")))
    w["positions"].copy_(rep(g.get_tensor("positions")))
    if "window_loc" in w:   # (not in check_golden's expected state)
        window_tables(w)
    w["window_cache"].copy_(cat(src, pre + "window_kv_cache", D))
    if variant.startswith("full"):
        new = {"compress_cache": cat(src, pre + "compress_kv_cache", D // 2), "index_k": cat(src, pre + "indexer.k_cache", 64)}
        if ratio == 2:
            w["cmp_state"][:, :, 0].copy_(rep(src.get_tensor(pre + "compressor.kv_state")))
            w["cmp_state"][:, :, 1].copy_(rep(src.get_tensor(pre + "compressor.score_state")))
    elif variant in ("reuse", "reindex"):
        new = {"compress_cache": cat(g, "in.compress_kv", D // 2)}
        if variant == "reindex":
            new["index_k"] = cat(g, "in.index_k", 64)
            cb = rep(g.get_tensor("in.candidates"))
            nb = (cb.shape[1] + 7) // 8
            w["candidates"].zero_()
            w["candidates"][:, :nb].copy_(torch.nn.functional.pad(cb, (0, nb * 8 - cb.shape[1])).view(T, nb, 8).any(-1).byte())
        else:
            ti = rep(g.get_tensor("topk_idxs"))[:, W:]
            ids = torch.full((T, NC), -1, dtype=torch.int32)
            ids[:, :ti.shape[1]] = torch.where(ti >= 0, ti - W, ti)
            w["compress_idx"].copy_(ids)
    else:
        new = {}
    for name, v in new.items():
        w[name].zero_()
        w[name][:, :v.shape[1]].copy_(v)
    if "index_k" in new:
        w["index_k"].copy_(index_k_pages(w["index_k"]))
    if variant != "reuse" and "compress_idx" in w:
        w["compress_idx"].fill_(-7)   # written by indexer_topk: a value it did not write shows
    if csrc:
        w["candidates"].fill_(0xAB)


# the quantized caches the state check compares: per row its value bytes (then its scale bytes), e2m1 values (else e4m3)
CACHES = {"window_cache": (D, False), "compress_cache": (D // 2, True), "index_k": (64, True)}


def cache_diff(got: torch.Tensor, exp: torch.Tensor, nv: int, fp4: bool) -> tuple:
    """A quantized cache (per row nv value bytes, then the scale bytes) against the golden's: (rows, rows equal, values one
    code step off, values further off, rows whose scale bytes differ). A value's code: its e4m3 byte (fp4: e2m1, two a byte)
    as a signed integer in value order; the values are compared in the rows whose scale bytes are equal."""
    got, exp = got.reshape(-1, got.shape[-1]), exp.reshape(-1, exp.shape[-1])
    ne = (got != exp).any(-1)
    g, e = got[ne], exp[ne]
    sdiff = (g[:, nv:] != e[:, nv:]).any(-1)

    def code(b):
        if fp4:
            b = torch.stack([b & 15, b >> 4], -1).flatten(-2)
        sign, mag = (b >> 3, b & 7) if fp4 else (b >> 7, b & 127)
        return torch.where(sign.bool(), -mag.int(), mag.int())

    d = (code(g[~sdiff, :nv]) - code(e[~sdiff, :nv])).abs()
    return got.shape[0], int((~ne).sum()), int((d == 1).sum()), int((d > 1).sum()), int(sdiff.sum())


def check_golden(args, ws: list, shards: list, variant: str, ratio: int, csrc: bool, heads: int):
    """--golden: per case and step, o_q and y against the golden, and the state each shard leaves against the golden's state after
    the step (golden_state with its state_after tensors). One GPU (ws: one): the shards one after another on it, each from the
    step's state; y = bf16(the shards' wo_b K parts added in fp32). --gpus = --tp: one launch per step, shard r on GPU r (the
    all-reduce in the layer): y of GPU 0 (y of every GPU must be equal), also against y_ref = bf16(the shards' wo_b K parts
    added in fp32), which is the one-GPU check's y."""
    multi, w = len(ws) > 1, ws[0]
    cases = args.cases or sorted(os.path.basename(d.rstrip("/")) for d in glob.glob(os.path.join(args.golden, f"L{args.layer}_*/")))
    state = [k for k in ("window_cache", "compress_cache", "index_k", "cmp_state", "candidates", "compress_idx") if k in w]
    stats = {"steps": 0, "o_q heads equal": 0, "o_q heads": 0, "y values within 2^-7 relative": 0, "y values": 0,
             "y relRMS max": 0.0}
    if multi:
        stats.update({"steps with y equal on every GPU": 0, "y values equal to y_ref": 0, "y vs y_ref relRMS max": 0.0})
    cst = {n: [0] * 5 for n in CACHES if n in w}   # cache_diff's counts, added over the steps and shards
    sst = {"values equal": 0, "values": 0, "relRMS max": 0.0}   # the compressor state
    for case in cases:
        src, pre = safe_open(os.path.join(args.golden, case, "shared.safetensors"), "pt"), ""
        nsteps = json.load(open(os.path.join(args.golden, case, "case.json")))["steps"]
        for k in range(nsteps):
            g = safe_open(os.path.join(args.golden, case, f"step{k}.safetensors"), "pt")
            for wg in ws:
                golden_state(wg, g, src, pre, variant, ratio, csrc)
            snapshot = {n: w[n].clone() for n in state}
            exp = {n: w[n].clone() for n in ("x", "positions", *state)}   # the state the step should leave
            golden_state(exp, g, g, "state_after.", variant, ratio, csrc)
            ysum = torch.zeros(T, HID, dtype=torch.float32, device=w["x"].device)   # GPU 0 (a launch leaves another current)
            g_oq = rep(g.get_tensor("o_q").view(torch.uint8).view(GOLDEN_T, 64, D))
            g_os = rep(g.get_tensor("o_s").view(torch.uint8).view(GOLDEN_T, 64, D // 32))
            if multi:
                args.h.launch(0, timeout_s=60)
            for r in range(len(shards)):
                wg, bg = (ws[r], args.bufs[r]) if multi else (w, args.bufs[0])
                if not multi:
                    for n in state:
                        w[n].copy_(snapshot[n])
                    for n, v in shards[r].items():
                        w[n].copy_(v)
                    args.h.launch(0, timeout_s=60)
                oq, os_ = from_buffer(bg["o_q"], heads * D)
                hs = slice(heads * r, heads * (r + 1))
                eq = (oq.view(T, heads, D) == g_oq[:, hs]).all(-1) & (os_.view(T, heads, D // 32) == g_os[:, hs]).all(-1)
                stats["o_q heads equal"] += int(eq.sum())
                stats["o_q heads"] += eq.numel()
                ysum += added(bg["wo_b_part"], HID).to(ysum.device)
                for n, acc in cst.items():
                    view = index_k_rows if n == "index_k" else (lambda c: c)
                    for i, v in enumerate(cache_diff(view(wg[n].to(exp[n].device)), view(exp[n]), *CACHES[n])):
                        acc[i] += v
                if "cmp_state" in w:
                    got, ref = wg["cmp_state"].to(exp["cmp_state"].device), exp["cmp_state"]
                    sst["values equal"] += int((got == ref).sum())
                    sst["values"] += got.numel()
                    sst["relRMS max"] = max(sst["relRMS max"], ((got - ref).norm() / ref.norm().clamp(min=1e-30)).item())
            y, gold = ysum.bfloat16().float(), rep(g.get_tensor("y")).to(ysum.device).float()
            if multi:   # the layer's own all-reduce
                y_ref, y = y, w["y"].float()
                stats["steps with y equal on every GPU"] += int(all(torch.equal(wg["y"].cpu(), w["y"].cpu()) for wg in ws))
                stats["y values equal to y_ref"] += int((y == y_ref).sum())
                stats["y vs y_ref relRMS max"] = max(stats["y vs y_ref relRMS max"], ((y - y_ref).norm() / y_ref.norm()).item())
            if T > GOLDEN_T:   # (T > 8) the copies of the 8 requests: y bit for bit the first copy's
                y8 = y.view(T // GOLDEN_T, GOLDEN_T, -1)
                stats["steps with every copy's y = the first's"] = stats.get("steps with every copy's y = the first's", 0) + \
                    int(all(torch.equal(y8[i], y8[0]) for i in range(1, T // GOLDEN_T)))
            near = (gold.abs() * 2.0 ** -7).clamp(min=2.0 ** -133)   # 1 to 2 bf16 steps at the golden's magnitude
            stats["y values within 2^-7 relative"] += int(((y - gold).abs() <= near).sum())
            stats["y values"] += y.numel()
            stats["y relRMS max"] = max(stats["y relRMS max"], ((y - gold).norm() / gold.norm()).item())
            stats["steps"] += 1
            src, pre = g, "state_after."
    gp = f", {len(ws)} GPUs" if multi else ""
    print(f"{variant} L{args.layer} tp {args.tp}{gp}, {len(cases)} cases: " + ", ".join(
        f"{k}: {v:.2e}" if isinstance(v, float) else f"{k}: {v}" for k, v in stats.items()))
    print(f"{variant} L{args.layer} tp {args.tp}{gp}, the state each shard left vs the golden's state after the step: " + "; ".join(
        [f"{n}: rows equal {a[1]} / {a[0]}, values 1 step off {a[2]}, further off {a[3]}, rows with other scales {a[4]}"
         for n, a in cst.items()]
        + ([f"cmp_state: values equal {sst['values equal']} / {sst['values']}, relRMS max {sst['relRMS max']:.2e}"]
           if "cmp_state" in w else [])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="deepseek-ai/DeepSeek-V4.1-Flash",
                    help="a local snapshot, or the repo id (then only the shards of --layer are downloaded)")
    ap.add_argument("--revision", help="with a repo id: a branch, tag or commit (default: main)")
    ap.add_argument("--layer", type=int, default=3, help="a layer of the backbone (0..39); its variant follows from the config")
    ap.add_argument("--tp", type=int, default=4, help="attention TP size: 4 (16 heads per GPU), 2 (32) or 1 (64 heads: DP attention)")
    ap.add_argument("--rank", type=int, default=0, help="the GPU's rank in attention TP (its heads)")
    ap.add_argument("--gpus", type=int, default=1, help="1 (one shard: --rank), or 4 with --tp 4: shard r on GPU r, the "
                    "all-reduce in the layer")
    ap.add_argument("--pos", type=int, default=4096, help="the position of the 8 tokens (random inputs)")
    ap.add_argument("--out", default="build/dsv41_attn")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--plan", default="hand", help="'hand' (hand_plan) or a plan file")
    ap.add_argument("--search", nargs="+", default=None, metavar="COSTS", help="cost record files: the solver's plan, from --plan")
    ap.add_argument("--costs-code", default="current", help="with --search: the records of these kernel templates: current "
                    "(static_schedule.code_tag), any, or a tag")
    ap.add_argument("--time", type=float, default=300, help="with --search: the solver's time limit (s)")
    ap.add_argument("--record", default=None, metavar="FILE", help="the timing build; this run's cost records appended to FILE")
    ap.add_argument("--nvcc-flag", action="append", default=[], help="an nvcc flag for the layer (repeatable), e.g. "
                    "-DSTATIC_RESET_IN_KERNEL (serving mode)")
    ap.add_argument("--cupti", action="store_true", help="also time --reps launches with the torch profiler: the kernel's "
                    "duration in its trace (CUPTI), as SGLang's kernels are timed from their profiler trace")
    ap.add_argument("--save-plan", default=None, metavar="FILE", help="write the plan the layer was built with to FILE")
    ap.add_argument("--save-y", default=None, metavar="FILE",
                    help="write the first launch's y (bf16 [T, 5120]) to this raw file: the T = 1 vs T = 8 check (the same "
                         "seed gives row t the same inputs at every T, so a T < 8 layer's row 0 must equal a T = 8 layer's)")
    ap.add_argument("--golden", help="a golden dir (the official implementation's cases): check the layer against its cases "
                    "of --layer instead")
    ap.add_argument("--cases", nargs="*", default=None, help="with --golden: these cases only")
    args = ap.parse_args()
    if args.golden and mega_dsm_enabled():
        raise ValueError("DSV41_SA_MEGA_DSM uses native KV and BF16 output; --golden compares legacy KV and FP8 output")
    if args.golden and any("STATIC_RESET_IN_KERNEL" in f for f in args.nvcc_flag):
        raise ValueError("--golden reads node buffers that a serving build's readers re-arm to 0xFF (sum_store re-arms wo_b's "
                         "K parts): use a host-reset build (no -DSTATIC_RESET_IN_KERNEL)")
    if args.tp not in (1, 2, 4, 8) or not 0 <= args.rank < args.tp:
        raise ValueError(f"--tp {args.tp} --rank {args.rank}: tp 1, 2, 4 or 8 (sparse_attn takes 16 heads a task, or 8 at "
                         f"TP8: its tile's rows past the 8 are zeroed)")
    if not (args.gpus == 1 or (args.gpus == args.tp and args.tp in (4, 8))) or args.gpus > torch.cuda.device_count():
        raise ValueError(f"--gpus {args.gpus} --tp {args.tp}: --gpus 1, or --gpus equal to a --tp of 4 or 8 (the GPUs "
                         f"visible: {torch.cuda.device_count()})")
    multi = args.gpus > 1
    snapshot = download_layer(args.checkpoint, args.layer, revision=args.revision)
    cfg = model_config(snapshot)
    variant, ratio = variant_of(cfg, args.layer), cfg["compress_ratios"][args.layer]
    csrc, heads = args.layer == cfg["candidate_source_layer"], 64 // args.tp
    read, dev = checkpoint_reader(snapshot), torch.device("cuda", 0)
    if args.golden:   # positions up to the cases' last, the caches as large as theirs need
        steps = [f for c in glob.glob(os.path.join(args.golden, f"L{args.layer}_*/")) for f in glob.glob(os.path.join(c, "step*"))]
        top = max(int(safe_open(f, "pt").get_tensor("positions").max()) for f in steps)
    else:
        top = args.pos
    rows = (top + 2 + 255) // 256 * 256                      # the RoPE table's positions
    # compressed positions (indexer_score: whole 256-position chunks; at least the top-k's NC)
    cap = max(((top + 1) // max(ratio, 1) + 255) // 256 * 256, NC)
    ranks = range(args.tp) if args.golden or multi else [args.rank]
    devs = [torch.device("cuda", r) for r in ranks] if multi else [dev] * len(ranks)
    shards = [layer_tensors(read, cfg, args.layer, args.tp, r, rows, d) for r, d in zip(ranks, devs)]
    split = ("wq_b_weight", "wq_b_scales", "attn_sink", "wo_a_weight", "wo_a_scales", "wo_b_weight", "wo_b_scales")
    if multi:   # GPU r: shard r, its own state
        ws = [{**s, **state_tensors(variant, ratio, csrc, cap, d)} for s, d in zip(shards, devs)]
    else:
        ws = [{**{k: v.clone() for k, v in shards[0].items()}, **state_tensors(variant, ratio, csrc, cap, dev)}]
    w = ws[0]
    sk, bufs, info = build(ws, variant, ratio, csrc, heads, args.out, args.plan, search=args.search, costs_code=args.costs_code,
                           time_limit_s=args.time, profile=args.record is not None, extra_flags=args.nvcc_flag)
    h = Harness(sk)
    gp = f", {args.gpus} GPUs" if multi else ""
    print(f"{variant} L{args.layer}, tp {args.tp} ({heads} heads){gp}, grids {info['grids']}")
    if args.save_plan:
        compiler.write_plan_file(args.save_plan, info["plan"])
    if args.golden:
        args.h, args.bufs = h, bufs
        check_golden(args, ws, [{k: s[k] for k in split} for s in shards], variant, ratio, csrc, heads)
        sk.finalize()
        return
    for wg in ws:   # the same inputs on every GPU (seed 1)
        random_inputs(wg, variant, ratio, args.pos)
    h.launch(timeout_s=60)   # the same inputs each launch: every later launch writes the same cache rows again
    y0 = w["y"].cpu()
    if args.save_y:
        y0.to(torch.bfloat16).contiguous().view(T, HID).view(torch.int16).numpy().tofile(args.save_y)
        print(f"y [T={T}, {HID}] written to {args.save_y}", flush=True)
    if multi:   # the all-reduce's result: the same bits on every GPU
        diff = [g for g, wg in enumerate(ws) if not torch.equal(wg["y"].cpu().view(torch.int16), y0.view(torch.int16))]
        if diff:
            raise RuntimeError(f"y differs from GPU 0's on GPUs {diff}")
        print(f"y bit-identical on the {len(ws)} GPUs", flush=True)
    spans, events, launches = [], [], []
    serving = bool(h.layout.get("serving"))
    for _ in range(args.reps):
        h.launch(512 << 20, timeout_s=60)     # 512 MB read first: L2 emptied
        spans.append(h.span_us())
        if serving:   # the kernel's time as a server sees it (CUDA events around the launch)
            events.append(max(h.elapsed_us()))
        if args.record:
            launches.append((h.task_times(), h.timing()))
    if multi:   # the timed launches (the exchange region's two sets in turn) give the first launch's y again, on every GPU
        diff = [g for g, wg in enumerate(ws) if not torch.equal(wg["y"].cpu().view(torch.int16), y0.view(torch.int16))]
        if diff:
            raise RuntimeError(f"after {args.reps} launches, y differs from the first launch's on GPUs {diff}")
        print(f"y after {args.reps} launches: bit-identical to the first launch's on the {len(ws)} GPUs", flush=True)
    print(f"position {args.pos}: median span {statistics.median(spans):.1f} us over {args.reps} launches"
          + (f"; serving mode, events: median {statistics.median(events):.1f} us" if serving else ""))
    if args.cupti:   # the same launches timed by CUPTI: the kernel's duration as a profiler trace reports it
        import tempfile
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.reps):
                h.launch(512 << 20, timeout_s=60)
        path = os.path.join(tempfile.mkdtemp(), "trace.json")
        prof.export_chrome_trace(path)
        ks = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel" and "layer_kernel" in e.get("name", "")]
        per = {}   # per GPU, in launch order
        for e in sorted(ks, key=lambda e: e["ts"]):
            per.setdefault(e.get("args", {}).get("device", 0), []).append(e["dur"])
        n = min(len(v) for v in per.values())
        durs = [max(v[i] for v in per.values()) for i in range(n)]   # a launch: its slowest GPU
        print(f"CUPTI layer_kernel duration, {n} launches: median {statistics.median(durs):.1f} us" + (
            f" (the slowest of {len(per)} GPUs: the first launched waits for the others at the start barrier); the fastest GPU "
            f"(the last launched): median {statistics.median(min(v[i] for v in per.values()) for i in range(n)):.1f} us"
            if len(per) > 1 else ""))
    if args.record:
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
