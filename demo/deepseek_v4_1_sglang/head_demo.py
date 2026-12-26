"""DeepSeek-V4.1-Flash's LM head as one static kernel (11-20, DSV41_HEAD=1 in dsv41_static_hook): the logits of a decode step.

  x [T, 5120] bf16      the final norm of the streams' collapse (inference/model.py Transformer.forward: hc_pre with the last
                        layer's FFN pre, then norm): the last MoE kernel's next input (its post, gamma = norm.weight)
  head_part             gemm_tile: x . head.weight^T for this GPU's vocab rows [r V, r V + V) (V = 129280 / GPUs, padded to whole
                        128-row blocks), fp32 K parts in slots (bf16 x bf16, fp32 accumulation; the official keeps the weight
                        in fp32 and multiplies x.float(): the same products, another order of the fp32 sums)
  head_sent             allreduce_send: each GPU's row of the parts' sum, bf16 (as SGLang's bf16 LM head output), to every GPU
  logits                gather_f32: [T, 129280] fp32 on every GPU (SGLang's next_token_logits_buffer, which its sampler reads)

python head_demo.py --gpus 4 --checkpoint DIR [--reps 30]   (logits against x . W^T in fp64, as bf16; the time of a launch)
"""
import argparse
import copy
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T = int(os.environ.get("STATIC_TOKENS", "8"))   # tokens (rows) per step: the kernel's T (8, 16, 32 or 64)
HID = 5120
KP = int(os.environ.get("DSV41_HEAD_KP", 1))        # the GEMM's K parts (11-20: 1: 253 tasks, at most 2 an SM: GEMM 52.6 us vs 58.2 at 2, about 61 at 4; a task costs about 2.75 us besides its bytes)
SEND = int(os.environ.get("DSV41_HEAD_SEND", 148))  # the sends' tasks
GQ = int(os.environ.get("DSV41_HEAD_GQ", 16))       # the gather's tasks a token
ARGMAX = os.environ.get("DSV41_HEAD_ARGMAX", "0") != "0"   # (11-20) the gather also stores each token's greedy next token
# (12.62.109) mega's target_lm_head_mxfp8: the vocabulary shard streamed as E4M3 codes + a UE8M0 scale per 32 columns (the
# checkpoint keeps head.weight in bf16). A numerics change: the codes are the bf16 values rounded to 8 bits of mantissa, so
# the logits move in their last bits; the greedy next token is what the runs check. 0 = the bf16 GEMM (the recorded arm).
HEAD_FP8 = os.environ.get("DSV41_HEAD_FP8", "0") != "0"
# (head-refine26, default off) DSV41_HEAD_FP8_REFINE=1, with DSV41_HEAD_FP8=1: keep the e4m3 head (half the weight bytes)
# and restore the exact greedy token by refining each GPU's top-K approximate logits with the original bf16 weight rows
# (moe_demo.head_nodes -> StaticMegakernel.head_fp8_refine_nodes, tasks/residual_add.cuh's head-refine branch). The
# original bf16 head_w stays logical row-major in HBM for the refine reads; only K rows a block are read.
HEAD_FP8_REFINE = os.environ.get("DSV41_HEAD_FP8_REFINE", "0") not in ("", "0")
HEAD_REFINE_K = int(os.environ.get("DSV41_HEAD_REFINE_K", "4"))


def _mxfp8(w: torch.Tensor):
    """bf16 [N, K] -> (E4M3 codes [N, K] u8, gemm_fp8_tile's scale chunks) as mega quantizes the head at load: one UE8M0
    scale a 32 x 32 block, the exponent ceil(log2(amax / 448)), the codes the block's values divided by it and rounded to
    nearest even (torch's cast), clamped to the format's range."""
    from mirage.mpk.static_megakernel import w8_scale_chunks
    n, k = w.shape
    assert n % 128 == 0 and k % 128 == 0, "whole 128 x 128 tiles"
    b = w.float().view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)).clamp_min(1e-30)
    e = torch.ceil(torch.log2(b / 448.0))                      # the power of two that brings amax inside 448
    codes = (w.float().view(n // 32, 32, k // 32, 32) / torch.pow(2.0, e)[:, None, :, None]) \
        .round().clamp(-448.0, 448.0).view(n, k).to(torch.float8_e4m3fn).view(torch.uint8)
    s8 = (e + 127.0).clamp(0.0, 254.0).to(torch.uint8)          # e8m0, bias 127
    return codes.contiguous(), w8_scale_chunks(s8.contiguous())


def head_tensors(read, tp: int, rank: int, dev, shared: dict = None, fp8: bool = None, refine: bool = None,
                 argmax: bool = None) -> dict:
    """GPU rank's tensors: its vocab rows of head.weight (bf16, zero rows to whole 128-row blocks), x and the logits. shared
    (11-21: a layer of another T): its head_w and logits' width instead of reading head.weight. fp8 (DSV41_DRAFT_HEAD_FP8):
    None = the module's HEAD_FP8 (DSV41_HEAD_FP8, target head); True/False = this call only (draft mtp.2 head). refine
    (DSV41_HEAD_FP8_REFINE): None = the module's HEAD_FP8_REFINE; True = keep the bf16 head_w logical row-major and set
    head_refine_k so moe_demo.head_nodes adds the exact top-K refine nodes (requires use_fp8, one GPU's vocab < 16384, no
    gather HEAD_ARGMAX). argmax: None = the module's ARGMAX; True = also allocate head_ids for gather_f32's fused argmax
    (target head only); False = no head_ids (draft heads and the refine-id path)."""
    use_fp8 = HEAD_FP8 if fp8 is None else bool(fp8)
    refine = (HEAD_FP8_REFINE if refine is None else bool(refine)) and use_fp8 and shared is None
    use_am = ARGMAX if argmax is None else bool(argmax)
    if refine:
        assert not use_am, "DSV41_HEAD_FP8_REFINE requires the gather argmax off"
        assert 1 <= HEAD_REFINE_K <= 63, "DSV41_HEAD_REFINE_K must be in 1 .. 63"
    if shared is not None:
        hw, n = shared["head_w"], shared["logits"].shape[1]
        hw_logical = hw
        # (DSV41_BF16_TILEMAJOR) a shared head_w is in the packed K64-chunk-major layout: unpack for the fp8 codes
        if os.environ.get("DSV41_BF16_TILEMAJOR", "0") == "1" and hw.shape[0] % 128 == 0 and hw.shape[1] % 128 == 0:
            from mirage.mpk.static_megakernel import tm_bf16_unpack
            hw_logical = tm_bf16_unpack(hw)
    else:
        w = read("head.weight")
        V = w.shape[0] // tp
        assert V * tp == w.shape[0] and w.shape[1] == HID, f"head.weight {tuple(w.shape)}"
        hw = torch.zeros(-(-V // 128) * 128, HID, dtype=torch.bfloat16)
        hw[:V] = w[rank * V:(rank + 1) * V]
        hw, n = hw.to(dev).contiguous(), tp * V
        hw_logical = hw
    w = {"head_w": hw, "x": torch.zeros(T, HID, dtype=torch.bfloat16, device=dev),
         "logits": torch.zeros(T, n, dtype=torch.float32, device=dev)}
    if refine:
        _V = n // tp
        assert tp == 8 and _V < (1 << 14) and _V % 8 == 0, \
            "DSV41_HEAD_FP8_REFINE: TP8 and a vocabulary shard < 16384 rows, multiple of 8"
        # a GPU tensor (the kernel tensor table only holds tensors); head_nodes reads its single value at build
        w["head_refine_k"] = torch.full((1,), HEAD_REFINE_K, dtype=torch.int32, device=dev)
    if use_fp8:
        hq, hs = _mxfp8(hw_logical)
        # (DSV41_W8_TILEMAJOR) K-tile-major layout for the w8tm gemm_fp8_tile weight map
        if os.environ.get("DSV41_W8_TILEMAJOR", "0") == "1" and hq.shape[0] % 128 == 0 and hq.shape[1] % 128 == 0:
            from mirage.mpk.static_megakernel import tm_fp8_pack
            hq = tm_fp8_pack(hq)
        w["head_w_q"], w["head_w_scales"] = hq, hs
    # (DSV41_BF16_TILEMAJOR) K64-chunk-major layout for the bf16tm gemm_tile weight map. With the refine the bf16
    # head_w is read row-wise by the refine task, so keep it logical row-major (the FP8 main pass uses head_w_q).
    if shared is None and not refine and os.environ.get("DSV41_BF16_TILEMAJOR", "0") == "1" and \
            hw.shape[0] % 128 == 0 and hw.shape[1] % 128 == 0:
        from mirage.mpk.static_megakernel import tm_bf16_pack
        w["head_w"] = tm_bf16_pack(hw)
    if use_am:
        w["head_ids"] = torch.zeros(T, dtype=torch.int32, device=dev)
    return w


def _moe_demo_module():
    """The deepseek_v4_1_moe.demo module of this head_demo's T: the T == 8 package module, or the STATIC_TOKENS = T
    copy (the same module name dsv41_static_layer._load_copy gives its T copy, so a T = 6 process shares it)."""
    if T == 8:
        sys.path.insert(0, os.path.dirname(HERE))
        from deepseek_v4_1_moe import demo as md
        return md
    name = f"deepseek_v4_1_moe.demo_t{T}"
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util
    path = os.path.join(os.path.dirname(HERE), "deepseek_v4_1_moe", "demo.py")
    old = os.environ.get("STATIC_TOKENS")
    os.environ["STATIC_TOKENS"] = str(T)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    finally:
        if old is None:
            os.environ.pop("STATIC_TOKENS", None)
        else:
            os.environ["STATIC_TOKENS"] = old
    return mod


def build_graph(mpk, w: dict, moe_demo=None) -> None:
    """moe_demo (impl13-headsplit): the T-matched deepseek_v4_1_moe.demo module whose head_nodes builds the graph
    (default: this module's T, see _moe_demo_module)."""
    md = moe_demo if moe_demo is not None else _moe_demo_module()
    t = {}
    a = lambda k: t.setdefault(k, mpk.attach_input(torch_tensor=w[k], name=k))
    md.head_nodes(mpk, a, w, "x")


def _plan_tables(mpk):
    """The plan grids and each node's tensor name (hand_plan and head_first_plan share them)."""
    from mirage.mpk import compiler
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: compiler.tname(mpk, n.outputs[0]) for n in nodes}
    Vp = next(n.inputs[1].dim(0) for n in nodes if names[n.graph_idx] == "head_part")
    grid = {"head_part": (Vp // 128, KP, 1), "head_sent": (SEND, 1, 1), "logits": (GQ, T, 1), "logits_am": (GQ, T, 1)}
    if "hx_q" in names.values():   # (12.62.109) DSV41_HEAD_FP8: the head's act_quant
        grid["hx_q"] = (T, 1, 1)
    if "head_topk" in names.values():   # (head-refine26) DSV41_HEAD_FP8_REFINE: top-K, exact bf16 refine, reduce
        grid.update({"head_topk": (T, 1, 1), "head_cand": (T, HEAD_REFINE_K, 1), "head_refine_ids": (T, 1, 1)})
    grids = {idx: grid[name] for idx, name in names.items()}
    return grids, names


def _node_tasks(grids, names, name):
    return [(idx, (x, y, 0)) for idx in grids if names[idx] == name
            for x in range(grids[idx][0]) for y in range(grids[idx][1])]


def hand_plan(mpk, sms: int) -> dict:
    """The GEMM's tasks over every SM in turn, then the sends (after the K parts they add), then the gathers."""
    grids, names = _plan_tables(mpk)
    tasks = lambda name: _node_tasks(grids, names, name)
    lists = [[] for _ in range(sms)]
    k = 0
    for name in ("hx_q", "head_part", "head_sent", "head_topk", "logits", "logits_am", "head_cand", "head_refine_ids"):
        for tk in tasks(name):
            lists[k % sms].append(tk)
            k += 1
    return {"grids": grids, "lists": [copy.deepcopy(lists) for _ in range(mpk.num_gpus)]}


def head_first_plan(mpk, sms: int) -> dict:
    """(impl13-headsplit) A PDL-friendly plan for the split L39 head kernel (T = 6, TP8: one 127-task GEMM, 6 hx_q,
    132 sends, 132 tails). One head GEMM task a SM as its FIRST task on SMs 0..len(head_part)-1, so its loader
    prefills min(nst, SMAX) weight stages during the previous kernel's tail; the hx_q act_quant tasks sit on the SMs
    without a GEMM (so no GEMM waits for a local act_quant before it may prefill); then one head_sent per SM; then the
    tail tasks one per SM in dependency order (head_topk, logits gather, head_cand, head_refine_ids). Every SM list
    keeps the node partial order (act_quant -> gemm -> send -> {topk, gather} -> cand -> refine), so
    check_deadlock_free passes; compile_plan falls back to hand_plan if this shape does not hold."""
    grids, names = _plan_tables(mpk)
    tasks = lambda nm: _node_tasks(grids, names, nm)
    hp, hx, hs = tasks("head_part"), tasks("hx_q"), tasks("head_sent")
    tails = tasks("head_topk") + tasks("logits") + tasks("logits_am") + tasks("head_cand") + tasks("head_refine_ids")
    if not hp or len(hp) >= sms or not hx or len(hs) != sms:
        raise ValueError(f"head_first plan: needs fewer head_part tasks than SMs (one per SM, with SMs left for hx_q) "
                         f"and one head_sent per SM (got {len(hp)} gemm for {sms} SMs, {len(hx)} hx_q, {len(hs)} send)")
    lists = [[] for _ in range(sms)]
    for i, tk in enumerate(hp):
        lists[i].append(tk)
    free = [sm for sm in range(sms) if not lists[sm]]
    for i, tk in enumerate(hx):
        lists[free[i % len(free)]].append(tk)
    for i, tk in enumerate(hs):
        lists[i].append(tk)
    for i, tk in enumerate(tails):
        lists[i % sms].append(tk)
    return {"grids": grids, "lists": [copy.deepcopy(lists) for _ in range(mpk.num_gpus)]}


def build(ws: list, out: str, extra_flags: list = None, profile: bool = False, device: int = 0, num_gpus: int = None,
          rank: int = None, exchange_pool=None, max_bufs: int = None, kernel_name: str = None, moe_demo=None,
          poll_ns: int = None, plan: str = "rr"):
    """As moe_demo.build: the kernel, each GPU's node buffers, the information from compile_plan.
    impl13-headsplit kwargs (defaults keep the T = 8 standalone head_demo/main() behavior): max_bufs, kernel_name
    (StaticMegakernel.static_kernel_name: the CUDA graph node's symbol), moe_demo (the T-matched demo module),
    poll_ns (mpk.poll_ns / cnt_poll_ns / data_poll_ns like moe_demo.build), plan "rr" (hand_plan) or "head_first"."""
    from mirage.mpk import compiler
    from mirage.mpk.static_megakernel import StaticMegakernel
    gpus = num_gpus or len(ws)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    if poll_ns is not None:
        mpk.poll_ns = int(poll_ns)
        mpk.cnt_poll_ns = int(os.environ.get("DSV41_CNT_POLL_NS", str(poll_ns)))
        mpk.data_poll_ns = int(os.environ.get("DSV41_DATA_POLL_NS", str(poll_ns)))
    if max_bufs:
        mpk.max_bufs = int(max_bufs)
    if kernel_name:
        mpk.static_kernel_name = str(kernel_name)
    build_graph(mpk, ws[0], moe_demo=moe_demo)
    if plan == "head_first":
        p = head_first_plan(mpk, sms)
    elif plan == "rr":
        p = hand_plan(mpk, sms)
    else:
        raise ValueError(f"head_demo.build: unknown plan {plan!r} (rr, head_first)")
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    nb = any("STATIC_NO_START_BARRIER" in f for f in (extra_flags or []))
    bufs = []
    for wg in ws:
        d = wg["x"].device
        bufs.append({compiler.tname(mpk, n.outputs[0]): torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8, device=d)
                     for n in nodes if n.info["out_buffer"] is not None and not n.info["exchange"] and
                     not (nb and n.info["out_buffer"](n)[1] >= 0 and not n.info["out_buffer"](n)[2])})
    sk = mpk.compile_static(paths, gpu_tensors=[{**wg, **bg} for wg, bg in zip(ws, bufs)], out_dir=os.path.join(out, "build"),
                            extra_flags=extra_flags, profile=profile, device=device,
                            **({} if rank is None else {"rank": rank, "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    for wg in ws:   # (moe_demo.build: every GPU's init stores land before any launch)
        torch.cuda.synchronize(wg["x"].device)
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)


def main():
    sys.path.insert(0, os.path.dirname(HERE))
    from deepseek_v4_1_csa2 import weights as attn_weights
    from mirage.mpk.static_harness import Harness
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--out", default="/tmp/head_demo")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--flag", action="append", default=[])
    ap.add_argument("--timeline", action="store_true", help="the timing build: each node's first start and last end, GPU 0")
    a = ap.parse_args()
    read = attn_weights.checkpoint_reader(a.checkpoint)
    devs = [torch.device("cuda", g) for g in range(a.gpus)]
    ws = [head_tensors(read, a.gpus, r, d) for r, d in enumerate(devs)]
    x = (torch.randn(T, HID, generator=torch.Generator().manual_seed(5)) * 1.0).bfloat16()
    for wg, d in zip(ws, devs):
        wg["x"].copy_(x.to(d))
    sk, bufs, info = build(ws, a.out, extra_flags=a.flag, profile=a.timeline)
    h = Harness(sk)
    h.launch(timeout_s=60)
    torch.cuda.synchronize()
    W = read("head.weight")
    ref = (x.double() @ W.double().T).to(torch.bfloat16).float()   # (each GPU's row as bf16, then fp32)
    got = [wg["logits"].cpu() for wg in ws]
    rel = ((got[0].double() - ref.double()).norm() / ref.double().norm()).item()
    eq = (got[0] == ref).float().mean().item()
    same = all(torch.equal(g, got[0]) for g in got[1:])
    am = (got[0].argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"logits relRMS {rel:.2e}, equal {eq:.4f}, argmax equal {am:.3f}, the same on every GPU {same}", flush=True)
    spans = []
    for _ in range(a.reps):
        h.launch(512 << 20, timeout_s=60)
        spans.append(h.span_us())
    spans.sort()
    if a.timeline:   # the last launch, GPU 0: per node the first start, the median task, the last end (after the start barrier)
        import json
        import statistics
        from mirage.mpk import compiler
        from mirage.mpk.cost_records import stamps_of_gpu
        sch = json.load(open(info["paths"][0]))
        names = {n.graph_idx: compiler.tname(info["mpk"], n.outputs[0]) for n in compiler.graph_nodes(info["mpk"])}
        bar = h.timing()[0][0]
        per = {}
        for t, v in stamps_of_gpu(sch, h.task_times()[0]).items():
            per.setdefault(names[sch["all_tasks"][t]["node"]], []).append(((v["start"] - bar) / 1e3, (v["end"] - bar) / 1e3))
        for nm, v in sorted(per.items(), key=lambda kv: max(e for _, e in kv[1])):
            print(f"  {nm:<10} tasks {len(v):>4} first start {min(s for s, _ in v):6.2f} median task "
                  f"{statistics.median(e - s for s, e in v):5.2f} last end {max(e for _, e in v):6.2f}", flush=True)
    again = all(torch.equal(wg["logits"].cpu(), got[0]) for wg in ws)
    print(f"head: median span {spans[len(spans) // 2]:.1f} us (min {spans[0]:.1f}); logits after {a.reps} launches the same "
          f"{again}", flush=True)
    if ARGMAX:   # the kernel's ids against torch.argmax of its own logits: a random x, x = 0 (every logit 0: index 0), and
        # a tie (token 0's best row, on whichever GPU, copied over row 5 of GPU 0: the earlier index wins)
        def ids_ok(tag):
            lg = [wg["logits"].cpu() for wg in ws]
            ok = all(torch.equal(wg["head_ids"].cpu().long(), lg[r].argmax(-1)) for r, wg in enumerate(ws))
            print(f"argmax {tag}: ids {ws[0]['head_ids'].cpu().tolist()}, torch.argmax {lg[0].argmax(-1).tolist()}, every GPU "
                  f"equal {ok}", flush=True)
            return ok
        ok = ids_ok("random x")
        for wg in ws:
            wg["x"].zero_()
        h.launch(timeout_s=60)
        torch.cuda.synchronize()
        ok = ids_ok("x = 0") and ok
        V = W.shape[0] // len(ws)
        for wg, d in zip(ws, devs):
            wg["x"].copy_(x.to(d))
        best = int(ref[0].argmax())
        if best > 5:
            row = ws[best // V]["head_w"][best % V].cpu()
            ws[0]["head_w"][5].copy_(row.to(devs[0]))
            h.launch(timeout_s=60)
            torch.cuda.synchronize()
            ok = ids_ok(f"tie (token 0's row {best} on GPU {best // V} copied to row 5 of GPU 0)") and ok
            ok = ok and int(ws[0]["head_ids"][0]) == 5
        print(f"argmax checks {'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
