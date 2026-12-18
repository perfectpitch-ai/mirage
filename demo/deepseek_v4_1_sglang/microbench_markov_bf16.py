#!/usr/bin/env python3
"""Isolated 1-GPU microbenchmark for DSV41_SPEC_MARKOV_BF16 (mk_tile_fused_bf16).

Loads the real bf16 markov head/embedding from the checkpoint, builds the patched preverify_fused .so, then:
  1. checks mk_tile_fused_bf16 bit-for-bit against mk_tile_fused on A_bf.float()/MW1_bf.float()
     (rev=0/1, fp32 and bf16 logits, NaN/tie/all-neg-inf edge cases, 132 and 2x blocks);
  2. times 5 dependent steps (as the tail graph runs them) with CUDA events per step, after flushing L2,
     for rev patterns [0,0,0,0,0] and [0,1,0,1,0], blocks 132 and 264, plus the fp32 mk_tile_fused chain;
  3. checks that the 5-step dt sequence and slog rows are bit-identical across all of those.

Runnable from anywhere next to the patched preverify_fused.py:
  DSV41_MARKOV_CKPT=/home/zhiyuan.xu/h100run/models/DeepSeek-V4.1-Flash-1017 \
    /home/zhiyuan.xu/venvs/ds41/bin/python microbench_markov_bf16.py
Env: DSV41_PV_DIR (dir with preverify_fused.py; default this script's dir),
     DSV41_SPEC_PV_BUILD_DIR (default /tmp/markov_bf16_microbench_build).
"""
import ctypes
import json
import os
import statistics
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("DSV41_PV_DIR", HERE))
os.environ.setdefault("DSV41_SPEC_PV_BUILD_DIR", os.path.join(tempfile.gettempdir(), "markov_bf16_microbench_build"))

import preverify_fused as pf  # noqa: E402

CKPT = os.environ.get("DSV41_MARKOV_CKPT", "/home/zhiyuan.xu/h100run/models/DeepSeek-V4.1-Flash-1017")
ND = 5


def P(t):
    if t is None:
        return ctypes.c_void_p(0)
    if isinstance(t, int):
        return ctypes.c_void_p(t)
    return ctypes.c_void_p(t.data_ptr())


def main():
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    lib = pf.build()
    s = torch.cuda.current_stream().cuda_stream
    idx_map = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    with safe_open(os.path.join(CKPT, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).contiguous()
    with safe_open(os.path.join(CKPT, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).contiguous()
    assert A.dtype == torch.bfloat16 and MW1.dtype == torch.bfloat16, (A.dtype, MW1.dtype)
    A32 = A.float().contiguous()
    MW1_32 = MW1.float().contiguous()
    V, K = A.shape
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    blocks = max(1, min(-(-V // 128), sm))
    print("head bf16 %s (%.2f MB), V=%d K=%d, blocks=%d, SM=%d, ckpt=%s"
          % (tuple(A.shape), A.numel() * 2 / 1e6, V, K, blocks, sm, CKPT), flush=True)

    def launch_fp32(idx, mv, lg, slog, dt, key, ticket):
        pf._check(lib.mk_tile_fused_launch(
            P(A32), P(MW1_32), P(idx), P(lg), P(slog), P(dt), P(mv), P(key), P(ticket),
            V, K, blocks, 1 if lg.dtype == torch.float32 else 0, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)),
            "mk_tile_fused")

    def make_bf16(idx, mv, lg, slog, dt, key, ticket, rev, nb):
        def f():
            pf._check(lib.mk_tile_fused_bf16_launch(
                P(A), P(MW1), P(idx), P(lg), P(slog), P(dt), P(mv), P(key), P(ticket),
                V, K, nb, 1 if lg.dtype == torch.float32 else 0, rev, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)),
                "mk_tile_fused_bf16")
        return f

    zero64 = lambda: torch.zeros(1, dtype=torch.uint64, device=dev)
    zero32 = lambda: torch.zeros(1, dtype=torch.int32, device=dev)

    # ---------------- 1. bit-equality vs the fp32 kernel ----------------
    print("\n[1] bit-equality mk_tile_fused_bf16 vs mk_tile_fused (A_bf.float()/MW1_bf.float())", flush=True)
    key, ticket = zero64(), zero32()
    bad = 0
    for trial in range(6):
        idx = torch.randint(0, MW1.shape[0], (1,), device=dev)
        lg = (torch.randn(V, device=dev) * 6).bfloat16().contiguous() if trial % 2 else (torch.randn(V, device=dev) * 6).contiguous()
        s32, m32 = torch.empty(V, device=dev), torch.empty(V, device=dev)
        d32 = torch.zeros(1, dtype=torch.int64, device=dev)
        key.zero_(); ticket.zero_()
        launch_fp32(idx, m32, lg, s32, d32, key, ticket)
        torch.cuda.synchronize()
        for rev in (0, 1):
            sb, mb = torch.empty(V, device=dev), torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev)
            key.zero_(); ticket.zero_()
            make_bf16(idx, mb, lg, sb, db, key, ticket, rev, blocks)()
            torch.cuda.synchronize()
            ok = (torch.equal(sb.view(torch.int32), s32.view(torch.int32))
                  and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0)
            bad += not ok
            if not ok:
                print("  MISMATCH trial %d rev %d fp32lg=%d: slog words %d, mv %d, dt %d/%d, ticket %d key %d"
                      % (trial, rev, lg.dtype == torch.float32,
                         int((sb.view(torch.int32) != s32.view(torch.int32)).sum()),
                         int((mb.view(torch.int32) != m32.view(torch.int32)).sum()),
                         int(db[0]), int(d32[0]), int(ticket[0]), int(key[0])), flush=True)
        if trial == 0 and blocks > 1:
            nb = blocks * 2
            sb, mb = torch.empty(V, device=dev), torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev)
            key.zero_(); ticket.zero_()
            make_bf16(idx, mb, lg, sb, db, key, ticket, 1, nb)()
            torch.cuda.synchronize()
            ok = (torch.equal(sb.view(torch.int32), s32.view(torch.int32))
                  and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0)
            bad += not ok
            if not ok:
                print("  MISMATCH blocks=%d rev=1" % nb, flush=True)
    # edge cases
    idx2 = torch.randint(0, MW1.shape[0], (1,), device=dev)
    mv_ref = torch.mv(A32, MW1_32[idx2[0]])
    base_lg = torch.randn(V, device=dev)
    edges = {
        "nan_mid": torch.where(torch.arange(V, device=dev) == 50000, torch.tensor(float("nan"), device=dev), base_lg),
        "nan_first": torch.where(torch.arange(V, device=dev) == 7, torch.tensor(float("nan"), device=dev), base_lg),
        "all_neg_inf": torch.full((V,), float("-inf"), device=dev),
        "tie": -mv_ref,
    }
    bad_edge = 0
    for name, lg2 in edges.items():
        ref2 = torch.add(lg2, mv_ref)
        key.zero_(); ticket.zero_()
        s32, m32 = torch.empty(V, device=dev), torch.empty(V, device=dev)
        d32 = torch.zeros(1, dtype=torch.int64, device=dev)
        launch_fp32(idx2, m32, lg2, s32, d32, key, ticket)
        for rev in (0, 1):
            sb, mb = torch.empty(V, device=dev), torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev)
            key.zero_(); ticket.zero_()
            make_bf16(idx2, mb, lg2, sb, db, key, ticket, rev, blocks)()
            torch.cuda.synchronize()
            if name.startswith("nan"):
                same = bool((torch.isnan(sb) == torch.isnan(s32)).all())
                fin = ~torch.isnan(s32)
                same = same and bool((sb.view(torch.int32)[fin] == s32.view(torch.int32)[fin]).all())
            else:
                same = torch.equal(sb, s32)
            ok = (same and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) == int(torch.argmax(ref2))
                  and int(ticket[0]) == 0 and int(key[0]) == 0)
            bad_edge += not ok
            if not ok:
                print("  EDGE MISMATCH %s rev %d: dt %d vs %d, torch %d"
                      % (name, rev, int(db[0]), int(d32[0]), int(torch.argmax(ref2))), flush=True)
    print("  unit mismatches: %d trials/cases, %d edge cases" % (bad, bad_edge), flush=True)

    # ---------------- 2. 5 dependent steps, per-step CUDA events ----------------
    print("\n[2] 5 dependent steps (lag = flush 256 MB L2, then 5 launches, CUDA event per step)", flush=True)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)   # 256 MB
    anchor = torch.randint(0, MW1.shape[0], (1,), device=dev)
    logits = [(torch.randn(V, device=dev) * 8).contiguous() for _ in range(ND)]
    slog = [torch.empty(V, device=dev) for _ in range(ND)]
    dt5 = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(ND)]
    key, ticket = zero64(), zero32()

    def step_callables(kind, revs, nb):
        calls = []
        for j in range(ND):
            idx_j = anchor if j == 0 else dt5[j - 1]
            if kind == "fp32":
                calls.append(lambda j=j, idx_j=idx_j: launch_fp32(idx_j, None, logits[j], slog[j], dt5[j], key, ticket))
            else:
                calls.append(make_bf16(idx_j, None, logits[j], slog[j], dt5[j], key, ticket, revs[j], nb))
        return calls

    def run_chain(kind, revs, nb, trials=3):
        res = []
        first_slog = first_dt = None
        self_same = True
        for _ in range(trials):
            for t in dt5:
                t.zero_()
            key.zero_(); ticket.zero_()
            _ = flush.sum()                      # read 256 MB: evicts the 60 MiB L2 (cold step 0)
            torch.cuda.synchronize()
            calls = step_callables(kind, revs, nb)
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(ND)]
            for j in range(ND):
                ev[j][0].record()
                calls[j]()
                ev[j][1].record()
            torch.cuda.synchronize()
            us = [ev[j][0].elapsed_time(ev[j][1]) * 1000.0 for j in range(ND)]
            res.append(us)
            sl = [t.clone() for t in slog]
            d = [int(t[0]) for t in dt5]
            if first_slog is None:
                first_slog, first_dt = sl, d
            else:
                self_same = self_same and d == first_dt and all(
                    torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(sl, first_slog))
        med = [statistics.median(r[j] for r in res) for j in range(ND)]
        return med, self_same, first_slog, first_dt

    configs = [
        ("fp32",        "fp32", [0] * ND,      blocks),
        ("bf16 rev0",   "bf16", [0] * ND,      blocks),
        ("bf16 pp",     "bf16", [j & 1 for j in range(ND)], blocks),
        ("fp32 b264",   "fp32", [0] * ND,      blocks * 2),
        ("bf16 r0 264", "bf16", [0] * ND,      blocks * 2),
        ("bf16 pp 264", "bf16", [j & 1 for j in range(ND)], blocks * 2),
    ]
    base_slog = base_dt = None
    all_ok = True
    for name, kind, revs, nb in configs:
        med, self_same, sl, d = run_chain(kind, revs, nb)
        if base_slog is None:
            base_slog, base_dt = sl, d
        cross = (d == base_dt and all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                                      for a, b in zip(sl, base_slog)))
        all_ok = all_ok and self_same and cross
        print("  %-12s pattern=%s blocks=%3d : steps %s  total %.1f us  dt=%s  slog/dt==fp32-baseline:%s"
              % (name, revs, nb, " ".join("%5.1f" % x for x in med), sum(med), d, cross), flush=True)
    print("  (step times not graph-captured: each includes ~1-4 us host launch latency; all configs alike)",
          flush=True)

    print("\nsummary: unit bad=%d edge bad=%d  5-step chain bit-identical across configs=%s" % (bad, bad_edge, all_ok))
    return 1 if (bad or bad_edge or not all_ok) else 0


if __name__ == "__main__":
    sys.exit(main())
