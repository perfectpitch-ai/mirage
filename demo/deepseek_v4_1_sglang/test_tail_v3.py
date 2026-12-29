#!/usr/bin/env python3
"""Bit-exactness test for pv_tail_fused3 (DSV41_TAIL_FUSED_V3) against pv_tail_fused on one GPU.

Run from the deepseek_v4_1_sglang demo dir after applying the patch:
    python test_tail_v3.py
Needs no checkpoint: it builds a fake two-layer peer-sharded Engram table layout (P=8 owners in one
allocation, w_bias/s_bias pointing at per-owner slices exactly as _PeerShards.connect does), random fp8
weights/scales (including 0xFF/NaN encodings), random hash tables and every plen regime, then compares every
output byte of pv_tail_fused_launch and pv_tail_fused3_launch.
"""
import ctypes
import sys

import torch

import preverify_fused as pf


def run_case(lib, n=4, heads=8, cols=24, layers=2, count=6, n_draft=5, plen_val=3,
             pad_id=129279, HC=4, N=6144, P=8, rows_per_owner=320, use_ax=True, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    Vtok = 129280
    # fake Engram tables: P owner shards inside one buffer; starts split the id space evenly
    starts = [j * rows_per_owner for j in range(P)]
    total_rows_eng = P * rows_per_owner
    w = torch.randint(0, 256, (total_rows_eng, 256), dtype=torch.uint8, device=dev)
    s = torch.randint(0, 256, (total_rows_eng, 8), dtype=torch.uint8, device=dev)
    # force a few 0xFF (NaN in e4m3) and zero-scale bytes through the dequant paths
    w[::17, :] = 0xFF
    s[::13, :] = 0
    wb = torch.tensor([w.data_ptr() + j * rows_per_owner * 256 - starts[j] * 256 for j in range(P)],
                      dtype=torch.int64, device=dev)
    sb = torch.tensor([s.data_ptr() + j * rows_per_owner * 8 - starts[j] * 8 for j in range(P)],
                      dtype=torch.int64, device=dev)
    st = torch.tensor(starts, dtype=torch.int64, device=dev)
    token_map = torch.randint(0, 1 << 20, (Vtok,), dtype=torch.int64, device=dev)
    mult = torch.randint(-(1 << 40), 1 << 40, (layers, n), dtype=torch.int64, device=dev)
    # primes small enough that hash id = roll % prime + offset stays inside the fake table
    primes = torch.randint(100, max(120, rows_per_owner), (layers, n - 1, heads), dtype=torch.int64, device=dev)
    offsets = torch.randint(0, rows_per_owner // 2, (layers, cols), dtype=torch.int64, device=dev)
    prefix = torch.randint(0, Vtok, (max(n - 1, 1),), dtype=torch.int64, device=dev)
    anchor = torch.randint(0, Vtok, (1,), dtype=torch.int64, device=dev)
    dt = torch.randint(0, Vtok, (n_draft,), dtype=torch.int64, device=dev)
    plen = torch.tensor([plen_val], dtype=torch.int64, device=dev)
    emb = (torch.randn(64, N, device=dev) * 2.0).bfloat16()
    g = torch.rand(N, device=dev) + 0.5
    eps = 1e-6
    hcols = [torch.empty(count, cols, dtype=torch.int64, device=dev) for _ in range(layers)]
    rows = [int(t.numel()) for t in hcols]
    out0 = torch.empty(count, cols, 256, dtype=torch.bfloat16, device=dev)
    out1 = torch.empty(count, cols, 256, dtype=torch.bfloat16, device=dev)
    rows0, rows1 = int(hcols[0].numel()), int(hcols[1].numel())

    def alloc():
        return dict(
            emb=emb, g=g, eps=eps,
            x=torch.empty(count, N, dtype=torch.bfloat16, device=dev),
            zeros_R=torch.empty(count, HC, N, dtype=torch.bfloat16, device=dev),
            ax=torch.empty(count, N, dtype=torch.bfloat16, device=dev) if use_ax else None,
            aR=torch.empty(count, HC, N, dtype=torch.bfloat16, device=dev) if use_ax else None,
            ids=torch.empty(count, dtype=torch.int64, device=dev),
            out0=torch.empty_like(out0), out1=torch.empty_like(out1),
        )
    a, b = alloc(), alloc()
    outs = [a, b]
    for fn, o in ((lib.pv_tail_fused_launch, a), (lib.pv_tail_fused3_launch, b)):
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        P_ = ctypes.c_void_p
        rc = fn(
            P_(o["emb"].data_ptr()), P_(o["g"].data_ptr()), o["eps"],
            P_(o["x"].data_ptr()), P_(o["zeros_R"].data_ptr()),
            P_(o["ax"].data_ptr()) if o["ax"] is not None else P_(0),
            P_(o["aR"].data_ptr()) if o["aR"] is not None else P_(0),
            N, HC, count, P_(o["ids"].data_ptr()),
            P_(anchor.data_ptr()), P_(dt.data_ptr()), n_draft,
            P_(prefix.data_ptr()), P_(plen.data_ptr()),
            P_(token_map.data_ptr()), P_(mult.data_ptr()), P_(primes.data_ptr()), P_(offsets.data_ptr()),
            pad_id, n, layers, heads, cols,
            0, P_(o["out0"].data_ptr()), P_(wb.data_ptr()), P_(sb.data_ptr()), P_(st.data_ptr()), rows0, P,
            1, P_(o["out1"].data_ptr()), P_(wb.data_ptr()), P_(sb.data_ptr()), P_(st.data_ptr()), rows1, P,
            stream)
        if rc != 0:
            raise RuntimeError("launch failed rc=%d" % rc)
    torch.cuda.synchronize()
    bad = []
    for k in ("x", "zeros_R", "ids", "out0", "out1"):
        if not torch.equal(a[k].view(torch.int8), b[k].view(torch.int8)):
            bad.append((k, int((a[k] != b[k]).sum())))
    for k in ("ax", "aR"):
        if a[k] is not None and not torch.equal(a[k].view(torch.int8), b[k].view(torch.int8)):
            bad.append((k, int((a[k] != b[k]).sum())))
    return bad


def main():
    lib = pf.build(verbose=True)
    failures = 0
    cases = []
    for plen_val in (0, 1, 2, 3, 10, 500):
        for seed in range(3):
            cases.append(dict(plen_val=plen_val, seed=seed))
    cases += [dict(plen_val=3, seed=7, count=4), dict(plen_val=3, seed=8, count=6, n_draft=5),
              dict(plen_val=3, seed=9, use_ax=False, n=3, heads=8, cols=16),
              dict(plen_val=1, seed=10, rows_per_owner=200, pad_id=12345)]
    for i, kw in enumerate(cases):
        bad = run_case(lib, **kw)
        if bad:
            failures += 1
            print("FAIL case %d %s: %s" % (i, kw, bad))
        else:
            print("ok case %d %s" % (i, kw))
    print("tail v3 bit-exactness: %d of %d cases differ" % (failures, len(cases)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
