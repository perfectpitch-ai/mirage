#!/usr/bin/env python3
"""Standalone 8-rank correctness + latency test for DSV41_SPEC_MARKOV_SHARD.

Run on the remote H100 box (owner, when the GPUs are free), from the directory holding the
patched preverify_fused.py (or with DSV41_PV_DIR pointing at it):

    torchrun --nproc_per_node 8 test_markov_shard_8gpu.py \
        [--ckpt /home/zhiyuan.xu/h100run/models/DeepSeek-V4.1-Flash-1017] [--no-fp32]

What it checks (all on the real checkpoint bf16 head [129280, 256] / embed, 8 GPUs):
  1. single-step bit equality of mv / slog slice / dt against the full-head mk_tile_fused_bf16
     kernel (and, with --fp32, against the fp32 mk_tile_fused kernel), mode A and mode B.
  2. 5 dependent steps (each step's dt feeds the next step's MW1 row) back-to-back on the stream,
     bit-equal dt and slog slice to the full-head 5-step chain on every rank; dt identical on all
     8 ranks; key/ticket left zero; seq advanced by 5.
  3. edge cases on the real head: NaN in one/multiple shards, NaN vs +inf, ties across shards and
     within a shard (constructed with logits = -mv so the summed logits are exactly +-0), all
     -inf, a single finite maximum in the last shard, and a 5-step dependent chain mixing them.
     Both mode A and mode B; compared to the full-head kernel and to the expected index.
  4. CUDA graph capture/replay (the tail-graph pattern: eager warm-up -> capture -> replay),
     including three back-to-back replays without host sync, for mode A and mode B; verifies
     bit-equal results and that the seq counters stay in lockstep (+5 per execution, +0 at
     capture).
  5. multi-slab blocks override (blocks=64 -> nslab=2, rev=0/1) bit equality.
  6. latency: 5-step chain per block (CUDA events, all 8 ranks participating, max rank time):
     full-head bf16 reference, shard mode A, shard mode B; per-step breakdown of one chain.

Every rank executes identical kernel-launch sequences; failures are collected and reported at the
end so one rank never abandons the others inside a spin.
"""
import argparse
import ctypes
import json
import os
import sys
import time

import torch
import torch.distributed as dist


def _find_src():
    cands = [os.environ.get("DSV41_PV_DIR"), os.path.dirname(os.path.abspath(__file__)),
             os.getcwd(), "/home/zhiyuan.xu/mirage/demo/deepseek_v4_1_sglang"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "preverify_fused.py")):
            return c
    raise SystemExit("test_markov_shard: preverify_fused.py not found; set DSV41_PV_DIR")


SRC_DIR = _find_src()
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

os.environ.setdefault("DSV41_MARKOV_CKPT", "/home/zhiyuan.xu/h100run/models/DeepSeek-V4.1-Flash-1017")
os.environ.setdefault("DSV41_SPEC_MARKOV_SHARD_TIMEOUT", "10.0")

import preverify_fused as pv  # noqa: E402

P = lambda t: ctypes.c_void_p(t.data_ptr()) if torch.is_tensor(t) else ctypes.c_void_p(t)
NULL = ctypes.c_void_p(0)

V = K = ROWS = ROW_BASE = None
DEV = None
RANK = WORLD = 0
ERRORS = []


def note(msg, rank0=False):
    if rank0 and RANK == 0:
        print(msg, flush=True)


def fail(msg):
    ERRORS.append("r%d: %s" % (RANK, msg))


def sync_all():
    torch.cuda.synchronize(DEV)
    dist.barrier()


def bit_same(a, b):
    return a.shape == b.shape and bool(torch.equal(a.contiguous().view(torch.int32),
                                                   b.contiguous().view(torch.int32)))


def slog_same(a, b):
    if a.shape != b.shape:
        return False
    if bool(torch.equal(a.view(torch.int32), b.view(torch.int32))):
        return True
    na, nb = torch.isnan(a), torch.isnan(b)
    return bool((na == nb).all()) and bool((a.view(torch.int32)[~na] == b.view(torch.int32)[~na]).all())


def launch_full(lib, A, MW1, idx, lg, slog, dt, mv, key, ticket, lg_f32, rev, blocks=132):
    rc = lib.mk_tile_fused_bf16_launch(
        P(A), P(MW1), P(idx), P(lg), P(slog) if slog is not None else NULL,
        P(dt), P(mv) if mv is not None else NULL, P(key), P(ticket),
        V, K, blocks, lg_f32, rev, P(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError("mk_tile_fused_bf16_launch failed: %d" % rc)


def full_step_fp32(lib, A32, MW1_32, idx, lg, slog, dt, mv, key, ticket, lg_f32, blocks=132):
    rc = lib.mk_tile_fused_launch(
        P(A32), P(MW1_32), P(idx), P(lg), P(slog) if slog is not None else NULL,
        P(dt), P(mv) if mv is not None else NULL, P(key), P(ticket),
        V, K, blocks, lg_f32, P(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        raise RuntimeError("mk_tile_fused_launch failed: %d" % rc)


def full_chain(lib, A, MW1, logits, anchor, rev_pattern=(0,) * 5, lg_f32=1, blocks=132, mv_out=None):
    n = logits.shape[0]
    slog = torch.empty(n, V, dtype=torch.float32, device=DEV)
    dt = torch.zeros(n, dtype=torch.int64, device=DEV)
    key = torch.zeros(n, dtype=torch.uint64, device=DEV)
    ticket = torch.zeros(n, dtype=torch.int32, device=DEV)
    idx = anchor
    for j in range(n):
        launch_full(lib, A, MW1, idx, logits[j], slog[j], dt[j:j + 1], None,
                    key[j:j + 1], ticket[j:j + 1], lg_f32, rev_pattern[j], blocks)
        idx = dt[j:j + 1]
    return slog, dt, key, ticket


def shard_launch(lib, sh, A_shard, idx, lg_slice, slog_slice, dt_slice, mv_slice, key_slice,
                 ticket_slice, blocks, lg_f32, rev, mode, stream_ptr):
    mode_i = 1 if mode == "B" else 0
    rc = lib.mk_shard_bf16_launch(
        P(A_shard), P(sh["X_bf"]), P(idx), P(lg_slice), P(slog_slice) if slog_slice is not None else NULL,
        P(dt_slice), P(mv_slice) if mv_slice is not None else NULL, P(key_slice), P(ticket_slice),
        ROWS, K, blocks, lg_f32, rev, ROW_BASE, V, P(sh["ptrs"]), ctypes.c_void_p(sh["seq_ptr"]),
        int(sh["rank"]), int(sh["world"]), mode_i, int(sh["timeout_cycles"]), ctypes.c_void_p(stream_ptr))
    if rc != 0:
        raise RuntimeError("mk_shard_bf16_launch failed: %d" % rc)
    if mode == "B":
        sh["handle"].barrier(int(sh.get("barrier_channel", 5)))
        rc = lib.mk_shard_combine_launch(
            P(sh["ptrs"]), ctypes.c_void_p(sh["seq_ptr"]), P(dt_slice), int(sh["world"]),
            int(sh["timeout_cycles"]), ctypes.c_void_p(stream_ptr))
        if rc != 0:
            raise RuntimeError("mk_shard_combine_launch failed: %d" % rc)


def shard_chain(lib, sh, logits, anchor, mode="A", blocks=132, rev_pattern=(0,) * 5, lg_f32=1,
                slog_out=None, dt_out=None, key=None, ticket=None):
    n = logits.shape[0]
    if slog_out is None:
        slog_out = torch.empty(n, ROWS, dtype=torch.float32, device=DEV)
    if dt_out is None:
        dt_out = torch.zeros(n, dtype=torch.int64, device=DEV)
    if key is None:
        key = torch.zeros(n, dtype=torch.uint64, device=DEV)
    if ticket is None:
        ticket = torch.zeros(n, dtype=torch.int32, device=DEV)
    idx = anchor
    stream = torch.cuda.current_stream().cuda_stream
    base = ROW_BASE
    for j in range(n):
        lg_slice = logits[j, base:base + ROWS]
        shard_launch(lib, sh, sh["A_shard"], idx, lg_slice, slog_out[j], dt_out[j:j + 1], None,
                     key[j:j + 1], ticket[j:j + 1], blocks, lg_f32, rev_pattern[j], mode, stream)
        idx = dt_out[j:j + 1]
    return slog_out, dt_out, key, ticket


def all_ranks_same(t):
    gathered = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(gathered, t.contiguous())
    for i in range(1, WORLD):
        if not torch.equal(gathered[0], gathered[i]):
            return False
    return True


def make_logits(n=5, seed=123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(n, V, generator=g).to(DEV).contiguous()


def main():
    global V, K, ROWS, ROW_BASE, DEV, RANK, WORLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DSV41_MARKOV_CKPT"))
    ap.add_argument("--no-fp32", action="store_true")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    RANK = dist.get_rank()
    WORLD = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", RANK))
    torch.cuda.set_device(local_rank)
    DEV = torch.device("cuda", local_rank)
    assert WORLD == 8, "test needs torchrun --nproc_per_node 8 (world=%d)" % WORLD

    ckpt = args.ckpt
    from safetensors import safe_open
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A_full = h.get_slice("mtp.2.markov_head.head.weight")[:].to(DEV).contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(DEV).contiguous()
    assert A_full.dtype == torch.bfloat16 and MW1.dtype == torch.bfloat16, (A_full.dtype, MW1.dtype)
    V, K = A_full.shape
    assert V == 129280 and K == 256 and V % WORLD == 0, (V, K)
    ROWS = V // WORLD
    ROW_BASE = RANK * ROWS
    A_shard = A_full[ROW_BASE:ROW_BASE + ROWS]
    assert A_shard.is_contiguous() and A_shard.data_ptr() == A_full.data_ptr() + ROW_BASE * 512
    torch.manual_seed(1)  # fixed per-rank reference anchor; broadcast below from rank 0

    lib = pv.build()
    sh = pv.markov_shard_alloc(dist.group.WORLD, DEV, V, K, want=True)
    if sh is None:
        print("rank %d: markov_shard_alloc returned None" % RANK, flush=True)
        dist.destroy_process_group()
        sys.exit(2)
    sh["A_shard"] = A_shard
    sh["X_bf"] = MW1
    seq0 = int(sh["seq_view"].item())
    dist.barrier()
    note("[shard] rank=%d rows=%d base=%d seq0=%d buf_ptrs=%s" %
         (RANK, ROWS, ROW_BASE, seq0, [hex(p) for p in sh["ptrs"].tolist()] if RANK == 0 else "..."), rank0=True)

    # ---------------- anchor + logits (identical on all ranks) ----------------
    anchor = torch.tensor([12345], dtype=torch.int64, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(7)
    logits = torch.randn(5, V, generator=g).to(DEV).contiguous()
    rev_alt = (0, 1, 0, 1, 0)

    # ---------------- reference full-head 5-step chain (bf16) + fp32 cross-check ----------------
    dist.barrier(); torch.cuda.synchronize()
    slog_ref, dt_ref, key_ref, tick_ref = full_chain(lib, A_full, MW1, logits, anchor, rev_alt)
    torch.cuda.synchronize()
    if not bool((tick_ref == 0).all() and (key_ref == 0).all()):
        fail("full-head reference left key/ticket nonzero")
    if not all_ranks_same(dt_ref):
        fail("full-head reference dt differs across ranks (unexpected)")

    if not args.no_fp32:
        A32 = A_full.float().contiguous()
        MW1_32 = MW1.float().contiguous()
        slog32 = torch.empty(V, dtype=torch.float32, device=DEV)
        m32 = torch.empty(V, dtype=torch.float32, device=DEV)
        d32 = torch.zeros(1, dtype=torch.int64, device=DEV)
        k32 = torch.zeros(1, dtype=torch.uint64, device=DEV)
        t32 = torch.zeros(1, dtype=torch.int32, device=DEV)
        dist.barrier(); torch.cuda.synchronize()
        full_step_fp32(lib, A32, MW1_32, anchor, logits[0], slog32, d32, m32, k32, t32, 1)
        torch.cuda.synchronize()
        if not slog_same(slog32, slog_ref[0]) or int(d32[0]) != int(dt_ref[0]):
            fail("phase-1 bf16 full-head differs from fp32 full-head on this checkpoint")
        del A32, MW1_32, slog32, m32, d32, k32, t32
        torch.cuda.empty_cache()
    # mv for tie construction must be the kernel's exact v (s = v + (-v) is then exactly +-0):
    # run the full-head bf16 kernel with zero logits and keep its mv output.
    mv_full = torch.empty(V, dtype=torch.float32, device=DEV)
    z_lg = torch.zeros(V, dtype=torch.float32, device=DEV)
    z_slog = torch.empty(V, dtype=torch.float32, device=DEV)
    z_dt = torch.zeros(1, dtype=torch.int64, device=DEV)
    z_k = torch.zeros(1, dtype=torch.uint64, device=DEV)
    z_t = torch.zeros(1, dtype=torch.int32, device=DEV)
    launch_full(lib, A_full, MW1, anchor, z_lg, z_slog, z_dt, mv_full, z_k, z_t, 1, 0)
    torch.cuda.synchronize()

    # ---------------- 1. single-step mv/slog/dt bit equality, mode A and B ----------------
    for mode in ("A", "B"):
        dist.barrier(); torch.cuda.synchronize()
        slog_full = torch.empty(V, dtype=torch.float32, device=DEV)
        mv_f = torch.empty(V, dtype=torch.float32, device=DEV)
        dt_f = torch.zeros(1, dtype=torch.int64, device=DEV)
        kf = torch.zeros(1, dtype=torch.uint64, device=DEV)
        tf = torch.zeros(1, dtype=torch.int32, device=DEV)
        launch_full(lib, A_full, MW1, anchor, logits[0], slog_full, dt_f, mv_f, kf, tf, 1, 0)
        torch.cuda.synchronize()

        slog_s = torch.empty(ROWS, dtype=torch.float32, device=DEV)
        mv_s = torch.empty(ROWS, dtype=torch.float32, device=DEV)
        dt_s = torch.zeros(1, dtype=torch.int64, device=DEV)
        ks = torch.zeros(1, dtype=torch.uint64, device=DEV)
        ts = torch.zeros(1, dtype=torch.int32, device=DEV)
        dist.barrier(); torch.cuda.synchronize()
        stream = torch.cuda.current_stream().cuda_stream
        shard_launch(lib, sh, A_shard, anchor, logits[0, ROW_BASE:ROW_BASE + ROWS], slog_s, dt_s, mv_s,
                     ks, ts, 132, 1, 0, mode, stream)
        torch.cuda.synchronize()
        if not bit_same(mv_s, mv_f[ROW_BASE:ROW_BASE + ROWS]):
            fail("mode %s single step: mv slice differs (%d words)" % (
                mode, int((mv_s.view(torch.int32) != mv_f[ROW_BASE:ROW_BASE + ROWS].view(torch.int32)).sum())))
        if not slog_same(slog_s, slog_full[ROW_BASE:ROW_BASE + ROWS]):
            fail("mode %s single step: slog slice differs" % mode)
        if int(dt_s[0]) != int(dt_f[0]):
            fail("mode %s single step: dt %d vs full-head %d" % (mode, int(dt_s[0]), int(dt_f[0])))
        if int(ks[0]) != 0 or int(ts[0]) != 0:
            fail("mode %s single step: key/ticket left nonzero (%d/%d)" % (mode, int(ks[0]), int(ts[0])))

    # ---------------- 2. 5-step dependent chain, mode A and B ----------------
    for mode in ("A", "B"):
        dist.barrier(); torch.cuda.synchronize()
        seq_before = int(sh["seq_view"].item())
        slog_s, dt_s, key_s, tick_s = shard_chain(lib, sh, logits, anchor, mode=mode, blocks=132, rev_pattern=rev_alt)
        torch.cuda.synchronize()
        dt_ref_host = dt_ref.tolist()
        if not bool((tick_s == 0).all() and (key_s == 0).all()):
            fail("mode %s chain: key/ticket nonzero" % mode)
        if not all_ranks_same(dt_s):
            fail("mode %s chain: dt differs across ranks: %s" % (mode, dt_s.tolist()))
        if dt_s.tolist() != dt_ref_host:
            fail("mode %s chain: dt %s vs full-head %s" % (mode, dt_s.tolist(), dt_ref_host))
        if not slog_same(slog_s, slog_ref[:, ROW_BASE:ROW_BASE + ROWS]):
            fail("mode %s chain: slog slice differs" % mode)
        seq_after = int(sh["seq_view"].item())
        if seq_after != seq_before + 5:
            fail("mode %s chain: seq %d -> %d (expected +5)" % (mode, seq_before, seq_after))
    note("[test] 5-step chain: mode A/B bit-equal dt, slog slice, seq +5", rank0=True)

    # ---------------- 3. edge cases (single steps + 5-step mixed chain), modes A and B ----------------
    base = logits[0].clone()
    nan = float("nan")
    r_a = ROW_BASE  # rank-local rows in other shards are picked globally below
    r_rank0, r_rank2, r_rank3, r_rank5, r_rank6, r_rank7 = 7, 40000, 50000, 90000, 100000, 129279
    r_same_a, r_same_b = 81000, 85000  # both in rank 5 (80800..96959)

    def lg_nan(rows):
        x = base.clone()
        for r in rows:
            x[r] = nan
        return x

    tie = torch.full((V,), -float("inf"), device=DEV)
    tie[40013] = -mv_full[40013]          # rank 2 (32320..48479): 40013
    tie[96967] = -mv_full[96967]          # rank 6 (96960..113119): 96967
    tie_same = torch.full((V,), -float("inf"), device=DEV)
    tie_same[r_same_a] = -mv_full[r_same_a]
    tie_same[r_same_b] = -mv_full[r_same_b]

    lg_one7 = torch.full((V,), -float("inf"), device=DEV)
    lg_one7[r_rank7] = 0.0
    lg_inf = base.clone()
    lg_inf[90000] = nan
    lg_inf[20000] = float("inf")

    edge_cases = [
        ("nan_mid", lg_nan([r_rank3]), r_rank3),
        ("nan_first_two", lg_nan([r_rank7, r_rank6]), r_rank7),
        ("nan_last", lg_nan([r_rank7]), r_rank7),
        ("nan_vs_inf", lg_inf, 90000),
        ("tie_cross_shard", tie, 40013),
        ("tie_same_shard", tie_same, r_same_a),
        ("zero_tie_all", -mv_full.contiguous(), 0),
        ("all_neg_inf", torch.full((V,), -float("inf"), device=DEV), 0),
        ("finite_one_last_shard", lg_one7, r_rank7),
    ]
    for name, lg, expect in edge_cases:
        dist.barrier(); torch.cuda.synchronize()
        slog_f = torch.empty(V, dtype=torch.float32, device=DEV)
        dt_f = torch.zeros(1, dtype=torch.int64, device=DEV)
        kf = torch.zeros(1, dtype=torch.uint64, device=DEV)
        tf = torch.zeros(1, dtype=torch.int32, device=DEV)
        launch_full(lib, A_full, MW1, anchor, lg, slog_f, dt_f, None, kf, tf, 1, 0)
        torch.cuda.synchronize()
        if int(dt_f[0]) != expect:
            fail("edge %s: full-head kernel dt %d != expected %d" % (name, int(dt_f[0]), expect))
        for mode in ("A", "B"):
            slog_s = torch.empty(ROWS, dtype=torch.float32, device=DEV)
            dt_s = torch.zeros(1, dtype=torch.int64, device=DEV)
            ks = torch.zeros(1, dtype=torch.uint64, device=DEV)
            ts = torch.zeros(1, dtype=torch.int32, device=DEV)
            dist.barrier(); torch.cuda.synchronize()
            stream = torch.cuda.current_stream().cuda_stream
            shard_launch(lib, sh, A_shard, anchor, lg[ROW_BASE:ROW_BASE + ROWS], slog_s, dt_s, None,
                         ks, ts, 132, 1, 0, mode, stream)
            torch.cuda.synchronize()
            if int(dt_s[0]) != expect or int(dt_s[0]) != int(dt_f[0]):
                fail("edge %s mode %s: dt %d vs full-head %d (expected %d)" % (name, mode, int(dt_s[0]), int(dt_f[0]), expect))
            if not slog_same(slog_s, slog_f[ROW_BASE:ROW_BASE + ROWS]):
                fail("edge %s mode %s: slog slice differs" % (name, mode))
    # 5-step dependent chain mixing the edge logits
    logits_edge = torch.stack([edge_cases[i][1] for i in (0, 4, 1, 8, 7)], dim=0).contiguous()
    dist.barrier(); torch.cuda.synchronize()
    slog_ef, dt_ef, _, _ = full_chain(lib, A_full, MW1, logits_edge, anchor, rev_alt)
    torch.cuda.synchronize()
    for mode in ("A", "B"):
        dist.barrier(); torch.cuda.synchronize()
        slog_es, dt_es, _, _ = shard_chain(lib, sh, logits_edge, anchor, mode=mode, blocks=132, rev_pattern=rev_alt)
        torch.cuda.synchronize()
        if dt_es.tolist() != dt_ef.tolist():
            fail("edge 5-step chain mode %s: dt %s vs full-head %s" % (mode, dt_es.tolist(), dt_ef.tolist()))
        if not slog_same(slog_es, slog_ef[:, ROW_BASE:ROW_BASE + ROWS]):
            fail("edge 5-step chain mode %s: slog slice differs" % mode)
    note("[test] edge cases (9 single steps + mixed 5-step chain): mode A/B match full-head and expected", rank0=True)

    # ---------------- 4. multi-slab blocks=64, rev=0/1 ----------------
    for blocks in (64,):
        for rev in (0, 1):
            dist.barrier(); torch.cuda.synchronize()
            slog_f = torch.empty(V, dtype=torch.float32, device=DEV)
            dt_f = torch.zeros(1, dtype=torch.int64, device=DEV)
            kf = torch.zeros(1, dtype=torch.uint64, device=DEV)
            tf = torch.zeros(1, dtype=torch.int32, device=DEV)
            launch_full(lib, A_full, MW1, anchor, logits[1], slog_f, dt_f, None, kf, tf, 1, rev, blocks=132)
            torch.cuda.synchronize()
            slog_s = torch.empty(ROWS, dtype=torch.float32, device=DEV)
            dt_s = torch.zeros(1, dtype=torch.int64, device=DEV)
            ks = torch.zeros(1, dtype=torch.uint64, device=DEV)
            ts = torch.zeros(1, dtype=torch.int32, device=DEV)
            dist.barrier(); torch.cuda.synchronize()
            shard_launch(lib, sh, A_shard, anchor, logits[1, ROW_BASE:ROW_BASE + ROWS], slog_s, dt_s, None,
                         ks, ts, blocks, 1, rev, "A", torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            if int(dt_s[0]) != int(dt_f[0]) or not slog_same(slog_s, slog_f[ROW_BASE:ROW_BASE + ROWS]):
                fail("blocks=%d rev=%d: dt %d vs %d or slog differs" % (blocks, rev, int(dt_s[0]), int(dt_f[0])))
        dist.barrier(); torch.cuda.synchronize()
        slog_s, dt_s, _, _ = shard_chain(lib, sh, logits, anchor, mode="A", blocks=blocks, rev_pattern=rev_alt)
        torch.cuda.synchronize()
        if dt_s.tolist() != dt_ref.tolist() or not slog_same(slog_s, slog_ref[:, ROW_BASE:ROW_BASE + ROWS]):
            fail("blocks=%d 5-step chain differs" % blocks)
    note("[test] blocks=64 (nslab=2) rev=0/1: bit-equal", rank0=True)

    # ---------------- 5. CUDA graph capture / replay ----------------
    def graph_test(mode):
        n = 5
        lg = logits.clone()
        ref_s, ref_d, _, _ = full_chain(lib, A_full, MW1, lg, anchor, rev_alt)
        torch.cuda.synchronize()
        slog_g = torch.empty(n, ROWS, dtype=torch.float32, device=DEV)
        dt_g = torch.zeros(n, dtype=torch.int64, device=DEV)
        key_g = torch.zeros(n, dtype=torch.uint64, device=DEV)
        tick_g = torch.zeros(n, dtype=torch.int32, device=DEV)

        def run():
            shard_chain(lib, sh, lg, anchor, mode=mode, blocks=132, rev_pattern=rev_alt,
                        slog_out=slog_g, dt_out=dt_g, key=key_g, ticket=tick_g)

        dist.barrier(); torch.cuda.synchronize()
        seq_a = int(sh["seq_view"].item())
        # warm-up on a side stream (the DraftStageGraph pattern), then capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        seq_b = int(sh["seq_view"].item())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        torch.cuda.synchronize()
        seq_c = int(sh["seq_view"].item())
        if seq_b != seq_a + 5 or seq_c != seq_b:
            fail("graph mode %s: seq warmup/capture %d -> %d -> %d (expected +5, +0)" % (mode, seq_a, seq_b, seq_c))
        if dt_g.tolist() != ref_d.tolist() or not slog_same(slog_g, ref_s[:, ROW_BASE:ROW_BASE + ROWS]):
            fail("graph mode %s: warm-up result differs" % mode)
        # 3 replays, the first two back-to-back without a host sync between them
        for rep in range(3):
            dist.barrier()
            torch.cuda.synchronize()
            dt_g.zero_(); slog_g.fill_(float("nan"))
            g.replay()
            if rep == 0:
                g.replay()
            torch.cuda.synchronize()
            if rep == 0:
                pass
            elif dt_g.tolist() != ref_d.tolist():
                fail("graph mode %s replay %d: dt %s vs %s" % (mode, rep, dt_g.tolist(), ref_d.tolist()))
            if rep == 0:
                # after two replays dt_g holds the second replay's identical result
                if dt_g.tolist() != ref_d.tolist():
                    fail("graph mode %s two back-to-back replays: dt %s vs %s" % (mode, dt_g.tolist(), ref_d.tolist()))
                if not slog_same(slog_g, ref_s[:, ROW_BASE:ROW_BASE + ROWS]):
                    fail("graph mode %s two back-to-back replays: slog differs" % mode)
                continue
            if not slog_same(slog_g, ref_s[:, ROW_BASE:ROW_BASE + ROWS]):
                fail("graph mode %s replay %d: slog differs" % (mode, rep))
        seq_d = int(sh["seq_view"].item())
        if seq_d != seq_c + 20:  # 4 replays total (2 in rep 0 + rep 1 + rep 2)
            fail("graph mode %s: seq after replays %d (expected %d)" % (mode, seq_d, seq_c + 20))
        # re-check dt equal across ranks after graph runs
        if not all_ranks_same(dt_g):
            fail("graph mode %s: dt differs across ranks" % mode)

    for mode in ("A", "B"):
        graph_test(mode)
    note("[test] graph capture/replay (warm-up + 4 replays incl. 2 back-to-back): bit-equal, seq +5/+0", rank0=True)

    # ---------------- 6. timing ----------------
    flush_buf = torch.empty(24 * 1024 * 1024, dtype=torch.float32, device=DEV)  # 96 MB: evicts the 60 MiB L2

    def flush_l2():
        flush_buf.fill_(1.0)

    def time_chain(mode, iters, cold=False):
        """All ranks launch iters x 5 steps back-to-back; max rank elapsed per block (ms)."""
        dist.barrier(); torch.cuda.synchronize()
        slog_t = torch.empty(5, ROWS, dtype=torch.float32, device=DEV)
        dt_t = torch.zeros(5, dtype=torch.int64, device=DEV)
        key_t = torch.zeros(5, dtype=torch.uint64, device=DEV)
        tick_t = torch.zeros(5, dtype=torch.int32, device=DEV)
        for _ in range(3):
            shard_chain(lib, sh, logits, anchor, mode=mode, blocks=132, rev_pattern=rev_alt,
                        slog_out=slog_t, dt_out=dt_t, key=key_t, ticket=tick_t)
        torch.cuda.synchronize(); dist.barrier()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        v = torch.zeros(1, dtype=torch.float64, device=DEV)
        for _ in range(iters):
            torch.cuda.synchronize(); dist.barrier()
            if cold:
                flush_l2()
            e0.record()
            shard_chain(lib, sh, logits, anchor, mode=mode, blocks=132, rev_pattern=rev_alt,
                        slog_out=slog_t, dt_out=dt_t, key=key_t, ticket=tick_t)
            e1.record()
            e1.synchronize()
            v += e0.elapsed_time(e1)
        ms = float(v.item()) / iters
        vt = torch.tensor([ms], dtype=torch.float64, device=DEV)
        gathered = [torch.empty_like(vt) for _ in range(WORLD)]
        dist.all_gather(gathered, vt)
        return max(float(x.item()) for x in gathered), ms

    def time_full(iters, cold=False):
        dist.barrier(); torch.cuda.synchronize()
        slog_r = torch.empty(5, V, dtype=torch.float32, device=DEV)
        dt_r = torch.zeros(5, dtype=torch.int64, device=DEV)
        key_r = torch.zeros(5, dtype=torch.uint64, device=DEV)
        tick_r = torch.zeros(5, dtype=torch.int32, device=DEV)

        def run_full():
            idx = anchor
            for j in range(5):
                launch_full(lib, A_full, MW1, idx, logits[j], slog_r[j], dt_r[j:j + 1], None,
                            key_r[j:j + 1], tick_r[j:j + 1], 1, rev_alt[j])
                idx = dt_r[j:j + 1]

        for _ in range(3):
            run_full()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        tot = 0.0
        for _ in range(iters):
            torch.cuda.synchronize(); dist.barrier()
            if cold:
                flush_l2()
            e0.record()
            run_full()
            e1.record()
            e1.synchronize()
            tot += e0.elapsed_time(e1)
        return tot / iters

    def time_steps(mode):
        """Per-step event times of one 5-step chain from a cold L2 (ms), on each rank."""
        dist.barrier(); torch.cuda.synchronize()
        slog_t = torch.empty(5, ROWS, dtype=torch.float32, device=DEV)
        dt_t = torch.zeros(5, dtype=torch.int64, device=DEV)
        key_t = torch.zeros(5, dtype=torch.uint64, device=DEV)
        tick_t = torch.zeros(5, dtype=torch.int32, device=DEV)
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        stream = torch.cuda.current_stream().cuda_stream
        out = [0.0] * 5
        for _ in range(5):
            torch.cuda.synchronize(); dist.barrier()
            flush_l2()
            evs[0].record()
            idx = anchor
            for j in range(5):
                shard_launch(lib, sh, A_shard, idx, logits[j, ROW_BASE:ROW_BASE + ROWS], slog_t[j],
                             dt_t[j:j + 1], None, key_t[j:j + 1], tick_t[j:j + 1], 132, 1, rev_alt[j], mode, stream)
                evs[j + 1].record()
                idx = dt_t[j:j + 1]
            evs[5].synchronize()
            for j in range(5):
                out[j] += evs[j].elapsed_time(evs[j + 1]) / 5.0
        return out

    if args.iters > 0:
        n_t = max(3, args.iters)
        dist.barrier(); torch.cuda.synchronize()
        tf_warm = time_full(n_t, cold=False)
        tf_cold = time_full(n_t, cold=True)
        a_warm_max, a_warm = time_chain("A", n_t, cold=False)
        a_cold_max, a_cold = time_chain("A", n_t, cold=True)
        b_warm_max, b_warm = time_chain("B", n_t, cold=False)
        b_cold_max, b_cold = time_chain("B", n_t, cold=True)
        a_steps = time_steps("A")
        b_steps = time_steps("B")
        dist.barrier()
        note("[time] 5 Markov steps per block, ms (rank0/max-rank): full-head bf16 warm %.3f cold %.3f | "
             "shard A warm %.3f/%.3f cold %.3f/%.3f | shard B warm %.3f/%.3f cold %.3f/%.3f" %
             (tf_warm, tf_cold, a_warm, a_warm_max, a_cold, a_cold_max,
              b_warm, b_warm_max, b_cold, b_cold_max), rank0=True)
        note("[time] shard A cold per-step us (rank0): %s | shard B cold per-step us (rank0): %s" %
             (["%.2f" % (x * 1e3) for x in a_steps], ["%.2f" % (x * 1e3) for x in b_steps]), rank0=True)

    # ---------------- summary across ranks ----------------
    gathered_err = [None for _ in range(WORLD)]
    dist.all_gather_object(gathered_err, ERRORS)
    flat = [e for sub in gathered_err for e in sub]
    if flat:
        if RANK == 0:
            print("[FAIL] %d error(s):" % len(flat), flush=True)
            for e in flat[:60]:
                print("  " + e, flush=True)
        dist.destroy_process_group()
        sys.exit(1)
    if RANK == 0:
        print("[PASS] all shard tests bit-equal on 8 ranks; seq final = %d" % int(sh["seq_view"].item()), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
