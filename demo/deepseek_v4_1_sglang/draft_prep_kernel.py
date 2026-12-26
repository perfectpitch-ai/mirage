"""One kernel for the draft input preparation.

Per token: read the embedding row (bf16), reduce sum of squares in fp32, take
rsqrt(mean + eps), multiply by the norm gamma, cast to bf16, write x[t] and the HC
broadcast into R[t]. Replaces ten host ops on 6 x 5120 values.

The norm's reduction order is this kernel's, not torch's mean(-1), so the drafter's
proposals differ slightly. That is acceptable because the emitted trajectory is
verified token by token: the gate is "outputs identical to the serial reference",
not "proposals identical".
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _prep(EMB, IDS, G, X, R, HID: tl.constexpr, HC: tl.constexpr,
          EPS: tl.constexpr, BLK: tl.constexpr, HOIST: tl.constexpr):
    t = tl.program_id(0)
    tok = tl.load(IDS + t)
    offs = tl.arange(0, BLK)
    base = t * HC * HID
    if HOIST and HID == 5 * BLK:
        # DSV41_DRAFT_PREP_HOIST=1: issue all five embedding-chunk loads and all five
        # gamma-chunk loads before the first tl.sum so the loads are in flight together
        # (the generic loop below serializes one load -> bar.sync reduction per chunk).
        # Same tl.sum shapes / num_warps and the same fp32 accumulation order
        # (s0 + s1 + ...), the same inv expression and the same (v * inv * g) -> bf16
        # steps, so the outputs are bit-identical (verified on the lowered PTX).
        eb = tok * HID
        xb = t * HID
        o0 = offs
        o1 = offs + BLK
        o2 = offs + 2 * BLK
        o3 = offs + 3 * BLK
        o4 = offs + 4 * BLK
        v0 = tl.load(EMB + eb + o0).to(tl.float32)
        v1 = tl.load(EMB + eb + o1).to(tl.float32)
        v2 = tl.load(EMB + eb + o2).to(tl.float32)
        v3 = tl.load(EMB + eb + o3).to(tl.float32)
        v4 = tl.load(EMB + eb + o4).to(tl.float32)
        g0 = tl.load(G + o0)
        g1 = tl.load(G + o1)
        g2 = tl.load(G + o2)
        g3 = tl.load(G + o3)
        g4 = tl.load(G + o4)
        acc = tl.sum(v0 * v0, axis=0)
        acc += tl.sum(v1 * v1, axis=0)
        acc += tl.sum(v2 * v2, axis=0)
        acc += tl.sum(v3 * v3, axis=0)
        acc += tl.sum(v4 * v4, axis=0)
        inv = 1.0 / tl.sqrt(acc / HID + EPS)
        y0 = (v0 * inv * g0).to(tl.bfloat16)
        tl.store(X + xb + o0, y0)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + o0, y0)
        y1 = (v1 * inv * g1).to(tl.bfloat16)
        tl.store(X + xb + o1, y1)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + o1, y1)
        y2 = (v2 * inv * g2).to(tl.bfloat16)
        tl.store(X + xb + o2, y2)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + o2, y2)
        y3 = (v3 * inv * g3).to(tl.bfloat16)
        tl.store(X + xb + o3, y3)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + o3, y3)
        y4 = (v4 * inv * g4).to(tl.bfloat16)
        tl.store(X + xb + o4, y4)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + o4, y4)
        return
    acc = 0.0
    for k0 in tl.static_range(0, HID, BLK):
        idx = k0 + offs
        v = tl.load(EMB + tok * HID + idx, mask=idx < HID, other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    inv = 1.0 / tl.sqrt(acc / HID + EPS)
    for k0 in tl.static_range(0, HID, BLK):
        idx = k0 + offs
        m = idx < HID
        v = tl.load(EMB + tok * HID + idx, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + idx, mask=m, other=0.0)
        y = (v * inv * g).to(tl.bfloat16)
        tl.store(X + t * HID + idx, y, mask=m)
        for h in tl.static_range(HC):
            tl.store(R + base + h * HID + idx, y, mask=m)


@triton.jit
def _dh_prep_kernel(STAGE, SELF_POS, POS_PTRS, WLOC_PTRS, WROWS_PTRS, DROWS_PTRS, HLEN_PTRS,
                    IDS, PREP_POS, PRE_ANCHOR, PRE_PLEN,
                    EMB, G, X, R,
                    T: tl.constexpr, W: tl.constexpr, TP: tl.constexpr, TW_N: tl.constexpr,
                    TW_PAD: tl.constexpr, DR_N: tl.constexpr, DR_PAD: tl.constexpr,
                    NOISE: tl.constexpr, NTB: tl.constexpr,
                    HID: tl.constexpr, HC: tl.constexpr, EPS: tl.constexpr,
                    BLK: tl.constexpr, HOIST: tl.constexpr):
    """DSV41_DRAFT_HEAD_PREP_FUSED: DraftHead's table kernel and the draft input norm kernel as one launch.
    Programs 0..NTB-1 (NTB = the number of draft attention stages + 1) are the table programs of
    target_commit_gpu._dh_tables_kernel, with the same stores and values. Programs NTB..NTB+T-1 are the
    token programs of _prep: same embedding/gamma loads, tl.sum order, inv and bf16 cast, same x/R stores.
    The prep program reads its token straight from STAGE (the graph's H2D copy, complete before the launch)
    when t == 0 and the NOISE constant otherwise, which is exactly the value ids[t] that program 0 writes in
    the same grid, so no program depends on another program's store."""
    pid = tl.program_id(0)
    if pid < NTB:
        p = tl.load(STAGE + 0)
        offs_t = tl.arange(0, TP)
        mt = offs_t < T
        posv = (p + 1 + offs_t).to(tl.int32)
        if pid == 0:
            tl.store(SELF_POS + offs_t, posv, mask=mt)
            anchor = tl.load(STAGE + 1)
            anchor_v = tl.zeros((TP,), tl.int64) + anchor
            noise = tl.full((TP,), NOISE, tl.int64)
            idsv = tl.where(offs_t == 0, anchor_v, noise)
            tl.store(IDS + offs_t, idsv, mask=mt)
            tl.store(PREP_POS + 0, (p + 1).to(tl.int32))
            tl.store(PRE_ANCHOR + 0, anchor)
            tl.store(PRE_PLEN + 0, tl.load(STAGE + 2))
        else:
            d = pid - 1
            pos_p = tl.load(POS_PTRS + d).to(tl.pointer_type(tl.int32))
            wloc_p = tl.load(WLOC_PTRS + d).to(tl.pointer_type(tl.int32))
            wrows_p = tl.load(WROWS_PTRS + d).to(tl.pointer_type(tl.int32))
            drows_p = tl.load(DROWS_PTRS + d).to(tl.pointer_type(tl.int32))
            hlen_p = tl.load(HLEN_PTRS + d).to(tl.pointer_type(tl.int32))
            tl.store(pos_p + offs_t, posv, mask=mt)
            tl.store(wloc_p + offs_t, W + offs_t, mask=mt)
            offs_tw = tl.arange(0, TW_PAD)
            col = offs_tw % W
            x = p - col
            r = x % W
            r = tl.where(r < 0, r + W, r)
            tl.store(wrows_p + offs_tw, r.to(tl.int32), mask=offs_tw < TW_N)
            offs_dr = tl.arange(0, DR_PAD)
            tl.store(drows_p + offs_dr, W + (offs_dr % 5), mask=offs_dr < DR_N)
            hl = tl.load(STAGE + 3).to(tl.int32)
            tl.store(hlen_p + offs_t, tl.zeros((TP,), tl.int32) + hl, mask=mt)
    else:
        t = pid - NTB
        tok = tl.where(t == 0, tl.load(STAGE + 1), NOISE).to(tl.int64)
        offs = tl.arange(0, BLK)
        base = t * HC * HID
        if HOIST and HID == 5 * BLK:
            eb = tok * HID
            xb = t * HID
            o0 = offs
            o1 = offs + BLK
            o2 = offs + 2 * BLK
            o3 = offs + 3 * BLK
            o4 = offs + 4 * BLK
            v0 = tl.load(EMB + eb + o0).to(tl.float32)
            v1 = tl.load(EMB + eb + o1).to(tl.float32)
            v2 = tl.load(EMB + eb + o2).to(tl.float32)
            v3 = tl.load(EMB + eb + o3).to(tl.float32)
            v4 = tl.load(EMB + eb + o4).to(tl.float32)
            g0 = tl.load(G + o0)
            g1 = tl.load(G + o1)
            g2 = tl.load(G + o2)
            g3 = tl.load(G + o3)
            g4 = tl.load(G + o4)
            acc = tl.sum(v0 * v0, axis=0)
            acc += tl.sum(v1 * v1, axis=0)
            acc += tl.sum(v2 * v2, axis=0)
            acc += tl.sum(v3 * v3, axis=0)
            acc += tl.sum(v4 * v4, axis=0)
            inv = 1.0 / tl.sqrt(acc / HID + EPS)
            y0 = (v0 * inv * g0).to(tl.bfloat16)
            tl.store(X + xb + o0, y0)
            for h in tl.static_range(HC):
                tl.store(R + base + h * HID + o0, y0)
            y1 = (v1 * inv * g1).to(tl.bfloat16)
            tl.store(X + xb + o1, y1)
            for h in tl.static_range(HC):
                tl.store(R + base + h * HID + o1, y1)
            y2 = (v2 * inv * g2).to(tl.bfloat16)
            tl.store(X + xb + o2, y2)
            for h in tl.static_range(HC):
                tl.store(R + base + h * HID + o2, y2)
            y3 = (v3 * inv * g3).to(tl.bfloat16)
            tl.store(X + xb + o3, y3)
            for h in tl.static_range(HC):
                tl.store(R + base + h * HID + o3, y3)
            y4 = (v4 * inv * g4).to(tl.bfloat16)
            tl.store(X + xb + o4, y4)
            for h in tl.static_range(HC):
                tl.store(R + base + h * HID + o4, y4)
        else:
            acc = 0.0
            for k0 in tl.static_range(0, HID, BLK):
                idx = k0 + offs
                v = tl.load(EMB + tok * HID + idx, mask=idx < HID, other=0.0).to(tl.float32)
                acc += tl.sum(v * v, axis=0)
            inv = 1.0 / tl.sqrt(acc / HID + EPS)
            for k0 in tl.static_range(0, HID, BLK):
                idx = k0 + offs
                m = idx < HID
                v = tl.load(EMB + tok * HID + idx, mask=m, other=0.0).to(tl.float32)
                g = tl.load(G + idx, mask=m, other=0.0)
                y = (v * inv * g).to(tl.bfloat16)
                tl.store(X + t * HID + idx, y, mask=m)
                for h in tl.static_range(HC):
                    tl.store(R + base + h * HID + idx, y, mask=m)


class DraftHeadPrepFusedPlan:
    """Descriptor plan for DSV41_DRAFT_HEAD_PREP_FUSED: one launch for DraftHead's integer/ids/prep-input
    tables (target_commit_gpu.DraftHeadTables) and the draft input norm (DraftPrep). The grid is
    (na + 1 + T): the na + 1 table programs followed by the T prep programs; every output, the arithmetic
    and the tl.sum reduction layout (same num_warps=4, BLK and HOIST branch) are those of the two kernels.
    Only DraftHead.launch's two-call sequence is replaced (the H2D staging copies stay around it)."""

    NUM_WARPS = 4

    def __init__(self, dh_plan, prep):
        for name in ("T", "W", "TP", "TW_N", "TW_PAD", "DR_N", "DR_PAD", "noise", "na",
                     "stage", "self_pos", "pos_ptrs", "wloc_ptrs", "wrows_ptrs", "drows_ptrs",
                     "hlen_ptrs", "ids", "prep_pos", "pre_anchor", "pre_plen"):
            if not hasattr(dh_plan, name):
                raise ValueError("DraftHeadPrepFusedPlan: dh_plan lacks %s" % name)
        for name in ("emb", "g", "x", "R", "HID", "HC", "eps", "blk", "hoist"):
            if not hasattr(prep, name):
                raise ValueError("DraftHeadPrepFusedPlan: prep lacks %s" % name)
        self.plan = dh_plan
        self.prep = prep
        self.emb, self.g, self.x, self.R = prep.emb, prep.g, prep.x, prep.R
        self.HID, self.HC = int(prep.HID), int(prep.HC)
        self.EPS, self.BLK = float(prep.eps), int(prep.blk)
        self.HOIST = int(prep.hoist)
        self.T = int(dh_plan.T)
        self.NTB = int(dh_plan.na) + 1
        self.grid = (self.NTB + self.T,)

    def launch(self):
        p = self.plan
        _dh_prep_kernel[self.grid](
            p.stage, p.self_pos, p.pos_ptrs, p.wloc_ptrs, p.wrows_ptrs, p.drows_ptrs,
            p.hlen_ptrs, p.ids, p.prep_pos, p.pre_anchor, p.pre_plen,
            self.emb, self.g, self.x, self.R,
            T=p.T, W=p.W, TP=p.TP, TW_N=p.TW_N, TW_PAD=p.TW_PAD,
            DR_N=p.DR_N, DR_PAD=p.DR_PAD, NOISE=p.noise, NTB=self.NTB,
            HID=self.HID, HC=self.HC, EPS=self.EPS, BLK=self.BLK, HOIST=self.HOIST,
            num_warps=self.NUM_WARPS)


class DraftPrep:
    def __init__(self, emb, g0v, eps, x, R, device, T, HC, HID, blk=1024):
        self.emb, self.g, self.eps = emb, g0v, float(eps)
        self.x, self.R = x, R
        self.device = device
        self.T, self.HC, self.HID, self.blk = int(T), int(HC), int(HID), blk
        self.hoist = os.environ.get("DSV41_DRAFT_PREP_HOIST", "1") == "1"
        self.ids = torch.zeros(self.T, dtype=torch.long, device=device)

    def launch(self):
        """The kernel alone, with the ids buffer as it is (DSV41_SPEC_EAGER_GRAPHS: the ids are filled on the
        device inside the draft graph). Same launch, same arguments as run()."""
        _prep[(self.T,)](self.emb, self.ids, self.g, self.x, self.R,
                         self.HID, self.HC, self.eps, self.blk, int(self.hoist))

    def run(self, ids):
        self.ids.copy_(torch.as_tensor(ids, dtype=torch.long).reshape(-1))
        self.launch()
