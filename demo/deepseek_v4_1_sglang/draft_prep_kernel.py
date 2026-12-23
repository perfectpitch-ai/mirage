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
