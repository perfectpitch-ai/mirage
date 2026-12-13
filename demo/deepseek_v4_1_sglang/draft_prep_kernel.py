"""One kernel for the draft input preparation.

Per token: read the embedding row (bf16), reduce sum of squares in fp32, take
rsqrt(mean + eps), multiply by the norm gamma, cast to bf16, write x[t] and the HC
broadcast into R[t]. Replaces ten host ops on 6 x 5120 values.

The norm's reduction order is this kernel's, not torch's mean(-1), so the drafter's
proposals differ slightly. That is acceptable because the emitted trajectory is
verified token by token: the gate is "outputs identical to the serial reference",
not "proposals identical".
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _prep(EMB, IDS, G, X, R, HID: tl.constexpr, HC: tl.constexpr,
          EPS: tl.constexpr, BLK: tl.constexpr):
    t = tl.program_id(0)
    tok = tl.load(IDS + t)
    offs = tl.arange(0, BLK)
    acc = 0.0
    for k0 in tl.static_range(0, HID, BLK):
        idx = k0 + offs
        v = tl.load(EMB + tok * HID + idx, mask=idx < HID, other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=0)
    inv = 1.0 / tl.sqrt(acc / HID + EPS)
    base = t * HC * HID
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
        self.ids = torch.zeros(self.T, dtype=torch.long, device=device)

    def launch(self):
        """The kernel alone, with the ids buffer as it is (DSV41_SPEC_EAGER_GRAPHS: the ids are filled on the
        device inside the draft graph). Same launch, same arguments as run()."""
        _prep[(self.T,)](self.emb, self.ids, self.g, self.x, self.R,
                         self.HID, self.HC, self.eps, self.blk)

    def run(self, ids):
        self.ids.copy_(torch.as_tensor(ids, dtype=torch.long).reshape(-1))
        self.launch()
