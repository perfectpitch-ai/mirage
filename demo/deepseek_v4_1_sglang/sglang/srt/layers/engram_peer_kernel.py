import triton
import triton.language as tl


@triton.jit
def _peer_gather(IDS, OUT, WB, SB, ST, N, P: tl.constexpr, DIM: tl.constexpr, BS: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)
    id = tl.load(IDS + row)
    owner = 0
    for j in tl.static_range(P):
        owner = tl.where(tl.load(ST + j) <= id, j, owner)
    offs = tl.arange(0, BLOCK)
    m = offs < DIM
    wb = tl.load(WB + owner)
    sb = tl.load(SB + owner)
    wp = (wb + id * DIM + offs).to(tl.pointer_type(tl.float8e4nv))
    w = tl.load(wp, mask=m, other=0.0).to(tl.float32)
    sp = (sb + id * (DIM // BS) + offs // BS).to(tl.pointer_type(tl.uint8))
    e = tl.load(sp, mask=m, other=0).to(tl.uint32)
    sc = tl.where(e > 0, (e << 23).to(tl.float32, bitcast=True), 5.877471754111438e-39)
    v = w * sc
    v = tl.where(v == 0.0, 0.0, v)
    optr = OUT + row * DIM + offs
    tl.store(optr, v.to(tl.bfloat16), mask=m)
