"""Gather per-query window and compressed KV rows, decoding directly into BF16."""
import triton
import triton.language as tl

@triton.jit
def unpack(W, C, WI, CI, PT, LUT, KV, IDX, T:tl.constexpr, PAGES:tl.constexpr, NC:tl.constexpr, WLEN:tl.constexpr, R:tl.constexpr, ROW_MAJOR:tl.constexpr, WINDOW_ONLY:tl.constexpr):
    wr = True if WINDOW_ONLY else tl.program_id(0) == 0
    K:tl.constexpr = 512
    count = tl.where(wr, T * WLEN, T * NC)
    r = tl.program_id(1) * R + tl.arange(0,R)
    c = tl.arange(0,K)
    if wr:
        j = tl.load(WI+r, r<count, other=-1)
        f = tl.load(W + tl.maximum(j,0)[:,None]*528+c[None,:], (j>=0)[:,None], other=0)
        e = tl.load(W + tl.maximum(j,0)[:,None]*528+512+c[None,:]//32, (j>=0)[:,None], other=127)
        v = f.to(tl.float8e4nv, bitcast=True).to(tl.float32)*tl.exp2(e.to(tl.float32)-127.)
        dst = r
        i = r//WLEN*(WLEN+NC)+r%WLEN
    else:
        j = tl.load(CI+r, r<count, other=-1)
        p = tl.load(PT+(r//NC)*PAGES+tl.maximum(j,0)//128, (r<count)&(j>=0), other=0)
        slot = p*128+tl.maximum(j,0)%128
        b = tl.load(C+slot[:,None]*288+c[None,:]//2,(j>=0)[:,None],other=0).to(tl.int32)
        n = (b >> ((c[None,:]%2)*4)) & 15
        x = tl.load(LUT+n)
        s = tl.load(C+slot[:,None]*288+256+c[None,:]//16,(j>=0)[:,None],other=0)
        v = x * s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        dst = T*WLEN+r
        i = r//NC*(WLEN+NC)+WLEN+r%NC
    if ROW_MAJOR:
        dst = i
    tl.store(KV+dst[:,None]*K+c[None,:],v,(r<count)[:,None])
    tl.store(IDX+i,tl.where(j>=0,dst,-1),r<count)


def prepare(window, ci, pages, wi, lut, kv, idx, *, row_major=False):
    t,w = wi.shape
    selected, cache = ci
    nc = selected.numel()//t
    assert wi.is_contiguous() and selected.is_contiguous() and pages.is_contiguous()
    r = 4
    unpack[(2,triton.cdiv(t*max(w,nc),r))](window,cache,wi,selected,pages,lut,kv,idx,t,pages.numel()//t,nc,w,r,row_major,False,num_warps=4)


def prepare_window(window, wi, kv, idx):
    t, w = wi.shape
    assert wi.is_contiguous()
    unpack[(1, triton.cdiv(t*w, 4))](window, window, wi, wi, wi, window,
                                      kv, idx, t, 0, 0, w, 4, True, True, num_warps=4)


@triton.jit
def _rope_rows(SRC, DST, POS, FREQ, T: tl.constexpr, P: tl.constexpr,
               SRC_HEADS: tl.constexpr, DST_HEADS: tl.constexpr,
               INVERSE: tl.constexpr, NATIVE: tl.constexpr, BLOCK: tl.constexpr):
    # Pair adjacent channels so both outputs read the original pair.
    t = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    h, d = i // 256, (i % 256) * 2
    real = h < 8
    off = (t * SRC_HEADS + h) * 512 + d
    a = tl.load(SRC + off, real, 0).to(tl.float32)
    b = tl.load(SRC + off + 1, real, 0).to(tl.float32)
    for k in tl.static_range(1, P):
        a += tl.load(SRC + k * T * SRC_HEADS * 512 + off, real, 0).to(tl.float32)
        b += tl.load(SRC + k * T * SRC_HEADS * 512 + off + 1, real, 0).to(tl.float32)
    if NATIVE and not INVERSE:
        # Native sparse_attn rounds the completed wq_b projection before RoPE.
        a = a.to(tl.bfloat16).to(tl.float32)
        b = b.to(tl.bfloat16).to(tl.float32)
    p = tl.load(POS + t)
    rotate = real & (d >= 448)
    c = tl.load(FREQ + 64 * p + d - 448, rotate, 1.)
    s = tl.load(FREQ + 64 * p + d - 447, rotate, 0.)
    if NATIVE:
        # Preserve the explicit round-then-FMA operand order of sparse_attn.cuh.
        if INVERSE:
            s = -s
        even = tl.fma(a, c, -(b * s))
        odd = tl.fma(b, c, a * s)
    elif INVERSE:
        # Match the existing bridge: even is a rounded multiply plus an add,
        # while odd uses the CUDA addcmul FMA. Do not contract the even path.
        even = a * c + b * s
        odd = tl.fma(-a, s, b * c)
    else:
        even = tl.fma(-b, s, a * c)
        odd = tl.fma(a, s, b * c)
    out = (t * DST_HEADS + h) * 512 + d
    tl.store(DST + out, tl.where(rotate, even, a), h < DST_HEADS)
    tl.store(DST + out + 1, tl.where(rotate, odd, b), h < DST_HEADS)


def prepare_query(parts, positions, freqs, query, *, native=False):
    t = query.shape[0]
    p = parts.numel() // (t * 8 * 512)
    assert p > 0 and parts.numel() == p * t * 8 * 512
    _rope_rows[(t, 32)](parts.view(-1), query, positions, freqs, t, p, 8, 64,
                         False, native, 512, enable_fp_fusion=False)


def store_output(output, positions, freqs, oq, *, native=False):
    t, _, h, d = output.shape
    assert d == 512 and h >= 8 and output.is_contiguous()
    _rope_rows[(t, 4)](output, oq, positions, freqs, t, 1, h, 8,
                        True, native, 512, enable_fp_fusion=False)
