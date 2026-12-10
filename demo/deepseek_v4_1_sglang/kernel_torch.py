"""(13.ar.307b) PURE-TORCH equivalents of the checkpoint inference kernel.py, exact signatures:
act_quant(x, block_size, scale_fmt, scale_dtype, inplace), fp4_act_quant(x, block_size, inplace, scale_dtype),
fp8_gemm(a, a_s, b, b_s, scale_dtype, block_size), fp4_gemm(a, a_s, b, b_s, scale_dtype, act_block_size),
sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale), hc_split_sinkhorn (in draft_ref).
Dequant-and-matmul in float; the quantization = amax/448 per 128 (fp8) and e2m1 per 32 (fp4) with e8m0/fp32 scales.
"""
import torch

FP8_MAX = 448.0


def _pow2_round(x):
    # (13.ar.312) the official fast_log2_ceil: the power-of-two scale rounds UP, not to nearest
    return torch.exp2(torch.ceil(torch.log2(x.clamp_min(1e-30))))


def _e8m0(s):
    # torch s e8m0 -> float conversion IS 2^(x-127); do not subtract again
    return s.view(torch.float8_e8m0fnu).float()


def _scale_out(s, scale_dtype):
    if scale_dtype == torch.float8_e8m0fnu:
        # e8m0 stores the BIASED exponent: byte = log2(scale) + 127
        b = (torch.round(torch.log2(s)) + 127).clamp(0, 254).to(torch.int32).to(torch.uint8)
        return b.view(torch.float8_e8m0fnu)
    return s.float()


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False, **kw):
    z = x.float()
    m = z.view(*z.shape[:-1], z.shape[-1] // block_size, block_size)
    amax = m.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = _pow2_round(amax / FP8_MAX)
    q = (m / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if torch.isnan(s).any() or torch.isnan(m).any():
        print("[kt-dbg] act_quant nan s=%d m=%d amax0=%s" % (int(torch.isnan(s).sum()), int(torch.isnan(m).sum()), float(amax.flatten()[0])))
    if inplace:
        return (q.float() * s).reshape(z.shape).to(x.dtype)
    return q.reshape(z.shape), _scale_out(s.squeeze(-1), scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu, **kw):
    z = x.float()
    m = z.view(*z.shape[:-1], z.shape[-1] // block_size, block_size)
    amax = m.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = _pow2_round(amax / 6.0)
    qi = (m / s).round().clamp(-6, 6)
    c = ((qi.abs().to(torch.uint8)) + (qi < 0).to(torch.uint8) * 8) & 0xF
    packed = ((c[..., 1::2] << 4) | c[..., 0::2]).reshape(*z.shape[:-1], z.shape[-1] // 2).contiguous()
    return packed.contiguous(), _scale_out(s.squeeze(-1), scale_dtype)


def _deq8(a, a_s, block=128):
    af = a.view(torch.float8_e4m3fn).float()
    s = a_s.float() if a_s.dtype != torch.float8_e8m0fnu else _e8m0(a_s)
    if s.dim() == 2 and af.dim() == 2 and s.shape == (af.shape[0], af.shape[1] // 32):
        return (af.view(af.shape[0], af.shape[1] // 32, 32) * s.unsqueeze(-1)).reshape(af.shape)  # per-32 act rows
    if s.dim() == 2:                       # a weight: per-32 col AND per-32 row chunks
        if af.dim() == 1:
            af = af.unsqueeze(0)
        R, C = af.shape[-2], af.shape[-1]
        if s.shape != (R // 32, C // 32):
            raise RuntimeError("deq8: af %s scale %s (R//32,C//32)=(%d,%d)" % (tuple(af.shape), tuple(s.shape), R // 32, C // 32))
        return (af.view(R // 32, 32, C // 32, 32) * s[:, None, :, None]).reshape(af.shape)
    nb = af.shape[-1] // block             # an activation: per- along the columns
    s2 = s.reshape(*af.shape[:-1], nb, 1)
    return (af.view(*af.shape[:-1], nb, block) * s2).reshape(af.shape)


def _deq4(a, a_s):
    ab = a.view(torch.uint8)
    lo = (ab & 0xF).long()
    hi = ((ab >> 4) & 0xF).long()
    codes = torch.stack([lo, hi], dim=-1).reshape(*ab.shape[:-1], ab.shape[-1] * 2)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=ab.device)
    f = lut[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
    s = a_s.float() if a_s.dtype != torch.float8_e8m0fnu else _e8m0(a_s)
    return (f.view(*f.shape[:-1], f.shape[-1] // 32, 32) * s.unsqueeze(-1)).reshape(f.shape)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128, **kw):
    af = _deq8(a, a_s, block_size)
    bf = _deq8(b, b_s, 32)
    if torch.isnan(af).any() or torch.isnan(bf).any():
        print("[kt-dbg] fp8_gemm nan a=%d b=%d shapes %s %s scales %s %s" % (int(torch.isnan(af).sum()), int(torch.isnan(bf).sum()), tuple(af.shape), tuple(bf.shape), tuple(a_s.shape), tuple(b_s.shape)))
    return af @ bf.t()


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128, **kw):
    af = _deq8(a, a_s, act_block_size)
    bf = _deq4(b, b_s)
    if torch.isnan(af).any() or torch.isnan(bf).any():
        print("[kt-dbg] fp4_gemm nan a=%d b=%d shapes %s %s" % (int(torch.isnan(af).sum()), int(torch.isnan(bf).sum()), tuple(af.shape), tuple(bf.shape)))
    return af @ bf.t()


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, **kw):
    """q [b,s,h,d]; kv [b,n,d] (the window cache); topk_idxs [b,s,k] the gathered positions; attn_sink [h]."""
    b, s, h, d = q.shape
    out = torch.empty_like(q)
    for bi in range(b):
        k = kv[bi].float()                          # [n, d]
        for si in range(s):
            idx = topk_idxs[bi, si].long()          # [k]
            kk = k[idx]                             # [k, d]
            sc = (q[bi, si].float() @ kk.t()) * softmax_scale   # [h, k]
            sc = torch.cat([sc, attn_sink.float().view(h, 1)], dim=1)
            p = torch.softmax(sc, dim=1)
            out[bi, si] = (p[:, :idx.numel()] @ kk).to(q.dtype)
    return out
