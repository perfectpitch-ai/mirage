// tasks/indexer_common.cuh -- what DeepSeek-V4.1's indexer tasks share
// (indexer_q, index_k_post, indexer_score, indexer_topk): fp4_act_quant with
// E8M0 scales (kernel.py fp4_quant_kernel, inplace: the dequantized values
// kept as bf16), the index K cache row, and the e2m1 -> bf16 conversion.
#pragma once
#include "../core.cuh"

namespace static_mk {

// the index K cache: per compressed position 128 e2m1 values (64 bytes, element
// 2i in the low nibble) and 4 e8m0 scale bytes (byte j: columns 32 j .. 32 j +
// 31), IX_ROW bytes a position
constexpr int IX_HD = 128, IX_ROW = IX_HD / 2 + IX_HD / 32;
// the cache is in pages of IX_PAGE positions (the framework's layout): a page
// holds its positions' e2m1 bytes, then their scale bytes, and position j of
// token t is in page pages[t][j / IX_PAGE] at j % IX_PAGE
constexpr int IX_PAGE = 128;

// fp4_quant_kernel's scale of a group of 32: amax floored at 6 * 2^-126, times
// fp32(1 / 6), ceil(log2) from the bits (fast_round_scale) -> e, the scale
// 2^e
__device__ __forceinline__ int fp4_exponent(float amax) {
  float const a = __fmul_rn(fmaxf(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
  uint32_t const b = __float_as_uint(a);
  return (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
__device__ __forceinline__ float pow2f(int e) { // 2^e, -126 <= e <= 127
  return __uint_as_float((uint32_t)(e + 127) << 23);
}

// 4 values (bf16 values as floats) of a group with scale 2^e -> 2 bytes of
// e2m1 (x[0] in byte 0's low nibble): x / 2^e (exact: a power of 2), clamped
// to +-6 (satfinite) and rounded to nearest even, as the official's
// T.Cast(FP4, clamp(x / s)); deq: the e2m1 values times 2^e (exact), what the
// official keeps (inplace)
__device__ __forceinline__ uint32_t fp4_quant4(float const *x,
                                               int e,
                                               float *deq) {
  float const inv = pow2f(-e);
#if STATIC_HOPPER
  uint32_t const b0 = hop_e2m1x2(x[0] * inv, x[1] * inv);
  uint32_t const b1 = hop_e2m1x2(x[2] * inv, x[3] * inv);
  uint16_t const r = (uint16_t)(b0 | (b1 << 8));
  // PRMT byte dequant + bf16x2 multiply by 2^e (bit-exact: the comment at
  // hop_e2m1_byte_bf16x2 / hop_bf16x2_mul, checked over all 254 e8m0 scales)
  uint32_t const sc = hop_e8m0_bf16x2((uint32_t)(e + 127));
  uint32_t const d0 = hop_bf16x2_mul(hop_e2m1_byte_bf16x2(b0), sc);
  uint32_t const d1 = hop_bf16x2_mul(hop_e2m1_byte_bf16x2(b1), sc);
  deq[0] = __uint_as_float((d0 & 0xFFFFu) << 16);
  deq[1] = __uint_as_float(d0 & 0xFFFF0000u);
  deq[2] = __uint_as_float((d1 & 0xFFFFu) << 16);
  deq[3] = __uint_as_float(d1 & 0xFFFF0000u);
  return r;
#else
  float const s = pow2f(e);
  uint32_t h0, h1;
  uint16_t r;
  asm("{\n.reg .b8 b0, b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %6, %5;\n"
      "mov.b16 %0, {b0, b1};\n"
      "cvt.rn.f16x2.e2m1x2 %1, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b1;\n}"
      : "=h"(r), "=r"(h0), "=r"(h1)
      : "f"(x[0] * inv), "f"(x[1] * inv), "f"(x[2] * inv), "f"(x[3] * inv));
  float2 const f0 = __half22float2(*reinterpret_cast<__half2 const *>(&h0)),
               f1 = __half22float2(*reinterpret_cast<__half2 const *>(&h1));
  deq[0] = f0.x * s;
  deq[1] = f0.y * s;
  deq[2] = f1.x * s;
  deq[3] = f1.y * s;
  return r;
#endif
}

// (HOP_E2M1_PRMT) one byte of e2m1 x2 times its e8m0 scale byte -> bf16 x2.
// Both operands are exact bf16 values and the scale is a power of two, so the
// bf16x2 multiply rounds to the same bits as the float multiply + bf16 cast
// for every finite e2m1 value and all 254 e8m0 scale bytes (checked 0 diffs);
// it avoids the f16/float round trips in fp4_bf16x2. Falls back to the float
// path when HOP_E2M1_PRMT is not defined or 0.
#if HOP_E2M1_PRMT
__device__ __forceinline__ uint32_t fp4_bf16x2_bits(uint32_t byte, uint32_t sbyte) {
  return hop_bf16x2_mul(hop_e2m1_byte_bf16x2(byte), hop_e8m0_bf16x2(sbyte));
}
#endif

// one byte of e2m1 x2 (low nibble first) times s (a power of 2) -> bf16 x2
// (exact: at most 2 significant bits)
__device__ __forceinline__ uint32_t fp4_bf16x2(uint32_t byte, float s) {
#if STATIC_HOPPER
  uint32_t const b2 = hop_e2m1_byte_bf16x2(byte);
  float2 const f = {__uint_as_float((b2 & 0xFFFFu) << 16),
                    __uint_as_float(b2 & 0xFFFF0000u)};
  __nv_bfloat162 const v = __floats2bfloat162_rn(f.x * s, f.y * s);
  return *reinterpret_cast<uint32_t const *>(&v);
#else
  uint32_t h;
  asm("{\n.reg .b8 b;\ncvt.u8.u32 b, %1;\ncvt.rn.f16x2.e2m1x2 %0, b;\n}"
      : "=r"(h)
      : "r"(byte));
  float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&h));
  __nv_bfloat162 const v = __floats2bfloat162_rn(f.x * s, f.y * s);
  return *reinterpret_cast<uint32_t const *>(&v);
#endif
}

} // namespace static_mk
