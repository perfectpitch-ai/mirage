// tasks/ckv_post.cuh -- DeepSeek-V4.1's compressed KV write (model.py
// Attention._compress_kv L746-757): task t = token t, grid (T, 1, 1). Only
// when token t's group completed ((p + 1) % R == 0): the compressor's latent
// row (bf16) -> RoPE of the last RD = 64 columns at position p + 1 - R (the
// group's first token; torch's contraction) -> bf16 -> fp4_act_quant per 16
// columns with an E4M3 scale (kernel.py fp4_quant_kernel, scale_dtype FP8: amax
// floored at 6 * 2^-9, s = e4m3(amax / 6), clamp(x / s, +-6) -> e2m1, to
// nearest even; plain IEEE divisions, as the generated kernel's) -> compressed
// position j = p / R of the compressed KV cache (rows of D / 2 + D / 16 bytes, a
// graph tensor kept across launches; the framework's pool in a serving layer),
// row pages[t][j / 128] * 128 + j % 128: D e2m1 (element 2 i in the low nibble), then D / 16
// e4m3 scales. The official keeps the bf16 dequantization of the same bytes.
// Warp 0: lane l columns 16 l .. 16 l + 15 (one group; the RoPE columns:
// lanes 28..31). Then the node's counter t += 1 (also when nothing is written:
// sparse_attn of token t waits for 1).
#pragma once
#include "../core.cuh"
#include "kv_post.cuh"

#ifndef IS_WS
#define IS_WS 0
#endif
#ifndef IWS_MACROS
#define IWS_MACROS 1
#if IS_WS && defined(STATIC_TIMING_BUILD) && defined(STATIC_WAIT_SPLIT)
#define IWS_PARAM , unsigned long long *__iws = nullptr
#define IWS_ARG(p) , (p)
#define IWS_AT(i, cond)                                                        \
  do {                                                                         \
    if (__iws && (cond)) {                                                     \
      asm volatile("" ::: "memory");                                           \
      __iws[i] = gtime();                                                      \
    }                                                                          \
  } while (0)
#else
#define IWS_PARAM
#define IWS_ARG(p)
#define IWS_AT(i, cond)
#endif
#endif

namespace static_mk {

// (C4 ckv_post fusion) the post-RoPE store of one fp4 group: N = 16
// columns per lane (ckv_post_task) or N = 8 columns per thread (the
// compressor task, whose 64 threads already hold the latent columns; two
// adjacent threads form one 16-column group and share amax with one xor-1
// shuffle). The same arithmetic, e4m3 scale and e2m1 byte layout.
template <int D, int CAP, int N, bool MEGA>
__device__ __forceinline__ void ckv_post_store(unsigned char *cache,
                                               int physical, int c,
                                               float const (&x)[N]) {
  if constexpr (MEGA) {
    mega_kv_store(cache, physical, c, x);
  } else {
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < N; k++) {
      amax = fmaxf(amax, fabsf(x[k]));
    }
    if constexpr (N == 8) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    }
    amax = fmaxf(amax, 6.0f * 0x1p-9f);
    uint16_t sb2;
    float const sv = __fdiv_rn(amax, 6.0f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(sb2) : "f"(sv));
    uint32_t sh;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh) : "h"(sb2));
    float const s = __half2float(__ushort_as_half((uint16_t)sh)); // e4m3, exact
    uint32_t q[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < N / 2; k++) { // byte k: columns 2 k (low nibble), 2 k + 1
      uint16_t b;
      asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n"
          "cvt.u16.u8 %0, b;\n}"
          : "=h"(b)
          : "f"(__fdiv_rn(x[2 * k + 1], s)), "f"(__fdiv_rn(x[2 * k], s)));
      q[k / 4] |= (uint32_t)(b & 0xFFu) << (8 * (k & 3));
    }
    unsigned char *row = cache + (size_t)physical * (D / 2 + D / 16);
    if constexpr (N == 16) {
      *reinterpret_cast<uint2 *>(row + c / 2) = make_uint2(q[0], q[1]);
    } else {
      *reinterpret_cast<uint32_t *>(row + c / 2) = q[0];
    }
    if ((c & 15) == 0) {
      row[D / 2 + (c >> 4)] = (unsigned char)(sb2 & 0xFFu);
    }
  }
}

template <int D, int RD, int R, int CAP, bool MEGA = false, bool FUSED = false>
__device__ __forceinline__ void ckv_post_task(__nv_bfloat16 const *latent,
                                              int const *pos,
                                              float const *freqs,
                                              unsigned char *cache,
                                              int const *pages,
                                              uint32_t const *l_cnt,
                                              uint32_t l_target,
                                              uint32_t *done_cnt,
                                              int t IWS_PARAM) {
  static_assert(D == 512 && RD == 64,
                "ckv_post: 512 columns, 16 per lane of warp 0; RoPE on the "
                "last 64 (lanes 28..31)");
  int const l = threadIdx.x & 31, c = 16 * l, p = pos[t];
  // warp 0, a group completed (its row in the cache: none past the cache)
  if (threadIdx.x < 32 && (p + 1) % R == 0 && p / R < CAP) {
    bool const rope = c >= D - RD;
#if !I1B_FQ
    float4 fq[4];
#endif
    if constexpr (!FUSED) {
#if I1B_FQ
    // I1b (11-19): only prefetches into L1 here (no registers across the
    // wait: these 16 floats spilled), the loads where the pairs are used
    if (rope) { // the lane's 8 RoPE pairs at the group's first position
      float4 const *f = reinterpret_cast<float4 const *>(
          freqs + ((size_t)(p + 1 - R) * (RD / 2) + (c - (D - RD)) / 2) * 2);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(f + k));
      }
    }
#else
    if (rope) { // the lane's 8 RoPE pairs at the group's first position
      float4 const *f = reinterpret_cast<float4 const *>(
          freqs + ((size_t)(p + 1 - R) * (RD / 2) + (c - (D - RD)) / 2) * 2);
#pragma unroll
      for (int k = 0; k < 4; k++) {
        fq[k] = f[k];
      }
    }
#endif
    }
    if (l == 0) {
      cnt_wait(l_cnt, l_target); // the compressor's tasks (all tokens)
    }
    __syncwarp();
    IWS_AT(0, threadIdx.x == 0);
    if constexpr (!FUSED) {
    unsigned char const *src =
        reinterpret_cast<unsigned char const *>(latent + (size_t)t * D + c);
    uint4 const v0 = ld16_relaxed(src), v1 = ld16_relaxed(src + 16);
    float x[16];
    {
      uint32_t const wv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int k = 0; k < 8; k++) {
#if SASS5_BF16_BITMOVE
        float2 const f = hc_bf16x2_to_f2(wv[k]);
#else
        float2 const f = __bfloat1622float2(
            *reinterpret_cast<__nv_bfloat162 const *>(&wv[k]));
#endif
        x[2 * k] = f.x;
        x[2 * k + 1] = f.y;
      }
    }
    IWS_AT(4, threadIdx.x == 0);
    if (rope) {
#if I1B_FQ
      float4 fq[4];
      {
        float4 const *f = reinterpret_cast<float4 const *>(
            freqs + ((size_t)(p + 1 - R) * (RD / 2) + (c - (D - RD)) / 2) * 2);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          fq[k] = f[k];
        }
      }
#endif
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float const a = x[2 * k], b = x[2 * k + 1];
        float const cr = (k & 1) ? fq[k / 2].z : fq[k / 2].x,
                    ci = (k & 1) ? fq[k / 2].w : fq[k / 2].y;
#if SASS5_BF16_PACKROUND
        float const v0 = __fmaf_rn(a, cr, -__fmul_rn(b, ci));
        float const v1 = __fmaf_rn(b, cr, __fmul_rn(a, ci));
        s5_bf16r2(v0, v1, x[2 * k], x[2 * k + 1]);
#else
        x[2 * k] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
        x[2 * k + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
#endif
      }
    }
    int const j = p / R;
    int const physical = pages[(size_t)t * (CAP / 128) + j / 128] * 128 + j % 128;
    ckv_post_store<D, CAP, 16, MEGA>(cache, physical, c, x);
    }
    IWS_AT(1, threadIdx.x == 0);
  }
  __syncthreads();
  IWS_AT(2, threadIdx.x == 0);
  if (threadIdx.x == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
    IWS_AT(3, true);
  }
}

// ckv_post task t = token t, grid (T, 1, 1); LT: the compressor's node (its
// buffer: the latent [T][D] bf16; one counter of its LT::x tasks). PARAMS {D,
// RD, R, CAP}; (+ [MEGA (0/1), FUSED (0/1)] when the MEGA flag or the
// compressor-fused form needs them; FUSED: the compressor task already wrote
// the row, this task only waits for the compressor's counter and releases the
// per-token counter.) BUF_SLOTS {positions ([T] int32), freqs ([rows][RD / 2][2]
// fp32), the compressed KV cache (rows of D / 2 + D / 16 uint8), its page table
// ([T][CAP / 128] int32)}, graph
// tensors; the node's counters: one per token
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class LT,
          class... REST>
__device__ __forceinline__ void run_ckv_post(Maps const &,
                                             G const &g,
                                             KernelLocals &L,
                                             StaticTask const &tk) {
  constexpr int D = PARAMS::v[0], RD = PARAMS::v[1], R = PARAMS::v[2],
                CAP = PARAMS::v[3];
  static_assert(SELF::x == T && SELF::y == 1 && SELF::z == 1,
                "ckv_post: one task per token");
  static_assert(SELF::buf < 0 && SELF::counter >= 0,
                "ckv_post: its output a graph tensor (the compressed KV "
                "cache), a counter per token");
  static_assert(LT::buf >= 0 && LT::counter >= 0 && LT::x == T &&
                    LT::v[0] == D && LT::v[1] == R,
                "ckv_post: the latent is the compressor's (one counter of its "
                "tasks)");
  ckv_post_task<D, RD, R, CAP, (param_or0<PARAMS, 4>() != 0),
                (param_or0<PARAMS, 5>() != 0)>(
      buf_at<__nv_bfloat16 const>(g, LT::buf),
      buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<float const>(g, slot_at<BUF_SLOTS, 1>()),
      buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 2>()),
      buf_at<int const>(g, slot_at<BUF_SLOTS, 3>()),
      g.cnt + LT::counter,
      LT::x * LT::y * LT::z,
      g.cnt + SELF::counter,
      tk.x IWS_ARG(L.stage_stamps + 2));
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_ckv_post() {
  return 0;
}

} // namespace static_mk
