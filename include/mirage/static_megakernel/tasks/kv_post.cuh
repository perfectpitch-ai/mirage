// tasks/kv_post.cuh -- DeepSeek-V4.1's window K (model.py L704-706 and L723,
// _window_kv): task t = token t, grid (T, 1, 1); D = 512 (head_dim) columns
// over the first D / 8 = 64 threads (warps 0 and 1), thread i columns 8 i ..
// 8 i + 7 (4 threads a 32-column group; the other warps only take part in the
// barriers). Add wkv's P K parts in part order -> bf16 (wkv's bf16 output) ->
// RMSNorm (rms_norm_parts8, q_norm.cuh): bf16(x * rsqrt(mean(x^2) + eps) *
// gamma) -> RoPE of the last RD = 64 columns at the token's position p
// (threads 56..63, 4 pairs each: re = fma(a, c, -bd), im = fma(b, c, ad)) ->
// bf16 -> act_quant's formula per 32 columns -> row loc[t] of the window cache
// (rows of D + D / 32 bytes, a graph tensor kept across launches; the
// framework's pool in a serving layer, loc its write location): D e4m3 bytes, then D / 32
// e8m0 scale bytes (byte j: columns 32 j .. 32 j + 31). The
// official keeps the bf16 dequantization of the same bytes (act_quant inplace:
// e4m3 x 2^ex, exact in bf16). Only that row is written; the row it replaces is
// position p - W, outside token t's window (loc picks it). Then the node's
// counter t += 1 (a
// reader of token t waits for 1).
#pragma once
#include "../core.cuh"
#include "act_quant.cuh"
#include "q_norm.cuh"

namespace static_mk {

// measurement only (-DKVP_NOINLINE): the task's body as a function of its own (its
// registers are then not shared with the rest of the kernel's one function)
#ifdef KVP_NOINLINE
#define KVP_TASK_INLINE __noinline__
#else
#define KVP_TASK_INLINE __forceinline__
#endif
// V4 page: 128 data rows (448 E4M3 + 64 BF16), then 128 scale rows.
template <int N>
__device__ __forceinline__ void mega_kv_store(unsigned char *cache, int physical,
                                              int c, float const (&v)[N]) {
  constexpr int PAGE = 128, DATA = 576, SCALE = 8;
  unsigned char *page = cache + (size_t)(physical / PAGE) * PAGE * (DATA + SCALE);
  int const r = physical % PAGE;
  unsigned char *row = page + r * DATA;
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < N; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int d = 1; d < 64 / N; d *= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  if (c < 448) {
    int const ex = xq_exponent(amax);
#pragma unroll
    for (int i = 0; i < N; i += 4)
      *reinterpret_cast<uint32_t *>(row + c + i) = xq_pack4(v + i, ex);
    if (c % 64 == 0) page[PAGE * DATA + r * SCALE + c / 64] = ex + 127;
  } else {
    auto *dst = reinterpret_cast<__nv_bfloat16 *>(row + 448) + c - 448;
#pragma unroll
    for (int i = 0; i < N; ++i) dst[i] = __float2bfloat16_rn(v[i]);
    if (c == 448) page[PAGE * DATA + r * SCALE + 7] = 0;
  }
}

template <int D, int W, int RD, int P, int EPS_BITS, bool MEGA = false>
#ifndef KVP_LOC_FROM_POS
// 1 = the row is computed here from the position (t * W + p % W); 0 = read window_loc[t], the
// harness's table, whose pointer is fixed when the kernel is built.
#define KVP_LOC_FROM_POS 1
#endif

__device__ KVP_TASK_INLINE void kv_post_task(float const *part,
                                             __nv_bfloat16 const *gamma,
                                             int const *pos,
                                             float const *freqs,
                                             unsigned char *cache,
                                             int const *loc,
                                             uint32_t *done_cnt,
                                             int t WS_PARAM) {
  static_assert(D == 512 && RD == 64,
                "kv_post: 8 columns per thread (threads 0..63); RoPE on the "
                "last 64 (threads 56..63)");
  int const l = threadIdx.x & 31, c = 8 * threadIdx.x, p = pos[t];
#if KVP_LOC_FROM_POS
  // (rebuild 2026-12-09) same formula as demo.py's window_tables: the row this token's K/V lives in.
  int const loc_t = t * W + (p % W);
#ifdef KVP_WRITE_LOC
  // graph-visible probe: printf is swallowed by a CUDA graph, a store is not. Thread 0 of the token's
  // CTA writes back the row it is about to use, so the harness can dump the kernel's own p and loc_t.
  if (threadIdx.x == 0) {
    loc[t] = loc_t;
  }
#endif
#else
  int const loc_t = loc[t];
#endif
  bool const rope = c >= D - RD && c < D;
  // the thread's 4 RoPE pairs first: the load overlaps the wait for wkv
#ifdef I1B_FQ
  // I1b (11-19): only prefetches into L1 here (they hold no registers: these 8
  // floats spilled across the wait for wkv), the loads where the pairs are
  // used; the same values
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)p * (RD / 2) + (c - (D - RD)) / 2) * 2);
    asm volatile("prefetch.global.L1 [%0];" ::"l"(f));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(f + 1));
  }
#else
  float4 fq[2];
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)p * (RD / 2) + (c - (D - RD)) / 2) * 2);
    fq[0] = f[0];
    fq[1] = f[1];
  }
#endif
  float y[8]; // kv
  if (rms_norm_parts8<D, P, EPS_BITS>(part, gamma, t, y, false STAGE_STAMP_ARG(nullptr) WS_ARG(__ws))) {
    if (rope) {
#ifdef I1B_FQ
      float4 fq[2];
      {
        float4 const *f = reinterpret_cast<float4 const *>(
            freqs + ((size_t)p * (RD / 2) + (c - (D - RD)) / 2) * 2);
        fq[0] = f[0];
        fq[1] = f[1];
      }
#endif
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float const a = y[2 * k], b = y[2 * k + 1];
        float const cr = (k & 1) ? fq[k / 2].z : fq[k / 2].x,
                    ci = (k & 1) ? fq[k / 2].w : fq[k / 2].y;
        y[2 * k] = __bfloat162float(
            __float2bfloat16_rn(__fmaf_rn(a, cr, -__fmul_rn(b, ci))));
        y[2 * k + 1] = __bfloat162float(
            __float2bfloat16_rn(__fmaf_rn(b, cr, __fmul_rn(a, ci))));
      }
    }
#ifdef DSV41_SA_KNEW_LEGACY
    // THE REFERENCE'S CACHE IS 512 E4M3 COLUMNS with one e8m0 scale per 32 (the 528-byte row: 512 codes then 16
    // scale bytes), so its RoPE columns are e4m3 as well. The native layout stores those 64 columns as bf16, and
    // every historical row reaches it by widening the reference's e4m3 (mega_kv_from_legacy) -- so without this the
    // row this task writes is the only one of the layer's 128 keys that was never e4m3. Quantizing it here, before
    // the bf16 store, puts it on the same grid as the other 127: the two 32-column groups of the RoPE columns are
    // blocks 14 and 15 of the reference's layout, i.e. threads 56..59 and 60..63 of this CTA.
    //
    // The reduction is at CTA scope on purpose. `__shfl_xor_sync` needs every lane of its mask to reach the call,
    // and the RoPE columns are 8 of the 64 threads: a shuffle inside `if (rope)` is a full-mask shuffle that 56
    // threads never arrive at. (That is not a slow path, it is a hang -- it held two runs at "40 layers built".)
    // Body threads run the same four-value reduction over their own y and ignore the result; the two halves of a
    // warp that hold a 32-column group are lanes 24..27 and 28..31, both inside one warp, so the xor distances
    // 1 and 2 stay inside each group.
    if constexpr (MEGA) {
      float amax = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(y[k]));
#pragma unroll
      for (int d = 1; d < 4; d <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
      if (rope) {
        int const ex = xq_exponent(amax);
        uint32_t const q[2] = {xq_pack4(y, ex), xq_pack4(y + 4, ex)};
        float const isc = __uint_as_float((uint32_t)(127 + ex) << 23); // 2^ex
#pragma unroll
        for (int k = 0; k < 4; k++) {
          uint32_t h;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;"
              : "=r"(h)
              : "h"((uint16_t)(q[k >> 1] >> (16 * (k & 1)))));
          float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&h));
          y[2 * k] = f.x * isc;
          y[2 * k + 1] = f.y * isc;
        }
      }
    }
#endif
    if constexpr (MEGA) {
      mega_kv_store(cache, loc_t, c, y);
    } else {
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      amax = fmaxf(amax, fabsf(y[k]));
    }
    for (int d = 1; d < 4; d <<= 1) { // over the 4 threads of the group
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    }
    int const ex = xq_exponent(amax);
#if defined(KV_PLANE_DRAFT) && KV_PLANE_DRAFT
    unsigned char *row = cache + (size_t)loc_t * D;
    unsigned char *sfrow = cache + (size_t)KVP_PLANE_SF_OFF + (size_t)loc_t * KVP_PLANE_SF_BYTES;
#else
    unsigned char *row = cache + (size_t)loc_t * (D + D / 32);
#endif
    *reinterpret_cast<uint2 *>(row + c) =
        make_uint2(xq_pack4(y, ex), xq_pack4(y + 4, ex));
    uint32_t const s4 = xq_scale_word<16>(ex); // 16 threads = 4 groups
    if ((l & 15) == 0) {
#if defined(KV_PLANE_DRAFT) && KV_PLANE_DRAFT
      *reinterpret_cast<uint32_t *>(sfrow + c / 32) = s4; // groups c / 32 ..
#else
      *reinterpret_cast<uint32_t *>(row + D + c / 32) = s4; // groups c / 32 ..
#endif
    }
    }
#ifdef WS_ON
    WS_AT(13, threadIdx.x == 0) // wait-split: thread 0's cache row columns written
#endif
    rearm_parts8<D, P>(part, t, c);
  }
  __syncthreads();
#ifdef WS_ON
  WS_AT(14, threadIdx.x == 0) // wait-split: every thread's stores done
#endif
  if (threadIdx.x == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
#ifdef WS_ON
    WS_AT(15, true) // wait-split: published
#endif
  }
}

// kv_post task t = token t, grid (T, 1, 1); KV: wkv's node (a gemm_fp8_tile in
// slots: KV::y K parts, KV::v[2] = D rows). PARAMS {D, W, RD, eps (fp32
// bits)}; BUF_SLOTS {gamma ([D] bf16), positions ([T] int32), freqs ([rows][RD
// / 2][2] fp32: cos, sin), the window cache (rows of D + D / 32 uint8), the
// write locations ([T] int32: rows of the cache)}, graph tensors; the node's
// counters: one per token
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class KV,
          class... REST>
__device__ __forceinline__ void run_kv_post(Maps const &,
                                            G const &g,
                                            KernelLocals &L,
                                            StaticTask const &tk) {
  constexpr int D = PARAMS::v[0], W = PARAMS::v[1], RD = PARAMS::v[2];
  static_assert(SELF::x == T && SELF::y == 1 && SELF::z == 1,
                "kv_post: one task per token");
  static_assert(SELF::buf < 0 && SELF::counter >= 0,
                "kv_post: its output a graph tensor (the window cache), a "
                "counter per token");
  static_assert(KV::buf >= 0 && KV::v[0] == COMBINE_SLOTS && KV::v[2] == D &&
                    KV::y >= 1 && KV::y <= 10,
                "kv_post: wkv's K parts in slots, at most 10 (in registers, 8 "
                "values each)");
  kv_post_task<D, W, RD, KV::y, PARAMS::v[3], (param_or0<PARAMS, 4>() != 0)>(
      buf_at<float const>(g, KV::buf),
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<int const>(g, slot_at<BUF_SLOTS, 1>()),
      buf_at<float const>(g, slot_at<BUF_SLOTS, 2>()),
      buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 3>()),
      buf_at<int const>(g, slot_at<BUF_SLOTS, 4>()),
      g.cnt + SELF::counter,
      tk.x WS_ARG(L.stage_stamps + 2));
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_kv_post() {
  return 0;
}

} // namespace static_mk
