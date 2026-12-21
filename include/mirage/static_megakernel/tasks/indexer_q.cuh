// tasks/indexer_q.cuh -- DeepSeek-V4.1's indexer query (model.py L567-569,
// Indexer.forward): task t = token t, grid (T, 1, 1); H = 32 heads of HD = 128
// columns, thread i head i / 8, columns 16 (i % 8) .. + 15 (2 threads a group
// of 32). Add the indexer wq_b's P K parts (fp32, its buffer in slots
// [P][T][H HD], 0xFF before the launch: polled) in part order -> bf16 (wq_b's
// bf16 output) -> RoPE of the last RD = 64 columns at the token's position p
// (torch's contraction) -> bf16 -> fp4_act_quant per 32 columns (E8M0 scale,
// inplace: the dequantized values) -> q_idx [T][H HD] bf16, the node's buffer
// (every byte written each launch). Then the node's counter t += 1 (a reader
// of token t waits for 1).
#pragma once
#include "../core.cuh"
#include "act_quant.cuh"
#include "indexer_common.cuh"

// Private measurement-only marks (default off; -DIS_WS=1 with the wait-split timing build)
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

#ifndef IQ_TASK_INLINE
#ifdef IQ_NOINLINE
#define IQ_TASK_INLINE __noinline__
#else
#define IQ_TASK_INLINE __forceinline__
#endif
#endif
template <int H, int HD, int RD, int P>
__device__ IQ_TASK_INLINE void indexer_q_task(float const *part,
                                               int const *pos,
                                               float const *freqs,
                                               __nv_bfloat16 *out,
                                               uint32_t *done_cnt,
                                               int t IWS_PARAM) {
  static_assert(H * HD == 256 * 16 && HD == 128 && RD == 64,
                "indexer_q: 32 heads of 128 columns, 16 per thread; RoPE on "
                "the last 64 (threads i % 8 >= 4)");
  constexpr size_t N = (size_t)H * HD;
  int const i = threadIdx.x, c = 16 * (i & 7);
  size_t const col = (size_t)(i >> 3) * HD + c;
  bool const rope = c >= HD - RD;
  // the thread's 8 RoPE pairs first: the load overlaps the wait for wq_b
#ifdef I1B_FQ
  // I1b (11-19): only prefetches into L1 here (no registers across the wait:
  // these 16 floats spilled), the loads where the pairs are used
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      asm volatile("prefetch.global.L1 [%0];" ::"l"(f + k));
    }
#else
  float4 fq[4];
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      fq[k] = f[k];
    }
#endif
  }
  float4 v[P][4];
  bool ok[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    ok[p] = false;
  }
  bool all; // all P parts' loads in flight at once
  do {
    all = true;
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          v[p][k] = ldf4_poll(part + ((size_t)p * T + t) * N + col + 4 * k);
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
        ok[p] = validf4(v[p][0]) && validf4(v[p][1]) && validf4(v[p][2]) &&
                validf4(v[p][3]);
      }
      all = all && ok[p];
    }
    if (!all) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!all);
  IWS_AT(0, threadIdx.x == 0);
  float x[16];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    x[4 * k] = v[0][k].x;
    x[4 * k + 1] = v[0][k].y;
    x[4 * k + 2] = v[0][k].z;
    x[4 * k + 3] = v[0][k].w;
  }
#pragma unroll
  for (int p = 1; p < P; p++) { // in part order
#pragma unroll
    for (int k = 0; k < 4; k++) {
      x[4 * k] += v[p][k].x;
      x[4 * k + 1] += v[p][k].y;
      x[4 * k + 2] += v[p][k].z;
      x[4 * k + 3] += v[p][k].w;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    x[j] = bf16r(x[j]); // wq_b's output
  }
  if (rope) {
#ifdef I1B_FQ
    float4 fq[4];
    {
      float4 const *f = reinterpret_cast<float4 const *>(
          freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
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
      x[2 * k] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
      x[2 * k + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
    }
  }
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    amax = fmaxf(amax, fabsf(x[j]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); // the group's
  int const e = fp4_exponent(amax);
  float d[16];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    fp4_quant4(x + 4 * k, e, d + 4 * k);
  }
  if constexpr (REARM) { // the one reader of these parts (config.cuh)
#pragma unroll
    for (int p = 0; p < P; p++) {
#pragma unroll
      for (int k = 0; k < 4; k++) {
        rearm16(part + ((size_t)p * T + t) * N + col + 4 * k);
      }
    }
  }
  uint4 *o = reinterpret_cast<uint4 *>(out + (size_t)t * N + col);
  o[0] = pack_bf16x8(make_float4(d[0], d[1], d[2], d[3]),
                     make_float4(d[4], d[5], d[6], d[7]));
  o[1] = pack_bf16x8(make_float4(d[8], d[9], d[10], d[11]),
                     make_float4(d[12], d[13], d[14], d[15]));
  IWS_AT(1, threadIdx.x == 0);
  __syncthreads();
  IWS_AT(2, threadIdx.x == 0);
  if (threadIdx.x == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
    IWS_AT(3, true);
  }
}

// (DSV41_INDEXER_Q_SPLIT=2|4) Split one token's indexer query across SP CTAs along
// grid y: each task owns H / SP heads.  Same per-column arithmetic and order as
// indexer_q_task (part sum in part order, bf16, RoPE fmaf/mul contraction, fp4
// group-32 amax over the same 32 columns, fp4_exponent, fp4_quant4, dequantized
// bf16 bytes); the bits of every q_idx column are identical.  Each task counts
// once on the token's q counter (indexer_score waits for QI::y = SP).
template <int H, int HD, int RD, int P, int SP>
__device__ IQ_TASK_INLINE void indexer_q_task_split(float const *part,
                                                    int const *pos,
                                                    float const *freqs,
                                                    __nv_bfloat16 *out,
                                                    uint32_t *done_cnt,
                                                    int t, int sy) {
  static_assert(H == 32 && HD == 128 && RD == 64 && (SP == 2 || SP == 4),
                "indexer_q split: 32 heads of 128 columns, split 2 or 4");
  constexpr int HT = H / SP;      // heads this task owns (16 or 8)
  constexpr int TPH = 256 / HT;   // threads per head (16 or 32)
  constexpr int COLS = HD / TPH;  // columns per thread (8 or 4)
  constexpr int NF4 = COLS / 4;   // float4 loads per part (2 or 1)
  constexpr int GRP = 32 / COLS;  // threads per 32-column scale group (4 or 8)
  static_assert(HT * TPH == 256 && TPH * COLS == HD && COLS % 4 == 0 &&
                    GRP >= 2 && (GRP & (GRP - 1)) == 0,
                "indexer_q split: thread/column mapping");
  constexpr size_t N = (size_t)H * HD;
  int const i = threadIdx.x;
  int const hl = i / TPH, c = COLS * (i % TPH);
  int const h = sy * HT + hl;
  size_t const col = (size_t)h * HD + c;
  bool const rope = c >= HD - RD;
#ifdef I1B_FQ
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
#pragma unroll
    for (int k = 0; k < NF4; k++) {
      asm volatile("prefetch.global.L1 [%0];" ::"l"(f + k));
    }
  }
#else
  float4 fq[NF4];
  if (rope) {
    float4 const *f = reinterpret_cast<float4 const *>(
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
#pragma unroll
    for (int k = 0; k < NF4; k++) {
      fq[k] = f[k];
    }
  }
#endif
  float4 v[P][NF4];
  bool ok[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    ok[p] = false;
  }
  bool all;
  do {
    all = true;
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
#pragma unroll
        for (int k = 0; k < NF4; k++) {
          v[p][k] = ldf4_poll(part + ((size_t)p * T + t) * N + col + 4 * k);
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
        bool o = true;
#pragma unroll
        for (int k = 0; k < NF4; k++) {
          o = o && validf4(v[p][k]);
        }
        ok[p] = o;
      }
      all = all && ok[p];
    }
    if (!all) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!all);
  IWS_AT(0, threadIdx.x == 0);
  float x[COLS];
#pragma unroll
  for (int k = 0; k < NF4; k++) {
    x[4 * k] = v[0][k].x;
    x[4 * k + 1] = v[0][k].y;
    x[4 * k + 2] = v[0][k].z;
    x[4 * k + 3] = v[0][k].w;
  }
#pragma unroll
  for (int p = 1; p < P; p++) { // in part order
#pragma unroll
    for (int k = 0; k < NF4; k++) {
      x[4 * k] += v[p][k].x;
      x[4 * k + 1] += v[p][k].y;
      x[4 * k + 2] += v[p][k].z;
      x[4 * k + 3] += v[p][k].w;
    }
  }
#pragma unroll
  for (int j = 0; j < COLS; j++) {
    x[j] = bf16r(x[j]); // wq_b's output
  }
  if (rope) {
#ifdef I1B_FQ
    float4 fq[NF4];
    {
      float4 const *f = reinterpret_cast<float4 const *>(
          freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2);
#pragma unroll
      for (int k = 0; k < NF4; k++) {
        fq[k] = f[k];
      }
    }
#endif
#pragma unroll
    for (int k = 0; k < COLS / 2; k++) {
      float const a = x[2 * k], b = x[2 * k + 1];
      float const cr = (k & 1) ? fq[k / 2].z : fq[k / 2].x,
                  ci = (k & 1) ? fq[k / 2].w : fq[k / 2].y;
      x[2 * k] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
      x[2 * k + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
    }
  }
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < COLS; j++) {
    amax = fmaxf(amax, fabsf(x[j]));
  }
#pragma unroll
  for (int d = 1; d < GRP; d <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  }
  int const e = fp4_exponent(amax);
  float d[COLS];
#pragma unroll
  for (int k = 0; k < NF4; k++) {
    fp4_quant4(x + 4 * k, e, d + 4 * k);
  }
  if constexpr (REARM) { // the parts are read by exactly one task per 16 B chunk
#pragma unroll
    for (int p = 0; p < P; p++) {
#pragma unroll
      for (int k = 0; k < NF4; k++) {
        rearm16(part + ((size_t)p * T + t) * N + col + 4 * k);
      }
    }
  }
  __nv_bfloat16 *o = out + (size_t)t * N + col;
  if constexpr (COLS == 4) {
    __nv_bfloat162 const h0 = __floats2bfloat162_rn(d[0], d[1]);
    __nv_bfloat162 const h1 = __floats2bfloat162_rn(d[2], d[3]);
    *reinterpret_cast<uint2 *>(o) =
        make_uint2(*reinterpret_cast<uint32_t const *>(&h0),
                   *reinterpret_cast<uint32_t const *>(&h1));
  } else {
    *reinterpret_cast<uint4 *>(o) =
        pack_bf16x8(make_float4(d[0], d[1], d[2], d[3]),
                    make_float4(d[4], d[5], d[6], d[7]));
  }
  IWS_AT(1, threadIdx.x == 0);
  __syncthreads();
  IWS_AT(2, threadIdx.x == 0);
  if (threadIdx.x == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
    IWS_AT(3, true);
  }
}


// (DSV41_INDEXER_Q_SPLIT=8) 8 CTAs per token, 4 heads (512 columns) per CTA:
// 256 threads = 64 threads/head, 2 columns/thread.  Each pair of adjacent lanes
// shares one 16-B part chunk (the even lane polls it and broadcasts the four
// floats with shfl); the 16 threads of a 32-column fp4 group reduce amax with
// xor 1, 2, 4, 8.  Same per-column arithmetic/order as indexer_q_task; q_idx
// bytes are bit-identical.
template <int H, int HD, int RD, int P>
__device__ IQ_TASK_INLINE void indexer_q_task_split8(float const *part,
                                                     int const *pos,
                                                     float const *freqs,
                                                     __nv_bfloat16 *out,
                                                     uint32_t *done_cnt,
                                                     int t, int sy) {
  static_assert(H == 32 && HD == 128 && RD == 64,
                "indexer_q split8: 32 heads of 128 columns");
  constexpr int HT = H / 8;       // 4 heads per task
  constexpr int TPH = 256 / HT;   // 64 threads per head
  constexpr int COLS = HD / TPH;  // 2 columns per thread
  constexpr int GRP = 32 / COLS;  // 16 threads per 32-column scale group
  static_assert(HT * TPH == 256 && TPH * COLS == HD && COLS == 2 &&
                    GRP == 16 && TPH == 64,
                "indexer_q split8: thread/column mapping");
  constexpr size_t N = (size_t)H * HD;
  int const i = threadIdx.x, lane = i & 31;
  int const hl = i / TPH, j = i % TPH, c = COLS * j;
  int const h = sy * HT + hl;
  size_t const col = (size_t)h * HD + c;
  size_t const col_al = col & ~(size_t)3; // 4-column aligned (even lane's chunk)
  bool const odd_lane = (c & 2) != 0;
  bool const rope = c >= HD - RD;
#ifdef I1B_FQ
  if (rope) {
    float const *const fp =
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2;
    asm volatile("prefetch.global.L1 [%0];" ::"l"(fp));
  }
#else
  float2 fq = make_float2(0.f, 0.f);
  if (rope) {
    float const *const fp =
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2;
    fq = *reinterpret_cast<float2 const *>(fp);
  }
#endif
  float2 vv[P];
  bool ok[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    ok[p] = false;
  }
  bool wdone;
  do {
    bool all = true;
#pragma unroll
    for (int p = 0; p < P; p++) {
      float4 t4 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (!odd_lane && !ok[p]) {
        t4 = ldf4_poll(part + ((size_t)p * T + t) * N + col_al);
      }
      int const src = lane & ~1;
      uint32_t const x = __shfl_sync(0xffffffffu, __float_as_uint(t4.x), src);
      uint32_t const y = __shfl_sync(0xffffffffu, __float_as_uint(t4.y), src);
      uint32_t const z = __shfl_sync(0xffffffffu, __float_as_uint(t4.z), src);
      uint32_t const w = __shfl_sync(0xffffffffu, __float_as_uint(t4.w), src);
      if (!ok[p]) {
        if (validf4(make_float4(__uint_as_float(x), __uint_as_float(y),
                                __uint_as_float(z), __uint_as_float(w)))) {
          ok[p] = true;
          vv[p] = odd_lane ? make_float2(__uint_as_float(z), __uint_as_float(w))
                           : make_float2(__uint_as_float(x), __uint_as_float(y));
        }
      }
      all = all && ok[p];
    }
    wdone = __all_sync(0xffffffffu, all);
    if (!wdone) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!wdone);
  IWS_AT(0, threadIdx.x == 0);
  if constexpr (REARM) { // one even lane re-arms each 16-B chunk after both halves read
    if (!odd_lane) {
#pragma unroll
      for (int p = 0; p < P; p++) {
        rearm16(part + ((size_t)p * T + t) * N + col_al);
      }
    }
  }
  float x0 = vv[0].x, x1 = vv[0].y;
#pragma unroll
  for (int p = 1; p < P; p++) { // in part order
    x0 += vv[p].x;
    x1 += vv[p].y;
  }
  x0 = bf16r(x0); // wq_b's output
  x1 = bf16r(x1);
  if (rope) {
#ifdef I1B_FQ
    float const *const fp =
        freqs + ((size_t)pos[t] * (RD / 2) + (c - (HD - RD)) / 2) * 2;
    float2 const fq = *reinterpret_cast<float2 const *>(fp);
#endif
    float const a = x0, b = x1, cr = fq.x, ci = fq.y;
    x0 = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
    x1 = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
  }
  float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
  for (int d = 1; d < GRP; d <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  }
  int const e = fp4_exponent(amax);
  float x4[4] = {x0, x1, 0.f, 0.f}, d4[4];
  fp4_quant4(x4, e, d4);
  __nv_bfloat162 const hh = __floats2bfloat162_rn(d4[0], d4[1]);
  *reinterpret_cast<uint32_t *>(out + (size_t)t * N + col) =
      *reinterpret_cast<uint32_t const *>(&hh);
  IWS_AT(1, threadIdx.x == 0);
  __syncthreads();
  IWS_AT(2, threadIdx.x == 0);
  if (threadIdx.x == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
    IWS_AT(3, true);
  }
}

// indexer_q task t = token t, grid (T, 1, 1); WB: the indexer wq_b's node (a
// gemm_fp8_tile in slots: WB::y K parts, WB::v[2] = H HD rows). PARAMS {H, HD,
// RD}; BUF_SLOTS {positions ([T] int32), freqs ([rows][RD / 2][2] fp32)},
// graph tensors; the node's buffer q_idx [T][H HD] bf16, a counter per token
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class WB,
          class... REST>
__device__ __forceinline__ void run_indexer_q(Maps const &,
                                              G const &g,
                                              KernelLocals &L,
                                              StaticTask const &tk) {
  constexpr int H = PARAMS::v[0], HD = PARAMS::v[1], RD = PARAMS::v[2];
  static_assert(SELF::x == T && (SELF::y == 1 || SELF::y == 2 || SELF::y == 4 ||
                                 SELF::y == 8) &&
                    SELF::z == 1,
                "indexer_q: grid (T, split, 1), split 1, 2, 4 or 8");
  static_assert(SELF::buf >= 0 && SELF::counter >= 0,
                "indexer_q: its output in its buffer, a counter per token");
  static_assert(WB::buf >= 0 && WB::v[0] == COMBINE_SLOTS &&
                    WB::v[2] == H * HD && WB::y >= 1 && WB::y <= 4,
                "indexer_q: the indexer wq_b's K parts in slots, at most 4 "
                "(in registers, 16 values each)");
  if constexpr (SELF::y == 1) {
    indexer_q_task<H, HD, RD, WB::y>(
        buf_at<float const>(g, WB::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<__nv_bfloat16>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x IWS_ARG(L.stage_stamps + 2));
  } else if constexpr (SELF::y == 8) {
    indexer_q_task_split8<H, HD, RD, WB::y>(
        buf_at<float const>(g, WB::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<__nv_bfloat16>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x, tk.y IWS_ARG(L.stage_stamps + 2));
  } else {
    indexer_q_task_split<H, HD, RD, WB::y, SELF::y>(
        buf_at<float const>(g, WB::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<__nv_bfloat16>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x, tk.y IWS_ARG(L.stage_stamps + 2));
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_indexer_q() {
  return 0;
}

} // namespace static_mk
