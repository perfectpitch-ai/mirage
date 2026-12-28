// tasks/act_quant.cuh -- DeepSeek-V4.1's act_quant (inference/kernel.py
// act_quant_kernel, block 32, scale_fmt "ue8m0": power-of-2 scales) of token
// t's row of x [T][K] bf16: per 32 columns amax = max(|x|, 1e-4), ex =
// ceil(log2(amax * fp32(1 / 448))), x_q = e4m3(x * 2^-ex) (= x / 2^ex exactly;
// satfinite = the clamp to +-448), its scale the e8m0 byte ex + 127. The
// output (the node's buffer, in this GPU's memory): x_q [T][K] e4m3, then the
// scale chunks [K / 128][512] gemm_fp8_tile reads: line t of chunk kb (bytes
// 16 t .. 16 t + 15) holds row t's 4 scale bytes in bytes 0..3, byte j the
// scale of columns 128 kb + 32 j .. + 31 (the MMA's scale id j,
// gemm_fp8_tile.cuh idesc_mx8); every other byte of the chunk 0. Task t writes
// row t of x_q and lines t, t + 8, t + 16, t + 24 of every chunk (the chunk's
// 32 lines over the T = 8 tasks), so each launch writes every byte; then the
// node's counter += 1 (its readers wait for T). K = the node's params[0]. x is
// a graph input (read by pointer), or a gemm_fp8_tile node's K parts in slots
// (wo_a's output before wo_b: model.py L790, wo_b's linear quantizes its
// input): added in part order and rounded to bf16 (the GEMM's bf16 output)
// first.
#pragma once
#include "../core.cuh"

#ifndef ACT_XQ_PREWAIT
// (K3, default off) x_q's graph-input act_quant: its first task on an SM (warm false) runs a no-load
// stand-in pass before the deferred griddepcontrol.wait (instruction-cache warm), then the real pass
// after it. static_schedule.header_code defines ACT_XQ_PREWAIT 1 when the x_q node is marked dry
// (DSV41_XQ_PREWAIT_WARM=1 in demo/deepseek_v4_1_csa2/demo.py, or DSV41_MOE_XQ_PREWAIT_WARM=1 in
// demo/deepseek_v4_1_moe/demo.py, act_quant_layer prewait_warm); the generated loop then skips
// pdl_wait_cta for it and the task waits itself.
#define ACT_XQ_PREWAIT 0
#endif
#if ACT_XQ_PREWAIT && !defined(STATIC_DEFER_PDL_WAIT)
#error "ACT_XQ_PREWAIT needs STATIC_DEFER_PDL_WAIT (the deferred PDL wait)"
#endif

namespace static_mk {

#ifndef DSV41_XQ_SKIP_ZERO
#define DSV41_XQ_SKIP_ZERO 0
#endif
// x rounded to bf16 (to nearest even), as a float: where the official's bf16
// tensor arithmetic rounds
__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// the output's layout for x of width K: x_q bytes, then the scale chunks (its
// size: static_megakernel.py zq_bytes)
__host__ __device__ constexpr size_t xq_scales_at(int K) {
  return (size_t)T * K;
}

// the scale exponent ex of a 32-column group, amax its max |x|: amax / 2^ex <=
// 448 (e4m3 max); amax times fp32(1 / 448), as kernel.py. amax >= 1e-4: ex in
// [-22, 120]
__device__ __forceinline__ int xq_exponent(float amax) {
  return ceil_log2_bits(fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f));
}
// v[0..3] x 2^-ex as e4m3 (exact before the rounding), v[0] in the low byte
__device__ __forceinline__ uint32_t xq_pack4(float const *v, int ex) {
  float const sc = __uint_as_float((uint32_t)(127 - ex) << 23); // 2^-ex
  // cvt.rn.satfinite.e4m3x2.f32 d, hi, lo: two values per instruction (the
  // same per-value rounding as cvt_e4m3_nv; low byte = second operand)
  uint16_t p01, p23;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(p01)
      : "f"(v[1] * sc), "f"(v[0] * sc));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(p23)
      : "f"(v[3] * sc), "f"(v[2] * sc));
  return (uint32_t)p01 | ((uint32_t)p23 << 16);
}
// a 128-column block's 4 scale bytes, from the LANES lanes that hold it (lanes
// LANES b .. LANES b + LANES - 1 of the warp, in column order; the first lane
// of each quarter holds group g's ex): byte g = ex of group g + 127. Every lane
// of the warp calls it. act_quant: 8 lanes of 16 columns; q_norm: 16 of 8
template <int LANES>
__device__ __forceinline__ uint32_t xq_scale_word(int ex) {
  static_assert(LANES == 8 || LANES == 16 || LANES == 32,
                "xq_scale_word: whole groups per lane quarter");
  int const base = (threadIdx.x & 31) & ~(LANES - 1);
  uint32_t s4 = 0;
#pragma unroll
  for (int g = 0; g < 4; g++) {
    s4 |= (uint32_t)(__shfl_sync(0xffffffffu, ex, base + g * (LANES / 4)) + 127)
          << (8 * g);
  }
  return s4;
}
// line t + T j (j < XQ_LINES = 32 / T) of block kb's scale chunk in the
// output (out: x_q of width K, then the chunks): line t row t's 4 scale bytes
// s4, the task's other lines zeros (T = 8: lines t + 8, t + 16, t + 24), so the
// T tasks (one per token) write the chunk's 32 lines of 16 B. T = 64: row t is
// the 4-byte word t / 32 of line t % 32 (the chunk's layout: row r's scales at
// byte 16 (r % 32) + 4 (r / 32)), the tasks of t < 32 also zero words 2, 3
constexpr int XQ_LINES = T >= 32 ? 1 : (32 + T - 1) / T;
static_assert((T == 1 || T == 2 || T == 4 || T == 5 || T == 6 || T == 8 || T == 16 ||
                  T == 32 || T == 64) &&
                  SF_CHUNK == 32 * 16,
              "xq_scale_line: the T tasks (one per token) write the chunk's "
              "lines of 16 B (T < 8: rows t .. TW - 1 zero, TW = 8)");
__device__ __forceinline__ void xq_scale_line(
    unsigned char *out, int K, int kb, int t, int j, uint32_t s4) {
  if constexpr (TW <= 32) {
#if DSV41_XQ_SKIP_ZERO
    if (j != 0) return; // zero lines keep their initial zero
#endif
    if (t + T * j >= 32) return; // T=6: last scale-line stripe is partial.
    *reinterpret_cast<uint4 *>(out + xq_scales_at(K) + (size_t)kb * SF_CHUNK +
                               (t + T * j) * 16) =
        make_uint4(j == 0 ? s4 : 0u, 0u, 0u, 0u);
  } else {
    unsigned char *const line =
        out + xq_scales_at(K) + (size_t)kb * SF_CHUNK + (t % 32) * 16;
    *reinterpret_cast<uint32_t *>(line + 4 * (t / 32)) = s4;
    if (t < 32) {
      *reinterpret_cast<uint2 *>(line + 8) = make_uint2(0u, 0u);
    }
  }
}

#ifndef ACT_PARTS_LD32
// (K5, default off) add_parts8 polls each K part's 8 floats with one 32-byte relaxed vector load
// (`ld.relaxed.gpu.global.v4.u64`, 32-byte aligned) instead of two adjacent 16-byte loads: the same
// bytes, the same per-16-byte validf4 test and the same values (FP8_ACT_LD32's load, gemm_fp8_tile.cuh,
// applied to add_parts8's consumers: q_norm, kv_post, act_quant parts and compressor). Enable with
// -DACT_PARTS_LD32=1 (DSV41_STATIC_ACT_PARTS_LD32=1 in e2e_decode.py).
#define ACT_PARTS_LD32 0
#endif
#ifndef HQS_PAR4
// (A02 ar718) HQS_PAR4 macro default 0; StaticMoE injects -DHQS_PAR4=1 by default since ar718 combo
// (DSV41_HQS_PAR4=0 or -DHQS_PAR4=0 disables): the shared-expert SwiGLU act_quant (hs_q, main TP8
// K=512 / I=320 / P=5) runs with 4 columns per thread (128 active threads, 80 for the real
// SwiGLU columns) instead of 8 (64 active, 40 real): one 16-B relaxed poll load per part
// (add_parts4), the same part-order fp32 sums, the same shared_swiglu, one xq_pack4 store
// at out+t*K+c, 32-col amax over 8 lanes (d=1,2,4), xq_scale_word<32> (one warp per
// 128-col block) and rearm_parts4 (one rearm16 per part per gate/up half). Bit-exact:
// every column's arithmetic, bf16 rounding, scale bytes and output layout are unchanged;
// only which thread owns which columns and the max tree over non-negative finite values
// (associative/commutative) change. Other shapes keep the old path even with the flag.
#define HQS_PAR4 0
#endif

#if ACT_PARTS_LD32
__device__ __forceinline__ void add_parts_ld32(float const *p, float4 &a, float4 &b) {
  unsigned long long r0, r1, r2, r3;
  asm volatile("ld.relaxed.gpu.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
               : "l"(p));
  a = make_float4(__uint_as_float((uint32_t)r0), __uint_as_float((uint32_t)(r0 >> 32)),
                  __uint_as_float((uint32_t)r1), __uint_as_float((uint32_t)(r1 >> 32)));
  b = make_float4(__uint_as_float((uint32_t)r2), __uint_as_float((uint32_t)(r2 >> 32)),
                  __uint_as_float((uint32_t)r3), __uint_as_float((uint32_t)(r3 >> 32)));
}
#endif

// columns c .. c + 7 of token t's row of a gemm_fp8_tile node's output in
// slots (fp32 [P][T][K], 0xFF before the launch: polled, all 2 P loads in
// flight at once), its P K parts added in part order into x (not rounded).
// dry: one round of the loads, not waited for (a dry pass: the code runs once)
// REARM (serving mode, STATIC_RESET_IN_KERNEL): 0xFF back into what add_parts8
// read (columns c .. c + 7 of row t of each part), once used: the one reader of
// those values re-arms them for the next launch's poll (config.cuh)
template <int K, int P>
__device__ __forceinline__ void rearm_parts8(float const *part, int t, int c) {
  if constexpr (REARM) {
#pragma unroll
    for (int p = 0; p < P; p++) {
      float const *src = part + ((size_t)p * T + t) * K + c;
      rearm16(src);
      rearm16(src + 4);
    }
  }
}
template <int K, int P>
__device__ __forceinline__ void add_parts8(
    float const *part, int t, int c, float (&x)[8], bool dry = false) {
  static_assert(!ACT_PARTS_LD32 || K % 8 == 0,
                "add_parts8: ACT_PARTS_LD32 polls 8-float (32-B aligned) row units");
  float4 v[P][2];
#if SASS5_POLL_BRANCHLESS
  static_assert(P >= 1 && P <= 31, "add_parts8: pending mask fits uint32");
  uint32_t pend = (1u << P) - 1u;
  bool all;
  do {
    all = true;
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (pend & (1u << p)) {
        float const *src = part + ((size_t)p * T + t) * K + c;
#if ACT_PARTS_LD32
        add_parts_ld32(src, v[p][0], v[p][1]);
#else
        v[p][0] = ldf4_poll(src);
        v[p][1] = ldf4_poll(src + 4);
#endif
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (pend & (1u << p)) {
        if (s5_validf8(v[p][0], v[p][1])) {
          pend &= ~(1u << p);
        } else {
          all = false;
        }
      }
    }
    if (!all && !dry) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!all && !dry);
#else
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
        float const *src = part + ((size_t)p * T + t) * K + c;
#if ACT_PARTS_LD32
        add_parts_ld32(src, v[p][0], v[p][1]);
#else
        v[p][0] = ldf4_poll(src);
        v[p][1] = ldf4_poll(src + 4);
#endif
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
        ok[p] = validf4(v[p][0]) && validf4(v[p][1]);
      }
      all = all && ok[p];
    }
    if (!all && !dry) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!all && !dry);
#endif
#pragma unroll
  for (int h = 0; h < 2; h++) {
    x[4 * h] = v[0][h].x;
    x[4 * h + 1] = v[0][h].y;
    x[4 * h + 2] = v[0][h].z;
    x[4 * h + 3] = v[0][h].w;
#pragma unroll
    for (int p = 1; p < P; p++) { // in part order
      x[4 * h] += v[p][h].x;
      x[4 * h + 1] += v[p][h].y;
      x[4 * h + 2] += v[p][h].z;
      x[4 * h + 3] += v[p][h].w;
    }
  }
}

// POLL (11-20, DSV41_EG_ROWS): x is a 0xFF-prefilled buffer written 16 B at a
// time (engram_rows' multicast stores): each 16 B polled until written, then
// re-armed (REARM: this task is its one reader)
// columns [cy NC, (cy + 1) NC): thread i columns 16 i .. 16 i + 15 of each
// pass of 4096; 2 threads = one 32-column group, 8 threads = one 128-column
// block, j = the thread's place in the block. NC % 512 == 0: a warp is in a
// pass whole. A loop (unroll 1): this code runs cold once per SM. timing
// build: stamp [0] thread 0's first loads landed, [1] its stores issued
// real: the real pass (stores the output); false: the K3 no-load stand-in pass (no global x read, no
// global store; a side-effecting 0/1 ns sink keeps the math for the instruction cache)
template <int K, int NC, bool POLL>
__device__ __forceinline__ void
    act_quant_block_loop(__nv_bfloat16 const *x, unsigned char *out, int t, int cy,
                         bool real STAGE_STAMP_PARAM WS_PARAM) {
  static_assert(NC % 512 == 0 && K % NC == 0,
                "act_quant: whole warps of 128-column blocks");
#if !ACT_XQ_PREWAIT
  (void)real;
#endif
  int const j = threadIdx.x & 7;
  for (int c = cy * NC + 16 * threadIdx.x; c < (cy + 1) * NC; c += 16 * 256) {
    uint4 u[2];
    if constexpr (POLL) {
      unsigned char const *p =
          reinterpret_cast<unsigned char const *>(x + (size_t)t * K + c);
      bool ok0 = false, ok1 = false;
      do { // both loads in flight
        if (!ok0) {
          u[0] = ld16_poll(p);
        }
        if (!ok1) {
          u[1] = ld16_poll(p + 16);
        }
        ok0 = ok0 || valid16(u[0]);
        ok1 = ok1 || valid16(u[1]);
      } while (!(ok0 && ok1));
      if constexpr (REARM) {
        rearm16(p);
        rearm16(p + 16);
      }
    } else {
#if ACT_XQ_PREWAIT
      if (real) {
        u[0] = *reinterpret_cast<uint4 const *>(x + (size_t)t * K + c);
        u[1] = *reinterpret_cast<uint4 const *>(x + (size_t)t * K + c + 8);
      } else {
        // stand-in values: no global x read before griddepcontrol.wait (finite bf16 pairs, opaque to t)
        uint32_t const z = 0x3f003f00u ^ (uint32_t)t;
        u[0] = make_uint4(z, z, z, z);
        u[1] = make_uint4(z, z, z, z);
      }
#else
      u[0] = *reinterpret_cast<uint4 const *>(x + (size_t)t * K + c);
      u[1] = *reinterpret_cast<uint4 const *>(x + (size_t)t * K + c + 8);
#endif
    }
    float v[16];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      __nv_bfloat162 const *b = reinterpret_cast<__nv_bfloat162 const *>(&u[h]);
#pragma unroll
      for (int k = 0; k < 4; k++) {
#if SASS5_BF16_BITMOVE
        float2 const f = hc_bf16x2_to_f2(
            *reinterpret_cast<uint32_t const *>(&b[k]));
#else
        float2 const f = __bfloat1622float2(b[k]);
#endif
        v[8 * h + 2 * k] = f.x;
        v[8 * h + 2 * k + 1] = f.y;
      }
    }
    if (threadIdx.x == 0 && c == cy * NC) {
#if ACT_XQ_PREWAIT
      if (real) {
        STAGE_STAMP_AT(0)
      }
#else
      STAGE_STAMP_AT(0)
#endif
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); // the group's
    int const ex = xq_exponent(amax);
#if ACT_XQ_PREWAIT
    uint4 const q = make_uint4(xq_pack4(v, ex),
                               xq_pack4(v + 4, ex),
                               xq_pack4(v + 8, ex),
                               xq_pack4(v + 12, ex));
    uint32_t const s4 = xq_scale_word<8>(ex); // 8 threads = a 128-column block
    if (real) {
      *reinterpret_cast<uint4 *>(out + (size_t)t * K + c) = q;
    }
    if (j < XQ_LINES) {
      if (real) {
        xq_scale_line(out, K, c / 128, t, j, s4);
      }
    }
    if (!real) {
      // anti-DCE sink for the dry pass's math/shuffles: a side-effecting instruction (0/1 ns)
      // consuming every packed word and the scale word, so ptxas keeps the dry computation
      uint32_t const sig = (q.x ^ q.y ^ q.z ^ q.w ^ s4) & 1u;
      asm volatile("nanosleep.u32 %0;" ::"r"(sig));
    }
#else
    *reinterpret_cast<uint4 *>(out + (size_t)t * K + c) =
        make_uint4(xq_pack4(v, ex),
                   xq_pack4(v + 4, ex),
                   xq_pack4(v + 8, ex),
                   xq_pack4(v + 12, ex));
    uint32_t const s4 = xq_scale_word<8>(ex); // 8 threads = a 128-column block
    if (j < XQ_LINES) {
      xq_scale_line(out, K, c / 128, t, j, s4);
    }
#endif
  }
}

// PREWAIT (K3, ACT_XQ_PREWAIT): the generated loop calls run_act_quant_prewait for the x_q node; its
// task body runs act_quant_block_loop with real=false first (no-load stand-in, warm=false on the
// node's first task on the SM), then pdl_wait_task() itself, then the same body with real=true.
// One copy of the body (#pragma unroll 1): the stand-in pass warms the real pass's instructions.
template <int K, int NC, bool POLL = false, bool PREWAIT = false>
__device__ __forceinline__ void act_quant_task(__nv_bfloat16 const *x,
                                               unsigned char *out,
                                               uint32_t *done_cnt,
                                               int t,
                                               int cy STAGE_STAMP_PARAM WS_PARAM
#if ACT_XQ_PREWAIT
                                               , bool warm = true
#endif
) {
  static_assert(!PREWAIT || !POLL, "act_quant_task: a prewait task is never polled");
#if ACT_XQ_PREWAIT
  if constexpr (PREWAIT) {
    // K3: pass 0 = stand-in (no global x read, no stores), pass 1 = real, one copy (unroll 1)
#pragma unroll 1
    for (int pass = warm ? 1 : 0; pass < 2; pass++) {
      bool const real = pass == 1;
      if (real) {
        // the deferred PDL wait the generated loop skipped for this prewait-safe node
        if (threadIdx.x == 0) {
          pdl_wait_task();
        }
        __syncthreads();
      }
      act_quant_block_loop<K, NC, POLL>(x, out, t, cy, real STAGE_STAMP_ARG(stamp)
                                            WS_ARG(__ws));
    }
  } else {
    act_quant_block_loop<K, NC, POLL>(x, out, t, cy, true STAGE_STAMP_ARG(stamp)
                                          WS_ARG(__ws));
  }
#else
  act_quant_block_loop<K, NC, POLL>(x, out, t, cy, true STAGE_STAMP_ARG(stamp)
                                        WS_ARG(__ws));
#endif
  if (threadIdx.x == 0) {
    STAGE_STAMP_AT(1)
  }
#ifdef WS_ON
  WS_AT(16 + (threadIdx.x >> 5), (threadIdx.x & 31) == 0) // wait-split: this warp's stores issued
#endif
  __syncthreads();
#ifdef WS_ON
  WS_AT(14, threadIdx.x == 0) // wait-split: every thread's stores done
#endif
  if (threadIdx.x == 0) {
    cnt_add(done_cnt, 1); // release: the CTA's stores before (the barrier)
#ifdef WS_ON
    WS_AT(15, true) // wait-split: published
#endif
  }
}

// act_quant of columns [cy NC, (cy + 1) NC) of token t's row from a
// gemm_fp8_tile node's P K parts: thread i columns 8 i .. 8 i + 7 of each pass
// of 2048 (4 threads a 32-column group, 16 a 128-column block, as q_norm), the
// parts added in part order -> bf16 -> the same formula and layout as
// act_quant_task. warm = false (this node's first task on the SM): first a dry
// pass, the same code with one round of loads and no stores, while
// the GEMM's parts are on their way; one copy of the code (unroll 1)
template <int K, int P, int NC>
__device__ __forceinline__ void
    act_quant_parts_task(float const *part,
                         unsigned char *out,
                         uint32_t *done_cnt,
                         int t,
                         int cy,
                         bool warm STAGE_STAMP_PARAM WS_PARAM) {
  // timing build: stamp [0] the dry pass done, [1] thread 0's parts landed
  // TP8: a task may own fewer than 2048 columns (attention's wo_a output is
  // G OL = 1024 there): the loop stride is 8 * 256 = 2048, so with NC < 2048
  // the threads past NC / 8 idle, and the 32-column groups and 128-column
  // blocks of the shuffle and the scale line stay whole as long as NC is a
  // whole number of 128-column blocks.
  static_assert(NC % 128 == 0 && (NC <= 2048 || NC % 2048 == 0) && K % NC == 0,
                "act_quant (K parts): whole 128-column blocks, at most one "
                "pass of 2048 columns, 8 per thread");
  int const l = threadIdx.x & 31;
#pragma unroll 1
  for (int pass = warm ? 1 : 0; pass < 2; pass++) {
    bool const real = pass == 1;
    if (real && threadIdx.x == 0) {
      STAGE_STAMP_AT(0)
    }
    for (int c = cy * NC + 8 * threadIdx.x; c < (cy + 1) * NC; c += 8 * 256) {
      float y[8];
      add_parts8<K, P>(part, t, c, y, !real);
#ifdef WS_ON
      WS_AT(16 + (threadIdx.x >> 5), real && (threadIdx.x & 31) == 0) // wait-split: this warp's threads hold their K parts
#endif
      if (real && threadIdx.x == 0) {
        STAGE_STAMP_AT(1)
      }
      float amax = 0.f;
#if SASS5_BF16_PACKROUND
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float r0, r1;
        s5_bf16r2(y[2 * k], y[2 * k + 1], r0, r1); // the GEMM's output
        y[2 * k] = r0;
        y[2 * k + 1] = r1;
        amax = fmaxf(amax, fabsf(r0));
        amax = fmaxf(amax, fabsf(r1));
      }
#else
#pragma unroll
      for (int k = 0; k < 8; k++) {
        y[k] = __bfloat162float(__float2bfloat16_rn(y[k])); // the GEMM's output
        amax = fmaxf(amax, fabsf(y[k]));
      }
#endif
      for (int d = 1; d < 4; d <<= 1) { // over the 4 threads of the group
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
      }
      int const ex = xq_exponent(amax);
      uint2 const q = make_uint2(xq_pack4(y, ex), xq_pack4(y + 4, ex));
      uint32_t const s4 = xq_scale_word<16>(ex); // 16 threads: a 128-col block
      if (real) {
        *reinterpret_cast<uint2 *>(out + (size_t)t * K + c) = q;
        if ((l & 15) < XQ_LINES) {
          xq_scale_line(out, K, c / 128, t, l & 15, s4);
        }
      }
    }
#ifdef WS_ON
    WS_AT(13, real && threadIdx.x == 0) // wait-split: thread 0's quantized columns stored
#endif
  }
  __syncthreads();
#ifdef WS_ON
  WS_AT(14, threadIdx.x == 0) // wait-split: every thread's stores done
#endif
  if (threadIdx.x == 0) {
    cnt_add(done_cnt, 1); // release: the CTA's stores before (the barrier)
#ifdef WS_ON
    WS_AT(15, true) // wait-split: published
#endif
  }
  // the parts re-armed after the count (its release does not wait for these
  // stores; the next writers are the next launch's)
  for (int c = cy * NC + 8 * threadIdx.x; c < (cy + 1) * NC; c += 8 * 256) {
    rearm_parts8<K, P>(part, t, c);
  }
}

#if HQS_PAR4
// (HQS_PAR4) four-column helpers for the main shared SwiGLU shape: 16-B poll per part (aligned: c % 4 == 0,
// row stride 2 I * 4 B is a multiple of 16 B), same part-order fp32 sum and rearm as add_parts8.
template <int K, int P>
__device__ __forceinline__ void rearm_parts4(float const *part, int t, int c) {
  static_assert(K % 4 == 0, "rearm_parts4: 4-column rows");
#pragma unroll
  for (int p = 0; p < P; p++) {
    float const *src = part + ((size_t)p * T + t) * K + c;
    rearm16(src);
  }
}
template <int K, int P>
__device__ __forceinline__ void add_parts4(
    float const *part, int t, int c, float (&x)[4], bool dry = false) {
  static_assert(K % 4 == 0, "add_parts4: 4-column rows");
  float4 v[P];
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
        float const *src = part + ((size_t)p * T + t) * K + c;
        v[p] = ldf4_poll(src);
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      if (!ok[p]) {
        ok[p] = validf4(v[p]);
      }
      all = all && ok[p];
    }
    if (!all && !dry) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!all && !dry);
  x[0] = v[0].x;
  x[1] = v[0].y;
  x[2] = v[0].z;
  x[3] = v[0].w;
#pragma unroll
  for (int p = 1; p < P; p++) { // in part order
    x[0] += v[p].x;
    x[1] += v[p].y;
    x[2] += v[p].z;
    x[3] += v[p].w;
  }
}
#endif // HQS_PAR4

__device__ __forceinline__ float shared_swiglu(float gate, float up, float limit) {
#if SASS6_PACKROUND_EXT
  float fg, fu;
  s6_bf16r2(gate, up, fg, fu); // the two independent bf16 rounds in one cvt.rn.bf16x2
  float const g = fminf(fg, limit);
  float const u = fminf(fmaxf(fu, -limit), limit);
#else
  float const g = fminf(bf16r(gate), limit);
  float const u = fminf(fmaxf(bf16r(up), -limit), limit);
#endif
  return bf16r(g / (1.0f + expf(-g)) * u);
}

// act_quant of h = SwiGLU(gate, up) of token t (model.py Expert.forward with
// weights None: the shared expert), from a gemm_fp8_tile node's P K parts
// [P][T][2 I] (gate in columns [0, I), up in [I, 2 I)): gate and up added in
// part order and rounded to bf16 (the GEMM's bf16 outputs), up clamped to
// [-L, L] and gate to <= L (L: LIMIT_BITS as fp32), h = bf16(silu(gate) * up)
// (silu as torch: g / (1 + expf(-g))), then act_quant_task's formula into
// act_quant's layout of width K: columns [I, K) zero (the next GEMM's K
// padding). Thread i columns 8 i .. 8 i + 7 of each pass of 2048 (as
// act_quant_parts_task); warm: its dry pass
template <int K, int I, int P, int LIMIT_BITS>
__device__ __forceinline__ void act_quant_swiglu_task(float const *part,
                                                      unsigned char *out,
                                                      uint32_t *done_cnt,
                                                      int t,
                                                      bool warm
                                                          STAGE_STAMP_PARAM WS_PARAM) {
  // timing build: stamp [0] the dry pass done, [1] thread 0's parts landed
  static_assert(K % 256 == 0 && I % 32 == 0 && I <= K,
                "act_quant (SwiGLU): whole warps of 8 columns per thread, "
                "whole 32-column groups of h");
  float const lim = __int_as_float(LIMIT_BITS);
  int const l = threadIdx.x & 31;
#pragma unroll 1
  for (int pass = warm ? 1 : 0; pass < 2; pass++) {
    bool const real = pass == 1;
    if (real && threadIdx.x == 0) {
      STAGE_STAMP_AT(0)
    }
    for (int c = 8 * threadIdx.x; c < K; c += 8 * 256) {
      float y[8];
      if (c < I) { // a group is all h or all padding (I % 32 == 0)
        float gt[8], up[8];
        add_parts8<2 * I, P>(part, t, c, gt, !real);
        add_parts8<2 * I, P>(part, t, I + c, up, !real);
#ifdef WS_ON
        WS_AT(16 + (threadIdx.x >> 5), real && (threadIdx.x & 31) == 0) // wait-split: this warp's threads hold their K parts
#endif
        if (real && threadIdx.x == 0) {
          STAGE_STAMP_AT(1)
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
          y[k] = shared_swiglu(gt[k], up[k], lim);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) {
          y[k] = 0.f;
        }
      }
      float amax = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        amax = fmaxf(amax, fabsf(y[k]));
      }
      for (int d = 1; d < 4; d <<= 1) { // over the 4 threads of the group
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
      }
      int const ex = xq_exponent(amax);
      uint2 const q = make_uint2(xq_pack4(y, ex), xq_pack4(y + 4, ex));
      uint32_t const s4 = xq_scale_word<16>(ex); // 16 threads: a 128-col block
      if (real) {
        *reinterpret_cast<uint2 *>(out + (size_t)t * K + c) = q;
        if ((l & 15) < XQ_LINES) {
          xq_scale_line(out, K, c / 128, t, l & 15, s4);
        }
      }
    }
#ifdef WS_ON
    WS_AT(13, real && threadIdx.x == 0) // wait-split: thread 0's quantized columns stored
#endif
  }
  __syncthreads();
#ifdef WS_ON
  WS_AT(14, threadIdx.x == 0) // wait-split: every thread's stores done
#endif
  if (threadIdx.x == 0) {
    cnt_add(done_cnt, 1); // release: the CTA's stores before (the barrier)
#ifdef WS_ON
    WS_AT(15, true) // wait-split: published
#endif
  }
  for (int c = 8 * threadIdx.x; c < I; c += 8 * 256) { // after the count
    rearm_parts8<2 * I, P>(part, t, c);
    rearm_parts8<2 * I, P>(part, t, I + c);
  }
}

#if HQS_PAR4
// (A02 ar718, HQS_PAR4) 4-column/thread variant of act_quant_swiglu_task for the main TP8 shared
// expert (K=512, I=320, P=5). Same arithmetic per column and same output bytes as the 8-column
// version (see the header comment); the CTA's 256 threads split 512 output columns 4 per thread
// (threads 0..79 real gate/up, 80..127 zero pad, 128..255 idle; warps 0..3 make 128-col blocks).
template <int K, int I, int P, int LIMIT_BITS>
__device__ __forceinline__ void act_quant_swiglu_task_par4(float const *part,
                                                           unsigned char *out,
                                                           uint32_t *done_cnt,
                                                           int t,
                                                           bool warm
                                                               STAGE_STAMP_PARAM WS_PARAM) {
  static_assert(K == 512 && I == 320 && P == 5,
                "act_quant_swiglu_task_par4: main TP8 shared-expert shape only");
  static_assert(K % 128 == 0 && I % 32 == 0 && I <= K,
                "act_quant_swiglu_task_par4: whole 128-col blocks / 32-col groups");
  float const lim = __int_as_float(LIMIT_BITS);
  int const l = threadIdx.x & 31;
#pragma unroll 1
  for (int pass = warm ? 1 : 0; pass < 2; pass++) {
    bool const real = pass == 1;
    if (real && threadIdx.x == 0) {
      STAGE_STAMP_AT(0)
    }
    for (int c = 4 * threadIdx.x; c < K; c += 4 * 256) {
      float y[4];
      if (c < I) { // a group is all h or all padding (I % 32 == 0)
        float gt[4], up[4];
        add_parts4<2 * I, P>(part, t, c, gt, !real);
        add_parts4<2 * I, P>(part, t, I + c, up, !real);
#ifdef WS_ON
        WS_AT(16 + (threadIdx.x >> 5), real && (threadIdx.x & 31) == 0)
#endif
        if (real && threadIdx.x == 0) {
          STAGE_STAMP_AT(1)
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
          y[k] = shared_swiglu(gt[k], up[k], lim);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          y[k] = 0.f;
        }
      }
      float amax = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        amax = fmaxf(amax, fabsf(y[k]));
      }
      for (int d = 1; d < 8; d <<= 1) { // over the 8 threads of the 32-col group
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
      }
      int const ex = xq_exponent(amax);
      uint32_t const q = xq_pack4(y, ex);
      uint32_t const s4 = xq_scale_word<32>(ex); // 32 threads: one 128-col block per warp
      if (real) {
        *reinterpret_cast<uint32_t *>(out + (size_t)t * K + c) = q;
        if ((l & 31) < XQ_LINES) {
          xq_scale_line(out, K, c / 128, t, l & 31, s4);
        }
      }
    }
#ifdef WS_ON
    WS_AT(13, real && threadIdx.x == 0)
#endif
  }
  __syncthreads();
#ifdef WS_ON
  WS_AT(14, threadIdx.x == 0)
#endif
  if (threadIdx.x == 0) {
    cnt_add(done_cnt, 1);
#ifdef WS_ON
    WS_AT(15, true)
#endif
  }
  for (int c = 4 * threadIdx.x; c < I; c += 4 * 256) { // after the count
    rearm_parts4<2 * I, P>(part, t, c);
    rearm_parts4<2 * I, P>(part, t, I + c);
  }
}
#endif // HQS_PAR4

// act_quant task (t, y) of grid (T, C, 1): token t, columns [y K / C,
// (y + 1) K / C); x a graph input (BUF_SLOTS {x, a graph tensor [T][K] bf16})
// or a gemm_fp8_tile's output in slots (X::y K parts, X::v[2] = K; BUF_SLOTS
// {}); warm: below (the dry pass; true for a
// graph input's node, which has none unless ACT_XQ_PREWAIT gives it the K3 pre-PDL stand-in pass). PARAMS {K}, or {K, I, L as fp32 bits}:
// h = SwiGLU of a gemm_fp8_tile's gate | up K parts (X::v[2] = 2 I; grid (T,
// 1, 1); act_quant_swiglu_task)
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class X,
          class... REST>
__device__ __forceinline__ void run_act_quant(Maps const &,
                                              G const &g,
                                              KernelLocals &L,
                                              StaticTask const &tk,
                                              bool warm = true) {
  // (DSV41_STATIC_QUANT_IN_COMBINE) counter < 0: a node with no task in any list -- the previous kernel's
  // hc_post_combine writes its buffer (tasks/hc_post_combine.cuh HCP_WRITE_XQ) -- so nothing below is
  // instantiated for it (it reads no tensor of this kernel)
  if constexpr (SELF::counter < 0) {
    return;
  } else {
  constexpr int K = PARAMS::v[0];
  constexpr int I = param_or0<PARAMS, 1>(); // SwiGLU: gate's width; 0: none
  static_assert(I > 0 || K % 512 == 0,
                "act_quant: whole warps of 128-column blocks "
                "(16 columns per thread, 8 threads per block)");
  static_assert(SELF::x == T && SELF::z == 1 && K % SELF::y == 0,
                "act_quant: grid (T, column slices)");
  // (DSV41_STATIC_QUANT_IN_COMBINE) counter < 0: a node with no tasks -- the previous kernel's hc_post_combine
  // writes its buffer (tasks/hc_post_combine.cuh HCP_WRITE_XQ) -- so this function never runs for it
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == 0 &&
                    SELF::counter >= -1,
                "act_quant: its output in this GPU's memory, a counter of its "
                "tasks");
  if constexpr (I > 0) { // h = SwiGLU of the gate | up K parts
    static_assert(X::buf >= 0 && X::v[0] == COMBINE_SLOTS &&
                      X::v[2] == 2 * I && X::y >= 1 && X::y <= 10 &&
                      SELF::y == 1,
                  "act_quant (SwiGLU): a GEMM's 2 I columns in at most 10 K "
                  "parts in slots, one task per token");
#if HQS_PAR4
    if constexpr (K == 512 && I == 320 && X::y == 5) {
      act_quant_swiglu_task_par4<K, I, X::y, param_at<PARAMS, 2>()>(
          buf_at<float const>(g, X::buf),
          buf_at<unsigned char>(g, SELF::buf),
          g.cnt + SELF::counter,
          tk.x,
          warm STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
    } else
#endif
    act_quant_swiglu_task<K, I, X::y, param_at<PARAMS, 2>()>(
        buf_at<float const>(g, X::buf),
        buf_at<unsigned char>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x,
        warm STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
  } else if constexpr (X::buf < 0) { // a graph tensor's bytes (POLL: params[3] = 1)
    // (FUSED SUBLAYERS, FINDINGS 12.51) x is not always a graph INPUT here: the
    // fused build binds the MoE's x to the attention's post, so X is a real node
    // of this same kernel (StaticNode<4,1,1,counter,...>) and these reads must
    // wait for its count first -- as gemm_tile does for its activation (line
    // 343). A graph input's producer is StaticNode<0,0,0> (x = 0): nothing to
    // wait for, so the two-kernel builds compile the same code they always did.
    // Measured without it: the fused layer's x_q came out quantized STALE bytes
    // (all zeros when the buffer was) while the attention's own x_out was
    // bit-exact -- the write was right, this reader was early.
    constexpr bool POLL_X = param_or<PARAMS, 3, 0>() == 1;
    if constexpr (!POLL_X && X::x > 0 && X::counter >= 0) {
      if (threadIdx.x == 0) {
        cnt_wait(cnt_now(g) + X::counter, X::x * X::y * X::z);
      }
      __syncthreads(); // (the count's acquire, then every thread's loads)
    }
    act_quant_task<K, K / SELF::y, POLL_X>(
        buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<unsigned char>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x,
        tk.y STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
  } else {
    static_assert(X::v[0] == COMBINE_SLOTS && X::v[2] == K && X::y >= 1 &&
                      X::y <= 10,
                  "act_quant: a GEMM's K parts in slots, at most 10 (in "
                  "registers, 8 values each)");
    act_quant_parts_task<K, X::y, K / SELF::y>(
        buf_at<float const>(g, X::buf),
        buf_at<unsigned char>(g, SELF::buf),
        g.cnt + SELF::counter,
        tk.x,
        tk.y,
        warm STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
  }
  }
}

#if ACT_XQ_PREWAIT
// K3 (generated for the x_q node only: static_schedule.xq_prewait_dry -> case calls this):
// the graph-input act_quant whose task body runs the stand-in pass before the deferred PDL wait and
// the real pass after it (act_quant_task<K, NC, false, true>); every later task of the node on the SM
// just waits and runs the real pass.
#endif
// Always defined for the generated case: with ACT_XQ_PREWAIT off (e.g. -DSTATIC_X_FLAG, where the
// generated pdl_wait_needed returns true and pdl_wait_cta already waited) it is the baseline task.
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class X,
          class... REST>
__device__ __forceinline__ void run_act_quant_prewait(Maps const &,
                                                      G const &g,
                                                      KernelLocals &L,
                                                      StaticTask const &tk,
                                                      bool warm = true) {
  constexpr int K = PARAMS::v[0];
  static_assert(param_or0<PARAMS, 1>() == 0 && param_or<PARAMS, 3, 0>() == 0,
                "run_act_quant_prewait: the graph-input (not swiglu, not polled) x_q only");
  static_assert(SELF::x == T && SELF::z == 1 && K % SELF::y == 0,
                "act_quant: grid (T, column slices)");
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == 0 && SELF::counter >= 0,
                "act_quant: its output in this GPU's memory, a counter of its tasks");
  static_assert(X::buf < 0, "run_act_quant_prewait: x is a graph input (by pointer)");
#if ACT_XQ_PREWAIT
  act_quant_task<K, K / SELF::y, false, true>(
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<unsigned char>(g, SELF::buf),
      g.cnt + SELF::counter,
      tk.x,
      tk.y STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2),
      warm);
#else
  (void)warm;
  act_quant_task<K, K / SELF::y, false>(
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<unsigned char>(g, SELF::buf),
      g.cnt + SELF::counter,
      tk.x,
      tk.y STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
#endif
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_act_quant() {
  return 0;
}

} // namespace static_mk
