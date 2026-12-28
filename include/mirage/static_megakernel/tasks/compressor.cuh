// tasks/compressor.cuh -- DeepSeek-V4.1's compressor (model.py Compressor
// L458-485, decode): task t = token t, grid (T, 1, 1); D = 512 (head_dim)
// columns over the first D / 8 = 64 threads (warps 0 and 1), thread i columns
// 8 i .. 8 i + 7. Its GEMM (a gemm_tile node in slots, [P][T][NW] fp32: x
// times wkv, and for R = 2 also wgate) comes first:
//   R = 1: wkv's K parts added in part order -> bf16 (the bf16 linear's
//          output) -> RMSNorm(gamma) -> latent.
//   R = 2: the K parts added (fp32: the official promotes x and the weights to
//          fp32) -> kv, score into row p % 2 of the token's request slot in
//          the state (a graph tensor [slots][R][2][D] fp32, kv | score: the
//          framework's ring in a serving layer; kept across
//          launches) -> when the group completes ((p + 1) % 2 == 0), per
//          column softmax over the 2 slots (max, expf, the sum, a division:
//          torch's) and kv0 w0 + kv1 w1 (each product rounded) -> bf16 ->
//          RMSNorm(gamma) -> latent.
// The latent (before RoPE: the index keys need it) -> row t of the node's
// buffer [T][D] bf16, only for a token whose group completed (the other rows
// are left as they are: wk multiplies them, index_k_post and ckv_post skip
// them). Then the node's counter += 1 (its readers wait for T: wk's gemm_tile
// reads the latent through a tensor map).
#pragma once
#include "../core.cuh"
#include "act_quant.cuh"
#include "ckv_post.cuh"

namespace static_mk {

#ifndef CMP_GQDIV
// (ar722 SASS audit) CMP_GQDIV: compressor R=2 pooling's two __fdiv_rn(e0/e1,
// sum) per element from one __frcp_rn(sum) and gq_div (Markstein, correctly
// rounded x/s from a correctly rounded reciprocal); same quotient bits for the
// normal e0/e1 in [0,1] and sum in [1,2]; macro default 0, StaticAttn injects
// -DCMP_GQDIV=1 by default (DSV41_STATIC_CMP_GQDIV=0 or -DCMP_GQDIV=0 disables).
#define CMP_GQDIV 0
#endif

// RMSNorm of a row of K columns held 8 per thread by the first K / 8 threads
// (on), as rms_norm_parts8 (q_norm.cuh) does it: the squares rounded, added in
// a fixed order (a thread's 8 in order, the warp's 32 by a butterfly, the
// warps in order); y = bf16(x * rsqrt(mean(x^2) + eps) * gamma). x: bf16
// values; gb: the thread's 8 gamma values. Every thread calls it (a barrier)
template <int K, int EPS_BITS>
__device__ __forceinline__ void
    cmp_rms_norm8(float const (&x)[8], bool on, uint4 gb, float (&y)[8]) {
  constexpr int NW = K / 256;
  static_assert(K % 256 == 0 && NW >= 1 && NW <= 8,
                "cmp_rms_norm8: 8 columns per thread, whole warps");
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __shared__ float red_c[8];
  if (on) {
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      ss = __fadd_rn(ss, __fmul_rn(x[k], x[k])); // no fma: the squares rounded
    }
    for (int d = 16; d > 0; d >>= 1) {
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, d));
    }
    if (l == 0) {
      red_c[w] = ss;
    }
  }
  __syncthreads();
  if (on) {
    float tot = red_c[0];
#pragma unroll
    for (int i = 1; i < NW; i++) {
      tot = __fadd_rn(tot, red_c[i]);
    }
    float const r =
        rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / K), __int_as_float(EPS_BITS)));
    __nv_bfloat162 const *g2 = reinterpret_cast<__nv_bfloat162 const *>(&gb);
#pragma unroll
    for (int k = 0; k < 4; k++) {
#if SASS5_BF16_BITMOVE
      float2 const gm = hc_bf16x2_to_f2(
          *reinterpret_cast<uint32_t const *>(&g2[k]));
#else
      float2 const gm = __bfloat1622float2(g2[k]);
#endif
#if SASS5_BF16_PACKROUND
      float const v0 = __fmul_rn(__fmul_rn(x[2 * k], r), gm.x);
      float const v1 = __fmul_rn(__fmul_rn(x[2 * k + 1], r), gm.y);
      s5_bf16r2(v0, v1, y[2 * k], y[2 * k + 1]);
#else
      y[2 * k] = bf16r(__fmul_rn(__fmul_rn(x[2 * k], r), gm.x));
      y[2 * k + 1] = bf16r(__fmul_rn(__fmul_rn(x[2 * k + 1], r), gm.y));
#endif
    }
  }
}

template <int D, int R, int NW, int P, int EPS_BITS,
          bool FUSED = false, int RD = 64, int CAP = 0, bool MEGA = false>
__device__ __forceinline__ void compressor_task(float const *part,
                                                __nv_bfloat16 const *gamma,
                                                int const *pos,
                                                float *state,
                                                long long const *req,
                                                long long const *prev,
                                                __nv_bfloat16 *out,
                                                uint32_t *done_cnt,
                                                int t,
                                                float const *freqs = nullptr,
                                                unsigned char *cache = nullptr,
                                                int const *pages = nullptr) {
  static_assert(D == 512 && (R == 1 || R == 2) && NW == (R == 1 ? D : 2 * D),
                "compressor: 512 columns, 8 per thread (threads 0..63); ratio "
                "1 (wkv) or 2 ([wkv; wgate])");
  int const c = 8 * threadIdx.x, p = pos[t];
  bool const on = threadIdx.x < D / 8;
  bool const fires = (p + 1) % R == 0; // the same for the whole CTA
  // Verify-block fast path (R = 2): every row has its own state copy
  // (req[u] == u), reads the previous row's copy (prev[u] == u - 1), and the
  // block's positions are consecutive (so the two ring slots alternate).  A
  // non-firing row only writes its own copy and the next firing row depends on
  // it; a firing row reads only the copy its previous row wrote.  Wait for that
  // one previous task's flag (done_cnt + 1 + t - 1) instead of the whole row
  // prefix, and let non-firing rows run without a wait.  Same arithmetic and
  // same per-column values; the old prefix wait is kept for every other case.
  bool pair_ok = false;
  if constexpr (R == 2) {
#ifdef SA_SHARED_RING
    static_assert(T <= 30, "compressor: per-task flags fit the counter line");
    if (prev != nullptr && req != nullptr) {
      bool ok = prev[0] == 0;
#pragma unroll
      for (int u = 0; u < T; u++) {
        ok = ok && req[u] == u &&
             (u == 0 || (prev[u] == u - 1 && pos[u] == pos[u - 1] + 1));
      }
      pair_ok = ok;
    }
#endif
  }
  float x[8] = {}; // the latent before the norm (bf16 values)
  uint4 gb = make_uint4(0, 0, 0, 0);
  if (on) {
    gb = *reinterpret_cast<uint4 const *>(gamma + c);
    if constexpr (R == 1) {
      add_parts8<NW, P>(part, t, c, x);
      rearm_parts8<NW, P>(part, t, c);
#if SASS5_BF16_PACKROUND
#pragma unroll
      for (int k = 0; k < 4; k++) {
        s5_bf16r2(x[2 * k], x[2 * k + 1], x[2 * k], x[2 * k + 1]); // wkv's bf16 output
      }
#else
#pragma unroll
      for (int k = 0; k < 8; k++) {
        x[k] = bf16r(x[k]); // wkv's bf16 output
      }
#endif
    } else {
      float kv[8], sc[8];
      add_parts8<NW, P>(part, t, c, kv);     // wkv(x), fp32
      add_parts8<NW, P>(part, t, D + c, sc); // wgate(x), fp32
      rearm_parts8<NW, P>(part, t, c);
      rearm_parts8<NW, P>(part, t, D + c);
      int const slot = p % R;
      // the framework's ring: row (request slot) R + p % R holds kv | score
      float *const st0 = state + (size_t)req[t] * R * 2 * D;
#ifdef SA_SHARED_RING
      // (rebuild 2026-12-10, 13.ar.275) A VERIFY'S ROWS ARE CONSECUTIVE POSITIONS OF ONE REQUEST: the firing row's
      // pooling reads the slot the row BEFORE it wrote, in an earlier task of THIS launch. The ring KV only needed
      // the write to be visible; a compressed latent is a pooled, order-dependent value, so the row must also be
      // complete. The node's counter counts finished tasks and is added at the end of each, so waiting for `t`
      // orders rows 0..t-1 ahead of row t. Task 0 never waits, so there is no cycle.
      // (fix 2026-12-10) EVERY row touches the state ring, not just the firing one: the row after a firing row
      // writes the SAME slot the pool still has to read (p % R repeats every R rows). A firing-only wait lets
      // row t + 1 overwrite slot p % R before row t pool reads it -- the pool then mixes the wrong pair.
      // Every row waits for rows 0 .. t - 1: state access is serialized in row order, task 0 waits for nothing.
      if (t > 0) {
        if (pair_ok) {
          if (fires) {
            cnt_wait(done_cnt + 1 + (t - 1), 1);
          }
        } else {
          cnt_wait(done_cnt, (uint32_t)t);
        }
      }
#endif
      // (fix 13.ar.285) state_prev: with per-position state staging (a verify block stages one state copy per
      // token, the reference s per-position compressor state), the other ring slot comes from the PREVIOUS
      // token s copy. Without it (serving), from this row s own copy -- the ring semantics, unchanged: row 0 s
      // "previous" is copy 0, the committed ring, so the same-copy read is right for it too.
      float *const st_o = (prev != nullptr) ? state + (size_t)prev[t] * R * 2 * D : st0;
      float4 *const ka = reinterpret_cast<float4 *>(st0 + slot * 2 * D + c);
      float4 *const sa = reinterpret_cast<float4 *>(st0 + slot * 2 * D + D + c);
      ka[0] = make_float4(kv[0], kv[1], kv[2], kv[3]);
      ka[1] = make_float4(kv[4], kv[5], kv[6], kv[7]);
      sa[0] = make_float4(sc[0], sc[1], sc[2], sc[3]);
      sa[1] = make_float4(sc[4], sc[5], sc[6], sc[7]);
      if (fires) { // slot 1 is this step's (p odd), slot 0 the step before's
        float4 const *const a =
            reinterpret_cast<float4 const *>(st_o + (1 - slot) * 2 * D + c);
        float4 const *const b =
            reinterpret_cast<float4 const *>(st_o + (1 - slot) * 2 * D + D + c);
#pragma unroll
        for (int h = 0; h < 2; h++) {
          // (vopt-attn2) one half's previous-slot 8 floats at a time: their live
          // range no longer crosses the state stores/softmax (was 8 STL.64 +
          // 16 LDL spills); the reads are disjoint from the slot just stored.
          float4 const u = a[h], v = b[h];
          float const k0[4] = {u.x, u.y, u.z, u.w};
          float const s0v[4] = {v.x, v.y, v.z, v.w};
#if SASS6_PACKROUND_EXT
          float xr[4];
#endif
#pragma unroll
          for (int j = 0; j < 4; j++) {
            int const k = 4 * h + j;
            float const k1 = kv[k], s0 = s0v[j], s1 = sc[k];
            // (vopt-attn2) finite s0/s1: expf(s0-m) + expf(s1-m) has one
            // argument +-0 (expf = 1) and the other -|s0-s1|, so one expf
            // suffices; e0/e1 and the add order are identical bit for bit.
            float const d = __fsub_rn(s0, s1);
            float const elo = expf(-fabsf(d));
            bool const ge = s0 >= s1;
            float const e0 = ge ? 1.0f : elo;
            float const e1 = ge ? elo : 1.0f;
            float const sum = __fadd_rn(e0, e1);
#if CMP_GQDIV
            // Markstein gq_div is exact while its FMA remainder is normal: e0 or
            // e1 is 1.0f (or both 1), and for the other term x in [2^-80, 1] with
            // s=sum in [1,2] the exact remainder's lsb is >= 2^-126, so the
            // quotient is bit-identical to __fdiv_rn (CPU oracle: all s and
            // random x >= 2^-80, 0 mismatches). Below 2^-80 (huge score gaps)
            // fall back to __fdiv_rn: same bits as before.
            float const rsum = __frcp_rn(sum);
            float w0, w1;
            if (elo >= 0x1p-80f) {
              w0 = gq_div(e0, sum, rsum);
              w1 = gq_div(e1, sum, rsum);
            } else {
              w0 = __fdiv_rn(e0, sum);
              w1 = __fdiv_rn(e1, sum);
            }
#if SASS6_PACKROUND_EXT
            xr[j] = __fadd_rn(__fmul_rn(k0[j], w0),
                              __fmul_rn(k1, w1));
#else
            x[k] = bf16r(__fadd_rn(__fmul_rn(k0[j], w0),
                                   __fmul_rn(k1, w1)));
#endif
#else
#if SASS6_PACKROUND_EXT
            xr[j] = __fadd_rn(__fmul_rn(k0[j], __fdiv_rn(e0, sum)),
                              __fmul_rn(k1, __fdiv_rn(e1, sum)));
#else
            x[k] = bf16r(__fadd_rn(__fmul_rn(k0[j], __fdiv_rn(e0, sum)),
                                   __fmul_rn(k1, __fdiv_rn(e1, sum))));
#endif
#endif
          }
#if SASS6_PACKROUND_EXT
#pragma unroll
          for (int j = 0; j < 4; j += 2) {
            int const k = 4 * h + j;
            s6_bf16r2(xr[j], xr[j + 1], x[k], x[k + 1]);
          }
#endif
        }
      }
    }
  }
  if (fires) { // uniform over the CTA: the norm's barrier
    float y[8];
    cmp_rms_norm8<D, EPS_BITS>(x, on, gb, y);
    if (on) {
      *reinterpret_cast<uint4 *>(out + (size_t)t * D + c) =
          pack_bf16x8(make_float4(y[0], y[1], y[2], y[3]),
                      make_float4(y[4], y[5], y[6], y[7]));
    }
    if constexpr (FUSED) {
      // (C4 ckv_post fusion) the compressed KV row from the same bf16 norm
      // values y[8] held by threads 0..63 (8 columns a thread): two adjacent
      // threads form one 16-column fp4 group (amax by one xor-1 shuffle), the
      // same RoPE, e4m3 scale, e2m1 bytes and row layout as tasks/ckv_post.cuh.
      // The latent store above stays for wk/index_k_post and the dumps.
      if (on && p / R < CAP) {
        int const j = p / R;
        int const physical =
            pages[(size_t)t * (CAP / 128) + j / 128] * 128 + j % 128;
        float xv[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
          xv[k] = y[k];
        }
        if (c >= D - RD) {
          float4 fq[2];
          float4 const *f =
              reinterpret_cast<float4 const *>(
                  freqs + ((size_t)(p + 1 - R) * (RD / 2) +
                           (c - (D - RD)) / 2) * 2);
#pragma unroll
          for (int k = 0; k < 2; k++) {
            fq[k] = f[k];
          }
#pragma unroll
          for (int k = 0; k < 4; k++) {
            float const a = xv[2 * k], b = xv[2 * k + 1];
            float const cr = (k & 1) ? fq[k / 2].z : fq[k / 2].x,
                        ci = (k & 1) ? fq[k / 2].w : fq[k / 2].y;
#if SASS5_BF16_PACKROUND
            float const v0 = __fmaf_rn(a, cr, -__fmul_rn(b, ci));
            float const v1 = __fmaf_rn(b, cr, __fmul_rn(a, ci));
            s5_bf16r2(v0, v1, xv[2 * k], xv[2 * k + 1]);
#else
            xv[2 * k] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
            xv[2 * k + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
#endif
          }
        }
        ckv_post_store<D, CAP, 8, MEGA>(cache, physical, c, xv);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (pair_ok) {
      cnt_add(done_cnt + 1 + t, 1); // release: row t's state copy and latent
    }
    cnt_add(done_cnt, 1); // release: the CTA's stores before (the barrier)
  }
}

// compressor task t = token t, grid (T, 1, 1); CW: the compressor's GEMM (a
// gemm_tile in slots: CW::y K parts, CW::v[2] = NW rows). PARAMS {D, R, eps
// (fp32 bits)}; C4 ckv_post fusion appends {RD (64, also the marker), CAP,
// MEGA (0/1)} and BUF_SLOTS {freqs, compressed KV cache, its page table} after
// the slots below (the compressor task writes the compressed KV row from its
// own bf16 norm values; ckv_post then only waits and releases). BUF_SLOTS
// {gamma (the compressor's norm, [D] bf16), positions
// ([T] int32), with R = 2 the state ([slots][R][2][D] fp32) and the request
// slots ([T] int64)}, graph tensors; the
// node's buffer: the latent [T][D] bf16; one counter of its tasks
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class CW,
          class... REST>
__device__ __forceinline__ void run_compressor(Maps const &,
                                               G const &g,
                                               KernelLocals &,
                                               StaticTask const &tk) {
  constexpr int D = PARAMS::v[0], R = PARAMS::v[1];
  constexpr int RD = param_or<PARAMS, 3, 0>();
  constexpr bool FUSED = RD != 0;
  constexpr int CAP = param_or<PARAMS, 4, 0>();
  constexpr bool MEGA = param_or<PARAMS, 5, 0>() != 0;
  static_assert(SELF::x == T && SELF::y == 1 && SELF::z == 1,
                "compressor: one task per token");
  static_assert(SELF::buf >= 0 && SELF::counter >= 0,
                "compressor: its output in its buffer, a counter of its tasks");
  static_assert(CW::buf >= 0 && CW::v[0] == COMBINE_SLOTS &&
                    CW::v[2] == (R == 1 ? D : 2 * D) && CW::y >= 1 &&
                    CW::y <= 8,
                "compressor: its GEMM's K parts in slots (at most 8)");
  float *state = nullptr;
  long long const *req = nullptr;
  long long const *prev = nullptr;
  if constexpr (R > 1) {
    state = buf_at<float>(g, slot_at<BUF_SLOTS, 2>());
    req = buf_at<long long const>(g, slot_at<BUF_SLOTS, 3>());
    if constexpr (slot_at<BUF_SLOTS, 4>() >= 0) {
      prev = buf_at<long long const>(g, slot_at<BUF_SLOTS, 4>());
    }
  }
  float const *freqs = nullptr;
  unsigned char *cache = nullptr;
  int const *pages = nullptr;
  if constexpr (FUSED) {
    constexpr int BASE = R > 1 ? 5 : 2;
    freqs = buf_at<float const>(g, slot_at<BUF_SLOTS, BASE>());
    cache = buf_at<unsigned char>(g, slot_at<BUF_SLOTS, BASE + 1>());
    pages = buf_at<int const>(g, slot_at<BUF_SLOTS, BASE + 2>());
  }
  compressor_task<D, R, CW::v[2], CW::y, PARAMS::v[2], FUSED, RD, CAP, MEGA>(
      buf_at<float const>(g, CW::buf),
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<int const>(g, slot_at<BUF_SLOTS, 1>()),
      state,
      req,
      prev,
      buf_at<__nv_bfloat16>(g, SELF::buf),
      g.cnt + SELF::counter,
      tk.x,
      freqs,
      cache,
      pages);
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_compressor() {
  return 0;
}

} // namespace static_mk
