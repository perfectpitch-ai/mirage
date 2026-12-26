// tasks/hc_coef.cuh -- DeepSeek-V4.1's mHC coefficients of a sublayer
// (kernel.py hc_split_sinkhorn), from the partial mixes of hc_mix. Task t of
// grid (T, 1, 1) = token t: adds the KS K parts of a gemm_tile node (the mixes
// as rows 0 .. NMIX - 1 from fn's bf16 part and rows NMIX .. 2 NMIX - 1 from the
// rest of fn: 0xFF prefill, polled), plus the sum of squares of R[t],
// / rms(R[t]), z = m s + b, then on warp 0's lanes pre = sigmoid(z[:HC]) + eps,
// post = 2 sigmoid(z[HC : 2 HC]), comb by softmax and Sinkhorn (hc_pre.cuh
// hc_comb_post). Output: row t of the node's buffer [T][HC_COEF] fp32: pre
// [HC], post [HC], comb [HC][HC] (row i = from stream i), then 0s; pre also to
// a graph tensor [T][HC] (the framework's state after a layer whose boundary it
// runs itself). Then the node's counter += 1.
#pragma once
#include "../core.cuh"
#include "hc_pre.cuh"

namespace static_mk {

// (13.ar.92) measurement: HC_MARK(p) stamps into stage stamps 0 and 1 where p is HC_STAMP0 or HC_STAMP1, so one run
// brackets the phase it is built for. 0 = the task's entry, 1 = the sum of squares done, 2 = the mixes polled,
// 3 = the reduction and the row's coefficients done (before comb), 4 = the task done.
// (13.ar.92) HC_SSQ_BATCH: the sum of squares' 10 loads of a thread's 80 values issued together instead of one per
// loop iteration. The adds stay in their order, so the result is bit-identical (1552 dumped tensors, 0 differ). It is
// off because it measured worse, not because it is wrong: 4.94 -> 5.41/5.44 us entry -> ssq done in paired 0 1 1 0
// arms, p10 2300.1/2298.0 against 2308.4/2304.0. The 4.56 us is not request-count limited -- 40 KB in 4.56 us is
// 8.8 GB/s, which is what one 512 B LDG a warp in flight against a 640 ns miss gives -- and skipping the whole sum of
// squares (task 11.04 -> 8.45) still leaves the layer's span at 23.5, so it is not on the critical path either.
#ifndef HC_SSQ_BATCH
#define HC_SSQ_BATCH 0
#endif
// (DSV41_HC_SSQ_PRE_GATHER, default off) with a TP-sharded hc_mix (SHARD != 0), run the
// residual's sum of squares BEFORE the cross-rank exchange gather instead of after it:
// the residual is a graph input (ready at the kernel's wait), while the gather spins on
// the other ranks' hc_mix tasks. The same operations in the same order -> bit-identical;
// only the sum of squares' latency moves into the gather wait. Not for an in-kernel
// residual (RES_CNT >= 0): that path keeps the gather first (the residual is not ready).
#ifndef HC_SSQ_PRE_GATHER
#define HC_SSQ_PRE_GATHER 0
#endif

#ifndef HC_STAMP0
#define HC_STAMP0 0
#endif
#ifndef HC_STAMP1
#define HC_STAMP1 1
#endif
#define HC_MARK(p)                                                             \
  if (threadIdx.x == 0) {                                                      \
    if ((p) == HC_STAMP0) {                                                    \
      STAGE_STAMP_AT(0)                                                        \
    }                                                                          \
    if ((p) == HC_STAMP1) {                                                    \
      STAGE_STAMP_AT(1)                                                        \
    }                                                                          \
  }

// measurement only (-DHC_NOINLINE): the task's body as a function of its own, so
// that its registers and code are not part of the kernel's one function
#ifndef HC_TASK_INLINE
#ifdef HC_NOINLINE
#define HC_TASK_INLINE __noinline__
#else
#define HC_TASK_INLINE __forceinline__
#endif
#endif

// (struct-tpshard) TP shard of the hc_mix gemm_tile: its grid y (KS K parts) is split over the GPUs (rank r owns
// parts [KS*r/GPUS, KS*(r+1)/GPUS)); every task still computes the unchanged partial of its part into the local
// buffer [KS][T][MIXN] fp32 AND multicasts its [T][MIXN] tile into the exchange buffer [KS][T][MIXN] fp32
// (EXOFF, 0xFF-filled per generation set; gemm_tile.cuh's exchange epilogue). hc_coef task t polls all KS parts
// of token t from this GPU's exchange copy and mirrors them into the local buffer; every GPU's local copy then
// holds the baseline full buffer bit for bit (the dump artifact stays at the same name/size), and hc_coef_task
// runs unchanged. The producer's local buffer stores are scalar 4-B writes, but the exchange is written by whole
// 16-B multicast stores; valid16w checks every 4-B word for safety.
template <int KS, int MIXN, size_t EXOFF>
__device__ __forceinline__ void hc_mix_tp_gather(G const &g, float *mix, int t) {
  static_assert(GPUS > 1 && MIXN % 4 == 0 && MIXN > 0, "hc_mix_tp_gather: GPUS > 1, whole 16-B vectors");
  constexpr int VECS = MIXN / 4;             // 16-B vectors per (part, token) row
  constexpr size_t ROW_BYTES = (size_t)MIXN * 4;
  unsigned char *const ex = g.rv + EXOFF + rg_set();
  int const nall = KS * VECS;
  for (int i = threadIdx.x; i < nall; i += 256) {
    int const pp = i / VECS, v = i % VECS;
    size_t const off = ((size_t)pp * T + t) * ROW_BYTES + (size_t)v * 16;
    uint4 u = ld16_poll(ex + off);
    int poll_spin = 0;
    (void)poll_spin;
    while (!valid16w(u)) {
      u = ld16_poll(ex + off);
      poll_pause_adaptive(poll_spin);
    }
    *reinterpret_cast<uint4 *>(reinterpret_cast<unsigned char *>(mix) + off) = u;
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();
}


template <int KS, int HC, int H, int NMIX, int ITERS, int MIXN,
          bool RES_LATE = false, bool SHARD_PRE = false, size_t EXOFF = 0>
__device__ HC_TASK_INLINE void hc_coef_task(G const &g,
                                             float const *mix,
                                             __nv_bfloat16 const *res,
                                             float const *hc_small,
                                             float *coef,
                                             float *h_pre,
                                             float *h_post,
                                             float *h_comb,
                                             uint32_t *done_cnt,
                                             int t,
                                             float rms_eps,
                                             float hc_eps,
                                             float post_mult,
                                             char *scratch
                                             STAGE_STAMP_PARAM) {
  (void)g; // used when HC_SSQ_PRE_GATHER moves the gather here
  HC_MARK(0)
  constexpr int CB = HC * HC; // comb lanes; pre: CB .. CB + HC - 1, post next
  static_assert(NMIX == CB + 2 * HC && NMIX + 1 <= HC_MIX_STRIDE &&
                    HC_COEF == 32,
                "hc_coef: the coefficients are one warp's lanes");
  constexpr int Q = HC_MIX_STRIDE / 4; // float4s per (part, token)
  static_assert(KS * Q <= 256 && NMIX % 4 == 0 && (HC * H) % 2048 == 0,
                "hc_coef: a thread per (K part, float4 of the mixes)");
  static_assert(32 % Q == 0, "hc_coef: a warp holds whole rows of the mixes");
  float *mix_s = reinterpret_cast<float *>(scratch); // [8][HC_MIX_STRIDE]
  float *coef_s = mix_s + 8 * HC_MIX_STRIDE;         // [HC_COEF]
  int const lane = threadIdx.x & 31;
  int const ci = hc_coef_index<HC>(lane);
  float base = 0.f, scale = 0.f;
  if (threadIdx.x < NMIX) {
    base = hc_small[ci];
    scale = hc_small[NMIX + (lane < CB ? 2 : (lane < CB + HC ? 0 : 1))];
  }
  // R[t]'s sum of squares, 80 values per thread (the official mean over HC H).
  // RES_LATE (-DHC_RES_LATE, a fused sublayer): runs after the mixes' poll
  // below. It is enabled only for a task whose residual is produced in this
  // kernel (RES_CNT >= 0; run_hc_coef also waits that counter before the
  // task). A graph-input residual (RES_CNT == -1) is ready: the early path
  // below runs the sum of squares while the mixes' GEMM is still landing.
  auto res_ssq = [&] {
    float s = 0.f;
    unsigned char const *const rb = reinterpret_cast<unsigned char const *>(
        res + (size_t)t * (HC * H) + threadIdx.x * ((HC * H) / 256));
    if (HC_SSQ_BATCH) {
      constexpr int NI = (HC * H) / 256 / 8;
      uint4 v[NI];
#pragma unroll
      for (int i = 0; i < NI; i++) v[i] = ld16_relaxed(rb + 16 * i);
#pragma unroll
      for (int i = 0; i < NI; i++) {
        float2 const f0 = hc_bf16x2_to_f2(v[i].x),
                     f1 = hc_bf16x2_to_f2(v[i].y),
                     f2 = hc_bf16x2_to_f2(v[i].z),
                     f3 = hc_bf16x2_to_f2(v[i].w);
        s += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
             f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      return s;
    }
#pragma unroll 1
    for (int i = 0; i < (HC * H) / 256 / 8; i++) {
      uint4 const v = ld16_relaxed(rb + 16 * i);
      float2 const f0 = hc_bf16x2_to_f2(v.x),
                   f1 = hc_bf16x2_to_f2(v.y),
                   f2 = hc_bf16x2_to_f2(v.z),
                   f3 = hc_bf16x2_to_f2(v.w);
      s += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
           f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    return s;
  };
  float ssq_early = 0.f;
  if constexpr (!RES_LATE) {
    ssq_early = res_ssq();
  }
#if HC_SSQ_PRE_GATHER
  // (DSV41_HC_SSQ_PRE_GATHER) the residual's sum of squares above overlaps the gather's
  // wait for the peers' hc_mix parts: the residual is a graph input, so only the mixes
  // need that exchange poll. Same gather, same local buffer, then the mix poll below.
  if constexpr (SHARD_PRE) {
    hc_mix_tp_gather<KS, MIXN, EXOFF>(g, const_cast<float *>(mix), t);
  }
#endif
  HC_MARK(1)
  // thread p = K part p / Q, float4 p % Q of the mixes: the row's bf16 part
  // of fn (rows 4 q ..) + the rest (rows NMIX + 4 q ..); the rows above NMIX
  // and the K parts past KS: nothing. A slot is re-armed by this one reader.
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f); // kept for the late re-poll below
  {
    int const pp = threadIdx.x / Q, q = threadIdx.x % Q;
    if (pp < KS && 4 * q < NMIX) {
      float const *const row = mix + ((size_t)pp * T + t) * MIXN;
      float const *const m0 = row + 4 * q, *const m1 = row + NMIX + 4 * q;
      v0 = ldf4_poll(m0);
      float4 v1 = ldf4_poll(m1);
      // both words in flight: reload only the one(s) still 0xFF (same values)
      int poll_spin = 0;
      (void)poll_spin;
      while (!validf4(v0) || !validf4(v1)) {
        if (!validf4(v0)) {
          v0 = ldf4_poll(m0);
        }
        if (!validf4(v1)) {
          v1 = ldf4_poll(m1);
        }
        poll_pause_adaptive(poll_spin);
      }
      a = f4_add(v0, v1);
      if constexpr (REARM) {
        rearm16(m0);
        rearm16(m1);
      }
    }
  }
  HC_MARK(2)
  if constexpr (RES_LATE) {
    // (HC_RES_LATE) The mixes above have landed -- the threads whose columns carry the coefficients polled them, and the
    // producer of the mixes counted its tasks, which it did after waiting for the producer of this task's residual. The
    // sum of squares below is read by ALL the threads, and its reduction spreads every lane's value across the warp, so
    // every thread has to reach that point: each one polls its own float4 of the same (K part, token) row first (the
    // mixes are written whole, so any 16 B of the row says the producer is past it). Threads with 4 q < NMIX already
    // observed m0 = r2 valid in the poll above, so they reuse v0 instead of polling the same word again.
    {
      int const pp2 = threadIdx.x / Q, q2 = threadIdx.x % Q;
      if (pp2 < KS && !(4 * q2 < NMIX)) {
        float const *const r2 = mix + ((size_t)pp2 * T + t) * MIXN + 4 * q2;
        float4 v = ldf4_poll(r2);
        int poll_spin = 0;
        (void)poll_spin;
        while (!validf4(v)) {
          v = ldf4_poll(r2);
          poll_pause_adaptive(poll_spin);
        }
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");   // acquire: what that producer wrote is visible below
      float const ssq = res_ssq();
      if (lane == NMIX / 4) { // entry NMIX of the row: the warp's sum of squares
        a.x += ssq;
      }
    }
  } else {
    if (lane == NMIX / 4) { // entry NMIX of the row: the warp's sum of squares
      a.x += ssq_early;
    }
  }
#pragma unroll
  for (int o = Q; o < 32; o <<= 1) {
    a = f4_add(a, f4_shfl_xor(a, o));
  }
  __syncthreads(); // the ring area is free once every warp has left the
                   // previous task
  if (lane < Q) {
    reinterpret_cast<float4 *>(mix_s)[(threadIdx.x >> 5) * Q + lane] = a;
  }
  __syncthreads();
  // (moe-sass 06) Only warp 0's coefficients are stored: its lanes are the
  // sole consumers of the reduced mixes and the Sinkhorn result. Run both on
  // warp 0 alone (all 32 lanes of warp 0 are active: the __shfl_*_sync masks
  // stay full); the other seven warps skip the serial Sinkhorn chain and stop
  // contending with warp 0's SMSP. The __syncthreads() points stay CTA-wide.
  if (threadIdx.x < 32) {
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) {
      m += mix_s[w * HC_MIX_STRIDE + lane];
    }
    float const rr =
        rsqrtf(__shfl_sync(0xffffffffu, m, NMIX) / (float)(HC * H) + rms_eps);
    float const z = __shfl_sync(0xffffffffu, m, ci) * rr * scale + base;
    float const val = lane >= CB && lane < CB + HC ? hc_sigmoid(z) + hc_eps
                                                   : (lane < NMIX ? z : 0.f);
    coef_s[ci] = val;
  }
  __syncthreads();
  HC_MARK(3)
  if (threadIdx.x < 32) {
    float const zv = coef_s[ci];
    float const c = hc_comb_post<HC, ITERS>(zv, lane, hc_eps, post_mult);
    if (lane < NMIX) { // this lane's coefficient: its place in the row is ci
      float const val = lane >= CB && lane < CB + HC ? zv : c;
      coef[(size_t)t * HC_COEF + ci] = val;
      if (lane >= CB && lane < CB + HC) {
        h_pre[(size_t)t * HC + lane - CB] = val;
      }
      if (h_post != nullptr && ci >= 2 * HC) { // the framework's triplet
        h_comb[(size_t)t * CB + ci - 2 * HC] = val;
      } else if (h_post != nullptr && ci >= HC) {
        h_post[(size_t)t * HC + ci - HC] = val;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    cnt_add(done_cnt, 1); // release: the token's coefficients
  }
}


// hc_coef task (token x). MIX: the hc_mix node (its K parts MIX::x, params {HC,
// H, NMIX}); PARAMS {rms eps, hc eps, post multiplier (fp32 bits), Sinkhorn
// iterations}; BUF_SLOTS {hc_small (base [NMIX], scale [3] fp32), pre [T][HC]
// fp32}; its buffer: the coefficients; its counter: T
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class MIX,
          class... IN>
#ifdef HC_RUN_NOINLINE // measurement only: the task's dispatch as a function of its own
__device__ __noinline__ void run_hc_coef(
#else
__device__ __forceinline__ void run_hc_coef(
#endif
        Maps const &,
                                            G const &g,
                                            KernelLocals &L,
                                            StaticTask const &tk) {
  constexpr int HC = 4, K = MIX::v[1], NMIXA = HC * HC + 2 * HC;
  // (FUSE) the residual streams (a.streams_out) are written in this kernel by the attention sublayer's
  // post; PARAMS[4]/[5] carry its counter and task count when it is an in-kernel producer. Wait it
  // directly before any residual read (the mix poll alone does not establish a release/acquire edge).
  constexpr int RES_CNT = param_or<PARAMS, 4, -1>();
  constexpr int SHARD = param_or<PARAMS, 6, 0>();   // (struct-tpshard) hc_mix parts split over GPUs; slot 5: exchange
  // The input is a gemm_tile node's K parts in slots, laid out [split][T][N] (the epilogue's stride is N, the
  // weight's row count: 128, or 64 with DSV41_HC_FN64). This reader covers columns [0, 2 * NMIX) of a row:
  // mix + (split * T + t) * N + [0, 2*NMIX).
  // A row split (x) is therefore free as long as one task still writes all of those columns -- ROWS = N / x >= 2 *
  // NMIX -- because that task writes its own rows whole, so the 0xFF poll of the 16 B blocks it re-arms still says
  // "the producer is past this". x == 1 is the special case ROWS == N; x = 2 (ROWS 64, twice the CTAs) is a
  // different launch, not a different computation: the split count is y, and the fp32 sum over the splits below is
  // untouched.
  static_assert(MIX::buf >= 0 && MIX::v[2] % MIX::x == 0 && MIX::v[2] / MIX::x >= 2 * NMIXA,
                "hc_coef: its input is a gemm_tile node's K parts in slots; the reader covers the first "
                "2 * NMIX (48) columns of a row, so a row split must still give 2 * NMIX rows per task");
  static_assert(SELF::x == T && SELF::buf >= 0 && SELF::counter >= 0,
                "hc_coef: a task per token, its buffer and counter");
  float *h_post = nullptr, *h_comb = nullptr; // (slots -1: not exported)
  if constexpr (slot_at<BUF_SLOTS, 3>() >= 0) {
    h_post = buf_at<float>(g, slot_at<BUF_SLOTS, 3>());
    h_comb = buf_at<float>(g, slot_at<BUF_SLOTS, 4>());
  }
  // (slot_or: a non-sharded hc_coef node has only slots 0..4; slot_at<..., 5> would fire the
  // core.cuh "the node has fewer slots" static_assert for those builds)
  constexpr int EXSLOT = slot_or<BUF_SLOTS, 5, -1>();
  constexpr int EXSLOT_ = EXSLOT >= 0 ? EXSLOT : 0;
  if constexpr (SHARD != 0) {
    static_assert(SHARD == 1 && EXSLOT >= 0 && GPUS > 1 && MIX::y > 0 &&
                      exchange_bytes[EXSLOT] == (size_t)MIX::y * T * MIX::v[2] * 4 && MIX::v[2] % 4 == 0,
                  "hc_coef: a sharded hc_mix needs its exchange buffer [MIX::y][T][MIX::v[2]] fp32 in buf_slots[5]");
  }
#if HC_SSQ_PRE_GATHER
  // (DSV41_HC_SSQ_PRE_GATHER) a graph-input residual (RES_CNT < 0) gathers inside
  // hc_coef_task after its sum of squares; an in-kernel residual gathers here.
  constexpr bool SHARD_PRE = SHARD != 0 && RES_CNT < 0;
  if constexpr (SHARD != 0 && RES_CNT >= 0) {
    hc_mix_tp_gather<MIX::y, MIX::v[2], exchange_offset[EXSLOT_]>(g, buf_at<float>(g, MIX::buf), tk.x);
  }
#else
  constexpr bool SHARD_PRE = false;
  if constexpr (SHARD != 0) {
    hc_mix_tp_gather<MIX::y, MIX::v[2], exchange_offset[EXSLOT_]>(g, buf_at<float>(g, MIX::buf), tk.x);
  }
#endif
  if constexpr (RES_CNT >= 0) {
    if (threadIdx.x == 0) cnt_wait(cnt_now(g) + RES_CNT, param_or<PARAMS, 5, 1>());
    __syncthreads();
  }
#ifdef HC_RES_LATE
  // Late sum of squares only when the residual has an in-kernel producer
  // (an hc_post: RES_CNT >= 0); a graph-input residual (RES_CNT == -1) is
  // ready and takes the early path, overlapping the mixes' GEMM.
  constexpr bool RES_LATE = RES_CNT >= 0;
#else
  constexpr bool RES_LATE = false;
#endif
  hc_coef_task<MIX::y, HC, K / HC, HC * HC + 2 * HC, PARAMS::v[3], MIX::v[2],
               RES_LATE, SHARD_PRE, exchange_offset[EXSLOT_]>(
      g, buf_at<float const>(g, MIX::buf),
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 2>()),
      buf_at<float const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<float>(g, SELF::buf),
      buf_at<float>(g, slot_at<BUF_SLOTS, 1>()),
      h_post,
      h_comb,
      cnt_now(g) + SELF::counter,
      tk.x,
      __int_as_float(PARAMS::v[0]),
      __int_as_float(PARAMS::v[1]),
      __int_as_float(PARAMS::v[2]),
      L.sm
      STAGE_STAMP_ARG(L.stage_stamps));
}

// dynamic shared memory: the scratch, inside the ring area
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_hc_coef() {
  static_assert((8 * HC_MIX_STRIDE + HC_COEF) * 4 <= RING_BYTES,
                "hc_coef: its scratch in the ring area");
  return RING_BYTES;
}

} // namespace static_mk
