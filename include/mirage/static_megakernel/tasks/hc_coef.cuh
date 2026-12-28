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
#ifndef HC_SSQ_UNROLL
// Default 1: unroll factor of the sum-of-squares load loop; 2 keeps two
// independent relaxed loads in flight (same additions in the same order).
#define HC_SSQ_UNROLL 2
#endif

#ifndef HC_GATHER_PIPE
// (J3, default off) pipelined hc_mix_tp_gather: issue every round's 16-B load
// before waiting on the first round's vector (the rounds are independent), then
// check/copy each; same bytes, same validity check, same fence.
#define HC_GATHER_PIPE 0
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

// MIXSTRIDE: mix's row stride in floats: N (the gemm_tile node's row length, 128) normally; 48 with
// HC_MIX_LOCAL48 on a sharded hc_mix (the compact-48 local slots buffer, hc_mix_tp_gather).
template <int KS, int HC, int H, int NMIX, int ITERS, int MIXSTRIDE>
__device__ HC_TASK_INLINE void hc_coef_task(float const *mix,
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
  HC_MARK(0)
  constexpr int CB = HC * HC; // comb lanes; pre: CB .. CB + HC - 1, post next
  static_assert(NMIX == CB + 2 * HC && NMIX + 1 <= HC_MIX_STRIDE &&
                    HC_COEF == 32,
                "hc_coef: the coefficients are one warp's lanes");
  constexpr int Q = HC_MIX_STRIDE / 4; // float4s per (part, token)
  static_assert(KS * Q <= 256 && NMIX % 4 == 0 && (HC * H) % 2048 == 0,
                "hc_coef: a thread per (K part, float4 of the mixes)");
  static_assert(32 % Q == 0, "hc_coef: a warp holds whole rows of the mixes");
  static_assert(MIXSTRIDE % 4 == 0 && MIXSTRIDE >= 2 * NMIX,
                "hc_coef (HC_MIX_LOCAL48): the mix row stride holds the 2 * NMIX read columns, whole float4s");
  float *mix_s = reinterpret_cast<float *>(scratch); // [8][HC_MIX_STRIDE]
  float *coef_s = mix_s + 8 * HC_MIX_STRIDE;         // [HC_COEF]
  int const lane = threadIdx.x & 31;
  int const ci = hc_coef_index<HC>(lane);
  float base = 0.f, scale = 0.f;
  if (threadIdx.x < NMIX) {
    base = hc_small[ci];
    scale = hc_small[NMIX + (lane < CB ? 2 : (lane < CB + HC ? 0 : 1))];
  }
  // R[t]'s sum of squares, 80 values per thread (the official mean over HC H). HC_RES_LATE (a fused sublayer): it runs
  // AFTER the mixes' poll below, because that poll is this task's only ordering point behind the producer of the
  // residual. In a layer of its own the residual is a graph input and nothing can be stale; fused behind the sublayer
  // that writes it (mHC's post: FINDINGS 12.50) an un-ordered read here takes whatever the previous launch left --
  // measured: pre = 1e-6 (sigmoid saturated by rms ~ 0) while the mixes, whose GEMM does wait, were bit-identical.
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
#if SASS5_BF16_BITMOVE
        float2 const f0 = hc_bf16x2_to_f2(v[i].x),
                     f1 = hc_bf16x2_to_f2(v[i].y),
                     f2 = hc_bf16x2_to_f2(v[i].z),
                     f3 = hc_bf16x2_to_f2(v[i].w);
#else
        float2 const f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const *>(&v[i].x)),
                     f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const *>(&v[i].y)),
                     f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const *>(&v[i].z)),
                     f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const *>(&v[i].w));
#endif
        s += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
             f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
      }
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      return s;
    }
#if HC_SSQ_UNROLL >= 2
#pragma unroll 2
#else
#pragma unroll 1
#endif
    for (int i = 0; i < (HC * H) / 256 / 8; i++) {
      uint4 const v = ld16_relaxed(rb + 16 * i);
#if SASS5_BF16_BITMOVE
      float2 const f0 = hc_bf16x2_to_f2(v.x), f1 = hc_bf16x2_to_f2(v.y),
                   f2 = hc_bf16x2_to_f2(v.z), f3 = hc_bf16x2_to_f2(v.w);
#else
      float2 const f0 = __bfloat1622float2(
                       *reinterpret_cast<__nv_bfloat162 const *>(&v.x)),
                   f1 = __bfloat1622float2(
                       *reinterpret_cast<__nv_bfloat162 const *>(&v.y)),
                   f2 = __bfloat1622float2(
                       *reinterpret_cast<__nv_bfloat162 const *>(&v.z)),
                   f3 = __bfloat1622float2(
                       *reinterpret_cast<__nv_bfloat162 const *>(&v.w));
#endif
      s += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
           f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    return s;
  };
#ifndef HC_RES_LATE
  float const ssq = res_ssq();
#endif
  HC_MARK(1)
  // thread p = K part p / Q, float4 p % Q of the mixes: the row's bf16 part
  // of fn (rows 4 q ..) + the rest (rows NMIX + 4 q ..); the rows above NMIX
  // and the K parts past KS: nothing. A slot is re-armed by this one reader.
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    int const pp = threadIdx.x / Q, q = threadIdx.x % Q;
    if (pp < KS && 4 * q < NMIX) {
      float const *const row = mix + ((size_t)pp * T + t) * MIXSTRIDE;
      float const *const m0 = row + 4 * q, *const m1 = row + NMIX + 4 * q;
      float4 v0 = ldf4_poll(m0), v1 = ldf4_poll(m1);
#if SASS5_POLL_BRANCHLESS
      {
        // both pending 16-B vectors stay in flight together (same loads, same
        // final valid values; only the re-load schedule changes)
        bool ok0 = validf4(v0), ok1 = validf4(v1);
        while (!(ok0 && ok1)) {
          if (!ok0) {
            v0 = ldf4_poll(m0);
            ok0 = validf4(v0);
          }
          if (!ok1) {
            v1 = ldf4_poll(m1);
            ok1 = validf4(v1);
          }
        }
      }
#else
      while (!validf4(v0)) {
        v0 = ldf4_poll(m0);
      }
      while (!validf4(v1)) {
        v1 = ldf4_poll(m1);
      }
#endif
      a = f4_add(v0, v1);
      if constexpr (REARM) {
        rearm16(m0);
        rearm16(m1);
      }
    }
  }
  HC_MARK(2)
#ifdef HC_RES_LATE
  // (HC_RES_LATE) The mixes above have landed -- the threads whose columns carry the coefficients polled them, and the
  // producer of the mixes counted its tasks, which it did after waiting for the producer of this task's residual. The
  // sum of squares below is read by ALL the threads, and its reduction spreads every lane's value across the warp, so
  // every thread has to reach that point: each one polls its own float4 of the same (K part, token) row first (the
  // mixes are written whole, so any 16 B of the row says the producer is past it).
  {
    int const pp2 = threadIdx.x / Q, q2 = threadIdx.x % Q;
    if (pp2 < KS) {
      float const *const r2 = mix + ((size_t)pp2 * T + t) * MIXSTRIDE + 4 * q2;
      float4 v = ldf4_poll(r2);
      while (!validf4(v)) {
        v = ldf4_poll(r2);
      }
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");   // acquire: what that producer wrote is visible below
    float const ssq = res_ssq();
    if (lane == NMIX / 4) { // entry NMIX of the row: the warp's sum of squares
      a.x += ssq;
    }
  }
#else
  if (lane == NMIX / 4) { // entry NMIX of the row: the warp's sum of squares
    a.x += ssq;
  }
#endif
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
#if SASS9_HC_COEF_SLIM
  float s9_coef_v = 0.f;
#endif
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
#if SASS9_HC_COEF_SLIM
    s9_coef_v = val;
#else
    coef_s[ci] = val;
#endif
  }
#if !SASS9_HC_COEF_SLIM
  __syncthreads();
#endif
  HC_MARK(3)
  if (threadIdx.x < 32) {
#if SASS9_HC_COEF_SLIM
    float const zv = s9_coef_v;
#else
    float const zv = coef_s[ci];
#endif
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

// (TP hc_mix shard) gather all KS K parts of token t from the exchange buffer into the local slots buffer.
// (HC_MIX_COMPACT48, J3) the exchange buffer holds only the 2 * NMIX = 48 columns hc_coef reads (row stride 48
// floats); the local slots buffer keeps its [MIXN] row stride, so the gather copies the 48 columns into it.
// (HC_MIX_LOCAL48) the local slots buffer is compact-48 too: layout [KS][T][48], row stride 48 floats, so the
// gather copies the 48 exchange columns straight into the same 48-float rows (bit-exact; hc_coef_task reads them
// with MIXSTRIDE = 48).
template <int KS, int MIXN>
__device__ __forceinline__ void hc_mix_tp_gather(G const &g, float *mix, size_t exoff, int t) {
  static_assert(GPUS > 1 && MIXN % 4 == 0 && MIXN > 0, "hc_mix_tp_gather: GPUS > 1, whole 16-B vectors");
  static_assert(!HC_MIX_LOCAL48 || (HC_MIX_COMPACT48 && MIXN == 128),
                "hc_mix_tp_gather (HC_MIX_LOCAL48): compact-48 local slots need HC_MIX_COMPACT48 and MIXN == 128");
  constexpr int EXCOLS = HC_MIX_COMPACT48 ? 48 : MIXN;
  static_assert(EXCOLS % 4 == 0 && EXCOLS <= MIXN, "hc_mix_tp_gather: whole 16-B exchange vectors");
  constexpr int LOCALCOLS = HC_MIX_LOCAL48 ? 48 : MIXN;
  static_assert(LOCALCOLS % 4 == 0 && EXCOLS <= LOCALCOLS, "hc_mix_tp_gather: whole 16-B local vectors");
  constexpr int VECS = EXCOLS / 4;
  constexpr size_t EX_ROW_BYTES = (size_t)EXCOLS * 4;
  constexpr size_t MIX_ROW_BYTES = (size_t)LOCALCOLS * 4;
  unsigned char const *const ex = g.rv + exoff + rg_set();
  unsigned char *const dst = reinterpret_cast<unsigned char *>(mix);
  int const nall = KS * VECS;
#if HC_GATHER_PIPE
  constexpr int MAXR = (KS * VECS + 255) / 256;
  uint4 u[MAXR];
  uint32_t soff[MAXR], doff[MAXR];
  bool active[MAXR];
#pragma unroll
  for (int r = 0; r < MAXR; r++) {
    int const i = threadIdx.x + r * 256;
    active[r] = i < nall;
    if (active[r]) {
      int const pp = i / VECS, v = i % VECS;
      soff[r] = (uint32_t)(((size_t)pp * T + t) * EX_ROW_BYTES + (size_t)v * 16);
      doff[r] = (uint32_t)(((size_t)pp * T + t) * MIX_ROW_BYTES + (size_t)v * 16);
      u[r] = ld16_poll(ex + soff[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < MAXR; r++) {
    if (active[r]) {
      while (!valid16w(u[r])) {
        poll_pause(STATIC_POLL_NS);
        u[r] = ld16_poll(ex + soff[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < MAXR; r++) {
    if (active[r]) *reinterpret_cast<uint4 *>(dst + doff[r]) = u[r];
  }
#else
  for (int i = threadIdx.x; i < nall; i += 256) {
    int const pp = i / VECS, v = i % VECS;
    size_t const soff = ((size_t)pp * T + t) * EX_ROW_BYTES + (size_t)v * 16;
    size_t const doff = ((size_t)pp * T + t) * MIX_ROW_BYTES + (size_t)v * 16;
    uint4 u = ld16_poll(ex + soff);
    while (!valid16w(u)) {
      poll_pause(STATIC_POLL_NS);
      u = ld16_poll(ex + soff);
    }
    *reinterpret_cast<uint4 *>(dst + doff) = u;
  }
#endif
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();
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
  // The input is a gemm_tile node's K parts in slots, laid out [split][T][N] (the epilogue's stride is N, the
  // weight's row count; HC_MIX_LOCAL48: [split][T][48], stride 48). This reader covers columns [0, 2 * NMIX) of a
  // row: mix + (split * T + t) * stride + [0, 2*NMIX), stride = MIXSTRIDE below.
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
  constexpr int SHARD = param_or<PARAMS, 4, 0>();
  static_assert(!HC_MIX_LOCAL48 || SHARD == 0 ||
                    (HC_MIX_COMPACT48 && MIX::v[2] == 128 && 2 * NMIXA <= 48),
                "hc_coef (HC_MIX_LOCAL48): a sharded hc_mix needs HC_MIX_COMPACT48, N == 128 and 48 read columns");
  float *h_post = nullptr, *h_comb = nullptr; // (slots -1: not exported)
  if constexpr (slot_at<BUF_SLOTS, 3>() >= 0) {
    h_post = buf_at<float>(g, slot_at<BUF_SLOTS, 3>());
    h_comb = buf_at<float>(g, slot_at<BUF_SLOTS, 4>());
  }
  if constexpr (SHARD != 0) {
    constexpr int EXSLOT = slot_at<BUF_SLOTS, 5>();
    static_assert(SHARD == 1 && EXSLOT >= 0 && GPUS > 1 && MIX::y > 0 &&
                      exchange_bytes[EXSLOT] ==
                          (size_t)MIX::y * T * (HC_MIX_COMPACT48 ? 48 : MIX::v[2]) * 4 &&
                      MIX::v[2] % 4 == 0 && (!HC_MIX_COMPACT48 || MIX::v[2] == 128),
                  "hc_coef: a sharded hc_mix needs its exchange buffer [MIX::y][T][MIX::v[2]] fp32 in buf_slots[5]");
    constexpr size_t EXOFF = exchange_offset[EXSLOT];
    hc_mix_tp_gather<MIX::y, MIX::v[2]>(g, buf_at<float>(g, MIX::buf), EXOFF, tk.x);
  }
  hc_coef_task<MIX::y, HC, K / HC, HC * HC + 2 * HC, PARAMS::v[3],
               (HC_MIX_LOCAL48 && SHARD != 0) ? 48 : MIX::v[2]>(
      buf_at<float const>(g, MIX::buf),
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
