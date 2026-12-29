// tasks/gemm_tile.cuh -- one bf16 GEMM tile: out[t][row0 + r] = sum over K
// tiles [k0, k0 + nk) of weight[row0 + r][k] * act[t][k], for r < ROWS (128, or
// 64) and the T tokens, streamed through the ring (runtime.cuh): the gemm_tile
// task type (gemm_tile_layer; run_gemm_tile below). `mode` (Combine, core.cuh)
// says how the K parts of the result are combined in the node's output buffer.
// The activation comes through its tensor map (after its producer counted all
// its tasks), or, polled (`polled`), from its producer's 0xFF-prefilled bf16
// buffer straight into the ring's stages, each 16 B as soon as it is written.
#pragma once
#include "../core.cuh"
#include "act_quant.cuh"

#ifndef GT_BATCH_SPLIT
#define GT_BATCH_SPLIT 1 // 13.ar.219: the split-K parts in one round trip
#endif

#ifndef GT_SLEEP_NS
#define GT_SLEEP_NS 0
#endif
// (draft-attn-deep, GT_LATE_PREFETCH) while thread 0 waits for the activation's producer, the other
// warps pull the weight stages the ring could not prefill (npre .. nst-1) into L2 with EVICT_LAST.
// The activation's producer is a latency chain (sparse_attn on the draft attention stages): the
// first npre stages are already in shared memory, and these fetches hide the rest of the weight's
// HBM round trip behind that wait. Same boxes, same addresses, same arithmetic: a cache hint only.
// Enabled for the draft attention builds (DSV41_DRAFT_FULL_CONTEXT=1); -DGT_LATE_PREFETCH=0 opts out
// and -DGT_LATE_PREFETCH=1 opts in for other builds.
#ifndef GT_LATE_PREFETCH
#if (defined(DSV41_DRAFT_FULL_CONTEXT) && DSV41_DRAFT_FULL_CONTEXT) || \
    (defined(STATIC_DEFER_PDL_GT_SAFE) && STATIC_DEFER_PDL_GT_SAFE)
#define GT_LATE_PREFETCH 1
#else
#define GT_LATE_PREFETCH 0
#endif
#endif
#if GT_LATE_PREFETCH
__device__ __forceinline__ void gt_tma3_l2(void const *d, int c0, int c1, int c2,
                                           uint64_t hint) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile.L2::cache_hint"
               " [%0, {%1, %2, %3}], %4;" ::"l"((uint64_t)d),
               "r"(c0), "r"(c1), "r"(c2), "l"(hint) : "memory");
}
#endif

namespace static_mk {

// a bf16 job: weight rows [row0, row0 + ROWS), K tiles [k0, k0 + nk) (the rows
// come from wmap's box); amap = the activation (nullptr: already in the stages)
__device__ __forceinline__ TileJob make_bf16_tile(CUtensorMap const *wmap,
                                                  CUtensorMap const *amap,
                                                  int row0,
                                                  int k0,
                                                  int nk) {
  TileJob j = {};
  j.kind = 0;
  j.nst = nk;
  j.row0 = row0;
  j.k0 = k0;
  j.wmap = wmap;
  j.amap = amap;
  return j;
}

// (sass-stalls-next) Force the per-token epilogue loops (and the gemm_fp8
// split-K publish loop) to unroll, so the float v[TW] row array stays in
// registers instead of a 32-byte local frame (gemm_fp8_task<...,64> currently
// emits 2x STL.128 + 6x LDL per epilogue row in a rolled t loop, while the
// 128-row instantiation is unrolled by ptxas and spills nothing). Default 0:
// the compiled SASS is unchanged unless -DDSV41_EPI_T_UNROLL=1 is added.
#ifndef DSV41_EPI_T_UNROLL
#define DSV41_EPI_T_UNROLL 0
#endif

template <int MODE>
__device__ __forceinline__ void tile_epilogue(
    void *out, int N, int row0, int split, int row, float const *v) {
  if (MODE == COMBINE_STORE) {
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
    for (int t = 0; t < T; t++) {
      reinterpret_cast<float *>(out)[t * N + row0 + row] = v[t];
    }
  } else if (MODE == COMBINE_STORE_BF16) {
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
    for (int t = 0; t < T; t++) {
      reinterpret_cast<__nv_bfloat16 *>(out)[t * N + row0 + row] =
          __float2bfloat16(v[t]);
    }
  } else if (MODE == COMBINE_SLOTS) {
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
    for (int t = 0; t < T; t++) {
      reinterpret_cast<float *>(out)[((size_t)split * T + t) * N + row0 + row] =
          v[t];
    }
  } else {
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
    for (int t = 0; t < T; t++) {
      red_add_fx(reinterpret_cast<unsigned long long *>(out) + t * N + row0 +
                     row,
                 v[t]);
    }
  }
}

// The whole CTA runs one tile (all 256 threads enter; roles by warp). `mode`,
// out, N and cnt are run-time arguments so that the streaming code exists once
// in the binary: as template parameters they would give one copy of the body
// per node, and each copy is fetched cold into the instruction cache the first
// time it runs. out = the node's output buffer, N its row length (the weight's
// rows), cnt = the node's counters (COMBINE_ADD, COMBINE_STORE). wt = tiles run
// so far on this SM since the last reset: accumulator stage wt % 4, parity (wt
// / 4) % 2. ROWS = the tile's weight rows (128, or 64: MMA M = 64, wmap has a
// 64-row box; the epilogue threads without a row only arrive). POLLED: polled =
// the activation [T][act_k] bf16, polled into the stages by all threads (j.amap
// == nullptr; the ring was just reset: the job's stages are slots 0 .. j.nst -
// 1); sm = the shared memory (generic address of base). Not POLLED: the
// activation comes through j.amap (polled, act_k, sm unused). Returns after the
// epilogue published the result (warps 2..5) or after the last stage was armed
// / issued (the others).
__device__ __forceinline__ void woa_store_quant(unsigned char *out, int N,
                                                 int row0, int row, float sum) {
  sum = bf16r(sum);
  float amax = fabsf(sum);
  for (int d = 16; d; d >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  int const ex = xq_exponent(amax);
  out[row0 + row] = cvt_e4m3_nv(sum * __uint_as_float((127u - ex) << 23));
  unsigned char *sf = out + N + (size_t)(row0 / 128) * SF_CHUNK;
  if ((row & 31) == 0) sf[row >> 5] = ex + 127;
  if (row >= 4 && row < 16) sf[row] = 0;
  if (row > 0 && row < 32)
    reinterpret_cast<uint4 *>(sf)[row] = make_uint4(0, 0, 0, 0);
}

__device__ __forceinline__ void woa_cluster_sync() {
  asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n\t"
               "barrier.cluster.arrive.relaxed.aligned;\n\t"
               "barrier.cluster.wait.aligned;\n\t"
               "fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}

// B=1 wo_a: the last arriving K part reduces in split order and writes
// MXFP8 once, in the same layout consumed by the wo_b tensor maps.
template <bool MX_READY>
__device__ __forceinline__ void woa_quant_tile(
    unsigned char *out, float *parts, uint32_t *cnt, int N, int row0,
    int split, int splits, int row, float v) {
  __shared__ int last;
  int const col = row0 + row;
  parts[(size_t)split * N + col] = v;
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (threadIdx.x == 64) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(cnt + 1 + row0 / 128) : "memory");
    last = old + 1 == splits;
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (last) {
    float sum = 0.f;
#if GT_BATCH_SPLIT
    // The parts are independent addresses; only the accumulation order matters
    // (fp32 adds are order-sensitive, so the order below is kept exactly). Issue
    // every load back to back -- one round trip instead of `splits` -- then add.
    if (splits <= 8) {
      uint32_t bits[8];
      int const n = splits;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        int const q = p < n ? p : n - 1; // a valid, ignored address for p >= n
        asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                     : "=r"(bits[p]) : "l"(parts + (size_t)q * N + col) : "memory");
      }
      sum = __uint_as_float(bits[0]);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        if (p < n) sum = sum + __uint_as_float(bits[p]);
      }
    } else
#endif
    {
      for (int p = 0; p < splits; ++p) {
        uint32_t bits;
        asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                     : "=r"(bits) : "l"(parts + (size_t)p * N + col) : "memory");
        float const v = __uint_as_float(bits);
        sum = p == 0 ? v : sum + v;
      }
    }
    woa_store_quant(out, N, row0, row, sum);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (threadIdx.x == 64) {
      if constexpr (MX_READY) cnt_add(cnt + 1 + N / 128 + row0 / 128, 1);
      cnt_add(cnt, splits);
    }
  }
}

#ifndef GT_TASK_INLINE
#ifdef GT_TASK_NOINLINE
#define GT_TASK_INLINE __noinline__
#else
#define GT_TASK_INLINE __forceinline__
#endif
#endif
template <int ROWS = 128, bool POLLED = false, bool MX = false,
          bool MX_READY = false, bool SHARE_READY = false, bool MX_CLUSTER = false,
          bool MX_STAGED = false>
__device__ GT_TASK_INLINE void gemm_tile_task(TileJob const j,
                                               uint32_t base,
                                               uint32_t tb,
                                               int &gl,
                                               int &gi0,
                                               int &gi1,
                                               int wt,
                                               int mode,
                                               void *out,
                                               int N,
                                               uint32_t *cnt,
                                               int row0,
                                               int split,
                                               __nv_bfloat16 const *polled,
                                               int act_k,
                                               char *sm,
                                               int s0 STAGE_STAMP_PARAM WS_PARAM, float *mx_parts = nullptr, int mx_splits = 0,
                                               float2 const *rope = nullptr,
                                               uint32_t const *share_cnt = nullptr,
                                               int shares = 0,
                                               int share_blocks = 0,
                                               unsigned char *mc = nullptr,
                                               unsigned char *rv = nullptr,
                                               size_t exoff = 0, bool exch = false) {
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int const a = acc_slot(wt), par = acc_round(wt) & 1;
  // After the CTA drains TMEM, the first ring tile can hold the DSM partials.
  // Reusing it keeps the reduction inside the task's dynamic shared-memory budget.
  auto *const cluster_parts = reinterpret_cast<float *>(sm);
  // MXT_T: one partial per token of the tile (T == 1 is the old scalar)
  float cluster_partial[TW];
#pragma unroll
  for (int _t = 0; _t < TW; ++_t) cluster_partial[_t] = 0.0f;
  int cluster_row = -1;
  if constexpr (MX_CLUSTER) {
    if (warp == 0 && lane == 0) {
      // Arm the weight loads first; the activation boxes join the same stage barriers.
      prefill_weights<ROWS>(j, base, 0, j.nst);
      gl = j.nst;
      for (int s = 0; s < j.nst; ++s) {
        if constexpr (SHARE_READY) {
          int const owner = ((j.k0 + s + 1) * shares - 1) / share_blocks;
          cnt_wait(share_cnt + 1 + owner, 1);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        tma3(j.amap, rt.full0 + 8 * s, base + s * FSTAGE + W_STAGE,
             0, 0, (j.k0 + s) * 2, EVICT_LAST);
      }
    }
#ifndef DSV41_WOA_LEGACY_O_ROUND
    if constexpr (!MX_STAGED) {
      // Legacy split K owns one head and rotates its last 64 channels in place.
      constexpr int LAST = 3;
      if (warp == 2) {
        mbar_wait(rt.full0 + 8 * LAST, 0);
        auto *x = reinterpret_cast<__nv_bfloat162 *>(sm + LAST * FSTAGE + W_STAGE + TW * 128);
        float2 const a = __bfloat1622float2(x[lane]);
        float2 const f = rope[lane];
        x[lane] = __floats2bfloat162_rn(__fmaf_rn(a.x, f.x, __fmul_rn(a.y, f.y)),
                                       __fmaf_rn(a.y, f.x, -__fmul_rn(a.x, f.y)));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
    }
#endif
    __syncthreads();
  } else if constexpr (POLLED) {
    if (warp == 0 && lane == 0) {
      load_job<ROWS>(j,
                     base,
                     gl,
                     -1,
                     0,
                     1 << 20 STAGE_STAMP_ARG(
                         stamp)); // timing build: stamp[0] first load issued
    }
    // the weight boxes load meanwhile. Per token, j.nst K tiles x 16 vectors of
    // 8 columns (each written whole by one 16-B store of the producer) -> the
    // stages. Vector cg of token t: stage cg / 16 (K tile j.k0 + cg / 16),
    // 64-column half (cg / 8) % 2, 16-B chunk cg % 8 of row t; 128-B swizzle:
    // chunk c ^ (t % 8)
    int const c0 = j.k0 * 128;
    if constexpr (SHARE_READY) {
      if (threadIdx.x == 32) {
        // Producer share s covers [floor(s*blocks/shares), floor((s+1)*blocks/shares)).
        int const first = ((j.k0 + 1) * shares - 1) / share_blocks;
        int const last = ((j.k0 + j.nst) * shares - 1) / share_blocks;
        for (int s = first; s <= last; ++s) cnt_wait(share_cnt + 1 + s, 1);
      }
      __syncthreads();
    }
    for (int v = threadIdx.x; v < T * j.nst * 16; v += 256) {
      int const t = v / (j.nst * 16), cg = v % (j.nst * 16), c = c0 + cg * 8;
      uint4 x;
      auto const *src = polled + (size_t)t * act_k + c;
      if constexpr (SHARE_READY) {
        x = ld16_poll(reinterpret_cast<unsigned char const *>(src));
      } else {
        do {
          x = ld16_poll(reinterpret_cast<unsigned char const *>(src));
        } while (!valid16(x));
      }
#ifndef DSV41_WOA_LEGACY_O_ROUND
      if constexpr (MX) {
        if ((c & 511) >= 448) {
          auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&x);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float2 const f = rope[((c & 511) - 448) / 2 + e];
            float2 const a = __bfloat1622float2(pairs[e]);
            pairs[e] = __floats2bfloat162_rn(__fmaf_rn(a.x, f.x, __fmul_rn(a.y, f.y)),
                                            __fmaf_rn(a.y, f.x, -__fmul_rn(a.x, f.y)));
          }
        }
      }
#endif
      int const s_ = cg >> 4, a_ = (cg >> 3) & 1, k_ = cg & 7;
      *reinterpret_cast<uint4 *>(sm + s_ * FSTAGE + W_STAGE + a_ * (TW * 128) +
                                 t * 128 + ((k_ ^ (t & 7)) << 4)) = x;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::
                     : "memory"); // these stores -> visible to the tensor core
    __syncthreads();
  }
  if (warp == 0) {
    if constexpr (!POLLED) {
      if (lane == 0) { // from stage s0 (the activation-wait prefill issued the
                       // ones before: run_gemm_tile); its stamp then marks
                       // the activation's readiness, not a load
        load_job<ROWS>(
            j,
            base,
            gl,
            -1,
            s0,
            1 << 20 STAGE_STAMP_ARG(
                s0 ? nullptr
                   : stamp)); // timing build: stamp[0] first load issued
      }
    }
  } else if (warp == 1 || warp == 6) {
#if STATIC_HOPPER
    int gi = (warp == 1) ? gi0 : gi1;
    if (wt >= ACC_STAGES) {
      if (lane == 0) {
        mbar_wait(rt.acc_empty0 + 8 * a,
                  (acc_round(wt) - 1) &
                      1); // the stage's previous tile is drained
      }
      __syncwarp();
    }
    gi = issue_job<ROWS>(j,
                         base,
                         tb,
                         warp == 1 ? 0 : 1,
                         gi,
                         a STAGE_STAMP_ARG((warp == 1 && stamp)
                                               ? stamp + 1
                                               : nullptr)); // stamp[1] landed
    if (warp == 1) {
      gi0 = gi;
    } else {
      gi1 = gi;
    }
#else
    if (lane == 0) {
      int gi = (warp == 1) ? gi0 : gi1;
      if (wt >= ACC_STAGES) {
        mbar_wait(rt.acc_empty0 + 8 * a,
                  (acc_round(wt) - 1) &
                      1); // the stage's previous tile is drained
      }
      gi = issue_job<ROWS>(j,
                           base,
                           tb,
                           warp == 1 ? 0 : 1,
                           gi,
                           a STAGE_STAMP_ARG((warp == 1 && stamp)
                                                 ? stamp + 1
                                                 : nullptr)); // stamp[1] landed
      if (warp == 1) {
        gi0 = gi;
      } else {
        gi1 = gi;
      }
    }
#endif
  } else if (warp >= 2 && warp <= 5) {
#if STATIC_HOPPER
    // gemm_fp8_task's 4-issuer roles use warps 3 and 4 as issuers; in gemm_tile they are epilogue,
    // so keep their cached ring stage counters in step with warps 1/6 (issue_job advanced gi0/gi1).
    gi0 += j.nst;
    gi1 += j.nst;
#endif
    float v[TW];
    int const row = drain_acc<ROWS>(tb, a, par, v);
#ifdef WS_ON
    WS_AT(0, threadIdx.x == 64) // wait-split: thread 64's accumulator drained
#endif
    if constexpr (MX_CLUSTER) {
      cluster_row = row;
#pragma unroll
      for (int _t = 0; _t < T; ++_t) cluster_partial[_t] = v[_t];
    } else if constexpr (MX) {
      static_assert(ROWS == 128);
      woa_quant_tile<MX_READY>(static_cast<unsigned char *>(out), mx_parts, cnt, N,
                     row0, split, mx_splits, row, v[0]);
      return;
    }
    if constexpr (!MX_CLUSTER && !MX) {
      if (exch) {
        // (struct-tpshard) PART-SHARDED hc_mix: tiles of the K part `split` (grid y, split over the GPUs) go to
        // the local slots buffer (unchanged below) AND are multicast into the exchange buffer [parts][T][N] fp32
        // (BUF_SLOTS[0], exoff = its exchange_offset; push16 adds the launch generation set). Every 128 epilogue
        // threads runs the shuffles (invalid rows carry v = 0) so __shfl_down_sync sees the full warp mask; the
        // 4 lanes of a column quad hold 4 consecutive columns of the same token (row = (warp & 3) * 32 + lane).
        int const l4 = threadIdx.x & 31;
        int const col = row0 + row;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          float const a0 = v[t];
          float const a1 = __shfl_down_sync(0xffffffffu, a0, 1);
          float const a2 = __shfl_down_sync(0xffffffffu, a0, 2);
          float const a3 = __shfl_down_sync(0xffffffffu, a0, 3);
          if (row >= 0 && (l4 & 3) == 0) {
            push16_mc(mc, rv,
                      exoff + rg_set() + ((size_t)split * T + t) * (size_t)N * 4 + (size_t)col * 4,
                   make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                              __float_as_uint(a2), __float_as_uint(a3)));
          }
        }
      }
      if (ROWS == 128 || row >= 0) {
        switch (mode) {
          case COMBINE_SLOTS:
            tile_epilogue<COMBINE_SLOTS>(out, N, row0, split, row, v);
            break;
          case COMBINE_ADD:
            tile_epilogue<COMBINE_ADD>(out, N, row0, split, row, v);
            break;
          case COMBINE_STORE_BF16:
            tile_epilogue<COMBINE_STORE_BF16>(out, N, row0, split, row, v);
            break;
          default:
            tile_epilogue<COMBINE_STORE>(out, N, row0, split, row, v);
            break;
        }
      }
#ifdef WS_ON
      WS_AT(1, threadIdx.x == 64) // wait-split: thread 64's output row stored
#endif
      asm volatile("bar.sync 1, 128;" ::: "memory");
#ifdef WS_ON
      WS_AT(2, threadIdx.x == 64) // wait-split: every epilogue thread's stores done
#endif
      if (threadIdx.x == 64 && mode != COMBINE_SLOTS) {
        cnt_add(cnt + (mode == COMBINE_ADD ? row0 / 128 : 0), 1);
      }
    }
  }
  if constexpr (MX_CLUSTER) {
    static_assert(ROWS == 128 && T >= 1 && T <= TW && MX && (SHARE_READY != MX_STAGED));
    // CTA rank is the split-K coordinate. Each output warp reduces one
    // 32-column quantization group in the original K-part order.
    __syncthreads();
    if (cluster_row >= 0) {
#pragma unroll
      for (int _t = 0; _t < T; ++_t)
        cluster_parts[cluster_row * T + _t] = cluster_partial[_t];
    }
    __syncthreads();
    woa_cluster_sync();
    if (split == 0) {
      int const row = threadIdx.x;
      if (row < 128) {
#pragma unroll
        for (int _t = 0; _t < T; ++_t) {
          int const _idx = row * T + _t;
          uint32_t const _addr = su32(cluster_parts + _idx);
          float _sum = cluster_parts[_idx];
#pragma unroll
          for (uint32_t p = 1; p < 8; ++p) {
            uint32_t remote;
            float pv;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(remote) : "r"(_addr), "r"(p));
            asm volatile("ld.shared::cluster.f32 %0, [%1];"
                         : "=f"(pv) : "r"(remote) : "memory");
            _sum = __fadd_rn(_sum, pv);
          }
          woa_store_quant(static_cast<unsigned char *>(out) + (size_t)_t * (size_t)N,
                          N, row0, row, _sum);
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        if constexpr (MX_READY) cnt_add(cnt + 1 + N / 128 + row0 / 128, 1);
        cnt_add(cnt, 8);
      }
    }
    woa_cluster_sync(); // the peer partials stay live until the reads finish
  }
}

// the ring's barriers made fresh for a GEMM task behind moe_experts on its SM
// (which re-laid the ring: L.ring_relaid), when the task waits for nothing else
// first. Out of line: one copy for all GEMM nodes instead of one inlined copy
// per node (the branch is rarely taken: a GEMM that reads only graph inputs
// normally runs before moe_experts, whose inputs it computes).
__device__ __noinline__ void ring_reinit_behind_queue() {
  ring_reinit(true);
}

// GEMM tile (x, y): weight rows [ROWS x, ROWS x + ROWS) times K part y of
// SELF::y -> the node's output buffer (SELF::buf). PARAMS: {mode (Combine), K,
// N (the weight's rows), polled (1: the activation is ACT's 0xFF-prefilled bf16
// buffer, polled into the stages; the node's rows are split over the GPUs and
// its output holds this GPU's rows only)[, L (skip_seq: a launch with every
// seq_lens <= L only counts the tasks; BUF_SLOTS {seq_lens})]}. MAP_SLOTS:
// {the weight's map (Maps::m; its 64-row box at the next slot), the
// activation's map (-1: polled)}. ROWS = N / SELF::x: 128, or 64 (e.g. N = 896
// rows in 14 tasks). ACT: the node that writes the activation (none: a graph
// input); without polling its tasks are counted in its counter.
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class ACT,
          class... IN>
#ifdef GT_RUN_NOINLINE // measurement only: the task's dispatch as a function of its own
__device__ __noinline__ void run_gemm_tile(
#else
__device__ __forceinline__ void run_gemm_tile(
#endif
        Maps const &maps,
                                              G const &g,
                                              KernelLocals &L,
                                              StaticTask const &tk) {
  constexpr int mode = PARAMS::v[0], K = PARAMS::v[1], N = PARAMS::v[2],
                WMAP = slot_at<MAP_SLOTS, 0>(), AMAP = slot_at<MAP_SLOTS, 1>();
  constexpr bool POLLED = param_at<PARAMS, 3>() == 1;
  constexpr int SKIP_LEN = param_or<PARAMS, 4, 0>();
  constexpr bool MX = param_or<PARAMS, 5, 0>() != 0;
  constexpr bool MX_READY = MX && param_or<PARAMS, 6, 0>() == 1;
  constexpr bool SHARE_READY = MX && param_or<PARAMS, 7, 0>() == 1;
  constexpr int MX_CLUSTER_MODE = param_or<PARAMS, 8, 0>();
  constexpr bool MX_STAGED = MX && MX_CLUSTER_MODE == 2;
  constexpr bool MX_CLUSTER = MX && (MX_CLUSTER_MODE == 1 || MX_STAGED);
  // (struct-tpshard) PARAMS[9] = 1: part-sharded slots GEMM (hc_mix): its K part (grid y) tiles are also
  // multicast into the exchange buffer in BUF_SLOTS[0] ([grid y][T][N] fp32, 0xFF-filled per generation).
  constexpr bool EXCH = param_or<PARAMS, 9, 0>() != 0;
  constexpr int EXSLOT = slot_or<BUF_SLOTS, 0, -1>();
  static_assert(!EXCH || (mode == COMBINE_SLOTS && !POLLED && !MX && SELF::counter < 0),
                "exchange epilogue: a non-polled slots GEMM without a counter");
  static_assert(!EXCH || (EXSLOT >= 0 && GPUS > 1 &&
                          exchange_bytes[EXSLOT < 0 ? 0 : EXSLOT] == (size_t)SELF::y * T * N * 4),
                "exchange epilogue: BUF_SLOTS[0] is the [grid y][T][N] fp32 exchange buffer");
  constexpr size_t EXOFF = EXCH ? exchange_offset[EXSLOT < 0 ? 0 : EXSLOT] : 0;
  static_assert(MX_CLUSTER_MODE != 3, "staged wo_a requires an 8-CTA schedule");
  static_assert(!MX_CLUSTER || ((SHARE_READY != MX_STAGED) && SELF::y == 8 && K == 4096));
  static_assert(!MX_STAGED || (!POLLED && MX_READY && param_or<ACT, 8, 0>() == 6));
  static_assert(!SHARE_READY || (POLLED && ACT::counter >= 0 && ACT::z > 1 &&
                                param_or<ACT, 9, 0>() == 1));
  static_assert(
      K > 0 && K % (128 * SELF::y) == 0,
      "params = {mode, K, N, polled}; each K part is whole 128-column tiles");
  if constexpr (SKIP_LEN > 0) {
    static_assert(mode == COMBINE_ADD && !POLLED && SELF::counter >= 0,
                  "skip_seq: an add GEMM, not polled");
    // every token's seq_lens <= SKIP_LEN: the readers read nothing this launch,
    // so the task only counts itself (the buffer stays 0)
    int const *seq = buf_at<int const>(g, slot_at<BUF_SLOTS, 0>());
    if (__syncthreads_and(threadIdx.x >= T || seq[threadIdx.x] <= SKIP_LEN)) {
      if (threadIdx.x == 0) {
        cnt_add(cnt_now(g) + SELF::counter + tk.x * (N / SELF::x) / 128, 1);
      }
      return;
    }
  }
  constexpr int pieces = K / 128 / SELF::y; // K tiles of 128 per task
  constexpr int ROWS = N / SELF::x;
#ifdef DSV41_GEMM_DBG
  // Diagnosis only: which task of which node actually ran. SELF::buf names the node's own buffer slot (the layer
  // declares them: buf.31 o_q, buf.32 wo_a_part, buf.34 wo_b_part ...), so a census is attributable.
  if (threadIdx.x == 0) {
    printf("[gemm_task] buf %d N %d K %d x %d y %d sx %d sy %d rows %d pieces %d bx %d\n", (int)SELF::buf, N, K,
           tk.x, tk.y, (int)SELF::x, (int)SELF::y, ROWS, pieces, (int)blockIdx.x);
  }
#endif
  static_assert(ROWS * SELF::x == N && (ROWS == 128 || ROWS == 64),
                "128 or 64 weight rows per task");
  static_assert(mode == COMBINE_SLOTS || mode == COMBINE_ADD ||
                    mode == COMBINE_STORE || mode == COMBINE_STORE_BF16,
                "mode: Combine");
  static_assert((mode != COMBINE_STORE && mode != COMBINE_STORE_BF16) ||
                    SELF::y == 1,
                "plain stores: one K part");
  static_assert(SELF::buf >= 0 && (mode == COMBINE_SLOTS || SELF::counter >= 0),
                "the node's output buffer and counters");
  static_assert(WMAP + (POLLED ? 0 : 1) < MAX_MAPS && AMAP < MAX_MAPS,
                "map slots");
  if constexpr (POLLED || MX_STAGED) {
    if constexpr (MX_STAGED) {
      // The graph's dedicated attention stage completed before this segment.
      uint32_t rank, width;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(width));
      if (width != 8 || rank != uint32_t(tk.y)) {
        if (threadIdx.x == 0) {
          printf("[probe woa_staged] rank %u width %u tk (%d,%d) bidx %u grid (%u,%u,%u) buf %d\n",
                 rank, width, tk.x, tk.y, blockIdx.x, gridDim.x, gridDim.y, gridDim.z, (int)SELF::buf);
        }
        return;
      }
    }
    static_assert(ROWS == 128 && ACT::buf >= 0 && (!MX_CLUSTER || AMAP >= 0),
                  "128-row projection from an attention buffer; clustered staging needs a TMA map");
    static_assert(pieces >= 2 && pieces <= SMAX,
                  "polled: 2..SMAX K tiles per task (both issuers need a "
                  "stage; the activation is "
                  "written into the stages up front)");
    // fresh ring and accumulator barriers: the job's stages must be slots 0 ..
    // pieces - 1
    __syncthreads();
    if (threadIdx.x == 0) {
      ring_reinit(true);
    }
    L.gl = L.gi0 = L.gi1 = 0;
    L.wt = 0;
    __syncthreads();
    TileJob const j = make_bf16_tile(
        &maps.m[WMAP], MX_CLUSTER ? &maps.m[AMAP] : nullptr,
        tk.x * ROWS, tk.y * pieces, pieces);
    // the output: this GPU's rows only, [K parts][T][N / GPUS] (its row blocks
    // [rank N / GPUS, + N / GPUS)), not the full width: a smaller buffer, and
    // the buffers allocated after it keep their addresses
    constexpr int MX_PARTS = slot_or<BUF_SLOTS, 0, -1>();
    float2 const *rope = nullptr;
    if constexpr (MX) {
      static_assert(T == 1 && K == 4096 && (MX_STAGED || MX_PARTS >= 0) && SELF::counter >= 0);
    }
    if constexpr (MX && !MX_STAGED) {
      auto const *pos = buf_at<int const>(g, slot_at<BUF_SLOTS, 1>());
      rope = buf_at<float2 const>(g, slot_at<BUF_SLOTS, 2>()) + size_t(*pos) * 32;
    }
    int lgl = L.gl, lgi0 = L.gi0, lgi1 = L.gi1, lwt = L.wt;
    gemm_tile_task<ROWS, true, MX, MX_READY, SHARE_READY, MX_CLUSTER, MX_STAGED>(j,
                               L.base,
                               L.tb,
                               lgl,
                               lgi0,
                               lgi1,
                               lwt,
                               mode,
                               buf_at<void>(g, SELF::buf),
                               MX ? N : N / GPUS,
                               cnt_now(g) +
                                   (SELF::counter < 0 ? 0 : SELF::counter),
                               MX ? tk.x * ROWS : tk.x * ROWS - g.rank * (N / GPUS),
                               tk.y,
                               buf_at<__nv_bfloat16 const>(g, ACT::buf),
                               K,
                               L.sm,
                               0 STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2),
                               MX && !MX_STAGED ? buf_at<float>(g, MX_PARTS) : nullptr, SELF::y, rope,
                               SHARE_READY ? cnt_now(g) + ACT::counter : nullptr,
                               ACT::z, param_or<ACT, 5, 0>() == 0 ? K / 128 : 64,
                               g.mc, g.rv, EXOFF, EXCH);
    L.gl = lgl; L.gi0 = lgi0; L.gi1 = lgi1; L.wt = lwt + 1;
  } else {
    TileJob const j = make_bf16_tile(&maps.m[ROWS == 64 ? WMAP + 1 : WMAP],
                                     &maps.m[AMAP],
                                     tk.x * ROWS,
                                     tk.y * pieces,
                                     pieces);
    int npre = 0; // stages the activation-wait prefill issued (runtime.cuh)
    if constexpr (ACT::x > 0) { // the activation is a node's output: wait until
                                // all its tasks are counted
      static_assert(ACT::counter >= 0,
                    "the activation's producer counts its tasks");
      __syncthreads();
#ifdef GEMM_RELAID_PREFILL
      // (11-20, default off) after moe_experts re-laid the ring: its barriers
      // made fresh now, before the wait (moe_experts' async work has ended
      // with its task), so that the weights prefill here too (the LM head's
      // GEMM behind the last MoE layer's experts streams its weights while
      // the post computes its input)
      bool const relaid_now = L.ring_relaid;
      if (L.ring_relaid) {
        if (threadIdx.x == 0) {
          ring_reinit(true);
        }
        L.gl = L.gi0 = L.gi1 = 0;
        L.wt = 0;
        L.ring_relaid = false;
        __syncthreads();
      }
#endif
      // the weights first (not after moe_experts re-laid the ring: its
      // barriers are made fresh after the wait)
      npre = L.ring_relaid ? 0 : prefill_stages(j.nst);
#if defined(GEMM_RELAID_PREFILL) && defined(GEMM_RELAID_PREFILL_N)
      if (relaid_now && npre > GEMM_RELAID_PREFILL_N) { // (a smaller burst
        npre = GEMM_RELAID_PREFILL_N; // of HBM reads beside the post)
      }
#endif
      if (threadIdx.x == 0) {
        if (npre) {
          prefill_weights<ROWS>(j, L.base, L.gl, npre);
        }
#ifdef STATIC_DEFER_PDL_WAIT
        // (attn-persist) weights are static: prefill them before the deferred
        // PDL wait; wait here before the activation counter / TMA reads.
#ifndef STATIC_SKIP_TASK_PDL_WAIT  // (DSV41_DRAFT_ATTN0_PDL_FRONT) front tasks need not wait the writer
        pdl_wait_task();
#endif
#endif
        cnt_wait(cnt_now(g) + ACT::counter, ACT::x * ACT::y * ACT::z);
#ifdef GEMM_ACT_PROXY_FENCE // (11-20, default off) the activation's generic
        // stores (another task's) before this thread's TMA reads of them
        asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
#ifdef STATIC_TIMING_BUILD
        if (npre && L.stage_stamps) {
          L.stage_stamps[0] = gtime(); // the activation ready (no load stamp)
        }
#endif
        if (L.ring_relaid) {
          ring_reinit(true);
        }
        if (npre) {
          prefill_acts(j, L.base, L.gl, npre);
        }
      }
#if GT_LATE_PREFETCH
      else if (npre < j.nst && (threadIdx.x & 31) == 0) {
        // one lane a warp (warps 1..7): the remaining stages' weight boxes into L2
        int const gw = (threadIdx.x >> 5) - 1; // 0..6
        for (int s = npre + gw; s < j.nst; s += 7) {
          gt_tma3_l2(j.wmap, 0, j.row0, (j.k0 + s) * 2, EVICT_LAST);
        }
      }
#endif
      if (L.ring_relaid) {
        L.gl = L.gi0 = L.gi1 = 0;
        L.wt = 0;
      }
      L.gl += npre; // the loader continues at stage npre (lane 0 of warp 0's
                    // copy is the one used; every thread keeps the same)
      __syncthreads();
    } else if (L.ring_relaid) { // after moe_experts on this SM: fresh ring and
                                // accumulator barriers
      __syncthreads();
      if (threadIdx.x == 0) {
        ring_reinit_behind_queue();
      }
      L.gl = L.gi0 = L.gi1 = 0;
      L.wt = 0;
      __syncthreads();
    }
#if defined(STATIC_DEFER_PDL_WAIT) && defined(STATIC_DEFER_PDL_GT_SAFE)
    else if constexpr (!MX) {
      // (struct-overlap) graph-input activation (ACT::x == 0): the weight tiles
      // are still static. Issue the first npre weight stages before the deferred
      // PDL wait (the previous grid is draining; these CTAs are already resident
      // on the SMs it freed), wait once, then issue the activations into the same
      // stages. The remaining stages' weights are L2-prefetched by warps 1..7
      // while thread 0 waits. Mirrors the ACT::x > 0 branch above; no arithmetic
      // or ordering of the GEMM changes.
      __syncthreads();
      npre = prefill_stages(j.nst);
      if (threadIdx.x == 0) {
        if (npre) {
          prefill_weights<ROWS>(j, L.base, L.gl, npre);
        }
#ifndef STATIC_SKIP_TASK_PDL_WAIT  // (DSV41_DRAFT_ATTN0_PDL_FRONT) front tasks need not wait the writer
        pdl_wait_task();
#endif
        if (npre) {
          prefill_acts(j, L.base, L.gl, npre);
        }
      }
#if GT_LATE_PREFETCH
      else if (npre < j.nst && (threadIdx.x & 31) == 0) {
        int const gw = (threadIdx.x >> 5) - 1; // 0..6
        for (int s = npre + gw; s < j.nst; s += 7) {
          gt_tma3_l2(j.wmap, 0, j.row0, (j.k0 + s) * 2, EVICT_LAST);
        }
      }
#endif
      L.gl += npre;
      __syncthreads();
    }
#endif
    static_assert(!MX || (T == 1 && ROWS == 128 && SELF::counter >= 0));
    constexpr int MX_PARTS = slot_or<BUF_SLOTS, 0, -1>();
    static_assert(!MX || MX_PARTS >= 0);
    int lgl = L.gl, lgi0 = L.gi0, lgi1 = L.gi1, lwt = L.wt;
    gemm_tile_task<ROWS, false, MX, MX_READY>(j,
                         L.base,
                         L.tb,
                         lgl,
                         lgi0,
                         lgi1,
                         lwt,
                         mode,
                         buf_at<void>(g, SELF::buf),
                         N,
                         cnt_now(g) + (SELF::counter < 0 ? 0 : SELF::counter),
                         tk.x * ROWS,
                         tk.y,
                         nullptr,
                         0,
                         L.sm,
                         npre STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2),
                         MX ? buf_at<float>(g, MX_PARTS) : nullptr,
                         SELF::y,
                         nullptr, nullptr, 0, 0,
                         g.mc, g.rv, EXOFF, EXCH);
    L.gl = lgl; L.gi0 = lgi0; L.gi1 = lgi1; L.wt = lwt + 1;
  }
#if GT_SLEEP_NS > 0
  // (13.ar.172) DIAGNOSTIC ONLY, never a default: a pure delay at the end of every gemm_tile node on this SM. The
  // additive form of 13.ar.171s probe. A window layers chain is wq_b -> sparse_attn -> wo_a -> wo_b, and 13.ar.171
  // showed the middle node has >5 us of slack; this asks whether the GEMM stages that bracket it do.
  __nanosleep(GT_SLEEP_NS);
#endif
}

// dynamic shared memory: the ring
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_gemm_tile() {
#if STATIC_HOPPER
  return HOP_ACC_END;
#else
  return RING_BYTES;
#endif
}

} // namespace static_mk
