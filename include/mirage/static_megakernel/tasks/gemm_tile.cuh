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

template <int MODE>
__device__ __forceinline__ void tile_epilogue(
    void *out, int N, int row0, int split, int row, float const *v) {
  if (MODE == COMBINE_STORE) {
    for (int t = 0; t < T; t++) {
      reinterpret_cast<float *>(out)[t * N + row0 + row] = v[t];
    }
  } else if (MODE == COMBINE_STORE_BF16) {
    for (int t = 0; t < T; t++) {
      reinterpret_cast<__nv_bfloat16 *>(out)[t * N + row0 + row] =
          __float2bfloat16(v[t]);
    }
  } else if (MODE == COMBINE_SLOTS) {
    for (int t = 0; t < T; t++) {
      reinterpret_cast<float *>(out)[((size_t)split * T + t) * N + row0 + row] =
          v[t];
    }
  } else {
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

template <int ROWS = 128, bool POLLED = false, bool MX = false,
          bool MX_READY = false, bool SHARE_READY = false, bool MX_CLUSTER = false,
          bool MX_STAGED = false>
__device__ __forceinline__ void gemm_tile_task(TileJob const &j,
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
                                               size_t exoff = 0, int exch = 0,
                                               int rank = 0) {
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
#if GATE_WARP_ISSUE
      // (ar722 GATE_WARP_ISSUE) warp-wide load: elect.sync TMA issue, same stages/order/bytes
      int gl_u = warp_same<true>(gl);
      uint32_t const baseu = (uint32_t)warp_same<true>((int)base);
      int const s0u = warp_same<true>(s0);
      load_job<ROWS, 8192, true, false, true>(
          j,
          baseu,
          gl_u,
          -1,
          s0u,
          1 << 20 STAGE_STAMP_ARG(
              s0u ? nullptr
                  : stamp)); // timing build: stamp[0] first load issued
      gl = gl_u;
#else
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
#endif
    }
  } else if (warp == 1 || warp == 6) {
#if GATE_WARP_ISSUE
    // (ar722 GATE_WARP_ISSUE) warp-wide issue: elect.sync, same MMAs/order/commits
    int const iss = warp_same<true>((warp == 1) ? 0 : 1);
    int &gi = (warp == 1) ? gi0 : gi1;
    uint32_t const baseu = (uint32_t)warp_same<true>((int)base);
    uint32_t const tbu = (uint32_t)warp_same<true>((int)tb);
    int const au = warp_same<true>(a);
    if (wt >= ACC_STAGES) {
      mbar_wait(rt.acc_empty0 + 8 * au,
                (acc_round(wt) - 1) & 1); // the stage's previous tile is drained
    }
    int gi_u = warp_same<true>(gi);
    issue_job<ROWS>(j,
                    baseu,
                    tbu,
                    iss,
                    gi_u,
                    au STAGE_STAMP_ARG((warp == 1 && stamp)
                                           ? stamp + 1
                                           : nullptr)); // stamp[1] landed
    gi = gi_u;
#else
    if (lane == 0) {
      int &gi = (warp == 1) ? gi0 : gi1;
      if (wt >= ACC_STAGES) {
        mbar_wait(rt.acc_empty0 + 8 * a,
                  (acc_round(wt) - 1) &
                      1); // the stage's previous tile is drained
      }
      issue_job<ROWS>(j,
                      base,
                      tb,
                      warp == 1 ? 0 : 1,
                      gi,
                      a STAGE_STAMP_ARG((warp == 1 && stamp)
                                            ? stamp + 1
                                            : nullptr)); // stamp[1] landed
    }
#endif
  } else if (warp >= 2 && warp <= 5) {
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
      if (exch == 1) {
        // (TP hc_mix shard) tiles of K part `split` go to the local slots buffer (below) AND are multicast
        // into the exchange buffer [parts][T][N] fp32 (BUF_SLOTS[0]; push16 adds the launch generation set).
        // (J3, HC_MIX_COMPACT48) the exchange buffer holds only the 2 * NMIX = 48 columns hc_coef reads: row stride
        // 48 floats and stores past column 47 are skipped; the local slots buffer keeps its [N] stride and values
        // (HC_MIX_LOCAL48 compacts it to those same 48 columns at stride 48, below).
        int const l4 = threadIdx.x & 31;
        int const col = row0 + row;
        int const excols = HC_MIX_COMPACT48 ? 48 : N;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          float const a0 = v[t];
          float const a1 = __shfl_down_sync(0xffffffffu, a0, 1);
          float const a2 = __shfl_down_sync(0xffffffffu, a0, 2);
          float const a3 = __shfl_down_sync(0xffffffffu, a0, 3);
          if (row >= 0 && (l4 & 3) == 0 && (!HC_MIX_COMPACT48 || col + 3 < 48)) {
            push16_mc(mc, rv,
                      exoff + rg_set() + ((size_t)split * T + t) * (size_t)excols * 4 + (size_t)col * 4,
                   make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                              __float_as_uint(a2), __float_as_uint(a3)));
          }
        }
      } else if (exch == 2) {
        // (I3 1b, DSV41_HEAD_EPI_EXCH) the LM head: bf16 rows straight into the node's own exchange buffer
        // ([GPUS][T][N] bf16, at this GPU's slot) -- the exact values allreduce_send wrote after adding the one
        // fp32 K-part to its 0.0f accumulator and rounding with pack_bf16x8 (round to nearest even), only from
        // registers and without the slots round trip. The __fadd_rn(0.f, v) keeps its result for -0.0 and NaN
        // payloads bit-identical to the slots read. Eight consecutive columns (lanes l4 .. l4 + 7) make one 16-B
        // bf16 vector; push16_mc adds the launch set.
        int const l4 = threadIdx.x & 31;
        int const col = row0 + row;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          float const a0 = __fadd_rn(0.f, v[t]);
          float const a1 = __shfl_down_sync(0xffffffffu, a0, 1);
          float const a2 = __shfl_down_sync(0xffffffffu, a0, 2);
          float const a3 = __shfl_down_sync(0xffffffffu, a0, 3);
          float const a4 = __shfl_down_sync(0xffffffffu, a0, 4);
          float const a5 = __shfl_down_sync(0xffffffffu, a0, 5);
          float const a6 = __shfl_down_sync(0xffffffffu, a0, 6);
          float const a7 = __shfl_down_sync(0xffffffffu, a0, 7);
          if (row >= 0 && (l4 & 7) == 0) {
            push16_mc(mc, rv,
                      exoff + rg_set() + (size_t)rank * ((size_t)T * N * 2) +
                          ((size_t)t * N + col) * 2,
                      pack_bf16x8(make_float4(a0, a1, a2, a3),
                                  make_float4(a4, a5, a6, a7)));
          }
        }
      }
      if (exch != 2 && (ROWS == 128 || row >= 0)) {
        if (HC_MIX_LOCAL48 && exch == 1) {
          // (LOCAL48) the sharded hc_mix local slots buffer is compact-48 like its exchange buffer: the same
          // computed values are stored, only columns [0, 48) at a 48-float row stride (layout [split][T][48]);
          // hc_coef_task reads only columns 0 .. 2 * NMIX - 1 = 47 (hc_coef.cuh). Columns 48 .. 127 are never read.
          int const lc = row0 + row;
          if (row >= 0 && lc < 48) {
            for (int t = 0; t < T; ++t) {
              reinterpret_cast<float *>(out)[((size_t)split * T + t) * 48 + lc] = v[t];
            }
          }
        } else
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
  constexpr int EXCH_KIND = param_or<PARAMS, 9, 0>();
  constexpr bool EXCH = EXCH_KIND == 1;
  constexpr bool EXCH_BF16 = EXCH_KIND == 2;
  constexpr int EXSLOT = slot_or<BUF_SLOTS, 0, -1>();
  static_assert(!EXCH || (mode == COMBINE_SLOTS && !POLLED && !MX && SELF::counter < 0),
                "exchange epilogue: a non-polled slots GEMM without a counter");
  static_assert(!EXCH || (EXSLOT >= 0 && GPUS > 1 &&
                          exchange_bytes[EXSLOT < 0 ? 0 : EXSLOT] ==
                              (size_t)SELF::y * T * (HC_MIX_COMPACT48 ? 48 : N) * 4 &&
                          (!HC_MIX_COMPACT48 || N == 128)),
                "exchange epilogue: BUF_SLOTS[0] is the [grid y][T][N] fp32 exchange buffer");
  static_assert(!HC_MIX_LOCAL48 || (HC_MIX_COMPACT48 && (!EXCH || N == 128)),
                "HC_MIX_LOCAL48: compact-48 local hc_mix slots need HC_MIX_COMPACT48 and N == 128");
  static_assert(!EXCH_BF16 || (mode == COMBINE_SLOTS && !POLLED && !MX && SELF::counter < 0 &&
                               SELF::buf >= 0 && SELF::y == 1 &&
                               exchange_bytes[SELF::buf] == (size_t)GPUS * T * N * 2),
                "head exchange epilogue: the node's own buffer is the [GPUS][T][N] bf16 exchange buffer, one K part");
  constexpr size_t EXOFF = EXCH ? exchange_offset[EXSLOT < 0 ? 0 : EXSLOT]
                          : EXCH_BF16 ? exchange_offset[SELF::buf < 0 ? 0 : SELF::buf] : 0;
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
  static_assert(!EXCH_BF16 || ROWS == 128, "head exchange epilogue: whole 128-row tiles");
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
    gemm_tile_task<ROWS, true, MX, MX_READY, SHARE_READY, MX_CLUSTER, MX_STAGED>(j,
                               L.base,
                               L.tb,
                               L.gl,
                               L.gi0,
                               L.gi1,
                               L.wt,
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
                               g.mc, g.rv, EXOFF, 0, g.rank);
    L.wt++;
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
        // weights are static: prefill them before the deferred PDL wait; wait
        // here before the activation counter / TMA reads.
        pdl_wait_task();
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
      // graph-input activation: weights are still static. Issue the first npre
      // weight stages before the deferred PDL wait, wait once, then issue the
      // activations into the same stages. No arithmetic or order changes.
      __syncthreads();
      npre = prefill_stages(j.nst);
      if (threadIdx.x == 0) {
        if (npre) {
          prefill_weights<ROWS>(j, L.base, L.gl, npre);
        }
        pdl_wait_task();
        if (npre) {
          prefill_acts(j, L.base, L.gl, npre);
        }
      }
      L.gl += npre;
      __syncthreads();
    }
#endif
    static_assert(!MX || (T == 1 && ROWS == 128 && SELF::counter >= 0));
    constexpr int MX_PARTS = slot_or<BUF_SLOTS, 0, -1>();
    static_assert(!MX || MX_PARTS >= 0);
    gemm_tile_task<ROWS, false, MX, MX_READY>(j,
                         L.base,
                         L.tb,
                         L.gl,
                         L.gi0,
                         L.gi1,
                         L.wt,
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
                         g.mc, g.rv, EXOFF, EXCH_BF16 ? 2 : EXCH ? 1 : 0, g.rank);
    L.wt++;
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
  return RING_BYTES;
}

} // namespace static_mk
