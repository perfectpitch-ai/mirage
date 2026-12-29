// tasks/gemm_fp8_tile.cuh -- one block-FP8 GEMM tile, DeepSeek-V4.1's
// fp8_gemm (inference/kernel.py: e4m3 weights with an e8m0 scale per 32 x 32
// block, e4m3 activations with one per token and 32 columns, fp32
// accumulation): out[t][row0 + r] = sum over K tiles [kt0, kt0 + 2 nst) of the
// tile's w[row0 + r][k] sw x_q[t][k] sx, for r < 128 and the T tokens. The MMA
// applies the scales (kind::mxf8f6f4 block_scale, one scale per row and 32 K:
// per 128 x 128 tile one 512-B scale chunk, row r's scale for K 32 j .. + 31
// at byte 16 (r % 32) + 4 (r / 32) + j; static_megakernel.py
// w8_scale_chunks, act_quant.cuh). The
// gemm_fp8_tile task type (gemm_fp8_tile_layer; run_gemm_fp8_tile below).
// It streams through the ring of runtime.cuh (its barriers and stage counters,
// gemm_tile's warp roles and epilogue), a stage = 2 K tiles of 128 (Fp8Job).
// mode (Combine, core.cuh): how the K parts are combined in the node's output
// buffer, as gemm_tile's. x_q is an act_quant, q_norm or sparse_attn node's
// output (act_quant.cuh: x_q, then its scale chunks), read through two maps
// (gemm_fp8_tile_layer). Grouped (groups G > 1, wo_a: model.py L788-789,
// einsum "bsgd,grd->bsgr"): the weight's N rows in G groups of N / G, group
// g's rows times x_q's columns [g K, (g + 1) K) (x_q [T][G K]).
#pragma once
#include "../core.cuh"
#include "act_quant.cuh" // xq_exponent, xq_pack4 (fused act_quant)
#include "gemm_tile.cuh" // tile_epilogue

// (attn-pf-next13) the later-stage weight L2 prefetch controls (bit-exact
// cache-hint-only switches): FP8_WEIGHT_L2_PREFETCH=0 removes every tma3_l2
// weight/scale prefetch in this task type; FP8_PREFETCH_HINT_FIRST=1 changes
// their hint from EVICT_LAST to EVICT_FIRST (matching the weight TMA loads).
#ifndef FP8_WEIGHT_L2_PREFETCH
#define FP8_WEIGHT_L2_PREFETCH 1
#endif
#ifndef FP8_PREFETCH_HINT_FIRST
#define FP8_PREFETCH_HINT_FIRST 0
#endif
// (DSV41_WSCALE16) the e4m3 weight-scale chunks are read through the sf16 map
// (host.cuh: 16 B per chunk, the first identical line of w8_scale_chunks): one
// stage's 2 chunks are a 32-B TMA box, staged 16 B apart inside a 128-B-aligned
// stage slot (cp.async.bulk.tensor requires a 128-B aligned shared destination;
// the original 16-B chunk / 32-B stage stride faulted with
// cudaErrorMisalignedAddress). The issuer reads the 4 row-block words at
// sfa + 4*(r>>5) (the same bytes, MMA and arithmetic; bit-exact).
#ifndef DSV41_WSCALE16
#define DSV41_WSCALE16 0
#endif
#if DSV41_WSCALE16 && !STATIC_HOPPER
#error "DSV41_WSCALE16 requires STATIC_HOPPER"
#endif
// (DSV41_XSF128 / -DFP8_XSF128=1) the activation (x_q) scale chunks are read
// through the sf128 map (host.cuh): one stage's two 512-B chunks are staged as
// their first 128 B only (lines 0..7 = the TW = 8 token scale lines the issuer
// reads: sfb + 16*(2 tig) and +16*(2 tig + 1), tig < 4), a 256-B TMA box
// instead of 1024 B; staged 128 B apart (128-B aligned destination). Same
// bytes at the same line offsets in shared memory; bit-exact. Requires the
// T <= 8 Hopper build (TW = 8), and the matching sf128 map (DSV41_XSF128=1).
#ifndef FP8_XSF128
#define FP8_XSF128 0
#endif
#if FP8_XSF128 && !STATIC_HOPPER
#error "FP8_XSF128 requires STATIC_HOPPER"
#endif

namespace static_mk {

// bytes per weight scale chunk in the map box / transaction count
constexpr int FP8_WSF_B = DSV41_WSCALE16 ? 16 : SF_CHUNK;
// a stage's weight-scale slot in shared memory (the TMA destination stride):
// 128 B alignment for the 32-B WSCALE16 box, the historical 2 chunks otherwise
constexpr int FP8_WSF_STAGE = DSV41_WSCALE16 ? 128 : 2 * SF_CHUNK;
// byte stride of a chunk's row line inside a staged scale chunk (WSCALE16: one
// 16-B line, so all 32 lines of the original chunk are that one line)
constexpr int FP8_WSF_LINE = DSV41_WSCALE16 ? 0 : 16;
static_assert(FP8_WSF_STAGE >= 2 * FP8_WSF_B && FP8_WSF_STAGE <= 2 * SF_CHUNK &&
                  FP8_WSF_STAGE % 128 == 0 && OFF_WSF % 128 == 0,
              "gemm_fp8_tile: the weight-scale slots fit the ring region and are "
              "128-B aligned for TMA");
// (FP8_XSF128) bytes per activation scale chunk in the map box / shared slot
// and the two-chunk stage stride; the historical 512-B chunks otherwise
constexpr int FP8_XSF_B = FP8_XSF128 ? 128 : SF_CHUNK;
constexpr int FP8_XSF_STAGE = 2 * FP8_XSF_B;

// A stage (ring slot st, its 2 K tiles at = 0, 1):
//   base + st FSTAGE + 16 KB at            the weight tile: 128 rows x 128 B
//   base + st FSTAGE + W_STAGE + 1 KB at   the activation tile: T rows x 128 B
//   base + OFF_WSF + (2 st + at) SF_CHUNK  the weight tile's scale chunk
//   base + OFF_XSF + (2 st + at) SF_CHUNK  the activation tile's (x_q's)
// (128-B swizzled boxes, as moe_experts' W13 stages). TMEM: the accumulators
// as gemm_tile's (columns 0..63); per (st, at) the weight scales at column 232
// + 4 (2 st + at) (as moe_experts' W13 weight scales), the activation scales
// at 272 + 4 (2 st + at): a scale copy never overwrites the slot of a tile
// whose MMAs may still run. 272.. are also moe_experts' W2 weight scales: on
// one SM the two never overlap in time (each starts behind a __syncthreads,
// which the other's epilogue reaches only after its last MMAs are done).
constexpr int OFF_XSF = RING_BYTES; // SMAX x 2 activation scale chunks
constexpr int FP8_SMEM = OFF_XSF + SMAX * FP8_XSF_STAGE;
static_assert(!FP8_XSF128 || (TW <= 8 && FP8_XSF_STAGE % 128 == 0 &&
                              OFF_XSF % 128 == 0),
              "gemm_fp8_tile: FP8_XSF128 is the TW = 8 Hopper build and its "
              "stage slots must be 128-B aligned for TMA");
constexpr uint32_t FP8_STAGE_TX =
    2 * (16384 + FP8_WSF_B + TW * 128 + FP8_XSF_B); // the bytes of one stage
constexpr uint32_t FP8_W_TX =
    2 * (16384 + FP8_WSF_B); // a stage's weight bytes alone (x_q made in the
                            // task: fused act_quant, fp8_fused_act)
// (attn-proj rows64) the same counts for a ROWS-row weight tile: the weight
// box is {128 B, ROWS, 2 K tiles}; the scale and activation boxes do not change
template <int ROWS_>
__host__ __device__ constexpr uint32_t fp8_stage_tx() {
  return 2 * ((uint32_t)ROWS_ * 128u + FP8_WSF_B + TW * 128u + FP8_XSF_B);
}
template <int ROWS_>
__host__ __device__ constexpr uint32_t fp8_w_tx() {
  return 2 * ((uint32_t)ROWS_ * 128u + FP8_WSF_B);
}
constexpr int TM_WSF = TM_W13_SF, TM_XSF = TM_WSF + 4 * 2 * SMAX; // (T = 64: 256)
static_assert(TM_XSF == TM_WSF + 4 * 2 * SMAX && TM_XSF + 4 * 2 * SMAX <= 512 &&
                  2 * ACC_STAGES * TW <= TM_WSF,
              "gemm_fp8_tile: the TMEM columns of the scales, past the "
              "accumulators");

__device__ __forceinline__ uint32_t idesc_mx8(uint32_t sf) {
  return idesc_mx(IDESC_MX_E4M3, sf);
} // scale id sf of 0..3 (the K 32 of the MMA's K 128 tile)

// a job: weight rows [row0, row0 + ROWS) (ROWS 128 or 64), K tiles [kt0, kt0
// + 2 nst); each map's box holds 2 K tiles (2 scale chunks)
struct Fp8Job {
  CUtensorMap const *wmap; // the weight: box {128 B, ROWS rows, 2 K tiles}
  CUtensorMap const *wsf;  // its scale chunks [N / 128][K / 128], box 2
  CUtensorMap const *amap; // x_q: box {128 B, TW rows, 2 K tiles}
  CUtensorMap const *asf;  // x_q's scale chunks [K / 128], box 2
  // first weight/output row (multiple of 64), its 128-row scale-chunk block
  // (row0 / 128), first K tile, stages, K / 128 (the weight's scale chunks per
  // row block), x_q's K tile of the weight's K tile 0 (the row block's group
  // g: g K / 128; 0 ungrouped)
  int row0, rb128, kt0, nst, ktall, akt;
};

constexpr uint64_t FP8_PF_HINT =
    FP8_PREFETCH_HINT_FIRST ? EVICT_FIRST : EVICT_LAST;
// the tensor map's box at (c0, c1, c2) into L2 only: no shared memory, no
// barrier (TMA prefetch), cache hint `hint`
__device__ __forceinline__ void
    tma3_l2(void const *d, int c0, int c1, int c2, uint64_t hint) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile.L2::cache_hint"
               " [%0, {%1, %2, %3}], %4;" ::"l"((uint64_t)d),
               "r"(c0),
               "r"(c1),
               "r"(c2),
               "l"(hint)
               : "memory");
}

// timing build: what the 2 stage stamps record. FP8_STAMP 1: [0] the job's
// first stage issued, [1] its first stage landed; 2: [0] the loader saw x_q
// ready, [1] the last stage landed; 3: [0] the last stage landed, [1] the
// epilogue has the accumulator
#ifndef FP8_STAMP
#define FP8_STAMP 1
#endif
#ifndef FP8_LOADER_ORDER // the first weight stage before the later stages' L2 prefetches (default off)
#define FP8_LOADER_ORDER 0
#endif
// FP8_PREFETCH_LATE (default 0 here; the driver e2e_decode.py adds -DFP8_PREFETCH_LATE=2 since 13.ar.615): 2 issues the later stages' L2 prefetches (the stages the ring cannot take
// before x_q is ready) from the otherwise idle epilogue warps 2..5 instead of the loader warp 0 (split 4 ways,
// one elected lane a warp), so the loader neither stalls on prefetch issue before stage 0 nor before the ring's
// later stages are armed. Same weight/scale boxes, same cache hint, no change to the loads, MMAs, tiles or
// arithmetic; switch-off output is unchanged.
#ifndef FP8_PREFETCH_LATE
#define FP8_PREFETCH_LATE 0
#endif
#ifndef FP8_POLL_NS // the loader's sleep between reads of x_q's counter
#define FP8_POLL_NS STATIC_CNT_POLL_NS
#endif
#ifndef FP8_ISSUER_FREE
// (round21, default off) STATIC_HOPPER gemm_fp8: the two issuer parities own
// alternate ring stages (stage s: parity s & 1; with even SMAX every slot is
// owned by one parity for a whole job). A parity no longer waits on the other
// parity's stages: it waits `full` only for its own stages, and the two M-half
// warps of the owning pair each arrive `empty` once (still count 2) after their
// own shared-memory reads, replacing the per-stage 64-thread pair barrier.
// Same stage order, loads, MMAs, FMAs, accumulator stores and acc_full
// protocol; bit-exact.
#define FP8_ISSUER_FREE 0
#endif
// (attn-bw-issue25, default off) DSV41_FP8_POLL_RELAXED: the loader's x_q
// (act_cnt) and weights_after (wait0) spin loops poll with the relaxed load
// and take one acquire load after the target is seen (runtime.cuh cnt_wait's
// pattern): saves the per-round CCTL.IVALL of ld.acquire.gpu while spinning.
// Same counter, target, pause, order and release/acquire pairing; bit-exact.
// DSV41_FP8_LOADER_ROLL: #pragma unroll 1 on the loader's stage loops: ptxas
// otherwise unrolls the main loop 4x (4 copies of 4 TMA issue sequences = 351
// static instructions per gemm_fp8_task instantiation, fetched cold on every
// SM that runs a GEMM node). Same TMA boxes, order and barrier protocol.
#ifndef DSV41_FP8_POLL_RELAXED
#define DSV41_FP8_POLL_RELAXED 0
#endif
#ifndef DSV41_FP8_LOADER_ROLL
#define DSV41_FP8_LOADER_ROLL 0
#endif
#ifndef FP8_ACT_LD32
// (FP8_ACT_LD32, default off) the fused input quant polls each K part's 8 floats with one 32-byte relaxed
// vector load instead of two 16-byte ones: adjacent, 32-B aligned, the same bytes, the same validity test
// (every word not 0xFFFFFFFF) and the same values.
#define FP8_ACT_LD32 0
#endif
#if FP8_ACT_LD32
__device__ __forceinline__ void ldf8_poll32(float const *p, float4 &a, float4 &b) {
#if STATIC_HOPPER
  // sm_90 has no 256-bit wide load: two 16-B relaxed loads, the same bytes
  a = ldf4_poll(p);
  b = ldf4_poll(p + 4);
#else
  unsigned long long r0, r1, r2, r3;
  asm volatile("ld.relaxed.gpu.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
               : "l"(p));
  a = make_float4(__uint_as_float((uint32_t)r0), __uint_as_float((uint32_t)(r0 >> 32)),
                  __uint_as_float((uint32_t)r1), __uint_as_float((uint32_t)(r1 >> 32)));
  b = make_float4(__uint_as_float((uint32_t)r2), __uint_as_float((uint32_t)(r2 >> 32)),
                  __uint_as_float((uint32_t)r3), __uint_as_float((uint32_t)(r3 >> 32)));
#endif
}
#endif
#ifndef FP8_FUSED_ACT_ALL_LOADS // fused input quant (T > 1): every unit's K-part lines requested together
// (default off): a thread's 1 or 2 units (8 columns of a token each) are loaded in ONE round of polling instead of
// one round per unit, so the quantized x_q is ready one memory round trip sooner after the K parts landed
#define FP8_FUSED_ACT_ALL_LOADS 0
#endif
// (attn-pf-next13) FP8_FUSED_ACT_PF bitmask: bit 0 keeps the pre-touch loop
// in run_gemm_fp8_tile (warps 1..7, before named barrier 6); bit 1 keeps the
// per-unit prefetch.global.L2 inside fp8_fused_act (T > 1). 3 (default)
// reproduces the existing build; 0 removes both hint loops. Cache hints only:
// the loaded values, polling, quantization, stores and MMA inputs are unchanged.
// FP8_FUSED_ACT_PF_LINE=1 coalesces either loop to one prefetch per 128-B L2
// line (four 32-B units share one request, and the duplicate sp+4 hint in the
// same line is dropped).
#ifndef FP8_FUSED_ACT_PF
#define FP8_FUSED_ACT_PF 3
#endif
#ifndef FP8_FUSED_ACT_PF_LINE
#define FP8_FUSED_ACT_PF_LINE 0
#endif
// loader (warp 0, lane 0): arm the job's stages. The weight tiles do not
// depend on x_q (loads that need no producer go before the wait): the
// first min(nst, SMAX) stages' weight tiles and their scale chunks are issued
// first, then the loader waits for x_q (act_cnt reaching act_target; the fence:
// the producer's generic stores -> these TMA reads), issues those stages' x_q
// tiles, and arms the other stages as before (one wait, one expect, 4 TMA
// issues each). A stage's `full` expects all its bytes up front. The stages
// the ring cannot take before x_q is ready (s >= min(nst, SMAX)): their weight
// tiles and scale chunks first prefetched into L2 (no shared memory, no
// barrier), so that their TMA loads come from L2. act_cnt == nullptr (fused
// act_quant): the weights only, no wait (the task's warps 2..5 make x_q in
// shared memory, fp8_fused_act)
// XQ_PREV (DSV41_STATIC_QUANT_IN_COMBINE): x_q and its scale chunks were written by the PREVIOUS kernel's
// hc_post_combine (this kernel's act_quant of x has no tasks): nothing to wait for here -- the CTA's
// griddepcontrol.wait (kernel_begin) is past, so those stores are visible; the proxy fence stays. The
// activation stages are issued as with a producer (the stage's full transaction count)
template <bool STAGE_READY, int MX_TILES = 0, bool XQ_PREV = false, int ROWS = 128>
__device__ __forceinline__ void
    load_fp8_job(Fp8Job const &j,
                 uint32_t base,
                 int &g,
                 uint32_t const *act_cnt,
                 uint32_t act_target,
                 uint32_t const *wait0 STAGE_STAMP_PARAM WS_PARAM) {
#ifdef WS_ON
  WS_AT(12, true) // wait-split: the loader entered (nothing armed yet)
#endif
  int const npre = j.nst < SMAX ? j.nst : SMAX;
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
#if FP8_WEIGHT_L2_PREFETCH && FP8_PREFETCH_LATE != 2
#pragma unroll 1
#if FP8_LOADER_ORDER // (13.ar.556) stage npre's prefetch follows the first weight stage, below
  for (int s = npre + (npre > 0 ? 1 : 0); s < j.nst; s++) {
#else
  for (int s = npre; s < j.nst; s++) {
#endif
    int const kt = j.kt0 + 2 * s;
    tma3_l2(j.wmap, 0, j.row0, kt, FP8_PF_HINT);
    tma3_l2(j.wsf, 0, 0, j.rb128 * j.ktall + kt, FP8_PF_HINT);
  }
#ifdef WS_ON
  WS_AT(13, true) // wait-split: the later stages' L2 prefetches issued (the weights_after poll begins)
#endif
#endif
  if (wait0) { // weights_after: its node has finished a task
#if DSV41_FP8_POLL_RELAXED && !defined(DSV41_SA_QPOLL_DEBUG)
    if (cnt_ld(wait0) == 0) {
      while (cnt_ld_relaxed(wait0) == 0) {
        poll_pause(FP8_POLL_NS);
      }
      (void)cnt_ld(wait0); // one acquire at exit: synchronizes with the release
    }
#else
#ifdef DSV41_SA_QPOLL_DEBUG
    int spin0 = 0;
#endif
    while (cnt_ld(wait0) == 0) {
      poll_pause(FP8_POLL_NS);
#ifdef DSV41_SA_QPOLL_DEBUG
      if (++spin0 == 40000000 && threadIdx.x == 0) {
        printf("[g13] stuck in wait0 (the weights_after counter) sm %d\n", (int)blockIdx.x);
      }
#endif
    }
#endif
  }
#ifdef WS_ON
  WS_AT(0, true) // wait-split: the first weight stage is about to be issued
#endif
  int const g0 = g;
  int st = g % SMAX;
  uint32_t ph = ((g / SMAX) - 1) & 1; // `empty` parity, advanced with g
  uint32_t const tx = (act_cnt || XQ_PREV) ? fp8_stage_tx<ROWS>() : fp8_w_tx<ROWS>();
  auto weights = [&](int s, int st_) {
    uint32_t const full = full0 + 8 * st_;
    int const kt = j.kt0 + 2 * s;
    tma3(j.wmap, full, base + st_ * FSTAGE, 0, j.row0, kt, EVICT_FIRST);
    tma3(j.wsf,
         full,
         base + OFF_WSF + st_ * FP8_WSF_STAGE,
         0,
         0,
         j.rb128 * j.ktall + kt,
         EVICT_FIRST);
  };
  auto activations = [&](int s, int st_) {
    if constexpr (MX_TILES > 0) {
      int const first = j.kt0 + 2 * s;
      // The producer publishes codes and scales together, after its split-K sum.
      cnt_wait(act_cnt + 1 + MX_TILES + first, 1);
      cnt_wait(act_cnt + 1 + MX_TILES + first + 1, 1);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    } else if constexpr (STAGE_READY) {
      // Each attention CTA publishes a contiguous share of the 16-row tile.
      // One TMA stage consumes two adjacent 128-column blocks of the live heads.
      constexpr int blocks = 64;
      int const first = j.kt0 + 2 * s;
      int const lo = ((first + 1) * act_target - 1) / blocks;
      int const hi = ((first + 2) * act_target - 1) / blocks;
      cnt_wait(act_cnt + 1 + lo, 1);
      if (hi != lo) cnt_wait(act_cnt + 1 + hi, 1);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    uint32_t const full = full0 + 8 * st_;
    int const kt = j.kt0 + 2 * s;
    tma3(j.amap,
         full,
         base + st_ * FSTAGE + W_STAGE,
         0,
         0,
         j.akt + kt,
         EVICT_LAST);
    tma3(j.asf,
         full,
         base + OFF_XSF + st_ * FP8_XSF_STAGE,
         0,
         0,
         j.akt + kt,
         EVICT_LAST);
  };
#if DSV41_FP8_LOADER_ROLL
#pragma unroll 1
#endif
  for (int s = 0; s < npre; s++, g++) { // the weights ahead of x_q
    if (g >= SMAX) {
      mbar_wait(empty0 + 8 * st, ph);
    }
    STAGE_STAMP(FP8_STAMP == 1 && s == 0)
    mbar_expect(full0 + 8 * st, tx);
    weights(s, st);
#ifdef WS_ON
    WS_AT(14, s == 0) // wait-split: stage 0's weight tile and scale chunk issued
#endif
#if FP8_WEIGHT_L2_PREFETCH && FP8_LOADER_ORDER && FP8_PREFETCH_LATE != 2
    if (s == 0 && npre > 0 && npre < j.nst) { // (13.ar.556) the first stage's load is out: now its successor's L2 prefetch
      int const kt = j.kt0 + 2 * npre;
      tma3_l2(j.wmap, 0, j.row0, kt, FP8_PF_HINT);
      tma3_l2(j.wsf, 0, 0, j.rb128 * j.ktall + kt, FP8_PF_HINT);
    }
#endif
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
  }
#ifdef WS_ON
  WS_AT(1, true) // wait-split: the pre-stages' weights are issued (the x_q wait begins)
#endif
#ifdef STATIC_DEFER_PDL_WAIT
  // (attn-persist) the weight stages above are static: issue them while the
  // previous grid is still draining, and wait only now, before wait0 / x_q /
  // any counter or activation read. The remaining weight stages are L2-
  // prefetched by the epilogue warps before they wait on acc_full.
#ifndef STATIC_SKIP_TASK_PDL_WAIT  // (DSV41_DRAFT_ATTN0_PDL_FRONT) front tasks need not wait the writer
  pdl_wait_task();
#endif
#endif
  if (act_cnt || XQ_PREV) {
    if constexpr (!STAGE_READY && MX_TILES == 0) {
      if constexpr (!XQ_PREV) {
#ifdef DSV41_SA_QPOLL_DEBUG
      int spin1 = 0;
#endif
#if DSV41_FP8_POLL_RELAXED && !defined(DSV41_SA_QPOLL_DEBUG)
      if (cnt_ld(act_cnt) < act_target) {
        while (cnt_ld_relaxed(act_cnt) < act_target) {
          poll_pause(FP8_POLL_NS);
        }
        (void)cnt_ld(act_cnt); // one acquire at exit: synchronizes with the releases
      }
#else
      while (cnt_ld(act_cnt) < act_target) { // the poll interval: FP8_POLL_NS
        poll_pause(FP8_POLL_NS);
#ifdef DSV41_SA_QPOLL_DEBUG
        if (++spin1 == 40000000 && threadIdx.x == 0) {
          printf("[g13] stuck in act_cnt: have %u need %u sm %d\n", cnt_ld(act_cnt), act_target,
                 (int)blockIdx.x);
        }
#endif
      }
#endif
      }
#ifdef WS_ON
      WS_AT(2, true) // wait-split: x_q's count seen
#endif
      STAGE_STAMP(FP8_STAMP == 2)
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#if DSV41_FP8_LOADER_ROLL
#pragma unroll 1
#endif
    for (int s = 0; s < npre; s++) {
      activations(s, (g0 + s) % SMAX);
#ifdef WS_ON
      WS_AT(15, s == 0) // wait-split: stage 0's activation tile and scale chunk issued
#endif
    }
  }
#if DSV41_FP8_LOADER_ROLL
#pragma unroll 1
#endif
  for (int s = npre; s < j.nst; s++, g++) {
    if (g >= SMAX) {
      mbar_wait(empty0 + 8 * st, ph);
    }
    STAGE_STAMP(FP8_STAMP == 1 && s == 0)
    mbar_expect(full0 + 8 * st, tx);
    weights(s, st);
    if (act_cnt || XQ_PREV) {
      activations(s, st);
    }
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
  }
#ifdef WS_ON
  WS_AT(3, true) // wait-split: every stage of the job issued
#endif
}

// issuer iss (0 or 1, lane 0): the stages with s % 2 == iss into accumulator
// stage a; both issuers wait on EVERY stage in order (the parity rule,
// runtime.cuh). Per K tile: both scale chunks -> TMEM, then 4 MMAs of K 32
// (scale id k). timing build: *stamp = when the job's first stage has landed
#if STATIC_HOPPER
// the two issuer warps of one stage parity (the M halves) meet here after
// every stage so one of them does the ring's single `empty` arrival; the
// ring's empty / acc_full counts stay 2 (other ring tasks share the barriers).
__device__ __forceinline__ void hop_fp8_pair_sync(int iss) {
  if (iss == 0) {
    asm volatile("bar.sync 7, 64;" ::: "memory");
  } else {
    asm volatile("bar.sync 8, 64;" ::: "memory");
  }
}
#endif
// (DSV41_FP8_DUAL_ACC128) 128-row tasks: all four issuer warps split the 128
// rows into four 32-row quarters, each processing EVERY stage for its rows and
// keeping both K-stage-parity accumulators (rows 0..127 x iss 0/1 unchanged in
// scratch). Same K32 chunk order / fmaf chain per accumulator and the same
// epilogue sum (x_iss0 + y_iss1), bit-exact; 64-row tasks are unchanged.
#ifndef DSV41_FP8_DUAL_ACC128
#define DSV41_FP8_DUAL_ACC128 0
#endif
template <int ROWS = 128>
__device__ __forceinline__ int issue_fp8_job(Fp8Job const &j,
                                             uint32_t base,
                                             uint32_t tb,
                                             int iss,
                                             int g,
                                             int a,
                                             int mh STAGE_STAMP_PARAM WS_PARAM) {
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
#if STATIC_HOPPER
  // whole warp: mma.sync e4m3 m16n8k32 per K 32 chunk with the block scales
  // applied in fp32 (the e8m0 scales are powers of 2: exact, and they commute
  // with the fp32 sum up to overflow). One M half (mh) of the 128 output
  // rows: rows mh 64 .. +63 (weight tile byte offset 64 * 128 = 8192; scale
  // rows r / 32 shifted by +2 -> +8 bytes). Four issuer warps (2 stage
  // parities x 2 M halves) run on the four SMSPs; the arithmetic of every row
  // (its K-chunk order, fmaf scales, two-parity accumulator sum) is unchanged.
#if defined(DSV41_FP8_DUAL_ACC128) && DSV41_FP8_DUAL_ACC128
  if constexpr (ROWS == 128) {
    // (DSV41_FP8_DUAL_ACC128) four issuer warps, each a 32-row quarter
    // (rows 32 q .. 32 q + 31, one 32-row scale block) for EVERY stage,
    // accumulating each stage's parity into its own accumulator set
    // (a0 = even stages, a1 = odd stages): per row the K32 chunk order,
    // fmaf scale chain and the epilogue's x_iss0 + y_iss1 sum are unchanged.
    int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    int const jA = (lane >> 3) & 3, r8 = lane & 7;
    uint32_t const aRow = (uint32_t)(((jA & 1) * 8 + r8) * 128);
    uint32_t const aSwz = (uint32_t)(((jA >> 1) ^ r8) << 4);
    int const jB = jA & 1;
    uint32_t const bRow = (uint32_t)(r8 * 128);
    uint32_t const bSwz = (uint32_t)((jB ^ r8) << 4);
    int const q = iss * 2 + mh; // issuer quarter 0..3 (warps 1/4/6/3 -> 0/1/2/3)
    float a0[2][4] = {}, a1[2][4] = {};
    for (int s = 0; s < j.nst; s++, g++) {
      int const st = g % SMAX;
      mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
      STAGE_STAMP(FP8_STAMP == 1 ? s == 0 : s == j.nst - 1)
      auto stage_body = [&](float (&ac)[2][4]) {
        for (int at = 0; at < 2; at++) {
          int const c = 2 * st + at;
          uint32_t const waddr = base + st * FSTAGE +
                                 at * (uint32_t)(128 * 128) +
                                 (uint32_t)(q * 32 * 128);
          uint32_t const baddr = base + st * FSTAGE + W_STAGE + at * (TW * 128u);
          uint32_t const sfb = base + OFF_XSF + c * FP8_XSF_B;
          uint32_t const sb0w = hop_ld_u32(sfb + 16u * (2 * tig));
          uint32_t const sb1w = hop_ld_u32(sfb + 16u * (2 * tig + 1));
#if DSV41_WSCALE16
          uint32_t const sfa = base + OFF_WSF + st * FP8_WSF_STAGE +
                               at * FP8_WSF_B + (uint32_t)(4 * q);
          uint32_t const wA = hop_ld_u32(sfa);
#else
          uint32_t const sfa =
              base + OFF_WSF + st * FP8_WSF_STAGE + at * FP8_WSF_B;
          uint32_t saw0[2], saw1[2];
#pragma unroll
          for (int m = 0; m < 2; m++) {
            int const r0 = q * 32 + m * 16 + gid, r1 = r0 + 8;
            saw0[m] = hop_ld_u32(sfa + (uint32_t)FP8_WSF_LINE * (r0 & 31) +
                                 4u * (r0 >> 5));
            saw1[m] = hop_ld_u32(sfa + (uint32_t)FP8_WSF_LINE * (r1 & 31) +
                                 4u * (r1 >> 5));
          }
#endif
#pragma unroll
          for (int k = 0; k < 4; k++) {
            uint32_t const kw = (uint32_t)(k << 5);
            float const sb0 = __uint_as_float(((sb0w >> (8 * k)) & 255u) << 23);
            float const sb1 = __uint_as_float(((sb1w >> (8 * k)) & 255u) << 23);
#if DSV41_WSCALE16
            float const sa = __uint_as_float(((wA >> (8 * k)) & 255u) << 23);
            float const p0 = sa * sb0, p1 = sa * sb1;
#endif
            uint32_t b[2];
            hop_ldsm_x2(baddr + bRow + (bSwz ^ kw), b);
            HopF16B const bf = hop_cvt_b_e4m3(b[0], b[1]);
            uint32_t const aAddr = waddr + aRow + (aSwz ^ kw);
#pragma unroll
            for (int m = 0; m < 2; m++) {
              uint32_t aw[4];
              hop_ldsm_x4(aAddr + (uint32_t)(m * 2048), aw);
              float tmp[4];
              hop_mma_e4m3_f16b(tmp, aw, bf);
#if DSV41_WSCALE16
              ac[m][0] = fmaf(tmp[0], p0, ac[m][0]);
              ac[m][1] = fmaf(tmp[1], p1, ac[m][1]);
              ac[m][2] = fmaf(tmp[2], p0, ac[m][2]);
              ac[m][3] = fmaf(tmp[3], p1, ac[m][3]);
#else
              float const sa0 =
                  __uint_as_float(((saw0[m] >> (8 * k)) & 255u) << 23);
              float const sa1 =
                  __uint_as_float(((saw1[m] >> (8 * k)) & 255u) << 23);
              ac[m][0] = fmaf(tmp[0], sa0 * sb0, ac[m][0]);
              ac[m][1] = fmaf(tmp[1], sa0 * sb1, ac[m][1]);
              ac[m][2] = fmaf(tmp[2], sa1 * sb0, ac[m][2]);
              ac[m][3] = fmaf(tmp[3], sa1 * sb1, ac[m][3]);
#endif
            }
          }
        }
      };
      if ((s & 1) == 0) {
        stage_body(a0);
      } else {
        stage_body(a1);
      }
      __syncwarp();
      asm volatile("bar.sync 10, 128;" ::: "memory");
      if (iss == 0 && lane == 0) {
        mbar_arrive(empty0 + 8 * st); // `empty` count 2: the two iss-0 warps
      }
    }
    hop_store_acc8<2>(base, 0, a, a0, q * 32);
    hop_store_acc8<2>(base, 1, a, a1, q * 32);
    __syncwarp();
    asm volatile("bar.sync 10, 128;" ::: "memory");
    if (iss == 0 && lane == 0) {
      mbar_arrive(rt.acc_full0 + 8 * a); // `acc_full` count 2
    }
    return g;
  } else {
#endif
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  // ldmatrix fragment addresses (lane-constant row + swizzled 16-B chunk,
  // XORed with k << 5 = the k-th 32-B pair of chunks in the 128-B row):
  // jA = 0..3 selects the four 8x8 b16 matrices of A's m16 x K32 tile
  // ({r0, r1} x {chunk kb, chunk kb + 16}); B's x2 uses jB = jA & 1.
  int const jA = (lane >> 3) & 3, r8 = lane & 7;
  uint32_t const aRow = (uint32_t)(((jA & 1) * 8 + r8) * 128);
  uint32_t const aSwz = (uint32_t)(((jA >> 1) ^ r8) << 4);
  int const jB = jA & 1;
  uint32_t const bRow = (uint32_t)(r8 * 128);
  uint32_t const bSwz = (uint32_t)((jB ^ r8) << 4);
  constexpr int MT = ROWS / 32;
  float acc[MT][4] = {};
  for (int s = 0; s < j.nst; s++, g++) {
#if FP8_ISSUER_FREE
    if ((s & 1) != iss) { // the other parity's stage: nothing to read or signal
#ifdef STATIC_TIMING_BUILD
      STAGE_STAMP(FP8_STAMP == 1 ? s == 0 : s == j.nst - 1)
#endif
      continue;
    }
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    STAGE_STAMP(FP8_STAMP == 1 ? s == 0 : s == j.nst - 1)
#else
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    STAGE_STAMP(FP8_STAMP == 1 ? s == 0 : s == j.nst - 1)
    if ((s & 1) != iss) { // seen: the loader re-arms the slot only after both
                          // issuer pairs passed it
      __syncwarp();
      hop_fp8_pair_sync(iss);
      if (mh == 0 && lane == 0) {
        mbar_arrive(empty0 + 8 * st);
      }
      continue;
    }
#endif
    for (int at = 0; at < 2; at++) {
      int const c = 2 * st + at;
      // (attn-proj rows64) a 64-row task is half of a 128-row scale-chunk
      // block: sh picks the chunk half; mh splits the task's 64 rows into the
      // two 32-row warp halves.  For ROWS=128 sh=0 and the expressions reduce
      // to the original mh*8192 / mh*8.
      int const sh = (ROWS == 64) ? ((j.row0 >> 6) & 1) : 0;
      uint32_t const waddr =
          base + st * FSTAGE + at * (uint32_t)(ROWS * 128) +
          (uint32_t)(mh * (ROWS / 2) * 128);
      uint32_t const baddr = base + st * FSTAGE + W_STAGE + at * (TW * 128u);
      uint32_t const sfa =
          base + OFF_WSF + st * FP8_WSF_STAGE + at * FP8_WSF_B +
          (uint32_t)(4 * (sh * (ROWS / 32) + mh * (ROWS / 64)));
      uint32_t const sfb = base + OFF_XSF + c * FP8_XSF_B;
      // the thread's two output columns (tokens) 2 tig, 2 tig + 1: their 4
      // scale bytes (K 32 groups 0..3) at byte 16 col + j
      uint32_t const sb0w = hop_ld_u32(sfb + 16u * (2 * tig));
      uint32_t const sb1w = hop_ld_u32(sfb + 16u * (2 * tig + 1));
      // the thread's weight rows per m tile: r0 = m 16 + gid, r1 = r0 + 8, and
      // their 4 scale bytes (byte FP8_WSF_LINE (r % 32) + 4 (r / 32) + j)
#if DSV41_WSCALE16
      // WSCALE16: the staged 16-B line holds all four 32-row block words
      // (word b at +4*b).  Within one block r0 and r1 share a word, and m tiles
      // 0,1 / 2,3 (ROWS=128) or one block (ROWS=64) share one/two words: load
      // them once instead of 2*MT word loads and extract the same bytes.
      uint32_t wA0, wA1;
      if constexpr (ROWS == 128) {
        uint2 ww;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                     : "=r"(ww.x), "=r"(ww.y)
                     : "r"(sfa));
        wA0 = ww.x;
        wA1 = ww.y;
      } else {
        wA0 = hop_ld_u32(sfa);
        wA1 = wA0;
      }
#else
      uint32_t saw0[MT], saw1[MT];
#pragma unroll
      for (int m = 0; m < MT; m++) {
        int const r0 = m * 16 + gid, r1 = r0 + 8;
        saw0[m] = hop_ld_u32(sfa + (uint32_t)FP8_WSF_LINE * (r0 & 31) + 4u * (r0 >> 5));
        saw1[m] = hop_ld_u32(sfa + (uint32_t)FP8_WSF_LINE * (r1 & 31) + 4u * (r1 >> 5));
      }
#endif
#pragma unroll
      for (int k = 0; k < 4; k++) {
        uint32_t const kw = (uint32_t)(k << 5);
        float const sb0 = __uint_as_float(((sb0w >> (8 * k)) & 255u) << 23);
        float const sb1 = __uint_as_float(((sb1w >> (8 * k)) & 255u) << 23);
#if DSV41_WSCALE16
        float const saL = __uint_as_float(((wA0 >> (8 * k)) & 255u) << 23);
        float const saH = __uint_as_float(((wA1 >> (8 * k)) & 255u) << 23);
        float const pL0 = saL * sb0, pL1 = saL * sb1;
        float const pH0 = saH * sb0, pH1 = saH * sb1;
#endif
        uint32_t b[2];
        hop_ldsm_x2(baddr + bRow + (bSwz ^ kw), b);
        HopF16B const bf = hop_cvt_b_e4m3(b[0], b[1]);
        uint32_t const aAddr = waddr + aRow + (aSwz ^ kw);
#pragma unroll
        for (int m = 0; m < MT; m++) {
#if DSV41_WSCALE16
          float const p0 = (ROWS == 128 && m >= 2) ? pH0 : pL0;
          float const p1 = (ROWS == 128 && m >= 2) ? pH1 : pL1;
          uint32_t a[4];
          hop_ldsm_x4(aAddr + (uint32_t)(m * 2048), a);
          float tmp[4];
          hop_mma_e4m3_f16b(tmp, a, bf);
          acc[m][0] = fmaf(tmp[0], p0, acc[m][0]);
          acc[m][1] = fmaf(tmp[1], p1, acc[m][1]);
          acc[m][2] = fmaf(tmp[2], p0, acc[m][2]);
          acc[m][3] = fmaf(tmp[3], p1, acc[m][3]);
#else
          float const sa0 = __uint_as_float(((saw0[m] >> (8 * k)) & 255u) << 23);
          float const sa1 = __uint_as_float(((saw1[m] >> (8 * k)) & 255u) << 23);
          uint32_t a[4];
          hop_ldsm_x4(aAddr + (uint32_t)(m * 2048), a);
          float tmp[4];
          hop_mma_e4m3_f16b(tmp, a, bf);
          acc[m][0] = fmaf(tmp[0], sa0 * sb0, acc[m][0]);
          acc[m][1] = fmaf(tmp[1], sa0 * sb1, acc[m][1]);
          acc[m][2] = fmaf(tmp[2], sa1 * sb0, acc[m][2]);
          acc[m][3] = fmaf(tmp[3], sa1 * sb1, acc[m][3]);
#endif
        }
      }
    }
#if FP8_ISSUER_FREE
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(empty0 + 8 * st); // `empty` count 2: one per M-half warp
    }
#else
    __syncwarp();
    hop_fp8_pair_sync(iss);
    if (mh == 0 && lane == 0) {
      mbar_arrive(empty0 + 8 * st); // `empty` count 2: one per issuer pair
    }
#endif
  }
  hop_store_acc8<MT>(base, iss, a, acc, mh * (ROWS / 2));
  __syncwarp();
  hop_fp8_pair_sync(iss);
  if (mh == 0 && lane == 0) {
    mbar_arrive(rt.acc_full0 + 8 * a); // `acc_full` count 2: one per issuer pair
  }
  return g;
#if defined(DSV41_FP8_DUAL_ACC128) && DSV41_FP8_DUAL_ACC128
  }
#endif
#else
  (void)mh;
  uint32_t const acc =
      tb + TW * a + ACC_STAGES * TW * iss; // (TW = 8: 8 a + 32 iss)
  bool first = true;
  for (int s = 0; s < j.nst; s++, g++) {
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    fence_after();
#ifdef WS_ON
    { int const wss = s >> 1; // wait-split: stage s landed (this issuer's wait returned)
      WS_AT(iss == 0 ? 16 + 2 * (wss < 4 ? wss : 3) : 28 + 2 * (wss < 2 ? wss : 1), iss == 0 ? wss < 4 : wss < 2) }
#endif
    STAGE_STAMP(FP8_STAMP == 1 ? s == 0 : s == j.nst - 1)
#ifdef WS_ON
    WS_AT(4, s == 0)            // wait-split: the first stage landed
    WS_AT(5, s == j.nst - 1)    // wait-split: the last stage landed
#endif
    if ((s & 1) != iss) { // seen: the loader re-arms the slot only after both
                          // issuers passed it
      mbar_arrive(empty0 + 8 * st);
      continue;
    }
    for (int at = 0; at < 2; at++) {
      int const c = 2 * st + at;
      uint32_t const sfa = tb + TM_WSF + 4 * c, sfb = tb + TM_XSF + 4 * c;
      cp_sf(sfa, base + OFF_WSF + c * SF_CHUNK);
      cp_sf(sfb, base + OFF_XSF + c * SF_CHUNK);
#ifdef WS_ON
      WS_AT(24 + 2 * at, iss == 0 && s == 0) // wait-split: stage 0, K tile `at`: both scale chunks copied
#endif
      uint64_t const dw = mkdesc(base + st * FSTAGE + at * 16384),
                     dx =
                         mkdesc(base + st * FSTAGE + W_STAGE + at * (TW * 128));
      for (int k = 0; k < 4; k++) {
        mma_mx(acc,
               dw + 2 * k,
               dx + 2 * k,
               idesc_mx8(k),
               (first && k == 0) ? 0u : 1u,
               sfa,
               sfb);
      }
#ifdef WS_ON
      WS_AT(25 + 2 * at, iss == 0 && s == 0) // wait-split: stage 0, K tile `at`: its four MMAs issued
#endif
      first = false;
    }
    tc_commit(empty0 + 8 * st); // `empty` count 2: these MMAs done + the
                                // other issuer's arrive
#ifdef WS_ON
    { int const wss = s >> 1; // wait-split: this issuer's stage s committed
      WS_AT(iss == 0 ? 17 + 2 * (wss < 4 ? wss : 3) : 29 + 2 * (wss < 2 ? wss : 1), iss == 0 ? wss < 4 : wss < 2) }
#endif
  }
#ifdef WS_ON
  WS_AT(6, true) // wait-split: the last MMA issued
#endif
  tc_commit(rt.acc_full0 + 8 * a); // `acc_full` count 2: both issuers own a
                                   // stage (nst >= 2)
  return g;
#endif
}

// The whole CTA runs one tile, as gemm_tile_task (all 256 threads enter; roles
// by warp; mode, out, N and cnt run-time arguments, so that the code exists
// once for all nodes): warp 0 loads, warps 1 and 6 issue, warps 2..5 drain
// accumulator stage wt % 4 (parity (wt / 4) % 2) and store row `row` of the
// tile, then count the task (mode != COMBINE_SLOTS); act_cnt / act_target:
// x_q's readiness (load_fp8_job). Returns after the epilogue published the
// result (warps 2..5) or after the last stage was armed / issued (the others).
// rg: the calling warp's ring stage counter (warp 0: the loader's, 1 and 6:
// their issuer's), returned advanced. One copy of the code for every
// gemm_fp8_tile node (noinline): a node's first task on an SM then runs code
// another GEMM node already fetched into the instruction cache

// (12.62.112, hop) the epilogue's 8-column group's values as ONE 16-B bf16
// multicast store into every GPU's exchange slot: the 8 threads of a group hold
// one column each (drain_acc: row = (warp & 3) * 32 + lane), 3 xor shuffles
// gather them and the group's first thread stores. off: the vector's byte
// offset in the exchange region (push16 adds the launch's set)
__device__ __forceinline__ void pub_group16(G const &g, size_t off,
                                            __nv_bfloat16 v) {
  int const lane = threadIdx.x & 31;
  uint32_t const w = (uint32_t)__bfloat16_as_ushort(v);
  uint32_t const lo = w | (__shfl_xor_sync(0xffffffffu, w, 1) << 16);
  uint32_t const o = __shfl_xor_sync(0xffffffffu, lo, 2);
  uint32_t const c0 = (lane & 2) ? o : lo, c1 = (lane & 2) ? lo : o;
  uint32_t const d0 = __shfl_xor_sync(0xffffffffu, c0, 4),
                 d1 = __shfl_xor_sync(0xffffffffu, c1, 4);
  if ((lane & 7) == 0) {
    push16(g, off, make_uint4(c0, c1, d0, d1));
  }
}


#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
// wo_a owns the reusable quantized output. One lane owns one output column;
// warp = one original 32-column scale group. drain_acc has waited on BOTH
// issuers and tcgen05.wait::ld before acc_empty, so v is private registers.
// Earlier split's scratch is 24 KiB; the final 24 KiB is never stored/reloaded.
__device__ __forceinline__ void woa_producer_quant(
    float const *earlier, unsigned char *q, uint32_t *cnt, int rb, int split,
    int row, float const *v) {
  int const lane = threadIdx.x & 31, col = rb * 128 + row;
  if (split == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const_cast<float *>(earlier)[t * 1024 + col] = v[t];
    }
  } else {
    if (lane == 0) cnt_wait(cnt + 1 + rb, 1);
    __syncwarp();
    // Entire chunk including all unused lines/words is written every launch.
    if (row < 32) {
      *reinterpret_cast<uint4 *>(q + T * 1024 + rb * SF_CHUNK + row * 16) =
          make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
#pragma unroll
    for (int t = 0; t < T; ++t) {
      // MUST be earlier + own, not an initial zero or reassociated K reduction.
      float const y = bf16r(earlier[t * 1024 + col] + v[t]);
      float am = fabsf(y);
#pragma unroll
      for (int d = 1; d < 32; d <<= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
      int const ex = xq_exponent(am);
      uint32_t const b = cvt_e4m3_nv(y * __uint_as_float((127 - ex) << 23));
      uint32_t const b1 = __shfl_down_sync(0xffffffffu, b, 1);
      uint32_t const b2 = __shfl_down_sync(0xffffffffu, b, 2);
      uint32_t const b3 = __shfl_down_sync(0xffffffffu, b, 3);
      if ((lane & 3) == 0)
        *reinterpret_cast<uint32_t *>(q + t * 1024 + col) =
            b | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if (lane == 0)
        q[T * 1024 + rb * SF_CHUNK + t * 16 + row / 32] = ex + 127;
    }
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (threadIdx.x == 64) {
    if (split == 0) cnt_add(cnt + 1 + rb, 1);
    cnt_add(cnt, 1); // all task stores -> release; TMA loader acquires all 16
  }
}
#endif
template <bool STAGE_READY, int MX_TILES = 0, bool XQ_PREV = false
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
          , bool PRODUCER_QUANT = false
#endif
          , int ROWS = 128
          >
__device__ __noinline__ int
    gemm_fp8_task(G const &g,
                  Fp8Job const j,
                  uint32_t base,
                  uint32_t tb,
                  int rg,
                  int wt,
                  int mode,
                  void *out,
                  int N,
                  uint32_t *cnt,
                  int split,
                  uint32_t const *act_cnt,
                  uint32_t act_target,
                  uint32_t const *wait0,
                  void *parts,   // hop: the K parts in slots (buf_slots[1])
                  int parts_n,   // hop: how many (0: no publish)
                  size_t puboff STAGE_STAMP_PARAM WS_PARAM) {
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // accumulator tick wt: its columns' index a and parity (T = 8 and 16: 4 ticks)
  int const a = ACC_STAGES == 4 ? (wt & 3) : acc_slot(wt),
            par = (ACC_STAGES == 4 ? (wt >> 2) : acc_round(wt)) & 1;
  if (warp == 0) {
    if (lane == 0) {
      load_fp8_job<STAGE_READY, MX_TILES, XQ_PREV, ROWS>(
          j, base, rg, act_cnt, act_target, wait0 STAGE_STAMP_ARG(stamp)
              WS_ARG(stamp ? stamp + 2 : nullptr));
    }
  }
#if STATIC_HOPPER
  else if (warp == 1 || warp == 3 || warp == 4 || warp == 6) {
    // four issuer warps on the four SMSPs: stage parity (iss) x M half (mh):
    // warp 1: iss 0 mh 0 (SMSP 1), warp 4: iss 0 mh 1 (SMSP 0),
    // warp 6: iss 1 mh 0 (SMSP 2), warp 3: iss 1 mh 1 (SMSP 3).
    int const iss = (warp == 1 || warp == 4) ? 0 : 1;
    int const mh = (warp == 1 || warp == 6) ? 0 : 1;
    if (wt >= ACC_STAGES) {
      if (lane == 0) {
        mbar_wait(rt.acc_empty0 + 8 * a,
                  ((ACC_STAGES == 4 ? (wt >> 2) : acc_round(wt)) - 1) &
                      1); // the stage's previous tile is drained
      }
      __syncwarp();
    }
    rg = issue_fp8_job<ROWS>(j,
                       base,
                       tb,
                       iss,
                       rg,
                       a,
                       mh STAGE_STAMP_ARG((warp == 1 && stamp)
                                              ? stamp + (FP8_STAMP <= 2 ? 1 : 0)
                                              : nullptr)
                           WS_ARG(warp == 1 && stamp ? stamp + 2 : nullptr));
  } else if (warp == 2 || warp == 5) {
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
    static_assert(!PRODUCER_QUANT,
                  "gemm_fp8_tile: the Hopper 4-issuer path is not wired for WOA_PRODUCER_QUANT");
#endif
#if FP8_WEIGHT_L2_PREFETCH && FP8_PREFETCH_LATE == 2
    // (FP8_PREFETCH_LATE=2) the later stages' L2 prefetches run on the two
    // epilogue warps (2, 5), not the loader warp 0: the same weight/scale
    // boxes and cache hint as the loader's early loop.
    if (lane == 0) {
      int const npre_ = j.nst < SMAX ? j.nst : SMAX;
      // (attn-sass) keep the L2-prefetch issue loop rolled: ptxas otherwise
      // unrolls 16x (499 insns, 32 UTMAPF + ~400 PLOP3/R2UR uniformization
      // ops drawn from the issuers' SMSPs, ~8 KB cold code per kernel)
#pragma unroll 1
      for (int s = npre_ + (warp == 2 ? 0 : 1); s < j.nst; s += 2) {
        int const kt = j.kt0 + 2 * s;
        tma3_l2(j.wmap, 0, j.row0, kt, FP8_PF_HINT);
        tma3_l2(j.wsf, 0, 0, j.rb128 * j.ktall + kt, FP8_PF_HINT);
      }
#ifdef WS_ON
      WS_AT(13, warp == 2) // wait-split: the epilogue warps' later-stage L2 prefetches issued
#endif
    }
#endif
    // two epilogue warps (64 threads), two rows a thread: etid and etid + 64
    // (each pass covers 32 consecutive rows a warp, so pub_group16's 8-lane
    // packets are unchanged)
    int const etid = (warp == 2 ? 0 : 32) + lane;
    int const row0 = j.row0;
    // (attn-proj rows64) 64-row tasks have one row a thread; 128-row tasks two
    constexpr int EP_ROWS = ROWS / 64;
    hop_wait_acc_full(a, par);
#ifdef STATIC_TIMING_BUILD
    if (FP8_STAMP == 3 && threadIdx.x == 64 && stamp) {
      stamp[1] = gtime();
    }
#endif
#ifdef WS_ON
    WS_AT(7, threadIdx.x == 64) // wait-split: thread 64's accumulator drained
#endif
    bool const pub = parts_n && split + 1 == parts_n;
    if (pub) {
      // Each epilogue warp acquires completion before loading the earlier K parts.
      if (lane == 0) {
        cnt_wait(cnt + j.rb128, parts_n - 1);
      }
      __syncwarp();
    }
#pragma unroll 1
    for (int rr = 0; rr < EP_ROWS; rr++) {
      int const row = etid + rr * 64;
      float v[TW];
      hop_read_acc_row8(base, a, row, v);
#ifdef DSV41_SA_QPOLL_DEBUG
      if (mode == COMBINE_SLOTS && row0 == 0 && threadIdx.x == 64 && rr == 0) {
        printf("[g13] sm %d store row %d t0..7: %08x %08x %08x %08x %08x %08x %08x %08x\n",
               (int)blockIdx.x, row, (uint32_t)__float_as_uint(v[0]), (uint32_t)__float_as_uint(v[1]),
               (uint32_t)__float_as_uint(v[2]), (uint32_t)__float_as_uint(v[3]),
               (uint32_t)__float_as_uint(v[4]), (uint32_t)__float_as_uint(v[5]),
               (uint32_t)__float_as_uint(v[6]), (uint32_t)__float_as_uint(v[7]));
      }
#endif
      switch (mode) {
        case COMBINE_SLOTS:
          // (13.ar.602) every split stores its part (the full [K parts][T][N]
          // slots, as the sum_store build's buffer): the last split publishes as
          // well, so the buffer keeps the legacy wo_b_part bits for the dumps.
          tile_epilogue<COMBINE_SLOTS>(out, N, row0, split, row, v);
          break;
        case COMBINE_ADD:
          tile_epilogue<COMBINE_ADD>(out, N, row0, split, row, v);
          break;
        default:
          tile_epilogue<COMBINE_STORE>(out, N, row0, split, row, v);
          break;
      }
#ifdef WS_ON
      WS_AT(8, threadIdx.x == 64) // wait-split: thread 64's output row stored
#endif
      if (pub) {
        // (12.62.112, hop) the node's LAST K part: poll the other parts of its
        // own column, add them in part order (sum_store's bits), bf16, and
        // multicast into every GPU's exchange slot.
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
        for (int t = 0; t < T; t++) {
          size_t const col = (size_t)t * N + row0 + row;
          auto const *scratch = static_cast<float const *>(parts);
          float s = scratch[col];
#pragma unroll 1
          for (int p = 1; p < parts_n - 1; p++) {
            s += scratch[(size_t)p * T * N + col];
          }
          s += v[t];
#ifdef STATIC_HOP_DIAG
          if (g.rank == 0 && j.row0 == 0 && row < 8) {
            printf("[hop-pub] col=%d sum=%08x last=%08x off=%llu\n", row,
                   __float_as_uint(s), __float_as_uint(v[t]), (unsigned long long)puboff);
          }
#endif
          pub_group16(g, puboff + (size_t)g.rank * (size_t)T * N * 2 + col * 2,
                      __float2bfloat16(s));
        }
      }
    }
    hop_arrive_acc_empty2(a);
#ifdef WS_ON
    WS_AT(9, threadIdx.x == 64) // wait-split: the other K parts of this row block counted
#endif
    asm volatile(
        "bar.sync 9, 64;" ::
            : "memory"); // the 64 epilogue threads: their stores are done
#ifdef WS_ON
    WS_AT(10, threadIdx.x == 64) // wait-split: every epilogue thread's stores done
#endif
    if (threadIdx.x == 64) {
      if (parts_n && split + 1 != parts_n) {
        cnt_add(cnt + j.rb128, 1);
      } else if (mode != COMBINE_SLOTS) {
        cnt_add(cnt + (mode == COMBINE_ADD ? j.rb128 : 0), 1);
      }
#ifdef WS_ON
      WS_AT(11, true) // wait-split: this task's count issued
#endif
    }
  }
#else
  else if (warp == 1 || warp == 6) {
    if (lane == 0) {
      if (wt >= ACC_STAGES) {
        mbar_wait(rt.acc_empty0 + 8 * a,
                  ((ACC_STAGES == 4 ? (wt >> 2) : acc_round(wt)) - 1) &
                      1); // the stage's previous tile is drained
      }
      rg =
          issue_fp8_job<ROWS>(j,
                        base,
                        tb,
                        warp == 1 ? 0 : 1,
                        rg,
                        a,
                        0 STAGE_STAMP_ARG((warp == 1 && stamp)
                                              ? stamp + (FP8_STAMP <= 2 ? 1 : 0)
                                              : nullptr) WS_ARG(warp == 1 && stamp ? stamp + 2 : nullptr));
    }
  } else if (warp >= 2 && warp <= 5) {
#if FP8_WEIGHT_L2_PREFETCH && FP8_PREFETCH_LATE == 2
    // (FP8_PREFETCH_LATE=2) the later stages' L2 prefetches run on the epilogue warps (2..5), not the loader
    // warp 0: the loader arms the pre-stages and the ring without stalling on the prefetch issue queue, and the
    // epilogue warps are otherwise idle until the last stage lands. One elected lane a warp, stages split 4 ways;
    // the same weight/scale boxes and cache hint as the loader's early loop, no change to loads/MMAs/values.
    if (lane == 0) {
      int const npre_ = j.nst < SMAX ? j.nst : SMAX;
#pragma unroll 1
      for (int s = npre_ + (warp - 2); s < j.nst; s += 4) {
        int const kt = j.kt0 + 2 * s;
        tma3_l2(j.wmap, 0, j.row0, kt, FP8_PF_HINT);
        tma3_l2(j.wsf, 0, 0, j.rb128 * j.ktall + kt, FP8_PF_HINT);
      }
#ifdef WS_ON
      WS_AT(13, warp == 2) // wait-split: the epilogue warps' later-stage L2 prefetches issued
#endif
    }
#endif
    float v[TW];
    int const row = drain_acc<128>(tb, a, par, v);
#ifdef STATIC_TIMING_BUILD
    if (FP8_STAMP == 3 && threadIdx.x == 64 && stamp) {
      stamp[1] = gtime();
    }
#endif
#ifdef WS_ON
    WS_AT(7, threadIdx.x == 64) // wait-split: thread 64's accumulator drained
#endif
    int const row0 = j.row0;
#ifdef DSV41_SA_QPOLL_DEBUG
    // The q parts: what this tile actually stores per token. 0xFFFFFFFF here is a NaN the consumer would
    // wait for for ever (its "written" test is bits != 0xFFFFFFFF).
    if (mode == COMBINE_SLOTS && row0 == 0 && threadIdx.x == 64) {
      printf("[g13] sm %d store row %d t0..7: %08x %08x %08x %08x %08x %08x %08x %08x\n",
             (int)blockIdx.x, row, (uint32_t)__float_as_uint(v[0]), (uint32_t)__float_as_uint(v[1]),
             (uint32_t)__float_as_uint(v[2]), (uint32_t)__float_as_uint(v[3]),
             (uint32_t)__float_as_uint(v[4]), (uint32_t)__float_as_uint(v[5]),
             (uint32_t)__float_as_uint(v[6]), (uint32_t)__float_as_uint(v[7]));
    }
#endif
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
    if constexpr (PRODUCER_QUANT) {
      woa_producer_quant(static_cast<float const *>(parts),
                         static_cast<unsigned char *>(out), cnt, j.rb128, split, row, v);
    } else {
#endif
    switch (mode) {
      case COMBINE_SLOTS:
        // (13.ar.602) every split stores its part (the full [K parts][T][N]
        // slots, as the sum_store build's buffer): the last split publishes as
        // well, so the buffer keeps the legacy wo_b_part bits for the dumps.
        tile_epilogue<COMBINE_SLOTS>(out, N, row0, split, row, v);
        break;
      case COMBINE_ADD:
        tile_epilogue<COMBINE_ADD>(out, N, row0, split, row, v);
        break;
      default:
        tile_epilogue<COMBINE_STORE>(out, N, row0, split, row, v);
        break;
    }
#ifdef WS_ON
    WS_AT(8, threadIdx.x == 64) // wait-split: thread 64's output row stored
#endif
    if (parts_n && split + 1 == parts_n) {
      // Each epilogue warp acquires completion before loading the earlier K parts.
      if (lane == 0) {
        cnt_wait(cnt + j.rb128, parts_n - 1);
      }
      __syncwarp();
      // (12.62.112, hop) the node's LAST K part: poll the other parts of its
      // own column, add them in part order (sum_store's bits), bf16, and
      // multicast into every GPU's exchange slot. It runs while the node's
      // other tiles still compute, so the sums are in the peers' mailboxes
      // when the consumer (hc_post_combine) starts -- no separate send node
      // after the GEMM, and no "send, then wait".
#if defined(DSV41_EPI_T_UNROLL) && DSV41_EPI_T_UNROLL
#pragma unroll
#endif
      for (int t = 0; t < T; t++) {
        size_t const col = (size_t)t * N + row0 + row;
        auto const *scratch = static_cast<float const *>(parts);
        float s = scratch[col];
#pragma unroll 1
        for (int p = 1; p < parts_n - 1; p++) {
          s += scratch[(size_t)p * T * N + col];
        }
        s += v[t];
#ifdef STATIC_HOP_DIAG
        if (g.rank == 0 && j.row0 == 0 && row < 8) {
          printf("[hop-pub] col=%d sum=%08x last=%08x off=%llu\n", row,
                 __float_as_uint(s), __float_as_uint(v[t]), (unsigned long long)puboff);
        }
#endif
        pub_group16(g, puboff + (size_t)g.rank * (size_t)T * N * 2 + col * 2,
                    __float2bfloat16(s));
      }
    }
#ifdef WS_ON
    WS_AT(9, threadIdx.x == 64) // wait-split: the other K parts of this row block counted
#endif
    asm volatile(
        "bar.sync 1, 128;" ::
            : "memory"); // the 128 epilogue threads: their stores are done
#ifdef WS_ON
    WS_AT(10, threadIdx.x == 64) // wait-split: every epilogue thread's stores done
#endif
    if (threadIdx.x == 64) {
      if (parts_n && split + 1 != parts_n) {
        cnt_add(cnt + j.rb128, 1);
      } else if (mode != COMBINE_SLOTS) {
        cnt_add(cnt + (mode == COMBINE_ADD ? j.rb128 : 0), 1);
      }
#ifdef WS_ON
      WS_AT(11, true) // wait-split: this task's count issued
#endif
    }
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
    }
#endif
  }
#endif
  return rg;
}

// fused act_quant (wo_b after wo_a: model.py L790, wo_b's linear quantizes its
// input; the act_quant node between them removed): the CTA's 256 threads make
// the job's x_q columns [c0, c0 + 256 nst) from ACT's P K parts (fp32
// [P][T][KA], 0xFF before the launch: polled) as act_quant_parts_task does:
// the parts added in part order -> bf16 -> per 32 columns ex =
// xq_exponent(amax), e4m3 (xq_pack4) -> straight into the job's ring stages,
// where the TMA would land them (stage s in slot (g0 + s) % SMAX: K tile at
// of the stage T rows of 128 B at its activation tile + 1024 at, 128-B
// swizzle: 16-B chunk q of row t at chunk q ^ t; its scale chunk at OFF_XSF
// as act_quant's, line t row t's 4 scale bytes, lines t + 8, + 16, + 24
// zeros). The job's loader loads only the weights, so these bytes are the
// task's; their last readers were the SM's earlier MMAs, all done once warps
// 2..5 drained the previous tile (before barrier 4, which every writer passes
// first: run_gemm_fp8_tile); the next job's loader refills a slot only
// after this job's MMAs on it (`empty`). Round r (nst T / 8 rounds): unit u =
// 256 r + threadIdx.x = token u / (32 nst), columns 8 (u % (32 nst)) .. + 7 of
// the job (T > 8: the activation tiles T rows of 128 B, the scale lines as
// xq_scale_line's)
// (4 threads a 32-column group, 16 a 128-column K tile, as
// act_quant_parts_task): 2 P float4 in flight per thread (not all 8 tokens'
// loads at once: the layer kernel's registers are all used, and a spill slows
// every task type). Every thread polls its own loads (STATIC_POLL_NS apart).
// Ends with the async-proxy fence (the MMAs read the area). No dry pass: the
// tasks that start after wo_a find its parts there already.
// FP8_FUSED_ACT_ALL_LOADS: the K-part lines of ALL the thread's units were requested
// above (vall); the loop is unrolled by unit so that they stay in registers
// FP8_FUSED_ACT_ALL_LOADS: NST (the job's stages, a constant of the node: K / 256 / its K splits) makes the
// thread's unit count NUN a compile-time value, so the hoisted K-part lines live in registers
#if FP8_FUSED_ACT_ALL_LOADS
template <int P, int KA, int SWIGLU_I = 0, int LIMIT_BITS = 0, int NST = 0>
#else
template <int P, int KA, int SWIGLU_I = 0, int LIMIT_BITS = 0> // (switch off: as before)
#endif
__device__ __noinline__ void
    fp8_fused_act(float const *part, int c0, int nst, uint32_t base, int g0) {
  static_assert(TW % 8 == 0 && KA % 256 == 0,
                "fused act_quant: 8-column units, 256 threads, whole stages");
#if FP8_FUSED_ACT_ALL_LOADS
  static_assert(T != 1 && SWIGLU_I == 0 && NST > 0,
                "fused act_quant, all loads at once: the T > 1 plain path of a node with a constant stage count");
  constexpr int NUN = (32 * NST * T + 255) / 256; // units per thread (the last round may be partial)
  static_assert(NUN <= 4, "fused act_quant, all loads at once: at most 4 units (in registers) a thread");
#endif
  int const i = threadIdx.x, g8 = 32 * nst; // 8-column units of a token
#if FP8_FUSED_ACT_ALL_LOADS
  // Every unit of this thread (u = i + 256 q, q < NUN): its P K-part lines pulled into L2, then polled
  // together -- the same loads, the same validity test (a 16-B chunk is written when it is not all ones)
  // and the same values as the per-unit path below; only the waiting is shared: one round trip for all
  // units instead of one per unit. A part once valid is kept (it is not re-read)
  float4 vall[NUN][P][2];
  bool okl[NUN][P];
  size_t const p_stride_l = (size_t)T * KA;
#pragma unroll
  for (int q = 0; q < NUN; q++) {
#pragma unroll
    for (int p = 0; p < P; p++) {
      vall[q][p][0] = make_float4(0.f, 0.f, 0.f, 0.f);
      vall[q][p][1] = make_float4(0.f, 0.f, 0.f, 0.f);
      okl[q][p] = false;
    }
  }
#if (FP8_FUSED_ACT_PF & 2)
#pragma unroll
  for (int q = 0; q < NUN; q++) {
    int const u = i + 256 * q;
    if (u < 32 * nst * T) {
      if (!FP8_FUSED_ACT_PF_LINE || (u & 3) == 0) {
        int const t = u / g8, cg = u - t * g8;
        float const *const src = part + (size_t)t * KA + c0 + 8 * cg;
#pragma unroll
        for (int p = 0; p < P; p++) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(src + (size_t)p * p_stride_l) : "memory");
#if !FP8_FUSED_ACT_PF_LINE
          asm volatile("prefetch.global.L2 [%0];" ::"l"(src + (size_t)p * p_stride_l + 4) : "memory");
#endif
        }
      }
    }
  }
#endif
  bool alll;
  do {
    alll = true;
#pragma unroll
    for (int q = 0; q < NUN; q++) {
      int const u = i + 256 * q;
      if (u < 32 * nst * T) {
        int const t = u / g8, cg = u - t * g8;
        float const *const src = part + (size_t)t * KA + c0 + 8 * cg;
#pragma unroll
        for (int p = 0; p < P; p++) {
          if (!okl[q][p]) {
            float const *const sp = src + (size_t)p * p_stride_l;
#if FP8_ACT_LD32
            ldf8_poll32(sp, vall[q][p][0], vall[q][p][1]);
#else
            vall[q][p][0] = ldf4_poll(sp);
            vall[q][p][1] = ldf4_poll(sp + 4);
#endif
          }
        }
      }
    }
#pragma unroll
    for (int q = 0; q < NUN; q++) {
      if (i + 256 * q < 32 * nst * T) {
#pragma unroll
        for (int p = 0; p < P; p++) {
          if (!okl[q][p]) {
            okl[q][p] = validf4(vall[q][p][0]) && validf4(vall[q][p][1]);
          }
          alll = alll && okl[q][p];
        }
      }
    }
    if (!alll) {
      poll_pause(STATIC_POLL_NS);
    }
  } while (!alll);
#endif
#if FP8_FUSED_ACT_ALL_LOADS
#pragma unroll
  for (int q = 0; q < NUN; q++) {
    int const u = i + 256 * q;
    if (u >= 32 * nst * T) {
      break;
    }
#else
#pragma unroll 1
  // One unit (a token's 8 columns) a thread: 32 nst units a token, T tokens.
  // T >= 8 fills the CTA (nst T / 8 rounds); T < 8 the first 32 nst T threads
  // work and the rest leave -- always whole warps, so the group's shuffle
  // below (__shfl_xor_sync over 4 threads) is safe
  for (int u = i; u < 32 * nst * T; u += 256) {
#endif
    int t, cg;
    if constexpr (T == 1) {
      // B=1 decode fastpath: token index is constant and address math collapses.
      t = 0;
      cg = u;
    } else {
      t = u / g8;
      cg = u - t * g8;
    }
    int const kk = cg >> 4, jl = cg & 15, st = (g0 + (kk >> 1)) % SMAX;
    float y[8];
    if constexpr (SWIGLU_I != 0) {
      static_assert((T == 1 || T == 6) && SWIGLU_I % 32 == 0 && SWIGLU_I <= KA,
                    "shared fold swiglu: T = 1 or the T6 TP8 target");
      int const c = c0 + 8 * cg;
      if (c < SWIGLU_I) {
        float up[8];
        add_parts8<2 * SWIGLU_I, P>(part, t, c, y);
        add_parts8<2 * SWIGLU_I, P>(part, t, SWIGLU_I + c, up);
#pragma unroll
        for (int k = 0; k < 8; k++) {
          y[k] = shared_swiglu(y[k], up[k], __int_as_float(LIMIT_BITS));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; k++) y[k] = 0.f;
      }
    } else {
#if FP8_FUSED_ACT_ALL_LOADS
    float4 const (&v)[P][2] = vall[q]; // the unit's K parts, loaded above
#else
    float const *const src =
        part + (size_t)(T == 1 ? 0 : t) * KA + c0 + 8 * cg;
    // Pull the P K-part lines into L2 before the 0xFF poll (wo_b fused act on the
    // critical SM: ~67 us/tile; the parts live in HBM until the first hit).
    size_t const p_stride = (size_t)(T == 1 ? KA : T * KA);
#if (FP8_FUSED_ACT_PF & 2)
    if constexpr (T != 1) {
      if (!FP8_FUSED_ACT_PF_LINE || (cg & 3) == 0) {
#pragma unroll
        for (int p = 0; p < P; p++) {
          float const *const sp = src + (size_t)p * p_stride;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(sp) : "memory");
#if !FP8_FUSED_ACT_PF_LINE
          asm volatile("prefetch.global.L2 [%0];" ::"l"(sp + 4) : "memory");
#endif
        }
      }
    }
#endif
    float4 v[P][2];
    bool all;
    if constexpr (T == 1) {
      // B=1 decode hot loop: optimistic full-read poll avoids per-part ok[] checks.
      do {
        all = true;
#pragma unroll
        for (int p = 0; p < P; p++) {
          float const *const sp = src + (size_t)p * KA;
#if FP8_ACT_LD32
          ldf8_poll32(sp, v[p][0], v[p][1]);
#else
          v[p][0] = ldf4_poll(sp);
          v[p][1] = ldf4_poll(sp + 4);
#endif
          all = all && validf4(v[p][0]) && validf4(v[p][1]);
        }
        if (!all) {
          // Keep a short pause to limit inter-SM contention while polling.
          poll_pause(STATIC_POLL_NS);
        }
      } while (!all);
    } else {
      bool ok[P] = {};
      do {
        all = true;
#pragma unroll
        for (int p = 0; p < P; p++) {
          if (!ok[p]) {
            float const *const sp = src + (size_t)p * p_stride;
#if FP8_ACT_LD32
            ldf8_poll32(sp, v[p][0], v[p][1]);
#else
            v[p][0] = ldf4_poll(sp);
            v[p][1] = ldf4_poll(sp + 4);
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
        if (!all) {
          // Keep a short pause between polls to reduce inter-SM contention on
          // producer-written lines; this stabilizes tail latency in decode.
          poll_pause(STATIC_POLL_NS);
        }
      } while (!all);
    }
#endif
#pragma unroll
    for (int h = 0; h < 2; h++) {
      y[4 * h] = v[0][h].x;
      y[4 * h + 1] = v[0][h].y;
      y[4 * h + 2] = v[0][h].z;
      y[4 * h + 3] = v[0][h].w;
#pragma unroll
      for (int p = 1; p < P; p++) { // in part order (add_parts8)
        y[4 * h] += v[p][h].x;
        y[4 * h + 1] += v[p][h].y;
        y[4 * h + 2] += v[p][h].z;
        y[4 * h + 3] += v[p][h].w;
      }
    }
    }
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      if constexpr (SWIGLU_I == 0) y[k] = bf16r(y[k]); // the GEMM's bf16
      amax = fmaxf(amax, fabsf(y[k]));
    }
    for (int d = 1; d < 4; d <<= 1) { // over the 4 threads of the group
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    }
    int const ex = xq_exponent(amax);
    uint32_t const q0 = xq_pack4(y, ex), q1 = xq_pack4(y + 4, ex);
    uint32_t const s4 = xq_scale_word<16>(ex); // 16 threads: a K tile
    // K tile kk of the job: stage kk / 2 (ring slot st), tile kk % 2; the
    // 16-B chunk (cg % 16) / 2 of row t, its 8-B half cg % 2
    uint32_t const tile =
        base + st * FSTAGE + W_STAGE + (kk & 1) * (TW * 128);
    int const t_swz = T == 1 ? 0 : (TW == 8 ? t : (t & 7));
    int const t_row = T == 1 ? 0 : t;
    asm volatile(
        "st.shared.v2.b32 [%0], {%1, %2};" ::"r"(
            tile + t_row * 128 + ((((cg >> 1) & 7) ^ t_swz) << 4) + 8 * (cg & 1)),
        "r"(q0),
        "r"(q1)
        : "memory");
    uint32_t const chunk = base + OFF_XSF + (2 * st + (kk & 1)) * FP8_XSF_B;
    if constexpr (T == 1) {
#if FP8_XSF128
      // only lines 0..7 are staged (the sf128 map's 128-B chunk prefix)
      if (jl < 8) {
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                         chunk + jl * 16),
                     "r"(jl == 0 ? s4 : 0u),
                     "r"(0u),
                     "r"(0u),
                     "r"(0u)
                     : "memory");
      }
#else
      // B=1 decode fastpath: scale writes always target row 0.
      if (jl < XQ_LINES) {
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                         chunk + (T * jl) * 16),
                     "r"(jl == 0 ? s4 : 0u),
                     "r"(0u),
                     "r"(0u),
                     "r"(0u)
                     : "memory");
        if constexpr (SWIGLU_I != 0) {
          // Match the standalone B=1 scale chunk, including all unused lines.
          asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" ::
                           "r"(chunk + (jl + 16) * 16), "r"(0u) : "memory");
        }
      }
#endif
    } else if constexpr (TW <= 32) {
      if (jl < XQ_LINES && t + T * jl < (FP8_XSF128 ? 8 : 32)) { // T=6: partial final scale-line stripe
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                         chunk + (t + T * jl) * 16),
                     "r"(jl == 0 ? s4 : 0u),
                     "r"(0u),
                     "r"(0u),
                     "r"(0u)
                     : "memory");
      }
    } else if (jl == 0) { // TW = 64: word t / 32 of line t % 32 (xq_scale_line)
      asm volatile("st.shared.b32 [%0], %1;" ::"r"(chunk + (t % 32) * 16 +
                                                    4 * (t / 32)),
                   "r"(s4)
                   : "memory");
      if (t < 32) {
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(chunk + t * 16 +
                                                               8),
                     "r"(0u),
                     "r"(0u)
                     : "memory");
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// the same x_q as the SM's previous GEMM job's (fused act_quant, same node and
// columns): its nst stages' activation tiles and scale chunks copied from
// ring slots (gp + s) % SMAX to (g0 + s) % SMAX (the CTA's 256 threads, 16 B
// each, generic proxy), then the async-proxy fence. Those slots are intact:
// this job's loader fills slots g0 .. g0 + nst - 1 only, and 2 nst <= SMAX
__device__ __forceinline__ void
    fp8_fused_copy(uint32_t base, int gp, int g0, int nst) {
  constexpr int TU = 16 * TW, SU = TU + (FP8_XSF128 ? 16 : 64); // (TW = 8: 128; 144 / 192)
  for (int k = threadIdx.x; k < nst * SU; k += 256) {
    int const s = k / SU, r = k - s * SU, a = (gp + s) % SMAX,
              b = (g0 + s) % SMAX; // per stage: 2 tiles (16 TW x 16 B), then
                                   // 2 scale chunks (16 / 64 x 16 B)
    uint32_t const src = r < TU ? base + a * FSTAGE + W_STAGE + 16 * r
                                : base + OFF_XSF + 2 * a * FP8_XSF_B +
                                      16 * (r - TU),
                   dst = r < TU ? base + b * FSTAGE + W_STAGE + 16 * r
                                : base + OFF_XSF + 2 * b * FP8_XSF_B +
                                      16 * (r - TU);
    uint32_t w0, w1, w2, w3;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                 : "r"(src)
                 : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(dst),
                 "r"(w0),
                 "r"(w1),
                 "r"(w2),
                 "r"(w3)
                 : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// the SM's last fused job: {its accumulator tile number L.wt, its node's
// ACT::buf, its first K tile, its first ring slot}; written by thread 0 after
// the job's barrier 5, read after the next fused job's barrier 4. Trusted only
// for a node's task that is not its first on the SM (warm): the SM's earlier
// fused task of this launch wrote it
__shared__ int fq_last[4];

// task tk's job (run_gemm_fp8_tile below)
template <class SELF, class PARAMS, class MAP_SLOTS>
__device__ __forceinline__ Fp8Job fp8_job_of(Maps const &maps,
                                             StaticTask const &tk) {
  constexpr int K = PARAMS::v[1], N = PARAMS::v[2], GR = PARAMS::v[3],
                FUSED = param_or0<PARAMS, 5>();
  constexpr int ROWS = N / SELF::x; // 128, or 64 for a rows64 node
  static_assert(ROWS == 128 || ROWS == 64, "gemm_fp8_tile: 128 or 64 rows per task");
  int const q0 = tk.y * (K / 256 / SELF::y), q1 = q0 + K / 256 / SELF::y;
  int const row0 = tk.x * ROWS;
  CUtensorMap const *amap = nullptr, *asf = nullptr; // fused: x_q made in the
                                                     // task, no maps
  if constexpr (!FUSED) {
    amap = &maps.m[slot_at<MAP_SLOTS, 2>()];
    asf = &maps.m[slot_at<MAP_SLOTS, 3>()];
  }
  return {&maps.m[slot_at<MAP_SLOTS, 0>()],
          &maps.m[slot_at<MAP_SLOTS, 1>()],
          amap,
          asf,
          row0,
          row0 / 128,
          2 * q0,
          q1 - q0,
          K / 128,
          row0 / (N / GR) * (K / 128)};
}

// Called by the 16 output lanes of each warp. Lanes 0 and 8 publish one
// aligned pack each, using the same exchange layout on both reduction paths.
__device__ __forceinline__ void wob_publish(G const &g, size_t off, int lane,
                                           float sum) {
  uint32_t const bits = __bfloat16_as_ushort(__float2bfloat16(sum));
  uint32_t const word = bits | (__shfl_xor_sync(0xffffu, bits, 1) << 16);
  uint32_t const b = __shfl_xor_sync(0xffffu, word, 2);
  uint32_t const c = __shfl_xor_sync(0xffffu, word, 4);
  uint32_t const d = __shfl_xor_sync(0xffffu, word, 6);
  if ((lane & 7) == 0) push16(g, off, make_uint4(word, b, c, d));
}

__device__ __forceinline__ void wob_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Warp-level output projection, adapted from Mega's wo_b_split (NVIDIA,
// Apache-2.0; derived from muLLM v0.4.1). One warp owns 16 output columns.
// CLUSTER: every rank participates in both barriers for each group of four
// tiles. Ranks (2p, 2p+1) run the same tk.x with tk.y = 0, 1 respectively.
// The scheduler places cluster collectives in the same order on all ranks.
// Otherwise the earlier split publishes its partial via global scratch.
template <int K, int N, int SPLITS, bool MX_READY, bool CLUSTER>
__device__ __noinline__ void wob_warp_task(
    G const &g, StaticTask const &tk, unsigned char const *act,
    unsigned char const *w, unsigned char const *sf, float *parts,
    int act_counter, int act_target, int out_counter, size_t puboff) {
  constexpr int SPANS = K / SPLITS / 64;
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t rank = 0;
  if constexpr (CLUSTER) {
    static_assert(SPLITS == 2);
    uint32_t width;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(width));
    if (width != 8 || (rank & 1u) != static_cast<uint32_t>(tk.y)) {
      asm volatile("trap;" ::: "memory");
      return;
    }
  }
  int const tile = tk.x * 8 + warp;
  int const first = tk.y * SPANS;
  auto const *frag = reinterpret_cast<uint4 const *>(
      w + ((size_t)tile * (K / 64) + first) * 1024 + lane * 32);
  // Issue the first weight span before the activation wait.
  uint4 lo = frag[0], hi = frag[1];
  asm volatile("" :: "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                     "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
  if constexpr (!MX_READY) {
    if (lane == 0) cnt_wait(g.cnt + act_counter, act_target);
    __syncwarp();
  }
  float acc0 = 0.f, acc8 = 0.f;
#pragma unroll 2
  for (int i = 0; i < SPANS; ++i) {
    if (i != 0) {
      lo = frag[i * 64];
      hi = frag[i * 64 + 1];
    }
    int const span = first + i;
    int const chunk = span / 2;
    if constexpr (MX_READY) {
      if (i == 0 || (span & 1) == 0) {
        if (lane == 0) cnt_wait(g.cnt + act_counter + 1 + K / 128 + chunk, 1);
        __syncwarp();
      }
    }
    uint32_t as;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(as)
                 : "l"(act + K + chunk * SF_CHUNK) : "memory");
    uint32_t const ws = *reinterpret_cast<uint32_t const *>(
        sf + ((size_t)tk.x * (K / 128) + chunk) * SF_CHUNK + 4 * (warp / 2));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t b0 = 0, b1 = 0;
      if (lane < 4) {
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                     : "=r"(b0), "=r"(b1)
                     : "l"(act + span * 64 + h * 32 + lane * 8) : "memory");
      }
      auto const a = h == 0 ? lo : hi;
      float d0, d1, d2, d3;
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                   : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                   : "r"(a.x), "r"(a.z), "r"(a.y), "r"(a.w), "r"(b0), "r"(b1), "f"(0.f));
      int const shift = 8 * (2 * (span & 1) + h);
      float const scale = __uint_as_float(((as >> shift) & 255u) << 23) *
                          __uint_as_float(((ws >> shift) & 255u) << 23);
      acc0 = fmaf(d0, scale, acc0);
      acc8 = fmaf(d2, scale, acc8);
    }
  }
  int const src = 4 * (lane & 7);
  float const lower = __shfl_sync(0xffffffffu, acc0, src);
  float const upper = __shfl_sync(0xffffffffu, acc8, src);
  float const v = lane & 8 ? upper : lower;
  int const row = warp * 16 + (lane & 15);
  int const col = tk.x * 128 + row;
  size_t const off = puboff + ((size_t)g.rank * N + col) * 2;
  if constexpr (CLUSTER) {
    // Dedicated static DSM keeps the ring (including any in-flight work
    // from preceding tasks) intact. Split 1 retains mailbox ownership.
    __shared__ float partial[128];
    if (tk.y == 0 && lane < 16) partial[row] = v;
    wob_cluster_sync(); // split 0's stores are visible and the peer is live
    if (tk.y == 1 && lane < 16) {
      uint32_t remote;
      float s;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(remote) : "r"(su32(partial + row)), "r"(rank ^ 1u));
      asm volatile("ld.shared::cluster.f32 %0, [%1];"
                   : "=f"(s) : "r"(remote) : "memory");
      wob_publish(g, off, lane, s + v);
    }
    wob_cluster_sync(); // all peer loads finish before scratch reuse or CTA exit
  } else if (tk.y + 1 != SPLITS) {
    if (lane < 16) parts[(size_t)tk.y * N + col] = v;
    __syncthreads();
    if (threadIdx.x == 0) cnt_add(g.cnt + out_counter + tk.x, 1);
    __syncthreads();
  } else if (lane < 16) {
    if (lane == 0) cnt_wait(g.cnt + out_counter + tk.x, SPLITS - 1);
    __syncwarp(0xffffu);
    float s = parts[col];
#pragma unroll
    for (int p = 1; p < SPLITS - 1; ++p) s += parts[(size_t)p * N + col];
    wob_publish(g, off, lane, s + v);
  }
}

// Mega's wo_b_split load policy (NVIDIA, Apache-2.0; derived from muLLM v0.4.1).
__device__ __forceinline__ uint4 wob_mega_load16(unsigned char const *p) {
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 "
               "{%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(policy) : "memory");
  return v;
}

// One 64-column tile and one 256-K split per CTA. Each width-8 Mirage
// cluster runs two independent Mega reductions, with rank = 4*(tk.x%2)+tk.y.
// Only query 0 is live; Mega's query-major partition gives its two output
// warps to split 0. The other ranks provide their partials and keep DSM live.
template <int N, bool MX_READY, bool FP32_MAILBOX>
__device__ __noinline__ void wob_mega_task(
    G const &g, StaticTask const &tk, unsigned char const *act,
    unsigned char const *w, unsigned char const *sf, int act_counter,
    int act_target, size_t puboff, char *sm) {
  constexpr int K = 1024, SPANS = K / 64, WARP_SPANS = 2, TILES = 4;
  constexpr int PARTIAL_STRIDE = 32 * 5 + 1;
  // Warp GEMV does not use the GEMM ring, so its partials fit in that workspace.
  static_assert((8 * PARTIAL_STRIDE + 64) * sizeof(float) <= FP8_SMEM);
  auto *const warp_partial = reinterpret_cast<float *>(sm);
  auto *const cta_partial = warp_partial + 8 * PARTIAL_STRIDE;
  int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint32_t rank, width;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(width));
  if (width != 8 || rank != static_cast<uint32_t>(4 * (tk.x & 1) + tk.y)) {
    if (tid == 0) {
      printf("[probe wob_mega] rank %u width %u tk (%d,%d) bidx %u grid (%u,%u,%u)\n",
             rank, width, tk.x, tk.y, blockIdx.x, gridDim.x, gridDim.y, gridDim.z);
    }
    return;
  }

  int const tile = tk.x * TILES + warp % TILES;
  int const first = tk.y * (2 * WARP_SPANS) + (warp / TILES) * WARP_SPANS;
  auto const *frag = w + ((size_t)tile * SPANS + first) * 1024 + lane * 32;
  uint4 low[WARP_SPANS], high[WARP_SPANS];
  uint16_t wscale[WARP_SPANS];
#pragma unroll
  for (int i = 0; i < WARP_SPANS; ++i) {
    int const span = first + i;
    low[i] = wob_mega_load16(frag + i * 1024);
    high[i] = wob_mega_load16(frag + i * 1024 + 16);
    // Same two E8M0 bytes as Mega's compact [N/32][K/32] layout,
    // addressed in Mirage's existing 512-byte weight-scale chunks.
    auto const *p = sf + ((size_t)(tile / 8) * (K / 128) + span / 2) * SF_CHUNK +
                    4 * ((tile / 2) & 3) + 2 * (span & 1);
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(wscale[i]) : "l"(p) : "memory");
  }

  // Static-kernel producer handoff: no per-task griddepcontrol. Each warp
  // reads a full, aligned K=128 chunk, from the same producer as the tested path.
  if (lane == 0) {
    if constexpr (MX_READY) {
      cnt_wait(g.cnt + act_counter + 1 + K / 128 + first / 2, 1);
    } else {
      cnt_wait(g.cnt + act_counter, act_target);
    }
  }
  __syncwarp();
  uint4 a[WARP_SPANS];
  uint16_t act_scale[WARP_SPANS];
#pragma unroll
  for (int i = 0; i < WARP_SPANS; ++i) {
    int const span = first + i;
    a[i] = make_uint4(0, 0, 0, 0);
    if (lane < 4) {
      auto const *p = act + span * 64 + lane * 8;
      asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                   : "=r"(a[i].x), "=r"(a[i].y) : "l"(p) : "memory");
      asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                   : "=r"(a[i].z), "=r"(a[i].w) : "l"(p + 32) : "memory");
    }
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(act_scale[i])
                 : "l"(act + K + (span / 2) * SF_CHUNK + 2 * (span & 1)) : "memory");
  }

  float acc0 = 0.f, acc8 = 0.f;
#pragma unroll
  for (int i = 0; i < WARP_SPANS; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto const f = h == 0 ? low[i] : high[i];
      uint32_t const b0 = h == 0 ? a[i].x : a[i].z;
      uint32_t const b1 = h == 0 ? a[i].y : a[i].w;
      float d0, d1, d2, d3;
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                   : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                   : "r"(f.x), "r"(f.z), "r"(f.y), "r"(f.w), "r"(b0), "r"(b1), "f"(0.f));
      float const ws = __uint_as_float(((wscale[i] >> (8 * h)) & 255u) << 23);
      float const as = __uint_as_float(((act_scale[i] >> (8 * h)) & 255u) << 23);
      float const scale = ws * as;
      acc0 = fmaf(d0, scale, acc0);
      acc8 = fmaf(d2, scale, acc8);
    }
  }

  int const warp_slot = warp * PARTIAL_STRIDE + 5 * lane;
  warp_partial[warp_slot] = acc0;
  warp_partial[warp_slot + 2] = acc8;
  __syncthreads();
  if (tid < 64) {
    int const within = tid & 15, source_lane = (within & 7) * 4;
    int const tile_slot = (tid / 16) * PARTIAL_STRIDE + 5 * source_lane + 2 * (within / 8);
    cta_partial[tid] = warp_partial[tile_slot] + warp_partial[tile_slot + TILES * PARTIAL_STRIDE];
  }
  asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n\t"
               "barrier.cluster.arrive.relaxed.aligned;\n\t"
               "barrier.cluster.wait.aligned;\n\t"
               "fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
  if (tk.y == 0 && tid < 64) {
    uint32_t const local = su32(cta_partial + tid);
    float parts[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t remote;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                   : "=r"(remote) : "r"(local), "r"(rank + p));
      asm volatile("ld.shared::cluster.f32 %0, [%1];"
                   : "=f"(parts[p]) : "r"(remote) : "memory");
    }
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) sum += parts[p];
    if constexpr (FP32_MAILBOX) {
      uint32_t const bits = __float_as_uint(sum);
      uint32_t const b = __shfl_down_sync(0xffffffffu, bits, 1);
      uint32_t const c = __shfl_down_sync(0xffffffffu, bits, 2);
      uint32_t const d = __shfl_down_sync(0xffffffffu, bits, 3);
      if ((lane & 3) == 0) {
        push16(g, puboff + ((size_t)g.rank * N + tk.x * 64 + tid) * 4,
               make_uint4(bits, b, c, d));
      }
    } else {
      uint32_t const bits = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
      uint32_t const word = bits | (__shfl_down_sync(0xffffffffu, bits, 1) << 16);
      uint4 pack;
      pack.x = word;
      pack.y = __shfl_down_sync(0xffffffffu, word, 2);
      pack.z = __shfl_down_sync(0xffffffffu, word, 4);
      pack.w = __shfl_down_sync(0xffffffffu, word, 6);
      if ((lane & 7) == 0) {
        push16(g, puboff + ((size_t)g.rank * N + tk.x * 64 + tid) * 2, pack);
      }
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n\t"
               "barrier.cluster.wait.aligned;" ::: "memory");
}

// GEMM tile (x, y): weight rows [128 x, 128 x + 128) times K part y of SELF::y
// -> the node's output buffer (SELF::buf). PARAMS: {mode (Combine), K (the
// weight's columns), N (the weight's rows), G (groups), W (weights_after: its
// node's counter + 1, optional: 0), F (fused act_quant, optional: 0)}. W: the
// loader issues the weights after that node finished a task (a timing hint,
// not a dependency: the launch's first microseconds' HBM for the nodes on the
// way to x_q). MAP_SLOTS: {the weight, its scale chunks, x_q, x_q's
// scale chunks} (Fp8Job). ACT: the node that writes x_q [T][G K], its tasks
// counted in its counter: act_quant or q_norm (params[0] = the width) or
// sparse_attn (params {H, D, ..}: the width H D). F = 1 (fused act_quant, wo_b
// after wo_a): ACT is a gemm_fp8_tile node in slots (ACT::y K parts of [T][K]
// fp32, 0xFF from the launch's resets, no reader re-arms them), the task's x_q
// columns made by the CTA in the job's ring stages (fp8_fused_act) instead of
// an act_quant node and the TMA, after the loader issued the weights (it does
// not wait); MAP_SLOTS {the weight, its scale chunks}; the issuers and the
// epilogue start after named barrier 5 (all warps). warm (a fused node is
// `dry`): not the node's first task on the SM, so fq_last is this launch's
// (fp8_fused_copy)
#ifndef GF8_RUN_INLINE
#ifdef GF8_RUN_NOINLINE
#define GF8_RUN_INLINE __noinline__
#else
#define GF8_RUN_INLINE __forceinline__
#endif
#endif
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class ACT,
          class... IN>
__device__ GF8_RUN_INLINE void run_gemm_fp8_tile(Maps const &maps,
                                                  G const &g,
                                                  KernelLocals &L,
                                                  StaticTask const &tk,
                                                  bool warm = true) {
  constexpr int mode = PARAMS::v[0], K = PARAMS::v[1], N = PARAMS::v[2],
                GR = PARAMS::v[3],
                WAFTER = param_or0<PARAMS, 4>(), // weights_after's counter + 1
      FUSED = param_or0<PARAMS, 5>();            // act_quant in the task
  // (DSV41_STATIC_QUANT_IN_COMBINE) an act_quant node of x with NO counter (counter < 0): it has no tasks in
  // this kernel, the previous kernel's hc_post_combine wrote its buffer (XQ_PREV; tasks/hc_post_combine.cuh
  // HCP_WRITE_XQ): the loader waits for nothing (the CTA's griddepcontrol.wait is past). The wo_b warp /
  // cluster paths below ask for a counted producer, as before
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
  constexpr bool PRODUCER_QUANT = param_or0<PARAMS, 9>() == 1;
  constexpr bool PQ_ACT = param_or0<ACT, 9>() == 1;
  static_assert(!PRODUCER_QUANT || (T == 6 && GPUS == 8 && K == 4096 && N == 1024 &&
      GR == 1 && SELF::x == 8 && SELF::y == 2 && SELF::z == 1 &&
      mode == COMBINE_SLOTS && !FUSED && SELF::counter >= 0 && !REARM),
      "producer quant: unchanged T6 TP8 two-way wo_a and launch-owned counters");
#endif
  constexpr bool XQ_PREV = !FUSED && ACT::counter < 0; // (the fused ACT: a GEMM in slots, no counter either)
  constexpr int SWIGLU_LIMIT_BITS = param_or0<PARAMS, 8>();
  constexpr bool SHARED_FOLD = SWIGLU_LIMIT_BITS != 0;
  static_assert(!SHARED_FOLD || (FUSED && (T == 1 || T == 6) && GPUS == 8 &&
                                N == 5120 && SELF::y == 1 &&
                                ((K == 512 && ACT::v[2] == 640) ||
                                 (K == 768 && ACT::v[2] == 1152))),
                "shared fold: B=1 or T=6 TP8 or TP4 shared GEMMs on eight GPUs");
#ifndef STATIC_RESET_IN_KERNEL
  static_assert(!SHARED_FOLD, "shared fold expects the serving build (no hs_q debug buffer)");
#endif
#if !defined(DSV41_MOE_BALANCED_EP) || !DSV41_MOE_BALANCED_EP
  static_assert(!SHARED_FOLD || T == 6, "shared fold expects TP4xEP2 MoE (T=1) or the T6 TP8 target");
#endif
  // params[6] selects warp MXFP8. params[7] = 1 keeps the two-split
  // width-8 path; = 2 requires (N/64, 4, 1) and rank axes ((0, 2), (1, 4)).
  constexpr bool WARP_MXFP8 = param_or0<PARAMS, 6>() != 0;
  constexpr int WARP_CLUSTER = param_or0<PARAMS, 7>();
  static_assert(WARP_CLUSTER == 0 ||
                    (WARP_MXFP8 && (WARP_CLUSTER == 1 || WARP_CLUSTER == 2)),
                "clustered wo_b requires warp MXFP8 and params[7] = 1 or 2");
  if constexpr (WARP_CLUSTER == 2) {
    constexpr bool FP32_MAILBOX = exchange_bytes[SELF::buf] == (size_t)GPUS * N * 4;
    static_assert(T == 1 && GPUS == 8 && K == 1024 && N == SELF::x * 64 &&
                  SELF::x % 2 == 0 && SELF::y == 4 && SELF::z == 1 &&
                  !FUSED && GR == 1 && mode == COMBINE_SLOTS &&
                  ACT::buf >= 0 && ACT::counter >= 0 && SELF::buf >= 0 &&
                  exchange_bytes[SELF::buf] == (size_t)GPUS * N * (FP32_MAILBOX ? 4 : 2),
                  "Mega wo_b needs two four-split tiles per cluster and a matching mailbox");
    constexpr int PACKED = slot_at<BUF_SLOTS, 2>(), SCALES = slot_at<BUF_SLOTS, 3>();
    static_assert(PACKED >= 0 && SCALES >= 0);
    constexpr bool MX_READY = ACT::v[0] == COMBINE_SLOTS &&
                              param_or0<ACT, 5>() == 1 && param_or0<ACT, 6>() == 1 &&
                              param_or0<ACT, 2>() == K;
    constexpr size_t PUBOFF = exchange_offset[SELF::buf];
    wob_mega_task<N, MX_READY, FP32_MAILBOX>(g, tk, buf_at<unsigned char const>(g, ACT::buf),
        buf_at<unsigned char const>(g, PACKED), buf_at<unsigned char const>(g, SCALES),
        ACT::counter, ACT::x * ACT::y * ACT::z, PUBOFF, L.sm);
    L.ring_relaid = true;
    return;
  } else if constexpr (WARP_MXFP8) {
    constexpr bool CLUSTER = WARP_CLUSTER == 1;
    static_assert(T == 1 && GPUS == 8 && N == SELF::x * 128 && K == 1024 &&
                  SELF::y == 2 && !FUSED && GR == 1 && ACT::counter >= 0);
    static_assert(!CLUSTER || (SELF::x % 4 == 0 && SELF::z == 1 &&
                               mode == COMBINE_SLOTS && SELF::buf >= 0 &&
                               exchange_bytes[SELF::buf] == (size_t)GPUS * N * 2),
                  "clustered wo_b needs full four-tile groups and a bf16 mailbox");
    constexpr int PARTS = slot_at<BUF_SLOTS, 1>(); // -1 is valid with CLUSTER
    constexpr int PACKED = slot_at<BUF_SLOTS, 2>();
    constexpr int SCALES = slot_at<BUF_SLOTS, 3>();
    static_assert(CLUSTER || (PARTS >= 0 && SELF::counter >= 0),
                  "nonclustered wo_b needs its partials and tile counters");
    constexpr size_t PUBOFF = exchange_offset[SELF::buf];
    constexpr bool MX_READY = ACT::v[0] == COMBINE_SLOTS &&
                              param_or0<ACT, 5>() == 1 && param_or0<ACT, 6>() == 1 &&
                              param_or0<ACT, 2>() == K;
    wob_warp_task<K, N, SELF::y, MX_READY, CLUSTER>(g, tk,
        buf_at<unsigned char const>(g, ACT::buf),
        buf_at<unsigned char const>(g, PACKED),
        buf_at<unsigned char const>(g, SCALES), CLUSTER ? nullptr : buf_at<float>(g, PARTS),
        ACT::counter, ACT::x * ACT::y * ACT::z, SELF::counter, PUBOFF);
    return;
  } else {
  // (attn-proj rows64) 64-row tasks: task row block N / SELF::x = 64.  Only
  // the Hopper 4-issuer slots path is extended (attention wq_b/wkv/wo_a);
  // the native wo_b / warp-MXFP8 branches above keep their own row mappings.
  constexpr int ROWS = N / SELF::x;
  static_assert(ROWS == 128 || ROWS == 64, "gemm_fp8_tile: 128 or 64 weight rows per task");
  static_assert(ROWS == 128 || (STATIC_HOPPER && mode == COMBINE_SLOTS && !FUSED &&
                                !WARP_MXFP8 && WARP_CLUSTER == 0),
                "64-row gemm_fp8_tile: STATIC_HOPPER 4-issuer, slots mode, non-fused");
  constexpr int WMAP = slot_at<MAP_SLOTS, 0>(), WSF = slot_at<MAP_SLOTS, 1>();
  static_assert(K % (256 * SELF::y) == 0 && K / 256 / SELF::y >= 2,
                "params = {mode, K, N}; each K part is whole stages of 2 K "
                "tiles, at least 2 (both issuers need one)");
  static_assert(N == 128 * SELF::x || N == 64 * SELF::x,
                "128 or 64 weight rows per task");
  static_assert(GR >= 1 && N % (128 * GR) == 0,
                "groups of whole 128-row blocks");
  static_assert(mode == COMBINE_SLOTS || mode == COMBINE_ADD ||
                    mode == COMBINE_STORE,
                "mode: Combine");
  static_assert(mode != COMBINE_STORE || SELF::y == 1,
                "plain stores: one K part");
  static_assert(SELF::buf >= 0 && (mode == COMBINE_SLOTS || SELF::counter >= 0),
                "the node's output buffer and counters");
  static_assert(WMAP >= 0 && WSF >= 0 && WMAP < MAX_MAPS && WSF < MAX_MAPS,
                "map slots");
  if constexpr (FUSED) {
    static_assert(ROWS == 128 && GR == 1 && ACT::buf >= 0 && ACT::v[0] == COMBINE_SLOTS &&
                      (SHARED_FOLD || ACT::v[2] == K) && ACT::y >= 1 &&
                      ACT::y <= (SHARED_FOLD ? 10 : 4),
                  "fused act_quant: x from a gemm_fp8_tile node's K parts in "
                  "slots (at most 4: in registers), one group");
  } else {
    constexpr int AMAP = slot_at<MAP_SLOTS, 2>(), ASF = slot_at<MAP_SLOTS, 3>();
    static_assert(AMAP >= 0 && ASF >= 0 && AMAP < MAX_MAPS && ASF < MAX_MAPS,
                  "map slots");
    constexpr bool MX_ACT = T == 1 && ACT::v[0] == COMBINE_SLOTS &&
                            param_or0<ACT, 5>() == 1 && param_or0<ACT, 2>() == GR * K;
    static_assert((ACT::counter >= 0 || XQ_PREV) && ACT::buf >= 0 &&
                      (MX_ACT ||
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
                        (PQ_ACT && T == 6 && GR == 1 && K == 1024 && ACT::x == 8 && ACT::y == 2) ||
#endif
                        (ACT::x == T &&
                                  (ACT::v[0] == GR * K || ACT::v[0] * ACT::v[1] == GR * K))),
                  "x_q: an act_quant, q_norm or sparse_attn node's output of "
                  "width G K, its tasks counted");
  }
  static_assert(!XQ_PREV || (ACT::v[0] == GR * K && ACT::x == T),
                "x_q from the previous kernel: an act_quant of x of width G K");
  constexpr int MX_TILES = !FUSED && T == 1 && GR == 1 &&
                           param_or0<ACT, 5>() == 1 && param_or0<ACT, 6>() == 1 &&
                           param_or0<ACT, 2>() == K ? K / 128 : 0;
  constexpr bool STAGE_READY = !FUSED && T == 1 && GR == 1 && K == 4096 &&
                               ACT::x == 1 && ACT::y == 1 && ACT::z > 1 &&
                               ACT::v[0] == 8 && param_or0<ACT, 8>() == 5;
  static_assert(!XQ_PREV || (MX_TILES == 0 && !STAGE_READY),
                "x_q from the previous kernel: the per-task counter wait, not the tile or stage waits");
  Fp8Job const j = fp8_job_of<SELF, PARAMS, MAP_SLOTS>(maps, tk);
  // (12.62.112, hop) buf_slots[1] = the K parts' scratch: this node's LAST K
  // part publishes its tile's bf16 sums into the exchange buffer (SELF::buf),
  // which its consumer (hc_post_combine) polls. The parts are this node's own
  // -- nothing else reads them, so they cost no dependency and no counter.
  constexpr int PARTS = slot_or<BUF_SLOTS, 1, -1>();
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
  constexpr int PQ_PARTS = slot_or<BUF_SLOTS, 0, -1>();
  static_assert(!PRODUCER_QUANT || (PQ_PARTS >= 0 && PARTS < 0));
#endif
  // (13.ar.602) T == 6: the native verify chain's wo_b publishes the same way
  // (sum_store's bits: the K parts added in part order -> bf16 -> 16-B
  // multicast per 8 columns), skipping the sum_store send node: the mailbox
  // fills at each tile epilogue instead of behind the node queue.
  static_assert(PARTS < 0 || (ROWS == 128 && GPUS == 8 && (T == 1 || T == 6) && mode == COMBINE_SLOTS &&
                             SELF::y > 1 && exchange_bytes[SELF::buf] == (size_t)GPUS * T * N * 2),
                "Hop A: B=1 TP8 split-K GEMM with a bf16 exchange buffer");
  constexpr size_t PUBOFF = PARTS >= 0 ? exchange_offset[SELF::buf] : 0;
  void *const out = g.buf[PARTS >= 0 ? PARTS : SELF::buf];
  // the loader waits for x_q (ACT counted all its tasks) after it issued the
  // weights (load_fp8_job). No CTA barrier at the start: the ring's barriers
  // order this task's loads and MMAs after the previous GEMM's on this SM (its
  // epilogue may still drain), and a task that uses the ring area as scratch
  // (sparse_attn, topk_route) ends with one after its last shared-memory
  // access. After moe_experts on this SM: fresh ring and accumulator barriers
  if (L.ring_relaid) {
    __syncthreads();
    if (threadIdx.x == 0) {
      ring_reinit(true);
    }
    L.gl = L.gi0 = L.gi1 = 0;
    L.wt = 0;
    __syncthreads();
  }
  int const warp = threadIdx.x >> 5;
  auto task = [&]() {
    int const rg =
        gemm_fp8_task<STAGE_READY, MX_TILES, XQ_PREV
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
                       , PRODUCER_QUANT
#endif
                       , ROWS
                       >(g,
                      j,
                      L.base,
                      L.tb,
#if STATIC_HOPPER
                      warp == 0   ? L.gl
                      : (warp == 1 || warp == 4) ? L.gi0
                                                  : L.gi1,
#else
                      warp == 0   ? L.gl
                      : warp == 1 ? L.gi0
                                  : L.gi1,
#endif
                      L.wt,
                      mode,
                      out,
                      N,
                      g.cnt + (SELF::counter < 0 ? 0 : SELF::counter),
                      tk.y,
                      (FUSED || XQ_PREV) ? nullptr : g.cnt + ACT::counter,
                      ACT::x * ACT::y * ACT::z,
                      WAFTER > 0 ? g.cnt + (WAFTER - 1)
                                 : nullptr,
#if defined(WOA_PRODUCER_QUANT) && WOA_PRODUCER_QUANT
                       PRODUCER_QUANT ? g.buf[PQ_PARTS] :
#endif
                       PARTS >= 0 ? g.buf[PARTS] : nullptr,
                      PARTS >= 0 ? SELF::y : 0,
                      PUBOFF STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
    if (warp == 0) { // the warps' ring counters (lane 0 runs the loops)
      L.gl = rg;
#if STATIC_HOPPER
    } else if (warp == 1 || warp == 4) {
      L.gi0 = rg;
    } else if (warp == 3 || warp == 6) {
      L.gi1 = rg;
#else
    } else if (warp == 1) {
      L.gi0 = rg;
    } else if (warp == 6) {
      L.gi1 = rg;
#endif
    }
#ifdef DSV41_SA_QPOLL_DEBUG
    if constexpr (SELF::buf == 5) {   // wq_b's q parts: the node sparse_attn polls for
      if (threadIdx.x == 0) {
        printf("[g13] enter r%d task (%d,%d,%d) sm %d out %08x\n", (int)g.rank, tk.x, tk.y, tk.z,
               (int)blockIdx.x, (unsigned)((unsigned long long)(uintptr_t)out & 0xFFFFFFFFu));
      }
    }
#endif
  };
  if constexpr (FUSED) {
    // g0 first (needs all 256 on bar 4), then overlap: warp0 issues weight TMAs
    // while other warps L2-prefetch wo_a's K-part lines; then every warp runs
    // fused_act/copy (weight TMAs stay in flight into the MMA wait).
    int const s0 = warp == 1 ? __shfl_sync(0xffffffffu, L.gi0, 0) % SMAX : 0;
    uint32_t const vote = warp == 1 && (threadIdx.x & 31) < s0;
    uint32_t g0;
    asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n"
                 "bar.red.popc.u32 %0, 4, 256, p;\n}"
                 : "=r"(g0)
                 : "r"(vote)
                 : "memory");
    if (warp == 0) {
      task(); // loader only: weight TMAs (act_cnt nullptr)
    } else if constexpr (!SHARED_FOLD) {
#if (FP8_FUSED_ACT_PF & 1)
      // Touch the first units of each K part so fused_act's poll hits L2.
      float const *const part = buf_at<float const>(g, ACT::buf);
      int const g8 = 32 * j.nst;
      for (int u = threadIdx.x; u < 32 * j.nst * T; u += 256) {
        if (!FP8_FUSED_ACT_PF_LINE || (u & 3) == 0) {
          int const t = u / g8, cg = u - t * g8;
          float const *const src = part + (size_t)t * K + j.kt0 * 128 + 8 * cg;
#pragma unroll
          for (int p = 0; p < ACT::y; p++) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(src + (size_t)p * T * K)
                         : "memory");
          }
        }
      }
#endif
    }
    asm volatile("bar.sync 6, 256;" ::: "memory");
#ifdef WS_ON
    WS_PAT(L.stage_stamps + 2, 0, threadIdx.x == 0) // wait-split: the poll for wo_a's K parts begins
#endif
    // the SM's previous GEMM job was this node's with the same columns (the
    // hand plan's second wo_b task on an SM: 148 SMs, a multiple of the 4 K
    // parts): copy its x_q instead of polling and quantizing again
    if constexpr (SHARED_FOLD) {
      static_assert(K / 256 <= SMAX, "shared fold: all down tiles fit in the ring");
      fp8_fused_act<ACT::y, K, ACT::v[2] / 2, SWIGLU_LIMIT_BITS>(
          buf_at<float const>(g, ACT::buf), j.kt0 * 128, j.nst, L.base, g0);
    } else {
      static_assert(2 * (K / SELF::y / 256) <= SMAX,
                    "fused act_quant: two jobs' stages in the ring at once");
      if (warm && fq_last[0] == L.wt - 1 && fq_last[1] == ACT::buf &&
          fq_last[2] == j.kt0) {
        fp8_fused_copy(L.base, fq_last[3], g0, j.nst);
      } else {
#if FP8_FUSED_ACT_ALL_LOADS
        fp8_fused_act<ACT::y, K, 0, 0, K / 256 / SELF::y>( // the job's stages as a constant
            buf_at<float const>(g, ACT::buf), j.kt0 * 128, j.nst, L.base, g0);
#else
        fp8_fused_act<ACT::y, K>(
            buf_at<float const>(g, ACT::buf), j.kt0 * 128, j.nst, L.base, g0);
#endif
      }
    }
#ifdef WS_ON
    { int const warp_ = threadIdx.x >> 5; WS_PAT(L.stage_stamps + 2, 16 + warp_, warp_ != 0 && (threadIdx.x & 31) == 0) } // wait-split: this warp's x_q columns made
#endif
    asm volatile("bar.sync 5, 256;" ::: "memory");
#ifdef WS_ON
    WS_PAT(L.stage_stamps + 2, 1, threadIdx.x == 0) // wait-split: every warp's x_q columns made
#endif
    if (!SHARED_FOLD && threadIdx.x == 0) {
      fq_last[0] = L.wt;
      fq_last[1] = ACT::buf;
      fq_last[2] = j.kt0;
      fq_last[3] = g0;
    }
    if (warp != 0) {
      task();
    }
    if constexpr (sizeof(BUF_SLOTS::v) / sizeof(int) > 1) {
      // the x_q tap (BUF_SLOTS {a graph tensor}: act_quant's layout, [T][K]
      // e4m3, then per 128 columns a 512-B scale chunk; what the act_quant node
      // wrote, for the checks): row block 0's tasks (one per K slice) copy
      // their stages' tiles (un-swizzled) and scale chunks from shared memory,
      // warps 0 and 7 (idle while the MMAs and the epilogue run)
      if (tk.x == 0 && (warp == 0 || warp == 7)) {
        unsigned char *const tap =
            buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 0>());
        constexpr int TC = 8 * T, KU = TC + 32; // (T = 8: 64, 96)
        for (int k = (threadIdx.x & 31) + (warp == 7 ? 32 : 0);
             k < 2 * j.nst * KU;
             k += 64) {
          int const kk = k / KU, r = k - kk * KU,
                    st = ((int)g0 + (kk >> 1)) % SMAX, at = kk & 1,
                    kb = j.kt0 + kk; // 8 T 16-B chunks of the tile, 32 lines
          uint32_t const src =
              r < TC ? L.base + st * FSTAGE + W_STAGE + at * (TW * 128) +
                           (r >> 3) * 128 +
                           (((r & 7) ^ (TW == 8 ? (r >> 3) : ((r >> 3) & 7)))
                            << 4)
                     : L.base + OFF_XSF + (2 * st + at) * FP8_XSF_B +
                           16 * (r - TC);
          unsigned char *const dst =
              r < TC
                  ? tap + (size_t)(r >> 3) * K + kb * 128 + 16 * (r & 7)
                  : tap + (size_t)T * K + (size_t)kb * SF_CHUNK + 16 * (r - TC);
          uint4 v;
          if constexpr (FP8_XSF128) {
            if (r >= TC + 8) {
              v = make_uint4(0u, 0u, 0u, 0u); // lines 8..31 are not staged
            } else {
              asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                           : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                           : "r"(src)
                           : "memory");
            }
          } else {
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(src)
                         : "memory");
          }
          *reinterpret_cast<uint4 *>(dst) = v;
        }
      }
    }
  } else {
    task();
  }
  L.wt++;
  }
}

// dynamic shared memory: the ring and the activation scale chunks after it
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_gemm_fp8_tile() {
#if STATIC_HOPPER
  return HOP_ACC_END;
#else
  return FP8_SMEM;
#endif
}

} // namespace static_mk
