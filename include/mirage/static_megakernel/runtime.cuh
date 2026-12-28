// runtime.cuh -- what every task body of the static megakernel uses:
//   1. PTX helpers: mbarrier, TMA, tcgen05 (MMA, TMEM), polls and counters in
//   global memory, the multicast store
//   2. the per-SM state: barrier addresses, shared tables, the CTA prologue and
//   TMEM allocation
//   3. the ring that streams one GEMM tile through shared memory: load_job
//   (loader warp) -> issue_job (two issuer warps) ->
//      drain_acc (four epilogue warps)
// One CTA of 256 threads per SM. Warp roles: 0 loader, 1 and 6 issuers, 2..5
// epilogue, 7 second loader (moe_experts).
//
// Parity rule: a thread may wait on an mbarrier by parity only if the barrier
// cannot be two phases ahead of the phase it waits for (otherwise the wait
// passes early or never). So a loader waits on `empty` only for its OWN stages,
// and each issuer waits on `full` for EVERY stage in order.
#pragma once
#include "config.cuh"
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// ---- C3 sass9 flags (all default OFF; env DSV41_SASS9_* =1 enables; explicit -D wins;
//  each is bit-exact, see agent_reports/sass_audit/19_sass9_ar730.md) ----
//   RT_HOIST:      hoist the invariant __shared__ Rt barrier bases (full0/empty0/
//                  acc_full0/acc_empty0) into registers at the top of the ring
//                  helpers, so the "memory"-clobbered mbarrier asm no longer
//                  forces an LDS of the same shared word on every stage wait/arrive
//   RT_HOIST_FP8:  the same hoist for gemm_fp8_tile's loader/issuer/drain helpers
//   RT_HOIST_MOE:  the same hoist for swiglu_moe_experts' loaders/issuers/epilogue
//   HC_COEF_SLIM:  hc_coef_task: forward the warp-0 coefficient through a register
//                  instead of the shared coef_s write/read (and drop its barrier)
//   IS_POLL_PEND:  indexer_score weights_proj K-part polls: pending bitmask instead
//                  of bool ok[WP] (no PRMT/SEL byte packing, no local spills)
#ifndef SASS9_RT_HOIST
#define SASS9_RT_HOIST 0
#endif
#ifndef SASS9_RT_HOIST_FP8
#define SASS9_RT_HOIST_FP8 0
#endif
#ifndef SASS9_RT_HOIST_MOE
#define SASS9_RT_HOIST_MOE 0
#endif
#ifndef SASS9_HC_COEF_SLIM
#define SASS9_HC_COEF_SLIM 0
#endif
#ifndef SASS9_IS_POLL_PEND
#define SASS9_IS_POLL_PEND 0
#endif
#if SASS9_RT_HOIST
#define S9RT_FULL0 s9_rt_full0
#define S9RT_EMPTY0 s9_rt_empty0
#define S9RT_AFULL0 s9_rt_afull0
#define S9RT_AEMPTY0 s9_rt_aempty0
#else
#define S9RT_FULL0 rt.full0
#define S9RT_EMPTY0 rt.empty0
#define S9RT_AFULL0 rt.acc_full0
#define S9RT_AEMPTY0 rt.acc_empty0
#endif

// (SWIGLU_W13_MT4_TMA1, default OFF) w13 mt4 single-box TMA view; the MoE
// builders add -DSWIGLU_W13_MT4_TMA1=1 when DSV41_SWIGLU_W13_MT4_TMA1=1.
#ifndef SWIGLU_W13_MT4_TMA1
#define SWIGLU_W13_MT4_TMA1 0
#endif
// (SWIGLU_W2_TAIL_TMA1, default OFF) derived UINT8 view of the W2 residual K
// tile; the MoE builders add -DSWIGLU_W2_TAIL_TMA1=1 when
// DSV41_SWIGLU_W2_TAIL_TMA1=1.
#ifndef SWIGLU_W2_TAIL_TMA1
#define SWIGLU_W2_TAIL_TMA1 0
#endif

namespace static_mk {

// (13.ar.50) measurement only: the bf16 tile GEMM's weight L2 policy. 0 (default) EVICT_FIRST, 1 EVICT_LAST,
// 2 the normal policy. See the call site for why this node is the one worth asking about.
#ifndef STATIC_BF16_W_HINT
#define STATIC_BF16_W_HINT 0
#endif
// (ar722 SASS audit combo; default ON via the builders env injection, explicit
// env 0 or -D<FLAG>=0 disables; headers default 0 so a bare build keeps the
// baseline source path). See agent_reports/sass_audit/05_impl_pos_sass_combo.md.
//   FRONT_CPSF_ELECT: swiglu front x_q-scale copy (40 cp_sf) issued warp-wide
//                     with issuer_lane<true>(); ring_reinit split/hoisted
//   GATE_WARP_ISSUE:  gemm_tile + gemm_fp8_tile issue/load paths warp-wide
//                     with issuer_lane<true>()
//   LOADER_ELECT:     warp-wide elect TMA issue in swiglu loaders
#ifndef FRONT_CPSF_ELECT
#define FRONT_CPSF_ELECT 0
#endif
#ifndef GATE_WARP_ISSUE
#define GATE_WARP_ISSUE 0
#endif
#ifndef LOADER_ELECT
#define LOADER_ELECT 0
#endif
// (ar724 C01 SASS3; default 0, StaticMoE injects -D<FLAG>=1 via DSV41_SASS3_*,
// explicit -D wins).
//   FRONT_CP_SF_DESC: swiglu front cp_sf loop builds one mkdesc_sf descriptor
//                     and increments its low gdesc field by 32 (512 B >> 4)
//                     per chunk instead of recomputing address/shift/mask per
//                     of the KT_LAT chunks (same TMEM columns and descriptors;
//                     shared addresses stay < 256 KiB so no 14-bit field wrap)
//   FRONT_PREFETCH_EARLY: issue the front's prefetch.tensormap hints before
//                     the x_q counter wait (hint-only; same TMA/order)
#ifndef FRONT_CP_SF_DESC
#define FRONT_CP_SF_DESC 0
#endif
#ifndef FRONT_PREFETCH_EARLY
#define FRONT_PREFETCH_EARLY 0
#endif

// ---------------- 1. PTX helpers ----------------
__device__ __forceinline__ uint32_t su32(void const *p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

// mbarrier
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n));
}
// A barrier must be invalidated before it is initialized again: ring_reinit
// makes the ring's barriers fresh inside a running kernel, where cta_prologue
// has already initialized them. compute-sanitizer (synccheck) reports the
// re-init without this as "Already initialized. Invalidate before reinitializing",
// after which the barrier's phase is undefined and a later arrival traps.
__device__ __forceinline__ void mbar_inval(uint32_t a) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t tx) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx)
      : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, int ph) {
#ifdef DSV41_MBAR_DEBUG
  // A bounded report: the CTA says which barrier it never sees arrive (gridDim names the node: 32 = wq_b).
  for (long long n = 0;; n++) {
    uint32_t done;
    asm volatile(
        "{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}"
        : "=r"(done)
        : "r"(a), "r"(ph)
        : "memory");
    if (done) {
      return;
    }
    if (n == 20000000) {
      printf("[mbar] grid %u blk %u warp %u tid %u: never sees %08x ph %d\n", (unsigned)gridDim.x,
             (unsigned)blockIdx.x, (unsigned)(threadIdx.x >> 5), (unsigned)threadIdx.x, a, ph);
    }
  }
#else
  asm volatile("{\n.reg .pred P;\nW:\nmbarrier.try_wait.parity.shared::cta.b64 "
               "P, [%0], %1;\n@P bra D;\nbra W;\nD:\n}" ::"r"(a),
               "r"(ph)
               : "memory");
#endif
}

// a contiguous global range (16-B aligned, bytes a multiple of 16) into shared
// memory, completing on mbarrier mb
__device__ __forceinline__ void
    bulk_g2s(uint32_t sm, void const *src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];" ::"r"(sm),
               "l"((uint64_t)src),
               "r"(bytes),
               "r"(mb)
               : "memory");
}

// TMA: a 3-D / 2-D box from global memory into shared memory, completing on
// mbarrier mb
__device__ __forceinline__ void tma3(void const *d,
                                     uint32_t mb,
                                     uint32_t sm,
                                     int c0,
                                     int c1,
                                     int c2,
                                     uint64_t hint) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::"
               "complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(sm),
               "l"((uint64_t)d),
               "r"(mb),
               "r"(c0),
               "r"(c1),
               "r"(c2),
               "l"(hint)
               : "memory");
}
__device__ __forceinline__ void tma2(
    void const *d, uint32_t mb, uint32_t sm, int c0, int c1, uint64_t hint) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
               "complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(sm),
               "l"((uint64_t)d),
               "r"(mb),
               "r"(c0),
               "r"(c1),
               "l"(hint)
               : "memory");
}

__device__ __forceinline__ void tma4(void const *d,
                                     uint32_t mb,
                                     uint32_t sm,
                                     int c0,
                                     int c1,
                                     int c2,
                                     int c3,
                                     uint64_t hint) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::"
               "complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(sm),
               "l"((uint64_t)d), "r"(mb), "r"(c0), "r"(c1), "r"(c2),
               "r"(c3), "l"(hint) : "memory");
}

// tcgen05: shared-memory matrix descriptors, MMA, commit, fences, TMEM load
__device__ __forceinline__ uint64_t denc(uint64_t x) {
  return (x & 0x3FFFFULL) >> 4ULL;
}
__device__ __forceinline__ uint64_t
    mkdesc(uint32_t a) { // 128-B swizzled K-major tile, 1024-B stride
  return denc(a) | (denc(1024) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
}
__device__ __forceinline__ uint64_t mkdesc_sf(uint32_t a) {
  return denc(a) | (denc(128) << 32ULL) | (1ULL << 46ULL);
} // scale chunk
__device__ __forceinline__ uint32_t idesc_mx(uint32_t base, uint32_t sf) {
  return base | (sf << 4) | (sf << 29);
} // scale id sf of 0..3 (base: IDESC_MX, IDESC_MX_E4M3)
__device__ __forceinline__ uint32_t idesc_mx(uint32_t sf) {
  return idesc_mx(IDESC_MX, sf);
}
__device__ __forceinline__ void
    cp_sf(uint32_t tcol,
          uint32_t smem) { // one 512-B scale chunk shared memory -> TMEM
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tcol),
               "l"(mkdesc_sf(smem))
               : "memory");
}
#if FRONT_CP_SF_DESC
// (ar724 FRONT_CP_SF_DESC) issue one scale chunk with a precomputed descriptor;
// consecutive 512-B chunks differ by 32 in the low gdesc field (>>> 4).
__device__ __forceinline__ void cp_sf_desc(uint32_t tcol, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tcol),
               "l"(desc)
               : "memory");
}
#endif
template <int ROWS = 128> // the tile's weight rows = the MMA's M (128 or 64)
__device__ __forceinline__ void
    mma_bf16(uint32_t d,
             uint64_t a,
             uint64_t b,
             uint32_t en) { // en = 0: overwrite d, 1: add
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %4, "
      "0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}" ::"r"(d),
      "l"(a),
      "l"(b),
      "r"(idesc_bf16(ROWS)),
      "r"(en));
}
__device__ __forceinline__ void mma_mx(uint32_t d,
                                       uint64_t a,
                                       uint64_t b,
                                       uint32_t idesc,
                                       uint32_t en,
                                       uint32_t sfa,
                                       uint32_t sfb) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, "
               "%2, %3, [%5], [%6], p;\n}" ::"r"(d),
               "l"(a),
               "l"(b),
               "r"(idesc),
               "r"(en),
               "r"(sfa),
               "r"(sfb));
}
// The FP8 x FP8 MMAs (e4m3 operands) of scale_promotion.cuh use the constant
// UE8M0 1 scales (mma_mx; the fp32 scales go in the epilogue). T = 64 runs
// them unscaled (mma_f8, kind::f8f6f4: the same products and sums): no scale
// chunk in TMEM, the accumulator ticks take all 512 columns (config.cuh
// ACC_STAGES)
constexpr bool F8_UNSCALED = T == 64;
constexpr uint32_t IDESC_F8 = (1u << 4) | ((TW / 8u) << 17) |
                              ((128u / 16u) << 24); // kind::f8f6f4: e4m3 x
                                                    // e4m3 -> fp32, M128 N = TW
__device__ __forceinline__ void
    mma_f8(uint32_t d, uint64_t a, uint64_t b, uint32_t en) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, "
               "p;\n}" ::"r"(d),
               "l"(a),
               "l"(b),
               "r"(IDESC_F8),
               "r"(en));
}
__device__ __forceinline__ void
    tc_commit(uint32_t mb) { // mb gets one arrival when this thread's MMAs so
                             // far are done
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::"
               "cluster.b64 [%0];" ::"r"(mb)
               : "memory");
}
__device__ __forceinline__ void fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
// T fp32 columns of this thread's TMEM lane (the accumulator columns of one
// (tick, issuer): runtime.cuh issue_job)
template <int N>
__device__ __forceinline__ void tmem_ld_cols(uint32_t addr, float *v);
template <>
__device__ __forceinline__ void tmem_ld_cols<16>(uint32_t addr, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]),
                 "=f"(v[1]),
                 "=f"(v[2]),
                 "=f"(v[3]),
                 "=f"(v[4]),
                 "=f"(v[5]),
                 "=f"(v[6]),
                 "=f"(v[7]),
                 "=f"(v[8]),
                 "=f"(v[9]),
                 "=f"(v[10]),
                 "=f"(v[11]),
                 "=f"(v[12]),
                 "=f"(v[13]),
                 "=f"(v[14]),
                 "=f"(v[15])
               : "r"(addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void
    tmem_ld8(uint32_t addr,
             float *v) { // 8 fp32 columns of this thread's TMEM lane
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=f"(v[0]),
        "=f"(v[1]),
        "=f"(v[2]),
        "=f"(v[3]),
        "=f"(v[4]),
        "=f"(v[5]),
        "=f"(v[6]),
        "=f"(v[7])
      : "r"(addr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
template <>
__device__ __forceinline__ void tmem_ld_cols<8>(uint32_t addr, float *v) {
  tmem_ld8(addr, v);
}
// one fp32 column of this thread's TMEM lane, without the wait: a batch of
// these, then tmem_wait_keep8 on each 8 of the values (the wait takes them as
// operands, so no use of a value moves above it)
__device__ __forceinline__ float tmem_ld1(uint32_t addr) {
  float v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
               : "=f"(v)
               : "r"(addr));
  return v;
}
__device__ __forceinline__ void tmem_keep8(float *v) {
  asm volatile("tcgen05.wait::ld.sync.aligned;"
               : "+f"(v[0]),
                 "+f"(v[1]),
                 "+f"(v[2]),
                 "+f"(v[3]),
                 "+f"(v[4]),
                 "+f"(v[5]),
                 "+f"(v[6]),
                 "+f"(v[7])
               :
               : "memory");
}
__device__ __forceinline__ void tmem_wait_keep8(float (&v)[8]) {
  tmem_keep8(v);
}
// N fp32 columns (N = 8, 16, 32, 64) of this thread's TMEM lane without the
// wait (x8 / x16 loads): a batch of these (several accumulators), then
// tmem_keep_cols on each: one wait for the whole batch instead of one per
// x16 load (the later keeps only pin their values below it)
template <int N>
__device__ __forceinline__ void tmem_ld_cols_nw(uint32_t addr, float *v);
template <>
__device__ __forceinline__ void tmem_ld_cols_nw<8>(uint32_t addr, float *v) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=f"(v[0]),
        "=f"(v[1]),
        "=f"(v[2]),
        "=f"(v[3]),
        "=f"(v[4]),
        "=f"(v[5]),
        "=f"(v[6]),
        "=f"(v[7])
      : "r"(addr));
}
template <>
__device__ __forceinline__ void tmem_ld_cols_nw<16>(uint32_t addr, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]),
                 "=f"(v[1]),
                 "=f"(v[2]),
                 "=f"(v[3]),
                 "=f"(v[4]),
                 "=f"(v[5]),
                 "=f"(v[6]),
                 "=f"(v[7]),
                 "=f"(v[8]),
                 "=f"(v[9]),
                 "=f"(v[10]),
                 "=f"(v[11]),
                 "=f"(v[12]),
                 "=f"(v[13]),
                 "=f"(v[14]),
                 "=f"(v[15])
               : "r"(addr));
}
template <>
__device__ __forceinline__ void tmem_ld_cols_nw<32>(uint32_t addr, float *v) {
  tmem_ld_cols_nw<16>(addr, v);
  tmem_ld_cols_nw<16>(addr + 16, v + 16);
}
template <>
__device__ __forceinline__ void tmem_ld_cols_nw<64>(uint32_t addr, float *v) {
  tmem_ld_cols_nw<32>(addr, v);
  tmem_ld_cols_nw<32>(addr + 32, v + 32);
}
template <int N>
__device__ __forceinline__ void tmem_keep_cols(float *v) {
#pragma unroll
  for (int i = 0; i < N; i += 8) {
    tmem_keep8(v + i);
  }
}
// both x16 loads before one wait
template <>
__device__ __forceinline__ void tmem_ld_cols<32>(uint32_t addr, float *v) {
  tmem_ld_cols_nw<32>(addr, v);
  tmem_keep_cols<32>(v);
}
template <>
__device__ __forceinline__ void tmem_ld_cols<64>(uint32_t addr, float *v) {
  tmem_ld_cols_nw<64>(addr, v);
  tmem_keep_cols<64>(v);
}

// math
// SiTU of gate g and up u: 4 tanh(g / 4) sigmoid(g) x 25 tanh(u / 25) (the
// activation of the shared and the routed experts)
__device__ __forceinline__ float situ(float g, float u) {
  return 4.0f * tanhf(g * 0.25f) * (1.0f / (1.0f + __expf(-g))) *
         (25.0f * tanhf(u * 0.04f));
}
__device__ __forceinline__ float tanh_fast(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float
    situ2(float g,
          float u) { // situ with the fast tanh and divide (moe_experts)
  return 4.0f * tanh_fast(g * 0.25f) * __fdividef(1.0f, 1.0f + __expf(-g)) *
         (25.0f * tanh_fast(u * 0.04f));
}
// Compute SiLU(gate) * up with fast exp and division.
// scaled_moe_experts and silu_and_mul use this function.
__device__ __forceinline__ float silu2(float g, float u) {
  return g * __fdividef(1.0f, 1.0f + __expf(-g)) * u;
}
// silu2 with GLM-5.3-Flash's swiglu_limit: gate clamped to at most the limit,
// up to [-limit, limit] first. LIMIT_BITS: the limit's fp32 bits (0: none)
template <int LIMIT_BITS>
__device__ __forceinline__ float silu2_limit(float g, float u) {
  if constexpr (LIMIT_BITS != 0) {
    float const lim = __int_as_float(LIMIT_BITS);
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
  }
  return silu2(g, u);
}
__device__ __forceinline__ uint8_t cvt_e4m3_nv(
    float
        v) { // cvt_e4m3 without `volatile`: the compiler may interleave tokens
  uint16_t p;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p) : "f"(0.0f), "f"(v));
  return (uint8_t)(p & 0xFF);
}
// ceil(log2(x)) of a positive normal x from its bits (log2f + ceilf may round x
// just above 2^k down to k)
__device__ __forceinline__ int ceil_log2_bits(float x) {
  uint32_t const b = __float_as_uint(x);
  return (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
}
// x / s from r, the correctly rounded 1 / s: q + r (x - q s), the remainder
// exact by the FMA, is the correctly rounded quotient (Markstein), in a few
// instructions (__fdiv_rn per value made the T = 64 quantization loops
// issue-bound)
__device__ __forceinline__ float gq_div(float x, float s, float r) {
  float const q = __fmul_rn(x, r);
  return __fmaf_rn(r, __fmaf_rn(-q, s, x), q);
}
__device__ __forceinline__ uint8_t cvt_e4m3(float v) {
  uint16_t p;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
               : "=h"(p)
               : "f"(0.0f), "f"(v));
  return (uint8_t)(p & 0xFF);
}

// counters in global memory
__device__ __forceinline__ void
    cnt_add(uint32_t *c, uint32_t v) { // release: this thread's writes before
                                       // are visible to a cnt_wait
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(c), "r"(v)
               : "memory");
}
// relaxed +1 returning the old value, as one ATOMG; LANE 0 ONLY. An add on an
// address the compiler can prove warp-uniform (atomicAdd, atom.add or atom.inc
// in inline PTX) is compiled warp-aggregated (VOTEU / FLO / POPC / ATOMG /
// SHFL.IDX), and the SHFL waits for the atomic's result right away, a full
// round trip. Here the address is c + 4 laneid (= c on lane 0), not provably
// uniform, so the result is waited for only where it is used.
__device__ __forceinline__ uint32_t atom_inc_lane0(uint32_t *c) {
  uint32_t old;
  asm volatile("{ .reg .u32 l; .reg .u64 a; mov.u32 l, %%laneid; mad.wide.u32 "
               "a, l, 4, %1; atom.relaxed.gpu.global.add.u32 %0, [a], 1; }"
               : "=r"(old)
               : "l"(c)
               : "memory");
  return old;
}
__device__ __forceinline__ uint32_t cnt_ld(uint32_t const *c) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(c)
               : "memory");
  return v;
}
// relaxed spin load: lowered to LDG.E.STRONG.GPU without the per-round CCTL.IVALL of
// ld.acquire.gpu; the wait loops below take one acquire load after the target is seen
// (and every shard word's acquire in cnt_wait_shards), preserving release/acquire order.
__device__ __forceinline__ uint32_t cnt_ld_relaxed(uint32_t const *c) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(c));
  return v;
}
// the pause between a poll's rounds (0: spin): STATIC_CNT_POLL_NS a counter's
// (cnt_wait), STATIC_POLL_NS a polled buffer's (data-as-flag); a layer may
// set them (StaticMegakernel.poll_ns)
#ifndef STATIC_CNT_POLL_NS
#define STATIC_CNT_POLL_NS 200
#endif
#ifndef STATIC_POLL_NS
#define STATIC_POLL_NS 64
#endif
__device__ __forceinline__ void poll_pause(int ns) {
  if (ns > 0) {
    __nanosleep(ns);
  }
}
__device__ __forceinline__ void cnt_wait(uint32_t const *c, uint32_t target) {
  if (cnt_ld(c) >= target) {
    return;                       // already published: one acquire (fast path, as before)
  }
  while (cnt_ld_relaxed(c) < target) {
    poll_pause(STATIC_CNT_POLL_NS);
  }
  (void)cnt_ld(c);                // one acquire at exit: synchronizes with the releases
}
// (IS_SHARDS) the same wait over S words: chunk c of `chunks` adds to word c % S, so word s has (chunks - s + S - 1) / S
// arrivals. Every word is acquired, not just the one that is slowest: an acquire on word s synchronises only with the
// releases to word s, and the reader needs the stores of all of them. The S loads are issued before the first compare so
// they pipeline; one round costs ~S x the line's latency, paid once, against a drain of ~chunks x 93 ns.
template <int S>
__device__ __forceinline__ void cnt_wait_shards(uint32_t const *c, uint32_t chunks) {
  if constexpr (S == 1) {
    cnt_wait(c, chunks);
  } else {
    uint32_t tgt[S];
#pragma unroll
    for (int s = 0; s < S; s++) {
      tgt[s] = uint32_t(chunks) > uint32_t(s) ? (chunks - s + S - 1) / S : 0u;
    }
    uint32_t v[S];
    bool done = true;
#pragma unroll
    for (int s = 0; s < S; s++) {
      v[s] = cnt_ld(c + s);
    }
#pragma unroll
    for (int s = 0; s < S; s++) {
      done &= v[s] >= tgt[s];
    }
    if (done) {
      return;                     // fast path: the S acquires above cover every word
    }
    do {
      poll_pause(STATIC_CNT_POLL_NS);
#pragma unroll
      for (int s = 0; s < S; s++) {
        v[s] = cnt_ld_relaxed(c + s);
      }
      done = true;
#pragma unroll
      for (int s = 0; s < S; s++) {
        done &= v[s] >= tgt[s];
      }
    } while (!done);
#pragma unroll
    for (int s = 0; s < S; s++) {
      (void)cnt_ld(c + s);        // acquire every shard once at exit (per-word sync)
    }
  }
}
// sums several SMs add into (shared gate_up's K parts, gemm_tile.cuh): int64
// fixed point, scale 2^40 (step 9e-13, range +-8.4e6). Integer adds give the
// same sum in any order, so the result is the same every launch (fp32 atomics:
// the arrival order changes the last bits, and through the layers the generated
// tokens)
__device__ __forceinline__ void red_add_fx(unsigned long long *p, float v) {
  long long const q = __float2ll_rn(v * 0x1p40f);
  asm volatile("red.global.add.u64 [%0], %1;" ::"l"(p),
               "l"((unsigned long long)q)
               : "memory");
}
// int64 -> fp32 rounds once, the power-of-2 scale is exact; no fp64 (much
// slower on this GPU)
__device__ __forceinline__ float fx_to_float(unsigned long long q) {
  return __ll2float_rn((long long)q) * 0x1p-40f;
}
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Hand-off by the data itself: a buffer is filled with 0xFF bytes before the
// launch; the value 0xFFFFFFFF never occurs in the data (e4m3 satfinite never
// gives 0xFF, UE8M0 scales are <= 254, arithmetic NaNs are 0x7F..), so a
// consumer re-loads until its words are not all-ones -- no flag, no fence.
__device__ __forceinline__ float4 ldf4_relaxed(float const *p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ uint4 ld16_relaxed(unsigned char const *p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
// the same loads without the memory clobber: still re-executed every iteration,
// but several can be in flight at once (with the clobber the loads go one round
// trip at a time)
__device__ __forceinline__ float4 ldf4_poll(float const *p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ld16_poll(unsigned char const *p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 poll16(
    unsigned char const *p) { // re-load until the 16 bytes are not all-ones
  for (;;) {
    uint4 const v = ld16_relaxed(p);
    if ((v.x & v.y & v.z & v.w) != 0xFFFFFFFFu) {
      return v;
    }
    poll_pause(STATIC_POLL_NS);
  }
}
__device__ __forceinline__ bool validf(float v) {
  return __float_as_uint(v) != 0xFFFFFFFFu;
} // fp32 written by one 4-B store
__device__ __forceinline__ void rearm16(
    void const
        *p) { // REARM: 0xFF back into 16 polled bytes, for the next launch
  *reinterpret_cast<uint4 *>(const_cast<void *>(p)) =
      make_uint4(~0u, ~0u, ~0u, ~0u);
}
// (DSV41_VALIDF4_UMAX, default off) validf4 tests the four 32-bit words against
// 0xFFFFFFFF.  Since 0xFFFFFFFF is the maximum uint32, "no word is 0xFFFFFFFF"
// is exactly "the unsigned maximum of the four words is not 0xFFFFFFFF": two
// or three VIMNMX(.U32) (ptxas fuses the tree into VIMNMX3) + one ISETP replace
// the four ISETPs and their predicate chain, and ptxas can combine several
// validf4 checks in one poll iteration into one max tree.  Bit-exact over every
// 32-bit pattern (max == 0xFFFFFFFF iff some element == 0xFFFFFFFF).
#ifndef DSV41_VALIDF4_UMAX
#define DSV41_VALIDF4_UMAX 1
#endif
__device__ __forceinline__ bool validf4(float4 const &v) {
#if DSV41_VALIDF4_UMAX
  uint32_t const a = __float_as_uint(v.x), b = __float_as_uint(v.y),
                 c = __float_as_uint(v.z), d = __float_as_uint(v.w);
  return max(max(a, b), max(c, d)) != 0xFFFFFFFFu;
#else
  return validf(v.x) && validf(v.y) && validf(v.z) && validf(v.w);
#endif
}
__device__ __forceinline__ bool valid16(uint4 const &v) {
  return (v.x & v.y & v.z & v.w) != 0xFFFFFFFFu;
} // written by one 16-B store
__device__ __forceinline__ bool
    valid16w(uint4 const &v) { // every 4-B word written
#if DSV41_VALIDF4_UMAX
  return max(max(v.x, v.y), max(v.z, v.w)) != 0xFFFFFFFFu;
#else
  return v.x != 0xFFFFFFFFu && v.y != 0xFFFFFFFFu && v.z != 0xFFFFFFFFu &&
         v.w != 0xFFFFFFFFu;
#endif
}

// store 16 bytes at offset `off` of the exchange region of EVERY GPU (multicast
// address mc), or of the local copy rv with one GPU
__device__ __forceinline__ void
    push16_mc(unsigned char *mc, unsigned char *rv, size_t off, uint4 v) {
  if constexpr (GPUS > 1) { // multimem.st exists only for .f32 vectors
    asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(
                     mc + off),
                 "f"(__uint_as_float(v.x)),
                 "f"(__uint_as_float(v.y)),
                 "f"(__uint_as_float(v.z)),
                 "f"(__uint_as_float(v.w))
                 : "memory");
  } else {
    *reinterpret_cast<uint4 *>(rv + off) = v;
  }
}

// ---------------- 2. per-SM state ----------------
// shared-memory addresses of the mbarriers (each 8 B, in `bars`)
struct Rt {
  char *smp;       // generic pointer to the 1024-aligned dynamic shared memory
  uint32_t full0;  // [SMAX] ring stage loaded (count 1 + TMA bytes)
  uint32_t empty0; // [SMAX] ring stage free again (count 2: both issuers)
  uint32_t acc_full0;  // [4] TMEM accumulator stage complete (count 2: both
                       // issuers commit)
  uint32_t acc_empty0; // [4] accumulator stage drained (count 128: the epilogue
                       // threads)
  uint32_t misc0;  // [4] moe_experts' phase switch: z scale chunks loaded ([0])
                   // and copied to TMEM ([2])
  uint32_t qfull0; // [W2QD] moe_experts work-queue entry published (issuers /
                   // epilogue copy)
  uint32_t qempty0;   // [W2QD] entry retired by the epilogue (count 128)
  uint32_t qfull7_0;  // [W2QD] entry published (warp 7's copy)
  uint32_t qempty7_0; // [W2QD] warp 7 has read the entry
};
__shared__ Rt rt;
__shared__ __align__(8) uint64_t bars[2 * SMAX + 8 + 4 + 4 * W2QD];
__shared__ int w2q[W2QD][3];  // moe_experts work-queue entries (QueueEntry
                              // fields) for the issuers and the epilogue
__shared__ int w2q7[W2QD][3]; // the same entries, warp 7's copy
__shared__ uint32_t tmem_slot;
__shared__ int s_ints[64]; // [1] the number of live experts; [16..23] per-warp
                           // counts of build_table
__device__ __forceinline__ char *rt_sm() {
  return rt.smp;
}

// barrier addresses and init. Call from all 256 threads.
#ifndef CTAPRO_HOIST
// Hoist barrier bases into registers across cta_prologue's init loops; same
// mbarriers, order and counts. Default off until measured and gated.
#define CTAPRO_HOIST 1
#endif
__device__ __forceinline__ void cta_prologue(char *sm) {
  if (threadIdx.x == 0) {
    int b = 0;
    auto take = [&](int n) {
      uint32_t const a = su32(&bars[b]);
      b += n;
      return a;
    };
    rt.smp = sm;
#if CTAPRO_HOIST
    uint32_t const full0 = take(SMAX), empty0 = take(SMAX);
    uint32_t const acc_full0 = take(4), acc_empty0 = take(4);
    uint32_t const misc0 = take(4);
    uint32_t const qfull0 = take(W2QD), qempty0 = take(W2QD);
    uint32_t const qfull7_0 = take(W2QD), qempty7_0 = take(W2QD);
    rt.full0 = full0;
    rt.empty0 = empty0;
    rt.acc_full0 = acc_full0;
    rt.acc_empty0 = acc_empty0;
    rt.misc0 = misc0;
    rt.qfull0 = qfull0;
    rt.qempty0 = qempty0;
    rt.qfull7_0 = qfull7_0;
    rt.qempty7_0 = qempty7_0;
    for (int s = 0; s < SMAX; s++) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 2);
    }
    for (int s = 0; s < 4; s++) {
      mbar_init(acc_full0 + 8 * s, 2);
      mbar_init(acc_empty0 + 8 * s, 128);
    }
    for (int s = 0; s < 4; s++) {
      mbar_init(misc0 + 8 * s, 1);
    }
    for (int s = 0; s < W2QD; s++) {
      mbar_init(qfull0 + 8 * s, 1);
      mbar_init(qempty0 + 8 * s, 128);
      mbar_init(qfull7_0 + 8 * s, 1);
      mbar_init(qempty7_0 + 8 * s, 1);
    }
#else
    rt.full0 = take(SMAX);
    rt.empty0 = take(SMAX);
    rt.acc_full0 = take(4);
    rt.acc_empty0 = take(4);
    rt.misc0 = take(4);
    rt.qfull0 = take(W2QD);
    rt.qempty0 = take(W2QD);
    rt.qfull7_0 = take(W2QD);
    rt.qempty7_0 = take(W2QD);
    for (int s = 0; s < SMAX; s++) {
      mbar_init(rt.full0 + 8 * s, 1);
      mbar_init(rt.empty0 + 8 * s, 2);
    }
    for (int s = 0; s < 4; s++) {
      mbar_init(rt.acc_full0 + 8 * s, 2);
      mbar_init(rt.acc_empty0 + 8 * s, 128);
    }
    for (int s = 0; s < 4; s++) {
      mbar_init(rt.misc0 + 8 * s, 1);
    }
    for (int s = 0; s < W2QD; s++) {
      mbar_init(rt.qfull0 + 8 * s, 1);
      mbar_init(rt.qempty0 + 8 * s, 128);
      mbar_init(rt.qfull7_0 + 8 * s, 1);
      mbar_init(rt.qempty7_0 + 8 * s, 1);
    }
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
}
// warp 1 allocates 512 TMEM columns; every thread reads the base after the
// __syncthreads
__device__ __forceinline__ uint32_t tmem_alloc_512() {
  if ((threadIdx.x >> 5) == 1) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::
            "r"(su32(&tmem_slot)),
        "r"(512));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  __syncthreads();
  return tmem_slot;
}
__device__ __forceinline__ void tmem_dealloc_512(uint32_t tb) {
  if ((threadIdx.x >> 5) == 1) {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tb),
        "r"(512));
  }
}
// fresh ring (and accumulator) barriers between parts whose stage counts differ
// (the phase switch, shared down, a polled gemm_tile); the caller resets its
// stage counters
__device__ __forceinline__ void ring_reinit(bool acc_too, int full_arrivals = 1) {
#if FRONT_CPSF_ELECT
  // (ar722) hoist the barrier bases out of the loops and keep all invalidations
  // before the inits (each barrier still invalidated before its own init; the
  // barriers are independent). Same barriers, counts and closing proxy fence.
  uint32_t const f0 = rt.full0, e0 = rt.empty0;
  for (int st = 0; st < SMAX; st++) {
    mbar_inval(f0 + 8 * st);
  }
  for (int st = 0; st < SMAX; st++) {
    mbar_init(f0 + 8 * st, full_arrivals);
  }
  for (int st = 0; st < SMAX; st++) {
    mbar_inval(e0 + 8 * st);
  }
  for (int st = 0; st < SMAX; st++) {
    mbar_init(e0 + 8 * st, 2);
  }
  if (acc_too) {
    uint32_t const af0 = rt.acc_full0, ae0 = rt.acc_empty0;
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_inval(af0 + 8 * s_);
    }
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_init(af0 + 8 * s_, 2);
    }
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_inval(ae0 + 8 * s_);
    }
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_init(ae0 + 8 * s_, 128);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#else
  for (int st = 0; st < SMAX; st++) {
    mbar_inval(rt.full0 + 8 * st);
    mbar_init(rt.full0 + 8 * st, full_arrivals);
    mbar_inval(rt.empty0 + 8 * st);
    mbar_init(rt.empty0 + 8 * st, 2);
  }
  if (acc_too) {
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_inval(rt.acc_full0 + 8 * s_);
      mbar_init(rt.acc_full0 + 8 * s_, 2);
      mbar_inval(rt.acc_empty0 + 8 * s_);
      mbar_init(rt.acc_empty0 + 8 * s_, 128);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

// Warp-wide MMA issue (moe_experts, WARP = true): the issuer loop runs on all
// 32 lanes with the same values, and one elected lane issues each tcgen05 /
// mbarrier operation, so the compiler can keep the operands in uniform
// registers. WARP = false: lane 0 alone runs the loop (the caller's `if (lane
// == 0)`) and issues every operation itself.
template <bool WARP>
__device__ __forceinline__ bool issuer_lane() {
  if constexpr (!WARP) {
    return true;
  } else {
    __syncwarp();
    uint32_t p;
    asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.u32 %0, "
                 "1, 0, P;\n}"
                 : "=r"(p));
    return p != 0;
  }
}
template <bool WARP>
__device__ __forceinline__ int
    warp_same(int v) { // lane 0's value in every lane (WARP), so the compiler
                       // knows it is uniform
  if constexpr (!WARP) {
    return v;
  } else {
    return __shfl_sync(0xffffffffu, v, 0);
  }
}

// ---------------- 3. the ring ----------------
// Timing build only (the generated layer.cu defines STATIC_TIMING_BUILD):
// load_job / issue_job / gemm_tile_task take one more argument, a pointer where
// a GEMM task's stage stamps go; without it these functions are exactly the
// normal build's.
#ifdef STATIC_TIMING_BUILD
#define STAGE_STAMP_PARAM , unsigned long long *stamp = nullptr
#define STAGE_STAMP(cond)                                                      \
  if (stamp && (cond))                                                         \
    *stamp = gtime();
#define STAGE_STAMP_AT(i)                                                      \
  if (stamp) {                                                                 \
    asm volatile("" ::: "memory"); /* (13.ar.120) keep plain loads on their side */ \
    stamp[i] = gtime();                                                        \
  }
#define STAGE_STAMP_ARG(p) , (p)
// thread 0 stamps, then its warp re-converges: without the __syncwarp the
// compiler may branch thread 0 past the next check and leave warp 0 split, and
// the warp's shuffles after it take the slow path (a WARPSYNC.COLLECTIVE each:
// hc_post_mix's 125, +17 us in the timing build only)
#define STAGE_STAMP_T0(i)                                                      \
  if (threadIdx.x == 0) {                                                      \
    STAGE_STAMP_AT(i)                                                          \
  }                                                                            \
  __syncwarp();
#else
#define STAGE_STAMP_PARAM
#define STAGE_STAMP(cond)
#define STAGE_STAMP_AT(i)
#define STAGE_STAMP_ARG(p)
#define STAGE_STAMP_T0(i)
#endif
// (wait-split measurement, default off) STATIC_WAIT_SPLIT: only a timing build (STATIC_TIMING_BUILD) whose
// generated layer.cu defines STATIC_WAIT_SPLIT has WS_ON. The per-task stamp area then carries STATIC_WS_SLOTS
// more slots after the two stage stamps (python/mirage/mpk/static_schedule.py TIME_SLOTS; the area starts 2 slots
// after KernelLocals::stage_stamps), zeroed at the task's start by thread 0. A task's roles write their own
// marks: WS_AT(i, cond) / WS_SET(i, cond, v): the threads with cond write gtime() / a value into slot i.
// Functions take the area through WS_PARAM / WS_ARG(p) (nothing without WS_ON).
#if defined(STATIC_TIMING_BUILD) && defined(STATIC_WAIT_SPLIT)
#define WS_ON 1
#define WS_PARAM , unsigned long long *__ws = nullptr
#define WS_ARG(p) , (p)
#define WS_PAT(p, i, cond)                                                        \
  do {                                                                            \
    unsigned long long *__wsp_ = (p);                                             \
    if (__wsp_ && (cond)) {                                                       \
      asm volatile("" ::: "memory");                                              \
      __wsp_[i] = gtime();                                                        \
    }                                                                             \
  } while (0);
#define WS_PSET(p, i, cond, v)                                                    \
  do {                                                                            \
    unsigned long long *__wsp_ = (p);                                             \
    if (__wsp_ && (cond)) {                                                       \
      asm volatile("" ::: "memory");                                              \
      __wsp_[i] = (v);                                                            \
    }                                                                             \
  } while (0);
#define WS_AT(i, cond) WS_PAT(__ws, i, cond)
#define WS_SET(i, cond, v) WS_PSET(__ws, i, cond, v)
#else
#define WS_PARAM
#define WS_ARG(p)
#define WS_PAT(p, i, cond)
#define WS_PSET(p, i, cond, v)
#define WS_AT(i, cond)
#define WS_SET(i, cond, v)
#endif
// A job = one output tile of 128 rows x T tokens, streamed through the ring:
// `nst` stages, each holding weights (+ activations), consumed by the two
// issuer warps into TMEM accumulator stage `a`, drained by the 128 epilogue
// threads (one row each). An activation tile in a stage is [2 halves of K
// 64][T rows][128 B] (128-B swizzle; a half is T x 128 B = A_STAGE / 2), the
// MMA's N = T rows of it, its accumulator T fp32 columns.
//   kind 0  bf16 tile: stage = K 128 of the weight (box {64, ROWS rows, 2}) +
//   of the activation (box {64, T, 2}); the issuers take
//           whole stages in turn. ROWS (template argument of load_job /
//           issue_job / drain_acc) = 128, or 64: a 64-row tile (MMA M = 64)
//           fills half of the stage's weight part, [0, 16 KB); the activation
//           stays at W_STAGE
//   kind 1  W13 item (and scaled_gemm_tile): stage = two K 128 weight pieces
//           (MXFP4 + their scale chunks, or e4m3: load_job's PIECE_BYTES,
//           WSF) + two e4m3 z_q K tiles; up to two pieces per stage
// Stage counters `g` count stages since the last ring_reinit: stage slot g %
// SMAX, phase g / SMAX.
struct TileJob {
  int kind;
  int nst;                 // ring stages of this job
  CUtensorMap const *wmap; // kind 0: the weight; kind 1: the MXFP4 or e4m3
                           // weight, one 128 x 128 piece per box
  int row0, k0; // kind 0: first weight row, first K 128 tile; kind 1: first z_q
                // K tile
  CUtensorMap const *amap; // kind 0: the activation (nullptr: the activation is
                           // already in the stage); kind 1: z_q, one K tile
  CUtensorMap const *amap2; // kind 1: z_q, two K tiles per box
  CUtensorMap const *sfmap; // kind 1: the weight scales, one chunk per box
  int tile0, chunk0; // kind 1: index of the first weight piece / scale chunk
  int natoms;        // kind 1: weight pieces of the job
  CUtensorMap const *wmap2;  // kind 1: the weight, two pieces per box
  CUtensorMap const *sfmap2; // kind 1: the scales, two chunks per box
#if SWIGLU_W13_MT4_TMA1
  int tail4; // (SWIGLU_W13_MT4_TMA1) wmap2 is the mt4 single-box view over
             // 4096-B halves: weight coord = 2*tile0 + 4*s (else 0)
#endif
};

// loader: arm stages [s0, min(nst, s1)) of the job. par >= 0: two loaders split
// the stages, this one arms those with s % 2 == par. The loop body is one wait
// + one expect + 2..3 TMA issues per stage (it runs once per stage, on the
// critical path: keep it short). timing build: *stamp = when the job's first
// stage is issued (after its ring slot is free)
// PIECE_BYTES: the bytes of a kind 1 weight piece in global memory (MXFP4 8 KB,
// e4m3 16 KB; both use 16 KB in shared memory). WSF: kind 1 loads the scale
// chunk of each piece (false: the epilogue applies the weight scales,
// scale_promotion.cuh)
template <int ROWS = 128, int PIECE_BYTES = 8192, bool WSF = true,
          bool DOUBLE_ARRIVE = false, bool WARP_LOAD = false>
__device__ __forceinline__ void load_job(TileJob const &j,
                                         uint32_t base,
                                         int &g,
                                         int par = -1,
                                         int s0 = 0,
                                         int s1 = 1 << 20 STAGE_STAMP_PARAM) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_full0 = rt.full0, s9_rt_empty0 = rt.empty0;
#endif

  int st = g % SMAX;
  uint32_t ph = ((g / SMAX) - 1) &
                1; // stage slot and its `empty` parity, advanced as g advances
  int const send = j.nst < s1 ? j.nst : s1;
  bool one = true;
  if constexpr (WARP_LOAD) {
    one = issuer_lane<true>();
  }
  // (batch17) keep the stage loop rolled: the full unroll was ~16 KB of code
#pragma unroll 1
  for (int s = s0; s < send; s++, g++) {
    bool const mine = par < 0 || (s & 1) == par;
    if (!mine) {
      if (++st == SMAX) {
        st = 0;
        ph ^= 1u;
      }
      continue;
    } // wait on `empty` only for own stages (parity rule)
    if (g >= SMAX) {
      mbar_wait(S9RT_EMPTY0 + 8 * st, ph);
    }
    if (one) {
      STAGE_STAMP(s == s0)
      uint32_t const full = S9RT_FULL0 + 8 * st, dst = base + st * FSTAGE;
      if constexpr (DOUBLE_ARRIVE) {
        // MoE GEMM1 uses one producer per stage even in the two-arrival ring.
        mbar_arrive(full);
      }
      if (j.kind == 0) {
        if (j.amap) {
          mbar_expect(full, ROWS * 256 + A_STAGE); // ROWS x K 128 bf16 = ROWS x
                                                   // 256 B (128 rows: W_STAGE)
          tma3(j.wmap, full, dst, 0, j.row0, (j.k0 + s) * 2, EVICT_FIRST);
          tma3(j.amap, full, dst + W_STAGE, 0, 0, (j.k0 + s) * 2, EVICT_LAST);
        } else { // the activation tile is written into the stage by this SM
                 // (gemm_tile_task, polled)
          mbar_expect(full, ROWS * 256);
          tma3(j.wmap, full, dst, 0, j.row0, (j.k0 + s) * 2, EVICT_FIRST);
        }
      } else {
        int const na = (j.natoms - 2 * s < 2) ? j.natoms - 2 * s
                                              : 2; // weight pieces in this stage
        mbar_expect(full, na * (PIECE_BYTES + (WSF ? SF_CHUNK : 0) + TW * 128));
        uint32_t const sf_dst = base + OFF_WSF + st * 2 * SF_CHUNK;
        if (na == 2) {
#if SWIGLU_W13_MT4_TMA1
          int const wtile = j.tail4 ? (j.tile0 << 1) + 4 * s : j.tile0 + 2 * s;
          tma3(j.wmap2, full, dst, 0, 0, wtile, EVICT_FIRST);
#else
          tma3(j.wmap2, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
#endif
          if constexpr (WSF) {
            tma3(j.sfmap2, full, sf_dst, 0, 0, j.chunk0 + 2 * s, EVICT_FIRST);
          }
        } else {
          tma3(j.wmap, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
          if constexpr (WSF) {
            tma3(j.sfmap, full, sf_dst, 0, 0, j.chunk0 + 2 * s, EVICT_FIRST);
          }
        }
        if (na == 2) {
          tma3(j.amap2, full, dst + W_STAGE, 0, 0, j.k0 + 2 * s, EVICT_LAST);
        } else {
          tma2(j.amap, full, dst + W_STAGE, (j.k0 + 2 * s) * 128, 0, EVICT_LAST);
        }
      }
    }
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
  }
  if constexpr (WARP_LOAD) {
    __syncwarp();
  }
}

// The activation-wait prefill (gemm_tile / scaled_gemm_tile whose activation is
// a node of this kernel; after the Kimi K3 PR's PDL prefill, #811): the job's
// first n stages' weights are issued before the wait for the activation's
// producer (weights are graph inputs: they do not depend on it), so a task that
// waits for a latency-bound producer (kda_decode, sparse_mla, ...) has its
// weight tiles in shared memory when the activation is ready. prefill_weights
// claims stage slots g .. g + n - 1 (waiting on `empty` as load_job does),
// expects each stage's weight AND activation bytes and issues only the weight;
// prefill_acts, after the wait, issues the activations into the same stages.
// The issuers wait on `full` as usual: a stage completes when both have landed.
// The loader then continues with load_job from stage n (its s0). Both kinds as
// load_job lays them out (kind 1: PIECE_BYTES, WSF as its template arguments).
template <int ROWS = 128, int PIECE_BYTES = 8192, bool WSF = true>
__device__ __forceinline__ void
    prefill_weights(TileJob const &j, uint32_t base, int g, int n) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_full0 = rt.full0, s9_rt_empty0 = rt.empty0;
#endif

  int st = g % SMAX;
  uint32_t ph = ((g / SMAX) - 1) & 1;
  for (int s = 0; s < n; s++, g++) {
    if (g >= SMAX) {
      mbar_wait(S9RT_EMPTY0 + 8 * st, ph);
    }
    uint32_t const full = S9RT_FULL0 + 8 * st, dst = base + st * FSTAGE;
    if (j.kind == 0) {
      mbar_expect(full, ROWS * 256 + A_STAGE);
      // (13.ar.50) BF16_WEIGHT_HINT: the bf16 tile GEMM is the node whose per-task time doubles on a slow replay
      // (13.ar.49: 7.0 -> 23.8 us on the same tasks, the same start times and the same count). Its weights are
      // marked EVICT_FIRST, so a weight line is dropped after one use and every read pays HBM again. Leaving them
      // resident costs L2 against everything else but is the only difference between the two branches that this
      // node can feel, so it is worth measuring rather than assuming.
      // STATIC_BF16_W_HINT: 0 EVICT_FIRST (default), 1 EVICT_LAST, 2 the normal policy
      tma3(j.wmap, full, dst, 0, j.row0, (j.k0 + s) * 2,
           STATIC_BF16_W_HINT == 1 ? EVICT_LAST
                                   : (STATIC_BF16_W_HINT == 2 ? 0ull : EVICT_FIRST));
    } else {
      int const na = (j.natoms - 2 * s < 2) ? j.natoms - 2 * s : 2;
      mbar_expect(full, na * (PIECE_BYTES + (WSF ? SF_CHUNK : 0) + TW * 128));
      uint32_t const sf_dst = base + OFF_WSF + st * 2 * SF_CHUNK;
      if (na == 2) {
#if SWIGLU_W13_MT4_TMA1
        int const wtile = j.tail4 ? (j.tile0 << 1) + 4 * s : j.tile0 + 2 * s;
        tma3(j.wmap2, full, dst, 0, 0, wtile, EVICT_FIRST);
#else
        tma3(j.wmap2, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
#endif
        if constexpr (WSF) {
          tma3(j.sfmap2, full, sf_dst, 0, 0, j.chunk0 + 2 * s, EVICT_FIRST);
        }
      } else {
        tma3(j.wmap, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
        if constexpr (WSF) {
          tma3(j.sfmap, full, sf_dst, 0, 0, j.chunk0 + 2 * s, EVICT_FIRST);
        }
      }
    }
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
  }
}
__device__ __forceinline__ void
    prefill_acts(TileJob const &j, uint32_t base, int g, int n) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_full0 = rt.full0;
#endif

  int st = g % SMAX;
  for (int s = 0; s < n; s++) {
    uint32_t const full = S9RT_FULL0 + 8 * st, dst = base + st * FSTAGE + W_STAGE;
    if (j.kind == 0) {
      tma3(j.amap, full, dst, 0, 0, (j.k0 + s) * 2, EVICT_LAST);
    } else if (j.natoms - 2 * s >= 2) {
      tma3(j.amap2, full, dst, 0, 0, j.k0 + 2 * s, EVICT_LAST);
    } else {
      tma2(j.amap, full, dst, (j.k0 + 2 * s) * 128, 0, EVICT_LAST);
    }
    if (++st == SMAX) {
      st = 0;
    }
  }
}
// how many stages the activation-wait prefill issues for a job of nst stages:
// all, up to the ring's SMAX (0: -DSTATIC_NO_GEMM_PREFILL, the A/B control)
__device__ __forceinline__ int prefill_stages(int nst) {
#ifdef STATIC_NO_GEMM_PREFILL
  return 0;
#else
  return nst < SMAX ? nst : SMAX;
#endif
}

// one TMA descriptor into the descriptor cache ahead of its first use
__device__ __forceinline__ void prefetch_tmap(void const *m) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(m) : "memory");
}
// issuer iss (0 or 1): consume the job's stages into accumulator stage a (a
// kind 0 job: gemm_tile; the stages with s % 2 == iss). Both issuers wait on
// EVERY stage in order (parity rule). TMEM columns: acc = tb + T a + 4 T iss
// (T fp32 each: ticks 0..3 of issuer 0, then of issuer 1, 8 T columns in all).
// timing build: *stamp = when the job's first stage has landed
template <int ROWS = 128>
__device__ __forceinline__ void issue_job(TileJob const &j,
                                          uint32_t base,
                                          uint32_t tb,
                                          int iss,
                                          int &g,
                                          int a STAGE_STAMP_PARAM) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_full0 = rt.full0, s9_rt_empty0 = rt.empty0;
  uint32_t const s9_rt_afull0 = rt.acc_full0;
#endif

  uint32_t const acc = tb + TW * a + ACC_STAGES * TW * iss;
  bool first = true;
#if GATE_WARP_ISSUE
  bool const one = issuer_lane<true>();
#else
  constexpr bool one = true;
#endif
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
    mbar_wait(S9RT_FULL0 + 8 * st, (g / SMAX) & 1);
    fence_after();
    if (one) {
      STAGE_STAMP(s == 0)
    }
    // the issuer that does not own this stage arrives on `empty` once it has
    // seen the fill: the loader re-arms the slot only after BOTH issuers passed
    // it (otherwise an issuer 5+ stages behind waits for a `full` phase that
    // already completed twice: deadlock)
    if (!mine) {
      if (one) {
        mbar_arrive(S9RT_EMPTY0 + 8 * st);
      }
      continue;
    }
    uint32_t const wst = base + st * FSTAGE, ast = base + st * FSTAGE + W_STAGE;
    for (int at = 0; at < 2; at++) { // two 64-column halves of K 128 (ROWS x
                                     // 128 B each; T x 128 B of the
                                     // activation), 4 MMAs of K 16 each
      uint64_t const dw = mkdesc(wst + at * ROWS * 128),
                     dx = mkdesc(ast + at * (TW * 128));
      if (one) {
        for (int k = 0; k < 4; k++) {
          mma_bf16<ROWS>(
              acc, dw + 2 * k, dx + 2 * k, (first && k == 0) ? 0u : 1u);
        }
      }
      first = false;
    }
    if (one) {
      tc_commit(S9RT_EMPTY0 + 8 * st); // `empty` count 2: the owning issuer's MMAs
                                     // done + the other issuer's arrive
    }
  }
  if (one) {
    tc_commit(S9RT_AFULL0 + 8 * a); // `acc_full` count 2: every job gives both
                                     // issuers at least one stage / piece
  }
#if GATE_WARP_ISSUE
  __syncwarp();
#endif
}

// the TMEM column of issue_job_warp's first weight-scale slot: 232, between the
// accumulators and the free columns; T = 64 (11-21, DeepSeek-V4.1's
// swiglu_moe_experts): 256, past the accumulators' 256 columns
constexpr int TM_W13_SF = T == 64 ? 256 : 232;

// moe_experts' issuer iss for a kind 1 job (W13: piece iss of every stage),
// run by a whole warp (all 32 lanes call it; one elected lane issues each
// operation). Each (ring stage st, piece at) has its own weight-scale slot in
// TMEM, columns 232 + 4 (2 st + at) (free columns; moe_experts.cuh), so a scale
// copy never overwrites the slot the previous piece's MMAs read; z_q's scales
// from sfb_base
__device__ __forceinline__ void
    issue_job_warp(TileJob const &j,
                   uint32_t base,
                   uint32_t tb,
                   int iss,
                   int &g,
                   int a,
                   uint32_t sfb_base STAGE_STAMP_PARAM) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_full0 = rt.full0, s9_rt_empty0 = rt.empty0;
  uint32_t const s9_rt_afull0 = rt.acc_full0;
#endif

  uint32_t const acc = tb + TW * a + ACC_STAGES * TW * iss;
  bool first = true;
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
    mbar_wait(S9RT_FULL0 + 8 * st, (g / SMAX) & 1);
    fence_after();
    STAGE_STAMP(s == 0)
    // the issuer that does not own this stage arrives on `empty` once it has
    // seen the fill: the loader re-arms the slot only after BOTH issuers passed
    // it (otherwise an issuer 5+ stages behind waits for a `full` phase that
    // already completed twice: deadlock)
    bool const one = issuer_lane<true>(); // the elected lane that issues
    if (!mine) {
      if (one) {
        mbar_arrive(S9RT_EMPTY0 + 8 * st);
      }
      continue;
    }
    int const na = (j.natoms - 2 * s < 2) ? j.natoms - 2 * s : 2;
    for (int at = 0; at < na; at++) {
      int const atom = 2 * s + at;
      uint32_t const sfp = tb + TM_W13_SF + 4 * (st * 2 + at);
      if (one) {
        cp_sf(sfp, base + OFF_WSF + (st * 2 + at) * SF_CHUNK);
      }
      uint64_t const dw = mkdesc(base + st * FSTAGE + at * 16384);
      uint64_t const db =
          mkdesc(base + st * FSTAGE + W_STAGE + at * (TW * 128));
      uint32_t const sfb = sfb_base + 4 * (j.k0 + atom);
      if (one) {
        mma_mx(acc, dw, db, idesc_mx(0), first ? 0u : 1u, sfp, sfb);
        mma_mx(acc, dw + 2, db + 2, idesc_mx(1), 1u, sfp, sfb);
        mma_mx(acc, dw + 4, db + 4, idesc_mx(2), 1u, sfp, sfb);
        mma_mx(acc, dw + 6, db + 6, idesc_mx(3), 1u, sfp, sfb);
      }
      first = false;
    }
    if (one) {
      tc_commit(S9RT_EMPTY0 + 8 * st); // `empty` count 2: the owning issuer's
                                     // MMAs done + the other issuer's arrive
    }
  }
  if (issuer_lane<true>()) {
    tc_commit(S9RT_AFULL0 + 8 * a); // `acc_full` count 2: every job gives both
                                     // issuers at least one stage / piece
  }
}

// epilogue (warps 2..5, 128 threads): wait for accumulator stage a, add the two
// issuers' accumulators -> v[TW] (one per token: the first T) of this thread's
// row; returns
// the row (0..ROWS-1), or -1 for a thread without a row. ROWS = 128: row = TMEM
// lane. ROWS = 64 (MMA M = 64): each warp's 32-lane TMEM slice holds 16 rows in
// lanes 0..15 (16 data paths per slice), so row = 16 x slice + lane for lanes
// 0..15 and lanes 16..31 have no row
template <int ROWS = 128>
__device__ int drain_acc(uint32_t tb, int a, int parity, float *v) {
#if SASS9_RT_HOIST
  uint32_t const s9_rt_afull0 = rt.acc_full0, s9_rt_aempty0 = rt.acc_empty0;
#endif

  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, lgrp = warp & 3;
  int const row =
      (ROWS == 128) ? lgrp * 32 + lane : (lane < 16 ? lgrp * 16 + lane : -1);
  mbar_wait(S9RT_AFULL0 + 8 * a, parity);
  fence_after();
  float v2[TW];
  // both issuers' loads before one wait
  tmem_ld_cols_nw<TW>(tb + TW * a + ((uint32_t)(lgrp * 32) << 16), v);
  tmem_ld_cols_nw<TW>(
      tb + TW * a + ACC_STAGES * TW + ((uint32_t)(lgrp * 32) << 16), v2);
  tmem_keep_cols<TW>(v);
  tmem_keep_cols<TW>(v2);
#pragma unroll
  for (int t = 0; t < T; t++) {
    v[t] += v2[t];
  }
  fence_before();
  mbar_arrive(S9RT_AEMPTY0 + 8 * a); // 128 arrivals
  return row;
}

} // namespace static_mk
