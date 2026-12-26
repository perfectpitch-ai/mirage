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
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace static_mk {

// (13.ar.50) measurement only: the bf16 tile GEMM's weight L2 policy. 0 (default) EVICT_FIRST, 1 EVICT_LAST,
// 2 the normal policy. See the call site for why this node is the one worth asking about.
#ifndef STATIC_BF16_W_HINT
#define STATIC_BF16_W_HINT 0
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
#if STATIC_HOPPER
// ---- the Hopper backend: no tcgen05 / TMEM; the primitives below keep the
// names the task files use where they have a Hopper meaning ----
__device__ __forceinline__ void cp_sf(uint32_t, uint32_t) {}
template <int ROWS = 128>
__device__ __forceinline__ void mma_bf16(uint32_t, uint64_t, uint64_t, uint32_t) {}
__device__ __forceinline__ void mma_mx(uint32_t, uint64_t, uint64_t, uint32_t,
                                       uint32_t, uint32_t, uint32_t) {}
__device__ __forceinline__ void mma_f8(uint32_t, uint64_t, uint64_t, uint32_t) {}
__device__ __forceinline__ void tc_commit(uint32_t) {}
__device__ __forceinline__ void fence_after() {}
__device__ __forceinline__ void fence_before() {}
#else
__device__ __forceinline__ void
    cp_sf(uint32_t tcol,
          uint32_t smem) { // one 512-B scale chunk shared memory -> TMEM
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tcol),
               "l"(mkdesc_sf(smem))
               : "memory");
}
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
#endif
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
// (vopt-sched) optional adaptive poll backoff: spin STATIC_POLL_SPIN rounds, then sleep
// STATIC_POLL_BACKOFF_NS. Off by default (STATIC_POLL_ADAPTIVE 0 -> the callers keep their
// current poll_pause(STATIC_POLL_NS) / tight-spin behaviour, bit-identical SASS).
#ifndef STATIC_POLL_ADAPTIVE
#define STATIC_POLL_ADAPTIVE 0
#endif
#ifndef STATIC_POLL_SPIN
#define STATIC_POLL_SPIN 64
#endif
#ifndef STATIC_POLL_BACKOFF_NS
#define STATIC_POLL_BACKOFF_NS 32
#endif
__device__ __forceinline__ void poll_pause_adaptive(int &spin) {
#if STATIC_POLL_ADAPTIVE
  if (spin < STATIC_POLL_SPIN) {
    spin++;
    return;
  }
  __nanosleep(STATIC_POLL_BACKOFF_NS);
#else
  (void)spin;
#endif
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
__device__ __forceinline__ bool validf4(float4 const &v) {
  return validf(v.x) && validf(v.y) && validf(v.z) && validf(v.w);
}
__device__ __forceinline__ bool valid16(uint4 const &v) {
  return (v.x & v.y & v.z & v.w) != 0xFFFFFFFFu;
} // written by one 16-B store
__device__ __forceinline__ bool
    valid16w(uint4 const &v) { // every 4-B word written
  return v.x != 0xFFFFFFFFu && v.y != 0xFFFFFFFFu && v.z != 0xFFFFFFFFu &&
         v.w != 0xFFFFFFFFu;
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
  uint32_t smp32;  // the same as a shared-window address (ld/st.shared)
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
__device__ __forceinline__ void cta_prologue(char *sm) {
  if (threadIdx.x == 0) {
    int b = 0;
    auto take = [&](int n) {
      uint32_t const a = su32(&bars[b]);
      b += n;
      return a;
    };
    rt.smp = sm;
    rt.smp32 = su32(sm);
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
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
}
// warp 1 allocates 512 TMEM columns; every thread reads the base after the
// __syncthreads
#if STATIC_HOPPER
__device__ __forceinline__ uint32_t tmem_alloc_512() {
  __syncthreads();
  return 0;
}
__device__ __forceinline__ void tmem_dealloc_512(uint32_t) {}
#else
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
#endif

#if STATIC_HOPPER
// ---------------- Hopper MMA backend helpers ----------------
// element (row, kbyte) of a 128-B-swizzled tile (rows of 128 B, the 16-B
// chunk c at (c ^ (row & 7)) * 16): the shared-window address
__device__ __forceinline__ uint32_t hop_swz_addr(uint32_t base, int row,
                                                 int kbyte) {
  return base + (uint32_t)row * 128u +
         (((uint32_t)(kbyte >> 4) ^ (uint32_t)(row & 7)) << 4) +
         (uint32_t)(kbyte & 15);
}
__device__ __forceinline__ uint32_t hop_ld_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
// (DSV41_DRAFT_MOE_E4M3) one 128-bit shared load: the lane's four A words of an
// e4m3 fragment (16 bytes, conflict-free for 32 consecutive lane addresses)
__device__ __forceinline__ uint4 hop_ld_u128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}
// explicit shared-window float loads/stores for the padded accumulator scratch
__device__ __forceinline__ float hop_ld_f(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ float2 hop_ld_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "r"(a));
  return v;
}
__device__ __forceinline__ float4 hop_ld_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(a));
  return v;
}
__device__ __forceinline__ void hop_st_f4(uint32_t a, float x, float y,
                                          float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(x),
               "f"(y), "f"(z), "f"(w)
               : "memory");
}
// gemm_fp8 weight/activation fragments: one 16-B chunk a row of 8 b16 words
// per 8-row matrix; x4 serves the 4 A words of an m16 tile, x2 the two B
// words of a K 32 chunk (lanes 16..31's B addresses are ignored by ldmatrix).
__device__ __forceinline__ void hop_ldsm_x4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, "
               "[%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void hop_ldsm_x2(uint32_t a, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a));
}
__device__ __forceinline__ uint32_t hop_ld_u16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t hop_ld_u8(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a));
  return v & 0xFFu;
}
// e2m1 value of a nibble n (0..15) as bf16 bits: 0, +-0.5, +-1, +-1.5, +-2,
// +-3, +-4, +-6
__device__ __forceinline__ uint32_t hop_e2m1_nib_bf16(uint32_t n) {
  uint32_t const m = n & 7u;
  uint32_t const b = m == 0u    ? 0u
                     : m == 1u  ? 0x3F00u
                                : (((126u + (m >> 1)) << 7) | ((m & 1u) << 6));
  return b | ((n & 8u) << 12);
}
// the same value x 2^-112 (the e2m1x8_bf16 convention: f16 bits >> 3)
__device__ __forceinline__ uint32_t hop_e2m1_nib_bf16_112(uint32_t n) {
  uint32_t const m = n & 7u;
  uint32_t const b = m == 0u    ? 0u
                     : m == 1u  ? 0x0700u
                                : (((14u + (m >> 1)) << 7) | ((m & 1u) << 6));
  return b | ((n & 8u) << 12);
}
// (HOP_E2M1_PRMT) one packed byte (low nibble first) -> 2 bf16 values (low half = low nibble).
// Exact bit-for-bit alternative to the two per-nibble select chains: the eight
// magnitude outputs come from two 8-byte PRMT tables (high and low byte of the
// bf16), a third PRMT interleaves them into the bf16x2 word, and the nibbles'
// sign bits are moved into the bf16 sign bits with two shifts.  Verified over
// all 256 byte values against hop_e2m1_nib_bf16 / _112 (0 mismatches).
#ifndef HOP_E2M1_PRMT
#define HOP_E2M1_PRMT 1
#endif
__device__ __forceinline__ uint32_t hop_e2m1_byte_bf16x2(uint32_t byte) {
#if HOP_E2M1_PRMT
  uint32_t const sel = byte & 0x77u; // clear the sign bits: PRMT uses bit 3 as sign-extend
  uint32_t hi, lo, out;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(0x3F3F3F00u), "r"(0x40404040u), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(0xC0800000u), "r"(0xC0804000u), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(0x5140u));
  return out | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
#else
  return hop_e2m1_nib_bf16(byte & 15u) |
         (hop_e2m1_nib_bf16((byte >> 4) & 15u) << 16);
#endif
}
__device__ __forceinline__ uint32_t hop_e2m1_byte_bf16x2_112(uint32_t byte) {
#if HOP_E2M1_PRMT
  uint32_t const sel = byte & 0x77u;
  uint32_t hi, lo, out;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(0x07070700u), "r"(0x08080808u), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(0xC0800000u), "r"(0xC0804000u), "r"(sel));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(0x5140u));
  return out | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
#else
  return hop_e2m1_nib_bf16_112(byte & 15u) |
         (hop_e2m1_nib_bf16_112((byte >> 4) & 15u) << 16);
#endif
}
__device__ __forceinline__ uint32_t hop_bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// two bf16 copies of 2^(sbyte - 127) (e8m0; sbyte in 1..254)
__device__ __forceinline__ uint32_t hop_e8m0_bf16x2(uint32_t sbyte) {
  uint32_t const v = (sbyte << 7) & 0x7F80u;
  return v | (v << 16);
}
// e2m1 magnitude of |x| from its bits (ab = bits & 0x7fffffff): the same
// thresholds and ties-to-even as the nested if/else (0.25 -> 0, 0.75 -> 2,
// 1.25 -> 2, 1.75 -> 4, 2.5 -> 4, 3.5 -> 6, 5 -> 6); NaN (ab > inf) -> 7.
__device__ __forceinline__ uint32_t hop_e2m1_quant_mag(uint32_t ab) {
  float const a = __uint_as_float(ab);
  uint32_t const m = (uint32_t)(a > 0.25f) + (uint32_t)(a >= 0.75f) +
                     (uint32_t)(a > 1.25f) + (uint32_t)(a >= 1.75f) +
                     (uint32_t)(a > 2.5f) + (uint32_t)(a >= 3.5f) +
                     (uint32_t)(a > 5.0f);
  return ab > 0x7F800000u ? 7u : m;
}
// e2m1 quantize one float (round to nearest even, satfinite to +-6) -> nibble
__device__ __forceinline__ uint32_t hop_e2m1_quant(float x) {
  uint32_t const ux = __float_as_uint(x);
  return ((ux >> 28) & 8u) | hop_e2m1_quant_mag(ux & 0x7FFFFFFFu);
}
// x / s (s > 0, r = __frcp_rn(s)) quantized: gq_div is the correctly rounded
// quotient; the nibble's sign is x's, since x / s has x's sign (gq_div
// returns +0 for a -0 input). Validated over all 65536 bf16 x and the 126
// nonzero positive e4m3 scales: 0 nibble mismatches (including overflow/inf/NaN
// which both map to magnitude 7).
__device__ __forceinline__ uint32_t
    hop_e2m1_quant_div(float x, float s, float r) {
  uint32_t const qb = __float_as_uint(gq_div(x, s, r));
  return ((__float_as_uint(x) >> 28) & 8u) |
         hop_e2m1_quant_mag(qb & 0x7FFFFFFFu);
}
// one packed byte: the two floats -> low nibble (lo) / high nibble (hi)
__device__ __forceinline__ uint32_t hop_e2m1x2(float lo, float hi) {
  return hop_e2m1_quant(lo) | (hop_e2m1_quant(hi) << 4);
}
// e4m3 pair (two bytes, low byte first) x scale (fp32, a power of 2) -> bf16x2
__device__ __forceinline__ uint32_t hop_e4m3x2_bf16x2_scaled(uint32_t two,
                                                             float scale) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)(two & 0xFFFFu)));
  float2 const f =
      __half22float2(*reinterpret_cast<__half2 const *>(&h));
  __nv_bfloat162 const b = __floats2bfloat162_rn(f.x * scale, f.y * scale);
  return *reinterpret_cast<uint32_t const *>(&b);
}
__device__ __forceinline__ void hop_mma_bf16(float (&c)[4],
                                             uint32_t const (&a)[4], uint32_t b0,
                                             uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// one 32-bit word of four e4m3 bytes -> its two f16x2 halves (the low 16 and
// high 16 bits of the word): the same conversion ptxas emits for
// mma.sync.m16n8k32.e4m3 (F2FP.F16.E4M3.UNPACK_B, high half via .H1). The
// mov.b32 {lo, hi} unpack selects the high .b16 without a shift (as
// indexer_score.cuh is5_term2).
struct HopF16x4 {
  uint32_t lo, hi;
};
__device__ __forceinline__ HopF16x4 hop_cvt_f16x4_e4m3(uint32_t w) {
  uint32_t lo, hi;
  asm("{\n.reg .b16 bl, bh;\nmov.b32 {bl, bh}, %2;\n"
      "cvt.rn.f16x2.e4m3x2 %0, bl;\ncvt.rn.f16x2.e4m3x2 %1, bh;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
  return {lo, hi};
}
// the B fragment's two f16x2 pairs per K 32 chunk (converted once, shared
// over the M tiles of one call)
struct HopF16B {
  uint32_t lo0, lo1, hi0, hi1;
};
__device__ __forceinline__ HopF16B hop_cvt_b_e4m3(uint32_t b0, uint32_t b1) {
  HopF16x4 const h0 = hop_cvt_f16x4_e4m3(b0), h1 = hop_cvt_f16x4_e4m3(b1);
  return {h0.lo, h1.lo, h0.hi, h1.hi};
}
// fresh C = 0 result, explicit f16 mma.m16n8k16 pair: ptxas lowers
// mma.sync.m16n8k32.e4m3 to these same two HMMA.16816.F32 (the low halves of
// the four e4m3 A words and two B words, then the high halves) plus one FADD
// (D = tmp + 0) per output. The native f16 pair is bit-identical and drops
// those 4 FADD per K 32 MMA.
__device__ __forceinline__ void hop_mma_e4m3_f16b(float (&c)[4],
                                                  uint32_t const (&a)[4],
                                                  HopF16B const &b) {
  uint32_t al[4], ah[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    HopF16x4 const h = hop_cvt_f16x4_e4m3(a[i]);
    al[i] = h.lo;
    ah[i] = h.hi;
  }
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(al[0]), "r"(al[1]), "r"(al[2]), "r"(al[3]), "r"(b.lo0),
        "r"(b.lo1), "f"(0.f));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(ah[0]), "r"(ah[1]), "r"(ah[2]), "r"(ah[3]), "r"(b.hi0),
        "r"(b.hi1));
}
// same, converting B inline (callers that share B over M pre-convert it)
__device__ __forceinline__ void hop_mma_e4m3(float (&c)[4],
                                             uint32_t const (&a)[4], uint32_t b0,
                                             uint32_t b1) {
  hop_mma_e4m3_f16b(c, a, hop_cvt_b_e4m3(b0, b1));
}
// the issuer's accumulator fragment (MT m16 tiles of TW = 8 columns) -> the
// scratch slot (iss, tick a): [128][TW] fp32
template <int MT>
__device__ __forceinline__ void hop_store_acc(uint32_t base, int iss, int a,
                                              float const (&acc)[MT][4],
                                              int row0 = 0) {
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  uint32_t const off0 =
      base + ((uint32_t)HOP_ACC_OFF +
              (uint32_t)((iss * ACC_STAGES + a) * 128 * HOP_ACC_STRIDE * 4));
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r = row0 + m * 16 + gid;
    uint32_t const p0 =
        off0 + (uint32_t)(r * HOP_ACC_STRIDE + 2 * tig) * 4u;
    uint32_t const p1 =
        off0 + (uint32_t)((r + 8) * HOP_ACC_STRIDE + 2 * tig) * 4u;
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(p0), "f"(acc[m][0]),
                 "f"(acc[m][1])
                 : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(p1), "f"(acc[m][2]),
                 "f"(acc[m][3])
                 : "memory");
  }
}
// gemm_fp8's accumulator scratch layout (TW = 8): each 32-B row is two 16-B
// chunks (cols 0..3 / 4..7) stored at row*32 + ((c ^ s) << 4), s = (row >> 2)
// & 1. The issuer's STS.64 stores (s = (gid >> 2) & 1 = (lane >> 4) & 1 for a
// row0 multiple of 8) and the epilogue's LDS.128 readers are conflict-free.
template <int MT>
__device__ __forceinline__ void hop_store_acc8(uint32_t base, int iss, int a,
                                               float const (&acc)[MT][4],
                                               int row0 = 0) {
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  int const s = (lane >> 4) & 1;
  uint32_t const off0 =
      base + ((uint32_t)HOP_ACC_OFF +
              (uint32_t)((iss * ACC_STAGES + a) * 128 * TW * 4));
  uint32_t const col =
      (((uint32_t)((tig >> 1) ^ s)) << 4) + 8u * (uint32_t)(tig & 1);
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r = row0 + m * 16 + gid;
    uint32_t const p0 = off0 + (uint32_t)(r * (TW * 4)) + col;
    uint32_t const p1 = p0 + (uint32_t)(8 * TW * 4);
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(p0), "f"(acc[m][0]),
                 "f"(acc[m][1])
                 : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(p1), "f"(acc[m][2]),
                 "f"(acc[m][3])
                 : "memory");
  }
}
// 4 packed e2m1 nibbles (one 16-bit word, element 0 in the low nibble) -> 4 e4m3 bytes: e2m1's 8
// magnitudes are exact e4m3 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 = e4m3 0x00, 0x30, 0x38, 0x3C, 0x40,
// 0x44, 0x48, 0x4C; a two-register PRMT looks up the 8 magnitudes by 4 selector nibbles, the sign
// bits move to bit 7 of each byte (the "keep the narrow format on the tensor core" port of the
// activation-decomposition idea: the weight is converted to e4m3 instead of bf16, the e4m3 activation
// stays as it is, and the block scales multiply the fp32 partial sums per K 32)
__device__ __forceinline__ uint32_t hop_e2m1x4_e4m3x4(uint32_t x16) {
  uint32_t const sel = x16 & 0x7777u;
  uint32_t mag, sg;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(mag)
      : "r"(0x3C383000u), "r"(0x4C484440u), "r"(sel));
  // sign mask in two instructions: prmt with a table of 0x80 bytes returns
  // 0x80 for a positive nibble (selector bit 3 clear: selects the byte) and
  // 0xFF for a negative one (bit 3 set: sign-extends the selected byte, whose
  // bit 7 is 1), so (sg << 1) & 0x80 leaves bit 7 set only for a negative.
  // (the selector uses the low 16 bits of x16; higher bits are ignored)
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(sg)
      : "r"(0x80808080u), "r"(0x80808080u), "r"(x16));
  return mag | ((sg << 1) & 0x80808080u);
}
// block-32 MXFP4 x MXFP8 group: A = 128 rows x 128 e2m1 (packed 64 B a row,
// SWIZZLE_NONE), scale chunk sfa (byte 16 (r % 32) + 4 (r / 32) + j); B = TW
// (8) rows x 128 e4m3 (128-B swizzled), scale chunk sfb (byte 16 t + j). A's
// nibbles become e4m3 bytes (exact) and the native e4m3 m16n8k32 MMA runs
// unscaled per K 32 chunk; the e8m0 scale product (a power of two: exact)
// multiplies the fp32 chunk sum before it accumulates.
// HOP_MOE_WPACK: the routed-expert MXFP4 pieces are stored in the Hopper
// hop_mx_gemm fragment order (weights.py hop_wpack_piece): for each
// (m-tile, K 32 chunk, row half) the 32 lanes read one contiguous 32-bit word
// holding the lane's 8 nibbles for one row half (low 16 bits -> a[0]/a[2] or
// a[1]/a[3], high 16 the other K 16 half).
// Two conflict-free 32-bit shared loads a row instead of four 16-bit loads that
// hit the same banks four ways.
#ifndef HOP_MOE_WPACK
#define HOP_MOE_WPACK 0
#endif
// (DSV41_HOP_MOE_WPACK64) the W64 piece layout keeps a lane's two row-half
// words adjacent (weights.py hop_wpack64_piece), so one 64-bit shared load
// fetches both. Same bytes and arithmetic as the two 32-bit loads.
#ifndef HOP_MOE_WPACK64
#define HOP_MOE_WPACK64 0
#endif
#if HOP_MOE_WPACK64 && !HOP_MOE_WPACK
#error "HOP_MOE_WPACK64 requires HOP_MOE_WPACK=1"
#endif
#if HOP_MOE_WPACK64
// one 64-bit shared load for the lane's two adjacent row-half words (same
// volatile asm pattern as hop_ld_u32, no memory clobber so the schedule can
// overlap it with the conversion arithmetic)
__device__ __forceinline__ uint2 hop_ld_u64(uint32_t addr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "r"(addr));
  return r;
}
#endif
// (DSV41_HOP_MOE_TRIM) zero-padding trim with the compact weight layout
// (weights.py hop_wtrim_piece13 / hop_wtrim_piece2): W13 pieces are m-order
// [gate0,up0,gate1,up1,...] so the last item's 64 valid rows are its first
// 4 KB; W2 pieces are K32-chunk-major so the last atom's valid chunk is its
// first 2 KB. Requires HOP_MOE_WPACK. 0 (default): off.
#ifndef HOP_MOE_TRIM
#define HOP_MOE_TRIM 0
#endif
#if HOP_MOE_TRIM && !HOP_MOE_WPACK
#error "HOP_MOE_TRIM requires HOP_MOE_WPACK=1"
#endif
// (32-feature W13 split) SWIGLU_W13_SPLIT32: HOP_MOE_TRIM stores each 64-feature
// W13 piece as its two 4 KB 32-feature halves (features 0..31, 32..63); read
// them as two 32-feature items with the existing 4 KB wblkt boxes and the
// masked hop_mx_gemm_v2<..., PAD_M_MASK, 0>. 0 (default): off; 1: adaptive
// (the swiglu queue's predicate); 2: forced when HOP_MOE_TRIM/STATIC_HOPPER
// allow it. SWIGLU_W13_SPLIT32_STATIC: 0 (default) claims split W13 items from
// the existing W13 ticket; 1 assigns them statically by CTA rank.
#ifndef SWIGLU_W13_SPLIT32
#define SWIGLU_W13_SPLIT32 0
#endif
#ifndef SWIGLU_W13_SPLIT32_STATIC
#define SWIGLU_W13_SPLIT32_STATIC 0
#endif
template <int MT>
__device__ __forceinline__ void hop_mx_gemm(float (&acc)[MT][4], uint32_t waddr,
                                            uint32_t sfa_chunk, uint32_t baddr,
                                            uint32_t sfb_chunk) {
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  uint32_t sa_word[2 * MT];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r0 = m * 16 + gid, r1 = r0 + 8;
    sa_word[2 * m] = hop_ld_u32(sfa_chunk + 16u * (r0 & 31) + 4u * (r0 >> 5));
    sa_word[2 * m + 1] =
        hop_ld_u32(sfa_chunk + 16u * (r1 & 31) + 4u * (r1 >> 5));
  }
  // the thread's output columns (tokens) 2 tig, 2 tig + 1: their 4 scale bytes
  uint32_t const sb0w = hop_ld_u32(sfb_chunk + 16u * (2 * tig));
  uint32_t const sb1w = hop_ld_u32(sfb_chunk + 16u * (2 * tig + 1));
#pragma unroll
  for (int kk = 0; kk < 4; kk++) { // K 32 chunks
    int const j = kk;
    int const kb = kk * 32;
    uint32_t const b0 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 4 * tig));
    uint32_t const b1 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 16 + 4 * tig));
    HopF16B const bf = hop_cvt_b_e4m3(b0, b1);
    float const sb0 = __uint_as_float(((sb0w >> (8 * j)) & 255u) << 23);
    float const sb1 = __uint_as_float(((sb1w >> (8 * j)) & 255u) << 23);
#if HOP_MOE_WPACK
#if HOP_MOE_WPACK64
    uint32_t const wb = waddr + (uint32_t)lane * 8u + (uint32_t)(kk * 256);
#else
    uint32_t const wb = waddr + (uint32_t)lane * 4u + (uint32_t)(kk * 256);
#endif
#else
    uint32_t const wbase = waddr + (uint32_t)(kb / 2 + 2 * tig);
#endif
#pragma unroll
    for (int m = 0; m < MT; m++) {
      int const r0 = m * 16 + gid, r1 = r0 + 8;
      uint32_t const sa0 = (sa_word[2 * m] >> (8 * j)) & 255u;
      uint32_t const sa1 = (sa_word[2 * m + 1] >> (8 * j)) & 255u;
      float const sa0f = __uint_as_float(sa0 << 23);
      float const sa1f = __uint_as_float(sa1 << 23);
#if HOP_MOE_WPACK
#if HOP_MOE_WPACK64
      uint2 const ww = hop_ld_u64(wb + (uint32_t)(m * 1024));
      uint32_t const raw0 = ww.x, raw1 = ww.y;
#else
      uint32_t const raw0 = hop_ld_u32(wb + (uint32_t)(m * 1024));
      uint32_t const raw1 = hop_ld_u32(wb + (uint32_t)(m * 1024 + 128));
#endif
      uint32_t const a[4] = {hop_e2m1x4_e4m3x4(raw0),
                             hop_e2m1x4_e4m3x4(raw1),
                             hop_e2m1x4_e4m3x4(raw0 >> 16),
                             hop_e2m1x4_e4m3x4(raw1 >> 16)};
#else
      uint32_t const a[4] = {
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + (uint32_t)r0 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + (uint32_t)r1 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + 8u + (uint32_t)r0 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + 8u + (uint32_t)r1 * 64u))};
#endif
      float tmp[4];
      hop_mma_e4m3_f16b(tmp, a, bf);
      // C layout: tmp0 (r0, c0), tmp1 (r0, c1), tmp2 (r1, c0), tmp3 (r1, c1)
      acc[m][0] = fmaf(tmp[0], sa0f * sb0, acc[m][0]);
      acc[m][1] = fmaf(tmp[1], sa0f * sb1, acc[m][1]);
      acc[m][2] = fmaf(tmp[2], sa1f * sb0, acc[m][2]);
      acc[m][3] = fmaf(tmp[3], sa1f * sb1, acc[m][3]);
    }
  }
}

// (DSV41_SWIGLU_I_TRUE) the same arithmetic as hop_mx_gemm on the kept m16
// row tiles (M_MASK bit m) and K32 chunks (KK_END) only. The padded W13 rows /
// W2 K chunks carry zero weights and e8m0 scale 2^0, so their fp32 contribution
// is exact zero and every kept product/accumulation is unchanged (bit-identical;
// the skipped acc tiles stay the zero they were initialised with). Mirrors the
// HOP_MOE_WPACK layout switch.
template <int MT, int KK_END = 4, uint32_t M_MASK = 0xFFFFFFFFu>
__device__ __forceinline__ void hop_mx_gemm_trim(float (&acc)[MT][4],
                                                 uint32_t waddr, uint32_t sfa_chunk,
                                                 uint32_t baddr, uint32_t sfb_chunk) {
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  uint32_t sa_word[2 * MT];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r0 = m * 16 + gid, r1 = r0 + 8;
    sa_word[2 * m] = hop_ld_u32(sfa_chunk + 16u * (r0 & 31) + 4u * (r0 >> 5));
    sa_word[2 * m + 1] =
        hop_ld_u32(sfa_chunk + 16u * (r1 & 31) + 4u * (r1 >> 5));
  }
  uint32_t const sb0w = hop_ld_u32(sfb_chunk + 16u * (2 * tig));
  uint32_t const sb1w = hop_ld_u32(sfb_chunk + 16u * (2 * tig + 1));
#pragma unroll
  for (int kk = 0; kk < KK_END; kk++) { // K 32 chunks
    int const j = kk;
    int const kb = kk * 32;
    uint32_t const b0 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 4 * tig));
    uint32_t const b1 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 16 + 4 * tig));
    float const sb0 = __uint_as_float(((sb0w >> (8 * j)) & 255u) << 23);
    float const sb1 = __uint_as_float(((sb1w >> (8 * j)) & 255u) << 23);
#if HOP_MOE_WPACK
#if HOP_MOE_WPACK64
    uint32_t const wb = waddr + (uint32_t)lane * 8u + (uint32_t)(kk * 256);
#else
    uint32_t const wb = waddr + (uint32_t)lane * 4u + (uint32_t)(kk * 256);
#endif
#else
    uint32_t const wbase = waddr + (uint32_t)(kb / 2 + 2 * tig);
#endif
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (!((M_MASK >> m) & 1u)) continue;
      int const r0 = m * 16 + gid, r1 = r0 + 8;
      uint32_t const sa0 = (sa_word[2 * m] >> (8 * j)) & 255u;
      uint32_t const sa1 = (sa_word[2 * m + 1] >> (8 * j)) & 255u;
      float const sa0f = __uint_as_float(sa0 << 23);
      float const sa1f = __uint_as_float(sa1 << 23);
#if HOP_MOE_WPACK
#if HOP_MOE_WPACK64
      uint2 const ww = hop_ld_u64(wb + (uint32_t)(m * 1024));
      uint32_t const raw0 = ww.x, raw1 = ww.y;
#else
      uint32_t const raw0 = hop_ld_u32(wb + (uint32_t)(m * 1024));
      uint32_t const raw1 = hop_ld_u32(wb + (uint32_t)(m * 1024 + 128));
#endif
      uint32_t const a[4] = {hop_e2m1x4_e4m3x4(raw0),
                             hop_e2m1x4_e4m3x4(raw1),
                             hop_e2m1x4_e4m3x4(raw0 >> 16),
                             hop_e2m1x4_e4m3x4(raw1 >> 16)};
#else
      uint32_t const a[4] = {
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + (uint32_t)r0 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + (uint32_t)r1 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + 8u + (uint32_t)r0 * 64u)),
          hop_e2m1x4_e4m3x4(hop_ld_u16(wbase + 8u + (uint32_t)r1 * 64u))};
#endif
      float tmp[4];
      hop_mma_e4m3(tmp, a, b0, b1);
      // C layout: tmp0 (r0, c0), tmp1 (r0, c1), tmp2 (r1, c0), tmp3 (r1, c1)
      acc[m][0] = fmaf(tmp[0], sa0f * sb0, acc[m][0]);
      acc[m][1] = fmaf(tmp[1], sa0f * sb1, acc[m][1]);
      acc[m][2] = fmaf(tmp[2], sa1f * sb0, acc[m][2]);
      acc[m][3] = fmaf(tmp[3], sa1f * sb1, acc[m][3]);
    }
  }
}

#if HOP_MOE_TRIM
// Compact trim layouts (weights.py hop_wtrim_piece13 / hop_wtrim_piece2):
// LAYOUT 0 (W13): piece bytes [m=8][kk=4][half_row=2][lane=32][half_pair=2][byte=2]
//   with m order [gate0,up0,gate1,up1,gate2,up2,gate3,up3]; waddr includes the
//   M-half base (mh * 1024) and the per-atom piece stride; kk stride 256,
//   m stride 2048 (m*2048 + mh*1024 = (2m + mh) * 1024).
// LAYOUT 1 (W2): piece bytes [kk=4][m=8][half_row=2][lane=32][half_pair=2][byte=2];
//   waddr includes mh * 1024; kk stride 2048, m stride 256.
// Same MMA / fmaf order and same scale addresses as hop_mx_gemm_trim.
// SA_HALF (DSV41_W13_SCALE_HALF): the compact 256-B half scale chunk of a
// split32 W13 item: 32 rows x 8 B (gate word at +0, up word at +4), 8 B a row;
// the caller passes sfa_chunk + 4 * mh. Only the 0..31 rows (MT tiles 0,1)
// are live for a split item; the m = 2,3 reads are masked and wrap inside the
// 256-B chunk (r & 31, no r >> 5 term), so their values are never used.
template <int MT, int KK_END, uint32_t M_MASK, int LAYOUT, bool SA_HALF = false>
__device__ __forceinline__ void hop_mx_gemm_v2(float (&acc)[MT][4], uint32_t waddr,
                                               uint32_t sfa_chunk, uint32_t baddr,
                                               uint32_t sfb_chunk) {
  constexpr int KSTRIDE = LAYOUT == 0 ? 256 : 2048;
  constexpr int MSTRIDE = LAYOUT == 0 ? 2048 : 256;
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  uint32_t sa_word[2 * MT];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r0 = m * 16 + gid, r1 = r0 + 8;
    if constexpr (SA_HALF) {
      sa_word[2 * m] = hop_ld_u32(sfa_chunk + 8u * (r0 & 31));
      sa_word[2 * m + 1] = hop_ld_u32(sfa_chunk + 8u * (r1 & 31));
    } else {
      sa_word[2 * m] = hop_ld_u32(sfa_chunk + 16u * (r0 & 31) + 4u * (r0 >> 5));
      sa_word[2 * m + 1] =
          hop_ld_u32(sfa_chunk + 16u * (r1 & 31) + 4u * (r1 >> 5));
    }
  }
  uint32_t const sb0w = hop_ld_u32(sfb_chunk + 16u * (2 * tig));
  uint32_t const sb1w = hop_ld_u32(sfb_chunk + 16u * (2 * tig + 1));
#pragma unroll
  for (int kk = 0; kk < KK_END; kk++) { // K 32 chunks
    int const j = kk;
    int const kb = kk * 32;
    uint32_t const b0 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 4 * tig));
    uint32_t const b1 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 16 + 4 * tig));
    float const sb0 = __uint_as_float(((sb0w >> (8 * j)) & 255u) << 23);
    float const sb1 = __uint_as_float(((sb1w >> (8 * j)) & 255u) << 23);
#if HOP_MOE_WPACK64
    uint32_t const wb = waddr + (uint32_t)lane * 8u + (uint32_t)(kk * KSTRIDE);
#else
    uint32_t const wb = waddr + (uint32_t)lane * 4u + (uint32_t)(kk * KSTRIDE);
#endif
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (!((M_MASK >> m) & 1u)) continue;
      int const r0 = m * 16 + gid, r1 = r0 + 8;
      uint32_t const sa0 = (sa_word[2 * m] >> (8 * j)) & 255u;
      uint32_t const sa1 = (sa_word[2 * m + 1] >> (8 * j)) & 255u;
      float const sa0f = __uint_as_float(sa0 << 23);
      float const sa1f = __uint_as_float(sa1 << 23);
#if HOP_MOE_WPACK64
      uint2 const ww = hop_ld_u64(wb + (uint32_t)(m * MSTRIDE));
      uint32_t const raw0 = ww.x, raw1 = ww.y;
#else
      uint32_t const raw0 = hop_ld_u32(wb + (uint32_t)(m * MSTRIDE));
      uint32_t const raw1 = hop_ld_u32(wb + (uint32_t)(m * MSTRIDE + 128));
#endif
      uint32_t const a[4] = {hop_e2m1x4_e4m3x4(raw0),
                             hop_e2m1x4_e4m3x4(raw1),
                             hop_e2m1x4_e4m3x4(raw0 >> 16),
                             hop_e2m1x4_e4m3x4(raw1 >> 16)};
      float tmp[4];
      hop_mma_e4m3(tmp, a, b0, b1);
      acc[m][0] = fmaf(tmp[0], sa0f * sb0, acc[m][0]);
      acc[m][1] = fmaf(tmp[1], sa0f * sb1, acc[m][1]);
      acc[m][2] = fmaf(tmp[2], sa1f * sb0, acc[m][2]);
      acc[m][3] = fmaf(tmp[3], sa1f * sb1, acc[m][3]);
    }
  }
}
#endif
// (DSV41_DRAFT_MOE_E4M3) the same block-32 MXFP8 GEMM with the routed weight
// piece pre-expanded to exact e4m3 bytes in weights.py's fragment order
// (hop_mx_gemm_e4m3_w13 / _w2). A = 128 rows x 128 e4m3 (16 KB, or the 8 KB /
// 4 KB compact trim prefix) in a raw SWIZZLE_NONE TMA copy; each lane reads its
// four a[4] words with one conflict-free 128-bit shared load. B, the e8m0
// scales, the MMA order (two f16 HMMA.16816 per K32 chunk) and the fp32 fmaf
// order are identical to hop_mx_gemm_v2: the same bits.
// W13 piece byte layout [m=4][mh=2][kk=4][lane=32][word=4][byte=4] (mh 0 gate,
// 1 up; p = 2*m + mh, waddr includes mh*2048). W2 byte layout
// [kk=4][mh=2][m=4][lane=32][word=4][byte=4] (waddr includes mh*2048).
template <int MT, int KK_END, uint32_t M_MASK, bool W2, bool SA_HALF = false>
__device__ __forceinline__ void hop_mx_gemm_e4m3_impl(float (&acc)[MT][4],
                                                      uint32_t waddr,
                                                      uint32_t sfa_chunk,
                                                      uint32_t baddr,
                                                      uint32_t sfb_chunk) {
  int const lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
  uint32_t sa_word[2 * MT];
#pragma unroll
  for (int m = 0; m < MT; m++) {
    int const r0 = m * 16 + gid, r1 = r0 + 8;
    if constexpr (SA_HALF) {
      sa_word[2 * m] = hop_ld_u32(sfa_chunk + 8u * (r0 & 31));
      sa_word[2 * m + 1] = hop_ld_u32(sfa_chunk + 8u * (r1 & 31));
    } else {
      sa_word[2 * m] = hop_ld_u32(sfa_chunk + 16u * (r0 & 31) + 4u * (r0 >> 5));
      sa_word[2 * m + 1] =
          hop_ld_u32(sfa_chunk + 16u * (r1 & 31) + 4u * (r1 >> 5));
    }
  }
  uint32_t const sb0w = hop_ld_u32(sfb_chunk + 16u * (2 * tig));
  uint32_t const sb1w = hop_ld_u32(sfb_chunk + 16u * (2 * tig + 1));
#pragma unroll
  for (int kk = 0; kk < KK_END; kk++) { // K 32 chunks
    int const j = kk;
    int const kb = kk * 32;
    uint32_t const b0 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 4 * tig));
    uint32_t const b1 = hop_ld_u32(hop_swz_addr(baddr, gid, kb + 16 + 4 * tig));
    HopF16B const bf = hop_cvt_b_e4m3(b0, b1);
    float const sb0 = __uint_as_float(((sb0w >> (8 * j)) & 255u) << 23);
    float const sb1 = __uint_as_float(((sb1w >> (8 * j)) & 255u) << 23);
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (!((M_MASK >> m) & 1u)) continue;
      int const r0 = m * 16 + gid, r1 = r0 + 8;
      uint32_t const sa0 = (sa_word[2 * m] >> (8 * j)) & 255u;
      uint32_t const sa1 = (sa_word[2 * m + 1] >> (8 * j)) & 255u;
      float const sa0f = __uint_as_float(sa0 << 23);
      float const sa1f = __uint_as_float(sa1 << 23);
      uint32_t const addr =
          waddr + (uint32_t)(W2 ? kk * 4096 + m * 512 : m * 4096 + kk * 512) +
          (uint32_t)(lane * 16);
      uint4 const aw = hop_ld_u128(addr);
      uint32_t const a[4] = {aw.x, aw.y, aw.z, aw.w};
      float tmp[4];
      hop_mma_e4m3_f16b(tmp, a, bf);
      // C layout: tmp0 (r0, c0), tmp1 (r0, c1), tmp2 (r1, c0), tmp3 (r1, c1)
      acc[m][0] = fmaf(tmp[0], sa0f * sb0, acc[m][0]);
      acc[m][1] = fmaf(tmp[1], sa0f * sb1, acc[m][1]);
      acc[m][2] = fmaf(tmp[2], sa1f * sb0, acc[m][2]);
      acc[m][3] = fmaf(tmp[3], sa1f * sb1, acc[m][3]);
    }
  }
}
template <int MT, int KK_END = 4, uint32_t M_MASK = 0xFFFFFFFFu, bool SA_HALF = false>
__device__ __forceinline__ void hop_mx_gemm_e4m3_w13(float (&acc)[MT][4],
                                                     uint32_t waddr,
                                                     uint32_t sfa_chunk,
                                                     uint32_t baddr,
                                                     uint32_t sfb_chunk) {
  hop_mx_gemm_e4m3_impl<MT, KK_END, M_MASK, false, SA_HALF>(acc, waddr, sfa_chunk, baddr, sfb_chunk);
}
template <int MT, int KK_END = 4, uint32_t M_MASK = 0xFFFFFFFFu>
__device__ __forceinline__ void hop_mx_gemm_e4m3_w2(float (&acc)[MT][4],
                                                    uint32_t waddr,
                                                    uint32_t sfa_chunk,
                                                    uint32_t baddr,
                                                    uint32_t sfb_chunk) {
  hop_mx_gemm_e4m3_impl<MT, KK_END, M_MASK, true>(acc, waddr, sfa_chunk, baddr, sfb_chunk);
}
#endif // STATIC_HOPPER
// fresh ring (and accumulator) barriers between parts whose stage counts differ
// (the phase switch, shared down, a polled gemm_tile); the caller resets its
// stage counters
__device__ __forceinline__ void ring_reinit(bool acc_too, int full_arrivals = 1,
                                            int empty_arrivals = 2,
                                            int acc_full_arrivals = 2) {
  uint32_t const full0 = rt.full0, empty0 = rt.empty0,
                 acc_full0 = rt.acc_full0, acc_empty0 = rt.acc_empty0;
  for (int st = 0; st < SMAX; st++) {
    mbar_inval(full0 + 8 * st);
    mbar_init(full0 + 8 * st, full_arrivals);
    mbar_inval(empty0 + 8 * st);
    mbar_init(empty0 + 8 * st, empty_arrivals);
  }
  if (acc_too) {
    for (int s_ = 0; s_ < 4; s_++) {
      mbar_inval(acc_full0 + 8 * s_);
      mbar_init(acc_full0 + 8 * s_, acc_full_arrivals);
      mbar_inval(acc_empty0 + 8 * s_);
      mbar_init(acc_empty0 + 8 * s_, 128);
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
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
  int trim_last = 0; // (DSV41_SWIGLU_I_TRUE) W13 item whose padded rows are skipped
#if HOP_MOE_TRIM
#if SWIGLU_W13_SPLIT32
  int wsub = -1; // >= 0: 32-feature sub-piece (4 KB box at row wsub*64 of the piece)
#endif
  CUtensorMap const *wtrim = nullptr, *wtrim2 = nullptr; // trimmed W13 maps (4 KB pieces)
#endif
  CUtensorMap const *wmap2;  // kind 1: the weight, two pieces per box
  CUtensorMap const *sfmap2; // kind 1: the scales, two chunks per box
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
          bool DOUBLE_ARRIVE = false, bool W_E4M3 = false>
__device__ __forceinline__ void load_job(TileJob const &j,
                                         uint32_t base,
                                         int &g,
                                         int par = -1,
                                         int s0 = 0,
                                         int s1 = 1 << 20 STAGE_STAMP_PARAM) {
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
  int st = g % SMAX;
  uint32_t ph = ((g / SMAX) - 1) &
                1; // stage slot and its `empty` parity, advanced as g advances
  int const send = j.nst < s1 ? j.nst : s1;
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
      mbar_wait(empty0 + 8 * st, ph);
    }
    STAGE_STAMP(s == s0)
    uint32_t const full = full0 + 8 * st, dst = base + st * FSTAGE;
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
#if HOP_MOE_TRIM
#if SWIGLU_W13_SPLIT32
      bool const wsplit = j.wsub >= 0;
      bool const wtrim = (wsplit || j.trim_last) && j.wtrim != nullptr;
      int const wrow = wsplit ? j.wsub * 64 : 0; // box row coordinate of the 4 KB half
#else
      bool const wtrim = j.trim_last && j.wtrim != nullptr;
      int const wrow = 0;
#endif
      int const pbytes = wtrim ? (W_E4M3 ? 8192 : 4096) : PIECE_BYTES;
      CUtensorMap const *const wmI =
          wtrim ? j.wtrim : (na == 2 ? j.wmap2 : j.wmap);
      CUtensorMap const *const wm2 =
          wtrim ? j.wtrim2 : j.wmap2;
#else
      int const pbytes = PIECE_BYTES;
      int const wrow = 0;
      CUtensorMap const *const wmI = na == 2 ? j.wmap2 : j.wmap;
#endif
#if W13_SCALE_HALF
      // (DSV41_W13_SCALE_HALF) a W13 scale atom is a 256-B half chunk (the sfh map box, both MXFP4
      // and e4m3 W13 jobs: the only WSF=true load_job callers are swiglu_moe_experts' W13 loaders).
      constexpr uint32_t SFB = WSF ? 256u : (uint32_t)SF_CHUNK;
#else
      constexpr uint32_t SFB = (uint32_t)SF_CHUNK;
#endif
      mbar_expect(full, na * (pbytes + (WSF ? SFB : 0) + TW * 128));
      uint32_t const sf_dst = base + OFF_WSF + st * 2 * SF_CHUNK;
      if (na == 2) {
#if HOP_MOE_TRIM
        tma3(wm2, full, dst, 0, wrow, j.tile0 + 2 * s, EVICT_FIRST);
#else
        tma3(j.wmap2, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
#endif
        if constexpr (WSF) {
          tma3(j.sfmap2, full, sf_dst, 0, 0, j.chunk0 + 2 * s, EVICT_FIRST);
        }
      } else {
        tma3(wmI, full, dst, 0, wrow, j.tile0 + 2 * s, EVICT_FIRST);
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
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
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
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
  int st = g % SMAX;
  uint32_t ph = ((g / SMAX) - 1) & 1;
  for (int s = 0; s < n; s++, g++) {
    if (g >= SMAX) {
      mbar_wait(empty0 + 8 * st, ph);
    }
    uint32_t const full = full0 + 8 * st, dst = base + st * FSTAGE;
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
        tma3(j.wmap2, full, dst, 0, 0, j.tile0 + 2 * s, EVICT_FIRST);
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
  uint32_t const full0 = rt.full0;
  int st = g % SMAX;
  for (int s = 0; s < n; s++) {
    uint32_t const full = full0 + 8 * st, dst = base + st * FSTAGE + W_STAGE;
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
#ifndef GT_ISSUER_FREE
// (round23, default off) STATIC_HOPPER gemm_tile: the two issuer warps own
// alternate ring stages (stage s: parity s & 1). Under SMAX = 4 every slot is
// filled and released for one parity at a time, so the non-owning warp need
// not wait on `full` or arrive on `empty` for the other parity's stages (its
// tight try_wait spin otherwise shares an SMSP with the epilogue). The owning
// warp makes the ring's two `empty` arrivals itself after its reads, exactly
// as gemm_fp8_tile's FP8_ISSUER_FREE does for its two M-half warps. Same
// stages, ldmatrix/MMA order, accumulator stores and acc_full protocol;
// bit-exact. (ROWS = 128 and 64, and every STATIC_HOPPER gemm_tile mode use
// the same issue_job; the non-Hopper path is untouched.)
#define GT_ISSUER_FREE 0
#endif
// timing build: *stamp = when the job's first stage has landed
template <int ROWS = 128>
__device__ __forceinline__ int issue_job(TileJob const &j,
                                         uint32_t base,
                                         uint32_t tb,
                                         int iss,
                                         int g,
                                         int a STAGE_STAMP_PARAM) {
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
#if STATIC_HOPPER
  // whole warp (all 32 lanes call it): mma.sync bf16, 128-B swizzled tiles
  constexpr int MT = ROWS / 16;
  int const lane = threadIdx.x & 31;
  // (attn-sass) ldmatrix fragments: lanes 0-7/8-15/16-23/24-31 address the four
  // 8x8 b16 matrices of an m16 x k16 tile: rows 0-7 / 8-15 x 16-B chunks
  // (2k, 2k+1) of the 128-B swizzled row; B x2 uses lanes 0-15 (its lanes
  // 16..31 addresses are ignored). Same words as the scalar hop_ld_u32 loads.
  int const jA = (lane >> 3) & 3, r8 = lane & 7, jB = jA & 1;
  uint32_t const aRow = (uint32_t)(((jA & 1) * 8 + r8) * 128);
  uint32_t const aSwz = (uint32_t)((jA >> 1) ^ r8) << 4;
  uint32_t const bRow = (uint32_t)r8 * 128;
  uint32_t const bSwz = (uint32_t)(jB ^ r8) << 4;
  float acc[MT][4] = {};
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
#if GT_ISSUER_FREE
    if (!mine) { // the other parity's stage: nothing to read or signal
#ifdef STATIC_TIMING_BUILD
      STAGE_STAMP(s == 0)
#endif
      continue;
    }
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    STAGE_STAMP(s == 0)
#else
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    STAGE_STAMP(s == 0)
    if (!mine) {
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(empty0 + 8 * st);
      }
      continue;
    }
#endif
    uint32_t const wst = base + st * FSTAGE, ast = base + st * FSTAGE + W_STAGE;
    // (attn-sass 01b) fully unroll at/k with the ldmatrix loads: one 128x128
    // bf16 stage is ~72 LDSM + 64 HMMA + address (the m offsets are immediate);
    // more ILP than the rolled form, code ~2.5 KB per gemm_tile node.
#pragma unroll
    for (int at = 0; at < 2; at++) { // two K 64 halves (ROWS x 128 B weight,
                                     // TW x 128 B activation)
      uint32_t const wp = wst + at * ROWS * 128, ap = ast + at * (TW * 128);
#pragma unroll
      for (int k = 0; k < 4; k++) { // 4 k16 steps
        // k-th 32-B pair of 16-B chunks in the 128-B row: (k << 5) bytes
        uint32_t const kw = (uint32_t)(k << 5);
        uint32_t b[2];
        hop_ldsm_x2(ap + bRow + (bSwz ^ kw), b);
#pragma unroll
        for (int m = 0; m < MT; m++) {
          uint32_t a[4];
          hop_ldsm_x4(wp + aRow + (uint32_t)(m * 16 * 128) + (aSwz ^ kw), a);
          hop_mma_bf16(acc[m], a, b[0], b[1]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) {
#if GT_ISSUER_FREE
      mbar_arrive(empty0 + 8 * st); // `empty` count 2: both arrivals from the
      mbar_arrive(empty0 + 8 * st); // owning warp (the other parity never reads)
#else
      mbar_arrive(empty0 + 8 * st); // `empty` count 2: this issuer's MMAs
                                    // done + the other issuer's arrive
#endif
    }
  }
  hop_store_acc<MT>(base, iss, a, acc);
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(rt.acc_full0 + 8 * a); // `acc_full` count 2
  }
#else
  uint32_t const acc = tb + TW * a + ACC_STAGES * TW * iss;
  bool first = true;
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    fence_after();
    STAGE_STAMP(s == 0)
    // the issuer that does not own this stage arrives on `empty` once it has
    // seen the fill: the loader re-arms the slot only after BOTH issuers passed
    // it (otherwise an issuer 5+ stages behind waits for a `full` phase that
    // already completed twice: deadlock)
    if (!mine) {
      mbar_arrive(empty0 + 8 * st);
      continue;
    }
    uint32_t const wst = base + st * FSTAGE, ast = base + st * FSTAGE + W_STAGE;
    for (int at = 0; at < 2; at++) { // two 64-column halves of K 128 (ROWS x
                                     // 128 B each; T x 128 B of the
                                     // activation), 4 MMAs of K 16 each
      uint64_t const dw = mkdesc(wst + at * ROWS * 128),
                     dx = mkdesc(ast + at * (TW * 128));
      for (int k = 0; k < 4; k++) {
        mma_bf16<ROWS>(
            acc, dw + 2 * k, dx + 2 * k, (first && k == 0) ? 0u : 1u);
      }
      first = false;
    }
    tc_commit(empty0 + 8 * st); // `empty` count 2: the owning issuer's MMAs
                                // done + the other issuer's arrive
  }
  tc_commit(rt.acc_full0 + 8 * a); // `acc_full` count 2: every job gives both
                                   // issuers at least one stage / piece
#endif
  return g;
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
template <bool W_E4M3 = false, bool TRIM = false,
          uint32_t TRIM_M_MASK = 0xFFFFFFFFu>
__device__ __forceinline__ int
    issue_job_warp(TileJob const &j,
                   uint32_t base,
                   uint32_t tb,
                   int iss,
                   int g,
                   int a,
                   int mh,
                   uint32_t sfb_base STAGE_STAMP_PARAM) {
  uint32_t const full0 = rt.full0, empty0 = rt.empty0;
#if STATIC_HOPPER
  // kind 1 (MXFP4 weight piece x e4m3 z_q, block 32): whole warp, one M half
  // of the 128 output rows (mh 0: rows 0..63, 1: rows 64..127). The z_q
  // scale chunks sit at HOP_ZQ_OFF (phase_switch's TMA / front-hoist).
  int const lane = threadIdx.x & 31;
  float acc[4][4] = {};
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    STAGE_STAMP(s == 0)
    if (!mine) {
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(empty0 + 8 * st);
      }
      continue;
    }
    int const na = (j.natoms - 2 * s < 2) ? j.natoms - 2 * s : 2;
    for (int at = 0; at < na; at++) {
      int const atom = 2 * s + at;
      uint32_t const baddr =
          base + st * FSTAGE + W_STAGE + (uint32_t)at * (TW * 128);
#if W13_SCALE_HALF
      // (DSV41_W13_SCALE_HALF) half chunks: one 256-B chunk an atom packed in the stage's scale
      // slot (at*256); mh picks the gate (+0) or up (+4) 4-B word of each 8-B row; the sub-piece
      // is the TMA source chunk (no wsub offset).
      uint32_t const sfa =
          base + OFF_WSF + st * 2 * SF_CHUNK + (uint32_t)(at * 256 + mh * 4);
#else
      uint32_t const sfa =
          base + OFF_WSF + (st * 2 + at) * SF_CHUNK + (uint32_t)(mh * 8);
#endif
      uint32_t const sfb = base + HOP_ZQ_OFF + (j.k0 + atom) * HOP_MOE_SF_B;
#if HOP_MOE_TRIM
      // compact layout: W13 m-order [gate0,up0,gate1,up1,...]; the M half is
      // mh*1024 and each m tile is 2048 B. A 32-feature sub-item (j.wsub >= 0)
      // is the 4 KB half of the piece at row wsub*64: at*4096 in the stage,
      // same mh*1024/m*2048 fragment addressing, and its scale rows are the
      // chunk row blocks mh + 2*wsub (sfa + 4*wsub); the trimmed last item is
      // the same 4 KB layout with wsub=0.
#if SWIGLU_W13_SPLIT32
      bool const split = j.wsub >= 0;
      bool const use32 = split || j.trim_last;
      constexpr bool SA_HALF = W13_SCALE_HALF != 0;
#if W13_SCALE_HALF
      uint32_t const sfa_j = sfa;   // the sub-piece is the TMA source chunk (no +4*wsub)
#else
      uint32_t const sfa_j = sfa + (uint32_t)(split ? j.wsub * 4 : 0);
#endif
      if constexpr (W_E4M3) {
        uint32_t const waddr = base + st * FSTAGE +
                               (uint32_t)(at * (use32 ? 8192u : 16384u)) +
                               (uint32_t)(mh * 2048);
        if constexpr (TRIM) {
          if (use32) {
            hop_mx_gemm_e4m3_w13<4, 4, (uint32_t)TRIM_M_MASK, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
          } else {
            hop_mx_gemm_e4m3_w13<4, 4, 0xFu, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
          }
        } else {
          hop_mx_gemm_e4m3_w13<4, 4, 0xFu, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
        }
      } else {
        uint32_t const waddr = base + st * FSTAGE +
                               (uint32_t)(at * (use32 ? 4096u : 8192u)) +
                               (uint32_t)(mh * 1024);
        if constexpr (TRIM) {
          if (use32) {
            hop_mx_gemm_v2<4, 4, (uint32_t)TRIM_M_MASK, 0, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
          } else {
            hop_mx_gemm_v2<4, 4, 0xFu, 0, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
          }
        } else {
          hop_mx_gemm_v2<4, 4, 0xFu, 0, SA_HALF>(acc, waddr, sfa_j, baddr, sfb);
        }
      }
#else
      if constexpr (W_E4M3) {
        uint32_t const waddr = base + st * FSTAGE +
                               (uint32_t)(j.trim_last ? at * 8192u : at * 16384u) +
                               (uint32_t)(mh * 2048);
        if constexpr (TRIM) {
          if (j.trim_last) {
            hop_mx_gemm_e4m3_w13<4, 4, (uint32_t)TRIM_M_MASK>(acc, waddr, sfa, baddr, sfb);
          } else {
            hop_mx_gemm_e4m3_w13<4, 4, 0xFu>(acc, waddr, sfa, baddr, sfb);
          }
        } else {
          hop_mx_gemm_e4m3_w13<4, 4, 0xFu>(acc, waddr, sfa, baddr, sfb);
        }
      } else {
        uint32_t const waddr = base + st * FSTAGE +
                               (uint32_t)(j.trim_last ? at * 4096u : at * 8192u) +
                               (uint32_t)(mh * 1024);
        if constexpr (TRIM) {
          if (j.trim_last) {
            hop_mx_gemm_v2<4, 4, (uint32_t)TRIM_M_MASK, 0>(acc, waddr, sfa, baddr, sfb);
          } else {
            hop_mx_gemm_v2<4, 4, 0xFu, 0>(acc, waddr, sfa, baddr, sfb);
          }
        } else {
          hop_mx_gemm_v2<4, 4, 0xFu, 0>(acc, waddr, sfa, baddr, sfb);
        }
      }
#endif
#else
      if constexpr (W_E4M3) {
        uint32_t const waddr = base + st * FSTAGE + (uint32_t)at * 16384u +
                               (uint32_t)(mh * 2048);
        if constexpr (TRIM) {
          if (j.trim_last) {
            hop_mx_gemm_e4m3_w13<4, 4, TRIM_M_MASK>(acc, waddr, sfa, baddr, sfb);
          } else {
            hop_mx_gemm_e4m3_w13<4, 4, 0xFu>(acc, waddr, sfa, baddr, sfb);
          }
        } else {
          hop_mx_gemm_e4m3_w13<4, 4, 0xFu>(acc, waddr, sfa, baddr, sfb);
        }
      } else {
        uint32_t const waddr = base + st * FSTAGE + (uint32_t)at * 8192u +
                               (uint32_t)(mh * 4096); // packed MXFP4 piece, M half
        if constexpr (TRIM) {
          if (j.trim_last) {
            hop_mx_gemm_trim<4, 4, TRIM_M_MASK>(acc, waddr, sfa, baddr, sfb);
          } else {
            hop_mx_gemm<4>(acc, waddr, sfa, baddr, sfb);
          }
        } else {
          hop_mx_gemm<4>(acc, waddr, sfa, baddr, sfb);
        }
      }
#endif
    }
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(empty0 + 8 * st);
    }
  }
  hop_store_acc<4>(base, iss, a, acc, mh * 64);
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(rt.acc_full0 + 8 * a);
  }
#else
  (void)mh;
  uint32_t const acc = tb + TW * a + ACC_STAGES * TW * iss;
  bool first = true;
  for (int s = 0; s < j.nst; s++, g++) {
    bool const mine = (s & 1) == iss;
    int const st = g % SMAX;
    mbar_wait(full0 + 8 * st, (g / SMAX) & 1);
    fence_after();
    STAGE_STAMP(s == 0)
    // the issuer that does not own this stage arrives on `empty` once it has
    // seen the fill: the loader re-arms the slot only after BOTH issuers passed
    // it (otherwise an issuer 5+ stages behind waits for a `full` phase that
    // already completed twice: deadlock)
    bool const one = issuer_lane<true>(); // the elected lane that issues
    if (!mine) {
      if (one) {
        mbar_arrive(empty0 + 8 * st);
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
      tc_commit(empty0 + 8 * st); // `empty` count 2: the owning issuer's
                                  // MMAs done + the other issuer's arrive
    }
  }
  if (issuer_lane<true>()) {
    tc_commit(rt.acc_full0 + 8 * a); // `acc_full` count 2: every job gives both
                                     // issuers at least one stage / piece
  }
#endif
  return g;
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
#if STATIC_HOPPER
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, lgrp = warp & 3;
  int const row =
      (ROWS == 128) ? lgrp * 32 + lane : (lane < 16 ? lgrp * 16 + lane : -1);
  mbar_wait(rt.acc_full0 + 8 * a, parity);
  if (row >= 0) {
    uint32_t const s0 =
        rt.smp32 +
        (uint32_t)(HOP_ACC_OFF +
                   ((0 * ACC_STAGES + a) * 128 + row) * HOP_ACC_STRIDE * 4);
    uint32_t const s1 =
        rt.smp32 +
        (uint32_t)(HOP_ACC_OFF +
                   ((1 * ACC_STAGES + a) * 128 + row) * HOP_ACC_STRIDE * 4);
#pragma unroll
    for (int t = 0; t < TW; t += 2) {
      if (t + 1 < T) {
        float2 const x = hop_ld_f2(s0 + 4u * t), y = hop_ld_f2(s1 + 4u * t);
        v[t] = x.x + y.x;
        v[t + 1] = x.y + y.y;
      } else if (t < T) {
        v[t] = hop_ld_f(s0 + 4u * t) + hop_ld_f(s1 + 4u * t);
        v[t + 1] = 0.f;
      } else {
        v[t] = v[t + 1] = 0.f;
      }
    }
  } else {
#pragma unroll
    for (int t = 0; t < TW; t++) {
      v[t] = 0.f;
    }
  }
  mbar_arrive(rt.acc_empty0 + 8 * a); // 128 arrivals
  return row;
#else
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, lgrp = warp & 3;
  int const row =
      (ROWS == 128) ? lgrp * 32 + lane : (lane < 16 ? lgrp * 16 + lane : -1);
  mbar_wait(rt.acc_full0 + 8 * a, parity);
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
  mbar_arrive(rt.acc_empty0 + 8 * a); // 128 arrivals
  return row;
#endif
}

#if STATIC_HOPPER
// swiglu's Hopper epilogue runs on two warps (64 threads, statically
// partitioned M): each thread drains two rows, etid and etid + 64. acc_empty's
// init count stays 128, so every thread arrives twice.
__device__ __forceinline__ void hop_wait_acc_full(int a, int parity) {
  mbar_wait(rt.acc_full0 + 8 * a, parity);
}
__device__ __forceinline__ void hop_read_acc_row(int a, int row, float (&v)[TW]) {
  uint32_t const s0 =
      rt.smp32 +
      (uint32_t)(HOP_ACC_OFF +
                 ((0 * ACC_STAGES + a) * 128 + row) * HOP_ACC_STRIDE * 4);
  uint32_t const s1 =
      rt.smp32 +
      (uint32_t)(HOP_ACC_OFF +
                 ((1 * ACC_STAGES + a) * 128 + row) * HOP_ACC_STRIDE * 4);
#pragma unroll
  for (int t = 0; t < TW; t += 2) {
    if (t + 1 < T) {
      float2 const x = hop_ld_f2(s0 + 4u * t), y = hop_ld_f2(s1 + 4u * t);
      v[t] = x.x + y.x;
      v[t + 1] = x.y + y.y;
    } else if (t < T) {
      v[t] = hop_ld_f(s0 + 4u * t) + hop_ld_f(s1 + 4u * t);
      v[t + 1] = 0.f;
    } else {
      v[t] = v[t + 1] = 0.f;
    }
  }
}
// the matching vector reader of hop_store_acc8 (base is the shared window):
// physical chunk s holds logical cols 0..3, chunk 1 - s cols 4..7; two
// conflict-free LDS.128 per issuer per row (GW: TW = 8, asserted in config).
__device__ __forceinline__ void hop_read_acc_row8(uint32_t base, int a, int row,
                                                  float (&v)[TW]) {
  int const s = (row >> 2) & 1;
  uint32_t const off0 =
      base + ((uint32_t)HOP_ACC_OFF +
              (uint32_t)((0 * ACC_STAGES + a) * 128 * TW * 4));
  uint32_t const off1 =
      base + ((uint32_t)HOP_ACC_OFF +
              (uint32_t)((1 * ACC_STAGES + a) * 128 * TW * 4));
  uint32_t const rowa = (uint32_t)(row * (TW * 4)) + (uint32_t)(s * 16);
  uint32_t const rowb = (uint32_t)(row * (TW * 4)) + (uint32_t)((1 - s) * 16);
  float4 x0, y0, x1, y1;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(x0.x), "=f"(x0.y), "=f"(x0.z), "=f"(x0.w)
               : "r"(off0 + rowa)
               : "memory");
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(y0.x), "=f"(y0.y), "=f"(y0.z), "=f"(y0.w)
               : "r"(off1 + rowa)
               : "memory");
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(x1.x), "=f"(x1.y), "=f"(x1.z), "=f"(x1.w)
               : "r"(off0 + rowb)
               : "memory");
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(y1.x), "=f"(y1.y), "=f"(y1.z), "=f"(y1.w)
               : "r"(off1 + rowb)
               : "memory");
  v[0] = x0.x + y0.x;
  v[1] = x0.y + y0.y;
  v[2] = x0.z + y0.z;
  v[3] = x0.w + y0.w;
  v[4] = x1.x + y1.x;
  v[5] = x1.y + y1.y;
  v[6] = x1.z + y1.z;
  v[7] = x1.w + y1.w;
}
__device__ __forceinline__ void hop_arrive_acc_empty2(int a) {
  mbar_arrive(rt.acc_empty0 + 8 * a);
  mbar_arrive(rt.acc_empty0 + 8 * a);
}
#endif

} // namespace static_mk
