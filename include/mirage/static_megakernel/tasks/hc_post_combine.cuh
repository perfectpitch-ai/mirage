// tasks/hc_post_combine.cuh -- the end of a DeepSeek-V4.1 sublayer, in one task
// type: the GPUs' partial sums land, the mHC post, and (NORM) the next
// sublayer's input. Task (q, t) of grid (Q, T, 1) = token t, columns [q C, q C
// + C), C = H / Q; thread v = 8 columns c .. c + 7:
//   s      = the GPUs' mailbox partials (bf16 or fp32), added in fp32 in GPU
//            order -> bf16 in registers before the post mix
//   R'_j   = bf16(post_j s + sum_i comb[i][j] R_i), rounded as SGLang's
//            _mhc_post_torch
//   NORM:  y = sum_j pre_j R'_j (fp32; pre = this sublayer's: model.py Block
//            collapses the next sublayer's input with it)
//          the sum of y^2 over the task's columns goes to ssq[t Q + q]
//          (0xFF before launch) in the fallback, or to DSM in cluster mode.
//          Cluster mode retains the fallback's four-way reduction order.
//          x = bf16(bf16(y) rsqrt(mean y^2 + eps) gamma), as SGLang's fused
//          norm (hc_pre.cuh)
// The coefficients are hc_coef's (its counter: a thread waits, then they stay in
// shared memory); R and gamma are loaded before the waits. Then the node's
// counter += 1 (EPOST, DSV41_EG_EPOST=1: its per-token word SELF::counter + t,
// params[7] = 1; non-cluster grid (Q, T, 1), Q > 1, used by engram_gate).
// DSV41_HC_ONE_TASK (Python: hc_post_combine_layer; default off): the fallback's grid
// (1, T, 1) -- ONE task per token does the four parts' work in order inside one CTA
// (hc_post_combine_one_task, below), with the same outputs.
#pragma once
#ifndef HCP_BATCH
#define HCP_BATCH 1 // 13.ar.219: the Q part sums polled with every load in flight
#endif
// (HCP_VPOLL, default on since 13.ar.626; -DHCP_VPOLL=0 restores the acquire loop): poll the Q part sums of squares
// with 16-B relaxed loads, all parts in one vector load per round instead of Q acquire loads. The same words, the
// same sentinel checks, the same part-order sum; for Q a multiple of 4 (the model's Q=4). Same values, bit-identical.
#ifndef HCP_VPOLL
#define HCP_VPOLL 1
#endif
// (HC_SSQ_PAD, default ON since ar739; env DSV41_HC_SSQ_PAD=0 or -DHC_SSQ_PAD=0 disables): pad each
// token's Q sums of squares to its own 128-B line (32 floats) in the hc_ssq
// scratch (the buffer size is mirrored in static_megakernel.py). The Q tasks
// of one token still exchange their Q words in one 16-B vector; the tasks of
// different tokens no longer store and spin-poll one shared line. Same words,
// same sentinel checks, same part-order sum: bit-identical.
#ifndef HC_SSQ_PAD
#define HC_SSQ_PAD 1
#endif

#ifndef HCP_SLEEP_NS
// (13.ar.172) DIAGNOSTIC ONLY, never a default: a pure delay at the end of every hc_post_combine task. The node owns
// the launch tail on 4 of the 8 layer kinds (13.ar.154) and its sibling probe (13.ar.171) showed the window layer's
// sparse_attn has >5 us of slack, so the tail is the other candidate for what a window layer's span is made of.
#define HCP_SLEEP_NS 0
#endif

#ifndef HCP_FOLD_LD32_ROWS
// (ar721 HCP_FOLD_LD32_ROWS macro default 0; StaticMoE injects -DHCP_FOLD_LD32_ROWS=1 by default;
// DSV41_HCP_FOLD_LD32_ROWS=0 or -DHCP_FOLD_LD32_ROWS=0 disables) hcp_fold_send loads each routed row
// (8 fp32 = 32 B) with one 32-B relaxed vector load ld.relaxed.gpu.global.v4.u64 instead of two
// 16-B float4 loads: 12 -> 6 load instructions a thread (RK = 6). Alignment: the routed_rows
// buffer is 256-B aligned, the row stride is H * 4 = 20,480 B (H % 8 == 0) and a thread's column
// offset c = q * COLS + 8 v is 32-B aligned (COLS % 8 == 0). Same floats, same k = 0..RK-1 then
// p = 0..P-1 fp32 addition order: bit-identical.
#define HCP_FOLD_LD32_ROWS 0
#endif

#ifndef HCP_FOLD_LD32
// (C15 ar726 HCP_FOLD_LD32, default 0; env DSV41_HCP6_FOLD_LD32=1 -> -DHCP_FOLD_LD32=1) hcp_fold_send's
// P == 1 shared-part poll uses one 32-B relaxed vector load (ld.relaxed.gpu.global.v4.u64) instead of
// two 16-B loads (the same instruction as gemm_fp8_tile.cuh ldf8_poll32 / act_quant.cuh add_parts_ld32):
// the same bytes, the same two validf4 half tests and the same values/order. Requires H % 8 == 0;
// the 8-float (32-B) column offset c and the 32-B aligned fold_part keep every polled row unit aligned.
#define HCP_FOLD_LD32 0
#endif

#include "../core.cuh"
#include "hc_pre.cuh"
#ifdef HCP_WRITE_XQ
// (DSV41_STATIC_QUANT_IN_COMBINE, default off) x_q from the post: the next kernel's opening act_quant of x has no
// tasks there, and this post writes what it would have written -- act_quant.cuh's formula (per 32 columns a power-of-2
// scale, e4m3 values; the scale chunks after x_q) on the bf16 x values this task stores -- into the next kernel's x_q
// buffer (a graph tensor of this kernel, bound to that buffer). A task part holds H / Q columns, a whole number of
// 128-column blocks (H = 5120, Q = 4: 1280), and a thread 8 columns: a 32-column group is 4 lanes of a warp.
#include "act_quant.cuh"
#ifdef STATIC_X_FLAG
#error "HCP_WRITE_XQ: not with STATIC_X_FLAG (H1: the next kernel's x_q readers are not among its x readers)"
#endif
#endif

namespace static_mk {

#ifdef HCP_WRITE_XQ
// the 8 columns c .. c + 7 of token t (the bf16 x this thread stores, `xv`), columns [0, 8) of a 32-column group
// g = c / 32 lane 4 g + (c % 32) / 8 of its warp: x_q's 8 bytes, and by the first 6 lanes of each 128-column block
// the scale lines act_quant's task t writes (xq_scale_line). The same arithmetic on the same bf16 values as
// act_quant_task: amax over the thread's 8, then over the group's 4 lanes (a maximum: the order is free), the
// exponent, the e4m3 values; the scale word from the 4 groups' first lanes (xq_scale_word<16>). Every lane of the
// warp calls it (its shuffles), whole warps only
template <int K>
__device__ __forceinline__ void hcp_write_xq8(unsigned char *xq, int c, int t, uint4 const &xv) {
  static_assert(K % 128 == 0, "hcp_write_xq8: whole 128-column blocks");
  __nv_bfloat16 const *xb = reinterpret_cast<__nv_bfloat16 const *>(&xv);
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    v[k] = __bfloat162float(xb[k]);
    amax = fmaxf(amax, fabsf(v[k]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1)); // the group's 4 lanes
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  int const ex = xq_exponent(amax);
  *reinterpret_cast<uint2 *>(xq + (size_t)t * K + c) =
      make_uint2(xq_pack4(v, ex), xq_pack4(v + 4, ex));
  uint32_t const s4 = xq_scale_word<16>(ex); // 16 threads: a 128-column block
  int const j = (c >> 3) & 15;               // the thread's place in its block
  if (j < XQ_LINES) {
    xq_scale_line(xq, K, c >> 7, t, j, j == 0 ? s4 : 0u);
  }
}
#endif

// measurement only (-DHC_NOINLINE): the task's body as a function of its own, so
// that its registers and code are not part of the kernel's one function
#ifndef HC_TASK_INLINE
#ifdef HC_NOINLINE
#define HC_TASK_INLINE __noinline__
#else
#define HC_TASK_INLINE __forceinline__
#endif
#endif

// timing build: the task's 2 stage stamps at the marks HCP_STAMP0 and HCP_STAMP1
// (thread 0, the real pass): 0 its first 8 columns of every GPU landed, 1 every
// thread's columns landed and combined (after the barrier), 2 this part's sum
// of squares stored, 3 every part's squares read, 4 x stored (before the
// re-arm)
#ifndef HCP_STAMP0
#define HCP_STAMP0 0
#endif
#ifndef HCP_STAMP1
#define HCP_STAMP1 3
#endif
// HCP_V: the thread whose marks 0, 5 (its columns combined and stored) and 6 (its
// warp's squares reduced, before the barrier) are stamped
#ifndef HCP_V
#define HCP_V 0
#endif
// measurement only: HCP_EXTRA_DRY more dry passes before the usual one; marks 20 + 2 d
// / 21 + 2 d: thread HCP_V before / after the combine of dry pass d (0 = the first)
#ifndef HCP_EXTRA_DRY
#define HCP_EXTRA_DRY 0
#endif
// (wait-split) the same marks by their number into the task's wait-split slots (hc_post_combine.cuh only)
#ifdef WS_ON
#define HCP_WS(p)                                                                \
  {                                                                              \
    int const hcp_ws_slot_ =                                                     \
        (p) == 0 ? 3 : (p) == 5 ? 4 : (p) == 6 ? 5 : (p) == 1 ? 6                \
                                      : (p) == 2 ? 7 : (p) == 3 ? 8 : (p) == 4 ? 9 : -1; \
    WS_AT(hcp_ws_slot_, hcp_ws_slot_ >= 0)                                       \
  }
#else
#define HCP_WS(p)
#endif
#define HCP_MARK(p)                                                            \
  if ((p) == HCP_STAMP0) {                                                     \
    STAGE_STAMP_AT(0)                                                          \
  }                                                                            \
  if ((p) == HCP_STAMP1) {                                                     \
    STAGE_STAMP_AT(1)                                                          \
  } \
  HCP_WS(p)
// (13.ar.576) MEASUREMENT ONLY (-DHCP_PACK=1, a timing build; default 0: nothing is compiled): the
// two 64-bit slots of a combine task as 4 fields of 32 bits, a time in ns mod 2^32 (the difference of
// two fields as an unsigned 32-bit number is right), so that one launch records four marks after the
// landing instead of two. Field f holds mark HCP_M<f>; default: 0 thread 0's columns landed (mark 0), 1
// every active warp's landing (mark 7: each warp's lane 0 counts its landing in shared memory; the last
// one stamps), 2 thread 0's four streams stored (mark 5), 3 after the CTA barrier (mark 1). One 32-bit
// store a field, by one thread. (8 fields of 16 bits were tried first: every such build stopped with
// "illegal instruction" at the first step, with or without a true 16-bit register operand, while the
// 64-bit stores of the timing build at the same addresses never did; cause not found.) Only the timing
// build has the slots.
#ifndef HCP_PACK
#define HCP_PACK 0
#endif
// HCP_LAND_MARK (0 to leave out the landing count and its mark)
#ifndef HCP_LAND_MARK
#define HCP_LAND_MARK 1
#endif
#define HCP_LAND_ON (HCP_PACK && defined(STATIC_TIMING_BUILD) && HCP_LAND_MARK)
#if HCP_PACK && defined(STATIC_TIMING_BUILD)
#ifndef HCP_M0
#define HCP_M0 0
#endif
#ifndef HCP_M1
#define HCP_M1 7
#endif
#ifndef HCP_M2
#define HCP_M2 5
#endif
#ifndef HCP_M3
#define HCP_M3 1
#endif
#define HCP_PACK_AT(f, p)                                                      \
  if ((p) == HCP_M##f) {                                                       \
    asm volatile("" ::: "memory");                                             \
    reinterpret_cast<unsigned *>(stamp)[f] = (unsigned)gtime();                \
  }
#undef HCP_MARK
#define HCP_MARK(p)                                                            \
  if (stamp) {                                                                 \
    HCP_PACK_AT(0, (p)) HCP_PACK_AT(1, (p)) HCP_PACK_AT(2, (p))                \
        HCP_PACK_AT(3, (p))                                           \
  }
#endif

// -DHCP_FAST_END (11-19, default off): the task's end without its trailing
// waits. A thread re-arms its GPUs' slots right after it has read them (each
// 16-B slot has one reader, this thread), not after x behind two barriers; and
// the node's counter += 1 is relaxed: no node waits on it (the next kernel
// reads x after this one has ended), so its release fence, which waits for
// x's stores, leaves the kernel's last task. The same values: outputs
// identical. Not with H1 (STATIC_X_FLAG releases the x flag at the end).
// -DHCP_FAST_REARM (11-20, default off): only the first half of HCP_FAST_END
// (the re-arm right after the read), the counter's release kept: for the
// kernels whose later nodes wait on this node's counter (the Engram gate, the
// LM head's GEMM)
#if defined(HCP_FAST_REARM) && defined(STATIC_X_FLAG)
#error "HCP_FAST_REARM: not with STATIC_X_FLAG (H1)"
#endif
#ifdef HCP_FAST_END
#ifdef STATIC_X_FLAG
#error "HCP_FAST_END: not with STATIC_X_FLAG (H1)"
#endif
__device__ __forceinline__ void hcp_cnt_add_relaxed(uint32_t *c, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(c), "r"(v)
               : "memory");
}
#endif

// (13.ar.577) -DHCP_EPI_EARLY (default off): the part of each output that does not depend on the
// GPUs' sums, a[j][k] = sum_i comb[i][j] R_i[k] in the same order of operations, is formed BEFORE the
// wait for the mailbox (the thread would otherwise sit in the poll with nothing to do); after the
// landing only bf16(post_j s_k + a_jk), the norm's accumulation and the stores remain. The same
// operations on the same values in the same order: the same bits. No new wait. Not with HCP_LOOP.
#ifndef HCP_EPI_EARLY
#define HCP_EPI_EARLY 0
#endif
#if defined(HCP_LOOP) && HCP_EPI_EARLY
#error "HCP_EPI_EARLY: not with HCP_LOOP"
#endif
// (attn-bw-issue25, default off) DSV41_HCP_ROLL_EA: keep HCP_EPI_EARLY's
// sum-free combine BEFORE the mailbox poll, but run both the pre-poll
// (ea) and post-poll (streams) loops rolled over the HC streams instead of
// unrolled: the unrolled pair is ~400 static FP add/mul instructions fetched
// cold on each SM that runs the post (the node runs once per SM per launch,
// at the end of every attention layer). ea[j][k] is stored in this thread's
// private column of the dynamic shared scratch (L.sm, free between the task's
// barriers: the node is last on its SMs and its own CTA barriers bracket the
// use), so the rolled loop needs no dynamic register indexing. Same coef_s
// reads, same multiply/add order per column, same bf16 packings and stores ->
// bit-exact. Independent of HCP_LOOP / I1C_HCP (mutually exclusive).
#ifndef DSV41_HCP_ROLL_EA
#define DSV41_HCP_ROLL_EA 1
#endif
#if DSV41_HCP_ROLL_EA && defined(HCP_LOOP)
#error "DSV41_HCP_ROLL_EA: not with HCP_LOOP"
#endif

#ifndef HCP_EA_IDLE
// (A02 ar719, POST-EA-IDLE, default OFF; env DSV41_HCP_EA_IDLE=1 -> -DHCP_EA_IDLE=1)
// Folded hc_post_combine: warps 0..4 (v < NV = 160) run hcp_fold_send while the idle
// warps 5..7 (96 threads) stage coef_s, wait its counter and precompute the ea_s
// sum-free combine for every owner vector vv = 0..NV-1 (same R loads/conversions,
// same coef_s reads, same __fmul_rn/__fadd_rn order, same ea_s addresses), then one
// CTA barrier joins both halves and owners go straight to the mailbox poll / y loop.
// Warps 5..7 use named barrier id 2 (count 96; unused by the MoE kernel's task set).
// Requires FOLD, DSV41_HCP_ROLL_EA, !I1C_HCP, !HCP_LOOP, NV <= 160, 2*HC+CB <= 32;
// other shapes keep the original path even with the flag. Bit-exact; one fewer
// CTA barrier than the original coef-wait + coef-load sequence.
#define HCP_EA_IDLE 0
#endif
#if HCP_EA_IDLE && defined(HCP_FOLD_COEF) && HCP_FOLD_COEF
#error "HCP_EA_IDLE includes the fold coef staging; not with HCP_FOLD_COEF"
#endif
// (I1C_HCP + DSV41_HCP_ROLL_EA) compatible: the R values are prefetched into L1 at the task start,
// then loaded here just before the pre-poll sum-free combine and stored to the shared ea scratch, so
// they are not live across the coefficient wait or the mailbox poll.
// (13.ar.579) -DHCP_SS_STAGGER=1 (default off; the fallback mode only): the token's four sums of squares are
// polled by warp 0 instead of thread 0 alone, in two rounds in flight at once. Round A (lanes 0 .. Q - 1, one
// part each) is issued as soon as the block barrier has passed, before thread 0 adds the warp sums and stores
// its own; round B (lanes Q .. 2Q - 1) HCP_SS_SPIN loop iterations later, about half a load's latency. A sum
// that becomes visible between two of the usual rounds (one latency apart) is seen up to half a round sooner.
// The words are the same ones the serial poll would read, each checked against 0xFFFFFFFF, and they are added
// in part order from 0.f: the same bits. No new wait: a round is never issued later than the serial poll's.
#ifndef HCP_SS_STAGGER
#define HCP_SS_STAGGER 0
#endif
#ifndef HCP_SS_SPIN
#define HCP_SS_SPIN 200
#endif
#if HCP_SS_STAGGER
template <int N>
__device__ __forceinline__ void hcp_spin() { // N dependent empty instructions: a short, fixed delay
  unsigned x = (unsigned)threadIdx.x;
#pragma unroll 1
  for (int i = 0; i < N; i++) {
    asm volatile("" : "+r"(x));
  }
}
#endif
// All eight ranks rendezvous twice: publish the four local partials, then
// protect their lifetime until every DSM read has finished.
__device__ __forceinline__ void hcp_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

#if defined(MOE_ROWS_POLL) || (defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND) || \
    (defined(DSV41_MOE_MEGA_FINALIZE) && DSV41_MOE_MEGA_FINALIZE)
// (DSV41_MOE_FOLD_SEND_HCP) the folded send helper replaces the MoE sum_store task's send half; these variants
// change its producer wait / finalize bits and are rejected where the fold is instantiated.
#define HCP_FOLD_SEND_UNSUPPORTED 1
#else
#define HCP_FOLD_SEND_UNSUPPORTED 0
#endif
// (DSV41_MOE_FOLD_SEND_HCP) the local partial of the MoE all-reduce that sum_store's send task used to compute,
// for this hc_post_combine thread's 8 columns c .. c + 7 of token t:
//   s = routed rows t RK + 0 .. t RK + RK - 1 (in order), then the shared part's P slots in part order
// (the same fp32 additions as tasks/sum_store.cuh), rounded to bf16 with the same __floats2bfloat162_rn pair
// packing into one 16-B vector = pack_bf16x8(s0, s1), multicast into the mailbox slot g.rank at
// SOFF + rank S_RANK + (t H + c) * 2 (the same [GPUS][T][H] bf16 slot sum_store wrote).
// real = false is the dry stand-in pass (the row/part loads and arithmetic, one poll round, no wait and no store:
// the warm=false first-task pass sum_store's node ran while the experts were finishing). The part slots are
// polled with ldf4_poll (0xFF before the launch) exactly as sum_store did; with REARM their one reader re-arms them.
#if HCP_FOLD_LD32_ROWS
// (HCP_FOLD_LD32_ROWS) one 32-byte relaxed vector load of 8 fp32 (unique name: this header shares its
// translation unit with gemm_fp8_tile.cuh / act_quant.cuh helpers).
__device__ __forceinline__ void hcp_ld32_rows(float const *p, float4 &a, float4 &b) {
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
#if HCP_FOLD_LD32
// (HCP_FOLD_LD32) one 32-byte relaxed poll load (unique name: this task header and gemm_fp8_tile.cuh /
// act_quant.cuh helpers share the layer's translation unit).
__device__ __forceinline__ void hcp_ldf8_poll32(float const *p, float4 &a, float4 &b) {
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
template <size_t S_RANK, int H, int RK, int P>
__device__ __forceinline__ void hcp_fold_send(G const &g,
                                              float const *fold_part,
                                              float const *fold_rows,
                                              int t,
                                              int c,
                                              size_t soff,
                                              bool real) {
  static_assert(RK >= 1 && RK <= 16 && P >= 1 && P <= 16,
                "hcp_fold_send: the routed rows / shared parts in registers");
#if HCP_FOLD_LD32_ROWS
  static_assert(H % 8 == 0,
                "HCP_FOLD_LD32_ROWS: the 32-B row loads need H % 8 == 0 (row stride H * 4 a multiple of 32 B)");
#endif
#if HCP_FOLD_LD32
  static_assert(P != 1 || H % 8 == 0,
                "HCP_FOLD_LD32: the P=1 poll loads 8-float (32-B aligned) row units");
#endif
  float4 r0[RK], r1[RK];
#pragma unroll
  for (int k = 0; k < RK; k++) {
    float const *const pr = fold_rows + ((size_t)t * RK + k) * H + c;
#if HCP_FOLD_LD32_ROWS
    hcp_ld32_rows(pr, r0[k], r1[k]);
#else
    r0[k] = *reinterpret_cast<float4 const *>(pr);
    r1[k] = *reinterpret_cast<float4 const *>(pr + 4);
#endif
  }
  float4 v0[P], v1[P];
  if constexpr (P == 1) {
    float const *const pp = fold_part + (size_t)t * H + c;
    for (;;) {
#if HCP_FOLD_LD32
      hcp_ldf8_poll32(pp, v0[0], v1[0]);
#else
      v0[0] = ldf4_poll(pp);
      v1[0] = ldf4_poll(pp + 4);
#endif
      if ((validf4(v0[0]) && validf4(v1[0])) || !real) {
        break;
      }
      poll_pause(STATIC_POLL_NS);
    }
  } else {
    bool ok[P];
#pragma unroll
    for (int p = 0; p < P; p++) {
      ok[p] = false;
    }
    bool all; // all P parts (both 4-column halves) in flight at once
    do {
      all = true;
#pragma unroll
      for (int p = 0; p < P; p++) {
        if (!ok[p]) {
          float const *const pp = fold_part + ((size_t)p * T + t) * H + c;
          v0[p] = ldf4_poll(pp);
          v1[p] = ldf4_poll(pp + 4);
        }
      }
#pragma unroll
      for (int p = 0; p < P; p++) {
        if (!ok[p]) {
          ok[p] = validf4(v0[p]) && validf4(v1[p]);
        }
        all = all && ok[p];
      }
      if (!all && real) {
        poll_pause(STATIC_POLL_NS);
      }
    } while (!all && real);
  }
  float4 s0 = r0[0], s1 = r1[0];
#pragma unroll
  for (int k = 1; k < RK; k++) {
    s0.x += r0[k].x;
    s0.y += r0[k].y;
    s0.z += r0[k].z;
    s0.w += r0[k].w;
    s1.x += r1[k].x;
    s1.y += r1[k].y;
    s1.z += r1[k].z;
    s1.w += r1[k].w;
  }
#pragma unroll
  for (int p = 0; p < P; p++) { // the shared expert's parts, in part order
    s0.x += v0[p].x;
    s0.y += v0[p].y;
    s0.z += v0[p].z;
    s0.w += v0[p].w;
    s1.x += v1[p].x;
    s1.y += v1[p].y;
    s1.z += v1[p].z;
    s1.w += v1[p].w;
  }
  uint4 const packed = pack_bf16x8(s0, s1);
  if (real) {
    push16(g, soff + (size_t)g.rank * S_RANK + ((size_t)t * H + c) * 2, packed);
    if constexpr (REARM) { // the one reader of these shared parts (config.cuh)
#pragma unroll
      for (int p = 0; p < P; p++) {
        float const *const pp = fold_part + ((size_t)p * T + t) * H + c;
        rearm16(pp);
        rearm16(pp + 4);
      }
    }
  }
}

template <size_t SOFF, int H, int HC, int Q, bool NORM, bool CHECK_WORDS = false,
          bool FP32_MAILBOX = false, int CLUSTER_WIDTH = 0, bool LAMPORT = false,
          bool XQ = false, int FOLD_RK = 0, int FOLD_P = 0>
__device__ HC_TASK_INLINE void
    hc_post_combine_task(G const &g,
                         float const *coef,
                         uint32_t const *coef_cnt,
                         uint32_t coef_need,
                         __nv_bfloat16 const *res,
                         __nv_bfloat16 *rout,
                         __nv_bfloat16 const *gamma,
                         __nv_bfloat16 *x,
                         float *ssq,
                         unsigned char *xq, // (XQ) the next kernel's x_q buffer, act_quant's layout of width H
                         char *sm_scratch, // (DSV41_HCP_ROLL_EA) per-thread ea scratch in dynamic shared
                         uint32_t *done_cnt,
                         int q,
                         int t,
                         float norm_eps,
                         float const *fold_part, // (FOLD_RK > 0) the shared parts [P][T][H] fp32 (polled)
                         float const *fold_rows, // (FOLD_RK > 0) the routed rows [T RK][H] fp32
                         uint32_t const *fold_rows_cnt,
                         uint32_t fold_rows_target,
                         bool warm STAGE_STAMP_PARAM WS_PARAM) {
  constexpr int ELEM_BYTES = FP32_MAILBOX ? 4 : 2;
  constexpr size_t S_RANK = (size_t)T * H * ELEM_BYTES;
  constexpr int COLS = H / Q, CB = HC * HC;
  constexpr int NV = COLS / 8;
#if HC_SSQ_PAD
  constexpr int SSQ_STRIDE = ((Q + 31) / 32) * 32; // one 128-B line per token
#else
  constexpr int SSQ_STRIDE = Q;
#endif
  static_assert(SSQ_STRIDE >= Q, "hc_post_combine: ssq row stride holds the Q parts");
  static_assert(COLS * Q == H && COLS % 8 == 0 && NV <= 256,
                "hc_post_combine: whole 8-column vectors, one per thread");
#if DSV41_HCP_ROLL_EA
  static_assert(32 * NV * 4 <= RING_BYTES,
                "hc_post_combine: the rolled ea scratch fits the dynamic shared ring");
#endif
  static_assert(CLUSTER_WIDTH == 0 ||
                    (CLUSTER_WIDTH == 8 && (Q == 4 || Q == 5) && NORM),
                "hc_post_combine: cluster RMSNorm requires four or five data ranks");
  constexpr bool FOLD = FOLD_RK > 0;
#if HCP_FOLD_LD32_ROWS
  static_assert(!FOLD || (H % 8 == 0 && COLS % 8 == 0),
                "HCP_FOLD_LD32_ROWS: routed rows and this thread's column offset are 32-B aligned");
#endif
  constexpr int COEF_N = 2 * HC + CB;
  static_assert(COEF_N <= HC_COEF, "hc_post_combine: the loaded coefficients fit coef_s");
#if defined(I1C_HCP) || defined(HCP_LOOP)
  constexpr bool EA_IDLE_OK = false;
#else
  constexpr bool EA_IDLE_OK = true;
#endif
  constexpr bool EA_IDLE = FOLD && HCP_EA_IDLE && DSV41_HCP_ROLL_EA && EA_IDLE_OK &&
                           NV <= 160 && COEF_N <= 32;
  static_assert(!EA_IDLE || (NV >= 1 && 160 + COEF_N <= 256),
                "HCP_EA_IDLE: helper warps 5..7 cover the coefficient loads");
  static_assert(!FOLD || (FOLD_RK >= 1 && FOLD_RK <= 16 && FOLD_P >= 1 && FOLD_P <= 16),
                "hc_post_combine fold: the routed rows / shared parts in registers");
  static_assert(!FOLD || (!FP32_MAILBOX && !LAMPORT && CLUSTER_WIDTH == 0),
                "hc_post_combine fold: fallback bf16 mailbox only");
  static_assert(!FOLD || !HCP_FOLD_SEND_UNSUPPORTED,
                "hc_post_combine fold: not with MOE_ROWS_POLL / DSV41_MOE_READY_SEND / DSV41_MOE_MEGA_FINALIZE");
  int const v = threadIdx.x, lane = v & 31;
  if constexpr (CLUSTER_WIDTH != 0) {
    // A different task order across ranks is a schedule error. The local
    // check catches each dispatched task's width/rank mismatch before DSM.
    uint32_t rank, width;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n\t"
                 "mov.u32 %1, %%cluster_nctarank;" : "=r"(rank), "=r"(width));
    if (width != CLUSTER_WIDTH || rank != static_cast<uint32_t>(q) ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) {
      __trap();
      return;
    }
    if (q >= Q) {
      // Padding ranks take part in both real-pass barriers and count as
      // tasks, but own no mailbox columns or output stores.
      hcp_cluster_sync();
      hcp_cluster_sync();
      if (v == 0) {
        cnt_add(done_cnt, 1);
      }
      return;
    }
  }
  int const c = q * COLS + 8 * v;
  unsigned char const *row =
      g.rv + SOFF + rg_set() + ((size_t)t * H + (size_t)q * COLS) * ELEM_BYTES;
#if defined(I1C_HCP) && HCP_EPI_EARLY && !DSV41_HCP_ROLL_EA
  uint4 ru[HC]; // (HCP_EPI_EARLY) R here, as the other kernels hold it: its partial sums are formed before the wait
  if (v < NV) {
#pragma unroll
    for (int i = 0; i < HC; i++) {
      ru[i] = *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
    }
  }
#endif
#ifdef I1C_HCP
  // I1c (11-19; -DI1C_HCP, the index layers' attention kernels only: their
  // allocation spilled these, the others' did not): R and gamma are only
  // prefetched into L1 here (a prefetch holds no registers: these 5 uint4
  // spilled across the waits for the sums), loaded where they are used; the
  // same values
  if (v < NV) {
#pragma unroll
    for (int i = 0; i < HC; i++) {
      asm volatile("prefetch.global.L1 [%0];" ::"l"(
          res + ((size_t)t * HC + i) * H + c));
    }
    if constexpr (NORM) {
      asm volatile("prefetch.global.L1 [%0];" ::"l"(gamma + c));
    }
  }
#else
  // (DSV41_MOE_FOLD_SEND_HCP) with the rolled ea path the fold keeps R out of registers across
  // the send half (prefetched to L1 now, loaded after the send, as I1C_HCP does for the index
  // layers); the other branches keep the eager load.
#if DSV41_HCP_ROLL_EA && !defined(I1C_HCP)
  constexpr bool FOLD_LATE_R = FOLD;
#else
  constexpr bool FOLD_LATE_R = false;
#endif
  uint4 ru[HC], gm = {};
  if (v < NV) {
    if constexpr (FOLD_LATE_R) {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(
            res + ((size_t)t * HC + i) * H + c));
      }
    } else {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        ru[i] =
            *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
      }
    }
    if constexpr (NORM) {
      gm = __ldg(reinterpret_cast<uint4 const *>(gamma + c));
    }
  }
#endif
  __shared__ float coef_s[HC_COEF];
  __shared__ float red_s[8];
  __shared__ float rn_s;
  __shared__ float cluster_ss;
#if HCP_LAND_ON
  __shared__ unsigned hcp_landed; // (HCP_PACK measurement) the warps that have landed
#endif
  // (DSV41_MOE_FOLD_SEND_HCP) the send half's dry pass: warm = false (the node's
  // first task on the SM) runs the local partial + pack code once with no waits
  // and no store, the stand-in pass sum_store's node ran while the experts were
  // finishing (tasks/sum_store.cuh: warm = false). The post's own stand-in pass
  // stays skipped (NODRY): only the folded send half is warmed here.
  if constexpr (FOLD) {
    if (!warm && v < NV) {
      hcp_fold_send<S_RANK, H, FOLD_RK, FOLD_P>(g, fold_part, fold_rows, t, c, SOFF, false);
    }
  }
  // warm = false (this node's first task on the SM): a dry pass of the same
  // code on stand-ins, with no waits or stores, while the sums are on their way
  // (FOLD: only the real pass here; the send half's stand-in ran above)
  int const pass_begin = FOLD ? 1 : (warm ? 1 : -HCP_EXTRA_DRY);
#pragma unroll 1
  for (int pass = pass_begin; pass < 2; pass++) {
  bool const real = pass == 1;
  if constexpr (FOLD) {
    // The routed rows are complete when the expert node's counter reaches its
    // tasks (acquire, as sum_store's task did); then this thread sends its 8
    // columns' bf16 partial into the mailbox slot g.rank BEFORE the mailbox
    // poll below (send-before-poll: every task publishes its own columns
    // without waiting on any peer).
    if (real) {
      if (v == 0) {
        cnt_wait(fold_rows_cnt, fold_rows_target);
      }
      __syncthreads();
    }
    if constexpr (EA_IDLE) {
      if (v < NV) {
        hcp_fold_send<S_RANK, H, FOLD_RK, FOLD_P>(g, fold_part, fold_rows, t, c, SOFF, real);
      } else if (v >= 160) {
        // (HCP_EA_IDLE) warps 5..7: stage coef_s, wait its counter, precompute ea_s for all
        // owner vectors while warps 0..4 send. FOLD runs only the real pass (pass_begin 1).
        if (v == 160 && real) {
          cnt_wait(coef_cnt, coef_need); // acquire: the coefficients of every token
#ifdef WS_ON
          WS_AT(0, true) // wait-split: the coefficients counted
#endif
        }
        asm volatile("bar.sync 2, 96;" ::: "memory"); // members: warps 5..7
        if (v < 160 + COEF_N) {
          coef_s[v - 160] = real ? coef[(size_t)t * HC_COEF + (v - 160)] : 0.f;
        }
        asm volatile("bar.sync 2, 96;" ::: "memory");
        float *const ea_s = reinterpret_cast<float *>(sm_scratch);
#pragma unroll 1
        for (int vv = v - 160; vv < NV; vv += 96) {
          int const ch = q * COLS + 8 * vv;
          uint4 hr[HC];
#pragma unroll
          for (int i = 0; i < HC; i++) {
            hr[i] = *reinterpret_cast<uint4 const *>(
                res + ((size_t)t * HC + i) * H + ch);
          }
          float hrf[HC][8];
#pragma unroll
          for (int qq = 0; qq < 4; qq++) {
#pragma unroll
            for (int i = 0; i < HC; i++) {
              uint32_t const wv = qq == 0 ? hr[i].x : qq == 1 ? hr[i].y
                                   : qq == 2 ? hr[i].z : hr[i].w;
              float2 const f = hc_bf16x2_to_f2(wv);
              hrf[i][2 * qq] = f.x;
              hrf[i][2 * qq + 1] = f.y;
            }
          }
#pragma unroll 1
          for (int j = 0; j < HC; j++) {
            float cj[HC];
#pragma unroll
            for (int i = 0; i < HC; i++) {
              cj[i] = coef_s[2 * HC + i * HC + j];
            }
#pragma unroll
            for (int k = 0; k < 8; k++) {
              float a = __fmul_rn(cj[0], hrf[0][k]);
#pragma unroll
              for (int i = 1; i < HC; i++) {
                a = __fadd_rn(a, __fmul_rn(cj[i], hrf[i][k]));
              }
              ea_s[(j * 8 + k) * NV + vv] = a;
            }
          }
        }
      }
#if HCP_LAND_ON
      if (v == 0) {
        hcp_landed = 0;
      }
#endif
      __syncthreads(); // join: fold send + coef_s + ea_s published
    } else {
      if (v < NV) {
        hcp_fold_send<S_RANK, H, FOLD_RK, FOLD_P>(g, fold_part, fold_rows, t, c, SOFF, real);
      }
    }
  }
  if constexpr (!EA_IDLE) {
  if (v == 0 && real) {
#ifdef DSV41_HCP_DEBUG
    // (rebuild 2026-12-10) DIAGNOSTIC (inert unless -DDSV41_HCP_DEBUG): what the post sees at its wait.
    // Eager only -- device printf inside a graph replay is swallowed.
    {
      unsigned const before = (unsigned)cnt_ld(coef_cnt);
      printf("[hcp] t=%d gen=%u cnt_before=%u need=%u coef0=%.7f\n", (int)t, (unsigned)egen, before,
             (unsigned)coef_need, (double)coef[(size_t)t * HC_COEF]);
    }
#endif
    cnt_wait(coef_cnt, coef_need); // acquire: the coefficients of every token
#ifdef WS_ON
    WS_AT(0, true) // wait-split: the coefficients counted
#endif
#ifdef DSV41_HCP_DEBUG
    if (threadIdx.x == 0) {
      printf("[hcp] t=%d after wait cnt=%u coef0=%.7f\n", (int)t, (unsigned)cnt_ld(coef_cnt),
             (double)coef[(size_t)t * HC_COEF]);
    }
#endif
  }
#if HCP_LAND_ON
  if (v == 0) {
    hcp_landed = 0; // (HCP_PACK measurement) before the barrier below
  }
#endif
  __syncthreads();
  if (v < COEF_N) {
    coef_s[v] = real ? coef[(size_t)t * HC_COEF + v] : 0.f;
  }
  __syncthreads();
  }
#ifdef WS_ON
  WS_AT(1, threadIdx.x == 0) // wait-split: the coefficients in shared memory (the own sums that need no mailbox follow)
#endif
  float ss = 0.f;
#ifdef I1_BF16
  // I1 (11-19): y's bf16 roundings packed (4 registers, not 8 floats): they
  // stay live across the squares' exchange below, where the 8 floats spilled
  // to local memory (an L1 miss each when the ring fills shared memory); the
  // same values (a bf16 converted to float is exact)
  uint4 ybp = {};
#else
  float yb[8];
#endif
#if SASS7_KEEP_PACKED
  uint32_t ybw[4];
#endif
  if (v < NV) {
#if DSV41_HCP_ROLL_EA
    // (attn-bw-issue25) the HCP_EPI_EARLY sum-free part, as a rolled stream
    // loop over the widened residual rf[HC][8]; ea goes to this thread's
    // private column of the dynamic shared scratch (ea_s[(j*8+k)*NV + v]).
    if constexpr (!EA_IDLE) {
#ifdef I1C_HCP
    // (I1C_HCP) R was prefetched to L1 at the task start; load it here, after the coefficient wait,
    // compute the sum-free part into shared scratch, and let these registers die before the poll.
    uint4 ru[HC];
#pragma unroll
    for (int i = 0; i < HC; i++) {
      ru[i] = *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
    }
#elif DSV41_HCP_ROLL_EA && !defined(I1C_HCP)
    if constexpr (FOLD_LATE_R) {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        ru[i] = *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
      }
    }
#endif
    float rf[HC][8];
#pragma unroll
    for (int q = 0; q < 4; q++) {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        uint32_t const wv = q == 0 ? ru[i].x : q == 1 ? ru[i].y
                           : q == 2 ? ru[i].z : ru[i].w;
        float2 const f = hc_bf16x2_to_f2(wv);
        rf[i][2 * q] = f.x;
        rf[i][2 * q + 1] = f.y;
      }
    }
    float *const ea_s = reinterpret_cast<float *>(sm_scratch);
#pragma unroll 1
    for (int j = 0; j < HC; j++) {
      float cj[HC];
#pragma unroll
      for (int i = 0; i < HC; i++) {
        cj[i] = coef_s[2 * HC + i * HC + j];
      }
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float a = __fmul_rn(cj[0], rf[0][k]);
#pragma unroll
        for (int i = 1; i < HC; i++) {
          a = __fadd_rn(a, __fmul_rn(cj[i], rf[i][k]));
        }
        ea_s[(j * 8 + k) * NV + v] = a;
      }
    }
    } // !EA_IDLE (warps 5..7 precomputed ea_s before the join barrier)
#elif HCP_EPI_EARLY
    // Only the combine weights are needed before the poll to form ea; pre and
    // post are read from coef_s after it, so they are not live across the
    // mailbox poll (where the 8 uint4 loads and ea otherwise spilled).
    float comb[HC][HC];
#pragma unroll
    for (int j = 0; j < HC; j++) {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        comb[i][j] = coef_s[2 * HC + i * HC + j];
      }
    }
    float ea[HC][8];
#pragma unroll
    for (int j = 0; j < HC; j++) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float a = __fmul_rn(comb[0][j], __bfloat162float(
                                     reinterpret_cast<__nv_bfloat16 const *>(&ru[0])[k]));
#pragma unroll
        for (int i = 1; i < HC; i++) {
          a = __fadd_rn(a, __fmul_rn(comb[i][j], __bfloat162float(
                                         reinterpret_cast<__nv_bfloat16 const *>(&ru[i])[k])));
        }
        ea[j][k] = a;
      }
    }
#endif
    float s[8];
#ifdef WS_ON
    WS_AT(2, v == 0) // wait-split: the poll of the GPUs' mailbox sums begins
#endif
    if (real) {
      if constexpr (FP32_MAILBOX) {
        allreduce_land_fp32<S_RANK>(row, v, s);
      } else {
        allreduce_land_bf16<S_RANK, CHECK_WORDS, LAMPORT>(g, row, v, s);
      }
#ifdef WS_ON
      WS_AT(16 + (v >> 5), lane == 0) // wait-split: this warp's threads' columns of every GPU landed
#endif
#ifdef STATIC_HOP_DIAG
      if constexpr (CHECK_WORDS) {
        if (g.rank == 0 && t == 0 && v == 0 && c == 0) {
          printf("[hop-land] sum=%08x,%08x,%08x coef=%08x,%08x off=%llu\n",
                 __float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]),
                 __float_as_uint(coef_s[0]), __float_as_uint(coef_s[HC]), (unsigned long long)SOFF);
        }
      }
#endif
#if defined(HCP_FAST_END) || defined(HCP_FAST_REARM)
      if constexpr (REARM || LAMPORT) { // this thread's slots, read: 0xFF for launch n + 2
        asm volatile("" ::: "memory"); // (after the polled loads)
        allreduce_rearm<S_RANK, FP32_MAILBOX, LAMPORT>(g, row, v);
      }
#endif
#ifdef HCP_SYNCWARP // the warp's threads leave the polling loop in groups: one group again
      static_assert(NV % 32 == 0, "HCP_SYNCWARP: whole warps");
      __syncwarp();
#endif
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        s[k] = 0.f;
      }
    }
#if HCP_LAND_ON
    if (real && lane == 0) { // measurement: mark 7, every active warp's landing
      unsigned const n = atomicAdd(&hcp_landed, 1u) + 1u;
      if (n == (unsigned)(NV / 32)) {
        HCP_MARK(7)
      }
    }
    __syncwarp();
#endif
    if (v == HCP_V && real) {
      HCP_MARK(0)
    } // timing build: the thread's 8 columns of every GPU landed
#if defined(HCP_SYNCWARP) && defined(STATIC_TIMING_BUILD)
    __syncwarp(); // (the stamping thread is back with its warp)
#endif
#if SASS5_BF16_PACKROUND
#pragma unroll
    for (int k = 0; k < 4; k++) { // the 8 columns, rounded in pairs
      s5_bf16r2(s[2 * k], s[2 * k + 1], s[2 * k], s[2 * k + 1]); // the all-reduced bf16
    }
#else
#pragma unroll
    for (int k = 0; k < 8; k++) { // the 8 columns
      s[k] = __bfloat162float(__float2bfloat16(s[k])); // the all-reduced bf16
    }
#endif
    if (v == HCP_V && !real) {
      HCP_MARK(20 + 2 * (pass + HCP_EXTRA_DRY))
    }
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(I1C_HCP) && !HCP_EPI_EARLY
    uint4 ru[HC]; // (I1c: prefetched at the task's start)
#pragma unroll
    for (int i = 0; i < HC; i++) {
      ru[i] =
          *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
    }
#endif
#ifdef HCP_LOOP
    // the streams as a loop that is not unrolled: an SM runs this code once a
    // launch, and code it has not run before costs about 5 ns an instruction
    // to fetch (3.7 us for the unrolled 4 streams, 0.4 us once it is cached);
    // as a loop only the first stream's pass is fetched. The same operations
    // in the same order: the same bits.
    float rf[HC][8];
#pragma unroll
    for (int i = 0; i < HC; i++) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        rf[i][k] = __bfloat162float(
            reinterpret_cast<__nv_bfloat16 const *>(&ru[i])[k]);
      }
    }
#pragma unroll 1
    for (int j = 0; j < HC; j++) {
      float const pj = coef_s[j], qj = coef_s[HC + j];
      float cj[HC];
#pragma unroll
      for (int i = 0; i < HC; i++) {
        cj[i] = coef_s[2 * HC + i * HC + j];
      }
      uint4 ou;
      __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float a = __fmul_rn(cj[0], rf[0][k]);
#pragma unroll
        for (int i = 1; i < HC; i++) {
          a = __fadd_rn(a, __fmul_rn(cj[i], rf[i][k]));
        }
        ob[k] = __float2bfloat16(__fadd_rn(__fmul_rn(qj, s[k]), a));
        if constexpr (NORM) {
          y[k] += pj * __bfloat162float(ob[k]);
        }
      }
      if (real) {
        *reinterpret_cast<uint4 *>(rout + ((size_t)t * HC + j) * H + c) = ou;
      }
      if (v == HCP_V && real) {
        HCP_MARK(10 + j)
      }
    }
#elif DSV41_HCP_ROLL_EA
    // (attn-bw-issue25) the post-poll streams as a rolled loop over coef_s
    // and the thread's ea scratch; same operations, order, packings, stores.
    {
      float const *const ea_s = reinterpret_cast<float const *>(sm_scratch);
#pragma unroll 1
      for (int j = 0; j < HC; j++) {
        float const pj = coef_s[j], qj = coef_s[HC + j];
        uint32_t ow[4];
#pragma unroll
        for (int k2 = 0; k2 < 4; k2++) {
          int const k0 = 2 * k2, k1 = k0 + 1;
          float const e0 = ea_s[(j * 8 + k0) * NV + v];
          float const e1 = ea_s[(j * 8 + k1) * NV + v];
          float const v0 = __fadd_rn(__fmul_rn(qj, s[k0]), e0);
          float const v1 = __fadd_rn(__fmul_rn(qj, s[k1]), e1);
          uint32_t const hw = hc_f2_to_bf16x2(v0, v1);
          ow[k2] = hw;
          if constexpr (NORM) {
            float2 const f = hc_bf16x2_to_f2(hw);
            y[k0] += pj * f.x;
            y[k1] += pj * f.y;
          }
        }
        if (real) {
          *reinterpret_cast<uint4 *>(rout + ((size_t)t * HC + j) * H + c) =
              make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        if (v == HCP_V && real) {
          HCP_MARK(10 + j)
        }
      }
    }
#else
    // pre, post and comb are only needed here (after the poll): reading them
    // after the wait keeps them out of the poll loop's live registers. The
    // values are the same coef_s reads as before.
    float pre[HC], post[HC];
#pragma unroll
    for (int j = 0; j < HC; j++) {
      pre[j] = coef_s[j];
      post[j] = coef_s[HC + j];
    }
#if !HCP_EPI_EARLY
    float comb[HC][HC];
#pragma unroll
    for (int j = 0; j < HC; j++) {
#pragma unroll
      for (int i = 0; i < HC; i++) {
        comb[i][j] = coef_s[2 * HC + i * HC + j];
      }
    }
#endif
#pragma unroll
    for (int j = 0; j < HC; j++) {
      uint4 ou;
      __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        auto rik = [&](int i) {
          return __bfloat162float(
              reinterpret_cast<__nv_bfloat16 const *>(&ru[i])[k]);
        };
#if HCP_EPI_EARLY
        float const a = ea[j][k]; // formed before the wait: the same operations, the same order
#else
        float a = __fmul_rn(comb[0][j], rik(0));
#pragma unroll
        for (int i = 1; i < HC; i++) {
          a = __fadd_rn(a, __fmul_rn(comb[i][j], rik(i)));
        }
#endif
        ob[k] = __float2bfloat16(__fadd_rn(__fmul_rn(post[j], s[k]), a));
        if constexpr (NORM) {
          y[k] += pre[j] * __bfloat162float(ob[k]);
        }
      }
      if (real) {
        *reinterpret_cast<uint4 *>(rout + ((size_t)t * HC + j) * H + c) = ou;
      }
      if (v == HCP_V && real) {
        HCP_MARK(10 + j) // timing build: the thread's stream j stored
      }
    }
#endif
    if (v == HCP_V && real) {
      HCP_MARK(5)
    }
    if (v == HCP_V && !real) {
      HCP_MARK(21 + 2 * (pass + HCP_EXTRA_DRY))
    }
    if constexpr (NORM) {
#ifdef I1_BF16
#pragma unroll
      for (int k = 0; k < 8; k++) { // the squares of the fp32 sum
        ss += y[k] * y[k];
        reinterpret_cast<__nv_bfloat16 *>(&ybp)[k] = __float2bfloat16(y[k]);
      }
#elif SASS7_KEEP_PACKED
#pragma unroll
      for (int k = 0; k < 4; k++) { // the squares of the fp32 sum, yb rounded in pairs (kept packed)
        ss += y[2 * k] * y[2 * k];
        ss += y[2 * k + 1] * y[2 * k + 1];
        ybw[k] = hc_f2_to_bf16x2(y[2 * k], y[2 * k + 1]);
      }
#elif SASS5_BF16_PACKROUND
#pragma unroll
      for (int k = 0; k < 4; k++) { // the squares of the fp32 sum, yb rounded in pairs
        ss += y[2 * k] * y[2 * k];
        ss += y[2 * k + 1] * y[2 * k + 1];
        s5_bf16r2(y[2 * k], y[2 * k + 1], yb[2 * k], yb[2 * k + 1]);
      }
#else
#pragma unroll
      for (int k = 0; k < 8; k++) { // the squares of the fp32 sum
        ss += y[k] * y[k];
        yb[k] = __bfloat162float(__float2bfloat16(y[k]));
      }
#endif
    }
  }
  if constexpr (NORM) {
#pragma unroll
    for (int step = 0; step < 5; ++step) {
      int const o = CLUSTER_WIDTH == 8 && Q == 5 ? 1 << step : 16 >> step;
      ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    if (lane == 0) {
      red_s[v >> 5] = ss;
    }
    if (v == HCP_V && real) {
      HCP_MARK(6)
    }
    __syncthreads();
    if (v == 0 && real) {
      HCP_MARK(1)
    }
    if constexpr (CLUSTER_WIDTH != 0) {
      if (v == 0 && real) {
        float tot = 0.f;
        if constexpr (Q == 5) {
          // Mega's 128 data lanes contribute four warp sums to this rank.
          tot = (red_s[0] + red_s[1]) + (red_s[2] + red_s[3]);
        } else {
#pragma unroll
          for (int w = 0; w < 8; w++) {
            tot += red_s[w];
          }
        }
        cluster_ss = tot;
        HCP_MARK(2)
      }
      // Warm/dry is CTA-local; only the real pass executes cluster barriers.
      if (real) {
        hcp_cluster_sync();
        if (v == 0) {
          float all = 0.f;
          uint32_t const addr = su32(&cluster_ss);
#pragma unroll
          for (uint32_t p = 0; p < Q; ++p) {
            uint32_t remote;
            float part;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                         : "=r"(remote) : "r"(addr), "r"(p));
            asm volatile("ld.shared::cluster.f32 %0, [%1];"
                         : "=f"(part) : "r"(remote) : "memory");
            all += part;
          }
          rn_s = rsqrtf(all / (float)H + norm_eps);
          HCP_MARK(3)
        }
        hcp_cluster_sync();
      } else if (v == 0) {
        rn_s = rsqrtf(1.f / (float)H + norm_eps);
      }
    } else if (HCP_SS_STAGGER ? v < 32 : v == 0) { // (HCP_SS_STAGGER: warp 0 polls, below)
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        tot += red_s[w];
      }
      float all = 1.f;
      if (real) {
#if HCP_SS_STAGGER
        uint32_t wa = 0xFFFFFFFFu, wb = 0xFFFFFFFFu; // round A's word of part lane; round B's of part lane - Q
        uint32_t up[Q];
        if (lane < Q) { // round A, at once: the other parts' words on their way while lane 0 stores its own
          wa = cnt_ld(reinterpret_cast<uint32_t const *>(ssq + (size_t)t * SSQ_STRIDE + lane));
        }
        if (lane == 0)
#endif
        {
#if defined(HCP_SSQ) && HCP_SSQ == 2 // measurement: the store as an atomic exchange
        atomicExch(reinterpret_cast<unsigned *>(ssq + (size_t)t * SSQ_STRIDE + q),
                   __float_as_uint(tot));
#else
        ssq[(size_t)t * SSQ_STRIDE + q] = tot;
#endif
#if defined(HCP_SSQ) && HCP_SSQ == 1 // measurement: a fence after the store
        __threadfence();
#endif
        HCP_MARK(2)
        }
#if HCP_SS_STAGGER
        hcp_spin<HCP_SS_SPIN>();
        for (;;) {
          if (lane >= Q && lane < 2 * Q) { // round B
            wb = cnt_ld(reinterpret_cast<uint32_t const *>(ssq + (size_t)t * SSQ_STRIDE + (lane - Q)));
          }
          bool done = true;
#pragma unroll
          for (int p = 0; p < Q; p++) {
            uint32_t const a = __shfl_sync(0xffffffffu, wa, p);
            uint32_t const b = __shfl_sync(0xffffffffu, wb, Q + p);
            up[p] = a != 0xFFFFFFFFu ? a : b;
            done = done && up[p] != 0xFFFFFFFFu;
          }
          if (done) {
            break;
          }
          if (lane < Q) { // round A again, now: its result is tested after round B's issue
            wa = cnt_ld(reinterpret_cast<uint32_t const *>(ssq + (size_t)t * SSQ_STRIDE + lane));
          }
          hcp_spin<HCP_SS_SPIN>();
        }
#endif
        all = 0.f;
#if HCP_SS_STAGGER
#pragma unroll
        for (int p = 0; p < Q; p++) { // in part order: the same on every GPU
          all += __uint_as_float(up[p]);
        }
#elif HCP_VPOLL
        // the token's Q sums as 16-B vectors, all loads of a round in flight
        // together (cnt_ld: one round trip a part)
        static_assert(Q % 4 == 0, "HCP_VPOLL: the parts in fours");
        uint4 u4[Q / 4];
        bool ok;
        do {
          ok = true;
#pragma unroll
          for (int p = 0; p < Q / 4; p++) {
            u4[p] = ld16_poll(reinterpret_cast<unsigned char const *>(
                ssq + (size_t)t * SSQ_STRIDE + 4 * p));
          }
#pragma unroll
          for (int p = 0; p < Q / 4; p++) {
#if DSV41_VALIDF4_UMAX
            // every 4-B word written: the same test as valid16w (unsigned max
            // of the four words != 0xFFFFFFFFu, one VIMNMX tree + ISETP)
            ok = ok && valid16w(u4[p]);
#else
            ok = ok && u4[p].x != 0xFFFFFFFFu && u4[p].y != 0xFFFFFFFFu &&
                 u4[p].z != 0xFFFFFFFFu && u4[p].w != 0xFFFFFFFFu;
#endif
          }
        } while (!ok);
#pragma unroll
        for (int p = 0; p < Q / 4; p++) { // in part order: the same on every GPU
          all += __uint_as_float(u4[p].x);
          all += __uint_as_float(u4[p].y);
          all += __uint_as_float(u4[p].z);
          all += __uint_as_float(u4[p].w);
        }
#elif HCP_BATCH
        // Q acquire loads issued together (the same ld.acquire per part), then the
        // same fp32 order: the serial loop retires one round trip per part because
        // each result feeds `all` before the next address is issued.
        uint32_t ub[Q];
        bool okb;
        do {
#pragma unroll
          for (int p = 0; p < Q; p++) {
            ub[p] = cnt_ld(reinterpret_cast<uint32_t const *>(ssq + (size_t)t * SSQ_STRIDE + p));
          }
          okb = true;
#pragma unroll
          for (int p = 0; p < Q; p++) {
            okb = okb && ub[p] != 0xFFFFFFFFu;
          }
        } while (!okb);
#pragma unroll
        for (int p = 0; p < Q; p++) { // in part order: the same on every GPU
          all += __uint_as_float(ub[p]);
        }
#else
        for (int p = 0; p < Q; p++) { // in part order: the same on every GPU
          uint32_t const *b =
              reinterpret_cast<uint32_t const *>(ssq + (size_t)t * SSQ_STRIDE + p);
          uint32_t u = cnt_ld(b);
          while (u == 0xFFFFFFFFu) {
            u = cnt_ld(b);
          }
          all += __uint_as_float(u);
        }
#endif
      }
      if (lane == 0) {
        rn_s = rsqrtf(all / (float)H + norm_eps);
      }
      if (real && lane == 0) {
        HCP_MARK(3) // timing build: every part's squares in
      }
    }
    __syncthreads();
    if (v < NV) {
      float const rn = rn_s;
#ifdef I1C_HCP
      uint4 const gm = __ldg(reinterpret_cast<uint4 const *>(
          gamma + c)); // (I1c: prefetched at the task's start)
#endif
      __nv_bfloat16 const *gb = reinterpret_cast<__nv_bfloat16 const *>(&gm);
#if SASS5_BF16_BITMOVE
      (void)gb;
#endif
      uint4 ou;
      __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
      for (int k = 0; k < 8; k++) { // SGLang's fused norm: one rounding
#ifdef I1_BF16
        float const ybk = __bfloat162float(
            reinterpret_cast<__nv_bfloat16 const *>(&ybp)[k]);
#if SASS5_BF16_BITMOVE
        ob[k] = __float2bfloat16(ybk * rn * s5_bf16_at(gm, k));
#else
        ob[k] = __float2bfloat16(ybk * rn * __bfloat162float(gb[k]));
#endif
#elif SASS7_KEEP_PACKED
        float2 const ybv = hc_bf16x2_to_f2(ybw[k >> 1]);
        float const ybk = (k & 1) ? ybv.y : ybv.x;
#if SASS5_BF16_BITMOVE
        ob[k] = __float2bfloat16(ybk * rn * s5_bf16_at(gm, k));
#else
        ob[k] = __float2bfloat16(ybk * rn * __bfloat162float(gb[k]));
#endif
#else
#if SASS5_BF16_BITMOVE
        ob[k] = __float2bfloat16(yb[k] * rn * s5_bf16_at(gm, k));
#else
        ob[k] = __float2bfloat16(yb[k] * rn * __bfloat162float(gb[k]));
#endif
#endif
      }
      if (real) {
        *reinterpret_cast<uint4 *>(x + (size_t)t * H + c) = ou;
#ifdef HCP_WRITE_XQ
        if constexpr (XQ) { // x_q of these 8 columns, from the bf16 x just stored
          hcp_write_xq8<H>(xq, c, t, ou);
        }
#endif
      }
    }
    if (v == 0 && real) {
      HCP_MARK(4)
    }
  }
#ifdef WS_ON
  WS_AT(10, threadIdx.x == 0) // wait-split: this task's own work past its x stores (before the re-arm)
#endif
  if constexpr (REARM || LAMPORT) {
#if !defined(HCP_FAST_END) && !defined(HCP_FAST_REARM) // (else re-armed after
                                                         // the landing)
    __syncthreads(); // a pair of lanes has read its vector
#ifdef STATIC_X_FLAG
    // H1: x and R' of this task are stored (the barrier): the next kernel's
    // flag now, before the re-arm (the re-arm writes only this kernel's own
    // exchange region, which the next kernel never reads)
    if constexpr (NORM) {
      if (v == 0 && real) {
        x_flag_store(g, t * Q + q);
      }
    }
#endif
    if (v < NV && real) {
      allreduce_rearm<S_RANK, FP32_MAILBOX, LAMPORT>(g, row, v);
    }
#endif
  }
  __syncthreads();
  }
#ifdef WS_ON
  WS_AT(11, threadIdx.x == 0) // wait-split: the task's closing barrier passed
#endif
#if HCP_SLEEP_NS > 0
  __nanosleep(HCP_SLEEP_NS);   // every thread: uniform, so no barrier is needed here
#endif
  if (v == 0) {
#ifdef HCP_FAST_END
    if constexpr (CLUSTER_WIDTH != 0) {
      cnt_add(done_cnt, 1); // the fused MoE waits on this node
    } else {
      hcp_cnt_add_relaxed(done_cnt, 1); // (no node waits on it)
    }
#else
    cnt_add(done_cnt, 1); // release: this task's columns
#endif
#ifdef WS_ON
    WS_AT(12, true) // wait-split: published
#endif
  }
}

// (DSV41_HC_ONE_TASK, default off) the fallback's one-task build: grid (1, T, 1), ONE
// task per token does the four parts' work in order inside one CTA, so the parts' sums
// of squares never go through ssq (there is no other task to wait for). The same
// operations in the same order as the four-task code above, so the same bits:
//   COLS = H / 4 stays the column split of the four-part grid; thread v (< NV = COLS / 8)
//   holds the 8 columns c = q COLS + 8 v of part q, as task q's thread v does above.
//   Phase 1, q = 0..3: the mailbox read (the same allreduce_land_* on the same row
//   address), the combine with its bf16 roundings (R' stored), the squares; each part's
//   five shuffle steps over its warp (threads >= NV carry 0), lane 0's red_s[warp],
//   thread 0's in-order sum of the 8: the four-task code's two-level order. The four
//   parts' totals are added in part order from 0.f; rn = rsqrtf(all / H + eps).
//   Phase 2, q = 0..3: the mailbox slots are read again (valid until this task's end:
//   nothing re-arms or overwrites them before it), the combine is repeated, and x is
//   stored from the same y: the same values.
//   The coefficient counter is waited for once (acquire); the node's counter += 1 once
//   (release), as the four tasks' four += 1 left the same target for its consumers.
//   No dry pass (it stores nothing), no stage stamps, no HCP_SLEEP_NS.
// Only the configuration this was written for: the fallback (CLUSTER_WIDTH == 0), Q == 1,
// no STATIC_X_FLAG (H1: one x flag per output partition), no REARM, no HCP_FAST_END /
// HCP_FAST_REARM (their re-arm is inside the read path), no Lamport mailbox.

// (DSV41_HC_ONE_TASK) part q of the token, for one thread: R loaded, the mailbox read,
// the combine, R' stored (STORE_ROUT) and (NORM) y = sum_j pre_j R'_j -- the four-task
// code's operations and order (its plain build: HCP_LOOP, I1_BF16 and I1C_HCP only move
// values between registers) on the thread's columns c .. c + 7. Under `if (v < NV)`.
template <size_t S_RANK, int H, int HC, bool NORM, bool CHECK_WORDS, bool FP32_MAILBOX,
          bool STORE_ROUT = true>
__device__ __forceinline__ void hcp_one_task_part(G const &g,
                                                  unsigned char const *row,
                                                  int v,
                                                  int c,
                                                  int t,
                                                  __nv_bfloat16 const *res,
                                                  __nv_bfloat16 *rout,
                                                  float const *coef_s,
                                                  float (&s)[8],
                                                  float (&y)[8]) {
  uint4 ru[HC];
#pragma unroll
  for (int i = 0; i < HC; i++) {
    ru[i] =
        *reinterpret_cast<uint4 const *>(res + ((size_t)t * HC + i) * H + c);
  }
  if constexpr (FP32_MAILBOX) {
    allreduce_land_fp32<S_RANK>(row, v, s);
  } else {
    allreduce_land_bf16<S_RANK, CHECK_WORDS>(g, row, v, s);
  }
  float pre[HC], post[HC], comb[HC][HC];
#pragma unroll
  for (int j = 0; j < HC; j++) {
    pre[j] = coef_s[j];
    post[j] = coef_s[HC + j];
#pragma unroll
    for (int i = 0; i < HC; i++) {
      comb[i][j] = coef_s[2 * HC + i * HC + j];
    }
  }
#if SASS5_BF16_PACKROUND
#pragma unroll
  for (int k = 0; k < 4; k++) { // the 8 columns, rounded in pairs
    s5_bf16r2(s[2 * k], s[2 * k + 1], s[2 * k], s[2 * k + 1]);
  }
#else
#pragma unroll
  for (int k = 0; k < 8; k++) { // the 8 columns
    s[k] = __bfloat162float(__float2bfloat16(s[k])); // the all-reduced bf16
  }
#endif
#pragma unroll
  for (int j = 0; j < HC; j++) {
    uint4 ou;
    __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      auto rik = [&](int i) {
        return __bfloat162float(
            reinterpret_cast<__nv_bfloat16 const *>(&ru[i])[k]);
      };
      float a = __fmul_rn(comb[0][j], rik(0));
#pragma unroll
      for (int i = 1; i < HC; i++) {
        a = __fadd_rn(a, __fmul_rn(comb[i][j], rik(i)));
      }
      ob[k] = __float2bfloat16(__fadd_rn(__fmul_rn(post[j], s[k]), a));
      if constexpr (NORM) {
        y[k] += pre[j] * __bfloat162float(ob[k]);
      }
    }
    if constexpr (STORE_ROUT) {
      *reinterpret_cast<uint4 *>(rout + ((size_t)t * HC + j) * H + c) = ou;
    }
  }
}

template <size_t SOFF, int H, int HC, bool NORM, bool CHECK_WORDS = false,
          bool FP32_MAILBOX = false, bool LAMPORT = false, bool XQ = false>
__device__ HC_TASK_INLINE void hc_post_combine_one_task(
    G const &g,
    float const *coef,
    uint32_t const *coef_cnt,
    uint32_t coef_need,
    __nv_bfloat16 const *res,
    __nv_bfloat16 *rout,
    [[maybe_unused]] __nv_bfloat16 const *gamma,
    [[maybe_unused]] __nv_bfloat16 *x,
    [[maybe_unused]] unsigned char *xq, // (XQ) as hc_post_combine_task's
    uint32_t *done_cnt,
    int t,
    float norm_eps) {
  constexpr int ELEM_BYTES = FP32_MAILBOX ? 4 : 2;
  constexpr size_t S_RANK = (size_t)T * H * ELEM_BYTES;
  constexpr int PARTS = 4, COLS = H / PARTS, NV = COLS / 8;
  static_assert(PARTS * COLS == H && COLS % 8 == 0 && NV <= 256,
                "hc_post_combine_one_task: whole 8-column vectors, one per thread");
  static_assert(!LAMPORT, "hc_post_combine_one_task: not with a Lamport mailbox");
  static_assert(!REARM, "hc_post_combine_one_task: not with REARM (the re-arm is "
                       "inside the read path)");
#if defined(STATIC_X_FLAG)
#error "hc_post_combine_one_task: not with STATIC_X_FLAG (H1)"
#endif
#if defined(HCP_FAST_REARM)
#error "hc_post_combine_one_task: not with HCP_FAST_REARM"
#endif
  int const v = threadIdx.x, lane = v & 31;
  // R and gamma of the four parts into L1 ahead of their use (a prefetch holds no
  // registers; the loads where they are used read the same values)
  if (v < NV) {
#pragma unroll
    for (int q = 0; q < PARTS; q++) {
      int const c = q * COLS + 8 * v;
#pragma unroll
      for (int i = 0; i < HC; i++) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(
            res + ((size_t)t * HC + i) * H + c));
      }
      if constexpr (NORM) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(gamma + c));
      }
    }
  }
  __shared__ float coef_s[HC_COEF];
  __shared__ float red_s[8];
  __shared__ float rn_s;
  if (v == 0) {
    cnt_wait(coef_cnt, coef_need); // acquire: the coefficients of every token
  }
  __syncthreads();
  if (v < 2 * HC + HC * HC) {
    coef_s[v] = coef[(size_t)t * HC_COEF + v];
  }
  __syncthreads();
  if constexpr (NORM) {
    float all = 0.f; // thread 0: the parts' totals, in part order
#pragma unroll 1
    for (int q = 0; q < PARTS; q++) {
      int const c = q * COLS + 8 * v;
      unsigned char const *row =
          g.rv + SOFF + rg_set() + ((size_t)t * H + (size_t)q * COLS) * ELEM_BYTES;
      float ss = 0.f; // threads >= NV: 0, as the four-task code's
      if (v < NV) {
        float s[8];
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hcp_one_task_part<S_RANK, H, HC, NORM, CHECK_WORDS, FP32_MAILBOX>(
            g, row, v, c, t, res, rout, coef_s, s, y);
#pragma unroll
        for (int k = 0; k < 8; k++) { // the squares of the fp32 sum
          ss += y[k] * y[k];
        }
      }
#pragma unroll
      for (int step = 0; step < 5; ++step) {
        ss += __shfl_xor_sync(0xffffffffu, ss, 16 >> step);
      }
      if (lane == 0) {
        red_s[v >> 5] = ss;
      }
      __syncthreads();
      if (v == 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
          tot += red_s[w];
        }
        all += tot; // in part order
      }
      __syncthreads(); // red_s is the next part's
    }
    if (v == 0) {
      rn_s = rsqrtf(all / (float)H + norm_eps);
    }
    __syncthreads();
    float const rn = rn_s;
#pragma unroll 1
    for (int q = 0; q < PARTS; q++) {
      if (v < NV) {
        int const c = q * COLS + 8 * v;
        unsigned char const *row =
            g.rv + SOFF + rg_set() + ((size_t)t * H + (size_t)q * COLS) * ELEM_BYTES;
        float s[8];
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        // the same slots, read again: the same s, the same combine, the same y
        hcp_one_task_part<S_RANK, H, HC, NORM, CHECK_WORDS, FP32_MAILBOX, false>(
            g, row, v, c, t, res, rout, coef_s, s, y);
        float yb[8];
#if SASS5_BF16_PACKROUND
#pragma unroll
        for (int k = 0; k < 4; k++) {
          s5_bf16r2(y[2 * k], y[2 * k + 1], yb[2 * k], yb[2 * k + 1]);
        }
#else
#pragma unroll
        for (int k = 0; k < 8; k++) {
          yb[k] = __bfloat162float(__float2bfloat16(y[k]));
        }
#endif
        uint4 const gm = __ldg(reinterpret_cast<uint4 const *>(gamma + c));
        __nv_bfloat16 const *gb = reinterpret_cast<__nv_bfloat16 const *>(&gm);
#if SASS5_BF16_BITMOVE
        (void)gb;
#endif
        uint4 ou;
        __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
        for (int k = 0; k < 8; k++) { // SGLang's fused norm: one rounding
#if SASS5_BF16_BITMOVE
          ob[k] = __float2bfloat16(yb[k] * rn * s5_bf16_at(gm, k));
#else
          ob[k] = __float2bfloat16(yb[k] * rn * __bfloat162float(gb[k]));
#endif
        }
        *reinterpret_cast<uint4 *>(x + (size_t)t * H + c) = ou;
#ifdef HCP_WRITE_XQ
        if constexpr (XQ) {
          hcp_write_xq8<H>(xq, c, t, ou);
        }
#endif
      }
    }
  } else {
#pragma unroll 1
    for (int q = 0; q < PARTS; q++) {
      if (v < NV) {
        int const c = q * COLS + 8 * v;
        unsigned char const *row =
            g.rv + SOFF + rg_set() + ((size_t)t * H + (size_t)q * COLS) * ELEM_BYTES;
        float s[8], y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        hcp_one_task_part<S_RANK, H, HC, NORM, CHECK_WORDS, FP32_MAILBOX>(
            g, row, v, c, t, res, rout, coef_s, s, y);
      }
    }
  }
  __syncthreads();
  if (v == 0) {
    cnt_add(done_cnt, 1); // release: this token's columns (once, not four times)
  }
}

// hc_post_combine task (part x, token y). SEND: [GPUS][T][H] mailbox;
// RES: the input streams; COEF: the hc_coef node.
// PARAMS {H, HC, NORM, norm eps (fp32 bits), optional cluster width (0 or 8), optional data ranks (4 or 5)}.
// BUF_SLOTS {R, R', [gamma, x, [ssq[, xq[?]]]]}; ssq is required only for fallback RMSNorm.
// (DSV41_MOE_FOLD_SEND_HCP) folded MoE send: BUF_SLOTS additionally has {RK, coef slot, coef
// counter, coef need} after those (index FOLD_BASE); SELF::buf is the node's own mailbox exchange
// buffer; SEND is the shared-down slots GEMM; COEF is the routed-rows expert node; RES is the coef
// node (unused by the body: the residual is BUF_SLOTS[0]). The task waits the expert counter, computes
// its columns' local partial in sum_store's order, multicasts the same bf16 16-B vector into its rank's
// mailbox slot, then runs the existing mailbox poll and post (tasks/sum_store.cuh is not used for
// this build).
// Both mailbox formats use 16-byte publication vectors. The producer's
// exchange slot size selects BF16 or FP32. Grid (8,T,1), block (256,1,1),
// with x equal to the hardware CTA rank.
// Each token's eight tasks rendezvous in the same cluster, in the same order
// relative to other collectives. The first Q ranks each own H/Q columns; the
// other ranks only rendezvous. The counter counts all eight tasks per token.
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class SEND,
          class RES,
          class COEF,
          class... IN>
#ifdef HC_RUN_NOINLINE // measurement only: the task's dispatch as a function of its own
__device__ __noinline__ void run_hc_post_combine(
#else
__device__ __forceinline__ void run_hc_post_combine(
#endif
        Maps const &,
                                                    G const &g,
                                                    KernelLocals &L,
                                                    StaticTask const &tk,
                                                    bool warm = true) {
  constexpr int H = PARAMS::v[0], HC = PARAMS::v[1];
  constexpr bool NORM = PARAMS::v[2] != 0;
  constexpr int CLUSTER_WIDTH = param_or0<PARAMS, 4>();
  constexpr int DATA_RANKS = param_or0<PARAMS, 5>();
  constexpr int Q = CLUSTER_WIDTH == 0 ? SELF::x : (DATA_RANKS == 0 ? 4 : DATA_RANKS);
  static_assert(CLUSTER_WIDTH == 0 || Q != 5 || H == 5120,
                "five-part mHC uses the Mega H5120 partition");
  static_assert(CLUSTER_WIDTH == 0 ||
                    (CLUSTER_WIDTH == 8 && SELF::x == 8 && SELF::z == 1 && NORM),
                "hc_post_combine: cluster mode requires a normalized (8,T,1) grid");
  // (DSV41_MOE_FOLD_SEND_HCP) BUF_SLOTS[base .. base + 3] = {RK, coef slot, coef counter,
  // coef need}: the MoE sum_store's send half folded into this task. The node owns the mailbox
  // exchange buffer (SELF::buf), its first input is the shared part's slots GEMM (SEND) and its
  // third the routed rows' expert node (COEF), whose buffer/counter/grid are the routed rows.
  // A non-fold hc_post_combine has exactly `base` buffer slots (the trailing -1 sentinel is
  // not reached), so slot_or returns 0 and every existing path is unchanged.
  constexpr int XQ = param_or0<PARAMS, 6>() != 0;
  // (DSV41_EG_EPOST=1, engram-host MoE only) params[7] = 1: the node's
  // counters are per token -- task (q, t) increments word SELF::counter + t,
  // so the Engram gate task (i, t) waits only for its token's Q post tasks
  // (engram_gate.cuh EPOST). The release/acquire ordering is unchanged.
  constexpr bool EPOST = param_or0<PARAMS, 7>() != 0;
  constexpr int FOLD_BASE = 2 + (NORM ? 3 : 0) + (XQ ? 1 : 0);
  constexpr int FOLD_RK = slot_or<BUF_SLOTS, FOLD_BASE, 0>();
  constexpr bool FOLD = FOLD_RK > 0;
  constexpr int MAILBOX_SLOT = FOLD ? SELF::buf : SEND::buf;
  constexpr bool FP32_MAILBOX = !FOLD && SEND::buf >= 0 &&
      exchange_bytes[SEND::buf < 0 ? 0 : SEND::buf] == (size_t)GPUS * T * H * 4;
  static_assert(
      MAILBOX_SLOT >= 0 && exchange_bytes[MAILBOX_SLOT] == (size_t)GPUS * T * H * (FP32_MAILBOX ? 4 : 2),
      "hc_post_combine: expected [GPUS][T][H] mailbox");
  static_assert(!FOLD || (!FP32_MAILBOX && SELF::buf >= 0),
                "hc_post_combine fold: the node owns a bf16 mailbox exchange buffer");
  static_assert(COEF::buf >= 0 && COEF::counter >= 0 && (FOLD || COEF::x == T),
                "hc_post_combine: an hc_coef node's coefficients (fold: the routed rows' expert node)");
  static_assert(SELF::y == T && SELF::counter >= 0,
                "hc_post_combine: grid (parts, T tokens), its counter");
  constexpr int COEF_SLOT = FOLD ? slot_or<BUF_SLOTS, FOLD_BASE + 1, -1>() : COEF::buf;
  constexpr int COEF_COUNTER = FOLD ? slot_or<BUF_SLOTS, FOLD_BASE + 2, 0>() : COEF::counter;
  constexpr int COEF_NEED = FOLD ? slot_or<BUF_SLOTS, FOLD_BASE + 3, 0>() : COEF::x;
  static_assert(COEF_SLOT >= 0 && COEF_COUNTER >= 0 && COEF_NEED > 0,
                "hc_post_combine fold: the hc_coef buffer/counter/need in BUF_SLOTS");
  static_assert(!FOLD || (SEND::buf >= 0 && SEND::y >= 1 && SEND::y <= 16 &&
                          param_or0<SEND, 0>() == 0 && param_or0<SEND, 2>() == H),
                "hc_post_combine fold: the first input is the shared-down slots GEMM [P][T][H] fp32");
  static_assert(!FOLD || (COEF::x * COEF::y * COEF::z > 0 && COEF::buf >= 0 && COEF::counter >= 0),
                "hc_post_combine fold: the third input is the routed rows' expert node");
  __nv_bfloat16 const *gamma = nullptr;
  __nv_bfloat16 *x = nullptr;
  float *ssq = nullptr;
  unsigned char *xq = nullptr;
  if constexpr (NORM) {
    gamma = buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 2>());
    x = buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 3>());
    if constexpr (CLUSTER_WIDTH == 0) {
      ssq = buf_at<float>(g, slot_at<BUF_SLOTS, 4>());
    }
  }
  // (DSV41_STATIC_QUANT_IN_COMBINE) params[6] = 1: this post also writes the next kernel's x_q (HCP_WRITE_XQ);
  // its buffer is the node's 6th buffer slot. The fallback post only (one with x: NORM)
#ifndef HCP_WRITE_XQ
  static_assert(!XQ, "hc_post_combine: x_q from the post needs -DHCP_WRITE_XQ");
#endif
  static_assert(!XQ || (NORM && CLUSTER_WIDTH == 0),
                "hc_post_combine: x_q is written by the post that writes x (the fallback post)");
  if constexpr (XQ) {
    xq = buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 5>());
  }
  // GEMM publishers describe N in parameter 2; sum_store has only N and optional RK.
  constexpr bool GEMM_PUBLISH = !FOLD && param_or0<SEND, 2>() == H;
#if defined(DSV41_MOE_LAMPORT) && DSV41_MOE_LAMPORT
  constexpr bool LAMPORT = !FOLD && !GEMM_PUBLISH && !FP32_MAILBOX && param_or0<SEND, 1>() > 0;
#else
  constexpr bool LAMPORT = false;
#endif
  // The Lamport reader resets its own slot independently of scratch-buffer REARM.
  static_assert(!LAMPORT || EXCHANGE_SETS >= 3,
                "Lamport routed mailbox requires at least three exchange generations");
  static_assert(!FOLD || !LAMPORT, "hc_post_combine fold: not with a Lamport mailbox");
  // DSV41_HC_ONE_TASK: the fallback's grid (1, T, 1) -- one task per token
  // (hc_post_combine_one_task); every other grid: the four-task code, as before.
  constexpr bool ONE_TASK = CLUSTER_WIDTH == 0 && SELF::x == 1;
  static_assert(!FOLD || !ONE_TASK, "hc_post_combine fold: not with DSV41_HC_ONE_TASK");
  static_assert(!EPOST || (CLUSTER_WIDTH == 0 && SELF::x > 1 && SELF::y == T && SELF::counter >= 0),
                "hc_post_combine EPOST: per-token counters need a non-cluster (Q, T, 1) grid, Q > 1");
  float const *fold_part = nullptr;
  float const *fold_rows = nullptr;
  uint32_t const *fold_rows_cnt = nullptr;
  uint32_t fold_rows_target = 0;
  if constexpr (FOLD) {
    fold_part = buf_at<float const>(g, SEND::buf);
    fold_rows = buf_at<float const>(g, COEF::buf);
    fold_rows_cnt = cnt_now(g) + COEF::counter;
    fold_rows_target = (uint32_t)(COEF::x * COEF::y * COEF::z);
  }
  constexpr size_t SOFF = exchange_offset[MAILBOX_SLOT < 0 ? 0 : MAILBOX_SLOT];
  // (EPOST) task (q, t) publishes its token's word SELF::counter + t; all
  // other builds use the node's single counter word (offset 0).
  uint32_t *const self_cnt = cnt_now(g) + SELF::counter + (EPOST ? tk.y : 0);
  if constexpr (ONE_TASK) {
    hc_post_combine_one_task<exchange_offset[SEND::buf], H, HC, NORM, GEMM_PUBLISH,
                             FP32_MAILBOX, LAMPORT, XQ>(
        g,
        buf_at<float const>(g, COEF::buf),
        cnt_now(g) + COEF::counter,
        COEF::x,
        buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 1>()),
        gamma,
        x,
        xq,
        self_cnt,
        tk.y,
        __int_as_float(PARAMS::v[3]));
  } else {
  hc_post_combine_task<SOFF, H, HC, Q, NORM,
                       GEMM_PUBLISH, FP32_MAILBOX, CLUSTER_WIDTH, LAMPORT, XQ,
                       FOLD_RK, FOLD ? SEND::y : 0>(
      g,
      buf_at<float const>(g, COEF_SLOT),
      cnt_now(g) + COEF_COUNTER,
      COEF_NEED,
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 1>()),
      gamma,
      x,
      ssq,
      xq,
      L.sm,
      self_cnt,
      tk.x,
      tk.y,
      __int_as_float(PARAMS::v[3]),
      fold_part,
      fold_rows,
      fold_rows_cnt,
      fold_rows_target,
      warm STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
#ifdef STATIC_X_FLAG
  // H1: one flag per output partition. With re-arm, the data rank published
  // before resetting its mailbox slots; otherwise publish here.
  if constexpr (NORM) {
    static_assert(Q * SELF::y == XFLAG_N,
                  "hc_post_combine (H1): XFLAG_N words, one per output partition");
    if constexpr (!REARM) {
      if (threadIdx.x == 0 && tk.x < Q) {
        x_flag_store(g, tk.y * Q + tk.x);
      }
    }
  }
#endif
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_hc_post_combine() {
  return 0;
}

} // namespace static_mk
