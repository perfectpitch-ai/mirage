// tasks/topk_route.cuh -- the routing of one token t: add the router's NSPLIT
// partial sums of row t (lpart = the router node's output, K parts in slots
// (gemm_tile.cuh COMBINE_SLOTS), in a fixed order so that every GPU routes the
// same way), sigmoid, + score correction bias, top K of the NE experts,
// renormalise the K sigmoid scores (and multiply them by the routed scaling
// factor, if there is one) -> K (expert, weight) pairs, written to `pairs`
// (the node's buffer, [T][K]) as expert << 32 | weight bits
// (0xFF-prefilled: moe_experts polls them). Sub-experts (DUP > 1): each expert
// is DUP experts of the expert bank (its intermediate in DUP parts, e.g. one
// GPU's 512 features of GLM-5.3-Flash as 2 x 256), so expert e gives DUP pairs
// (e DUP + j, weight), j < DUP: [T][K DUP] pairs. Shared experts (SHARED > 0,
// GLM-5.3-Flash's shared expert as 2 sub-experts, run in the experts node's
// queue): every token also gets the SHARED bank experts after the routed ones,
// (NE DUP + s, 1.0), s < SHARED: [T][K DUP + SHARED] pairs. warm = false (this
// node's first task on the SM: its code is cold; static_schedule.case_code):
// first a dry pass, the same code on bias-only scores without loading or
// storing anything (it loads the instructions while the router's sums are on
// their way), then the real pass. 256 threads. ROWS < T (params[5]; a serving
// framework's speculative verify step of ROWS live rows, the rest idle): a row
// t >= ROWS is not routed: its K DUP routed pairs are the shared bank experts
// (expert 0 without shared experts) at weight 0, so it streams no expert of its
// own (its logits are not read, not re-armed).
// COPY0 (params[7] = 1; 11-21, with ROWS < T and no shared bank experts: the
// DSv4.1 decode builds of 1 / 2 / 4 live rows): an idle row's pairs are row
// 0's experts at weight 0 (polled from row 0's pairs) instead of expert 0, so
// no expert outside the live rows' is streamed. Row 0 waits for nothing in the
// node; the plan must not put row 0's task behind another row's on its SM
// (moe_demo.hand_plan asserts it).
// RT_ROWS (params[8] = 1; DSV41_ADAPT_RUNTIME_ROWS, with COPY0 and ROWS == T):
// the live row count is read at run time from a device int32 scalar in buffer
// slot 1 (BUF_SLOTS: bias, valid_rows), so one T-row build serves both a full
// T-row verify and a shorter live-row verify: a row t >= valid_rows[0] takes
// the COPY0 idle branch (row 0's experts at weight 0); rows t < valid_rows[0]
// route exactly as the full build does. The live row set must be the same on
// every TP rank (it is a host-written scalar; all ranks write the same value).
// SCORE selects the gate: 0 the sigmoid one above (K3, GLM); 1 DeepSeek-V4's
// Gate.forward (inference/model.py), as torch computes it: scores =
// sqrt(softplus(logit)) (softplus's threshold 20; IEEE expf, log1pf, sqrtf),
// weights = scores / (sum + 1e-20) with the K = 6 scores summed in torch's
// order, and the K pairs sorted by expert id (MoE.forward adds the experts'
// outputs in that order). DSV41_MEGA_PARITY_WIP=1 selects Mega's installed
// SGLang warp-router arithmetic for the text top-6 gate. The packed pairs then
// carry descending biased-score slots (ties: ascending expert ID); the MoE
// builds its expert-major schedule separately.
#pragma once
#include "../core.cuh"

#ifndef TR_SCORE2
// (13.ar.687) experimental bit-exact router score mapping: for NE/2 <= 256, two experts per
// thread (float2 loads) instead of four (float4), halving each thread's serial score chain.
#define TR_SCORE2 1
#endif
__device__ __forceinline__ float2 tr_ldf2_relaxed(float const *p) {
  float x, y;
  asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "l"(p));
  return make_float2(x, y);
}
namespace static_mk {

#ifndef TR_STAGE1_REDUX
#define TR_STAGE1_REDUX 1
#endif
#ifndef TR_STAGE1_PAIR
// (G3) lane-pair pre-sort + lean exact round on the stage-1 redux selection: each lane pre-sorts its
// QN keys once, then each round compares only the lane's best key (mine[0]) -- same lexicographic
// 64-bit maxima and cand_s order (bit-exact). Default off: enable with -DTR_STAGE1_PAIR=1.
#define TR_STAGE1_PAIR 0
#endif
#ifndef TR_STAGE2_PAR4
// (13.ar.706) 4 lanes per candidate rank the NCAND candidates in 12 comparisons each;
// integer rank sums via shfl_xor 1/2 reproduce the serial rank bit-exactly.
#define TR_STAGE2_PAR4 1
#endif
#ifndef TR_GROUP64
// (ar718) 6 x 64-expert stage-1 decomposition for the main NE=384 gate: TR_SCORE2's
// 192 score threads are 6 warps x 32 lanes x 2 experts, i.e. one warp per 64-expert
// gate row block; each warp keeps its two keys per lane in registers, selects its
// top K immediately (no key_s shared stores/loads, no CTA barrier before stage 1)
// and stage 2 ranks GROUPS*K = 6*K = 36 candidates instead of 8*K = 48 (9 instead
// of 12 comparisons per lane). Bit-exact: keys are unique, so the global top K is
// the union of each group's top K for any partition, and every selected key's rank
// among the 36 candidates equals its rank among all NE keys. Macro default 0; StaticMoE injects
// -DTR_GROUP64=1 by default since ar718 combo (DSV41_STATIC_TR_GROUP64=0 or -DTR_GROUP64=0
// disables; main shape only; other shapes keep the 8-group path).
#define TR_GROUP64 0
#endif
#ifndef TR_BIAS_HOIST
// (ar718) issue the topk bias load before the router-part poll loop so its global
// load latency overlaps the poll of the router's K-part partials. Same values, same
// addresses, same arithmetic: bit-exact. Macro default 0; StaticMoE injects -DTR_BIAS_HOIST=1
// by default since ar718 combo (DSV41_STATIC_TR_BIAS_HOIST=0 or -DTR_BIAS_HOIST=0 disables).
#define TR_BIAS_HOIST 0
#endif
#ifndef TR_MERGE_TAIL
// (ar718) merge the sel_s guard and the wsel_s score gather into one K-thread pass
// with one CTA barrier instead of thread 0's serial guard loop plus two barriers.
// Same guarded ids and scores, bit-exact. Macro default 0; StaticMoE injects -DTR_MERGE_TAIL=1
// by default since ar718 combo (DSV41_STATIC_TR_MERGE_TAIL=0 or -DTR_MERGE_TAIL=0 disables).
#define TR_MERGE_TAIL 0
#endif
#ifndef TR_IDLE_DIRECT
// (ar741/ar737) RT_ROWS adaptive rows, default ON (env DSV41_STATIC_TR_IDLE_DIRECT=0 or -DTR_IDLE_DIRECT=0 disables; explicit -D wins)
// -> -DTR_IDLE_DIRECT=1; an explicit -DTR_IDLE_DIRECT=... wins): the row-0
// task writes the idle rows' COPY0 pair words (row 0's expert ids at weight
// +0.0f) in the same real-pass store wave as row 0's own pairs, and the idle
// rows' topk_route tasks return immediately. Same pair words at the same
// positions, bit-identical; removes the idle tasks' poll-row0 -> store ->
// swiglu poll global read-after-write round trip on blocks with live < T.
#define TR_IDLE_DIRECT 1
#endif
#if TR_STAGE1_REDUX
__device__ __forceinline__ uint32_t tr_warp_max_u32(uint32_t v) {
  uint32_t r;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
  return r;
}
#endif

#ifndef DSV41_DRAFT_TOPK_NE128
// (draft-next) Draft topk (NE <= 128): one expert per thread over 128 threads
// instead of 4 experts per thread over NE/4: one serial softplus/expf/sqrtf
// per thread, same p = 0..NSPLIT-1 sum order, bias add, score and key
// (bit-identical). Target NE > 128 keeps the original code path.
#define DSV41_DRAFT_TOPK_NE128 1
#endif

#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
// Adapted from sgl-nvidia-mega 1984e1d, gate_topk.cuh (Apache-2.0;
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES). The installed SGLang
// uses gate reference 2: warp sqrt_softplus and xor reductions 1, 2, 4.
namespace mega_text_gate {
__device__ __forceinline__ float add(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float mul(float a, float b) {
  float d;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float fma(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
__device__ __forceinline__ float max(float a, float b) {
  float d;
  asm("max.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float score(float s) {
  constexpr float HALF_L2E = 0.72134751081466674805f;
  constexpr float HALF_L2E_LO = 9.6298151675000553951e-09f;
  constexpr float LN2 = 0.69314718246459960938f;
  float const nx = max(__uint_as_float(__float_as_uint(s) | 0x80000000u), -500.0f);
  float const n_shift = fma(nx, HALF_L2E, 12582912.0f);
  float const n = add(n_shift, -12582912.0f);
  float const f = fma(nx, HALF_L2E_LO, fma(nx, HALF_L2E, -n));
  float const fl = mul(f, LN2);
  float e = fma(fl, 1.0f / 5040.0f, 1.0f / 720.0f);
  e = fma(e, fl, 1.0f / 120.0f);
  e = fma(e, fl, 1.0f / 24.0f);
  e = fma(e, fl, 1.0f / 6.0f);
  e = fma(e, fl, 0.5f);
  e = fma(e, fl, 1.0f);
  e = fma(e, fl, 1.0f);
  float const w = max(__uint_as_float(__float_as_uint(e) +
                                     (__float_as_uint(n_shift) << 23)), 0.0f);
  float const z = mul(w, w);
  float const d = add(z, 2.0f);
  float inv0;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv0) : "f"(d));
  float const inv = fma(inv0, fma(-d, inv0, 1.0f), inv0);
  float const t = mul(z, inv);
  float const t2 = mul(t, t);
  float poly = fma(t2, 1.0f / 13.0f, 1.0f / 11.0f);
  poly = fma(poly, t2, 1.0f / 9.0f);
  poly = fma(poly, t2, 1.0f / 7.0f);
  poly = fma(poly, t2, 1.0f / 5.0f);
  poly = fma(poly, t2, 1.0f / 3.0f);
  float const two_inv = add(inv, inv);
  float const r = fma(mul(two_inv, t2), poly, two_inv);
  unsigned pos;
  asm("{ .reg .pred p; setp.gtu.f32 p, %1, 0f00000000; "
      "selp.u32 %0, 1, 0, p; }" : "=r"(pos) : "f"(s));
  float const sp = pos ? fma(z, r, s) : r;
  float root;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(sp));
  return mul(root, pos ? 1.0f : w);
}
__device__ __forceinline__ float rank_score(float score, float bias) {
  float const biased = add(score, bias);
  return biased == biased ? add(biased, 0.0f) : -1e30f;
}
__device__ __forceinline__ float sum_top6(float const *w) {
  return add(add(add(w[0], w[1]), add(w[2], w[3])), add(w[4], w[5]));
}
// (13.ar.333) the DSpark draft gate (dspark_num_experts_per_tok = 3): torch's sum of a
// [T, 3] row, accumulated left to right in the topk order.
__device__ __forceinline__ float sum_top3(float const *w) {
  return add(add(w[0], w[1]), w[2]);
}
__device__ __forceinline__ float weight(float w, float sum, float scale) {
  // Mega's text path passes eps = 0; it guards the denominator before div.full.
  float const norm = sum > 0.0f ? sum : 1.0f;
  float q;
  asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(w), "f"(norm));
  return mul(q, scale);
}
} // namespace mega_text_gate
#endif

// the scratch below is in the ring area (from the dynamic base: no load is in
// flight during topk_route)
template <int NE, int K>
constexpr int topk_scratch_bytes() {
  return 2 * NE * 4 + 2 * (NE + 8 * K) * 4 + 2 * K * 4;
}

// N: the router's rows (the logits' row stride, >= NE: rows past NE are
// padding, not read); SCALE_BITS: the fp32 bits of the routed scaling factor
// (0: none); DUP: sub-experts per expert; SHARED: the shared bank experts
// (above); SCORE: the gate (above)
template <int NSPLIT,
          int NE,
          int N,
          int K,
          int SCALE_BITS = 0,
          int DUP = 1,
          int SHARED = 0,
          int ROWS = T,
          int SCORE = 0,
          bool COPY0 = false,
          bool RT_ROWS = false>
__device__ __forceinline__ void topk_route_task(float const *bias,
                                                float *lpart,
                                                unsigned long long *pairs,
                                                int t,
                                                int const *rows_ptr,
                                                char *sm,
                                                bool warm STAGE_STAMP_PARAM WS_PARAM) {
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads(); // the scratch below is in the ring area: the previous tile's
                   // epilogue must have read every landed stage
  static_assert(ROWS >= 1 && ROWS <= T, "topk_route: 1 .. T live rows");
#if TR_IDLE_DIRECT
  int live_rows = T; // RT_ROWS live-row count, for the row-0 writer
#endif
  if constexpr (RT_ROWS) {
    // (DSV41_ADAPT_RUNTIME_ROWS) the live rows from the device scalar; rows past
    // them take the COPY0 branch (row 0's experts, weight 0). This is kept as
    // its own constexpr branch so the non-RT builds below compile the exact
    // source they did before (off-state byte-identical).
    static_assert(COPY0 && SHARED == 0, "topk_route RT_ROWS: needs COPY0 and no shared bank experts");
    int live = rows_ptr ? (int)rows_ptr[0] : T;
    if (live < 1) live = 1;
    if (live > T) live = T;
#if TR_IDLE_DIRECT
    // (TR_IDLE_DIRECT) idle rows publish their pairs from the row-0 task
    // below; an idle row's own task has nothing left to do.
    live_rows = live;
    if (t >= live) return;
#else
    if (t >= live) {
      if (threadIdx.x < K * DUP) {
        unsigned long long r0;
        do {
          asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                       : "=l"(r0)
                       : "l"(pairs + threadIdx.x)
                       : "memory");
        } while (r0 == ~0ull);
        pairs[t * K * DUP + threadIdx.x] =
            (r0 & 0xFFFFFFFF00000000ull) |
            (unsigned long long)__float_as_uint(0.f);
      }
      return;
    }
#endif
  } else if constexpr (ROWS < T) {
    if (t >= ROWS) { // an idle row (the header comment): no expert of its own
      if constexpr (COPY0) {
        static_assert(SHARED == 0, "topk_route COPY0: no shared bank experts");
        if (threadIdx.x < K * DUP) { // row 0's expert at the same place, weight 0
          unsigned long long r0;
          do {
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                         : "=l"(r0)
                         : "l"(pairs + threadIdx.x)
                         : "memory");
          } while (r0 == ~0ull);
          pairs[t * K * DUP + threadIdx.x] =
              (r0 & 0xFFFFFFFF00000000ull) |
              (unsigned long long)__float_as_uint(0.f);
        }
        return;
      }
      if (threadIdx.x < K * DUP + SHARED) {
        int const i = threadIdx.x;
        unsigned const e =
            i < K * DUP
                ? (SHARED > 0 ? NE * DUP + i % (SHARED > 0 ? SHARED : 1) : 0u)
                : NE * DUP + (i - K * DUP);
        pairs[t * (K * DUP + SHARED) + i] =
            ((unsigned long long)e << 32) |
            (unsigned long long)__float_as_uint(i < K * DUP ? 0.f : 1.0f);
      }
      return;
    }
  }
  // stage 1: each warp ranks PER_WARP of the keys and keeps its top K; stage 2
  // ranks those NCAND candidates
  // (ar718 TR_GROUP64) on the main NE=384 gate the 6 TR_SCORE2 warps already own
  // 64 experts each (gate row blocks); they select from their own register keys and
  // stage 2 ranks 6*K instead of 8*K candidates. See TR_GROUP64 above.
  constexpr bool G64 = TR_GROUP64 && TR_STAGE1_REDUX && TR_SCORE2 && NE > 128 &&
                       (NE % 128 == 0) && (NE / 2 <= 256) &&
                       ((NE / 64) * K * 4 <= 256);
  constexpr int GROUPS = G64 ? NE / 64 : 8;
  constexpr int PER_WARP = G64 ? 64 : NE / 8, NCAND = GROUPS * K;
  static_assert(NE % 32 == 0 && PER_WARP <= 128 && PER_WARP >= K &&
                    NCAND <= 256,
                "topk_route: 8 warps of up to 128 experts, top K of each");
  static_assert(!G64 || (TR_SCORE2 && TR_STAGE1_REDUX && PER_WARP == 64),
                "topk_route TR_GROUP64: needs TR_SCORE2 + TR_STAGE1_REDUX, 64 experts per score warp");
  static_assert(SCORE == 0 || (SCORE == 1 && (K == 6 || K == 3)),
                "topk_route: gate 0 (sigmoid) or 1 (DeepSeek-V4: torch's sum "
                "order is fitted for K = 6, and K = 3 for the DSpark draft)");
  // scratch: sc_s [NE] sigmoid scores, [NE] not used, key_s [NE] + cand_s
  // [NCAND] 64-bit keys, sel_s [K], wsel_s [K]
  float *sc_s = reinterpret_cast<float *>(sm);
  unsigned long long *key_s = reinterpret_cast<unsigned long long *>(
      sc_s + 2 * NE); // key = orderable (score + bias) << 32 | (~expert id)
  unsigned long long *cand_s = key_s + NE;
  int *sel_s = reinterpret_cast<int *>(cand_s + NCAND);
  float *wsel_s = reinterpret_cast<float *>(sel_s + K);
  // pass 0 (only when the code is cold: !warm) is the dry pass: the same code
  // on bias-only scores, no loads, no stores; one copy of the code for both
  // passes (unroll 1), so pass 0 loads the instructions pass 1 runs
#pragma unroll 1
  for (int pass = warm ? 1 : 0; pass < 2; pass++) {
    bool const real = pass == 1;
    unsigned long long g64_key[2] = {0ull, 0ull}; // (TR_GROUP64) this lane's two keys
#ifdef WS_ON
    WS_AT(0, threadIdx.x == 0) // wait-split: the real pass begins (the router's logits are polled next)
#endif
    // scores: thread q < NE / 4 owns experts 4q .. 4q + 3; the NSPLIT partial
    // sums are loaded together (float4, independent loads). (draft-next 05)
    // Draft NE <= 128: one expert per thread over 128 threads instead (one
    // serial expf/log1pf/sqrtf per thread instead of four; all NSPLIT partials
    // in flight, the same p = 0..NSPLIT-1 sum order, bias add, score and key).
    if constexpr (DSV41_DRAFT_TOPK_NE128 && NE <= 128) {
      if (threadIdx.x < NE) {
        int const e = threadIdx.x;
        float acc = 0.f;
        float lp[NSPLIT];
#pragma unroll
        for (int p_ = 0; p_ < NSPLIT; p_++) lp[p_] = 0.f;
        if (real) {
#if SASS7_TR_POLL_UMAX
          uint32_t mx;
          do {
#pragma unroll
            for (int p_ = 0; p_ < NSPLIT; p_++) {
              float v;
              float const *const src = lpart + ((size_t)p_ * T + t) * N + e;
              asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];"
                           : "=f"(v)
                           : "l"(src));
              lp[p_] = v;
            }
            mx = 0u;
#pragma unroll
            for (int p_ = 0; p_ < NSPLIT; p_++) {
              mx = max(mx, __float_as_uint(lp[p_]));
            }
          } while (mx == 0xFFFFFFFFu);
#else
          bool all;
          do {
#pragma unroll
            for (int p_ = 0; p_ < NSPLIT; p_++) {
              float v;
              float const *const src = lpart + ((size_t)p_ * T + t) * N + e;
              asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];"
                           : "=f"(v)
                           : "l"(src));
              lp[p_] = v;
            }
            all = true;
#pragma unroll
            for (int p_ = 0; p_ < NSPLIT; p_++) {
              all = all && (__float_as_uint(lp[p_]) != 0xFFFFFFFFu);
            }
          } while (!all);
#endif
        }
#pragma unroll
        for (int p_ = 0; p_ < NSPLIT; p_++) acc += lp[p_];
        float const bs = bias[e];
        float sg, biased;
#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
        if constexpr (SCORE == 1) {
          sg = mega_text_gate::score(acc);
          biased = mega_text_gate::rank_score(sg, bs);
        } else
#endif
        {
          if constexpr (SCORE == 0) {
            sg = 1.0f / (1.0f + __expf(-acc));
          } else { // torch: softplus (x > 20 ? x : log1p(exp(x))), then sqrt
            sg = sqrtf(acc > 20.0f ? acc : log1pf(expf(acc)));
          }
          biased = sg + bs;
        }
        sc_s[e] = sg;
        uint32_t u = __float_as_uint(biased);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        key_s[e] = ((unsigned long long)u << 32) |
                   (unsigned long long)(0xFFFFFFFFu - (uint32_t)e);
      }
    } else if ((TR_SCORE2 && (NE / 2 <= 256)) ? (threadIdx.x < NE / 2) : false) {
      // (13.ar.687) TR_SCORE2: two experts per thread, float2 loads; same per-expert
      // NSPLIT addition order, bias add, score and key mapping (bit-exact).
      float acc[2] = {0.f, 0.f};
      float lp[2][NSPLIT];
#pragma unroll
      for (int k = 0; k < 2; k++)
#pragma unroll
        for (int p_ = 0; p_ < NSPLIT; p_++) lp[k][p_] = 0.f;
#if TR_BIAS_HOIST
      // (ar718) issue the bias load before the router-part poll loop: its latency
      // overlaps the wait for the router's partial sums (same value/address).
      float2 const b2 = *reinterpret_cast<float2 const *>(bias + threadIdx.x * 2);
#endif
      if (real) {
#if SASS7_TR_POLL_UMAX
        uint32_t mx;
        do {
          float2 v[NSPLIT];
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            v[p_] = tr_ldf2_relaxed(lpart + ((size_t)p_ * T + t) * N + threadIdx.x * 2);
          }
          mx = 0u;
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            mx = max(mx, max(__float_as_uint(v[p_].x), __float_as_uint(v[p_].y)));
          }
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            lp[0][p_] = v[p_].x;
            lp[1][p_] = v[p_].y;
          }
        } while (mx == 0xFFFFFFFFu);
#else
        bool all;
        do {
          float2 v[NSPLIT];
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            v[p_] = tr_ldf2_relaxed(lpart + ((size_t)p_ * T + t) * N + threadIdx.x * 2);
          }
          all = true;
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            all = all && validf(v[p_].x) && validf(v[p_].y);
          }
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            lp[0][p_] = v[p_].x;
            lp[1][p_] = v[p_].y;
          }
        } while (!all);
#endif
      }
#pragma unroll
      for (int k = 0; k < 2; k++)
#pragma unroll
        for (int p_ = 0; p_ < NSPLIT; p_++) acc[k] += lp[k][p_];
#if !TR_BIAS_HOIST
      float2 const b2 = *reinterpret_cast<float2 const *>(bias + threadIdx.x * 2);
#endif
      float const bs[2] = {b2.x, b2.y};
#pragma unroll
      for (int k = 0; k < 2; k++) {
        int const e = threadIdx.x * 2 + k;
        float sg, biased;
#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
        if constexpr (SCORE == 1) {
          sg = mega_text_gate::score(acc[k]);
          biased = mega_text_gate::rank_score(sg, bs[k]);
        } else
#endif
        {
          if constexpr (SCORE == 0) {
            sg = 1.0f / (1.0f + __expf(-acc[k]));
          } else {
            sg = sqrtf(acc[k] > 20.0f ? acc[k] : log1pf(expf(acc[k])));
          }
          biased = sg + bs[k];
        }
        sc_s[e] = sg;
        uint32_t u = __float_as_uint(biased);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        unsigned long long const key =
            ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - (uint32_t)e);
        if constexpr (G64) {
          // constant indices keep the two keys in registers (no local-memory array)
          if (k == 0) g64_key[0] = key;
          else g64_key[1] = key;
        } else {
          key_s[e] = key;
        }
      }
    } else if ((!TR_SCORE2 || (NE / 2 > 256)) && threadIdx.x < NE / 4) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 lp[NSPLIT];
#pragma unroll
      for (int p_ = 0; p_ < NSPLIT; p_++) {
        lp[p_] = make_float4(
            0.f, 0.f, 0.f, 0.f); // dry pass: scores from the bias only
      }
      if (real) { // re-load all parts until every one has landed (0xFF prefill)
#if SASS7_TR_POLL_UMAX
        uint32_t mx;
        do {
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            lp[p_] = ldf4_relaxed(lpart + ((size_t)p_ * T + t) * N +
                                  threadIdx.x * 4);
          }
          mx = 0u;
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            mx = max(mx, max(max(__float_as_uint(lp[p_].x), __float_as_uint(lp[p_].y)),
                             max(__float_as_uint(lp[p_].z), __float_as_uint(lp[p_].w))));
          }
        } while (mx == 0xFFFFFFFFu);
#else
        bool all;
        do {
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            lp[p_] = ldf4_relaxed(lpart + ((size_t)p_ * T + t) * N +
                                  threadIdx.x * 4);
          }
          all = true;
#pragma unroll
          for (int p_ = 0; p_ < NSPLIT; p_++) {
            all = all && validf4(lp[p_]);
          }
        } while (!all);
#endif
      }
#pragma unroll
      for (int p_ = 0; p_ < NSPLIT; p_++) {
        acc.x += lp[p_].x;
        acc.y += lp[p_].y;
        acc.z += lp[p_].z;
        acc.w += lp[p_].w;
      }
      float4 const b4 =
          *reinterpret_cast<float4 const *>(bias + threadIdx.x * 4);
      float const lg4[4] = {acc.x, acc.y, acc.z, acc.w},
                  bs4[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        int const e = threadIdx.x * 4 + k;
        float sg, biased;
#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
        if constexpr (SCORE == 1) {
          sg = mega_text_gate::score(lg4[k]);
          biased = mega_text_gate::rank_score(sg, bs4[k]);
        } else
#endif
        {
          if constexpr (SCORE == 0) {
            sg = 1.0f / (1.0f + __expf(-lg4[k]));
          } else { // torch: softplus (x > 20 ? x : log1p(exp(x))), then sqrt
            sg = sqrtf(lg4[k] > 20.0f ? lg4[k] : log1pf(expf(lg4[k])));
          }
          biased = sg + bs4[k];
        }
        sc_s[e] = sg;
        uint32_t u = __float_as_uint(biased);
        u = (u & 0x80000000u)
                ? ~u
                : (u | 0x80000000u); // float -> unsigned with the same order
        key_s[e] =
            ((unsigned long long)u << 32) |
            (unsigned long long)(0xFFFFFFFFu -
                                 (uint32_t)e); // ties: lower expert id wins
      }
    }
    if constexpr (!G64) __syncthreads(); // G64: stage 1 uses the warp's own register keys
#ifdef WS_ON
    WS_AT(1, threadIdx.x == 0) // wait-split: every router part landed, the scores and keys formed
#endif
    // Same unique 64-bit key ordering; only the per-warp selection algorithm changes.
#if TR_STAGE1_REDUX
    if constexpr (NE > 128) { // leave the DSpark draft route unchanged
      if (!G64 || warp < GROUPS) { // G64: warps GROUPS..7 hold no group
      constexpr int QN = (PER_WARP + 31) / 32;
      unsigned long long mine[QN];
      if constexpr (G64) {
        static_assert(QN == 2 && PER_WARP == 64 && !TR_STAGE1_PAIR,
                      "TR_GROUP64: two register keys per lane, no lane-pair pre-sort");
        mine[0] = g64_key[0];
        mine[1] = g64_key[1];
      } else {
#pragma unroll
        for (int q = 0; q < QN; q++) {
          int const i = lane + 32 * q;
          mine[q] = i < PER_WARP ? key_s[warp * PER_WARP + i] : 0ull;
        }
      }
#if TR_STAGE1_PAIR
      // (G3) Lane-pair pre-sort + lean exact round. Sorting each lane's QN keys descending once
      // means only mine[0] can be the warp maximum in every round (keys are unique and sorted:
      // a lane whose mine[0] is not the winner cannot hold it). The round then computes the same
      // lexicographic 64-bit maximum with the same two redux (hi, then the lo of mines whose hi
      // matched) and clears the winner by shifting the lane's keys up. Bit-exact: identical
      // winner sequence and cand_s order to the QN-way loop below. See 01_topk_route_stage1.md.
#pragma unroll
      for (int i = 1; i < QN; i++)
#pragma unroll
        for (int j = i; j > 0; j--) {
          if (mine[j - 1] < mine[j]) {
            unsigned long long const t = mine[j - 1];
            mine[j - 1] = mine[j];
            mine[j] = t;
          }
        }
#pragma unroll 1
      for (int r = 0; r < K; r++) {
        uint32_t const h0 = (uint32_t)(mine[0] >> 32);
        uint32_t const hi = tr_warp_max_u32(h0);
        uint32_t const l0 = h0 == hi ? (uint32_t)mine[0] : 0u;
        uint32_t const lo = tr_warp_max_u32(l0);
        unsigned long long const winner = ((unsigned long long)hi << 32) | lo;
        if (mine[0] == winner) {
#pragma unroll
          for (int q = 0; q + 1 < QN; q++) mine[q] = mine[q + 1];
          mine[QN - 1] = 0ull;
        }
        if (lane == 0) cand_s[warp * K + r] = winner;
      }
#else
#pragma unroll 1
      for (int r = 0; r < K; r++) {
        uint32_t hi = 0;
#pragma unroll
        for (int q = 0; q < QN; q++) {
          uint32_t const h = (uint32_t)(mine[q] >> 32);
          hi = h > hi ? h : hi;
        }
        hi = tr_warp_max_u32(hi);
        uint32_t lo = 0;
#pragma unroll
        for (int q = 0; q < QN; q++) {
          if ((uint32_t)(mine[q] >> 32) == hi) {
            uint32_t const l = (uint32_t)mine[q];
            lo = l > lo ? l : lo;
          }
        }
        lo = tr_warp_max_u32(lo);
        unsigned long long const winner = ((unsigned long long)hi << 32) | lo;
#pragma unroll
        for (int q = 0; q < QN; q++) if (mine[q] == winner) mine[q] = 0ull;
        if (lane == 0) cand_s[warp * K + r] = winner;
      }
#endif
      }
    } else
#endif
    {
    // stage 1: warp w ranks its PER_WARP keys among themselves; the K with rank
    // < K go to cand_s[w * K + rank]
    {
      unsigned long long mine[4];
      int rk[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        int const i = lane + 32 * q;
        mine[q] = (i < PER_WARP) ? key_s[warp * PER_WARP + i] : 0ull;
        rk[q] = 0;
      }
#pragma unroll 16
      for (int j = 0; j < PER_WARP; j++) {
        unsigned long long const o = key_s[warp * PER_WARP + j];
#pragma unroll
        for (int q = 0; q < 4; q++) {
          rk[q] += (o > mine[q]);
        }
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        if (lane + 32 * q < PER_WARP && rk[q] < K) {
          cand_s[warp * K + rk[q]] = mine[q];
        }
      }
    }
    }
    __syncthreads();
#ifdef WS_ON
    WS_AT(2, threadIdx.x == 0) // wait-split: stage 1 (each warp's top K) done
#endif
    // stage 2: select the K largest candidates (keys unique, same order as ranking)
#if TR_STAGE2_PAR4
    if (threadIdx.x < NCAND * 4) { // 4 lanes per candidate: NCAND/4 comparisons each
      int const c = threadIdx.x >> 2, part = threadIdx.x & 3;
      unsigned long long const mine = cand_s[c];
      int rk = 0;
#pragma unroll
      for (int j = part; j < NCAND; j += 4) {
        rk += (cand_s[j] > mine);
      }
#if TR_GROUP64
      if constexpr (G64) {
        // G64: NCAND*4 = 6*K*4 = 144 threads is 4.5 warps; each candidate's 4-lane
        // quad is wholly active or inactive, so synchronize within the quad only.
        unsigned const qmask = 0xFu << ((threadIdx.x & 31) & ~3);
        rk += __shfl_xor_sync(qmask, rk, 1);
        rk += __shfl_xor_sync(qmask, rk, 2);
      } else
#endif
      {
        rk += __shfl_xor_sync(0xffffffffu, rk, 1);
        rk += __shfl_xor_sync(0xffffffffu, rk, 2);
      }
      if (part == 0 && rk < K) {
        sel_s[rk] = (int)(0xFFFFFFFFu - (uint32_t)(mine & 0xFFFFFFFFull));
      }
    }
#else
    if (threadIdx.x < NCAND) {
      unsigned long long const mine = cand_s[threadIdx.x];
      int rk = 0;
#pragma unroll 16
      for (int j = 0; j < NCAND; j++) {
        rk += (cand_s[j] > mine);
      }
      if (rk < K) {
        sel_s[rk] = (int)(0xFFFFFFFFu - (uint32_t)(mine & 0xFFFFFFFFull));
      }
    }
#endif
    __syncthreads();
#if TR_MERGE_TAIL
    // (ar718) guard + score gather in one K-thread pass, one CTA barrier fewer.
    if (threadIdx.x < K) {
      int e = sel_s[threadIdx.x];
      if (e < 0 || e >= NE) e = 0;
      sel_s[threadIdx.x] = e;
      wsel_s[threadIdx.x] = sc_s[e];
    }
    __syncthreads();
#ifdef WS_ON
    WS_AT(3, threadIdx.x == 0) // wait-split: stage 2 (the candidates ranked, the experts chosen) done
#endif
#else
    if (threadIdx.x == 0) { // a guard: the ranks above always fill sel_s
      for (int j = 0; j < K; j++) {
        if (sel_s[j] < 0 || sel_s[j] >= NE) {
          sel_s[j] = 0;
        }
      }
    }
    __syncthreads();
#ifdef WS_ON
    WS_AT(3, threadIdx.x == 0) // wait-split: stage 2 (the candidates ranked, the experts chosen) done
#endif
    if (threadIdx.x < K) {
      wsel_s[threadIdx.x] = sc_s[sel_s[threadIdx.x]];
    }
    __syncthreads();
#endif
    if (threadIdx.x < K) {
      float w;
      unsigned at = threadIdx.x; // the pair's place in the token's K
#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
      if constexpr (SCORE == 1) {
        float const sum = K == 6 ? mega_text_gate::sum_top6(wsel_s)
                                 : mega_text_gate::sum_top3(wsel_s);
        float const scale = SCALE_BITS == 0 ? 1.0f : __int_as_float(SCALE_BITS);
        w = mega_text_gate::weight(wsel_s[threadIdx.x], sum, scale);
      } else
#endif
      {
        float sum = 0.f;
        if constexpr (SCORE == 0) {
          for (int k = 0; k < K; k++) {
            sum += wsel_s[k];
          }
          w = wsel_s[threadIdx.x] / sum;
        } else { // torch's sum of a [T, K] row (fitted on the golden cases for 6)
          if constexpr (K == 6) {
            sum = ((wsel_s[0] + wsel_s[4]) + wsel_s[2]) +
                  ((wsel_s[1] + wsel_s[5]) + wsel_s[3]);
          } else { // K == 3 (the DSpark draft), left to right in the topk order
            sum = (wsel_s[0] + wsel_s[1]) + wsel_s[2];
          }
          w = wsel_s[threadIdx.x] / (sum + 1e-20f);
          at = 0; // sorted by expert id (the ids are distinct)
          for (int k = 0; k < K; k++) {
            at += sel_s[k] < sel_s[threadIdx.x];
          }
        }
        if constexpr (SCALE_BITS != 0) {
          w *= __int_as_float(SCALE_BITS);
        }
      }
      if (real) {
#pragma unroll
        for (int j = 0; j < DUP; j++) {
          pairs[t * (K * DUP + SHARED) + at * DUP + j] =
              ((unsigned long long)(unsigned)(sel_s[threadIdx.x] * DUP + j)
               << 32) |
              (unsigned long long)__float_as_uint(w);
        }
#if TR_IDLE_DIRECT
        if constexpr (RT_ROWS) {
          // (TR_IDLE_DIRECT) row 0's task publishes every idle row's COPY0
          // pair (the same expert id, weight +0.0f) right after row 0's own
          // word, in the same store wave: identical words and positions to the
          // idle tasks' poll-copy above, with no second round trip.
          if (t == 0 && live_rows < T) {
#pragma unroll
            for (int j = 0; j < DUP; j++) {
              unsigned long long const w0 =
                  ((unsigned long long)(unsigned)(sel_s[threadIdx.x] * DUP + j)
                   << 32) |
                  (unsigned long long)__float_as_uint(0.f);
              for (int tt = live_rows; tt < T; tt++) {
                pairs[tt * (K * DUP + SHARED) + at * DUP + j] = w0;
              }
            }
          }
        }
#endif
      }
    }
    if constexpr (SHARED > 0) { // the shared bank experts, weight 1
      if (real && threadIdx.x >= K && threadIdx.x < K + SHARED) {
        int const s_ = threadIdx.x - K;
        pairs[t * (K * DUP + SHARED) + K * DUP + s_] =
            ((unsigned long long)(unsigned)(NE * DUP + s_) << 32) |
            (unsigned long long)__float_as_uint(1.0f);
      }
    }
    if constexpr (REARM) { // the one reader of these parts; after the pairs are
                           // written (off the path to moe_experts); not the
                           // padding rows (never read)
      if (real && threadIdx.x < NE / 4)
#pragma unroll
        for (int p_ = 0; p_ < NSPLIT; p_++) {
          rearm16(lpart + ((size_t)p_ * T + t) * N + threadIdx.x * 4);
        }
    }
    __syncthreads();
#ifdef WS_ON
    WS_AT(4, threadIdx.x == 0) // wait-split: the token's routing pairs written
#endif
    if (pass == 0 && threadIdx.x == 0) {
      STAGE_STAMP_AT(0)
    } // timing build: the dry pass's end
  }
#ifdef STATIC_TIMING_BUILD
  if (warm && threadIdx.x == 0 && stamp) {
    stamp[0] = 0; // timing build: no dry pass
  }
#endif
}

// the sub-experts per expert of a topk_route node P (its params[3]; 1 without)
template <class P>
__host__ __device__ constexpr int topk_dup() {
  return param_or<P, 3, 1>() > 1 ? param_or<P, 3, 1>() : 1;
}
// its shared bank experts (params[4]; 0 without)
template <class P>
__host__ __device__ constexpr int topk_shared() {
  return param_or<P, 4, 0>();
}
// the experts of the bank it routes over (routed sub-experts, then the shared
// ones) and its pairs per token
template <class P>
__host__ __device__ constexpr int topk_bank_experts() {
  return P::v[0] * topk_dup<P>() + topk_shared<P>();
}
template <class P>
__host__ __device__ constexpr int topk_pairs_per_token() {
  return P::v[1] * topk_dup<P>() + topk_shared<P>();
}

// topk_route task x = token x; adds the router's LOGITS::y partial sums (K
// parts in slots; its N rows: NE experts, then padding); PARAMS {NE (experts),
// K (experts per token)[, the routed scaling factor as fp32 bits (0: none)[,
// DUP (sub-experts per expert)[, SHARED (shared bank experts)[, ROWS (live
// rows, the header comment; T)[, the gate (SCORE; 0)]]]]]}; BUF_SLOTS {the score correction bias (a
// graph tensor, [NE] fp32)}; warm: above
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class LOGITS,
          class... REST>
__device__ __forceinline__ void run_topk_route(Maps const &,
                                               G const &g,
                                               KernelLocals &L,
                                               StaticTask const &tk,
                                               bool warm) {
  constexpr int NE = PARAMS::v[0], K = PARAMS::v[1];
  // v[2]: the scaling factor's bits, or v's closing 0 when there are 2 params
  // (param_at requires the param)
  constexpr int SCALE_BITS = PARAMS::v[2], N = LOGITS::v[2];
  static_assert(
      LOGITS::v[0] == COMBINE_SLOTS && N >= NE && N % 4 == 0,
      "topk_route: the router's N >= NE logits, its K parts in slots");
  static_assert(SELF::buf >= 0, "topk_route: its output pairs");
  static_assert(K + topk_shared<PARAMS>() <= 256,
                "topk_route: a thread for each routed and shared pair");
  constexpr int ROWS =
      param_or<PARAMS, 5, 0>() > 0 ? param_or<PARAMS, 5, 0>() : T;
  constexpr int SCORE = param_or0<PARAMS, 6>();
  constexpr bool COPY0 = param_or0<PARAMS, 7>() == 1;
  constexpr bool RT_ROWS = param_or0<PARAMS, 8>() == 1;
  static_assert(!COPY0 || RT_ROWS || ROWS < T, "topk_route COPY0: a build of fewer live rows");
  static_assert(!RT_ROWS || (COPY0 && ROWS == T), "topk_route RT_ROWS: COPY0 and compile-time ROWS == T");
  int const *rows_ptr = nullptr;
  if constexpr (RT_ROWS) rows_ptr = buf_at<int const>(g, slot_at<BUF_SLOTS, 1>());
  topk_route_task<LOGITS::y,
                  NE,
                  N,
                  K,
                  SCALE_BITS,
                  topk_dup<PARAMS>(),
                  topk_shared<PARAMS>(),
                  ROWS,
                  SCORE,
                  COPY0,
                  RT_ROWS>(buf_at<float const>(g, slot_at<BUF_SLOTS, 0>()),
                        buf_at<float>(g, LOGITS::buf),
                        buf_at<unsigned long long>(g, SELF::buf),
                        tk.x,
                        rows_ptr,
                        L.sm,
                        warm STAGE_STAMP_ARG(L.stage_stamps) WS_ARG(L.stage_stamps + 2));
}
// dynamic shared memory: the scratch, inside the ring area
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_topk_route() {
  static_assert(topk_scratch_bytes<PARAMS::v[0], PARAMS::v[1]>() <= RING_BYTES,
                "topk_route: its scratch in the ring area");
  return RING_BYTES;
}

} // namespace static_mk
