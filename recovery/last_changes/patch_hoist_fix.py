#!/usr/bin/env python3
"""Two diagnostic-only fixes the review found, plus the GT_BATCH_SPLIT guard.

1. NOP + FRONT_HOIST is not a comparable arm (the hoisted path skipped the
   cnt_wait the NOP ceiling is measured against): make it a compile error so it
   cannot be run by accident.
2. The hoisted path never wrote L.stage_stamps[0] (MOE_FRONT_STAMPS builds would
   report stamp[1]-stamp[0] against stale memory): write it where hmk[0] is taken.
3. GT_BATCH_SPLIT: fall back to the serial loop when splits > 8 instead of
   silently dropping parts.
"""
S = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
G = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/gemm_tile.cuh"

s = open(S).read()
assert "NOP + SWIGLU_FRONT_HOIST" not in s

# 1) NOP is diagnostic-only and not comparable under the hoist
old = """#if defined(STATIC_SWIGLU_NOP) && STATIC_SWIGLU_NOP
"""
new = """#if defined(STATIC_SWIGLU_NOP) && STATIC_SWIGLU_NOP
#if SWIGLU_FRONT_HOIST
#error "STATIC_SWIGLU_NOP + SWIGLU_FRONT_HOIST: the hoisted path skips the x_q wait this ceiling is measured against"
#endif
"""
assert s.count(old) == 1
s = s.replace(old, new)

# 2) stage_stamps[0] on the hoisted path
old = """    if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
"""
new = """    if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
    if (threadIdx.x == 0 && L.stage_stamps) L.stage_stamps[0] = hmk[0];
#endif
"""
assert s.count(old) == 1
s = s.replace(old, new)

# ... and on the hoist>=2 branch, where hmk[0] is taken after the barrier
old = """      if (threadIdx.x == 0) hmk[0] = gtime(); // record built inside the wait
"""
new = """      if (threadIdx.x == 0) hmk[0] = gtime(); // record built inside the wait
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
      if (threadIdx.x == 0 && L.stage_stamps) L.stage_stamps[0] = hmk[0];
#endif
"""
assert s.count(old) == 1
s = s.replace(old, new)
open(S, "w").write(s)

g = open(G).read()
old = """    float sum;
#if GT_BATCH_SPLIT
    // The parts are independent addresses; only the accumulation order matters
    // (fp32 adds are order-sensitive, so the order below is kept exactly). Issue
    // every load back to back -- one round trip instead of `splits` -- then add.
    {
      uint32_t bits[8];
      int const n = splits < 8 ? splits : 8;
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
    }
#else
    sum = 0.f;
    for (int p = 0; p < splits; ++p) {
      uint32_t bits;
      asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                   : "=r"(bits) : "l"(parts + (size_t)p * N + col) : "memory");
      float const v = __uint_as_float(bits);
      sum = p == 0 ? v : sum + v;
    }
#endif
"""
new = """    float sum = 0.f;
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
"""
assert g.count(old) == 1, g.count(old)
g = g.replace(old, new)
open(G, "w").write(g)
print("fixes ok")
