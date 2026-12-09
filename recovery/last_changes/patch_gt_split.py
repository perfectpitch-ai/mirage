#!/usr/bin/env python3
"""GT_BATCH_SPLIT: issue the split-K part loads together instead of serially.

The last-arriving split reads `splits` fp32 partials, one
`ld.relaxed.gpu.global.b32` per part, and the `sum = sum + v` that consumes each
result sits between it and the next load -- with the asm's memory clobber the
compiler cannot hoist them, so they are `splits` serial L2 round trips.
Batching them into registers and then adding in the same part order loads all
of them in one round trip and is bit-identical (same values, same order).
"""
P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/gemm_tile.cuh"
src = open(P).read()
assert "GT_BATCH_SPLIT" not in src, "already patched"

old = """  if (last) {
    float sum = 0.f;
    for (int p = 0; p < splits; ++p) {
      uint32_t bits;
      asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                   : "=r"(bits) : "l"(parts + (size_t)p * N + col) : "memory");
      float const v = __uint_as_float(bits);
      sum = p == 0 ? v : sum + v;
    }
    woa_store_quant(out, N, row0, row, sum);"""
new = """  if (last) {
    float sum;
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
    woa_store_quant(out, N, row0, row, sum);"""
assert src.count(old) == 1, src.count(old)
src = src.replace(old, new)

# flag, before its first use (the file already has a GT_SLEEP_NS block)
anchor = "#ifndef GT_SLEEP_NS"
assert src.count(anchor) == 1
src = src.replace(anchor, """#ifndef GT_BATCH_SPLIT
#define GT_BATCH_SPLIT 0
#endif

""" + anchor)

open(P, "w").write(src)
print("patched gt_split ok")
