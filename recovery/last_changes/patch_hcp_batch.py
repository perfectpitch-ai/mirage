#!/usr/bin/env python3
"""HCP_BATCH: poll hc_post_combine's Q part sums with all loads in flight.

The shipped loop retires one acquire round trip per part because `all += ...`
consumes each load before the next address is issued. HCP_BATCH issues all Q
acquire loads (same instruction, same acquire semantics) back to back, checks
the sentinel, and adds in the same part order -- bit-identical, Q round trips
folded into one. Unlike HCP_VPOLL it needs no 16-byte alignment.
"""
P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/hc_post_combine.cuh"
src = open(P).read()
assert "HCP_BATCH" not in src, "already patched"

old = """#else
        for (int p = 0; p < Q; p++) { // in part order: the same on every GPU
"""
new = """#elif defined(HCP_BATCH)
        // Q acquire loads issued together (the same ld.acquire per part), then the
        // same fp32 order: the serial loop retires one round trip per part because
        // each result feeds `all` before the next address is issued.
        uint32_t ub[Q];
        bool okb;
        do {
#pragma unroll
          for (int p = 0; p < Q; p++) {
            ub[p] = cnt_ld(reinterpret_cast<uint32_t const *>(ssq + (size_t)t * Q + p));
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
"""
assert src.count(old) == 1, src.count(old)
src = src.replace(old, new)
open(P, "w").write(src)
print("patched hcp_batch ok")
