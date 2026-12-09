#!/usr/bin/env python3
"""SWIGLU_CHQ_STAGE: open the W2 ring per 256-column group instead of per slot.

The W2P probe showed what holds the expert node's tail: a W2-serving CTA issues
its weight TMAs and then blocks on the ring for ~8.3 us (14.6 on the tail CTAs),
because the acts loader refuses to load any of a slot's h_q until *all* MT13 W13
items of that slot are quantized. The ring is 6 stages deep and every stage waits
for both arrivals, so six slots' worth of weight traffic sits behind h_q.

A W2 stage carries K tiles 2s and 2s+1 -- 128 columns each -- i.e. the W13 items
[4s, 4s+4). This gates the acts for stage s on exactly those items and leaves the
rest of the slot to arrive later. The value and the fp32 order are untouched: an
item's count is bumped only after its h_q/scale stores and the bar.sync, exactly
where CHQ[slot] is bumped today, and the counter block is reset wholesale each
launch (host.cuh: BufReset{g.cnt, NCNT*4}).

Counters: CHQG = CNT + 96 is the next free 32-counter line of the node's block
(CNT: SMs done, +32: W2NEXT, +64: CHQ, +96: this).
"""
P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
src = open(P).read()
assert "SWIGLU_CHQ_STAGE" not in src, "already patched"

def rep(old, new, n=1):
    global src
    c = src.count(old)
    assert c == n, (c, old[:80])
    src = src.replace(old, new)

# 1) flag + counter base
rep("""#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 0
#endif
""",
"""#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 0
#endif

// SWIGLU_CHQ_STAGE: gate a W2 stage's h_q on the 256-column group it carries
// (the W13 items [4s, 4s+4)) instead of on the whole slot. The W2P probe measured
// the weight issue blocked 8.3 us (14.6 on the tail) behind the whole-slot wait.
// 0 = the shipped whole-slot wait.
#ifndef SWIGLU_CHQ_STAGE
#define SWIGLU_CHQ_STAGE 0
#endif
""")

# 2) consumer: per-stage group wait
rep("""      if constexpr (ACTS) {
        if (slot != chk) {
          cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
          asm volatile("fence.proxy.async.global;" ::: "memory");
          chk = slot;
        }
""",
"""      if constexpr (ACTS) {
#if SWIGLU_CHQ_STAGE
        // stage s carries K tiles 2s, 2s+1 (128 columns each) = the W13 items
        // [4s, 4s+4); wait for those and only those.
        {
          constexpr int MT = RES::MT13, NG = (MT + 3) / 4;
          int const lo = 4 * s, hi = lo + 4 < MT ? lo + 4 : MT;
          int const need = hi > lo ? hi - lo : 0;
          if (need > 0) {
            cnt_wait(g.cnt + RES::CHQG + slot * NG + (lo >> 2), need);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
        }
        (void)chk;
#else
        if (slot != chk) {
          cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
          asm volatile("fence.proxy.async.global;" ::: "memory");
          chk = slot;
        }
#endif
""")

# 3) producer: bump the group counter alongside CHQ
rep("""        if (threadIdx.x == 64) {
          cnt_add(g.cnt + RES::CHQ + slot, 1); // the W2 loaders acquire MT13
        }
""",
"""        if (threadIdx.x == 64) {
          cnt_add(g.cnt + RES::CHQ + slot, 1); // the W2 loaders acquire MT13
#if SWIGLU_CHQ_STAGE
          // this item covers features [64 mt, 64 mt + 64) = the group mt/4
          cnt_add(g.cnt + RES::CHQG + slot * ((RES::MT13 + 3) / 4) + (mt >> 2), 1);
#endif
        }
""")

# 4) the counter base: ExpertSlots is in moe_experts.cuh
M = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/moe_experts.cuh"
m = open(M).read()
old = """  static constexpr int HQ = HQ_, HSF = HSF_, CNT = CNT_, W2NEXT = CNT_ + 32,
                       CHQ = CNT_ + 64;"""
new = """  static constexpr int HQ = HQ_, HSF = HSF_, CNT = CNT_, W2NEXT = CNT_ + 32,
                       CHQ = CNT_ + 64,
                       // (SWIGLU_CHQ_STAGE) the next free line: per (slot, 256-column
                       // group), the W13 items that quantized it
                       CHQG = CNT_ + 96;"""
assert m.count(old) == 1, m.count(old)
open(M, "w").write(m.replace(old, new))

open(P, "w").write(src)
print("patched chq_stage ok")
