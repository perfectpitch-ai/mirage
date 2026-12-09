#!/usr/bin/env python3
"""SWIGLU_FRONT_HOIST: hide the x_q-independent front matter inside the x_q wait.

Default OFF, so the shipped path is unchanged bit-for-bit.

What it does (per MoE launch, per CTA):
  original:  zero -> [thread0: wait x_q, prefetch] -> barrier -> fence
             -> phase_switch: sync, reinit, sync, arm misc0 + issue ZQ_SF TMA,
                wait TMA, cp_sf, poll (warps 2..5), wait cp, sync
             -> build_route_record -> run_dynamic
  hoisted:   zero -> barrier -> thread0: reinit, wait x_q, prefetch,
                                  issue ZQ_SF TMA      (in flight)
             warps 2..5: poll route pairs              (concurrent with the wait)
             -> barrier -> fence -> build_route_record (under the TMA)
             -> wait TMA -> cp_sf -> wait cp -> sync -> run_dynamic

Bit-exact: waits move, values do not. The route pairs are produced by an
earlier launch, so polling before x_q arrives cannot observe a different value
than polling after.

Marks under STATIC_SWIGLU_PHASE: ph[1]=x_q ready, ph[2]=ph[3]=close;
swk[0]=table built, swk[1]=scales landed, swk[2]=close, swk[3]=close.
"""
import sys

P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
src = open(P).read()
assert "SWIGLU_FRONT_HOIST" not in src, "already patched"

def rep(old, new):
    global src
    n = src.count(old)
    assert n == 1, (n, old[:70])
    src = src.replace(old, new, 1)

# 1) the flag
rep("""// SWIGLU_SWITCH_POLL_EARLY: poll the routing pairs concurrently with the phase switch's x_q scale-chunk TMA
// (they are independent round trips; see phase_switch). 1 = overlap, 0 = the original serial order.
#ifndef SWIGLU_SWITCH_POLL_EARLY
#define SWIGLU_SWITCH_POLL_EARLY 0
#endif
""",
"""// SWIGLU_SWITCH_POLL_EARLY: poll the routing pairs concurrently with the phase switch's x_q scale-chunk TMA
// (they are independent round trips; see phase_switch). 1 = overlap, 0 = the original serial order.
#ifndef SWIGLU_SWITCH_POLL_EARLY
#define SWIGLU_SWITCH_POLL_EARLY 0
#endif

// SWIGLU_FRONT_HOIST: run the front matter that does not depend on x_q (ring reinit, the routing-pair poll,
// the route record) inside the CTA's x_q wait, and issue the x_q-scale TMA one barrier earlier so the
// record build hides it. The additive probe showed the slow SMs spending wait_xq 6.0 then switch 2.4 then
// table 1.0-2.0 us strictly in sequence; the front is x_q-independent, so it can live in the wait.
// 0 = the original serial front (bit-identical path).
#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 0
#endif
""")

# 2) open the wrap around the wait+prefetch block
rep("""  if (threadIdx.x == 0) { // x_q: all act_quant tasks (acquire)
""",
"""#if !SWIGLU_FRONT_HOIST
  if (threadIdx.x == 0) { // x_q: all act_quant tasks (acquire)
""")

# 3) close it after the fence
rep("""  asm volatile("fence.proxy.async.global;" ::: "memory"); // TMA reads x_q
""",
"""  asm volatile("fence.proxy.async.global;" ::: "memory"); // TMA reads x_q
#endif // !SWIGLU_FRONT_HOIST (the hoisted front below does wait + prefetch itself)
""")

# 4) the hoist marks
# ADAPTED for the ds41_mega tree (13.ar.216/217): W2_PROBE does not exist there yet, so the
# marks are anchored on the W13_PROBE declaration instead (same place, same purpose).
rep("""  unsigned long long w13mk[3] = {0, 0, 0}; // (13.ar.188) W13_PROBE: this CTA's W13 entry issue bracket
""",
"""  unsigned long long w13mk[3] = {0, 0, 0}; // (13.ar.188) W13_PROBE: this CTA's W13 entry issue bracket
#if SWIGLU_FRONT_HOIST
  unsigned long long hmk[3] = {0, 0, 0}; // FRONT_HOIST marks: record built, scales landed, close
#endif
""")

# 5) open the wrap around the switch+table region
rep("""  // Always: this establishes the ring, the stage counters (gl / gi0 / gi1) and
""",
"""#if !SWIGLU_FRONT_HOIST
  // Always: this establishes the ring, the stage counters (gl / gi0 / gi1) and
""")

# 6) replace the switch+table tail with the hoisted front
HOIST = """#else // SWIGLU_FRONT_HOIST
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
#error "SWIGLU_FRONT_HOIST does not cover DSV41_MOE_BALANCED_EP"
#endif
  // (front hoist) thread 0 waits for x_q, then issues the x_q-scale TMA so it is in flight while warps
  // 2..5 still poll their route pairs; the record is built under that TMA, leaving only the scale copy and
  // the closing barrier after it. The barrier before the reinit is the one the zeroing above needs: warps
  // 2..5 OR into present[]/route_rows[] and must not overtake the zeros.
  {
    constexpr int KT_LAT = RES::KT_LAT, OFF_ZQ_SF = swiglu_moe::Smem<RES>::OFF_ZQ_SF;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (threadIdx.x == 0) ring_reinit(false, RES::MEGA_GEMM2_PIPE ? 2 : 1);
    L.gl = L.gi0 = L.gi1 = 0;
    if (threadIdx.x == 0) {
      cnt_wait(g.cnt + XQ::counter, XQ::x * XQ::y * XQ::z);
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
      ph[1] = gtime(); // x_q ready
#endif
      prefetch_tmap(&maps.m[RES::W13]);
      prefetch_tmap(&maps.m[RES::W13X2]);
      prefetch_tmap(&maps.m[RES::W13SF]);
      prefetch_tmap(&maps.m[RES::W13SFX2]);
      prefetch_tmap(&maps.m[RES::ZQ]);
      prefetch_tmap(&maps.m[RES::ZQ_KT]);
      prefetch_tmap(&maps.m[RES::W2]);
      prefetch_tmap(&maps.m[RES::W2X2]);
      prefetch_tmap(&maps.m[RES::W2SF]);
      prefetch_tmap(&maps.m[RES::W2SFX2]);
      prefetch_tmap(&maps.m[RES::HQ_KT]);
      prefetch_tmap(&maps.m[RES::HQ_SF2]);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_expect(rt.misc0, KT_LAT * SF_CHUNK);
      tma3(&maps.m[RES::ZQ_SF], rt.misc0, L.base + OFF_ZQ_SF, 0, 0, 0, EVICT_LAST);
    } else if (warp >= 2 && warp <= 5) { // one pair per epilogue thread, polled during the wait
      unsigned long long const *pairs = buf_at<unsigned long long const>(g, PAIRS::buf);
      for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
        swiglu_moe::poll_route_pair<RES>(pairs, i);
      }
    }
    __syncthreads();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if constexpr (RES::MEGA_ROUTE) {
      swiglu_moe::build_route_record<RES>(-1);
    } else {
      build_table<RES>();
    }
    if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
    mbar_wait(rt.misc0, 0);
    if (threadIdx.x == 0) hmk[1] = gtime(); // x_q scale chunks landed
    fence_after();
    if (warp == 1 && lane == 0) {
      for (int kt = 0; kt < KT_LAT; kt++) {
        cp_sf(L.tb + swiglu_moe::TM_ZQ + 4 * kt, L.base + OFF_ZQ_SF + kt * SF_CHUNK);
      }
      tc_commit(rt.misc0 + 16);
    }
    mbar_wait(rt.misc0 + 16, 0);
    fence_after();
    __syncthreads();
    L.ring_relaid = true;
    if (threadIdx.x == 0) {
      hmk[2] = gtime(); // closing barrier
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
      ph[2] = hmk[2]; // the switch tail: record + scale TMA + closing barrier
      ph[3] = hmk[2];
      swk[0] = hmk[0]; // record built
      swk[1] = hmk[1]; // scale TMA landed
      swk[2] = hmk[2]; // close
      swk[3] = hmk[2];
#endif
    }
  }
#endif // SWIGLU_FRONT_HOIST
"""
rep("""  if (threadIdx.x == 0) ph[3] = gtime(); // table built
#endif
""",
"""  if (threadIdx.x == 0) ph[3] = gtime(); // table built
#endif
""" + HOIST)

open(P, "w").write(src)
print("patched ok")
