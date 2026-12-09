import re, sys
p = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
s = open(p).read()
orig = s
assert "W2_PROBE" not in s, "already patched"

# 1) macros beside W13_PROBE
anchor = """#if W13_PROBE
#define W13_PROBE_ARG , w13mk
#else
#define W13_PROBE_ARG , nullptr
#endif
"""
add = anchor + """
// (diagnostic only, never a default) W2_PROBE: where a W2-serving CTA's time goes. 13.ar.184 named the arm -- issue
// each CTA's W2 weight TMAs at entry so they overlap the W13 phase -- but the plan gives every W2 CTA exactly one
// entry (a 2-tile claim = 6 ring stages, a 1-tile claim = 3) and all of them fit the 6-stage ring, so those loads
// already issue at run_dynamic entry without waiting for an empty stage. This brackets that issue on the same thread
// (warp 0 lane 0) the phase line reads, so the marks subtract from ph[3]:
//   [0] run_dynamic entry         [1] first W2 entry's weight TMAs issued        [2] last W2 entry's weight TMAs issued
// A slow CTA with [2]-[0] large is TMA issue back-pressure (the fetch-hoist story); with [2]-[0] small and
// ph[4]-[2] large it is waiting after the weights are already in flight (the h_q / acts story).
#ifndef W2_PROBE
#define W2_PROBE 0
#endif
#if W2_PROBE
#define W2_PROBE_ARG , w2mk
#else
#define W2_PROBE_ARG , nullptr
#endif
"""
assert s.count(anchor) == 1
s = s.replace(anchor, add)

# 2) signature: add w2mk after w13mk
sig_old = """                                            int *out_f = nullptr,
                                            unsigned long long *w13mk = nullptr) {"""
sig_new = """                                            int *out_f = nullptr,
                                            unsigned long long *w13mk = nullptr,
                                            unsigned long long *w2mk = nullptr) {"""
assert s.count(sig_old) == 1
s = s.replace(sig_old, sig_new)

# 3) mark entry in warp 0 lane 0
ent_old = """      int qn = 0, chk = -1; // chk: the slot checked last (load_w2_job)
      bool maps_pf = false;"""
ent_new = """      int qn = 0, chk = -1; // chk: the slot checked last (load_w2_job)
      if (w2mk) w2mk[0] = gtime();
      bool maps_pf = false;"""
assert s.count(ent_old) == 1
s = s.replace(ent_old, ent_new)

# 4) mark after each W2 entry's weight issue
w2_old = """          int const slot = e.a / OT2, ex = eid_s[slot], ot0 = e.a - slot * OT2;
          for (int i = 0; i < e.b; i++) {
            load_w2_job<RES, 0>(maps, g, base, gl, slot, ex, ot0 + i, chk);
          }
          take(en);"""
w2_new = """          int const slot = e.a / OT2, ex = eid_s[slot], ot0 = e.a - slot * OT2;
          for (int i = 0; i < e.b; i++) {
            load_w2_job<RES, 0>(maps, g, base, gl, slot, ex, ot0 + i, chk);
          }
          if (w2mk) { if (!w2mk[1]) w2mk[1] = gtime(); w2mk[2] = gtime(); }
          take(en);"""
assert s.count(w2_old) == 1
s = s.replace(w2_old, w2_new)

# 5) local marks array beside w13mk
mk_old = """  unsigned long long w13mk[3] = {0, 0, 0}; // (13.ar.188) W13_PROBE: this CTA's W13 entry issue bracket"""
mk_new = mk_old + """
  unsigned long long w2mk[3] = {0, 0, 0}; // W2_PROBE: this CTA's W2 entry issue bracket (see the macro)"""
assert s.count(mk_old) == 1
s = s.replace(mk_old, mk_new)

# 6) pass the arg at the call site
call_old = """                                       W13_PROBE_ARG);"""
call_new = """                                       W13_PROBE_ARG W2_PROBE_ARG);"""
assert s.count(call_old) == 1
s = s.replace(call_old, call_new)

# 7) extend the phase line with the three W2 marks
pr_old = """             "total=%llu d=%llu,%llu,%llu,%llu w13=%llu,%llu (ns)\\n", sm_id, out_lo, out_hi, out_f,"""
pr_new = """             "total=%llu d=%llu,%llu,%llu,%llu w13=%llu,%llu w2=%llu,%llu,%llu (ns)\\n", sm_id, out_lo, out_hi, out_f,"""
assert s.count(pr_old) == 1
s = s.replace(pr_old, pr_new)
pr2_old = """             w13mk[2] ? 0ull : (ph[4] > w13mk[1] ? ph[4] - w13mk[1] : 0ull));"""
pr2_new = """             w13mk[2] ? 0ull : (ph[4] > w13mk[1] ? ph[4] - w13mk[1] : 0ull),
             w2mk[0] ? w2mk[0] - ph[3] : 0ull, w2mk[1] ? w2mk[1] - ph[3] : 0ull,
             w2mk[2] ? w2mk[2] - ph[3] : 0ull);"""
assert s.count(pr2_old) == 1
s = s.replace(pr2_old, pr2_new)

assert s != orig
open(p, "w").write(s)
print("patched ok")
