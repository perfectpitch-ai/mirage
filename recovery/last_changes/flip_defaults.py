#!/usr/bin/env python3
"""Ship the four measured arms as defaults (13.ar.219/220/221).

    SWIGLU_FRONT_HOIST   0 -> 2   (-32.1 us, 13.ar.220)
    HCP_BATCH            off ->1  (-6.2 us,  13.ar.219)
    GT_BATCH_SPLIT       0 -> 1   (-1.9 us,  13.ar.219)
    DSV41_E2E_HP_TABLES_HOST  "0" -> "1" (-18.3 us, 13.ar.219)

Together -43.4 us (1935.1 / 517 tok/s, 7769/7769) at 13.ar.221. Each stays
individually overridable: every define is #ifndef-guarded, the HP fill is still
an environment variable, and setting any of them to 0 restores the old path.
"""
import re

def edit(path, old, new, n=1):
    s = open(path).read()
    c = s.count(old)
    assert c == n, (path, c, old[:70])
    open(path, "w").write(s.replace(old, new, n))

R = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/"

# 1) the MoE front hoist, level 2
edit(R + "swiglu_moe_experts.cuh",
     """#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 0
#endif""",
     """#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 2 // 13.ar.220: the front inside the x_q wait, -32.1 us
#endif""")

# 2) GT_BATCH_SPLIT
edit(R + "gemm_tile.cuh",
     """#ifndef GT_BATCH_SPLIT
#define GT_BATCH_SPLIT 0
#endif""",
     """#ifndef GT_BATCH_SPLIT
#define GT_BATCH_SPLIT 1 // 13.ar.219: the split-K parts in one round trip
#endif""")

# 3) HCP_BATCH: give it a value default and switch the #elif to it
s = open(R + "hc_post_combine.cuh").read()
assert "HCP_BATCH" in s and "#ifndef HCP_BATCH" not in s
# put the default next to the file's first #ifndef (or after the includes)
m = re.search(r"^#ifndef (\w+)", s, re.M)
assert m, "no #ifndef in hc_post_combine.cuh"
i = m.start()
s = s[:i] + """#ifndef HCP_BATCH
#define HCP_BATCH 1 // 13.ar.219: the Q part sums polled with every load in flight
#endif

""" + s[i:]
s = s.replace("#elif defined(HCP_BATCH)", "#elif HCP_BATCH")
open(R + "hc_post_combine.cuh", "w").write(s)

# 4) HP host tables on by default
D = "/opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang/e2e_decode.py"
t = open(D).read()
old = '_HP_TABLES_HOST = os.environ.get("DSV41_E2E_HP_TABLES_HOST", "0") != "0"'
if t.count(old) != 1:
    # tolerate the other spelling the file may use
    old = '_HP_TABLES_HOST = os.environ.get("DSV41_E2E_HP_TABLES_HOST","0") != "0"'
assert t.count(old) == 1, t.count(old)
t = t.replace(old, old.replace('"0")', '"1")') if '"0")' in old else old.replace('"0")', '"1")'))
open(D, "w").write(t)
print("flipped defaults ok")
