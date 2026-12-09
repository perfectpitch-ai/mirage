
## 13.ar.220.  The MoE front hoist, on the shipped balanced-EP path: -32.1 us, bit-exact, and the record now costs 192 ns after x_q instead of 1024

`SWIGLU_FRONT_HOIST` moves the x_q-independent front of the expert node into the
CTA's wait for x_q. Everything about the *data* is unchanged; waits move.

At level 2 the timeline per CTA is: zero -> barrier -> thread 0 re-initialises the
ring, waits `cnt_wait(XQ)`, prefetches the twelve maps and issues the x_q-scale TMA;
**concurrently** warp 2 polls the routing pairs, and since `NPAIR = 6` every pair and
every thread the record uses live in that one warp, it builds the record and the
balanced-EP `pair_of_id_rank` under a `__syncwarp()` -- inside the wait, no CTA
barrier. The barrier then publishes it, the remote-row zeros run (all threads, as
before), and only the scale wait, the scale copy and the closing barrier remain.

**Why the first attempt failed, and the trap it records.** The shipped build compiles
with `-DDSV41_MOE_BALANCED_EP=1`; the first version of the patch had
`#error "does not cover DSV41_MOE_BALANCED_EP"` and the arm died in nvcc (rank 0 exit
1, no run dir). The same patch had compiled clean against a local vehicle that did
not define the macro. The balanced path is not the alternative here -- it is the
default -- and any future compile check of this task must carry that define.

Same session, 40 layers, `REPS=12`, `WARMUP=1`, flag in the printed nvcc line:

| arm | median us | min | p90 | tok/s | dump |
| --- | --- | --- | --- | --- | --- |
| def | 1984.3 | 1976.5 | 1988.7 | 504 | 7769/7769 |
| `-DSWIGLU_FRONT_HOIST=1` | 1967.1 | 1958.0 | 1976.4 | 508 | 7769/7769 |
| `-DSWIGLU_FRONT_HOIST=2` | **1952.2** | 1943.6 | 1956.2 | **512** | 7769/7769 |
| def (again) | 1984.0 | 1975.7 | 1986.6 | 504 | 7769/7769 |

Level 1 (-17.2) hides the reinit, the poll and the scale TMA. Level 2 adds the record
and buys another -15.0. The closing baseline reproduces the opening one to 0.3 us,
so the -32.1 is not drift.

**The marks say the same thing** (`STATIC_SWIGLU_PHASE=2`, 788 clean rows of a
printf-inflated build, so read the structure and not the absolute step):

| mark | shipped | hoisted |
| --- | --- | --- |
| record after x_q (`d0`) | table 1024 | **192** (p90 4320) |
| scale TMA wait (`d1`) | 352 | **96** |
| closing barrier (`d2`) | 1024 | 1152 |
| tail-CTA `mma` | 15936 | 16224 |

The record is fully inside the wait at the median; what is left after x_q is one
barrier. `mma` is unchanged, which is the point: this arm does not touch the expert
node's own work, only what was serialised in front of it.

**Nothing shipped to the default yet.** `SWIGLU_FRONT_HOIST` stays 0 until the
combined arm (hoist + HCP_BATCH + GT_BATCH_SPLIT + HP host tables) is measured and
gated. The flag-0 build is unchanged (255 registers, 896 B stack, 1156/1588 spill).
