
## 13.ar.222.  The W2 tail is consumer-paced, not data-gated: per-group h_q release is bit-exact and +4.0 us. Shipped: 1933.5-1937.3 us / 517 tok/s, -45 from b201

**The negative result first.** 13.ar.219's W2P probe showed a W2-serving CTA
issuing its weight TMAs at +8.3 us after `run_dynamic` entry (14.6 on the tail
CTAs) with a *zero* issue span -- the weights were ready, and the publisher was
blocked on ring slots. The acts loader refuses to load any of a slot's h_q until
all `MT13` W13 items of that slot have quantized it (`cnt_wait(CHQ + slot, MT13)`),
so the ring's six stages sit behind h_q.

`SWIGLU_CHQ_STAGE` opens it per 256-column group: a W2 stage carries K tiles
`2s, 2s+1` (128 columns each) = the W13 items `[4s, 4s+4)`, and the producer bumps
one of three per-slot counters (`CHQG = CNT + 96`, the node's next free line,
reset wholesale each launch) after the same bar.sync that bumps `CHQ`. Item 8 is
the partial third group, so the targets are 4/4/1.

Measured, flag in nvcc (`-DSWIGLU_CHQ_STAGE=1`):

| arm | median us | tok/s | dump |
| --- | --- | --- | --- |
| def | 1980.6 | 505 | 7769/7769 |
| `SWIGLU_CHQ_STAGE=1` | **1984.6** | 504 | 7769/7769 |
| `SWIGLU_FRONT_HOIST=2 + SWIGLU_CHQ_STAGE=1` | 1959.7 | 510 | 7769/7769 |
| def (again) | 1978.5 | 505 | 7769/7769 |

Bit-exact and **4.0 us slower**. The earlier h_q cannot move the tail, which
means the tail is not waiting for h_q: the W2 pipeline's rate is set by its
consumer, not by data arrival. That is 13.ar.188's "the entry is paced by its MMA
pipeline" measured from the opposite side, and it agrees with 13.ar.189's N = 8
instruction shape. **The last data-gating hypothesis on this node is closed.**

**Shipped.** The four arms of 13.ar.219/220 are now the defaults:
`SWIGLU_FRONT_HOIST 2`, `HCP_BATCH 1`, `GT_BATCH_SPLIT 1`, and
`DSV41_E2E_HP_TABLES_HOST` default `"1"`. Each remains individually overridable
(every define is `#ifndef`-guarded; the HP fill is still an environment variable).
A clean default -- no `EXTRA`, no environment -- rebuilt from source:

| run | median us | min | p90 | tok/s | dump |
| --- | --- | --- | --- | --- | --- |
| `e2e40_b201_def` (13.ar.201) | 1980.4 | 1974.3 | 1984.5 | 505 | 7769/7769 |
| ship, run 1 | 1937.3 | 1927.0 | 1945.6 | 516 | 7769/7769 |
| ship, run 2 | **1933.5** | 1925.0 | 1939.6 | **517** | 7769/7769 |

-45 us (-2.3 pct) and +12 tok/s, bit-exact, with the four changes independent and
each measured on its own.

**Where the remaining 1.9 ms sits, all measured.** 80 launches of span + 193.7 us
of boundaries (13.ar.192); MoE 905 us with its tail set by the W13/W2 MMA chains
above; attention 822 us with every per-component removal span-neutral
(13.ar.210-218) and a recorded mean floor of 10.6-14.4 us (13.ar.208/209) against
the current 20.5. Reaching 1500 us from here needs -435 us more, i.e. the serial
two-launch chain per layer itself, not any term inside it.
