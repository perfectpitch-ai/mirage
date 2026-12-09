# Multi-step decode on the static megakernel: what is wrong, and where

## The symptom

`e2e_decode`'s generation loop (`DSV41_E2E_GEN`) reproduces the fixture exactly at step 0 and is wrong from step 1 on.
With the golden trajectory forced (201, 361, 38783, ...), layer 0's streams are 0.0247 (step 0), 0.4495 (step 1),
0.5281 (step 2) against the fixture's per-step dumps; the ring rows hold the previous step's token.

## What was measured (all reproducible with the committed probes)

* The KV ring row written at step i holds `K(token i-1) @ position i` -- the position advances, the token does not.
  Verified per row against the reference layer-0 attention recomputed from the checkpoint with `/tmp/oracle`
  (the official `inference/model.py`, real weights, tilelang kernels stood in with torch): `cos(row 88, K(201)@27992)
  = 1.0000`, `row 89 = K(201)@27993`, `row 90 = K(361)@27994`, `row 91 = K(38783)@27995`.
* The mHC post of step i mixes the **previous step's** attention output and coefficients with **this step's** residual:
  `streams = ct_post(step i-1) * attn(step i-1) + ct_comb(step i-1).T @ in(step i)` matches the kernel to
  **corr 0.99978 / relRMS 0.0209**; the correct combination is 0.4496 away, a stale residual is 0.7587-0.8277 away.
* The `hc_coef` node buffer **is correct at the end of the launch** (dumped: pre/post/comb match the current step's
  fixture coefficients to 4-5 digits), so the producer computes the right thing and the **consumer reads before it**.
* The inputs are not the problem: `x_q` matches the quantization of the step's token **byte for byte** (100 pct of
  5120 bytes, every step); zeroing `x` before step 1 moves the output by 0.95; the fixture's per-step `L00_in` is
  bit-identical to the embedding-table row of the token the fixture consumed.

## What is ruled out

graph vs eager (bit-identical), PDL (`GPDL=0 EPDL=0` unchanged -- PDL stays on; it was only a diagnostic),
`-DSTATIC_REARM`, the exchange-set count, 2 and 3 replays per step, the serving plan (`GSLOTS=1 NKV=1`: step 0
improves to 0.0039 and the step is 10 pct faster, the multi-step lag is identical), a host reset-list fix for
`by_reader` buffers (fresh build cache), the XFLAG flag protocol (breaks step 0), PRELOAD (fixes the ring, breaks q).

## Where it must be fixed

Inside one launch, the consumers of same-launch node outputs -- `hc_post_combine` (node 51 in the generated
`layer.cu`, reading node 39's `sum_store` mailbox and node 47's `hc_coef`) and `kv_post` (node 23, reading node 19's
GEMM) -- see the previous launch's values. The waits are `cnt_wait(coef_cnt, coef_need)` (acquire) against
`cnt_add` (release) on `g.cnt`, and `cnt_now(g)` returns `g.cnt` with no generation offset; `g.cnt` is in the host's
reset list. So the open questions for the kernel owner are exactly:

1. Does `kernel_begin`'s reset loop actually run for the generated layer (is `g.resets.cnt` non-zero, and does the
   launch generation ever make it skip)? `-DDSV41_RESET_DEBUG` prints `resets %d ... n0 %llu v0 %u` at launch.
2. Are the cross-GPU mailbox reads gated on the peer's generation (`EXCHANGE_HELLO >= gen`)? A local counter wait
   does not order a peer's stores; if the hello gate is missing on this path, every GPU reads the peers' previous
   generation -- which is consistent with a fully stale `sent`.

A host-side 0xFF refill of `wkv_part` before each replay (`DSV41_E2E_FFILL=wkv_part`) already makes the ring
bit-correct, because a poll sentinel can be forced to wait; a counter wait cannot be forced from the harness.

## Useful anchors

* `/tmp/oracle`: `oracle.py` (layer-0 attention vs the fixture), `kvchk.py` (which token/position a ring row holds),
  `xqchk.py` (which token `x_q` holds), `mixvar.py`/`qstale2.py` (the post arithmetic), `coefchk.py` (the
  coefficient buffer).
* `e2e_decode`: `DSV41_E2E_{PRELOAD,FFILL,XFILL,BUFD,INP_PROBE,ZERO_X_STEP1,EXTRA_REPLAYS}`.
* `run_e2e40.sh`: `MIRAGE_STATIC_BUILD_CACHE` override (the build cache does not hash the kernel headers).

## Update (2026-12-10): the reset is not it -- `sent` has no wait at all

Two more experiments, both run to completion on the 3-step golden decode:

* Re-enabling the NBAR build's only per-launch reset (`reset_next_set`, live set) with an SM-arrival barrier in front of
  the tasks: no change (step 1 stays 0.4739), and the direct print confirmed the coefficient counter is now
  satisfied only after the producer. So the coefficient path is not what dominates.
* `hc_post_combine` has exactly ONE `cnt_wait` -- on `coef` (`tasks/hc_post_combine.cuh` 206). There is **no wait for
  `SEND`**, the `[GPUS][T][H]` sum_store mailbox it reads through `g.rv + SOFF + rg_set()`: the same-launch delivery
  is expected to come from the plan's task order, and the cross-GPU one from the generation. That is where the stale
  attention output comes from, and it is a plan/compiler dependency or mailbox-generation question -- not something
  the reset protocol, the harness, or any buffer refill can supply (the mailbox is not 0xFF-polled: no sentinel to
  wait on).

Both kernel edits were reverted; the tree carries only the harness probes, the docs and the inert
`-DDSV41_HCP_DEBUG` print. `NBAR=0` (the branch whose reset is ordered) does not compile in this checkout: the
generated kernels take `g.gen_sm`, which the non-NBAR `G` does not define.

Concretely, the next step is to make the post's mailbox read gated on the sum_store's completion of the same launch
(a counter wait like the coefficient's, or the plan placing the post's tasks after the sum_store's on every SM), and
to verify the peer generation the reader accepts.

## Update 2 (2026-12-10): the mailbox wait and the reset+barrier were built and run -- step 1 is unchanged

`cnt_wait(cnt_now(g) + SEND::counter, SEND::x*SEND::y*SEND::z)` threaded into the post beside the coefficient wait,
on top of the re-enabled per-launch reset with an SM-arrival barrier: step 1 stays **0.4739**, the same number the
2-replay run, the reset-only run and the stock build give. That invariance is the open question for the kernel owner:
either the reset/barrier is not actually ordering the counters (its `gen_s * gridDim.x` arrival accounting is a
guess -- the NBAR branch never used `g.arrive`), or the tensor the harness dumps as `streams_out` is not the one the
post writes. The print (`-DDSV41_HCP_DEBUG`, eager, so printf is not swallowed) is the tool for both: it showed
`cnt_before=1` before the reset fix; re-running it with the reset+barrier in place says which of the two it is.
All kernel edits are reverted; the tree carries only the harness probes and these notes.

## Correction (2026-12-10, final): the "11 vs 18" slot mismatch is a cross-layer artifact

The last measurement printed `SELF::buf=11, XOFF=0` from a `sum_store` and `SEND buf=18` from a `hc_post_combine`,
and the byte offsets did not line up (write 114176 at "rank 2" vs read 86016 at q=0). That comparison is **invalid**:
the prints fire once per layer, the first `[mbs]` line and the first `[mbq]` line come from different layers, and each
layer has its own exchange slot and offset -- so neither the buffer index (11 vs 18 are different fields: the node's
output slot vs the exchange slot) nor the offsets can be compared across those lines. Do not act on it.

What the same run does establish, within one task:
* the post reaches its real pass with the local `sum_store` already complete (`send_cnt=40 need=40`), and
* it still reads `0xFFFFFFFF` at its `row` -- so, for that task, the producer's 40 completions did not deposit a value
  where the consumer reads. That is a per-layer, per-task fact and the right thing to instrument next: print
  `XOFF`, `SOFF`, `g.rank`, `q`, `t`, `egen` and both byte offsets **from the same layer and the same launch**
  (e.g. layer 0 only, by `SELF::x == 0 && t == 0`), then compare.

Everything else in this file stands: step 0 exact, the coefficient term fixed by the per-launch reset (0.4491 ->
0.4723 against the predictions, measured 0.4739), the KV ring fixed by the harness-side `FFILL=wkv_part`, and the
remaining error is the attention output the post reads. The tree is clean; every kernel edit used for these
measurements was reverted.

## Update 3 (2026-12-10): the per-launch reset list has only 2-3 entries, and the mailbox is outside it by design

`-DDSV41_KB_DEBUG` at `kernel_begin` (NBAR branch, SM 0, the first launches) prints the reset list the kernel
actually has:

    [kb] gen=1 arrive_before=0 target=148 resets=2 n0=16  v0=255
    [kb] gen=1 arrive_before=0 target=148 resets=3 n0=48  v0=255

`target = gen * gridDim` (148 SMs) and the arrival accounting is consistent, so the barrier added for the reset fix
is sound -- but the list itself is **2-3 small 0xFF buffers** (16 and 48 bytes). The node counters and, above all,
the exchange region are not in it: the counters are one 2048-byte entry that the print does not show in n0/v0, and
the mailbox the mHC post reads lives in the exchange region, which is generation-indexed and never reset by
`g.resets` by design. So none of the three kernel-side attempts could reach the mailbox:

* re-enabling the reset (13.ar.242) + the SM barrier: zeroes 2-3 slots, not the mailbox -- step 1 unchanged (0.4739);
* `cnt_wait(SEND::counter, 40)` with that reset: the counter may be zeroed (the print showed `cnt_before=0` at gen 2),
  but the post still reads a valid **previous-launch** mailbox value (`send_cnt=0`, `v0=3d82bd49`, not 0xFF), so the
  count is not what gates the data;
* `fence.acq_rel.gpu` before the sum_store's counter release (multimem visibility): unchanged.

The remaining defect is therefore inside the exchange region's generation protocol for this mailbox: the consumer
reads generation `egen = gen % EXCHANGE_SETS` and the producer writes the same index in the same launch, yet the
consumer's value is one launch old. The next instrumentation is the one already written in section 4: print
`rg_set()`, `SOFF`/`XOFF`, `g.rank`, `q`/`c`, `t` and `egen` from the **same layer, same launch, same token**, on
both sides, plus the peer generation the reader accepts (the non-NBAR build gates that with
`EXCHANGE_HELLO >= gen`, and the NBAR build dropped it).

## Update 4 (2026-12-10, final): the mailbox wait works -- and the post s three inputs are all fresh

The before/after probe at the post s real pass (`[mbz]`, reset + `cnt_wait(SEND::counter,40)`) settles the mailbox:
`cnt_in=0 -> cnt_out=40`, `before=ffffffff -> after=3d82bd49`, and at later launches `before=3eb5beb1 ->
after=3ea1beb2`. The wait blocks and the value it leaves is this launch s. With the coefficient fix (reset) and the
harness `FFILL=wkv_part` for the ring, all three of the post s inputs are now verified fresh:

* `in` -- the residual streams, host-written (probed: `zeros_R` = the step s embedding);
* `coef` -- reset + barrier, probed (`cnt_before=0`, the current coefficient);
* `a` -- the mailbox, probed before/after the wait (the values above).

The layer-0 streams nevertheless stay exactly at 0.4739, while the same formula with the fixture s own fresh numbers
lands at 0.0013-0.0216. So the post is no longer the suspect: the **attention output our kernel computes at step 1
is not the reference s**, even though its own inputs check out (x_q byte-exact for the step s token, the ring rows
bit-exact against the oracle with FFILL, positions/tables logged). The next place to look is inside the attention:
the intra-launch order of `kv_post` s self-slot write vs `sparse_attn` s read of the ring (the oracle s
self-slot-stale case is 20.9 pct of the attention output, which would show up multiplied by `ct_post`), and the
o -> act_quant -> wo_a -> wo_b chain s own waits. That is the attention task s dependency list in the generated
plan (nodes 19/23/27/31/33/37), not the post s.

## Update 5 (final): the attention behaves as if it reads a CAPTURE-TIME snapshot of the ring

Measured, same config, same trajectory:

* wiping the whole `window_cache` BEFORE the capture (`DSV41_E2E_ZERO_PRE`, the harness applies it just before the
  eager step) moves step 0 by **0.629** -- the attention does read that tensor;
* wiping any row (the step s own, the previous step s, an absolute row 50) or the whole cache INSIDE the generation
  loop (after the capture) is **invisible**: the streams are bit-identical to a run with no wipe (0.0247 / 0.4495 /
  0.5281 in both);
* the same loop s host writes to `x` and `streams` ARE visible (the whole GEN mode rests on that), and `kv_post` s
  writes land in `w["window_cache"]` (the per-step dumps show one row moving per step, bit-exact against the
  oracle).

So the graph replay s attention sees the ring as it was at capture and never the post-capture writes, while the same
address is what `kv_post` writes and what the harness dumps. That is the multi-step defect: a decode step attends
the prefill ring (plus, per the dumps, nothing of its own), which is why step 0 (whose ring IS the prefill) is exact
and every later step is not, and why every harness-side "fix the ring" attempt (FFILL included) had no effect on the
output even when it made the dumped tensor exactly right.

The next step for the owner: `sparse_attn` s window read path vs the `window_cache` tensor the harness and
`kv_post` use -- the same address, but the replay s reads do not observe post-capture stores. Compare the address
the kernel s map/buf slot holds at capture vs at replay, and whether the window task reads through a staged/prefetched
copy (`SA_V4_STAGE`, `cp.async`) whose contents are not refreshed per launch.

## Update 6: the step is not frozen -- it responds to its token

Feeding a different token into step 1 (201 instead of 361, same position) moves step 1 s streams by **0.79** while
step 0 (same token in both runs) is bit-identical. So the layer recomputes with the step s input; the defect is a
stale piece of state, not a frozen step. Combined with everything above, the surviving suspects are all inside the
attention task s own state: the ring rows it reads (pre-capture wipes visible, post-capture wipes invisible, even
though kv_post s writes to the same address land and match the oracle), and the o -> act_quant -> wo_a -> wo_b chain s
waits. The re-capture-per-step path (`DSV41_E2E_RECAPTURE_EACH`) does not change step 1 (0.4739), so it is not the
graph s capture-time snapshot either.

## Update 7 (most probable root cause): the whole 40-layer chain behaves as ONE step behind, not just layer 0

Quantitative, from the fixture and from our own dumps:

| | reference step 1 (= our step 0) | reference step 2 (= our step 1) |
|---|---|---|
| L01 streams norm | 5.04 | 6.05 |
| L39 streams norm | 2692 | **654** (the chain settles into a 4x smaller regime) |
| ours at L39 | 2737 | **2421** (it never leaves the step-0 regime) |
| logits vs step 0 | -- | 0.16 pct (step 1), 0.86 pct (step 2); top-1 stays 361, margin 13.125 |

Our layer-0 output is not frozen (it moves 42-95 pct between steps), the post s three inputs are verified fresh, and the step responds to its token (0.79 between two tokens) -- yet the chain end barely moves and the head stays on step 0 s saturated
distribution. That is the signature of each layer s mHC post reading the **previous launch s residual streams** (its `res`
input) instead of the one the previous layer produced in this launch: layer 0 is fresh because the harness writes its
streams by pointer, every other layer would then carry the previous step s state. It matches every earlier fact --
including why only layer 0 s ring/attention work (13.ar.234-244) changed nothing downstream.

Test for the owner: at layer 2, compare `res` (its streams buffer) with layer 1 s `streams_out` **in the same
launch**; if they differ by one step, the plan s residual edge (node L1.hc_post -> L2.hc_post) is missing or the
buffer is one generation behind. Everything else in this file is the evidence base for that single question.

## Update 8 (sharpest statement of the defect): at step 1 the chain reproduces the PREVIOUS step s layer outputs

Comparing our step-1 per-layer `streams_out` with the fixture s step 2 (what it should be) and step 1 (the previous
step):

| layer | vs current step (2) | vs previous step (1) |
|---|---|---|
| L01 | 0.7518 (corr 0.677) | 0.3318 (corr 0.945) |
| L05 | 1.0072 (corr 0.637) | **0.0815 (corr 0.9967)** |
| L20 | 0.8672 (corr 0.612) | **0.1137 (corr 0.9936)** |
| L39 | 4.1508 (corr 0.151) | **0.0575 (corr 0.9985)** |

So with a fresh token, a fresh layer-0 input and fresh post inputs, the 40-layer chain lands on the previous step s
trajectory (to 5.7 pct at the last layer). The layer-1 Engram REPLACE is what can pull a chain back onto an old
trajectory, so its per-step rows were the prime suspect; the binding check says the kernel s `eg_emb` slot and
`EG_EMB[L]` are the **same address** (`[egbind] L0 kernel=... EG_EMB=... ok=True`), so the harness writes where the
kernel looks. (The in-loop update is an in-place copy into that tensor; the same pattern works for x/streams.)

What remains is that the graph replay does not observe post-capture stores to `EG_EMB` (and to `window_cache`, per
Update 5) even though it does observe them for `x`/`streams`. The re-capture-per-step run had the rows updated
after the capture, so it is consistent with this too. That -- which memory the graph s kernels actually read at
replay -- is the single question left, and it is inside the megakernel/graph plumbing.

## Update 9 (sharpest dynamics): our chain converges to its FIRST-step fixed point by layer 39

Our own step 1 against our own step 0, per layer (streams_out):

| layer | corr | relRMS |
|---|---|---|
| L00 | 0.6455 | 0.7897 |
| L01 | 0.9459 | 0.3299 |
| L05 | 0.9978 | 0.0667 |
| L20 | 0.99992 | 0.0124 |
| L39 | **1.00000** | **0.00186** |

Whatever the step s inputs (all verified fresh), the last layer s streams land within 0.19 pct of the first step s --
the chain has a strong attractor. The reference s chain does not: its L39 streams are 2692 at step 1 and **654** at
step 2 (a 4x smaller regime), while ours grow 19.7x from L20 to L39 at every step against the reference s 4.6x at
step 2. L20 is where the two still agree (138.6 vs 143.3), and the divergence is in layers 21-39 -- exactly the
`compress_ratio = 1` layers, whose compressed KV cache and indexer top-k are themselves per-step state. That is the
next place to instrument: the compressed cache contents / indexer output at step 2 against the fixture, the same way
the window ring was checked.

## Update 10 (last hypothesis closed): recapturing AFTER the step s inputs changes nothing

The earlier `RECAPTURE_EACH` run captured before the step s inputs were written, which left the "a graph bakes the
values it reads at capture" explanation open. `DSV41_E2E_RECAP_AFTER_INPUTS` re-captures **after** x, streams, the
step s Engram rows and the tables are all written (the recap log fires, step 1-2 pay the capture). Step 1 is still
**0.4739**, step 2 0.6437. So the graph reads live memory; the capture-baking explanation is dead too.

Everything measurable has now been closed: every per-step tensor advances and matches the reference where a
reference exists (x_q byte-exact, ring rows bit-exact against the oracle, Engram rows effective, coefficients and
mailbox fresh, compressed state advancing, layer outputs changing 0.75 per step), the layer recomputes, the step
responds to its token, and yet layer 0 s attention output equals the previous step s and the chain converges to its
first-step fixed point (L39 relRMS 0.00186). The one thing that cannot be measured from outside is what
`sparse_attn` s window task actually loads at step >= 1; that is the handoff.

## Update 11 (last harness lever closed): a host-side per-step rank barrier changes nothing

full_decode.py s header names the difference between the two harnesses: "one process a rank with launch_stream
puts nothing on the host to line the ranks up, so a rank can be at launch n+1 while a peer is still at n. sum_store
then writes exchange set ...". `DSV41_E2E_STEP_BARRIER=1` adds a `dist.barrier()` at the top of every step (after
the host writes, before the launches). Step 1: **0.4495** -- the stock value, unchanged (that run has no per-launch
reset, hence 0.4495 rather than 0.4739). The step s ranks were already lined up by the harness s own syncs.

With this, every lever reachable from the harness, the build flags and the five kernel edits tried here has been
measured and closed. The remaining question is the one in Update 4/8: what `sparse_attn` s window task loads at
step >= 1, which needs an in-kernel memory comparison by the owner.

## Update 12: the one configuration that is KNOWN to advance per step is full_decode s, and it is the host-reset build

Both full_decode runs on the board walk a trajectory that changes every step (`step 5: token 1823 -> step 6 at
27997`, `step 6: 9502`, `step 7: 270`, `step 8: 1017`), while e2e_decode s head stays on step 0. full_decode s own
header says why its launches work: `Harness.launch` -> `launch_func` resets **each GPU s buffers on its stream and
lines the GPUs up host-side before the kernel**, and `FLAGS` are built *without* `STATIC_RESET_IN_KERNEL` -- the
host-reset path. e2e_decode s build is the serving one (`STATIC_RESET_IN_KERNEL`), whose per-launch resets nothing
in the NBAR branch (13.ar.242).

So the two paths differ in the reset: full_decode resets everything from the host before every launch and advances;
e2e_decode s serving build does not. Running e2e_decode in that configuration is the concrete next step:
`DSV41_STATIC_SERVING=0 NBAR=0 GRAPH=0` -- tried once (sv3) and it aborted with "operation not permitted when stream
is capturing" from `static_launch` s `cudaStreamSynchronize`, i.e. some part of e2e_decode still captures even with
`GRAPH=0`. Finding and disabling that capture (or adding a \"launch_func\" mode like full_decode s) is the harness-side
route to a correct multi-step run; it is a larger change than the probes in this file and is the recommended one.
