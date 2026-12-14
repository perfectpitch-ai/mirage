# DSpark correctness gates (2026-12-11)

This is a **correctness report, not a throughput benchmark**. Tested on the real
bench32 code sample id 0: 27,992 prompt tokens, temperature 0, TP8, 40 target
layers, DeepSeek-V4.1-Flash-1017. **Physical graph T=6 is now supported and
validated:** six verify rows and five DSpark proposals, without two extra graph
rows. Tensor-core MMA instructions retain their hardware minimum of eight
columns; padding lives only inside the MMA tile/scratch. T=8 remains supported.

## Verified results

| Gate | Observed result |
|---|---|
| Physical T=6 batched verify vs sequential | 80/80 blocks, all 8 ranks |
| Compared at every block | All six full-vocabulary logits, all 40 layers, valid committed KV/index/compressor state: bit-exact |
| Separate-process T=6 free-running regression | 800 serial steps; 130 real DSpark blocks; 557/557 output IDs equal the independent serial prefix |
| Position/anchor/bonus alignment | All 480 audited verify rows at P+[0..5]; zero anchor/bonus/next-position errors over 130 blocks |
| T=6 vs previous T=8 serial output | All 802 output IDs equal |
| Free-running acceptance | 421/650 = 64.7692%; raw mean accept length including bonus 4.23846 |
| Physical T=6 vs original SGLang same-token-prefix comparison | 124 blocks; local 380/620 = 61.2903%, stock 383/620 = 61.7742% |
| Absolute same-prefix acceptance gap | 0.4839 percentage points |
| Draft proposal equality on that prefix | 559/620 token IDs; all five proposals equal in 91/124 blocks |

The same-prefix comparison deliberately advances on stock output tokens, but
computes actual local proposals and local verification. It is **not** a
free-running correctness proof; the separate 557-ID test supplies that proof.
The first stock block was skipped because four serial warm steps put both
implementations at stock block 1, position 27997.

After the T=6 changes, the T=8 compatibility gate also passed two strict blocks
on all eight ranks. The full validation manifest is
`correctness/t6_validation_20261211.json`. The generic launcher retains its T=8
default; set `STATIC_TOKENS=6` or use the reproduction runner (default six).

## Fixes and remaining limits

The six-stage ring formerly placed weight scale stage 5 and intermediate scale
stage 0 in the same TMEM columns `[272,280)`. A measured rank-4 expert-30 W2
output tile had relative RMS error 99.96465 against a CPU oracle while the
serial result, other 39 output tiles and the inputs matched exactly. Intermediate
scales now start at column 280 for that configuration; disjointness is asserted.
Other repaired paths include the 128-history + 5-draft attention key set,
full draft mailbox reset, actual-history Engram inputs, all-row eager Engram
normalization input, warm-cache isolation, position/capacity handling and
per-parity compressor commit. See FINDINGS 13.ar.355–388 for individual evidence.

**Exact SGLang numerical identity is not established.** On identical token
prefixes, target argmax matched at 497/507 steps. At the first fork, position
28007/input 362, token 12947 has logit 27.875 in both implementations; token
9359 is 27.75 locally and 28.0 in stock. The resulting top-1 changes. This
measures the gap but does not prove its source or dismiss it as harmless rounding.
A later graph-copy layer observer changed stock outputs and failed trace-count
reconciliation; its artifacts are diagnostic only (FINDINGS 13.ar.389).

Controlled first-block attribution at position 27993/input 361 (before any token
trajectory fork) shows the 2.x% gap already exists before Engram: pre-gate residual
relative RMS is 2.1951%, post-gate 2.1496%. Local Engram gate is bit-exact with an
independent CPU formula on its own inputs/KV; the stock gate's relative difference
from that formula is 1.62e-7. Thus this sample does not implicate the gate formula.
Actual local `wo_a` uses FP8 weights/quantized O, whereas stock uses dequantized
BF16 weights/unquantized BF16 O. A single `DSV41_WO_A_BF16=1` counterfactual reduces
L0 pre-MoE residual error from 2.5915% to 1.7230%, and L1 post-Engram residual
error from 2.1496% to 1.5949%. Both arms predict token 38783. This establishes a
precision-path contribution, **not** that the remaining error is harmless rounding.
The BF16 arm has only a one-step diagnostic gate, not the full long-run validation;
the tested default precision is unchanged. See FINDINGS 13.ar.395–396.

An additional live check confirmed stock uses `KVLayout.V4` (non-RoPE scales
per64, BF16 RoPE) while the tested local 528-byte cache quantizes all512 values
per32. Thus this is not merely final-bit rounding of identical operands. Across
eight ranks, Q non-RoPE values are bit-exact; inverse-RoPE attention O already
differs by 1.14–2.12%. Each BF16 `wo_a` agrees with a CPU projection on its own O
to at most 0.0052% relative RMS. Local attention on its own Q/KV agrees with an
online64/BF16-probability CPU diagnostic to at most 0.0561%. This narrows the gap
to attention/cache precision without proving its entire cause; see 13.ar.398–399.

**Same-format L0 regression:** changing only stock KV to `v41_new`, with BF16
`wo_a` on both sides, reduces attention-O relative RMS from 1.14–2.12% to
**0.031–0.099%** over all eight ranks at position27993/input361. The projected
`wo_a` output differs by **0.087–0.231%**; each implementation's projection on its
own input agrees with CPU to at most 2.48e-6 relative RMS. Q non-RoPE is bit-exact.
The user explicitly accepts cross-format differences if same-format numerical
regression agrees; this representative test supports tolerance-based precision
acceptance, **not zero error, all-layer bit identity or an elementwise ULP bound**.
The existing independent verify/spec correctness gates remain mandatory. See
13.ar.400–401 and `correctness/matched_format_20261211.json`.

## Reproduction

Use existing real prompt/cache fixture and observed prompt-tail target-hidden
context. Do not use a random-input smoke run as a correctness result.

```bash
python3 demo/deepseek_v4_1_sglang/run_spec_correctness.py \
  --inputs /opt/dlami/nvme/saboxu/golden/r0v5 \
  --draft-context /opt/dlami/nvme/saboxu/runs/stock_prefill_context_20261211/context_rank00.pt \
  --out /opt/dlami/nvme/saboxu/runs/spec_correctness_reproduction
```

The runner defaults to physical `--tokens 6` (`--tokens 8` restores the prior
graph width) and the measured sequence: strict 80-block state audit,
800-step independent serial baseline, then 130-block free-running spec. It uses
bounded subprocesses and only terminates its own process group on timeout.
The wrapper's syntax/help and CPU controls were tested; the measured GPU runs
used equivalent retained worker scripts `/tmp/t6_strict80.sh` and
`/tmp/t6_long_chain.py`, not a fresh full execution of this wrapper.
Serialize your own GPU runs; never stop another tenant's process.

Audit the actual generated token/anchor positions using the retained T=6 run:

```bash
python3 -I demo/deepseek_v4_1_sglang/correctness/check_spec_alignment.py \
  /opt/dlami/nvme/saboxu/runs/e2e40_t6_spec130.tFfxWZ \
  --prompt-tokens 27992 \
  --reference /opt/dlami/nvme/saboxu/runs/e2e40_t6_serial800.Cwp6jW/serial_output_ids.json
```

Measured: 130 blocks, 557 output IDs, proposal width5 / verify width6, zero errors.

CPU-only algebra/layout controls:

```bash
python3 -I demo/deepseek_v4_1_sglang/correctness/test_same_prefix_contracts.py
```

Measured: 48 parity-commit, 9 index-page, 16 scale-layout, 390 history-key,
7 six-row scale/expert-tile and 42 verify-position cases pass. These controls are independent small models of invariants, not substitutes
for source linkage or GPU regression.

## Artifact paths

Under `/opt/dlami/nvme/saboxu/runs/`:

- T=6 strict: `e2e40_t6_strict80.pLWHeI/verify_blocks_audit.jsonl`
- T=6 independent serial: `e2e40_t6_serial800.Cwp6jW/serial_output_ids.json`
- T=6 independent spec: `e2e40_t6_spec130.tFfxWZ/spec_blocks.json` and `spec_output_ids.json`
- `t6_long_result.json`
- Previous T=8 strict: `e2e40_verify80_scale_fix.plgNqI/verify_blocks_audit.jsonl`
- `e2e40_serial800_scale_fix.9CI6pN/serial_output_ids.json`
- `e2e40_spec130_scale_fix.SpeYuD/spec_blocks.json` and `spec_output_ids.json`
- `scale_fix_full512_result.json`
- T=6 stock comparison: `e2e40_t6_stock_teacher124.hrjVxO/stock_teacher_summary.json` and `stock_teacher_blocks.json`
- Previous T=8 stock comparison: `e2e40_stock_teacher124.Kon9Tw/stock_teacher_summary.json`
- Original baseline: `sgl_dspark_b1_20261211_040145/bench32_row0`
- Stock live logits: `stock_live_verify_logits_20261211/verify_p28003.pt`

No speed claim is made from the logged audit times. Throughput comparisons need
separate interleaved, repeated A/B measurement with correctness gates still green.

## Profiling and incremental draft-cache experiment

`DSV41_DECODE_PROFILE=1` enables default-off complete-block timing; use
`DSV41_DECODE_PROFILE_START` and `DSV41_DECODE_PROFILE_BLOCKS` to bound the steady
interval. `DSV41_DECODE_NSYS=1` brackets it with cudaProfilerStart/Stop and NVTX.
The scope includes draft/refill/Markov, target verify/accept/commit and required
host work; nested host spans are not additive GPU durations. The first nsys
capture covered all eight devices and passed output checks but stalled in process
teardown; capture success and non-clean process exit are recorded separately.

`DSV41_DRAFT_REFILL_MODE=incremental` initializes the full history once, then
uses accepted-prefix updates. `audit` compares the live ring byte-for-byte against
full rebuild. Measured: 23 blocks × 8 ranks × 3 stages exact; strict80 gate and
557-ID independent prefix gate pass; proposal/acceptance sequence unchanged.
Default remains `full`. Initial 145–150tok/s readings are **not a formal speedup
claim**: the first ABBA baseline overlapped CPU analysis and is explicitly
invalidated. No 2500tok/s claim is made. See FINDINGS 13.ar.408–411.

## Qualified maintenance-path optimizations

The following opt-in combination passed strict80 (all eight ranks, six full
logits rows, all40 layers and valid committed state) and a separate130-block
557-ID independent-serial-prefix gate. All130 draft/proposal/accept/bonus records
also equal the validated original T6 trajectory (421/650 acceptance unchanged):

- `DSV41_DRAFT_REFILL_MODE=incremental`: initialize once, then preserve the
  accepted-prefix ring; `audit` compares it against full rebuild.
- `DSV41_DRAFT_KV_WRITER=writer`: crop the existing exact `act_quant → wkv GEMM
  → kv_post` path for accepted history updates; `audit` compares fullcache bytes.
- `DSV41_SPEC_ENGRAM_IMPL=batched_mmap`: read declared safetensors byte ranges
  through read-only memory maps, batch identical dequantization; `audit` compares
  actual-history candidate rows against the scalar oracle.

Default paths remain full/scalar for recovery. No precision/weight/sampling change
is included. Artifacts: `e2e40_optimized_strict80.2WRHvh`,
`e2e40_optimized_spec130.6R3hev`, plus FINDINGS13.ar.411–416. A short estimate near
201tok/s is not a formal interleaved winner or a2500tok/s result.

## Qualified draft stage graph

`DSV41_DRAFT_GRAPH=1`, with the qualified maintenance flags above, captures the
same six draft attention/MoE launches. Stable x/R buffers feed the graph; before
publication, all six mode0 reset lists are filled and a conservative GPU drain /
rank rendezvous is retained. No stage math or precision changes.

Measured: strict80 blocks on all eight ranks/full logits/all40 layers/committed
state bit-exact; independent130-block557-ID prefix matches serial and all draft /
acceptance records match the original. Artifacts:
`e2e40_draftgraph_strict80.nsR5Hr`, `e2e40_draftgraph_spec130.6aH3nL`.
A single short graph/control pair read216.93/204.96tok/s; this is **not** a formal
ABBA speedup claim. Default remains graph-off. See FINDINGS13.ar.419–422.

## Qualified greedy-control and GPU-copy commit

With the maintenance and draft-graph flags above, the following opt-in paths
passed strict80 across all eight ranks/full logits/all40 layers/committed state,
then557/557 independent-serial output IDs and all130 proposal/accept/bonus records:

- `DSV41_SPEC_BATCH_ARGMAX=1`: six exact greedy argmax rows, one result transfer;
  `DSV41_SPEC_ARGMAX_AUDIT=1` compares the original per-row tie-breaking path.
- `DSV41_SPEC_DEFER_TOPK=1`: compute diagnostic top8 only on reference failure;
  output-prefix assertions remain active.
- `DSV41_SPEC_GPU_COMMIT=1`: a copy-only GPU kernel updates unique window rings
  and last accepted compressor parity writers. `audit` checks the host oracle.

The copy kernel passed42 random-state/ring-wrap/alias unit cases and24 real-model
host-oracle blocks before the long gate. Artifacts:
`e2e40_controlcommit_strict80.Esk8Me`, `e2e40_controlcommit_spec130.4EVlk7`.
A short full-scope estimate was245.35tok/s; no formal result is claimed until the
clean repeated ABBA finishes. No weight/quantization/sampling change. Defaults
remain off; see FINDINGS13.ar.423–427.

## Decode timing after GPU cleanup

After owner-checked cleanup of `saboxu` GPU jobs, the qualified T6 path was
remeasured B/A/B/A with96 steady blocks and403 emitted tokens per interval.
All130-block557-ID output-prefix and proposal/acceptance checks remained active.
Prefill/loading/compile are excluded; draft, verify, commit and required host
work are included. All latency tails are retained; profiler/NVTX are off.

| Path | Two full-wall samples (tok/s) | Mean |
|---|---|---:|
| B: qualified graph+maintenance+batched greedy/deferred debugtopk/GPUcommit |238.29,243.05 |240.67 |
| A: graph+maintenance control |152.68,146.70 |149.69 |

Within this controlled series B/A is1.608×. This is **not a2500tok/s result** or
a comparison with earlier short-window numbers. The former180tok/s repeat had
two90–98ms tails and remains recorded; cleanup retests did not reproduce them,
but their cause is not established. Other-user idleGPU0context~1GB remained and
was not stopped. Artifacts: `decode_retest_clean_20261211_093616/result.json` and
FINDINGS13.ar.428. No GPU power/clock/system configuration was changed.

## Qualified GPU verify metadata

`DSV41_SPEC_GPU_TABLES=1` fills all six absolute positions, the shared staged
128-key window tables and unique compressed-length arrays with one integer-only
GPU launch. `audit` compares every value with the original host formulas on all
ranks. A scoped flag prevents step() from overwriting these device tables with
stale pinned-host data; normal serial steps keep the original path.

Measured: seven wrap/position unit cases,24 actual-model oracle/pure-path blocks,
strict80 across all ranks/full logits/all40 layers/accepted state, then557/557
independent-serial output IDs. All130 draft and acceptance records remain equal.
Artifacts: `e2e40_verifytables_strict80.UxcuO0`,
`e2e40_verifytables_spec130.kNYLlV`. Performance is not yet qualified against the
240.67tok/s cleared-GPU baseline. Defaults remain off.

## Qualified exact input cache and device-ordered draft reset

`DSV41_SPEC_INPUT_CACHE=1` memoizes each token's L0 norm row using the **original
single-row formula**, then stacks/gathers and copies the same values. `audit`
compares all L0 inputs and HC streams with the original row loop.
`DSV41_DRAFT_DEVICE_RESET=1` retains the complete six-module mode0 reset and
orders it before a current-stream allreduce rendezvous and draft graph replay;
no reset entry, mailbox generation or precision boundary is removed.

The combination passed short24 oracle/control blocks, strict80 across all eight
ranks/full logits/all40 layers/committed state, and557/557 independent-serial IDs.
All130 proposal/target/accept/bonus records equal the original. Artifacts:
`e2e40_devicereset_strict80.1Xoqra`, `e2e40_devicereset_spec130.dBcrRx`.
Performance has not been qualified against the240.67tok/s cleared-GPU baseline.
Defaults remain off; see FINDINGS13.ar.431–432.

## Qualified exact kernel options (opt-in)

- `DSV41_STATIC_IS_TCGEN05=1` uses the tree's existing equal-bits tensor-core
  indexer score. Short2, strict80 (all ranks/full vocab/all40 layers/committed
  state) and 557/557 independent IDs passed; all130 proposal/accept unchanged.
- `DSV41_DRAFT_KV_ASYNC=1` removes the per-stage host drain around the KV-only
  history writer. The three writers stay on the caller stream ahead of their
  next consumer and no reset entry is removed. Control24/short24 agree, strict80
  and 557/557 IDS pass, all proposal/accept records unchanged.

Neither is speed-qualified: the runs above happened on a cleared box, and no
timing series has been taken since. `spec_engram_inputs_gpu.py` is a unit-tested
prototype (8 ranks, hash and row bytes equal the CPU oracle) that is **not**
integrated into the decode path.

## Qualified sharded GPU Engram lookup

`DSV41_SPEC_ENGRAM_IMPL=gpu_sharded` keeps this rank's Engram row shard in device
memory (stock peer mapping, stock hasher and gather) and dequantizes rows on the
GPU. Same hash, same arithmetic, same actual-history prefix; only the table's
location changes. 25.0 GiB/rank, loaded once at startup in bounded chunks.

Gates passed: isolated 8-rank unit (192 token-layer rows + 20 hash cases
byte-equal to the CPU oracle), 24-block audit comparing **every row** to the CPU
oracle, 24-block and 130-block proposal/target/accept equality, strict80 across
all ranks/full vocab/all 40 layers/committed state, and 557/557 independent IDs.
The CPU implementations remain the default and the oracle.

## Default MoE claim granularity

`run_e2e40.sh` now builds with `-DSTATIC_SWIGLU_COARSE=${SWIGLU_COARSE:-8}` (an
explicit `EXTRA` entry wins; `SWIGLU_COARSE=0` disables it), and `e2e_decode.py`
mirrors that for direct invocations. The knob only cuts the W2 tile queue into
coarser claims - same tiles, same per-slot order - and it removed 20.6% of the
verify GPU time.

Gates: the first-40 proposal/target/accept records are bit-identical across 1, 4
and 8; `COARSE>=12` crashes and is recorded as unsafe; strict80 passes both with
the explicit flag (`e2e40_cmbstrict80.aHMFrH`) and on the promoted default with
no flag anywhere in EXTRA (`e2e40_promostrict80.kPhNe1`), 80/80 across all ranks,
full vocabulary, all 40 layers and committed state.

## Default graphs around verify in the speculative loop

Since 2026-12-12 the DSpark speculative loop at T=6 runs the work around verify
as CUDA Graphs by default (FINDINGS 13.ar.534, 537-539): commit, accepted-row
main_x and prefix KV in one graph per accepted row count; the Markov walk,
verify-row tokens, Engram lookup and input preparation captured together with
the three draft stages. A block therefore runs three graphs: verify,
post-commit, and draft plus pre-verify. Set `DSV41_SPEC_DEVICE_CHAIN=0` to
restore the earlier host-driven path.

The default applies wherever the chain can run (sharded or CPU Engram, draft
graph with full context, GPU commit and verify tables, input cache, KV-only
writer). Other configurations, among them the batched-mmap Engram of the older
runner, keep the earlier path.

Measured once per build on an idle board, B-only, blocks 16–111, 96 blocks,
409 tokens: four-graph build 457.31 tok/s (block median 7.702 ms), three-graph
build 483.92 tok/s (block median 7.597 ms); the control without the chain
measured the same way was 388.19 tok/s (9.228 ms). These are single runs, not
an interleaved series, and the difference between the two builds is mostly a
smaller slow-block tail in that run; the merge itself lowers the block median
by 0.105 ms. Verify itself is unchanged at about 6.1 ms. **No 2500 tok/s result
is claimed.**

**Slow-block tail removed (2026-12-13, FINDINGS 13.ar.546-547).** This host has
automatic NUMA balancing on (`kernel.numa_balancing=1`). During the loop it
marked the rank processes' pages and cost one rank's host thread 12-15 ms about
once every 16 blocks: 7-11 slow blocks per 96 per rank and a p90 of 12-13 ms.
The driver now sets an explicit memory policy in every rank before it imports
torch, which keeps the balancer out of the process: `DSV41_NUMA_POLICY=preferred`
(default: prefer the NUMA node the rank starts on, other nodes still allowed),
`bind` (that node only) or `0` (off); no policy is set on a host with one node.
Clean single runs on an exclusive board without diagnostics, same window:
548.82 tok/s with the default (block median 7.651 ms, p90 7.790 ms) and
551.76 tok/s with `bind` (7.624 ms, p90 7.725 ms), each with no slow block in
768 rank-blocks. Earlier clean single runs of the same path without the policy
were 462.94-483.92 tok/s. The step that the balancer delays inside the
synchronize call is not identified; only the effect of the policy is measured.

**Eager launches moved into the graphs (2026-12-13, FINDINGS 13.ar.562-566).**
About 130 small kernels a block were still launched one by one around
the three graphs; the GPU idled about 1.3 ms a block waiting for them. The
driver now captures them (`DSV41_SPEC_EAGER_GRAPHS`, default `3`): the draft
side's input preparation as a graph before the draft graph, the verify rows'
argmax and its host copy at the end of the verify graph, and the inputs of
the post-verify graph through pinned buffers. Same arithmetic, same outputs:
8,425 dump files byte-identical to the earlier default. Clean single runs on
an exclusive board, same window: 611.24, 612.33 and 610.65 tok/s with the
first step of the default (block median 6.86-6.88 ms) against 548.19 and
550.82 tok/s for the earlier default. Level `3`, the default since
FINDINGS 13.ar.566, also takes the accepted count from pinned copies and
queues the post-verify graph, the draft reset and the step's barrier and
reset on the stream ahead of the host's bookkeeping: 623.72, 626.01 and
625.87 tok/s. Since FINDINGS 13.ar.567 the draft reset runs once a block
instead of twice: 630.50 and 631.06 tok/s (block median 6.65 ms, p90
6.74 ms; 626.18 and 625.19 for the earlier behaviour), with the same
gates and 8,425 dump files identical to level 1. It orders collectives on
the stream in a new way and has run on an idle board only (ten complete
runs), not in a long session or with a large skew between the ranks;
`DSV41_SPEC_EAGER_GRAPHS=1` returns to the first step and `0` restores the
host launches. `2` puts the step resets and their rank rendezvous into the
graphs (618.86 and 618.13 tok/s; not the default for the same reason).
**No 2500 tok/s result is claimed.**

**Kernel switches of the verify step (2026-12-13, FINDINGS 13.ar.565-578).** The
verify chain was broken down by operator (the nine small matrix operators
of a layer use 0.5-2.2 percent of the memory bandwidth; the routed experts
run near it). Two kernel changes keep every output bit-identical (8,425 dump
files equal in each of four gate runs) and are on by default in the driver:
the routed experts' second-stage jobs are spread over all 148 SMs
(`DSV41_STATIC_EXPERT_TWO_RANGE`), and the indexer score of the eight index
layers runs on tensor cores (`DSV41_STATIC_IS_TCGEN05`); "0" turns either off.
Clean single runs on an exclusive board, same window: 659.49, 664.12, 662.22
and 662.61 tok/s with the default (block median 6.32 ms, p90 6.40-6.55 ms,
verify 5.00 ms) against 630.43-631.65 tok/s before. A third switch, the window
split's older rows loaded before its wait (`DSV41_STATIC_SA_WINDOW_EARLY`),
is also the driver's default since FINDINGS 13.ar.570: a runtime guard in the
task keeps the original order whenever a row of the launch is among the rows
loaded early, so padded rows and several requests a batch fall back by
construction (a padded-row launch itself has not been run). Clean single runs
on an exclusive board with it: 671.21 and 672.54 tok/s (block median 6.24 ms,
p90 6.32-6.33 ms, verify 4.92 ms). An opt-in fourth switch lets the previous
kernel's combine write the next kernel's quantised input
(`DSV41_STATIC_QUANT_IN_COMBINE`): 676.53 and 676.50 tok/s, outputs
bit-identical; it stays opt-in because under it the `replay()` prefill mode
would read a stale quantised input.
Another switch of the plan (`DSV41_STATIC_INDEXER_ONE_WAVE`, default since FINDINGS 13.ar.571) runs
the second-wave indexer score tasks first on the SMs that only held the sparse attention task:
675.29 and 678.50 tok/s against 671.28 and 671.58 (verify 4.87 ms), outputs bit-identical.
The driver's default since FINDINGS 13.ar.572 and 13.ar.574 lets the routed experts take their
first-stage items one each from a shared ticket (`DSV41_STATIC_EXPERT_STAGE1_SPREAD`), so every SM
that starts on time serves one: 698.39 and 697.68 tok/s against 674.55 and 678.86 (verify 4.71 ms),
outputs bit-identical; the default path with it passes both gates and the byte comparison.
On the draft side the driver's default fuses the verify-input preparation at the end of the draft
graph (`DSV41_SPEC_PREVERIFY_FUSED`, FINDINGS 13.ar.575): 730.16 tok/s against 695.84 (draft span
0.81 ms), outputs bit-identical. Two opt-in switches of the same work measured no gain: the draft
head moved into the post-verify graph (`DSV41_SPEC_HEAD_IN_POSTVERIFY`, 691.52 tok/s) and one kernel
a Markov step in torch.mv's order (`DSV41_SPEC_MARKOV_KERNEL`, 698.40 alone, 717.6-718.6 with the
fused preparation).
The routed experts also take their second-stage entries in plan order from a second shared ticket
(`DSV41_STATIC_EXPERT_STAGE2_TICKET`, default since FINDINGS 13.ar.577): 735.74 and 735.37 tok/s
against 727.40 (verify 4.66 ms), outputs bit-identical.
The hyper-connection combine computes the part of its output that needs no other GPU's sum before it
waits for the sums (`DSV41_STATIC_HC_EPI_EARLY`, default since FINDINGS 13.ar.578): 755.83 and
756.08 tok/s against 734.56 (verify 4.52 ms), outputs bit-identical.
The driver also uses a warp-built expert route record and overlapping input-scale transfer
(`DSV41_STATIC_EXPERT_FRONT_WARP`, default since FINDINGS 13.ar.584): 771.68 and 770.92 tok/s
against 756.88, verify 4.42 ms. Both model gates and all dump/spec/audit comparisons pass.
These figures use B=1, TP8, approximately 28K context, blocks 16-111, profiler off, with unchanged
idle neighbour contexts and 1 Hz per-process activity monitoring, not zero-context exclusivity.

**Pending candidates (FINDINGS 13.ar.582-583).** Five-row draft stages
(`DSV41_SPEC_DRAFT_SMALL_GRID=1`, uncommitted and default off) now pass both
correctness gates and byte comparisons after a shared-window-table ownership
fix; they have not been timed. The register-resident top-k candidate
(`DSV41_STATIC_IT_REG=1`, default off) passed correctness but measured
730.91/731.64 tok/s against 757.86 (TP8, B=1, approximately 28K context,
blocks 16-111; unchanged idle neighbour contexts monitored at 1 Hz, not
zero-context exclusive). It is not enabled by default.
TMEM-resident selection (`DSV41_STATIC_IT_TMEM=1`) and five-row draft stages also
pass the combined full/strict gates and exact dump/spec/audit comparisons (FINDINGS
13.ar.585). Both remain default off, and TMEM requires a validated dedicated top-k worker queue.
The requested no-A four-B series (FINDINGS 13.ar.586; B=1/TP8/~28K,
96 measured blocks, clear-board monitoring) gives 762.56 tok/s for all three
candidates, 771.52 for expert-front only, 756.54 for five-row draft only and
749.98 for TMEM only. The combination does not beat the current default;
without a new all-off baseline these arms do not isolate individual interactions.
**No 2500 tok/s result is claimed.**

Precision on the default path with no switch set: independent spec130
560/560 IDs and 424/650 accepted, strict80 80/80 blocks on all eight ranks,
and all 130 proposal/target/accept/bonus records equal to the earlier default. The same holds with the eager launches in the graphs, at level 1 (FINDINGS 13.ar.564) and at level 3 (FINDINGS 13.ar.566). The same holds with the two kernel switches of the verify step on by default (FINDINGS 13.ar.569).

## Branch

User instruction on 2026-12-11: all ongoing changes and pushes use **ds41_mega**.
The older `mega_dspark` skill target is superseded; do not force-push it.
