# DeepSeek-V4.1-Flash 40-layer speculative-decode megakernel on 8×H100 — Findings (successes and failures)

Environment: 8× NVIDIA H100 (sm_90a, 132 SM, 96 GB, L2 60 MiB, measured streaming HBM ~2.2–2.3 TB/s), TP8,
branch `ds41_mega_h100`, Hopper backend `-DSTATIC_HOPPER=1` (no tcgen05/TMEM/FP4; mma.sync bf16/e4m3 emulated on sm90a).
Workload: 40-layer target verify (T=6) + DSpark 3-stage draft + Markov head, SPEC block=5; 48-block A/B runs
(SPEC=48 WARM=4, 24-block host profile window) are the standard perf unit; correctness gates: per-block
`spec_blocks.json` bit-identity vs baseline, 80-block non-audit token-sequence identity vs strict80_v2 golden list,
and strict80 `VERIFY_BRANCH_AUDIT=-3` (80 blocks × 6 serial-replay rows: logits_bit_equal, no layer forks,
commit_vs_serial bit_equal, all 8 ranks True).

## 0. Milestones (steady host block wall / 24-block tok/s)

| config | steady wall | tok/s | cumulative vs baseline | correctness |
|---|---:|---:|---:|---|
| baseline (full gate, no draft-opts) | 13.23 ms | 325.2 | — | baseline |
| opt4 (draft opts + reset/skip-wait/precapture) | 12.91 ms | 340.8 | +5% | 48/48 spec_blocks identical |
| opt5 (+ hop_moe_wpack) | 10.87 ms | 404.0 | +24% | 48/48 identical |
| opt6b (+ 4-issuer MoE) | 8.62 ms | 508.8 | +56.5% | 48/48 identical; strict80 80 blocks/480 rows bad 0 |

opt6b nsys (device0): verify span 7.78–7.90 ms = attention ~4.16 ms + MoE ~3.75 ms (was 12.0 ms = 4.1 + 7.9);
draft stages critical ~520 us (was 772 us); markov 152 us; pv_tail_fused 16 us; after-tail ~28 us; gap to verify 2–4 us.

## 1. Successes (landed & validated)

S1. MXFP4 routed-expert path: e2m1→e4m3 via `prmt.b32` LUT (14 e2m1 values exact in e4m3) + e4m3 MMA + fp32 scale FMA
(earlier session): MoE layer demo 4978.7→568.4 us (8.8×), 40-layer eager 30.19→7.77 ms (3.9×), relRMS 5.2e-8,
bit-identical sum_store. Hopper replacement for tcgen05/FP4.

S2. Markov bf16 exact-order kernel + L2 ping-pong (`preverify_fused.py mk_tile_fused_bf16`; flags
`DSV41_SPEC_MARKOV_BF16=1 DSV41_SPEC_MARKOV_PINGPONG=1`): checkpoint markov_head is bf16 ([129280,256], 66.19 MB)
but driver cast to fp32 (132.4 MB/step). Widening bf16→fp32 is exact → same fmaf chains/tree/argmax/ticket ⇒
bit-identical slog/mv/dt. One thread/row, 8 accumulators, 16B bf16 loads, 528B padded smem rows, two 128-row slabs,
`rev=j&1` slab ping-pong for 60 MiB L2. Microbench: fp32 354→bf16 213→bf16+pp 168 us (non-graph). In e2e nsys:
327→160 us (44+29×4). 48/48 spec_blocks identical.

S3. `proj_fp8` unroll-4 software pipelining + warp-specialized producer/consumer variant (`DSV41_PROJ_FP8_WS=1`):
preserves cuBLAS split-K fmaf order bit-identically (verified new==old bitwise all n=2..6). Isolated n=2 76.1→53.5 us
(unroll) / 48.4 (WS), n=4 82.7→78.0 / 68.0, n=6 80.4→74.1 (old loop best for n=6).

S4. Precapture PostVerify graphs n=1..6 (`DSV41_PRECAPTURE_POSTVERIFY=1`): snapshots/restores 73 mutable tensors with
audit (`DSV41_PRECAPTURE_AUDIT=1` ok), removes first-use graph-capture hitches (+3.95 ms block8, +2.76 ms block9).

S5. Skip-`wait_draft` (`DSV41_SPEC_SKIP_DRAFT_WAIT=1`): queue verify replay under the draft tail; nsys tail→verify gap
108→3.6 us; post-timing wait_drain 0.3 us, replay_call 20 us. Guarded to steady-state device-chain EAGER3 path.

S6. Reset byte reduction + overlap: trim sparse_attn_part 1,966,080→491,520 B (38 entries, 74.7→18.7 MB) and
active-exchange-set rotation (3 gens, reset only next set; 122.7→40.9 MB exchange; per-module gen parity validated
`DSV41_RESET_ACTIVE_CHECK=1` across 80 blocks). Total plan 270→132.3 MB; fill 118→59.6 us. `DSV41_RESET_WAIT_LATE=1`
waits target fill before ch2 after tail, hiding fill under post/head/tail (never stalls). 48/48 identical; 80-block
long run emitted 354 tokens exactly equal to golden list.

S7. `DSV41_SPEC_TAIL_FUSED=1` `pv_tail_fused` (rows/hash + 2 Engram lookups + embed broadcast + norm in one launch):
~16 us vs ~23 us; bit-exact. post-residual spread patch (grid 318) applied (still ~16 us).

S8. `DSV41_SPEC_DRAFT_SMALL_GRID=1`: draft stages built from five-row module copy (T=5), drops row-5 tasks; needs
`draft_small_grid.KvWriterStage` 2-line fix adding `draft_rows` [rows,5] and `draft_history_len` [rows] (PostVerifyTables
validates them). Bit-exact.

S9. `sparse_attn.cuh` DRAFT_TAIL=5 specialization (QK warps 1..7 skipped, fill 32 rows, PV k≥1 skipped), fused oa_q for
draft_full_context, `DSV41_HEAD_SEND=132` (no 2nd send wave on 132 SMs): bit-exact.

S10. Draft-only FP8 LM head `DSV41_DRAFT_HEAD_FP8=1` (only mtp.* moe2 rebuilt; target L39 stays bf16): 48/48 blocks
draft tokens, target_predict, accepted counts (175), 228 emitted identical to baseline; wall 12.91→12.87 ms (-30 us).

S11. Draft KV writers: 26-SM modules (`DSV41_DRAFT_KV_WRITER_SMS=26`) on 3 parallel streams
(`DSV41_PV_WRITERS_PARALLEL=1`) — sequential 3×18 us → concurrent 19.9/29.3/28.4 us. Post tables side stream and
head side stream (`DSV41_POST_TABLES_SIDE=1 DSV41_HEAD_SIDE_STREAM=1`): verified hidden/correctly synced.

S12. **hop_moe_wpack** (`verify-roofline`, `DSV41_HOP_WPACK=1`): PRMT sign-extend trick cuts e2m1→e4m3 from ~14 to 5
instructions (verified all 65536 inputs); `weights.py hop_wpack_piece` permutes routed 8 KB pieces to hop_mx_gemm fragment
order (byte bijection) so lanes read two conflict-free 32-bit smem words; `runtime.cuh hop_mx_gemm` HOP_MOE_WPACK path.
Issue ~75→~55 instr/MMA; SASS confirms LDS.U16 gone. opt5: steady 10.87 ms / 404.0 tok/s; 48/48 identical.

S13. **4-issuer MoE** (`verify-moe`): 4 issuer warps = 2 stage-parity × 2 M-halves (warps 1,4 parity0 m-halves 0/1;
warps 6,3 parity1), `hop_mx_gemm<4>` + `hop_store_acc(..., row0=mh*64)`, 2-warp (64-thread) epilogue preserving
warp-lane amax groups; ring counts via `ring_reinit(true,1,4,4)` with acc_empty/qempty0 kept 128 via double arrival;
fixed legacy caller `tasks/moe_experts.cuh:695` missing `mh` argument (pass 0; path unused on Hopper config).
opt6b: steady 8.62 ms / 508.8 tok/s (+26% over opt5), 48/48 spec_blocks identical, strict80 80 blocks/480 rows bad 0,
all ranks ok True, emitted 138 tokens (audit-mode acceptance lower) prefix of golden 354.

S14. Post-residual merge & low-occupancy reset fill (`DSV41_RESET_FILL_GRID=264` under WAIT_LATE): fill 59.6 us and
frees SMs; AFTER_TAIL_GRAPH (`DSV41_AFTER_TAIL_GRAPH=1`) captured ch2→STEP_GEN→Engram fill→ch3 (works with WAIT_LATE);
sparse_attn draft kvwait deferral patch; fast pin writes/host trims.

## 2. Failures / negative results (do NOT re-enable; documented reasons)

F1. **Vocab-sharded Markov** (8 ranks × 16160 rows bf16 + per-step cross-rank argmax via symmetric-memory peer spin /
Mode B barrier): 8-GPU standalone test bit-equal to full-head kernel on all cases, BUT 5-step chain 324 us (A) / 450 us
(B) vs full-head bf16 165 us — release/acquire sys-scope cross-GPU sync costs ~40 us/step on H100. Rejected.
(Microbench harness tie check compared kernel vs torch.argmax on synthetic -mv input and printed mismatch; both fp32 &
bf16 kernels agreed bitwise 55581 — test expectation issue, not kernel bug.)

F2. **Persistent reset fill grid=528 + WAIT_MERGE** (round-1 combo): fill 118→173.5 us (1.56 TB/s), proj_split contended
96→214 us, post region +60 us worse. Reverted. Note: later with WAIT_LATE hiding fill, grid=264 gives 59.6 us
(plan is half size thanks trim+active-set) and is fine.

F3. `DSV41_POST_SIDE_LATE_WAIT_MERGE=1` (pre-post wait removal): negative together with F2; kept default off.

F4. **QIC** `DSV41_STATIC_QUANT_IN_COMBINE=1 + DSV41_DRAFT_QIC=1`: bit-exact (48/48 identical) but steady wall
12.87→13.05 ms (+0.18 ms slower): moving act_quant into posts lengthens the per-layer post critical chain more than
removing head nodes saves. Keep off. (Several agents' estimates of QIC −0.2..−0.75 ms were not borne out on H100.)

F5. **EXPERT_L2_PREFETCH / IT_REG / SWIGLU_COARSE=4**: opt7b combo 8.62→9.01 ms slower (48/48 identical); opt7c
EXPERT_L2_PREFETCH=1 alone launch 8.63→9.12 ms slower. Rejected on H100.

F6. `DSV41_SHARE_MODULES=1 DSV41_SHARE_KINDS=attn`: runtime error — StaticAttn L1 cannot rebind graph tensors
`['wo_a_scales']` (out-buffer slot map limitation, host.cuh:999-1049). Fix sketch in `agents/verify-data-layout.md`.

F7. **Native Hopper wgmma FP8 path**: verdict NO-GO/low priority. SASS confirms gemm_fp8_tile Hopper atom = 1050 instr/32
emulated e4m3 MMAs (64 HMMA.16816.F32 + 272 F2FP + 4 FADD artifact/MMA). wgmma m64nNk32 would cut issue but M=6 rows
(T=6) and HBM/TMA/epilogue floors cap savings ~0.1–0.3 ms/block for big rewrite + layout/strict risk. Routed MXFP4
wgmma needs smem e2m1→e4m3 expansion + SMAX 4→3 → likely negative.

F8. **MoE helper-warp in-smem e4m3 pre-expansion (P1)**: rejected — expert node after 4-issuer/WPACK is HBM-bound
(issue floor ~39 us < HBM 44.3 us); expansion 1408 warp-instr/stage on SMSPs shared with issuers; worst-SMSP 1780→1748
instr. 4-issuer >4 needs 320/384 threads megakernel-wide change, ≤5 us/layer. Target global fp16/bf16 weight pre-dequant
(+0.92–1.23 GB/rank) rejected: doubles HBM bytes, break-even M/I unlikely. Routed MXFP4 direct e2m1→fp16 rejected
(≥5.5 vs 1.75 instr/value, 4× smem). Target NKV=1 for T=6 rejected (commit layout/numerics).

F9. **ncu kernel replay on full e2e** (attempt 1): `--set full`/replay-mode kernel → "Backing up device memory...
UnknownError" (large static megakernel + CUDA graphs; ncu 2025.2.1). Retried with single-pass targeted metrics
(`ncu_opt6b2`, in progress). nsys works; note `--cuda-graph-trace=node` inflates `cudaGraphLaunch` (~+0.3 ms/block):
prefer host wall / non-node trace for absolute timing.

F10. **strict80 audit-mode acceptance artifact**: with `VERIFY_BRANCH_AUDIT=-3` + SMALL_GRID=1, audit blocks emit
fewer tokens (129–138 over 80 blocks vs 354 golden) because audit disables the steady eager draft-graph path while
small-grid T=5 stages are built; all 480 rows are still batch-vs-serial bit-equal and emitted tokens are an exact
prefix of the golden 354 list. Non-audit 80-block run emits exactly 354 tokens.

F11. **T=8 / 7-draft block** (block-arch brainstorm): potential +2–11% tok/s if k=7 acceptance holds, but verify MoE
unique experts grow u 34.6→45.5 (+31%) → +0.4–2.2 ms; 2–5 day change across draft_rows width/TAIL/verify/reset; deferred.

## 3. Pending / in-flight round (agents delivered, not yet merged/tested)

Ready-to-merge engine patches (staging merge9b, apply cleanly together on opt6b remote):
- verify-moe-p1 `02_hop_moe_pad_trim_compute` + `03_hop_moe_trim_hbm`: W13 item 4 m-tiles {0,1,4,5}; W2 tail atom first
  2 KB kk=0; compact HBM layout cuts 409,600 B/expert (14.7% routed bytes); expected −0.16..−0.24 ms/block.
- verify-data-layout `hc_fn_w64`: 128→64 rows hc_fn_w (halves 5.24→2.62 MB/module, 209 MB/block), bit-exact, −0.08..−0.20 ms.
- v-kv-layout 01/02/03: exact 3-PRMT e2m1→bf16, index_k 80B padded smem stride, sparse_attn per-task waits; −0.05..−0.13 ms.
- v-attn-gemm 01+02: explicit f16x2 cvt+m16n8k16 pair removes FADD artifact; gemm_fp8_tile 4-issuer (MT=4, ring counts
  unchanged via bar.sync 2/3,64); bit-exact; expected −0.30..−0.52 ms/block.
- draft-attn-deep: GRID_OVERRIDE wo_a_part=16,2, gemm_tile_draft_l2_prefetch, wob_epi_publish_t5, draft sparse pad rows,
  WKV_PARTS=5 etc (−10..−20 us draft).
- v-moe-chain: nbar_l2_prefetch (core.cuh NBAR branch), shared_fold_t6 (delete hs_q), hc64_slim, READY_SEND env (−0.6..−1.2 ms stacked estimate).
- v-precision: indexer_fp4_bf16_fast (bit-exact, −0.05..−0.07 ms) — overlaps v-kv-layout 01/02.
- handoff-draft-verify: AFTER_TAIL_IN_TAIL, pv_tail_fused2, MARKOV_BF16_ILP (−18..−50 us).
- handoff-verify-draft: proj WS NT64/per-n switch, head-copy-in-graph, RESET_EXCHANGE_EARLY.
- c-dependency-map: post stream reorder (proj first, pin/tables/commit side), drop ch2 by moving Engram fills/STEP_GEN
  to reset side after ch1, verify-tail parallel qd6/argmax; 70–100 us total.
- c-engram-overlap: engram reset early + single in-graph barrier (after-tail 26→6 us).
- c-spec-proj / c-device-loop: speculative fixed-M=6 proj dual-schedule, device-side k/accept kernel, conditional graph
  node dispatch, queue-ahead host loop (real ~20–50 us avg; nsys numbers include launch artifacts).
- v-layer-fusion: FUSE=1 Hopper Python patches (est 0.15–0.35 ms) — needs A/B.
- c-synthesis: cross-agent resolution roadmap (in progress).

Test protocol for each batch: deploy to remote (backup current files), fresh `MIRAGE_STATIC_BUILD_CACHE` for header
changes (cache key hashes layer.cu+flags, NOT headers), run 48-block A/B with same opt6b env; require 48/48
`spec_blocks.json` bit-identity + 228 emitted tokens identical; then 80-block non-audit vs golden 354 list; then
strict80 `VERIFY_BRANCH_AUDIT=-3`; keep failures in this file.

## 2026-12-18 round 3: opt8b (merge9b engine batch) + deadlock postmortem
- Deployed patches: verify-moe-p1 02+03 (MoE zero-pad trim compute+HBM), verify-data-layout hc_fn_w64,
  v-kv-layout 01/02/03, v-attn-gemm 01 (explicit f16x2 pair mma) + 02 (gemm_fp8 4-issuer).
- DEADLOCK (opt8): first eager step hung all 8 GPUs at 100%. Root cause (confirmed by 3 independent agents):
  v-attn-gemm patch 02 made warps 1,4 share L.gi0 and warps 6,3 share L.gi1 as issuer ring-stage counters, but
  gemm_tile.cuh only advanced warp1/gi0 and warp6/gi1; warps 3/4 stayed stale after any gemm_tile task on the
  same SM (attn0: 32 SMs run gemm_fp8#7->#58->gemm_tile#43(nst5)->gemm_fp8#37; warps 1/6 g=18 vs warps 4/3 g=13)
  -> different ring slot/phase waits -> mbar_wait/bar.sync deadlock. Fix: in gemm_tile epilogue branch under
  STATIC_HOPPER add `gi0 += j.nst; gi1 += j.nst;`; also moved Hopper gemm_fp8 named barriers to dedicated ids
  7/8/9 (avoid bar1,64 vs gemm_tile bar1,128 and swiglu bar3,64 collisions). Smoke passed.
- Also fixed before full run (found by kv-layout audit): indexer_score.cuh IS_KPAD cp.async dst missing
  `pg_i * IS_KPG` page offset (page 1+ overwrote page 0; wrong indexer scores); sparse_attn SA_WAIT_NEEDED
  restored all-T cc_cnt wait for NC>0 && CCNODE (peer-stale compressed-row race).
- opt8b result (48-block, fresh cache r8, trim+hc64+pack+4issuer all on): steady host wall **7.45 ms**,
  **577.3 tok/s** (24-block window; 104 tokens), vs opt6b 8.62 ms/508.8 (+13.5%; vs baseline 325.2 +77.5%).
  Emitted 226 tokens are an exact prefix of golden 354-token sequence. NOTE: draft proposals drift slightly
  (accepted 173 vs 175; block3 draft token 4 differs: 61 vs 5598) -> spec_blocks.json no longer bit-identical
  to baseline; target emitted trajectory remains golden. Likely source: gemm_fp8 f16 pair MMA accumulation order or
  hc/trim; to be isolated. strict80 audit on opt8b launched.
- smoke8e/8b/8c/8d notes: LAYERS=1 must unset SMALL_GRID (e2e small-grid log indexes moe[0] and fails with 1 layer);
  reverting runtime.cuh alone breaks swiglu trim compile; env=0 trim/hc64 proven inert by audit agents.
- ncu: available (2025.2.1) and permissions OK, but multi-rank kernel replay deadlocks on cross-rank collectives
  (rank0 stopped while peers spin); use single-process synthetic microbench or application replay.
- NVSHMEM: 3.8.0 installed (/usr/include/nvshmem_12, libs /usr/lib/x86_64-linux-gnu/nvshmem/12). Audit verdict:
  low ceiling (~0.08-0.15 ms/block, almost all from sharded Markov if cross-rank argmax sync <6 us/step); not worth
  putting into the 80-layer static megakernel (-rdc=true + noinline bloat to 255 regs); only standalone
  preverify_fused-kernel POC (Path B). Microbench code ready at agents/nvshmem-bench/code.

## 2026-12-18 round 4: strict80 audit regression isolated -> DSV41_HC_FN64=1 is the culprit; final good config
- strict80 `VERIFY_BRANCH_AUDIT=-3` (80 blocks x 6 serial-replay rows) on opt8b failed block0 rows 3-5 at
  L13/L14 (batch-vs-serial divergence, row/timing dependent). Controlled isolation matrix (all SPEC=80 WARM=4
  CHECK=1, same opt8b env): auditAw (all kv macros off) PASS; auditBw (SA_WAIT_NEEDED=0) PASS; auditNoTH
  (HOP_MOE_TRIM=0 HC_FN64=0 SA=0) PASS 80/80; auditTrim (HOP_MOE_TRIM=1 HC_FN64=0 SA=0) PASS 80/80; auditHC0
  (HOP_MOE_TRIM=1 HC_FN64=0, default SA_WAIT_NEEDED=1, cache r15) PASS 80/80 blocks, all 8 ranks bit-exact,
  0 first_forks, commit_vs_serial bit_equal, 138 emitted tokens (prefix of golden), launch 126.4 ms/block.
- Conclusion: **DSV41_HC_FN64=1 (hc_fn_w64 64-row hc_fn_w patch) causes the audit divergence**. Exonerated:
  HOP_MOE_TRIM=1 compact MoE weights, HOP_WPACK, 4-issuer gemm_fp8 (with gemm_tile gi0/gi1 fix + dedicated
  barrier ids 7/8/9), kv-layout 01/02/03 (with pg_i*IS_KPG fix + cc wait restore), f16 pair MMA, IS_KPAD, PRMT.
- `DSV41_HC_FN64` already defaults to 0; the opt8b run explicitly set =1. Good config = opt8b env with
  `DSV41_HC_FN64=0` (or unset). Recorded as failure F12: hc_fn_w64 is statically layout-sound in review but
  produces row/timing-dependent batch-vs-serial divergence in strict80 audit; disabled until root cause is found.
- opt8b timing (7.45 ms / 577.3 tok/s) was measured with HC64=1 and is kept as reference only; opt8c (same env,
  HC_FN64=0, cache r15) is the final-config 48-block perf run.

## 2026-12-19 round 5: non-FUSE operator/graph optimization (opt9..opt35) + 10-agent lookahead/graph audit

Environment note: agent-measured H100 L2 is ~50 MB (not 60 MiB); HBM ~2.2-2.3 TB/s. Standard perf unit: 48-block SPEC=48 WARM=4, profile window 24 blocks (median host_wall_ms), run.log avg. All accepted runs below passed the bit-exact gate: `spec_blocks.json` identical, `spec_output_ids.json` identical (228 emitted), 8425 dump md5 0 diff vs opt26 where checked.

### Accepted chain (non-FUSE; FUSE=1 kept OFF, slower 8.4-8.6 ms due register spills)
- opt17 7.218 ms: W2 issuer parity rotation + sparse_attn e2m1 16-bit PRMT decode.
- opt19b 7.197 ms: indexer_score b0/b1 16-bit PRMT merge.
- opt20 7.167 ms: hc_fn_w 48-row TMA trim.
- opt21 7.103 ms: prep-sparse (q_parts HL, tail block rebalance, cc wait guard, stage_rows 2-thread) + prep-micro (hc_post mailbox, hc_coef RES_LATE/uniform Sinkhorn, xq_pack4, branchless e2m1 quant/dequant).
- opt22 7.083 ms: prep-topk (register bitmask emit, fill pipeline, predicated pass2, score epilogue bf16x2).
- opt23 7.074 ms: prep-draft (Markov L2 pin 43 MB policy, pv_tail table prefetch, draft DRAFT_TAIL pair1, dead hist removal).
- opt24 7.058 ms: INDEXER_CHUNKS=19 + DSV41_TAIL_TABLES_L2=0.
- opt25 6.906 ms: gemm_fp8 ldmatrix.x4/x2 + accumulator XOR swizzle + vector epilogue.
- opt26 6.811 ms (median 6.8067, ~649 tok/s): vopt-moe 01 gi ring regs + 02 shared-expert TMA trim + 03 MOE_GATE_ROWS=64. This was the best before round-5 graph/draft work.
- opt30 6.7452 ms (-57.8 us vs opt26b 6.8030): preverify markov2 stack (wp scope fix) + exact Markov token->y direct-mapped cache 512 slots, `DSV41_MARKOV_TCACHE=1` (bit-exact hit/miss memoization of W2*W1[t]; 252 MiB/rank).
- opt32 6.7438 ms: + `DSV41_SPEC_MARKOV_SLOG=0` (diagnostic slog off; neutral/little positive, bit-exact).
- opt33 6.7142 ms (runlog mean 6.7396, ~660 tok/s) **current best**: + `DSV41_DRAFT_KV_WRITER_FUSED=1` (3 draft KV writers -> 1 module, 54 tasks) + `DSV41_DRAFT_KV_PLANE=1` (draft-only 512+16 plane window cache) + SASS spill cleanup (`02_sass_spill_local_rebased`), fresh cache r35. Bit-exact gate passed (spec_blocks/output_ids/8425 dumps).
- opt26b repeat 6.8030 ms and opt27r repeat 6.8323 ms establish run-to-run drift ~10-15 us; small deltas (<20 us) need repeats/pairs.

### Failures / rejected this round (do NOT re-enable without new fix)
- opt27 (6.8197 ms, +13 us): dopt-ops 02-06 + markov2 stack. Bit-exact but neutral/negative; introduced `moe2_t5` SASS REG255 STACK1152 (144 STL.64 prologue, 61 LDL/144 STL, 38.9 MB local-store traffic per moe2 launch) vs opt26 STACK0; reverted.
- opt28 (6.8448 ms, +38 us) / opt29 (6.8466 ms): vopt-attn2 8 + vopt-post2 02/04/05 + dopt-conn2 02/03/05. Bit-exact but verify-layer stack/spill regression: attn3 STACK 224->368, attn13 320->440 (LDL 60->178, STL 68->223), attn20 504->584, attn24 384->480, attn2 504->520; reverting indexer_score 05/06 did not recover stack. Reverted.
- opt31 (`DSV41_RESET_FILL_GRID=64`): **hang/deadlock** at block 6->7 with all GPUs 100%; killed. Keep `RESET_FILL_GRID=264`; do not use env grid sweep without a reset-plan fix.
- opt34c (draft stage micro bundle: DSV41_DRAFT_FUSED_ACTQ/QN + SA_WIN_DBUF + head/static L2 prefetch): **hang** at 100% GPU after `[precapture] post-verify graphs ... captured`, killed. Fixed two build/integration bugs found first: DTensor dtype assert in fused_qnorm (`_gam.dtype` is internal enum, not torch.dtype) and FusedDraftKvWriter missing `x_q` grid when source stage act_quant is fused (fallback `(T,1,1)`). Root cause of the remaining hang not isolated (suspect SA_WIN_DBUF or fused_actq/qnorm); bundle disabled/reverted.
- opt35 (dopt-conn2 02 post_proj_fusion + 03 writer reset hoist + 05 host loop trims on opt33): bit-exact but median 6.7566 vs opt33 6.7142 (mean -5.5 us, runlog +12 us) = neutral/noisy; reverted.
- Earlier rejected: FUSE=1 (8.4-8.6 ms due spills), WOB_EPI_PUBLISH=1 (+0.74 ms), PROJ_FP8_WS_NT64/160 slower, MARKOV_BF16_ILP 0 gain, DRAFT_SA_HEAD_TASK=8 (+0.03 ms), gemm_tile unroll1 (+0.019 ms, reverted), HC_FN64=1 strict80 audit failure.
- Agent audit negatives: n-gram/prompt-lookup drafting E~2.1 vs MTP 4.65 (break-even E_ng/E_mtp>0.90); tree/branch drafting chain-optimal at measured hazards; cross-block verify/draft overlap blocked (verify occupies 132 SM 1 CTA/SM, 0 other-stream overlap in 56 spans); fixed n=6 masked post graph not bit-exact and not faster; cross-graph PDL impossible without merging (programmatic edges only within one cudaGraph_t; cuGraphLaunch has no attributes).

### 10-agent lookahead/graph audit (read-only; memos/patches local under agents/)
- lookahead-algo & lookahead-markov: bit-exact Markov y/bias cache (-65..-80 us predicted; opt30 measured -57.8 us); int8 W2 golden-gated (-55..-85 us); adaptive T oracle +14.6-17.5% (realistic ROC +5-10%, fixed T4/T2 negative); Jacobi pass-count gated only.
- lookahead-systems: cross-rank draft-start skew median 83.4 us (rank4 latest in 6/6 blocks); pre-sync fixed-M6 proj sidecar + head early -80..-140 us (needs non-node trace confirmation and golden gate for n<6); reset fill can overlap proj.
- lookahead-ops: opt27 moe2_t5 spill root; PDL pre-wait cross-stage weight prefetch -6..-24 us; draft micro bundle -17..-40 us (hung in opt34c; isolate).
- graph-headmerge: DraftHead merge NaN root cause = programmatic edge from non-PDL Triton/torch head node without launch_dependents/fence; fix DSV41_DRAFT_HEAD_MERGE=1 (pdl=False on stage0 during capture), but merging into tail serializes +10 us (head 12 us hidden under post); option capture head as side branch in post graph.
- graph-postn: argmax_end->first post kernel 54.6 us; exposed host bubble ~25-35 us (non-node real); conditional SWITCH over 6 per-n graphs + device accept kernel ~30-50 us, patch `DSV41_POSTN_DEV=1` (default off, fallback).
- graph-reset: reset barriers hidden; exposed reset fill (grid264, 132 MB, ~61 us) serializes proj_split_ws (~43 us start delay); merge-fill patch `DSV41_RESET_MERGE_FILL=1` expected -10..-20 us (default off, deadlock/race risk); env grid sweep was tested and hung (opt31).
- graph-pdl: API audit (driver 580.196.07/CUDA 12.9): PDL hard limit across graphs; latent 64B->72B buffer bug in `_graph_kernel_name` patch; merging tail+verify with pv_tail launch_dependents gives ~9-14 us (patches dry-run clean); conditional SWITCH ~30-55 us.
- graph-timing: verify->post pin gap median 36.1 us (host wake 7.4 + Python 14.7 + launch 13.7 node-trace upper bound); post->tail 1.8 us; tail->verify 8.6 us pure idle; opt28/29 regression is verify SASS/spills.

## 2026-12-19 round 6: opt30-opt39c — Markov cache, writer/KV-plane, graph reset merge, vopt-sched HEFT/waits (best 6.6933 ms mean)

All accepted runs bit-exact: 48-block spec_blocks.json / spec_output_ids.json identical, 8425 dump md5 0 diff.
Metric switched to profile 24-block **mean** host_wall_ms (primary), with elapsed_s/blocks and runlog mean as checks.

- opt26b repeat (opt26 tree, cache r31): mean 6.7896 ms (drift check vs opt26 6.7932 mean).
- opt30 **Markov token->y cache** (`DSV41_MARKOV_TCACHE=1`, 512-slot direct-mapped, bit-exact; needs preverify markov2 wp fix): mean **6.7526 ms (-37.0 us vs opt26b)**; median 6.7452. `lookahead-algo`/`lookahead-markov` predicted -65..-80 us; measured -37 us mean (-58 us median).
- opt32 + `DSV41_SPEC_MARKOV_SLOG=0`: mean 6.7457 ms (-6.9 us), neutral/slightly positive.
- opt33 + `DSV41_DRAFT_KV_WRITER_FUSED=1` (3 draft KV writers -> 1 module, 54 tasks) + `DSV41_DRAFT_KV_PLANE=1` + lookahead-ops `02_sass_spill_local_rebased`: mean **6.7413 ms**; first kv-plane run bit-exact. (Draft writer logs `fused 3-writer module`.)
- opt35 (dopt-conn2 02 post_proj_fusion + 03 writer reset hoist + 05 host loop trims on opt33): mean 6.7358 (-5.5 us), median 6.7566, runlog +12 us; noise-level/neutral, reverted; can revisit.
- opt36 + `DSV41_DRAFT_WOA_16X2=1` (needs dopt-ops 03 plumbing): mean **6.7356 ms**; median 6.7434, elapsed/blk 6.7825, runlog 6.7353; bit-exact.
- opt37/38 + graph-postn conditional SWITCH patch (`DSV41_POSTN_DEV=1`) + graph-reset `DSV41_RESET_MERGE_FILL=1` + `DSV41_TAIL_ENG_PACK=2`:
  - reset-merge-fill active (`[reset-merge-fill] draft + target reset fill in one kernel, then STEP_GEN bump + Engram KV fill + one barrier`), tail pack 2; mean **6.7199 ms** (opt38), median 6.7009, elapsed/blk 6.7673, runlog 6.7333; bit-exact vs opt36.
  - postn conditional SWITCH did NOT activate: opt37 `postn .so file too short` (concurrent rank compile race), opt38 `postn driver: body[0] empty failed rc=1` (CUDA driver `phGraph_out` did not populate child graph handles in our ctypes struct; debug confirmed `bodies[]` stay None; needs fix before testing the promised -30..-50 us).
- opt39/39b failed from full disk (root `/` 100%, 257 GB runs). Freed ~259 GB (deleted 135 old run dirs); opt39b also collided with a concurrent `/tmp/tmpxft_*` cleanup while nvcc was running (`proj_fp8 nvcc failed: missing .cudafe1.cpp`).
- opt39c (opt38 + vopt-sched all patches + vopt-moe 04a/05; fresh cache r38; `DSV41_SCHED_HEFT=1`):
  - vopt-sched: HEFT list scheduler, sparse tail per-(t,g) counter (replaces 0xFF poll), `cnt_wait` relaxed spin + acquire, MoE/attn poll_ns split (MoE default spin 0), sparse ci/cc wait split; vopt-moe 04a runtime barrier hoist, 05 gemm_tile roll_k_at.
  - result: profile **mean 6.6933 ms (NEW BEST, -26.6 us vs opt38, -96.3 us vs opt26b)**; median 6.6926; elapsed/blk 6.7396; runlog mean 6.7145; bit-exact 48-block/dumps all pass. ~672 tok/s effective (E=4.646).
- Failures recorded: `opt31 RESET_FILL_GRID=64` hang; `opt34c` draft micro bundle hang at precapture (integration bugs fixed for DTensor dtype assert and FusedDraftKvWriter x_q grid fallback; still hung, cause not isolated, bundle disabled); graph-pdl tail+verify merge only hooks/helper not wired; graph-headmerge NaN fixed with `DSV41_DRAFT_HEAD_MERGE=1` but merging head into tail is net +10 us (head 12 us hidden under post) so not enabled; fixed n=6 post graph not bit-exact.
- 10-agent attention audit launched: moonshot memo says attention raw CUPTI sum 3.742 ms/block, incremental critical path 3.020 ms, real bytes ~1.51 GB/rank/block => true HBM floor 0.69 ms (5.4x gap); top moonshots WGMMA-prepacked projection core (-1.0..-1.4 ms raw), L2 prefetch + TP8 sharding replicated stages (-0.8..-1.3 ms raw), token-batched indexer/sparse + parallel topk (-0.3..-0.5 ms); honest <1ms is stretch, best-of-breed ~1.2-1.8 ms raw (~0.9-1.4 ms incremental).

## 2026-12-19 round 7: opt41 — attention agent bit-exact bundle (BIG WIN: mean 6.4623 ms, 678.6 tok/s)

opt41 = opt39c + bit-exact patches from the 10-agent attention audit (fresh cache r40, HT=4):
- attn-sass `all-safe.patch` (gemm_fp8 prefetch loop roll, sparse dequant const hoist, indexer_topk select/fill/compact, indexer_score pageloop/prmt-hoist, compressor single-expf, ckv_post threshold quant, hc_post/coef/pre packed bf16)
- attn-persist `01_sparse_target_pad_skip` + `02_deferred_pdl_wait_prefill` (`DSV41_DEFER_PDL_WAIT=1`) + `03_late_weight_l2_prefetch` (`DSV41_STATIC_PREFETCH_MB=12 DSV41_STATIC_PREFETCH_LATE=1`)
- attn-sched `01_attn_grid_splits` with **bit-exact `CMP_SPLIT64=1` only** (numeric K-splits WO_A_PARTS/WKV_PARTS/WQ_A_PARTS NOT enabled)
- attn-kv `04_indexer_score_stage_pipe` + `03_compress_prefetch_pass_skip`
- rest = opt39c best env (Markov token cache, SLOG=0, writer fused, KV plane, WOA_16X2, HEFT, RESET_MERGE_FILL, TAIL_ENG_PACK=2).

Results (48-block, profile 24-block):
| metric | opt39c | opt41 | delta |
|---|---:|---:|---:|
| profile median | 6.6926 ms | **6.4540 ms** | **−238.6 µs** |
| profile mean | 6.6933 ms | **6.4623 ms** | **−231.0 µs** |
| elapsed/blocks | 6.7396 ms | **6.5085 ms** | −231.1 µs |
| runlog mean | 6.7145 ms | **6.4878 ms** | −226.7 µs |
| tokens/s (24blk) | 655.3 | **678.6** | +23.3 tok/s (+3.6%) |
| min/max host_wall | 6.385/6.819 | 6.198/6.585 | — |

Bit-exact gate: spec_blocks.json True, spec_output_ids.json True (228 emitted), 8425 dump md5 0 diff vs opt39c. **ACCEPTED — current best.**

Negative results in round 7:
- opt40c (attn-sparse full: HT=8 + DSV41_SA_NOSPLIT=1 + DSV41_SA_QCNT=1): **incorrect AND slow** — emitted 233 tokens vs 228, spec_output_ids/spec_blocks differ, diverged from golden mid-sequence, per-block 10.19 ms avg, 568 tok/s. Reverted. Integrations fixed along the way (patch had count_slots param placed in gemm_tile_layer and undefined output_mxfp8) but HT=8+NOSPLIT/QCNT has a real correctness/perf bug; only isolate single pieces at HT=4 in future.
- attn-wgmma: no-go (SASS shows F2FP/scale issue-bound; WGMMA saving <=0.02-0.08 ms realistic; M=6/m16 tile already); attn-kv: KV traffic mostly hidden (ceiling 0.02-0.06 ms); attn-approx: golden354 fragile (4 ties <=0.125; ~0.02 logit noise ~2 flips); attn-sched: realistic scheduling stack -0.35..-0.65 ms, <1ms not reachable by scheduling; attn-moonshot/persist: <1ms needs all-layer persistent + further ~2x kernel latency cuts or lossy changes.
- All 10 attention agent memos under local agents/attn-*.md; top remaining candidates: numeric K-splits WO_A_PARTS=4/WKV_PARTS=4/WQ_A_PARTS=5 (model -0.29 ms, golden/emitted-token gate), attn-proj M=64 gemm_fp8 tasks (-0.10-0.16 ms), indexer restricted topk (-32..60 µs exact), sparse NOSPLIT isolated at HT=4 after fix, deferred H1 xflag (-0.05-0.15 ms), attn-persist/L2 prefetch sweeps, persistent/WGMMA-long rewrites.

### Round 7 addendum: opt42/43/44 negative results (all reverted; tree remains opt41 ff86c5e)
- opt42 numeric K-splits all (`WO_A_PARTS=4 WKV_PARTS=4 WQ_A_PARTS=5`, env-only on opt41, cache r40): profile median 6.4045 / mean 6.4221 ms, 688.7 tok/s, BUT **incorrect**: emitted 234 tokens vs 228 (spec_output_ids 235 vs 229, output list diverges from golden mid-sequence). Rejected.
- opt43 experimental `04-gemm-fp8-unroll-at` on opt41 (fresh cache r41): bit-exact gates passed (spec_blocks/output_ids/8425 dump identical to opt41) but **regressed**: median 6.5549 / mean 6.5598 ms, 668.4 tok/s (+97.5 us mean). Code growth/reg pressure; reverted gemm_fp8_tile.cuh.
- opt44 `WO_A_PARTS=4` alone (env-only): profile median 6.3850 / mean 6.3799 ms, 738.7 tok/s (superficially fastest) BUT **incorrect**: emitted 240 tokens vs 228 (241 output_ids), diverged from golden. Confirms numeric K-part reorder invalid for target verify; rejected. Never compare tok/s of divergent runs.
- opt40c addendum: emitted 233 tokens, median 7.7794 / mean 7.7963 ms, 568.3 tok/s (incorrect and slow).
- Findings: micro/bit-exact accepted bundle is opt41 (6.4623 ms mean, 678.6 tok/s); all numeric-split rewrites (WO_A/WKV/WQ_A parts) and the experimental unroll were rejected.

## 2026-12-19 round 8: opt45b–opt49b attention follow-ups (M64 rows64 net small win, ACTQ/QN + restricted topk negative)

- opt45b restricted topk (`DSV41_IT_CAND=1`, after fixing node tensor/param wiring): bit-exact (spec_blocks/output_ids/8425 dumps) but **slower**: mean 6.4730 vs opt41 6.4623 (+10.7 us), median 6.4686 vs 6.4540, 677.4 tok/s. Reverted.
- opt46/opt49 M64 rows64 patch integration failures fixed: (1) weight_scales input_map `(0,-1,-1)` -> `(-1,-1,-1)` for rows64; (2) scope `_r64()` to target layers (`not draft_full_context`) so draft/KV-writer grids stay unchanged.
- **opt49b accepted**: opt41 + `DSV41_FP8_ROWS64_NAMES=wq_b_part,wkv_part,wo_a_part` (rows64 gemm_fp8_tile on target reuse/swa wq_b, wkv, wo_a; fresh cache r46): mean **6.4547 ms** vs opt41 6.4623 (-7.6 us), median 6.4478 vs 6.4540, elapsed/blk 6.5043 vs 6.5085, runlog mean 6.4563 vs 6.4878 (-31.5 us), 679.0 tok/s; bit-exact spec_blocks/output_ids/8425 dumps all pass. Small net win (all-three combo; individual arms untested).
- opt47b (target ACTQ+QN fused, both env=1): correctness spec ids match (228) but dump files 7465 vs 8425 (missing 960); **mean 7.0396 ms (+577 us)**. Rejected/reverted.
- opt48 (ACTQ-only): spec ids match but dump files 8105 vs 8425 (missing 320); **mean 6.6574 ms (+195 us)**. Rejected/reverted. Target fused ACTQ/QN approach abandoned.
- opt42/opt44 numeric K-splits rejected (golden divergence), opt43 unroll regressed; see round 7 addendum.
- All 10 attention agent memos complete; top remaining structural directions: TP8 sharding of replicated shared-latent attention branch (~37% duplicate tasks), H1 cross-layer PDL/xflag, persistent/overlapped megakernel, WGMMA-long.

## 2026-12-19 round 9: opt50b–opt52b — H1/prefetch negatives; **TP8 hc_mix sharding structural WIN (mean 6.2311 ms, 703.2 tok/s)**

- opt50b (H1 cross-layer xflag codegen + `DSV41_X_FLAG=2 DSV41_X_FLAG_ATTN=1 DSV41_STATIC_HCP_FAST_END=0`, after removing non-instantiated one_task #error): bit-exact (spec_blocks/output_ids/8425 dumps) but **slower**: mean 6.6898 vs opt49b 6.4547 (+235.1 us). Reverted.
- opt51 (`DSV41_STATIC_PREFETCH_MB=24`, late=1): bit-exact but **slower**: mean 6.5123 vs opt49b 6.4547 (+57.6 us). Keep MB=12. Reverted.
- struct agents (3) completed:
  - `struct-tpshard`: TP8 shard of replicated hc_mix gemm_tile grid y (32 K parts -> 4 tasks/rank), 98,304B exchange buffer `hc_mix_x`, multimem stores, hc_coef gathers 32 parts into local buffer (dumps unchanged); compiler `parts_split_over_gpus`, per-GPU hand_plan filtering, reset-active exchange set sizes updated; HEFT disabled with shard (patch forbids combo).
  - `struct-fusion`: spill analysis + patch `01_spill_free_outline.patch` (SaTailCtx const&, opt-in __noinline__ task hooks `DSV41_TASK_OUTLINE`, `DSV41_GT_SHARED`, `DSV41_I1_SPILLS`), expected standalone -30..-170 us central -70 us; not yet tested.
  - `struct-overlap`: patch `01_gemm_tile_pdl_prefill.patch` (deferred PDL weight prefill for graph-input gemm_tile: MoE gate/full compressor/proj/hc_mix, `DSV41_DEFER_PDL_GT_SAFE=1`), model -100 us realistic -50..-85 us; patch 02 front prefetch include/refresh; not yet tested.
- **opt52b ACCEPTED (NEW BEST)**: opt49b + struct-tpshard 3 patches (0001 compiler/plan, 0002 kernels, 0003 reset-active; fixed `exchange_offset[EXSLOT]` runtime odr-use by template param `hc_mix_tp_gather<..., exchange_offset[EXSLOT]>`), env `DSV41_TP_SHARD=1` (reuse/swa target layers only), `DSV41_SCHED_HEFT=0` (required), fresh cache r48:
  - profile mean **6.2311 ms** vs opt49b 6.4547 (**-223.6 us**), median 6.2311 vs 6.4478, elapsed/blk 6.2810 vs 6.5043, tokens/s **703.2** vs 679.0 (+24.2 tok/s, +3.6%). Runlog mean inflated by startup outliers (max 66.9 ms) but profile steady window 6.2311.
  - bit-exact: spec_blocks.json True, spec_output_ids.json True (228 emitted), 8425 dump md5 0 diff.
  - reset-active log: built 3 exchange-set plans 91.46 MB non-exchange + 44.03 MB exchange/set; 80 modules gen7.
- MoE 10-agent audit: moe-arch completed (roofline correction: MoE CUPTI sum 4.58 ms includes ~1.24 ms PDL wait; true MoE busy after attn end median 80 us/layer, sum 3.36 ms/block; per-reuse-layer wire 96.7MB -> 44 us floor; front/tail serialization main gap; top prototypes N1 MoE fixed-weight L2 prefetch + drop dead hc_fn_w prefetch (-0.10..-0.25 ms), N2 spill-free FUSE (-0.10..-0.30), N3 front/tail fusion (-0.08..-0.20); realistic stack -0.25..-0.55 ms). Other 9 MoE agents still running.

### Round 9 addendum: opt53 `DSV41_TP_SHARD=all` (extends hc_mix shard to full/reindex layers)
- opt53 = opt52b with `DSV41_TP_SHARD=all` (all 40 target layers; HEFT=0 required): profile mean **6.2206 ms** vs opt52b 6.2311 (-10.5 us), median 6.2057 vs 6.2311, elapsed/blk 6.2673 vs 6.2810, 704.7 tok/s; bit-exact spec_blocks/output_ids/8425 dumps all pass. **New best.** (runlog mean still inflated by startup outliers max 63.8 ms; profile 24-block window 6.2206.)

## 2026-12-19 round 10: opt54 (negative) / opt55 (rebased struct-overlap PDL prefill + I1_SPILLS, NEW BEST 6.1347 ms mean / 714.6 tok/s)

- opt54: opt53 + struct-fusion 01_spill_free_outline.patch with DSV41_TASK_OUTLINE=1 DSV41_GT_SHARED=1 DSV41_I1_SPILLS=1: bit-exact (spec_blocks/output_ids/8425 dumps) but **+1.62 ms regression** (mean 7.8371 vs opt53 6.2206). Root cause (struct-fusion analysis): noinline `run_*` wrappers take `G const&/Maps const&/KernelLocals&/StaticTask const&`, forcing ptxas to copy ~1.4 KB G struct per thread to local stack (attn0 STACK 96->1584 B, moe12 0->1312 B, STL/LDL 0/0->212/143; ~3.5-4 GB/block local traffic ~+1.6-1.8 ms); GT_SHARED secondary small negative (gemm_tile_task 9 STL/10 LDL). I1_SPILLS harmless (0..-30 us). Reverted.
- opt55: opt53 + rebased struct-overlap `01_gemm_tile_pdl_prefill.patch` (env `DSV41_DEFER_PDL_GT_SAFE=1`, extends deferred PDL weight prefill to graph-input gemm_tile: MoE gate, full compressor, proj/hc_mix; splits prefill_weights -> pdl_wait_task -> prefill_acts + late L2 prefetch) + struct-fusion patch with only `DSV41_I1_SPILLS=1` (TASK_OUTLINE/GT_SHARED off), fresh cache r50:
  - profile mean **6.1347 ms** vs opt53 6.2206 (**-85.9 us**), median 6.1361 vs 6.2057, elapsed/blk 6.1810 vs 6.2673, runlog mean 6.150 (max 8.8, no cold-start outliers) vs 7.5041, tokens/s **714.6** vs 704.7 (+9.9 tok/s).
  - bit-exact: spec_blocks.json True, spec_output_ids.json True (228 emitted), 8425 dump md5 0 diff. **ACCEPTED — new best; push.**

### Round 10 addendum: opt56 (wrong draft) -> opt57 (MoE patch bundle, NEW BEST 6.0131 ms mean / 728.5 tok/s, bit-exact)

- opt56 applied MoE 10-agent bit-exact batch (moe-sass 01/02/03/04/05/06/07, moe-post 03, moe-gemm 02, moe-sched 01, moe-overlap 01/02; env WPACK64=1, MOE_PREFETCH_FRONT=1, PDL_ORDER=1) on opt55: superficially faster (profile mean 6.0416 ms, 753 tok/s) BUT **incorrect draft proposals**: emitted 210 vs 228 tokens, spec_blocks/output_ids differ; target dump 8425 identical (target math bit-exact); divergence starts block3 draft token5 (61->5598), so a draft/T=5 path patch caused it.
- Isolation opt57: reverted two draft suspects `moe-sass 05_draft_topk_ne128.patch` and `moe-gemm 02_w2_adaptive_claim.patch`, kept all other batch patches + same env; fresh cache r52:
  - profile mean **6.0131 ms** vs opt55 6.1347 (**-121.6 us**), median 5.9931 vs 6.1361, elapsed/blk 6.0628 vs 6.1810, runlog mean 6.0167 (max 8.5) vs 6.150, tokens/s **728.5** vs 714.6 (+13.9).
  - bit-exact full gates: spec_blocks.json True, spec_output_ids.json True (228 emitted), 8425 dump md5 0 diff. **ACCEPTED — new best.** (One or both reverted patches are the draft-drift culprit; others validated bit-exact.)
- Applied pending MoE patches not yet done: moe-post 01_acc8_swizzle, moe-gemm 01_w13_split32 (conflict with moe-sass01 epilogue rewrite), moe-route R2 topk pre-wait, moe-draft patches (need rebase), moe-layout scale LUT8 compression.

### Round 10b: opt58–opt60 negative MoE follow-ups (all reverted; tree remains opt57 d559741)

- opt58 (opt57 + moe-draft 01_draft_head_direct_bf16, 04_draft_shared_fold_t5, 05_draft_ready_send_t5; fixed direct bf16 slot_at static_assert/ternary instantiation behind `if constexpr (DIRECT)`, fresh cache r53): full gates passed (spec_blocks/output_ids True, 8425 dumps identical), but **slower**: profile mean 6.0429 / median 6.0456 ms (opt57 6.0131), repeat opt58b with cached build mean 6.0397 / median 6.0336 ms (725.6 tok/s). Bundle is net negative (~+27 us), likely direct-bf16 gemm_fp8 signature/codegen or draft path; reverted all three patches.
- opt59 (opt57 tree + R2 topk pre-wait `DSV41_DEFER_PDL_WAIT_TOPK=1` + target `DSV41_STATIC_MOE_READY_SEND=1`; fresh cache r54): bit-exact full gates passed but **mean 6.6234 ms / 662.1 tok/s** (+610 us). Target MoE ready-send is strongly negative on H100.
- opt59b isolation (R2 topk pre-wait only, ready-send off; fresh cache r55): bit-exact, mean **6.0408 ms** / 725.6 tok/s (+27.7 us vs opt57) → R2 also slightly negative; both R2 and target ready-send rejected/reverted.
- opt60 (rebased moe-post 01_acc8_swizzle on opt57: `hop_store_acc8` for W13/W2/gemm_tile, `hop_read_acc_row`/`drain_acc` read swizzled layout via `hop_read_acc_row8`, fixed `drain_acc` float*→local wv[TW]; fresh cache r56): bit-exact full gates passed, but mean **6.0300 ms** / 727.0 tok/s, repeat opt60b cached mean **6.0373 ms** / 726.0 tok/s, both ~+17..24 us slower than opt57. Reverted.
- Takeaway: remaining MoE micro-patches are exhausted or negative on H100; next focus on coarse/tail W2 sweep, new structural agent patches, and larger layout/fusion changes.

### Round 10c: opt61/opt61b env-only noise; **opt62 tail-tiles=132 NEW BEST 5.9416 ms / 737.5 tok/s**

- opt61/opt61b (`DSV41_SWIGLU_COARSE=2` env-only): profile mean 5.9962 / median 5.9825 (opt61), repeat 6.0038 / 6.0040 (opt61b), 730.7/730.1 tok/s; bit-exact gates pass.
- **Correction**: compile log inspection showed `DSV41_SWIGLU_COARSE=2` was NOT applied — `run_e2e40_h100.sh` reads `SWIGLU_COARSE` (default 5), so opt61 still compiled `-DSTATIC_SWIGLU_COARSE=5`. opt61's ~6.00 ms was noise; actual coarse=2 on H100 remains untested (use `SWIGLU_COARSE=2` with run script).
- opt62 (opt57 + moe-sched `02_swiglu_w2_tail_tiles.patch` source + env `DSV41_SWIGLU_COARSE_TAIL_TILES=132`; actual compile `STATIC_SWIGLU_COARSE=5` + `SWIGLU_COARSE_TAIL_TILES=132`; fresh cache r58): bit-exact gates pass; profile mean **5.9416 ms** (−71.5 us vs opt57), median **5.9393 ms**, 737.5 tok/s, per-block log 5.95 ms. Repeat opt62b cached: mean **5.9417 ms** / median 5.9367 / 737.7 tok/s, spec identical. Tail-tiles fine-claim tail alone is a strong repeatable win. **New best config.**
- Source patch sched02 (env-gated default 0) committed/pushed as a62740c (commit message erroneously says coarse=2; actual effective env is tail=132 with default coarse=5).

### Round 10d: opt63 e8m0 scale compression bit-exact but negative (reverted; best remains opt62)

- opt63 (opt62 + moe-scale-next `01_hop_moe_wscale_lut8.patch`, env `DSV41_HOP_MOE_WSCALE=1`, fresh cache r59): compiled/ran, bit-exact full gates passed (spec_blocks/output_ids True, 8425 dumps identical), but profile mean **5.9785 ms** / median 5.9781 / 732.8 tok/s (+37 us vs opt62 5.9416). The 272-B LUT8+4bit scale records save ~106 MB/block HBM but PRMT decode/LDS overhead outweigh on H100. Reverted; keep opt62.

### Round 10e: opt64 tail=264 neutral; opt65/65b graph conditional SWITCH neutral (bit-exact)

- opt64 (`DSV41_SWIGLU_COARSE_TAIL_TILES=264`, fresh cache r60): bit-exact full gates pass, profile mean 5.9406 / median 5.9419 / 737.4 tok/s — same as tail=132 (5.9416/5.9417) within noise; keep tail=132 (slightly better median/lower entry overhead).
- opt65/opt65b (opt62 + graph-next `01_postn_conditional_switch_fix.diff`, env `DSV41_POSTN_DEV=1`): wrapper built successfully (`[postn] wrapper ready: conditional SWITCH over 6 per-n post graphs (cuGraphAddNode_v2, pin=verify-tables)`) and remained bit-exact (spec + 8425 dumps), but perf neutral: opt65 mean 5.9642 / median 5.9300; opt65b cached mean 5.9476 / median 5.9412 vs opt62 5.9416/5.9417 (~+6 us mean, −3 us median, noise). Reverted (no measurable gain; avoid extra host complexity).

### Round 10f: fuse-next outline standalone negative; fused on H100 blocked (tpshard plan mismatch / dynamic smem limit)

- opt66 (opt62 + fuse-next `fuse_next_spill_free.patch`, standalone FUSE=0, env `DSV41_TASK_OUTLINE=1 DSV41_SW_OUTLINE=1 DSV41_GT_SHARED=1 DSV41_I1_SPILLS=1`, fresh cache r61): compiled/bit-exact (spec + dumps same), but profile mean **6.0877 ms** / median 6.0868 / 720.1 tok/s → **+146 us regression** vs opt62 5.9416. Outline call/ABI overhead exceeds spill savings on standalone. Reverted.
- opt67 (FUSE=1 + outline flags + TP_SHARD=all, `DSV41_FUSE_ALLOW_LEGACY_KV=1`, fresh cache r62): failed at plan validation: `ValueError: GPU 1 SM 50: the plan lists task (0,0,0) of node 43, which is not a task of this GPU` — StaticFusedLayer reads only `schedule_gpu0.json` and replicates per_sm to all TP ranks; incompatible with per-GPU `parts_split_over_gpus` tpshard schedules. Not fixed.
- opt68 (FUSE=1 + outline flags, TP_SHARD removed, fresh cache r63): compiled fused layers but failed at load: `cudaFuncSetAttribute(layer_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(STATIC_SMEM_BYTES)) invalid argument` — fused kernel dynamic smem at H100 opt-in limit; fused path not viable on H100 without smem reduction. Reverted fuse-next patch; tree back to a62740c opt62.

### Round 10g: opt69 proper `SWIGLU_COARSE=2` + tail=132 negative (best remains opt62)

- opt69 (`SWIGLU_COARSE=2` now actually applied via run-script env, verified compile log 15x `-DSTATIC_SWIGLU_COARSE=2` + 5x `SWIGLU_COARSE_TAIL_TILES=132`, fresh cache r64): bit-exact full gates pass, but mean 5.9589 / median 5.9639 / 735.6 tok/s vs opt62 (coarse=5 + tail=132) 5.9416 / 5.9393 / 737.5. Keep coarse=5 default + tail=132.
- opt70 (`DSV41_MOE_MEGA_SHARED_FOLD=1` target T6 shared fold, fresh cache r65): emitted 228 tokens / spec same, but intermediate dump set differs (shared fold removes hs_q node) and perf mean 5.9680 / median 5.9442 / 734.4 tok/s, no gain vs opt62; keep MEGA_SHARED_FOLD=0.

## 2026-12-19 session wrap-up (pause for the night; resume 2026-12-20)

- **Best accepted config: opt62** — repo remote `/home/zhiyuan.xu/mirage`, branch `ds41_mega_h100`, code commit `a62740c`, FINDINGS commit `b372432` (plus this wrap-up commit). Profile 24-block **mean 5.9416 ms / median 5.9393 ms / 737.5 tok/s**; repeat opt62b mean 5.9417 / median 5.9367 / 737.7. Bit-exact gates passed: `spec_blocks.json`, `spec_output_ids.json` (228 emitted), 8425 dump md5 identical to opt57/opt53. Best run dirs: `/home/zhiyuan.xu/h100run/runs/e2e40_opt62.ctKotp`, `e2e40_opt62b.UN5pZs`; fresh cache `static_cache_r58`.
- **Exact opt62 env** (run_perf_h100.sh; fresh cache r58):
  `TAG=opt62 SPEC=48 WARM=4 REPS=1 PROFILE=1 PROFILE_START=8 PROFILE_BLOCKS=24 JOBS=32 HT=4 INDEXER_CHUNKS=19 CMP_SPLIT64=1 DSV41_SWIGLU_COARSE_TAIL_TILES=132 MIRAGE_STATIC_BUILD_CACHE=/home/zhiyuan.xu/h100run/static_cache_r58 DSV41_FP8_ROWS64_NAMES=wq_b_part,wkv_part,wo_a_part DSV41_TP_SHARD=all DSV41_HOP_MOE_WPACK64=1 DSV41_MOE_PREFETCH_FRONT=1 DSV41_PDL_ORDER=1 DSV41_DEFER_PDL_GT_SAFE=1 DSV41_I1_SPILLS=1 DSV41_DEFER_PDL_WAIT=1 DSV41_STATIC_PREFETCH_MB=12 DSV41_STATIC_PREFETCH_LATE=1 DSV41_TAIL_TABLES_L2=0 DSV41_SPEC_MARKOV_BF16=1 DSV41_SPEC_MARKOV_PINGPONG=1 DSV41_MARKOV_TCACHE=1 DSV41_SPEC_MARKOV_SLOG=0 DSV41_DRAFT_KV_WRITER_FUSED=1 DSV41_DRAFT_KV_PLANE=1 DSV41_DRAFT_WOA_16X2=1 DSV41_RESET_MERGE_FILL=1 DSV41_TAIL_ENG_PACK=2 DSV41_PRECAPTURE_POSTVERIFY=1 DSV41_SPEC_SKIP_DRAFT_WAIT=1 DSV41_SPEC_DRAFT_SMALL_GRID=1 DSV41_HEAD_SEND=132 DSV41_RESET_TRIM=1 DSV41_RESET_ACTIVE_SET=1 DSV41_RESET_WAIT_LATE=1 DSV41_RESET_FILL_GRID=264 DSV41_AFTER_TAIL_GRAPH=1 DSV41_SPEC_TAIL_FUSED=1 DSV41_PROJ_FP8_WS=1 DSV41_DRAFT_KV_WRITER_SMS=26 DSV41_PV_WRITERS_PARALLEL=1 DSV41_POST_TABLES_SIDE=1 DSV41_HEAD_SIDE_STREAM=1 DSV41_DRAFT_HEAD_FP8=1 DSV41_HOP_WPACK=1 DSV41_HOP_MOE_TRIM=1 DSV41_HC_FN64=0 DSV41_AFTER_TAIL_SIDE=1 DSV41_HEAD_COPY_IN_GRAPH=1 DSV41_TAIL_FUSED_V3=1 DSV41_ATTN_SPREAD_AFTER=0 DSV41_EG_PLACE=front DSV41_MOE_MEGA_SHARED_FOLD=0 DSV41_WOB_EPI_PUBLISH=0`
  (Note: `SWIGLU_COARSE` run-script env remains default 5; `DSV41_SWIGLU_COARSE` is ignored by run script.)
- **Profiling artifacts:** `/home/zhiyuan.xu/h100run/nsys_opt62nsys.nsys-rep` (1.1 MB) and `.sqlite` (read-only analysis): layer_kernel 96.3% of GPU time, target_verify NVTX median 5.788 ms; auxiliary kernels total <4%.
- **Reverted/negative paths:** opt58 draft direct-bf16 bundle (+27 us), opt59/59b target ready-send (+610 us) and R2 topk pre-wait (+28 us), opt60/60b acc8 swizzle (+17–24 us), opt63 e8m0 scale LUT8 (+37 us), opt65/65b graph conditional SWITCH (neutral, bit-exact), opt66 outline standalone (+146 us), opt67 fused+TP_SHARD plan mismatch, opt68 fused dynamic smem > H100 limit, opt69 coarse=2+tail132 (+17 us), opt70 target shared fold (no gain).
- **Open background agents launched 23:22–23:25** (read-only remote, local artifacts under `/Users/saboxu/Downloads/ds41_headwork/agents/`):
  - `w13-claim-next` — W13 claim granularity / split32 rebase (has verify_split_layout.py, sim_static.py)
  - `moe-sched-next` — MoE layer_kernel scheduling after tail132 (artifacts analyze_nsys/analyze_draft scripts)
  - `attn-next` — target attention layer_kernel next ideas (has nsys sqlite copy + opt62 rank0)
  - `draft-next` — isolate/fix opt56 draft divergence (topk_ne128 vs w2_adaptive_claim) + draft scheduling
  - `struct-next` — structural optimization (QKV sim/edit scripts; FUSE smem / TP shard ideas)
  Next session: collect their patches/memos, apply on clean a62740c, fresh cache, run 48-block bit-exact + repeat A/B; keep only repeatable wins; then final 80-block non-audit/strict80 audit validation of the accepted best.
- **Post-pause agent deliverable (struct-next):** `agents/struct-next/patches/struct_next_tp_qkv_shard.patch` — extends existing TP8 sharding from `hc_mix` to replicated `wq_a` + `wkv` GEMMs (`DSV41_TP_SHARD_QKV=1`, default off, bit-exact exchange/gather design; wq_a 40→5 tasks/rank, wkv 16→2 tasks/rank, ~49 tasks/rank/layer removed; estimated ~150–450 us/block). Base checked against remote current files; local `git apply --check`/`py_compile`/simulation done; NOT yet compiled or benchmarked on GPU. TODO next session: dry-run/apply on clean a62740c, fresh cache, verify compile static_asserts + reset-active whitelist, run 48-block bit-exact gates (spec + 8425 dumps), repeat A/B vs opt62.
- **Post-pause agent deliverable (w13-claim-next):** `agents/w13-claim-next/patches/01_w13_split32_rebased.patch` (default off `DSV41_SWIGLU_W13_SPLIT32=1|2`, optional `_STATIC=1`; rebases/fixes old W13 split32 for current opt62 epilogue + WPACK64; layout proof `verify_split_layout.py` passed; estimated ~−0.04..−0.24 ms/block in active u regimes, extra scales +3.4%). NOT yet compiled/GPU tested. Also identifies opt56 draft bug root cause: old `moe-gemm/02_w2_adaptive_claim.patch` chooses adaptive `CB` values (e.g. 7–11) that do not divide `OT2=40`, so multi-tile W2 entries cross expert/slot boundaries while loader keeps first tile's slot/ex/ot0 → draft drift.
- **Post-pause agent deliverable (attn-next):** `agents/attn-next/patch/01_pdl_prefill_first.patch` on `python/mirage/mpk/static_schedule.py` (env `DSV41_PDL_PREFILL_FIRST=1|attn`, default off; reorders SM lists so `pdl_prewait_safe` weight-prefill tasks dispatch first in PDL window; bit-exact permutation; expected order tens of us/block). Notes in `agents/attn-next/patch/CONFIG_AND_PATCH_NOTES.txt` also flag: per-GPU HEFT restore for TP_SHARD, rows64 optional hooks, SA_QCNT rebase, SA_KW16, env arms (`STATIC_POLL_ADAPTIVE=1`, `ATTN_SPREAD_AFTER=1`, prefetch MB=10/11/12). NOT yet GPU tested.
- **Post-pause agent deliverable (moe-sched-next):** `agents/moe-sched-next/patches/01_draft_moe_claim_tuning.patch` (env `DSV41_SWIGLU_COARSE_DRAFT=N` / `DSV41_SWIGLU_COARSE_TAIL_TILES_DRAFT=N`, T==5 draft-only; defaults reproduce opt62; expected 0–10 us/block) + notes `findings.txt` (nsys verify 40-layer span median 5354 us; draft stages ~60/60/108 us, cross-rank skew 109-125 vs 77-82 us; recommends env A/B `SWIGLU_COARSE=4` + tail=132 target). NOT yet GPU tested.
- **Post-pause agent deliverable (draft-next):** patches under `agents/draft-next/patches/`:
  - `01_draft_topk_ne128_rebased.patch` (bit-exact rebased draft topk, env `DSV41_DRAFT_TOPK_NE128=1`)
  - `02_w2_adaptive_claim_fixed.patch` (fixed per-slot adaptive W2 claim, env `DSV41_SWIGLU_ADAPTIVE_CLAIM=1`; exact opt56 bug was entries crossing expert slots when adaptive CB does not divide OT2=40; fix uses per-slot claims and is bit-exact)
  - `03_driver_env_gates.patch`; combined `all_opt56_fix.patch`
  - `04_draft_head_xq_y.patch` (env `DSV41_DRAFT_HEAD_XQ_Y=2/5/10`, bit-exact split of draft moe2 head hx_q act_quant columns, expected 0..−2 us/block)
  - NOTES.md with fresh env-only bit-exact recommendations: `DSV41_MOE_GATE_ROWS=64` (draft gate 128→64 rows, −2..−5 us/block), `DSV41_HC_MIX_GRID=2:32:1` (0..−12 us/block), `DSV41_MOE_XQ_Y=2`; draft nsys timeline: writer 14.9us + reset 1.9us; 6-stage chain ~390us (attn 59-70, moe0 76-83, attn1 68, moe1 78-80, attn2 68, moe2 125-126); markov 6us cache hits / 28-40us misses; pv_tail 9-12us.
  - NOT yet GPU tested; next session apply combined/test fixes first.

## 2026-12-20 round 11: opt71/72 negative; **opt73 W13 split32 NEW BEST 5.9081 ms / 742.0 tok/s**

- opt71 (opt62 + struct-next `struct_next_tp_qkv_shard.patch`, `DSV41_TP_SHARD_QKV=1`, fresh r66): bit-exact (spec + 8425 dumps same), but **mean 7.1044 / median 7.1008 ms / 617.4 tok/s** (+1.16 ms regression) — cross-rank gather/poll waits dominate; reverted.
- opt72 (opt62 + attn-next `01_pdl_prefill_first.patch`, `DSV41_PDL_PREFILL_FIRST=1`, fresh r67): bit-exact, but mean 6.0825 / median 6.0835 / 720.7 tok/s (+141 us); reverted.
- **opt73 ACCEPTED (NEW BEST)**: opt62 + w13-claim-next `01_w13_split32_rebased.patch` + env `DSV41_SWIGLU_W13_SPLIT32=1` (fresh cache r68): bit-exact full gates passed (`spec_blocks`/`spec_output_ids` True, 8425 dump md5 identical).
  - opt73: mean **5.9173 ms** / median **5.8862 ms** / **740.6 tok/s** (per-block log 5.92)
  - repeat opt73b cached: mean **5.9081 ms** / median **5.8924 ms** / **742.0 tok/s**
  - vs opt62 mean 5.9416 / median 5.9393 / 737.5: ~−24..−33 us mean, ~−47..−53 us median, +3..5 tok/s.
  - Commit code+FINDINGS next.

### Round 11 addendum: opt74 new best (5.8977 ms mean / 743.3 tok/s); opt75 HC_MIX_GRID negative

- **opt74** (opt73 + env `DSV41_MOE_GATE_ROWS=64 DSV41_MOE_XQ_Y=2`, fresh cache r69): bit-exact full gates pass (spec/dumps identical), profile **mean 5.8977 / median 5.8973 ms / 743.3 tok/s**; vs opt73b (5.9081 / 5.8924 / 742.0) mean −10.4 us (median +4.9 us noise); vs opt62 5.9416/737.5 mean −43.9 us, +5.8 tok/s. Current fastest config (env-only on 9beefc9).
- opt75 (opt74 + `DSV41_HC_MIX_GRID=2:32:1`): spec identical, but mean 5.9233 / median 5.9209 ms / 739.6 tok/s (+25.6 us vs opt74) → reject HC_MIX_GRID. Keep opt74 env.

### Round 11b: opt76 negative; opt77/77b SWIGLU_COARSE=4 neutral-small; opt78/79 poll/adaptive negative

- opt76 (opt73 + draft-next `all_opt56_fix.patch`, env `DSV41_DRAFT_TOPK_NE128=1 DSV41_SWIGLU_ADAPTIVE_CLAIM=1`, fixed provider hunk on opt73 dsv41_static_layer; fresh r71): bit-exact (spec + 8425 dumps) BUT mean **5.9624 / median 5.9688 ms / 735.2 tok/s** (+65 us vs opt74) — adaptive per-slot W2 claims supersede tail-tiles and are slower; reverted patch.
- opt77 (`SWIGLU_COARSE=4` via run-script env + opt74 config, fresh r72): bit-exact, mean **5.8954 / median 5.8804 ms / 743.4 tok/s**; repeat opt77b cached: mean 5.8982 / median 5.8901 / 743.1 tok/s. Essentially tied with opt74 (5.8977/5.8973); keep as env option, no code change.
- opt78/78b: `DSV41_ATTN_SPREAD_AFTER=1` + `EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSTATIC_POLL_ADAPTIVE=1"` (initial opt78 failed compile because EXTRA overrides default SA_SHARED_RING/KVP flags; fixed in 78b): bit-exact but mean **6.1445 / median 6.1337 ms / 713.4 tok/s** (+247 us), rejected.
- opt79 (`STATIC_POLL_ADAPTIVE=1` alone with correct EXTRA, fresh r75): bit-exact, mean 5.9044 / median 5.9014 / 742.4 tok/s (slightly slower than opt74/77), reject.
- Note: run script unconditionally sets `DSV41_MOE_XQ_Y=1` after env, so opt74's `DSV41_MOE_XQ_Y=2` was ignored; opt74 gain likely from `DSV41_MOE_GATE_ROWS=64` (draft gate 128→64 rows).

### Round 11c: opt80 draft-claim tuning and opt81 draft-head xq_y negative; final best config

- opt80 (opt74 + moe-sched-next `01_draft_moe_claim_tuning.patch` + `DSV41_SWIGLU_COARSE_DRAFT=4`, fresh r76): bit-exact, mean 5.9099 / median 5.8951 ms / 741.3 tok/s; slightly slower than opt74/77; reverted patch.
- opt81 (opt74 + draft-next `04_draft_head_xq_y.patch` + `DSV41_DRAFT_HEAD_XQ_Y=2`, fresh r77): bit-exact, mean 5.9159 / median 5.9067 ms / 741.0 tok/s; slower; reverted patch.
- **Current best config: opt77** (code commit `9beefc9` W13 split32 + env `DSV41_SWIGLU_COARSE_TAIL_TILES=132 DSV41_SWIGLU_W13_SPLIT32=1 DSV41_MOE_GATE_ROWS=64 SWIGLU_COARSE=4`; run-script `SWIGLU_COARSE=4`): opt77 mean 5.8954 / median 5.8804 ms / 743.4 tok/s, repeat opt77b mean 5.8982 / median 5.8901 / 743.1 tok/s; opt74 (coarse=5 default) comparable 5.8977 / 5.8973. Best code tree clean at 9beefc9.

### Round 11d: opt77 80-block non-audit validation pass

- opt77_s80 (opt77 env, SPEC=80 WARM=4, cached r72): emitted exactly **354 tokens** (same golden count/prefix), per-block log 5.92 ms; 80-block non-audit gate passed. Strict80 audit not yet rerun on final config.
- 10 new agents launched 2026-12-20 (verify: vfy-attn10, vfy-moe10, vfy-sched10, vfy-host10; draft: drf-sched10, drf-head10, drf-kv10, drf-edge10; connections: conn-d2v10, conn-v2d10), read-only remote, local artifacts under agents/<name>/.

## 2026-12-20 round 12: 10-agent wave results; opt95 direct argmax NEW BEST 5.8859 ms / 744.5 tok/s

- opt82 (vfy-attn10 SA_QCNT=1): bit-exact but 5.9585/5.9571 ms, +63 us, reject.
- opt83 (SA_KW16=1): 5.8921/5.8890, neutral (~3 us mean, median worse), not committed.
- opt84 (SA_KW16 + rows64 wq_a_part/iwq_b_part): 5.9521/5.9517, +57 us, reject.
- opt85 (vfy-sched10 per-GPU HEFT patch + DSV41_SCHED_HEFT=1): 6.2101/6.1792, +315 us, reject.
- opt86 (DSV41_TAIL_PIPE=1 env-only): 5.9176/5.9160, +22 us, reject.
- opt87 (vfy-moe10 missing tmap prefetch patch): 5.9053/5.9091, +10 us, reject.
- opt88 (drf-edge10 tail+verify merge patch): merged graph captures + PDL edge; emitted 228, bit-exact but elapsed 143.25 vs 142.59 ms (median 5.8910), negative; reject.
- opt89 (drf-head10 head prefetch 32MB + MARKOV_NBUF=3 + HIT_VEC=1): 5.8927/5.8796, ~neutral/small; not isolated/committed.
- opt90 (vfy-host10 DIRECT_ARGMAX + TAIL_SINGLESTREAM): 5.8961/5.8962, neutral; tail singlestream likely offsets argmax.
- opt91 (conn-d2v10 Markov anchor precompute): 5.9252/5.9016, +29 us, reject.
- opt92 (drf-kv10 writer reset early + rows64 + inline): 5.9040/5.9030, +9 us, reject.
- opt93 (vfy-moe10 W2 D1 overlap): 5.9844/5.9798, +89 us, reject.
- opt94 (env-only TAIL_TABLES_L2=1 + MARKOV_L2_PIN_MB=52 + TAIL_ENG_PACK=4): 5.8927/5.8929, ~neutral.
- **opt95 ACCEPTED (NEW BEST)**: opt77 + vfy-host10 `verify_host_edges.patch` + env `DSV41_DIRECT_ARGMAX=1` (mapped-pinned argmax ids, drops 24B D2H; bit-exact):
  - opt95: mean **5.8859** / median **5.8689** ms / **744.5 tok/s**
  - repeat opt95b cached: mean **5.8859** / median **5.8786** ms / **744.5 tok/s**
  - vs opt77 5.8954/5.8804/743.4: mean −9.5 us, median −2..12 us, +1.1 tok/s; bit-exact (spec + 8425 dumps identical). Commit patch next.

### Round 12 addendum: opt96-99 — **opt99/99b STATIC_PREFETCH_MB=10 NEW BEST 5.842 ms mean / 750.1 tok/s**

- opt96 (opt95 + POST_EARLY_LAUNCH=1 SKIP_E3_EV=1): 5.8934/5.8902 ms, slower, reject.
- opt97 (opt95 + POST_PIN_PRECOPY=1): 5.8841/5.8795 ms, ~neutral tiny, not added.
- opt98b/98c (opt95 + drf-sched10 draft patches + WQB_NO_WAFTER=1 + DRAFT_HEAD_PREFETCH_MB=8): 5.8770/5.8785 and 5.8893/5.8709 ms; ~neutral vs opt95, not committed.
- **opt99/99b ACCEPTED (NEW BEST)**: opt95 + env `DSV41_STATIC_PREFETCH_MB=10` (with LATE=1; fresh cache r88). Under TP_SHARD each GPU owns only 1/8 of hc_fn_w, so dropping the 1.97MB hc_fn_w prefetch range removes dead prefetch/L2 pollution while keeping full wo_a/wo_b.
  - opt99: mean **5.8481** / median **5.8368** ms / **749.5 tok/s**
  - repeat opt99b cached: mean **5.8419** / median **5.8376** ms / **750.1 tok/s**
  - bit-exact full gates pass (spec + 8425 dumps identical)
  - vs opt95 (5.8859/744.5): mean −37.8..−44.0 us, +5.6 tok/s; vs opt62 (5.9416/737.5): mean ~−100 us, +12.6 tok/s.

### Round 12 addendum 2: opt100/101 negative/neutral; final best opt99 config

- opt100 (opt99 + `DSV41_MOE_STATIC_FLAGS="-DSUM_STORE_PREPOLL=1"`, fresh r89): bit-exact, mean 5.8572 / median 5.8482 ms / 748.2 tok/s; slower than opt99, reject.
- opt101 (opt99 + drf-sched10 `03_draft_prefetch.patch`, `DSV41_DRAFT_ATTN_PREFETCH_WKV=1`, fresh r90): bit-exact, mean 5.8450 / median 5.8365 / 749.8 tok/s; tied with opt99 within noise, patch reverted.
- **Final best config: opt99/99b = code `0ac314a` + env `DSV41_DIRECT_ARGMAX=1 DSV41_STATIC_PREFETCH_MB=10`** (plus opt77 env: `SWIGLU_COARSE=4 DSV41_SWIGLU_COARSE_TAIL_TILES=132 DSV41_SWIGLU_W13_SPLIT32=1 DSV41_MOE_GATE_ROWS=64`), profile mean 5.8419–5.8481 ms / median 5.8368–5.8376 ms / 749.5–750.1 tok/s, bit-exact full gates + 80-block non-audit passed (opt77_s80). Code tree clean at 0ac314a.

- opt99_s80 (final opt99 env, SPEC=80 WARM=4 cached r88): emitted exactly **354 tokens** with long-sequence prefix matching opt62/opt77; per-block log **5.87 ms**; 80-block non-audit validation passed. Strict80 audit not rerun on final config yet.

## 2026-12-20/21 round 13: opt112/112b W13 SPLIT32=2 forced — BIG WIN mean 5.636 ms / 777.7 tok/s

- Negative follow-ups (all reverted/not committed, bit-exact unless noted):
  - opt104 MoE hc_mix TP8 shard (`DSV41_TP_SHARD_MOE=1`): 5.8801/5.8607 ms (+32-38us).
  - opt105/105b verify spin-wait + post hot-launch / spin-wait alone: 5.8517 / 5.8618 ms.
  - opt106 `INDEXER_CHUNKS=10`: attn20 dynamic smem static_assert compile fail.
  - opt107 attn-deep10 candidate-mask-aware indexer_topk (after fixing CANDI static_assert slot/IT_CSRC_SPLIT compile guards): bit-exact but 5.8630/5.8691 ms.
  - opt108 moe-deep10 MoE router gate TP8 shard (`DSV41_MOE_GATE_SHARD=1`, after constexpr exchange_offset fix): bit-exact but 5.9576/5.9599 ms.
  - opt109 drf-fuse10 tail-verify default-edge merge: bit-exact but median 5.8669, elapsed 142.1ms (~+33us), first block timing artifact.
  - opt110 host-next10 reset split late: hung at block 2 (killed), reverted.
  - opt111 drf-head-next10 isolated direct-bf16: bit-exact but 5.8732/5.8716 ms.
- **opt112 / opt112b ACCEPTED — NEW BEST**: opt99 config with `DSV41_SWIGLU_W13_SPLIT32=2` (force split32 for all layers/draft) instead of adaptive `=1`:
  - opt112: mean **5.6370** / median **5.6381** ms / **777.3 tok/s**, elapsed 0.1364s
  - repeat opt112b cached (r98): mean **5.6339** / median **5.6380** ms / **777.7 tok/s**, elapsed 0.1363s
  - bit-exact full gates pass: spec_blocks/output_ids True, 8425 dump md5 identical.
  - vs opt99 (5.8419-5.8481 ms / 750.1 tok/s): **mean −205..−214 us, +27 tok/s**; vs opt62 (5.9416/737.5): **−308 us, +40 tok/s**.
  - Why: adaptive predicate (u<=14 or u>=27) left real target/draft MoE layers in the 15..26 band unsplit; forcing split32 all layers balances W13 work/claims.
  - Best code remains clean 0ac314a + env: SWIGLU_COARSE=4, W13_SPLIT32=2, tail=132, MOE_GATE_ROWS=64, DIRECT_ARGMAX=1, STATIC_PREFETCH_MB=10 (+ base opt62 env).

### Round 13 addendum: opt113-115 around opt112

- opt113 (`SWIGLU_COARSE=5` with W13_SPLIT32=2, fresh r99): bit-exact, mean 5.6688 / median 5.6784 ms / 772.9 tok/s; worse than coarse4 opt112, keep coarse=4.
- opt114 (w13-next10 patches 01+02 + `DSV41_SWIGLU_W13_EPI_SPLIT=1`, fresh r100): bit-exact, mean 5.6322 / median 5.6391 / 778.0 tok/s; tied with opt112 (noise), patch reverted.
- opt115 (`DSV41_SWIGLU_COARSE_TAIL_TILES=264` with SPLIT32=2, fresh r101): bit-exact, mean 5.6342 / median 5.6419 / 777.8 tok/s; tied/neutral, keep tail=132.
- **Final best remains opt112/112b**: code 0ac314a + env `DSV41_SWIGLU_W13_SPLIT32=2` (plus SWIGLU_COARSE=4, tail=132, MOE_GATE_ROWS=64, DIRECT_ARGMAX=1, STATIC_PREFETCH_MB=10): mean 5.6339–5.6370 / median 5.6380–5.6381 ms / 777.3–777.7 tok/s, bit-exact.

### Round 13 addendum 2: opt116 attention after-placement rebalance small win

- Implemented `python/mirage/mpk/plan_rebalance.py` (adapted from verify-scheduling rebalance_schedule.py, using compiler.concurrent_groups for SM-distinct constraints) and compiler hook env `DSV41_STATIC_PLAN_REBALANCE=after` (cluster_size==1 attention layers).
- opt116 (opt112 config + `DSV41_STATIC_PLAN_REBALANCE=after`, fresh cache r102): bit-exact (spec + 8425 dumps), mean **5.6292** / median **5.6331** / 778.0 tok/s; repeat opt116b cached: mean **5.6326** / median **5.6341** / 777.9 tok/s. Small repeatable improvement (~3–5 us vs opt112b 5.6339/5.6380); keep (env default off, no effect unless enabled).

- opt116_s80 (opt116 final config, SPEC=80 WARM=4 cached r102): emitted exactly **354 tokens** with matching long prefix; per-block log **5.65 ms**; 80-block non-audit validation passed.

### Round 13 addendum 3: opt117 negative; opt118 noise; **opt119/119b NEW BEST 5.610 ms / 780.5 tok/s**

- opt117 (`DSV41_MARKOV_JACOBI=1`): bit-exact but mean 5.7799 / median 5.8108 ms / 757.4 tok/s; reject.
- opt118 (`EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_FP4_RAW_PIPE=1"`, fresh r103): first run 5.6159/5.6182 / 780.1 tok/s, but repeat opt118b 5.6383/5.6318 / 777.1; not reproducible, not adopted.
- **opt119/119b ACCEPTED (NEW BEST)**: opt116 config + `EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1"` (drops sparse window/compressed L2 prefetch hints; fresh cache r104):
  - opt119: mean **5.6177** / median **5.6275** ms / **780.2 tok/s**
  - repeat opt119b cached: mean **5.6101** / median **5.6127** ms / **780.5 tok/s**, elapsed 0.1358s
  - bit-exact full gates pass (spec + 8425 dumps identical)
  - vs opt116 (5.6292–5.6326 / 778.0): mean −12..−22 us, +2.5 tok/s; vs opt62 (5.9416/737.5): −331 us, +43 tok/s.

### Round 13 addendum 4: opt120/121 and opt119 80-block validation

- opt120 (w13-next10 patch01 + `DSV41_SWIGLU_W13_SPLIT32_STATIC=2` with opt119 config, fresh r105): bit-exact but mean 5.6456 / median 5.6527 / 776.1 tok/s; static strided W13 assignment worse than ticket; patch reverted.
- opt121 (opt119 + `DSV41_MARKOV_TCACHE_SLOTS=1024 DSV41_TAIL_ENG_PACK=4`, cached r104): bit-exact, mean 5.6120 / median 5.6193 / 780.7 tok/s; tied with opt119 (noise), not adopted.
- opt119_s80 (final opt119 config, SPEC=80 cached r104): emitted **354 tokens**, per-block log **5.63 ms**; 80-block non-audit validation passed.
- Final best remains **opt119/119b**: mean 5.6101–5.6177 / median 5.6127–5.6275 ms / 780.2–780.5 tok/s, bit-exact.

## 2026-12-21 round 14: opt122 fused-act prefetch disable + opt123 PRMT GPR constants — NEW BEST 5.5951 ms / 783.0 tok/s

- Applied attn-pf-next13 `01_gemm_fp8_fused_act_prefetch_controls.patch`: env `EXTRA` adds `-DFP8_FUSED_ACT_PF=0` (disables redundant fused wo_b pre-touch/per-unit prefetch loops; bit-exact).
- opt122: bit-exact, mean 5.6075 / median 5.6059 / 781.1 tok/s; repeat opt122b cached: mean 5.5997 / median 5.6076 / 782.3 tok/s.
- Applied sass-next13 `01-prmt-const-force-gpr.patch` (sparse_attn/indexer_score PRMT table constants forced into GPRs via opaque tid>>31 zero, bit-exact).
- **opt123/123b ACCEPTED (NEW BEST)**:
  - opt123: bit-exact, mean **5.5965** / median 5.6030 ms / 782.9 tok/s
  - repeat opt123b cached: mean **5.5951** / median **5.6002** ms / **783.0 tok/s**, elapsed 0.1354s
  - spec/output_ids/8425 dumps identical.
  - vs opt119 (5.6101–5.6177 / 780.5): mean ~−15..−22 us, +2.5 tok/s; vs opt62 (5.9416/737.5): −346 us, +45.5 tok/s.

### Round 14 addendum: agent follow-ups opt124-130; best remains opt123/123b

- opt124/disk-full: freed ~250GB by deleting old run dumps (kept opt119b/opt123b only).
- opt125 (vfy-moe-next13 W2 late-slot fine claims, fresh r108): bit-exact but mean 5.6331 / median 5.6380 / 777.9 tok/s; worse; reverted.
- opt126/126b (force-audit draft attention rows64, fresh r109): bit-exact, opt126 mean 5.5897 / opt126b mean 5.5952 (median 5.5990/5.5969) / 783.8/783.1 tok/s; tied with opt123 within noise; patch reverted (not adopted).
- opt127 (drf-head-next13 MARKOV_HIT_PIPE=1 + DRAFT_HEAD_BF16_LOGITS=1, fresh r110): bit-exact but mean 5.6231 / median 5.6159 / 779.2 tok/s; negative; reverted.
- opt128/128b (vfy-sched-next13 calibrated rebalance `DSV41_STATIC_PLAN_REBALANCE=cal`, fresh r111): bit-exact; opt128 mean 5.5888 / median 5.5924; repeat opt128b mean 5.6132 / median 5.6033; inconsistent/neutral; kept legacy `after`.
- opt129 (conn-v2d-next13 fused tables/commit + pos-from-verify, cache r107): bit-exact but mean 5.6068 / median 5.6089 / 781.4 tok/s; negative; reverted.
- opt130 (conn-d2v-next13 TAIL_STREAM_UNIFY=1 + TAIL_SINGLESTREAM=1, cache r107): bit-exact but mean 5.6107 / median 5.6010 / 780.8 tok/s; negative; reverted.
- **Final best remains opt123/123b**: code 925c333 + env SWIGLU_COARSE=4, W13_SPLIT32=2, tail=132, MOE_GATE_ROWS=64, DIRECT_ARGMAX=1, STATIC_PREFETCH_MB=10, PLAN_REBALANCE=after, EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0"; mean 5.5951–5.5965 ms / median 5.6002–5.6030 / 783.0 tok/s, bit-exact.
- New indexer-spec-next agent launched to investigate adjacent-token indexer topk similarity + exact speculative threshold fast path with fallback.

### Indexer topk adjacent-token speculative fast path (indexer-spec-next) — not viable

- Analyzed opt123 H100 indexer_topk: KTOP=512, CAP=14336/28416, two 8-bit radix select passes + compact; B300 layer20 own time ~23us (fill 4.7 + select 2.05+6.64 + compact 3.1 + emit 6.35); earlier topk reductions (opt45b restricted, opt107 candidate-mask skip, IT_FILL_HIST/IT_COMPACT_FAST/IT_MASK) were negative on H100.
- Exact threshold validation (`gt(prev_tk) < k <= gt+prev_eq`, fallback to full select on miss) is bit-exact; break-even requires ~26% hit. Simulation with adjacent-token bf16 score perturbation: hit 58% at alpha=0.005 std, 39% at 0.02, 23% at 0.1, ~0% at 0.5; exact prev-set reuse validation ~0 by alpha<=0.01 due ties. Dump data only has row0 valid so real adjacent-token scores unavailable; hidden-state turnover suggests hit rate low.
- Expected net negative on H100 (hit saves ~8.7us own on layer20, miss adds ~3.1us; exposure ~2/3), plus code/register risk. No patch recommended; direction skipped.

## 2026-12-21 round 15: opt131 GT late prefetch off + opt132 FP8 late prefetch off — NEW BEST 5.512 ms / 796 tok/s

- opt131 (opt123 config + `-DGT_LATE_PREFETCH=0` in EXTRA, fresh r112): bit-exact, mean 5.5608 / median 5.5593 / 787.7 tok/s; repeat opt131b cached: mean 5.5550 / median 5.5629 / 788.7 tok/s; spec + dumps identical; disabling gemm_tile late weight prefetch (duplicated static L2 prefetch) gave ~-35..-40 us.
- Applied attn-pf-next13 `02_gemm_fp8_weight_prefetch_controls.patch` (`FP8_WEIGHT_L2_PREFETCH`/`FP8_PREFETCH_HINT_FIRST`).
- **opt132/132b ACCEPTED (NEW BEST)**: opt131 config + `-DFP8_WEIGHT_L2_PREFETCH=0` in EXTRA (fresh r113):
  - opt132: bit-exact, mean **5.5018** / median **5.5103** ms / **796.1 tok/s**, elapsed 0.1331s
  - repeat opt132b cached: mean **5.5215** / median **5.5099** ms / **793.6 tok/s**, elapsed 0.1336s
  - spec/output_ids/8425 dumps identical
  - vs opt123 (5.5951–5.5965 / 783.0): mean ~−80..−90 us, +12 tok/s; vs opt62 (5.9416/737.5): −430 us, +56 tok/s.
- Current best EXTRA: `-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0 -DGT_LATE_PREFETCH=0 -DFP8_WEIGHT_L2_PREFETCH=0`.

### Round 15 addendum: opt133 negative; opt132 80-block validation pass

- opt133 (opt132 + `-DSA_HEAD_MAX_POLL=1` in EXTRA, fresh r114): bit-exact but mean 5.5510 / median 5.5528 / 789.4 tok/s; slower than opt132b, rejected.
- opt132_s80 (final opt132 config, SPEC=80 cached r113): emitted **354 tokens** with matching long prefix; per-block log **5.53 ms**; 80-block non-audit validation passed.
- Final best remains **opt132/132b**: code 24334e0 + env with `EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0 -DGT_LATE_PREFETCH=0 -DFP8_WEIGHT_L2_PREFETCH=0"`; mean 5.5018–5.5215 ms / median 5.5099–5.5103 / 793.6–796.1 tok/s, bit-exact.

## 2026-12-21 round 15 addendum 2: opt134 STATIC_PREFETCH_MB=9 — NEW BEST 5.487 ms / 798.5 tok/s

- opt134 (opt132 config + `DSV41_STATIC_PREFETCH_MB=9`, fresh cache r115): prefetch list drops from 9.3 MB / 4 ranges (MB=10) to **8.1 MB / 3 ranges** — removes the 4th late-prefetch range (dead/redundant under TP_SHARD, extra L2/bandwidth contention).
  - opt134: bit-exact (spec + 8425 dump md5 all OK), mean **5.4868** / median **5.4794** ms / **798.5 tok/s**, elapsed 0.1328s, tokens 106
  - repeat opt134b cached (r115): bit-exact (spec + 8425 dump md5 all OK), mean **5.4981** / median **5.4918** ms / **796.9 tok/s**, elapsed 0.1330s
  - vs opt132/132b (5.5018–5.5215 / 793.6–796.1): mean −4..−24 us, median −17..−30 us, +1..+3 tok/s.
- opt134_s80 (final opt134 config, SPEC=80 WARM=4 cached r115): emitted **354 tokens** (355-entry output ids list identical to opt132_s80), per-block log **5.48 ms**; 80-block non-audit validation passed.
- **Final best: opt134/134b** — code 24334e0 + env `DSV41_STATIC_PREFETCH_MB=9` (rest same as opt132, EXTRA `-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0 -DGT_LATE_PREFETCH=0 -DFP8_WEIGHT_L2_PREFETCH=0`); mean 5.4868–5.4981 ms / median 5.4794–5.4918 / 796.9–798.5 tok/s, bit-exact.

## 2026-12-21 round 15 addendum 3: static prefetch MB sweep opt135-137 — MB=6/7/8 plateau ~5.47-5.48 ms / 800-802 tok/s

| run | MB | attn prefetch list | mean ms | median ms | tok/s | bit-exact |
|---|---|---|---|---|---|---|
| opt134 | 9 | 8.1 MB / 3 ranges | 5.4868 | 5.4794 | 798.5 | yes (spec+8425 dumps) |
| opt134b | 9 | 8.1 MB / 3 ranges | 5.4981 | 5.4918 | 796.9 | yes |
| opt135 | 8 | 7.1 MB / 3 ranges | 5.4718 | 5.4831 | 800.6 | yes (spec+8425 dumps) |
| opt135b | 8 | 7.1 MB / 3 ranges | 5.4842 | 5.4823 | 798.9 | yes |
| opt136 | 7 | 6.1 MB / 3 ranges | 5.4633 | 5.4661 | 801.6 | yes (spec+8425 dumps) |
| opt136b | 7 | 6.1 MB / 3 ranges | 5.4966 | 5.4806 | 796.9 | yes |
| opt137 | 6 | 5.1 MB / 3 ranges | 5.4712 | 5.4823 | 800.7 | yes (spec+8425 dumps) |
| opt137b | 6 | 5.1 MB / 3 ranges | 5.4642 | 5.4744 | 801.6 | yes |

- MoE layers list 6.0 MB / 1 range and stay full at MB>=6; attention layers list 3 ranges truncated by budget (MB=7→6.1, MB=6→5.1). Lowering MB from 10→6 removes ~3 MB of late attention prefetch; MB 6/7/8 all ~5.47-5.48 ms mean, clearly better than MB=9/10 (~5.49-5.51) by ~15-35 us. Below MB=6 would truncate the MoE front 6.0 MB range, not tested.
- **Best now opt137/137b-ish MB=6** (or MB=7 within noise): code 24334e0 + env `DSV41_STATIC_PREFETCH_MB=6`, same EXTRA as opt132; mean 5.4642-5.4712 ms / median 5.4744-5.4823 / 800.7-801.6 tok/s, bit-exact spec + 8425 dumps.

### Round 15 addendum 4: opt138/139/141 post-MB micro-arms neutral/negative; opt137 80-block pass

- opt138 (`DSV41_POST_PROJ_FIRST=1`, conn-v2d-next13 patch applied): bit-exact, mean 5.4712 / median 5.4803 / 800.8 tok/s; neutral vs opt137/137b, patch reverted.
- opt139 (drf-moe 01a+01b + drf-attn 02: `DSV41_DRAFT_ONE_BULK=1 DSV41_PDL_PREWAIT_TOPK=1` + draft sparse newest-early): bit-exact, mean 5.4830 / median 5.4755 / 798.9 tok/s; neutral/slightly worse, patches reverted.
- opt141 (drf-head-next13 `DSV41_TAIL_EMBED_MERGE=1`): bit-exact, mean 5.4781 / median 5.4784 / 799.8 tok/s; neutral, patch reverted.
- opt137_s80 (final MB=6 config, SPEC=80 cached r118): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.45 ms**; 80-block non-audit validation passed.
- Tree clean at 94fea25 (code 24334e0). Final best remains opt137/137b MB=6: mean 5.4642–5.4712 ms / median 5.4744–5.4823 / 800.7–801.6 tok/s, bit-exact spec + 8425 dumps + 80-block.
- Fresh nsys profile opt140 (/tmp/opt140.sqlite on remote): 87 layer_kernels/block (40 attn + 40 MoE alternating, 6 draft stages, 1 grid54); typical attn ~58-60us, MoE ~70us, 8 indexer attn ~100-120us, last MoE layer ~156us (extra allreduce_send+gather_f32); non-layer: proj_split_ws 83us, reset_fill 70us, mk_tile_fused_bf16 5*15.8us, pv_tail_fused3 11us, _prep 11us, _commit_dev 9us, _pv_tables 7.8us. Next agent wave launched on these hotspots.

## 2026-12-21 round 15 addendum 5: static prefetch MB=5/4/2/0 sweep — prefetch OFF (MB=0) NEW BEST 5.446 ms / 804.4 tok/s

| run | MB | prefetch list | mean ms | median ms | tok/s | bit-exact |
|---|---|---|---|---|---|---|
| opt142 | 5 | attn 4.1 MB/2 ranges, MoE 5.0 MB/1 | 5.4605 | 5.4607 | 802.4 | yes (spec+8425 dumps) |
| opt143 | 4 | 4.0 MB/1 range (both) | 5.4613 | 5.4707 | 802.1 | yes (spec+8425 dumps) |
| opt144 | 2 | 2.0 MB/1 range | 5.4598 | 5.4520 | 802.4 | yes (spec+8425 dumps) |
| opt145 | 0 | off (0 ranges) | **5.4457** | **5.4455** | **804.4** | yes (spec+8425 dumps) |
| opt145b | 0 | off | **5.4460** | 5.4561 | **804.4** | yes (spec+8425 dumps) |

- With the internal FP8/gemm_tile prefetch paths disabled (opt123/131/132), the static L2 prefetch list is now net harmful all the way to zero: each 1 MB removed from 9→2 helps ~2-6 us, and MB=0 (completely off) is best. `opt145/145b` repeatable 5.4457–5.4460 ms mean / 804.4 tok/s; vs opt137 MB=6 5.4642–5.4712 (mean −18..−25 us, +2.8 tok/s); vs opt132 5.50-5.52 (−60..−75 us, +8-11 tok/s); vs opt62 5.9416 (737.5 tok/s): −496 us, +67 tok/s.
- `opt145_s80` (final MB=0 config, SPEC=80 cached r125): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.44 ms**; 80-block non-audit passed.
- **Final best: opt145/145b** = code 24334e0 + `DSV41_STATIC_PREFETCH_MB=0` (prefetch off) and same EXTRA `-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0 -DGT_LATE_PREFETCH=0 -DFP8_WEIGHT_L2_PREFETCH=0`; mean 5.4457–5.4460 ms / median 5.4455–5.4561 / 804.4 tok/s, bit-exact.

### Round 16: fresh agent wave on latest nsys (opt140) — candidate patches to test

- lastlayer-next: `lastlayer_head_tail.patch` (target head bounded L2 prefetch `DSV41_HEAD_L2_PREFETCH=1 DSV41_GT_L2_PREFETCH_N=8`, expected 3-9 us; `DSV41_QD_TAIL_OVERLAP=1` ~2 us) + `lastlayer_head_argmax.patch` (`DSV41_HEAD_ARGMAX=1` fused gather_f32 argmax + HEAD_GQ=22, removes `_qv_argmax_part/_reduce` ~5.5 us, adjusts logits_am buffer reset to keep 8425 dump gate unchanged).
- sync-post-next: `01_reset_active_draft.patch` (`DSV41_RESET_ACTIVE_DRAFT=1`, trims draft reset exchange to active set, expected 3.5-5 us); `02_writer_wkv_rows64.patch` (`DSV41_DRAFT_KV_WRITER_WKV_ROWS64=1`, expected 3-5 us); `03_verify_tail_overlap.patch` (`DSV41_VERIFY_TAIL_OVERLAP=1`, ~1.5-2 us); env-only `DSV41_SKIP_E3_EV=1` and `DSV41_PV_WRITER_RESET_EARLY=1` follow-ups.

### Round 16 addendum: next13/next14/next15 agent patch tests (opt146-158)

- opt146/146b/146c (lastlayer+syncpost all arms: HEAD_ARGMAX+GQ20 after fixing head_gq int in weight dict and GQ=20 divisibility, QD overlap, HEAD_L2 prefetch, RESET_ACTIVE_DRAFT, WRITER_WKV_ROWS64): first GQ=22 failed (129280 not divisible by 22); fixed run bit-exact but mean 5.4741 / median 5.4674 / 800.1 tok/s — slower, rejected bundle.
- opt147 (same bundle minus HEAD_ARGMAX): 5.4513 / 5.4620 ms; neutral/slightly worse.
- opt148 (RESET_ACTIVE_DRAFT=1 alone): 5.4427 / 5.4495 / 805.0; ~−3 us vs MB0 (tiny).
- opt149 (DRAFT_KV_WRITER_WKV_ROWS64=1 alone): 5.4427 / 5.4499 / 804.9; ~−3 us.
- opt150 (HEAD_L2_PREFETCH=1 N=8 alone): 5.4476 / 5.4460 / 804.0; neutral/worse; reject.
- opt151 (reset_draft + writer_rows64 combo): 5.4590 / 5.4523 / 802.6; noise/tied.
- opt152 (`-DIT_FULL_HIST=1` + compressor pair wait + CSRC direct bkeys): 5.6464 / 5.6457 / 776.1; +200 us much worse; IT_FULL_HIST rejected (H100).
- **opt153/153b ACCEPTED (NEW BEST)**: compressor R=2 pair wait (`02_compressor_r2_pair_wait.patch`) + CSRC direct block keys (`03_csrc_direct_bkeys.patch`), no IT_FULL_HIST, MB=0:
  - opt153: bit-exact spec+8425 dumps, mean **5.4354** / median **5.4263** / **805.9 tok/s**
  - opt153b repeat cached r129: bit-exact spec+8425 dumps, mean **5.4201** / median **5.4225** / **808.3 tok/s**, elapsed 0.1311s
  - vs opt145/145b MB=0 5.4457–5.4460 / 804.4: mean −10..−25 us, median −19..−34 us, +1.5..+3.9 tok/s; vs opt62 5.9416/737.5: −520 us, +70 tok/s.
- opt154 (`DSV41_STATIC_PLAN_REBALANCE_PRE=1` plan_rebalance_pre patch): 5.4903 / 5.4842 / 797.9; +60 us worse; patch reverted.
- opt155 (`DSV41_ATTN_RING=5` patch): launch failed `cudaFuncSetAttribute MaxDynamicSharedMemorySize invalid argument`; rejected/reverted.
- opt156 (TAIL_PREFETCH=1 l0a MB16 + PV_WRITER_RESET_EARLY=1): 5.4221 / 5.4246 / 807.8; tied with opt153.
- opt157/157b (moe micro: MOE_CNT_SHARDS=4 + HOP_MX_MASK_SCALE_SKIP=1 after fixing wrong first hunk in hop_mx_gemm -> hop_mx_gemm_v2): 5.4378 / 5.4428 / 804.6; no gain; patch not adopted.

### Round 16 addendum 2: opt158/159 final combined small arms + clean-tree validation — NEW BEST 5.417 ms / 808.8 tok/s

- opt158 (opt153 compressor+CSRC + RESET_ACTIVE_DRAFT=1 + DRAFT_KV_WRITER_WKV_ROWS64=1 + TAIL_PREFETCH=1 SET=l0a MB=16 + PV_WRITER_RESET_EARLY=1, MB=0): bit-exact spec+8425 dumps, mean **5.4186** / median **5.4267** / **808.4 tok/s**, elapsed 0.1311s.
- opt158b cached repeat: bit-exact spec+8425 dumps, mean **5.4216** / median **5.4279** / **808.0 tok/s**, elapsed 0.1312s.
- Clean tree (only 6 adopted patches applied, no head/argmax/ring/rebalance/moe-micro patches): opt159 fresh cache r133: bit-exact spec + 8425 dumps, mean **5.4172** / median **5.4243** / **808.8 tok/s**, elapsed 0.1311s.
- opt159_s80 (final config, SPEC=80 cached r133): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.45 ms**; 80-block non-audit passed.
- Adopted patches (all default-off; enabled in best env): `02_compressor_r2_pair_wait.patch` (compressor.cuh), `03_csrc_direct_bkeys.patch` (indexer_topk.cuh), `01_reset_active_draft.patch` (e2e_decode.py), `02_writer_wkv_rows64.patch` (draft_kv_writer.py), `01_tail_prefetch.py.patch` (preverify_fused.py), `02_pv_writer_reset_early.py.patch` (device_chain_graph.py).
- **Final best env (opt159)**: base opt62 env (see round 11 line above) with `DSV41_STATIC_PREFETCH_MB=0`, `DSV41_SWIGLU_W13_SPLIT32=2`, `DSV41_STATIC_PLAN_REBALANCE=after`, `EXTRA="-DSA_SHARED_RING -DKVP_LOC_FROM_POS=0 -DSA_NO_PF_WIN=1 -DSA_NO_PF_CK=1 -DFP8_FUSED_ACT_PF=0 -DGT_LATE_PREFETCH=0 -DFP8_WEIGHT_L2_PREFETCH=0"`, plus `DSV41_RESET_ACTIVE_DRAFT=1 DSV41_DRAFT_KV_WRITER_WKV_ROWS64=1 DSV41_TAIL_PREFETCH=1 DSV41_TAIL_PREFETCH_SET=l0a DSV41_TAIL_PREFETCH_MB=16 DSV41_PV_WRITER_RESET_EARLY=1`.
- Summary trajectory: opt62 5.9416 ms/737.5 tok/s -> opt123 5.595/783 -> opt132 5.502/796 -> opt134 5.487/798.5 -> opt145 MB0 5.446/804.4 -> opt153 5.420/808.3 -> **opt159 5.417/808.8** (all bit-exact).

## 2026-12-21 round 17: fresh 10-agent wave; opt163 tile-major weight layout NEW BEST 5.403 ms / 812 tok/s

- opt160 (`DSV41_SKIP_E3_EV=1` alone): bit-exact, 5.4317 / 5.4291 / 806.4; no gain, rejected.
- opt161 (drf-markov17 fastpath: `MARKOV_HIT_VEC=1 MARKOV_THREADS=256 MARKOV_LOGIT_SMEM=1`): bit-exact, 5.4161 / 5.4218 / 808.9; neutral/tied with opt159, not adopted.
- opt162 (conn-graph17 `POST_LAUNCH_FIRST=1 QD_TAIL_SIDE=1`): bit-exact, 5.4348 / 5.4191 / 805.7; no stable win, rejected.
- **opt163/163b ACCEPTED (NEW BEST)**: vfy-mem17 `01_weight_tile_major.patch` (`DSV41_W8_TILEMAJOR=1 DSV41_BF16_TILEMAJOR=1`), weights repacked K-tile-major (e4m3 `[K/128][N][128]`, bf16 `[K/64][N][64]`) with new TMA map kinds w8tm/w8tm64/bf16tm; same kernel coordinates/arithmetic, byte permutation only. Fresh cache r134.
  - opt163: bit-exact spec + 8425 dumps, mean **5.3943** / median **5.3977** / **812.0 tok/s**, elapsed 0.1305s
  - opt163b repeat cached: bit-exact spec + 8425 dumps, mean **5.4108** / median **5.4063** / **809.6 tok/s**, elapsed 0.1309s
  - vs opt159 (5.4172 / 5.4243 / 808.8): mean avg −14.6 us, median avg −22 us, +2.2 tok/s; vs opt62 5.9416/737.5: −539 us, +74.5 tok/s.
- Agent wave (10 agents) returned additional candidates not yet tested: MoE scale padding trim (`vfy-moe17/patches/01_hop_moe_scale_trim.patch`, est ~70-100us/block), hc_coef slack relocation (`vfy-sched17/patches/01_relocate_hc_coef_slack.patch`, est 60-90us), safe-first schedule rebalance (`vfy-attn-dense17/patches/01_plan_rebalance_safe_first.patch`, est 80-150us model), indexer prelude extract (`vfy-attn-index17/patches/01_plan_indexer_prelude.patch`, est 25-60us), proj WS opts/reset-fill stores/post-proj fusion (conn-post17), post prefetch writer/draft0 + draft adaptive W13 split (drf-stage17). Test order by expected gain.

### Round 17 addendum: opt164-172 agent patch tests — opt172 indexer prelude schedule NEW BEST 5.378 ms / 814 tok/s

- opt164 (`DSV41_STATIC_PLAN_REBALANCE=safe`, vfy-attn-dense17 safe-first/event-driven schedule): bit-exact, 5.6967 / 5.6813 / 769.0; +290 us worse, rejected.
- opt165 (vfy-moe17 scale trim v1): compiled but runtime `cudaErrorMisalignedAddress` (W2 compact scale byte-addressed via unaligned LDS.32; agent fixed in v2 with hop_ld_u8).
- opt166 (`DSV41_STATIC_PLAN_HCCOEF=1`, relocate hc_coef into sparse_attn->sum_store slack): bit-exact, 5.4289 / 5.4280 / 806.3; +26 us vs opt163 avg, rejected.
- opt167/167b (conn-post17 proj WS pipe+ldcs+fence1, reset fill store cs, post-proj fusion; fixed missing `import torch` in proj_fp8.py): bit-exact, 5.4184 / 5.4139 / 808.3; no stable gain vs opt163, not adopted.
- opt168/168b (corrected `HOP_MOE_SCALE_TRIM=1` v2): bit-exact spec + 8425 dumps (opt168), 5.3935 / 5.4183 avg 5.4059, tied/noise vs opt163 5.4026; not adopted.
- opt169 (sass17 `ADD_PARTS_PEND_MASK=1 -DSA_TAIL_COPY_FAST=1`): bit-exact, 5.4263 / 5.4262 / 807.2; no gain, not adopted.
- opt170 (drf-stage17 `POST_PREFETCH=1 WRITER=1 DRAFT0_MB=16` + `SWIGLU_W13_SPLIT32_DRAFT=1`): bit-exact, 5.4074 / 5.4195 / 810.2; tied/no gain vs opt163, not adopted.
- opt171 (`DSV41_TMA_L2_PROMO=256` env-only on opt163 build): bit-exact, 5.4067 / 5.4129 / 810.4; neutral/no stable gain.
- **opt172/172b ACCEPTED (NEW BEST)**: vfy-attn-index17 `01_plan_indexer_prelude.patch` (`DSV41_STATIC_PLAN_PRELUDE_EXTRACT=1 DSV41_STATIC_PLAN_SCORE_BEFORE_WQB=1`), schedule-only indexer-layer passes; fresh schedule keys in cache r134.
  - opt172: bit-exact spec + 8425 dumps, mean **5.3732** / median **5.3870** / **815.2 tok/s**, elapsed 0.1300s
  - opt172b repeat cached: bit-exact spec + 8425 dumps, mean **5.3834** / median **5.3888** / **813.5 tok/s**, elapsed 0.1303s
  - vs opt163/163b avg 5.4026 mean / 5.4020 median, 810.8 tok/s: mean avg −24.3 us, median avg −14.1 us, +2.7 tok/s; vs opt62 5.9416/737.5: −563 us, +76.7 tok/s.
- Best env now opt172: opt163 env (`MB=0`, `W8_TILEMAJOR=1 BF16_TILEMAJOR=1`, opt159 small arms) + `DSV41_STATIC_PLAN_PRELUDE_EXTRACT=1 DSV41_STATIC_PLAN_SCORE_BEFORE_WQB=1`, code commit next.

- opt172_s80 (final opt172 config, SPEC=80 cached r134): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.36 ms**; 80-block non-audit validation passed. Tree clean at d7c2d1d (code + FINDINGS).

### Round 18: opt173-176 — indexer_q split SP=4 NEW BEST 5.354 ms / 817-818 tok/s

- opt173 (conn-post17 `PROJ_WS_OPTS=pipe,ldcs,fence1` on opt172): bit-exact, 5.3875 / 5.3976 / 813.0; neutral/slightly worse, not adopted.
- opt174 (`DSV41_TMA_L2_PROMO=none` on opt172 build): bit-exact, 5.3755 / 5.3785 / 815.0; tied with opt172 (mean ~same, median −9us noise); not adopted.
- opt175 (vfy-moe17 `01` idea 2: `DSV41_HOP_MOE_XQ_RESIDENT=1`, resident x_q in swiglu SMEM + compact ring): bit-exact, 5.3976 / 5.3988 / 811.5; slower ~+19 us vs opt172, rejected.
- **opt176/176b ACCEPTED (NEW BEST)**: vfy-attn-index17 `02_indexer_q_split.patch` (`DSV41_INDEXER_Q_SPLIT=4`), splits indexer_q into 4 CTAs/token (grid (T,4,1)) and indexer_score waits for 4 arrivals; fresh cache r139.
  - opt176: bit-exact spec + 8425 dumps, mean **5.3598** / median **5.3541** / **816.3 tok/s**
  - opt176b repeat cached: bit-exact spec + 8425 dumps, mean **5.3476** / median **5.3443** / **818.5 tok/s**, elapsed 0.1295s
  - vs opt172/172b avg 5.3783 mean / 5.3879 median, 814.4 tok/s: mean avg −24.6 us, median avg −38.7 us, +3.1 tok/s; vs opt62 5.9416/737.5: −588 us, +80 tok/s.
- Other new patches ready not yet tested: conn-post 05_busypoll_argmax_sync (~3-7us), 03_post_proj_fusion clean (~4-8us), 06_reset_skip_routed (~3-8us risky), 04_verify_tail_overlap; sass17 03_sa_tail_addrspec (~5-15us); drf-stage17 structural patch pending.

### Round 18 addendum: opt177-185 — ALL_LOADS + indexer_q SP=8 NEW BEST 5.327 ms / 821-822 tok/s

- opt177 (conn-post17 `BUSYPOLL_SYNC=1` on opt176): bit-exact, 5.3604 / 5.3639 / 817.2; no gain, rejected.
- opt178/180 (drf-stage17 draft sum_store merge into hc_post_combine): v1 compile fail (act_quant producer misclassified; fixed v2 with `X::buf < 0 || param_or0<X,0>() != COMBINE_SLOTS`); v2 bit-exact but 5.4581 / 5.4489 / 802.2 (+100 us, slower); rejected.
- opt179/179b (conn-post17 fixed `POST_PROJ_FUSION=1` on opt176): bit-exact spec + 8425 dumps, 5.3494/5.3432 and 5.3618/5.3565; avg 5.3556 mean / 5.3499 median ~= opt176 5.3537/5.3492, tied/noise; not adopted.
- opt181 (sass17 `SA_TAIL_ADDRSPACE=1`): bit-exact, 5.3606 / 5.3768 / 817.0; no gain, not adopted.
- opt183/183b (vfy-moe17 `HOP_MOE_HSF_COMPACT=1` h_q scale table): v1 compile fail (SB_STEP misplaced into hop_mx_gemm), then runtime misaligned address (TMA dest slot stride 96 not 128-B aligned); agent v2 fixes with 128-B slots in stage0 W_STAGE upper hole (`03_hop_moe_hsf_compact_v2.patch`), not yet retested.
- **opt182/182b ACCEPTED (env-only)**: opt176 config + `-DFP8_FUSED_ACT_ALL_LOADS=1` in EXTRA (fused wo_b activation polls all unit K-parts together; fresh cache r143):
  - opt182: bit-exact spec + 8425 dumps, mean **5.3314** / median **5.3256** / **821.4 tok/s**
  - opt182b repeat cached: bit-exact spec, mean **5.3561** / median **5.3318** / **817.9 tok/s**
  - vs opt176/176b avg 5.3537 mean / 5.3492 median, 817.4 tok/s: mean avg −9.9 us, median avg −20.5 us, +1.9 tok/s.
- opt184/184b (indexer_q SP=8 + score pair `DSV41_INDEXER_SCORE_PAIR=1`): bit-exact spec + 8425 dumps, 5.3257/5.3348 and 5.3289/5.3319 (avg 5.3273/5.3334, 822.2 tok/s).
- **opt185/185b ACCEPTED (NEW BEST)**: opt182 config + vfy-attn-index17 `03_indexer_q_split8.patch` (`DSV41_INDEXER_Q_SPLIT=8`, 4 heads/CTA, fresh cache r146), no score pair:
  - opt185: bit-exact spec + 8425 dumps, mean **5.3226** / median **5.3257** / **822.6 tok/s**, elapsed 0.1289s
  - opt185b repeat cached: bit-exact spec + 8425 dumps, mean **5.3365** / median **5.3262** / **820.4 tok/s**, elapsed 0.1292s
  - vs opt182/182b avg 5.3438 mean / 5.3287 median, 819.7 tok/s: mean avg −14.2 us, median avg −2.7 us, +1.7 tok/s; vs opt62 5.9416/737.5: −606 us, +83.6 tok/s.
- Best env now opt185: opt159 small arms + tilemajor W8/BF16 + indexer prelude schedule + `INDEXER_Q_SPLIT=8` + EXTRA ALL_LOADS=1, MB=0.

- opt186 (vfy-moe17 `03_hop_moe_hsf_compact_v2.patch` after fixing SB_STEP placement and 128-B TMA slots, `DSV41_HOP_MOE_HSF_COMPACT=1` on opt185): bit-exact spec, 5.3394 / 5.3319 / 820.3; slightly slower than opt185 avg 5.3296/5.3260, not adopted.
- opt185_s80 (final opt185 config, SPEC=80 cached r146): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.33 ms**; 80-block non-audit validation passed. Tree clean at 64dcc1b.

## 2026-12-21 round 19: 30-agent wave; opt194 post-proj CB=2 + reset-skip-verify NEW BEST 5.294-5.318 ms / 823-827 tok/s

- opt187 (`RESET_SKIP_ROUTED=1` alone): bit-exact, 5.3532/5.3379/818.1; slower vs opt185, rejected.
- opt188 (vfy-moe-l39-head30 `HEAD_PF_LATE=1`): bit-exact, 5.3224/5.3345/822.6; tied/noise.
- opt189 (`ATTN_RING=5` with smem fix): compile fail static_assert in draft_kv_writer fused module; not adopted.
- opt190 (`FP8_SIX_ISSUER=1`): compiled, hung during first step (GPU ~3-6%, ranks spinning); killed; patch deadlock bug, sent back.
- opt191 (`WSCALE16=1` + `WPROJ_TRIM=1`): compiled, runtime `cudaErrorMisalignedAddress` (wscale16 TMA/scale map issue); not adopted.
- opt192 (vfy-sched-layer30 `HCMIX_HOIST=1`): bit-exact, 5.4662/5.4710/801.4; +140 us slower, rejected.
- opt193 (`SWIGLU_W13_APS4=1` ring occupancy): compiled, hung during first step; killed; sent back to agent.
- **opt194/194b ACCEPTED (NEW BEST)**: conn-post-proj30 `01_proj_cb_tilemajor.patch` (`DSV41_PROJ_FP8_CB=2 DSV41_PROJ_FP8_CB_NS=4,5,6`: column register blocking CB=2 for n>=4) + vfy-reset-init30 `01_reset_skip_verify_scratch.patch` (`DSV41_RESET_SKIP_VERIFY=1`: skip 52.10 MB routed_rows 29.49 + sparse_attn_part 18.68 + attn hc_mix 3.93 from verify reset plan, reset chunks 8607→5427):
  - opt194: bit-exact spec + 8425 dumps, mean **5.3183** / median **5.3039** / **823.4 tok/s**, elapsed 0.1287s
  - opt194b repeat cached: bit-exact spec + 8425 dumps, mean **5.2940** / median **5.2992** / **827.2 tok/s**, elapsed 0.1281s
  - vs opt185/185b avg 5.3296 mean / 5.3260 median, 821.5 tok/s: mean avg −23.4 us, median avg −24.4 us, +3.8 tok/s; vs opt62 5.9416/737.5: −636 us, +88 tok/s.
- Remaining round19 candidates in agent queue (not yet tested): MOE_ROWS_POLL env; reset split/small-grid fill; moe-sync CTAPRO_HOIST/PDL_WAIT_LATCH/SWIGLU_FENCE_TRIM/SINGLE_TICKET; sched-pdl PDL_SAFE_FUSED_HC/PDL_WAIT_ONCE; sparse SA_STAGE_COALESCE/PV_FAST/DRY_TAIL_CLEAN; score topk warp hist/cand hoist; sass IT_SEL_SLIM/IS_LDS64; vfy-moe-routed v2; wscale16 fixed; attn ring5 fixed; W13 scale half; 2-CTA topk; indexer chain/QNORM_DEFER/Engram offload schedules; etc.

### Round 19 addendum: opt195-199 — score/topk warp histogram + cand hoist NEW BEST 5.291-5.298 ms / 827-828 tok/s

- opt195 (`DSV41_MOE_STATIC_FLAGS=-DMOE_ROWS_POLL` on opt185): bit-exact, 5.3545/5.3642/817.9; slower, rejected.
- opt196 (moe-sync patches `CTAPRO_HOIST=1 SWIGLU_FENCE_TRIM=1 SWIGLU_SINGLE_TICKET=1` + `PDL_WAIT_LATCH=1` on opt194): bit-exact, 5.3109/5.3160/825.1; tied with opt194, not adopted as bundle.
- opt197 (`DSV41_RESET_FILL_GRID=96` on opt194): bit-exact, 5.3318/5.3304/821.3; slower, rejected.
- opt198 (sparse attention patch `SA_STAGE_COALESCE=1 SA_PV_FAST=1 SA_DRY_TAIL_CLEAN=1` on opt194): bit-exact, 5.3202/5.3226/823.5; neutral/slightly slower, not adopted.
- **opt199/199c ACCEPTED (NEW BEST)**: vfy-attn-score-kernel30 `01-indexer-topk-warp-hist.patch` + `02-indexer-score-cand-hoist.patch` (`IT_DUMMY_WARP=1 IT_WARP_HIST=1 IS_CAND_HOIST=1` on opt194 config; fresh cache r156):
  - opt199b: bit-exact spec + 8425 dumps, mean **5.2979** / median **5.2898** / **826.8 tok/s**, elapsed 0.1282s
  - opt199c repeat cached: bit-exact spec + 8425 dumps, mean **5.2909** / median **5.2852** / **827.9 tok/s**, elapsed 0.1280s
  - vs opt194/194b avg 5.3062 mean / 5.3016 median, 825.3 tok/s: mean avg −11.8 us, median avg −14.1 us, +2.1 tok/s; vs opt62 5.9416/737.5: −643 µs, +89.4 tok/s.
- Round19 agents all 30 returned. Other ready not yet tested: reset split post fill, post-dyn single dynamic post graph, W13 scale half, 2-CTA topk, indexer chain / QNORM_DEFER / Engram offload schedules, PDL safe fused+hc/wait once, Markov fast2, draft writer in tail, precompute proj during verify tail, etc.

### Round 19 addendum 2: opt200-204 — indexer 2-CTA topk small win; APS4 v2 slower

- opt200 (conn-post-reset30 `RESET_SPLIT_POST=1`): patch conflicted with opt194's reset-skip-verify context; not tested.
- opt201 (vfy-sched-pdl30 `01_pdl_wait_overhead.patch`: `PDL_SAFE_FUSED_HC=1 PDL_WAIT_ONCE=1` on opt199): bit-exact, 5.3295/5.3166/821.8; slower, rejected.
- opt202 (vfy-attn-index-struct30 `01_indexer_chain_layout.patch`: `INDEXER_CHAIN=1 INDEXER_IQB=1` on opt199): bit-exact, 5.2881/5.2912/827.9; tied/no clear win (single run), not adopted yet.
- **opt203/203b ACCEPTED (small NEW BEST)**: vfy-attn-index-struct30 `02_indexer_topk_2cta_smem.patch` (`DSV41_STATIC_FLAGS=-DIT_CTAS=2`, 2-CTA topk with smem histograms, fresh cache r158 on opt199 config):
  - opt203: bit-exact spec + 8425 dumps, mean **5.2859** / median **5.2796** / **828.3 tok/s**, elapsed 0.1280s
  - opt203b repeat cached: bit-exact spec, mean **5.2917** / median **5.2876** / **827.7 tok/s**, elapsed 0.1281s
  - vs opt199/199c avg 5.2944 mean / 5.2875 median, 827.35 tok/s: mean avg −5.6 us, median avg −3.9 us, +0.7 tok/s.
- opt204 (vfy-moe-routed30 `01_swiglu_ring_occupancy_v2.patch` + `-DSWIGLU_W13_APS4=1`, fixed atom parity bit-exact): bit-exact spec, 5.3610/5.3582/817.0; slower (+65 us) vs opt199, rejected.

### Round 19 addendum 3: remaining tests opt205-211 + opt203 80-block pass

- opt205 (indexer chain layout + 2-CTA topk on opt203): bit-exact, 5.2939/5.3022/827.4; slightly slower, schedule patch not adopted.
- opt206 (`QNORM_DEFER=1` dense schedule): bit-exact, 5.3214/5.3047/823.4; slower, rejected.
- opt207 (`W13_SCALE_HALF=1`): failed env check in weights.py (`STATIC_HOPPER` flag ordering patch bug); not tested.
- opt208 (drf-markov-head30 `01_markov_fast2.patch`: `MARKOV_FAST=1 MARKOV_PF_HIT=1 MARKOV_PF_SLAB=2`): bit-exact, 5.3051/5.2961/825.8; slower, rejected.
- opt209 (conn-vfy-post-handoff30 `post_dyn.patch`): conflicts with opt194's CB=2 patch in proj_fp8.py context; not applied.
- opt210 (drf-preverify-tail30 `stack_01_02.patch` tail prefetch fused + decode template): bit-exact, 5.3162/5.2971/823.1; slower, rejected.
- opt211/211b (drf-kv-writer30 writer-in-tail): first failed dump write because disk hit 100% (cleaned old run dumps, freed ~250GB); retry failed runtime c10 error; rejected.
- **opt203_s80** (final opt203 config, SPEC=80 cached r158): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **5.29 ms**; 80-block non-audit passed. Tree clean at c3f6017.

### Round 19 final summary (30 agents)
- Adopted: opt194 post-proj CB=2 + reset-skip-verify (cf3f590); opt199 topk warp hist + score cand hoist (b854f9f); opt203 2-CTA topk smem histograms (c3f6017).
- Best: mean 5.2859–5.2917 ms / median 5.2796–5.2876 ms / 827.7–828.3 tok/s; bit-exact spec + 8425 dumps + 80-block; vs opt185 avg 5.3296 / 821.5 tok/s: ~−40 µs / +6.5 tok/s; vs opt62 5.9416/737.5: ~−650 µs / +90 tok/s.
- Other agent-strong but unverified/needs merge work: proj precompute during verify tail (35–60us model), FP8 six-issuer (hung), post-dyn single graph, W13 scale half, reset split post, indexer_q epilogue fusion, module code sharing.

### Round 20: opt216 fixed WSCALE16 — BIG WIN 5.202 ms / 841.5 tok/s

- opt212 (post_dyn_rebased single dynamic post graph on opt203): bit-exact spec, 5.2949/5.2846/827.2; tied/no gain vs opt203, not adopted.
- opt213 (`PROJ_FP8_CB=4`): bit-exact spec, 5.3163/5.3232/824.0; slower, rejected.
- opt214 (`PROJ_FP8_TM=1` projection tile-major): bit-exact spec, 5.2895/5.2933/827.8; tied, not adopted.
- opt215 (fix-ring5-draft20 corrected attention ring=5 smem/mirror patch): bit-exact spec, 5.3162/5.3168/824.0; slower, rejected.
- **opt216/216b ACCEPTED (BIG NEW BEST)**: fix-wscale-w13half20 `01_wscale16_fixed.patch` (`DSV41_WSCALE16=1`: e4m3 weight-scale 16-B prefix TMA map sf16, 128-B stage stride fix; fresh cache r162):
  - opt216: bit-exact spec + 8425 dump md5, mean **5.2036** / median **5.2084** / **841.8 tok/s**, elapsed 0.1259s
  - opt216b repeat cached: bit-exact spec + 8425 dump md5, mean **5.2016** / median **5.1927** / **841.3 tok/s**, elapsed 0.1260s
  - vs opt203/203b avg 5.2888 mean / 5.2836 median, 828.0 tok/s: mean avg **−86.2 us**, median avg **−83.0 us**, **+13.5 tok/s**; vs opt62 5.9416/737.5: −739 us, +104 tok/s.
  - Removes ~51.8 MB/block weight-scale TMA bytes (16-B line read instead of replicated 512-B chunks).

### Round 20 addendum: opt216-227 — WSCALE16 big win, module sharing HUGE win 4.997 ms / 876 tok/s

- opt216/216b (fix-wscale-w13half20 `01_wscale16_fixed.patch`, `DSV41_WSCALE16=1`): bit-exact spec+8425 dumps, mean **5.2036 / 5.2016** avg 5.2026, median 5.2084 / 5.1927, **841.8 / 841.3 tok/s**; vs opt203 5.2888/828.0: −86 us, +13.5 tok/s. Committed 36ea4fd.
- opt217 (W13_SCALE_HALF fixed + opt216): bit-exact spec, 5.1990/5.1987/842.6; tiny ~−3.6 us, not committed yet (manual host.cuh merge).
- opt218 (head self L2 prefetch `HEAD_PF_OWN=6`): spec bit-exact, 5.2108/5.1976/840.7; tied, not adopted.
- opt219 (dense20 rebased `01_fp8_sf_dedup_v2.patch`, `-DDSV41_FP8_SF_DEDUP=1`): bit-exact spec+8425 dumps, 5.1995/5.1937/842.2; tiny ~−3 us, not committed yet.
- opt220 (fix-fp8-six20 rebased `FP8_SIX_ISSUER=1` v2): bit-exact spec, 5.2459/5.2473/835.2; slower +43 us, rejected.
- opt221 (actually enabling `-DIT_CTAS=2` via EXTRA; prior DSV41_STATIC_FLAGS was overwritten by run_e2e): runtime `cudaErrorIllegalAddress`; 2-CTA topk path bug, not deployed (c3f6017 source remains default IT_CTAS=1).
- opt222 (rebased FP8 rows64 KTS4 `DSV41_FP8_KTS4=1`): ran but spec_blocks/output_ids **False** (non-bit-exact), rejected.
- opt223 (PDL front rescue + late front rescue + WQB_FIRST + ATTN_HC schedule passes): spec bit-exact, 5.7078/5.6952/768.1; much slower, rejected.
- opt224 (HC_GATHER_SMEM + HC_SSQ_LDG + DHCP_EARLY_R on opt216): spec bit-exact, 5.1992/5.1962/842.6; tied/noise vs opt219, not adopted.
- opt225 (verify tail fused + RESET_FILL_WARPS=8): spec bit-exact, 5.2186/5.1965/839.4; no gain, rejected.
- opt226 (`cross-module20/share_modules_v2.patch`, `DSV41_SHARE_MODULES=1 DSV41_SHARE_KINDS=attn`): bit-exact spec+8425 dumps, 5.1839/5.1830/844.5; −18 us vs opt216.
- **opt227/227b ACCEPTED (HUGE NEW BEST)**: same patch with `DSV41_SHARE_MODULES=1 DSV41_SHARE_KINDS=attn,moe` (per-layer host contexts share CUmodule for all identical layer.cu groups; 80 modules → 11 distinct kernels, ~13.7 MB/block code text saved):
  - opt227: bit-exact spec + 8425 dumps, mean **4.9871** / median **4.9951** / **877.8 tok/s**, elapsed 0.1208s
  - opt227b repeat cached r171: bit-exact spec, mean **5.0071** / median **4.9872** / **874.5 tok/s**, elapsed 0.1212s
  - vs opt216/216b avg 5.2026 mean / 5.2006 median, 841.5 tok/s: mean avg **−205.5 us**, median avg **−209.4 us**, **+34.7 tok/s**; vs opt62 5.9416/737.5: **−945 us, +139 tok/s**.

- opt227_s80 (final opt227 config, SPEC=80 cached r171): emitted **354 tokens**, 355-entry output ids identical to opt132_s80; per-block log **4.94 ms**; 80-block non-audit validation passed. Tree clean at 6005616.
- Round20 final: best opt227/227b (`DSV41_SHARE_MODULES=1 DSV41_SHARE_KINDS=attn,moe` + opt216 WSCALE16 + opt203/199/194 stack) = mean **4.9871–5.0071 ms** / median **4.9872–4.9951 ms** / **874.5–877.8 tok/s**, bit-exact spec + 8425 dumps + 80-block. vs opt62 5.9416/737.5: **−945 us / +139 tok/s**.

### Round 21: opt228 read_gen slot-binding fix restores reset-active/merge — NEW BEST 4.93 ms / 887.7 tok/s

- Bug found by round21 agents: module-sharing v2 changed `StaticKernel.read_gen()` to pass host slot and `py_read_gen` parses `"|i"`, but method table still `METH_NOARGS` (same for finalize). On opt227 `[reset-active] disabled: read_gen failed: TypeError(... takes no arguments (1 given)); the full reset list is kept`, so opt227 silently paid full reset 173.8+14.9 MB (two fills, extra barrier) instead of active 84.16+7.42 MB merged one fill.
- opt228 (fix `01_static_schedule_read_gen_verbargs.patch`, fresh cache r172, opt227 env): [reset-active] on / [reset-active-draft] on / [reset-merge-fill] confirmed in logs; bit-exact spec + 8425 dump md5:
  - opt228: mean **4.9311** / median **4.9281** / **887.9 tok/s**, elapsed 0.1194s
  - opt228b repeat cached: mean **4.9341** / median **4.9278** / **887.5 tok/s**, elapsed 0.1194s
  - vs opt227/227b avg 4.9971/4.9912, 876.2 tok/s: mean avg −64.5 us, median avg −63.2 us, +11.5 tok/s; vs opt62 5.9416/737.5: −1009 us, +150 tok/s.

### Round 21 addendum 1: opt229-234 rejected; opt235 SA_SWAPAB_QK/PV NEW BEST 4.92 ms / 890 tok/s

- opt229 (vfy-attn-gemm21 `01_xsf128_compact_act_scale.patch`, `DSV41_XSF128=1`): hung at warm step 0 (GPU 100%); killed, patch bug, rejected.
- opt230 (vfy-moe-routed21 `01_routed_ring_opts.patch`, `SWIGLU_W2_APS3=1 SWIGLU_W13SF_L2=1`): mean 4.9905 / median 4.9710 / 877.7 tok/s; slower than opt228, rejected.
- opt231 (vfy-bw21 `01_moe_wsf16.patch`, `DSV41_MOE_WSF16=1`): mean 4.8511 / 928.6 tok/s, but spec_blocks/spec_output_ids mismatch (non-bit-exact, emitted 231 vs 228 tokens); rejected and reverted.
- opt232 (vfy-hc-post21 `01_opt20_hc_arms.patch`, `DSV41_RESET_SKIP_MAILBOX=1`, `-DHCP_REARM_MAILBOX=1`): reset-skip-mailbox log active (skip {491520:240}, one-time prime 117.96 MB), but hung after reset-active at first verify (GPU 100%); killed; rearm likely incomplete.
- opt233 (vfy-sched21 `01_vfy_sched21_restricted_placement.patch`, `DSV41_STATIC_PLAN_IQ_EARLY=1`): bit-exact spec, mean 4.9490 / median 4.9391 / 884.8 tok/s; slower +18 us, rejected.
- opt234 (conn-post-proj21 `01_post_dyn_fix.patch`, `DSV41_POST_DYN=1`): dynamic-n post graph captured, bit-exact spec (228 tokens), mean 4.9566 / median 4.9551 / 883.2 tok/s; slower +25 us, rejected.
- **opt235/235b ACCEPTED (small NEW BEST)**: vfy-attn-dense21 `01_sa_swapab_hopper.patch` + EXTRA `-DDSV41_SA_SWAPAB_QK=1 -DDSV41_SA_SWAPAB_PV=1` (Hopper m16n8k16 A/B role swap for dense sparse_attn QK and PV; same MMA order, bit-exact):
  - opt235 (cache r179): spec ids/blocks identical to opt228, 8425 dump md5 all OK; mean **4.9211** / median **4.9224** / **889.7 tok/s**
  - opt235b repeat cached: bit-exact spec + 8425 dump md5; mean **4.9174** / median **4.9205** / **890.5 tok/s**
  - vs opt228/228b avg 4.9326 mean / 4.9280 median, 887.7 tok/s: mean avg −13.3 us, median avg −6.5 us, +2.4 tok/s; vs opt62 5.9416/737.5: −1022 us, +152 tok/s.

### Round 21 addendum 2: opt236-237 rejected; opt238 topk stage1 redux + score2 NEW BEST 4.893 ms / 895 tok/s

- opt236 (drf-markov21 `01_markov_l2_persist.patch`, `DSV41_MARKOV_L2_PERSIST_MB=auto`, reuse r179 with opt235): persisting L2 set-aside 37.5 MiB active; bit-exact spec (228 tokens), but mean 5.5321 / median 5.5010 / 791.8 tok/s; +615 us slower (set-aside starves the streaming verify/draft working set), rejected.
- opt237 (drf-markov21 `04_markov_prewarm_early.patch`, `DSV41_MARKOV_PREWARM=1`, reuse r179 with opt235): markov anchor prewarm on side stream (96 blocks) active; bit-exact spec (228 tokens), mean 4.9666 / median 4.9570 / 882.0 tok/s; +50 us slower, rejected.
- **opt238/238b ACCEPTED (NEW BEST)**: vfy-moe-shared21 `01_topk_stage1_redux_score2_rebased.patch` + `DSV41_TR_STAGE1_REDUX=1 DSV41_TR_SCORE2=1` on opt235 config (fresh cache r180; same EXTRA incl SA_SWAPAB_QK/PV):
  - opt238: bit-exact spec ids/blocks identical + 8425 dump md5 all OK; mean **4.8935** / median **4.8909** / **894.7 tok/s**
  - opt238b repeat cached: bit-exact spec + 8425 dump md5; mean **4.8930** / median **4.8943** / **895.0 tok/s**
  - vs opt235/235b avg 4.9193 mean / 4.9215 median, 890.1 tok/s: mean avg **−26.2 us**, median avg **−28.9 us**, **+4.7 tok/s**; vs opt228 avg 4.9326/4.9280, 887.7 tok/s: **−39.4 us / +6.7 tok/s**; vs opt62 5.9416/737.5: **−1049 us, +157 tok/s**.

### Round 21 addendum 3: opt239-242 rejected (no gain over opt238)

- opt239 (vfy-moe-shared21 `05_gt_tail_l2_prefetch.patch`, `DSV41_GT_TAIL_L2=1` on opt238 config, fresh cache r181): bit-exact spec (228 tokens), mean 4.9128 / median 4.9089 / 891.3 tok/s; +20 us slower, rejected.
- opt240 (drf-tail21 `01_markov_anchor_precompute.patch`, `DSV41_MARKOV_PRECOMPUTE=1`, reuse r180): markov-precompute on active; bit-exact spec (228 tokens), mean 4.8990 / median 4.9007 / 893.9 tok/s; +6 us slower, rejected.
- opt241 (drf-attn21 `drf_attn21_01_draft_scoped_bounded_late_prefetch.patch`, `DSV41_DRAFT_LATE_PREFETCH=1`, fresh cache r182): bit-exact spec (228 tokens), mean 4.8985 / median 4.8965 / 893.9 tok/s; +5.5 us slower, rejected.
- opt242 (vfy-hc-post21 `02_hcp_micro_sass.patch`, `-DHCP_COEF_T0=1 -DHCP_SKIP_END_BARRIER=1`, fresh cache r183): bit-exact spec (228 tokens), mean 4.9057 / median 4.8988 / 892.6 tok/s; +12.7 us slower, rejected.

### Round 21 addendum 4: opt243-245 rejected (no gain over opt238)

- opt243 (vfy-bw21 `02_asf128_rebased.patch`, `DSV41_ASF128=1`, fresh cache r184): compiled but hung at warm step 0 (GPU 100%, log stopped at warm-position); killed, rejected (same hang class as XSF128).
- opt244 (vfy-attn-sparse21 `01_sa_stage_pipe_tail_fast.patch`, `-DSA_STAGE_PIPE=1 -DSA_TAIL_FAST=1`, fresh cache r185): bit-exact spec (228 tokens), mean 4.9025 / median 4.9045 / 893.2 tok/s; +9.5 us slower, rejected.
- opt245 (vfy-attn-sparse21 `02_sa_ht8_reuse_reset.patch`, `DSV41_SA_HEAD_TASK_REUSE=8 DSV41_SA_HEAD_TASK_INDEX=8`, fresh cache r186): bit-exact spec (228 tokens), mean 4.9110 / median 4.9071 / 890.6 tok/s; +18 us slower, rejected.

### Round 21 addendum 5: opt246-253 rejected (no gain over opt238)

- opt246 (vfy-bw21 `03_wproj_trim.patch`, `DSV41_WPROJ_TRIM=1`, fresh cache r187): bit-exact spec (228 tokens), mean 4.8975 / median 4.8930 / 894.1 tok/s; tied/slightly slower mean, rejected.
- opt247 (ext-only `-DHCP_SS_STAGGER=1`, fresh cache r188): bit-exact spec (228 tokens), mean 4.9415 / median 4.9329 / 886.4 tok/s; +48 us slower, rejected.
- opt248 (drf-moe21 `01_draft_head_l2_prefetch_v2.patch`, `DSV41_DRAFT_HEAD_PF_MB=16`, fresh cache r189): bit-exact spec (228 tokens), mean 4.9144 / median 4.9003 / 891.2 tok/s; +21 us slower, rejected.
- opt249 (drf-attn21 `drf_attn21_02_writer_in_tail_front_pack.patch`, `DSV41_PV_WRITER_IN_TAIL=1 DSV41_DRAFT_ATTN0_FRONT_PACK=1`, fresh cache r190): bit-exact spec (228 tokens), mean 4.8954 / median 4.8964 / 894.4 tok/s; tied/slightly slower, rejected.
- opt250 (vfy-sass21 `01_is_lds64_e8m0.patch` + `02_validf4_umax.patch`, EXTRA `-DDSV41_IS_LDS64=1 -DDSV41_E8M0_IMAD=1 -DDSV41_VALIDF4_UMAX=1`, fresh cache r191): bit-exact spec (228 tokens), mean 4.9114 / median 4.9119 / 891.6 tok/s; +18 us slower, rejected.
- opt251 (vfy-attn-index21 `01_fix_itctas2_histogram.patch` + `02_itctas2_warphist_csrc.patch`, EXTRA `-DIT_CTAS=2`, fresh cache r192): clean run/bit-exact spec (228 tokens) after histogram fix, mean 4.9624 / median 4.9574 / 881.5 tok/s; +69 us slower than IT_CTAS=1, rejected (2-CTA path remains not deployed).
- opt252 (vfy-special21 `01_eg_adaptive_dry.patch` header hunk only + EXTRA `-DDSV41_EG_ADAPTIVE_DRY`, fresh cache r193): bit-exact spec (228 tokens), mean 4.8951 / median 4.8934 / 894.4 tok/s; tied, rejected.
- opt253 (drf-tail21 `04_draft_prep_load_hoist.patch`, `DSV41_DRAFT_PREP_HOIST=1`, reuse r180): bit-exact spec (228 tokens), mean 4.9064 / median 4.8956 / 892.5 tok/s; slower/tied, rejected.

### Round 21 addendum 6: opt254-257 rejected (no repeatable gain over opt238)

- opt254 (conn-post-proj21 `03_proj_sqmean.patch`, `DSV41_PROJ_SQMEAN=1`, reuse r180): bit-exact spec (228 tokens), mean 4.9146 / median 4.8982 / 891.0 tok/s; slower/neutral, rejected.
- opt255 (drf-tail21 `02_tail_fp8_hw.patch`, `DSV41_TAIL_FP8_HW=1`, reuse r180): bit-exact spec (228 tokens), mean 4.9120 / median 4.8984 / 891.4 tok/s; slower, rejected.
- opt256 (drf-tail21 `03_tail_prefetch_early_sets.patch`, `DSV41_TAIL_PREFETCH_EARLY=1`, reuse r180): bit-exact spec (228 tokens), mean 4.9155 / median 4.9028 / 890.6 tok/s; slower, rejected.
- opt257/257b (module-sharing-follow21 `01_share_kv_cap_reuse_unify.patch`, `DSV41_SHARE_KV_CAP=1`, fresh cache r194): bit-exact spec + 8425 dump md5; opt257 mean 4.8913 / median 4.8797 / 895.3 tok/s but repeat opt257b mean 4.9021 / median 4.9088 / 893.1 tok/s (slower than opt238 4.8930/4.8943/895.0); no repeatable gain, rejected.

### Round 21 addendum 7: opt258-262 rejected/tiny; opt263 FP8_ISSUER_FREE BIG NEW BEST 4.853 ms / 901.6 tok/s

- opt258/259c (conn-post bundle: `04_proj_sq_combine` + `02_tail_argmax_fused_rebased` + `04_reset_post_chain_split_fill_rebased`): opt258 failed Triton compile in `_qv_tail_argmax_fused` (`offs` shape mismatch 128 vs 256 between branches); patch bug, rejected. opt259/259b failed `NameError: torch` in proj_fp8.py patch; after adding global `import torch` fix manually (not in patch), opt259c mean 4.9317 / median 4.9369 / 887.3 tok/s (slower +39 us vs opt238), rejected.
- opt260 (conn-post-proj21 `04_proj_sq_combine.patch` alone + manual import torch, `DSV41_PROJ_SQ=1`, reuse r180): bit-exact spec (228 tokens), mean 4.8989 / median 4.9023 / 893.8 tok/s; slower, rejected.
- opt261 (vfy-attn-dense21 `03_sa_tail_barrier_ctx.patch` fuzz-applied to HEAD with SA_SWAPAB, `-DDSV41_SA_TAIL_CLEAN=1`): nvcc compile fail (`SaTailCtxParam` alias placed wrongly by fuzz context); patch not cleanly rebased, skipped.
- opt262/262b (vfy-moe-shared21 `02_moe_sgu_rows64.patch` + `03_engram_prewait.patch` + vfy-special21 `02_eg_spread_eglayers.patch`, `DSV41_MOE_SGU_ROWS64=1 DSV41_EG_PREWAIT=1 DSV41_ATTN_SPREAD_AFTER=1`, fresh cache r196): bit-exact spec + 8425 dump md5; opt262 mean 4.8862 / median 4.8898 / 896.2 tok/s, repeat opt262b mean 4.8898 / median 4.8983 / 895.5 tok/s; avg ~−5 us mean / ~−0.3 us median, tiny not committed (superseded by opt263).
- **opt263/263b ACCEPTED (BIG NEW BEST)**: vfy-attn-gemm21 `02_fp8_issuer_free.patch` + EXTRA `-DFP8_ISSUER_FREE=1` on opt238 config (fresh cache r197):
  - opt263: bit-exact spec ids/blocks identical + 8425 dump md5 all OK; mean **4.8487** / median **4.8547** / **901.7 tok/s**
  - opt263b repeat cached: bit-exact spec + 8425 dump md5; mean **4.8575** / median **4.8551** / **901.4 tok/s**
  - vs opt238/238b avg 4.8930 mean / 4.8943 median, 895.0 tok/s: mean avg **−39.9 us**, median avg **−39.4 us**, **+6.5 tok/s**; vs opt62 5.9416/737.5: **−1088 us, +164 tok/s**.

### Round 21 addendum 8: opt264 XSCALE8 patch compile fail; current module bandwidth audit (opt263 nsys)

- opt264 (vfy-attn-dense21 `02_fp8_xscale8.patch`, `DSV41_XSCALE8=1`, fresh cache r198): nvcc compile fail in gemm_fp8_tile.cuh(61) `identifier "T" is undefined` (patch references T outside template scope); not adopted.
- Fresh nsys profile of current opt263 config (`/tmp/opt263.sqlite`, 8-block capture, device0 median per layer position) + current byte model (opt227/238 config, WSCALE16/HOP_MOE_TRIM included):
  - Dense/reuse attention (32): 33.71 MB, 51.8 us -> 0.65 TB/s (29% of measured 2.25 TB/s, 19% of 3.35 peak)
  - Indexer/full attention (8): 54.67 MB, 92.3 us -> 0.59 TB/s (26% / 18%)
  - Attention weighted: 37.9 MB, 59.9 us -> 0.63 TB/s (28% / 19%)
  - MoE typical (39): 119.57 MB, 66.5 us -> 1.80 TB/s (80% / 54%)
  - MoE L39+LM head: 295.59 MB, 154.5 us -> 1.91 TB/s (85% / 57%)
  - Draft 6 stages total: 365.1 MB, 419 us -> 0.87 TB/s (39% / 26%)
  - Non-layer (device0): proj_split_ws_cb 65.6 us, reset_fill_chunks64 40.0 us, mk_tile_fused_bf16 20.7 us, pv_tail_fused3 18.6 us, pv_tail_prefetch 17.9 us, _prep 10.4 us.

### Round 21 addendum 9: opt265-266 rejected

- opt265 (conn-graph21 `03_d2v_handoff_single_stream.patch` + drf-markov21 `markov_fast_isolate.patch`, `DSV41_VERIFY_TAIL_PIN_DT=1 DSV41_MARKOV_FAST=1`, reuse r197): bit-exact spec (228 tokens), mean 4.8761 / median 4.8559 / 897.9 tok/s; no repeatable gain (worse mean), rejected.
- opt266/266b (drf-moe21 `02_draft_head_xq_fuse.patch` + drf-markov21 `03_draft_head_bf16_logits_share.patch` + drf-attn21 `drf_attn21_03_rows64_wq_a.patch`, `DSV41_DRAFT_HEAD_XQ_FUSE=1 DSV41_DRAFT_HEAD_BF16_LOGITS=1 DSV41_DRAFT_FP8_ROWS64_NAMES=wq_a_part`, fresh cache r199): bit-exact spec + 8425 dump md5; opt266 mean 4.8478 / median 4.8445 / 903.4 tok/s, but repeat opt266b mean 4.8729 / median 4.8639 / 898.7 tok/s; not repeatable, rejected.

### Round 21 closeout: unresolved / retry candidate list (current best opt263)

Current best: **opt263** (commit `ad22b66`, config opt238 + `02_fp8_issuer_free.patch` + EXTRA `-DFP8_ISSUER_FREE=1`): mean 4.8487–4.8575 ms / median 4.8547–4.8551 ms / 901.4–901.7 tok/s, bit-exact spec + 8425 dump md5. FINDINGS HEAD `2f812f7`.

- **Bug-blocked, worth fixing**: ASF128/XSF128 (`01_xsf128_compact_act_scale.patch`, `02_asf128_rebased.patch`) hang at warm step 0; MOE_WSF16 (`01_moe_wsf16.patch`) fast 4.8511 ms/928.6 tok/s but non-bit-exact (scale layout); RESET_SKIP_MAILBOX + HCP_REARM_MAILBOX hang at first verify; SA_TAIL_CLEAN (`03_sa_tail_barrier_ctx.patch`) conflicts/compile fail after fuzz; SA_PV_FAST/SA_DRY_TAIL_CLEAN need clean rebase on current sparse_attn; TAIL_ARGMAX_FUSED Triton `offs` shape compile bug; XSCALE8 compile fail `T` undefined; proj_sq_combine missing `import torch`; RESET_SPLIT_POST untested alone.
- **Only bundled, not isolated**: opt262 (`MOE_SGU_ROWS64 + EG_PREWAIT + EG_SPREAD_EGLAYERS`, ~−5 us mean, unstable); opt266 (`DRAFT_HEAD_XQ_FUSE + BF16_LOGITS + DRAFT_ROWS64 wq_a`, first −10 us then repeat +15 us); opt265 (`VERIFY_TAIL_PIN_DT + MARKOV_FAST`, worse mean).
- **Untested small items**: `02_proj_ws3_nt_cb`; `VALIDF4_UMAX` alone; `03_poll_pause_ns`; `03_iq_before_index_k_post_plan`; `01_scale_small_wins` (W13_SCALE_HALF); `head_l2_prefetch`/`head_late_full_prefetch`; `DRAFT_HEAD_PF_MB=24/32`; `it_sel_slim` (not recommended); smaller `MARKOV_L2_PERSIST_MB` carve-outs.
- **Confirmed negative/do not repeat**: opt229–opt266 all rejected except opt235/238/263; see addenda 1–9.
- **Bandwidth takeaway**: MoE already 80–85% of measured 2.25 TB/s HBM; attention 26–29% (0.59–0.65 TB/s) and draft ~39% (0.87 TB/s) are latency/issue/parallelism-bound. L2 prefetch/persisting does not help; raising attention BW needs higher task concurrency, less serial/issue cost (WGMMA/layout rewrite), or algorithmic changes (adaptive T / batched indexer).

### Round 21 addendum 10: opt267 rejected

- opt267 (conn-post-proj21 `02_proj_ws3_nt_cb.patch`, `DSV41_PROJ_FP8_NT=64`, reuse r197 on opt263 config): bit-exact spec (228 tokens), mean 4.8609 / median 4.8708 / 899.5 tok/s; slower than opt263b (4.8575/4.8551), rejected.

### Round 22 addendum 1: opt268 XSF128 fixed — small repeatable NEW BEST 4.849 ms / 903 tok/s

- Root cause found by b1-asf128fix22 agent: warm-step-0 hang was in fused draft-KV-writer module flag mismatch (writer `layer.cu.argv` lacked `-DFP8_XSF128=1` while maps selected sf128; mbarrier tx undercount by 768 B/stage). Fixed patch `01_xsf128_compact_act_scale_fixed.patch` adds `-DFP8_XSF128=1` to DraftKvWriter/FusedDraftKvWriter and gates `_wsf16_flag` T<=8.
- opt268 (opt263 config + fixed XSF128 patch + `DSV41_XSF128=1`, fresh cache r200): bit-exact spec ids/blocks + 8425 dump md5 all OK; mean **4.8486** / median **4.8524** / **903.1 tok/s**
- opt268b repeat cached: bit-exact spec + 8425 dump md5; mean **4.8492** / median **4.8479** / **902.8 tok/s**
- vs opt263/263b avg mean 4.8531 / median 4.8549 / 901.55 tok/s: mean avg −4.2 us, median avg −4.7 us, +1.4 tok/s. Small but repeatable and bit-exact; accepted. ASF128 fixed patch (`02_asf128_rebased_fixed.patch`) remains mutually exclusive and untested.

### Round 22 addendum 2: opt269-274 rejected; opt275 sparse tail bundle small repeatable NEW BEST 4.848 ms / 903.3 tok/s

- opt269/269b (b1-xtokkv22 `01_indexer_score_token_pack.patch`, `-DIS_TOKEN_PACK=3`; first compile failed indexer_topk static_assert SC::x==T, manually fixed to allow SC::x*IS_TOKEN_PACK==T): bit-exact spec (228 tokens), mean 4.8922 / median 4.8928 / 895.2 tok/s; +43 us slower, rejected (token-pack grid/register pressure outweighs shared decode).
- opt270 (b1-sched22 `01_b1_sched22_restricted_passes.patch`, flags `DSV41_STATIC_PLAN_DENSE_WQB_KV=1 DSV41_STATIC_PLAN_FULL_IQ_SWAP=1 DSV41_STATIC_PLAN_ATTN13_HCMIX_AR=1`, fresh cache r202): bit-exact spec (228 tokens), mean 4.8788 / median 4.8839 / 897.2 tok/s; +30 us slower combined, rejected (individual passes not isolated).
- opt271 (b1-host22 `01_reset_after_post_side_graph.patch`, `DSV41_RESET_AFTER_POST=1 DSV41_RESET_SIDE_GRAPH=1`, reuse r200): bit-exact spec (228 tokens), mean 4.8794 / median 4.8822 / 897.6 tok/s; +30 us slower, rejected.
- opt272/272b (b1-collective22 `01_hcp_flag_landing.patch` fuzz-applied + indentation fix, `DSV41_HCP_FLAG_LANDING=1`, fresh cache r203): bit-exact spec (228 tokens), mean 5.0517 / median 5.0541 / 867.0 tok/s; much slower (+200 us), rejected.
- opt273 (b1-weightbytes22/b1-asf128fix22 fixed ASF128 `01_asf128_head.patch` on opt263/ad22b66 code, `DSV41_ASF128=1`, fresh cache r204): bit-exact spec (228 tokens), mean 4.8556 / median 4.8620 / 901.8 tok/s; vs opt268 (4.8486/4.8524/903.1) worse; rejected (keep XSF128).
- opt274 (b1-split22 `01_rows64_wqa_iwqb.patch` + `02_plan_shadow_before.patch`, env `DSV41_FP8_ROWS64_NAMES=wq_b_part,wkv_part,wo_a_part,wq_a_part DSV41_FP8_ROWS64_WQA_REUSE_ONLY=1 DSV41_STATIC_PLAN_SHADOW_BEFORE=1`, fresh cache r205): bit-exact spec (228 tokens), mean 4.9127 / median 4.9163 / 891.4 tok/s; +63 us slower, rejected.
- **opt275/275b ACCEPTED (small NEW BEST)**: b1-sparse22 `03_sa_tail_barrier_ctx_rebased.patch` + `02_sa_dry_tail_clean_rebased.patch` + EXTRA `-DDSV41_SA_TAIL_CLEAN=1 -DSA_DRY_TAIL_CLEAN=1` on opt268 config (fresh cache r206):
  - opt275: bit-exact spec ids/blocks + 8425 dump md5; mean 4.8470 / median 4.8446 / 903.5 tok/s
  - opt275b repeat cached: bit-exact spec + 8425 dump md5; mean 4.8484 / median 4.8447 / 903.2 tok/s
  - vs opt268/268b avg mean 4.8489 / median 4.8502 / 903.0 tok/s: mean avg −1.2 us, median avg −5.5 us, +0.4 tok/s. Bit-exact repeatable; accepted.

### Round 22 addendum 3: opt276-288 rejected / bug history (best remains opt275)

- opt276 (b1-wsf16fix22 `01_moe_wsf16_compact_fix.patch`, `DSV41_MOE_WSF16=1`, fresh r207): hung at warm step; root cause flag typo `-DSV41_MOE_WSF16=1` (kernel compiled legacy reader vs compact maps -> mbarrier tx mismatch); agent fixed.
- opt277 (b1-draftfusion22 `01_presync_proj_dyn.patch`, `DSV41_PRESYNC_PROJ=1`, reuse r206): bit-exact spec (228), mean 4.8552 / median 4.8547 / 901.8 tok/s; slower than opt275, rejected.
- opt278 (b1-wgmma22 `01_wgmma_fp8_tile.patch`, `-DDSV41_WGMMA_FP8=1`, fresh r208): compiled (ptxas C7510 serialization warning) but all outputs NaN 0x7fff (81 sublayers non-finite), rejected; sent back to agent.
- opt279 (MOE_WSF16 compact after flag fix, fresh r209): `cudaErrorMisalignedAddress` in W2 trimmed scale reader (hop_ld_u32 at byte row offset); agent fixed to aligned 32-bit word + shift.
- opt280/280b (b1-collective22 `02_hop_prologue_barrier_hoist.patch` + `03_hcp_ssq_own_part.patch`, `DSV41_HOP_PROLOGUE_BARRIER_HOIST=1 DSV41_HCP_SSQ_OWN=1`, fresh r210): bit-exact spec + 8425 dumps; opt280 mean 4.8450 / median 4.8505 / 903.8, opt280b mean 4.8419 / median 4.8449 / 904.0; mean slightly better but median not consistently; mixed/tiny, not committed.
- opt281 (MOE_WSF16 compact alignment+word fix, fresh r211): runs but non-bit-exact (emitted 221 vs 228); root cause W13 512-B scale slot aliasing W2 1024-B slots in shared ring during W13→W2 transition; agent fixed to uniform 1024-B slots.
- opt282 (`DSV41_STATIC_SA_WINDOW_EARLY=0`, fresh r212): bit-exact spec (228), mean 4.9125 / median 4.9122 / 891.1 tok/s; +64 us slower, rejected.
- opt283 (MOE_WSF16 compact uniform-slot fix, fresh r213): bit-exact spec (228), mean 4.8607 / median 4.8620 / 900.9 tok/s; slower than opt275, rejected (no net gain from compact scales).
- opt284 (b1-sparse22 `01_sa_pv_fast_rebased.patch` + `04_sa_win_allstage.patch`, `-DSA_PV_FAST=1 -DSA_WIN_ALLSTAGE=1`, fresh r214): spec_output_ids equal & 8425 dump OK but spec_blocks differs (block5 draft token 12947 vs 285); non-bit-exact; rejected, opt284b killed.
- opt285 (`GRID_OVERRIDE=wp_part=2,4,1`, fresh r215): bit-exact spec (228), mean 4.8594 / median 4.8515 / 901.3 tok/s; slower, rejected.
- opt286/286b (b1-collective22 `03_hcp_ssq_own_part.patch` alone, `DSV41_HCP_SSQ_OWN=1`, fresh r216): bit-exact spec + 8425 dumps; opt286 mean 4.8413 / median 4.8311 / 903.2, repeat opt286b mean 4.8468 / median 4.8465 / 902.9; not repeatable, rejected.
- opt287 (b1-indexer22 `01/02/03_indexer_score_batch_*`, `-DDSV41_IS_BATCH=1`, fresh r217): bit-exact spec (228), mean 4.8792 / median 4.8836 / 897.4 tok/s; slower, rejected.
- opt288 (b1-draftfusion22 `02_draft_rows64.patch`, `DSV41_DRAFT_FP8_ROWS64_NAMES=wq_b_part,wkv_part`, fresh r218): failed assertion in FusedDraftKvWriter (`wkv grid (8,2,1) does not match N=512`); patch conflict, not run.
- Agent weightbytes22 audit: MoE MXFP4 scales are per-row 512B (cannot use 16-B prefix); `hc_fn_w` trim already active via HC_FN_TRIM; `sgu/sd` partially trimmed; WPROJ trim tested tied; remaining scale/padding savings small and/or already tested.

### Round 22 addendum 4: opt289-290 rejected; round22 final best opt275

- opt289 (b1-sched22 `01_b1_sched22_restricted_passes.patch`, only `DSV41_STATIC_PLAN_DENSE_WQB_KV=1`, fresh r219): bit-exact spec (228), mean 4.8895 / median 4.8891 / 895.6 tok/s; +41 us slower, rejected.
- opt290 (b1-wgmma22 fixed `01_wgmma_fp8_tile_v2.patch` + `-DDSV41_WGMMA_FP8=1`, fresh r220): no NaN now (sfb FP8_XSF_B stride fixed), but non-bit-exact (emitted 234 vs 228 tokens) and slower mean 4.926 / median 4.9296 / 897.2 tok/s; rejected (WGMMA numeric order differs from mma.sync e4m3 path; also ptxas C7510 serialization risk).
- Round22 closeout: all 14 agents completed; only repeatable bit-exact gains accepted were opt268 XSF128 fixed (24dc982), opt275 sparse tail clean bundle (45300ee); all other round22 candidates either slower, non-bit-exact, compile/runtime failed, or non-repeatable; best remains **opt275** mean 4.8470–4.8484 ms / median 4.8446–4.8447 / 903.2–903.5 tok/s, bit-exact.

### Round 23 addendum 1: opt291 GT_ISSUER_FREE small repeatable NEW BEST 4.842 ms / 904 tok/s

- r23-wgmma-golden23: confirmed WGMMA v2 non-bit-exact is intrinsic (`QGMMA.64x8x32.F32.E4M3.E4M3` internal K32 reduction tree differs from emulated 2x HMMA.16816 k16 pair; no scale folding hardware); also opt290 slower due ptxas C7510 full-drain serialization (`WARPGROUP.DEPBAR.LE gsb0,0x0` after every QGMMA, not spills, REG254/STACK32); no practical bit-exact WGMMA variant. Proposed GT_ISSUER_FREE mirroring FP8_ISSUER_FREE for gemm_tile.
- **opt291/291b (b1-wgmma-golden23 `01_gt_issuer_free.patch` + EXTRA `-DGT_ISSUER_FREE=1` on opt275 config, fresh cache r221)**:
  - opt291: bit-exact spec ids/blocks + 8425 dump md5 all OK; mean **4.8446** / median **4.8413** / **903.8 tok/s**
  - opt291b repeat cached: bit-exact spec + 8425 dump md5; mean **4.8399** / median **4.8415** / **904.5 tok/s**
  - vs opt275/275b avg 4.8477 mean / 4.8447 median / 903.35 tok/s: mean avg −5.5 us, median avg −3.3 us, +0.8 tok/s. Small repeatable bit-exact win; accepted.

### Round 23 addendum 2: opt292-296 (MOE_XSF128 small new best 4.840 ms / 904.5 tok/s)

- opt292 (`DSV41_MARKOV_TCACHE=0 DSV41_MARKOV_HALF_TRAVERSE=1`, reuse r221): bit-exact spec (228), mean 4.9331 / median 4.9449 / 886.9 tok/s; slower +93 us, rejected.
- opt293 (FUSE stack patches 01-04, `FUSE=1 DSV41_FUSE_ALLOW_LEGACY_KV=1 DSV41_FUSE_SHARE=1 DSV41_DEFER_BUILD=0 DSV41_FUSE_OUTLINE=1 EXCLUDE=sa`, fresh r222): mean 6.9346 / median 6.9417 / 602.8 tok/s, output/spec mismatch (0 emitted 228); spills/boundary cost, rejected.
- opt294/opt296 (`02_moe_xsf128_scale_maps.patch`, `DSV41_MOE_XSF128=1`, fresh r223/r225): first opt294 hung (W2 loader `mbar_expect` H_BYTES still SF_CHUNK 512 vs sf128 box 128, agent fixed to HOP_MOE_SF_B); opt296/296b bit-exact spec ids/blocks + 8425 dump md5; opt296 mean 4.8410 / median 4.8392 / 904.2, repeat opt296b mean 4.8386 / median 4.8426 / 904.9.
  - vs opt291/291b avg 4.84225 mean / 4.8414 median / 904.15 tok/s: mean avg −2.5 us, median ~flat, +0.4 tok/s. Bit-exact repeatable small win; accepted as opt296.
- opt295 (`04_pdl_order_moe_first.patch`, `DSV41_PDL_ORDER_MOE_FIRST=1`, fresh r224): bit-exact spec (228), mean 4.8674 / median 4.8737 / 899.7 tok/s; slower, rejected.

### Round 23 addendum 3: opt297-302 rejected

- opt297 (r23-indexer-topk23 `01_indexer_topk_perlane_hist.patch`, `-DIT_PLH_HIST=1`, fresh r226): bit-exact spec (228), mean 4.8630 / median 4.8497 / 899.0 tok/s; slower ~24 us, rejected.
- opt298 (`DSV41_WOB_EPI_PUBLISH=1` retest on opt296 config, fresh r227): bit-exact spec (228), mean 5.8253 / median 5.8199 / 752.1 tok/s; huge regression, rejected (old negative confirmed after current epilogue/SA changes).
- opt299 (r23-cluster-tma23 `01_tp_slot_shard.patch`, `DSV41_TP_SLOT_SHARD=wkv`, fresh r228): bit-exact spec (228), mean 5.9072 / median 5.9077 / 742.1 tok/s; NVLS/gather/barrier overhead dominates, rejected.
- opt300 (r23-sass-micro23 `05_stack_all.patch` = key2 PRMT + SA_DIV8 + IS_ROW_LDS128 + E8M0_MUL, fresh r229): bit-exact spec (228), mean 4.8402 / median 4.8368 / 904.5 tok/s; tie/no clear gain vs opt296 (4.8398/4.8409/904.55), not committed.
- opt301 (r23-moe-gap23 `01_routed_ring_opts_clean.patch` + `-DSWIGLU_DECOUPLE=1 -DSWIGLU_W2_ALIGN_LOADER=1`, fresh r230; patch 03 prefetch failed to apply due opt296 swiglu context): runtime CUDA unspecified launch failure at block launch, rejected/bug.
- opt302 (r23-attn-dataflow23 `01_sa_pv_swapab_fast` + `02_sa_tail_fac` + `05_sa_expf_identity` + `04_woa_fused_swa`, `DSV41_WOA_FUSED_SWA=1` + flags, fresh r231): bit-exact spec (228), mean 4.8639 / median 4.8600 / 900.2 tok/s; slower +25 us, rejected.

### Round 23 addendum 4: opt303 POST_HOT_LAUNCH small repeatable NEW BEST 4.838 ms / 905.0 tok/s

- opt303/303b (r23-graph-host23 `01_post_hot_launch_rebased.patch`, `DSV41_POST_HOT_LAUNCH=1` on opt296 config, reuse r225): replays per-n post graph immediately after verify wait before .tolist snapshots; bit-exact spec ids/blocks + 8425 dump md5.
  - opt303 mean 4.8384 / median 4.8308 / 904.8 tok/s; repeat opt303b mean 4.8379 / median 4.8369 / 905.0 tok/s
  - vs opt296/296b avg 4.8398 mean / 4.8409 median / 904.55 tok/s: mean avg −1.7 us, median avg −7.1 us, +0.35 tok/s. Small repeatable bit-exact win; accepted.

### Round 23 addendum 5: opt304 rejected; opt305 draft rows64 fix small repeatable NEW BEST 4.833 ms / 906.2 tok/s

- opt304/304b (r23-indexer-topk23 `02_indexer_score_full_pages.patch`, `-DIS_FULL_PAGES=1 -DIS_PAGE_PREFETCH=2`, fresh r232): bit-exact spec + 8425; opt304 mean 4.8355 / median 4.8386 / 905.6, repeat opt304b mean 4.8545 / median 4.8346 / 902.0; not repeatable (mean worse), not committed.
- opt305/305b (r23-draft-spec23 `02_draft_rows64_fix.patch`, `DSV41_DRAFT_FP8_ROWS64_NAMES=wq_a_part,wq_b_part,wkv_part`, fresh r233): fixes FusedDraftKvWriter rows64 assertion; bit-exact spec ids/blocks + 8425 dump md5; opt305 mean 4.8342 / median 4.8385 / 905.8, repeat opt305b mean 4.8309 / median 4.8404 / 906.6.
  - vs opt303/303b avg 4.83815 mean / 4.83385 median / 904.9 tok/s: mean avg −5.6 us, tok/s +1.3; median slightly worse (+5 us) but mean/tok/s repeatable; bit-exact; accepted as opt305.
- AF-separation feasibility (5 agents afd-arch/comm/kernel/model/impl): unanimous **NOT VIABLE for B=1** (strict serial attn→MoE chain, no overlap; fewer GPUs per pool increases per-rank bytes; 4+4 MoE floor alone ≥ verify; 2+6 TP6 unsupported/capacity; intra-device 1 CTA/SM no co-residency + SM split slows active phase; PDL overlap 0.75ms lost; FUSE opt293 6.93ms). Only possible future angle B>1 cross-request pipelining; B=1 keep TP8 alternating PDL chain.

### Round 25 attention addendum 1: opt306-310; opt310 SA_PV_NOSKIP/ROLL small repeatable NEW BEST 4.831 ms / 906.5 tok/s

- opt306 (`attn-bw-mem25/01_kv_l2_hint.patch`, `-DKV_L2_HINT=1`, fresh r234): runtime `CUDA error: an illegal instruction was encountered` (PTX cache hint on sm_90 path); rejected/needs fix.
- opt307/307b (`r23-graph-host23/02_draft_stage0_w_prefetch_rebased.patch`, `DSV41_DRAFT_W_PREFETCH=1`, reuse r233): first mean 4.8288 / median 4.8410 / 906.9 but repeat mean 4.8564 / median 4.8611 / 901.8; non-repeatable, rejected.
- opt308/308b (`attn-bw-task25/01_gemm_tile_rows32_draft_woa.patch`, `DSV41_DRAFT_WOA_32X2=1`, fresh r235): bit-exact; opt308 mean 4.8299 / median 4.8314 / 906.8, repeat opt308b mean 4.8360 / median 4.8293 / 905.1; not repeatable mean, rejected.
- opt309 (`attn-bw-algo25/03_is_cand_skip.patch`, `-DIS_CAND_SKIP=1`, fresh r236): bit-exact spec (228), mean 4.8484 / median 4.8601 / 902.9; slower ~17 us, rejected.
- **opt310/310b ACCEPTED (small NEW BEST)**: `attn-bw-issue25/01_sa_pv_noskip_roll.patch` + EXTRA `-DDSV41_SA_PV_NOSKIP=1 -DDSV41_SA_PV_ROLL=1` on opt305 config (fresh cache r237):
  - opt310: bit-exact spec ids/blocks + 8425 dump md5; mean 4.8291 / median 4.8255 / 906.9 tok/s
  - opt310b repeat cached: bit-exact spec + 8425 dump md5; mean 4.8325 / median 4.8314 / 906.1 tok/s
  - vs opt305/305b avg 4.83255 mean / 4.83945 median / 906.2 tok/s: mean avg −1.8 us, median avg −11.0 us, +0.3 tok/s. Small repeatable bit-exact win; accepted.
- Other attention-agent (round25) findings: 5 agents completed. mem25 true HBM attention ~0.44 TB/s (L2-level 0.59–0.65), bottleneck serial/task/issue not HBM; wgmma25 bit-exact WGMMA no-go (QGMMA K32 tree differs; golden-gated not worth); task25 draft wo_a rows32 not repeatable; issue25 delivered SA_PV_NOSKIP/ROLL (accepted), gemm_fp8 loader poll/roll + hcp_roll patches untested; algo25 delivered indexer hoist/SA_NOSPLIT/IS_CAND_SKIP (IS_CAND_SKIP rejected).

### Round 25 attention addendum 2: opt311 FP8 loader poll-relaxed + roll NEW BEST 4.810 ms / 910.3 tok/s

- opt311/311b (attn-bw-issue25 `02_gemm_fp8_loader_poll_roll.patch`, EXTRA `-DDSV41_FP8_POLL_RELAXED=1 -DDSV41_FP8_LOADER_ROLL=1` on opt310 config, fresh cache r238):
  - opt311: bit-exact spec ids/blocks + 8425 dump md5; mean **4.8004** / median **4.8041** / **912.0 tok/s**
  - opt311b repeat cached: bit-exact spec + 8425 dump md5; mean **4.8193** / median **4.8023** / **908.6 tok/s**
  - vs opt310/310b avg 4.8308 mean / 4.82845 median / 906.5 tok/s: mean avg **−21.0 us**, median avg **−25.2 us**, **+3.8 tok/s**. Bit-exact repeatable win; accepted.

### Round 25 attention addendum 3: opt312 rejected; opt313 indexer hoist small repeatable NEW BEST 4.799 ms / 912.25 tok/s

- opt312 (`attn-bw-issue25/03_hcp_roll_ea.patch`, `-DDSV41_HCP_ROLL_EA=1`, fresh r239): bit-exact spec (228), mean 4.8467 / median 4.8303 / 903.6 tok/s; slower +25 us, rejected.
- opt313/313b (`attn-bw-algo25/01_plan_indexer_hoist.patch`, `DSV41_STATIC_PLAN_INDEXER_HOIST=1`, fresh r240; on opt311 config): bit-exact spec ids/blocks + 8425 dump md5; opt313 mean 4.7983 / median 4.8003 / 912.5 tok/s; opt313b mean 4.7992 / median 4.7996 / 912.0 tok/s.
  - vs opt311/311b avg 4.80985 mean / 4.8032 median / 910.3 tok/s: mean avg −11.1 us, median avg −3.3 us, +1.95 tok/s. Repeatable bit-exact win; accepted as opt313.

### Round 25 addendum 4: opt314-317 rejected

- opt314 (`attn-bw-algo25/02_sa_nosplit.patch`, `DSV41_SA_NOSPLIT=1`, fresh r241): mean 5.4705 / median 5.4670 / 808.8 tok/s; much slower, rejected.
- opt315 (`r23-attn-dataflow23/02_sa_tail_fac.patch`, `-DDSV41_SA_TAIL_FAC=1`, fresh r242): bit-exact spec (228), mean 4.8130 / median 4.8219 / 909.8 tok/s; slower ~14 us, rejected.
- opt316 (`STATIC_CNT_POLL_NS=0 STATIC_POLL_NS=64` in EXTRA, fresh r243): bit-exact spec (228), mean 4.8202 / median 4.8234 / 908.3 tok/s; slower ~21 us, rejected.
- opt317 (`DSV41_MARKOV_L2_PIN_MB=0`, reuse r240): bit-exact spec (228), mean 4.8100 / median 4.8040 / 910.5 tok/s; slower ~10 us, rejected.

### Round 25/26 addendum: opt318-323 rejected; structural analysis conclusions

- opt318 (struct-kernel26 `01_g_grid_constant.patch`, `DSV41_G_GRID_CONSTANT=1`, fresh r244): bit-exact spec (228), mean 4.8350 / median 4.8199 / 905.8 tok/s; slower than opt313, rejected.
- opt319 (`-DIS_FUSED_TOPK=1`, fresh r245): bit-exact spec (228), mean 4.9715 / median 4.9763 / 880.9 tok/s; slower, rejected.
- opt320 (conf dump patch, 80-block SPEC=80 PROFILE=0, `DSV41_SPEC_CONF_DUMP`, reuse r240): produced 80 conf_b*.npz + 354 golden tokens. Offline ROC with real `mtp.2.confidence_head.proj`: effective AUC c≤1 ~0.84, c≤3 ~0.77; combined confidence + logit/streams features gives T=2 policy best ~+2.8%, T=4 ~+1.9% (80-block LOO), lower than earlier +3–6% estimate; adaptive T remains possible but moderate (+2–4%).
- opt321 (manual `iwq_b rows64=_r64("iwq_b_part")`, `DSV41_FP8_ROWS64_NAMES=wq_b_part,wkv_part,wo_a_part,iwq_b_part`, fresh r246): bit-exact spec (228), mean 4.8477 / median 4.8301 / 903.4 tok/s; slower, rejected.
- opt322/323 (impl-iqfuse26 `01_iq_epilogue_fuse.patch`, `DSV41_IQ_EPILOGUE_FUSE=1`): opt322 compile static_assert (fused iwq_b BUF_SLOTS slot1=freqs treated as PARTS); agent fixed `PARTS = IQ_FUSE ? -1 : ...`; opt323 runs bit-exact (spec ids/blocks + 8425 md5) but mean 4.8417 / median 4.8435 / 904.5 tok/s; slower ~43 us, rejected.
- Structural (6 agents): adaptive T is main non-logit structural lever (+2–4% measured ROC); golden-gated precision options: Markov INT8+bf16 top-K refine (−25–45us), target head FP8+refine (−25–38us); attention/indexer bit-exact fast path identified but iq fusion and iwq_b rows64 were negative; persistent/AFD/batching not useful for B=1.

### Round 27 addendum: opt324 token-pack v2 rejected; adaptive T implementation progress (opt325-327)

- opt324 (impl-iscore26 `01_indexer_score_token_pack_v2.patch`, `-DIS_TOKEN_PACK=3`, fresh r249): bit-exact spec (228), mean 4.8264 / median 4.8193 / 907.2 tok/s; slower than opt313, rejected.
- opt325 (impl-adaptivet26 `01_adapt_t4_core.patch` + `02_postn_adaptive_cap.patch`, `DSV41_ADAPT_VERIFY=1 DSV41_ADAPT_FORCE_T=6`, fresh r250): bit-exact spec ids/blocks + 8425 md5; mean 4.8050 / median 4.8058 / 911.1 tok/s; +5 us adaptive overhead vs opt313.
- opt326 (`FORCE_T=4` first run): fell back to T=6 due `[adapt-t] disabled at plan/capture: KeyError('rebind: no buffer slot or tensor map reads graph tensor eg_emb')`; agent fixed eg_emb pre-bind (EG_NX_INK path skip).
- opt327 (`FORCE_T=4` after fix): T=4 path actually ran: built 40 MoE rows_variant(4), captured G4 verify graph, emitted 166 tokens over 48 blocks, first 167 output ids equal reference prefix (golden token sequence invariant); target_verify span 4.6635->4.1826 ms (−0.481 ms), but host forced to wait draft tail for pinned score: draft_forward_including_refill 0.0053->0.3893 ms (+0.384 ms), net wall 4.7992->4.7133 ms (−0.086 ms); debug score=nan was only because FORCE_T bypassed auto score read.
- impl-adaptivet26 delivered `03_adapt_runtime_rows.patch` (runtime `topk_route RT_ROWS` via device `rows` tensor in the single T=6 verify graph + draft-tail DeviceDecision kernel + `DSV41_ADAPT_RUNTIME_ROWS=1`, `DSV41_ADAPT_CONF_THRESH=auto`; no host draft-tail wait / no variant reset barrier); testing started as opt328.

### Round 27 addendum 2: opt328-342 adaptive runtime-rows + fused scorer (small positive, golden-stream invariant)

- Correction to opt325 note above: opt325's `[adapt-t] disabled at plan/capture: KeyError(... eg_emb)` meant adaptive was OFF; opt325 was pure opt313 baseline (4.8050 / 911.1 / target_verify 4.665? profile 4.673), not "+5 us adaptive overhead".
- opt329 (patch 01+02+03 fresh r252, FORCE_T=4 DEBUG=1): runtime-rows T=4 ran; 166 emitted tokens / 167 IDs exact prefix of opt132; draft tail wait gone (draft_forward_including_refill 0.0055 ms vs opt327 0.389 ms); profile hostwall 4.684 ms (T=4-only block time, lower token/block).
- opt330 (auto conf3 thr 0.186 DEBUG=1, r252): 10 T4/48; 4.875/897.9 hostwall 4.875? profile hostwall 4.875 / elapsed 0.1181; output 229 IDs prefix exact; block-level T4 target_verify ~4.37 vs T6 ~4.735 (~0.35 ms saved/T4 block, less than -0.51 model).
- opt331 (same auto DEBUG=0, r252): profile hostwall 4.8144 / 909.2 tok/s / target_verify 4.674; 229 ids prefix; T4 savings cancelled by ~0.09-0.10 ms adaptive machinery overhead.
- opt332 (FORCE_T=6 runtime rows r252): hostwall 4.9046 / 892.6 / target_verify 4.7613 → fixed overhead ~0.10 ms/block (15-op scorer torch chain + separate decision node + RT_ROWS loads).
- opt333 (ADAPT_VERIFY=0 on patched tree, cache r251): hostwall 4.8037 / 911.6 / target_verify 4.6727 = baseline; opt337 repeat 4.8074 / 911.0 / 4.6747.
- impl-adapt26b delivered patch04 (`04_fused_scorer_decision.patch`, md5 b456e8da96238708ad4f52e23e111c3a, Python only) replacing `_AdaptScorer.run()` + `DeviceDecision` with one Triton kernel (hidden bf16 chain rows 0..3, markov emb, fp32 dot, finite/threshold/force decision, writes rows_dev/cap_dev/mapped-pinned t_host/score) and `04a_topk_hoist_rows_ptr.patch` (md5 873ecba75e785f98c5337664dea545ff, C++ hoist; untested, needs fresh cache).
- opt334 (patch04 auto DEBUG=1, r252): scores match old implementation to printed digits (block0 -1.21239, block1 0.44451, block2 2.63492, 10 T4/48); 4.7942 / 913.3 / target_verify 4.6531; 229 IDs prefix exact.
- opt335 (patch04 auto DEBUG=0): 4.7908 / 913.3 / target 4.6434; opt338 repeat: 4.7822 / 915.5 / target 4.6461; 229 IDs prefix exact. vs baseline opt333/337 avg 4.8056 / 911.3 → mean ~-0.019 ms, +3.1 tok/s (+0.34%), small repeatable.
- opt336 (conf_mean03 thr 0.74 DEBUG=0): 4.8746 / 898.5 / target 4.7314 with block8 launch 6.0 ms transient; rerun opt339 (same +DEBUG=1): 4.7904 / 914.2 / target 4.6506, score block0 mean=1.20237 (matches offline), 4 T4 (blocks 3,9,15,24 positions 28008/28033/28042/28071) / 44 T6; transient confirmed.
- opt340 (SPEC=80 conf_mean03 thr 0.74): output 355 IDs identical to opt132_s80 baseline (golden sequence equal; spec_blocks boundary differs at 6 blocks [3,9,10,56,57,62] accept_len differ, ids equal); block8 had 162.6 ms external stall so profile invalid (354 emitted tokens over 80 blocks).
- opt341 (SPEC=80 clean repeat, same config): per-block launch **4.76 ms avg over 80** vs opt342 baseline SPEC=80 **4.79 ms avg over 80**; profile 4.7973 / 912.6 / target 4.6585 vs opt342 profile 4.8022 / 911.8 / target 4.6732; ids equal baseline 355/355. Net ~-0.6% (approx +5 tok/s at 80-block policy).
- t4attn26 analysis: T=4 attention row-idle only affects per-token nodes (~148 MB L2-level saved/block), static schedule span delta ~0-4 us/40 layers, modeled wall ~0-60 us/block (central 20-30 us on T4 blocks only); high integration risk for low payoff, draft patch `agents/t4attn26/patches/01_attn_runtime_rows.patch` (md5 790a749a4fb17d10c30912e057c1135b) not integrated/tested.
- Status: committed best remains opt313 (`9cf188c`, 4.7983 ms / 912.5 tok/s, bit-exact spec+dump); adaptive 01+02+03+04 patch stack is uncommitted on remote working tree (plus `adapt_t_graph.py` untracked) and gives ~+0.3-0.6% with golden-token stream invariant (not bit-exact spec_blocks/dump on T4 blocks). Stopped experiments per user request after opt342.

### Round 27 addendum 3: Golden-gated policy experiments (opt343-357; adaptive + Markov INT8 tcache)

User accepted golden-gated policy: draft bit-exact not required; target output golden stream/quality + throughput gate. Baseline opt313/opt337/opt342: 4.804-4.807 ms / 911-912 tok/s (48-block), SPEC=80 launch avg 4.79 ms, 355 IDs.

- opt343 (`struct-golden26/03_markov_int8_plain.patch`, `DSV41_MARKOV_INT8=1`, r251): int8 31.6MiB; draft tokens/acceptance identical (229 ids prefix, accept_lens equal), but hostwall 4.8195 / 908.3 / tv4.6923 (~18 us slower); rejected (dp4a compute slower than bf16 TC; patch also silently disabled Markov tcache).
- opt344 (`DSV41_HEAD_FP8=1`): run_e2e40_h100.sh line 148 hardcoded HEAD_FP8=0 -> no-op baseline 4.8059/911.2; patched script to `${DSV41_HEAD_FP8:-0}`.
- opt345 (target head FP8 actually enabled, r254): hostwall 4.7876 / tv4.6501 (~16-22 us faster) BUT output diverged at token40 (253 IDs, prefix 40) -> golden gate fail.
- draft-golden26 `01_markov_int8_tcache_on_current.patch` (md5 31e7f638dd3a4cf97df1d0be6b37331d) re-enables 512-slot Markov token cache on int8 path + optional INT8 blocks grid.
  - opt346: 4.7812 / 915.9 / tv4.6472, 229 ids prefix, accept_lens equal; opt347 repeat: 4.7783 / 916.3 / tv4.6434. Mean ~-0.026 ms / +4.8 tok/s (+0.52%) vs baseline; ACCEPTED golden-gated.
  - opt352 (`MARKOV_INT8_BLOCKS=264`): 4.7773 / 916.3 / tv4.6326 (marginal -1..4 us, maybe noise).
- wgmma-golden26 draft parts: opt348 (`WO_A_PARTS=4 + WKV_PARTS=5`) hostwall 4.8057/tv4.6648; opt349 (`WO_A_PARTS=4` only) 4.7821/tv4.641; BOTH acceptance dropped 228->222 emitted tokens/48 blocks (ids prefix 223) -> rejected. WKV_PARTS=5 alone slowed +23us per agent.
- opt350 (combined adaptive runtime-rows auto conf3 @ f32 default + Markov int8+tcache, r252): 4.7573 / 920.4 / tv4.6157, 229 ids prefix exact; best combined 48-block. opt351 repeat had external block8 216ms stall (clean 23-block mean 4.7682).
- opt353 (`draft-golden26/02_proj_fast_tc.patch` md5 87cb0e079bd6f4e41bc41d9f24b2012c, `DSV41_PROJ_FAST=1`, r251): 4.7767 / 916.8 / tv4.6428 vs Markov-int8-only 4.7798/4.645 -> neutral 0-3 us; fast symbol confirmed in built .so; not adopted.
- opt354 (`wgmma-golden26/02_ring64_pack.patch` md5 323190d107232aaed725082f917a4435, `-DDSV41_RING64_PACK=1`, fresh r255, combined config): 4.8705 / 899.0 / tv4.7152 (+113 us hostwall/tv), golden tokens; REGRESSED due layout-switch __syncthreads+ring_reinit at every 128<->64 switch destroying cross-task preload overlap; patch marked rejected.
- opt355 (SPEC=80 combined conf3 auto + Markov int8, r252): launch avg 4.72 ms/80; profile 4.781 / 915.9 / tv4.6427; output 349 IDs = golden prefix of baseline 355 (6 fewer emitted tokens due conf3 T4 truncation over 80 blocks).
- opt356 (SPEC=80 combined conf_mean03 thr0.74 + Markov int8): ids **355 == baseline 355 exact**; clean profile mean 4.7702 / tv~? (external stalls inflated run avg).
- opt357 (48-block combined conf_mean03 thr0.74 + Markov int8): 4.7646 / 918.8 / tv4.6311, 229 ids prefix exact. Current golden-gated best ≈ 4.76 ms / 919-920 tok/s (+0.8-0.9% vs baseline) with golden output stream (mean03 thr0.74 preserves full 355 IDs on 80 blocks); committed bit-exact best remains opt313 9cf188c.
- wgmma-golden26 designs: WGMMA/FP8 async NO-GO (ptxas C7510 serialization, attention not issue-bound); T=4 attention skip confirmed ~0 us span; e4m3 indexer_score rewrite NO-GO on Hopper (no native e4m3 MMA, F2FP overhead); sample-pivot exact-fallback topk design (no patch yet, est -30..-95 us/block); cross-GPU position-sharded indexer exact merge (~-100-200 us, weeks).
- draft-golden26 rejected: fewer Markov steps / fixed T4/T5 / skip draft stage / vocab restrict / int4 Markov / draft head FP4 / host waits. Ready ideas: post-verify main_proj fast (tested neutral), draft MOE MXFP4->E4M3 rebase (agent running), target head FP8+top-K bf16 refine (agent running).

### Round 27 addendum 4: opt358-366 draft E4M3 accepted (+9us) and head FP8 refine bring-up

- draft-e4m3-26 `01_draft_moe_e4m3_rebased.patch` (md5 406c9606c7f02803185cc9bf4cd191b1; draft-only exact e2m1->e4m3 expansion, env DSV41_DRAFT_MOE_E4M3=1, +960 MiB/rank):
  - opt358 compile fail: hop_mx_gemm_e4m3_w13 undefined in target attn0 (helper inserted inside #if HOP_MOE_TRIM; agent moved after #endif); opt360 then failed in gemm_tile due coordinator restoring pre-ring64 runtime.cuh snapshot by mistake; fixed by restoring agent base_new (ring64-compatible) then applying v2.
  - opt361: hostwall 4.7697 / 918.2 tok/s / tv4.6379, 229 ids prefix, accept_lens equal baseline; opt362 repeat: 4.7722 / 917.5 / tv4.6385. vs Markov INT8+tcache alone avg 4.7798/916.1/tv4.6453 -> ~-9 us, +2 tok/s (+0.2%); accepted golden-gated optional (does not harm; bit-identical acceptance on 48 blocks).
  - opt363 (combined adaptive mean03 thr0.74 + Markov int8 tcache + draft e4m3, r259): 4.7712 / 917.7 / tv4.640, prefix 229; not additive vs opt357 4.7646/918.8 (noise/overhead ~+6us).
  - opt359 failed compile (old e4m3 patch applied while launching).
- head-refine26 `01_head_fp8_refine.patch` (target FP8 head + exact bf16 top-K refine K=16, env DSV41_HEAD_FP8=1 DSV41_HEAD_FP8_REFINE=1): initial compile failed `exchange_offset undefined in device code` in residual_add.cuh; v2 md5 c77f67e3220a5640fa03a0930cfc9e8d passes template-arg offsets. opt365 failed static_host check `buf.27 (head_cand): exchange buffer reset at each launch; STATIC_NO_START_BARRIER needs its reader to re-arm it`; coordinator fixed remote: out_buffer by_reader=True + unconditional `rearm16(p)` in head_refine_reduce_task loop. opt366 runs, GOLDEN EXACT (229 ids prefix equal, reset-active 3 plans built) but SLOW: hostwall 4.854 / 902.3 tok/s / tv4.7178 vs baseline 4.8037/911.6/tv4.6727 (+50 us hostwall, +45 us tv) -> refine nodes overhead ~+60us instead of modeled 4-7us; agent resumed to optimize (K/schedule/fusion).

### Round 27 addendum 5: opt367-374 head refine K=4/v4, sample-pivot rejection, accepted golden-gated stack committed

- head-refine26 v2 K=4 (opt367): 4.794 / 913.3 / tv4.6615, 229 ids prefix exact -> small win (~+10 us vs baseline).
- opt369 (adaptive mean03 + Markov INT8+tcache + draft E4M3 + head refine v2 K4, r263): 4.7633 / 919.4 / tv4.6233, 229 ids prefix exact; opt371 repeat: 4.7651 / 919.0 / tv4.6280, prefix exact.
- opt370 (`wgmma-golden26/03_it_sample_pivot.patch`, md5 e75545ae..., -DDSV41_IT_SAMPLE_PIVOT=1, r264): golden exact (229 prefix) but SLOW: 4.8474 / 903.5 / tv4.7111 (+84 us hostwall/tv). wgmma-golden26 SASS diagnosis: out-of-line helper 973 instr incl 127 branches/21 ATOMS/8 BAR.SYNC/2 STL, bracket scan ~116 instr/uint4 vs branchless baseline two passes; rejected/do-not-enable.
- opt372 (head refine v3 K16, r265): golden exact but much slower 4.9351 / 887.4 / tv4.8028 (+131 us); cuobjdump showed REG246 STACK160 from v3 insertion/warp-pop local arrays; v3 rejected.
- head-refine26 v4 (md5 98e80c3ee34c6fa03873be5820e83d05, register-only topk, default K=4, disjoint SM schedule hx_q,head_part,head_sent,head_topk,logits,logits_am,head_cand,head_refine_ids):
  - opt373 (v4 baseline K4, fresh r266): 4.795 / 912.9 / tv4.6611, 229 ids prefix exact, ~+9 us vs baseline.
- CLEAN ACCEPTED STACK re-applied to reset tree (opt313 9cf188c base):
  1) adaptive 01_adapt_t4_core + 02_postn_adaptive_cap + 03_adapt_runtime_rows + 04_fused_scorer_decision (env DSV41_ADAPT_VERIFY=1 DSV41_ADAPT_RUNTIME_ROWS=1 DSV41_ADAPT_SCORE=conf_mean03 DSV41_ADAPT_CONF_THRESH=0.74)
  2) Markov int8 + tcache (struct-golden26 03_markov_int8_plain + draft-golden26 01_markov_int8_tcache_on_current; DSV41_MARKOV_INT8=1)
  3) draft E4M3 (draft-e4m3-26 01_draft_moe_e4m3_rebased v2 md5 406c9606...; DSV41_DRAFT_MOE_E4M3=1)
  4) head FP8+refine v4 (head-refine26 01_head_fp8_refine md5 98e80c3e...; DSV41_HEAD_FP8=1 DSV41_HEAD_FP8_REFINE=1; K default4; run_e2e40_h100.sh HEAD_FP8 override kept)
  Rejected excluded: ring64 pack, sample-pivot topk, draft WOA/WKV parts, PROJ_FAST, head fp8 no-refine, markov int8 plain-only.
- **opt374 (clean accepted stack, all env on, fresh r267): hostwall 4.7443 ms / 922.8 tok/s / target_verify 4.6043 ms, 229 IDs prefix exact.** vs opt313 4.7983-4.7992 ms / 912.0-912.5 tok/s: ~-0.054 ms, +10.3 tok/s (+1.1%). Golden-gated output stream matches baseline prefix; internal spec_blocks/dumps differ on adaptive T=4 blocks. ACCEPTED and committed as golden-gated best config (default env still opt313 bit-exact).

### Round 27 addendum 6: opt375-385 follow-ups (80-block gate, ablations, 3-level T=2/T=4/T=6, 04a hoist)

- opt375 (accepted stack opt374 env, SPEC=80 clean, r267): launch avg 4.72 ms/80; profile 4.7486 ms / 922.1 tok/s / tv4.6098; 355 IDs == opt132_s80 baseline exact (no stalls). Confirms ~+1.1% vs opt313.
- opt376/377 (ablation: DSV41_DRAFT_MOE_E4M3 unset, all else accepted, r268): 4.7675/918.6/tv4.6291 and 4.7921/913.8/tv4.6499, 229 prefix exact; opening E4M3 (opt374/375/378) 4.744-4.757 seems ~10-20us faster though run noise ~±15us; keep E4M3 enabled.
- opt378 (accepted stack + MARKOV_INT8_BLOCKS=264, r267): 4.7563/920.6/tv4.6135; neutral vs default132, keep default.
- Added optional conf_min01/conf_mean01 scorer modes + configurable t_low/mid/thresh2 (patch saved locally agents/adapt-3level/03_t2_3level.patch, not committed):
  - offline 3-level T=2/T=4/T=6 policy conf_min01: T2 if score<=-0.164 (n=7/80), T4 if <=0.10 (n=4/80), else T6, zero calibration token loss; modeled +1.43% at dT2=-0.575ms (measured FORCE_T=2 opt381 tv4.098 vs T6 4.673, delta -0.575; 100 IDs prefix exact), dT4=-0.35ms.
  - opt381 FORCE_T=2 (runtime rows=2, cap=1) works, prefix exact; opt382 3-level auto DEBUG=1: 4.7355/924.6/tv4.5921, Tdist first48 {6:43,2:3,4:2}, prefix exact. opt383 repeat: 4.7484/922.3/tv4.6157. opt384 SPEC=80 3-level: launch 4.72 avg, profile 4.7742/917.1/tv4.6372 but 355 IDs exact baseline. No clear gain over committed opt374 mean03 policy within run noise; higher T=2 token-loss sensitivity; not committed.
- opt385 (impl-adapt26b 04a_topk_hoist_rows_ptr.patch on top of accepted stack, fresh r269): 4.762/919.3/tv4.6155, 229 prefix exact; no clear gain vs opt374/375, not committed; experimental changes saved/reverted to committed 4a2c127.
- Current committed best remains 4a2c127 (opt374/375: 4.744-4.749 ms / 922-923 tok/s, 355 golden IDs exact on 80 blocks).

### Round 27 addendum 7: opt386-389 (extra repeats, head K=2, ring64-packing v2)

- opt386 (repeat committed final config, r267): 4.7669 ms / 918.8 tok/s / tv4.6323, 229 prefix exact; run-noise shows final config ~4.74-4.77 ms / 919-923 tok/s.
- opt387/388 (head refine K=2): opt387 48-block 4.7337 / 925.0 / tv4.5919 (229 prefix); opt388 SPEC=80 4.7623 / 919.5 / tv4.6218, 355 IDs == baseline exact. No confirmed gain vs K=4 (opt375 4.7486/922.1/tv4.6098); K=2 narrower top-K coverage/risk, keep K=4.
- opt389 (`wgmma-golden26/04_ring64_pack2.patch`, md5 65c994a90d817c237a12ca12e9a021d0, -DDSV41_RING64_PACK2=1, fresh r270, PREFILL_MAX default6): runs no hang, golden exact (229 prefix), but still slower: 4.7998 / 912.4 / tv4.6626 vs final ~4.744-4.767 / 919-923 / tv4.604-4.632 (+40-55 us). Pack1 4.8705 -> pack2 recovered ~70 us but did not cross baseline; rejected (likely KernelLocals/register pressure or packed prefill crowding/extra handoff cost). Remote tree reverted to clean 4a2c127.
- Best committed remains 4a2c127 (opt374/375: 4.744-4.749 ms / 922-923 tok/s, +1.1% vs opt313, golden 355 IDs exact on 80 blocks).

### Round 27 addendum 8: opt390-392 target numeric K-splits (all rejected: divergence and/or no gain)

- opt390 (WO_A_PARTS=4 on final stack, fresh r271): hostwall 4.8914 / tps945.9 (longer emitted run) / tv4.7525; output diverged from golden at token82 (235 IDs, prefix 82). Non-bit-exact (fp32 K-part sum order) and slower on current stack; rejected.
- opt391 (WQ_A_PARTS=5, fresh r272): 4.7749 / 899.6 / tv4.6389; diverged at token82 (210 IDs, prefix 82); rejected.
- opt392 (WKV_PARTS=4, fresh r273): 4.744 / 922.9 / tv4.607, 235 IDs equal golden prefix 235 (longer acceptance trajectory; target arithmetic slightly different), no speed gain vs final stack and non-bit-exact target; rejected/not adopted.
- Cross-GPU position-sharded indexer + exact merge: high-investment implementation started with wgmma-golden26 (phased default-off prototype).

### Round 27 addendum 9: indexer GPU-shard phase1 (opt393-395) and speculative-tree analysis

- 05_it_gpu_shard phase1 (wgmma-golden26): opt393 compile failed `exchange_offset undefined in device code` in indexer_score (fixed via EXOFF template arg / constexpr local); opt394 ran but golden diverged token10 + slower due missing `_RESET_EXCHANGE_BYTES/_SET_BYTES` entries disabling reset-active active plans and dropping y_sent reset; agent fixed e2e_decode lists (patch md5 9b5bb952a1dd099ec8b920930c8b0b8a).
- opt395 (fixed phase1, fresh r276, -DDSV41_IT_GPU_SHARD=1): CORRECT golden exact 229 prefix, reset-active 3 plans built (47.04MB exchange/set), but SLOWER: 4.8131 ms / 909.6 tok/s / tv4.6696 vs final ~4.744-4.767 / 919-923 / tv4.604-4.632 (+~50us). Score node was already one-wave parallel over 132 SMs (114 tasks); sharding cuts work/bytes but not critical task latency, while exchange multicast/polling adds overhead. Phase1 rejected (agent assessing phase2 topk sharding).
- spec-tree26 analysis: tree/multi-branch decoding inside T=6 verify quantitatively negative (best rooted tree = current chain 4.3625 tok/block; branch alternatives -0.43..-0.46 tok/block; Markov top-2/base topK rerank negative; T=8 +2 branches only +0.144 tok/block vs +0.777ms cost; T=8 trained-length7 draft OOD/negative). No T=6 tree path.
- Committed best remains 4a2c127.

### Round 27 addendum 10: opt396-398 conditional SWITCH (rejected)

- impl-adapt26b `05_adapt_switch_graph.patch` (device-selected conditional SWITCH G6/G4, no RT_ROWS):
  - opt396 (r277): 8 ranks concurrent nvcc compile race -> one loaded partial `adapt_switch_*.so` ("file too short"), failed-safe to stock; agent fixed with pid temp + os.replace + flock + atomic sig.
  - opt397: wrapper build failed `postn driver: body[0] child verify graph failed rc=1` (known cuGraphAddNode phGraph_out ctypes bug in reverted postn code); agent fixed with cuGraphAddNode_v2 / NULL phGraph_out / read CUDA-owned array at offset32; patch md5 3feac5aba95fe69f1ebd5157fc7e1ca9.
  - opt398: wrapper works (`[adapt-switch] on: conditional SWITCH verify graph ready`, `[adapt-t] ENABLED (runtime decision + static switch)`), golden exact 229 prefix, but SLOWER: hostwall 4.8928 ms / 895.0 tok/s / target_verify 4.7497 vs runtime-rows 4.744-4.749 / 922-923 / tv4.604-4.610 (+~140 us); draft spans same. Diagnosis: nested conditional child graphs lose/downgrade the 79 programmatic PDL edges (~100-140 us), plus reset plan host work serialized after verify sync (~20-40 us). Flattening nodes/edges into conditional bodies still driver-dependent / high risk for at most 14-34 us RT_ROWS upside. REJECTED; keep 4a2c127 runtime-rows.
- Remote tree clean at 4a2c127; best remains opt374/375 4.744-4.749 ms / 922-923 tok/s, 80-block 355 golden IDs exact.

### Round 28 addendum: attention 5-agent batch (opt399-409; all new candidates rejected/neutral)

- opt399 (`-DIT_WARP_COMPACT=1` on final stack, fresh r278): 4.7998 ms / 912.6 / tv4.6631, golden exact; slower, rejected (attn-algo-next26 candidate).
- opt400 (attn-struct-next26 01_sa_swapab_hl8 + 02_sa_ht8_target_env, `DSV41_SA_HEAD_TASK_REUSE=8 DSV41_SA_HEAD_TASK_INDEX=8 EXTRAs -DSA_SWAPAB_HL8=1`, r279): 4.7999 / 912.2 / tv4.6392, golden exact; slower, rejected.
- opt401 (attn-bw-next26 `01_indexer_score_token_pack_ntouter.patch`, `-DIS_TOKEN_PACK=3`, r280): 4.8207 / 908.0 / tv4.6794, golden exact; slower, rejected.
- opt402 (attn-issue-next26 `01_plan_sparse_gap.patch`, `DSV41_STATIC_PLAN_SPARSE_GAP=1`, r281): 4.8942 / 895.1 / tv4.7557, golden exact; slower, rejected.
- opt403 (attn-draft-next26 `02_draft_only_gt_late_prefetch.patch`, `DSV41_DRAFT_GT_LATE_PREFETCH=1`, r282): 4.7476 / 922.1 / tv4.6166, golden exact; within noise (no confirmed gain).
- opt404 (attn-draft-next26 `01_draft_woa_fp8.patch`, `DSV41_DRAFT_WOA_FP8=1` + patch02 env, r283): 4.7929 / 914.1 / tv4.6513, ids 223 prefix (acceptance dropped 228->222 emitted); slower/rejected.
- opt405 (attn-struct-next26 `01_it_twolvl_exact_parallel_topk.patch` md5 9d0e96f7..., `DSV41_IT_TWOLVL=1`, r284): golden exact 229 prefix but 4.7868 / 914.7 / tv4.6546; slower ~30-40us, rejected (node hop/counters/parallel topk gain below modeled).
- opt406/407 (attn-pagemajor-next26 `01_indexer_score_page_major.patch` md5 f13b7046..., `-DIS_PAGE_MAJOR=1`, r285): golden exact 229 prefix; 4.7697 / 918.0 / tv4.6357 and repeat 4.7985 / 912.7 / tv4.6276; slower/no gain, rejected.
- opt408 (attn-draft-next26 `03_draft_scoped_qic.patch`, `DSV41_QIC_SCOPE=draft DSV41_STATIC_QUANT_IN_COMBINE=1 DSV41_DRAFT_QIC=1`, r286): 4.762 / 919.5 / tv4.6234, golden exact; within noise (no confirmed gain).
- opt409 (attn-draft-next26 `04_writer_in_tail_attn0_pdl_front.patch`, `DSV41_PV_WRITER_IN_TAIL=1 DSV41_DRAFT_ATTN0_PDL_FRONT=1`, r287): 4.7667 / 918.1 / tv4.6224, golden exact; within noise, not adopted.
- Attention agents: attn-bw-next26 (nt-outer token pack + topk streaming idea); attn-issue-next26 (sparse-gap plan + hcp hoist idea); attn-algo-next26 (mostly negative; adaptive overhead/chip); attn-draft-next26 (4 draft-attention patches, env WKV_PARTS=4 untested); attn-struct-next26 (page-major score, twolvl topk, HT8, WGMMA/WGMMA etc). No candidate improved committed 4a2c127. Remote tree clean at 4a2c127.

### Round 29 addendum: 10-agent attention batch 2 results (opt410-421; no new improvement)

- opt410 (host27 reset_early_exchange v1): CUDA illegal memory access at block2 (early fill racing live draft scratch); fixed v2.
- opt411 (host27 `02_reset_early_exchange_v2.patch`, early = target exchange set only, ordered after previous draft tail event): golden exact 229 prefix but 4.7823 ms / 915.6 / tv4.6288 -> no confirmed gain, not adopted.
- opt412 (xlayer27 `01_tail_no_early_launch.patch` v1): RuntimeError DSV41_RESET_SIDE_EARLY guard (switch one-sided); v2 fixed.
- opt416 (xlayer27 `02_tail_no_early_v2.patch`, DSV41_SPEC_TAIL_NO_EARLY=1): golden exact 229 prefix, target_verify 4.364 but draft tail exposed draft_forward ~0.45ms, hostwall 4.9256 / 891.8 -> early-tail overlap is net positive; rejected.
- opt413 (skew27 `01_host_spin_wait_and_cpu_pin.patch`, DSV41_HOST_SPIN_WAIT=1): golden exact, 4.7703 / 917.3 / tv4.610 -> no gain.
- opt414 (same patch DSV41_CPU_PIN=1): golden exact, 4.7843 / 919.2 / tv4.6629 -> no gain.
- opt415 (lesswork27 ckv_split v1): startup grid mismatch demo hand_grids; v2 fixed.
- opt418 (lesswork27 `01_ckv_post_feature_split.patch` v2 -DCKV_SPLIT=8, r290): golden exact 229 prefix, 4.7953 / 913.0 / tv4.6546 -> slower ~40us, rejected.
- opt417 (redesign27 N-split x64 patch01 only): grid mismatch hand_grids; patch02 fixed.
- opt419/420 (env-only `DSV41_FP8_ROWS64_NAMES=...,wq_a_part`, r291): 4.7904 / 912.9 / tv4.5331 and repeat 4.7953 / 913.1 / tv4.656; golden exact, slower, rejected.
- opt421 (redesign27 patch01+02 `DSV41_GEMM_TILE_X64="5120:128"`, r292): golden exact 229 prefix, 4.7519 / 921.3 / tv4.6092 -> within noise (no confirmed gain), not adopted.
- Agent-only outcomes: xlayer27 draft-tail gate premise refuted by opt416 (early overlap net positive); numerics27 N1 e4m3->fp16 helper expansion not implemented (SMEM requires SMAX4->2, net 0..-60us, high risk); sparsity27 rebalance premise refuted (cost is per staged half, not present blocks); lesswork27 compressor feature split not bit-exact possible; host27 reset early v2 no gain; kv27 01_sa_pg_smem.patch untested (-2..-4us); moe-cosched27 P1 already enabled in run_env.sh, P2 next-MoE L2 prefetch needs harness wiring.
- Remote clean at 4a2c127; best remains opt374/375 4.744-4.749 ms / 922-923 tok/s, 80-block 355 golden IDs exact.

### Round 30 addendum: opt422-423 + profiling (nsys OK, ncu blocked)

- opt422 (kv27 `01_sa_pg_smem.patch`, -2..-4us candidate): golden exact 229 prefix, 4.7477 ms / 922.9 / tv4.6109 -> within noise vs opt374/375, not adopted.
- opt423 (attn-moe-cosched27 `02_attn_next_moe_l2_prefetch_wired.patch` v2, DSV41_ATTN_NEXT_MOE_PREFETCH=1, fresh r294): died at startup `static_host: pf.0: expected t:<a given tensor> <bytes>`; v3 `03_attn_next_moe_l2_prefetch_given.patch` (md5 c5beaf6da3153d186c47f36f00613516) injects listed names into gpu_tensors. Not tested: shares modules (DSV41_SHARE_MODULES=1) and its build-order queue is documented incompatible with shared/deferred attention builds; expected gain low (9.3 MB must survive 33-55 MB attn stream in 60 MB L2), and risk of fresh-cache compile.
- Profiling of committed stack 4a2c127:
  - nsys OK: `/home/zhiyuan.xu/h100run/nsys_opt424.nsys-rep` -> `nsys_opt424.sqlite` (local copy /Users/saboxu/Downloads/ds41_headwork/nsys_opt424.sqlite), 24 steady blocks x 8 ranks, 21872 kernels (16704 layer_kernel, 960 mk_tile_fused_bf16_i8 etc.).
  - ncu 2025.2.1 on this static megakernel is blocked by CUDA-graph + PDL + symmetric-memory replay: kernel replay dies backing up device memory (UnknownError); application replay hangs; range replay with all devices hits DistStoreError symmetric-memory wait timeout, and single-device (`--devices 0`) range replay (opt425-434, including NVTX `e2e_timed/` + launch-count 1) hangs at warmup/plan without writing a report. No valid ncu report. Profile-driven agent work relies on nsys + SASS/code analysis.
- Remote tracked tree restored clean at c8021e1 (code 4a2c127), GPU idle.

### Round 31 addendum: profile-driven 5-agent analysis + EG hybrid accepted (opt435/436, new best)

- **opt435/436 (prof-attn27 `01_eg_place_hybrid.patch`, `DSV41_EG_PLACE=hybrid`, cache r295)**: L13 engram-kv placement hybrid (<=1 eg task per sparse SM ahead of sparse_attn, leftover eg_part after after-chain on lightest non-sparse SMs, sends after after-chain; schedule permutation only, same tasks/arithmetic).
  - opt435 (48 blocks): 4.7378 ms mean host_wall (8 ranks x 24 prof blocks), 924.03 tok/s rank0, 229 IDs golden prefix exact (opt375 prefix).
  - opt436 (80 blocks, same cache): **4.7372 ms/block** (rank means 4.7358-4.7384), 355/355 output IDs **exactly equal** to opt375 baseline, golden gate PASS. Δ vs opt375 4.7478 ms = **-10.6 us/block (+~2 tok/s)**; matches model -7..-14us. Adopted; code commit a810c30. Accepted env now includes `DSV41_EG_PLACE=hybrid` (otherwise default front; no behavior change by default).
- Profile agents (all read-only remote; reports/scripts in `agents/prof-{attn,moe,overhead,crossrank,sched}27/`):
  - prof-attn27: fresh T6 verify span 4340us, attn raw 2378us exposed 1977us; 0 positive gaps, uniform 10.2/10.3us PDL overlap; reuse 50.7us, full_r2 90.6, reindex 91.3, L13 67.7 (+16.4 vs reuse); T4 attention not faster (same T=6 modules, +0.9us/layer), T4 saves only MoE 246us. Refuted: T4 attention row-skip, PDL reorder (opt62 +95us gap gone), L14 engram move.
  - prof-moe27: typical MoE 115.7MB/64us raw=1.81TB/s (exposed 2.14TB/s ~95% HBM); L39+head 207.75MB/141.6us=1.47TB/s (biggest MoE gap ~25-50us); engram hosts L0/L13 +28/+32us latency-bound; L1 MoE +10us anomaly; adaptive T4 measured saving ~0.27ms vs FORCE_T=4 -0.481ms (runtime-rows under-delivery, audit candidate). No more plain-layer BW lever.
  - prof-overhead27: steady T6 block critical path: verify 4340 + qv tail 8 + gap 36 + post 120 (proj_split 65) + gap 15 + draft 356 + markov 48 + pv_tail 17 + gaps/adapt 19; `_adapt_fused_kernel` 10.8us exposed on stream7 after pvf but only needs draft stage2 + Markov step2, could overlap Markov 3-4 (~-11..-13us, bit-identical). Host post→draft path/rank skew (nsys-inflated caveat) candidate -30..-55us via inlining head/tail replay and pre-enqueue verify. Proj n=1 uses cuBLAS 151us (DSV41_PROJ_FP8_N1=1 exists, ~-4us avg, golden-gated); n=5 slow 69us vs n=6 62us (~-1us avg). Markov tcache misses are first-occurrence not collisions (no gain); pv_tail_prefetch/reset/head hidden.
  - prof-crossrank27: verify 80-layer duration balanced +-0.2us; no load rebalance; main skew is host post→draft path (rank7 draft entry late; nsys cudaGraphLaunch inflated; real opt435/436 per-rank means equal within 2.6us); draft early-rank waits align at exits. Top proposals host path (#1/#2, same as overhead) and next verify pre-enqueue.
  - prof-sched27: 0.0us GPU-wide idle inside verify span, every boundary PDL-overlapped (mean 10.44 attn->moe, 10.63 moe->attn); single-swap scan 0 improved layers. opt402 sparse_gap failed because model underestimated blockers and inserted before sparse critical tasks. Host launch/queue skew + post-target idle ~52us/block ceiling (nsys inflates).
- Agents resumed to write local default-off patches: prof-overhead27 adaptive overlap (`01_adapt_overlap_markov.patch`), prof-crossrank27 host post-verify hot path (`01_post_verify_hotpath.patch`). Not yet tested.

### Round 32 addendum: opt437 env accepted, opt438/439 Python patches rejected

- **opt437 (`DSV41_PROJ_FP8_N1=1` + opt436 EG hybrid env, cache r295, 80 blocks)**: **4.7303 ms/block**, 925.72 tok/s (all ranks), 355/355 output IDs exactly equal to opt436 baseline -> golden PASS. Δ vs opt436 4.7372 = **-6.9 us/block (+1.75 tok/s)**, larger than model -4us avg (n=1 blocks now use fp8 split-K instead of cuBLAS 151us; proposals-only path, target outputs unchanged). Accepted as env-only; code unchanged. New best **4.7303 ms / 925.7 tok/s**.
- opt438 (prof-overhead27 `01_adapt_overlap_markov.patch`, DSV41_ADAPT_MARKOV_OVERLAP=1, on opt437 env, cache r295, 80 blocks): golden exact 355 IDs and identical acceptance, but **4.7474 ms / 922.38 tok/s** (+17.1us slower than opt437) -> rejected (side-stream scorer overlap hurts tail/pvf scheduling or capture sync overhead). Patch reverted.
- opt439 (prof-crossrank27 `01_post_verify_hotpath.patch`, DSV41_POST_VERIFY_HOTPATH=1, opt437 env, cache r295, 80 blocks): golden exact 355 IDs but **4.7926 ms / 913.31 tok/s** (+62us slower) -> rejected; PREQUEUE_NEXT_VERIFY not tested separately (shares patch/regression risk). Patch reverted; remote tracked tree clean at c742e50 (code a810c30).

### Round 33 addendum: opt440/441 engram per-token wait neutral

- opt440 (prof-moe27 `01_engram_gate_per_token.patch`, DSV41_EG_POST_TOKEN_WAIT=1, fresh cache r296, opt437 env, 80 blocks): 4.7268 ms / 925.97 tok/s, 355 IDs exact.
- opt441 (same patch/cache, repeat): 4.7348 ms / 924.60 tok/s, 355 IDs exact. Mean of two runs 4.7308 ms ≈ opt437 baseline 4.7303 ms -> **no confirmed gain (within ±4us run jitter), not adopted**; patch reverted, remote tree clean at 4384872 (code a810c30). Expected gain was low-end 0-5us; maybe L0/L13 post parts finish near-simultaneously.

### Round 34 addendum: adaptive threshold probes + timing-build node breakdown

- opt442 (opt437 env + DSV41_ADAPT_CONF_THRESH=0.78, 80 blocks): 4.7269 ms / 926.22 tok/s, 355 IDs exact vs opt437; delta -3.4us is within run jitter (same magnitude as opt440/441 neutral), adaptive policy left at calibrated 0.74 (do not adopt on one trace).
- opt443 (threshold 0.90, 80 blocks): emitted 348 IDs vs 354 baseline -> golden stream changed, rejected immediately.
- opt444 timing build (`DSV41_STATIC_TIMING=1 DSV41_SHARE_MODULES=0 DSV41_VERIFY_STAMP_DUMP=12 DSV41_VERIFY_STAMP_LAYERS=0,2,3,13,24`, fresh cache r297): task stamps local /Users/saboxu/Downloads/ds41_headwork/timing444/. Per-node spans (timing build has per-task stamp overhead, use relative chain):
  - L3 reuse attn 47.2us: act_quant end6.2, wq_a13.8, q_norm/kv_post16.1, wkv13.7, wq_b21.0, sparse_attn28.4, wo_a34.0, hc_coef37.9, wo_b43.2, sum_store44.1, hc_post47.2. (grids: wq_a 10x4, wkv 8x2, wq_b 64x1, sparse 6x2x5, wo_a 16x2, wo_b 40x2, hc_post 4x6.)
  - L2 indexer attn 89.8us: index_k_post/indexer_q ~34-36, indexer_score (114 tasks) 36.4->46.0, indexer_topk (6 tasks) 46->57.9 (~12us work after score), sparse_attn 57.9->69.6, wo_a75.7, wo_b80.7, hc_post89.8. L24 reindex 91.3us: indexer_q end27.5, score end43.3, topk end59.7 (+16.4), sparse end71.3, wo_a76.9, wo_b81.9, hc_post91.3. Indexer extra ~43us is almost entirely score->topk->sparse serial chain.
  - L0 swa attn 54.5us; L13 61.4us. L3 MoE 69.1us: swiglu_moe_experts 9.0->69.1 critical (other nodes wait/overlap; hc_coef end61.5, sum_store/hc_post end69).
- Goal set by user: B=1 to 1000 tok/s with precision unchanged (need ~-351us/block from 4.7303 ms). New structural agents launched: attn-big28, nonverify-big28, moe-big28, indexer-big28 (read-only remote, local patches only).

### Round 35 addendum: big-lever candidates tested (all rejected/neutral so far)

- opt445 (`DSV41_PROJ_FP8_CB=1`, 80 blocks): 4.7360 ms / 924.27 tok/s, 355 IDs exact -> +5.7us slower than opt437; rejected (CB=2 better; model over-predicted tail wave gain).
- opt446 (nonverify `01_adapt_warps.patch`, DSV41_ADAPT_WARPS=16, 80 blocks): 4.7384 ms / 923.98 tok/s, 355 IDs exact -> +8.1us slower; rejected/reverted.
- opt447 (`HC_PARTS=8`, fresh cache r298, 80 blocks): 4.7851 ms / 908.5 tok/s, emitted 367 IDs (golden differs) -> rejected/reverted (more parts changes reduction/counter behavior and slower).
- opt448 (nonverify `02_proj_shard.patch`, DSV41_PROJ_SHARD=1, 80 blocks, cache r295): 4.7413 ms / 923.26 tok/s, 355 IDs exact -> +11us slower than opt437 (local 640-col GEMM + symmetric allgather barrier not cheaper than full 78.6MB path; rank5 slightly faster) -> not adopted; agent asked to diagnose/optimize or drop.
- opt449 (indexer-big28 `01_full_prelude_swap.patch`, DSV41_STATIC_PLAN_FULL_PRELUDE_SWAP=1, fresh r299, 80 blocks): logs 14 swaps L2, 355 IDs exact, but 4.7581 ms / 920.2 tok/s -> +27.8us slower; rejected/reverted.
- opt450 (attn-big28 `01_front_on_sa_sms.patch`, DSV41_FRONT_ON_SA_SMS=1, fresh r300, 80 blocks): 355 IDs exact but 4.8326 ms / 905.8 tok/s -> +102us slower; rows64 wq_a split + moving to SA SMs hurts (likely rows64 wq_a overhead / sparse start delay); rejected/reverted.
- Timing-build insight (opt444): attention reuse L3 47.2us chain; indexer extra ~43us = score (14) + topk (16) + sparse-after-topk (11.6) serial; L0/L13 Engram 54/61. Agent indexer-big28 implementing distributed exact topk (-65..-95us potential); nonverify P3 (overlap post proj with L39 head -50..-65us) and P4/P5/P6 being explored. Goal: 1000 tok/s needs ~-351us/block OR +~8% tokens/block (acceptance; golden stream invariant to draft) -> launching acceptance analysis.

### Round 36 addendum: proj shard push neutral (opt451)

- opt451 (nonverify-big28 `02_proj_shard.patch` + `03_proj_shard_push.patch`, DSV41_PROJ_SHARD=1, 80 blocks, cache r295): 355 IDs exact; steady median (blocks>=12) 4.7760 ms vs opt437 4.7768 ms (**neutral ~0us**); overall mean 4.7696 ms worse due block8 startup spike 5.624 ms (vs 4.698). Push-combine removed gather kernel but local proj+barrier still equals full 66us path. Rejected; P1 sharding stopped. Patch reverted, remote tree clean.

### Round 37 addendum: small/candidate results + 1000-tok/s plan

- opt452 (attn-redesign27 `01_gemm_tile_x64_nsplit.patch` + `02_demo_plan_fixed_x.patch`, `DSV41_GEMM_TILE_X64=512:128`, fresh r301, 80 blocks): 4.7285 ms mean / steady median 4.7740 / 925.82 tok/s, 355 IDs exact vs opt437 4.7303 / 4.7768 / 925.72 -> ~-2us tiny; repeat opt456 pending.
- opt453 (indexer-big28 `02_dist_topk.patch`, `DSV41_DIST_TOPK=1`, fresh r302, 80 blocks): compiled+ran, 355 IDs exact; mean 4.7306 ms / steady median 4.7747 / 925.38 tok/s vs opt437 4.7303 / 4.7768 / 925.72 -> neutral (~0-2us), not adopted (protocol adds score epilogue + wait rounds, cancelling topk savings).
- opt454/455 (nonverify `04_l39_head_post_overlap.patch` = actually P5 fused proj_combine+mean+epilogue, DSV41_POST_FUSED_EPILOGUE=1, 80 blocks, cache r295): 355 IDs exact; opt454 had startup spikes (block8 9.77ms, block14 6.97ms) mean 5.026 / steady median 4.7706; repeat opt455 no spikes mean 4.7344 / steady median 4.7788 vs baseline 4.7303/4.7768 -> no confirmed gain (within noise); rejected/reverted.
- Acceptance analysis (acceptancy-big28): draft precision variants produce identical draft_tokens/acceptance over 80 blocks (355 IDs invariant to draft); opt437 accept_len histogram {6:40,2:11,1:10,4:8,5:6,3:5}, sum=349, 355 IDs=6 warmup+349; hazards per depth ~0.84-0.91, Markov bias carries acceptance; T=8/k=7 central outcome -45..+9 tok/s (not promising); adaptive oracle T4 +3.24%, T2+T4+T5 +4.88% (best LOO feature policy +1.97% ~+18 tok/s); prompt-hot Markov tcache prefetch -10..-18us; persistent Markov -8..-15us; draft stage PDL -15..-25us. No acceptance patch.
- New agents running: acceptancy improved adaptive policy (T2/T4/T5 selector), p3-overlap28 (L39 head / post-proj overlap), attn-fusion28 (fuse small attention nodes), moe-fusion28 (engram gate / MoE tail fusion), markov-draft28 (prompt-hot tcache / persistent Markov / draft PDL). Goal 1000 tok/s needs ~-351us or acceptance mix; stack plan.

### Round 38 addendum: opt456-468 (all neutral/rejected, best remains opt437/opt459)

- opt456 (`GEMM_TILE_X64=512:128` repeat): mean 4.7268 / steady median 4.7825 / 926.21 tok/s, 355 IDs exact vs opt437 4.7303/4.7768/925.72 -> noise (~-2us mean, median worse), not adopted.
- opt457/458 (`DSV41_PROJ_FP8_S=12` env test on proj_fp8 splits; 80 blocks): opt457 mean4.7293 steady4.7643, opt458 mean4.7548 steady4.7744, 355 IDs exact -> not repeatable, rejected (S=12 changed draft rounding; no confirmed gain).
- opt459 (acceptancy `01_adapt_policy.patch`, DSV41_ADAPT_POLICY=t2t4, 80 blocks): mean **4.7262** / steady4.7826 / **926.28 tok/s**, 355 IDs exact, target_verify span 4.5933 vs 4.6046 (-11.3us), host mean -4.1us -> small positive but median noisy; candidate only, not yet committed. opt461 (same + markov prompt prefill) slower 4.7359; markov prompt prefill only cached 5 distinct prompt ids on this padded fixture -> useless, rejected.
- opt462/463 (p3-overlap28 `02_l39_post_preproj_fuse0.patch`, DSV41_POST_PREPROJ=1/2 + L39_FREE_SMS=28, 80 blocks): mode1 emitted 357 IDs (golden differs) and 4.77ms; mode2 355 IDs exact but 4.7844 ms / tv 4.6606 (+54us slower: L39 on104 SMs loses more than overlapped proj saves) -> rejected/reverted.
- opt464 (attn-fusion28 `01_fused_qkv_post.patch` v1): compile/builder ValueError x_q producer; agent fixed v2 tensor contract.
- opt465/466/467 (moe-fusion28 `01_eg_nx_split.patch`, DSV41_EG_NX_SPLIT=1): fixed builder slot param bug + guard for non-engram MoE; opt467 ran 355 IDs exact, mean 4.757 / steady4.7789 vs opt437 4.7303/4.7768 -> neutral/slower (second vcnt barrier cancels), rejected/reverted.
- opt468 (fixed `01_fused_qkv_post.patch` v2, fresh r305, DSV41_FUSED_QKV_POST=1): ran 355 IDs exact, mean 4.7486 / steady4.797 vs baseline -> +18us slower (named-barrier/reg pressure or planner), rejected/reverted; remote tree clean at d5dce0e.
- Next structural probes launched: rows32-next (finer 32-col gemm_fp8 tile to double SM occupancy on wq_b/wo_a/wkv) and sparse-split-next (SA_HEAD_TASK=2 / KV split to use 120 SMs on sparse_attn). Goal still needs ~351us or +8% acceptance; remaining feasible direction is reducing attention per-stage latency via more SM parallelism.

### Round 39 addendum: more SM-parallelism attempts negative

- opt469 (`HT=2` -> `-DSA_HEAD_TASK=2`, fresh r306, 80 blocks): emitted 365 tokens (golden differs) and 6.73 ms/block (much slower); SA_SWAPAB requires HL=4, MMA tile remains M=16, splitting only duplicates K staging and loses overlap -> rejected. sparse-split-next report confirms HT=2/1 negative; only COMPRESSED64 NS=10 theoretical 40-70us with large redesign.
- opt470 (rows32-next `01_fp8_rows32.patch`, DSV41_FP8_ROWS32_NAMES=wo_a_part, fresh r307, 80 blocks): ran bit-exact 355 IDs but 4.8889 ms mean / steady4.9066 / 895.7 tok/s (+158us slower vs opt437). Rows32 halves per-task weight but doubles stages/tasks and likely issue/overhead dominates (32-row tile uses half of MMA tile/epilogue ineff); rejected/reverted. rows32 for wkv/wq_b/wq_a likely worse; stop rows32.
- Remote tracked tree clean at 6787ea9 (code a810c30). Markov persistent/draft-PDL agent hit API error; uncompleted. Best remains opt437 4.7303/925.72 (opt459 t2t4 4.7262/926.28 small unconfirmed).

### Round 40 addendum: major-redesign batch opt471-493 (all neutral/rejected)

- opt474 (adapt t2t4 + GEMM_X64 repeat): 4.7315ms/925.03, 355 IDs exact; opt471 4.7085 was jitter (3 runs 4.7085/4.7412/4.7315) -> no confirmed gain.
- opt473 (persistent Markov seq, DSV41_MARKOV_SEQ=1): 355 exact, mean4.767/steady4.7794 -> neutral/slower, rejected.
- opt475 (proj persistent grid, 05_proj_persistent.patch): 355 exact, mean4.819/steady4.8565 -> +90us slower, rejected.
- opt476 (qkv fusion v3): 355 exact, 4.7483/steary4.7968 -> still +18us slower (confirm v2 result), rejected.
- opt477 (TAIL_PREFETCH l0a,l0m MB24 + SKIP_E3_EV=1 env): 355 exact, 4.7536/steady4.7853 -> slower, reject.
- opt478 (draft front L2 prefetch MB16): 355 exact, 4.7326/steady4.7764 -> neutral, reject.
- opt479/485/486 (SA_WIN64 split HL=8 NS=10): compile fixes; final opt486 golden FAIL (373 IDs) and 5.0397ms/+309us -> reject.
- opt480 (L39 head exp ACC_WAIT_SLEEP_NS=64): 355 exact, 4.7392/steady4.7829 -> slower, reject.
- opt481 (SA dry variants=reuse): emitted 369 IDs (golden diff) & 4.94ms -> reject.
- opt482? killed; opt483 (DHCP_LOOP=1 + HC_EPI_EARLY=0): 355 exact but 4.8393/steady4.8658 (+109us) -> reject.
- opt484 (remove FP8_WEIGHT_L2_PREFETCH=0 -> revive FP8_PREFETCH_LATE=2): 355 exact, 4.7932/steady4.8173 (+63us) -> reject.
- opt487/488 (EG_PRELOAD=1, guard fixed): 355 exact, mean4.7486/steady4.7723 (-4.5us median, worse mean) -> no confirmed gain, reject.
- opt489 (indexer warp_match + compressor pair shm): 355 exact but 5.0243/steady5.0289 (+294us) -> reject.
- opt490/491 (major-attn front_fullsm rows64 wq_a+b full 132-SM front, cap25/4.5): 355 exact but 4.9664/4.7661 slower (+236/+36us) -> reject; sparse prologue exposure + rows64 wq_a cost; abort fullsm.
- opt492/493 (major-moe R1a gate32+topk split / gate32 alone): 355 exact but 4.7642 / 4.7855 slower (+34/+55us) -> reject; 32-row gate kernel / split overhead dominates; revert. Remote tree clean at 97a5174.
- All major kernel redesign directions attempted so far (rows32/64, front_on_sa, fullsm, sparse split/dry, qkv fusion, proj/persistent/shard, L39 overlap, MoE gate split, persistent Markov, FP8 late prefetch, DHCP loop) either slower or golden-broken; no new confirmed gain over opt437 4.7303/925.72.

### Round 41 addendum: sparse/MoE core redesign attempts + adaptive policy accepted as small best

- opt495 (major-sparse A1+A2+C, DSV41_SA_REGI_PART/EARLY_PSUM/LOCAL_STAGE): 355 exact, 4.7491/steady4.7962 -> +19us slower, reject.
- opt496 (major-attn `02_sparse_stage_split.patch` + ATTN_FRONT_FULLSM): 355 exact, 4.7517/steady4.8019 -> +21us slower, reject.
- opt498 (sparse LOCAL_STAGE only): 355 exact, 4.7391/steady4.7929 -> +9us slower, reject.
- opt500 (fold_sumstore v2): runtime CUDA illegal address (fold_cfg order bug: FP=132); v3 fixed order/P<=16 static assert -> opt502: 355 exact, 4.7894/steady4.8341 (+59us slower), reject.
- opt499/501 (adapt_policy patch, DSV41_ADAPT_POLICY=t2t4 + T2_THR=1.00 T2_C1_MAX=0.85 T4_THR=1.00 T4_C1_MAX=1.50, 80 blocks, 2 runs): 355 IDs exact both; launch mean 4.6775/4.6712 vs opt437 4.7051 (consistent **-28..-34us/block** 80-block; profile 24-block mean 4.7174/4.7419 noisy, steady median 4.7873/4.7917). Adaptive selects ~11 T2 +5 T4 lossless rows (54 rows saved). Accepted as default-off patch commit + env; real 80-block throughput ~930 tok/s but standard 24-block profile noisy.
- Remote tree code now adapt_policy commit; no further confirmed >40us structural win found; 1000 tok/s remains ~350us away.

### Round 42 addendum: final major-draft / L39 small tests negative

- opt503 (l39-head28 head exp flags: HEAD_FP8_L2PF=8 + HEAD_POLL_SLEEP_NS=128 + HEAD_REFINE_PER_TOKEN=1): 355 exact, mean4.7333/steady4.7801/launch4.7174 vs opt437 4.7303/4.7768/4.7051 -> slightly slower, reject.
- opt504 (major-draft Markov anchor tcache prefetch, DSV41_MARKOV_PREFETCH_ANCHOR=1): 355 exact but mean4.7935/launch4.7737 (+68us slower) -> side-stream prefetch contends with proj, reject.
- Remote code clean at 0a2dfd1 (adapt_policy t2t4 accepted as small best opt499/501: launch -28..-34us/80-block, 355 IDs exact; ~930 tok/s real). All major kernel redesign attempts exhausted; 1000 tok/s not reached.

### Round 43: 10-agent verify wave + opt506 WSCALE16 decode ACCEPTED (-40us, 931 tok/s), rest negative

- 10 read-only agents analyzed verify (attention mem/sched, MoE, indexer, proj, non-GEMM, block pipeline, bandwidth model, codegen, structural redesign). Main outputs: verify not globally HBM-bound (1.23 TB/s of 2.25; attention 1.17GB HBM at 0.59TB/s issue/latency-bound; MoE near roofline); structural ideas listed in agents/vrf10-*/SPEC.md.
- **opt506/506b ACCEPTED (NEW BEST)**: applied `agents/opt506_o1/01_wscale16_decode.patch` (gemm_fp8_tile.cuh, DSV41_WSCALE16): load the 1-2 staged 16-B block-scale words once per at and reuse the exact sa*sb products across m tiles sharing a 32-row block (2*MT LDS + repeated byte extracts/FMULs removed). Bit-exact: same bytes, same FMUL/FMA chain. Decode profile rank0 24 blocks: opt501 baseline 923.13 tok/s / host mean 4.7425ms -> opt506 931.23 / 4.7011, opt506b 930.85 / 4.7038 (+8 tok/s, -39..-41us); 355 IDs and spec_blocks md5 identical both runs. Committed 16476f3.
- opt507/507b (DSV41_DATA_POLL_NS=64): 355 exact, 932.36 / 928.99 (avg 930.68) vs opt506 931.04 -> no confirmed gain, reject.
- opt508/508b (sparse split-tail group counters one per 128B line; needed max_counter_lines 48): 355 exact but 924.56 (-34us vs opt506) -> reject/reverted.
- opt509 (plan_rebalance LAT["hc_coef"] 4.0->11.0): 355 exact, 929.24 (-9us) -> reject/reverted.
- opt510 (03_poll_pause_ns.patch + -DHCP_POLL_PAUSE_NS=256): 355 exact, 925.09 (-30us) -> reject/reverted.
- opt511/511b (wo_a-only epilogue late L2 prefetch; compile guard fixed to runtime condition): 355 exact, 930.58 (neutral) -> reject/reverted.
- opt512 (compressor_early plan pass): deadlock check skipped all 6 inserts on all layers; no schedule change, 925.14 run variance -> reject/reverted.
- opt513 (DSV41_MOE_MEGA_SHARED_FOLD=1): compile error, incompatible with FP8_FUSED_ACT_ALL_LOADS=1 (constant stage count static_assert) -> not run.
- opt514 (SWIGLU_COARSE=3): 999.15 profile BUT golden FAIL: 24-block tokens 116 vs 106, output ids md5 ed7d01c2 / blocks md5 changed -> numerical output changed, reject.
- opt515 (topk pass-0 uniform-run atomics): 355 exact, 923.73 (-37us) -> reject/reverted.
- opt516 (GRID_OVERRIDE=x_q=6,5): builder ValueError on draft T=5 layer (grid (6,5,1) not candidate) -> not run; need T=6-only scoping.
- Remote tree clean at 16476f3. Best now opt506 ~931 tok/s (~8 tok/s over opt499/501 baseline), 355 IDs exact. 1000 tok/s still ~350us away; verified negatives above close out agent-list small arms.

### Round 44: agent implementation patches opt517-521 (all rejected)

- opt517 (indexer_score P2 scale hoist to 32-bit shared load + per-nt addresses): 355 exact, 924.74 vs opt506 931.23 -> slower -34us, reverted.
- opt518 (compressor_early schedule pass, fixed candidate SM filter to slot-0 gemm_tile): 6 compressor tasks inserted on all ranks, 355 exact, 927.3 (-19us) -> slower, reverted.
- opt519 (impl10-blockpipe parallel adapt: 4 row CTAs + 1 decision warp, DSV41_ADAPT_PAR=1): 355 exact, 930.22 (-5us) -> neutral/slower, reverted.
- opt520 (impl10-moe-front F1c x_q scale TMA overlap before ring_reinit/descriptors): 355 exact, 924.59 (-35us) -> slower, reverted.
- opt521/521b (impl10-xlayer-l2pf: MoE(L) prefetches attention(L+1) 24.6MB weights/scales via STATIC_L2_PREFETCH + EVICT_LAST, DSV41_NEXT_ATTN_PREFETCH=1):
  - opt521 first run 13.8ms/block because pf_evict_last_lines was called by every CTA over the whole list (~132x redundant prefetch).
  - fixed to grid-strided one-line-once; opt521b ran bit-exact 355 IDs but 5.204ms/block (842 tok/s, +0.5ms vs opt506). 39*24.6MB=960MB extra HBM read ≈+0.48ms at 2TB/s, so prefetched lines did not survive the MoE stream / could not offset the prefetch bandwidth; attention issue-bound. Cross-layer L2 residency rejected and reverted.
- Remote tree clean at 989cccb. Best remains opt506 ~931 tok/s, 355 IDs exact.

### Round 45: MoE front follow-ups opt522-523 (tied/slower)

- opt522 (impl10-moe-front 02_poll_record_warp_bitmask.patch: per-expert token bitmask/route_rows, parallel pair loads, no placement atomics; static_assert T<=32): 355 exact, 931.00 tok/s / host mean 4.6997 vs opt506 931.23 / 4.7011 -> tied/no confirmed gain, reverted.
- opt523 (manual adaptation of impl10-moe-front 03: prefetch W13T/W13TX2 trim maps instead of unused W13/W13X2 under HOP_MOE_TRIM && SWIGLU_W13_SPLIT32>=2): 355 exact, 922.28 / host mean 4.7479 (-9 tok/s slower) -> rejected/reverted.
- Remote tree clean at 559e690. Best remains opt506 WSCALE16 decode ~931 tok/s, 355 IDs exact. All 10-agent top candidate follow-ups (507-523) now tested and negative except opt506; remaining gap to 1000 tok/s requires large structural/algorithmic work (2-CTA attention redesign or acceptance/verify T change).

### Round 46: adaptive tmix + draft arms opt524-527 (all rejected)

- opt524 (impl11-big 01_adapt_tmix.patch, DSV41_ADAPT_POLICY=tmix, T in {1..6} lossless precedence rules, fresh r317): 355 output IDs exact (ids md5 cb15b9f8), blocks md5 changed (expected T grouping shift); profile 921.36 tok/s / host mean 4.7521 (skip first block 4.7136) vs opt506 931.23 / 4.7011 -> slower, no gain; reverted.
- opt525 (DSV41_DRAFT_WKV_PARTS=4, draft attn 3 stages + writer; fresh r318): 355 IDs exact but blocks md5 changed, 930.33 / 4.7056 vs 931.23 / 4.7011 -> neutral/slower, rejected.
- opt526 (impl11-draft 01_draft_aux_env.patch + DSV41_DRAFT_WOA_GRID=16,4; fresh r319): 930.54 / 4.7069 and spec_output_ids md5 changed 9eeed590 -> golden FAIL + no gain, rejected/reverted.
- opt527 (DSV41_DRAFT_KV_WRITER_WKV_PARTS=4 writer-only; fresh r320): 355 IDs exact but blocks md5 changed, 920.65 / 4.7572 -> slower, rejected.
- impl11-l39 delivered 01_l39_head_qic_trim.patch (L39 hx_q fused into post + head weight valid-row trim), honest estimate only 1-3us/block; not tested (too small vs build/risk). 2-CTA attention judged unsound (smem/regs).
- Remote tree clean at 3c9a746. Best remains opt506 ~931 tok/s, 355 IDs exact. Further gains require >100us structural change not achievable by remaining agent arms.

### Round 47: tmix policy re-tested with debug — small 80-block improvement, committed

- opt524 first profile run 921.36 was profile noise/outlier; opt524b (debug=1) and opt524c (cached repeat) both give 80-block launch mean **4.64 ms** vs opt506/opt528 4.67 ms (opt524 initial 4.66); debug T distribution `{T6:56,T2:13,T5:6,T1:3,T4:1,T3:1}` matches simulation; output IDs 355 exact md5 cb15b9f8, correct_drafts=269 / accept_len=349 identical to opt506 (blocks md5 differs only because T grouping shifts).
- 24-block profile remains noisy around ~930-931 tok/s (opt524b 930.82 vs opt506 931.23), but 80-block launch consistent -20..-30 us/block. Committed tmix policy as default-off env `DSV41_ADAPT_POLICY=tmix` (commit 4cd2c64); best launch config now opt524b/c = opt506 + tmix env.
- Remote tree code at 4cd2c64; FINDINGS this commit follows. Still far from 1000 tok/s (~940 real 80-block throughput).

### Round 48: opt529 L39 QIC+trim rejected (builder error)

- opt529 (impl11-l39 01_l39_head_qic_trim.patch, DSV41_L39_QIC=1 DSV41_HEAD_TRIM=1, fresh r321): builder failed before compile: `allreduce_send_layer: the input must be a node's output buffer whose node counts its tasks... it comes from the graph inputs` (hx_q ghost input wiring); expected gain only 1-3us so not debugged; patch reverted. Remote tree clean at 7282b1b (code 4cd2c64 tmix). Best remains opt506+tmix: 80-block launch 4.64ms, profile ~931 tok/s, 355 IDs exact.

### Round 49: impl12 agent patches opt530-534 (all rejected)

- opt530/530b (impl12-route `01_route_record_publish.patch`: topk_route last task builds/publishes routing record once, swiglu warp2 loads; fixed inline asm constraint typo): opt530 compile fail, opt530b 355 exact but 929.68 / host4.7105 / launch4.67 vs opt506 931.23/4.7011/4.67 -> neutral/slower, reverted.
- opt531 (impl12-indexer P6 two-way topk, 5 patches, -DIT_TWOWAY=1): 355 exact, 921.96 / host4.7485 / launch4.71 (-47us slower), reverted.
- opt532/532b (impl12-qnorm `01_fused_qnorm_in_wqb.patch`, DSV41_FUSED_QNORM=1; fixed non-dependent static_assert for draft T5): 355 exact but 883.23 / host4.9576 / launch4.92 (+256us slower) -> reject/reverted.
- opt533 (impl12-qnorm `02_qnorm_kvpost_shfl_uniform.patch`): 355 exact, 919.20 / host4.7603 / launch4.72 -> slower, reverted.
- opt534 (impl12-head `01_l39_head_qic_trim_fixed.patch` + `02_l39_head_publish.patch`, DSV41_L39_QIC=1 HEAD_TRIM=1 L39_HEAD_PUBLISH=1): 355 exact, 927.03 / host4.7207 / launch6.15 -> slower, reverted.
- impl12-specattn verdict: article's CSA2 union / cross-step KV warm-up / draft indexer skip all inapplicable; only small exact items candidate-balanced score (-12..20us) and topk all-inf skip (-2..6us) remain untested.
- Remote tree clean at b16defd (code 4cd2c64). Best remains opt506+tmix: 80-block 4.64ms, profile ~931 tok/s, 355 IDs exact.

### Round 50: opt535 topk all-inf skip neutral

- opt535 (impl12-specattn 01_indexer_topk_skip_ninf.patch, -DIT_SKIP_NINF=1, fresh r329): 355 IDs exact, 930.26 / host4.705 / launch4.67 vs opt506 931.23/4.7011/4.67 -> neutral/no confirmed gain, reverted. Remote tree clean at 8d254b4. Best opt506+tmix 4.64ms/80-block, ~931 profile.

### Round 51: impl13 candidate-balanced score / independent L39 head kernel rejected

- opt536 (impl13-score 01_indexer_score_cand_bal.patch, -DIS_CAND_BAL=1, fresh r330): compiled but runtime cudaErrorIllegalAddress before profile; reverted (offset/index bug; expected only -17..-23us anyway).
- opt537 (impl13-headsplit 01_l39_head_kernel.patch, DSV41_L39_HEAD_KERNEL=1, fresh r331): hung after block 4 (last log block4 accepted 3/5; no progress 20min); killed processes and reverted. Separate head kernel/custom plan deadlocked on adaptive/PDL path.
- Remote tree clean at 1a0f0b1 (code 4cd2c64 tmix). Best remains opt506+tmix: 80-block 4.64ms, profile ~931 tok/s, 355 IDs exact; no active GPU jobs/agents.

### Round 52: FUSE=1 retested on latest opt506+tmix stack (blocked by smem); POSTN_DEV cache issue

- opt538 (tmix + DSV41_POSTN_DEV=1, reused cache r317): postn wrapper .so file too short -> fell back to host-selected per-n replay; 928.73 / host4.7127 / launch4.69 -> not a valid POSTN_DEV test; would need fresh cache.
- opt539 (FUSE=1 DSV41_E2E_FUSE=1 DSV41_FUSE_ALLOW_LEGACY_KV=1 DSV41_E2E_T_ALLOW=1 DSV41_TP_SHARD=0, tmix, fresh r332): built fused attn+MoE layers (queued through L35, each ~0.6-0.7 min) but failed at load: `cudaFuncSetAttribute(layer_kernel, MaxDynamicSharedMemorySize, STATIC_SMEM_BYTES) invalid argument` on fused layers; generated STATIC_SMEM_BYTES passes static_assert <=227*1024 but combined static+dynamic (sparse_attn 223.5KB dynamic + both tasks' static) exceeds H100 max; also TP_SHARD disabled and StaticFusedLayer bypasses SHARE_MODULES. FUSE=1 still not viable without sparse_attn smem reduction.

### Round 53: POSTN_DEV retest still falls back (driver failure)

- opt538b (cleared cache r317/postn, tmix + DSV41_POSTN_DEV=1): still `[postn] wrapper unavailable: postn driver: body[0] empty failed rc=1`, falls back to host-selected per-n replay; 925.72 / host4.7297 / launch4.69 (not a valid device-postn measurement). No code changes; remote clean at 9cd9433. Best opt506+tmix 4.64ms/80-block, ~931 profile.

### Round 54: FUSE=1 now loads/runs on latest stack after V4-staging smem fix, but slower + golden wrong

- Found two smem bugs when forcing -DSA_V4_STAGE=0: (1) SA_SMEM dropped the 512 B SA_OFF_UF scale area while SA_V4_USTAGE still used it; (2) SA_PROLOGUE_FAST=1 (default) staged non-V4 window rows via SA_OFF_W/SA_OFF_WF even when SA_V4_STAGE=0. Fixing both made standalone opt541c work: 355 exact, 929.36 tok/s, launch 4.63 ms (baseline-level).
- opt542 (FUSE=1 + DSV41_E2E_FUSE=1 + DSV41_FUSE_ALLOW_LEGACY_KV=1 + DSV41_E2E_T_ALLOW=1 + DSV41_TP_SHARD=0 + -DSA_V4_STAGE=0 + tmix, fresh r337): fused kernels loaded and ran (no smem/illegal-address failure), but block launch 5.54 ms (+0.9 ms vs 4.64), profile 456.67 tok/s, emitted 298 tokens (golden FAIL, ids md5 8aa0851f vs cb15b9f8). Even ignoring golden mismatch, losing TP_SHARD/module sharing makes fused slower. Reverted experimental sparse_attn changes; remote clean at 66725f7.
- Conclusion: attention+MoE FUSE=1 is now technically runnable on latest stack only with V4 staging disabled + TP_SHARD off, and is both slower and golden-wrong; not a path to 1000.

### Round 55: tmix4/tmix4s row-4 confidence policy ACCEPTED — NEW BEST 949.5 tok/s

- opt544 (DSV41_ADAPT_POLICY=tmix4s, patch impl14-tmix4/01_adapt_tmix4.patch, cache r317): 355 IDs + accept_len=349 exact; profile 949.35, host mean 4.6098, launch 4.58; repeat opt544b: 949.58 / 4.6083 / 4.59 vs opt506 931.23 / 4.7011 / 4.67 and tmix 930.82 / 4.7043 / 4.64 -> confirmed +18 tok/s / -95us host / -50us launch.
- opt545 (DSV41_ADAPT_POLICY=tmix4, 118 rows saved vs tmix4s 115): 355 IDs + accept_len=349 exact; 949.84 / 4.6091 / launch 4.58 -> tied with tmix4s; keep tmix4s as lower-risk default, tmix4 available.
- Committed patch 1353aa6 (tmix4/tmix4s). Remaining adaptive oracle gap is 13 rows (~+5 tok/s); need ~230us kernel reduction elsewhere for 1000.

### Round 56: Hopper WOA_PRODUCER_QUANT + rows64 rejected

- opt547 (impl15-woapq 01_hopper_woa_producer_quant.patch + DSV41_WOA_PRODUCER_QUANT=1, tmix4s, fresh r341): 355 IDs + acc349 exact; profile 946.44 / host4.6256 vs opt544b 949.58 / 4.6083 (launch 5.34 vs 4.59) -> slower, reverted. Producer quant wo_a tail/wait offsets fused-act savings on H100. Best remains opt544b/545 tmix4s/tmix4 949-950 tok/s.

### Round 57: 2-CTA/SM + SA_K64 compile gate failed in generated layer.cu

- Applied impl17b patches 01-07 (264-list/occupancy/SMAX2/ACC2/indexer_score/wo_b fixes) + impl17a `07_sparse_attn_k64.patch`, env DSV41_STATIC_MIN_BLOCKS=2 CTAS_PER_SM=2 STATIC_RING_STAGES_T16=2 SMEM_LIMIT=112640, flags RING2/ACC2/SA_K64=1, fresh r343.
- Build failed in generated attn0_t6/layer.cu line72: `namespace "static_mk::static_mk" has no member "smem_gemm_fp8_tile"` / expected expression / type name not allowed — patch-stack header-code mismatch before nvcc reached resource/spill or occupancy gate. Reverted all; not debugged (full 2CTA rewrite remains far from runnable and register<=128 gate unmeasured).
- Best remains opt544b/545 tmix4s/tmix4 949.6-949.8 tok/s, 355 IDs/acc349 exact.

### Round 58: 2-CTA/SM + SA_K64 + draft K64 ran golden-exact with FP8_ISSUER_FREE=0, but ~2x SLOWER (494 tok/s); rejected

- Applied full 2-CTA stack on latest accepted code: impl17b-264list 01-07 (SMAX2/ACC2, 264 CTA lists, occupancy gates) + impl17-sak64 `07_sparse_attn_k64.patch` + owner fixes (SA_K64 Q static_assert 16*520*2, preprocessor #endif placement around SWAPAB_PV, engram_gate eg_y local regs removing 10KB static smem, draft 1-CTA env exemption in StaticAttn) + impl18-draftk64 01/02 (draft sparse_attn SA_K64, env-gated exemption). Launch env: RING=2, DSV41_STATIC_MIN_BLOCKS=2, DSV41_STATIC_CTAS_PER_SM=2, DSV41_STATIC_SMEM_LIMIT=112640, EXTRA adds -DSTATIC_RING_STAGES_T16=2 -DSTATIC_ACC_STAGES_T16=2 -DSA_K64=1, policy tmix4s.
- opt557 (cache r351): target attention compiled (REG128 STACK320 SHARED static 15360->2048 after engram fix, dynamic 105472, launch 111616, 2 CTAs fit 229,376<=233,472 incl 1KB/block reserve); 40 target + 3 draft K64 layers built/loaded all ranks, but first eager step() hung (non-blocking eventually CUDA_ERROR_LAUNCH_FAILED rank2; CUDA_LAUNCH_BLOCKING=1 spun 100% GPU).
- opt557wd (DEBUG=1 watchdog, same stack, fresh r351): HUNG at target **attn L0 (swa)**; all 264 CTAs entered, ended 233/264 (rank0), 102/264 (rank3). Task tables are static_tasks_gpu{RANK} (init_rank_func uses lists=rank). Rank3/4: act_quant #33 (ctr128=0) never completes, #37/#39 wait on it; some node #31 gemm_fp8_tile (grid 16x2, ROWS=64, y=2 split-K) tasks never return. Ranks 0/1/2/5/6/7: #31/#33/#37/#39 complete, but some node #58 (grid 25x3, ROWS=128, y=3 split-K) tasks never return. Cascade: all ranks hc_post_combine #51 (24 tasks, ctr224..229=0) wait forever in the exchange mailbox poll for #39 slots; allreduce_send #62 partly waits on #58 parts. Stuck task coordinates differ per rank (timing-dependent) and all sit in gemm_fp8_tile split-K tasks whose ACT counter wait is already satisfied (ctr96=12 / ctr256=6).
- opt557if0 (same stack but -DFP8_ISSUER_FREE=0, fresh r352): DEBUG run and clean non-DEBUG run opt557if0b both rc=0 over 80 blocks. Output is golden-exact vs opt544/545: emitted 354 tokens identical (md5 3b6bf73e…, accepted sum 269 over 80 blocks, per-block accepted counts identical). So 2-CTA/SM + SA_K64 + draft K64 is functionally correct once FP8_ISSUER_FREE=0; FP8_ISSUER_FREE=1 is incompatible with SMAX=2 here (timing-dependent deadlock in split-K gemm_fp8 tasks; disabled for the test).
- Performance REJECT: opt557if0b profile 494.3 tok/s, launch 8.87 ms/block (8.2ms T1 blocks .. 9.3ms T6 blocks) vs opt544 949.35 tok/s, 4.58ms. cuobjdump: opt557if0b attention layer_kernel REG:128 STACK:624 SHARED:2048 vs opt544 REG:255 STACK:32 SHARED:2048; opt557if0b MoE REG:128 STACK:384 SHARED:5120 vs opt544 REG:255 STACK:0 SHARED:15360. 2 CTAs/SM forces __launch_bounds__(256,2) => 128 regs/thread cap => 624B/thread (attn) and 384B/thread (MoE) stack spills (160/98 KB local memory per CTA, 2 CTAs/SM), plus SMAX=2/ACC_STAGES=2 halves GEMM pipeline depth: HOP_ACC_END=98,816 B vs 191,488 B at 4/4 which cannot fit the 2-CTA half-SM dynamic budget 111,616 B. Net ~-48% throughput.
- Status: 2-CTA/SM route rejected/reverted (patch artifacts in agents/impl17b-264list, impl17-sak64, impl18-draftk64, impl18-2cta-validate). Best remains opt544b/545 tmix4s/tmix4 949.6-949.8 tok/s, 355 IDs/accept_len=349 exact.

#### Round 58 addendum: deadlock root cause (three-agent audit)

- Confirmed root cause of the `FP8_ISSUER_FREE=1` hang: `gemm_fp8_tile.cuh:507-531` (`issue_fp8_job`) assigns stage ownership by job-local parity `(s & 1) == iss`, while the ring slot is CTA-lifetime `g % SMAX`. Under SMAX=2 a slot's owner parity depends on `g_start & 1`; any preceding odd-`nst` gemm task (#7 K=5120,y=4 -> nst=5; #13 K=1280,y=1 -> nst=5) flips the owner, so the next owner's first `mbar_wait(full, round&1)` can pass on a stale phase, arrive `empty` early and desync the loader's `mbar_expect` -> mbarrier overflow (`CUDA_ERROR_LAUNCH_FAILED`) or never-completing phase (100% spin). Timing-dependent, matching rank-varying stuck subsets (#31 on rank3/4, #58 on ranks 0/1/2/5/6/7). Fix: disable (`-DFP8_ISSUER_FREE=0`, default 0 is golden) or own stages by slot parity `((st & 1) == iss)` in `issue_fp8_job`/`issue_job`/loader `par`.
- Secondary (only matters under 2-CTA/ACC=2): `hop_store_acc8`/`hop_read_acc_row8` use 32B row / 4096B slot while `gemm_tile`/swiglu use 40B row / 5120B slot, so adjacent `gemm_fp8_tile`->`gemm_tile` active accumulators may overlap; unify stride if 2-CTA is ever revisited.
- Draft K64 targets are clean: no OOB/address/grid/tk.x issues in draft sparse_attn K64 (staging rows 0..63, SA_SMEM=109712, non-SWAPAB PV, KV_PLANE ids 128..132); K64 forces SA_WINDOW_EARLY=0 (extra prologue wait only, no deadlock).
- Remote working tree reverted to clean HEAD (opt544b/545 tmix4s/tmix4 baseline stack); full 2-CTA patch stack archived locally at `/Users/saboxu/Downloads/ds41_headwork/opt557_stack.diff` and agent patch dirs.

### Round 59: MoE ring SMAX=5 (ACC=2/3) rejected; odd SMAX with FP8_ISSUER_FREE=1 hangs (same parity bug)

- Added `-DSTATIC_ACC_STAGES_T16` macro mirror in config.cuh (ACC_STAGES = T<=16 ? STATIC_ACC_STAGES_T16 : ...) to allow MoE-only ACC=3; attention kept SMAX=4/ACC=4 via DSV41_MOE_STATIC_FLAGS scoping.
- opt558b/558c (MoE-only -DSTATIC_RING_STAGES_T16=5 -DSTATIC_ACC_STAGES_T16=2, attention unchanged): compiled/loaded; eager step + graph capture completed with finite logits, but graph replay hung (3000s timeout, rc=124). Cause: MoE layer kernel's gemm_fp8_tile nodes also get SMAX=5 and FP8_ISSUER_FREE=1; odd SMAX breaks the job-local `(s&1)==iss` stage ownership vs CTA-lifetime `g%SMAX` slot parity, same deadlock as round-58 SMAX=2. No golden/timing taken.
- opt558d (same + MoE-side -DFP8_ISSUER_FREE=0 -DGT_ISSUER_FREE=0): ran 80 blocks golden-exact (354 emitted tokens md5 3b6bf73e..., acc sum 269) but profile 940.16 tok/s, launch 4.62 ms vs best 949.35-949.84 / 4.58-4.59 -> slower/neutral, rejected.
- opt558e (MoE SMAX=5 ACC=3 + engram_gate `__shared__ uint4 eg_y[V]` -> per-thread local `uint4 eg_y[NJ]` (j-indexed), dropping 10KB static smem so 224,256 dyn + 5,120 static fits 232,448): ran golden-exact but profile 935.57 tok/s, launch 4.63 ms -> slower, rejected; reverted config.cuh and engram_gate.cuh. SMAX=5 ACC=4 does not fit smem even with the eg_y fix (launch 234,496 + static > 232,448).
- Conclusion: MoE ring depth 4/ACC 4 is already optimal; ring 5 with 2/3 accumulator slots loses more from accumulator stalls than it gains from pipeline depth. Best remains opt544b/545 tmix4s/tmix4 949.6-949.8 tok/s, 355 IDs/accept_len=349 exact.

### Round 60: writer SMS=44 and sparse idle-row exit rejected

- opt559 (clean opt544b stack + env DSV41_DRAFT_KV_WRITER_SMS=44, writer 3x26=78 -> 3x44=132 CTAs, fresh r355 build because writer env changed cache key): ran 80 blocks golden-exact (354 emitted tokens md5 3b6bf73e..., acc sum 269) but profile 944.83 tok/s, launch 4.62 ms vs 949.35-949.84 / 4.58-4.59 -> slower, rejected; keep WRITER_SMS=26.
- opt560 (impl16-sparserows 01_sa_idle_rows_exit.patch + DSV41_SA_IDLE_EXIT=1, fresh r355): builder failed at load: gemm_fp8_tile_layer(o_q) says input comes from graph inputs (sparse_attn output not recognised with rows tensor path), no run; patch reverted. Expected gain ~5us anyway.
- Remote tracked tree clean at 042f53a; best remains opt544b/545 tmix4s/tmix4 949.6-949.8 tok/s, 355 IDs/accept_len=349 exact.

### Round 61: fixed candidate-balanced indexer_score and ported swiglu front-par both neutral/slower

- fix-candbal agent found opt536's illegal address: `is_bal_build_lists()` returned token totals `P|(M<<16)` but the kernel treated it as per-task list lengths, causing 64 staging rounds vs 4 and OOB reads of smem garbage block ids -> page-table OOB -> CUDA_ERROR_ILLEGAL_ADDRESS. Fixed patch returns `(hi_p-lo_p)|((hi_m-lo_m)<<16)`.
- opt561 (clean opt544b + fixed 01_indexer_score_cand_bal.patch, -DIS_CAND_BAL=1, fresh r356; argv verified IS_CAND_BAL=1 in attn24_t6): ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), no crash; profile 943.78 tok/s, launch 4.60 ms vs best 949.35-949.84 / 4.58-4.59 -> slower, reverted/rejected. (Expected -17..-23us did not materialise; the balanced list/gather overhead on 19 tasks outweighs the 4 reindex layers' work reduction.)
- port-frontpar agent ported impl12-route patch 02 to current HEAD => patches/02_swiglu_front_par_head.patch (adds SWIGLU_FRONT_PAR/SWIGLU_FRONT_TMA_W1 default 0, FRONT_WARP lifted up, ROUTE_REC predicate, prefetch gating fix). opt562 (clean opt544b + patch, DSV41_MOE_STATIC_FLAGS="-DSWIGLU_FRONT_PAR=1 -DSWIGLU_FRONT_TMA_W1=1", fresh r357): ran 80 blocks golden-exact, profile 949.02 tok/s, launch 4.59 ms -> neutral vs 949.35-949.84 / 4.58-4.59; rejected/reverted.
- Remote tracked tree clean at 14b0784; best remains opt544b/545 tmix4s/tmix4 949.6-949.8 tok/s, 355 IDs/accept_len=349 exact.

### Round 62: standalone L39 head kernel ACCEPTED — NEW BEST 954.4 tok/s (launch 4.56 ms)

- Fixed/rebased impl13-headsplit (fix-headsplit agent): opt537's hang was odd ring `SMAX=5` + inherited `DFP8_ISSUER_FREE=1` (same job-local `(s&1)==iss` vs `g%SMAX` slot-parity violation class as round 58; within the single 20-stage head GEMM an odd ring flips slot ownership each round -> mbarrier parity deadlock). Patch forces `FP8_ISSUER_FREE=0` whenever the head ring is odd (keeps `ISSUER_FREE=1` for even ring), adds incompatible-env guards, and rebases the head split (`DSV41_L39_HEAD_KERNEL=1`: separate `moe39_head_t6` kernel, `head_first` plan, shared plain MoE module `moe39_t6`) onto clean HEAD.
- opt563 (ring=5, issuer_free=0, fresh r358): 80 blocks golden-exact (354 emitted tokens md5 3b6bf73e..., acc 269), profile 947.98 tok/s, launch 4.59 ms -> slower than best; ring 5 without free issuers does not pay.
- opt563b (DSV41_L39_HEAD_RING=4, plan=head_first, issuer_free=1, same r358): golden-exact; profile **953.86** tok/s, launch 4.57 ms.
- opt563c repeat: golden-exact; profile **954.41** tok/s, launch **4.56 ms** -> confirmed NEW BEST (+4.0..+4.6 tok/s vs opt544b/545 949.35-949.84 / 4.58-4.59). Gain comes from the split head kernel + head_first prefill + shared plain MoE module, not the extra ring stage.
- Committed head split patch (default-off `DSV41_L39_HEAD_KERNEL=1`, best env also `DSV41_L39_HEAD_RING=4`; launch_opt563c.sh). Best remains far from 1000 (~46 tok/s gap).

### Round 63: head-split plan/ring arms: head_first+ring4 confirmed best (954.4 tok/s)

- opt564 (opt563b stack, DSV41_L39_HEAD_PLAN=rr): golden-exact, profile 950.54 tok/s, launch 4.57 ms -> slower than head_first (953.86-954.41); keep plan=head_first.
- Attempted a slot-parity issuer ownership fix for odd SMAX in gemm_fp8_tile.cuh (`(SMAX%2==0)?(s&1):(st&1)`), plus env DSV41_L39_HEAD_ODD_FREE=1 to allow FP8_ISSUER_FREE=1 at head ring=5.
- opt565 (L39_HEAD_KERNEL=1 L39_HEAD_RING=5 L39_HEAD_ODD_FREE=1, fresh r359, issuer_free=1): 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), no deadlock (slot-parity fix works), but profile 944.06 tok/s, launch 4.58 ms -> slower than ring4 head_first (954.41 / 4.56 ms): with odd SMAX the slot-parity split gives one issuer pair 3 slots and the other 2, unbalancing the MMA issue. Reverted the temp header/Python edits; clean HEAD remains 67e5f92.
- Best remains opt563c: L39_HEAD_KERNEL=1 + L39_HEAD_RING=4 (plan=head_first) on opt544b/545 tmix4s stack, profile 954.4 tok/s, launch 4.56 ms, 354 emitted tokens md5 3b6bf73e..., acc 269.

### Round 64: headsplit + tmix4 policy and in-grid adapt fusion neutral/slower

- opt566 (opt563c stack with DSV41_ADAPT_POLICY=tmix4 instead of tmix4s, same r358 cache): golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 948.10 tok/s, launch 4.57 ms vs tmix4s 953.86-954.41 / 4.56-4.57 -> keep tmix4s.
- impl-p2-adapt delivered DSV41_ADAPT_IN_PVF.patch (new pv_tail_fused3_adapt grid 175, CUDA transcription of tmix4s Triton scorer with exact PTX FMA/sqrt/exp/log order, old Triton node removed). opt567 (opt563c + patch + DSV41_ADAPT_IN_PVF=1, r358): ran 80 blocks golden-exact and same acceptance (T decisions identical; log confirms fused scorer in pvf grid, separate node removed), but profile 953.07 tok/s, launch 4.58 ms vs opt563c 954.41 / 4.56 -> slightly slower, not adopted; patch reverted. (Likely adapt CTA under the 40-reg launch_bounds(512,3) cap or pvf contention eats the ~10us theoretical gain.)
- Remote tracked tree clean at e89b198; best remains opt563c (L39_HEAD_KERNEL=1 L39_HEAD_RING=4 + tmix4s): 954.41 tok/s, 4.56 ms, golden exact.

### Round 65: sparse staging fuse and topk-only TP shard golden-exact but slower

- impl-p2-staging patch `01_sparse_attn_stage_fused.patch` (default-off -DSA_STAGE_FUSED=1: fuse load_ids into row staging, drop 2 CTA barriers, keep wait_all + __syncwarp) on opt563c stack, fresh r360 (opt568): 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 947.20 tok/s, launch 4.59 ms vs best 954.41 / 4.56 -> slower, rejected/reverted.
- design-tp-indexer Phase-1 `phase1_topk_tp_shard.patch` (-DDSV41_IT_TP_SHARD=1: contiguous 256-position-block TP8 shard, local it_select/it_compact, 1-round push16 multicast exchange of (key,pos) lists, union re-select bit-exact with tie-by-position; new exchange buffer + reset-active bytes + TP8 deadlock check). opt569 failed the strict "topk alone on SM list" check (attn2 full_r2 topk sits at position 0 of a 3-task list; topk_first only applies when cap>2048 so TOPK_SM_EXCL did not isolate it); check relaxed to require position 0 (no local predecessor, baseline schedule already safe). opt569c (fresh r363): ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), but profile 945.72 tok/s and launch 6.28 ms vs 954.41 / 4.56 -> slower, rejected/reverted. The cross-rank poll/exchange latency and schedule perturbation outweigh the local-select savings on all 8 heavy layers (consistent with prior opt395 +50us).
- Remote tracked tree clean at e89b198; best remains opt563c: L39_HEAD_KERNEL=1 L39_HEAD_RING=4 + tmix4s, profile 954.41 tok/s, launch 4.56 ms, 354 emitted tokens md5 3b6bf73e..., acc 269 (golden exact).

### Round 66: fixed POSTN_DEV wrapper works but slower; SWA wo_a->wo_b fusion slower

- fix-postn-dev found the opt538b wrap bug: `postn_graph.py` passed a caller-owned ctypes array as CUDA_CONDITIONAL_NODE_PARAMS.phGraph_out, but in CUDA 12.9 phGraph_out is a driver-written out pointer (offset 32); driver ignored caller array, bodies stayed NULL -> cuGraphAddEmptyNode rc=1. Fix passes None, uses cuGraphAddNode_v2 (fallback v1), reads back driver pointer and validates bodies.
- opt570/570b (opt563c + fix + DSV41_POSTN_DEV=1, cleared stale static_cache_r358/postn): wrapper now works ([postn] wrapper ready: conditional SWITCH over 6 per-n post graphs), 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), but profile 950.26 tok/s, launch 4.59 ms vs best 954.41 / 4.56 -> slower, rejected/reverted.
- port-swa-fusion delivered 01_swa_woa_fused.patch (default-off DSV41_SWA_WOA_FUSE=1, target T6 swa L0/L1 use existing fused-wo_b path, removes 6-task oa_q node, guards draft/other variants). opt571 (opt563c + flag, fresh r364): 80 blocks golden-exact, profile 952.90 tok/s, launch 4.58 ms vs best 954.41 / 4.56 -> slightly slower, rejected/reverted.
- Remote tracked tree clean at 614cc13; best remains opt563c (L39_HEAD_KERNEL=1 L39_HEAD_RING=4 + tmix4s): 954.41 tok/s, 4.56 ms, golden exact.

### Round 67: HEAD_ARGMAX and verify-tail-overlap patches slower

- port-qv-argmax-fuse delivered 01_head_refine_argmax.patch (DSV41_HEAD_ARGMAX=1: expose head_refine winner as head_ids, copy T int32 ids instead of _qv_argmax_part/_reduce, bit-exact) and 02_verify_tail_overlap.patch (rebased qd6/argmax side-stream fork/join).
- opt572 (opt563c + both flags, r358): 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 949.26 tok/s, launch 4.58 ms vs best 954.41 / 4.56 -> slower.
- opt572b (only DSV41_HEAD_ARGMAX=1): golden-exact, profile 948.59 tok/s, launch 4.58 ms -> also slower; both reverted.
- Remote tracked tree clean at 16a3699; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 68: draft stage5 -> Markov step0 PDL golden-exact but slightly slower

- impl-draft-markov-pdl delivered 01_draft_stage5_markov_pdl.patch (DSV41_MARKOV_PDL=1: mk_tile_fused variant prefetches/does int8 product before griddepcontrol.wait, only logits add/argmax after; programmatic edge stage5->mk0 via tail graph hook; guards pdl/eager graphs/markov kernel3/int8/tcache).
- opt573 (opt563c + flag, r358): logs confirm markov step0 PDL on; 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 951.41 tok/s, launch 4.58 ms vs best 954.41 / 4.56 -> slightly slower, rejected/reverted.
- Remote tracked tree clean at e21033a; best remains opt563c (L39_HEAD_KERNEL=1 L39_HEAD_RING=4 + tmix4s): 954.41 tok/s, 4.56 ms, golden exact.

### Round 69: tmix5 adaptive policy golden-exact but no measured gain

- optimize-adapt-policy delivered 01_adapt_tmix5.patch (DSV41_ADAPT_POLICY=tmix5, policy id6: tmix + tmix4s row4 rules + 6 new lossless rules lowering 7 extra blocks, saved rows 115->125 vs clean oracle 131; offline model +3.2-3.8 tok/s). New features en0/en1/en4/dup5 inside fused scorer, no new args.
- opt574: 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269; policy tmix5 active), profile 953.82 tok/s, launch 4.56 ms.
- opt574b repeat: golden-exact, profile 953.31 tok/s, launch 4.57 ms. vs opt563c tmix4s 954.41 / 4.56 (and repeat 953.86 / 4.57) -> no confirmed gain; extra in-kernel features/rule overhead appears to offset the saved rows in the 24-block profile. Rejected/reverted; keep tmix4s.
- Remote tracked tree clean at a936d84; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 70: proj CB_NS=6 env tweak neutral/slower

- opt575 (opt563c + DSV41_PROJ_FP8_CB_NS=6 so n=4/5 take default proj path instead of CB=2): 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 949.54 tok/s, launch 4.58 ms vs best 954.41 / 4.56 -> slower/no gain.
- Remote tracked tree clean at 2a0df04; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 71: L39 head MXFP4 (e2m1) path works golden-exact but slower

- impl-head-fp4 delivered 01_head_fp4.patch (default-off DSV41_HEAD_FP4=1: target head weights converted FP8 83.2 MB -> MXFP4 44.2 MB, new hop_mx_gemm_w4 in gemm_fp8_tile using existing e2m1->e4m3 prmt/MMA, wblk/sf maps, head_demo _mxfp4 packing; relies on existing exact bf16 top-K refine to restore greedy top1).
- opt576 initially blocked by over-strict guard vs DSV41_W8_TILEMAJOR/BF16_TILEMAJOR (both=1 in opt563c launch; FP4/refine branches already skip both transforms); relaxed guards in head_demo.py/dsv41_static_layer.py for the test.
- opt576c (opt563c + DSV41_HEAD_FP4=1 DSV41_HEAD_REFINE_K=16, fresh r365): compiled/ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 948.65 tok/s, launch 4.59 ms -> slower.
- opt576d (same with DSV41_HEAD_REFINE_K=4, same as baseline refine): also golden-exact, profile 951.41 tok/s, launch 4.56 ms vs best 954.41 / 4.56 -> no gain (FP4 e2m1->e4m3 LUT/issue overhead + full 512-B row scales offset the 39 MB weight reduction; head GEMM is not purely HBM-limited). Rejected/reverted.
- Remote tracked tree clean at f48331f; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 72: SA_K64 on clean 1-CTA stack golden-exact but much slower

- port-sa-k64 delivered 01_sparse_attn_k64_default_off.patch rebased onto clean HEAD (-DSA_K64=1: 64-row K staging layout, sparse_attn dynamic smem 109,712 B vs 128-row ~225 KB).
- opt577 (opt563c + -DSA_K64=1, fresh r366): ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), but launch mean 5.30 ms vs best 4.56 ms (+0.74 ms slower): K64 pair loop/staging on 1-CTA costs far more than any smem/L1 carveout benefit. Rejected/reverted.
- Remote tracked tree clean at 16ef8c2; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 73: sparserows fixed + W13_SCALE_HALF combined golden-exact but no gain

- port-micro-wins delivered 01_sa_idle_rows_exit.patch (fixed builder integration for DSV41_SA_IDLE_EXIT=1 idle-row exit) and 02_w13_scale_half.patch (DSV41_W13_SCALE_HALF=1 W13 scale chunks packed as 256-B halves).
- opt578 (opt563c + both flags, fresh r367): compiled/loaded/ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), profile 952.08 tok/s, launch 4.56 ms vs best 954.41 / 4.56 -> no confirmed gain; reverted.
- Remote tracked tree clean at 7641827; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 74: draft Markov-bias scaling knob hurts acceptance

- tune-draft-accept delivered 01_draft_scale_knob.patch (DSV41_DRAFT_MARKOV_SCALE alpha / DSV41_DRAFT_LOGIT_SCALE beta in mk_tile_fused_bf16_i8: s = v*alpha + lg*beta; default 1/1 bit-identical; alpha==beta is argmax no-op).
- opt579 (alpha=2.0 beta=1): 80 blocks emitted 301 tokens = exact golden prefix (target stream invariant), but accepted sum dropped 269->216, profile 738.37 tok/s -> worse.
- opt580 (alpha=0.5 beta=1): emitted 323 tokens (exact golden prefix), accepted 238, profile 891.52 tok/s -> worse. alpha=1 is the calibrated optimum; rejected/reverted.
- Remote tracked tree clean at 6e84a21; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 75: gap/host-overhead patches all golden-exact but slower

- impl-gap-chain: (a) 01_reset_target_tail.patch (DSV41_RESET_TARGET_TAIL=1, defer 84MB target reset fill to tail window; first patch version missed draft_stage_graph.py hunks -> opt581 TypeError, fixed then opt583): 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269) but launch 5.44 ms / profile 944.14 -> much slower (tail-window fill/barrier costs more than proj contention); (b) 02_qv_tail_overlap.patch (DSV41_VERIFY_TAIL_OVERLAP=1 isolated, opt582): golden-exact, profile 953.50 tok/s, launch 4.57 ms vs best 954.41 / 4.56 -> neutral/slower.
- impl-host-overhead: 00_all_host_overhead.patch (DSV41_HOST_FAST_CUDA + POST_HOT_FINISH + VERIFY_SPIN_WAIT + safe python trim; raw cuGraphLaunch/stream APIs, post pre-queue, spin event wait): opt584 ran 80 blocks golden-exact but launch 5.05 ms slower (spin/raw host path regression); rejected/reverted. Individual host sub-patches not accepted.
- Remote tracked tree clean at 8275d5e; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 76: opt585 isolated host Python trim golden-exact but slightly slower

- opt585 (opt563c + only impl-host-overhead 03_host_python_trim.patch: tmix4s _adapt_read_decision fast path, hoisted _POST_HOT_ENV_OK, cached PostVerify/pin/argmax views, guarded per-block perf_counter): ran 80 blocks golden-exact (354 tokens md5 3b6bf73e..., acc 269), but launch 4.58 ms / profile 948.25 tok/s vs best 954.41 / 4.56 -> neutral/slower; rejected/reverted.
- The 1000 tok/s target at 354 emitted/80 blocks needs 4.05 ms/block launch (-0.51 ms vs 4.56); host-side Python/CUDA overhead is <0.1 ms of that. Gap must close on GPU: attention wall ~1.96 ms (T-invariant, ~0.59 TB/s issue/latency bound) + MoE ~1.83 TB/s (~81% measured HBM) + pre/post verify & draft chain.
- Remote tracked tree clean; best remains opt563c: 954.41 tok/s, 4.56 ms, golden exact.

### Round 77: post-round76 batch (opt587-603): all new candidates negative/neutral; best remains opt563c 954.41 tok/s

- Baseline noise check: opt587 (typo env DSV41_POST_SIDE_WAIT_MERGE ineffective; real flag DSV41_POST_SIDE_LATE_WAIT_MERGE) rerun opt563c: golden exact 354/md5 3b6bf73e..., acc 269, 954.27 tok/s / launch 4.57 ms (median host_wall 4.674 ms).
- opt588 (impl-micro-batch `01_proj_splits10.patch`, DSV41_PROJ_SPLITS10=1: proj_fp8 splits n=4/5 -> 10): golden exact, 949.75 tok/s / 4.61 ms -> slower, reverted.
- opt589 (DSV41_DRAFT_SWIGLU_COARSE=4 patch, draft MoE only, fresh r368): golden exact, 947.60 / 4.58 -> slower, reverted.
- Adaptive accept analysis (adaptive-accept agent): lossless oracle max +5.6 tok/s over tmix4s (16 rows); tmix5 modeled +3.5 but 5 runs avg ~953.8 vs baseline ~954.2 -> neutral; opt590 955.42/4.55, opt593 951.53/4.57, opt594 954.87/4.55 (plus opt574/574b 953.82/953.31), all golden exact -> rejected/reverted. No acceptance rerank lever.
- opt591 (impl-moe-micro R4 `-DDSV41_HQ_PAR_POLL=1`, fresh r369): golden exact, 925.12 / 4.69 -> much slower, reverted.
- opt592 (impl-moe-micro R5 `DSV41_EG_TOKPOLL=1`, fresh r370): golden exact, 946.45 / 4.58 -> slower, reverted.
- opt595 (draft-pipeline `01_adapt_overlap.patch` DSV41_ADAPT_OVERLAP=1): GOLDEN FAIL (342 tokens, md5 14fa2b45, acc 257, 900.25) -> rejected/reverted (archived by agent).
- opt596/598 (draft-pipeline `02_markov_kernel_v2.patch` DSV41_MARKOV_KERNEL_V2=1): opt596 nvcc compile fail extern "C" linkage on template helpers (fixed by moving templates before extern "C"); opt598 fixed: golden exact, 949.48 / 4.58 -> slower, reverted.
- opt597 (attn-reuse-latency `01_reuse_front_plan.patch`+`02_compiler_hook.patch`, DSV41_STATIC_PLAN_REUSE_FRONT=1, fresh r371): golden exact, but profile window had one 220 ms first-use outlier (new plan/compile hitch); steady median host_wall 4.737 ms / steady mean 4.63 vs baseline 4.674 / 4.587 -> slower, reverted. Lesson: a single first-use outlier at block 8/9 can tank launch mean/profile tok/s; compare median/steady and inspect block_records.
- opt599/602 (impl-head-gscales `01_fp8_gscales_head.patch` DSV41_FP8_GSCALES=head): opt599 nvcc fail Fp8Job no member wsc/xsc (prefetch blocks not under #if); opt602 fixed (fresh r374): golden exact, 948.71 / 4.57 (median 4.722, steady 4.614) -> slower, reverted.
- opt600 (post-reset-gap `01_post_fused_tables_commit.patch`, DSV41_FUSED_TABLES_COMMIT=1 DSV41_POST_POS_FROM_VERIFY=1): golden exact, one 218 ms first-use Triton JIT outlier; steady median 4.717 / mean 4.604 vs baseline 4.674 / 4.587 -> slightly slower, reverted.
- opt601 (post-reset-gap `02_head_argmax_mapped_ids.patch`, DSV41_HEAD_ARGMAX=1 DSV41_HEAD_ARGMAX_MAPPED=1, fresh r373): golden exact, 953.0 / 4.57 (median 4.669, steady 4.589) -> neutral vs baseline 4.674 / 4.587; reverted.
- opt603 (combined neutral batch: tmix5 + fused_tables_commit/post_pos_from_verify + head_argmax_mapped + host_python_trim + DSV41_SKIP_E3_EV, cache r373): golden exact 354/md5 3b6bf73e..., acc 269, launch mean 4.54 but profile 946.08 / median 4.708 / steady 4.616 -> combined slower, reverted. All patches + ledger kept locally (NEUTRAL_LEDGER.md, agents/*).
- Post-reset-gap/draft/attn agents confirm: verify attention ~2.4ms (reuse ~50us/latency-bound), MoE ~1.87+0.135*T ms (~80-85% HBM), draft ~390us (stage MoE near roofline, attn latency), tail post 120us + L39 head 75us; no >=20us simple golden-safe path found; remaining target needs structural redesign or stronger drafter.
- Remote tracked tree clean at f4d8c46; best remains opt563c: 954.41 tok/s, 4.56 ms, 354 emitted tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269.

### Round 78: host/early-draft diagnostics and draft/persistent-pair attempts (opt604-608); still 954.41 best

- opt604 (DSV41_POST_TIMING=1 diagnostic on opt563c, cache r358): golden exact, profile 946.23 / median host_wall 4.685ms / steady 4.625ms. POST_TIMING medians: wait_drain 0.3us, pre_replay 1.3us, replay_call 13.2us, sync_wait 4421.6us, post_launch 3.4us, early_draft 52.9us (mean 66us, first-use max 766us).
- opt605/606 (impl-early-draft-host 01_early_draft_host_fast.patch): opt605 UnboundLocalError `time` (local `import time` shadow in draft_stage_graph.run); opt606 UnboundLocalError `_DHIST` (`_DHIST +=` without global in fast `_dev_hist_mirror`). Both fixed in patch (`import time` removed; `_DHIST.extend`).
- opt608 (same patch fixed: DSV41_FAST_EARLY_DRAFT=1 DSV41_FAST_POST_REPLAY=1 DSV41_HOST_LOOP_TRIM=1 + POST_TIMING + HOST_TIMING_DETAIL, cache r358): golden exact 354/md5 3b6bf73e..., acc 269; profile 954.58, median host_wall 4.672, steady 4.585 vs baseline 4.674/4.587 -> neutral. early_draft host median 52.9 -> 29.9us (ed_pre 5.3, ed_run 21.1, ed_head 10.0, ed_tail 8.8, ed_after 0.9; loop_accept 1.6, loop_dev 2.4, loop_log 4.6, verify_replay 4.0), but hidden under GPU post+draft tail; rare host stalls (max post_wait 26.8ms) inflate launch mean to 5.05. Rejected/reverted.
- opt607 (draft-skew 01_draft_head_in_post.patch, DSV41_DRAFT_HEAD_IN_POST=1, cache r358): golden exact, 953.52 / 4.57 (median 4.679, steady 4.590) vs baseline 4.674/4.587 -> neutral/slightly slower; rejected/reverted. Agent trace: draft stage0 start skew median 28.6us across ranks (rank7 last 22/24 blocks, mean +34.5us), post-writer_end to draft_start median 15.1us; moving head into post side stream did not realize the modeled 8-12us in real timing.
- impl-persistent-pair delivered Python-only L3 attn+MoE persistent pair patches (DSV41_PERSISTENT_PAIR_LAYER=3, default off) but not GPU-tested: H100 smem forces SA_V4_STAGE=0; spill risk (original FUSE opt293 +2.1ms); single-pair upper bound 0-2.5us; only 40-pair expansion ~60-100us (still short of 1000).
- Draft skew analysis (draft-skew agent): stage0 rank skew 28.6us median; stage MoE near roofline; no easy draft lever. Adaptive oracle max +5.6 tok/s; attention/MoE per-layer roofline unchanged.
- Remote tracked tree clean at e4bafac; best remains opt563c: 954.41 tok/s, 4.56 ms, 354 emitted tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269.

### Round 78 addendum: opt609 early-draft host fast without POST_TIMING

- opt609 (same fixed early-draft host patch: DSV41_FAST_EARLY_DRAFT=1 DSV41_FAST_POST_REPLAY=1 DSV41_HOST_LOOP_TRIM=1, no POST_TIMING, cache r358): golden exact 354/md5 3b6bf73e..., acc 269; profile 954.53, median host_wall 4.673ms, steady mean 4.584ms vs baseline 4.674/4.587 -> tie within noise; rare host stalls inflate launch mean to 5.07ms. Rejected/reverted; early_draft host reduction is hidden under GPU tail. Remote tracked tree clean at b862197; best remains opt563c 954.41 tok/s.

### Round 79: persistent pair L3 illegal access; hc_coef ssq pre-gather neutral

- opt610 (impl-persistent-pair `01_static_layer_persistent_pair.patch` + `02_e2e_decode_persistent_pair_l3.patch`, DSV41_PERSISTENT_PAIR_LAYER=3 DSV41_E2E_FUSE=0, fresh r375): built/loaded (log `[pair] L3: 54 bufs, 50 maps, 16 counter lines, exchange set 991232 B` vs expected 1085440 B) but runtime CUDA illegal memory access on all ranks; rejected/reverted. Upper bound for single pair was only ~0.5 tok/s; not debugged further; persistent-allpairs agent stopped with no output.
- attn-latency-next delivered hc_coef ssq pre-gather (`01_hc_coef_ssq_pre_gather.patch` + `02_layer_hc_ssq_env.patch`, DSV41_HC_SSQ_PRE_GATHER=1): moves residual sum-of-squares before TP gather peer wait (bit-exact). opt611 failed nvcc static_assert core.cuh(335) "node has fewer slots" (slot_at<BUF_SLOTS,5> unconditional for SHARD=0 draft nodes); fixed to slot_or<...,5,-1> with sharded assert back inside if constexpr.
- opt612/613 (fixed patch, fresh r377, cached repeat): both golden exact 354/md5 3b6bf73e..., acc 269. opt612 955.61 tok/s / launch 4.55 / median 4.679 / steady 4.579; opt613 953.79 / 4.55 / median 4.698 / steady 4.589. Avg 954.70 vs baseline 954.41; steady avg 4.584 vs 4.587 -> neutral, not confirmed; rejected/reverted.
- Remote tracked tree clean at 6c4d63e; best remains opt563c: 954.41 tok/s, 4.56 ms, 354 emitted tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269.

### Round 80: pre-projection overlap (opt614) golden-exact but slower; SM occupancy blocks concurrency

- Implemented DSV41_PREPROJ_IN_VERIFY=1 (impl-preproj-overlap combined producer+consumer patch; 4 parallel agents for producer/split/consumer/stream): verify graph forks a side stream after sublayer 38, runs _dev_chain_qd_tail (QDTailPlan sources moe[36..38]) + ProjFp8.run(qd6, n=6, S=10) into shared proj_out/proj_part, joins at graph end; PostVerify._project_rows skips proj.run/cuBLAS and uses proj_out[:n] (pc_plan unchanged). Expected -58..65us/block.
- opt614 (DSV41_PREPROJ_IN_VERIFY=1, cache r358 rebuild): golden exact 354/md5 3b6bf73e..., acc 269 (same), but profile 937.73 tok/s / launch 4.64ms / median 4.758 / steady 4.669 vs baseline 954.41 / 4.56 / 4.674 / 4.587 -> ~+82us slower. Root cause: verify layer kernels are 132-CTA persistent with ~197-225KB smem (1 CTA/SM) occupying all SMs; the 200-CTA proj kernel cannot co-reside, so it only runs in PDL tail gaps and delays/joins the graph; extra stream/event edges also break PDL continuity. Not fixable by stream/split scheduling without reducing verify SM occupancy; rejected/reverted. Split/stream helper agents stopped.
- Remote tracked tree clean at 3b467bf; best remains opt563c 954.41 tok/s / 4.56ms / golden exact.

### Round 81: non-node nsys and draft logit-scale beta sweep

- opt615 (nsys --cuda-graph-trace=graph diagnostic, opt563c cache r358): nsys graph mode records only graph-level events (CUPTI 960 non-graph kernels; verify layer kernels not expanded), so it cannot resolve inter-layer gaps; no actionable data. Run itself golden exact 933.42 tok/s (instrumented).
- opt616 (01_draft_scale_knob.patch, DSV41_DRAFT_LOGIT_SCALE=0.75, alpha=1.0, cache r358): emitted 323 tokens (md5 01f48675, acc 238) vs golden 354/acc 269; throughput 853.10 tok/s / 4.59ms, steady 95 tok/4.599ms. Lower acceptance; beta ratio 0.75 equivalent stronger Markov relative to draft logits (between alpha=1 and alpha=2 which was also worse); beta=1 remains optimal, rejected/reverted.
- Remote tracked tree clean at e1b55ca; best remains opt563c: 954.41 tok/s, 4.56 ms, 354 emitted tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269.

### Round 82: sparse_attn dry-pass hybrid hang fixed; dry on index layers much slower; pin precopy slower

- SA_DRY defaults to 0 in run_e2e40.sh, so baseline already has dry=false on all sparse_attn nodes (opt619 SA_DRY=0 was a baseline repeat: 952.94/4.57, neutral).
- opt620 (SA_DRY=0 DSV41_SA_DRY_IDX=1, fresh r379: dry=true only for full_r2/full_r1/reindex L2,8,14,20,24,28,32,36): hung at GPU 100% after first dump during capture warmup. Root cause (fix-sadry-idx agent): sparse_attn.cuh `#if DSV41_SA_TAIL_WARM` split-tail calls hardcoded `real=true`; pass 0 dry pass did real global stores + cnt_add/cnt_wait(NS), advancing counters early -> real pass read stale partials and warmup spin deadlocked. Fix: 2-line `true` -> `real` (patch 01_sa_tail_warm_use_real_flag.patch).
- opt624 (fix + SA_DRY_IDX=1, fresh r380): hang fixed, golden exact 354/md5 3b6bf73e..., acc 269, but 902.03 tok/s / launch 4.83 / median 4.959 / steady 4.856 vs baseline 954.41 / 4.56 / 4.674 / 4.587 -> ~+270us slower (dry pass on index layers now costs ~34us/layer under current TAIL_CLEAN/TAIL_WARM/PV_ROLL flags; old TP4 speedup does not transfer). Rejected/reverted.
- opt621 OOM invalid (ran concurrent with opt620); opt622 (DSV41_POST_PIN_PRECOPY=1, cache r358): golden exact, 951.72/4.58 median 4.678 steady 4.600 -> slower, rejected.
- Remote tracked tree clean at 00fe5ad; best remains opt563c 954.41 tok/s / 4.56ms / golden exact.

### Round 83: combined neutral batch ACCEPTED — NEW BEST 961 tok/s (opt631/632)

- Per user rule (batch neutral candidates once 5 accumulate), stacked the compatible neutral patches: (1) hc_coef ssq pre-gather (`01_hc_coef_ssq_pre_gather.patch`+`02_layer_hc_ssq_env.patch`, env DSV41_HC_SSQ_PRE_GATHER=1), (2) head argmax mapped ids (`02_head_argmax_mapped_ids.patch`, env DSV41_HEAD_ARGMAX=1 DSV41_HEAD_ARGMAX_MAPPED=1), (3) early-draft host fast (`01_early_draft_host_fast.patch` fixed, env DSV41_FAST_EARLY_DRAFT=1 DSV41_FAST_POST_REPLAY=1 DSV41_HOST_LOOP_TRIM=1), (4) DSV41_DRAFT_KV_ASYNC=1. (opt607 draft-head-in-post conflicts with early-draft host in e2e_decode and is omitted from the stack.)
- opt631 (fresh cache r382): golden exact 354 emitted tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269; profile **962.31 tok/s**, median host_wall **4.637 ms**, steady mean **4.549 ms** vs baseline opt563c 954.41 / 4.674 / 4.587.
- opt632 (repeat, cached r382): golden exact same md5/acc; profile **959.73 tok/s**, median **4.658 ms**, steady **4.558 ms**.
- Two-run average: **961.0 tok/s** (+6.6 over 954.41), median 4.648 (-27us), steady 4.554 (-33.5us) -> repeatable improvement; accepted and committed. launch_mean_log shows 5.01ms in both runs due rare host stalls outside profile window (steady/profile windows have no >10ms outliers); profile/median/steady confirm the gain.
- Remote HEAD now includes the accepted stack; launch script /home/zhiyuan.xu/h100run/launch_opt631.sh (cache r382). Best new baseline: opt631/632 961 tok/s, golden exact.

### Round 84: tmix5 on new best stack ACCEPTED — 963.3 tok/s

- opt633 (accepted opt631/632 stack + `01_adapt_tmix5_head.patch` env DSV41_ADAPT_POLICY=tmix5, rebuilt cache r382): golden exact 354/md5 3b6bf73e..., acc 269; profile 962.79 tok/s, median host_wall 4.625ms, steady 4.545ms.
- opt634 repeat (cached): golden exact same md5/acc; profile 963.70 tok/s, median 4.620ms, steady 4.541ms.
- Two-run avg 963.25 tok/s, median 4.623, steady 4.543 vs opt631/632 avg 961.0 / 4.648 / 4.554 -> +2.25 tok/s repeatable; accepted. Remote HEAD now includes tmix5 patch; launch /home/zhiyuan.xu/h100run/launch_opt633.sh (cache r382). Best: 963.3 tok/s golden exact.

### Round 85: tail patches on new best ACCEPTED — 964.1 tok/s

- opt635 (opt633/634 best + 01_post_fused_tables_commit.patch [DSV41_FUSED_TABLES_COMMIT=1 DSV41_POST_POS_FROM_VERIFY=1] + 02_verify_tail_overlap.patch [DSV41_VERIFY_TAIL_OVERLAP=1], fresh r383): golden exact 354/md5 3b6bf73e..., acc 269; profile 963.76 tok/s, median 4.615ms, steady 4.540ms.
- opt637 repeat (cached r383): golden exact; profile 964.41 tok/s, median 4.616ms, steady 4.538ms.
- Two-run avg 964.09 tok/s, median 4.616, steady 4.539 vs opt633/634 avg 963.25 / 4.623 / 4.543 -> +0.85 tok/s repeatable (both runs above prior best max 963.70); accepted. Remote HEAD includes both patches; launch /home/zhiyuan.xu/h100run/launch_opt635.sh (cache r383). Best: 964.1 tok/s golden exact.
- opt636 (merged draft_head_in_post on 30dd887, feature active) was neutral/slower (962.65/4.613/4.546) and reverted; note old opt607 had a gate bug so feature had never actually run before opt636.

### Round 86: six-neutral stacked on new best ACCEPTED — 966.5 tok/s

- opt638 (opt635/637 best + six old neutral patches stacked: DSV41_ADAPT_IN_PVF=1 [DSV41_ADAPT_IN_PVF.patch], DSV41_MARKOV_PDL=1 [01_draft_stage5_markov_pdl.patch], DSV41_SWA_WOA_FUSE=1 [01_swa_woa_fused.patch], -DSA_STAGE_FUSED=1 [01_sparse_attn_stage_fused.patch], DSV41_SA_IDLE_EXIT=1 [01_sa_idle_rows_exit.patch], DSV41_W13_SCALE_HALF=1 [02_w13_scale_half.patch], fresh r385): golden exact 354/md5 3b6bf73e..., acc 269; profile 967.11 tok/s, median host_wall 4.599ms, steady 4.526ms.
- opt639 repeat (cached r385): golden exact same md5/acc; profile 965.89 tok/s, median 4.599ms, steady 4.529ms.
- Two-run avg 966.50 tok/s, median 4.599, steady 4.5275 vs opt635/637 964.09 / 4.616 / 4.539 -> +2.4 tok/s repeatable; accepted. Remote HEAD includes all six patches; launch /home/zhiyuan.xu/h100run/launch_opt638.sh (cache r385). Best: 966.5 tok/s golden exact.

### Round 87: extra old-patch stacks and env sweep on 966.5 best — all negative/neutral

- opt640/641 (new best + route_record_publish [asm syntax fixed], head_topk_cache, IT_SKIP_NINF, IS_CAND_BAL, WOA_PRODUCER_QUANT; fresh r386/387): golden exact 354/md5 3b6bf73e..., acc 269, but 948.62 / median 4.678 / steady 4.605 -> slower; rejected/reverted.
- opt645 (new best + head_topk_cache + IT_SKIP_NINF + IS_CAND_BAL only; fresh r388): golden exact, 962.70 / 4.625 / 4.547 -> slower; rejected/reverted.
- opt642/643/644 env-only on new best (cache r385): TAIL_PREFETCH_WARPS=30 966.15/4.602/4.530; TAIL_PREFETCH_MB=24 966.39/4.601/4.528; TAIL_ENG_PACK=4 965.54/4.626/4.533; all golden exact, neutral vs 966.50/4.599/4.5275.
- Remote tracked tree clean at 488586d; best remains six-neutral stack (opt638/639): 966.50 tok/s, median 4.599ms, steady 4.5275ms, golden exact 354/md5 3b6bf73e..., acc 269.

### Round 88: tail-next adapt-in-pvf tmix5 (inactive fallback) and reorder-next engram pipe/rope patches negative

- opt646 (01_adapt_in_pvf_tmix5 + 02_adapt_read_fast_tmix5, fresh r389): golden exact 354/md5 3b6bf73e..., acc 269; log: new C++ pv_tail_fused3_adapt rejected by own reg check (126 regs >112, concurrent pv_tail_prefetch CTA would not co-reside) -> fell back to separate Triton node; profile 964.04 / 4.606 / 4.539 -> effectively baseline/no gain; rejected/reverted.
- opt647 (reorder-next: DSV41_EG_PIPE_LOADS=1 DSV41_EG_NX_PIPE=1 DSV41_SA_ROPE_FS=1, fresh r390): golden exact, 961.13 / median 4.621 / steady 4.553 vs best 966.50 / 4.599 / 4.5275 -> slower; rejected/reverted.
- Remote tracked tree clean at f9a257b; best remains opt638/639 six-neutral stack: 966.50 tok/s avg, median 4.599ms, steady 4.5275ms, golden exact 354 tokens md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269.

### Round 89: drop slower env-only features from six-neutral stack — NEW BEST 967.1 tok/s

- opt661 attempt to drop compile flags SA_STAGE_FUSED/SA_IDLE_EXIT failed nvcc static_assert core.cuh(335) "node has fewer slots" (patched builders/schedules coupled); abandoned.
- opt662 hit disk-full OSError; cleaned 191 old run dirs (241GB runs -> freed 230GB, / now 71%).
- opt663 (launch_opt638 env minus DSV41_ADAPT_IN_PVF=1 [dead for policy6], DSV41_MARKOV_PDL=1, DSV41_SWA_WOA_FUSE=1; fresh cache r397): golden exact 354/md5 3b6bf73e..., acc 269; profile 968.08 tok/s, median 4.594ms, steady 4.519ms.
- opt664 repeat (cached r397): golden exact; profile 966.16 tok/s, median 4.595ms, steady 4.527ms.
- Two-run avg 967.12 tok/s, median 4.5945, steady 4.523 vs opt638/639 avg 966.50 / 4.599 / 4.5275 -> +0.62 tok/s small repeatable; accepted env change (no code change; launch /home/zhiyuan.xu/h100run/launch_opt663.sh, cache r397). Best: 967.1 tok/s golden exact.

### Round 90: adapt scorer overlap with pv tail ACCEPTED — NEW BEST 968.4 tok/s avg (peak 969.4)

- Root cause of old opt595 golden fail: its fork after Markov step j==3 for POLICY 6 raced tmix5's dup5 feature reading DT[4] (mk4 not yet written). New patch `01_adapt_overlap.patch` (agents/adapt-pvf-overlap, env DSV41_ADAPT_OVERLAP=1) forks a side stream only after mk4 end (all dt[0..4] enqueued), runs the unchanged `_adapt_fused_kernel` concurrently with `pv_tail_prefetch` + `pv_tail_fused3`, joins before tail returns; operands disjoint; golden-exact by construction. Log confirms `[adapt-t] scorer+decision on a side stream after the Markov chain (overlaps pv_tail_prefetch + pv_tail_fused3, DSV41_ADAPT_OVERLAP=1)`.
- opt674 (fresh r402, opt663 env + DSV41_ADAPT_OVERLAP=1): golden exact 354/md5 3b6bf73e..., acc 269; profile 967.29 tok/s, median 4.601ms, steady 4.525ms.
- opt675 cached repeat: golden exact; 968.41 / 4.594 / 4.518.
- opt676 cached repeat: golden exact; **969.39** / 4.594 / 4.514.
- Three-run avg 968.36 tok/s, median 4.596, steady 4.519 vs opt663/664 967.12 / 4.5945 / 4.523 -> +1.24 tok/s avg (peak 969.4); accepted and committed. Remote HEAD includes patch; launch /home/zhiyuan.xu/h100run/launch_opt674.sh (cache r402). Best: 968.4 tok/s avg golden exact.

### Round 91: FP8 tensor-core post projection ACCEPTED — NEW BEST 970.0 tok/s avg (peak 970.8)

- Implemented `proj_mma_kernel<M>` / `proj_launch_mma` in demo/deepseek_v4_1_sglang/proj_fp8.{cu,py} (agents/proj-mma/patches/01_proj_fp8_mma.patch, env DSV41_PROJ_FP8_MMA=1, default off; only proj_fp8.so rebuilds): 1-warp CTAs grid (160,8/10)=1280/1600 warps, 0 smem/no barriers, 2-buffer register prefetch, W_PROJ prepacked into [j16][k32][lane][16B] A-fragment layout (78.64MB), m16n8k16 f16-pair MMA with exact e4m3->f16 unpack, fp32 block scale applied after each 32-k sum; q uses hi+lo f16 split (CPU sim rel_l2 2.2e-6). Output feeds only draft main_x/KV ring, so bit-exactness vs cuBLAS not required; golden target stream gate required.
- opt690 (opt674 env + DSV41_PROJ_FP8_MMA=1, cache r402): compiled, golden exact 354/md5 3b6bf73e..., acc 269; profile 969.29 tok/s, median 4.585ms, steady 4.515ms.
- opt691 cached repeat: golden exact; profile **970.75 tok/s**, median 4.578ms, steady 4.507ms.
- Two-run avg 970.02 tok/s, median 4.5815, steady 4.511 vs opt674-676 968.36 / 4.596 / 4.519 -> +1.66 tok/s repeatable; accepted and committed. Launch /home/zhiyuan.xu/h100run/launch_opt690.sh (cache r402). Best: 970.0 tok/s avg (peak 970.8) golden exact.

### Round 92: Markov token-cache 1024 + head refine K=2 on best env — ACCEPTED NEW BEST 971.0 tok/s avg

- opt710 (launch_opt690 env + DSV41_MARKOV_TCACHE_SLOTS=1024 [tcache on, direct-mapped doubled from 512] + DSV41_HEAD_REFINE_K=2 [from default 4], cache r402; env-only, no code change): golden exact 354/md5 3b6bf73e..., acc 269; profile **971.53 tok/s**, median 4.582ms, steady 4.506ms.
- opt711 cached repeat: golden exact; 970.70 / 4.580 / 4.505.
- opt712 cached repeat: golden exact; 970.87 / 4.581 / 4.510.
- Three-run avg **971.03 tok/s**, median **4.581**, steady **4.5067** vs opt690/691 970.02 / 4.5815 / 4.511; all three runs >= 970.70 (prev peak 970.75) -> small repeatable gain; accepted (env change only). Launch /home/zhiyuan.xu/h100run/launch_opt710.sh (cache r402). Best: 971.0 tok/s avg (peak 971.5), golden exact.

### Round 93: MoE ring-window z_q cache (SWIGLU_MOE_ZQ_CACHE) neutral — rejected

- moe-stream-next agent patch `01_swiglu_zq_cache.patch`: caches each CTA's 40 z_q K tiles (40,960 B) once in the unused 16 KB window [16384, W_STAGE) of each ring stage; later W13 items skip the z_q TMA and its mbarrier bytes (bit-exact; ~6.5-7.3% fewer TMA bytes, ~21-27 fewer TMA ops/CTA; target ZQ_CACHE=true).
- opt715 compile fail: `Slots::ZQ_CACHE` referenced dependent-base `KT_LAT`; fixed to `(LAT_ / 128)`.
- opt716 (opt710 env + DSV41_MOE_STATIC_FLAGS=-DSWIGLU_MOE_ZQ_CACHE=1, fresh r403): golden exact 354/md5 3b6bf73e..., acc 269; profile 970.88 tok/s, median 4.578ms, steady 4.508ms.
- opt717 cached repeat (r403): golden exact; 970.78 / 4.586 / 4.509.
- Two-run avg 970.83 / median 4.582 / steady 4.5085 vs opt710-712 971.03 / 4.581 / 4.5067 -> neutral/slightly slower; rejected, patch reverted. Lesson: MoE streaming window is not TMA-box-byte bound (sync/issue/HBM latency dominated); further activation box-traffic cuts (h_q cache) unlikely to pay.

### Round 94: tail Markov optimizations (hit-fast / fused5) neutral-to-slower — rejected

- tail-draft-next agent delivered two preverify_fused.py-only patches on the Markov chain (54us/block in nsys: 5 steps, 67.5% int8-token-cache hits at 6.3us, warm miss 14.2us, cold miss 24.3us).
- opt718 (`01_markov_hit_fast.patch`, DSV41_MARKOV_HIT_FAST=1: 8-row-in-flight hit loop, bit-exact, est -10..-16us): golden exact 354/md5 3b6bf73e..., acc 269; profile 970.68 tok/s, median 4.600ms, steady 4.507ms vs opt710-712 971.03 / 4.581 / 4.5067 -> no gain (median worse); rejected/reverted.
- opt719 (`02_markov_fused5_smem.patch`, DSV41_MARKOV_FUSED5=1: 5 steps in one persistent 128-block x 512-thread kernel, int8 head resident in 229,376B smem+regs, grid barrier after mk_jacobi protocol; log confirms fused5 on, regs=118, no spill): golden exact; profile 969.56 / median 4.605 / steady 4.514 -> slower (always pays the 31.6MB single load even on hit-heavy blocks); rejected/reverted. Lesson: Markov hit/miss mix favors the tcache 5-launch path; a block with mostly hits is already ~30us.

### Round 95: indexer top-k fused/masked select (IT_SEL_FUSE) slower — rejected

- attn-straggler-next agent patch `01_indexer_topk_sel_fuse.patch` (env DSV41_STATIC_IT_SEL_FUSE=1, fresh r404): fuses high-byte histogram into the topk fill and masks pass-1 atomics (bit-exact integer histograms). opt720: golden exact 354/md5 3b6bf73e..., acc 269, but 951.04 tok/s / median 4.671ms / steady 4.597ms (vs 971.03 / 4.581 / 4.5067) -> ~+90us slower; cuobjdump attn24 layer_kernel STACK 96->128 B (new spills) and atomics inside the pipelined fill serialize issue.
- opt721 mask-only variant (original pass-0 scan + IT_SEL_MASK_ONLY=1 masked pass-1, fresh r405): golden exact, 954.27 / 4.671 / 4.588 -> still ~+80us slower; the patched select codegen/spills alone regress. Rejected; patch reverted. Lesson: indexer_topk is not worth touching in layer_kernel at REG=255; any extra state spills everywhere.

### Round 96: wk_part 64-row split (DSV41_WK_SPLIT64=1) neutral/slower — rejected

- opt722 (opt710 env + env-gated hand_grids wk_part grid (2,1,1) in demo.py, fresh cache r406): golden exact 354/md5 3b6bf73e..., acc 269; profile 972.29 tok/s, median 4.573ms, steady 4.501ms (first run looked +1.3 tok/s).
- opt723 cached repeat: golden exact; 967.62 / 4.589 / 4.523.
- opt724 cached repeat: golden exact; 967.22 / 4.620 / 4.527.
- Three-run avg 969.04 / median 4.594 / steady 4.517 vs opt710-712 971.03 / 4.581 / 4.5067 -> neutral/slower (first run lucky); rejected, demo.py reverted. Lesson: larger run variance (±5 tok/s) on schedule-grid changes; require 3 runs.

### Round 97: L39 head ring6+tick1 (single-tick acc scratch, SMAX=6) neutral

- head-kernel-next agent patch `01_l39_head_ring6_tick1.patch` (config.cuh/runtime.cuh/gemm_fp8_tile.cuh/dsv41_static_layer.py; env DSV41_L39_HEAD_TICK1=1 DSV41_L39_HEAD_RING=6): shrinks the split head kernel's Hopper accumulator scratch to 1 tick and drops swiglu acc_s reserve, letting SMAX=6 fit (HOP_ACC_END 226,816B; 3 ring slots/issuer parity, ISSUER_FREE=1 kept, 6 PDL-prefilled stages), bit-exact. Log confirms ring=6 issuer_free=1 tick1=1.
- opt726 (opt710 env + tick1/ring6, fresh cache r407): golden exact 354/md5 3b6bf73e..., acc 269; profile 970.95 tok/s, median 4.581ms, steady 4.507ms.
- opt727 cached repeat: golden exact; 971.60 / 4.581 / 4.505.
- Two-run avg 971.28 / median 4.581 / steady 4.506 vs opt710-712 971.03 / 4.581 / 4.507 -> neutral (tie within noise; +0.25 tok/s). Recorded neutral; patch left applied temporarily for follow-up head patches, keep in pending neutral batch.
- Also opt725 (DSV41_HEAD_REFINE_K=3, cache r402): golden exact, 966.91 / 4.594 / 4.527 -> slower (K=2 best); rejected.

### Round 98: head epilogue publish slower; head no-gather neutral (no confirmed gain) — rejected, head patches reverted

- opt728 (head patch 03 `03_head_epilogue_publish.patch`, DSV41_L39_HEAD_EPI_PUBLISH=1 on top of ring6+tick1, fresh r408): golden exact 354/md5 3b6bf73e..., acc 269; 964.47 tok/s / median 4.610 / steady 4.539 vs ring6 971.28/4.581/4.506 -> ~+30us slower (publish tail placement on GEMM SMs hurts); rejected/reverted.
- opt729 (head patch 02 `02_head_skip_gather_logits.patch`, DSV41_L39_HEAD_NO_GATHER=1 + ALLOW_DUMP override of its --dump guard, ring6+tick1, fresh r409): golden exact (354/md5/acc269); 971.61 / 4.579 / 4.503.
- opt730 cached repeat: golden exact; 970.98 / 4.585 / 4.509.
- Two-run avg 971.30 / median 4.582 / steady 4.506 vs opt710-712 971.03 / 4.581 / 4.5067 -> neutral (logits tensor stale, needs guard bypass); not accepted. All head patches (01/02/03) reverted; remote tree clean at best opt710 env / cache r402.

### Round 99: post device-n graph / deferred reset / PDL prefill scope arms — all neutral-negative or hang

- Post-draft agent patch `01_post_dyn_dev_defer_reset.patch` (device accept kernel + fixed post graph P1; split/deferred target reset fill P2):
  - opt731/732: P1 init failures (first `torch.tensor([ptr], int64)` overflow for >2^63 mapped device ptr; then get_binding("head_refine_ids") returned ~0ull because the buffer is kind `out` not `tensor` -> accept kernel dereferenced -1, illegal/misaligned address). Fixed locally: uint64-bit out_ptr tensor + mapped_host_to_dev_ptr() (cudaHostGetDevicePointer on moe[-1].w["head_ids"].data_ptr()).
  - opt733 P1 active (log confirms accept kernel wired/captured/active): golden exact 354/md5 3b6bf73e..., acc 269; 969.14 tok/s / median 4.585 / steady 4.515.
  - opt735 P1 repeat: golden exact; 969.44 / 4.595 / 4.513 vs opt710-712 971.03 / 4.581 / 4.5067 -> ~1.6 tok/s slower (fixed graph overhead; no host-roundtrip gain realized); rejected/reverted.
  - opt734 P1+P2 (DSV41_DEFER_TARGET_RESET=1): hung at 100% GPU right after `[post-dyn-dev] verify accept kernel wired`, killed after 25 min; P2 deferred-reset path deadlocks before capture; rejected.
- Verify-gap agent patch `01_pdl_prefill_scope.patch` (timing-only scope switch for deferred PDL weight prefill):
  - opt736 (DSV41_PDL_PREFILL_SCOPE=no_head): golden exact; 972.00 / 4.578 / 4.501.
  - opt737 repeat: golden exact; 967.88 / 4.573 / 4.522 (one 5.1ms block).
  - opt738 repeat: golden exact; 968.71 / 4.598 / 4.517. Three-run avg 969.53 / 4.583 / 4.513 vs baseline 971.03 / 4.581 / 4.5067 -> neutral/slightly slower; rejected/reverted.
  - opt739 (DSV41_PDL_PREFILL_SCOPE=no_attn): golden exact; 962.81 / 4.618 / 4.545 -> clearly slower: attention wq_a/wkv prefill during MoE hc_post tail is load-critical; rejected/reverted. PDL prefill scope left as-is.

### Round 100: deferred target reset closed (standalone hang + prior opt583 slower); P1+03 still slower; neutral mega-batch opt742 launched

- opt740 (`02_defer_target_reset_standalone.patch`, DSV41_DEFER_TARGET_RESET_STANDALONE=1 alone on opt710 env, clean HEAD, r402): hung at 100% GPU, killed by 10-min timeout guard; post-draft agent diagnosis: first split block (block 1) deadlocks in one of the novel primitives (channel-6 p2p barrier, rside wait on event recorded after raw cuGraphLaunch post replay, or late re-record/wait of _RESET_SIDE_EVENT); also the same 84MB target-fill deferral was already GPU-tested as opt583 (`DSV41_RESET_TARGET_TAIL=1`, impl-gap-chain, FINDINGS line 1508): golden exact but 944.14 tok/s vs 954.41 baseline (tail-window fill/barrier contention with markov/pvf/adapt exceeds proj contention saving). P2 closed; baseline reset path kept.
- opt741 (regenerated patch01 + manual uint64/mapped ptr fixes + `03_p1_speed_fix.patch`: 8-lane parallel accept kernel, templated proj_mma_dyn<M,S> switch, POST_DYN_DEV=1, r402): golden exact 354/md5 3b6bf73e..., acc 269; 965.27 tok/s / median 4.591 / steady 4.533 (one 5.2ms block) -> still slower than baseline; P1 closed, patches reverted.
- Neutral mega-batch (per user rule, 5 accumulated compatible neutrals stacked on opt710 env): head ring6+tick1 (opt726/727) + MoE zq ring-window cache (opt716/717) + PDL prefill scope no_head (opt736-738) + proj MMA fuse-combine (opt698) + adapt_read_fast_tmix5 (opt672); opt742 fresh cache r410 launched for test.

### Round 101: neutral mega-batch (5 stacked neutrals) slower — rejected

- opt742 (opt710 env + head ring6+tick1 + MoE zq ring-window cache + PDL prefill scope no_head + proj MMA fuse-combine + adapt_read_fast_tmix5, fresh cache r410): golden exact 354/md5 3b6bf73e..., acc 269; 968.36 tok/s / median 4.595ms / steady 4.519ms vs opt710-712 971.03 / 4.581 / 4.5067 -> slower; individual neutrals do not stack positively (synergistic negative); all patches reverted, remote tree clean at HEAD 570d1ab. Best remains opt710-712 (971.03 tok/s avg, golden exact).

### Round 102: indexer prelude hoist schedule ACCEPTED — NEW BEST 972.3 tok/s avg (peak 972.47)

- indexer-latency-next agent patch `01_prelude_hoist.patch` (env DSV41_STATIC_PLAN_PRELUDE_HOIST=1, Python-only planner pass in plan_rebalance.py + compiler.py hook): on the 4 full indexer layers moves 6 compressor + 6 ckv_post + 6 index_k_post tasks to slot1 of SM lists whose slot0 is a prefilling cmp_part GEMM and slot1 is sparse_attn (12 behind sparse_attn, 6 behind indexer_score), removing L2 tok0/1 score stragglers and L20 ckv_post-behind-indexer_q serialization; kernel binary unchanged (zero reg/stack impact), bit-exact. Log: `[plan] prelude hoist: 18 tasks (12 behind sparse_attn, 6 behind indexer_score)`.
- opt743 (fresh cache r411, opt710 env + PRELUDE_HOIST=1): golden exact 354/md5 3b6bf73e..., acc 269; profile 972.43 tok/s, median 4.573ms, steady 4.501ms.
- opt744 cached repeat: golden exact; 971.98 / 4.581 / 4.502.
- opt745 cached repeat: golden exact; 972.47 / 4.577 / 4.501.
- Three-run avg **972.29 tok/s**, median **4.577**, steady **4.5013** vs opt710-712 971.03 / 4.581 / 4.5067 (+1.26 tok/s; all 3 runs above prior peak 971.53) -> accepted and committed. Launch /home/zhiyuan.xu/h100run/launch_opt743.sh (cache r411). Best: 972.3 tok/s avg (peak 972.5), golden exact.
- MoE balance agent (agents/moe-balance-next/NOTES.md): no safe single default-off change >=15-25us; realistic ceiling <10us/block (imbalance spread only 1.6-2.9us; issuer/loader SASS already optimal; tail tuned). No patch.
- Indexer agent honest ceiling: reindex layers have no placement slack; full layers capped by 48 score tasks structurally behind indexer_q (ranked #2 -5..-8us would edit hot score code at REG 255/STACK 96).

### Round 103: reuse-layer hc_coef->wo_b schedule hoist slower — rejected

- indexer-latency-next patch `02_reuse_hc_wob_hoist.patch` (env DSV41_STATIC_PLAN_HC_WOB_HOIST=1, schedule-only on 29 plain reuse layers: move 6 wo_b tasks blocks 17-19 from behind hc_coef to slot1 of their sum_store SMs): modeled -1.1us/layer (~-32us/block), kernel bytes unchanged.
- opt746 (opt743 env + HC_WOB_HOIST=1, fresh cache r412): golden exact 354/md5 3b6bf73e..., acc 269; 956.85 tok/s / median 4.653ms / steady 4.570ms vs opt743-745 972.29 / 4.577 / 4.5013 -> ~+65-70us SLOWER (~+2.2us/layer). Moving wo_b onto the sum_store SM serializes/pushes sparse sum_store slots instead of overlapping; model missed the slot-length/dependency shadow. Rejected; planner reverted to accepted HEAD 2c39e5e (prelude hoist kept). Best remains 972.29 tok/s avg (opt743-745).
- Also indexer agent round-2 bound: 48 score tasks behind indexer_q are structurally invariant (max over slot bases/q_t independent of permutation; only ~0.25-0.5us/layer from chunk-18 placement); kernel-side prologue overlap (-5..-8us) requires REG 255 hot-code edits -> not attempted.

### Round 104: MoE-layer and draft/head schedule hoist scans — no viable candidate (no patch)

- moe-schedule-next agent (agents/moe-schedule-next/NOTES.md): 38 standard MoE layers share one schedule (365 tasks), moe0/moe13 share engram schedule (389 tasks); timing444 stamps are indexed by PDL-permuted SM order. Every cross-node dep is an all-to-all counter barrier; ticket-based swiglu is dynamically balanced (late-start CTAs end within ~1us of early); sum_store/hc_post/engram arrive before ready times. Only sd-stacking candidate trades 0.5-1.6us/layer front saturation for losing 2.0-2.6MB PDL weight prefill (+0.8-1.5us) -> net ~0/negative. No patch.
- draft-schedule-next agent (agents/draft-schedule-next/NOTES.md): 6 draft stage kernels (attn 38.4-39.7us, moe0 41-42, moe1 35.7-36.3, moe2 81-81.5 exposed) and L39 head (74.5 raw / ~62 exposed) have no planner-only placement/hoist clearing ~10us/block; best modeled candidate <~0.7us/moe stage (~2.1us/block, inside noise); head tail/send/topk-cand-refine chain fixed; hx_q parallelization worse (+3.8us). No patch.
- Best remains opt743-745: 972.29 tok/s avg (peak 972.47), median 4.577ms, steady 4.5013ms, golden exact 354/md5 3b6bf73e..., acc 269; launch /home/zhiyuan.xu/h100run/launch_opt743.sh, cache r411, remote HEAD b3bf9b8 clean.

### Round 105: MoE sd-stack schedule pass ACCEPTED — NEW BEST 975.4 tok/s avg (peak 976.32)

- moe-schedule-next agent patch `01_moe_sd_stack.patch` (env DSV41_STATIC_PLAN_MOE_SD_STACK=1, Python-only planner pass in plan_rebalance.py + compiler.py): on 38 standard + moe0/moe13 MoE schedules moves all 40 `sd` gemm_fp8 tasks off their slot-0 `[sd, swiglu]` lists onto the 25 `sgu` + 6 `hs_q` lists (9 sgu lists doubled) before swiglu; freed 40 SMs run `[swiglu]` from ~4.5us instead of ~13.5us. Exact task multiset/deps, max list len 5, one_task_per_sm and PDL permutation/swiglu pos preserved; deadlock-free validated on all 40 opt743 schedules. Log: `[plan] moe sd stack: 40 sd tasks -> 31 sgu/hs_q lists (9 doubled)`.
- opt747 (fresh cache r413, opt743 env + MOE_SD_STACK=1): golden exact 354/md5 3b6bf73e..., acc 269; profile 976.32 tok/s, median 4.557ms, steady 4.484ms.
- opt748 cached repeat: golden exact; 974.80 / 4.559 / 4.490.
- opt749 cached repeat: golden exact; 975.18 / 4.557 / 4.485.
- Three-run avg **975.43 tok/s**, median **4.5577**, steady **4.4863** vs opt743-745 972.29 / 4.577 / 4.5013 (+3.14 tok/s, ~-19us median, -15us steady; all 3 runs > prior peak 972.47) -> accepted and committed. Launch /home/zhiyuan.xu/h100run/launch_opt747.sh (cache r413). Best: 975.4 tok/s avg (peak 976.3), golden exact.

### Round 106: MoE stack follow-ups (HCMIX_STACK, SD_STACK2) neutral/slower — rejected

- moe-schedule-next patch `02_moe_stack_followup.patch` on top of accepted opt747 stack:
  - opt750 (`DSV41_STATIC_PLAN_MOE_HCMIX_STACK=1`: move 32 hc_mix gemm_tile to slot0 of freed [swiglu] SMs 91-122): golden exact 354/md5 3b6bf73e..., acc 269; 975.07 tok/s / median 4.575 / steady 4.488 vs opt747-749 975.43 / 4.5577 / 4.4863 -> neutral/slightly slower (median +17us); rejected.
  - opt751 (`DSV41_STATIC_PLAN_MOE_SD_STACK2=1`: stack all 40 sd onto last 8 sgu lists, 5 each): golden exact; 969.44 / 4.579 / 4.515 -> slower (~-6 tok/s, delays 8 sgu chains); rejected.
- Reverted; best remains opt747-749 975.43 tok/s avg (peak 976.32), median 4.5577ms, steady 4.4863ms, golden exact; launch launch_opt747.sh cache r413, remote HEAD 57503c7 clean.

### Round 107: reuse-layer hc_mix hoist neutral — rejected

- indexer-latency-next patch `03_reuse_hc_mix_hoist.patch` (DSV41_STATIC_PLAN_HC_MIX_HOIST=1: move 4 hc_mix tasks to slot1 of 4 [actq,kv_post,wo_a,sum_store] lists on 29 plain reuse layers; modeled 0..-3.9us/layer central -1.1us): opt752 fresh r414 golden exact 354/md5 3b6bf73e..., acc 269; 974.48 / median 4.566 / steady 4.491. opt753 repeat: 976.19 / 4.566 / 4.481. Two-run avg 975.34 / median 4.566 / steady 4.486 vs opt747-749 975.43 / 4.5577 / 4.4863 -> neutral/slightly worse (median consistently +8us); rejected/reverted. Best remains opt747-749 975.43 tok/s avg.

### Round 108: draft MoE sd-stack schedule pass ACCEPTED — NEW BEST ~976.6-977.9 tok/s (4-run avg 976.01, median profile 976.77)

- draft-schedule-next patch `01_draft_moe_sd_stack.patch` (env DSV41_STATIC_PLAN_DRAFT_STACK=1, Python-only planner pass): verify moe_sd_stack skipped draft MoE stages (draft act_hs grid (5,1,1) vs verify (6,1,1)); new pass moves 40 slot0 `sd` gemm_fp8 tasks off [sd, swiglu, ...] onto 25 sgu + 5 act_hs lists (10 sgu doubled) before swiglu for draft moe0/moe1/moe2 (T=5), freeing 40 SMs to start swiglu at ~3.8us vs ~12.3us. Log: `[plan] draft moe sd stack: 40 sd tasks -> 30 sgu/act_hs lists (10 doubled)` x192 (3 stages x 8 ranks x 8 GPU schedules); verify side untouched. Task multiset/PDL/deadlock validated.
- opt754 (opt747 env + DRAFT_STACK=1, r413): golden exact 354/md5 3b6bf73e..., acc 269; **977.93 tok/s**, median 4.550ms, steady 4.475ms.
- opt755 cached repeat: golden exact; 972.58 / 4.559 / 4.497 (one 5.1ms block).
- opt756 cached repeat: golden exact; 976.92 / 4.557 / 4.480.
- opt757 cached repeat: golden exact; 976.61 / 4.562 / 4.481.
- 4-run avg 976.01 tok/s, median 4.557, steady 4.483 vs opt747-749 975.43 / 4.5577 / 4.4863; median-of-profile-tokens 976.77 vs 975.18; 3/4 runs >=976.6 -> small repeatable gain; accepted and committed. Launch /home/zhiyuan.xu/h100run/launch_opt754.sh (cache r413; includes PRELUDE_HOIST + MOE_SD_STACK + DRAFT_STACK + tcache1024/refineK2). Best: ~976.7 tok/s central (peak 977.93), golden exact.

### Round 109: attention q_norm stack slower — rejected

- indexer-latency-next patch `04_attn_qnorm_stack.patch` (DSV41_STATIC_PLAN_ATTN_STACK=1: move 4 slot0 q_norm tasks on 30 reuse-class layers to slot1 of 4 actq->kv_post lists SM62-65, freeing SMs128-131 for slot0 wq_b64 prefill; modeled ~-1.2us/layer x29 + -1.5 L13 = ~-36us/block): opt758 (opt754 best env + ATTN_STACK=1, r413) golden exact 354/md5 3b6bf73e..., acc 269; 966.18 tok/s / median 4.584 / steady 4.529 vs opt754-757 ~976.7 / 4.557 / 4.483 -> ~-10 tok/s SLOWER (~+30us/block). Real schedule/PDL/wakeup interaction differs from the static model (kv_post pushed ~3us later and/or PDL dispatch order change loses prefill). Rejected; planner reverted. Best remains opt754-757 (~976.7 tok/s central, peak 977.93).

### Round 110: verify qd_tail early side-stream overlap slower — rejected

- post-draft-next patch `04_verify_qd_tail_early.patch` (DSV41_VERIFY_QD_TAIL_EARLY=1, e2e_decode.py only: split verify capture after layer 38, fork _dev_chain_qd_tail on side stream overlapping layer39+head ~75us, join before graph exit): opt759 (opt754 best env, r413, no compile): golden exact 354/md5 3b6bf73e..., acc 269; 971.13 tok/s / median 4.584 / steady 4.506 vs opt754-757 ~976.7 / 4.557 / 4.483 -> slower (~+10us/block; qd side kernel/co-scheduling contends with layer39/head HBM-bound kernels more than the 3.5us saved). Rejected/reverted. Best remains opt754-757.

### Round 111: head cross-kernel QIC (hx_q from L39 MoE post) neutral — rejected

- head-kernel-next patch `04_head_qic.patch` (DSV41_L39_HEAD_QIC=1, Python-only: L39 MoE hc_post_combine writes hx_q via DHCP_WRITE_XQ, head act_quant ghost node, gemm_fp8_tile uses XQ_PREV path; removes ~3.5-5us head startup wait but adds hc_post quant tail and unshares L39 modules): log confirms `qic=hx_q_from_moe_post`.
- opt760 fresh r415: golden exact 354/md5 3b6bf73e..., acc 269; 975.34 / median 4.556 / steady 4.488.
- opt761 cached repeat: golden exact; 977.55 / 4.547 / 4.477.
- opt762 cached repeat: golden exact; 975.17 / 4.562 / 4.489.
- Three-run avg 976.02 / median 4.555 / steady 4.4847 vs opt754-757 976.01 / 4.557 / 4.483 -> neutral (quant tail cancels startup wait; median -2us within noise); rejected/reverted. Best remains opt754-757 (~976.7 central, peak 977.93).

### Round 112: L0/L13 engram hoist schedule pass ACCEPTED — NEW BEST 977.8 tok/s avg (peak 978.72)

- indexer-latency-next patch `05_l0_engram_hoist.patch` (env DSV41_STATIC_PLAN_L0_HOIST=1, Python planner pass): L0 swa+engram moves 12 delayed wo_a onto 12 [sparse_attn, wo_b, hc_post] slot1 lists; 4 hc_mix onto former wo_a source lists slot1 (wq_a->hc_mix->eg_q); 6 eg_q onto 6 [wq_b64, allreduce_send, wo_b] slot1 lists so hc_coef finishes ~26-27us instead of ~48us. L13 moves 25 allreduce_send off behind sparse_attn to immediately before trailing wo_b (sparse/wq_b64/kv_post SM/slot unchanged). Log confirms `engram hoist: L0 12 wo_a -> sparse lists, 4 hc_mix -> wq_a->eg_q slot1, 6 eg_q -> allreduce lists slot1` and `L13 25 allreduce_send -> before wo_b`; other 38 attn + all MoE/draft/head no-ops.
- opt763 (opt754 best env + L0_HOIST=1, fresh r416): golden exact 354/md5 3b6bf73e..., acc 269; **978.72 tok/s**, median 4.550ms, steady 4.471ms.
- opt764 cached repeat: golden exact; 976.51 / 4.559 / 4.481.
- opt765 cached repeat: golden exact; 978.21 / 4.555 / 4.475.
- Three-run avg **977.81 tok/s**, median **4.5547**, steady **4.4757** vs opt754-757 4-run avg 976.01 / 4.557 / 4.483 (+1.8 tok/s, -2.3us median, -7.3us steady; all runs > old median 976.65) -> accepted and committed. Launch /home/zhiyuan.xu/h100run/launch_opt763.sh (cache r416). Best: 977.8 tok/s avg (peak 978.7), golden exact.

### Round 113: adaptive threshold env no-op under tmix5 (policy6 constants hardcoded)

- opt766 (opt763 best env + ADAPT_T2_C1_MAX=0.95 ADAPT_T4_C1_MAX=1.70) and opt767 (1.05/1.90), both cache r416: golden exact 354/md5 3b6bf73e..., acc 269; 978.63/4.552/4.473 and 975.40/4.565/4.487 = run-to-run noise. Source check: POLICY==6 (tmix5) decision branch in adapt_t_graph.py uses hardcoded rule constants, not T2/T4 env thresholds (those feed only legacy/t4/t2t4 branches). No effect; adaptive oracle gap after tmix5 is only 6 verify rows/80 blocks (~negligible). Best unchanged: opt763-765 977.81 tok/s avg (peak 978.72), median 4.5547, steady 4.4757, golden exact.

### Round 114: Markov int8 blocks 264 on new best — ACCEPTED small gain (~978.3 tok/s avg, median -10us)

- opt768 (opt763 best env + DSV41_MARKOV_INT8_BLOCKS=264 [2 blocks/SM for the 5 Markov int8 step kernels; 132 baseline], cache r416 env-only): golden exact 354/md5 3b6bf73e..., acc 269; **979.42 tok/s / median 4.542 / steady 4.468**.
- opt769 cached repeat: golden exact; **980.04 / 4.528 / 4.465**.
- opt770 (DSV41_MARKOV_INT8_BLOCKS=396): golden exact; 975.14 / 4.548 / 4.489 (one 5.1ms block) -> over-subscribed, rejected.
- opt771 repeat 264: golden exact; 974.13 / 4.572 / 4.491 (run variance).
- opt772 repeat 264: golden exact; 979.70 / 4.539 / 4.466.
- Four-run avg 978.32 tok/s, median 4.545, steady 4.4725 vs opt763-765 977.81 / 4.5547 / 4.4757 (+0.51 tok/s avg; median -9.7us; steady -3.2us; 3/4 runs >=979.4, median-of-profile 979.56 vs 978.21) -> small repeatable gain, accepted as env change. Launch /home/zhiyuan.xu/h100run/launch_opt768.sh (cache r416, adds DSV41_MARKOV_INT8_BLOCKS=264). Best: 978.3 tok/s avg (peak 980.04), golden exact.

### Round 115: tcache 2048, Markov PDL, TAIL_ENG_PACK=1 on blocks264 best — all neutral/slower, rejected

- opt773 (DSV41_MARKOV_TCACHE_SLOTS=2048 + blocks264, r416): golden exact; 975.06 / 4.564 / 4.486 -> slower, tcache 1024 stays best.
- opt774 (DSV41_MARKOV_PDL=1 + blocks264, r416): golden exact; 978.43 / 4.545 / 4.473 vs 264 avg 978.32 / 4.545 / 4.4725 -> tie, PDL still neutral.
- opt775/776/777 (DSV41_TAIL_ENG_PACK=1 + blocks264, r416): golden exact all; 979.99 / 4.534 / 4.465; 977.91 / 4.549 / 4.475; 976.87 / 4.560 / 4.481. Three-run avg 978.26 / 4.5477 / 4.4737 vs blocks264+pack2 4-run 978.32 / 4.545 / 4.4725 -> tie/neutral; rejected, keep default pack2.
- Best remains opt768-772: 978.32 tok/s avg (peak 980.04), median 4.545ms, steady 4.4725ms, golden exact; launch /home/zhiyuan.xu/h100run/launch_opt768.sh (cache r416).

### Round 116: TAIL_ENG_PACK=3 on blocks264 best — ACCEPTED small repeatable gain (~980.0 tok/s avg, peak 980.41)

- opt778/779/781 (opt768 best env + DSV41_TAIL_ENG_PACK=3, cache r416 env-only; pv_tail_fused3 grid n_eng_rows/3 + n_emb + ng): golden exact all 354/md5 3b6bf73e..., acc 269; 979.74/4.544/4.468, 979.76/4.547/4.468, **980.41/4.545/4.462**.
- opt780 (TAIL_ENG_PACK=4): golden exact; 978.01 / 4.559 / 4.474 -> worse than pack3; rejected.
- Three-run avg **979.97 tok/s**, median **4.545**, steady **4.466** vs opt768-772 4-run avg 978.32 / 4.545 / 4.4725 (+1.65 tok/s, median tie, steady -6.5us; all 3 runs >=979.74 > prior peak 980.04 except one 979.74) -> accepted env change. Launch /home/zhiyuan.xu/h100run/launch_opt778.sh (cache r416, adds TAIL_ENG_PACK=3). Best: 980.0 tok/s avg (peak 980.41), golden exact.

### Round 117: reset fill grid 528 neutral — rejected
- opt782 (opt778 best env + DSV41_RESET_FILL_GRID=528, r416 env-only): golden exact 354/md5 3b6bf73e..., acc 269; 978.79 / median 4.539 / steady 4.471 (launch_mean_log 6.28) vs opt778-781 979.97 / 4.545 / 4.466 -> neutral/noise, keep grid 264. Best unchanged: opt778-781 avg 979.97 tok/s (peak 980.41), golden exact.

### Round 118: TAIL_PREFETCH off on best — slightly slower, rejected
- opt783 (opt778 best env + DSV41_TAIL_PREFETCH=0, r416): golden exact 354/md5 3b6bf73e..., acc 269; 978.10 / median 4.546 / steady 4.474 vs opt778-781 979.97 / 4.545 / 4.466 -> prefetch still helps slightly; rejected. Best unchanged: opt778-781 avg 979.97 (peak 980.41), golden exact.

### Round 119: draft fast launch on current best — neutral, rejected
- current-trace-next patch `01_draft_fast_launch.patch` (DSV41_DRAFT_FAST_LAUNCH=1, Python-only raw draft graph replay launch; fresh trace suggested exposed writer_end->draft_start gap 17.45us): opt785 979.18 / median 4.534 / steady 4.467; opt786 977.27 / 4.550 / 4.477; both golden exact. Two-run avg 978.23 / 4.542 / 4.472 vs opt778-781 979.97 / 4.545 / 4.466 -> neutral; rejected/reverted. Fresh nsys analysis (agents/current-trace-next/NOTES.md) confirms no kernel regression, all 14536 verify boundaries PDL-covered, verify attn ~1975us latency-bound + MoE ~2055us near HBM bound; no clean >=20us patch found.

### Round 120: reset fill slimming (sparse hc_mix + skip draft routed, -6.1MB) neutral/slower — rejected
- reset-slim-next patch `01_reset_slim_hc_mix.patch` (DSV41_RESET_SPARSE_HC_MIX=1 strided 192B/row hc_mix prefix fill, DSV41_RESET_SKIP_DRAFT_ROUTED=1; log confirms chunks 5429->4949, draft routed -0.92MB): opt787 golden exact 354/md5 3b6bf73e..., acc 269; 978.05 / median 4.547 / steady 4.473 (launch_mean 6.67). opt788 repeat: golden exact; 976.85 / 4.551 / 4.481. Two-run avg 977.45 / 4.549 / 4.477 vs opt778-781 979.97 / 4.545 / 4.466 -> neutral/slower; strided fill overhead offsets the 6.7% byte cut; rejected/reverted. Best unchanged: opt778-781 979.97 avg (peak 980.41), golden exact.

### Round 121: IT_NOINLINE compile flag mixed — rejected
- opt790/791/792 (opt778 best env + -DIT_NOINLINE=1, fresh cache r417): golden exact all; 980.19/4.525/4.458, 975.68/4.535/4.484, 977.80/4.543/4.476; avg 977.89/4.534/4.473 vs opt778-781 979.97/4.545/4.466 -> mixed/slightly slower; rejected, keep no flag. arch-topk-split prototype patches (02_attn_topk_split + IT_SEL_FUSE) not GPU-tested (expected best -10us, high risk). Best unchanged opt778-781 979.97 avg (peak 980.41).

### Round 122: attention topk split + IT_SEL_FUSE prototype — golden exact but much slower, rejected
- opt793 (arch-topk-split patches 01_indexer_topk_sel_fuse + 02_attn_topk_split, env DSV41_STATIC_ATTN_SPLIT=topk DSV41_STATIC_IT_SEL_FUSE=1, fresh r418): compiled/ran golden exact 354/md5 3b6bf73e..., acc 269; 944.35 tok/s / median 4.717 / steady 4.633 vs 979.97 / 4.545 / 4.466 -> ~+125us/block slower (2 extra kernel launches per heavy layer + PDL/resume overhead + likely residual topk spills dominate the intended IT_SEL_FUSE gain). Rejected/reverted; best remains opt778-781 979.97 avg (peak 980.41).

### Round 123: MARKOV_L2_PIN_MB=0 on best — slightly slower, rejected
- opt794 (opt778 best env + DSV41_MARKOV_L2_PIN_MB=0, r416): golden exact 354/md5 3b6bf73e..., acc 269; 978.69 / 4.546 / 4.472 vs opt778-781 979.97 / 4.545 / 4.466 -> slightly slower; keep default L2 pin. Best unchanged opt778-781 979.97 avg (peak 980.41).

### Round 124: indexer topk half-streaming (IT_HALF_STREAM) golden exact but slower — rejected
- opt795 (indexer-topk-next patch 01_indexer_topk_half_stream, -DIT_HALF_STREAM=1, fresh cache r419): score publishes one release bit per 256-position half into score node counter line; topk streams fill + pass-0 histogram. Golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 958.52 tok/s / median 4.652ms / steady 4.568ms vs opt778-781 979.97 / 4.545 / 4.466 -> ~+105us/block slower (114 score tasks x per-half release fences + streamed topk overhead). Reverted.

### Round 125: proj_mma cp.async shared-memory ring slower e2e — rejected
- opt796/797 (thin-m-next patch 01_proj_fp8_mma_cp_ring, env DSV41_PROJ_FP8_MMA_CP=1, cache r416; unit gate bit-exact TOTAL_BAD 0): golden exact 354/md5 3b6bf73e... acc 269; 977.33/4.563/4.479 and 977.71/4.563/4.477 vs 979.97/4.545/4.466 -> e2e consistently ~-2 tok/s / +18us median slower. Reverted; proj_mma stays accepted MMA path.

### Round 126: markov fast finalize neutral — rejected
- opt798 failed before GPU: ctypes argtypes typo for mk_tile_fused_bf16_i8_tc_ff_launch (argument 19).
- opt799 (fixed argtypes [v]*11+[i]*7+[v]*2; env DSV41_MARKOV_FAST_FIN=1, cache r416): golden exact 354/md5 3b6bf73e... acc 269; 979.0 / median 4.549 / steady 4.471 vs 979.97/4.545/4.466 -> neutral/slightly slower; rejected. Best remains opt778-781: 979.97 tok/s avg (peak 980.41), median 4.545ms, steady 4.466ms, golden exact.

### Round 127-128: persistent attn+MoE pair kernel (single L3) — runs golden-exact after V4 fix but slower; rejected
- Rebased persistent-pair-rebase patches on 69d9eb6 (DSV41_PERSISTENT_PAIR_LAYER=3, DSV41_E2E_FUSE=0). opt800/opt801 IMA at first eager step traced to forced -DSA_V4_STAGE=0 with -DSA_PROLOGUE_FAST=1: sparse_attn !V4 window-row dequant reads up to offset 222687 B past the 204304 B V4=0 dynamic smem (16.9 KB OOB; same root cause as opt610). Fix patch 03: pair default DSV41_PERSISTENT_PAIR_V4STAGE=1 (dynamic 225280 + static 5120 = 230400 <= 232448 B); pair builds with -DSA_V4_STAGE=1, REG 255 STACK 272 (standalone attn3 REG 255 STACK 80, moe3 STACK 0), exchange set 1085440 B, 55 bufs / 50 maps / 16 counter lines.
- opt804 (fresh pair3 build in cache r420): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 974.18 tok/s / median 4.568 ms / steady 4.492 ms vs opt778-781 979.97 / 4.545 / 4.466 -> ~+23us slower.
- opt805 cached repeat: golden exact; 973.68 / 4.579 / 4.496 -> confirmed ~+25-34us slower for one pair. Merged-TU spill (STACK 272) + phase-1 SM permutation cost far exceed the ~1.5-2.5us boundary saving; 37-pair expansion rejected. Reverted all pair patches; best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545ms, steady 4.466ms, golden exact.

### Round 129: markov int8 L2 evict_first hints slower — rejected
- thin-m-next patch 03 (preverify_fused.py only, env DSV41_MARKOV_L2_EVICT_FIRST=1/0.5 + DSV41_MARKOV_INT8_PIN_MB, bit-exact cache-policy operand change on mk_tile_fused_bf16_i8 weight cp.async): opt806 pure EF (=1, 0MiB pinned) golden exact 354/md5 3b6bf73e... acc 269; 973.39 / median 4.555 / steady 4.489 (lost warm-miss L2 hits as predicted). opt807 hybrid (=1 PIN_MB=16) golden exact; 978.47 / 4.549 / 4.473 vs opt778-781 979.97 / 4.545 / 4.466 -> no gain (slightly slower); rejected/reverted. Dirty-L2 writeback model does not convert to e2e gain.

### Round 130: draft stages structural review — no viable >=10us candidate (analysis only, no patch)
- draft-struct-next (local agents/draft-struct-next/NOTES.md) audit of opt784 trace + draft layer.cu: stage effective work attn0 47.7, moe0 42.2, attn1 38.3, moe1 37.1, attn2 38.4, moe2+head 81.6 us; cross-rank skew host jitter; moe body at HBM roof (E4M3 trimmed 2.4-2.9 TB/s), moe2 head 85.8MB ~2.0 TB/s; postdraft critical path markov 49.6 + max(adapt 21.0, pvf 21.0). No new bit-exact structural lever >=10us (only unattempted L2 prefetch of stage0 slices <=3-4us, not implemented). No test run.

### Round 131: cross-kernel producer-counter wait (xlayer-cnt-next) golden exact but much slower — rejected (spills)
- opt808/opt809 build blockers: DSV41_STATIC_HCP_FAST_END=1 default adds -DHCP_FAST_END=1 (incompatible with release handoff); hc_post_combine_one_task unconditional #error under global -DSTATIC_X_FLAG (uninstantiated template). Worked around with env HCP_FAST_END=0 + guard relaxation; agent folded fixes into patch v2.
- opt810 (xlayer-cnt-next patch 01 + workarounds, fresh cache r422, env DSV41_XLAYER_CTR_WAIT=1 DSV41_XLAYER_CTR_WAIT_LOG=1 DSV41_STATIC_HCP_FAST_END=0): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 732.17 tok/s / median 6.041 ms / steady 5.987 ms vs opt778-781 979.97 / 4.545 / 4.466 -> +~1.5 ms slower. Resource: attn3 layer_kernel STACK 80 -> 1424 B (REG 255): enabling STATIC_X_FLAG drags in H1 scaffolding and massive spills; spills dominate any boundary saving. Rejected/reverted; would need register-neutral minimal handoff plumbing (no STATIC_X_FLAG) to retest. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 132: cross-kernel counter wait v3 (register-neutral) golden exact but slower — rejected
- opt811 (xlayer-cnt-next v3 patch: shared-memory xl_in_s, no G passed to noinline task; attn3 layer_kernel REG 255 STACK 80 restored, no prologue G copy; env DSV41_XLAYER_CTR_WAIT=1 + LOG, fresh cache r423, HCP_FAST_END auto-stripped): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 966.06 tok/s / median 4.601 ms / steady 4.531 ms vs opt778-781 979.97 / 4.545 / 4.466 -> ~+55-65 us/block slower (~+0.7us/boundary). With spills fixed the handshake itself (24 serialized release-adds per post node + acquire + proxy fence + polling) costs h~2us/boundary, more than the PDL grid-wait path it replaces (105.7 - 79h model). Cross-kernel counter wait abandoned; reverted. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 133: indexer topk 12-bit high-radix single pass (IT_H12) golden exact but much slower — rejected
- opt812 (indexer-topk-next patch 03_indexer_topk_h12_12bit, -DIT_H12=1, fresh cache r424): 4096-bin packed hist with 8 bank-shifted copies + low-nibble resolve + fused mask emit; golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 910.79 tok/s / median 4.897 ms / steady 4.807 ms vs opt778-781 979.97 / 4.545 / 4.466 -> ~+350 us/block slower. Resource: attn2 STACK 192->208, attn20 208->288, attn24 96->112; 4096-bin x8 hist init/reduce + divergent low-nibble loop/divergence dominate. Rejected/reverted; multi-CTA direction by agent judged not credible >=10us (old IT_CTAS=2 +69us, two-way opt531 +47us; fixed ~5.5-6.7us per select/merge). Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 134: sparse_attn split-tail WIDE / ACQREL slower — rejected
- sparse-chain-next patch 01_sa_tail_wide (default-off -DDSV41_SA_TAIL_WIDE=1 one-warp-per-128-col tail merge/quant, -DDSV41_SA_TAIL_ACQREL=1 single acq_rel split counter; bit-exact), fresh caches r425/r426:
  - opt813 (both flags): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 964.83 / median 4.600 / steady 4.535 vs opt778-781 979.97 / 4.545 / 4.466 -> ~+55us/block slower. STACK not worse (attn3 64 vs 80, attn2 176 vs 192, attn24 96).
  - opt814 (TAIL_WIDE alone, ACQREL off): golden exact; 970.22 / 4.592 / 4.512 -> still ~-10 tok/s slower (~+47us/block).
  - Rejected/reverted; sparse_attn stays at accepted code (agent review also closed >1.5-2us/layer sparse task structural options). Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 135: proj_mma TMA bulk ring (plain / evict_first) golden exact but neutral — rejected
- thin-m-next patch 04_proj_fp8_mma_tma_ring (DSV41_PROJ_FP8_MMA_TMA=1, optional _TMA_EF=1; 1D cp.async.bulk 4-stage smem ring, 4-deep q/scale prefetch, same proj_mma_qfrag/tile order). First build IMA fixed: TMA dst used shared-space address while consumer added the same shared offset to the generic smem pointer; fixed to relative offsets -> unit bit-exact TOTAL_BAD 0 for both plain and EF. proj_fp8.so rebuild only (cache r416).
- opt815 (TMA plain): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 979.01 / median 4.551 / steady 4.471 vs opt778-781 979.97 / 4.545 / 4.466 -> neutral/slightly slower.
- opt816 (TMA + L2::evict_first): golden exact; 978.0 / 4.553 / 4.473 -> neutral/slightly slower.
- Also diagnosed opt796/797 cp.async ring: delta scales with n (S=8 nkt=60 +15.9us vs S=10 nkt=48 +2.0us), per-warp serialized ~1.20us/k32; cp ring did not lift the ceiling. proj_mma stays accepted register-LDG MMA path. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 136: attention front-chain structural review — no viable >=1-2us/layer candidate (analysis only, no patch)
- attn-front-next (local agents/attn-front-next/NOTES.md) audit of HEAD 8b816b0 task code, opt778 attn0/2/3/13/20/24 schedules + timing444: reuse L3 chain wq_a 8.0 -> q_norm 10.2 -> wq_b 13.7-14.0 -> sparse 21.3-22.7 -> wo_a 27.4-28.3 -> wo_b 32.2-33.3 (stragglers 37.5) -> sum_store 33.8-34.5 -> hc_post 39.9-40.4; hc_post own post-landing work only ~1.5-1.8us, tail dominated by cross-rank mailbox landing + 4-part ssq rendezvous; local tail hoists already measured neutral (opt612/613 HC_SSQ_PRE_GATHER, opt752/753 hc_mix hoist). Fusion/finer-granularity candidates already exist or tested slower (WOB publish, fold_sumstore +59us, draft sum_store->hc_post +100us, q_norm fusion slower, reuse_front +63us, hc_wob +65-70us). Remaining fineness bound <0.5-0.9us/layer. No patch, no test run.

### Round 137: MoE swiglu streaming review + SWIGLU_STATIC_FIRST smaller/slower — rejected
- moe-swiglu-next (local agents/moe-swiglu-next/NOTES.md) SASS audit of opt778 moe0 layer_kernel (REG255 STACK0): W13 split atom 430 instr/634 static cycles; e2m1->f16 conversion 240 instr (55.8%) irreducible on Hopper (PRMT LUT same 15 instr/8 weights); W2 ~57% conversion; z_q/h_q/scale TMA-box cuts <=1 MB/layer; front/tail levers closed; no >=1us/layer bit-exact structural change found.
- Patch 01_swiglu_static_first (-DSWIGLU_STATIC_FIRST=1 static first W13 entry per CTA, removes initial contended ticket atomic; expected 0.1-0.7us/layer):
  - opt817 (fresh cache r527): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 976.07 / median 4.556 / steady 4.484.
  - opt818 cached repeat: golden exact; 976.08 / 4.568 / 4.485. Both runs ~-4 tok/s / +11us median slower than opt778-781 979.97 / 4.545 / 4.466 -> rejected/reverted. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 138-140: 128-thread / 2-CTA-per-SM attention probe (M0+M1a non-sparse) — bit-exact but no win, stopped at M1a kill gate
- x128-plan + x128-infra-impl + x128-tasks-impl (local agents/x128-plan, agents/x128-infra-impl, agents/x128-tasks-impl): full redesign SPEC; infra patches 00-04 (dynamic STATIC_THREADS/NLIST, 264-list compiler split, occupancy gate/carveout, probe scoping); task patches 05-08 (fused wo_b SMAX2 fix, 4-warp GEMM ring SMAX2/ACC2 with FP8_ISSUER_FREE=0, 128T ports of act_quant/q_norm/kv_post/sum_store/hc_coef/hc_post_combine/allreduce_send, SA_128T_STUB sparse stub). Applied on HEAD 37eba53; probe env DSV41_E2E_FUSE=0 DSV41_X128_PROBE=1 DSV41_X128_LAYERS=3 DSV41_X128_SA_STUB=1.
- Build gate PASS: opt820 build-only loaded all 40 layers; attn3 cubin REG 254 STACK 0 SHARED 2048; generated layer.cu STATIC_SMS 132 / STATIC_LISTS 264 / CTAS_PER_SM 2 / THREADS 128 / MIN_BLOCKS 2 / SMAX 2 / ACC_STAGES 2 / -DSA_128T_STUB=1 -DFP8_ISSUER_FREE=0. Needed two remote workarounds: allow run_e2e40's global STATIC_RING_STAGES_T16=4 in probe guard (target flags rewrite to 2); DecodeProfile needs PROFILE=0 for short SPEC.
- Functional smoke PASS: opt822 (SPEC=8, PROFILE=0) ran rc=0 with no hang/IMA (stub sparse zeros => non-golden token stream expected, 32 emitted).
- Bit-exact gate PASS: opt823 (baseline 256T one-step dump) vs opt824 (128T probe one-step dump, DSV41_E2E_ONE=1 DSV41_E2E_DUMP_ALL): all 8 ranks attn3 upstream buffers torch.equal: x_q, wq_a_part, qr_q, wkv_part, hc_mix, hc_coef, h_pre, positions, y; only sparse-stub-downstream (o_q, oa_q, wo_b_part, streams_out, x_out and moe3) differ as expected; attn00/attn02 all 15 tensors equal.
- Timing kill gate FAIL: opt827 steady-state nsys graph replay (X128 probe L3 stub, SPEC=16, PROFILE window 8 blocks): 128T attn3 (grid264/block128, sparse stub free) median duration 48.6 us (rank range 47.9-49.6, min 46.0, max 52.2) vs opt778 baseline attn3 raw ~49.4 us WITH real sparse_attn (~7-10 us critical work). Removing real sparse did not shorten the kernel: non-sparse 128T tasks regressed by ~8-10 us/layer due to SMAX2/ACC2 halved ring/acc pipeline and 4-warp tasks with unchanged node grids (all attention node grids <=132 tasks, so 2 CTA/SM cannot add per-node parallelism). This triggers the M1a kill gate (gemm/wq/wo spans regressed badly before sparse rewrite). The only latency-preserving sparse alternative (NS=10 half-pair, new algorithm) would still sit on a ~+8-10us/layer non-sparse regression base (40 layers ~+320-400us/block), so 128T/2-CTA cannot reach 1000 tok/s in this design. Stopped before M1b/M2/M3; all patches reverted. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 141: host OMP/BLAS single-thread env neutral — rejected
- opt828 (opt778 best env + OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, cache r416 env-only): golden exact 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 978.31 / median 4.546 / steady 4.477 vs opt778-781 979.97 / 4.545 / 4.466 -> neutral/slightly slower; host thread contention is not the source of draft-rank launch skew. Rejected. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 142: 128T doubled task grids + balanced 264 lists + real 128T sparse (K64 NS5 golden exact; NS10 golden FAIL and slower) — rejected, stopped
- x128-grid patches (local agents/x128-grid/patches/09_x128_grid_double.patch, 10_x128_list_balance.patch) on top of 00-08: wq_a rows64 40->80, wo_b fused rows64 80->160, act_quant column slices y2->5 (12->30), sum_store token split 40->80; total tasks 568/264 lists; balanced CTA lists enforce concurrent groups on distinct physical SMs. Build PASS opt829 (fresh r428): attn3 REG 237 STACK 0 SHARED 2048, grids confirmed, all 40 layers loaded.
- Stub-probe steady nsys attn3 (grid264/block128): opt830 grid-double+balance 54.9us; opt831 balance-only 55.2us; opt832 grid-double-only 47.4us vs opt827 old-grid stub 48.6us and opt778 baseline 49.4us WITH real sparse. CTA balance hurts (~+7us); grid doubling helps only ~1.2us; removing sparse work still leaves non-sparse ~5-6us/layer slower than baseline-implied.
- x128-sparse patches (local agents/x128-sparse/patches/09_sparse_128t_k64.patch, 10_sparse_128t_ns10.patch, 11_x128_ns10_plan_normalize.patch): 09 128T K64 sparse (SA_SMEM 109,712 / launch 111,616, grid z=5); 10 NS=10 half-pair split (grid 6x2x10=120); 11 normalizes NS10 physical-SM plan/placement (hand_plan's 120 sparse tasks left only 12 SMs; hc_post concurrent x-parts collided mod 12).
- opt833 (128T attn3, K64 NS5, grid double on, CTA_BALANCE=0, fresh r429, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; REG 255 STACK 0; profile 963.14 tok/s, median 4.618ms, steady 4.544ms vs opt778-781 979.97 / 4.545 / 4.466 -> one-layer 128T+K64 is ~+73us/block slower (4-warp K64 sequential-block sparse dominates).
- opt837 (128T attn3, K64+NS10 z=10, grid double on, CTA_BALANCE=0, fresh r430, 80 blocks): plan validation/build/run OK (after disk-full cleanup freed 233G) but GOLDEN FAIL: emitted 352 md5 bb18b7ff643bf0a1c0a7e9ae5c40d999 acc 267 (expected 354/3b6f/269) — NS10 O partial-merge arithmetic order differs from official running-O order at last bit (agent had flagged the NS5 split last-bit caveat); profile 911.63 tok/s, median 4.584ms, steady 4.523ms, 100 tokens/24 blocks. NS10 both golden-wrong and still slower than baseline (+~39us/block for one layer).
- Conclusion: full 128T/2-CTA with doubled grids/granularity cannot beat opt778: even zero-cost sparse stub is 47.4us vs 49.4us baseline-with-sparse (~5us non-sparse regression from halved SMAX2/ACC2 ring and 4-warp tasks), K64 sparse adds ~70us/layer and NS10 is golden-wrong and still ~+39us/layer. All x128 patches reverted; remote tree back to HEAD f76c708 clean. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 143: -use_fast_math static kernel compile golden FAIL and slower — rejected
- opt838 (opt778 env + EXTRA `-use_fast_math`, fresh cache r431, env/flag only): emitted 340 tokens md5 739ffeeb05787b44e2a9b4783d284eca acc 255 (golden FAIL vs 354/3b6bf73ef631ee7baffbe48d536d6ae7/269); profile 936.68 tok/s, median 4.575 ms, steady 4.496. Rejected/reverted. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 144: 256T NS=10 half-pair sparse with exact O-register handoff — golden exact but much slower — rejected
- x128-sparse patches 12_sa_ns10_256t.patch + 13_sa_ns10_256t_plan_flat.patch (local agents/x128-sparse): 256T/1-CTA baseline compressed layers with sparse grid z=10 (120 tasks, K64 layout SA_SMEM 109,712/launch 111,616); block0 task stores live fp32 accm fragments (8 KB) + ready flag, block1 task loads them, applies baseline sc_mul sc1 and block1 MMA k-steps to reproduce exact NS=5 pair partials, then unchanged NS=5 tail; compiler normalize_physical_sm_lists + hand_plan flat round-robin for NS10 layers (fixes TOPK_SM_EXCL L20 m=132==sms modulo-zero/task-drop).
- opt840 (opt778 env + DSV41_SA_NS10=1, fresh cache r433, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269. Profile 889.85 tok/s / median 5.019 ms / steady 4.921 ms vs opt778-781 979.97 / 4.545 / 4.466 -> ~+470 us/block slower. 120 sparse tasks occupy 120 of 132 SMs (front/after tasks squeezed to 12 SMs / flat round-robin serialization) plus K64 4-active-warp QK and serialized block0->block1 PV handoff dominate; NS10 sparse is golden-exact but cannot beat baseline. Reverted all patches; remote HEAD a320b29 clean. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 145: dense-candidate two-level block prune for indexer_topk — golden exact but slower — rejected
- sparse-indexer-algo patch 02_indexer_topk_blk_prune_dense.patch (supersedes 01; -DIT_BLK_PRUNE=1): fill builds bmax per 8-position block + high-byte histogram in one pass; exact block-max threshold L via two it_pick scans; alive full blocks (bmax>=L) listed ascending and gathered with aligned uint4 copies into a separate dense candK array (IT_BLK_CAP=8192, smem below existing 109,712 launch max), unchanged it_select/it_compact run over dense ~4k candidates with lambda mapping back to original positions; fallback to full array if capacity exceeded. Exact (3060-case simulation identical).
- opt854 (opt778 env + -DIT_BLK_PRUNE=1, fresh cache r436, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; profile 973.61 tok/s / median 4.572 ms / steady 4.495 ms vs post-reboot baseline opt853 978.64 / 4.545 / 4.475 and opt857 979.40 / 4.548 / 4.470 -> ~+20..+27 us/block slower; rejected/reverted.
- Environment note: earlier opt846/847/848/849/850 timings (~749-762 tok/s) were invalid — an ncu run left NVML clock locks on GPU4/5 (1350 MHz, ~77-84W) and GPU removal state wedged; stopping gdm3 triggered nvidia-drm remove failure due to skyhappy server fds; node warm reboot (22:49 up) restored 8 GPUs at 1980 MHz. opt852 first post-boot run 945.88 was noisy; opt853/opt857 normal. Do not run ncu on this shared node.

### Round 146: gemm_tile tile_epilogue T-loop unroll — golden exact, marginal/neutral — queued for neutral batch
- sass-stalls-next patch 01_gemm_epi_t_unroll.patch (-DDSV41_EPI_T_UNROLL=1): #pragma unroll on tile_epilogue `for (int t = 0; t < T; t++)` loops and publish loops in gemm_tile.cuh / gemm_fp8_tile.cuh to remove local frame STL.128/LDL spill in gemm_fp8_task<...,64>.
- opt855 (opt778 env + -DDSV41_EPI_T_UNROLL=1, fresh cache r437, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 979.85 tok/s / median 4.539 ms / steady 4.467 ms.
- opt856 (cached repeat r437): GOLDEN EXACT 354/3b6f/269; 981.19 tok/s (new peak) / median 4.545 ms / steady 4.461 ms.
- vs post-reboot baseline opt853+opt857 avg 979.02 / steady 4.4725, and historical best opt778-781 979.97 avg (peak 980.41) / 4.545 / 4.466: mean +1.5 tok/s (+0.15%), steady -8.5 us/block, within run-to-run noise (baseline spread 0.76 tok/s). Recorded as neutral/marginal, default-off flag, queued for neutral batch retest; best confirmed remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 147: MoE read-amplification audit + L2 prefetch design — corrected model, no candidate (analysis only, no patch)
- moe-l2-readamp (local agents/moe-l2-readamp/NOTES.md, byte_model.py): the earlier "2.918 MB/expert actual vs 2.352 MB logical (~350 us/block)" was a modeling artifact from the pre-W13_SCALE_HALF stack (agents/vrf10-bwmodel). Exact decomposition of 2,918,400 B/expert: W13 values 1,474,560 exact; W13 scales 184,320 -> now 92,160 exact logical via DSV41_W13_SCALE_HALF=1; W2 values 737,280 exact; W2 scales 61,440 = 46,080 logical + 15,360 trim pad (K32 atom still reads full 512-B sf chunk); h_q re-read 122,880 / h_q scales 61,440 (actually 15,360 with MOE_XSF128=1) / z_q re-read 276,480 are L2 scratch, not HBM.
- On HEAD 8bc5d73 / opt842 config actual routed fetch = 2,365,440 B/expert vs 2,350,080 logical (+15,360 B, +0.654%) + 414,720 B/expert L2 scratch re-reads. No duplicate CTA/task loads (unique expert slots), no split-K re-reads, no prefetch over-read (all L2 prefetch flags off; only pv_tail_prefetch 16 MB in tail), one-shot EVICT_FIRST weights, no per-layer expert duplication. Excess across 40 layers = 17.2-21.3 MB/block => 7.6-9.5 us HBM floor @2.25 TB/s (worse @1.8 TB/s routed 9.6-11.8 us), realistic recoverable <<1 us/block.
- L2 prefetch of next MoE weights: not sound. Routed expert IDs are unknown until gate+topk inside the MoE kernel (blind prefetch hits ~9% = u/384, adds 47 MB traffic and evicts L2); fixed MoE weights already loaded in ~10.3 us PDL overlap; prior prefetch attempts (SWIGLU_W_L2_PREFETCH +490 us, cross-layer opt521b +0.5 ms/block, opt423/132/484/131/119) were slower/neutral; only sound inter-block tail prefetch already enabled (DSV41_TAIL_PREFETCH l0a 16MB, opt783 confirmation). Expected any new prefetch <5 us/block, likely <=0.
- Verdict: no bit-exact MoE byte reduction >=15 us/block; no patch. Best unchanged opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 148: indexer_score 32->16-head prune + exact rescore (P3) — not viable (analysis only, no patch)
- idx16-rescore (local agents/idx16-rescore/NOTES.md, sim/): emulated Hopper bf16 indexer_score order matches opt778 dump scores 0 mismatches on all checked positions across 8 heavy layers (L2/L8/L14/L20 27992/13996 positions; L24/L28/L32/L36 all 16376 non-masked); same tiling + 32-head epilogue reproduces identical bf16 scores for rescored candidates.
- Recall risk severe on real opt778 dumps: top-16 |w_h| heads at M=512 miss 71-200 of 512 true top-512 positions/layer; at M=2048 miss 1-22 on 6/8 layers (worst true rank 2048-4847). Norm-aware top-16 |w_h|*||q_h||: misses @1024 1-50; @2048 0-4 on 3/8 layers (worst rank 1165-3157); only M=4096+ gave 0 misses on samples (not guaranteed). Exact top-512 thresholds have 1-43 ties and gap 0-1 bf16 key to #513 (ulp 0.004-0.016) vs approx error 0.3-2.6 -> golden fail near-certain at affordable M. Cauchy-Schwarz bound sum_omitted |w_h| ||q_h|| ||k|| median 5.3-13.7 vs threshold -2.3..+0.4, retains 100% of positions on all 8 layers -> provably-safe fallback fails.
- Speedup premise wrong: SASS per 256-position half = 962 instr; e2m1->bf16 K decode shared by the two m16 head tiles, 16 heads removes only 32 HMMA + 32 epilogue = 6.65%. Exposed score own time over 8 heavy layers = 3x7.17 + 5x13.89 = 91 us/block => <=~6 us/block absolute ceiling with zero overhead; rescore M=2048/4096 adds 7-29% MACs + 0.8-1.7 MB random K gathers + second top-M phase (10-15us chain) + second top-512 select on saturated 132-SM schedule -> net expected +10..+40 us/block slower. Verdict: not viable, no patch, no GPU test.

### Round 149: tail graph main-stream join stub — golden exact but slightly slower — rejected
- tail-join patch 01_tail_main_stream_join.patch (local agents/tail-join; Python-only, default-off DSV41_TAIL_MAIN_STREAM_JOIN=1 in preverify_fused.py): after every side-stream join in PreVerifyFused.launch(), launch existing pv_tail_prefetch kernel with n=0 (grid1/256T, writes only a private preallocated int32 sink) on the calling/capture stream so the tail graph's sink-most kernel is back on the launch stream. Motivation: opt524/586/673 (terminal _adapt_fused_kernel on launch stream) had tail_end->next verify ~3.7us vs opt784/842 (terminal pvf/adapt on side streams 189/191) 10.5-11.7us; expected ~5.5-6.2us/block best case. Capture-safe, bit-exact private sink, cache r416 reusable.
- opt858 (opt778 env + DSV41_TAIL_MAIN_STREAM_JOIN=1, cache r416, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; profile 975.47 tok/s / median 4.551 ms / steady 4.487 ms vs post-reboot baseline opt853/opt857 978.64/979.40 (steady 4.475/4.470) and historical best opt778-781 979.97 / 4.545 / 4.466 -> slightly slower (+17us steady); stub did not recover the graph-exit gap in production (likely stub colored onto internal stream or extra graph node/dispatch cost). Rejected/reverted. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 150: WF16 pre-dequantized f16 attention weight layout (P1) — golden exact after two fixes, but ~+300us/block slower — rejected
- wf16-impl (local agents/wf16-impl/patches 01_kernel_headers + 02_host_python_weights + 03_wf16_issuer_parity_incremental + 04_wf16_free_barrier_incremental): env-gated default-off DSV41_FP8_WF16=1; weights stored as exact f16 of e4m3 codes in [K/64][N][64] with 6-bit K permutation so ldmatrix.x4 pair yields bit-identical operands to ldmatrix.x4+2x cvt.rn.f16x2.e4m3x2; TMA map_w16_tm FLOAT16 box {64,ROWS,2} same 32KB box, nst doubled, one scale chunk + one K128 activation tile per stage; params[10]=1 selects if constexpr path; +~1.01 GB/rank; maps/grids/plans unchanged.
- opt861 (fresh r438, 80 blocks): build OK (no TMA reject/hang) but GOLDEN FAIL 338 tokens, launch 5.17ms. Diagnosis via opt861 vs opt857 dump: fp32 ~1 ulp difference in all attention GEMM partials (L0/L1 round identically; L2 rank6 e4m3 boundary flip of oa_q/o_q amplifies to bf16 ulp flips); cause: two issuer parities keep separate fp32 partial sums and baseline stage parity s&1 groups old K256 stages; WF16 doubled nst but kept s&1, reassociating K32 chunk order. Fix 03: fp8_stage_parity<WF16>(s) = (WF16 ? (s>>1) : s) & 1.
- opt862 (fresh r439) crashed rank3 "unspecified launch failure"; opt863 (cached r439) hung to 3000s timeout. Diagnosis: with FP8_ISSUER_FREE=1 the new parity lets one issuer pair finish its last stages early and enter the next job while the other pair's stages are unfinished; mbarrier.try_wait.parity also succeeds when a barrier is one phase behind (completed == target-1), so the next job reads stale smem and arrives empty in the wrong phase (overflow IMA or phase desync hang). Fix 04: when FP8_ISSUER_FREE && WF16, emit bar.sync 10, 128 before and after the issuer stage loop in issue_fp8_job (sync 4 issuer warps at job boundaries; barrier 10 unused elsewhere). New exact ring simulator (verify/check_ring_deadlock.py with absolute mbarrier phases, starved TMA) reproduces 33-53 bad SMs without fix, 0 with fix.
- opt864 (fresh r440, opt778 env + DSV41_FP8_WF16=1, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; profile 917.61 tok/s / median 4.842 ms / steady 4.771 ms vs baseline opt853/857/859/778-781 ~979.7 tok/s / 4.545 / 4.466 -> ~+300 us/block slower. Doubling attention weight HBM bytes (+954 MB/block) costs far more than the saved weight F2FP conversions; attention is not purely issuer-bound once bandwidth doubles. Rejected/reverted all patches; remote HEAD clean. Best remains opt778-781 979.97 tok/s avg (peak 980.41), median 4.545 ms, steady 4.466 ms, golden exact.

### Round 151: DSV41_EPI_T_UNROLL 3-run A/B confirmation — consistent small win (+~1 tok/s, -6us steady) — accepted as marginal
- opt860 (cached repeat r437, patched binary STACK:0 vs baseline STACK:32, 15 vs 18 STL/LDL): GOLDEN EXACT 354/3b6bf73e/269; 981.65 tok/s (new peak) / median 4.532 ms / steady 4.458 ms. EPI runs: opt855 979.85/4.539/4.467, opt856 981.19/4.545/4.461, opt860 981.65/4.532/4.458 => mean 980.90 tok/s, median 4.539, steady 4.462. Baseline unpatched runs: opt853 978.64/4.545/4.475, opt857 979.40/4.548/4.470, opt859 980.83/4.550/4.462 (note opt859 compiled unpatched headers + flag because source was reverted -> cache rebuilt STACK:32; NOT EPI), opt778-781 avg 979.97/4.545/4.466, opt852 noisy 945.88 => normal baseline mean ~979.7, steady ~4.468. Delta +~1.0-1.2 tok/s, median -6us, steady -6us, consistent across 3 runs and matches SASS prediction (4-12us/block). Accepted as small marginal win: patch 01_gemm_epi_t_unroll.patch committed default-off, enabled via -DDSV41_EPI_T_UNROLL=1 (launch_opt860.sh, cache r437). New nominal best opt855/856/860 980.90 tok/s avg (peak 981.65), median ~4.539 ms, steady ~4.462 ms, golden exact. Note: cache key includes source contents; header patches change the rebuild key even when flags match.

### Round 152: post-verify path (l39_head + proj_mma + reset/combine/writer) audit — negative, no >=15us bit-exact candidate (analysis only, no patch)
- post-sprint (local agents/post-sprint/NOTES.md): verified opt842 medians (us): l39_head_kernel 68.78, qv_qd_tail 3.52, reset_fill_chunks64_p 39.73 (91.6 MB = 2.306 TB/s), static_reset_fill 6.56, fused_tables_commit 4.83, proj_mma_kernel 55.58 (grid 160x8/10, 32 thr, 93 regs, 0 smem/local), proj_combine 2.80, square 1.57, reduce 4.06, epilogue 1.70, writer 14.24.
- proj_mma_kernel<6> not launch/concurrency/issue-bound: every independent implementation of the same 78.64 MB read lands ~55-57us (MMA LDG 55.5; cp.async 8-stage ring slower per-warp 1.20us/k32 at S=8/10; TMA 4x2x512B ring + 4-deep q/scale neutral; P=3/4 prefetch neutral; CFG=1 neutral/slower; tile16 slower; scalar WS/CB/cp.async/TMA/tile-major 63-69us). Warps/SM sweep 4.9->12.1->24.2 optimal at baseline 12.1 (imbalance ceiling 7.3% ~4us). Multi-warp CTAs, persistent grid, extra loads/pipelining, 2 CTA/SM, combine/epilogue/reduce fusion (chain ~11-12us, prior fuses neutral) all ceilings <15us.
- Quantitative model: 78.64 MB read + ~50 MB dirty-L2 writeback from the 91.6 MB plain-store reset fill = (78.6+50)/55.5 = 2.32 TB/s matching fill's 2.306 TB/s HBM rate (pure-read ceiling doesn't fit; markov warm miss 2.62 TB/s). In production reset fill runs qv_end+3..+43us and post graph starts ~14-18us after qv_end -> fill+proj overlap ~25us; together 170.2 MB at ~2.5 TB/s (floor 65-74us); proj-only change cannot cut those bytes, leaving <=~5-8us. Eviction-priority variants already neutral/slower (TMA EF opt816, markov EF opt806/807).
- l39_head_kernel 68.8us = GEMM 83.2 MB over 127 SMs (640 KB/SM, 36.8us floor at 17.4 GB/s/SM, measured ~44us) + 14-17us non-GEMM; all existing levers already in or negative/neutral (ring5/6+tick1, epilogue publish, no-gather, QIC, gscales, head MMA, FP4, split head). Writer 14.2 <=3-5us ceiling; reset fill already at HBM peak; fusion chain <=8-10us.
- Only untested probe: streaming reset-fill stores (.cs) default-off Python-only, honest bound 0-8us under fill+proj DRAM floor — below bar, not delivered. Verdict: negative, no patch; best unchanged opt855/856/860 980.90 avg (peak 981.65).

### Round 153: draft/tail critical path re-audit (~543us) — negative, no >=15us bit-exact candidate (analysis only, no patch)
- draft-tail-sprint (local agents/draft-tail-sprint/NOTES.md, work/): fresh opt842 critical path medians: qv_end->earliest draft gn0 128.03us (post kernel chain 91.54: reset 6.66 + tables/commit 4.90 + proj_mma 55.66 + combine 2.83 + square 1.46 + reduce 4.09 + epilogue 1.70 + writer 14.24); draft wall 326.69us = 285.74 intrinsic + 42.27 entry skew; markov chain 51.18us; post-mk4 tail 21.99us; cross-rank tail->verify wall 4.65us (per-rank 11.18); non-verify wall 537.88us.
- Idle/SM: per-rank idle 29.2us (5.4%) but all-8-rank global idle only 5.53us (1.0%); concentrated in tail->verify 10.4us, writer_end->gn0 entry skew 9.75us (rank3 host/node trace skew), small post/startup gaps 9.9us. Draft stages 132/132 SM 1 CTA/SM (reg 254-255, smem 197.6-225.3KB); markov 2 CTA/SM; pvf 126/132; no exposed underutilized-SM interval.
- Stage5/head: FP8 payload 83.23MB + 81KB sf16 scales, gemm phase ~40.5-45us = 1.85-2.06 TB/s; board streaming ceiling 2.3-2.62 TB/s floor 31.8-36.2us -> only ~5-13us max recoverable; SMAX=5 impossible (+35,840 B over 231,424 B assert); 132-SM balance ceiling ~1.6us; remaining ~37us = MoE body ~35-36 + act_x 0.8 + send 1.5 + gather 2.5; layout already K-tile-major contiguous, TMA/ring/prefetch variants neutral/slower.
- Markov/tail overlap: step0 cold in 72/184 blocks (39%); anchor-product prewarm saves 12.35us/block compute but its 32MB read adds ~12-14us to DRAM-bound fill+proj window (cancels); W2 L2 prefetch 8.3us mean blocked by SM co-residency; pvf terminal in 85.9% blocks (adapt ends 0.66us earlier -> hiding adapt saves 0); pvf 20.56us random gathers from 183GiB peer-sharded Engram table (384M rows x 256B/layer, ~24.6GB/GPU; replication infeasible); token-pipelining +22us (opt86). Tail boundary per-rank 11.18us, cross-rank exposed 4.65us; stream-join stub neutral (round149); single-stream loses +20us adapt overlap; device-conditional graph slower.
- Verify overlap: all draft/tail consumers depend on verify outputs (anchor out[k], accepted rows/main_x, positions); only 7.42MB draft reset partition independent and hidden; W2 prefetch blocked by full SM occupancy + L2 eviction during 4ms verify. Expected new patch 0 (strongest bounded ideas 8-12us mean with DRAM-contention/static-kernel change risk). Verdict negative; best unchanged opt855/856/860 980.90 avg (peak 981.65).

### Round 154: attention issue sprint — DUAL_ACC128 accepted (+~1.2 tok/s over EPI), wait-sleep rejected
- attn-issue-sprint (local agents/attn-issue-sprint/NOTES.md): SASS confirms hop_cvt_f16x4_e4m3 is already minimal (exactly 2x F2FP.F16.E4M3.UNPACK_B per 32-bit word, hard floor for 4 e4m3 bytes); issuer ROWS=128 body 346 instr/875 static-stall cycles per K128 tile (144 F2FP, 20 LDSM, 32 HMMA, 64 FFMA), ROWS=64 body 195 insn/355 cycles (19% cheaper per row); on-the-fly smem f16 staging does not fit SMAX=4 (attention smem 225280 B, gemm_fp8 194560 B, spare 30720 B vs 32/64 KB stage).
- Patch 02_fp8_dual_acc128.patch (env DSV41_FP8_DUAL_ACC128=1, Python hook adds -D to attention builds only; default off): ROWS=128 gemm_fp8 tasks use four 32-row issuer quarters (q=iss*2+mh), each warp walks all stages with both parity accumulators a0/a1 (MT=2 body), bar.sync 10,128 per stage, unchanged scratch slots and x_iss0+y_iss1 epilogue; bit-exact per-row per-parity fmaf/scale order verified by local sim. Cuts wq_a critical static issue cycles ~32%, wo_b ~19%; odd-nst imbalance removed.
  - opt866 (fresh r442, opt778 env + EPI_T_UNROLL + DUAL_ACC128, 80 blocks): GOLDEN EXACT 354/3b6f/269; 983.03 tok/s (new peak) / median 4.527 / steady 4.452. Resources attn0 REG255/STACK0, attn3 STACK48, attn20 STACK168 (not worse than EPI baseline).
  - opt867 cached repeat: GOLDEN EXACT; 982.12 / 4.542 / 4.456.
  - opt869 cached repeat: GOLDEN EXACT; 981.30 / 4.529 / 4.460.
  - 3-run mean 982.15 tok/s / median 4.533 / steady 4.456 vs EPI-only 980.90 / 4.539 / 4.462 and baseline ~979.7 / 4.545 / 4.468 -> +1.25 tok/s, steady -6us; accepted stacked with EPI_T_UNROLL. New best: opt866/867/869 mean 982.15 tok/s (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact. Launch script launch_opt866.sh (cache r442).
- Patch 01_fp8_wait_sleep.patch (nanosleep backoff N=64 on epilogue acc_full + loader empty waits, default off): opt868 (EPI+DUAL+sleep, fresh r443): GOLDEN EXACT 354/3b6f/269; 978.24 / median 4.566 / steady 4.473 -> +20-30us slower than DUAL stack; wake latency outweighs issue-slot relief. Rejected/reverted; sleep not committed.
- Notes: opt865 initial dual-acc launch failed nvcc because launch sed put DSV41_FP8_DUAL_ACC128=1 into EXTRA without -D (env fixed in opt866). Best stack now: opt778 env + -DDSV41_EPI_T_UNROLL=1 + DSV41_FP8_DUAL_ACC128=1.

### Round 155: selective DUAL_ACC128 filtering (wq_a-only / wo_b-only) — both slower — rejected; ROWS64 dual & bar.sync trims not viable
- attn-issue-sprint follow-up (agents/attn-issue-sprint/NOTES.md + patch 03_fp8_dual_acc128_select.patch, compile-time DSV41_FP8_DUAL_ACC128_MIN_NST/_MAX_NST filter threaded as template bool DUAL_ACC through run_gemm_fp8_tile->gemm_fp8_task->issue_fp8_job): ROWS=64 four-quarter MT=1 split is +30-37% cycles/row (fixed B-conv/scale overhead) vs MT=2 -> not viable (wq_b odd nst=5 balance 3/2 is already optimal at MT=2 granularity: 10 warp-stage units / 4 warps -> max 3). bar.sync reduction unsafe (empty count 2 shared by all ring task types) and <0.05us/layer; dual accumulators 16 floats same as baseline MT=4.
- opt870 (EPI+DUAL + MIN_NST=4, i.e. dual only on wq_a/iwq_b nst=5, wo_b baseline, fresh cache r444): GOLDEN EXACT 354/3b6f/269; 974.11 tok/s / median 4.566 / steady 4.487.
- opt871 (cached repeat): GOLDEN EXACT; 974.97 / 4.566 / 4.489 -> reproducibly ~-7.5 tok/s / +30us slower than all-on DUAL (982.15 / 4.533 / 4.456); wo_b dual is a major contributor.
- opt872 (EPI+DUAL + MAX_NST=3, i.e. dual only on wo_b nst=2, wq_a baseline, fresh r445): GOLDEN EXACT; 972.71 / median 4.590 / steady 4.498 -> even slower; wq_a dual also positive. Both dual paths together are needed; selective filtering/template split provides no benefit (possible extra dispatch/I-cache cost). Patch 03 rejected/reverted; remote back to HEAD 3dfa900 (EPI_T_UNROLL + DUAL_ACC128 all-on). Best remains opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 156: indexer_score row LD64 + ks unroll + W1WPOLL patches — unroll slower (spills), LD64+W1WPOLL neutral — rejected
- issue-body-sprint (agents/issue-body-sprint/NOTES.md + patches 01_indexer_score_row_ld64_unroll (-DIS_ROW_LD64=1, -DIS_KS_UNROLL=4|8), 02_indexer_score_w1_wpoll (-DIS_HOP_W1WPOLL=1)): static SASS inventory found indexer_score inner ks loop 163 instr / 417 static-stall cycles per 2-ks body (16 LDS.U8 + 8 PRMT row loads ~71 stalls = 17%); LD64 replaces 16 LDS.U8+8 merge PRMT with 8 LDS.64+8 extract PRMT (exhaustive 262,144-case sim bit-exact); W1WPOLL moves weights_proj K-part poll to warp1 to overlap q-counter wait. Expected ~4-11us/block combined. Also confirmed no other layer_kernel hot-loop spills besides closed ones (gemm_fp8<64> epilogue, indexer_q/sparse dequant small); gemm_tile hc_mix odd-nst not on critical path; sparse_attn balanced; swiglu_moe HBM-bound ~95% sustained with W13 already DUAL-like MT=2.
- opt873 (EPI+DUAL + LD64 + UNROLL=4 + W1WPOLL, fresh r446): GOLDEN EXACT 354/3b6f/269; 980.53 / median 4.547 / steady 4.464; resources attn20 STACK 168->192, attn2 152->168 -> unroll4 spill growth hurts.
- opt874 (EPI+DUAL + LD64 + W1WPOLL, no unroll4, fresh r447): GOLDEN EXACT; 982.33 / median 4.530 / steady 4.455; resources attn20 168, attn24 64, attn2 144 (slightly better than baseline 152).
- opt875 (cached repeat r447): GOLDEN EXACT; 981.99 / median 4.540 / steady 4.456. Two-run mean 982.16 / 4.535 / 4.456 vs best opt866/867/869 982.15 / 4.533 / 4.456 -> neutral (no gain). Rejected/reverted; remote back to HEAD 6ef5fc5. Best remains opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 157: -DIQ_NOINLINE=1 -DIS_NOINLINE=1 on best stack — golden exact but slower — rejected
- opt876 (EPI+DUAL stack + -DIQ_NOINLINE=1 -DIS_NOINLINE=1 in EXTRA, fresh cache r448, 80 blocks; targets indexer_q split8 poll loop 2 LDL+2 STL/iter and indexer_score h-loop constant reloads 1-4 LDL/half): GOLDEN EXACT 354/3b6bf73e/269; 977.0 tok/s / median 4.541 / steady 4.480 vs best opt866/867/869 982.15 / 4.533 / 4.456 -> ~-5 tok/s / +24us steady slower (noinline register relocation hurts). Rejected (env-only, no source change). Best remains opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 158: selective draft-only WF16 — golden exact but slower — rejected
- wf16-impl rebase on HEAD 36643f8 (patches 00_fp8_wf16_combined.patch md5 f662cb3d619c8785a238c23a005e2d1c): selective DSV41_FP8_WF16=draft (packs only draft mtp.* attention weights to f16; target stays e4m3), DUAL_ACC128 WF16 branch, bar.sync 11 for non-dual free barrier, DraftKvWriter dtype detection, non-WSCALE16 sfa fix. Local verify/sims pass. Expected -20..+5us/block (draft extra bytes +~59MB/block ~+18.5us if bandwidth-limited vs <1-3us issue savings).
- opt877 (EPI+DUAL best stack + DSV41_FP8_WF16=draft, fresh cache r449, 80 blocks): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269; 979.25 tok/s / median 4.559 ms / steady 4.470 ms vs best opt866/867/869 982.15 / 4.533 / 4.456 -> ~-3 tok/s / +14-26us slower. Rejected/reverted; remote back to HEAD 36643f8 clean. Best remains opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 159: fresh opt878 nsys trace audit (EPI+DUAL best stack) vs opt842 — confirms small gain, no new >=15us opportunity
- Trace: nsys_opt878.sqlite (opt878 = best stack opt778 env + -DDSV41_EPI_T_UNROLL=1 + DSV41_FP8_DUAL_ACC128=1, cache r442; 24 steady blocks x 8 ranks, 16704 layer_kernel; golden 354/3b6f/269, spec_blocks/spec_output_ids md5-identical to opt842).
- nsys878-nonverify (agents/nsys878-nonverify/NOTES.md): MoE class means 878 vs 842 (us) std raw 59.70/59.75 slot 49.42/49.41; engram 77.77/77.97 slot 59.50/59.81; L39 64.47/64.70 slot 51.99/52.08; all 40 positions within -1.96..+1.17 raw / -0.55..+0.80 slot; T-slope 3.38 vs 3.40 us/k; 14720/14720 PDL boundaries covered (0 gaps); MoE resources byte-identical (REG255, shm 197632, local 0). Non-verify flat: l39+qv 73.70/73.98, qv->draft0 127.33/128.03, postdraft 75.17/75.64, tail->verify wall 5.08/4.65; kernel paired deltas <=0.5us except l39_head -0.48 (small EPI win); draft stage0/1 delta is node-trace host artifact. Only change is attention: paired attn_slot -10.23us/layer total, verify wall 4045.20 vs 4061.51us, paired span -20.24us; host profile steady -17..-19us matches production 4.466->4.456ms. No new >=15us candidate.
- nsys878-attn (agents/nsys878-attn/NOTES.md): attention raw 2304.10 vs 2315.21 (-11.11), slot 1968.95 vs 1979.19 (-10.24); per-class deltas (us/layer): reuse29 -0.40/-0.34, reindex -0.82/-0.89, full_r2 +1.03/+0.71, full_r1 +0.81/+0.60, swa -0.20/+0.10; full_r2/full_r1 regression ~+3-4us/block total (below bar; selective filtering rejected round155). PDL 0/14720 positive gaps, min -22.27, med -8.99. Heavy positions L2,L8,L14 full_r2, L20 full_r1, L24,L28,L32,L36 reindex (L30 plain): 8-heavy excess over plain reuse = 329.46 slot / 339.26 raw us/block (842: 327.57/335.47). Internals via timing444/sechedules: L24 reindex excess mostly indexer_score own 13.89us + indexer_topk own 15.14us = 29.0us (73% of sparse-end shift +39.7) + prelude ~7.5 + topk->sparse wait ~4.8; L2 full_r2 score/topk 7.17+10.86=18.0; L20 full_r1 largest ~+50-52us (ratio1 28672 scan + full compressor chain + 12-task 2-CTA csrc topk). Rank skew: per-layer start skew med 1.6-4.6us, end 1.2-2.2; no straggler (max systematic rank dev 2.09us); per-rank verify span 3967.1-3969.4us. Verdict negative: remaining ~330us heavy excess sits in already-closed indexer_score/indexer_topk serial chain (rounds 95/122/124/133/145/148/156), reuse tail at cross-rank mailbox floor (round136 <0.5-0.9us/layer). No new >=15us sound bit-exact opportunity.
- Best unchanged opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 160: cooperative exact top-k inside sparse_attn tasks (heavy indexer layers) — golden exact after fixes but still slightly slower — rejected
- heavy-indexer-sprint (agents/heavy-indexer-sprint/NOTES.md, patches 01-06): redesign to compute exact top-k cooperatively in the 8 compressed sparse_attn split tasks per token (grid (T,2,5), s=1..4,g=0..1; 60 tasks on distinct SMs) that previously waited ~15-16us on ci_cnt and needed the same compress_idx; 8-way slice fill + high-byte histogram, it_select scan, low-byte histogram, slice compaction writing each 128-entry [128(s-1),128s) block of compress_idx; skip independent indexer_topk task (except L20 CSRC y=1); extra sparse scratch slot, max_bufs+1, no schedule/task/dep changes (verified byte-identical queues vs opt866). Local 279-case (final) / 92-case bit-exact sims, syntax/preprocessor checks pass. Expected central -44.4us/block.
- opt879 (patches 01-03, DSV41_SA_COOP_TOPK=1, fresh cache r450, best EPI+DUAL stack): GOLDEN EXACT 354/3b6f/269; 963.82 tok/s / median 4.603 / steady 4.540 (launch_mean_log 6.31 vs baseline 4.95) -> much slower despite lower STACK (attn2 152->136, attn20 168->152, attn24 64->48, REG255).
- Localization: paired control opt866ctl on same node (r442) GOLDEN EXACT 980.08 / 4.549 / 4.465 (node drift small). opt879nsys trace (nsys_opt879nsys.sqlite, golden exact, prof 887.43/4.701/4.611): non-heavy layers unchanged; all 8 heavy layers +6.6..+9.5us slot each (L2 +9.12, L8 +7.43, L14 +9.33, L20 +9.46, L24 +8.43, L28 +7.01, L32 +7.43, L36 +6.62; block attn slot +62.8us), n-independent.
- Timing arm opt879t2 (SPEC=48, STATIC_TIMING=1, SHARE_MODULES=0, stamps L0/2/3/13/20/24; opt879t first attempt failed because SHARE_MODULES=1 was left on): compressed start->SA_MARK(1) 27.9us vs baseline 20.5; real pass unchanged 6.6us; score ready unchanged; cause: 4 g==0 tasks each refilled entire score row from global (4x 56KB/token) and rescanned all n keys (4x duplicate compaction) + g0->g1 flag; plus skipped topk returning early released SMs and started wo_b act_quant pollers ~50us early (6 active pollers 0..40us vs 0-1 baseline flooding L2).
- Patches 04 (distributed slice compaction per task using published h0g/h1g, strided -1 fill, emit via cnt_add target P) + 05 (skipped topk nanosleep-holds until sparse counter reaches T*(H//HL)*splits; DSV41_SA_COOP_TOPK_HOLD=0 disables): opt879b fresh r453: GOLDEN EXACT 354/3b6f/269; 977.56 / median 4.532 / steady 4.475; resources attn0 0, attn2 136, attn20 160, attn24 56. opt879b2 cached repeat: GOLDEN EXACT; 978.69 / 4.552 / 4.470 -> mean 978.1 / 4.542 / 4.4725, recovered +59us vs opt879 but still ~2-4 tok/s slower than control/best.
- Timing arm opt879d (fresh r455, SPEC=48 stamps): L24 kspan 81.2 vs baseline 83.0 (-1.8), L2 80.2 vs 78.6 (+1.6); sparse compressed start->SA_MARK(1) L24 22.1 vs 21.2, L2 19.1 vs 18.5; real pass 6.3/6.7 unchanged; patch05 hold works (topk en 60.5, node53 starts 60.9); remaining helper ~15-17us n-independent from scalar global h0g/h1g histogram sums/prefix loads on pid7 chain.
- Patch 06 (copy P*256 uint16 published histograms into shared sh0/sh1 8KB via uint4 after each barrier; helper layout 75KB << SA_SMEM 223504; algorithm unchanged): opt879e fresh r456: GOLDEN EXACT 354/3b6f/269; 976.87 / median 4.534 / steady 4.479 -> no net improvement over 04/05; helper cost was mostly not hidden by the score wait window (sparse start->st0 ~baseline), so cooperative path only substitutes an equal-cost wait and removes topk with small residual loss. Rejected; all patches 01-06 reverted on remote (HEAD f02acab clean). Best remains opt866/867/869 mean 982.15 tok/s avg (peak 983.03), median 4.533 ms, steady 4.456 ms, golden exact.

### Round 161: TP8-column-sharded proj_mma with multi-CTA per-dest push (v2) — golden exact, accepted (+~1.7 tok/s, new best 983.81 avg / peak 983.84)
- proj-shard-impl (agents/proj-shard-impl, patches 01_proj_mma_shard + 02_proj_mma_shard_fastpush / combined v2): mtp.0.main_proj.weight (78.64 MB fp8 replicated) was read in full by every rank each block in proj_mma_kernel (55.3us) + proj_combine (2.9us). Sharded: each rank loads/packs only its 640 output rows (9.83 MB + 38.4 KB scales; byte-identical [40][480] mma layout view), proj_launch_mma_split R=640 grid (20,S)=160/200 warps (proj_mma_kernel untouched), then proj_combine_push kernel (bit-identical ascending-s __fadd_rn float4 chain) pushes the rank slice to all 8 symmetric peer buffers [T,5120] with per-destination flag/epoch ordering. v1 single-CTA push cost ~20-30us and ate all local savings (optPM1 flag 978.44/4.536/4.474, optPM1b 981.36/4.530/4.460; barrier mode optPM1 980.26/4.534/4.465 vs control 980.08/4.549/4.465). v2: proj_combine_push_dest_kernel grid=8 CTAs one per destination rank, each CTA writes only its peer slice (~15 KB) with one per-destination fence, publishes flags[my_rank]=epoch with st.release.sys, local CTA spins flags[0..7]; epoch from atomicAdd(epoch_ctr,1) slot/8 (no inter-CTA sync; graph-replay safe); runtime selectors PUSH=multi|single, PUSH_THREADS.
- Kill-gate 1-GPU microbench (worktree mirage_pm): local R=640 split+combine 16.07us (n=6; split-only 13.16) vs full R=5120 46.14us; n=1..6 all 8 ranks bit-equal slice PASS.
- optPM2 (flag multi 256, cache r460, golden 80-block): GOLDEN EXACT 354/md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc 269, spec_blocks.json md5 identical to opt866; 983.84 tok/s (new peak) / median 4.526 / steady 4.448.
- optPM2b cached repeat: GOLDEN EXACT; 983.78 / median 4.521 / steady 4.447. Two-run mean 983.81 / 4.5235 / 4.4475 vs best opt866/867/869 982.15 / 4.533 / 4.456 -> +1.66 tok/s, median -9.5us, steady -8.5us; accepted (default-off DSV41_PROJ_MMA_SHARD=1, launch /home/zhiyuan.xu/h100run/pm_shard/launch_optPM2.sh flag 256 multi, cache r460). New best mean 983.81 tok/s avg (peak 983.84), median ~4.523 ms, steady ~4.447 ms, golden exact.

### Round 162: selective reset-fill skip via rearm (REARM_SEL, 63 MB/plan skipped) — golden exact, neutral — not adopted yet
- reset-skip-impl (agents/reset-skip-impl, patches 00_combined/01_headers/02_e2e; env DSV41_RESET_SKIP_REARM=1 adds -DSTATIC_REARM_SAFE=1): new REARM_SEL bool in config.cuh enabled in rearm_parts8, sum_store parts rearm, hc_post_combine landing rearm with shape guards; active plans skip five by_reader record classes (63.04 MB: wkv 40, sgu 40, wq_a/sd 80, wo_b 40, y_sent 240 across sets) while full plan untouched; one-time prime 141.68 MB + cuda sync + dist.barrier once before active plans fixes opt232 prime race. Offline blob/graph sim PASS. Runtime log confirmed: "[reset-skip-rearm] skipped 63.04 MB/plan (non-exchange 23.72 + exchange 39.32)", active plans 15.64+5.49 MB per set, chunks [1509...] vs 5910, STATIC_REARM_SAFE=1 in argv.
- optRS1 (fresh r463, best opt866 env + DSV41_RESET_SKIP_REARM=1): GOLDEN EXACT 354/3b6f/269; 977.98 / median 4.553 / steady 4.476 (launch_mean_log 6.18 noisy first run). optRS1b cached repeat: GOLDEN EXACT; 981.63 / median 4.537 / steady 4.460. Two-run mean 979.8 / 4.545 / 4.468 vs paired control 980.08 / 4.549 / 4.465 and best 982.15 / 4.533 / 4.456 -> neutral (reset fill is hidden under the post chain; skipping 63MB only marginally helps DRAM contention). Not adopted; patches reverted from main tree (deliverables kept locally). May be worth stacking with proj-shard v2 (both reduce HBM traffic in post window) for one combined A/B.

### Round 163: reset-skip stacked with proj-shard v2 — golden exact but slower — rejected
- reset-skip-impl rebased patches 00_combined_reset_skip_rearm_abbcd58.patch on HEAD abbcd58 (proj-shard committed): record classes unchanged (ProjShard symmetric buffers not in static reset blob; prime runs before capture after ProjShard init barrier).
- optRSPM (optPM2 env + DSV41_RESET_SKIP_REARM=1, fresh cache r465, PRIME 141.68MB + dist.barrier, skip 63.04MB/plan active fill, proj-shard flag 256 multi): GOLDEN EXACT 354/3b6f/269; 976.78 tok/s / median 4.565 / steady 4.481 vs optPM2/optPM2b 983.81 / 4.523 / 4.447 -> ~+42us median slower; reset-skip and proj-shard do not stack (interference). Reverted; main tree clean at HEAD abbcd58. Best remains optPM2/optPM2b mean 983.81 tok/s (peak 983.84), median 4.523 ms, steady 4.447 ms, golden exact.
- Also diagnostics for proj-shard agent: optPM2nsys trace exported (local nsys_optPM2nsys.sqlite, golden exact, nsys prof 876.89/4.745/4.644); optPM2pt (DSV41_POST_TIMING=1 DSV41_HOST_TIMING_DETAIL=1) golden exact 980.39/4.534/4.465; steady post-timing: replay_call ~10-13us, post_launch 3.8-5.5us, early_draft 45-57us, sync_wait ~3.8-4.5ms.

### Round 164: tail fold side stream (DSV41_TAIL_FOLD_SIDE1) — golden exact but slower — rejected
- tail-join2 analysis: CUPTI streamIds under --cuda-graph-trace=node are graph-exec internal streams (post root-stream epilogue shares internal stream with tables_commit), so Python capture stream cannot force launch-stream coloring (explains opt858 stub failure; main-stream terminal ceiling only ~3us). Delivered Python-only patch folding _tables_dev (2.1us) + 40B pin_dt D2H copy onto existing prefetch side stream s4 (tail graph 4->3 streams, same 15 kernels, bit-exact).
- optTF1 (optPM2 stack + DSV41_TAIL_FOLD_SIDE1=1, cache r460): GOLDEN EXACT 354/3b6f/269; 982.59 / median 4.524 / steady 4.455. optTF1b cached repeat: GOLDEN EXACT; 980.73 / median 4.530 / steady 4.462 vs optPM2/PM2b 983.81 / 4.523 / 4.447 -> slower ~2.5-3 tok/s. Rejected/reverted.

### Round 165: proj-shard v3 — split16 kernel slower, NVLS multicast push accepted (new best 984.36 avg / peak 984.51)
- proj-shard-impl follow-up: e2e trace showed v2 proj_mma_split R=640 cold-L2 28.4-30.5us (n<=5) / 23.7-25.8us (n=6) and proj_combine_push_dest 10.1-12.8us on critical rank. Patch 03_proj_mma_shard_split16_mc.patch: (a) DSV41_PROJ_MMA_SHARD_SPLIT16=1 + PREFETCH=2|3|4 new proj_mma16_kernel<M,P> grid 40xS=320/400 warps, 16-row tile/warp; (b) DSV41_PROJ_MMA_SHARD_PUSH=multicast with MC_FENCE=gpu|sys using NVLS multimem.st.weak.global.v4.f32 via handle.multicast_ptr (one 15KB multicast store, 16B flag slots, gpu-scope fences); sim PASS.
- optPM3 (split16=1 prefetch4 multi 256 flag, cache r460): GOLDEN EXACT 354/3b6f/269; 980.93 / median 4.539 / steady 4.462 -> split16 kernel slower net (~+15us) than v2.
- optPM3mc (split16=1 multicast gpu): GOLDEN EXACT; 983.51 / median 4.512 / steady 4.451 -> multicast push gains ~+2.6 tok/s over multi even with split16.
- optPM3mc0 (split16=0 v2 R=640 proj + multicast gpu push, cache r460): GOLDEN EXACT; 984.21 (new peak) / median 4.535 / steady 4.445. optPM3mc0b cached repeat: GOLDEN EXACT; 984.51 / median 4.516 / steady 4.445. Two-run mean 984.36 tok/s / median 4.5255 / steady 4.445 vs optPM2/PM2b 983.81 / 4.523 / 4.447 -> +0.55 tok/s, steady -2us; accepted multicast push (default-off; launch launch_optPM3mc0.sh 0 4 multicast 256 gpu flag, cache r460). New best mean 984.36 tok/s avg (peak 984.51), median ~4.526 ms, steady 4.445 ms, golden exact.
- config-sweep2 (agents/config-sweep2/NOTES.md) also identified DSV41_PROJ_MMA_SPLITS tunable (hardcoded 8/10 after sharding -> tunable 12-60 warps; expected -8..-15us, requires golden gate due changed K-split association), DSV41_FAST_REARM=1 (-2..-6us), CUDA_DEVICE_MAX_CONNECTIONS=32, etc. Queued for testing.

### Round 166: 10-agent sprint wave on optPM2/PM3 stack — mostly negative, small candidates pending
- Best stack at this point: optPM3mc0/mc0b/mc0c (proj-shard v2 R=640 + NVLS multicast push gpu fence, cache r460): 984.21 / 984.51 / 984.11 = mean 984.28 tok/s, median ~4.526 ms, steady 4.446 ms, golden exact 354/3b6f/269.
- heavy-indexer2 IT_FULLHIST (single 15-bit histogram + LSB equality count replacing 2-pass 8-bit radix; patch 01_indexer_topk_fullhist.patch, 885-case sim exact): optFH (fresh r466, -DIT_FULLHIST=1): GOLDEN EXACT 354/3b6f/269; 973.59 / median 4.579 / steady 4.494; STACK attn20 168->176, attn2 152 same; 32k-bin smem atomicAdd + 128KB clear slower than radix; rejected/reverted.
- attn-front2 WQB_TAIL_PREFETCH (warp2 lane0 of early wq_b x=0 task prefetches last 4 tiles rows 3840..4095 weights/scales via tma3_l2; patch 01_wqb_tail_prefetch.patch, -DDSV41_WQB_TAIL_PREFETCH=1): optWQB fresh r467 GOLDEN EXACT 985.16 (peak) / median 4.519 / steady 4.443; optWQB2 cached 980.52 / 4.527 / 4.463; optWQB3 cached 980.80 / 4.512 / 4.463; mean 982.16 / steady 4.456 vs paired control optPM3mc0c 984.11 / 4.526 / 4.448 -> bimodal/variance, mean worse; rejected/reverted.
- moe-op2 (DUAL_ACC128 extended to MoE builds + SD_TRIM skip zero K32 chunks; patch 01_moe_dual_acc128_sd_trim.patch, env DSV41_FP8_DUAL_ACC128_MOE=1 DSV41_MOE_STATIC_FLAGS=-DDSV41_FP8_SD_TRIM=1): optMOE fresh r469 GOLDEN EXACT 976.44 / 4.562 / 4.483 -> slower (~-8 tok/s; MoE HBM-bound, extra bar.sync/quarters hurt); rejected/reverted.
- sparse-op2 (SA_TAIL_PRE + SA_DIV_GQ + SA_SCALE_DIRECT; patch 00_sparse_op2.patch): initial compile error line3788 (s shadowed by float sum; fixed by saving int sa_split_idx before float s in local test); optSP2 fresh r471 GOLDEN EXACT 968.10 / 4.600 / 4.521 -> much slower (+~70us); rejected/reverted.
- markov-engram2 (patch markov_prewarm_hitfast.patch): optMK (PREWARM=1 + HIT_FAST=1, cache r460 preverify rebuild) GOLDEN EXACT 973.72 / 4.556 / 4.495 -> prewarm 31.6MB read contends with post reset/proj DRAM, slower; optMK2 (HIT_FAST only) GOLDEN EXACT 984.14 / 4.532 / 4.448 vs control 984.11 / 4.526 / 4.448 -> neutral; both rejected/reverted.
- l39-head2 (L39_HEAD_DIRECT removes allreduce_send/gather_f32/head_topk/head_cand; patch 01_l39_head_direct_redesign.patch): guard rejects --dump (run_e2e40 always passes --dump; tested with temporary nodump): optL39b (fresh r472) GOLDEN EXACT 977.83 / 4.545 / 4.477 -> slower ~20-30us; rejected/reverted (run script restored).
- post-chain-fuse (square+mean+epilogue fused kernel bit-exact + PDL writer + push flag parallel; patches 01/02, optPCF1 r460): HUNG at generation start (GPU4/7 100%, rest idle; PDL writer fusion deadlock/race); killed, patches reverted untested without PDL.
- draft-stage2 writer-front + attn0 front pack (patch 01_writer_tail_attn0_front_pack.patch v2; env DSV41_DRAFT_ATTN0_PDL_FRONT=1): v1 crashed rank6 IMA (block0 pre_tail_graph before post graph filled kv.pos); v2 host-only fix: optDPF2 984.92 / median 4.515 / steady 4.443; DPF2b 981.67 / 4.518 / 4.459; DPF2c 985.09 / 4.518 / 4.442 -> 3-run mean 983.89 / median 4.517 / steady 4.448 vs control mean 984.28 / 4.526 / 4.446; median consistently -9us but tok/s mean neutral due one outlier; 4th run pending.
- config-sweep2 PROJ_MMA_SPLITS (proj_mma_splits.patch, -D? env DSV41_PROJ_MMA_SPLITS=12): optSPL (stacked on DPF2, cache r468 proj rebuild) GOLDEN EXACT 977.25 / 4.571 / 4.479 -> slower ~+7 tok/s; rejected/reverted.
- sched10-tail (agents/sched10-tail/NOTES.md): optPM2nsys audit — verify raw sum 4731.78 vs slot 3967.44, PDL overlap 764.35us (16.2%), 0 positive gaps on 79 internal boundaries; per-layer skew 2.08/1.67us; per-rank dev max 0.09us; reset side stream hidden 20-30us (shrinks 5-12us after proj-shard v3); host early_draft hidden 25-30us under post; tail->verify 11.65us per rank / 5.40us wall closed; no new >=10-20us scheduling candidate.
- post-chain-fuse analysis: post-shard chain square 1.89+gap+mean 4.13+gap+epilogue 1.57+gaps+writer 14.72; push latest-rank 10.4-13.0us dominated by threadfence_system + 8 serial ld.acquire.sys; writer build misses bit-exact gemm flags; estimated 10-18us candidate (patch hung with PDL; untested FUSE-only).
- config-sweep2 remaining queued arms: DSV41_FAST_REARM=1 (-2..-6us, header DHCP_FAST_REARM), CUDA_DEVICE_MAX_CONNECTIONS=32 (cached), PUSH_THREADS=1024/barrier multi, NUMA bind, RESET_FILL_GRID=132, MARKOV_PDL, EG_PLACE.
- Best unchanged optPM3mc0/mc0b/mc0c mean 984.28 tok/s (peak 984.51), median ~4.526 ms, steady 4.446 ms, golden exact.
- DPF2 decision: optDPF2d 4th run 985.44 (new peak) / median 4.511 / steady 4.442. 4-run DPF2: 984.92/4.515/4.443, 981.67/4.518/4.459, 985.09/4.518/4.442, 985.44/4.511/4.442 -> mean 984.28 tok/s, median mean 4.5155, steady mean 4.4465; vs control optPM3mc0/0b/c mean 984.28 / median 4.5257 / steady 4.4463. Median consistently -10us in 3/4 runs and peak higher; accepted as small win stacked on proj-shard multicast (default-off DSV41_DRAFT_ATTN0_PDL_FRONT=1; patch 01_writer_tail_attn0_front_pack.patch v2 committed; launch launch_optDPF2.sh 0 4 multicast 256 gpu flag, cache r468). Best nominal mean 984.28 tok/s, median ~4.5155 ms, steady ~4.4465 ms, peak 985.44, golden exact.

### Round 167: post-shard fused square+mean+epilogue (POST_CHAIN_FUSE) accepted (986.35 avg, peak 986.36); MARKOV_PDL small win; cheap env arms negative
- Post-chain-fuse follow-up (agents/post-chain-fuse, patches 01_post_chain_fuse + 02_push_flag_parallel rebased on HEAD 8090999): hang of earlier optPCF1 diagnosed as PDL writer arm (fused->writer programmatic attribute not wired; writer griddepcontrol.wait never releases); PDL arm removed. Arm a DSV41_POST_CHAIN_FUSE=1: one CUDA post_rms_epilogue_kernel replaces torch square+mean + Triton _pc_epilogue (bit-exact ATen reduce tree + rsqrt.approx + cvt.rn.bf16); arm b DSV41_DRAFT_KV_WRITER_EXTRA_FLAGS=1 adds missing bit-exact writer GEMM flags; patch02 DSV41_PROJ_PUSH_FLAG_PAR=1 parallel 8 acquire flag loads (multi and multicast kernels).
- Note: launching with shell FUSE=1 env leaks into run_e2e40 (DSV41_E2E_FUSE=1) and trips chain guard; fixed by hardcoding DSV41_POST_CHAIN_FUSE=1 in launch script.
- optPCF3 (FUSE=1, WRF=0, PUSHPAR=0, DPF2+multicast+MARKOV_PDL stack, cache r468): GOLDEN EXACT 354/3b6f/269; 986.36 tok/s (new peak) / median 4.515 / steady 4.437. optPCF3b cached repeat: GOLDEN EXACT; 986.34 / median 4.510 / steady 4.438. Two-run mean 986.35 / 4.5125 / 4.4375 vs prior best optMP/MP2 984.81 / 4.5165 / 4.4435 -> +1.54 tok/s, median -4us, steady -6us; accepted (default-off, committed). New best mean 986.35 tok/s avg (peak 986.36), median ~4.512 ms, steady ~4.437 ms, golden exact.
- MARKOV_PDL=1 (cached env-only on DPF2 stack): optMP 984.79/4.516/4.443, optMP2 984.82/4.517/4.444 (GOLDEN EXACT both) vs DPF2 4-run mean 984.28/4.5155/4.4465 -> small consistent win, kept in best launch env.
- Other config-sweep arms rejected (all golden exact): CUDA_DEVICE_MAX_CONNECTIONS=32 optMC 983.44/4.527/4.449; barrier+multi push 1024T optBM 974.17/4.553/4.492; DSV41_NUMA_POLICY=bind optNU 975.54/4.531/4.477; DSV41_RESET_FILL_GRID=132 optRF 979.53/4.552/4.469; DSV41_FAST_REARM=1 fails compile (#error hc_post_combine_one_task not with HCP_FAST_REARM on current config).

### Round 168: post-deep2 reset-engram-parallel / draft-host-fast — golden exact but slower — rejected
- post-deep2 analysis: after DPF2+FUSE, post GPU chain ~50-58us, reset side stream ends qv_end+60.6us (fill 39.6 + STEP_GEN/Engram fills + barrier 6.6), host early_draft ~48us median; ~10us hidden under old 80-95us post now exposed. Patch 01_post_deep2_reset_engram_hostfast.patch: DSV41_RESET_ENGRAM_PARALLEL=1 (second side stream for STEP_GEN+Engram KV fills under fill) + DSV41_DRAFT_HOST_FAST=1 (raw cuGraphLaunch/event record for steady head/tail replays).
- optPD2 (both arms, cache r468, on optPCF3 stack): GOLDEN EXACT 354/3b6f/269; 981.07 / 4.532 / 4.461. optEP (EP only) GOLDEN EXACT: 981.44 / 4.515 / 4.459. optHF (HF only) GOLDEN EXACT: 982.92 / 4.529 / 4.452 vs control optPCF3 986.35 / 4.5125 / 4.4375 -> all slower (~-3.5..-5.3 tok/s). Rejected/reverted.

### Round 169: heavy-indexer3 candidate-dense topk + CAND score dead-block skip — golden exact but spills make both slower — rejected
- heavy-indexer3: Reindex layers L24/28/32/36 CAND mask has 41.5% dead blocks (2048/3499 alive, 20.5% warp halves all-dead). Patch A IT_CAND_DENSE=1 compacts alive-block keys densely (reuse candidate slot, map back by block ids, exact full-n retry); Patch B -DIS_CAND_SKIP=1 skips mask-0 blocks in score (stores same -inf). Initial combined crashed IMA: B bug pp included absolute k1 in half-local B-fragment position -> shared OOB; fixed pp=32*w+8*nt+g8.
- optCD2 (fixed A+B, fresh r476): GOLDEN EXACT; 982.66 / 4.530 / 4.455; attn24 STACK 64->128. optCDFA (A-only, fresh r477): GOLDEN EXACT; 974.0 / 4.566 / 4.494; attn24 STACK 64->152. optCDFB (B-only, fresh r478): GOLDEN EXACT; 978.95 / 4.543 / 4.471. All slower than 986.35 due to REG255 spill growth outweighing work reduction; rejected/reverted.

### Round 170: proj-push3 PF / REL / FUSED arms — fast-mode peaks up to 988.43 but bimodal variance; pending diagnosis
- proj-push3 patches (01 PF P-deep raw-load register ring + late scale multiply; 02 REL multicast release without pre-fence / cell counter; 03 FUSED one-kernel proj+combine+multicast push with per-jg counters, last split warp combines+multicasts). All on optPCF3 stack, cache r468, golden exact every run:
- optPF4 (PF=4): 988.13 / median 4.513 / steady 4.430; optPF4b repeat: 983.95 / 4.510 / 4.449 (mean 986.04 vs control 986.4).
- optFUSED (FUSED=1 FUSED_P=4 PF=0): 988.43 / 4.497 / 4.428 (new peak, best median); optFUSEDb cached repeat: 977.09 / 4.569 / 4.478 (slow mode +72us); optFUSEDc: 988.43 / 4.513 / 4.429 (2 fast/1 slow). Paired control optPCF3c right after = 986.50 / 4.509 / 4.437 (PCF3 4 runs tight 986.34-986.50).
- optREL1 (REL=1 multicast release flag, no pre-fence): 986.66 / median 4.499 / steady 4.436; optREL1b repeat: 981.87 / 4.533 / 4.455 (slow mode). Control stable.
- Pattern: new protocol/kernel variants show bimodal runs on identical binaries while optPCF3 control is tight; 4 agents (fused-diag, push-variants, run-variance, gap60-hunter) launched to diagnose slow-mode trigger and remaining ~60us. Patches reverted from main tree pending; best confirmed remains optPCF3/3b/3c mean 986.40 tok/s / median ~4.510 ms / steady ~4.437 ms, golden exact.

### Round 171: proj-push3 (PF/REL/FUSED) + host CPU pinning — FUSED + pin accepted, new best 989.4 tok/s mean (peak 990.37), golden exact
- fused-diag / push-variants / run-variance agents diagnosed optFUSED/optREL slow-mode: not protocol/kernel variance but host CPU SMT-sibling contention — two of the 8 ranks shared SMT siblings of the same physical core (~20-30% host slowdown; trace rank1/6 draft_forward_including_refill 9.1/8.9us vs 5us), adding ~40us/block at cross-rank sync. Patch 05_host_cpu_pin: DSV41_HOST_CPU_PIN=1 sets per-rank CPU affinity in e2e_decode to both SMT siblings of a distinct physical core on the starting NUMA node (log `[host-cpu-pin] rank N pinned to cpu(s) a,b (node node0, 56 cores; was cpu X)`).
- Accept stack applied on optPCF3 base (cache r468): push3 01 (PF P-deep raw-load register ring + late scale), 02 (REL multicast release REL1 flag / REL2 multimem counter, default off), 03 (FUSED one-kernel proj split+combine+NVLS multicast push, env DSV41_PROJ_MMA_SHARD_FUSED=1, _FUSED_P=4), 04 (cacheline-padded fused counters, neutral), 05_host_cpu_pin (DSV41_HOST_CPU_PIN=1).
- Clean pinned FUSED launch (`DSV41_HOST_CPU_PIN=1 TAG=... PF=0 FUSED=1 FUSED_P=4 bash launch_optPUSH3.sh 0 4 multicast 256 gpu flag`), all golden exact 354/3b6bf73e.../269 and CLEAN by check_run_clean.py: optFPIN 990.37 / median 4.5245 / steady 4.4394 (df_max 5.44, tv_diff 18.8, tv_spread 25.3); optFPINb 988.87 / 4.5164 / 4.4465 (5.11/8.6/13.7); optFPINc 988.90 (prof 988.93) / 4.5221 / 4.4467 (4.92/10.2/13.9). 3-run mean 989.38 tok/s (peak 990.37) / median ~4.521 ms / steady ~4.444 ms, tight and unimodal vs unpinned FUSED clean 986.8-988.4 with slow-mode 977.
- Unpinned FUSED clean 988.43/988.43/987.79/987.67/986.78 (slow run 977.09 explained by SMT contention); REL1 fast 986.66 / slow 981.87; PF4 988.13 / 983.95. Accepted FUSED + host pin as new default config; committed with launch launch_optPUSH3.sh. New best mean 989.38 tok/s, peak 990.37, median ~4.521 ms, steady ~4.444 ms, golden exact.
- Next: host-floor levers (push-variants patch05_fused_unroll_rel2 S-unrolled combine + parallel flag spin/REL2; DSV41_SPEC_HEAD_IN_POSTVERIFY=1; DSV41_POSTN_DEV=1; draft graph launch trim); gap60-hunter pending.

### Round 172: gap60-hunter preproj/split-reset/host-fast + push3 patch05 (unroll+REL2) — all negative/neutral on pinned FUSED stack; best unchanged ~989.4 mean (peak 990.56)
- Applied gap60-hunter 01_post_preproj_split_host.patch onto HEAD 0abd3bd (manual rebase of ctr_va conflicts; adapted _preproj_repair_pdl_fork: our torch/CUDA capture emits NO EVENT_RECORD node for the stream fork — qv_qd_tail and proj_mma are direct leaf branches off moe38, P->V already direct, so repair accepts that topology and lets _pdl_edges convert P->V).
- optPP1f (PP=1 SPLIT=1 HF=1, FUSED=0, pinned): GOLDEN EXACT 354/3b6f/269, CLEAN; 983.47 tok/s / median 4.554 / steady 4.471 -> slower. Profile: target_verify host span mean 4388.2 vs 4352.1us (+36us) all ranks; proj_mma_kernel<6> (1 warp, 93 regs) cannot co-reside with layer_kernel (256T x 255 regs = 65,280 of 65,536 regs/SM), so the side split only overlaps l39_head_kernel (~20us) and extends the verify graph ~36us; net negative. Patch reverted.
- optSH1 (SPLIT=1 + POST_CHAIN_HOST_FAST=1 stacked on pinned FUSED REL=2): GOLDEN EXACT, CLEAN; 986.51 / median 4.545 / steady 4.457 -> slower ~+10-15us; splitting reset gates head/tail at 7.88MB+ch1 but moves 84.18MB target fill + Engram to run concurrently with draft (HBM contention). Rejected/reverted.
- push3 patch05 (05_fused_unroll_rel2: S-specialized preloaded combine + parallel flag spin + REL2 single multimem.red counter via fence_sys bit1): optFU2 (REL=0, P=4, pinned) 988.72 / 4.520 / 4.447 CLEAN; optFU3 (REL=2, P=4, pinned) 990.56 / 4.519 / 4.439 CLEAN golden exact (new single-run peak +0.2 vs optFPIN 990.37); optFU4 repeat REL=2 P=4: 981.87 / 4.518 / 4.479, two single-block spikes (block15 +0.35ms, block30 +0.42ms), fast blocks identical to optFU3; optFU5 (REL=2, FUSED_P=2) 988.22 / 4.525 / 4.450 CLEAN golden exact. Net vs pinned FUSED baseline 3-run mean 989.38: within noise, no repeatable gain -> recorded neutral, patch saved locally (agents/push-variants/patches) and reverted from remote tree; keep P=4.
- Best confirmed unchanged: pinned FUSED (DSV41_HOST_CPU_PIN=1 FUSED=1 FUSED_P=4 PF=0 REL=0) 3-run mean 989.38 tok/s, peak 990.37, golden exact, CLEAN; REL=2 patch05 single peak 990.56.
- Next: reset-bytes agent auditing 84.18MB target active-set fill composition (epoch/sentinel reduction); gap60-hunter PP arm closed.

### Round 173: reset active-fill byte audit (agents/reset-bytes) — no >=10us candidate; reset is co-binding with post/host gates
- Exact per-rank byte tables reconstructed from 11 target + 4 draft layer.cu static_host_init buf declarations and confirmed in optFU5/optSH1 logs: target active plan 84,171,840 B (39.356 MB non-exchange + 44.816 MB exchange one-of-3 set; 99.80% 0xFF sentinel, 0.166 MB 0x00 counters); draft active 7,421,792 B (3.664 MB non-exchange + 3.758 MB exchange); merged fill 91,593,632 B, 5910 chunks, 39.6us = 2.31 TB/s HBM write peak. Largest classes: exchange y_sent 39.32 MB (polls), non-exchange wo_b_part 9.83, wq_a/sd 4.92 each, wq_b/hc_mix 3.93 each, sgu 3.07, logit 2.95, wo_a 1.97, head_sent 1.56, wkv 0.98, iq 0.79 MB; all remaining 0xFF classes are polled by readers (or counter-synced sparse_attn_ml 0.58 MB); already trimmed/skipped 108 MB; no dead bytes left.
- Ceiling analysis: side stream 60.6us = start 3.2 + fill 39.6 + STEP_GEN/Engram ~9 + ch2 barrier 6.6. Removing y_sent 39.3 MB cuts side to ~44us but e2e saving capped by max(post ~55-63, host ~61-63) ≈ 0-5us; prior RESET_SKIP_REARM (-63 MB) optRS1 neutral 979.8 vs 980.08, optRSPM slower 976.78; RESET_SKIP_MAILBOX hung; finer rows subset <=3.2us fill; fill kernel at 2.3 TB/s peak; ch2 barrier required (drop lets fast rank multicast into un-reset next-gen set -> poll hang); moving reset to main stream serializes ~40us. All closed arms re-confirmed (rounds 117/120/152/162-163/168). No patch; verdict negative for any reset-side >=10us lever.
- Implication: to reach 1000 need joint cuts of post chain + host enqueue + reset; post proj_mma_split<6> is latency-bound (200 1-warp CTAs, 0 smem, 93 regs, 2 CTA/SM possible; 9.83 MB/rank weights, 28us cold).

### Round 174: FUSED_P=6 prefetch-depth 6 (existing template) accepted small win; P=12 neutral; new best mean 990.12 (peak 990.88)
- FUSED_P=6 (launch_optPUSH3.sh with shell FUSED_P=6; no code change — template P in {2,3,4,6}; nkt=48 for S=10 / 60 for S=8 both divisible by 6) on pinned FUSED stack, all golden exact 354/3b6f/269 and CLEAN: optFP6 990.88 / median 4.5149 / steady 4.4377 (df 4.99/tv 10.9/15.5); optFP6b 988.96 / 4.5287 / 4.4464 (5.05/11.4/15.3); optFP6c 990.53 / 4.5156 / 4.4391 (5.10/7.9/14.0). 3-run mean 990.12 tok/s, median ~4.519, steady 4.4411 (steady mean 4.4394-4.4464) vs P=4 3-run mean 989.38 / steady 4.4443 -> +0.74 tok/s, steady -5us; largest single-run peak 990.88. Accepted as config change (launch_optPUSH3.sh default FUSED_P=6); no source commit needed.
- FUSED P=12 (temporary proj_fp8.cu patched to instantiate template P=12; nkt 48/60 divisible): optFP12 golden exact CLEAN 990.09 / 4.5202 / 4.4408 — no better than P=6 (register pressure offsets deeper MLP); patch reverted from clean tree.
- Root cause note: proj_mma_split_push<6> is latency/MLP-bound (200 1-warp CTAs, 9.83 MB/rank weights, ~28us cold L2); deeper register-ring prefetch P=4->6 gives ~2-5us; P=12 plateaus.
- Best confirmed now: pinned FUSED FUSED_P=6 (DSV41_HOST_CPU_PIN=1 FUSED=1 FUSED_P=6 PF=0 REL=0), 3-run mean 990.12 tok/s, peak 990.88, golden exact, CLEAN. Gap to 1000 ~-40us/block remains across co-binding post/host/reset gates.

### Round 175: reset-skip-rearm stacked on pinned FUSED_P=6 — golden exact but slower (verify rearm stores +23us); POST_CHAIN_HOST_FAST alone neutral
- optRSR (reset-skip-rearm 00_combined patch applied cleanly on HEAD 8e1ed36, fresh static_cache_r510 with -DSTATIC_REARM_SAFE=1, pinned FUSED_P=6, DSV41_RESET_SKIP_REARM=1; log confirmed skipped 63.04 MB/plan wkv/sgu/wq_a/sd/wo_b/y_sent, one-time prime 141.68 MB): GOLDEN EXACT 354/3b6f/269, CLEAN; 985.47 tok/s / median 4.545 / steady 4.463 vs pinned FUSED_P=6 3-run mean 990.12 / steady 4.441 -> ~-4.7 tok/s slower. Span breakdown: wall 4.4628 vs 4.4382/4.4394, target_verify 4.3754 vs 4.3491/4.3526 (+23-26us) — the REARM_SEL re-arm stores/checks inside verify hot kernels cost more than the reset side-stream/contention saving (reset is not on the critical path alone). Patch reverted to clean HEAD.
- optHF6 (gap60 01 patch draft_stage_graph.py hunk only = DSV41_POST_CHAIN_HOST_FAST=1, no SPLIT/PREPROJ, pinned FUSED_P=6): GOLDEN EXACT, CLEAN; 989.17 / median 4.523 / steady 4.445 — neutral vs baseline 990.12/4.441 (host gate cut does not help while reset side stream ~60.6us remains co-binding). Hunk reverted.
- Best unchanged: pinned FUSED FUSED_P=6 (DSV41_HOST_CPU_PIN=1 FUSED=1 FUSED_P=6 PF=0), 3-run mean 990.12, peak 990.88, steady ~4.439-4.446 ms, golden exact.

### Round 176: FUSED_P=6 + patch05 REL=2 stacked — 990.89 clean then 986.31 slow-block run; net neutral, keep P=6 REL=0
- optFP6R (patch05 05_fused_unroll_rel2 applied again, pinned FUSED_P=6 REL=2): GOLDEN EXACT, CLEAN; 990.89 tok/s / median 4.520 / steady 4.438 (ties peak 990.88, best steady 4.4375).
- optFP6Rb repeat: GOLDEN EXACT, CLEAN; 986.28 / median 4.519 / steady 4.459 (slow-block/contention run despite CLEAN gate). 2-run mean 988.6 vs P=6 REL=0 3-run mean 990.12; REL2 counter not repeatably better -> neutral, patch05 reverted from remote tree again. Best remains pinned FUSED_P=6 REL=0: 3-run mean 990.12, peak 990.88, steady ~4.439-4.446, golden exact.

### Round 177: post-skew RESET_FILL_GATE+HF and gate-combo FAUX+HF — golden exact/CLEAN but neutral at post-chain floor; verify-fresh agent negative
- post-skew 01_reset_fill_gate_hostfast.patch (DSV41_RESET_FILL_GATE=1 + DSV41_POST_CHAIN_HOST_FAST=1 on pinned FUSED_P=6): defers barrier(2)/RESET_SIDE_EVENT wait to after pre-tail (fill+barrier(1) gates head); log `[reset-fill-gate] on`. Runs golden exact 354/3b6f/269, CLEAN: optRFG1 991.05 / median 4.516 / steady 4.4365 (new single peak); optRFG1b 990.35 / 4.523 / 4.4394; optRFG1c 986.23 / 4.526 / 4.4582 = clean run + one ~0.48ms block-22 spike (tv 4.375 vs 4.353). Fast-level wall 4.4366/4.4397 vs baseline FP6 clean 4.4382/4.4394 -> identical; post chain (~48-55us) is floor, reset gate reduction absorbed. Neutral, patch reverted from remote tree.
- gate-combo 01_reset_fuse_aux.patch rebased on post-skew patch (DSV41_RESET_FUSE_AUX=1 folds STEP_GEN + 2 Engram KV 0xFF fills into merged reset fill kernel 6024 chunks; + RESET_FILL_GATE + HF): optFAUXG golden exact, CLEAN, 990.31 / median 4.5145 / steady 4.4398 -> also neutral (same post floor). No gain; reverted.
- verify-fresh agent: fresh audit of current verify (nsys_optPM2/opt878; opt879d L3 stamps): 80 layer slots 3968.9us, PDL hides 764us (0 positive gaps/14080 boundaries), l39_head 68.4-68.9 raw/56.1 exposed, qv 3.5; SM tails end in next-layer PDL prefill window; per-layer attn weights 24.5MB/MoE 92.3MB disjoint exact bytes; heavy indexer 329us closed; all remaining ceilings <5-10us. No patch; negative.
- Best unchanged: pinned FUSED_P=6 REL=0, clean runs ~990.3-990.9 (3-run mean 990.12 incl. one spike run, peak 990.88; RFG1 peak 991.05 neutral), golden exact, CLEAN.

### Round 178: nonverify-fresh negative; cheap env probes TAIL_PREFETCH_WARPS=4 and MARKOV_INT8_BLOCKS=396 neutral
- nonverify-fresh agent (HEAD f1226c9, profile optFP6 8 ranks + nsys_optPM2nsys): entry skew ~42us is gone after host pin (per-rank walls 4.437-4.438ms, spread 13.3us jitter); pvf/adapt co-terminal ~20.8us latency-bound shared state (regression adapt~0.84*pvf); draft stages at HBM/latency floors (attn 30.6MB ~0.80TB/s 9-hop chain; MoE trimmed e4m3 62-78MB/stage 2.4-2.9TB/s; head 85.8MB ~93% stream), 255-reg full SM occupancy blocks co-residency schemes; markov 51us closed; no new >=10us lever. Residual candidate: defer 84MB target fill to Markov+pvf window modeled 0..+8us high risk (gate-combo agent currently implementing/checking).
- Env probes on pinned FUSED_P=6 (cache r468, golden exact 354/3b6f/269, CLEAN): optTP4 (DSV41_TAIL_PREFETCH_WARPS=4) 990.40 / median 4.519 / steady 4.440; optMK396 (DSV41_MARKOV_INT8_BLOCKS=396) 989.96 / 4.515 / 4.442 -> both neutral vs baseline 990.12/4.441.
- Best unchanged: pinned FUSED_P=6 REL=0, clean ~990.3-991.0, 3-run mean 990.12, peak 990.88 (RFG1 991.05 neutral), golden exact.

### Round 179: fixed-M=6/S=10 preproj stacked (+23us uniform) and deferred target fill DEFER+FAUX+CS+HF (+60us) — golden exact but both slower; rejected
- post-skew 02_proj_preproj_fixed.patch stacked after 01 (RESET_FILL_GATE+POST_CHAIN_HOST_FAST+PROJ_PREPROJ_FIXED, pinned FUSED_P=6): log [proj-preproj] on; GOLDEN EXACT 354/3b6f/269, CLEAN; optPPF1 985.31 tok/s / median 4.534 / steady 4.462 vs baseline 990.12/4.441; target_verify host span mean 4375.3us vs 4352.7/4349.1 (+23-26us uniform, no spikes). Fixed M=6 S=10 does more proj work on n<=5 blocks (+grid 200 vs 160, combine 10 vs 8) / extra graph enqueue before host sync / post graph side dep; agent diagnosing. Reverted.
- gate-combo 00_combined_reset_defer.patch (DSV41_RESET_DEFER_TARGET=1 + FAUX=1 + FAUX_CS=1 + HF=1): draft-only fill (7.42MB)+barrier1 gates qv_end; target 86MB fill+aux+barrier2 deferred after draft stage graph during markov+pvf (two pre-tail graphs, MARKOV_PDL disabled). optDEF1 GOLDEN EXACT, CLEAN; 979.26 tok/s / median 4.553 / steady 4.500 (+60us slower) — 84MB fill L2-evicts markov int8 head/TCACHE and contends with pvf; lost stage5->markov0 PDL + graph boundary. Rejected/reverted.
- Best unchanged: pinned FUSED_P=6 REL=0, ~990.12 mean / 990.88 peak (RFG1 991.05 neutral), steady ~4.439-4.446, golden exact.

### Round 180: revised preproj-fixed (direct kernel launch, no extra graph, epilogue+tables-only post) — golden exact but still +13us slower; rejected
- post-skew updated 02_proj_preproj_fixed.patch (fixed M=6 S=10 FUSED kernel launched directly on main stream behind verify via ctypes, no extra CUDA graph; writer resets on side stream under projection; per-n post graph replaced by direct fused epilogue + one-kernel tables/commit graph on side stream), stacked with 01 RFG+HF: optPPF2 log [proj-preproj] on; GOLDEN EXACT 354/3b6f/269; 986.84 tok/s / median 4.536 / steady 4.456. target_verify span 4365.9 vs RFG1 4352.7 / FP6 4349.1 (+13-17us uniform). Better than v1 (436-4375.3) but still slower: reset 91.6MB fill runs qv+3..42 concurrently with the now-earlier latency-bound FUSED proj kernel, stretching it; plus fixed M=6/S=10 extra work on n<=5 blocks and tables not hidden. Reverted; remote clean.
- Best unchanged: pinned FUSED_P=6 REL=0, 3-run mean 990.12 tok/s (peak 990.88; RFG1 991.05 neutral), steady ~4.439-4.446ms, golden exact 354/3b6bf73ef631ee7baffbe48d536d6ae7/acc269.

### Round 181: rows-work agent — adaptive runtime rows maxed, no >=10us lever; golden pinned
- Only topk_route (idle rows copy row0 weight0) and sparse_attn (idle zero/exit) consume rows_dev; all gemm/most per-token nodes fixed T=6 grids. Fresh nsys_optPM2 regression: verify span slope +140.8us/T (R2 0.972), 40-layer MoE raw +138.9us/T (R2 0.973, unique-expert HBM streaming at 3.0-3.3 TB/s roof), attention raw -7.1us/T (T-invariant ~2.31ms). tmix5 T hist {1:5,2:16,3:5,4:7,5:7,6:40} = 355 rows vs oracle 349: only 6 slack rows (b08/b62/b63/b64/b77 T2->T1, b10 T5->T4), max ~4.1us/block even if free, rules already closed. spec_blocks pins all 6 row outputs incl idle rows, so T/rows are golden-pinned. _adapt_fused_kernel 20.9us overlapped with pvf (terminal excess 0.06us); no separate decision kernel; D2H 40B hidden. Negative, no patch.
- Best unchanged: pinned FUSED_P=6 REL=0, mean 990.12 / peak 990.88, steady ~4.439-4.446ms, golden exact.

### Round 182: l39-tail patch (L2PF_N=6 + XQ_INLINE + VERIFY_QD_TAIL_HEAD) — golden exact/CLEAN but no steady gain vs patched-tree control; rejected
- l39-tail 01_l39_tail_overlap.patch applied on HEAD 095c32e, fresh static_cache_r530 (header flag change). All arms golden exact 354/3b6f/269 and CLEAN (logs confirmed xq_inline=1 l2pf=6 and [verify-qd-head] retargeted M39->qd6):
  - optL39A0 control (patched tree, envs unset, r530): 989.52 / median 4.517 / steady 4.4435
  - optL39A3 (XQ_INLINE + QD_TAIL_HEAD): 989.19 / 4.524 / steady 4.4452 (slightly slower)
  - optL39T (A4 all three: XQ+QD+L2PF_N=6): 989.62 / 4.516 / steady 4.4435 (equal to A0)
  - Note r530 A0 steady 4.4435 vs r468 baseline 4.439-4.441 (~2-4us lower; within run variance/codegen drift).
- Net: removing hx_q wait + hiding qv tail + bounded head L2 prefetch did not translate to wall improvement (head exposed span likely bounded by GEMM streaming ~1.85-2.0 TB/s; freed 5 SMs qd overlap hidden under head shadow). Rejected/reverted to clean HEAD; no code change kept.
- Best unchanged: pinned FUSED_P=6 REL=0 (cache r468), 3-run mean 990.12 tok/s, peak 990.88, steady ~4.439-4.446ms, golden exact 354/3b6bf73ef631ee7baffbe48d536d6ae7/acc269.

### Round 183: host timing breakdown + raw cuGraphLaunch replay + nsys current-stack post timeline — GPU post chain (~60us) is the true floor; host/reset cuts absorbed
- Non-nsys POST_TIMING/HOST_TIMING_DETAIL on best (optPTM): post_launch 4.9us; early_draft 52.4us = ed_pre 6.8 + ed_run 43.1; p1_replay 8.5; sync_wait ~4276us. Instrumented DraftStageGraph.run (optDT/optDT2, local instrumentation reverted): ed_run 41.5us = head-graph branch 24.6us (actual path is elif _dh_side & _head_copy_in_graph & _head_side: torch.cuda.stream(hs)+head_graph.replay()+event record/wait, NOT else) + pre_tail replay 8.75 + after_tail/event 6.6 + python 0.9. Microbench: torch.cuda.stream ctx+replay+record+wait 14.5us vs raw cuGraphLaunch+event_record+event_wait 4.1us (saves ~10.4us/block).
- Patch DSV41_HEAD_REPLAY_RAW=1 (raw head side-stream replay + raw pre_tail replay, fallback safe) stacked with RESET_FILL_GATE=1 (optHR2): early_draft 55.9->40.7us (ed_run 46.5->32.4), golden exact 354/3b6f/269 CLEAN; but prof 989.28 / steady 4.4439 vs baseline 4.441 -> no wall gain (raw replay alone optHR 4.446). So host gate was not binding in clean runs after reset gate cut.
- Current-stack nsys traces (baseline optFP6nsys and optHR2nsys, device0 24 blocks, /data2/h100run for new): qv_end->fill_start 1.5us, fill ~40us, barrier0 (RFG) at +44.7 vs baseline +54.8; _fused_tables_commit_kernel starts qv+37 (4.4us median kernel; 8.4 max) and FUSED proj starts qv+41.5 only 0.4us before tables end (serialized despite independent: tables st7 vs proj per-graph side stream), proj 24.3us, epilogue +68.2 (4.0us); HR2 moves GPU draft_start 140->114 and nextverify 530->507 under nsys (~-23us) but clean wall unchanged -> nsys inflates host launch gap; clean floor is GPU post chain end plus reset/host co-gates.
- Best unchanged: pinned FUSED_P=6 REL=0 (cache r468), 3-run mean 990.12 tok/s, peak 990.88, steady ~4.439-4.446ms, golden exact. Raw-replay+RFG patch saved locally agents/post-skew/patches/03_head_replay_raw_plus_rfg.patch, reverted from remote tree (HEAD 9a1ae12).
- Ultrafast (basetenlabs/deepseek-ultrafast) analysis: 2060 tok/s on B300 (148 SM) vs our 990 on H100 (132 SM); their gains: bigger draft block T=7 (breaks our fixed 354-token golden), confidence early-stop + conditional verify body (changes accepted sum 269 -> gate fail), resident markov_rounds kernel (could port keeping 5 rounds, ~3-5us), MoE shared expert fused into routed GEMM pool (per-op architecture, 18.5us T<=3 shared chain), DSM attention/topk streams (big rewrite). Feasible near-term: tables/proj overlap (~4-8us), p1/wake spin (~3-5us), resident markov (~3-5us), MoE shared pool; none alone reaches 1000.

### Round 184: proj-qfrag precompute and proj-kernel cp.async ring both golden-exact/CLEAN but slower; moe-shared-pool and reserve-sms agents negative
- proj-qfrag 01_proj_fp8_qpre.patch (DSV41_PROJ_MMA_SHARD_QPRE=1: precompute qfrag B-fragments 480KB scratch kernel + qp fused kernel; expected proj 24->13-16us, post -5..-8us): optQPRE1 golden exact 354/3b6f/269 CLEAN; 988.63 / median 4.532 / steady 4.4478 vs baseline 990.12/4.441 -> slower ~+7us (precompute node serialized after qv? scratch load replaces qfrag; net negative). Rejected/reverted.
- proj-kernel 01_proj_kernel_cp_ring_fast_tail.patch (DSV41_PROJ_MMA_SHARD_FUSED_CP=1 CP_NS=8: cp.async smem ring NS=8 + fast tail; claimed proj 23-25us -> 9-15us): optPK2 golden exact CLEAN; 988.16 / median 4.5319 / steady 4.4489 vs baseline -> slower ~+8us (+tailfast/NS6/EF untested; base cp kernel likely not faster in practice or post not gate). Rejected/reverted.
- moe-shared-pool agent: H100 shared chain (sgu->hs_q->sd ends 13.7us med, max 17.2) hidden ~35us before sum_store; T=1 MoE raw 50.6-51.2us, shared chain never limits; folding into routed pool non-bit-exact (e4m3 block scales vs MXFP4 routed arithmetic) and adds +1.8-2.9us/layer bytes into saturated window (+72-116us/block). Negative.
- reserve-sms agent: layer_kernel union busy 0.85-0.99; reserving 4/6 SMs costs ~10-45 / 45-110us/block; idle tail 5-8us already consumed by next-layer PDL prefill; aux work (mHC dots/indexer/Engram/compressor) bound <=18us and mostly off critical path. Negative.
- Best unchanged: pinned FUSED_P=6 REL=0 (cache r468), mean 990.12 / peak 990.88, steady ~4.439-4.446, golden exact, HEAD 28a85cc clean.

### Round 185: resident-markov slower; post-chain2 sentinel wake+join-move neutral; all A-type micro arms exhausted so far, B agents still running
- resident-markov 01_resident_markov_rounds.patch (DSV41_MARKOV_RESIDENT=1: 5 markov rounds in 1 resident launch, 264 blocks, bit-exact): optRM1 log on; GOLDEN EXACT 354/3b6f/269 CLEAN; 988.05 / median 4.532 / steady 4.450 vs baseline 990.12/4.441 -> slower ~+9us (resident barrier/protocol overhead > 1.66us launch gaps). Rejected/reverted.
- post-chain2 01_post_chain2_sentinel_wake.patch (DSV41_SENTINEL_WAKE=1 pinned sentinel poll replacing verify stream sync + raw post launch, p1 trim; DSV41_EPI_JOIN_MOVE=1; bundled raw head replay + RFG; applied clean on HEAD edf5621): log `[sentinel-wake] on`; golden exact CLEAN; optPC2 989.46 / median 4.519 / steady 4.443 vs baseline 4.441 -> neutral (~+2us). Trace audit correction: tables commit and proj NOT serialized (proj.start - tables.end median -2.62us, overlap 76%); real gaps: epilogue join wait +2.11us, l39_head ends 3.94us before qv_end, host p1 8.5us. Rejected/reverted.
- Best unchanged: pinned FUSED_P=6 REL=0, 990.12 mean / 990.88 peak, steady 4.439-4.446, golden exact, HEAD edf5621 clean. Remaining agents: B agents (attn-perop, cluster-sparse, indexer-perop, moe-perop, hybrid-graph), attn-latency, epi-fusion, tma-layout.

### Round 186: moe-perop (3-kernel split) slow; epi-fusion negative; tma-layout r64-stage4 slow; mamba-wide B deliveries
- moe-perop 01_moe_perop_chain.patch (DSV41_MOE_PEROP=1 front/expert/tail kernels, fresh r469): golden exact 354/3b6f/269; optMP1 960.77 tok/s / median 4.643 / steady 4.577 (+136us slower; splitting loses megakernel cross-task overlap as modeled; user noted a slurm job may have been testing — retest scheduled later).
- epi-fusion agent: audit negative (all fusion directions closed/already in stack; attention reuse chain 40.35us, MoE 62.3us at GEMM/HBM/sync floors). No patch.
- tma-layout 01_fp8_r64_stage4.patch (DSV41_FP8_R64_STAGE4=1 super-stage packing 2 boxes into 32KB ring slot; expected -60..-110us): optR64 fresh r471 golden exact CLEAN; 987.6 / median 4.530 / steady 4.452 -> slower ~+11us (pair sync/dependency costs; no external GPU processes at measurement). Rejected/reverted.
- attn-latency 00_woa_cnt_wait.patch rev1 (DSV41_WOA_CNT_WAIT=1, wo_a cnt_add release / wo_b cnt_wait acquire replacing 80-CTA poll): optWCNT fresh r472 built, crashed CUDA_ERROR_ILLEGAL_ADDRESS in warm steps; agent diagnosed rev1 release word used wo_a K-part index (tk.y) while wo_b consumer waits activation column half -> half deps unordered, 0xFF NaN race. Rev2 fixes word = column half (16/16 deps), defense ldf4_poll; queued retest.
- hybrid-graph patch: first compile failed GpuState/G members (side kernel missing -DSTATIC_NO_START_BARRIER); fixed NBAR+STATIC_REARM; second run compiled and logged `[hybrid] HC side extraction: 40 MoE layers, K=8, mode=replace` but HUNG at generation to 3000s timeout; sent back to agent to diagnose deadlock.
- New B patches delivered (not yet GPU-tested): indexer-perop 00_combined_it_standalone.patch (standalone indexer_topk on 7 heavy layers + 6 free SMs, expected gross -30..-45us; optIT building r474); attn-perop 01_perop_attn.patch (stage-1 per-op attention nodes + PDL chain, default byte-identical, stage-2 model 1100-1180 tok/s); cluster-sparse 00_sa_cluster_dsm.patch (8-CTA cluster DSMEM sparse_attn exchange, 132->128 SMs, expected gross -57..-95us). run_e2e40_h100.sh fixed to honor STATIC_FREE_SMS_MOE/ATTN env (commit 0a7c76a).
- Best unchanged: pinned FUSED_P=6 REL=0, 990.12 mean / 990.88 peak, steady 4.439-4.446, golden exact, HEAD 0a7c76a.

### Round 187: cluster-DSM sparse_attn slower (+244us), WCNT rev2 slower (+35us), hybrid HC-side slower (+90us), indexer-perop rev2 hung, moe-perop rerun confirms slow
- cluster-sparse 00_sa_cluster_dsm.patch: first optCL failed because 128 CTA lists need 16 resident 8-CTA clusters but H100 device supports max 15 clusters; reran optCL2 with STATIC_FREE_SMS_ATTN=12 (120 CTA lists, 15 clusters, +`-DDSV41_SA_CLUSTER_DSM=1`, fresh r475). Golden exact 354/3b6f/269; 938.87 tok/s / median 4.765 / steady 4.685 (+244us slower). 8-CTA cluster DSM exchange + loss of 12 SMs + cluster launch/placement overhead far outweigh local ~1.5-2.5us/layer savings. Rejected/reverted.
- attn-latency 00_woa_cnt_wait.patch rev2 (column-half counter word 16/16 deps + ldf4_poll; fresh r476): optWCNT2 golden exact CLEAN; 982.71 / median 4.567 / steady 4.475 (+35us slower). cnt_wait/acquire protocol + codegen overhead worse than polling. Rejected/reverted.
- hybrid-graph updated patch (eager serial side kernel before mi.run pdl=False, graph capture concurrent fork/side stream + PDL edges; selftest OK counters[224]=6; eager event fix): optHYB5 (STATIC_FREE_SMS_MOE=8, SIDE=1 REPLACE=1, r473) completed golden exact; 970.82 / median 4.613 / steady 4.530 (+90us slower). Reserving 8 SMs + extracted side kernel cost outweighs freed hc_coef tail. Rejected/reverted.
- indexer-perop: rev1 guard fail fixed in rev2, but optIT2 deadlocked at 100% GPU (standalone topk side kernel vs main 126-CTA layer kernel counter/schedule; killed after timeout; built STATIC_SMS 126 confirmed). Sent back for rev3.
- moe-perop rerun optMP1b (same patch, cached r469, node with no other GPU compute): golden exact; 964.34 / median 4.627 / steady 4.560 — confirms optMP1 960.77 slow (not slurm interference). Rejected.
- attn-perop 01_perop_attn.patch (stage-1 per-op attention nodes) and WCNT rev2 etc remain local; best unchanged: pinned FUSED_P=6 REL=0, 990.12 mean / 990.88 peak, steady 4.439-4.446, golden exact, HEAD eca0bcd.

### Round 188: indexer-perop rev6 finally runs golden-exact but slower (+50us); all B big-change prototypes tested negative on H100
- indexer-perop 00_combined_it_standalone.patch rev6 (standalone indexer_topk on 7 heavy layers, STATIC_FREE_SMS_ATTN=6 -> 126 CTA, single programmatic target->side edge, eager no_pdl, fresh r479): rev4 fixed eager selftest/cotest but hung first graph replay (target/side pdl=False lost captured PDL semantics); rev5 fixed PDL capture but side node had normal + programmatic in-edges -> could start early; rev6 removes all other side in-edges. optIT6 full run success: counters L2/8/14/24/28/32/36 sc=[19]*6 done=[1]*6; GOLDEN EXACT 354/3b6bf73ef631ee7baffbe48d536d6ae7 acc269; 979.26 tok/s / median 4.564 / steady 4.491 (+50us slower vs 990.12/4.441). Losing 6 SMs + side kernel time exceeds topk savings. Rejected/reverted.
- Summary of all B (big architecture) prototypes tested on current H100 stack: moe-perop per-op split 964.34/4.560 (+120us, confirmed rerun); cluster-sparse 8-CTA DSM 938.87/4.685 (+244us); hybrid hC-side (reserve 8 SM + side stream) 970.82/4.530 (+90us); indexer-perop standalone topk 979.26/4.491 (+50us); tma-layout r64-superstage 987.6/4.452 (+11us); WCNT2 cnt-wait 982.71/4.475 (+35us); qfrag precompute 988.63/4.448; cp-ring proj 988.16/4.449; resident-markov 988.05/4.450; sentinel-wake+RFG 989.46/4.443 (neutral); attn-perop stage-1 prototype not run (predicted neutral, stage-2 cluster route discouraged by cluster-sparse negative). Best remains pinned FUSED_P=6 REL=0: 990.12 mean / 990.88 peak, steady 4.439-4.446, golden exact, HEAD eeb0962.

### Round 189: GPU-local NUMA CPU pin test (optGN) — no gain (slightly slower)
- Topology check: GPU0-3 on NUMA0 (CPUs 0-55,112-167), GPU4-7 on NUMA1 (56-111,168-223). Existing DSV41_HOST_CPU_PIN picks the starting CPU's NUMA node then rank%cores, so 6/8 ranks were pinned to the wrong socket relative to their GPU (and set_mempolicy followed the pinned node). Added DSV41_HOST_PIN_GPU_NUMA=1 to select the GPU's sysfs NUMA node by LOCAL_RANK and pin distinct physical cores there: log confirmed rank0-3 node0 cpus 0,112 /1,113... rank4-7 node1. Run optGN pinned FUSED_P=6 golden exact 354/3b6f/269; 986.95 tok/s / median 4.512 / steady 4.455 vs baseline 990.12/4.441 -> no gain (~+7-14us; likely first-core choice/contention or run variance; GPU->pinned host write path not limiting). Reverted; default pin behavior unchanged.
- Best unchanged: pinned FUSED_P=6 REL=0 (cache r468): 3-run mean 990.12 tok/s, peak 990.88, steady ~4.439-4.446ms, golden exact, HEAD 8cda52c clean.

### Round 190: attn-perop stage-1 patch nvcc compile failure (perop constants undefined in device code); no gain; plateau confirmed
- attn-perop 01_perop_attn.patch (DSV41_PEROP_ATTN=1, fresh r480): generated attn0_t6/layer.cu failed nvcc: `identifier perop_attn_off_* is undefined in device code` and `static_perop_total_ctas undefined in device code` (per-op schedule offsets emitted without device-visible linkage/constants). Not tested past compile; agent's local syntax harness missed this. Stage-1 was modeled neutral (per-op visibility only); stage-2 cluster route discouraged by cluster-sparse negative. Reverted; no gain.
- Final best unchanged: pinned FUSED_P=6 REL=0 (cache r468): 3-run mean 990.12 tok/s, peak 990.88, steady ~4.439-4.446ms, golden exact 354/3b6bf73ef631ee7baffbe48d536d6ae7/acc269 + CLEAN, HEAD d3c4e88 clean. All A/B big-change prototypes tested on H100 were neutral or slower (rounds 186-189).

### Round 191: per-op rewrite milestones — attention stage-1 bit-exact, MoE v4 correctness exact but 76us, sparse/indexer rev5 bit-exact, per-op graph 80/80 built then hung
- per-op attention stage-1 (agents/perop-attn-kernels/patches/01_perop_standalone.patch, harness test_perop_layer.py): remote L3 8-GPU bit-exact `352 tensors/buffers over 8 GPUs identical`; layer_kernel median 47.5us vs perop stage-1 median 132.3us (13 node kernels + gate/join; per-node: k_31 20.61, k_50 12.62, k_7 8.32, k_19 7.92, k_40 7.49, k_35 7.30, k_46 6.82, k_13 6.69, k_9 6.27, k_54 6.24, k_23 5.18, k_42 4.90, k_3 3.97, gate 3.04, join 1.41us). Stage-2 optimization agents spawned.
- per-op MoE (agents/perop-moe-kernels): v1 bit-exact 90.7us; v2 TMA SWIZZLE_128B smem phase bug broke W2; v3 fixed 1024-B alignment + grid_constant maps + TMA descriptors: correctness ALL EQ (h_q/h_q_scales/routed_rows/w2 ref), occupancy 2/2, timings grid132 w13 44.35 + w2 42.35us, grid264 45.31+55.98us; diag grid132 issuer compute 66-78%, epi wait_afull 65-94%. v4 accurate timing API + globaltimer diag + mbarrier suspend hint + warp-parallel routing: correctness ALL EQ, grid264 w13 41.54 + w2 34.40us (75.9us), grid132 40.67+38.11us; diag grid264 w13 internal_total 30.18us (issuer wait_full 57% compute 44%), w2 internal_total 27.81us (startup 10.82us, issuer wait_full 35% compute 55%). Still above <=40us target; v5 requested.
- per-op sparse/indexer rev5 (agents/perop-sparse-indexer/patch/00_combined_perop_sparse_indexer.patch): indexer_q/score cfg0-2/topk 256/512/1024 (random+mask, ties, small-n) all bit-exact PASS; sparse global + cluster-DSM bit-exact PASS after harness reset fix (scratch filled 0xFF); single-GPU standalone timings indexer_q 14.62us, score 23.58/23.68us, topk ref 28.86/nth512 28.51/nth1024 27.01us, sparse global 50.21us / cluster 51.20us; chain harness 2 FAILs (reindex 82306 bytes, full_r2 63014 bytes differ) pending fix. Optimization agents spawned.
- per-op graph stage-0 (agents/perop-graph/patches/01_perop_verify.patch): remote compile required 2 fixes: @MEGA_CODE@ emitted before g_dev0/g_st definitions (moved after g_dev0), and perop_v_tasks_* __device__ __constant__ exceeded 64KB constant bank (0x14280 > 0x10000) -> __device__ global memory. Then all 8 ranks log `[perop-v] capture: 80/80 layers built per-op` + `prepared 80 per-op layers`, but DSV41_PEROP_HARNESS=1 single-layer A/B hung >15min at 100% GPU on all GPUs (no harness line); killed. Two agents debugging deadlock/integration; 10 additional agents spawned for attention stage-2/fusion, sparse/indexer/MoE low-level, graph overhead, timing calibration, integration audit, non-verify critical path.
- Best unchanged: pinned FUSED_P=6 REL=0 (cache r468): 3-run mean 990.12 tok/s, peak 990.88, steady ~4.439-4.446ms, golden exact 354/3b6bf73ef631ee7baffbe48d536d6ae7 acc269 + CLEAN, HEAD 61d49d2.

### Round 192: per-op kernels progress + timing calibration; non-verify arms neutral/negative
- Timing calibration (agents/perop-timing-harness, remote micro_calib): noop cupti 0.86us, cpp_flush_event 5.18us, python_naive 15.3us, graph_warm 1.19us; spin40 internal 40.03 / cupti 40.86 / cpp_flush_event 45.28 / graph_warm 41.69us, SM clock 1.98GHz. So cpp event adds ~5.2us launch overhead, python naive ~10-15us. MoE fused 60.9us event ~55.7us internal (matches diag 54.9). 
- Non-verify criticalpath patches: combo (reset fill .cs + markov prewarm skip-hit + hit-fast) optCSZW golden exact CLEAN but 986.86 tok/s / steady 4.456ms vs 990.12/4.441 -> slower ~15us, rejected. reset fill .cs alone optCS golden exact 990.23 / steady 4.440 -> neutral, rejected. Both reverted.
- sparse/indexer rev6 (agents/perop-sparse-opt patch md5 1b915634...): remote ALL PASS incl chain cfg0/cfg2/fused/small-n + cluster/global bit-exact; timings indexer_q 10.46 single/3.21 graph, score cfg0 16.70/10.18, cfg2 17.66/10.95, fused score+topk 29.82/22.67, topk ref 24.00/13.28 nth512 22.46/11.58 nth1024 21.95/11.20, sparse global 43.42 single, cluster 44.64/23.35 graph. Chain failure root cause was harness iq_part shape (rnd(T, 8*128) instead of rnd(T,32*128)); high single timings were per-rep sync + cudaFuncSetAttribute every launch + host gap. Rev7 (270ef000...) adds nowarm/raw/both/stamp variants + seed=False timing; remote --variants --stages hung after building 7 .so (GPU0 100% >7min, buffered empty log) -> killed/reverted, agent fixing.
- indexer-opt (agents/perop-indexer-opt patch md5 eb49dfb6... v1): build OK; smoke q split8/4/2/1+PDL trigger and score nch19/22/28/44 shards1/4+trigger all bit-exact PASS; indexer_score_cbal IMA 700 (per-token vs per-task list size bug), fixed in v2 md5 73d2ac21..., pending remote rerun.
- per-op attention stage2 rev1 (agents/perop-attn-stage2-opt combined patch): remote BIT-EXACT 352 tensors/buffers over 8 GPUs; eager 72.3us vs layer_kernel 48.4us (stage-1 132.3us); groups g0 16.17, g1 23.54 (sparse+wq_b), g2 14.02 (wo_a/wo_b+sum_store), g3 5.44, gate 3.07us; graph timing broken (CUDAGraph keep_graph=False -> convert_pdl_edges 0; Python per-GPU replay skew 295us). Rev2 (499e2a98...): groups 122/130/118/24, folded gate, PDL eager launch, keep_graph=True; remote FAIL 34 mismatches (ref nondeterministic 34 items, streams_out/x_out/hc_ssq, GPU1 sparse/o_q) -> likely PDL eager/gate early release/hc_coef move race; sent back to fix.
- per-op MoE: v6 fused works all EQ grid132 65.31 / grid264 61.60us event; diag fused internal grid264 49.95 (issuer compute 18.78=49%, wait_full 40%, startup 4.8), grid132 54.94. v7.1 (1985ab0c...) fixes warp5 build_routes guard: all EQ, grid264 fused 60.93us, grid132 65.70us. Independent low-level patch (3c99fa86...): all EQ, w13 grid132 43.62/grid99 41.09, w2 grid264 30.85us (sum 72-74). Still ~50-61us internal vs megakernel MoE slot ~50-52us.
- per-op graph: conservative v2 probe (optPVdbg2) ranks 2/4/6/7 completed attn0 bit-exact YES changed=0 nodes=17; ranks 0/1/3/5 hung at node 48 hc_coef SHARD=1. Deadlock audit root cause: harness reset race without cross-rank rendezvous (local reset fills exchange region 0xFF wiping peer multicast push16_mc shards). Fix `_rank_sync` before/after every reset merged into conservative (aeb2b455...) and unified (7c4a8c38...) patches; optPVdbg3 probe rerunning.
- Many perop attn edges: 2-rank/4-rank nondeterminism etc; all output runs under /data2/h100run.
- Best unchanged: pinned FUSED_P=6 REL=0: 990.12 mean / 990.88 peak, steady 4.439-4.446ms, golden exact, HEAD a62a1d9.

### Round 193: per-op verify graph GOLDEN EXACT (439 -> 660.8 tok/s); standalone kernels accelerated; many integration patches pending
- per-op verify conservative 1030-node graph first golden exact: optPVc10 emitted 354 md5 3b6bf73ef631ee7baffbe48d536d6ae7 acc269, prof 439.18 tok/s, median 10.03ms, steady 9.96ms, launch 9.52ms (required PDL fixes: all-thread griddepcontrol.launch_dependents after task completion; TMEM wait-before-alloc; EAGER3 disabled for per-op (also force env for device_chain_graph _wr_in_tail); harness rendezvous _rank_sync before/after reset; DEFER_PDL macro keep+SKIP; supernode dispatch/gemm fixes).
- unified supernode fusion (1030->531 kernels) golden exact with DSV41_E2E_DISABLE_EAGER3=1: optPVu1b 644.08 tok/s, steady 6.85ms, launch 6.29ms. Without env 94 tokens (later fixed by forcing env in patch md5 270446c5).
- unified+xsched+xl (452 packed kernels, wait3 79, xlayer exact 199, wait_modes={0:179,1:0,2:194,3:79}, zero events) golden exact: optPVxl1 660.8 tok/s, steady 6.676ms (launch 6.29). Combined patch md5 78e66b73.
- single-layer A/B harness unified+xl (rPVxl1, layers 0,3,13,24) all BIT-EXACT eager+replay YES: attn0 ref 52.7 vs perop 77.5 (+24.4us,17 nodes); attn3 44.5 vs 67.0 (+22.5,13); attn13 56.6 vs 76.0 (+19.0,16); attn24 86.6 vs 109.0 (+22.4,18); moe0 55.0 vs 69.5 (+14.5,12); moe3 50.0 vs 65.5 (+15.0,11); moe13 56.0 vs 71.0 (+14.5,12); moe24 51.0 vs 66.0 (+15.0,11). Per-op overhead ~1.48ms/block (~22us attn + ~15us moe per layer). Need overlap + faster bodies.
- standalone advances verified: sparse rev8 patch 8fff7e40 ALL PASS; variants graph: base cluster 20.27, win 14.95, sync 17.44, both 18.36, raw 20.52, fast 14.22us (best, -6.05us); single fast 24.35. Indexer-opt v3 d675b8a2 full reindex+full_r2 ALL PASS; bench graph reindex topk C16 7.48/C8 8.16 (ref 10.71), score cbal NCH44 11.75 (ref 15.40), qscore_fused 13.83, chain fused pdl+C8 21.38 (ref 33.94); full_r2 topk C8 6.46 (ref 11.25), score NCH44 8.20, chain fused pdl+C8 15.72 (ref 27.72). Attention stage2 Rev5+gemm-bodies (fixed local patch md5 8cb6a3a5 with __device__ perop_gctas_d, gemm_fp8_tile.cuh hunk removed): BIT-EXACT 352 identical, PDL eager 51.9us vs ref 48.4 (Rev3 56.5); updated patch baa436e5 adds generator-only STATIC_POLL_NS=128 + gemm L2 prefetch expected 44-49us pending remote. MoE v8 patch 0df976f0 ALL EQ PASS: separate w13 39-42 + w2 28-32; fused grid132 57.41us / grid264 59.58us (grid132 diag internal 57.73 compute 37.38; grid264 internal 52.96 chq 13.09) still > v7.1? v7.1 fused 60.93 -> slight gain, needs v9.
- host-bubbles patch (01_host_perop_skew md5 1f2dc9fc, RESET_ACTIVE=1 + HOST_FAST_PLAN=1) on unified+xl golden exact but prof 658.33 / steady 6.699 vs 660.8/6.676 -> neutral, not kept. Fast-overlap patch 03_perop_crosslayer_combined_snapshot md5 9cd9c7eb (xl_release/xl_wait_cta/entry-trigger/sink-flag) applied, fresh cache rPVfl1 running optPVfl1.
- Remaining: 3 new agents perop-golden-attn-plugin, perop-golden-moe-plugin, perop-hybrid-megakernel building kernel replacement/hybrid integration; perop-attn-sparse-integrate rebasing seam on sparse rev8+indexer v3; perop-topk-fused-opt rebasing 512T/topk on indexer v3; perop-moe-v8 v9. Best golden baseline remains 990.12 mean / 990.88 peak pinned FUSED_P=6 REL=0.

### Round 194: stage3 optimized attention beats megakernel ref on all classes (L3/L13/L21/L2/L20/L24)
- stage3 v2 combined patch (agents/perop-attn-sparse-integrate/patches/00_perop_attn_stage3_combined.patch md5 3d5fec1823f7c20cb1feaad8fd393636; sparse rev8 + indexer v3 + stage2 Rev5 + gemm-body (poll_ns=128, g2 order [wo_a,hc_coef,wo_b], trimmed prologue, perop_gctas_d)). Harness fixes needed: import torch in _engram_tensors, _RawBuf handling in run_and_snapshot/bytes_of.
- Remote PDL eager (BIT-EXACT +2 cluster-DSM internal scratch skipped):
  L3 reuse14336 --ext-sparse fast: 46.4us vs ref 47.7 (-1.3us), BIT-EXACT 336;
  L13 engram: 50.8us vs ref 63.1 (-12.3us), BIT-EXACT 400;
  L21 reuse28672: 46.3us vs ref 48.6 (-2.3us), BIT-EXACT 336;
  L2 full_r2 --ext-indexer (iqs nch22 + itk C8 + sparse fast): 73.7us vs ref 84.7 (-11.0us), BIT-EXACT 480;
  L20 full_r1 (iq+isc nch19 + in-group CSRC topk + sparse fast): 77.4us vs ref 82.6 (-5.2us), BIT-EXACT 464;
  L24 reindex --ext-indexer (iqs nch22 + itk C16 + sparse fast): 64.0us vs ref 75.7 (-11.7us), BIT-EXACT 408;
  L0 swa+engram --ext-sparse prod: 49.1us vs ref 48.3 (+0.8us), BIT-EXACT 376.
- gemm-bodies final patch md5 296f3a00 (prefetch default off; prefetch ON correlated with reference nondeterministic self-check flake; poll_ns=128 gives 50.3us bit-exact L3); MoE v9 patch 6eb2a055 ALL EQ PASS grid264 fused 56.22us (v8 59.58); fast-overlap 9cd9c7eb failed (342 wrong tokens, 590 tok/s, events=1) sent back; host-bubbles neutral; unified+xl golden 660.8 tok/s 6.676ms remains best per-op golden.
- Pending agents: perop-golden-attn-plugin, perop-golden-moe-plugin, perop-hybrid-megakernel integration; attn-sparse-integrate done; topk-fused rebase; xsched fast-overlap debug; moe-v9 diag/v10.

### Round 195: hybrid MoE + attention-serving merged golden 792.4 tok/s (5.566ms); MoE v10 55.6us; topk v4 rejected
- Hybrid MoE golden (DSV41_PEROP_MOE_LEGACY=1): optPVhyb1 emitted 354/3b6bf73e.../269, prof 738.88 tok/s, steady 5.97ms (from 660.8/6.676).
- Attention serving plugin (887af15b) without XL_FLAG: optPVatt2 golden exact 354/3b6f/269, prof 702.71 tok/s, steady 6.277ms (with XL_FLAG=1 failed: 363 tokens md5 57e6cee8 acc278, 8.327ms, events=1). Root cause of only -0.4ms: build_plan mapped generic pv_plan kmain_sink/kmain_root (supernode ids = first member node id, not node ids); fixed in delta 5496a857. XL_FLAG runtime remaining bugs: torch.zeros flag pool inside capture adds events=1 memset, no TMEM cascade bound, wait3 triggers before xl_wait.
- Merged attention serving + hybrid MoE: optPVm1 (887af15b+58a4141b) golden exact 354/3b6f/269, prof 791.51 tok/s, steady 5.572ms. optPVm2 (+ fixed attn serving delta 5496a857) golden exact, 792.39 tok/s, steady 5.566ms; graph fix nodes=265 kernels=223 events=0 xlayer fallback=118 wait3=0 (hybrid forced all cross-layer edges normal -> no overlap). Canonical merged clean-HEAD patch ade3e8cc.
- MoE v10 (patch 8faf42c1) ALL EQ PASS grid264 fused 55.58us (v9 56.22, v8 59.58); still > hybrid megakernel ~50-53us. topk v4 slower than v3 (C16 8.01 vs 7.21; qscore512 chains worse) -> stay indexer v3. XL fast-overlap patch 9cd9c7eb failed golden 342 tokens/7.48ms; xsched+crosslayer agents fixing XL_FLAG runtime.
- Need <=4.42ms steady for 1000 tok/s: current 5.566ms (-1.15ms). Main lever = restore cross-layer PDL overlap across per-op attention groups and hybrid MoE layer_kernel (~0.8ms+) plus faster MoE/attention bodies. Best golden baseline 990.12/990.88 pinned FUSED_P=6 REL=0.

### Round 196: XL fast-safe fix golden exact but 623 tok/s (slow); reverted; verify breakdown 5.03ms (gaps 0.49ms)
- Applied XL fix delta (agents/perop-graph-verify-schedule/patches/05_xl_fast_safe_merged_delta.patch md5 ab632396176126ad10304c6f51c537c8) on merged tree (91429422/3afdd152/4d0ac777/85d01818/c5efd70b/b59ffb41) -> verified post-apply md5s 45117007/c4fb710b/70b14206/c9c88728/ef7468bf/5df56b9b.
- First slurm exp run (job 65, -T exp -g 8): e2e40_optPVxf1.MUlTkq, fresh cache static_cache_rPVxlfix1, env + DSV41_PEROP_XSCHED=2 DSV41_PEROP_XSCHED_XL_FLAG=1 DSV41_PEROP_XL_DEFER=1 DSV41_PEROP_GROUP_CTAS=80 DSV41_PEROP_XLAYER_LOG=1. Golden EXACT: emitted 354 md5 3b6bf73ef631ee7baffbe48d536d6ae7, acc 269, graph fix events=0, wait_modes={0:93,1:39,2:91}, xlayer fallback=118 wait3=0. BUT target_verify median 6.5408ms vs safe 5.0487 (+1.49ms), draft 0.489, reset 0.061, prof 623.2 tok/s vs 792.39 -> XL template serializes (regression). Reverted delta on remote; merged tree restored to accepted 792.39 state; fresh cache kept for read-only diagnosis; asked perop-xl-runtime-fix + a9e5 to diagnose generated-code difference vs rPVm2.
- perop-graph-timing breakdown of optPVm2 5.566ms block: draft_forward+refill 0.478ms (perop verify forces DISABLE_EAGER3=1 -> host draft vs 0.0055 baseline), target_reset 0.0575ms, target_verify 5.0297ms = attn per-op busy 2.048 (reuse 46.5us x30, swa 49.1x2, full_r2 73.7x3, full_r1 77.4, reindex 64.0x4) + MoE legacy busy 2.427 (mean 60.7us/layer; L0 84.3 L13 75.8 L1 68.4 L12 65.6 L2 65.1 L14 64.4) + head 0.068 + exposed gaps/serialization 0.487 (vs baseline HR2 net overlap -0.240ms => +0.73ms swing). Top recoverable: gaps/PDL 0.45-0.73ms, draft+reset 0.25-0.50ms, attn multi-kernel tail 0.15-0.25ms, hot index layers 0.08-0.15ms, heavy MoE layers 0.10-0.25ms. Instrumentation scripts+data in agents/perop-graph-timing/.
- Slurm CLI verified: slurm_submit/slurm_queue available; -T exp -g 8 auto exp partition (QOS experiment, 4h max, 1 concurrent). All future GPU runs submit via `slurm_submit -T exp -g 8 -C 32 -t 03:00:00`; run outputs under /data2/h100run/runs (DSV41_RUNS_ROOT). Best golden baseline unchanged: 990.12 mean / 990.88 peak pinned FUSED_P=6 REL=0; best per-op golden 792.39/5.566ms.

### Round 197: slurm exp queue batch; tuning +0.03ms (796.1 tok/s); XL spill root cause found; boundary PDL + nospill queued
- Slurm exp workflow established (slurm_submit -T exp -g 8; one exp job at a time serialized by QOSMaxJobsPerUserLimit; helper /data2/h100run/job_generic.sh + gate_check.py + launch_optPUSH3.sh).
- K1 XSCHED=1 (job66 optPVkbX1): GATE PASS, wait_modes={0:57,1:39,2:127}, target_verify 5.0483 vs 5.0487, steady 5.574 -> neutral, reject.
- K2 XL_DEFER=0 (job67 optPVkbD0): GATE PASS, target_verify 5.0482, steady 5.581 -> neutral, reject.
- K3 GROUP_CTAS=132 (job68 optPVkbG132): GATE PASS, wait_modes={0:98,1:34,2:91}, target_verify 5.0666 (+18us), steady 5.605 -> reject, keep 80.
- K4 QSCORE_FUSED=0 (job69 optPVkbQF0): GATE PASS, tps 788.42 -> expected negative control, reject.
- Attention serving tune patch (job70 optPVtune1, patch 05_delta_perop_attn_serving_tune md5 25cc95cf: swa ext off/in-group L0 5->4 L1 5->3, reindex cbal auto, wrapper sync trims): GATE PASS, tps 796.10, steady 5.545ms, target_verify 5.0354 (-13.3us) vs 792.39/5.570/5.0487 -> ACCEPTED candidate (apply to tree after queued jobs drain).
- XL regression root cause (a920 SASS): patch 05's XL hook load_fp8_job(G const&)->xl_task_wait made noinline gemm_fp8_task use G& => nvcc spills whole G struct to local stack (attn0 STACK:1344 200 STL/LDL vs safe STACK:0) -> +1.49ms. Fix patch 10 (md5 f71bbd69) scalar xl_task_wait_p hooks + Hopper metadata pv_hopper() + optional DSV41_PEROP_XL_READER_WAITS=1 (only handoff readers wait). Jobs 77 optPVxf2 (spill fix+XL), 78 optPVxf3 (+reader waits) queued.
- Hybrid boundary PDL patch (a9f60f4f, 01_perop_hybrid_boundary_pdl md5 f245d360 default-off): sink entry trigger after TMEM alloc + M->root wait_pdl=3 prewait-safe GEMM deferral; expected -0.43..0.67ms. Job 76 optPVbp1 queued (gates wait_modes={0:93,2:91,3:39}).
- Reset active/side (aab425f7 patches 01 ad5bf118/02 b2971c93, Python-only, cache rPVm2): expected -30..80us. Jobs 71 optPVrst1 (active), 72 optPVrst2 (active+side) queued; 71 RUNNING.
- MoE v11 (a77e6772 patch 0d85c454, expected 45-48us grid264 vs v10 54.2): job 73 optMOEv11 standalone test queued. Sparse rev9 (a7870be9 patch 55981ac9 combined HEAD, fast2 expected 9-10.4us vs rev8 14.22): job 74 optSA9 worktree standalone queued. Indexer v4 (a1d92251 patch 19132b39, chain reindex 21.4->~16/full_r2 15.7->~14): job 75 optIDX4 worktree standalone queued.
- Draft T5 plugin (abe9435e patch f972f799): expected +5..25us under safe wrapper -> parked, not queued.
- Agents running: 19 concurrent (see list): xl-runtime-fix done, hybrid-boundary done, sparse-v9 done, indexer-v4 done, moe-v11 done, draft-t5 done, nonverify-squeeze done, merged-knobs done, attn-serving-tune done; plus new batch: wait2-nonblocking, intra-attn-prewait, moe-v11-integrate, sparse-rev9-integrate, indexer-v4-integrate, postverify-draft-overlap, host-loop-overlap, l2-weight-prefetch, timeline-gaps, graph-capture-safety, and earlier draft-graph-capture, reset-trim, legacy-moe-trim, index-layer-plans, pdl-tail-trigger, attn-bodies-hot, moe-engram-L0L13, head-overlap, graph-rewrite-opt, fusion-small-kernels.
- Best per-op golden now: tune1 796.10 tok/s / steady 5.545ms (golden exact 354/3b6bf73e/269). Baseline 990.12/990.88 unchanged; target 1000 tok/s <=4.42ms.

### Round 198: combos to 885 tok/s (4.998ms): fh1 852.6 -> rw1 867.5 -> hbp1 885.1; wait2 818; e3 root cause; queue
- optPVfh1 COMBO GATE PASS: reset active+side (nv01/nv02) + hot bodies (cf9a6a56: WPF=1/poll128/skip-dry) + fusion small kernels (056a203b: 223->140 kernels, 265->182 nodes, wait_modes {0:54,1:39,2:47}): 852.60 tok/s, steady 5.176ms, target_verify 4.6717ms (from 792.39/5.570). 13:03.
- optPVfhm1 (+legacy moe trim 0b057aa0): GATE PASS 845.75/5.226 (+50us wall, +28us verify) -> REJECT; root cause NODRY hc_post_combine/engram_gate dry pass (warm_39 true->false, +31.6us verify +8.6us draft); r2 patch 275203e5 drops NODRY, keeps stamps/TMEM-sync/PDL-wait-once trims, expected +0.2-1.5us/layer (pending test).
- optPVfhh1 (+head-overlap 485d5a86): GATE PASS 850.23/5.196 (+20us wall, +30us verify vs fh1) -> REJECT on fusion combo (head tail fast/head L2PF/qd early net negative here).
- optPVrwf1 (fh1+rw1 planner b854d286 on fusion 182-node/140-kernel; wait_modes {0:7,1:39,2:94}, removed=180 added=183 normal=9 qd_rewired): GATE PASS 867.53/5.091ms, target_verify 4.5826 (-0.089ms).
- optPVhbp1 (fh1+boundary PDL merged 02_boundary_pdl_on_hbf 589f295e; env HYBRID_BOUNDARY_PDL=1): GATE PASS 885.07 tok/s / steady 4.998ms, target_verify 4.4806 (-0.191ms) -> BEST per-op golden. wait_modes {0:54,2:47,3:39} expected.
- optPVw2b (wait2-nonblocking f138f46f on base, env DSV41_PEROP_W2_NONBLOCK=1): GATE PASS 818.21/5.391ms, target_verify 4.8447 (-0.204ms) -> protocol works; fusion+rw1 rebase in progress (94 wait2 edges).
- optPVlpf1 (fh1+L2PF rebase a2ddfbc5, env DSV41_PEROP_L2PF=1): GATE PASS 851.06/5.166ms, verify 4.6564 (-15us) -> small +10us wall; job 95 lpf2 adds L2PF_MOE=1.
- optPVxf3 (XL nospill patch 10 + reader waits) base: GATE PASS 821.99/5.362ms verify 4.8227 (xf2 816.83/5.394); fusion conflict unresolved.
- optPVmp1 (fh1+rw1+maps-ptr c9fcaede?) first maps patch failed nvcc static_maps_dirty undefined; fixed c9fcaede (forward decl), job 94 optPVrmp1 running.
- EAGER3 draft-capture: jobs 80/81/90 failed nvcc fewer-slots; root cause: e3 patch altered _ADAPT["pre_ok"] (per-op verify guard) -> rows_tensor/valid_rows variant not built (35 bufs, fusion collapsed attn0 to 1 kernel/16 members -> static_assert). Fixed 01 md5 83902af5 (reset-patched e2e 90fee531) / 02 cd8a6be2 (base 39af4fcd), pre_ok byte-identical. Job 96 optPVrwe1 = fh1+rw1+e3 (cache rFH1) queued; job 97 optPVrbp1 = hbp1+rw1 queued (cache rHBP1).
- nsys optPVnsys (base optPVm2): GPU verify span 4827us, busy 5159, overlays only MoE->attn -9.23us and MoE->head -10.74us; attn->attn +0.18, attn->MoE +0.15. fh1 prediction MoE 2.38ms 51%, attn eff 2.22ms 47%.
- Other agents running: fused-kernel-opt, ext-kernel-schedule, fusion-ext-runs, sparse9-idx4-fh1, head-moe39-pdl, postverify-gpu-opt, draft-gpu-opt, moe-gate-route-opt, host-submit-rebase (delivered 16186b80 marginal 0.03-0.08ms on fh1 no-EAGER3, inert with EAGER3), nsys-fh1-timeline done, wait2 rebase, bp1 merge done, rw1 rebase done, L2PF rebase done.
- Best per-op golden 885.07 tok/s / 4.998ms (optPVhbp1); baseline megakernel 990.12/990.88 pinned FUSED_P=6 REL=0; target 1000 <=4.42ms.

### Round 199: per-op path 885 -> 968 tok/s (4.565ms): wait2 nonblocking + rw1 + hb/bp + sparse9/idx4 + EAGER3
- optPVw2f1 (w2 nonblocking on rw1 hbf bp1, 44221cba, env W2_NONBLOCK=1): GATE PASS 896.01/4.918ms, wait_modes {0:7,2:94,3:39}. optPVrbw1 (rebase w2 on hbf): 928.89/4.752ms. optPVrbh1 (rbw1 + s9i4: sparse rev9 + indexer v4 headers, patches 1cff3229/29974e16/6b409982): 939.87/4.698ms. optPVrbs1 (+ body2 97fb414a): 949.81/4.648ms. optPVrbsh1 (+ hs1 16186b80 host submit): 959.24/4.606ms.
- EAGER3 draft capture: initial jobs 99/102 hang (side-event ordering hole in _eager3_target_reset; per-op reset-active plans disabled under EAGER3; main-stream after-tail fallback needed for entry-trigger stacks); fixed in 83902af5. Job119 optPVrbshe1 (rbsh1+e3u3, DISABLE_EAGER3=0): GATE PASS 968.28/4.565ms; draft host span 0.475 -> 0.005ms; wall GPU-chain bound (verify ~4.11 + post 57 + tail 378 + ch2 ~20 us).
- optPVrbshe1b2l (+ body2 + e3lean 728db5a8, lean after-tail moves STEP_GEN.add+Engram fill to reset side): GATE PASS 970.37/4.546ms.
- Job127 optPVspFast3 (sparse fast3 b0b1a9ca) hung GPU 100% no blocks -> canceled; agent diagnosing SA_PIPE_REUSE/SA_SM_SPLIT2/cluster deferred-arrive incompat.
- Rejections: ext-fuse (job130 888.23/4.971), fused-sched job110 (barrier elision caused golden mismatch job103; fixed GATE PASS but 920.03/4.802), root-pf job132 957.66/4.61 (HBM contention), MoE gate-route job112 951.49, MoE front-pf job125 966.52, maps-ptr job94 825.24, postverify-gpu job108 935.54 / job113 959.60 neutral, draft-gpu-v2 job120 955.73 neutral.

### Round 200: optPVrbshe1l20 974.64 -> optPVrbshe1l20l 975.63 (l20 focus + lean, job 137)
- optPVrbshe1l20 (rbshe1 + l20f 34f5eeb1 + env L20_V5=1 FR2_SEQ=1 FUSED_LISTS=1, cache rL20C): GATE PASS 974.64/4.527ms (job 133). optPVrbshe1l20l (+ e3u3 + e3lean): GATE PASS 975.63/4.527ms (job 137) = best pre-adaptive.
- Job136 optPVrbshe1b2ldf (rbshe1b2l + e3df2 writer-in-tail 84d26a08, cache rB2A): GATE PASS 971.27.
- Job138 optPVmkM (rbshe1b2l + markov prewarm 03 d5902257): GATE PASS 970.74 (neutral vs 970.37). Job139 optPVmkPM (+ draft poll/WPF 04 d43e72e9): GATE PASS 968.75 (negative). Reject both.
- Job134 cnt_shard failed compile FP8_POLL_NS undefined (helper placed before header default define); fixed patch 00500ad3. Job140 optPVcsL20 (l20l + cnt_shard=16, cache rL20CS): GATE PASS but 908.13 tok/s, target_verify 4.752ms (+640us) -> REJECT sharding counters.
- Job135 MoE shard failed compile exchange_offset undefined in device code; fixed by template arg helper (02 md5 f47b50d4). Job141 optPVmtshL20 (l20l + MOE_TP_SHARD=1 + MOE_GATE_SHARD=1, cache rMTL20): GATE PASS 962.93/4.584ms, tv 4.489 (+55us) -> REJECT.
- Job142 optPVl20b2df: body2.patch conflicts with l20f on perop_attn_serving.py (BODY2_FAIL); needs rebase.

### Round 201: GOAL REACHED — adaptive verify tmix5 on l20l: 1024.82 / 1022.92 tok/s, golden exact
- Agent perop-adaptive-verify-port: audit showed rows_tensor/valid_rows already compiled into golden per-op graph (40/40 attn bind buf.17 tensor valid_rows, sparse_attn RT_ROWS=1; 40/40 MoE topk_route RT_ROWS/COPY0); only _adapt_activate per-op guard blocked decision kernel. Patch agents/perop-adaptive-verify-port/patches/01_perop_adapt_verify_on_rbshe1b2l.patch md5 e63b174f01243873b46f8399f873c79a (Python-only, e2e_decode.py base 03510943 -> d1f41d45): env DSV41_PEROP_ADAPT_VERIFY=1 lifts guard (with binding sanity check 80/80 modules), adds tmix5 to _adapt_read_decision fast path; scorer+decision overlapped on side stream after Markov in preverify tail; draft stays fixed T=5.
- Job143 optPVl20a (job_rbshe1l20l stack + /tmp/adapt.patch, env + DSV41_PEROP_ADAPT_VERIFY=1, cache rL20C reused, launch_optPUSH3.sh already sets ADAPT_VERIFY/RUNTIME_ROWS/POLICY=tmix5/OVERLAP=1/SA_IDLE_EXIT=1): GATE PASS emitted=354 md5=3b6bf73ef631ee7baffbe48d536d6ae7 acc=269 blocks=80 CLEAN, tps 1024.82, steady_med 4.3608ms (mean 4.289), tv_med 4.2604, draft 0.0051. Log: [adapt-t] ENABLED (runtime rows, policy tmix5), 80/80 modules bind rows_dev valid_rows (40/40 MoE), scorer+decision side stream overlap.
- Job144 optPVl20a2 repeat: GATE PASS 1022.92 tok/s, steady_med 4.3804 (mean 4.2963), tv_med 4.2758. Confirmed >1000 tok/s with accuracy unchanged (beats old megakernel 990.12 by ~3.4%).
- Target >=1000 tok/s / <=4.42ms steady with golden exact achieved. Final accepted stack: rbsh1 (nv01/nv02/hb1/fuse1/bphbf/grw1/w2rbp/s9i4rbw/rev9 header/idx-v4 headers/hs1) + l20f + e3u3 + e3lean + adapt, env + DSV41_PEROP_ADAPT_VERIFY=1, cache rL20C.
- Pending/further: agent deliverables launch-trim combined 1d486dd3 (moe sched v2 + indexer v5 + launch trim E3, expected 10-32us, fresh cache), head/postverify l20l patch c85017e8 (EARLY_HX/FP4/XPF, expected -4..22us); agents running e3-tail-shrink, boundary-overlap-v3, focus-v2, sparse-v10; next lever phase-2 idle-task masking for non-sparse per-op tasks under runtime rows.

### Round 202: 1024 -> 1039 tok/s: tail trim, integrated v3 stack, wait2 root-reset hang fix; hang root cause + watcher
- Job 181 optPVsmt_tt (1024 stack + op-attn-small-tasks patch 124236eb, env DSV41_PEROP_TAIL_TRIM=1 only): GATE PASS 1034.22 tok/s, steady mean 4.2501ms (vs 1024.5/4.289); drop per-CTA tail __threadfence/__syncthreads etc. Job 182 all-on (TT+SU_NOCNT+HC_DIRECT+HC_NOSMEM) hung at block 32; rootcause agent safe delta (ae4e4b75/8e257774) restores fences under combo knobs.
- Other 1024-stack arms rejected neutral/negative: ptx gate_combo 1024.91/pub_single 1023.25/tr_partok_poll64 1018.97; mem3 hc_mix direct shard 1025.02; focus-v2 root 1024.28/trig 1016.9/alltrig 995/reindex 1021.4; bundle1 launch-trim/moe-sched/idx-v5 neutral~neg; head FP4 1027.58/1025.76/1025.65 vs 1025.02 (~-4us); side-ch2 1025.33 vs 1024.11; draft-tail p12 1025.40; sparse rev10b f3qsync 1022.89/f3q 1020.14/fast2 1023.20; idxV6 1024.77; moert R1 1024.16/P 1017.78/B 1014.72; hop-fusion idx4 1023.9/setrig 1022.4; body2 b2 1021.84; rowmask clean base 1025.56; optAG gcnt hung at eager layer step (patch bug).
- Best-stack-v3 integration (agents/perop-best-stack-v3, patches 00..06: safe smalltasks TT + rowmask clean b04be9e1 + headq c85017e8 + side-ch2 267640c4 + hang-guard 90d5f4c5 + draft-tail markov pdl 2df7fb9c + split mk3 263e89ab; job_v3_arms.sh): optV3_all GATE PASS 1036.03 tok/s steady mean 4.2424; repeats 1036.92/4.2388, 1035.07/4.2464. tt_rm_fp4 1034.08/4.2504.
- Hang investigation (7 agents): cache/build race ruled out (all .so valid/flock/same-key .text identical; job 186 tr_partok actually completed profile blocks 8..31 at 1021.14 then hung at block 32 after DecodeProfile.finish sync when host submissions speed up); rowmask patch ruled out (default-off byte-identical). Top root cause H1 from wait2-audit/host-spin-audit/adapt-rows: perop_w2_gate reset by sink blockIdx.x==0 races late gate-wait CTA -> gate 0 != want gen+1 infinite spin; single rank spin propagates across 8 ranks. Fix patch 8048240b (last-CTA atomic reset: 3x GATE PASS but 1013 tok/s, -45us due to atomic contention) + 02 2fd1f0fd root-entry reset (zero atomics, root block0 thread0 resets before barrier/trigger; default root): 3x GATE PASS 1027/1027/1026.8 + root+wd 3x 1021-1023, 6/6 no hang. E3 safety patch ede1154b (head waits ch1 event, ch2 eager not captured; default-safe): optE3fix 1024.52/fixch2 1023.99/fixhd 1023.91 PASS neutral. Rootcause guards patch 90d5f4c5 (post_after_draft etc; optHG7 1021.07 PASS).
- Best-stack-v4 (agents/perop-best-stack-v4, patches 11 ef32a88d wait2 root merged into v3 serving + 12 e7816f81 E3 safety on core; job_v4_arms.sh): optV4_w2root GATE PASS **1039.29 tok/s** steady mean 4.2291ms (new best); x4 repeats r1 1039.08, r2 1038.27, r3 1037.94, r4 1039.04 all GATE PASS golden exact (354/3b6bf73ef631ee7baffbe48d536d6ae7/269/CLEAN), 5/5 no hang (+6 wait2-root single = 11/11). optV4_w2e3 (+E3 safety) 1037.49/4.2369; optV4_w2wd (root+watchdog) 1036.62/4.2400.
- Final accepted best for now: v4 w2root stack (clean base + 15 std patches + v3 core 00..06 + v4 11), env job_v4_arms.sh arm all_w2root: 1039.29 tok/s steady mean 4.2291ms golden exact. Remote tree restored clean base (e2e 39af4fcd, serving 3afdd152, act_quant 933503bc), queue empty, watcher stopped per user request (pause speed optimization).
- Infrastructure: watcher.sh at /data2/h100run/watch/ (auto hang detect pre/post-profile, scancel+restore snapshot clean_base_snap.tar.gz+retry max2, queue auto-submit); hang-watchdog agent deliverables (job_hang_watchdog.sh, gdb/faulthandler evidence); mirage/pp_inference dependency analysis: pp_inference repo empty (private, created 2026-12-31); stack 89 files 90,020 LOC (A headers 62/42,359, B generator 8/14,285, C orchestration 19/33,376); 16 distinct .so ~27MB link only libcuda; runtime no mirage calls after startup but package import pulls z3/core.so/graphviz; extraction recommended (i) vendor subset ~1-3wks + graph-IR shim/prebuilt core.so, (ii) precompiled .so + thin descriptor runtime 3-7d loader / 2-4wks detach decode; hardware must be separated per arch backend; prefill + scheduler still missing (current stack decode-only B=1 fixed T=6/5; prefill comes from external SGLang dump; need prefiller + continuous batching/KV manager for full inference/AA-style e2e output speed).
