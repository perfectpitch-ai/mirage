# Goal: H100 bring-up of ds41_mega_h100 e2e_decode (DSpark draft + verify megakernel)

## Target
On `xgwl-gpuserver` (8x H100 96GB, sm_90, CUDA 12.9, driver 580.196.07, TP8),
make `demo/deepseek_v4_1_sglang/e2e_decode.py` run the **speculative-decoding path**
(DSpark drafter + batched verify, T=6, 40 layers, checkpoint
`/data/models/DeepSeek-V4.1-Flash-1017`, run through the static megakernel) end-to-end
on the `ds41_mega_h100` branch, and pass the correctness gate against
`golden_refs_20261216`.

## Phase 1 (this goal): correct end-to-end run
1. Build the static layers for sm_90a (replace sm_103-only tcgen05/TMEM/MXFP4 paths
   with Hopper equivalents: WGMMA/register accumulators, FP8/BF16 dequant of e2m1
   weights, etc.) — no B300-only instructions in the generated kernels.
2. Launch: 8 ranks, T=6 spec path (`DSV41_E2E_SPEC`, `DSV41_E2E_DRAFT`,
   `DSV41_E2E_SPEC_DSPARK`, `DSV41_E2E_GEN`, ...), inputs from `golden_refs_20261216/r0v5`.
3. Correctness gate: spec output IDs equal the serial golden prefix
   (`serial_output_ids.json`), per-block trace matches `spec_blocks.json`
   (anchor_pos / draft_tokens / target_predict / correct_drafts / bonus_token / accept_len),
   and layer/dump comparisons use an agreed numeric tolerance (bit-exact is not
   expected across tcgen05 vs WGMMA).

## Phase 2 (after Phase 1 passes): performance
- Baseline then optimize toward the H100 bandwidth roof (weights ~38.4 GB/rank,
  measured ~2.39 TB/s/rank => ~16 ms/block floor, ~250-300 tok/s ceiling at ~4.2 tok/block).

## Environment (already set up)
- venv: `~/venvs/ds41` (python 3.12, torch 2.15+cu132, triton, z3, transformers, safetensors)
- mirage editable install built (Rust + C++ + cython); `deps/cutlass` -> local FlashMLA cutlass 4.3;
  `deps/json` -> system nlohmann; `CMakeLists.txt` arch narrowed to 90.
- model: `/data/models/DeepSeek-V4.1-Flash-1017` (510.3 GB, 90 files, sha256 verified)
  symlinked at `~/mirage/models/DeepSeek-V4.1-Flash-1017`.
- golden refs: `~/mirage/golden_refs_20261216` (9.0 GB, 14796 files, verified).
- disks: /data and /data2 are 3.5T NVMe (ext4, in fstab); / has ~267G free.

## 2026-12-18 perf_spec_v2 (GRAPH=1 + PDL=2 + 全 gate, 无审计, SPEC=16 WARM=4)
- run: /home/zhiyuan.xu/h100run/runs/e2e40_perf_spec_v2.k7Y7gQ (log perf_spec_v2.log)
- 16 blocks emitted 52 tokens；steady 15 blocks: 51 tok / 200.2 ms = 254.7 tok/s
- 稳态 block launch 12.0-12.3 ms（个别 15.3-16.4 ms），commit 0.0 ms
- 对照: 40 层 eager GRAPH=0 优化前 30.19 ms -> 优化后 7.77 ms (3.9x); MoE 单层 demo 4978.7 -> 568.4 us (8.8x)

## 2026-12-18 draft optimization round 1 (after profiling)
Baseline (SPEC=48 WARM=4, full gate): launch 13.54 ms avg; host profile 24 blocks 106 tok 325.2 tok/s (steady wall 13.23 ms mean, median 13.30)
Nsys baseline breakdown (per block after verify ~12.0-12.3 ms): reset fill 118+5.6+12.1 us; proj_split 104 us; commit/tables ~12 us; 3x KV writer 3x18 us; head 8 us; 6 draft stages 772 us (attn 83/194/194? actually attn 83,194? -> attn0 83, moe0 181, attn1 194, moe1 177, attn2 194, moe2 262 in nsys incl overlap; true stage durations attn 77-82u, moe 150/150/233u); markov 5xmk_tile_fused 327 us; helpers 23 us; after-tail/barriers ~30 us; host/launch gap ~108 us nsys.
Round 1 deployed:
- preverify_fused.py mk_tile_fused_bf16 (bit-exact bf16 exact-order kernel) + L2 ping-pong (DSV41_SPEC_MARKOV_BF16=1 PINGPONG=1); microbench: 354 -> 168 us non-graph; in e2e nsys: 327 -> 160 us (44+29x4).
- proj_fp8.cu unroll-4 software pipeline (bit-identical to old kernel; isolated n=4 82.7->78.0us, n=2 76.1->53.5us).
- e2e_decode.py precapture post-verify graphs n=1..6 (DSV41_PRECAPTURE_POSTVERIFY=1; restored 73 tensors audit ok; removes 6.7ms hitches); skip-wait_draft (DSV41_SPEC_SKIP_DRAFT_WAIT=1; nsys gap tail->verify 108->3.6us); post-timing.
- target_commit_gpu.py persistent reset fill (DSV41_RESET_FILL_GRID) -- TESTED NEGATIVE at grid 528: fill 118->173.5us, proj contended 214us; keep default 0.
- wait-merge (DSV41_POST_SIDE_LATE_WAIT_MERGE) -- NEGATIVE with grid 528; keep default 0.
Round 1 results:
- opt_markov (markov bf16+pp + precapture): spec_blocks 48/48 identical, 228 tokens identical; launch avg 13.54 -> 12.09 ms; host profile 325.2 -> 337.7 tok/s (24 blocks); steady wall 13.23 -> 13.01 ms.
- opt2 (+reset grid 528 + skip-wait + wait-merge): token/blocks identical; steady 13.01 ms (same; reset grid negative offset).
- opt2 nsys: markov 160us; tail start 401us after verify (worse than baseline 345 due to reset grid/wait-merge); stages 401->1183.9 = 783us; markov 1183.9->1345.1=161us; helpers 23us; after-tail 30us; gap 3.6us.
Round 1b (deployed, building): sparse_attn DRAFT_TAIL=5 specialization, fused oa_q for draft_full_context, head_demo fp8 arg + DSV41_DRAFT_HEAD_FP8 (draft-only), dsv41_static_layer timing helper, draft_small_grid KvWriterStage 2-line fix. Fresh cache static_cache_draftwins; run opt3 with SMALL_GRID=1 HEAD_SEND=132.

## 2026-12-18 round 2-3 (verify + draft engine)
- opt4: HOP_WPACK-ready stuff: markov bf16+pingpong 327->160us; proj_fp8 unroll-4 + WS (bit-exact); reset trim+active-set (270->132MB) + WAIT_LATE; tail_fused; precapture n=1..6; skip-wait 108->3.6us; small-grid; sparse DRAFT_TAIL=5; fused oa_q; head FP8 draft-only (48/48 identical, 12.87ms)
- long80 non-audit: 354 tokens exact golden match; reset active check parity 80 blocks ok.
- QIC (DSV41_STATIC_QUANT_IN_COMBINE=1 + DRAFT_QIC=1): 48/48 identical but slower 12.87->13.05ms (negative, keep off).
- hop_moe_wpack (verify-roofline): PRMT sign + fragment-packed 8KB routed pieces; runtime.cuh/moe weights; opt5: steady 10.87ms, 404 tok/s (+18% vs headfp8), 48/48 spec_blocks identical.
- 4-issuer MoE (verify-moe, warps 1,4,6,3, MT=4 mhalves, 2-warp epilogue; fixed moe_experts.cuh legacy caller mh=0): opt6b steady 8.62ms, 508.8 tok/s (+56.5% vs baseline 325.2), 48/48 spec_blocks identical; strict80_opt6b 80 blocks/480 rows bad 0, all_ranks ok True, emitted 138 prefix golden.
- Negative: markov shard (5-step 324us vs full bf16 165us; cross-rank sync ~40us/step) rejected; persistent reset grid 528 negative; QIC negative.
