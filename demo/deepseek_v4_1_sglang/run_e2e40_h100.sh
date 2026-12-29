#!/bin/bash
# The current chain's 40-layer end-to-end logits on SGLang's own fixture (/tmp/dec_ref2). T=8 because the head node
# (which produces `logits`) only exists in the T=8 build; token 0's arithmetic does not depend on the other 7 rows.
# Two runs of this script answer the replay question bit for bit.
set -uo pipefail
ROOT=/home/zhiyuan.xu/h100run
# Run the tree this script lives in, not a fixed sibling: the two checkouts differ (mirage vs mirage_old).
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=/home/zhiyuan.xu/venvs/ds41/bin
export PATH=$VENV:/usr/local/cuda/bin:$PATH
export DSV41_STATIC_ROOT=/home/zhiyuan.xu/mirage
export PYTHONPATH=$PWD/boot${PYTHONPATH:+:$PYTHONPATH}   # keep a caller-supplied path
if [[ ${DSV41_SA_FLASHMLA_PDL:-0} == 1 ]]; then
  export PYTHONPATH="$PYTHONPATH:$PWD/../../third_party/sgl_nvidia_mega"
fi
# (rebuild 2026-12-09) honour an explicit cache dir: the key does not hash the kernel headers, so a header change
# needs a fresh directory (MIRAGE_STATIC_BUILD_CACHE=/tmp/fresh ...)
export MIRAGE_STATIC_BUILD_CACHE=${MIRAGE_STATIC_BUILD_CACHE:-/home/zhiyuan.xu/h100run/static_cache} MIRAGE_STATIC_JOBS=${JOBS:-4}
# (rebuild 2026-12-10) MULTI-STEP DECODE: FINDINGS 13.ar.248. With DSV41_E2E_GEN>0 a step is correct on the serving
# build (GRAPH=1 NBAR=1 SERVING=1) PLUS one host reset per step (DSV41_E2E_STEP_RESET=1: StaticKernel.reset_state
# queues the counters, the exchange generations and the 0xFF slots before the step's launches; 8.6-9.1 ms a step,
# step 1/2 golden top-5 5/5). Without it the serving build's kernel resets nothing per launch (13.ar.242) and every
# step recomputes the previous one. DSV41_E2E_STEP_RESET=0 falls back to the host-reset build (13.ar.245,
# GRAPH=0 NBAR=0 SERVING=0, 13-14 ms).
if [ -n "${DSV41_E2E_GEN:-}" ] && [ "${DSV41_E2E_GEN}" != "0" ]; then
  : "${DSV41_E2E_STEP_RESET:=1}"; export DSV41_E2E_STEP_RESET
  # DSV41_E2E_GEN_HEAD_HOST=0 (the kernel's head) is the exact one: the host head lands one token off at steps >= 1.
  : "${DSV41_E2E_GEN_HEAD_HOST:=0}"; export DSV41_E2E_GEN_HEAD_HOST
  if [ "${DSV41_E2E_STEP_RESET}" = "0" ]; then
    : "${GRAPH:=0}"; : "${NBAR:=0}"; : "${DSV41_STATIC_SERVING:=0}"; export GRAPH NBAR DSV41_STATIC_SERVING
  fi
fi
export DSV41_E2E_FUSE=${FUSE:-0} DSV41_E2E_GRAPH=${GRAPH:-1} DSV41_E2E_HOP=0
# The baseline plan: two launches a layer, one attention launch carrying the projections and one MoE launch.
# PROJ=0 folds wo_a/wo_b/mhc into the attention launch instead of giving them slots of their own, so the 400
# projection tiles cover sparse_attn inside a single span; XL must then be 0 (cross-layer PDL needs slots).
# Measured paired against the five-launch plan twice, on separate clean nodes: 0.9435 and 0.9443 of its step
# (4113.3 vs 4359.5 us, and 4139.5 vs 4383.6 us), with all 8729 dump files byte-identical each time
# (FINDINGS 13.am.10). PROJ=1 XL=1 restores the five-launch plan.
# The MoE collector merged back into the MoE launch, and the previous layer's tail carrying a programmatic edge
# into this layer's attention, are part of both plans (0.949-0.953 of six launches, FINDINGS 13.ah.4); HOPB=1
# restores the six-launch plan.
export DSV41_MEGA_GRAPH_SLOTS=${GSLOTS:-1} DSV41_MEGA_PROJECTION_SLOTS=${PROJ:-0} DSV41_MEGA_HOP_B_SPLIT=${HOPB:-0}
export DSV41_MEGA_XLAYER_PDL=${XL:-0}
export DSV41_MEGA_FUSE_CHAIN=0 DSV41_SA_MEGA_DSM=0 DSV41_SA_MEGA_NATIVE_KV=${NKV:-1}
export DSV41_MEGA_PARITY_WIP=1 DSV41_GRAPH_PDL=${GPDL:-1}
export DSV41_STATIC_TPB=1 DSV41_E2E_EG_ASYNC=1 STATIC_RING_STAGES_T16=${RING:-4}
export DSV41_STATIC_IS_TCGEN05=0 DSV41_STATIC_EXPERT_W2_SCALE_ONCE=0 DSV41_SA_FLASHMLA_FUSED=0
export STATIC_TOKENS=${STATIC_TOKENS:-6}
export DSV41_E2E_T_ALLOW=1
export EXTRA="${EXTRA:--DSA_SHARED_RING -DKVP_LOC_FROM_POS=0}"
# NBAR (STATIC_NO_START_BARRIER, the serving build): the cross-GPU start barrier is gone; each buffer the start would
# reset has two sets and launch n uses set n % 2, with only a programmatic (PDL) edge between the launches. Measured
# 40 layers, position 31906: mean step 3525.3 us (min 3159.2), against 3920.8 us with the barrier, and every x_out and
# the logits bit-identical to the barrier build (FINDINGS 13.ar.10). The step it gives up is spent on the next one, so
# the mean is the rate and the median is one of the two peaks. NBAR=0 restores the start barrier.
if [ "${NBAR:-0}" != "0" ]; then
  export DSV41_NBAR_FLAG=-DSTATIC_NO_START_BARRIER
  # PDL (programmatic dependent launch) is worth more WITHOUT the start barrier: the launch_dependents at the MoE's
  # residual_add task lets the next kernel be launched while this one drains, and the consumer's prologue -- the only
  # work it has before `griddepcontrol.wait`, 1 us a launch (FINDINGS 13.ar.12) -- overlaps with that drain. Measured
  # 40 layers, position 31906: mean 3451.7 us against 3522.2 us at --pdl 0, every x_out and the logits bit-identical
  # (FINDINGS 13.ar.13). With the start barrier the same flag is 77 us SLOWER (3997.2 against 3920.8, 13.ar.11), so the
  # default follows the barrier: EPDL overrides either way.
  EPDL_DEFAULT=2
else
  export DSV41_NBAR_FLAG=
  EPDL_DEFAULT=0
fi
# NOSYNC (DSV41_E2E_NO_STEP_SYNC=1, default since 13.ar.24): the timed steps are submitted back to back and the
# harness synchronizes once at the end instead of once per step. This is the shape a serving loop has -- it never
# drains between tokens -- and a per-step synchronize adds a host round trip that is not part of the token. Measured
# 40 layers, position 31906: mean 3297.1 us against 3408.3 us with a per-step synchronize, on the same graph and the
# same math (every x_out and the logits bit-identical). The steps still alternate 2910/3630, so the MEDIAN sits on one
# of the two peaks; the mean is the rate. NOSYNC=0 restores the per-step synchronize.
# NXINK (DSV41_EG_NX_INK=1, default since 13.ar.36): the Engram layers' pre-combine + RMSNorm is a task INSIDE the
# MoE megakernel that produces R'' -- the one that already has streams_eg and h_pre in registers -- so the derivation
# costs no launch at all and the graph is the two-launch chain with nothing between the kernels (80 nodes; with
# RBIND below, 79 edges all programmatic, skip_mine=0). That is the invariant this chain is for: one attention launch
# and one MoE launch a layer, and no other node in the graph.
# The logits are unchanged bit for bit (sha256 57d70989706dc2ea, argmax 343, absmax 23.375000), and so is every
# downstream buffer: of the 392 dump files a 2-layer run shares with the fused-kernel build, 384 are identical and the
# 8 that differ are that Engram host's own x_out, which the fused-kernel build leaves at zero because the derivation
# ran in its own kernel (13.ar.36). Measured 40 layers, position 31906, 20 reps, paired: 3241.9 us against 3245.3
# (p10 2864.0 against 2875.3) -- a small win, not a large one, because at 40 layers the two launches this removes were
# already overlapped (13.ar.33); what it buys outright is the invariant and four graph edges.
# NXINK=0 falls back: EGPN=1 is the fused standalone kernel of 13.ar.32, EGPN=0 the 14-17 launch torch chain.
if [ "${NXINK:-1}" != "0" ]; then
  export DSV41_EG_NX_INK=1 DSV41_EG_PN=0
  # RBIND (13.ar.34, default here): bind R'' where the MoE already wrote it instead of copying it into R_EG. With the
  # derivation inside the MoE this removes the last thing in the graph that is not one of our two kernels: **79 edges,
  # all 79 programmatic, skip_mine=0**, against 81 edges with 4 synchronous ones (the two memcpy nodes' in/out). The
  # logits are unchanged bit for bit and the step is 3239.8 against 3241.9 us (p10 2859.1 against 2864.0), so it is
  # promoted for the graph, not for the number. RBIND=0 restores the copy.
  export DSV41_EG_RBIND=${RBIND:-1}
elif [ "${EGPN:-1}" != "0" ]; then
  export DSV41_EG_PN=1
else
  export DSV41_EG_PN=0
fi

if [ "${NOSYNC:-1}" != "0" ]; then
  export DSV41_E2E_NO_STEP_SYNC=1
else
  export DSV41_E2E_NO_STEP_SYNC=0
fi
# XSETS: the exchange region's generations (core.cuh EXCHANGE_SETS, tolerance = XSETS - 1 launches of rank drift).
# 3 is the shipped value; a CUDA graph replay across a step boundary is what the alternation points at (13.ar.14).
export DSV41_XSETS_FLAG=${XSETS:+-DSTATIC_EXCHANGE_SETS=${XSETS}}
# HT (13.ar.61): heads per sparse_attn task, out of TP8's 8 local heads. Four measured mean step 3101.5 us against
# 3239.0 for the default eight, and 0.03816 relative RMS against the SGLang golden logits against 0.04075, so it is
# the default. The reason it wins is that a task below 8 heads makes the window's 2-way split unreachable: the merge
# that split needs costs what the split saves (13.ar.59, NS = 1 measures the same as NS = 2), while splitting by head
# needs no merge at all. Below 8 heads the three FlashMLA/share-ready options are off -- gemm_tile.cuh asserts
# SHARE_READY needs its producer to have more than one task (ACT::z > 1), which one task per head does not have.
# The window traffic then grows as 8 / HT copies of the 74 KB window, which is why 2 and 1 lose 1056 and 941 us
# against 4: the optimum is where the removed merge and the added copies balance.
# DRY (13.ar.64): sparse_attn's dry pass -- the node's first task on an SM runs S .. the tail once on stand-in
# values while its inputs are on their way, to fetch the instructions the real pass runs. What it costs is a whole
# extra pass over the task; what it buys is that pass's instruction fetch, and only when the code is cold. At HT=4 the
# task holds 4 heads instead of 8, so there is half as much real work to pay for that pass -- measured, it is now pure
# overhead: 40 layers mean step 3100.4 with it, 2900.4 without, and the logits are bit-identical either way
# (943186ff19c16d, relRMS 0.03816 against golden), because the dry pass loads and stores nothing real.
SA_DRY=${SA_DRY:-0}
export SA_DRY
# TOPK_SM_EXCL (13.ar.85): indexer_topk holds its own SM for a whole layer (it waits for every indexer_score
# chunk), and the nodes after sparse_attn used to round-robin from SM n, i.e. onto that SM: L20/24/28/32/36 each
# had their last gemm_tile queued behind it, span = topk_end + ~5 us. Keeping those nodes off its SMs measured
# 2791.2 and 2791.5 us mean over two runs against 2899-2902, fast peak 2545 -> 2275, logits relRMS 0.03816 and
# argmax 343/343 unchanged. 1 is the default; 0 restores the round-robin that includes it.
export TOPK_SM_EXCL=${TOPK_SM_EXCL:-1}
# HCP_SMS=min (13.ar.156): hc_post_combine's 4 CTAs on the SM lists that hold the fewest tasks once everything else is
# placed, instead of the round-robin of the nodes after sparse_attn. 40 layers, three paired runs: median 2134.7 ->
# 2067.1 us, mean 2144.9 -> 2077.8. A number pins the first SM list, 0 restores the round-robin.
export HCP_SMS=${HCP_SMS:-min}
HT=${HT:-4}
case "${EXTRA:-}" in *SA_HEAD_TASK*) HTFLAG=;; *) HTFLAG="-DSA_HEAD_TASK=${HT}";; esac
if [ "${HT}" -lt 8 ]; then
  export DSV41_SA_FLASHMLA_FUSED=${DSV41_SA_FLASHMLA_FUSED:-0}
  export DSV41_WOA_SHARE_READY=${DSV41_WOA_SHARE_READY:-0}
  export DSV41_WOB_STAGE_READY=${DSV41_WOB_STAGE_READY:-0}
fi
# SWIGLU_COARSE=5 since 13.ar.637 (was 8, 13.ar.437/440): same tiles, same per-slot order, only the
# claim granularity; -20.6% verify GPU time and bit-identical records.
SWIGLU_COARSE=${SWIGLU_COARSE:-5}
case "${EXTRA:-}" in *STATIC_SWIGLU_*) SWGLU_FLAG=;; *) SWGLU_FLAG="-DSTATIC_SWIGLU_COARSE=${SWIGLU_COARSE}";; esac
export DSV41_STATIC_FLAGS="-DSTATIC_RING_STAGES_T16=${RING:-4} ${HTFLAG} ${SWGLU_FLAG} ${DSV41_NBAR_FLAG} ${DSV41_XSETS_FLAG} ${EXTRA:-}"
export DSV41_E2E_TEARDOWN_S=30 DSV41_HEAD_FP8=${DSV41_HEAD_FP8:-0} DSV41_HEAD_FP8_REFINE=${DSV41_HEAD_FP8_REFINE:-0} DSV41_MOE_XQ_Y=1
# SMS: the SMs left out of the attention-side plan. 0 gives the attention launch all 148 CTAs; SMS=28 restores the
# 120-CTA plan, which a cluster-8 slot needs to stay inside the device's 15 resident clusters.
# The attention slot no longer needs a cluster: with cluster widths 1 the launch is 148 independent CTAs and the
# 40-layer step measures 3965.9 us median (FINDINGS 13.ar.7), against 4070.9 us at 120 CTAs and cluster 8.
# The three cluster widths are separate flags, so CLUSTER=1 restores the cluster-8 arrangement for comparison.
export STATIC_FREE_SMS_ATTN=${SMS:-${STATIC_FREE_SMS_ATTN:-0}} STATIC_FREE_SMS_MOE=${STATIC_FREE_SMS_MOE:-0}
export DSV41_WOA_CLUSTER=${CLUSTER:-0} DSV41_WOB_CLUSTER=${CLUSTER:-0} DSV41_ATTN_HCP_CLUSTER=${CLUSTER:-0}
export DSV41_MEGA_PV_MODE=${PV:-warp}
export DSV41_WOA_LEGACY_O_ROUND=${WOA:-1} DSV41_MOE_MEGA_SWIGLU=${SWIGLU:-1}
# Mega's MoE arithmetic is the default: MEGA_SWIGLU (FP32 routed epilogue, limit clamps, ex2/rcp
# sigmoid, mega_swiglu_scale) and MEGA_FINALIZE (BF16-narrow each half, then add). Both move values,
# so leaving them off means the chain is not running Mega's MoE. SWIGLU=0 / FINALIZE=0 are diagnosis.
export DSV41_MOE_MEGA_FINALIZE=${FINALIZE:-1} DSV41_MEGA_MOE_FP32_MAILBOX=${FP32MB:-1}
# gemm2_pipe: Mega's W2 consumer, on by default under parity (see e2e_decode.py). GEMM2PIPE=0 opts out.
export DSV41_MOE_MEGA_GEMM2_PIPE=${GEMM2PIPE:-1}
# SIGOFF=1 turns the fingerprint off. It is 378 tensor sums after every step, between the timed intervals, and it
# costs 48 us of the mean step (3403.1 against 3451.7, FINDINGS 13.ar.16), so the default is off and SIGOFF=0 turns it
# back on. The correctness gate is the dump: every run writes the 80 x_out files and logits.bin, and cmp_logits_final.py
# compares them against the golden step, which is what a fingerprint was a cheaper version of.
if [ "${SIGOFF:-1}" = "0" ]; then export DSV41_E2E_SIG=1; else export DSV41_E2E_SIG=0; fi
# The graph tensors by name: the only handles that keep a buffer's own dtype, and the only ones that are still
# valid at the end of the run (a module slot is reused by the next writer). NODES=<dir> turns it on.
if [ -n "${NODES:-}" ]; then export DSV41_E2E_DUMP_NODES="$NODES"; fi
# POS: the decode position; a fixture built from a different row has its own seq_lens (27992 for the
# r0v2 golden), and the harness refuses a --pos that disagrees with the dump.
# INPUTS: the prefill dump to run on (default /tmp/dec_ref2). Missing -> no --inputs-dir at all, and the
# chain runs on the demos own random fill: a compile/run smoke test, NOT the correctness gate.
_IND=${INPUTS:-/home/zhiyuan.xu/mirage/golden_refs_20261216/r0v5}
_IND_ARG=()
[ -d "$_IND" ] && _IND_ARG=(--inputs-dir "$_IND")
[ -d "$_IND" ] || echo "run_e2e40: no fixture at $_IND (INPUTS=/tmp/dec_ref2 default); running on random inputs" >&2
RUNS_ROOT=${DSV41_RUNS_ROOT:-$ROOT/runs}
OUT=$(mktemp -d "$RUNS_ROOT/e2e40_${TAG:-a}.XXXXXX")
printf 'e2e40%s: %s\n' "${TAG:-a}" "$OUT"
timeout -k 30s 3000s ${WRAP_CMD:-} "$VENV/torchrun" --nnodes=1 --nproc_per_node=8 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
  e2e_decode.py ${SPANS:+--spans} ${E2E_ARGS:---token 201} --data ${DATA:-/home/zhiyuan.xu/mirage/golden_refs_20261216/golden_bench32k.jsonl} --checkpoint "$ROOT/models/DeepSeek-V4.1-Flash-1017" --row 0 --pos ${POS:-31906} --layers ${LAYERS:-40} \
  ${_IND_ARG[@]+"${_IND_ARG[@]}"} --reps ${REPS:-1} --warmup ${WARMUP:-0} --pdl ${EPDL:-$EPDL_DEFAULT} --flush-l2-mb ${FLUSH:-0} --out "$OUT" --dump "$OUT/dump" \
  > "$OUT/run.log" 2>&1
rc=$?
printf 'rc=%d\n' "$rc"
grep -hE "decode token|median step|validation|requires|Traceback|SystemExit|dumped|sig|finite" "$OUT/run.log" | tail -8
exit "$rc"
