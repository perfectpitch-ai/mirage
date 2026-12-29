"""One whole-model decode step of DeepSeek-V4.1-Flash, 40 layers, TP=8, measured without SGLang.

This chains the same static layers the serving hook uses (dsv41_static_layer.StaticAttn / StaticMoE), one rank per
GPU (as the hook runs them), so the all-reduce is in the kernels (sum_store over each rank's exchange region) and
nothing of SGLang is imported. A step is 40 attention launches + 40 MoE launches, the last MoE also computing the
LM head: the time between the first launch and the last one is a real end-to-end TPOT (per-launch gaps included),
not a sum of separately measured layers.

What is real and what is not
  real      the 40 layer kernels (plans, weights, all-reduce, mHC, the head), the launch sequence, the
            dependencies between the layers, the KV caches at the prompt's position (~32K rows read)
  stand-in  x: the prompt's last token through the checkpoint's embedding table (the routers see a real row);
            the KV caches: filled the way the layer demos fill them (random valid encodings, no NaN), since no
            prefill runs here; Engram (L1, L14) is off (its kv is written by the attention kernel, its lookup
            needs SGLang's tables): worth about 2 x 9 us of the step, see _dsv41_bs1_findings.md

The prompts are bench32k's (data/long-code-arena/bench32k/*.jsonl), so the position is a real 32K ISL.

  torchrun --nproc_per_node=8 e2e_decode.py --checkpoint DIR --row 0 --reps 20
  DSV41_E2E_LAYERS=2 torchrun --nproc_per_node=8 e2e_decode.py --checkpoint DIR   # a 2-layer smoke test
"""
import argparse
import glob
import json
import math
import os
import ctypes
import sys
import time

# DSV41_FAST_EARLY_DRAFT / DSV41_FAST_POST_REPLAY / DSV41_HOST_LOOP_TRIM: optional raw
# cuGraphLaunch / stream-event helpers (host_fast_launch.py); default off, every call
# falls back to the exact PyTorch statement it replaces.
try:
    import host_fast_launch as _HFL
except Exception:
    _HFL = None

# Private W2 publication prototype: only the audited normal step entry owns
# reset/replay ordering. Reject bypass modes before any CUDA import/init.
_MOE_READY_SEND = os.environ.get("DSV41_STATIC_MOE_READY_SEND", "0") == "1"
if _MOE_READY_SEND:
    if os.environ.get("DSV41_E2E_STEP_RESET", "0") != "1":
        raise ValueError("MoE ready-send requires STEP_RESET=1; mode0/2 are not qualified")
    _ready_bypass = ("DSV41_E2E_EXTRA_REPLAYS", "DSV41_TT_PREROLL", "DSV41_E2E_PIN_EACH",
                     "DSV41_E2E_RECAPTURE_EACH", "DSV41_SHARE_MODULES", "DSV41_E2E_FUSE",
                     "DSV41_E2E_GRAPH_RESET", "DSV41_E2E_STEP_GEN_PIN", "DSV41_E2E_GEN_PIN")
    if any(os.environ.get(k, "0") != "0" for k in _ready_bypass):
        raise ValueError("MoE ready-send forbids extra/direct replay, recapture, shared modules and fused builds")

# DSV41_HOST_CPU_PIN (default off, "1" enables): pin each rank's host process to its own physical
# core (both SMT siblings of one core on the NUMA node the process starts on).  The measured decode
# block is gated by the slowest rank's host loop (the exposed ~48 us early_draft gap): in ~1/3 of
# un-pinned runs two rank processes land on SMT siblings of the same Xeon physical core and their
# pure-Python host spans double (~5 us -> ~9 us draft_forward_including_refill), adding ~+40 us/block
# to every rank (measured in optFUSEDb / optREL1b).  Pinning distinct physical cores removes the
# cross-rank SMT sharing.  Runs before the NUMA policy block so set_mempolicy still picks the pinned
# core's node.  Nothing here touches arithmetic or the device chain; default off is a no-op.
_host_pin = os.environ.get("DSV41_HOST_CPU_PIN", "0").strip().lower()
if _host_pin not in ("", "0", "off") and hasattr(os, "sched_setaffinity") and os.path.exists("/sys/devices/system/cpu"):
    try:
        _hp_libc = ctypes.CDLL(None)
        _hp_cpu = int(_hp_libc.sched_getcpu())
        _hp_node = None
        for _hp_n in sorted(x for x in os.listdir("/sys/devices/system/node") if x.startswith("node")):
            _hp_list = open("/sys/devices/system/node/%s/cpulist" % _hp_n).read().strip()
            _hp_cpus = set()
            for _hp_r in _hp_list.split(","):
                _hp_r = _hp_r.strip()
                if not _hp_r:
                    continue
                if "-" in _hp_r:
                    _hp_a, _hp_b = _hp_r.split("-")
                    _hp_cpus.update(range(int(_hp_a), int(_hp_b) + 1))
                else:
                    _hp_cpus.add(int(_hp_r))
            if _hp_cpu in _hp_cpus:
                _hp_node = _hp_n
                break
        if _hp_node is None:
            raise RuntimeError("NUMA node of cpu %d not found" % _hp_cpu)
        _hp_allowed = set(os.sched_getaffinity(0))
        _hp_cores = []
        _hp_seen = set()
        for _hp_c in sorted(_hp_cpus):
            if _hp_c not in _hp_allowed:
                continue
            _hp_top = "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % _hp_c
            _hp_sib = set()
            for _hp_r in open(_hp_top).read().strip().split(","):
                _hp_r = _hp_r.strip()
                if not _hp_r:
                    continue
                if "-" in _hp_r:
                    _hp_a, _hp_b = _hp_r.split("-")
                    _hp_sib.update(range(int(_hp_a), int(_hp_b) + 1))
                else:
                    _hp_sib.add(int(_hp_r))
            _hp_sib &= _hp_allowed
            _hp_key = tuple(sorted(_hp_sib))
            if _hp_key and _hp_key not in _hp_seen:
                _hp_seen.add(_hp_key)
                _hp_cores.append(_hp_key)
        _hp_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        _hp_pick = _hp_cores[_hp_rank % len(_hp_cores)] if _hp_cores else ()
        if _hp_pick:
            os.sched_setaffinity(0, set(_hp_pick))
            print("[host-cpu-pin] rank %d pinned to cpu(s) %s (node %s, %d cores; was cpu %d)"
                  % (_hp_rank, ",".join(str(c) for c in _hp_pick), _hp_node, len(_hp_cores), _hp_cpu), flush=True)
    except Exception as _hp_e:
        print("[host-cpu-pin] WARNING pin failed: %s" % (_hp_e,), flush=True)

# Automatic NUMA balancing (kernel.numa_balancing is 1 on this host) marks this process's pages and moves
# them while the decode loop runs. On this machine that cost one rank's host thread 12-15 ms about once
# every 16 blocks (FINDINGS 13.ar.546). An explicit memory policy keeps the balancer out of the process.
# Default: prefer the NUMA node this rank starts on, other nodes stay allowed. It is set before any other
# thread exists, so every thread of the rank inherits it. Nothing here touches arithmetic.
#   DSV41_NUMA_POLICY=preferred (default) | bind (that node only) | 0 (off)
_NUMA_POLICY_MODES = {"preferred": 1, "bind": 2}          # MPOL_PREFERRED, MPOL_BIND
_np_mode = os.environ.get("DSV41_NUMA_POLICY", "preferred")
if _np_mode not in ("", "0", "off") and os.path.exists("/sys/devices/system/node/node1"):
    _np_libc = ctypes.CDLL(None, use_errno=True)
    try:
        _np_cpu = _np_libc.sched_getcpu()
        _np_node = next(int(x[4:]) for x in os.listdir("/sys/devices/system/node") if x.startswith("node")
                        and ("cpu%d" % _np_cpu) in os.listdir("/sys/devices/system/node/" + x))
    except (OSError, StopIteration, ValueError, AttributeError):
        _np_node = 0
    _np_libc.syscall.restype = ctypes.c_long
    _np_libc.syscall.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
    _np_mask = (ctypes.c_ulong * 1)(1 << _np_node)
    ctypes.set_errno(0)
    _np_rc = _np_libc.syscall(238, _NUMA_POLICY_MODES[_np_mode], _np_mask, 64, 0)     # __NR_set_mempolicy
    if _np_rc != 0:      # not fatal: the loop still runs, only without the protection measured in 13.ar.546
        print("[numa-policy] WARNING set_mempolicy(%s, node %d) failed with errno %d" % (_np_mode, _np_node, ctypes.get_errno()), flush=True)
    else:
        print("[numa-policy] set_mempolicy(%s, node %d) rc %d" % (_np_mode, _np_node, _np_rc), flush=True)

# Diagnostic (FINDINGS 13.ar.549), default off: with the timing build (DSV41_STATIC_TIMING=1) write the
# per-task timestamps of the attention kernel and the MoE kernel of these layers after the listed blocks.
_STAMP_BLOCKS = {int(x) for x in os.environ.get("DSV41_VERIFY_STAMP_DUMP", "").split(",") if x.strip().isdigit()}
_STAMP_LAYERS = [int(x) for x in os.environ.get("DSV41_VERIFY_STAMP_LAYERS", "2,3,20").split(",") if x.strip().isdigit()]
_STAMP_N = [0]                                            # steps taken by the plain decode step

# Kernel switches of the verify step (FINDINGS 13.ar.569), on by default in this driver; "0" turns each off:
#   DSV41_STATIC_EXPERT_TWO_RANGE  the routed experts' second-stage jobs are spread over all 148 SMs instead of
#                                  piling up on the 74 that have no first-stage work (same arithmetic per job)
#   DSV41_STATIC_IS_TCGEN05        the indexer score of the eight index layers on tensor cores
#   DSV41_STATIC_SA_WINDOW_EARLY   the window split of the sparse attention loads its older rows before its
#                                  wait; a runtime guard in the task keeps the original order for a launch whose
#                                  rows write one of those rows (padded rows, several requests a batch)
#   DSV41_STATIC_INDEXER_ONE_WAVE  on the layers with an indexer the second-wave indexer score tasks run first
#                                  on the SMs that only held the sparse attention task (the order on an SM's task
#                                  list changes; every task, its inputs and its arithmetic stay the same)
#   DSV41_STATIC_EXPERT_STAGE1_SPREAD  the routed experts' first-stage items are taken one each from a shared
#                                  ticket by every CTA that starts on time (only which CTA serves which item changes;
#                                  outputs bit-identical; FINDINGS 13.ar.572)
#   DSV41_SPEC_PREVERIFY_FUSED    the verify-input preparation at the end of the draft graph is a few fused kernels
#                                  instead of about 136 small ones (every value written is the same bits;
#                                  ignored, with a log line, where the draft head graph does not run)
#   DSV41_STATIC_EXPERT_STAGE2_TICKET  the routed experts' second-stage entries are taken in plan order from a
#                                       second shared ticket by each SM when it is ready (only which SM serves
#                                       which entry changes; the outputs are bit-identical)
#   DSV41_STATIC_HC_EPI_EARLY       the hyper-connection combine computes the part of its output that needs no
#                                     other GPU's sum before it waits for the sums (the same operations in the
#                                     same order, only earlier; the outputs are bit-identical)
#   DSV41_STATIC_EXPERT_FRONT_WARP  one warp constructs the route record while the issuer transfers input
#                                    scales; the first expert load follows the publishing barrier without
#                                    the old CTA-wide table-build joins (same arithmetic and output bits)
# Set before any kernel is built (FINDINGS 13.ar.569-584).
for _name in ("DSV41_STATIC_EXPERT_TWO_RANGE", "DSV41_STATIC_IS_TCGEN05", "DSV41_STATIC_SA_WINDOW_EARLY",
              "DSV41_STATIC_INDEXER_ONE_WAVE", "DSV41_STATIC_EXPERT_STAGE1_SPREAD",
              "DSV41_SPEC_PREVERIFY_FUSED",
              "DSV41_STATIC_EXPERT_STAGE2_TICKET",
              "DSV41_STATIC_HC_EPI_EARLY",
              "DSV41_STATIC_EXPERT_FRONT_WARP"):
    os.environ.setdefault(_name, "1")
#   DSV41_STATIC_SA_TAIL_WARM     the sparse attention's split tail (its poll of the other splits' partials, the merge
#                                  chain and the quantization) runs once before the kv wait, so the real pass finds its
#                                  instructions warm (the same function, the same arithmetic; only instructions are
#                                  fetched early; the outputs are bit-identical)
#   DSV41_STATIC_SA_NEWROW_EARLY  the window split loads its own row as soon as the kv wait behind its rounds has passed
#                                  and no longer re-reads the kv counters (the same bytes after the same wait)
# These two are compile-time defines of the kernel header: they are added to DSV41_STATIC_FLAGS here, before any kernel
# is built, unless the flag is already there (an explicit -DDSV41_SA_...=0 in the flags wins).
for _name, _flag in (("DSV41_STATIC_SA_TAIL_WARM", "-DDSV41_SA_TAIL_WARM=1"),
                     ("DSV41_STATIC_SA_NEWROW_EARLY", "-DDSV41_SA_NEWROW_EARLY=1")):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

#   DSV41_STATIC_IT_TOPK_FAST    the indexer top-k task (indexer_topk.cuh): dry pass in its wait (the runtime's NODRY
#                                skips it for indexer_topk, so the real pass was cold), 16-byte key fill with loads in
#                                flight and 16-byte select reads (13.ar.610; default on, 0 turns it off). Same keys,
#                                histograms, threshold key and count, position-order compaction.
for _name, _flag in (("DSV41_STATIC_IT_TOPK_FAST", "-DIT_TOPK_FAST=1"),):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

#   DSV41_STATIC_SA_PROLOGUE_FAST  the sparse_attn prologue (sparse_attn.cuh): the T kv_post token counters polled by
#                                  lanes 0..T-1 in parallel, and the non-V4 window rows staged with cp.async into the V4
#                                  staging area (same bytes, scale byte and per-row dequantization; 13.ar.612; default
#                                  on, 0 turns it off). Same counters, memory ordering and arithmetic.
for _name, _flag in (("DSV41_STATIC_SA_PROLOGUE_FAST", "-DSA_PROLOGUE_FAST=1"),):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

#   DSV41_STATIC_FP8_PREFETCH_LATE  gemm_fp8_tile.cuh: the later stages' L2 prefetches issued by the idle epilogue
#                                   warps 2..5 (split 4 ways) instead of the loader warp 0, so the loader does not stall
#                                   on prefetch issue before arming stage 0 (13.ar.615; default 2, 0 turns it off).
#                                   Same boxes, same cache hint, same arithmetic.
for _name, _flag in (("DSV41_STATIC_FP8_PREFETCH_LATE", "-DFP8_PREFETCH_LATE=2"),):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

#   DSV41_STATIC_HCP_FAST_END  hc_post_combine.cuh: the fallback four-task combine publishes its node counter with
#                              red.relaxed instead of red.release (the kernel/PDL boundary orders next-kernel
#                              visibility; driver strips it from the engram/head MoE builds) (13.ar.629; default on,
#                              0 turns it off).
for _name, _flag in (("DSV41_STATIC_HCP_FAST_END", "-DHCP_FAST_END=1"),):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

#   DSV41_STATIC_FP8_ACT_LD32  gemm_fp8_tile.cuh: the fused input quant polls each K part's 8 floats with one
#                              32-byte relaxed vector load instead of two 16-byte loads (13.ar.631; default on,
#                              0 turns it off). Same bytes, same validity test, same values.
for _name, _flag in (("DSV41_STATIC_FP8_ACT_LD32", "-DFP8_ACT_LD32=1"),):
    if os.environ.get(_name, "1") != "0" and _flag not in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + " " + _flag).strip()

import torch
import numpy as _np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("DSV41_STATIC_ROOT", os.path.abspath(os.path.join(HERE, "..", "..")))
os.environ.setdefault("DSV41_STATIC_ROOT", ROOT)
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.append(os.path.join(ROOT, "demo"))

A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
A.add_argument("--checkpoint", required=True)
A.add_argument("--inputs-dir", default=None,
               help="a prefill dump (/tmp/dec_io2): the caches become SGLang's real bytes instead of random fills, and "
                    "Engram's L1/L14 run on the dump's own n-gram rows. Every rank reads its own meta_rank{R}.json")
A.add_argument("--golden", default=None, help="the golden jsonl: its ids[0] is the token the prefill sampled")
A.add_argument("--token", type=int, default=None, help="the decode token to feed (default: golden ids[0], else the prompt's last)")
A.add_argument("--data", default="/opt/dlami/nvme/saboxu/data/long-code-arena/bench32k/*.jsonl")
A.add_argument("--row", type=int, default=0, help="which bench32k row")
A.add_argument("--pos", type=int, default=None, help="the position (default: the row's own prompt_tokens)")
A.add_argument("--layers", type=int, default=int(os.environ.get("DSV41_E2E_LAYERS", "40")), help="the chain's layers")
A.add_argument("--reps", type=int, default=20, help="timed steps")
A.add_argument("--warmup", type=int, default=3)
A.add_argument("--build-only", action="store_true",
               help="build and load the FUSE plan on all ranks, then exit before KV fill and decode")
A.add_argument("--flush-l2-mb", type=int, default=512,
               help="per timed step, read this many MB to cold L2 (0 disables framework-side L2 flush)")
A.add_argument("--out", default="/tmp/e2e_decode")
A.add_argument("--pdl", type=int, default=0)
A.add_argument("--pool-mb", type=float, default=8.0, help="the exchange pool's region size (the largest layer's)")
A.add_argument("--fuse-sublayers", action="store_true",
               help="one kernel a layer instead of two (FINDINGS 12.50): the attention and its MoE in one static "
                    "megakernel, built from the two layers' own graphs and schedules (bit-identical, 40 launches a step)")
A.add_argument("--sync-every", type=int, default=0,
               help="layers between two cross-rank barriers (0: only at the end). Each static layer's sum_store is an "
                    "all-reduce over the exchange regions, so all ranks must be in the same kernel: without a barrier "
                    "the ranks drift apart and the polls deadlock")
A.add_argument("--spans", action="store_true",
               help="after the timed loop, run one more step and report every launch's own span (the kernel's "
                    "start-barrier-to-last-SM-end device time, from its stamps): sum(spans) vs the step time separates "
                    "GPU occupancy from the host's launch gaps")
A.add_argument("--skew", action="store_true",
               help="after the timed loop, run one more step and attribute the inter-launch gap per GPU per launch: the "
                    "kernel's entry stamp (before the TP start barrier) vs g.start_barrier (after it and the resets) vs "
                    "its last SM end. Separates 'the barrier costs a fixed N us' from 'the ranks finish skewed, so the "
                    "barrier waits for the laggard' -- different fixes")
A.add_argument("--task-times", default=None,
               help="after the timed loop, run one more step and write every fused layer's PER-TASK device times (an SM's "
                    "list entry: its start and the next entry's start, globaltimer ns) to this JSON file, with the node "
                    "name of each entry. That is the span's own composition: which SM is the critical path and what the "
                    "tasks on it are -- the input the list rebalancing needs. Needs DSV41_STATIC_TIMING=1 (a profile build)")
A.add_argument("--dump", default=None,
               help="after the first step, write every layer's x_out and streams_out (bf16) and the logits to this "
                    "directory: two runs' dumps must be bit-identical (sync vs async mode proves the fast path, two "
                    "async runs prove repeatability)")
a = A.parse_args()
os.environ.setdefault("STATIC_TOKENS", "1")     # (before dsv41_static_layer is imported: its T is a module constant)
assert a.layers <= 40

import torch.distributed as dist                                          # noqa: E402

RANK = int(os.environ.get("RANK", "0"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
assert WORLD == 8, f"the merge is TP=8: WORLD_SIZE={WORLD}"
torch.cuda.set_device(LOCAL)
dist.init_process_group("nccl", device_id=torch.device("cuda", LOCAL))
GROUP = dist.group.WORLD


_LOG_STATE = {"buf": None}


def log(*msg):
    if RANK == 0:
        _s = "[e2e] " + " ".join(str(m) for m in msg)
        _b = _LOG_STATE["buf"]
        if _b is not None:
            _b.append(_s + "\n")
        else:
            print(_s, flush=True)


rows = []
for pat in a.data.split(","):
    for f in sorted(glob.glob(pat)):
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
if not rows:
    sys.exit(f"no rows in {a.data}")
row = rows[a.row % len(rows)]
# (rebuild 2026-12-09) the tree carries two row schemas: bench32k.jsonl has id/repo/prompt but no
# prompt_tokens, golden_bench32k.jsonl has row/prompt_tokens but no id. Normalise once so either can
# drive the harness; an explicit --pos still wins over the row's own position.
row.setdefault("id", row.get("row", row.get("repo", str(a.row))))
row.setdefault("prompt_tokens", a.pos if a.pos is not None else 0)
pos = a.pos if a.pos is not None else int(row["prompt_tokens"])
log(f"row {a.row % len(rows)}: {str(row['id'])[:90]}")
log(f"prompt_tokens {row['prompt_tokens']} -> decode at position {pos}")

from transformers import AutoTokenizer                                    # noqa: E402
from safetensors import safe_open                                        # noqa: E402
from deepseek_v4_1_sglang import dsv41_static_layer as Lm                # noqa: E402

T, HID, HC = Lm.T, Lm.HID, Lm.HC
MHC = os.environ.get("DSV41_E2E_MHC", "1") != "0"   # 0 is a diagnosis only: the model has hc_mult=4, so no mHC is not the model
# TP synchronization is mailbox-driven in-kernel; timed runs keep host barriers off.
NOSYNC = os.environ.get("DSV41_E2E_NOSYNC", "0") != "0"
# The in-kernel TP barrier is meant to make the host barrier unnecessary. This forces BOTH, on a build that has the
# in-kernel one: clean -> the exchange protocol and the resets are sound and the in-kernel barrier alone is what fails;
# still NaN -> the defect is not the barrier's reach (see FINDINGS 12.42.4).
FORCE_BAR = os.environ.get("DSV41_E2E_FORCE_BARRIER", "0") != "0"
# FULL_SYNC: cudaSynchronize every sublayer too, not just the host barrier. A reuse layer reads its source layer's
# compress_idx, which the PREVIOUS launch writes; only the device-side wait proves that write landed before this
# launch's resets run. Costlier per sublayer (not the timed path), and the correctness check that distinguishes
# "the reset protocol is wrong" from "the launches were allowed to overlap across a producer/consumer pair".
FULL_SYNC = os.environ.get("DSV41_E2E_FULL_SYNC", "0") != "0"
# MASK_FF: diagnosis only -- clear the dump's 0xFF bytes in the e4m3 caches (0xFF is NaN). If the NaN goes away,
# the chain reads those bytes; if not, the NaN is computed (a tiling/reset defect), not carried in with the KV.
MASK_FF = os.environ.get("DSV41_E2E_MASK_FF", "0") != "0"
# CLR_IDX: diagnosis only -- set every layer's compress_idx back to its INITIAL value (-1) before the step, i.e.
# reproduce "the Reuse layer read the producer's list before the producer published it". sparse_attn skips every
# block on -1, so m = -1e30 and sum = 0: P / sum is __fdividef(0, 0), which is arithmetic NaN (0x7fff in bf16).
ZERO_KV = os.environ.get("DSV41_E2E_ZERO_KV", "0") != "0"
CLR_IDX = os.environ.get("DSV41_E2E_CLR_IDX", "0") != "0"
# TRACE: comma-separated attention layers whose buffers are censused immediately before and after their launch
# (GPU idle). A buffer already polluted BEFORE the launch was read wrong; one that becomes polluted after it was
# written wrong. Diagnosis only (it synchronizes, so it is not the timed path).
TRACE = {int(v) for v in os.environ.get("DSV41_E2E_TRACE", "").split(",") if v.strip()}
# PTRS: after building, print every node buffer's device address per layer and flag two names sharing one. A buffer
# that never has 0xFF written to it (reset -1, by_reader 0: o_q) coming back all 0xFF means another buffer's writes
# landed on the same bytes -- an allocation alias, not arithmetic.
PTRS = os.environ.get("DSV41_E2E_PTRS", "0") != "0"
# DSV41_E2E_HOSTT: time the host side of each launch. The GPU idles between kernels by more than the kernels take
# (spans 3067 us of a 9187 us step), so the question is whether the host is the bottleneck at issue time: with
# DSV41_E2E_ASYNC=0 the host also synchronizes after each launch, which alone would make it one.
HOSTT = os.environ.get("DSV41_E2E_HOSTT", "0") != "0"
# DSV41_E2E_PROFILE: cProfile over the timed loop, the top 25 by cumulative time. The host side of an attention launch
# costs 135 us against the MoE's 20 us while its kernel runs 40 us: which callee holds it is a fact to read, not infer.
PROFILE = os.environ.get("DSV41_E2E_PROFILE", "0") != "0"
_HW = {}
# DSV41_E2E_DUMP_LOGITS: write the step's logits next to --out. The serving build (STATIC_RESET_IN_KERNEL) and the
# host-reset build are two spellings of the same arithmetic, so their logits must agree bit for bit: that is the
# correctness check a fix to the reset protocol has to pass.
DUMP_LOGITS = os.environ.get("DSV41_E2E_DUMP_LOGITS", "")
# DSV41_E2E_CHAINDUMP: write every sublayer's x_out and streams_out in full_decode's chain format (bf16 raw, [T, 5120]
# and [T, 20480]), so cmp_band.py / cmp_all.py can judge this chain against the same oracles /tmp/chain_ok was judged
# by. Row 0 is the step's token in both, so a T = 1 chain and a T = 8 one are comparable.
CHAINDUMP = os.environ.get("DSV41_E2E_CHAINDUMP", "")
# DSV41_E2E_GRAPH: submit the step as one CUDA graph per launch segment instead of one launch_stream per sublayer.
# The megakernel build is the one this is meant for (-DSTATIC_RESET_IN_KERNEL: the buffers' resets run inside the
# kernel off a launch counter, so a replay re-arms itself), and correctness is checked the only way that settles it:
# the same run with and without the graphs, every x_out / streams_out / logits compared as int bits.
# DSV41_E2E_GRAPH: submit the step as one CUDA graph per launch segment instead of one launch_stream per sublayer.
# EXPERIMENTAL, and NOT bit-idempotent -- do not use it for a number anyone will quote. What it does right: a single
# replay is bit-identical to the launch chain (160 x_out/streams_out + the logits, compared as int bits), and it is
# 4.5 ms against 5.01 ms. What it does wrong: the SECOND and later replays are not. Measured (11-28, 40 layers,
# --reps 10 --warmup 3): the logits walk 1.12x -> 2.76x of the reference band while the launch chain is bit-stable
# over 13 steps, and a per-buffer fingerprint (DSV41_E2E_SIG) puts the first divergence at attn3.x_out with 155/160
# sublayer outputs then differing. At 4 layers only the LAST sublayer differs, and steps 2..7 are identical to each
# other, so it is a different fixed point rather than an accumulating error -- and the step it starts on moves with
# the warm-up count, which makes it a race, not a parity bug. The suspect is the reset protocol's per-launch state
# (core.cuh kernel_begin: gen at g.gen_ptr, dbuf_par -> rg_set()'s exchange set) reaching a different fixed point
# once the host stops pacing the ranks between launches. Left in the tree as the harness for that work.
GRAPH = os.environ.get("DSV41_E2E_GRAPH", "0") != "0"
# DSV41_E2E_FUSE: one kernel a layer (FINDINGS 12.50) -- the attention and its MoE fused into one static megakernel,
# 40 launches a step instead of 80. Built from the two layers' own graphs and their own verified schedules, so the
# arithmetic is bit-identical (160/160 dataflow tensors at 40 layers, FINDINGS 12.52.4) and only the launch count
# changes. ON by default: it is the faster verified path (4.95 -> 4.23 ms, FINDINGS 12.57); DSV41_E2E_FUSE=0 is the
# two-kernel chain the correctness oracles were built from.
FUSE = os.environ.get("DSV41_E2E_FUSE", "1") != "0" or a.fuse_sublayers
if _MOE_READY_SEND and FUSE:
    raise ValueError("MoE ready-send requires the standalone resident MoE graph")
# DSV41_E2E_HOP: replace the two-kernel chain's attention post with sgl-nvidia-mega's AllReduceMHC (3-generation
# mailbox + PDL). The attention kernel's sum_store writes the local TP-partial into the exchange; the hop reads the
# current set's local slot, all-reduces it and runs the mHC post + RMSNorm; the MoE kernel reads its x_out/streams_out.
HOP_ON = os.environ.get("DSV41_E2E_HOP", "0") != "0"
# DSV41_WO_B_LL: host FlashInfer mxfp8_ll replaces static wo_b (B=1 TP8). Needs FUSE=0 and HOP=1
# (mxfp8 writes local partial; AllReduceMHC does AR + mHC post).
WO_B_LL = os.environ.get("DSV41_WO_B_LL", "0") != "0"
# DSV41_SA_FLASHMLA=1: replace sparse_attn+wo_a with host FlashMLA+fused_rope_wo_a (graph),
# then mxfp8_ll wo_b. Forces FUSE=0 and WO_B_LL semantics (hc_coef in attn_pre).
# DSV41_SA_FLASHMLA_OQ=1: FlashMLA writes mirage o_q; StaticAttnTail does wo_a+wo_b+mHC (no WO_B_LL).
SA_FLASHMLA_OQ = os.environ.get("DSV41_SA_FLASHMLA_OQ", "0") != "0"
SA_FLASHMLA_EINSUM = os.environ.get("DSV41_SA_FLASHMLA_EINSUM", "0") == "1"
SA_MEGA_SWAPAB = os.environ.get("DSV41_SA_MEGA_SWAPAB", "0") == "1"
SA_MEGA_DSM = os.environ.get("DSV41_SA_MEGA_DSM", "0") == "1"
SA_MEGA_NATIVE_KV = SA_MEGA_DSM or os.environ.get("DSV41_SA_MEGA_NATIVE_KV", "0") == "1"
# (rebuild 2026-12-10, MTP probe) DSV41_E2E_T_ALLOW=1 lifts the T == 1 requirement so a T = 8 row layout can be tried
# on the native KV path (MTP's draft block and its verify forward both need T > 1).
_T_ALLOW = os.environ.get("DSV41_E2E_T_ALLOW", "0") != "0"
if SA_MEGA_NATIVE_KV and ((int(os.environ["STATIC_TOKENS"]) != 1 and not _T_ALLOW) or WORLD != 8):
    raise SystemExit("Mega native KV requires B=1 and TP8")
if SA_MEGA_SWAPAB and (SA_FLASHMLA_OQ or SA_FLASHMLA_EINSUM):
    raise SystemExit("Mega swap-AB requires the fused Mega projection path")
SA_FLASHMLA = os.environ.get("DSV41_SA_FLASHMLA", "0") != "0" or SA_FLASHMLA_OQ or SA_FLASHMLA_EINSUM or SA_MEGA_SWAPAB
if SA_MEGA_DSM and SA_FLASHMLA:
    raise SystemExit("DSV41_SA_MEGA_DSM requires internal attention")
if SA_MEGA_NATIVE_KV and SA_FLASHMLA and FUSE:
    raise SystemExit("Mega native KV with FlashMLA requires DSV41_E2E_FUSE=0")
if SA_FLASHMLA and SA_MEGA_NATIVE_KV and not SA_MEGA_SWAPAB:
    # bind_compressed's 584-byte page path (the native-KV layout) is only implemented for swap-AB,
    # so the pair implies swap-AB rather than excluding it.
    os.environ["DSV41_SA_MEGA_SWAPAB"] = "1"
    SA_MEGA_SWAPAB = True
if SA_FLASHMLA_EINSUM and SA_FLASHMLA_OQ:
    raise SystemExit("FlashMLA+einsum and FlashMLA OQ are mutually exclusive")
if SA_FLASHMLA_OQ:
    os.environ["DSV41_SA_FLASHMLA_OQ"] = "1"
    os.environ["DSV41_SA_FLASHMLA"] = "1"
    if FUSE:
        raise SystemExit("DSV41_SA_FLASHMLA_OQ needs DSV41_E2E_FUSE=0 (pre|FlashMLA|tail|moe)")  # FUSE=0 for OQ
elif SA_FLASHMLA:
    WO_B_LL = True
    os.environ["DSV41_SA_FLASHMLA"] = "1"
    os.environ.setdefault("DSV41_WO_B_LL", "1")
# DSV41_WO_B_POST: after mxfp8, run StaticAttnPost (in-kernel AR+mHC) instead of HOP/NCCL.
WO_B_POST = os.environ.get("DSV41_WO_B_POST", "0") != "0"
# B25: fuse StaticAttnPost + MoE into one megakernel (still FUSE=0 for attn|mxfp8|postmoe split).
WO_B_FUSE_POST = os.environ.get("DSV41_WO_B_FUSE_POST", "0") != "0"
if WO_B_LL:
    if FUSE:
        raise SystemExit("DSV41_WO_B_LL needs DSV41_E2E_FUSE=0 (inject mxfp8 between attn pre and post)")
    if WO_B_FUSE_POST and not WO_B_POST:
        raise SystemExit("DSV41_WO_B_FUSE_POST needs DSV41_WO_B_POST=1")
    if WO_B_POST and HOP_ON:
        raise SystemExit("DSV41_WO_B_POST conflicts with DSV41_E2E_HOP (post megakernel does AR)")
    # HOP=1 B22; HOP=0+POST=0 B23 NCCL; POST=1 B24 in-kernel AR.
    os.environ["DSV41_NO_ATTN_POST"] = "1"  # defensive if someone builds without WO_B_LL graph branch

NO_MOE_POST = os.environ.get("DSV41_NO_MOE_POST", "0") != "0"
# Both launch modes use the same ported arithmetic and mailbox protocol.
MEGA_FUSE_CHAIN = os.environ.get("DSV41_MEGA_FUSE_CHAIN", "0") == "1"
MEGA_GRAPH_SLOTS = os.environ.get("DSV41_MEGA_GRAPH_SLOTS", "0") == "1"
MEGA_PROJECTION_SLOTS = os.environ.get("DSV41_MEGA_PROJECTION_SLOTS", "0") == "1"
MEGA_HOP_B_SPLIT = os.environ.get("DSV41_MEGA_HOP_B_SPLIT", "0") == "1"
if MEGA_HOP_B_SPLIT and not (MEGA_PROJECTION_SLOTS
                              and os.environ.get("DSV41_MEGA_PARITY_WIP", "0") == "1"
                              and int(os.environ.get("DSV41_GRAPH_PDL", "0") or 0) > 0):
    raise SystemExit("Hop B slots require Mega projection slots, DSV41_MEGA_PARITY_WIP=1 and DSV41_GRAPH_PDL=1")
if MEGA_PROJECTION_SLOTS and (not MEGA_GRAPH_SLOTS or a.pdl):
    raise SystemExit("Mega projection slots require Mega Graph slots and --pdl 0; use DSV41_GRAPH_PDL for captured edges")
if MEGA_GRAPH_SLOTS and (FUSE or MEGA_FUSE_CHAIN or SA_MEGA_DSM):
    raise SystemExit("Mega Graph slots require DSV41_E2E_FUSE=0, DSV41_MEGA_FUSE_CHAIN=0 and DSV41_SA_MEGA_DSM=0")
_FUSE_LEGACY_KV = os.environ.get("DSV41_FUSE_ALLOW_LEGACY_KV", "0") == "1"
if MEGA_FUSE_CHAIN or MEGA_GRAPH_SLOTS or FUSE:   # (13.ar.109) the fused launch runs the shipped arithmetic
    if not ((FUSE or MEGA_GRAPH_SLOTS) and GRAPH and MHC and WORLD == 8
            and (int(os.environ["STATIC_TOKENS"]) == 1 or _T_ALLOW)
            and (SA_MEGA_NATIVE_KV or (_FUSE_LEGACY_KV and not MEGA_GRAPH_SLOTS)) and not HOP_ON and not WO_B_LL
            and not NO_MOE_POST and os.environ.get("DSV41_NO_ATTN_POST", "0") == "0"
            and os.environ.get("DSV41_WO_B_NOP", "0") == "0"):
        raise SystemExit("Mega decode chain requires native KV, B=1 TP8, CUDA Graph and in-kernel mHC")
    sm_count = torch.cuda.get_device_properties(LOCAL).multi_processor_count
    # Hopper (sm90) fused T>1: the B300 fused path forces raw-BF16/V4-KV attention
    # (T==1-only asserts, 13.ar.442/445/446) and the parity macros MEGA_ROUTE /
    # MEGA_W13_PACK (static_assert-excluded under STATIC_HOPPER, swiglu_moe_experts.cuh:735,1673).
    # Keep the validated legacy path (528-B KV, e4m3 wo_a, BF16 mailbox) and no cluster.
    _hopper_fuse = (torch.cuda.get_device_capability(LOCAL)[0] == 9 and FUSE
                    and not MEGA_GRAPH_SLOTS and not MEGA_PROJECTION_SLOTS)
    parity = os.environ.get("DSV41_MEGA_PARITY_WIP", "0") == "1" and not _hopper_fuse
    wob_cluster = os.environ.get("DSV41_WOB_CLUSTER", "0" if _hopper_fuse else ("2" if parity or MEGA_PROJECTION_SLOTS else "1"))
    hcp_cluster = os.environ.get("DSV41_ATTN_HCP_CLUSTER", "0" if _hopper_fuse else "1")
    woa_cluster = os.environ.get("DSV41_WOA_CLUSTER", "0" if _hopper_fuse else "1")
    # The attention slot reserves room for the measured 120-CTA resident grid on B300.
    # Only the fused launch shares this reservation with MoE.
    attn_default = 28 if MEGA_GRAPH_SLOTS and sm_count == 148 else 0
    free_sms = int(os.environ.get("STATIC_FREE_SMS_ATTN", attn_default))
    if FUSE:
        free_sms = max(free_sms, int(os.environ.get("STATIC_FREE_SMS_MOE", 0)))
    cluster_w = 8 if (SA_MEGA_DSM or woa_cluster == "1" or wob_cluster in ("1", "2") or hcp_cluster == "1") else 1
    sms = (sm_count - free_sms) // cluster_w * cluster_w
    min_sms = 80 if SA_MEGA_DSM else 72
    if not min_sms <= sms <= sm_count:
        raise SystemExit(f"Mega decode chain requires {min_sms} to {sm_count} CTA lists for projection and attention")
    if FUSE:
        os.environ["STATIC_FREE_SMS_MOE"] = str(sm_count - sms)
    if MEGA_GRAPH_SLOTS:
        moe_sms = sm_count - int(os.environ.get("STATIC_FREE_SMS_MOE", "0"))
        if not 0 < sms <= sm_count or not 0 < moe_sms <= sm_count:
            raise SystemExit("Mega Graph slots require valid attention and MoE CTA budgets")
        log(f"Mega Graph slot budgets: attention={sms} CTA lists, MoE={moe_sms} CTA lists")
    # (13.ar.61) heads per sparse_attn task, and the switches that follow from it. Four measured 3101.5 us mean step
    # against 3239.0 for eight, and 0.03816 relative RMS against golden against 0.04075, on 40 layers. Below eight heads
    # the window's 2-way split is unreachable, and the three options that need it are off (gemm_tile.cuh asserts
    # SHARE_READY needs its producer to have more than one task). run_e2e40.sh sets the same values; this makes a direct
    # e2e_decode.py invocation match it instead of silently reverting to the slower defaults.
    _ht = 4
    for _tok in os.environ.get("DSV41_STATIC_FLAGS", "").split():
        if _tok.startswith("-DSA_HEAD_TASK="):
            _ht = int(_tok.split("=", 1)[1])
    if not any(_t.startswith("-DSA_HEAD_TASK=") for _t in os.environ.get("DSV41_STATIC_FLAGS", "").split()):
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + f" -DSA_HEAD_TASK={_ht}").strip()
    _ht_small = str(int(_ht < 8))
    # (13.ar.437/440, default 5 since 13.ar.637) same tiles/order, coarser claims; override with DSV41_SWIGLU_COARSE
    _swg = os.environ.get("DSV41_SWIGLU_COARSE", "5")
    if _swg != "0" and not any(_t.startswith("-DSTATIC_SWIGLU_") for _t in os.environ.get("DSV41_STATIC_FLAGS", "").split()):
        os.environ["DSV41_STATIC_FLAGS"] = (os.environ.get("DSV41_STATIC_FLAGS", "") + f" -DSTATIC_SWIGLU_COARSE={_swg}").strip()
    _mega_env = {
        "STATIC_FREE_SMS_ATTN": str(sm_count - sms),
        "DSV41_SA_LOCAL_SOFTMAX": "1",
        "DSV41_SA_WINDOW64": "1",
        # A 2-CTA barrier cannot share the 8-CTA wo_a launch contract, so the cluster merge is off unless it is asked
        # for. (13.ar.86) this used to be the literal "0", which made every DSV41_SA_WINDOW64_CLUSTER=1 arm the same
        # build as its control -- the same failure mode as 13.ar.73. (13.ar.88) even wired, the flag is inert at this
        # HT: the builder's two-CTA window split needs H == HL == 8, i.e. SA_HEAD_TASK >= 8, and HT=4 gives HL=4.
        "DSV41_SA_WINDOW64_CLUSTER": os.environ.get("DSV41_SA_WINDOW64_CLUSTER", "0"),
        # (13.ar.85) indexer_topk holds its own SM for a whole layer; the nodes after sparse_attn used to
        # round-robin onto that SM, so 5 of the 8 index layers had their last gemm_tile queued behind it.
        "TOPK_SM_EXCL": os.environ.get("TOPK_SM_EXCL", "1"),
        # Fused FlashMLA measured 4070.9 us against the 4085.4 us baseline; 0 selects the previous attention.
        "DSV41_SA_FLASHMLA_FUSED": os.environ.get("DSV41_SA_FLASHMLA_FUSED", _ht_small),
        "DSV41_WO_A_BF16": "1",
        "DSV41_WO_A_MX_EPILOGUE": "1",
        # (13.ar.64) the dry pass is a whole extra pass over the task, bought to fetch instructions; at four heads it
        # costs more than it saves (3100.4 -> 2897.8 us mean) and the logits are bit-identical either way.
        "SA_DRY": os.environ.get("SA_DRY", "0"),
        "DSV41_WOA_INVERSE_ROPE": "1",
        "DSV41_WOA_CLUSTER": woa_cluster,
        # (13.ar.59) one task per head (SA_HEAD_TASK below 8) leaves no split share to publish, so the handoff is the
        # whole tensor: the knobs have to be settable, not forced on (gemm_tile.cuh asserts SHARE_READY needs ACT::z > 1).
        "DSV41_WOA_SHARE_READY": os.environ.get("DSV41_WOA_SHARE_READY", _ht_small),
        "DSV41_WOB_STAGE_READY": os.environ.get("DSV41_WOB_STAGE_READY", _ht_small),
        "DSV41_WO_B_WARP_MXFP8": os.environ.get("DSV41_WO_B_WARP_MXFP8", "1"),
        "DSV41_WOB_CLUSTER": wob_cluster,
        "DSV41_ATTN_HCP_CLUSTER": hcp_cluster,
        "WO_B_PARTS": os.environ.get("WO_B_PARTS", "4" if wob_cluster == "2" else "2"),
        "DSV41_ATTN_HOP_EPILOGUE": "1",
        "DSV41_MOE_FP32_MAILBOX": "1",
    }
    if _hopper_fuse:
        for _k in ("DSV41_SA_LOCAL_SOFTMAX", "DSV41_SA_WINDOW64", "DSV41_SA_WINDOW64_CLUSTER",
                   "DSV41_SA_FLASHMLA_FUSED", "DSV41_WO_A_BF16", "DSV41_WO_A_MX_EPILOGUE",
                   "SA_DRY", "DSV41_WOA_INVERSE_ROPE", "DSV41_WOA_SHARE_READY", "DSV41_WOB_STAGE_READY",
                   "DSV41_WO_B_WARP_MXFP8", "DSV41_ATTN_HOP_EPILOGUE", "DSV41_MOE_FP32_MAILBOX"):
            _mega_env.pop(_k, None)
        _mega_env["TOPK_SM_EXCL"] = os.environ.get("TOPK_SM_EXCL", "1")
        _mega_env["WO_B_PARTS"] = os.environ.get("WO_B_PARTS", "2")
        log("[fuse] Hopper fused T>1: legacy 528-B KV / e4m3 wo_a env, parity/mega defines off")
    os.environ.update(_mega_env)
    # (13.ar.477) the fused T=6 build on the pre-mxfp8 wo_a path: see the switch's note
    _legacy_woa = os.environ.get("DSV41_FORCE_LEGACY_WOA", "0") == "1"
    if _legacy_woa:
        os.environ.pop("DSV41_WO_A_MX_EPILOGUE", None)
        os.environ.pop("DSV41_WOA_INVERSE_ROPE", None)
    _mega_defines = {
        "DSV41_SA_V4_SWAPAB_TILE", "DSV41_SA_V4_SWAPAB_PV", "DSV41_SA_V4_TILE_SOFTMAX",
        "DSV41_WOA_INVERSE_ROPE", "DSV41_MOE_BALANCED_EP",
    }
    if _legacy_woa:
        _mega_defines.discard("DSV41_WOA_INVERSE_ROPE")
    # The warp PV path has validated accuracy with native KV and tiled QK.
    # Preserve opt-in access to the TC PV implementation for numerical diagnosis.
    pv_mode = os.environ.get("DSV41_MEGA_PV_MODE", "warp" if MEGA_PROJECTION_SLOTS else "tile")
    if pv_mode not in ("warp", "split", "tile"):
        raise ValueError("DSV41_MEGA_PV_MODE must be warp, split, or tile")
    if pv_mode != "tile":
        _mega_defines.discard("DSV41_SA_V4_TILE_SOFTMAX")
        _flags_to_remove = {"DSV41_SA_V4_TILE_SOFTMAX"}
        if pv_mode == "warp":
            _mega_defines.discard("DSV41_SA_V4_SWAPAB_PV")
            _flags_to_remove.add("DSV41_SA_V4_SWAPAB_PV")
    else:
        _flags_to_remove = set()
    # P's bf16 hi/lo pair through the PV product, as the reference's COMPENSATE pass carries it. Opt-in, and the
    # record says why (FINDINGS 13.ab): measured over 40 layers against three reference launches, it does not move
    # anything that can be resolved. The step goes 9.94 ms (e2e40_b) -> 10.10 ms (e2e40_rep), about 1.7%, while the
    # logits it produces are 0.04444 from the reference's cloud against the base run's 0.04396 -- a difference smaller
    # than the spread among the reference's own launches, with the same argmax. At L0 and L1, the two layers where the
    # reference reproduces itself bit for bit and a gap is therefore real error, it makes no difference either
    # (7.438e-3 / 1.304e-2 against the base run's 7.390e-3 / 1.337e-2). The arithmetic is the reference's; the
    # measurement does not justify the 1.7%. (A pure window layer with one pair shows no cost at all: 136 us -> 137 us.)
    if os.environ.get("DSV41_SA_PV_COMPENSATE", "0") == "1":
        _mega_defines.add("DSV41_SA_PV_COMPENSATE")
    else:
        _flags_to_remove.add("DSV41_SA_PV_COMPENSATE")
    # The current token's K row, encoded the way the reference's cache encodes it. The reference's rows are 528
    # bytes: 512 e4m3 codes and 16 e8m0 scales (one per 32 columns), so its RoPE columns are e4m3 too. The native
    # layout carries those 64 columns as bf16, and the 127 historical rows of every layer reach it by widening the
    # reference's e4m3 -- so without this the one row this step writes is the only one of the 128 keys that was
    # never e4m3. Costs a shuffle and two cvt in 8 of kv_post's 64 threads. Default on: it is a fidelity fix, not a
    # speed/accuracy trade.
    if os.environ.get("DSV41_SA_KNEW_LEGACY", "1") == "1":
        _mega_defines.add("DSV41_SA_KNEW_LEGACY")
    else:
        _flags_to_remove.add("DSV41_SA_KNEW_LEGACY")
    if parity:
        os.environ.setdefault("DSV41_HCP_DATA_RANKS", "5")
        os.environ["DSV41_MOE_FP32_MAILBOX"] = os.environ.get("DSV41_MEGA_MOE_FP32_MAILBOX", "0")
        os.environ["DSV41_MOE_LAMPORT"] = "1"
        _mega_defines.update({"DSV41_MEGA_PARITY_WIP", "DSV41_MOE_LAMPORT",
                              "DSV41_MOE_MEGA_W13_PACK"})
        if os.environ.get("DSV41_MOE_MEGA_FINALIZE", "1") == "1":
            _mega_defines.add("DSV41_MOE_MEGA_FINALIZE")
        else:
            _flags_to_remove.add("DSV41_MOE_MEGA_FINALIZE")
        if os.environ.get("DSV41_MOE_MEGA_SWIGLU", "1") == "1":
            _mega_defines.add("DSV41_MOE_MEGA_SWIGLU")
        else:
            _flags_to_remove.add("DSV41_MOE_MEGA_SWIGLU")
    _flags = os.environ.get("DSV41_STATIC_FLAGS", "").split()
    # Pair the W2 weight loader with the matching kernel for the validated
    # B=1 graph-slot parity path. Preserve explicit W2 overrides for diagnosis.
    if parity and MEGA_PROJECTION_SLOTS and not any(
        flag.split("=", 1)[0] in ("-DDSV41_MOE_MEGA_W2_PACK", "-UDSV41_MOE_MEGA_W2_PACK") for flag in _flags
    ):
        _flags.append("-DDSV41_MOE_MEGA_W2_PACK=1")
    # gemm2_pipe is Mega's W2 consumer (sm103/moe/src/gemm2_pipe.cu): the reference pipeline plus
    # the prelude build, W2 carried as a TMA tensor map with the two operand loaders split. It is a
    # layout and a protocol, not an arithmetic change, so it belongs to the Mega configuration and
    # is on by default under parity. It needs the packed W2 layout (the static_assert in
    # swiglu_moe_experts.cuh), so it is only added when that layout is present.
    _w2_packed = any(flag.split("=", 1)[0] == "-DDSV41_MOE_MEGA_W2_PACK" and
                     flag.split("=", 1)[1:] in ([], ["1"]) for flag in _flags)
    if parity and _w2_packed and os.environ.get("DSV41_MOE_MEGA_GEMM2_PIPE", "1") == "1":
        _mega_defines.add("DSV41_MOE_MEGA_GEMM2_PIPE")
    else:
        _flags_to_remove.add("DSV41_MOE_MEGA_GEMM2_PIPE")
    if not _hopper_fuse:
        os.environ["DSV41_STATIC_FLAGS"] = " ".join(
            [flag for flag in _flags if not (flag.startswith("-D") and
                                             flag[2:].split("=", 1)[0] in (_mega_defines | _flags_to_remove))]
            + [f"-D{name}=1" for name in sorted(_mega_defines)]
        )

if SA_MEGA_DSM:
    if not MHC or HOP_ON or WO_B_LL or os.environ.get("DSV41_NO_ATTN_POST", "0") != "0" or os.environ.get("DSV41_WO_B_NOP", "0") != "0":
        raise SystemExit("DSV41_SA_MEGA_DSM requires the native wo_b and in-kernel mHC path")
    if not MEGA_FUSE_CHAIN:
        sm_count = torch.cuda.get_device_properties(LOCAL).multi_processor_count
        free_sms = max(int(os.environ.get("STATIC_FREE_SMS_ATTN", 0)),
                       int(os.environ.get("STATIC_FREE_SMS_MOE", 0)) if FUSE else 0)
        sms = (sm_count - free_sms) // 8 * 8
        if sms < 80:
            raise SystemExit("DSV41_SA_MEGA_DSM needs at least 80 CTA lists for sparse attention and wo_a")
        os.environ["STATIC_FREE_SMS_ATTN"] = str(sm_count - sms)
        if FUSE:
            os.environ["STATIC_FREE_SMS_MOE"] = str(sm_count - sms)
    os.environ.update({"DSV41_WO_B_WARP_MXFP8": "1", "DSV41_WOB_CLUSTER": "2", "WO_B_PARTS": "4",
                       "DSV41_ATTN_HOP_EPILOGUE": "1", "DSV41_ATTN_HCP_CLUSTER": "1", "DSV41_HCP_DATA_RANKS": "5"})

# Default to balanced TP4 x EP2 with an FP32 MoE mailbox on the measured path.
# Keep explicit compiler overrides and the standalone/SGLang defaults intact.
_moe_ep_define = "-DDSV41_MOE_BALANCED_EP"
_static_flags = os.environ.get("DSV41_STATIC_FLAGS", "").split()
_ep_flags = [f for f in _static_flags if f == _moe_ep_define or f.startswith(_moe_ep_define + "=")]
_balanced_default = (FUSE and GRAPH and WORLD == 8 and int(os.environ["STATIC_TOKENS"]) == 1
                     and not HOP_ON and not NO_MOE_POST)
if _ep_flags or _balanced_default:
    _ep_flag = _ep_flags[-1] if _ep_flags else _moe_ep_define + "=1"
    if _ep_flag == _moe_ep_define:
        _ep_flag += "=1"
    os.environ["DSV41_STATIC_FLAGS"] = " ".join([f for f in _static_flags if f not in _ep_flags] + [_ep_flag])
    if _ep_flag == _moe_ep_define + "=1":
        os.environ.setdefault("DSV41_MOE_FP32_MAILBOX", "1")
    log(f"MoE balanced EP: {_ep_flag}; FP32 mailbox: {os.environ.get('DSV41_MOE_FP32_MAILBOX', '0')}")
HOP = None
HOP_EPS = 0.0
_GAMMA_ONES = None   # (12.59.5) a ones norm weight for the hop on an Engram host (its x_out is not used)
HOP_SYNC = os.environ.get("DSV41_E2E_HOP_SYNC", "0") != "0"   # diagnosis: synchronize after the ring re-arm
# DSV41_E2E_HOP_RESET: the OLD per-step protocol reset (see step()). Off by default: it deadlocks, 12.59.7.
HOP_RESET = os.environ.get("DSV41_E2E_HOP_RESET", "0") != "0"
HOP_ATTN = os.environ.get("DSV41_E2E_HOP_ATTN", "1") != "0"   # 0: keep the attention's static post (only the MoE hops)
HOP_PTR = os.environ.get("DSV41_E2E_HOP_PTR", "0") != "0"     # diagnosis: print hop input/output pointers + ring state
_NVB = None   # (13.ar.22) the NVML handle for DSV41_E2E_CLOCKS
STEP_BAR = os.environ.get("DSV41_E2E_STEP_BAR", "0") != "0"   # diagnosis: a cross-rank barrier at the step boundary
CUTS = [int(v) for v in os.environ.get("DSV41_E2E_CUTS", "").split(",") if v.strip()]   # diagnosis: explicit segment cuts
DERIVE_MODE = os.environ.get("DSV41_E2E_DERIVE", "full")   # diagnosis: "full" (capture the chain) or "copy" (12.59.21)
X_EG_STAGE = {}                                            # the frozen derivation value DERIVE_MODE="copy" replays
# (FINDINGS 12.59.11) DSV41_E2E_HOP_PROF=1: per-kernel time of AllReduceMHC's two launches, by CUDA event pairs around
# the instance's own _publish/_collect (so the ring advances exactly as in a real hop). The go/no-go for merging the
# publish into the static kernel: it can only be worth the PDL risk if the publish is a real share of the hop.
HOP_PROF = os.environ.get("DSV41_E2E_HOP_PROF", "0") != "0"
_HOP_SPANS = []


def _hop_prof(h) -> None:
    """Wrap the instance's two kernels with event pairs, recorded into _HOP_SPANS."""
    def timed(name, fn):          # (a compiled function has no __name__: pass it in)
        def inner(*args, **kwargs):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            r = fn(*args, **kwargs)
            e.record()
            _HOP_SPANS.append((name, s, e))
            return r
        return inner
    h._publish = timed("_publish", h._publish)
    h._collect = timed("_collect", h._collect)
# DSV41_E2E_GATE (FINDINGS 12.59.5): the Engram host's gate leaves the MoE kernel. The attention of the host layer
# gathers kv into a symmetric buffer (DSV41_ENGRAM=2's engram_kv_buffer), the hop produces R', and a standalone
# gate kernel runs between them: R'' = gate(R', kv) -> streams_eg. No static post, no barrier on those layers.
GATE_ON = os.environ.get("DSV41_E2E_GATE", "0") != "0"
# DSV41_EG_X=1: standalone gate also writes next attn x (NX), so oneseg needs no in-graph eg_next_x.
EG_X_ON = os.environ.get("DSV41_EG_X", "0") != "0"
# (13.ar.33) DSV41_EG_PN: the Engram pre-combine + RMSNorm as ONE launch (engram_pre_norm.py) instead of the 14-17
# launch torch chain `_apply_pre_into` builds. The chain costs ~52 us at each Engram boundary, twice a step (13.ar.30),
# and its edges can never be programmatic because a torch kernel emits no launch_dependents. The fused kernel is
# bit-identical to the chain (5120 of 5120 bits) and does both halves of the handshake, so its edges can convert.
EG_PN = os.environ.get("DSV41_EG_PN", "0") != "0"
RBIND = os.environ.get("DSV41_EG_RBIND", "0") != "0"
# (13.ar.35) DSV41_EG_NX_INK: the Engram derivation as a task INSIDE the MoE kernel. The host MoE's mHC post already
# publishes `h_pre` (the next sublayer's coefficients -- bit-identical to the hc_coef[:HC] the torch chain reads, checked
# at max|d| 0), and tasks/engram_gate.cuh's NX block turns R'' into the next attention's x with the same arithmetic the
# one-kernel launch does. So the derivation needs no launch of its own: the MoE writes x_out and the next attention reads
# it as an ordinary graph input, which is the two-launch invariant held exactly (13.ar.32 kept it at three, at ~29 us a
# boundary for the launch and its dependency). Requires the Engram kv from the attention (GATE_ON, 12.59.5).
EG_NX_INK = os.environ.get("DSV41_EG_NX_INK", "0") != "0"
EG_KV = {}       # per Engram host layer: (kv view, keep-alive, multicast address)
GATE_K = {}      # per Engram host layer: (the standalone gate kernel, its tensors)
# DSV41_E2E_SIG: print a bitwise fingerprint of the logits after every step (rank 0). Every step repeats the same
# token at the same position, so any change between steps is a replay that is not idempotent -- the reset protocol
# question (core.cuh kernel_begin). Diagnosis only.
SIG = os.environ.get("DSV41_E2E_SIG", "0") != "0"
# TAG: comma-separated layers whose o_q is filled with 0xAB just before the launch. After it, 0xAB everywhere means
# nothing wrote the tensor (the node did not run); 0xFF everywhere means the kernel's reset filled it (the node ran
# but produced NaN through the sentinel); anything else means the node wrote real values. Distinguishes "not run"
# from "ran and produced NaN" -- the two readings of a 0xFFFF bf16 census.
TAG = set()
for _v in os.environ.get("DSV41_E2E_TAG", "").split(","):
    if _v.strip():
        _l, _, _n = _v.partition(":")
        TAG.add((int(_l), _n or "o_q"))
assert T == int(os.environ["STATIC_TOKENS"])
cfg = Lm.attn_weights.model_config(a.checkpoint)
variants = [Lm.attn_weights.variant_of(cfg, L) for L in range(40)]
log(f"{a.layers} layers: " + " ".join(f"{L}:{variants[L]}" for L in range(a.layers)))

# ---- the step's input (the token itself is decided below: with a prefill dump it is the token the PREFILL
# sampled, which is not the prompt's last one -- see full_decode.decode_token) ---------------------------------
tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)
ids = tok.encode(row["prompt"], add_special_tokens=False)
# (H100 port, debug) DSV41_E2E_IDS_PAD_TO=<n>: left-pad the tokenized ids with pad ids (2) to a length, for
# fixtures whose original prompt text is not on this machine (only ids[-k:] and len(ids) are used)
_idspad = int(os.environ.get("DSV41_E2E_IDS_PAD_TO", "0") or 0)
if _idspad and len(ids) < _idspad:
    ids = [2] * (_idspad - len(ids)) + list(ids)
idx = json.load(open(os.path.join(a.checkpoint, "model.safetensors.index.json")))["weight_map"]
log(f"tokenized {len(ids)} ids (the row's own count {row['prompt_tokens']})")

dev = torch.device("cuda", LOCAL)
_GAMMA_ONES = torch.ones(HID, dtype=torch.bfloat16, device=dev)   # (12.59.5) see _hop_moe
STEP_GEN = torch.zeros(1, dtype=torch.int32, device=dev)   # (12.59.6) the kv generations' step id
_STEP_NO = [0]   # (12.59.10) the step's number, for the drift injection below
STEP_GEN_OFF = None   # (12.59.10) the gate's own counter when DSV41_E2E_GATE_GEN_OFF != 0


def _drift_pair(var: str):
    v = os.environ.get(var, "")
    if not v:
        return None
    r, x = v.split(":")
    return int(r), float(x)


# (FINDINGS 12.59.10) drift injection, DIAGNOSIS ONLY, both default off.
#  DSV41_E2E_DRIFT_US=<rank>:<us>   that one rank's step stream starts ~us later every step, so the other seven run
#                                   ahead of it. The ring must absorb that: they block on its contribution instead.
#  DSV41_E2E_GATE_GEN_OFF=<k>       the standalone gate READS generation (step_gen + k) % 3 while everything else still
#                                   writes step_gen % 3, so it polls a generation nobody wrote this step. Only the read
#                                   side moves: the clean negative control for "the sentinel catches a wrong index".
# (An earlier version skipped the writer's advance on one rank instead. It hung, but the stuck kernel could not be
#  attributed -- the gate and the hop launches are not wrapped in _wait -- so it was replaced by the read-side offset.)
# Only the kv is affected (the mailbox advances itself); it is the 3-generation kv index under test.
DRIFT_US = _drift_pair("DSV41_E2E_DRIFT_US")
GATE_GEN_OFF = int(os.environ.get("DSV41_E2E_GATE_GEN_OFF", "0"))   # 0: off (the gate reads step_gen itself)
_DRIFT_CLK = 1.98e9   # SM clock, cycles for torch.cuda._sleep: the microsecond figure is approximate, the drift is not
sources = Lm.Sources(cfg)
positions = torch.full((T,), pos, dtype=torch.int32, device=dev)

# ---- the prefill's real state (--inputs-dir) ----------------------------------------------------------------
# full_decode's PRE loader, one rank per process: this rank's pools are read from the dump and copied into the
# kernel's own tensors. The row layouts are already the kernel's (528-byte window rows, 288-byte compressed rows,
# 68-byte index rows), so a row is a row and the tables only say which one.
#
# This is also what fixes the chain's NaN: random fills put 0x7F / 0xFF (NaN in e4m3) into the compressed KV, and
# the chain pushes them through every mHC residual until x is all NaN by L3. SGLang's bytes cannot contain them.
PRE = a.inputs_dir
META = ADDR = None
if PRE:
    import numpy as np

    def _lst(v):
        """A dumped metadata field as a list (one-element tensors came out as plain ints; newer dumps nest per
        request, and the row being replayed is request 0)."""
        if not isinstance(v, list):
            return [v]
        if v and isinstance(v[0], list):
            return v[0]
        return v

    META = json.load(open(os.path.join(PRE, f"meta_rank{RANK:02d}.json")))
    ADDR = json.load(open(os.path.join(PRE, f"meta_addr_rank{RANK:02d}.json")))
    lay = ADDR["pool"].get("kv_layout")
    assert lay == "v41_new", f"the dump's kv_layout is {lay!r}: the kernel reads v41_new's rows"
    # THE POSITION MUST BE THE DUMP'S. The caches hold [0, seq_lens-1]; the row's own prompt_tokens can be a
    # different request (bench32k row 0 is 32344, this dump is 31906), and then the window's row for position p is
    # a row the prefill never wrote -- 0xFF, which is NaN in e4m3. That is exactly the attn-L3 NaN: not the reset
    # protocol, not the barrier, a position off by a different request's token count.
    dump_pos = int(_lst(ADDR["seq_lens"])[0])
    if a.pos is not None and a.pos != dump_pos:
        raise SystemExit(f"--pos {a.pos} is not the dump's position {dump_pos}: the caches hold [0, {dump_pos - 1}], "
                         f"so every window row past it was never written (0xFF in e4m3 is NaN)")
    if pos != dump_pos:
        log(f"position {pos} (row prompt_tokens) -> {dump_pos} (the dump's seq_lens: the only position these "
            f"caches describe)")
    pos = dump_pos
    positions = torch.full((T,), pos, dtype=torch.int32, device=dev)   # (rebuild: pos moved)
    log(f"inputs {PRE}: rank {RANK}'s pools, layout {lay}, "
        f"{len(META['buffers'])} buffers")

    def _pool_rows(L, name, row_bytes):
        """This rank's dumped pool buffer as [rows, row_bytes] on the GPU (None: this layer has no such buffer)."""
        e = META["buffers"].get(f"L{L}.{name}")
        if e is None:
            return None
        b = torch.from_numpy(np.fromfile(os.path.join(PRE, e["file"]), dtype=np.uint8)).to(dev)
        if b.numel() % row_bytes:
            raise SystemExit(f"L{L}.{name}: the dump is {b.numel()} bytes, not a multiple of this kernel's "
                             f"{row_bytes}-byte row")
        return b.view(-1, row_bytes)

    def _pool_paged(L, name, row_bytes, skip, cap):
        """The pool from row `skip` on as token 0's slice of [T, cap, row_bytes] (the request's first page is not
        pool page 0: the pools reserve it)."""
        src = _pool_rows(L, name, row_bytes)
        if src is None:
            return None
        m = src.shape[0] - skip
        assert m >= cap, f"L{L}.{name}: {m} rows past row {skip}, the history needs {cap}"
        out = torch.zeros(T * cap, row_bytes, dtype=torch.uint8, device=dev)
        out[:cap].copy_(src[skip:skip + cap])
        return out.view(T, cap, row_bytes)

    def _first_page():
        return int(_lst(ADDR["page_table"])[0]) if ADDR.get("page_table") else 1

    def _fill_real_kv(sa, L):
        """Layer L's caches become the prefill's (full_decode's bind_pool_state, for this rank).

        The window is not a range copy: sparse_attn reads [T, W, ROW] at row t*W + (p - W..p) % W, so position p's
        row has to sit at flat row p % W of token 0's slice."""
        w, variant = sa.w, sa.variant
        src = _pool_rows(L, "window_cache", Lm.attn_demo.ROW)
        if src is not None:
            W = Lm.attn_demo.W
            p0, r0 = int(_lst(ADDR["positions"])[0]), int(_lst(ADDR["swa_out_cache_loc"])[0])
            ps = torch.arange(pos, pos - W, -1, dtype=torch.long, device=dev)   # positions pos .. pos - W + 1
            win = w["window_cache"]
            rows = win.new_empty((T, W, Lm.attn_demo.ROW)) if SA_MEGA_NATIVE_KV else win
            rows.zero_()
            rows[0].index_copy_(0, ps % W, src[ps - p0 + r0])                    # (row(p) = r0 + p - p0)
            if SA_MEGA_NATIVE_KV:
                win.copy_(Lm.attn_demo.mega_kv_from_legacy(rows))
        if variant.startswith("full"):      # a Reuse / Reindex layer shares its source's tensors (Sources)
            skip = _first_page() * (256 // sa.ratio)
            cap = w["compress_cache"].shape[1]
            cc = _pool_paged(L, "compress_cache", Lm.attn_demo.CROW, skip, cap)
            if cc is not None:
                w.get("compress_cache_data", w["compress_cache"]).copy_(
                    Lm.attn_demo.mega_kv_from_legacy(cc) if SA_MEGA_NATIVE_KV else cc)
            ik = _pool_paged(L, "index_k", Lm.attn_demo.IROW, skip, cap)
            if ik is not None and "index_k" in w:
                w["index_k"].copy_(ik)
        e = META["buffers"].get(f"L{L}.cmp_state")
        if e is not None and "cmp_state" in w:
            # The pool's slots are the REQUEST slots; the kernel's are its T rows, read at index req_slots[t]
            # (state_tensors' arange, full_decode's StepTables: row 0 the live one, the padding rows pointing at
            # slot 0). Put the request's slot where the kernel will look for it: its own row when the build has
            # room (T = 8, the pool's own layout), else row 0 (T = 1) with req_slots[0] moved with it.
            st = torch.from_numpy(np.fromfile(os.path.join(PRE, e["file"]), dtype=np.float32)).to(dev)
            slots = st.view(-1, sa.ratio, 2, Lm.attn_demo.D)
            first_slot = int(_lst(ADDR["req_pool_indices"])[0])
            row = first_slot if first_slot < w["cmp_state"].shape[0] else 0
            w["cmp_state"][row].copy_(slots[first_slot])
            if "req_slots" in w:
                w["req_slots"].zero_()
                w["req_slots"][0] = row

# ---- Engram (layers 1 and 14) ---------------------------------------------------------------------------------
# deepseek_v4.py:4360: the Engram REPLACES layer L's residual before its attention -- R'' = engram_gate(R'), with
# R'' mixing the n-gram embedding rows into the token's hc streams. The gate runs in the MoE kernel of L-1 (after
# its post), so that kernel cannot write the next attention's x: its post computed x from R', one step stale. The
# host re-derives it from R'' -- full_decode's eg_next_x, the same three reads (hc_coef, ffn_norm, streams_eg).
EG_LAYERS = sorted(int(v) for v in cfg.get("engram_layer_ids", []))        # [1, 14]
EG_HOST = {g - 1: g for g in EG_LAYERS}                                    # {0: 1, 13: 14}: which MoE hosts it
EG_ON = bool(PRE) and bool(EG_HOST)
_read = Lm.reader(a.checkpoint)


# DSV41_EG_ASYNC=1: the Engram re-derivation stays on the DEVICE and is not synchronized. Its only host read is
# hc_coef's first HC floats (_hc_pre: .cpu()), and that read is what makes the two Engram layers the step's only
# cuda.synchronize's -- measured (FINDINGS 12.53.3): the inter-launch gap is p50 12.0 us but mean 30.9 with a 374 us
# max, ~690 us a step in the tail, and those two syncs are the only candidates. Every read below is a device op on
# this step's launch stream, so dropping the .cpu() only moves the read into the stream: the launches that follow are
# ordered after it, and the arithmetic (same ops, same dtype) is unchanged. The weight normalization's gamma is read
# once (-1: not a per-step checkpoint read) -- same float32 bytes, so the products are the same.
EG_ASYNC = os.environ.get("DSV41_EG_ASYNC", "1") != "0"
_EG_GAMMA = {}


def _hc_pre(sm, dev_only=None):
    """The MoE's ffn_pre mix (hc_coef's first HC floats, fp32): model.py carries ONE mix across sublayers, so the
    attention of L reads the pre of MoE L-1, not its own triplet (using L's own was 13.6% off)."""
    t = sm.bufs[0].get("hc_coef")
    if t is None:
        raise RuntimeError(f"MoE L{sm.layer}: no hc_coef buffer (a build without the mHC nodes?)")
    cf = t.contiguous().view(torch.float32).reshape(-1) if t.dtype != torch.float32 else t.reshape(-1)
    if dev_only if dev_only is not None else EG_ASYNC:
        return cf[:HC].detach().float()          # device: no .cpu(), no implicit sync (EG_ASYNC)
    return cf[:HC].detach().float().cpu()


def _apply_pre(R, pre, L, kind, d):
    """norm(pre . R) with layers.L.{kind}_norm.weight: hc_pre then attn_norm/ffn_norm. bf16, as hc_post_combine's
    own write is."""
    v = R.float().view(HC, HID)
    y = (pre.to(d)[:, None] * v.to(d)).sum(0)
    if (L, kind) in _EG_GAMMA:
        g = _EG_GAMMA[(L, kind)]
    else:
        g = _read(f"layers.{L}.{kind}_norm.weight").float().to(d)
        if EG_ASYNC:
            _EG_GAMMA[(L, kind)] = g
    # Match engram_gate NX / _apply_pre_into: RMS on bf16-rounded y, not raw fp32 y.
    y = y.bfloat16().float()
    return (y * torch.rsqrt(y.square().mean() + cfg["norm_eps"]) * g).bfloat16()


# Fixed scratch for in-graph Engram derive (FINDINGS 12.59.20): torch ops inside a CUDA graph allocate from the
# graph pool; those addresses can collide with hop/_obuf live paths. Everything below is written into persistent
# buffers allocated once before capture.
_EG_SCRATCH = {}


def _eg_scratch(d):
    sk = _EG_SCRATCH
    if "R_f" not in sk:
        sk["R_f"] = torch.empty(HC, HID, dtype=torch.float32, device=d)
        sk["pre"] = torch.empty(HC, dtype=torch.float32, device=d)
        sk["y"] = torch.empty(HID, dtype=torch.float32, device=d)
        sk["y_bf"] = torch.empty(HID, dtype=torch.bfloat16, device=d)
        sk["out"] = torch.empty(HID, dtype=torch.bfloat16, device=d)
    # Always ensure graph-pool-free scalars exist (code may reload mid-session).
    if "var" not in sk:
        sk["var"] = torch.empty((), dtype=torch.float32, device=d)
        sk["rsqrt"] = torch.empty((), dtype=torch.float32, device=d)
        sk["y2"] = torch.empty(HID, dtype=torch.float32, device=d)
        sk["R_flat"] = torch.empty(HC * HID, dtype=torch.bfloat16, device=d)
    return sk


def _apply_pre_into(out, R, pre, L, kind, d):
    """Same arithmetic as _apply_pre, writing into a fixed `out` [HID] bf16 (and fixed scratch)."""
    sk = _eg_scratch(d)
    # R is [HC*HID] bf16 (streams_eg row); pre is [HC] fp32
    # copy_/mul_/sum_ into fixed scratch — no graph-pool torch.empty from .float() temps
    sk["R_f"].copy_(R.reshape(HC, HID))
    sk["pre"].copy_(pre.reshape(HC))
    sk["R_f"].mul_(sk["pre"][:, None])
    torch.sum(sk["R_f"], dim=0, out=sk["y"])
    if (L, kind) in _EG_GAMMA:
        g = _EG_GAMMA[(L, kind)]
    else:
        g = _read(f"layers.{L}.{kind}_norm.weight").float().to(d)
        if EG_ASYNC:
            _EG_GAMMA[(L, kind)] = g
    # bf16 round-trip matches hc_post_combine / _apply_pre
    sk["y_bf"].copy_(sk["y"])
    sk["y"].copy_(sk["y_bf"])
    # y = y * rsqrt(mean(y^2)+eps) * g — all into fixed 0-dim scratch (no graph-pool temps)
    sk["y2"].copy_(sk["y"])
    sk["y2"].mul_(sk["y"])  # y^2 without allocating
    torch.mean(sk["y2"], dim=0, out=sk["var"])
    sk["var"].add_(float(cfg["norm_eps"]))
    torch.rsqrt(sk["var"], out=sk["rsqrt"])
    sk["y"].mul_(sk["rsqrt"])
    sk["y"].mul_(g)
    out.copy_(sk["y"])
    return out


def _streams_eg_row(sm):
    """R'' row as a flat [HC*HID] bf16 view (T=1: first/only row). Avoids streams_eg[0] on a 1-D buffer."""
    eg = sm.w["streams_eg"]
    if eg.dim() == 1:
        return eg.reshape(-1)
    return eg.reshape(-1)[: HC * HID]


def eg_next_x(sm, L, d):
    """Layer L's attention input, from the R'' the MoE L-1 just produced. The buffer is read on the DEVICE now
    (EG_ASYNC), so the launch does not have to have finished on the host: the torch ops are enqueued on the stream
    the launches are on, ordered after MoE L-1 and before L's attention (with EG_ASYNC=0 it is the old host read --
    the price of the re-derivation, paid twice a step)."""
    return _apply_pre(_streams_eg_row(sm), _hc_pre(sm), L, "attn", d)


def eg_next_x_into(out, sm, L, d):
    """In-graph Engram derive into a fixed buffer (X_EG[0])."""
    if os.environ.get("DSV41_E2E_EG_INTO", "1") == "0":
        out.copy_(eg_next_x(sm, L, d)); return out
    sk = _eg_scratch(d)
    t = sm.bufs[0].get("hc_coef")
    if t is None:
        raise RuntimeError(f"MoE L{sm.layer}: no hc_coef buffer (a build without the mHC nodes?)")
    cf = t.view(torch.float32).reshape(-1) if t.dtype != torch.float32 else t.reshape(-1)
    sk["pre"].copy_(cf[:HC])
    # Copy R'' into fixed bf16 scratch first so capture never records a view into a
    # hop/_obuf alias that might be rebound across layers (AllReduceMHC._obuf note).
    if EG_PN:
        g = _EG_GAMMA.get((L, "attn"))
        if g is None:
            g = _read(f"layers.{L}.attn_norm.weight").float().to(d).contiguous()
            _EG_GAMMA[(L, "attn")] = g
        import engram_pre_norm as _pn
        return _pn.engram_pre_norm(_streams_eg_row(sm), cf[:HC], g, out, float(cfg["norm_eps"]))
    sk["R_flat"].copy_(_streams_eg_row(sm))
    return _apply_pre_into(out, sk["R_flat"], sk["pre"], L, "attn", d)


def eg_next_x_batch_into(out, sm, L, d):
    """All-row fallback for a boundary without in-kernel NX; preserve row math."""
    cf = sm.bufs[0]["hc_coef"].view(torch.float32).reshape(T, -1)
    streams = sm.w["streams_eg"].view(T, HC * HID)
    for row_index in range(T):
        _apply_pre_into(out[row_index], streams[row_index], cf[row_index, :HC], L, "attn", d)
    return out


EG_EMB = {}
if EG_ON:
    def _eg_rows(src):
        """The n-gram rows the prefill gathered for the Engram hosted by MoE `src`: [T, 6144] bf16.

        A dump without the probe is a hard error, not zeros: a zero emb makes the gate add gate(0)*value to every
        stream, which reads as a small modelling error instead of a missing input."""
        f = os.path.join(PRE, "layers", "step1", f"L{src:02d}_eg_emb.f32")
        if not os.path.exists(f):
            raise SystemExit(f"{f}: the dump has no Engram rows (re-dump with dump_hook.py's engram probe): "
                             f"layer {src}'s residual is REPLACED by engram(R, hash_ids), so a chain that skips it "
                             f"is not the model from layer {src + 1} on")
        v = np.fromfile(f, dtype=np.float32)
        t = torch.zeros(T, v.size, dtype=torch.bfloat16, device=dev)
        t[0].copy_(torch.from_numpy(v).to(dev).bfloat16())
        return t
    EG_EMB = {L: _eg_rows(EG_HOST[L]) for L in EG_HOST}
    log(f"Engram: layer(s) {EG_LAYERS} hosted in MoE {sorted(EG_HOST)}, rows {tuple(next(iter(EG_EMB.values())).shape)}")

# ---- the step's input: the decode token's embedding, normalized as the chain's first sublayer reads it ----------
# full_decode's PRE start, and the two things e2e_decode used to get wrong: (a) the token is the one the PREFILL
# sampled (golden ids[0]), not the prompt's last -- the prefill already consumed that one, so the first decode step
# sits at position len(prompt) feeding the prefill's sample; (b) x is normed_row(e, 0) = bf16(bf16(e) *
# rsqrt(mean(e^2) + eps) * attn_norm.weight[0]), NOT the raw embedding (the gamma's 12% spread is exactly the
# layer-0 attention error). S0 is the embedding in EVERY hc_mult stream (hc_broadcast): zeros make the first
# layer's post mix 4 empty streams and the whole chain starts wrong.
if a.token is not None:
    dec_tok = a.token
elif PRE:
    gp = a.golden or os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_bench32k.jsonl")
    if os.path.exists(gp):
        grows = [json.loads(l) for l in open(gp)]
        dec_tok = int(grows[a.row % len(grows)]["ids"][0])
    else:
        dec_tok = ids[-1]
else:
    dec_tok = ids[-1]
with safe_open(os.path.join(a.checkpoint, idx["embed.weight"]), "pt") as h:
    emb = h.get_tensor("embed.weight")[dec_tok].to(torch.bfloat16)
nm0 = "layers.0.attn_norm.weight"
with safe_open(os.path.join(a.checkpoint, idx[nm0]), "pt") as h:
    g0 = h.get_tensor(nm0)
v = emb.float()
X0 = (v * torch.rsqrt(v.square().mean() + cfg["norm_eps"]) * g0.float()).bfloat16()   # [HID], the first x
S0 = emb.repeat(HC)                                                                     # [HC*HID]
# (H100 port, debug) DSV41_E2E_DEBUG_X0_R=<raw f32 [HC][HID] file>: replace the layer-0 input with a dumped
# reference residual (the SGLang layer dump's L00_in) to compare against references made from another snapshot
_dbg_x0r = os.environ.get("DSV41_E2E_DEBUG_X0_R")
if _dbg_x0r:
    _rr = torch.from_numpy(_np.fromfile(_dbg_x0r, dtype=np.float32)).reshape(-1, HID).to(torch.bfloat16)
    _vb = _rr[0].float()
    X0 = (_vb * torch.rsqrt(_vb.square().mean() + cfg["norm_eps"]) * g0.float()).bfloat16()
    S0 = _rr.reshape(-1).contiguous()
    log("[debug-x0] layer-0 input replaced from %s" % _dbg_x0r)
log(f"decode token {dec_tok}{' (golden ids[0])' if dec_tok != ids[-1] else ''}; "
    f"x0 norm {X0.float().norm():.3f} (normed), stream0 norm {emb.float().norm():.3f}")

# =====================================================================================
# Adaptive verify T in {4, 6} -- default OFF (DSV41_ADAPT_VERIFY=1).
#
# The T=4 verify graph reuses the T=6 attention modules (T=6 build) and swaps in a
# rows_variant(4) MoE per target layer (existing StaticMoE.rows_variant: topk_route
# valid_rows=4 + idle_row0/COPY0, so rows 4,5 stream no expert of their own).  It is
# captured beside the main verify graph, selected per block from the checkpoint's
# mtp.2.confidence_head.proj score (reading the draft stage-2 h_pre/streams_out and
# the markov embeds of [anchor, d0, d1, d2]), and replayed by the host after waiting
# the draft tail.  Acceptance is capped at T-1 drafts; rejected rows are never
# emitted, so the emitted ids stay on the target-greedy golden prefix for every
# decision (the golden-token invariant).  Reset/exchange: the variant modules live in
# their own ExchangePool and their own 3 active-set reset plans; target reset plans
# are split into attention vs T=6 MoE groups because the T=6 attention launches in
# both verify graphs while the T=6 MoE modules launch only on T=6 blocks.
# =====================================================================================
def _adapt_auto_threshold(mode):
    # (patch 03) calibrated 80-block threshold on the checkpoint confidence-head score scale
    return {"conf3": 0.186, "conf_min03": 0.172, "conf_mean03": 1.0}.get(mode, 0.186)

_ADAPT_THR_RAW = os.environ.get("DSV41_ADAPT_CONF_THRESH", "auto").strip().lower()
_ADAPT_SCORE_MODE = (os.environ.get("DSV41_ADAPT_SCORE", "conf3") or "conf3").strip()
if _ADAPT_THR_RAW in ("", "auto"):
    _ADAPT_THR, _ADAPT_THR_AUTO = _adapt_auto_threshold(_ADAPT_SCORE_MODE), True
else:
    try:
        _ADAPT_THR, _ADAPT_THR_AUTO = float(_ADAPT_THR_RAW), False
    except ValueError:
        _ADAPT_THR, _ADAPT_THR_AUTO = _adapt_auto_threshold(_ADAPT_SCORE_MODE), True

# (acceptancy-big28) default-off multi-level adaptive policies (DSV41_ADAPT_POLICY=t4|t2t4|tmix).
# Calibrated on the 80-block opt320/opt437 confidence-head dump: every lowered-T block is lossless
# (T=2 needs true correct_drafts <= 1; T=4 needs <= 3), otherwise T=6.  Requires runtime rows
# (DSV41_ADAPT_RUNTIME_ROWS=1) and DSV41_ADAPT_SCORE=conf_mean03 (the policy uses conf_mean03 +
# conf row 1 guard); legacy (unset / "legacy") keeps the exact single-threshold behaviour.
# tmix (policy id 3) is a lossless precedence policy over T in {1,2,3,4,5,6} calibrated on the clean
# T=6 dump (conf_opt320/accept_k); its rules live in adapt_t_graph._adapt_fused_kernel.  T=1/3/5
# need only the runtime-rows plumbing (topk_route RT_ROWS live=1..6 and postn cap=0..5).
# tmix4 (policy id 4) / tmix4s (policy id 5, high-margin subset) keep every tmix rule and add
# row4/cheap-feature pair rules inside the SAME fused scorer kernel (row 4 = h_pre[4]/so5[4]/
# embed[dt[3]], predicting draft d4; plus hd/ed dot splits and ||x[k]|| for rows 0..3).  New rules
# fire only on blocks tmix leaves at T=6, so tmix-selected T choices are bit-exact when off or on.
# tmix5 (policy id 6) keeps the tmix rules + tmix4s' 10 row4 pair rules (T4c/T5c omitted) and adds
# six lossless extra rules inside the same kernel (embed row norms en0/en1/en4, duplicate-draft flag
# over dt[0..4], row dot splits); these may also lower blocks tmix/tmix4s put at T=3/4/5.  Default off.
_ADAPT_POLICY = (os.environ.get("DSV41_ADAPT_POLICY", "legacy") or "legacy").strip().lower()
def _adapt_env_float(_name, _default):
    try:
        _v = float(os.environ.get(_name, str(_default)))
        return _v if math.isfinite(_v) else _default
    except Exception:
        return _default
_ADAPT_T2_THR = _adapt_env_float("DSV41_ADAPT_T2_THRESH", 0.85)
_ADAPT_T2_C1_MAX = _adapt_env_float("DSV41_ADAPT_T2_C1_MAX", 0.80)
_ADAPT_T4_THR = _adapt_env_float("DSV41_ADAPT_T4_THRESH", 0.90)
_ADAPT_T4_C1_MAX = _adapt_env_float("DSV41_ADAPT_T4_C1_MAX", 1.20)
_ADAPT = {
    "on": os.environ.get("DSV41_ADAPT_VERIFY", "0") == "1",
    "runtime": os.environ.get("DSV41_ADAPT_RUNTIME_ROWS", "0") == "1",   # patch 03: device runtime-rows dispatch
    "host_wait": False,                         # host-decided mode (patch 01) forces the draft-tail wait
    "t_low": 4,                                  # the variant verify row count (runtime rows / rows_variant(4))
    "force": int(os.environ.get("DSV41_ADAPT_FORCE_T", "0") or 0),   # 0 auto, 4, 6 (2 with policy t2t4; 1..6 with tmix/tmix4/tmix4s/tmix5; A/B + bring-up)
    "score_mode": _ADAPT_SCORE_MODE,
    "thresh": _ADAPT_THR, "thresh_auto": _ADAPT_THR_AUTO,
    "policy": _ADAPT_POLICY,
    "policy_id": {"legacy": 0, "t4": 1, "t2t4": 2, "tmix": 3, "tmix4": 4, "tmix4s": 5, "tmix5": 6}.get(_ADAPT_POLICY, 0),
    "t2_thr": _ADAPT_T2_THR, "t2_c1_max": _ADAPT_T2_C1_MAX,
    "t4_thr": _ADAPT_T4_THR, "t4_c1_max": _ADAPT_T4_C1_MAX,
    "debug": os.environ.get("DSV41_ADAPT_DEBUG", "0") == "1",
    "check_decision": os.environ.get("DSV41_ADAPT_CHECK_DECISION", "0") == "1",
    "enabled": False, "pre_ok": False, "built": False, "G4": None,
    "moe_r4": None, "vpool": None, "scorer": None, "pin_score_np": None, "wconf": None,
    "t_cur": int(T),
    "rows_dev": None, "cap_dev": None, "t_host": None, "t_host_np": None, "t_host_ptr_t": None,
    "decision_obj": None,
    "vplans": None, "v_gen": 0, "aplan": None, "mplan": None, "p_cache": None, "mp_cache": None,
    "moe6_gen": None, "moe6_next_set": None, "plans_ready": False, "err": None,
    "stats": {"n": 0, "t4": 0, "t2": 0, "t1": 0, "t3": 0, "t5": 0},
}
_ADAPT["pre_ok"] = bool(
    _ADAPT["on"] and int(T) == 6 and GRAPH and MHC
    and not FUSE and not HOP_ON and not WO_B_LL and not SA_FLASHMLA
    and not MEGA_PROJECTION_SLOTS and not MEGA_HOP_B_SPLIT and not NO_MOE_POST
    and (not EG_ON or EG_NX_INK or EG_X_ON)
    and int(os.environ.get("DSV41_E2E_SPEC", "0") or 0) > 0
    and os.environ.get("DSV41_E2E_DRAFT", "0") not in ("", "0")
    and os.environ.get("DSV41_DRAFT_GRAPH", "0") == "1"
    and os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1"
    and os.environ.get("DSV41_SPEC_EAGER_GRAPHS", "3") == "3"
    and os.environ.get("DSV41_SPEC_BATCH_ARGMAX", "0") == "1"
    and os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1"
    and os.environ.get("DSV41_E2E_STEP_BARRIER", "") not in ("", "0")
    and os.environ.get("DSV41_DEVICE_CHAIN_MERGE_DRAFT", "1") == "1"
    and os.environ.get("DSV41_DRAFT_PREP_KERNEL", "1") == "1"
    and os.environ.get("DSV41_DRAFT_TABLES_GPU", "1") == "1"
    and os.environ.get("DSV41_E2E_STEP_RESET", "1") != "0"
    and os.environ.get("DSV41_RESET_SIDE_EARLY", "1") == "1"
    and os.environ.get("DSV41_P2P_BARRIER", "1") == "1"
    and os.environ.get("DSV41_RESET_ACTIVE_SET", "0") == "1"
    and os.environ.get("DSV41_RESET_MERGE_FILL", "0") == "1"
    and os.environ.get("DSV41_AFTER_TAIL_SIDE", "0") == "1"
    and os.environ.get("DSV41_RESET_WAIT_LATE", "0") == "1"
    and os.environ.get("DSV41_RESET_ACTIVE_DRAFT", "0") == "1"
    and os.environ.get("DSV41_RESET_ACTIVE_CHECK", "0") != "1"
    and os.environ.get("DSV41_POST_SIDE_LATE", "1") == "1"
    and os.environ.get("DSV41_SPEC_EAGER3_EARLY_DRAFT", "1") == "1"
    and os.environ.get("DSV41_STATIC_MOE_READY_SEND", "0") != "1"
    and os.environ.get("DSV41_MOE_SLOT", "0") != "1"
    and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
    and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
    and os.environ.get("DSV41_DRAFT_AUDIT", "0") != "1"
    and not os.environ.get("DSV41_E2E_DUMPS")
    and os.environ.get("DSV41_SPEC_DRAFT_RANK", "") in ("", None)
    and os.environ.get("DSV41_SPEC_LOGIT_AUDIT", "") in ("", None)
    and os.environ.get("DSV41_SPEC_GRAPH_ARGMAX", "0") != "1"
    and os.environ.get("DSV41_E2E_VERIFY_GPU_EVENTS", "0") != "1"
    and os.environ.get("DSV41_E2E_TFORCE", "0") == "0"
    and float(os.environ.get("DSV41_E2E_SPEC_TEMP", "0") or 0) == 0.0
    and (_ADAPT["force"] in (0, 4, 6)
         or (_ADAPT["force"] == 2 and _ADAPT["policy"] == "t2t4")
         or (_ADAPT["force"] in (1, 2, 3, 4, 5, 6) and _ADAPT["policy"] in ("tmix", "tmix4", "tmix4s", "tmix5")))
    and _ADAPT["policy"] in ("legacy", "t4", "t2t4", "tmix", "tmix4", "tmix4s", "tmix5")
    and (_ADAPT["policy"] == "legacy" or _ADAPT["runtime"])
    and (_ADAPT["policy"] == "legacy" or _ADAPT["score_mode"] == "conf_mean03")
    and _ADAPT["score_mode"] in ("conf3", "conf_min03", "conf_mean03")
)
if _ADAPT["on"] and _ADAPT["runtime"] and int(T) == 6:
    # (patch 03) device scalars: live rows for topk_route RT_ROWS and max_draft for the postn cap
    _ADAPT["rows_dev"] = torch.full((1,), int(T), dtype=torch.int32, device=dev)
    _ADAPT["cap_dev"] = torch.full((1,), int(T) - 1, dtype=torch.int32, device=dev)


def _adapt_build_variants():
    """Build one rows_variant(t_low) MoE per target layer (own ExchangePool + own kernels)."""
    if _ADAPT.get("runtime"):
        return   # patch 03: the T=6 build carries runtime live rows; no variant modules / exchange pool
    if not _ADAPT.get("pre_ok") or _ADAPT.get("built"):
        return
    try:
        _tlo = int(_ADAPT["t_low"])
        _slot = int(getattr(pool, "slot", 0) or 0)
        _vpool = Lm.ExchangePool(GROUP, dev, int(a.layers), slot_bytes=_slot)
        _r4 = [m.rows_variant(_tlo, _vpool) for m in moe]
        _ADAPT.update(moe_r4=_r4, vpool=_vpool, built=True)
        if RANK == 0:
            log("[adapt-t] built %d MoE variants (rows=%d, StaticMoE.rows_variant, own exchange pool slot=%d)"
                % (len(_r4), _tlo, _slot))
    except Exception as _e:
        _ADAPT.update(built=False, pre_ok=False, moe_r4=None, vpool=None, err="variant build: %r" % (_e,))
        if RANK == 0:
            log("[adapt-t] disabled at variant build: %r" % (_e,))


class _AdaptScorer:
    """Confidence-head score of the block's drafts, appended to the captured draft tail graph.

    Reference (checkpoint inference/model.py forward_head / patch 01's torch ops):
        x   = hc_pre(streams_out_stage2, h_pre_stage2)            # fp32 sum -> bf16 -> fp32
        emb = markov_head.embed([anchor, d0, d1, d2, d3])         # fp32 (markov_head.embed is fp32 here)
        conf = confidence_head.proj(cat(x, emb))                  # fp32, 5 values
    score = conf[3] (or a configurable aggregate of conf[0..3]).

    Patch 04: `run()` launches ONE fused Triton kernel (adapt_t_graph._adapt_fused_kernel) that does the
    whole chain above plus, in runtime-rows mode, the patch-03 threshold/force decision (rows_dev,
    cap_dev, mapped-pinned t_host).  Only preallocated tensors are touched: the kernel is captured in
    the draft tail graph, and the score is written straight to a mapped-pinned host scalar when
    available (no D2H copy node; falls back to a pinned D2H copy if mapped allocation fails)."""

    def __init__(self, _c, wconf, mw1, dm, dev):
        pre = _c.pre
        nrow = int(pre.n_draft)
        if nrow != 5:
            raise ValueError("adapt scorer expects n_draft == 5, got %r" % (nrow,))
        if int(mw1.shape[1]) != 256:
            raise ValueError("markov embed width %r != 256" % (int(mw1.shape[1]),))
        if int(HC) != 4:
            raise ValueError("adapt fused scorer expects HC == 4, got %r" % (int(HC),))
        hdim = int(HID)
        if hdim <= 0 or hdim % 1024 != 0:
            raise ValueError("adapt fused scorer expects HID divisible by BLOCK=1024, got %r" % (hdim,))
        self.pre = pre
        self.nrow = nrow
        self.mode = _ADAPT["score_mode"]
        self._mode_id = {"conf3": 0, "conf_min03": 1, "conf_mean03": 2}[self.mode]
        self.h_pre = dm["h_pre"][:nrow]
        if (not self.h_pre.is_contiguous() or tuple(self.h_pre.shape) != (nrow, int(HC))
                or self.h_pre.dtype != torch.float32):
            raise ValueError("draft stage-2 h_pre shape/dtype %s %s"
                             % (tuple(self.h_pre.shape), self.h_pre.dtype))
        self.so5 = dm["streams_out"].view(-1)[:nrow * int(HC) * hdim].view(nrow, int(HC), hdim)
        if self.so5.dtype != torch.bfloat16 or not self.so5.is_contiguous():
            raise ValueError("draft stage-2 streams_out view %s %s" % (tuple(self.so5.shape), self.so5.dtype))
        self.anchor = pre.anchor
        # tmix4/tmix4s/tmix5 (policy id 4/5/6) also read dt[3] (d3, row 4's markov embed id) and
        # tmix5 also dt[4] (d4, duplicate-draft feature) in the fused kernel
        _dt_n = 5 if int(_ADAPT.get("policy_id", 0)) in (4, 5, 6) else 4
        self.dt = pre.dt[:_dt_n]
        if (self.anchor.dtype != torch.int64 or self.dt.dtype != torch.int64
                or self.anchor.shape != (1,) or self.dt.shape != (_dt_n,) or not self.dt.is_contiguous()):
            raise ValueError("draft anchor/dt shape/dtype unexpected: %s %s / %s %s"
                             % (tuple(self.anchor.shape), self.anchor.dtype,
                                tuple(self.dt.shape), self.dt.dtype))
        self.wconf = wconf
        self.mw1 = mw1
        if (self.wconf.dtype != torch.float32 or not self.wconf.is_contiguous()
                or tuple(self.wconf.shape) != (hdim + 256,)):
            raise ValueError("confidence_head.proj shape/dtype %s %s"
                             % (tuple(self.wconf.shape), self.wconf.dtype))
        if self.mw1.dtype != torch.float32 or not self.mw1.is_contiguous():
            raise ValueError("markov embed dtype/contiguity %s %s" % (tuple(self.mw1.shape), self.mw1.dtype))
        self.score_dev = torch.empty((1,), dtype=torch.float32, device=dev)
        # mapped-pinned host float32 scalar: the fused kernel writes it directly (same bits as score_dev),
        # avoiding a D2H copy node in the captured tail graph.  alloc_mapped_pinned only builds int32/int64
        # views, so reinterpret its int32 word as float32.
        self.pin_score = torch.full((1,), float("nan"), dtype=torch.float32, pin_memory=True)
        self.score_host_ptr_t = None
        self._score_keep = None
        try:
            from target_commit_gpu import alloc_mapped_pinned
            _hi, _hd = alloc_mapped_pinned(1, torch.int32)
            if _hi is not None and _hd:
                _hi[0] = 0x7FC00000                 # float32 quiet NaN bits
                self.pin_score = _hi.view(torch.float32)
                self.score_host_ptr_t = torch.tensor([int(_hd)], dtype=torch.int64, device=dev)
                self._score_keep = _hi              # keep the host allocation alive
        except Exception:
            self.score_host_ptr_t = None
        # dummy pointer-typed tensors for unused kernel arguments (host mode has no decision tensors)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._decide = False
        self._dec_rows = None
        self._dec_cap = None
        self._dec_thost = None
        self._thr = 0.0
        self._force = 0
        self._t_high = int(T)
        self._t_low = int(_ADAPT.get("t_low", 4))
        self._policy = 0
        self._t2_thr = 0.85
        self._t2_c1_max = 0.80
        self._t4_thr = 0.90
        self._t4_c1_max = 1.20
        from adapt_t_graph import launch_fused_scorer
        self._launch_fn = launch_fused_scorer

    def set_decision(self, rows_dev, cap_dev, t_host_ptr_t, thresh, force,
                     t_high, t_low, policy=0, t2_thr=0.85, t2_c1_max=0.80,
                     t4_thr=0.90, t4_c1_max=1.20):
        """(patch 04) fold the patch-03 threshold/force decision into the fused scorer launch."""
        if rows_dev is None or cap_dev is None or t_host_ptr_t is None:
            raise ValueError("fused decision needs rows_dev/cap_dev/t_host_ptr_t")
        self._dec_rows = rows_dev
        self._dec_cap = cap_dev
        self._dec_thost = t_host_ptr_t
        self._thr = float(thresh)
        self._force = int(force)
        self._t_high = int(t_high)
        self._t_low = int(t_low)
        self._policy = int(policy)
        self._t2_thr = float(t2_thr)
        self._t2_c1_max = float(t2_c1_max)
        self._t4_thr = float(t4_thr)
        self._t4_c1_max = float(t4_c1_max)
        self._decide = True

    def run(self):
        self._launch_fn(
            self.h_pre, self.so5, self.mw1, self.wconf, self.anchor, self.dt,
            self.score_dev,
            self.score_host_ptr_t if self.score_host_ptr_t is not None else self._dummy_i64,
            self._dec_rows if self._dec_rows is not None else self._dummy_i32,
            self._dec_cap if self._dec_cap is not None else self._dummy_i32,
            self._dec_thost if self._dec_thost is not None else self._dummy_i64,
            hid=int(HID), hc=int(HC), emb=256, mode=self._mode_id,
            decide=(1 if self._decide else 0),
            write_score_host=(1 if self.score_host_ptr_t is not None else 0),
            thresh=self._thr, force=self._force,
            t_high=self._t_high, t_low=self._t_low,
            policy=self._policy,
            t2_thr=self._t2_thr, t2_c1_max=self._t2_c1_max,
            t4_thr=self._t4_thr, t4_c1_max=self._t4_c1_max)
        if self.score_host_ptr_t is None:
            self.pin_score.copy_(self.score_dev, non_blocking=True)


def _adapt_get_scorer(_c):
    sc = _ADAPT.get("scorer")
    if sc is not None:
        return sc
    sc = _AdaptScorer(_c, _ADAPT["wconf"], globals()["_MW1"], DRAFT_MOE[-1].w, dev)
    _ADAPT["scorer"] = sc
    _ADAPT["pin_score_np"] = sc.pin_score.numpy()
    return sc


def _adapt_prepare_plans_and_capture():
    """capture_graph hook (after the T=6 graphs): parse the variant + per-group reset blobs,
    pre-bind the variant modules, capture the T=4 verify graph (no execution) and enable it."""
    global _SX, _SR
    if _ADAPT.get("runtime"):
        return   # patch 03: single T=6 verify graph, runtime live rows
    if not (_ADAPT.get("pre_ok") and _ADAPT.get("built") and _ADAPT.get("moe_r4")):
        return
    try:
        from target_commit_gpu import ResetFillPlan
        if len(_SEGS) != 1:
            raise RuntimeError("adapt-t needs one verify segment, got %r" % (_SEGS,))
        torch.cuda.synchronize(dev)
        _r4 = _ADAPT["moe_r4"]
        _vp = []
        for _m in _r4:
            _pr = _reset_parse_module(_m.sk.reset_export(0), _RESET_TRIM_FLAG, _RESET_SKIP_ROUTED_FLAG,
                                      _RESET_SKIP_SA_PART_FLAG, _RESET_SKIP_ATTN_HCMIX_FLAG)
            if _pr is None:
                raise RuntimeError("variant reset blob layout unexpected")
            _vp.append(_pr)
        _vgen = [int(_m.sk.read_gen()) for _m in _r4]
        if len(set(_vgen)) != 1:
            raise RuntimeError("variant launch gens differ: %s" % (sorted(set(_vgen))[:8],))
        _vplans = []
        for _s in range(3):
            _recs = []
            for _pr2 in _vp:
                _recs.extend(_pr2[0])
                _recs.extend(_pr2[1][_s])
            _vplans.append(ResetFillPlan(_reset_record_blob(_recs), dev))
        # target reset groups: attention (launches in both verify graphs) vs T=6 MoE (T=6 blocks only)
        _mods = globals().get("_STEP_RESET_MODS") or []
        _mids = {id(x) for x in moe}
        _apr, _mpr = [], []
        for _m in _mods:
            _pr = _reset_parse_module(_m.sk.reset_export(0), _RESET_TRIM_FLAG, _RESET_SKIP_ROUTED_FLAG,
                                      _RESET_SKIP_SA_PART_FLAG, _RESET_SKIP_ATTN_HCMIX_FLAG)
            if _pr is None:
                raise RuntimeError("target reset blob layout unexpected")
            (_mpr if id(_m) in _mids else _apr).append(_pr)
        if not _apr or not _mpr:
            raise RuntimeError("adaptive reset groups empty (attn=%d moe=%d)" % (len(_apr), len(_mpr)))
        _aplans, _mplans = [], []
        for _s in range(3):
            _ra, _rm = [], []
            for _pr2 in _apr:
                _ra.extend(_pr2[0])
                _ra.extend(_pr2[1][_s])
            for _pr2 in _mpr:
                _rm.extend(_pr2[0])
                _rm.extend(_pr2[1][_s])
            _aplans.append(ResetFillPlan(_reset_record_blob(_ra), dev))
            _mplans.append(ResetFillPlan(_reset_record_blob(_rm), dev))
        _ADAPT.update(vplans=_vplans, v_gen=int(_vgen[0]), aplan=_aplans, mplan=_mplans,
                      p_cache={}, mp_cache={}, plans_ready=True)
        # pre-bind the variant MoE modules to the shared chain tensors (host only; capture stays launch-only)
        for _i, _v in enumerate(_r4):
            _v._serving = bool(_v.sk.layout().get("serving"))
            Lm._bind_x(_v, attn[_i].w["x_out"])
            _v.bind_streams(attn[_i].w["streams_out"].view(T, HC, HID))
            # mirror _sublayer's emb argument: under (GATE_ON or EG_NX_INK) the Engram-host MoE gets emb=None
            # (the attention gathers the kv and the MoE gate reads eg_kv), so its graph has no eg_emb tensor
            # map; rebinding eg_emb there raises KeyError.  Only the legacy path passes EG_EMB to the MoE.
            _emb = (None if ((GATE_ON or EG_NX_INK) and EG_ON and _i in EG_HOST) else EG_EMB.get(_i))
            if _emb is not None and _v.binds.get("eg_emb") != _emb.data_ptr():
                _v._rb("eg_emb", _emb.data_ptr())
        _old_sub = list(SUB)
        _old_sx, _old_sr = _SX, _SR
        _prepare_sublayers(moe_list=_r4)
        try:
            _g4 = torch.cuda.CUDAGraph()
            if GRAPH_PDL:
                _g4.register_capture_end_hook(
                    lambda graph, _n=a.layers: _pdl_edges(graph, cross_layer_edges=_n, verify_argmax=False))
            with torch.cuda.graph(_g4):
                _SX, _SR = _seg_entry(0)
                _segment(0, a.layers - 1)
                if _DEV_CHAIN_ON:
                    _dev_chain_qd_tail()
                if _EAGER_GRAPHS_ON:
                    _eager_argmax_tail()
            _ADAPT["G4"] = _g4
        finally:
            SUB[:] = _old_sub
            _SX, _SR = _old_sx, _old_sr
        if RANK == 0:
            log("[adapt-t] %d MoE variants ready; T=%d verify graph captured; variant reset plans ready "
                "(v_gen=%d); target reset groups attn=%d moe=%d"
                % (len(_r4), int(_ADAPT["t_low"]), int(_vgen[0]), len(_apr), len(_mpr)))
    except Exception as _e:
        _ADAPT.update(pre_ok=False, built=False, G4=None, plans_ready=False,
                      vplans=None, aplan=None, mplan=None, p_cache=None, mp_cache=None,
                      err="plan/capture: %r" % (_e,))
        if RANK == 0:
            log("[adapt-t] disabled at plan/capture: %r" % (_e,))


def _adapt_target_plan(sa, s6):
    from target_commit_gpu import ResetFillPlan
    key = (int(sa) % 3, int(s6) % 3)
    cache = _ADAPT.setdefault("p_cache", {})
    p = cache.get(key)
    if p is None:
        p = ResetFillPlan.concat([_ADAPT["aplan"][key[0]], _ADAPT["mplan"][key[1]]])
        cache[key] = p
    return p


def _adapt_merged_fill_plan(dg):
    from target_commit_gpu import ResetFillPlan
    sa = _RESET_ACTIVE["next_set"] % 3
    s6 = _ADAPT.get("moe6_next_set")
    s6 = sa if s6 is None else int(s6) % 3
    aligned = globals().get("_DRAFT_RESET_ALIGNED")
    if aligned is not None:
        dplan = aligned[sa]
    else:
        dplan = getattr(dg, "_reset_plan", None)
    if dplan is None or not getattr(dplan, "n_chunks", 0):
        return None
    key = (sa, s6, id(dplan))
    cache = _ADAPT.setdefault("mp_cache", {})
    ent = cache.get(key)
    if ent is None:
        ent = ResetFillPlan.concat([_ADAPT["aplan"][sa], _ADAPT["mplan"][s6], dplan])
        cache.clear()
        cache[key] = ent
    return ent


def _adapt_reset_variants():
    """Reset the variant modules' non-exchange entries + the exchange set the upcoming T=4 launch
    reads/writes (their own launch gen parity), then order every rank's fill before any launch."""
    plans = _ADAPT.get("vplans")
    if not plans:
        raise RuntimeError("adapt-t: variant reset plans missing")
    _ADAPT["vplans"][(_ADAPT["v_gen"] + 1) % 3].launch()
    if WORLD > 1:
        _p2p_barrier().barrier(5)


def _adapt_decide(_P=None):
    if _ADAPT.get("runtime", False):
        return int(_ADAPT["t_cur"])
    if not _ADAPT.get("enabled", False) or _ADAPT.get("G4") is None:
        _ADAPT["t_cur"] = int(T)
        return int(T)
    t = int(T)
    _force = int(_ADAPT.get("force", 0) or 0)
    _s = float("nan")
    _pn = _ADAPT.get("pin_score_np")
    if _pn is not None:
        _s = float(_pn[0])   # read even under force: debug logs the real score (patch 03)
    if _force in (4, 6):
        t = _force
    else:
        if math.isfinite(_s) and _s <= float(_ADAPT["thresh"]):
            t = int(_ADAPT["t_low"])
    _ADAPT["t_cur"] = t
    _st = _ADAPT["stats"]
    _st["n"] = int(_st["n"]) + 1
    if t != int(T):
        _st["t4"] = int(_st["t4"]) + 1
    if _ADAPT.get("check_decision", False):
        _all = [None] * WORLD
        dist.all_gather_object(_all, int(t), group=GROUP)
        if len(set(_all)) != 1:
            raise RuntimeError("adapt-t: ranks disagree on verify T: %s" % (_all,))
    if _ADAPT.get("debug", False) and RANK == 0:
        log("[adapt-t] P=%s score=%s thr=%+.4f%s -> T=%d%s"
            % (_P, ("%.5f" % _s) if math.isfinite(_s) else str(_s), float(_ADAPT["thresh"]),
               " auto" if _ADAPT.get("thresh_auto", False) else "", t,
               " (force)" if _force else ""))
    return t


def _adapt_get_decision(_sc):
    """(patch 03/04) runtime rows: the fused scorer launch performs the decision too, so DeviceDecision is
    a no-op placeholder (launched right after _sc.run() by the tail wrapper, keeping its pointer semantics)."""
    dec = _ADAPT.get("decision_obj")
    if dec is not None:
        return dec
    from adapt_t_graph import DeviceDecision
    fused = bool(_ADAPT.get("runtime", False))
    if fused:
        _sc.set_decision(_ADAPT["rows_dev"], _ADAPT["cap_dev"], _ADAPT["t_host_ptr_t"],
                         _ADAPT["thresh"], _ADAPT["force"], int(T), int(_ADAPT["t_low"]),
                         policy=int(_ADAPT.get("policy_id", 0)),
                         t2_thr=float(_ADAPT["t2_thr"]), t2_c1_max=float(_ADAPT["t2_c1_max"]),
                         t4_thr=float(_ADAPT["t4_thr"]), t4_c1_max=float(_ADAPT["t4_c1_max"]))
    dec = DeviceDecision(_sc.score_dev, _ADAPT["rows_dev"], _ADAPT["cap_dev"],
                         _ADAPT["t_host_ptr_t"], _ADAPT["thresh"], _ADAPT["force"],
                         int(T), int(_ADAPT["t_low"]), fused=fused)
    _ADAPT["decision_obj"] = dec
    return dec


def _adapt_read_decision(_P=None):
    """(patch 03) after the verify synchronize: read the device-written T (mapped pinned, no copy/sync)."""
    if not (_ADAPT.get("enabled", False) and _ADAPT.get("runtime", False)):
        return int(_ADAPT["t_cur"])
    if ((_FAST_POST_REPLAY or _HOST_LOOP_TRIM) and not _ADAPT.get("check_decision", False)
            and not _ADAPT.get("debug", False)
            and _ADAPT.get("policy", "legacy") in ("tmix", "tmix4", "tmix4s")
            and int(_ADAPT.get("force", 0) or 0) == 0):
        # same value / allowed set (tmix policies: 1..T) / stats / t_cur as the full path below
        _tcap = int(T)
        _t = _tcap
        try:
            _tnp = _ADAPT.get("t_host_np")
            if _tnp is not None:
                _t = int(_tnp[0])
            else:
                _t = int(_ADAPT["rows_dev"].item())
        except Exception:
            _t = _tcap
        if _t < 1 or _t > _tcap:
            _t = _tcap
        _ADAPT["t_cur"] = _t
        _st = _ADAPT["stats"]
        _st["n"] = int(_st["n"]) + 1
        if _t != _tcap:
            _st["t4"] = int(_st["t4"]) + 1
        if _t <= 5:
            _kk = _TT_KEYS[_t]
            _st[_kk] = int(_st.get(_kk, 0)) + 1
        return _t
    t = int(T)
    try:
        _tnp = _ADAPT.get("t_host_np")
        if _tnp is not None:
            t = int(_tnp[0])
        else:
            t = int(_ADAPT["rows_dev"].item())
    except Exception:
        t = int(T)
    _allowed = {int(_ADAPT["t_low"]), int(T)}
    if _ADAPT.get("policy", "legacy") == "t2t4" or int(_ADAPT.get("force", 0) or 0) == 2:
        _allowed.add(2)
    if _ADAPT.get("policy", "legacy") in ("tmix", "tmix4", "tmix4s", "tmix5"):
        _allowed = set(range(1, int(T) + 1))   # tmix / tmix4 / tmix4s / tmix5 emit T in {1..T}
    if t not in _allowed:
        t = int(T)   # golden-safe fallback: unknown / corrupt / non-finite decision -> T=6
    _ADAPT["t_cur"] = t
    _st = _ADAPT["stats"]
    _st["n"] = int(_st["n"]) + 1
    if t != int(T):
        _st["t4"] = int(_st["t4"]) + 1
    for _tt in (1, 2, 3, 4, 5):
        if t == _tt:
            _kk = "t%d" % _tt
            _st[_kk] = int(_st.get(_kk, 0)) + 1
    if _ADAPT.get("check_decision", False):
        _all = [None] * WORLD
        dist.all_gather_object(_all, int(t), group=GROUP)
        if len(set(_all)) != 1:
            raise RuntimeError("adapt-t: ranks disagree on verify T: %s" % (_all,))
    if _ADAPT.get("debug", False) and RANK == 0:
        _s = float("nan")
        try:
            _sc = _ADAPT.get("scorer")
            if _sc is not None:
                _s = float(_sc.pin_score.numpy()[0])
        except Exception:
            pass
        _pext = ""
        if _ADAPT.get("policy", "legacy") in ("tmix", "tmix4", "tmix4s", "tmix5"):
            _pext = " policy=%s" % _ADAPT["policy"]
        elif _ADAPT.get("policy", "legacy") != "legacy":
            _pext = (" policy=%s t2(mean<=%.3f&c1<=%.3f) t4(mean<=%.3f&c1<=%.3f)"
                     % (_ADAPT["policy"], float(_ADAPT["t2_thr"]), float(_ADAPT["t2_c1_max"]),
                        float(_ADAPT["t4_thr"]), float(_ADAPT["t4_c1_max"])))
        log("[adapt-t] P=%s score=%s thr=%+.4f%s -> T=%d (device%s%s)"
            % (_P, ("%.5f" % _s) if math.isfinite(_s) else str(_s), float(_ADAPT["thresh"]),
               " auto" if _ADAPT.get("thresh_auto", False) else "", t,
               " force" if int(_ADAPT.get("force", 0) or 0) else "", _pext))
    return t


def _adapt_activate():
    """Called in the spec setup after _EAGER3 / _HEAD_IN_POST are resolved: final guards + weights."""
    _ADAPT["enabled"] = False
    _ADAPT["host_wait"] = False
    _ADAPT["t_cur"] = int(T)
    if not _ADAPT.get("on"):
        return
    if _ADAPT.get("runtime", False):
        # (patch 03) device runtime-rows dispatch: one T=6 verify graph, decision kernel in the draft tail
        _rwhy = None
        if not _ADAPT.get("pre_ok"):
            _rwhy = _ADAPT.get("err") or "preconditions (see build log)"
        elif not _EAGER3["on"] or _EAGER3["audit"]:
            _rwhy = "needs the level-3 eager-graphs path (non-audit)"
        elif _HEAD_IN_POST["on"]:
            _rwhy = "not with DSV41_SPEC_HEAD_IN_POSTVERIFY"
        elif not (_DEV_CHAIN and _DEV_CHAIN_ON and _EAGER_GRAPHS_DRAFT):
            _rwhy = "needs the device chain with the draft head graph"
        elif _ADAPT.get("rows_dev") is None or _ADAPT.get("cap_dev") is None:
            _rwhy = "rows_dev/cap_dev missing (T != 6?)"
        elif not math.isfinite(float(_ADAPT["thresh"])):
            _rwhy = "non-finite threshold"
        elif (_ADAPT.get("policy", "legacy") != "legacy"
              and not all(math.isfinite(float(_ADAPT[_k])) for _k in
                          ("t2_thr", "t2_c1_max", "t4_thr", "t4_c1_max"))):
            _rwhy = "non-finite policy threshold"
        if _rwhy is None:
            try:
                from target_commit_gpu import alloc_mapped_pinned
                _th, _td = alloc_mapped_pinned(1, torch.int32)
                if _th is None or not _td:
                    raise RuntimeError("alloc_mapped_pinned failed")
                _th.zero_()
                _ADAPT["t_host"] = _th
                _ADAPT["t_host_np"] = _th.numpy()
                _ADAPT["t_host_ptr_t"] = torch.tensor([int(_td)], dtype=torch.int64, device=dev)
                with safe_open(os.path.join(a.checkpoint, idx["mtp.2.confidence_head.proj.weight"]), "pt") as _h:
                    _wc = _h.get_tensor("mtp.2.confidence_head.proj.weight")
                _wc = _wc.to(dev, dtype=torch.float32).reshape(-1).contiguous()
                if tuple(_wc.shape) != (HID + 256,):
                    raise ValueError("confidence_head.proj shape %s" % (tuple(_wc.shape),))
                _ADAPT["wconf"] = _wc
            except Exception as _e:
                _rwhy = "runtime init failed: %r" % (_e,)
        if _rwhy is not None:
            if RANK == 0:
                log("[adapt-t] requested (DSV41_ADAPT_VERIFY=1 runtime_rows) but disabled: %s" % _rwhy)
            return
        _ADAPT["enabled"] = True
        if RANK == 0:
            if _ADAPT.get("policy", "legacy") == "legacy":
                log("[adapt-t] ENABLED (runtime rows): verify T in {%d,%d} via fused scorer+decision kernel in the draft tail "
                    "(score %s, thr=%+.4f%s, force=%s); single T=6 verify graph, topk_route runtime rows; no host draft-tail wait"
                    % (int(_ADAPT["t_low"]), int(T), _ADAPT["score_mode"], float(_ADAPT["thresh"]),
                       " auto" if _ADAPT.get("thresh_auto", False) else "", str(_ADAPT["force"] or "auto")))
            elif _ADAPT["policy"] in ("tmix", "tmix4", "tmix4s", "tmix5"):
                log("[adapt-t] ENABLED (runtime rows, policy %s): verify T in {1,2,3,4,5,6} via fused scorer+decision kernel "
                    "in the draft tail (lossless precedence rules calibrated on conf_opt320 T=6 dump%s; force=%s); "
                    "single T=6 verify graph, topk_route runtime rows; no host draft-tail wait"
                    % (_ADAPT["policy"],
                       "+row4 pair rules" if _ADAPT["policy"] in ("tmix4", "tmix4s") else ("+row4 pair rules +tmix5 extra rules" if _ADAPT["policy"] == "tmix5" else ""),
                       str(_ADAPT["force"] or "auto")))
            else:
                _lv = "{2,4,6}" if _ADAPT["policy"] == "t2t4" else "{4,6}"
                log("[adapt-t] ENABLED (runtime rows, policy %s): verify T in %s via fused scorer+decision kernel in the draft tail "
                    "(mean03/c1: T2 mean<=%.3f & c1<=%.3f; T4 mean<=%.3f & c1<=%.3f; force=%s); "
                    "single T=6 verify graph, topk_route runtime rows; no host draft-tail wait"
                    % (_ADAPT["policy"], _lv, float(_ADAPT["t2_thr"]), float(_ADAPT["t2_c1_max"]),
                       float(_ADAPT["t4_thr"]), float(_ADAPT["t4_c1_max"]), str(_ADAPT["force"] or "auto")))
        return
    _why = None
    if not _ADAPT.get("pre_ok"):
        _why = _ADAPT.get("err") or "preconditions (see build log)"
    elif not (_ADAPT.get("built") and _ADAPT.get("plans_ready") and _ADAPT.get("G4") is not None):
        _why = "variant build / G4 capture / reset plans"
    elif not _EAGER3["on"] or _EAGER3["audit"]:
        _why = "needs the level-3 eager-graphs path (non-audit)"
    elif _HEAD_IN_POST["on"]:
        _why = "not with DSV41_SPEC_HEAD_IN_POSTVERIFY"
    # (patch 02) DSV41_POSTN_DEV is allowed: PostNState.set_cap caps the device accept count per block.
    elif not (_DEV_CHAIN and _DEV_CHAIN_ON and _EAGER_GRAPHS_DRAFT):
        _why = "needs the device chain with the draft head graph"
    elif not _POST_SIDE_LATE or not _RESET_WAIT_LATE_ON:
        _why = "needs DSV41_POST_SIDE_LATE + DSV41_RESET_WAIT_LATE"
    elif not _reset_side_enabled():
        _why = "needs DSV41_RESET_SIDE_EARLY"
    elif not math.isfinite(float(_ADAPT["thresh"])):
        _why = "non-finite threshold"
    if _why is None:
        try:
            with safe_open(os.path.join(a.checkpoint, idx["mtp.2.confidence_head.proj.weight"]), "pt") as _h:
                _wc = _h.get_tensor("mtp.2.confidence_head.proj.weight")
            _wc = _wc.to(dev, dtype=torch.float32).reshape(-1).contiguous()
            if tuple(_wc.shape) != (HID + 256,):
                raise ValueError("confidence_head.proj shape %s" % (tuple(_wc.shape),))
            _ADAPT["wconf"] = _wc
        except Exception as _e:
            _why = "confidence head load failed: %r" % (_e,)
    if _why is not None:
        if RANK == 0:
            log("[adapt-t] requested (DSV41_ADAPT_VERIFY=1) but disabled: %s" % _why)
        return
    _ADAPT["enabled"] = True
    _ADAPT["host_wait"] = True   # patch 01 host-decided path waits the draft tail for the pinned score
    if RANK == 0:
        log("[adapt-t] ENABLED: verify T in {%d,%d} via mtp.2.confidence_head (%s, thr=%+.4f%s, force=%s); "
            "G4 verify graph captured; variant exchange pool + per-group reset plans ready"
            % (int(_ADAPT["t_low"]), int(T), _ADAPT["score_mode"], float(_ADAPT["thresh"]),
               " auto" if _ADAPT.get("thresh_auto", False) else "", str(_ADAPT["force"] or "auto")))


# one region per layer kernel (attention, MoE) that has an exchange; the first take sets the slot size
pool = Lm.ExchangePool(GROUP, dev, 2 * a.layers + 4 + (3 * a.layers + 8 if FUSE else 0) + (a.layers if (WO_B_LL and WO_B_POST) else 0) + (a.layers if (WO_B_LL and WO_B_FUSE_POST) else 0) + (a.layers if SA_FLASHMLA_OQ else 0), slot_bytes=(10 << 20) if FUSE else int(os.environ.get("DSV41_E2E_POOL_SLOT", "0")))   # DSV41_E2E_POOL_SLOT: larger regions for steps of more than six tokens
pool.take(int(a.pool_mb * 2**20))

attn, moe = [], []
# One window table for every attention layer. window_tables is a pure function of this step's positions, and all
# layers read the same positions, so a per-layer call recomputes the same [T] and [T, W] tables 40 times: measured
# 105 us of host time each (attn's host side is 135 us a launch against the MoE's 20). They are one set of buffers
# here, rebound into each layer (StaticAttn._rb: the mechanism bind_pools uses) and filled once in step(). Values
# are identical, so the numbers cannot move.
SHARE_TABLES = os.environ.get("DSV41_E2E_SHARE_TABLES", "1") != "0"
# SA_FLASHMLA / timing: one host sync for the step position (not per layer).
STEP_POS = int(positions[0].item())
# (13.ar.163/174, ported from e2e_decode_pin162) DSV41_E2E_HP_TABLES_HOST=1 replaces the device-side
# window_tables derivation (about ten pointwise kernels + two copies, inside the timed bracket) with ONE
# async H2D copy from a pinned host buffer built once from STEP_POS. Values are identical by construction
# (demo.py window_tables: loc = t*W + p%W, rows = t*W + (p-j)%W); pin gated 7769/7769 and -18.4 us step.
_HP_TABLES_HOST = os.environ.get("DSV41_E2E_HP_TABLES_HOST", "1") != "0"
_HP_TAB_PIN = None
_HP_TAB_BUF = None
# (rebuild 2026-12-09) DSV41_E2E_POS_ADVANCE=1: every step() call advances the position by one, i.e.
# the harness generates consecutive tokens instead of replaying one steady-state step. See _pos_advance.
_POS_ADV = os.environ.get("DSV41_E2E_POS_ADVANCE", "0") != "0"
# (rebuild 2026-12-09) DSV41_E2E_GEN=<n>: n real autoregressive steps -- the sampled token becomes the
# next step's input, so this measures TPOT (including the sampler, which a serving loop pays too).
_GEN_N = int(os.environ.get("DSV41_E2E_GEN", "0"))
_POS_CUR = [STEP_POS]                            # the position the next step will run at
_W_TAB = 0                                       # the window ring's width, filled where TABLES is built
_GEN_PENDING = [False]                           # the generation loop advances the position itself


def _advance_pos():
    """One token further: the device positions, and the window table's rows for the new position."""
    _POS_CUR[0] += 1
    positions.add_(1)
    if _HP_TAB_PIN is not None:
        _w = _W_TAB
        _p0 = _POS_CUR[0]
        _loc = [t * _w + (_p0 % _w) for t in range(T)]
        _rows = [t * _w + ((_p0 - j) % _w) for t in range(T) for j in range(_w)]
        _HP_TAB_PIN.copy_(torch.tensor(_loc + _rows, dtype=torch.int32))
TABLES = None
if SHARE_TABLES:
    TABLES = {"positions": positions, "window_loc": torch.zeros(T, dtype=torch.int32, device=dev),
              "window_rows": torch.zeros(T, Lm.attn_demo.W, dtype=torch.int32, device=dev)}
    if SA_MEGA_DSM:
        TABLES["window_lengths"] = torch.zeros_like(positions, dtype=torch.int32)
    _W_TAB = int(Lm.attn_demo.W)                 # POS_ADVANCE rebuilds the tables with the same width
    if _HP_TABLES_HOST and "window_lengths" not in TABLES:
        # one pinned [T + T*W] int32 buffer: window_loc and window_rows become views of one device buffer
        _W = int(Lm.attn_demo.W)
        _loc = [t * _W + (STEP_POS % _W) for t in range(T)]
        _rows = [t * _W + ((STEP_POS - j) % _W) for t in range(T) for j in range(_W)]
        _tb = torch.zeros(T + T * _W, dtype=torch.int32, device=dev)
        TABLES["window_loc"] = _tb[:T]
        TABLES["window_rows"] = _tb[T:].view(T, _W)
        _HP_TAB_PIN = torch.tensor(_loc + _rows, dtype=torch.int32).pin_memory()
        _HP_TAB_BUF = _tb
t0 = time.perf_counter()
_phase_t = {}
# Every compiled RoPE/cache table must cover the full requested trajectory.
_spec_capacity = int(os.environ.get("DSV41_E2E_SPEC_WARM", "0")) + 6 * int(os.environ.get("DSV41_E2E_SPEC", "0"))
_RUN_MAX_POS = pos + max(8, _GEN_N, _spec_capacity) + T + 16
if RANK == 0:
    log("[capacity] start=%d requested_last=%d graph_rows=%d" % (pos, _RUN_MAX_POS, T))
def _ph(k, t):
    _phase_t[k] = _phase_t.get(k, 0.0) + (time.perf_counter() - t)
# -- MoE weight prefetch: 1.8 s of the 2.0 s a StaticMoE takes is reading its weights (measured, [moe-ph]). The
# reads are independent per layer, so run them ahead on a small pool and hand each layer its tensors through
# weights_from=. DSV41_E2E_PREFETCH=0 turns it off; DSV41_E2E_PREFETCH_W is the pool size (default 4).
_PF_W = int(os.environ.get("DSV41_E2E_PREFETCH_W", "4"))
_PF_ON = os.environ.get("DSV41_E2E_PREFETCH", "1") != "0" and _PF_W > 0
_pf_pool, _pf_fut = None, {}
if _PF_ON:
    import concurrent.futures as _cf
    _pf_pool = _cf.ThreadPoolExecutor(max_workers=_PF_W, thread_name_prefix="moe-prefetch")
    _pf_fut = {L: _pf_pool.submit(Lm.PrefetchedWeights, L, a.checkpoint, WORLD, RANK, dev) for L in range(a.layers)}
for L in range(a.layers):
    _t_ph = time.perf_counter()
    _head = L == a.layers - 1 and a.layers == 40
    _pdl_l = bool(a.pdl)
    _egattn = None
    if (GATE_ON or EG_NX_INK) and EG_ON and L in EG_HOST:   # (12.59.5) this host attention gathers the next Engram layer's kv
        _kvv, _kvkeep, _kvmc = Lm.engram_kv_buffer(WORLD, dev, GROUP)
        EG_KV[L] = (_kvv, _kvkeep, _kvmc)
        _egattn = (_kvv, _kvmc, L + 1)
    # (FINDINGS 12.59.6) the Engram kv's generation: the attention kernel writes it, the gate reads it, both on the
    # device (% 3). Only the Engram layers: a layer with no kv has nothing to index.
    sa = Lm.StaticAttn(L, a.checkpoint, RANK, WORLD, dev, a.out, _RUN_MAX_POS, sources, _pdl_l, pool, None,
                       mhc=MHC, stats=False, engram_kv=_egattn, weights_from=None,
                       step_gen=(STEP_GEN if (_egattn is not None or L in EG_HOST) else None),
                       # (SA idle-row exit, default off) runtime live-row scalar for sparse_attn (RT_ROWS)
                       rows_tensor=(_ADAPT["rows_dev"] if (_ADAPT.get("pre_ok") and _ADAPT.get("runtime")
                                                           and os.environ.get("DSV41_SA_IDLE_EXIT", "0") == "1")
                                    else None))
    _ph("StaticAttn", _t_ph)
    if RANK == 0 and L in (0, 2) and os.environ.get("DSV41_E2E_PTR_TL"):
        _wc = sa.w.get("window_cache")
        log("[tl] built L%d wc_ptr=%s" % (L, int(_wc.data_ptr()) if _wc is not None else -1))
    _t_ph = time.perf_counter()
    if TABLES is not None:
        shared = {k: v for k, v in TABLES.items() if k in sa.w}
        if len(shared) == len(TABLES):
            sa.w.update(shared)
            for k, v in shared.items():
                # SA_FLASHMLA drops sparse_attn, so window_rows is host-only (not in the kernel).
                if SA_FLASHMLA and k == "window_rows":
                    continue
                sa._rb(k, v.data_ptr())
            sa.tables_shared = True
        elif RANK == 0:
            log(f"  L{L}: window tables not shared (missing {sorted(set(TABLES) - set(shared))})")
    attn.append(sa)
    # the last layer's MoE also computes the head (norm.weight): its post makes the head's input
    head = _head
    # An Engram host computes the gate AFTER its post, so its own x_out is stale: norm_next is off and the next
    # attention's x is re-derived on the host from streams_eg (eg_next_x). StaticMoE asserts exactly that pair.
    _noeng = os.environ.get("DSV41_E2E_EG_HOST_NOENGRAM", "0") != "0"   # isolation: the host MoE as a plain hop layer
    en = bool(EG_ON and L in EG_HOST) and not _noeng
    # (12.59.6, fixed) the kv's generation index: only the TENSOR kv has one. With DSV41_ENGRAM=1 the MoE gathers the kv
    # itself and the buffer is that launch's own output -- there is nothing to index, and engram_gate_layer asserts
    # exactly that (gen needs kv a graph tensor). Passing it anyway broke every Engram host on the default path
    # ("engram_gate_layer: gen is the tensor-kv path without NX"), measured on L0 of a 2-layer run.
    _kv = EG_KV[L][0] if (_egattn is not None and not _noeng) else None
    if L == a.layers - 1 and os.environ.get("DSV41_E2E_DRAFT", "0") != "0":
        # (13.ar.290) THE DSPARK DRAFT LAYERS' BUILD TEST: the same swa layer with the mtp.N tensors and a draft cfg
        # (compress_ratios all 0). Attention only; the draft MoE wiring is the next step.
        _dcfg = dict(cfg)
        _dcfg["compress_ratios"] = [0, 0, 0]
        _dcfg["kv_source_layers"] = []
        _dcfg["index_source_layers"] = []
        _dcfg["candidate_source_layer"] = -1
        _dsources = Lm.Sources(_dcfg)
        _dpool = Lm.ExchangePool(GROUP, dev, 8, slot_bytes=int(os.environ.get("DSV41_E2E_POOL_SLOT", "0")) or (9 << 20))   # (13.ar.293) the draft stages' own exchange regions; a fixed 4 MB slot (the head's logits exchange)
        DRAFT = []
        DRAFT_MOE = []
        if RANK == 0:
            log("[draft-dbg] cfg cr=%s kvsrc=%s idxsrc=%s csrc=%s keys=%d" %
                (_dcfg["compress_ratios"][:4], _dcfg.get("kv_source_layers"), _dcfg.get("index_source_layers"),
                 _dcfg.get("candidate_source_layer"), len(_dcfg)))
        # (13.ar.339) THE OFFICIAL S wo_a ARITHMETIC: model.py keeps wo_a in bf16 (the loader folds the fp8
        # scales in) and never act_quants o; DSV41_WO_A_BF16 gives the kernel that path (o written bf16, gemm_tile
        # instead of the e4m3 o_q + gemm_fp8_tile). Scoped to the draft builds (the main layers are built already).
        # (13.ar.475) the draft stages keep the legacy 528-byte window KV and the ROTATED
        # bf16 wo_a epilogue even when the target layers run V4 KV and the raw inverse-RoPE
        # one: static_megakernel.py:1008 admits only that pair for a full-context draft.
        _nkv_saved = os.environ.pop("DSV41_SA_MEGA_NATIVE_KV", None)
        _rope_saved = os.environ.pop("DSV41_WOA_INVERSE_ROPE", None)
        # (13.ar.493) the draft full-context path needs the internal sparse attention
        _sfl_saved = [os.environ.pop(k, None) for k in
                      ("DSV41_SA_FLASHMLA", "DSV41_SA_FLASHMLA_OQ", "DSV41_WO_B_LL", "DSV41_E2E_HOP")]
        _woa_bf16_old = os.environ.get("DSV41_WO_A_BF16")
        if os.environ.get("DSV41_E2E_DRAFT_WOA_BF16", "1") != "0":
            os.environ["DSV41_WO_A_BF16"] = "1"
        # DSV41_SPEC_DRAFT_SMALL_GRID=1 (default off; draft_small_grid.py): the six stages are built from the FIVE-row copy
        # of the layer module (Lm.layer_module(5): their own *_t5 build directories), so the per-row nodes have five-row
        # grids and task lists while the target keeps its six-row kernels. It applies to the draft graph with the prefix-KV
        # writers and the incremental refill (the other draft paths run the stages over T rows); elsewhere it is ignored.
        DRAFT_SMALL_GRID = os.environ.get("DSV41_SPEC_DRAFT_SMALL_GRID", "0") == "1"
        _small_why = None
        if DRAFT_SMALL_GRID and not (os.environ.get("DSV41_DRAFT_GRAPH", "0") == "1"
                                     and os.environ.get("DSV41_DRAFT_KV_WRITER", "full") == "writer"
                                     and os.environ.get("DSV41_DRAFT_REFILL_MODE", "full") == "incremental"
                                     and os.environ.get("DSV41_E2E_DRAFT_CTL", "0") == "0"
                                     and os.environ.get("DSV41_E2E_DRAFT_L0W", "0") == "0"
                                     and os.environ.get("DSV41_DRAFT_AUDIT", "0") != "1"):
            _small_why = ("ignored: it needs DSV41_DRAFT_GRAPH=1, the KV writer (DSV41_DRAFT_KV_WRITER=writer), the "
                          "incremental refill (DSV41_DRAFT_REFILL_MODE=incremental) and no draft control or audit")
        _DL = Lm.layer_module(5) if (DRAFT_SMALL_GRID and _small_why is None) else Lm
        if DRAFT_SMALL_GRID and RANK == 0:
            log("[draft-small-grid] " + (_small_why if _small_why else "on: the draft stages are built from the five-row module copy"))
        for _st in range(3):
            if RANK == 0:
                log("[draft-dbg] building stage %d (mtp.%d)" % (_st, _st))
            _t_d = time.perf_counter()
            _pfx = os.environ.get("DSV41_E2E_DRAFT_PREFIX") or ("mtp.%d" % _st)
            # (13.ar.292b) a DISTINCT out dir: the draft stages reuse layer indices 0..2, whose attn0..2 build dirs
            # are the main layers' -- sharing them corrupted the module load (SIGSEGV in _load_static).
            _dout = os.path.join(a.out, "draft")
            os.makedirs(_dout, exist_ok=True)
            _d = _DL.StaticAttn(_st, a.checkpoint, RANK, WORLD, dev, _dout, _RUN_MAX_POS, _dsources, bool(a.pdl), _dpool, None,
                               mhc=MHC, stats=False, name_prefix=_pfx, cfg_override=_dcfg)
            _ph("DraftAttn", _t_d)
            if DRAFT_SMALL_GRID:
                # the prefix-KV writers stay six-row and share the stage window cache; its graph takes T rows of the cache
                # (static_megakernel.kv_post_layer), so the stage gets a six-row one now, rebound as the serving pool is.
                # The ring is its first W rows at either size; a five-row stage never reads or writes the sixth slice.
                _wc6 = _d.w["window_cache"].new_zeros((T,) + tuple(_d.w["window_cache"].shape[1:]))
                _d.w["window_cache"] = _wc6
                _d._rb("window_cache", _wc6.data_ptr())
                # DraftHead owns these tables; the six-row writer stand-ins are separate objects.
                # Otherwise StaticAttn.run rebuilds per-token tables and overwrites W+t staging rows.
                _d.tables_shared = True
            if RANK == 0 and _st == 0:
                # (13.ar.335) the draft attention s weights: fp8 value magnitudes (packed bytes) vs the checkpoint s
                _ww = {k: v for k, v in _d.w.items() if k.endswith("_weight") and v.dtype == torch.uint8}
                log("[draft-dbg] attn0 fp8 values absmean " + ", ".join(
                    "%s %.1f" % (k, float(v.view(torch.float8_e4m3fn).float().abs().mean())) for k, v in sorted(_ww.items())))
                _ss = {k: v for k, v in _d.w.items() if k.endswith("_scales")}
                log("[draft-dbg] attn0 scales bytes " + ", ".join(
                    "%s %s" % (k, [int(x) for x in v.flatten()[:4]]) for k, v in sorted(_ss.items())))
                log("[draft-dbg] attn0 q_norm absmean %.4f kv_norm %.4f sink %s" % (
                    float(_d.w["q_norm_weight"].float().abs().mean()), float(_d.w["kv_norm_weight"].float().abs().mean()),
                    [round(float(x), 3) for x in _d.w["attn_sink"].float().flatten()[:4]]))
            DRAFT.append(_d)
            # (DSV41_DRAFT_QIC) built right after its attention stage: the quant-in-combine offers pair attn N's post with
            # moe N, and moe N's post with attn N+1 (build order is what _XQ_PENDING matches the stages on).
            _head_d = _st == 2
            _t_d = time.perf_counter()
            _dm = _DL.StaticMoE(_st, a.checkpoint, RANK, WORLD, dev, _dout, bool(a.pdl), _dpool,
                               mhc=MHC, norm_next=True, stats=False, engram=False,
                               gamma_name=("mtp.2.norm.weight" if _head_d else None),
                               head=_head_d, name_prefix="mtp.%d" % _st, experts=128, topk=3,
                               balanced_ep=False)   # (13.ar.333) plain TP8: the EP kernel is top-6-only
            _ph("DraftMoE", _t_d)
            DRAFT_MOE.append(_dm)
        if DRAFT_SMALL_GRID and RANK == 0:
            from draft_small_grid import tasks_of
            log("[draft-small-grid] stage kernels: draft attention T=%d tasks=%s grids=%s (%s); draft MoE T=%d tasks=%s grids=%s (%s); "
                "target attention T=%d tasks=%s grids=%s (%s), target MoE T=%d tasks=%s grids=%s (%s)" % (
                    DRAFT[0].T, [tasks_of(d) for d in DRAFT], sorted({tuple(v) for v in DRAFT[0].info["plan"]["grids"].values()}),
                    os.path.basename(DRAFT[0].out),
                    DRAFT_MOE[0].T, [tasks_of(m) for m in DRAFT_MOE], sorted({tuple(v) for v in DRAFT_MOE[0].info["plan"]["grids"].values()}),
                    os.path.basename(DRAFT_MOE[0].out),
                    attn[0].T, tasks_of(attn[0]), sorted({tuple(v) for v in attn[0].info["plan"]["grids"].values()}),
                    os.path.basename(attn[0].out),
                    moe[0].T, tasks_of(moe[0]), sorted({tuple(v) for v in moe[0].info["plan"]["grids"].values()}),
                    os.path.basename(moe[0].out)))
        if DRAFT_SMALL_GRID and os.environ.get("DSV41_SPEC_DRAFT_SMALL_GRID_REF", "0") == "1":
            # diagnostic only: the SIX-row stages beside the five-row ones (their own exchange pool and build directory), for
            # the per-stage comparison of the first block (draft_small_grid.compare_with_six)
            DRAFT6, DRAFT_MOE6 = [], []
            _rdir = os.path.join(a.out, "draft_ref")
            os.makedirs(_rdir, exist_ok=True)
            _dpool6 = Lm.ExchangePool(GROUP, dev, 8, slot_bytes=int(os.environ.get("DSV41_E2E_POOL_SLOT", "0")) or (9 << 20))
            for _st in range(3):
                DRAFT6.append(Lm.StaticAttn(_st, a.checkpoint, RANK, WORLD, dev, _rdir, _RUN_MAX_POS, _dsources, bool(a.pdl), _dpool6, None,
                                            mhc=MHC, stats=False, name_prefix="mtp.%d" % _st, cfg_override=_dcfg))
                DRAFT_MOE6.append(Lm.StaticMoE(_st, a.checkpoint, RANK, WORLD, dev, _rdir, bool(a.pdl), _dpool6,
                                               mhc=MHC, norm_next=True, stats=False, engram=False,
                                               gamma_name=("mtp.2.norm.weight" if _st == 2 else None),
                                               head=(_st == 2), name_prefix="mtp.%d" % _st, experts=128, topk=3,
                                               balanced_ep=False))
            _SMALL_GRID_REF = [False]
            if RANK == 0:
                log("[draft-small-grid] diagnostic: the six-row draft stages are built beside the five-row ones")
        if _woa_bf16_old is None:
            os.environ.pop("DSV41_WO_A_BF16", None)
        else:
            os.environ["DSV41_WO_A_BF16"] = _woa_bf16_old
        if _nkv_saved is None:
            os.environ.pop("DSV41_SA_MEGA_NATIVE_KV", None)
        else:
            os.environ["DSV41_SA_MEGA_NATIVE_KV"] = _nkv_saved
        if _rope_saved is None:
            os.environ.pop("DSV41_WOA_INVERSE_ROPE", None)
        else:
            os.environ["DSV41_WOA_INVERSE_ROPE"] = _rope_saved
        for _k, _v in zip(("DSV41_SA_FLASHMLA", "DSV41_SA_FLASHMLA_OQ", "DSV41_WO_B_LL", "DSV41_E2E_HOP"), _sfl_saved):
            if _v is not None:
                os.environ[_k] = _v
        if os.environ.get("DSV41_E2E_DRAFT_CTL", "0") != "0":
            # (13.ar.323) THE CLEAN CONTROL: a FOURTH attention built from the main L0 s tensors from the start (a
            # cache hit: the same build as attn[0]) -- the draft chain runs stage0 = it (the same code path, the
            # main s own weights) to tell a code-path problem from a weights/config-path problem.
            _t_c = time.perf_counter()
            _cdir = os.path.join(a.out, "draft_ctl")
            os.makedirs(_cdir, exist_ok=True)
            DRAFT_CTL = Lm.StaticAttn(0, a.checkpoint, RANK, WORLD, dev, _cdir, _RUN_MAX_POS, _dsources, bool(a.pdl),
                                      _dpool, None, mhc=MHC, stats=False, name_prefix="layers.0")
            _ph("DraftCtl", _t_c)
            if RANK == 0:
                log("[draft] control layer (layers.0) built")
        if os.environ.get("DSV41_E2E_DRAFT_L0W", "0") != "0":
            # (13.ar.322) THE MODULE-MACHINERY CONTROL: give the draft layers the MAIN L0 s weights (same keys and
            # shapes -- both swa) and the L0 s moe; if the drafts then track the model, our draft module s code path
            # is right and the deviation is in the draft s own weights/config path.
            for _k in list(DRAFT[0].w):
                if _k in attn[0].w and DRAFT[0].w[_k].shape == attn[0].w[_k].shape:
                    DRAFT[0].w[_k].copy_(attn[0].w[_k])
            for _k in list(DRAFT_MOE[0].w):
                if _k in moe[0].w and DRAFT_MOE[0].w[_k].shape == moe[0].w[_k].shape:
                    DRAFT_MOE[0].w[_k].copy_(moe[0].w[_k])
            if RANK == 0:
                log("[draft] L0-weight control installed")
        if RANK == 0:
            log("[draft] built %d draft attn + %d draft moe layers (swa, mtp.N): window_cache %s" %
                (len(DRAFT), len(DRAFT_MOE),
                 tuple(DRAFT[0].w["window_cache"].shape) if "window_cache" in DRAFT[0].w else None))

        # (13.ar.296) THE PREFIX KV: main_proj/main_norm dequantized once; the projected rows go through each draft
        # stage's own kernel (x = main_x) so its kv_post writes the exact K rows into the ring at p % W.
        # DSV41_PROJ_MMA_SHARD=1 (default off): TP8 column shard of the current MMA
        # proj_mma post-verify projection.  Each rank loads/holds only its 640-row slice of
        # mtp.0.main_proj.weight (9.83 MB) + its 20 scale rows, packs the identical
        # [40][480] mma A-fragment layout, computes its local [n, 640] slice with the same
        # per-column arithmetic and split order, then pushes/combines into every rank's
        # symmetric [rows, 5120] buffer via ProjShard (release/acquire flag epoch, or
        # DSV41_PROJ_MMA_SHARD_SYNC=barrier for the hdl.barrier path).  All ranks end with
        # the full [n, 5120] mx bit-identical to the full-R MMA baseline.  Guards mirror
        # the accepted stack: WORLD=8, HID=5120, T<=6, PROJ_FP8_MMA=1, PROJ_FP8_N1=1, TM=0,
        # no POSTN_DEV / audits / dumps / STEP_GEN_PIN; else fall back to the full path.
        _PROJ_MMA_SHARD_REQ = os.environ.get("DSV41_PROJ_MMA_SHARD", "0") == "1"
        _PROJ_MMA_SHARD = bool(_PROJ_MMA_SHARD_REQ and WORLD == 8 and HID == 5120 and T <= 6
                               and os.environ.get("DSV41_STATIC_PROJ_FP8", "1") == "1"
                               and os.environ.get("DSV41_PROJ_FP8_MMA", "0") == "1"
                               and os.environ.get("DSV41_PROJ_FP8_N1", "0") == "1"
                               and os.environ.get("DSV41_PROJ_FP8_TM", "0") != "1"
                               and os.environ.get("DSV41_POSTN_DEV", "0") != "1"
                               and os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0"
                               and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
                               and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
                               and os.environ.get("DSV41_DRAFT_AUDIT", "0") != "1"
                               and os.environ.get("DSV41_PRECAPTURE_AUDIT", "0") != "1"
                               and not os.environ.get("DSV41_E2E_DUMPS"))
        PROJ_SHARD = None
        if _PROJ_MMA_SHARD:
            _R_GLOBAL, _R_LOCAL = 5120, 640
            from proj_fp8 import ProjFp8
            from target_commit_gpu import ProjShard
            with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.weight"]), "pt") as _h:
                _w8 = _h.get_slice("mtp.0.main_proj.weight")[RANK * _R_LOCAL:(RANK + 1) * _R_LOCAL].view(torch.uint8)
            with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.scale"]), "pt") as _h:
                _s8 = _h.get_slice("mtp.0.main_proj.scale")[RANK * (_R_LOCAL // 32):(RANK + 1) * (_R_LOCAL // 32)].float()
            if tuple(_w8.shape) != (_R_LOCAL, 3 * HID) or tuple(_s8.shape) != (_R_LOCAL // 32, (3 * HID) // 32):
                raise RuntimeError("DSV41_PROJ_MMA_SHARD: main_proj slice shapes %s / %s != (%d, %d) / (%d, %d)"
                                   % (tuple(_w8.shape), tuple(_s8.shape), _R_LOCAL, 3 * HID,
                                      _R_LOCAL // 32, (3 * HID) // 32))
            W_PROJ = None                      # no rank holds the full fp32 314 MB tensor on this path
            PROJ_FP8 = ProjFp8(_w8, _s8, dev, shard_rank=RANK, shard_world=WORLD, R_global=_R_GLOBAL)
            del _w8, _s8
            PROJ_SHARD = ProjShard(T, _R_LOCAL, _R_GLOBAL, dev, GROUP)
            if RANK == 0:
                log("[proj-mma-shard] on: rank %d holds main_proj rows [%d:%d] (%d fp8 rows, %.2f MB + %.2f MB scales); "
                    "local proj_mma R=%d grid (20,S) -> push-combine TP8 symmetric -> [n,%d], sync=%s [%s]"
                    % (RANK, RANK * _R_LOCAL, (RANK + 1) * _R_LOCAL, _R_LOCAL,
                       _R_LOCAL * (3 * HID) / 1e6, (_R_LOCAL // 32) * ((3 * HID) // 32) * 4 / 1e6,
                       _R_LOCAL, _R_GLOBAL, os.environ.get("DSV41_PROJ_MMA_SHARD_SYNC", "flag"),
                       os.path.basename(PROJ_FP8.lib._path)))
        else:
            if _PROJ_MMA_SHARD_REQ and RANK == 0:
                log("[proj-mma-shard] requested but configuration conflicts (need WORLD=8 HID=5120 T<=6 "
                    "STATIC_PROJ_FP8=1 PROJ_FP8_MMA=1 PROJ_FP8_N1=1 TM=0, no POSTN_DEV/audit/dumps/STEP_GEN_PIN); "
                    "falling back to full main_proj")
            with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.weight"]), "pt") as _h:
                _wp_u = _h.get_slice("mtp.0.main_proj.weight")[:].view(torch.float8_e4m3fn).float()
            with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.scale"]), "pt") as _h:
                _sp = _h.get_slice("mtp.0.main_proj.scale")[:].float()
            _R, _C = _wp_u.shape
            W_PROJ = (_wp_u.view(_R // 32, 32, _C // 32, 32) * _sp[:, None, :, None]).reshape(_R, _C).to(dev)
            del _wp_u
            # DSV41_STATIC_PROJ_FP8 (default on since 13.ar.635, 0 disables): the accepted rows' projection (n >= 2) on the checkpoint's
            # e4m3 weight and per-32x32 scales with the cuBLAS accumulation order for this shape (proj_fp8.py/.cu), so
            # the fp32 product is bit-identical to qd6[:n] @ W_PROJ.t() (checked on real weights, n = 2..6); n == 1
            # stays on cuBLAS, and W_PROJ above stays for it and for the eager audit. The fp8 copy is 78.6 MB.
            PROJ_FP8 = None
            if os.environ.get("DSV41_STATIC_PROJ_FP8", "1") == "1" and (_R, _C) == (5120, 15360):
                from proj_fp8 import ProjFp8
                with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.weight"]), "pt") as _h:
                    _w8 = _h.get_slice("mtp.0.main_proj.weight")[:].view(torch.uint8)
                with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_proj.scale"]), "pt") as _h:
                    _s8 = _h.get_slice("mtp.0.main_proj.scale")[:].float()
                PROJ_FP8 = ProjFp8(_w8, _s8, dev)
                del _w8, _s8
                if RANK == 0:
                    log("[draft] main_proj fp8 projection: %s" % os.path.basename(PROJ_FP8.lib._path))
        with safe_open(os.path.join(a.checkpoint, idx["mtp.0.main_norm.weight"]), "pt") as _h:
            MN_W = _h.get_slice("mtp.0.main_norm.weight")[:].float().to(dev)

        def _main_hidden_rows(_rows):
            """(13.ar.333) THE OFFICIAL main_hidden (model.py Transformer.forward):
                main_hiddens.append(h.mean(dim=2))            # at the TOP of each target layer's iteration
            i.e. the residual streams' mean over the hc copies at the layer's INPUT (= the PREVIOUS layer's output
            streams), for target layers 37/38/39 -> the streams_out of layers 36/37/38. NOT the layer's x_out
            (that is the normed next input) and NOT 37/38/39's own outputs -- the earlier wiring's two errors."""
            def _m(_lprev):
                _w = moe[_lprev].w
                _so = _w["streams_eg"] if "streams_eg" in _w else _w["streams_out"]
                return _so.view(T, HC, HID)[_rows].float().mean(dim=1).bfloat16()
            return torch.cat([_m(_L - 1) for _L in (37, 38, 39)], dim=-1)

        def _main_x(_h3):
            """main_x = main_norm(main_proj(main_hidden)) with the official linear()'s arithmetic: act_quant
            (per-32 blocks, amax floor 1e-4, scale 2^ceil(log2(amax/448)), e4m3) then the fp8 gemm (W_PROJ is the
            dequantized weight, so dequant(act) @ W_PROJ^T is the same product in float)."""
            _z = _h3.float()
            _m = _z.view(*_z.shape[:-1], _z.shape[-1] // 32, 32)
            _s = torch.exp2(torch.ceil(torch.log2(_m.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)))
            _qd = ((_m / _s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * _s).reshape(_z.shape)
            if PROJ_FP8 is not None and getattr(PROJ_FP8, "shard", False):
                # DSV41_PROJ_MMA_SHARD eager path (warm-up / context seeding): local columns +
                # TP8 allgather in rank order, bit-identical to the full-R projection.  Outside
                # graph capture; syncs once per call.
                _n = int(_qd.shape[0])
                if not 1 <= _n <= 6:
                    raise ValueError("proj shard: row count %d outside 1..6" % _n)
                _st = torch.cuda.current_stream(dev).cuda_stream
                _part = torch.empty((PROJ_FP8.splits(_n) * _n, PROJ_FP8.R), dtype=torch.float32, device=dev)
                _loc = torch.empty((_n, PROJ_FP8.R), dtype=torch.float32, device=dev)
                PROJ_FP8.run(_qd.contiguous(), _n, _part, _loc, _st)
                torch.cuda.synchronize(dev)
                _parts = [torch.empty_like(_loc) for _ in range(WORLD)]
                dist.all_gather(_parts, _loc, group=GROUP)
                _mx = torch.cat(_parts, dim=1)
            else:
                _mx = _qd @ W_PROJ.t()
            return (_mx * torch.rsqrt(_mx.square().mean(-1, keepdim=True) + cfg["norm_eps"]) * MN_W).bfloat16()

        # (13.ar.350) THE PROCESSED-POSITION HISTORY: (position, main_x row) for every position the target has
        # processed in this run. The draft's ring is REBUILT from it before every draft forward, so no incremental
        # seeding state can lag: the ring the drafter reads is always the last 128 real positions.
        _DHIST = []

        _draft_context_file = os.environ.get("DSV41_DRAFT_CONTEXT_FILE")
        if _draft_context_file:
            _ctx = torch.load(_draft_context_file, map_location="cpu", weights_only=True)
            _ctx_pos = _ctx["positions"].long().tolist()
            assert _ctx["main_x"].shape == (len(_ctx_pos), HID)
            assert _ctx_pos == list(range(pos - len(_ctx_pos), pos)), "draft context must end before eager token"
            assert len(_ctx_pos) == min(128, pos), "full real prompt tail required"
            _history_device = dev if os.environ.get("DSV41_DRAFT_DEVICE_HISTORY", "0") == "1" else "cpu"
            _DHIST.extend((int(_p), _m.to(_history_device).float().clone()) for _p, _m in zip(_ctx_pos, _ctx["main_x"]))
            if RANK == 0:
                log("[draft-context] loaded actual stock main_x positions %d..%d" % (_ctx_pos[0], _ctx_pos[-1]))

        def _his_add(_P, _mx):
            # (13.ar.351) POSITION-DEDUP: the seed re-adds the warm s newest position; a duplicate shifts the
            # rebuilt 128-row window by one and every later block stays shifted (measured: 4/5, 3/5 then 0/5 x8).
            _p0i = int(_P)
            while _DHIST and _DHIST[-1][0] >= _p0i:
                _DHIST.pop()
            for _i in range(_mx.shape[0]):
                if os.environ.get("DSV41_DRAFT_DEVICE_HISTORY", "0") == "1":
                    # Keep exact BF16 values ondevice; clone so a future producer
                    # cannot mutate a retained view. Metadata positions stayhost.
                    _DHIST.append((_p0i + _i, _mx[_i].detach().clone()))
                else:
                    _DHIST.append((_p0i + _i, _mx[_i].float().cpu()))
            if len(_DHIST) > 256:
                del _DHIST[:len(_DHIST) - 256]

        _draft_ring_initialized = [False]
        _draft_refill_mode = os.environ.get("DSV41_DRAFT_REFILL_MODE", "full")
        assert _draft_refill_mode in ("full", "audit", "incremental")
        _draft_ring_audits = []

        def _draft_refill():
            """Full-rebuild oracle, or initialized accepted-prefix incremental ring.

            Draft forward writes only staging rows W+t. The accepted-prefix writer
            updates ring positions p%W. Initialize once from all128 real prompt/
            processed rows before ever skipping a rebuild. Audit remains the old
            full-rebuild execution after byte-checking the incremental state.
            """
            if not _DHIST:
                return
            _audit_before = None
            if _draft_ring_initialized[0]:
                if _draft_refill_mode == "incremental":
                    return
                if _draft_refill_mode == "audit":
                    torch.cuda.synchronize(dev)
                    _audit_before = [d.w["window_cache"].reshape(-1,d.w["window_cache"].shape[-1])[:_W_TAB].clone() for d in DRAFT]
            _h = _DHIST[-128:]
            for _c0 in range(0, len(_h), T):
                _ch = _h[_c0:_c0 + T]
                _mx = torch.stack([m for _, m in _ch]).bfloat16().to(dev)
                _pad = _mx[-1:].repeat(T - len(_ch), 1)
                _xf = torch.cat([_mx, _pad], 0).contiguous()
                _pos = torch.full((T,), int(_ch[-1][0]), dtype=torch.int32, device=dev)
                _pos[:len(_ch)] = torch.tensor([p for p, _ in _ch], dtype=torch.int32, device=dev)
                _loc = [int(_pos[_i_]) % _W_TAB for _i_ in range(T)]
                for _st in range(3):
                    if globals().get("DRAFT_SMALL_GRID"):
                        # DSV41_SPEC_DRAFT_SMALL_GRID: the five-row stages cannot take these T rows; the six-row prefix-KV
                        # writers rebuild the ring from the same rows, positions and ring locations (their tables: the stand-ins)
                        if getattr(_DRAFT_KV_WRITERS, "fused", False):
                            if _st == 0:
                                for _dt in _DRAFT_KV_TABLES:
                                    _dt.tables_shared = True
                                    _dt.w["positions"].copy_(_pos)
                                    _dt.w["window_loc"].copy_(torch.tensor(_loc, dtype=torch.int32, device=dev))
                                _wtr = _DRAFT_KV_WRITERS
                                _wtr.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, 0)
                                _wtr.run(_xf, _pos)
                                torch.cuda.synchronize(dev)
                                _dsect()
                                _sync()
                            continue
                        _dt = _DRAFT_KV_TABLES[_st]
                        _dt.tables_shared = True
                        _dt.w["positions"].copy_(_pos)
                        _dt.w["window_loc"].copy_(torch.tensor(_loc, dtype=torch.int32, device=dev))
                        _wtr = _DRAFT_KV_WRITERS[_st]
                        _wtr.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, 0)
                        _wtr.run(_xf, _pos)
                        torch.cuda.synchronize(dev)
                        _dsect()
                        _sync()
                        continue
                    DRAFT[_st].tables_shared = True
                    DRAFT[_st].w["positions"].copy_(_pos)
                    DRAFT[_st].w["window_loc"][:T].copy_(torch.tensor(_loc, dtype=torch.int32, device=dev))
                    if "draft_rows" in DRAFT[_st].w:
                        DRAFT[_st].w["draft_rows"].fill_(-1)
                        DRAFT[_st].w["draft_history_len"].zero_()
                    _draft_reset(DRAFT[_st])
                    DRAFT[_st].run(_xf, _pos, None)
                    _dsect()
                    _wait(DRAFT[_st], "draft refill %d" % _st)
                    _sync()
            _draft_ring_initialized[0] = True
            if _audit_before is not None:
                _rec = dict(newest_position=int(_h[-1][0]),rank=RANK,stages=[])
                for _st, _old_ring in enumerate(_audit_before):
                    _ring = DRAFT[_st].w["window_cache"].reshape(-1,DRAFT[_st].w["window_cache"].shape[-1])[:_W_TAB]
                    _bad = (_ring != _old_ring).reshape(_W_TAB,-1).any(1).nonzero().flatten().cpu().tolist()
                    _rec["stages"].append(dict(stage=_st,bit_equal=not _bad,mismatch_rows=_bad,mismatched_bytes=int((_ring!=_old_ring).sum())))
                _all = [None]*WORLD
                dist.all_gather_object(_all,_rec,group=GROUP)
                _draft_ring_audits.append(_all)
                if RANK == 0:
                    with open(os.path.join(a.out,"draft_incremental_ring_audit.json"),"w") as _f:
                        json.dump(_draft_ring_audits,_f,indent=2)
                assert all(v["bit_equal"] for rec in _all for v in rec["stages"]), "incremental draft ring differs from full-rebuild oracle: %s" % _all

        _draft_kv_mode = os.environ.get("DSV41_DRAFT_KV_WRITER", "full")
        assert _draft_kv_mode in ("full", "audit", "writer")
        _DRAFT_KV_WRITERS = []
        # DSV41_SPEC_DRAFT_SMALL_GRID: the tables of the prefix-KV path go to what its writers read -- the stages
        # themselves, or (five-row stages) their six-row stand-ins (draft_small_grid.KvWriterStage)
        _DRAFT_KV_TABLES = DRAFT
        _draft_kv_audits = []
        if _draft_kv_mode != "full":
            from draft_kv_writer import DraftKvWriter
            # DSV41_SPEC_DRAFT_SMALL_GRID: the writers stay six-row (a block commits up to six accepted rows in one
            # launch): they are built from six-row stand-ins over the five-row stages (the same weights and window cache)
            _decouple_wt = (globals().get("DRAFT_SMALL_GRID")
                            or os.environ.get("DSV41_DECOUPLE_WRITER_TABLES", "0") == "1"
                            or os.environ.get("DSV41_HEAD_SIDE_STREAM", "0") == "1")
            if _decouple_wt:
                from draft_small_grid import KvWriterStage
                _DRAFT_KV_TABLES = [KvWriterStage(_d, T) for _d in DRAFT]
                # DraftHead owns the real stage tables now; the stages must not rebuild their
                # per-row tables inside run() (StaticAttn.run checks tables_shared). The non-graphed
                # path sets and fills the same tables explicitly each block.
                for _d in DRAFT:
                    _d.tables_shared = True
                if RANK == 0:
                    log(("[draft-small-grid] the %d prefix-KV writers are built from six-row stand-ins (T=%d) over the five-row stages"
                         if globals().get("DRAFT_SMALL_GRID") else
                         "[draft-kv-writer] tables decoupled: the %d writers use six-row stand-ins (T=%d); DraftHead owns the stage tables")
                        % (len(_DRAFT_KV_TABLES), _DRAFT_KV_TABLES[0].T))
            if (_draft_kv_mode == "writer" and len(_DRAFT_KV_TABLES) == 3
                    and os.environ.get("DSV41_DRAFT_KV_WRITER_FUSED", "0") == "1"):
                from draft_kv_writer import FusedDraftKvWriter
                _DRAFT_KV_WRITERS = FusedDraftKvWriter(
                    _DRAFT_KV_TABLES, os.path.join(a.out, "draft_kv_writer", "rank%d" % RANK, "fused"), dev)
            else:
                for _st, _d in enumerate(_DRAFT_KV_TABLES):
                    _DRAFT_KV_WRITERS.append(DraftKvWriter(_d, os.path.join(a.out,"draft_kv_writer","rank%d" % RANK,"stage%d" % _st), dev))
            if RANK == 0:
                log("[draft-kv-writer] exact projection grids %s%s" % ([w.grid_contract for w in _DRAFT_KV_WRITERS],
                                                                      " (fused 3-writer module)" if getattr(_DRAFT_KV_WRITERS, "fused", False) else ""))

        def _draft_prefix_kv(_P, _rows):
            """(13.ar.296) the accepted rows' prefix KV: main_x from the target layers' INPUT streams, fed through
            each draft stage's kernel (its kv_post writes the ring at p % W)."""
            if not _rows:
                return
            _mx = _main_x(_main_hidden_rows(_rows))
            _his_add(_P, _mx)
            # (13.ar.296) the trailing rows repeat the LAST accepted row: their kv_post rewrites the same ring row
            # with the same value (a duplicate, harmless), where zeros at future positions would clobber it.
            _pad_x = _mx[len(_rows) - 1]
            if os.environ.get("DSV41_E2E_DRAFT_FILLZERO", "0") not in ("0", ""):
                # (13.ar.349) a DIRECTIONAL probe: kv_norm is scale-invariant, so x100 was blind; zeros make the
                # fill s KV zero. If the next draft is unaffected, the fill does not reach its window.
                _mx = torch.zeros_like(_mx)
            if os.environ.get("DSV41_E2E_DRAFT_FILLX", "0") not in ("0", ""):
                # (13.ar.348) THE PREFIX-FILL PROBE: scaling the fill s main_x by 100 must change the ring rows
                # the fill writes. If the next block s drafter is unaffected, the fill s writes are not reaching
                # the ring slot the table reads (the measured one-block lag).
                _mx = (_mx.float() * float(os.environ["DSV41_E2E_DRAFT_FILLX"])).bfloat16()
                _pad_x = _mx[len(_rows) - 1]
            _xf = _pad_x.unsqueeze(0).repeat(T, 1).contiguous()
            _xf[:len(_rows)] = _mx
            _pos = torch.full((T,), int(_P + len(_rows) - 1), dtype=torch.int32, device=dev)
            _pos[:len(_rows)] = torch.arange(_P, _P + len(_rows), dtype=torch.int32, device=dev)
            # (13.ar.453) the three stages take identical tables; compute once.
            _hoist = os.environ.get("DSV41_PREFIX_HOIST", "1") == "1"
            if _hoist:
                _pref_loc = (_pos % _W_TAB).to(torch.int32)
                _pref_rows = ((_pos[:, None] - torch.arange(_W_TAB, device=dev)) % _W_TAB)
            # (13.ar.455) one graph drives the three writers when no audit is asked
            # for; the tables below stay outside it (they write the stages' tensors).
            _pkv_graph = None
            if os.environ.get("DSV41_PREFIX_KV_GRAPH", "1") == "1" and _draft_kv_mode not in ("full", "audit"):
                _pkv_graph = globals().get("_PKV_GRAPH_OBJ")
                if _pkv_graph is None:
                    from prefix_kv_graph import PrefixKvGraph
                    _pkv_graph = PrefixKvGraph(_DRAFT_KV_WRITERS, _xf, _pos, dev)
                    globals()["_PKV_GRAPH_OBJ"] = _pkv_graph
            for _st in range(3):
                # (13.ar.346) THE PREFIX FILL MUST REBUILD THE TABLES: _draft_forward sets tables_shared and the
                # staging window_loc, and a prefix fill that inherits that state writes the anchor s KV into the
                # STAGING rows (W+t) instead of the ring (p % W) -- the next block s ring entry is then stale. That
                # is why block 0 (seeded before any draft forward) accepted 3/5 and every later block 0/5.
                # Explicit shared-ring addresses: Python default window_tables
                # uses t*W+p%W, which is wrong for multi-row prefix commits.
                _dt = _DRAFT_KV_TABLES[_st]   # DSV41_SPEC_DRAFT_SMALL_GRID: a stand-in has no window_rows / draft_rows (the writers do not read them)
                _dt.tables_shared = True
                _dt.w["positions"].copy_(_pos)
                if _hoist:
                    _dt.w["window_loc"].copy_(_pref_loc)
                    if "window_rows" in _dt.w:
                        _dt.w["window_rows"].copy_(_pref_rows)
                else:
                    _dt.w["window_loc"].copy_((_pos % _W_TAB).to(torch.int32))
                    if "window_rows" in _dt.w:
                        _dt.w["window_rows"].copy_((_pos[:, None] - torch.arange(_W_TAB, device=dev)) % _W_TAB)
                if "draft_rows" in _dt.w:
                    _dt.w["draft_rows"].fill_(-1)
                    _dt.w["draft_history_len"].zero_()
            if _draft_kv_mode == "full":
                for _st in range(3):
                    _draft_reset(DRAFT[_st])
                    DRAFT[_st].run(_xf, _pos, None)
                    _dsect()
                    _wait(DRAFT[_st], "draft prefix %d" % _st)
                    _sync()
            elif _pkv_graph is not None:
                _pkv_graph.run(_xf, _pos)
            else:
                for _st in range(3):
                    _original = None
                    if _draft_kv_mode == "audit":
                        _draft_reset(DRAFT[_st])
                        DRAFT[_st].run(_xf, _pos, None)
                        _dsect()
                        _wait(DRAFT[_st], "draft prefix original %d" % _st)
                        _sync()
                        _original = DRAFT[_st].w["window_cache"].clone()
                    _writer = _DRAFT_KV_WRITERS[_st]
                    _writer.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, 0)
                    _writer.run(_xf, _pos)
                    if os.environ.get("DSV41_DRAFT_KV_ASYNC", "0") != "1" or _original is not None:
                        torch.cuda.synchronize(dev)
                    if _original is not None:
                        _cache = DRAFT[_st].w["window_cache"]
                        _local = dict(stage=_st,rank=RANK,position=int(_P),rows=list(_rows),bit_equal=torch.equal(_original,_cache),mismatched_bytes=int((_original!=_cache).sum()))
                        _all = [None]*WORLD
                        dist.all_gather_object(_all,_local,group=GROUP)
                        _draft_kv_audits.append(_all)
                        if RANK == 0:
                            with open(os.path.join(a.out,"draft_kv_writer_audit.json"),"w") as _f:json.dump(_draft_kv_audits,_f,indent=2)
                        assert all(v["bit_equal"] for v in _all), "KV-only writer differs from original projection/store: %s" % _all
            if os.environ.get("DSV41_E2E_DLDUMP") and RANK == 0:
                import numpy as _npf
                for _st in range(3):
                    _npf.save(os.path.join(a.out, "dl_prefix_st%d_wc.npy" % _st),
                              DRAFT[_st].w["window_cache"].view(torch.uint8).cpu().numpy())

        with safe_open(os.path.join(a.checkpoint, idx["mtp.0.attn_norm.weight"]), "pt") as _h:
            AN0_W = _h.get_slice("mtp.0.attn_norm.weight")[:].float().to(dev)

        _draft_graph = [None]
        _draft_graph_mode = os.environ.get("DSV41_DRAFT_GRAPH", "0") == "1"

        def _tail_writer_pre():
            """DSV41_PV_WRITER_IN_TAIL=1: the fused prefix-KV writer launched at the front of the tail graph.
            Callable(bind_only=False): bind_only=True binds the writer's x / positions pointers host-side (no
            launch), used before capturing the steady tail graph."""
            _c = globals().get("_DEV_CHAIN_OBJ")
            _p = getattr(_c, "post", None) if _c is not None else None
            if _p is None or not getattr(_p, "_wr_in_tail", False):
                return None
            return lambda bind_only=False: _p.launch_writer_in_tail(bind_only)

        def _draft_forward_graphed(_toks, _P):
            """DSV41_SPEC_EAGER_GRAPHS: _draft_forward's draft-graph + prep-kernel + merged pre-verify path,
            with its host launches captured as one graph replayed ahead of the draft graph
            (draft_stage_graph.DraftHead; same order on the stream: this work, reset, stage launches).
            _draft_forward on that path still builds the embedding, the stream broadcast and the input norm
            on the host; nothing reads them there (the prep kernel writes the graph's x and R), so they are
            not built here."""
            _atts, _moes = DRAFT, DRAFT_MOE
            if _draft_graph[0] is None:
                from draft_stage_graph import DraftStageGraph
                _draft_graph[0] = DraftStageGraph(_atts, _moes, dev)
                _draft_graph[0].graph_reset = _EAGER_GRAPHS_2
            _pk = globals().get("__DRAFT_PREP_K")
            if _pk is None:
                from draft_prep_kernel import DraftPrep
                _pk = DraftPrep(_emb_dev, AN0_W, cfg["norm_eps"],
                                _draft_graph[0].x, _draft_graph[0].R, dev, _atts[0].T, HC, HID)
                globals()["__DRAFT_PREP_K"] = _pk
            _hk = globals().get("__DRAFT_HEAD")
            if _hk is None:
                _tail = _device_chain_prepare(int(_P) + 1)      # builds the pre-verify graph and the chain
                from draft_stage_graph import DraftHead
                _hk = DraftHead(_pk, _atts, _atts[0].T, _W_TAB, _get_device_chain(globals()["_VERIFY_PREP_GRAPH"]).pre, dev)
                globals()["__DRAFT_HEAD"] = _hk
                if os.environ.get("DSV41_PRECAPTURE_POSTVERIFY", "0") == "1" and not globals().get("_PRECAPTURED_ONCE"):
                    globals()["_PRECAPTURED_ONCE"] = True
                    _precapture_post_verify(_get_device_chain(globals()["_VERIFY_PREP_GRAPH"]).post, int(_P))
            # the host half: one pinned row and the pinned hash prefix; the graph does the rest
            if _EARLY_DRAFT["armed"]:
                # DSV41_SPEC_EAGER3_EARLY_DRAFT: the previous block's post-verify queued head+tail already
                _EARLY_DRAFT["armed"] = False
                _dg = _draft_graph[0]
                _skip_wait = (_SPEC_SKIP_DRAFT_WAIT and _EARLY_DRAFT.get("unwaited", False)
                              and _EAGER3["on"] and not _EAGER3["audit"] and not _HEAD_IN_POST["on"]
                              and _DEV_CHAIN_ON and _SPEC_EARLY_DRAFT
                              and not _ADAPT.get("host_wait", False)
                              and not _GEN_PENDING[0] and not _POS_ADV
                              and (TABLES is None or _gpu_verify_tables is not None)
                              and bool(globals().get("_EAGER3_RESET_DONE"))
                              and getattr(_dg, "tail_graph", None) is not None)
                _t_pt = _pt_t0()
                if _skip_wait:
                    # leave the queued tail unwaited: _block_launch's early branch queues the verify replay
                    # behind the after-tail barriers and its stream synchronize drains tail + verify in one wait
                    if not _POST_TIMING["skip_logged"]:
                        _POST_TIMING["skip_logged"] = True
                        if RANK == 0:
                            log("[skip-draft-wait] on: verify replay is queued under the draft tail; the host wait "
                                "moves into the verify-branch stream synchronize")
                else:
                    _dg.wait_draft()
                _pt_add("wait_drain", _t_pt)
                _EARLY_DRAFT["unwaited"] = False
                _EARLY_DRAFT["done"] = True
                return _dg.moes[-1].w["logits"]
            _hist_positions = [p for p, _ in _DHIST if p <= int(_P)]
            _keep = _hist_positions[-_W_TAB:]
            assert _keep == list(range(int(_P) - len(_keep) + 1, int(_P) + 1))
            if _HEAD_IN_POST["on"] and _HEAD_IN_POST["armed"]:
                # DSV41_SPEC_HEAD_IN_POSTVERIFY: the previous block's post-verify graph ended with the head's work,
                # from the same four numbers (_eager3_post_verify); the tail graph replays alone
                _HEAD_IN_POST["armed"] = False
                if os.environ.get("DSV41_SPEC_HEAD_IN_POSTVERIFY_CHECK", "0") == "1":
                    _pin = _hk.pin.tolist()
                    assert _pin == [int(_P), int(_toks[0]), len(_DEV_INPUT["prefix"]), len(_keep)], (
                        "head in post-verify: the block's head numbers differ", _pin, (int(_P), int(_toks[0]),
                        len(_DEV_INPUT["prefix"]), len(_keep)))
                    _pp = _hk.pre.pin_prefix[_hk.pre.prefix.numel() - len(_DEV_INPUT["prefix"]):].tolist()
                    assert _pp == [int(v) for v in _DEV_INPUT["prefix"]], "head in post-verify: the hash prefix differs"
                _head = None
            else:
                _hk.set_host(int(_P), int(_toks[0]), _DEV_INPUT["prefix"], len(_keep))
                _head = _hk.launch
            _tail = _device_chain_prepare(int(_P) + 1)
            # DSV41_SPEC_EAGER_GRAPHS=3: in the steady state the next step's bump and reset go on the stream
            # behind the draft graph, before run() waits for it (_eager3_target_reset)
            _r = _draft_graph[0].run(None, None, prepared=True, tail=_tail, head=_head,
                                     after_tail=(_eager3_target_reset if _EAGER3["on"] else None),
                                     reset_queued=_eager3_draft_reset_queued())
            if globals().get("_SMALL_GRID_REF") is not None and not _SMALL_GRID_REF[0]:
                # DSV41_SPEC_DRAFT_SMALL_GRID_REF: once, the six-row stages eagerly on this block's draft graph inputs
                from draft_small_grid import compare_with_six
                _SMALL_GRID_REF[0] = True
                compare_with_six(_atts, _moes, DRAFT6, DRAFT_MOE6, _draft_graph[0].x, _draft_graph[0].R, _P, _W_TAB, T, dev,
                                 _draft_reset, log, len(_keep), globals().get("_MW1"), globals().get("_MW2"), int(_toks[0]))
            if _SPEC_GRAPH_NODES and not globals().get("_GRAPH_NODES_LOGGED"):
                # DSV41_SPEC_GRAPH_NODES=1: once, the number of nodes a capture of the pre-verify work alone holds
                # on the default path and on this run's path (preverify_fused.graph_nodes_of)
                globals()["_GRAPH_NODES_LOGGED"] = True
                from preverify_fused import graph_nodes_of
                _c = _get_device_chain(globals()["_VERIFY_PREP_GRAPH"])
                _tail_now = _device_chain_prepare(int(_P) + 1)
                log("[graph-nodes] the pre-verify work after the six stage launches: default path %s nodes; this run's "
                    "path %s nodes (DSV41_SPEC_PREVERIFY_FUSED=%d, DSV41_SPEC_MARKOV_KERNEL=%s)"
                    % (graph_nodes_of(_c.pre._launch), graph_nodes_of(_tail_now), int(_SPEC_PREVERIFY_FUSED),
                       _SPEC_MARKOV_KERNEL))
            return _r

        def _draft_forward(_toks, _P):
            """(13.ar.294) THE DSPARK DRAFT FORWARD: x = the per-token normed embed, the streams R = the embed over hc;
            three stages of attn -> moe chained through the modules' y; the last stage's moe carries the shared head.
            Returns its [T][V] logits. The prefix KV rows (wkv(main_x)) are NOT yet filled -- the first blocks' draft
            windows are empty, a degraded drafter; the loop's correctness is unaffected."""
            # (13.ar.350) REBUILD the ring from the processed-position history before this block's draft
            _draft_refill()
            if _EAGER_GRAPHS_DRAFT and _draft_graph_mode:
                return _draft_forward_graphed(_toks, _P)
            # (13.ar.311) THE OFFICIAL S QUERY OFFSET: the draft rows sit at start_pos+1 .. start_pos+block (the MTP
            # convention: the row at a position predicts the token at that position), one ahead of our block s first row.
            _pos = torch.arange(_P + 1, _P + 1 + T, dtype=torch.int32, device=dev)
            # (13.ar.300) the reference's forward_embed: the RAW token embedding (the stage's attn_norm normalizes
            # inside; pre-norming here double-normalizes)
            # (13.ar.305) THE OFFICIAL DRAFT INPUT (model.py forward_embed): draft_input_ids[:, 0] = the anchor,
            # the rest = dspark_noise_token_id (128799); x = the RAW embedding of those ids, the streams = the same
            # expanded over hc. main_x goes to the ATTENTION as the window KV seed (the prefix fill), not the input.
            _ids = torch.full((T,), 128799, dtype=torch.long, device=dev)
            if os.environ.get("DSV41_E2E_TFORCE", "0") != "0":
                # (13.ar.321) the TEACHER-FORCING diagnostic: the rows carry the TRUE tokens (so the draft s
                # attention machinery is exercised with real context); row j should then predict the next true token.
                _ids = torch.tensor(_toks, dtype=torch.long, device=dev)
            else:
                _ids[0] = _toks[0]
            _ev = _emb_dev[_ids]
            _R = _ev.unsqueeze(1).repeat(1, HC, 1).contiguous()
            if os.environ.get("DSV41_E2E_DRAFT_ZERO_R0", "0") != "0" and RANK == 0:
                # (13.ar.337) THE REDUCE PROBE: rank 0 feeds zeros; if the cross-rank reduce works the other ranks
                # still carry the full sum, if the post reads only rank 0 s slot their sent collapses to 0.
                _R = torch.zeros_like(_R)
            if os.environ.get("DSV41_E2E_DRAFT_R0", "0") != "0":
                # (13.ar.335) CONTROLLED: residual streams zero -> streams_out = post_j * s exactly, so the
                # dumped post and the streams cross-check the hc_post application itself.
                _R = torch.zeros_like(_R)
            # (13.ar.327) THE INPUT NORM: the StaticAttn graph carries no input norm (the main chain pre-normalizes,
            # its x absmean ~1.5); the draft must do the same -- the raw embed (absmean 0.10) starved every stage.
            _evf = _ev.float()
            _xn = (_evf * torch.rsqrt(_evf.square().mean(-1, keepdim=True) + cfg["norm_eps"]) * AN0_W).bfloat16()
            x_c = _xn.contiguous()
            if os.environ.get("DSV41_E2E_DRAFT_XSCALE", "0") not in ("0", ""):
                # (13.ar.344) THE x-BINDING PROBE: the staged KV rows came out IDENTICAL (non-rope columns, cos
                # 1.0) for main_x, token 361 and the noise tokens; scaling x by 100 must change every KV byte
                # if the kernel reads this x at all.
                x_c = (x_c.float() * float(os.environ["DSV41_E2E_DRAFT_XSCALE"])).bfloat16().contiguous()
            if os.environ.get("DSV41_E2E_DRAFT_ZERO_R0", "0") != "0" and RANK == 0:
                x_c = torch.zeros_like(x_c)
            # (13.ar.315) THE STAGING SCHEME (13.ar.314 s root): the draft rows write W+t; their tables list the
            # staging rows newest-first plus the SHARED ring (rows 0..W-1, the prefix fill s chain); tables_shared
            # stops run() from rebuilding the per-row default tables.
            _loc = [(_W_TAB + _t_) for _t_ in range(T)]
            # (13.ar.463) constant tables, built once per block on the device
            _dloc_t = torch.arange(_W_TAB, _W_TAB + T, dtype=torch.int32, device=dev)
            _drows_t = torch.arange(_W_TAB, _W_TAB + 5, dtype=torch.int32, device=dev).expand(T, -1)
            # (13.ar.342) THE OFFICIAL BLOCK VISIBILITY: model.py's get_dspark_topk_idxs returns the SAME list
            # for every query row -- the 128 window rows plus ALL 5 block rows (no causal mask inside the
            # block; DSpark denoises the block in parallel). Each query therefore lists the 5 staging rows
            # plus 123 ring rows (positions _P, _P-1, ...). The earlier causal tables gave row 0 only two
            # real KVs (its own + the anchor) against the official's six, which is the direction of the
            # measured o magnitude deficit.
            _full_context = os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1"
            if _full_context:
                # History and current draft keys are separate: 128+5, not 123+5.
                _hist_positions = [p for p, _ in _DHIST if p <= int(_P)]
                _keep = _hist_positions[-_W_TAB:]
                assert _keep == list(range(int(_P) - len(_keep) + 1, int(_P) + 1))
                _history_len = len(_keep)
                # (13.ar.463) one vector op instead of 128 Python modulos per block
                if os.environ.get("DSV41_DRAFT_TABLES_GPU", "1") == "1":
                    _one_history_t = ((int(_P) - torch.arange(_W_TAB, device=dev)) % _W_TAB).to(torch.int32)
                    _rows = None
                else:
                    _one_history = [((int(_P) - j) % _W_TAB) for j in range(_W_TAB)]
                    _rows = _one_history * T
            elif os.environ.get("DSV41_E2E_DRAFT_CAUSAL", "0") != "0":
                _rows = []
                for _t_ in range(T):
                    _rows += [_W_TAB + _j_ for _j_ in range(_t_, -1, -1)]
                    _rows += [((_P - _j_) % _W_TAB) for _j_ in range(_W_TAB - _t_ - 1)]
            else:
                _rows = []
                for _t_ in range(T):
                    _rows += [(_W_TAB + _j_) for _j_ in range(5)]
                    _rows += [((_P - _j_) % _W_TAB) for _j_ in range(_W_TAB - 5)]
            # (13.ar.323) the control chain (DSV41_E2E_DRAFT_CTL): stage0 = the layers.0-built layer, its moe = the
            # main L0 s; otherwise the draft s own three stages
            if os.environ.get("DSV41_E2E_DRAFT_CTL", "0") != "0" and "DRAFT_CTL" in globals():
                _atts = [DRAFT_CTL, DRAFT[1], DRAFT[2]]
                _moes = [moe[0], DRAFT_MOE[1], DRAFT_MOE[2]]
            else:
                _atts, _moes = DRAFT, DRAFT_MOE
            for _st in range(3):
                _atts[_st].tables_shared = True
                _atts[_st].w["positions"].copy_(_pos)
                if _rows is None:
                    _atts[_st].w["window_loc"][:T].copy_(_dloc_t)
                    _atts[_st].w["window_rows"][:T].copy_(_one_history_t.view(1, _W_TAB))
                else:
                    _atts[_st].w["window_loc"][:T].copy_(torch.tensor(_loc, dtype=torch.int32, device=dev))
                    _atts[_st].w["window_rows"][:T].copy_(torch.tensor(_rows, dtype=torch.int32, device=dev).view(T, _W_TAB))
                if _full_context:
                    _atts[_st].w["draft_rows"].copy_(_drows_t)
                    _atts[_st].w["draft_history_len"].fill_(_history_len)
            if _draft_graph_mode:
                assert _full_context and not os.environ.get("DSV41_DRAFT_AUDIT"), "draft graph expects validated full context and no eager buffer audit"
                if os.environ.get("DSV41_DRAFT_PREP_KERNEL", "1") == "1":
                    # (13.ar.465) embed -> R -> normed x in ONE kernel, straight into
                    # the draft graph buffers; the host ops below are skipped.
                    if _draft_graph[0] is None:
                        from draft_stage_graph import DraftStageGraph
                        _draft_graph[0] = DraftStageGraph(_atts, _moes, dev)
                    _pk = globals().get("__DRAFT_PREP_K")
                    if _pk is None:
                        from draft_prep_kernel import DraftPrep
                        _pk = DraftPrep(_emb_dev, AN0_W, cfg["norm_eps"],
                                        _draft_graph[0].x, _draft_graph[0].R, dev, _atts[0].T, HC, HID)
                        globals()["__DRAFT_PREP_K"] = _pk
                    _pk.run(_ids)
                    _tail = None
                    if (globals().get("_DEV_CHAIN") and os.environ.get("DSV41_DEVICE_CHAIN_MERGE_DRAFT", "1") == "1"):
                        # One graph for the draft stages and the pre-verify work. This
                        # function receives the last processed position; the block's
                        # first row is one further.
                        _tail = _device_chain_prepare(int(_P) + 1)
                    return _draft_graph[0].run(None, None, prepared=True, tail=_tail)
                if _draft_graph[0] is None:
                    from draft_stage_graph import DraftStageGraph
                    _draft_graph[0] = DraftStageGraph(_atts, _moes, dev)
                return _draft_graph[0].run(x_c, _R)
            if os.environ.get("DSV41_E2E_DBBIND", "0") != "0" and RANK == 0:
                # (13.ar.344) the x-binding probe: is the graph tensor "x" really reading the launch s x?
                _a0 = _atts[0]
                log("[db-bind] x bind ptr %s  x_c ptr %s  w[x] ptr %s  absent %s" % (
                    hex(_a0.binds.get("x", 0)), hex(x_c.data_ptr()), hex(_a0.w["x"].data_ptr()),
                    sorted(getattr(_a0, "absent", set()))))
            if os.environ.get("DSV41_E2E_DBBIND", "0") != "0" and RANK == 0:
                # (13.ar.347) THE RING STATE: which position the draft s newest ring row holds and its bytes
                _wc = _atts[0].w["window_cache"]
                _fl = _wc.view(-1, _wc.shape[-1])[_P % _W_TAB].view(torch.uint8)
                log("[db-ring] P=%d tok0=%d ringrow=%d nz=%d sum=%d" % (
                    int(_P), int(_toks[0]), _P % _W_TAB, int((_fl != 0).sum()), int(_fl.sum())))
            if os.environ.get("DSV41_E2E_DBDUMP", "0") != "0" and RANK == 0:
                log("[db] x absmean %.5f pos %s R absmean %.5f" % (
                    float(x_c.float().abs().mean()), _pos[:4].tolist(), float(_R.float().abs().mean())))
            _DSYNC = os.environ.get("DSV41_E2E_DRAFT_FULLSYNC", "0") != "0"
            _draft_audit = os.environ.get("DSV41_DRAFT_AUDIT", "0") == "1"
            if _draft_audit and RANK == 0:
                _audit_dir = os.path.join(a.out, "draft_audit")
                os.makedirs(_audit_dir, exist_ok=True)
                torch.save(dict(start_pos=int(_P), bonus=int(_toks[0]), positions=_pos.cpu(),
                                history_positions=[p for p, _ in _DHIST[-128:]],
                                main_x=torch.stack([m for _, m in _DHIST[-128:]]),
                                input_x=x_c.detach().cpu(), input_R=_R.detach().cpu()),
                           os.path.join(_audit_dir, "p%d_input.pt" % int(_P)))
            for _st in range(3):
                if _draft_audit and RANK == 0:
                    torch.save(dict(x=x_c.detach().cpu(), R=_R.detach().cpu()),
                               os.path.join(_audit_dir, "p%d_st%d_input.pt" % (int(_P), _st)))
                if _DSYNC:
                    torch.cuda.synchronize(dev)
                    dist.barrier(GROUP)
                _draft_reset(_atts[_st])
                _atts[_st].run(x_c, _pos, _R)
                _dsect()
                _wait(_atts[_st], "draft attn %d" % _st)
                if _DSYNC:
                    torch.cuda.synchronize(dev)
                    dist.barrier(GROUP)
                if os.environ.get("DSV41_E2E_DLDUMP"):
                    import numpy as _npr8
                    _npr8.save(os.path.join(a.out, "dl_st%d_as_pre_r%d.npy" % (_st, RANK)),
                               _atts[_st].w["streams_out"].view(T, HC, HID).float().cpu().numpy())
                _sync()
                if _draft_audit and _st == 0:
                    _rank_audit_dir = os.path.join(a.out, "draft_audit")
                    os.makedirs(_rank_audit_dir, exist_ok=True)
                    _rank_buffers = {"positions": _atts[_st].w["positions"].detach().cpu(),
                                     "streams_out": _atts[_st].w["streams_out"].detach().cpu(),
                                     "hc_coef": _atts[_st].bufs[0]["hc_coef"].detach().cpu()}
                    # Saved local exchange bytes only after this rank's launch completes.
                    # Actual generation offsets will be read from generated metadata.
                    if getattr(_atts[_st], "exchange_view", None) is not None:
                        _rank_buffers["exchange_raw"] = _atts[_st].exchange_view.detach().cpu()
                    for _name in ("o_q", "wo_a_part", "wo_b_part", "oa_q", "wq_b_part", "wkv_part"):
                        if _name in _atts[_st].bufs[0]:
                            _rank_buffers["buf_" + _name] = _atts[_st].bufs[0][_name].detach().cpu()
                        elif _name in _atts[_st].w:
                            _rank_buffers["tensor_" + _name] = _atts[_st].w[_name].detach().cpu()
                    torch.save(_rank_buffers, os.path.join(_rank_audit_dir, "p%d_st0_rank%d_buffers.pt" % (int(_P), RANK)))
                if _draft_audit and RANK == 0:
                    _audit = {k: _atts[_st].w[k].detach().cpu() for k in
                              ("x_out", "streams_out", "window_cache", "window_rows", "positions", "draft_rows", "draft_history_len")
                              if k in _atts[_st].w}
                    for _name in ("o_q", "hc_coef", "wo_a_part", "wo_b_part", "oa_q", "wq_b_part", "wkv_part"):
                        if _name in _atts[_st].bufs[0]:
                            _audit["buf_" + _name] = _atts[_st].bufs[0][_name].detach().cpu()
                    torch.save(_audit, os.path.join(_audit_dir, "p%d_st%d_attn.pt" % (int(_P), _st)))
                # (13.ar.334) THE MAIN S SUBLAYER SHAPE (what _prepare_sublayers feeds StaticMoE): the attention s
                # post writes the FFN s input as w["x_out"] (the normed hc collapse) and the FFN s residual as
                # w["streams_out"]. run() s return value is w["y"], which under mHC is a MARKER (zero here): the
                # earlier chain fed the MoE x = y = 0, so its output depended on R alone and rows 1..7 (identical
                # noise embeds) came out bit-identical.
                _ax = _atts[_st].w.get("x_out")
                _as = _atts[_st].w.get("streams_out")
                _ain = _ax.view(T, HID) if _ax is not None else None
                _aR = _as.view(T, HC, HID).contiguous() if _as is not None else _R
                _draft_reset(_moes[_st])
                m_c = _moes[_st].run(_ain, _aR)
                _dsect()
                _wait(_moes[_st], "draft moe %d" % _st)
                _sync()
                if _draft_audit and RANK == 0:
                    _audit = {k: _moes[_st].w[k].detach().cpu() for k in ("x_out", "streams_out", "h_pre", "logits") if k in _moes[_st].w}
                    for _name in ("pairs", "scores", "hc_coef", "sum_store"):
                        if _name in _moes[_st].bufs[0]:
                            _audit["buf_" + _name] = _moes[_st].bufs[0][_name].detach().cpu()
                    torch.save(_audit, os.path.join(_audit_dir, "p%d_st%d_moe.pt" % (int(_P), _st)))
                # (13.ar.328) THE MAIN S STREAM CHAIN: the next layer s R is the MOE s streams_out (R = mR), and the
                # next layer s x is the MOE s x_out -- the mHC post s NEXT INPUT (normed by the gamma_next) -- not
                # the moe s raw y (13.ar.329).
                _Rs = _moes[_st].w.get("streams_out")
                if _Rs is not None:
                    _R = _Rs.view(T, HC, HID).contiguous()
                _xs = _moes[_st].w.get("x_out")
                if _xs is not None:
                    m_c = _xs.view(T, HID)
                if os.environ.get("DSV41_E2E_DLDUMP") and RANK == 0:
                    import numpy as _npr5
                    # (13.ar.335) the window contents: are the anchor (main_x) and the rows own KV rows written,
                    # and where? (the empty-window hypothesis for the tiny attention output)
                    _wc = _atts[_st].w.get("window_cache")
                    if _wc is not None:
                        _npr5.save(os.path.join(a.out, "dl_st%d_wc.npy" % _st), _wc.view(torch.uint8).cpu().numpy())
                        _npr5.save(os.path.join(a.out, "dl_st%d_wloc.npy" % _st), _atts[_st].w["window_loc"].cpu().numpy())
                        _npr5.save(os.path.join(a.out, "dl_st%d_wrows.npy" % _st), _atts[_st].w["window_rows"].cpu().numpy())
                    if _st == 0:
                        log("[hid-dbg] draft attn0 w keys: %s" % sorted(_atts[_st].w.keys()))
                        # (13.ar.335) the attention s internal buffers: where the magnitude drops
                        log("[hid-dbg] attn0 h_pre rows %s" % [ [round(float(x),4) for x in r] for r in _atts[_st].w["h_pre"][:2]])
                        for _nm in ("hc_mix", "hc_coef"):
                            _b = _atts[_st].bufs[0].get(_nm)
                            if torch.is_tensor(_b) and _b.numel() % 4 == 0:
                                try:
                                    _f = _b.view(torch.float32)
                                    log("[hid-dbg] attn0 %s shape %s row0 %s" % (
                                        _nm, tuple(_f.shape), [round(float(x), 4) for x in _f.flatten()[:16]]))
                                except Exception as _e2:
                                    log("[hid-dbg] attn0 %s view failed %s" % (_nm, _e2))
                        for _nm in ("wo_a_part", "wo_b_part", "oa_q", "wq_b_part", "qr_q"):
                            _b = _atts[_st].bufs[0].get(_nm)
                            if torch.is_tensor(_b):
                                import numpy as _npa
                                _npa.save(os.path.join(a.out, "dl_attn0_%s_r%d.npy" % (_nm, RANK)),
                                          _b.view(torch.uint8).cpu().numpy())
                        _oq = _atts[_st].bufs[0].get("o_q")
                        if torch.is_tensor(_oq):
                            import numpy as _npr9
                            _npr9.save(os.path.join(a.out, "dl_attn0_oq_r%d.npy" % RANK),
                                       _oq.view(torch.uint8).cpu().numpy())
                        log("[hid-dbg] attn0 hc_small %s" % [round(float(x),4) for x in _atts[_st].w["hc_small"].float().flatten()[:9]])
                        try:
                            _bs = _atts[_st].bufs[0]
                            _sm = []
                            for _k, _v in sorted(_bs.items()):
                                if torch.is_tensor(_v) and _v.numel() and _v.dtype not in (torch.int32, torch.int64):
                                    _sm.append("%s %.4f" % (_k, float(_v.float().abs().mean())))
                            log("[hid-dbg] draft attn0 bufs: " + ", ".join(_sm[:24]))
                        except Exception as _e:
                            log("[hid-dbg] draft attn0 bufs unreadable: %s" % _e)
                    # (13.ar.334) the per-stage chain tensors: the attention s x_out (the MoE s input) and the
                    # MoE s x_out (the next stage s input / the head s input at stage 2)
                    if _ain is not None:
                        _npr5.save(os.path.join(a.out, "dl_st%d_ax.npy" % _st), _ain.float().cpu().numpy())
                    _npr5.save(os.path.join(a.out, "dl_st%d_as.npy" % _st),
                               _aR.view(T, HC, HID).float().cpu().numpy())
                    _npr5.save(os.path.join(a.out, "dl_st%d_m.npy" % _st), m_c.view(T, HID).float().cpu().numpy())
                # (13.ar.333) THE CHAIN, INSIDE THE LOOP (the 13.ar.332 dump edit had left this after it: stages 1
                # and 2 were both fed the stage-0 embed input, never the previous stage's output).
                x_c = m_c
            if os.environ.get("DSV41_E2E_DLDUMP") and RANK == 0:
                log("[hid-dbg] moe2 w keys: %s" % sorted(_moes[2].w.keys())[:12])
                if _moes[2].w.get("x_out") is not None:
                    import numpy as _npr4
                    _npr4.save(os.path.join(a.out, "dl_hidden.npy"),
                               _moes[2].w["x_out"].view(-1, HID).float().cpu().numpy())
                    log("[hid-dbg] saved dl_hidden.npy (stage 2 s normed head input)")
            return DRAFT_MOE[2].w["logits"]
    sm = Lm.StaticMoE(L, a.checkpoint, RANK, WORLD, dev, a.out, _pdl_l, pool, norm_next=not en,
                      mhc=MHC, stats=False, engram=en, gamma_name="norm.weight" if head else None,
                      engram_kv=_kv, head=head,
                      step_gen=(STEP_GEN if _kv is not None else None),
                      prefetched=(_pf_fut.get(L).result() if _pf_fut else None),
                      rows_tensor=(_ADAPT["rows_dev"] if (_ADAPT.get("pre_ok") and _ADAPT.get("runtime")) else None))
    if MEGA_GRAPH_SLOTS:
        ac, mc = sa.info["cluster_size"], sm.info["cluster_size"]
        attn_lists = {len(lists) for lists in sa.info["plan"]["lists"]}
        moe_lists = {len(lists) for lists in sm.info["plan"]["lists"]}
        # Under FlashMLA the attention launch carries no wo_a (FlashMLA writes o_q and attn_tail does
        # wo_a+wo_b+mHC), so it is a cluster-1 launch by construction and cluster_w does not apply.
        _want_ac = 1 if SA_FLASHMLA else cluster_w
        if ac != _want_ac or mc == 8 or attn_lists != {sms} or moe_lists != {moe_sms}:
            raise RuntimeError(f"Mega Graph slots L{L}: attention {attn_lists}/cluster {ac}, "
                               f"MoE {moe_lists}/cluster {mc}; expected CTA budgets {sms}/{moe_sms} "
                               f"and cluster widths {_want_ac}/non-8")
        log(f"L{L} Mega Graph slots: attention={sms}/cluster {ac}, MoE={moe_sms}/cluster {mc}")
    moe.append(sm)
    _ph("StaticMoE", _t_ph)
    log(f"L{L} {variants[L]}: attn+MoE built, {(time.perf_counter() - t0) / 60:.1f} min, "
        f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GB free")
log(f"built {a.layers} layers in {(time.perf_counter() - t0) / 60:.1f} min on rank {RANK}")
if _pf_pool is not None:
    _pf_pool.shutdown()
_adapt_build_variants()
if os.environ.get("MIRAGE_BUILD_TIMING") == "1":
    tot = sum(_phase_t.values()) or 1.0
    for k, v in sorted(_phase_t.items(), key=lambda kv: -kv[1]):
        log(f"[build-timing] {k:14s} {v:8.1f} s  {100.0 * v / tot:5.1f}%")
    log(f"[build-timing] {'TOTAL':14s} {tot:8.1f} s")
if GATE_GEN_OFF:
    STEP_GEN_OFF = torch.zeros(1, dtype=torch.int32, device=dev) + GATE_GEN_OFF
X_EG = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)   # Engram next-x (host derive or gate NX)
R_EG = torch.zeros(T, HC, HID, dtype=torch.bfloat16, device=dev)  # Engram residual R'' (streams_eg), fixed for graph bind
if GATE_ON and EG_ON and NO_MOE_POST and os.environ.get("DSV41_E2E_EG_HOST_NOENGRAM", "0") == "0":
    os.environ.setdefault("STATIC_TOKENS", str(T))
    import gate_demo as _gd
    for _L in sorted(EG_HOST):
        if _L >= a.layers:   # a partial-layer run builds only the Engram hosts inside it
            continue
        _gw = {"streams": torch.zeros(T, HC * HID, dtype=torch.bfloat16, device=dev),
               "eg_kv": EG_KV[_L][0], "eg_qk": moe[_L].w["eg_qk"], "streams_eg": moe[_L].w["streams_eg"],
               "step_gen": STEP_GEN}
        _nx = EG_X_ON
        if _nx:
            # Gate NX writes next Engram attn input into X_EG (same arithmetic as eg_next_x / _apply_pre).
            # h_pre: MoE hc_coef_layer output (ffn_pre); eg_gamma: layers.{host+1}.attn_norm.weight.
            # NX requires TEN (eg_kv tensor) + REARM (serving build) — see engram_gate.cuh static_assert.
            if "h_pre" not in moe[_L].w:
                raise SystemExit(f"gate L{_L} EG_X: MoE missing h_pre")
            _gw["h_pre"] = moe[_L].w["h_pre"]
            _gw["eg_gamma"] = _read(f"layers.{_L + 1}.attn_norm.weight").bfloat16().to(dev).contiguous()
            _gw["x_next"] = X_EG
            _gw["norm_eps"] = float(cfg["norm_eps"])
            os.environ["DSV41_GATE_REARM"] = "1"
        if GATE_GEN_OFF:   # (12.59.10) the gate reads its own counter, offset by GATE_GEN_OFF: a read-side-only drift
            _gw["step_gen"] = STEP_GEN_OFF if STEP_GEN_OFF is not None else torch.zeros(1, dtype=torch.int32, device=dev)
        # (13.ar.49) PDL_TRIGGER: 0 lets the next kernel launch at this one's end, 1 at its start (every CTA the
        # moment it enters), 2 when a CTA starts a residual_add task (CTAs without one, at their end -- core.cuh's
        # documented default). `bool(a.pdl)` made this 1 for every --pdl 1 run, which releases all CTAs at once: the
        # next kernel's CTAs then land together and retire together, and the boundary has no spread to overlap with.
        # DSV41_PDL_TRIGGER selects it explicitly; unset keeps the old value.
        _ptrg = os.environ.get("DSV41_PDL_TRIGGER")
        _flags = ["-DSTATIC_RESET_IN_KERNEL",
                  "-DSTATIC_PDL_TRIGGER=%d" % (int(_ptrg) if _ptrg is not None else int(bool(a.pdl)))]
        if os.environ.get("DSV41_GATE_REARM", "0") != "0":
            _flags.append("-DSTATIC_REARM")
        # (13.ar.36) _nx no longer forces -DSTATIC_REARM: the NX block carries its own token-wide counter now.
        _gsk, _gbufs, _ginfo = _gd.build([_gw], os.path.join(a.out, f"gate{_L}_rank{RANK}"), extra_flags=_flags,
                                         device=dev.index, num_gpus=WORLD, rank=RANK, exchange_pool=pool, nx=_nx)
        GATE_K[_L] = (_gsk, _gw)
        log(f"[gate] L{_L}: standalone gate built (kv {tuple(_gw['eg_kv'].shape)}, pdl {int(bool(a.pdl))}, nx={int(_nx)})")
if os.environ.get("DSV41_E2E_KEYS", "0") != "0" and RANK == 0:
    for _i in range(min(2, a.layers)):
        log(f"  keys attn{_i}: " + " ".join(sorted(k for k in attn[_i].w if any(t in k for t in ("eg_", "h_pre", "streams", "x")))))
        log(f"  keys moe{_i}: " + " ".join(sorted(k for k in moe[_i].w if any(t in k for t in ("eg_", "h_pre", "streams", "x")))))
        if attn[_i].bufs:
            log(f"  bufs attn{_i}: " + " ".join(sorted(attn[_i].bufs[0])))
        if moe[_i].bufs:
            log(f"  bufs moe{_i}: " + " ".join(sorted(moe[_i].bufs[0])))

# 12.59.2: with the hop's post the head layer's head_nodes leave the MoE kernel. This run's T is 1, and the static
# head kernel is built for T=8 only, so the head is computed here: this rank's vocab rows of head_w (the static head's
# own shard), fp32, gathered in rank order and trimmed to the vocab -- the same three steps head_nodes does.
HEAD_K = True


def _head_logits(i, x):
    hw = moe[i].w["head_w"]
    # (DSV41_BF16_TILEMAJOR) the host matmul needs the logical rows of the K64-chunk-major packed head_w
    if os.environ.get("DSV41_BF16_TILEMAJOR", "0") == "1" and hw.shape[0] % 128 == 0 and hw.shape[1] % 128 == 0:
        from mirage.mpk.static_megakernel import tm_bf16_unpack
        hw = tm_bf16_unpack(hw)
    part = torch.matmul(x.float(), hw.float().t()).contiguous()
    if WORLD > 1:
        buf = torch.empty(WORLD * part.shape[0], part.shape[1], dtype=part.dtype, device=part.device)
        dist.all_gather_into_tensor(buf, part)
        full = buf.view(WORLD, part.shape[0], part.shape[1]).reshape(-1)
    else:
        full = part.reshape(-1)
    V = moe[i].w["logits"].shape[1]
    return full[:V].view(1, V)

# ---- one kernel a layer (--fuse-sublayers) -------------------------------------------------------------------
# Built AFTER the two-kernel layers: each fused kernel is the two layers' own graphs on one mpk, planned by their own
# verified schedules. It reads and writes their tensors, so the fill below (and the caches it fills) is what it reads.
fused = []
if FUSE:
    t0 = time.perf_counter()
    # DSV41_DEFER_BUILD: queue every layer's nvcc on a pool and load them afterwards (static_schedule.DeferredStatic).
    # The 40 layer.cu files differ only in the plan tables, so 40 serial 9.7 s nvcc passes used to be 6.5 min of
    # idle host; queued they overlap. The load stays here (it touches CUDA and the layer's exchange slot).
    defer = os.environ.get("DSV41_DEFER_BUILD", "1") != "0"
    for L in range(a.layers):
        fl = Lm.StaticFusedLayer(attn[L], moe[L], pool, WORLD, RANK, dev, out_root=a.out, defer=defer)
        fused.append(fl)
        log(f"L{L} {variants[L]}: fused attn+MoE {'queued' if defer else 'built'}, "
            f"{len(fl.info['grids'])} nodes, {(time.perf_counter() - t0) / 60:.1f} min")
    if defer:
        _tq = time.perf_counter() - t0
        log(f"queued {len(fused)} fused layers in {_tq:.1f} s on rank {RANK}; waiting for nvcc")
        for fl in fused:
            fl._finalize()
        log(f"loaded {len(fused)} fused layers (queued {_tq:.1f} s, total {(time.perf_counter() - t0) / 60:.1f} min)")
    log(f"built {len(fused)} fused layers in {(time.perf_counter() - t0) / 60:.1f} min on rank {RANK}")
    # (FUSE) StaticFusedLayer builds a fresh kernel and does not inherit StaticAttn's eg_kv_mc rebind (the
    # gathered-key multicast address). Without it allreduce_send pushes the Engram kv into the stand-in
    # zeros tensor and engram_gate spins forever on 0xFF (L0/L13): bind it here from EG_KV.
    for _L in range(len(fused)):
        if _L in EG_KV:
            fused[_L]._rb("a.eg_kv_mc", EG_KV[_L][2])

if a.build_only:
    torch.cuda.synchronize()
    dist.barrier()
    log(f"build-only: loaded {a.layers} layers on all {WORLD} ranks; no decode launched")
    for layer in fused + attn + moe:
        layer.sk.finalize()
    dist.barrier()
    dist.destroy_process_group()
    os._exit(0)

# The caches are either the prefill's real bytes (--inputs-dir) or, with no prefill, the layer demos' random fill.
#
# ORDER MATTERS, and it was the whole of attn L3's 0x7fff. The serving build (STATIC_RESET_IN_KERNEL) memsets every
# buffer whose reader re-arms it (by_reader) to its sentinel, 0xFF -- which is NaN in e4m3 -- and "@prime" replays
# that once. Done AFTER a fill, it wipes the bytes just loaded and the first launch reads a NaN window; L3 is the
# first Reuse layer, its caches are the ones re-armed by its own reader, and it was the first layer to show it.
# So: prime EVERY layer first (the post-build sentinel state, as the host reset path leaves it), then fill.
if os.environ.get("DSV41_E2E_REBIND_POS"):
    # diagnostic: rebind every attention layer's positions/graph tensors to a constant BEFORE capture.
    # If the kernel then writes its KV at (value % W), rebind reaches it; if it stays at row 0, the
    # graph is reading addresses that none of these calls can move.
    _v = int(os.environ["DSV41_E2E_REBIND_POS"])
    _tp = torch.full((T,), _v, dtype=torch.int32, device=dev)
    for sa in attn:
        try:
            sa.sk.rebind("positions", _tp.data_ptr())
        except Exception as e:
            log(f"[rebind] positions failed: {type(e).__name__}: {e}")
    log(f"[rebind] positions -> {_v} (expect KV row {_v % int(Lm.attn_demo.W)})")
for sa in attn + fused:
    try:
        sa.sk.rebind("@prime", 0)
    except Exception as e:
        log(f"  @prime not available: {type(e).__name__}")
torch.cuda.synchronize()

for L, sa in enumerate(attn):
    if PRE:
        _fill_real_kv(sa, L)
    else:
        Lm.attn_demo.random_inputs(sa.w, sa.variant, sa.ratio, pos)
        # random_inputs masks window_cache's e4m3 bytes with 0xFE but NOT compress_cache's, so ~2/256 of the
        # compressed KV bytes are 0x7F / 0xFF -- NaN in e4m3. One layer never notices (its y is discarded); a
        # 40-layer chain pushes them through every mHC residual until x is all NaN by L3 (ratio 2's first layer).
        # Mask them here: the same random bytes, only the NaN encodings removed.
        cc = sa.w.get("compress_cache")
        if cc is not None and not SA_MEGA_NATIVE_KV:  # legacy rows only
            cc[..., :Lm.attn_demo.D // 2].bitwise_and_(0xFE)
        ik = sa.w.get("index_k")              # rows are 64 value bytes then 4 scale bytes
        if ik is not None:
            ik[..., :64].bitwise_and_(0xFE)
    Lm.attn_demo.window_tables(sa.w)          # (the real dump's rows too: the table is a function of positions)
    Lm.attn_demo.compress_lengths(sa.w, sa.ratio)
if ZERO_KV:                                   # diagnosis only: K = 0 everywhere (value AND scale bytes), so
    for sa in attn:                           # S = q . 0 = 0 and no KV byte can produce a NaN; any NaN left is
        for nm in ("compress_cache", "index_k", "window_cache"):   # the q side or the kernel's own arithmetic
            t = sa.w.get("compress_cache_data", sa.w.get(nm)) if nm == "compress_cache" else sa.w.get(nm)
            if t is not None:
                t.zero_()
if MASK_FF:                                   # legacy import diagnostic
    for sa in attn:
        fields = (("index_k", 64),) if SA_MEGA_NATIVE_KV else (("compress_cache", Lm.attn_demo.D // 2), ("index_k", 64))
        for nm, nv in fields:   # value bytes. Masking says
            t = sa.w.get(nm)                  # whether the chain reads them at all
            if t is not None:
                t.view(torch.uint8)[..., :nv].bitwise_and_(0xFE)
torch.cuda.synchronize()
if RANK == 0 and os.environ.get("DSV41_E2E_PTR_TL"):
    for _L in (0, 2):
        _wc = attn[_L].w.get("window_cache")
        log("[tl] after-fill L%d wc_ptr=%s" % (_L, int(_wc.data_ptr()) if _wc is not None else -1))
# Every rank builds its own copy, and the build times differ (nvcc per rank). A static layer's sum_store collects
# all ranks' parts, so a rank that launches first spins inside the kernel until the last rank launches: barrier here.
dist.barrier()
zeros_R = torch.zeros(T, HC, HID, dtype=torch.bfloat16, device=dev)
zeros_R[0].copy_(S0.view(HC, HID).to(dev))   # hc_broadcast: the prefill's embedding in every stream at row 0
# T = 1: one row. T = 8 (the design size): row 0 is the step's real input and the padding rows stay zero (SGLang's
# padding rows are zeros too; duplicating the token into them made the chain's stats differ from the reference).
x = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)
x[0].copy_(X0.to(dev))
p = positions
# Correctness probe: feed a layer the exact recorded previous MoE output.
# The two tensors remain live at fixed addresses for CUDA graph replay.
PIN_LAYER = int(os.environ.get("DSV41_E2E_PIN_LAYER", "0"))
PIN_INPUT = None
PIN_MOE0 = None
if (pin_moe0_dir := os.environ.get("DSV41_E2E_PIN_MOE0")):
    if T != 1 or not (MEGA_PROJECTION_SLOTS and GRAPH) or EG_ON:
        raise ValueError("pinned MoE input requires a B=1 Mega projection graph without Engram")
    def _load_moe0_input(name, shape):
        with open(os.path.join(pin_moe0_dir, f"attn00_{name}.bin"), "rb") as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.bfloat16).reshape(shape).to(dev)
    PIN_MOE0 = (_load_moe0_input("x_out", (T, HID)),
                _load_moe0_input("streams_out", (T, HC, HID)))
if PIN_LAYER:
    if T != 1 or not (FUSE or MEGA_PROJECTION_SLOTS) or not GRAPH or not 0 < PIN_LAYER < a.layers or EG_ON:
        raise ValueError("pinned layer input requires a B=1 fused or Mega projection graph without Engram")
    source = os.environ["DSV41_E2E_PIN_CHAIN"]
    def _load_pinned_output(name, shape):
        file = os.path.join(source, f"moe{PIN_LAYER - 1}_{name}.bin")
        if not os.path.exists(file):
            file = os.path.join(source, f"moe{PIN_LAYER - 1:02d}_{name}.bin")
        with open(file, "rb") as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.bfloat16).reshape(shape).to(dev)
    PIN_INPUT = (_load_pinned_output("x_out", (T, HID)),
                 _load_pinned_output("streams_out", (T, HC, HID)))
DEBUG = os.environ.get("DSV41_E2E_DEBUG", "0") != "0"


def _trace(layer, tag):
    """TRACE: every float/uint buffer this layer holds that is polluted (any 0xFF byte, any non-finite value).

    Called before and after a launch with the GPU idle (the caller synchronizes): the difference says whether the
    layer WROTE the pollution or READ it. A buffer that is already polluted BEFORE its first launch is the one the
    reset protocol failed to prepare -- window_cache is not in any layer's reset list, but the polled ones are."""
    rows = []
    for nm, t in (layer.w or {}).items():
        if not torch.is_tensor(t) or t.numel() == 0:
            continue
        if t.dtype in (torch.float32, torch.bfloat16, torch.float16):
            nf = int((~torch.isfinite(t.detach().flatten())).sum())
            if nf:
                # The payload says which: 0xFF.. is this codebase's not-written sentinel (REARM), anything else
                # arithmetic (0x7FFF in bf16 is the fp32 0x7fffffff __fdividef produces).
                pat = torch.unique(t.detach().view(torch.int16).flatten()[~torch.isfinite(t.detach().flatten())]
                                   ) if t.dtype == torch.bfloat16 else None
                ps = "" if pat is None else f" bits {[hex(v & 0xFFFF) for v in pat.tolist()[:4]]}"
                rows.append(f"{nm} {tuple(t.shape)} {t.dtype}: {nf}/{t.numel()} NOT FINITE{ps}")
        b = t.detach().view(torch.uint8) if t.dtype == torch.uint8 else None
        if b is not None:
            n = int((b == 0xFF).sum())
            if n:
                rows.append(f"{nm} {tuple(t.shape)} uint8: {n}/{b.numel()} bytes 0xFF")
        elif t.is_floating_point() is False:   # int32/int64: the step's tables. -1 is this build's 0xFF sentinel here
            f = t.detach().flatten()
            if t.numel() <= 16:                # positions, window_loc: always show
                rows.append(f"{nm} {tuple(t.shape)} {t.dtype}: {f.tolist()}")
            elif t.numel() <= 4096:
                n = int((f < 0).sum())
                if n:
                    rows.append(f"{nm} {tuple(t.shape)} {t.dtype}: {n}/{f.numel()} negative (first {f[:6].tolist()})")
            else:
                n = int((f < 0).sum())
                if n:
                    rows.append(f"{nm} {tuple(t.shape)} {t.dtype}: {n}/{f.numel()} negative (first {f[:6].tolist()})")
        elif t.numel() <= 16:                  # attn_sink (8 fp32): a NaN sink makes every exp() NaN
            rows.append(f"{nm} {tuple(t.shape)} {t.dtype}: {[round(v, 5) for v in t.detach().flatten().float().tolist()]}")
    # the node buffers: the kernel's own intermediate results, and where the by_reader resets live (host.cuh's
    # s.resets is built from these, not from w). All uint8; a build-time memset leaves the by_reader ones 0xFF.
    nb = getattr(layer, "bufs", None)
    if isinstance(nb, list) and nb:
        for si, sd in enumerate(nb):           # one dict per slot: the kernel writes slot si, not just bufs[0]
            for nm, t in (sd or {}).items():
                if not torch.is_tensor(t) or t.numel() == 0:
                    continue
                n = int((t.detach().view(torch.uint8) == 0xFF).sum())
                if n:
                    head = t.detach().view(torch.uint8).flatten()[:8].tolist()
                    # which QUARTER is polluted: a combine="slots" layout is [K parts][...], so a whole untouched part
                    # is one contiguous 0xFF run (which part of the K loop never ran or never landed)
                    u = t.detach().view(torch.uint8).flatten()
                    q4 = [int((u[i * u.numel() // 4:(i + 1) * u.numel() // 4] == 0xFF).sum()) for i in range(4)]
                    rows.append(f"[{si}]node:{nm} {tuple(t.shape)}: {n}/{t.numel()} bytes 0xFF"
                                f"{'  head ' + ''.join(f'{v:02x}' for v in head) if n == t.numel() * t.element_size() else ''}"
                                f"  quarters {q4}")
    return f"  [{tag}] " + ("; ".join(rows[:22]) if rows else "all clean")


def _progress(layer, tag=""):
    """DEBUG: dump this kernel's task counters and start barrier, so a spinning node is visible while it never returns."""
    sk = layer.sk
    try:
        import numpy as np
        lay = sk.layout()
        # the layer's module wraps only this process's GPU: its index is 0, not RANK
        cnt = np.frombuffer(sk.read(0, "counters"), dtype=np.uint32)
        bar = np.frombuffer(sk.read(0, "start_barrier"), dtype=np.int64)
        per = lay["counters_per_line"]
        hot = [(i * per + j, int(v)) for i in range(lay["counter_lines"])
               for j, v in enumerate(cnt[i * per:(i + 1) * per]) if v]
        st = np.frombuffer(sk.read(0, "stamps"), dtype=np.int64).reshape(lay["num_sms"], lay["num_stamps"])
        entered = int((st[:, lay["stamp_start"]] > 0).sum())
        t0 = int((st[:, lay["stamp_task0"]] > 0).sum())
        t1 = int((st[:, lay["stamp_task1"]] > 0).sum())
        # Every rank, to a file: the point is whether the other seven are even in the kernel.
        with open(f"{a.out}/hang_rank{RANK}_{tag.replace(' ', '_')}.txt", "w") as fh:
            fh.write(f"{tag} rank {RANK}: {len(hot)}/{cnt.size} nonzero\n")
            fh.write(f"  (line*{per}+slot -> value): {hot[:60]}\n")
            fh.write(f"  SMs entered {entered}/{lay['num_sms']}, task0 started {t0}, task1 started {t1}, "
                     f"ended {int((st[:, lay['stamp_end']] > 0).sum())}\n")
            try:                                  # the timing build: every task stamps its start and end
                fh.write("  per SM stamps (start, task0, task1, end):\n")
                for smx in range(st.shape[0]):
                    row = [int(v) for v in st[smx]]
                    if any(row):
                        fh.write(f"    SM{smx}: {row}\n")
            except Exception:
                pass
            # What the spinning nodes poll are tensors, not counters: list them (metadata only -- any CUDA op
            # here would queue behind the kernel that never returns, and the dump would never be written).
            fh.write("  buffers (name, shape, dtype, device ptr):\n")
            for nm, t in list(layer.w.items())[:40]:
                try:
                    if not torch.is_tensor(t) or t.numel() == 0:
                        continue
                    fh.write(f"    {nm} {tuple(t.shape)} {t.dtype} @0x{t.data_ptr():x}\n")
                except Exception as e:
                    fh.write(f"    {nm}: unreadable {type(e).__name__}\n")
        log(f"    {tag} rank {RANK}: {len(hot)}/{cnt.size} counters nonzero, start_barrier {int(bar[0])}")
        log(f"    (line*{per}+slot -> value): {hot[:40]}")
        log(f"    SMs entered: {entered}/{lay['num_sms']}, ended: "
            f"{int((st[:, lay['stamp_end']] > 0).sum())}")
    except Exception as e:
        print(f"[e2e] {tag} rank {RANK} counters unreadable: {type(e).__name__}: {e}", flush=True)


_CAP = False        # True while a CUDA graph is being captured: nothing inside may touch the host
_G = []             # one graph per segment (see _segments)
_SEGS = []
_GRAPH_ARGMAX_REQUESTED = os.environ.get("DSV41_SPEC_GRAPH_ARGMAX", "0") == "1"
_GRAPH_ARGMAX_ROWS = 6
_GRAPH_ARGMAX = None
_SX = _SR = None    # the [T, HID] x and the [T, HC, HID] residual the next sublayer reads
SUB = []            # per layer: (attn, R view, x_out, moe, R'' view or None, x_out or None)
FSUB = []           # (--fuse-sublayers) per layer: (fused, R'' view, x_out or None)
XIN = []            # (--dump + DSV41_E2E_DUMPX) per layer: the (x, R) it was launched with, for the divergence hunt


def _prepare_sublayers(moe_list=None) -> None:
    """The per-layer tensors _sublayer binds, resolved once.

    Every one of them is an address that does not change from step to step (a node's own output buffer, rebound once by
    the first step), so re-doing the dict lookups and the .view() in the hot loop was 160 dict hits and 160 view objects
    a step for values that are constant after the first step. BIT-NEUTRAL BY CONSTRUCTION: nothing here computes, it
    only remembers the same tensors _sublayer would have looked up."""
    SUB.clear()
    _ml = moe if moe_list is None else moe_list
    for i in range(a.layers):
        aR = attn[i].w["streams_out"].view(T, HC, HID)
        aX = attn[i].w["x_out"]
        # R'' when this MoE hosts an Engram (its residual REPLACES R', so the next attention's post reads R''), R'
        # otherwise -- full_decode.py:498 takes the same branch. Using streams_out here was the harness's one real
        # divergence from the reference chain: bit-exact at L0, 56% off at L1, and 1.35x of the logits band instead
        # of 0.87x (FINDINGS 12.45.1).
        mR = (_ml[i].w["streams_eg"] if "streams_eg" in _ml[i].w else _ml[i].w["streams_out"]).view(T, HC, HID)
        mX = _ml[i].w.get("x_out")
        SUB.append((attn[i], aR, aX, _ml[i], mR, mX))
    FSUB.clear()
    for i in range(len(fused)):
        # the same two addresses the two-kernel path reads, from the fused kernel's MoE (which is the same w dict): R''
        # when this layer hosts the Engram, x_out when its post made the next attention's input (None on an Engram host)
        FSUB.append((fused[i], fused[i].out_streams().view(T, HC, HID), moe[i].w.get("x_out")))



def _attn_post_ll(i: int, y: torch.Tensor, R: torch.Tensor):
    """After NCCL-summed attn output y [T,HID] bf16: mHC post + RMSNorm into streams_out/x_out.
    Matches hc_post_combine: R'_j = bf16(post_j*y + sum_i comb[i][j]*R_i); x = rmsnorm(pre·R')."""
    lay = attn[i]
    coef = lay.bufs[0]["hc_coef"].view(torch.float32)
    pre = coef[0:HC].view(T, HC)
    post = coef[HC:2 * HC].view(T, HC)
    comb = coef[2 * HC:2 * HC + HC * HC].view(T, HC, HC)  # [src, tgt]
    gam = lay.w.get("gamma_next", _GAMMA_ONES)
    # R: [T,HC,HID] bf16; y: [T,HID] bf16 (already allreduced)
    Rf = R.float().view(T, HC, HID)
    yf = y.float().view(T, HID)
    # Rp[t,j,:] = post[t,j]*y + sum_i comb[t,i,j]*R[t,i,:]
    Rp = post.unsqueeze(-1) * yf.unsqueeze(1)
    Rp = Rp + torch.einsum("tij,tik->tjk", comb, Rf)
    Rp = Rp.bfloat16()
    lay.w["streams_out"].view(T, HC, HID).copy_(Rp)
    # x = rmsnorm(sum_j pre_j * Rp_j) * gamma
    xf = (pre.unsqueeze(-1) * Rp.float()).sum(1)  # [T,HID]
    xf = xf.bfloat16().float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + float(cfg["norm_eps"])) * gam.float().view(1, -1)
    xo = xf.bfloat16()
    lay.w["x_out"].view(T, HID).copy_(xo)
    return Rp, xo

def _hop_attn(i: int, R: torch.Tensor):
    """sgl-nvidia-mega's hop A for the attention post (DSV41_E2E_HOP): the sum_store's local TP-partial from the
    exchange's current launch set, then AllReduceMHC (3-generation mailbox + PDL) does the all-reduce, the mHC post
    and the RMSNorm. Returns (streams_out [T, HC*HID], x_out [T, HID])."""
    lay = attn[i]
    # DSV41_NO_ATTN_POST: sum_store wrote the LOCAL K-sum to the fixed `partial` buffer (no exchange, no set parity),
    # so the graph replays read the same address.
    x = lay.w["partial"].view(T, HID).contiguous()
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        ik = f"snap.a.in{i}"
        if ik not in _HOP_SNAP:
            _HOP_SNAP[ik] = torch.empty_like(x)
        _HOP_SNAP[ik].copy_(x)
        x = _HOP_SNAP[ik]
    coef = lay.bufs[0]["hc_coef"].view(torch.float32)
    pre = coef[0:HC].view(T, HC).contiguous()
    post = coef[HC:2 * HC].view(T, HC).contiguous()
    comb = coef[2 * HC:2 * HC + HC * HC].view(T, HC, HC).contiguous()
    # (12.59.5) an Engram host has no next input (its Engram layer derives x from R on the host), so it has no
    # gamma_next: the hop still runs the post and writes R; the norm it computes with a ones weight is discarded.
    _gam = lay.w.get("gamma_next")
    if _gam is None:
        _gam = _GAMMA_ONES
    Rv = R.view(T, HC, HID)
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        rk = f"snap.a.R{i}"
        if rk not in _HOP_SNAP:
            _HOP_SNAP[rk] = torch.empty(T, HC, HID, dtype=Rv.dtype, device=Rv.device)
        _HOP_SNAP[rk].copy_(Rv)
        Rv = _HOP_SNAP[rk]
    elif not Rv.is_contiguous():
        Rv = Rv.contiguous()
    so, xo = HOP(x, Rv, post, comb, pre, _gam, HOP_EPS)
    HOPIN[i] = x
    HOPOUT[i] = (so, xo)
    HOPOUT_A[i] = (so, xo)  # attn hop must not be overwritten by the MoE hop at the same layer index
    # Stable snapshots: _obuf slots can be reused across hops under some layouts; SIG must hash these.
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        sk, xk = f"snap.a.so{i}", f"snap.a.xo{i}"
        if sk not in _HOP_SNAP:
            _HOP_SNAP[sk] = torch.empty_like(so)
            _HOP_SNAP[xk] = torch.empty_like(xo)
        _HOP_SNAP[sk].copy_(so); _HOP_SNAP[xk].copy_(xo)
        HOPOUT[i] = HOPOUT_A[i] = (_HOP_SNAP[sk], _HOP_SNAP[xk])
        return _HOP_SNAP[sk].view(T, HC, HID), _HOP_SNAP[xk].view(T, HID)
    return so.view(T, HC, HID), xo.view(T, HID)


def _hop_moe(i: int, R: torch.Tensor):
    """hop B: the MoE's local partial (sum_store LOCAL_ONLY) + AllReduceMHC for the TP all-reduce, the mHC post and
    the next norm. Returns (streams_out [T, HC, HID], x_out [T, HID])."""
    lay = moe[i]
    x = lay.w["partial"].view(T, HID).contiguous()
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        ik = f"snap.m.in{i}"
        if ik not in _HOP_SNAP:
            _HOP_SNAP[ik] = torch.empty_like(x)
        _HOP_SNAP[ik].copy_(x)
        x = _HOP_SNAP[ik]
    coef = lay.bufs[0]["hc_coef"].view(torch.float32)
    pre = coef[0:HC].view(T, HC).contiguous()
    post = coef[HC:2 * HC].view(T, HC).contiguous()
    comb = coef[2 * HC:2 * HC + HC * HC].view(T, HC, HC).contiguous()
    _gam = (lay.w["gamma_next"] if "gamma_next" in lay.w else _GAMMA_ONES)
    Rv = R.view(T, HC, HID)
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        rk = f"snap.m.R{i}"
        if rk not in _HOP_SNAP:
            _HOP_SNAP[rk] = torch.empty(T, HC, HID, dtype=Rv.dtype, device=Rv.device)
        _HOP_SNAP[rk].copy_(Rv)
        Rv = _HOP_SNAP[rk]
    elif not Rv.is_contiguous():
        Rv = Rv.contiguous()
    so, xo = HOP(x, Rv, post, comb, pre, _gam, HOP_EPS)
    HOPIN[i] = x
    HOPOUT[i] = (so, xo)      # the SIG hashes these tensors: the hop's outputs are not in the static w anymore
    if os.environ.get("DSV41_E2E_SNAP_HOP", "1") != "0":
        sk, xk = f"snap.m.so{i}", f"snap.m.xo{i}"
        if sk not in _HOP_SNAP:
            _HOP_SNAP[sk] = torch.empty_like(so)
            _HOP_SNAP[xk] = torch.empty_like(xo)
        _HOP_SNAP[sk].copy_(so); _HOP_SNAP[xk].copy_(xo)
        HOPOUT[i] = (_HOP_SNAP[sk], _HOP_SNAP[xk])
        return _HOP_SNAP[sk].view(T, HC, HID), _HOP_SNAP[xk].view(T, HID)
    return so.view(T, HC, HID), xo.view(T, HID)


def _oq_dump(ai, i, tag, p, layer_x, layer_streams):
    """DSV41_OQ_DUMP=<dir>,<layers a+b>,<calls a layer>: the first `calls` outputs of those layers."""
    import os as _os
    spec = _os.environ.get("DSV41_OQ_DUMP")
    if not spec or RANK != 0 or torch.cuda.is_current_stream_capturing():
        return
    d, layers, calls = spec.split(",")
    if str(i) not in layers.split("+"):
        return
    n = globals().setdefault("_OQ_DUMP_N", {})
    k = (tag, i)
    n[k] = n.get(k, 0) + 1
    if n[k] > int(calls):
        return
    torch.cuda.synchronize(dev)
    # the internal path keeps its attention output in the buffer set; only the FlashMLA path
    # keeps an `o_q` in `w` (a same-named tensor there on the internal path is an audit decoy)
    oq = None
    for b in (ai.bufs or []):
        if b and torch.is_tensor(b.get("o_q")):
            oq = b["o_q"]
            break
    if oq is None:
        oq = (ai.w or {}).get("o_q")
    out = {"o_q": oq.detach().float().cpu() if torch.is_tensor(oq) else None}
    for name in ("index_k", "compress_cache", "candidates", "cmp_state"):
        x = (ai.w or {}).get(name)
        if torch.is_tensor(x):
            out["state_" + name] = x.detach().cpu().clone()
    for name in ("streams_out", "streams", "h_pre"):
        x = (ai.w or {}).get(name)
        if torch.is_tensor(x):
            out["post_" + name] = x.detach().cpu().clone()
    for name in ("positions", "window_rows", "window_loc", "compress_idx", "y", "x_out", "attn_sink"):
        x = (ai.w or {}).get(name)
        if torch.is_tensor(x):
            out[name] = x.detach().cpu()
    for name in ("scores", "q_idx", "iq_part", "wp_part", "qr_q", "x_q"):
        for bset in (ai.bufs or []):
            x = bset.get(name) if bset else None
            if torch.is_tensor(x):
                out["buf_" + name] = x.detach().cpu()
    out["x"] = layer_x.detach().cpu()
    out["input_streams"] = layer_streams.detach().cpu()
    out["input_x_ptr"] = layer_x.data_ptr()
    out["input_streams_ptr"] = layer_streams.data_ptr()
    out["bound_x_ptr"] = ai.sk.get_binding("x")
    out["bound_streams_ptr"] = ai.sk.get_binding("streams")
    wc = (ai.w or {}).get("window_cache")
    if torch.is_tensor(wc):
        out["window_cache_row0"] = wc[0].detach().cpu()          # row 0's window slice [W, 528]
    out["p"] = p.detach().cpu() if torch.is_tensor(p) else p
    _pre = globals().get("_OQ_PRE", {}).pop(i, None)
    if _pre is not None:
        out["compress_idx_before"] = _pre.cpu()
    core = (SA_CORES[i] if (SA_CORES and tag == "fmla") else None)
    if core is not None:
        for name in ("q_rows", "indices", "extra_indices", "_o_raw"):
            x = getattr(core, name, None)
            if torch.is_tensor(x):
                out[name] = x.detach().cpu()
        comp = getattr(core, "_compressed", None)
        if comp is not None:
            cache, selected, pages = comp
            ncomp = selected.numel() // max(int(getattr(core, "_rows", 1)), 1)
            sel = selected[:ncomp]
            logical = sel.clamp_min(0).long()
            row = pages[logical // 128].long() * 128 + logical % 128
            out["compressed_rows_row0"] = cache[row].cpu()
            out["compressed_valid_row0"] = (sel >= 0).cpu()
            out["fp4_values"] = core._fp4_values.detach().float().cpu()
    _os.makedirs(d, exist_ok=True)
    torch.save(out, _os.path.join(d, "%s_L%d_%d.pt" % (tag, i, n[k])))
    log("[oq-dump] %s L%d call %d o_q %s" % (tag, i, n[k], tuple(oq.shape) if torch.is_tensor(oq) else None))


def _sublayer(i: int) -> None:
    """Layer i's two launches (attention, then MoE) and the state the next sublayer reads.

    With mHC in the kernels a sublayer does not write y: the attention's sum_store only sends its part (output=None)
    and the kernel's post writes x_out, the normed input of the next sublayer (gamma = the next norm's weight). So
    the chain is x_out -> the next kernel's x, and streams_out -> the next kernel's R.

    Everything here is device work on the current stream plus dict lookups, so the same function is what a captured
    graph replays (DSV41_E2E_GRAPH). _SX / _SR only decide which ADDRESSES the launches bind, and every one of them
    is a layer buffer, so a replay reads whatever the previous segment's kernels wrote -- no host value is involved.
    Host-only instrumentation is therefore gated on _CAP rather than left in: a torch.cuda.synchronize() inside a
    capture is an error, and a dist.barrier() is worse."""
    global _SX, _SR
    xx, R = PIN_INPUT if i == PIN_LAYER and PIN_INPUT is not None else (_SX, _SR)
    if os.environ.get("DSV41_E2E_EG_RCHECK", "0") != "0" and RANK == 0 and i in EG_LAYERS:
        # Print every time (incl. capture): which R address attn actually binds
        log(f"[eg-rbind] L{i} cap={int(_CAP)} R_ptr={R.data_ptr()} R_EG_ptr={R_EG.data_ptr()} "
            f"hop_so_ptr={None if (i-1) not in HOPOUT else HOPOUT[i-1][0].data_ptr()} "
            f"seg_ptr={moe[i-1].w['streams_eg'].data_ptr()} "
            f"R_is_REG={R.data_ptr()==R_EG.data_ptr()}")
    if a.dump and os.environ.get("DSV41_E2E_DUMPX") and not _CAP and len(XIN) <= i:
        # (the divergence hunt, --dump + DSV41_E2E_DUMPX: the x and R each layer is LAUNCHED with, so the first
        #  layer whose input differs from the other chain's is named instead of inferred. First step only.)
        XIN.append((xx.detach().clone(), None if R is None else R.detach().clone()))
    if FUSE:
        # --fuse-sublayers: the same layer in ONE launch. Positions go through the shared table set the same way (my
        # run() reads sa.w["positions"], the tensor every attention layer was rebound to), and the MoE's x is the
        # attention's x_out by a real graph edge, so nothing is rebound between the two halves.
        fl, mR, mX = FSUB[i]
        if not _CAP and DEBUG:
            print(f"[e2e] rank {RANK} launch fused L{i} ({variants[i]})", flush=True)
        _t0 = time.perf_counter() if (HOSTT and not _CAP) else 0.0
        fl.run(xx, p, R, emb=EG_EMB.get(i))
        if not _CAP:
            _wait(fl, f"fused L{i}")
            _sync()
            if HOSTT:
                _HW["fused"] = _HW.get("fused", 0.0) + time.perf_counter() - _t0
        R = mR
        # (norm_next) the next attention's x; an Engram host writes no x_out (EG_LAYERS follows every host with its
        # own layer, which overwrites xx from R'' first) -- the same two lines as the two-kernel path below, except
        # with EG_NX_INK, where the kernel's own gate writes x_out (13.ar.35).
        xx = mX if (EG_NX_INK or not (EG_ON and i in EG_HOST)) else xx
        if not _CAP and a.sync_every and (i + 1) % a.sync_every == 0 and i + 1 < a.layers:
            _sync()
        _SX, _SR = xx, R
        return
    ai, aR, aX, mi, mR, mX = SUB[i]
    if RANK == 0 and i == 0 and os.environ.get("DSV41_E2E_XFLOW"):
        try:
            print("[xflow] gen before L0 launch: %d" % int(ai.sk.read_gen()), flush=True)
        except Exception as _e:
            print("[xflow] read_gen failed: %s" % _e, flush=True)
        # what layer 0 actually starts from, per step: the sum identifies which tensor the chain consumed
        print("[xflow] step %d L0 xx_sum=%.6f R_sum=%.6f ptr=%d"
              % (_STEP_NO[0], float(xx.float().sum()), float(R.float().sum()), int(xx.data_ptr())),
              flush=True)
    if not _CAP:
        if DEBUG:                            # every rank, so a rank that never reaches the launch is visible
            print(f"[e2e] rank {RANK} launch attn L{i} ({variants[i]})", flush=True)
        if TRACE and i in TRACE:
            torch.cuda.synchronize(dev)
            log(f"attn L{i} BEFORE" + "\n" + _trace(attn[i], f"L{i} before"))
        if TAG:
            for (tl, tn) in TAG:
                if tl != i:
                    continue
                if tn in (attn[i].w or {}):
                    t = attn[i].w[tn]
                else:
                    t = (attn[i].bufs[0] or {}).get(tn) if attn[i].bufs else None
                if t is not None:
                    t.view(torch.uint8).fill_(0xAB)
                    log(f"attn L{i}: {tn} tagged 0xAB")
    _t0 = time.perf_counter() if (HOSTT and not _CAP) else 0.0
    # (13.ar.35, fixed) the ATTENTION is the one that gathers the kv when the gate path is on (12.59.5), so it is the
    # one that needs the gathered rows: the condition is the gate's, not its negation. Passing None here left the
    # attention's gather reading a buffer nothing had written, which is what made R'' differ by 0.0069 -- the
    # in-kernel NX block was never the problem.
    if os.environ.get("DSV41_TARGET_LAYER_EXPORT"):
        # These copies become graph nodes during capture, refreshed on replay.
        # Actual p and cloned inputs are checked against the requested row later.
        globals().setdefault("_TARGET_LAYER_WRITES", {})[i] = dict(x=xx.detach().clone(), R=R.detach().clone(), positions=p.detach().clone())
    if globals().get("_BRANCH_CAPTURE_INPUTS") is not None and i in (0, 1, 14):
        globals()["_BRANCH_CAPTURE_INPUTS"][i] = dict(x=xx.detach().clone(), R=R.detach().clone())
    _od = os.environ.get("DSV41_OQ_DUMP") if not _CAP and RANK == 0 else None
    if _od:
        _oq_input_x, _oq_input_R = xx, R
    if _od and RANK == 0 and str(i) in _od.split(",")[1].split("+") and torch.is_tensor((attn[i].w or {}).get("compress_idx")):
        globals().setdefault("_OQ_PRE", {})[i] = attn[i].w["compress_idx"].detach().clone()
    ai.run(xx, p, R, emb=(EG_EMB.get(i) if ((GATE_ON or EG_NX_INK) and EG_ON and i in EG_HOST) else None))
    if not _CAP:
        _wait(ai, f"attn L{i}")
        _sync()                              # the ranks in lockstep before the next kernel (see _sync)
        if HOSTT:
            _HW["attn"] = _HW.get("attn", 0.0) + time.perf_counter() - _t0
        if TRACE and i in TRACE:
            torch.cuda.synchronize(dev)
            log(f"attn L{i} AFTER" + "\n" + _trace(attn[i], f"L{i} after"))
        if _od and not SA_FLASHMLA:
            _oq_dump(ai, i, "ref", p, _oq_input_x, _oq_input_R)
    if WO_B_LL or SA_FLASHMLA_OQ:
        # Sum wo_a K-parts -> mxfp8_ll local partial; then AR+post via attn_post / HOP / NCCL.
        # SA_FLASHMLA: FlashMLA+fused_rope_wo_a MXFP8 -> mxfp8_ll (no wo_a_part).
        # SA_FLASHMLA_OQ: FlashMLA -> o_q -> attn_tail (wo_a+wo_b+mHC); returns before moe below.
        _ab = (ai.bufs[0] if ai.bufs else {}) or {}
        if SA_FLASHMLA:
            _core = SA_CORES[i]
            _wqb = _ab.get("wq_b_part")
            if _wqb is None:
                _wqb = ai.w.get("wq_b_part")
            assert _wqb is not None, f"L{i}: wq_b_part missing for SA_FLASHMLA"
            _t0 = time.perf_counter() if (HOSTT and not _CAP) else 0.0
            # indices: small H2D once; q-prep + FlashMLA + fused + mxfp8 live inside the CUDA graph
            if getattr(_core, "_rows", 1) > 1:
                pass   # (13.ar.495) the rows' tables are live device tensors, read inside the graph
            else:
                _core.set_indices(ai.w["window_rows"], None)
            if HOSTT and not _CAP:
                _HW["sa_flash_prep"] = _HW.get("sa_flash_prep", 0.0) + time.perf_counter() - _t0
            if _core._kc is None:
                _kc = ai.w["window_cache"]
                if _kc.dim() == 3 and _kc.shape[-1] == 528:
                    _kc = _kc.reshape(-1, 1, 1, 528)
                elif _kc.dim() == 2 and _kc.shape[-1] % 528 == 0:
                    _kc = _kc.view(_kc.shape[0], _kc.shape[1] // 528, 1, 528)
                _core.bind_prep(_wqb, ai.w["attn_sink"])
                if SA_FLASHMLA_OQ:
                    _core.bind_oq(ai.w["o_q"])
                    if T > 1:
                        _core.bind_rows(ai.w["window_rows"], ai.w["positions"])
                else:
                    _core.bind_wob(WO_B_WQ[i], WO_B_WS[i], ai.w["partial"].view(T, HID), in_graph=True)
                # Under parent-graph capture: bake freqs/pos and warm without a child CUDAGraph
                # (nested cuGraphLaunch is unsupported). Otherwise capture a child graph for GRAPH=0.
                if torch.cuda.is_current_stream_capturing():
                    _core._kc, _core._ek = _kc, None
                    _core.positions.fill_(int(STEP_POS))
                    _core._fr.copy_(_core.freqs[int(STEP_POS)])
                else:
                    globals()["SA_FLASHMLA_CAPTURES"] = globals().get("SA_FLASHMLA_CAPTURES", 0) + 1
                    if RANK == 0:
                        log(f"[sa_flashmla] capture L{i} total={globals().get('SA_FLASHMLA_CAPTURES')}")
                    _core.capture(_kc, position=STEP_POS, extra_k_cache=None)
            _t0 = time.perf_counter() if (HOSTT and not _CAP) else 0.0
            _core.run()  # child replay, or inline into parent graph when capturing
            if HOSTT and not _CAP:
                _HW["sa_flash_replay"] = _HW.get("sa_flash_replay", 0.0) + time.perf_counter() - _t0
            if SA_FLASHMLA_OQ:
                _tail = ATTN_TAIL[i]
                _tail.run(R)
                R = _tail.w["streams_out"].view(T, HC, HID)
                xx = _tail.w["x_out"].view(T, HID) if "x_out" in _tail.w else aX
                if not _CAP:
                    _wait(_tail, f"attn_tail L{i}")
                    _sync()
                    if _od:
                        _oq_dump(ai, i, "fmla", p, _oq_input_x, _oq_input_R)
            else:
                _bf = ai.w["partial"].view(T, HID)
                if HOSTT and not _CAP:
                    _HW["sa_flash_wob"] = _HW.get("sa_flash_wob", 0.0)  # in-graph; keep key for log
        else:
            _wap = _ab.get("wo_a_part")
            if _wap is None:
                _wap = ai.w.get("wo_a_part")
            assert _wap is not None, f"L{i}: wo_a_part missing for WO_B_LL"
            _parts = _wap.view(torch.float32).view(-1, T, OL_LOCAL)
            _act = _parts[0].clone()
            for _p in range(1, _parts.shape[0]):
                _act.add_(_parts[_p])
            _bf = _wo_b_ll.wo_b_ll(_act.bfloat16(), WO_B_WQ[i], WO_B_WS[i], out=ai.w["partial"].view(T, HID))
        if not SA_FLASHMLA_OQ:
            if WO_B_POST and fused_pm:
                _fm = fused_pm[i]
                _dst = _fm.w.get("p.wo_b_part")
                assert _dst is not None, f"L{i}: postmoe missing p.wo_b_part"
                _dst.copy_(_bf.float().view_as(_dst))
                _emb = None if ((GATE_ON or EG_NX_INK) and EG_ON and i in EG_HOST) else EG_EMB.get(i)
                xx = _fm.run(R, emb=_emb)
                R = _fm.out_streams().view(T, HC, HID)
                if not _CAP:
                    _wait(_fm, f"postmoe L{i}")
                    _sync()
                if HOP_ON and NO_MOE_POST and (GATE_ON or not (EG_ON and i in EG_HOST)):
                    R, xx = _hop_moe(i, R)
                _SX, _SR = xx, R
                return
            if WO_B_POST:
                _ap = attn_post[i]
                _dst = _ap.w.get("wo_b_part")
                assert _dst is not None, f"L{i}: attn_post missing wo_b_part"
                _dst.copy_(_bf.float().view_as(_dst))
                _ap.run(R)
                R = _ap.w["streams_out"].view(T, HC, HID)
                xx = _ap.w["x_out"].view(T, HID) if "x_out" in _ap.w else aX
                ai.w["streams_out"].view(T, HC, HID).copy_(R)
                if "x_out" in ai.w and "x_out" in _ap.w:
                    ai.w["x_out"].view(T, HID).copy_(xx)
            elif HOP_ON and HOP_ATTN:
                R, xx = _hop_attn(i, R)
                ai.w["streams_out"].view(T, HC, HID).copy_(R)
                ai.w["x_out"].view(T, HID).copy_(xx)
            else:
                dist.all_reduce(_bf, group=GROUP)
                R, xx = _attn_post_ll(i, _bf, R.view(T, HC, HID))
    elif HOP_ON and HOP_ATTN:
        R, xx = _hop_attn(i, R)
    else:
        R = aR
        xx = aX                           # the post's next input = this MoE's x
    if i == 0 and PIN_MOE0 is not None:
        xx, R = PIN_MOE0
    _t0 = time.perf_counter() if (HOSTT and not _CAP) else 0.0
    if os.environ.get("DSV41_TARGET_LAYER_EXPORT") and i == 0:
        globals()["_TARGET_MOE0_WRITE"] = dict(x=xx.detach().clone(),R=R.detach().clone(),positions=p.detach().clone(),eg_kv=EG_KV[0][1][0].detach().clone(),step_gen=STEP_GEN.detach().clone())
    mi.run(xx, R, emb=(None if ((GATE_ON or EG_NX_INK) and EG_ON and i in EG_HOST) else EG_EMB.get(i)))
    if not _CAP:
        _wait(mi, f"moe L{i}")
        _sync()
        if HOSTT:
            _HW["moe"] = _HW.get("moe", 0.0) + time.perf_counter() - _t0
    if HOP_ON and NO_MOE_POST and (GATE_ON or not (EG_ON and i in EG_HOST)):
        R, xx = _hop_moe(i, R)
        if HEAD_K and "head_w" in moe[i].w:   # 12.59.2: the head runs here, after the hop, not in the MoE
            moe[i].w["logits"].copy_(_head_logits(i, xx.view(T, HID)))
        if i in GATE_K and os.environ.get("DSV41_E2E_GATE_LAUNCH", "1") != "0":   # 12.59.5 (the flag: isolation runs)
            _gsk, _gw = GATE_K[i]
            if _gw["streams"].data_ptr() != R.data_ptr():
                _gsk.rebind("streams", R.data_ptr())
            _gsk.launch_stream(torch.cuda.current_stream().cuda_stream, False)
    else:
        R = mR
        # (norm_next) the next attention's x; the last layer's: the head's input. An Engram host writes no x_out --
        # EG_LAYERS follows every host with its own layer, which overwrites xx from R'' first. With EG_NX_INK the
        # kernel's gate does write it (13.ar.35), so the host derives nothing there.
        xx = mX if (EG_NX_INK or not (EG_ON and i in EG_HOST)) else xx
    if not _CAP and a.sync_every and (i + 1) % a.sync_every == 0 and i + 1 < a.layers:
        _sync()
    _SX, _SR = xx, R


def _segment(lo: int, hi: int) -> None:
    global _SX, _SR
    for i in range(lo, hi + 1):
        if EG_ON and EG_ASYNC and i in EG_LAYERS:
            # (FINDINGS 12.59.18) the derivation is device-side, so it belongs inside the graph wherever the layer is
            # -- including at a segment's FIRST layer. Excluding that case (i > lo) is what made "a break just before
            # an Engram layer, derivation still captured" unbuildable, i.e. it left seg3 and seg1 differing by two
            # things at once instead of one.
            # (FINDINGS 12.62.37) EG_X: standalone gate NX already wrote X_EG; skip torch derive (oneseg root cause).
            if EG_X_ON or EG_NX_INK:
                pass          # (13.ar.35) the in-kernel gate wrote x_out
            elif DERIVE_MODE == "copy":
                # (FINDINGS 12.59.21) bisect: compute the derivation ONCE at capture time into a staging buffer and
                # capture only the copy. Every step of this harness feeds the same row/position, so a staging value
                # frozen at capture is the value the host path would write -- which makes this a valid run whose only
                # difference from the host path is "a captured copy instead of a captured chain".
                X_EG[0].copy_(X_EG_STAGE[i])
            else:
                eg_next_x_batch_into(X_EG, moe[i - 1], i, dev)
            # (13.ar.35) with EG_NX_INK the kernel's own gate wrote x_out for this attention: read it where the MoE
            # left it, and this segment derives nothing at all.
            _SX = moe[i - 1].w["x_out"] if EG_NX_INK else X_EG
            # EG_X: bind R'' at streams_eg (gate output, fixed address) — no torch copy inside the graph.
            # Without EG_X, keep R_EG.copy_ (12.59.20: bare view alone did not fix hopin1 while derive was captured).
            if EG_X_ON:
                _SR = moe[i - 1].w["streams_eg"].view(T, HC, HID)
            elif RBIND:
                # (13.ar.34) DSV41_EG_RBIND: bind R' where the MoE already wrote it instead of copying it into
                # R_EG. streams_eg is a static buffer of the producing layer, so its address is fixed for the
                # graph -- the copy exists only because 12.59.20 could not bind the view while the derive chain
                # was captured. With the derive now one kernel (13.ar.32) there is nothing left to alias, and
                # this removes one memcpy node and its two synchronous edges from every Engram boundary.
                _SR = moe[i - 1].w["streams_eg"].view(T, HC, HID)
            else:
                R_EG.copy_(moe[i - 1].w["streams_eg"].view(T, HC, HID))
                _SR = R_EG
            if os.environ.get("DSV41_E2E_EG_RCHECK", "0") != "0" and RANK == 0 and not _CAP:
                _so = HOPOUT.get(i - 1, (None, None))[0]
                _eg = moe[i - 1].w["streams_eg"]
                def _fp(t):
                    return int(t.view(torch.int32).to(torch.int64).sum()) if t is not None else None
                log(f"[eg-rcheck] L{i} hop.so ptr={None if _so is None else _so.data_ptr()} fp={_fp(_so)} "
                    f"streams_eg ptr={_eg.data_ptr()} fp={_fp(_eg)} "
                    f"same_ptr={(_so is not None and _so.data_ptr()==_eg.data_ptr())} "
                    f"same_fp={_fp(_so)==_fp(_eg)}")
        _sublayer(i)


def _segments():
    """The step's launch ranges, split at every layer whose x the HOST has to derive.

    An Engram layer's attention reads norm(pre . R''), and R'' is a device value the previous kernels just wrote, so
    that read needs a real synchronize -- which a CUDA graph cannot contain. Everything between two such layers is a
    pure launch stream and becomes one graph: without this, the harness pays 80 host round trips (1.79 ms of the
    5.04 ms step) to submit work the GPU could have started itself. EG_ASYNC removes the need for those cuts (the
    re-derivation is a few device ops on the launch stream): the whole step is one segment, and its graph carries a
    reset_gen first so that every replay starts from the same launch number (which is what made the multi-replay
    graphs non-idempotent, FINDINGS 12.45.4)."""
    # (FINDINGS 12.59.18) CUTS places the segment boundaries explicitly, which is the only way to ask "is it the
    # derivation being inside the graph, or is it that nothing breaks the step right after it?" -- an EG-only cut
    # always puts the boundary exactly at the Engram layer, so the two questions cannot be separated.
    if EG_ASYNC and not CUTS:
        return [(0, a.layers - 1)]
    cuts = CUTS if CUTS else [c for c in (sorted(EG_LAYERS) if EG_ON else []) if 0 < c < a.layers]
    segs, lo = [], 0
    for c in cuts:
        if c > lo:
            segs.append((lo, c - 1))
        lo = c
    segs.append((lo, a.layers - 1))
    return segs


def _seg_entry(lo: int):
    """The (x, R) a segment's first sublayer binds: the embedding or the Engram layer's re-derived x, and zeros or the
    Engram host's R''. Only used at capture time -- a replay reads the buffers."""
    if lo == 0:
        return x, zeros_R
    if EG_ON and lo in EG_LAYERS:
        R_EG.copy_(moe[lo - 1].w["streams_eg"].view(T, HC, HID))
        return X_EG, R_EG
    # (FINDINGS 12.59.18) a cut that is NOT at an Engram layer: layer lo-1's hop already published its (streams, x)
    # into fixed per-task buffers (AllReduceMHC._obuf), so they can serve as the next segment's entry addresses. A
    # value that is already in a static buffer is all a captured graph can bind -- the host tensors the launch chain
    # passes around are the same addresses, they are just not reachable by name from here.
    if HOP_ON and (lo - 1) in HOPOUT:
        so, xo = HOPOUT[lo - 1]
        e = _SEG_ENTRY.get(lo)
        if e is None:                   # (12.62.68) the stable pair; _refresh_entry fills it, never the graph
            e = (torch.empty(T, HID, dtype=xo.dtype, device=xo.device),
                 torch.empty(T, HC, HID, dtype=so.dtype, device=so.device))
            _SEG_ENTRY[lo] = e
            _refresh_entry(lo)
        return e[0], e[1]
    raise RuntimeError(f"segment entry for layer {lo}: not an Engram layer and no hop output for {lo - 1}")


def _refresh_entry(lo: int) -> None:
    """(12.62.68) Copy the hop output a cut enters from into its stable _SEG_ENTRY pair.

    Host-side and outside every graph: called once after a capture, and once per replay at the boundary (where
    the segment's own torch.cuda.synchronize has already drained the previous graph, so the hop's slots hold
    that segment's result). A captured copy would re-read the rotated slot on every replay, which is the bug."""
    if not (HOP_ON and (lo - 1) in HOPOUT):
        return
    so, xo = HOPOUT[lo - 1]
    e = _SEG_ENTRY.get(lo)
    if e is None:
        e = (torch.empty(T, HID, dtype=xo.dtype, device=xo.device),
             torch.empty(T, HC, HID, dtype=so.dtype, device=so.device))
        _SEG_ENTRY[lo] = e
    e[0].copy_(xo.view(T, HID))
    e[1].copy_(so.view(T, HC, HID))


GRAPH_RESET = os.environ.get("DSV41_E2E_GRAPH_RESET", "0") != "0"   # DEPRECATED (FINDINGS 12.59): barrier bookkeeping


def _reset_gen(stream=None) -> None:
    """Zero this GPU's launch number, arrival count and hello slot on the capture stream (one call per rank: every
    rank owns its own three words). Inside a whole-step graph this would make replay k start where replay 1 did.

    DEPRECATED (FINDINGS_correctness.md 12.59, 2026-11-29): this resets a barrier's bookkeeping, and the barrier is
    abolished on the hop chain -- the 3-generation mailbox is data-driven, so there is nothing per-replay to reset.
    Do not reach for GRAPH_RESET to explain a hop drift.

    MEASURED, and why it is OFF by default: it deadlocks. Zeroing this rank's copy of the EXCHANGE_HELLO slots also
    wipes what a peer may already have written for the step it is still in (the ranks are not host-synchronized per
    step -- that is the point of the kernel's start barrier), and a peer that has finished its last launch never
    writes that number again, so the wait for it cannot be satisfied. Measured: 8 ranks, all SMs at 100%, the step
    never returning. A per-replay reset needs a rendezvous that is atomic with it (a device-side "all ranks are done
    with the previous step, now zero" kernel), not a stream op in front of the first launch."""
    lay = (FSUB[0][0] if FUSE else attn[0])
    lay.sk.reset_gen(int(stream if stream is not None else torch.cuda.current_stream().cuda_stream))


# ---- DSV41_GRAPH_PDL: make the captured graph's kernel-to-kernel edges programmatic --------------------
# The static megakernels already carry the PDL instructions (STATIC_PDL_TRIGGER emits
# `griddepcontrol.launch_dependents`, and every kernel's front does `griddepcontrol.wait` before it reads the
# previous launch's output). In a *captured* graph those are inert: a graph edge is "the upstream node
# completed", so the next kernel's CTAs cannot even launch until the previous one has fully drained. That is the
# 5.1 us per-layer gap measured between launches (FINDINGS 12.62.73: sum 0.254 ms over the 39 gaps of a step).
# CUDA 12.3+ can express the PDL edge in a graph: an edge from the upstream kernel's PROGRAMMATIC port (which
# fires on `griddepcontrol.launch_dependents`) of type cudaGraphDependencyTypeProgrammatic. Measured on this
# driver (torch 2.14/cu13.0): from_port=1, to_port=0, type=1 is the only combination cuGraphAddDependencies_v2
# accepts, and a graph built that way replays correctly.
#
# Only edges between two of OUR megakernels are converted: a torch kernel does not `griddepcontrol.wait`, so
# letting one start early would have it read the previous node's output while it is still being written. The
# filter is the node's kernel symbol name.
GRAPH_PDL = int(os.environ.get("DSV41_GRAPH_PDL", "0") or 0)   # 0 off, 1 convert, 2 convert + print the nodes
MOE_SLOT = os.environ.get("DSV41_MOE_SLOT", "0") == "1"
MEGA_XLAYER_PDL = os.environ.get("DSV41_MEGA_XLAYER_PDL", "0") == "1"
if MEGA_XLAYER_PDL and not (MEGA_PROJECTION_SLOTS and GRAPH_PDL):
    raise SystemExit("Mega cross-layer PDL requires projection slots and DSV41_GRAPH_PDL=1")
_EDGE_T_PROG, _PORT_PROG, _PORT_DEF = 1, 1, 0


class _GraphEdgeData(ctypes.Structure):
    _fields_ = [("from_port", ctypes.c_ubyte), ("to_port", ctypes.c_ubyte),
                ("type", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte * 5)]


def _graph_kernel_name(lib, node) -> str:
    """The symbol CUfunction. cuGraphKernelNodeGetParams' first field is the func pointer; cuFuncGetName names it."""
    buf = (ctypes.c_ubyte * 64)()
    if lib.cuGraphKernelNodeGetParams(ctypes.c_void_p(node), ctypes.byref(buf)) != 0:
        return ""
    func = ctypes.c_void_p.from_buffer(buf).value
    if not func:
        return ""
    name = ctypes.c_char_p()
    if lib.cuFuncGetName(ctypes.byref(name), ctypes.c_void_p(func)) != 0 or not name.value:
        return ""
    return name.value.decode("utf-8", "replace")


def _check_argmax_graph_tail(edges, kind, name, layer_symbol, layers, mapped=False):
    """Check the normal dependency path from the last layer to the pinned copy (or the terminal
    reduction kernel itself when DSV41_DIRECT_ARGMAX writes mapped pinned memory with no copy node)."""
    edges = list(edges)
    layer_nodes = {i for i in kind if kind[i] == 0 and name[i] == layer_symbol}
    if len(layer_nodes) != 2 * layers:
        raise RuntimeError(f"graph argmax: unexpected layer node count {len(layer_nodes)}")
    consumers = {a for a, b, *_ in edges}
    incoming = {}
    for a, b, source_port, dest_port, dep in edges:
        # (impl13-headsplit) follow full-completion edges and our programmatic (PDL) edges alike: with the split
        # L39 head kernel the last layer node reaches the argmax reduction through the programmatic moe39 -> head edge.
        if (source_port, dest_port, dep) in ((0, 0, 0), (_PORT_PROG, _PORT_DEF, _EDGE_T_PROG)):
            incoming.setdefault(b, set()).add(a)
    layer_sources = {a for a, b, *_ in edges if a in layer_nodes and b in layer_nodes}
    final_layers = layer_nodes - layer_sources
    if len(final_layers) != 1:
        raise RuntimeError("graph argmax: cannot identify the last native layer")
    final = next(iter(final_layers))
    def ancestors(node):
        found, todo = set(), list(incoming.get(node, ()))
        while todo:
            n = todo.pop()
            if n not in found:
                found.add(n)
                todo.extend(incoming.get(n, ()))
        return found
    # CUDA graph node type 1 = memcpy. Require one terminal copy behind a
    # full-completion reduction path, with no reliance on a PDL trigger.
    # With mapped=True the D2H copy node is gone: the reduction kernel itself is the
    # full-completion leaf (it writes mapped pinned host memory).
    copies = []
    if mapped:
        for leaf in set(kind) - consumers:
            if kind[leaf] == 0 and ("argmax" in name[leaf].lower() or "reduce_kernel" in name[leaf].lower()):
                if final in ancestors(leaf):
                    copies.append(leaf)
    else:
        for leaf in set(kind) - consumers:
            if kind[leaf] != 1:
                continue
            reductions = [n for n in ancestors(leaf) if "argmax" in name[n].lower() or "reduce_kernel" in name[n]]
            if any(final in ancestors(n) for n in reductions):
                copies.append(leaf)
    layer_pdl = sum(a in layer_nodes and b in layer_nodes and edge == _EDGE_T_PROG
                    for a,b,_,_,edge in edges)
    if len(copies) != 1 or layer_pdl != 2 * layers - 1:
        raise RuntimeError(f"graph argmax: unexpected completion path or PDL count: {copies=} {layer_pdl=} mapped={mapped}")


def _pdl_edges(g, *, cross_layer_edges=0, verify_argmax=False) -> None:
    """Convert eligible edges after capture and before graph instantiation."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if not hasattr(lib, "cuGraphAddDependencies_v2"):
            raise RuntimeError("driver has no cuGraphAddDependencies_v2")
        h = ctypes.c_void_p(g.raw_cuda_graph())
        n = ctypes.c_size_t(0)
        if lib.cuGraphGetNodes(h, None, ctypes.byref(n)) != 0:
            raise RuntimeError("cuGraphGetNodes count failed")
        nodes = (ctypes.c_void_p * n.value)()
        if lib.cuGraphGetNodes(h, nodes, ctypes.byref(n)) != 0:
            raise RuntimeError("cuGraphGetNodes failed")
        t = ctypes.c_int(0)
        kind, name = {}, {}
        for i in range(n.value):
            lib.cuGraphNodeGetType(ctypes.c_void_p(nodes[i]), ctypes.byref(t))
            kind[i] = t.value
            name[i] = _graph_kernel_name(lib, nodes[i]) if t.value == 0 else ""
        if GRAPH_PDL >= 2 and RANK == 0:
            log("[pdl] graph nodes: " + " | ".join(
                "%d:%s%s" % (i, "kernel" if kind[i] == 0 else "type%d" % kind[i],
                             (":" + name[i]) if name[i] else "") for i in range(n.value)))
        projection_pairs = set(zip(
            ("mega_slot_attn", "mega_slot_wo_a", "mega_slot_wo_b", "mega_slot_mhc"),
            ("mega_slot_wo_a", "mega_slot_wo_b", "mega_slot_mhc", "mega_slot_moe"),
        ))
        moe_tail = "mega_slot_moe"
        if MEGA_HOP_B_SPLIT:
            moe_tail = "mega_slot_moe_collect"
            # (DSV41_MOE_SLOT) the producer is cut again at the experts, so the collector's upstream is the producer's tail
            projection_pairs.add(("mega_slot_moe_mid" if MOE_SLOT else "mega_slot_moe", moe_tail))
        cross_pair = (moe_tail, "mega_slot_attn")
        slot_symbols = {symbol for pair in projection_pairs for symbol in pair}
        def _slot_symbol(symbol):
            # NVCC reports Itanium-mangled names for these global functions.
            return next((s for s in slot_symbols if symbol == s or symbol.startswith(f"_Z{len(s)}{s}")), "")

        # The legacy fused path uses a single repeated kernel symbol.
        tally = {}
        for i in range(n.value):
            if name[i]:
                tally[name[i]] = tally.get(name[i], 0) + 1
        if not tally:
            raise RuntimeError("PDL capture has no named kernels")
        mega = max(tally, key=lambda k: tally[k])
        # (13.ar.33) the fused Engram kernel is ours too: it waits with cudaGridDependencySynchronize and releases with
        # cudaTriggerProgrammaticLaunchCompletion, so the edges in and out of it are as safe to convert as a
        # megakernel's (a torch kernel, which cannot do either, is what kept those 34 edges synchronous).
        mine = {i for i in range(n.value) if name[i] == mega or "engram_pre_norm_kernel" in name[i]}
        slots = {i: _slot_symbol(symbol) for i, symbol in name.items()} if MEGA_PROJECTION_SLOTS else {}
        expected = {i for i, symbol in slots.items() if symbol in {dst for _, dst in projection_pairs}}
        if MEGA_HOP_B_SPLIT:
            counts = [sum(symbol == s for symbol in slots.values()) for s in ("mega_slot_moe", moe_tail)]
            if counts != [cross_layer_edges + 1] * 2:
                raise RuntimeError(f"Hop B capture expected {cross_layer_edges + 1} producer/collector pairs; got {counts}")
        if MEGA_PROJECTION_SLOTS and not expected:
            raise RuntimeError("PDL capture has no projection slots")
        covered, cross_covered = set(), set()
        ne = ctypes.c_size_t(0)
        if lib.cuGraphGetEdges_v2(h, None, None, None, ctypes.byref(ne)) != 0 or not ne.value:
            raise RuntimeError("PDL capture has no readable graph edges")
        fr = (ctypes.c_void_p * ne.value)()
        to = (ctypes.c_void_p * ne.value)()
        ed = (_GraphEdgeData * ne.value)()
        if lib.cuGraphGetEdges_v2(h, fr, to, ed, ctypes.byref(ne)) != 0:
            raise RuntimeError("cuGraphGetEdges_v2 failed")
        def _ptr(x):
            if x is None:
                return 0
            if isinstance(x, int):
                return x
            v = getattr(x, "value", x)
            return int(v or 0)
        idx = {_ptr(nodes[i]): i for i in range(n.value)}
        if verify_argmax:
            _check_argmax_graph_tail(
                ((idx[_ptr(fr[e])], idx[_ptr(to[e])], ed[e].from_port, ed[e].to_port, ed[e].type)
                 for e in range(ne.value)), kind, name, mega, cross_layer_edges + 1,
                mapped=bool(globals().get("_DIRECT_ARGMAX", False)))
            if RANK == 0:
                log("[graph-argmax] verified full-completion reduction/readback and original PDL edges")
        conv, seen, verbose = 0, 0, (GRAPH_PDL >= 3 and RANK == 0)
        oq_pdl = SA_FLASHMLA_OQ and os.environ.get("DSV41_SA_FLASHMLA_PDL", "0") == "1"
        oq_edges = {"partial->combine": 0, "partial->tail": 0, "combine->tail": 0}

        def oq_kind(symbol):
            if symbol.startswith(("partial_gluon", "_Z13partial_gluon")):
                return "partial"
            if symbol.startswith(("_combine", "_Z8_combine")):
                return "combine"
            if symbol.startswith(("layer_kernel", "_Z12layer_kernel")):
                return "tail"
            return ""

        cross_cand = 0
        skip_none = skip_mine = skip_prog = fail_rm = fail_add = 0
        if verbose:
            log("[pdl] mine = %s" % sorted(mine))
        for e in range(ne.value):
            a, b = idx.get(_ptr(fr[e])), idx.get(_ptr(to[e]))
            if verbose and seen < 9999:
                log("[pdl] edge %d: %s -> %s  idx %s..%s  ports %d->%d type %d  mine %s/%s"
                    % (e, hex(_ptr(fr[e])), hex(_ptr(to[e])), a, b, ed[e].from_port, ed[e].to_port,
                       ed[e].type, (a in mine) if a is not None else "?",
                       (b in mine) if b is not None else "?"))
                seen += 1
            if a is None or b is None:
                skip_none += 1
                continue
            pair = (slots.get(a), slots.get(b))
            cross_cand += bool(MEGA_XLAYER_PDL and slots.get(b) == "mega_slot_attn" and slots.get(a) in slot_symbols)
            # the cross-layer edge is the one INTO a layer's attention: whatever the previous layer's tail kernel is (the
            # collector, or the producer when the collector is elsewhere), starting the attention early is safe -- it
            # waits inside for the flag/counter it needs, exactly as it does when the edge is a projection edge.
            is_cross = MEGA_XLAYER_PDL and slots.get(b) == "mega_slot_attn" and slots.get(a) in slot_symbols
            # (impl13-headsplit) the split L39 head kernel has its own symbol (dsv41_static_layer's kernel_name
            # "l39_head_kernel"); its incoming edge from the MoE kernel is ours too: it waits at griddepcontrol.wait
            # (kernel_begin's deferred pdl wait) before reading x_out, so a programmatic edge is safe. Without
            # MEGA_PROJECTION_SLOTS only (the projection-slot plans do not expect a non-slot sink).
            is_head = (not MEGA_PROJECTION_SLOTS) and a in mine and "l39_head_kernel" in name[b]
            eligible = (pair in projection_pairs or is_cross) if MEGA_PROJECTION_SLOTS else (a in mine and b in mine) or is_head
            oq_edge = f"{oq_kind(name[a])}->{oq_kind(name[b])}" if oq_pdl else ""
            eligible = eligible or oq_edge in oq_edges
            covered_kind = cross_covered if is_cross else covered
            if not eligible:
                skip_mine += 1
                continue
            if ed[e].type == _EDGE_T_PROG:
                covered_kind.add(b)
                skip_prog += 1
                if oq_edge in oq_edges:
                    oq_edges[oq_edge] += 1
                continue
            f1 = (ctypes.c_void_p * 1)(_ptr(fr[e]))
            t1 = (ctypes.c_void_p * 1)(_ptr(to[e]))
            d1 = (_GraphEdgeData * 1)(_GraphEdgeData(ed[e].from_port, ed[e].to_port, ed[e].type,
                                                    (ctypes.c_ubyte * 5)(0, 0, 0, 0, 0)))
            one = ctypes.c_size_t(1)
            r1 = lib.cuGraphRemoveDependencies_v2(h, f1, t1, d1, one)
            if r1 != 0:
                fail_rm += 1
                continue
            prog = (_GraphEdgeData * 1)(_GraphEdgeData(_PORT_PROG, _PORT_DEF, _EDGE_T_PROG,
                                                       (ctypes.c_ubyte * 5)(0, 0, 0, 0, 0)))
            r2 = lib.cuGraphAddDependencies_v2(h, f1, t1, prog, one)
            if verbose and seen < 9999:
                log("[pdl] edge %d rc: remove=%d add=%d" % (e, r1, r2))
                seen += 1
            if r2 == 0:
                covered_kind.add(b)
                conv += 1
                if oq_edge in oq_edges:
                    oq_edges[oq_edge] += 1
            else:
                fail_add += 1
                restore = lib.cuGraphAddDependencies_v2(h, f1, t1, d1, one)
                if restore:
                    raise RuntimeError(f"could not restore graph edge {a}->{b}: CUDA {restore}")
        if oq_pdl:
            tails = oq_edges["partial->tail"] + oq_edges["combine->tail"]
            if tails != cross_layer_edges + 1:
                raise RuntimeError(f"FlashMLA OQ PDL covered {tails}/{cross_layer_edges + 1} tail edges: {oq_edges}")
            log(f"[pdl] FlashMLA OQ edges: {oq_edges}")
        if MEGA_PROJECTION_SLOTS and (covered != expected or fail_rm or fail_add):
            raise RuntimeError(f"projection PDL covered {len(covered)}/{len(expected)} slots; "
                               f"remove failures={fail_rm}, add failures={fail_add}")
        if MEGA_XLAYER_PDL:
            if len(cross_covered) != cross_cand or fail_rm or fail_add:
                raise RuntimeError(f"cross-layer PDL covered {len(cross_covered)}/{cross_cand} candidate edges "
                                   f"(predicted {cross_layer_edges}); remove failures={fail_rm}, add={fail_add}")
            log(f"[pdl] cross-layer MoE -> Attention: {len(cross_covered)}/{cross_cand} edges programmatic; "
                f"{cross_layer_edges} layer boundaries predicted (one has a host kernel between tail and attention)")
        log("[pdl] %d of %d edges converted to programmatic (symbol %s, %d nodes); "
            "skip_none=%d skip_mine=%d skip_prog=%d fail_rm=%d fail_add=%d"
            % (conv, ne.value, mega, len(mine), skip_none, skip_mine, skip_prog, fail_rm, fail_add))
    except Exception as e:
        if verify_argmax or MEGA_PROJECTION_SLOTS or (SA_FLASHMLA_OQ and os.environ.get("DSV41_SA_FLASHMLA_PDL", "0") == "1"):
            raise
        log("[pdl] failed (%r)" % (e,))



def _p2p_barrier():
    """DSV41_P2P_BARRIER (default on since 13.ar.618; 0 restores dist.all_reduce): the process's symmetric-memory barrier handle (created once, outside capture)."""
    from target_commit_gpu import get_p2p_barrier
    return get_p2p_barrier(GROUP, dev)


# ----------------------------------------------------------------------------
# Reset-fill byte reduction and overlap (opt-in; all default 0, so the default path is byte-identical):
#   DSV41_RESET_ACTIVE_SET=1  the target modules' exchange region has EXCHANGE_SETS=3 generations
#       (core.cuh: egen = gen % 3, gen from g.gen_sm + 1 in the STATIC_NO_START_BARRIER build); only the set the
#       next verify replay reads/writes needs the 0xFF sentinel reset. 81 exchange buffers x 3 sets = 122.65 MB
#       of the 269.97 MB target blob; resetting one of the three sets per block writes 40.88 MB instead
#       (saves 81.77 MB, ~36 us at the measured 2.27 TB/s fill floor).  The three plan choices are built once from
#       the per-module reset_export(1) blobs (host.cuh build_bufs pushes the exchange generations last, in
#       buffer-slot order, three entries per buffer: p + set * EXCHANGE_SET); the side reset fill picks
#       plan[_RESET_ACTIVE["next_set"]], which tracks the per-module launch number read once from g.gen_sm
#       (sk.read_gen()) and advanced once per verify graph replay.  All target modules must be at the same
#       gen (validated at the first verify replay); audits, extra replays, HEAD_IN_POST and non-side paths
#       keep the full plan.
#   DSV41_RESET_TRIM=1        sparse_attn's scratch sparse_attn_part is allocated T * tiles * splits * D * 4 =
#       1,966,080 B per compressed layer (static_megakernel.py sparse_attn_layer), but with SA_TAIL_COMPACT_ON
#       (default, sparse_attn.cuh sa_tail_split / sa_tail_split_cold) the split tail stores/polls only the
#       live HL rows: T * G * NS * HL * D * 4 = 6 * 2 * 5 * 4 * 512 * 4 = 491,520 B contiguous at the start of
#       the buffer (PART_ROWS = HL = 4; G = H / HL; NS = 5).  The remaining 1,474,560 B per layer (38 layers =
#       56.03 MB) are never read or written; trimming the reset entry length keeps every live byte identical.
#   DSV41_RESET_WAIT_LATE=1   the target reset fill writes only target-module out/scratch/exchange entries (given
#       tensors, window/cache state, Engram KV, draft modules and pre-verify tensors are disjoint); the draft
#       head/tail do not consume any of them, so the main stream waits the full side-reset event after the tail
#       (before ch2, so ch2/ch3 still order every rank's fill before any rank's next verify) instead of after
#       the post graph.  The main stream still waits the draft reset + ch1 event (RESET_SIDE_DRAFT_EVENT)
#       before the head/tail; only the target fill may overlap the post graph, head and draft tail.
_RESET_ACTIVE_FLAG = os.environ.get("DSV41_RESET_ACTIVE_SET", "0") == "1"
_RESET_TRIM_FLAG = os.environ.get("DSV41_RESET_TRIM", "0") == "1"
_RESET_ACTIVE_CHECK = os.environ.get("DSV41_RESET_ACTIVE_CHECK", "0") == "1"
_RESET_WAIT_LATE = os.environ.get("DSV41_RESET_WAIT_LATE", "0") == "1"
_RESET_ACTIVE = {"enabled": False, "init": False, "next_set": 0, "checked": 0, "disabled": ""}
_RESET_ENTRY_STRUCT = None
_RESET_EXCHANGE_BYTES = (491520, 1560576, 98304, 409600, 1300480)        # y_sent, head_sent, hc_mix_x (TP shard, DSV41_TP_SHARD; T = 6 build); draft T=5 y_sent/head_sent
_RESET_EXCHANGE_SET_BYTES = (495616, 987136, 2056192, 2547712, 593920, 1085440, 2154496, 2646016, 413696, 1716224)    # STATIC_EXCHANGE_SET: standalone y_sent / y_sent+head_sent; fused a+m y_sent / +head_sent; +hc_mix_x (98304 B); draft T=5 sets
# (head-refine26) DSV41_HEAD_FP8_REFINE=1 adds the candidate exchange buffer (GPUS x T x K x 16 B) to the target head's
# MoE layer (the L39 layer of the L39 head graph): its exchange triple's size and the layer's new exchange-set stride
# must be recognized by _reset_parse_module or the reset-active/trim plan falls back to the full reset.
def _head_refine_exchange_sizes():
    if os.environ.get("DSV41_HEAD_FP8", "0") == "0" or os.environ.get("DSV41_HEAD_FP8_REFINE", "0") in ("", "0"):
        return None
    _k = int(os.environ.get("DSV41_HEAD_REFINE_K", "4"))
    assert WORLD == 8 and 1 <= _k <= 63, "DSV41_HEAD_FP8_REFINE: TP8 and K in 1..63"
    _buf = WORLD * T * _k * 16
    _vp = -(-(129280 // WORLD) // 128) * 128      # the head's padded vocab shard (16256)
    _ys, _hs = WORLD * T * 5120 * 2, WORLD * T * _vp * 2
    _align = lambda v: (v + 4095) // 4096 * 4096
    _end, _hello = 0, None
    for _s in sorted((_ys, _hs, _buf)):
        if _hello is None and _s >= 256 * 1024:
            _hello = _end
            _end = _align(_end + WORLD * 16)
        _end = _align(_end + _s)
    return _buf, _end
if _head_refine_exchange_sizes() is not None:
    _hre_buf, _hre_set = _head_refine_exchange_sizes()
    _RESET_EXCHANGE_BYTES = tuple(_RESET_EXCHANGE_BYTES) + (_hre_buf,)
    _RESET_EXCHANGE_SET_BYTES = tuple(_RESET_EXCHANGE_SET_BYTES) + (_hre_set,)

# (impl13-headsplit) DSV41_L39_HEAD_KERNEL=1 moves the target head's head_sent (+ head_cand with refine) exchange
# buffers into their own static kernel's exchange region: head-only exchange set = layout of [head_sent] or
# [head_sent, head_cand] (no y_sent). The reset-active/trim parser must recognize that module's exchange triples.
def _l39_head_kernel_exchange_sizes():
    if os.environ.get("DSV41_L39_HEAD_KERNEL", "0") != "1" or T != 6:
        return None
    _ref = (os.environ.get("DSV41_HEAD_FP8", "0") != "0"
            and os.environ.get("DSV41_HEAD_FP8_REFINE", "0") not in ("", "0"))
    _k = int(os.environ.get("DSV41_HEAD_REFINE_K", "4"))
    _vp = -(-(129280 // WORLD) // 128) * 128      # the head's padded vocab shard (16256)
    _hs = WORLD * T * _vp * 2                     # head_sent: [GPUS][T][Vp] bf16
    _hc = WORLD * T * _k * 16 if _ref else 0      # head_cand: [GPUS][T][K] 16 B
    _align = lambda v: (v + 4095) // 4096 * 4096
    _end, _hello = 0, None
    for _s in sorted(x for x in (_hs, _hc) if x):
        if _hello is None and _s >= 256 * 1024:
            _hello = _end
            _end = _align(_end + WORLD * 16)
        _end = _align(_end + _s)
    return _hc, _end
if _l39_head_kernel_exchange_sizes() is not None:
    _lhc, _lhset = _l39_head_kernel_exchange_sizes()
    if _lhc and _lhc not in _RESET_EXCHANGE_BYTES:
        _RESET_EXCHANGE_BYTES = tuple(_RESET_EXCHANGE_BYTES) + (_lhc,)
    _RESET_EXCHANGE_SET_BYTES = tuple(_RESET_EXCHANGE_SET_BYTES) + (_lhset,)
# DSV41_RESET_ACTIVE_DRAFT=1 (requires DSV41_RESET_ACTIVE_SET=1 + DSV41_RESET_MERGE_FILL=1): the draft
# modules' reset plan in the merged side fill uses the same one-of-three active exchange-set rotation as
# the 80 target modules instead of its full 3-generation plan (12.50 MB -> 4.17 MB of exchange fills,
# 16.73 MB -> 8.39 MB total for the 6 draft modules).  The draft graph replays once per steady block and
# advances every draft module's gen exactly like the verify replay; the gen offset is read once at
# _reset_active_begin_verify and is constant thereafter.  Same bytes, same values, only the two stale
# exchange generations are left unreset (they are never read before being rewritten).  Default off.
_RESET_ACTIVE_DRAFT_FLAG = os.environ.get("DSV41_RESET_ACTIVE_DRAFT", "0") == "1"
# DSV41_RESET_SKIP_VERIFY=1 (experimental, target modules only, T == 6): drop the reset entries of verify
# scratch buffers that their consumers do not need prefilled (same final bytes written before every read):
#   routed_rows (737,280 B, 0-fill, 40 MoE modules): every (t, k) row is written by the expert node's W2
#     epilogue before its task's cnt_add; sum_store reads the rows only after cnt_wait(rows counter).
#   sparse_attn_part (trimmed 491,520 B, 0xFF-fill, 38 compressed layers): with DSV41_SA_TAIL_WARM (default
#     on in this driver) sa_tail_split synchronizes the split partials with the group release counter
#     (cnt_add/cnt_wait) and plain loads, not a 0xFF poll; its dry pass's loads are discarded.
#   the local hc_mix buffer (98,304 B, 0xFF-fill) of TP-sharded attention modules (the module's exchange
#     triples include the 98,304-B hc_mix_x): hc_coef's hc_mix_tp_gather overwrites the whole local buffer
#     from the exchange (whose 0xFF reset is kept) before hc_coef_task polls it; the local entry is the last
#     98,304-B 0xFF record of the module's non-exchange list.
# Sub-knobs (default 1 under the master switch): DSV41_RESET_SKIP_ROUTED, DSV41_RESET_SKIP_SA_PART,
# DSV41_RESET_SKIP_ATTN_HCMIX; DSV41_RESET_SKIP_SA_PART also requires the counter-based tail
# (DSV41_STATIC_SA_TAIL_WARM != 0 and no -DSA_TAIL_COMPACT=0).  Default off keeps the full reset plan.
_RESET_SKIP_VERIFY_FLAG = os.environ.get("DSV41_RESET_SKIP_VERIFY", "0") == "1"
_RESET_SKIP_ROUTED_FLAG = (os.environ.get("DSV41_RESET_SKIP_ROUTED", "1" if _RESET_SKIP_VERIFY_FLAG else "0")
                           == "1")
_RESET_SKIP_SA_PART_FLAG = (os.environ.get("DSV41_RESET_SKIP_SA_PART", "1" if _RESET_SKIP_VERIFY_FLAG else "0")
                            == "1")
_RESET_SKIP_ATTN_HCMIX_FLAG = (os.environ.get("DSV41_RESET_SKIP_ATTN_HCMIX",
                                             "1" if _RESET_SKIP_VERIFY_FLAG else "0") == "1")
_RESET_SA_TAIL_COUNTER = (os.environ.get("DSV41_STATIC_SA_TAIL_WARM", "1") != "0"
                          and "-DSA_TAIL_COMPACT=0" not in os.environ.get("DSV41_STATIC_FLAGS", "").split()
                          and "-DDSV41_SA_TAIL_WARM=0" not in os.environ.get("DSV41_STATIC_FLAGS", "").split())
_DRAFT_RESET_ALIGNED = None


def _reset_entry_struct():
    global _RESET_ENTRY_STRUCT
    if _RESET_ENTRY_STRUCT is None:
        import struct as _struct
        _RESET_ENTRY_STRUCT = _struct.Struct("@PQI4x")
    return _RESET_ENTRY_STRUCT


def _reset_record_blob(records):
    _rec = _reset_entry_struct()
    return b"".join(_rec.pack(p, n, w) for p, n, w in records)


def _reset_parse_module(blob, trim, skip_routed=False, skip_sa_part=False, skip_hc_mix=False):
    """Split one module's reset_export blob into (non_exchange_records, exchange_sets[3], nex, n_trimmed,
    n_skipped) where n_skipped sums the removed byte counts by class (DSV41_RESET_SKIP_VERIFY).
    host.cuh build_bufs pushes the exchange generations in one contiguous run, EXCHANGE_SETS=3 consecutive
    entries per exchange buffer (set 0, 1, 2); build_shell_buffers appends the counter entry after them.
    Returns None when the record layout is not the expected one (caller falls back to the full reset)."""
    _rec = _reset_entry_struct()
    if len(blob) % _rec.size:
        return None
    rs = list(_rec.iter_unpack(blob))

    def _is_ex_triple(a, b, c):
        return (a[1] == b[1] == c[1] and a[2] == b[2] == c[2] == 0xffffffff
                and a[1] in _RESET_EXCHANGE_BYTES
                and a[0] < b[0] < c[0]
                and (b[0] - a[0]) == (c[0] - b[0])
                and (b[0] - a[0]) in _RESET_EXCHANGE_SET_BYTES)

    hits = [i for i in range(0, len(rs) - 2) if _is_ex_triple(rs[i], rs[i + 1], rs[i + 2])]
    if hits:
        base = hits[0]
        if any(i < base or (i - base) % 3 for i in hits):
            return None
        nex = 0
        while (base + 3 * nex + 2 < len(rs)
               and _is_ex_triple(rs[base + 3 * nex], rs[base + 3 * nex + 1], rs[base + 3 * nex + 2])):
            nex += 1
        if hits != [base + 3 * j for j in range(nex)]:
            return None
    else:
        base, nex = len(rs), 0
    non_ex = list(rs[:base]) + list(rs[base + 3 * nex:])
    ex_sets = [[], [], []]
    for j in range(nex):
        tri = rs[base + 3 * j: base + 3 * j + 3]
        for s in range(3):
            ex_sets[s].append(tri[s])
    ntrim = 0
    if trim:
        out = []
        for (p, nb, w) in non_ex:
            if nb == 1966080 and w == 0xffffffff:   # sparse_attn_part (unique size in the target blob)
                if T != 6:
                    return None
                out.append((p, 491520, w))
                ntrim += 1
            else:
                out.append((p, nb, w))
        non_ex = out
    nskip = {"routed": 0, "sa_part": 0, "hc_mix": 0}
    if T == 6 and skip_routed:
        out = []
        for (p, nb, w) in non_ex:
            if nb == 737280 and w == 0:   # routed_rows [T*K][LAT] fp32 0-fill (written before its counter)
                nskip["routed"] += nb
                continue
            out.append((p, nb, w))
        non_ex = out
    if T == 6 and skip_sa_part and _RESET_SA_TAIL_COUNTER:
        out = []
        for (p, nb, w) in non_ex:
            # sparse_attn_part: 1966080 B raw (or 491520 B after the trim); counter-synchronized tail
            if nb in (1966080, 491520) and w == 0xffffffff:
                nskip["sa_part"] += nb
                continue
            out.append((p, nb, w))
        non_ex = out
    if T == 6 and skip_hc_mix:
        ex_sizes = {rec[1] for s in range(3) for rec in ex_sets[s]}
        if 98304 in ex_sizes:   # a TP-sharded attention module (hc_mix_x exchange buffer present)
            idxs = [i for i, (p, nb, w) in enumerate(non_ex) if nb == 98304 and w == 0xffffffff]
            if idxs:
                i = idxs[-1]    # the local hc_mix out entry is the last 98304-B 0xFF record
                nskip["hc_mix"] += non_ex[i][1]
                non_ex = non_ex[:i] + non_ex[i + 1:]
    return non_ex, ex_sets, nex, ntrim, nskip


def _reset_prepare_plans(mod_blobs, device):
    """Build _SRST_FILL_PLAN (full, optionally trimmed) and, for DSV41_RESET_ACTIVE_SET, the three
    exchange-set plans, once at start-up.  A parse failure or an unexpected layout disables only the
    opt-in reduction and leaves the full reset in place."""
    from target_commit_gpu import ResetFillPlan
    parsed = []
    ntrim = 0
    nskip = {"routed": 0, "sa_part": 0, "hc_mix": 0}
    for blob in mod_blobs:
        pr = _reset_parse_module(blob, _RESET_TRIM_FLAG, _RESET_SKIP_ROUTED_FLAG,
                                 _RESET_SKIP_SA_PART_FLAG, _RESET_SKIP_ATTN_HCMIX_FLAG)
        if pr is None:
            parsed = None
            break
        parsed.append(pr)
        ntrim += pr[3]
        for _k, _v in pr[4].items():
            nskip[_k] += _v
    if parsed is None:
        _RESET_ACTIVE["disabled"] = "reset blob parse failed"
        globals()["_SRST_FILL_PLAN"] = ResetFillPlan(b"".join(mod_blobs), device)
        globals()["_SRST_FILL_PLANS"] = None
        if RANK == 0:
            log("[reset-trim/active] disabled: unexpected reset blob layout; the full reset list is kept")
        return
    full_recs = []
    for pr in parsed:
        non_ex, ex_sets, nex = pr[0], pr[1], pr[2]
        full_recs.extend(non_ex)
        for j in range(nex):
            for s in range(3):
                full_recs.append(ex_sets[s][j])
    full_blob = _reset_record_blob(full_recs)
    globals()["_SRST_FILL_PLAN"] = ResetFillPlan(full_blob, device)
    if RANK == 0 and _RESET_TRIM_FLAG:
        log("[reset-trim] sparse_attn_part: %d entries trimmed 1966080 -> 491520 B (%.2f MB -> %.2f MB)"
            % (ntrim, ntrim * 1966080 / 1e6, ntrim * 491520 / 1e6))
    if RANK == 0 and (nskip["routed"] or nskip["sa_part"] or nskip["hc_mix"]):
        log("[reset-skip-verify] skipped %.2f MB: routed_rows %.2f, sparse_attn_part %.2f, attn hc_mix %.2f"
            % ((nskip["routed"] + nskip["sa_part"] + nskip["hc_mix"]) / 1e6,
               nskip["routed"] / 1e6, nskip["sa_part"] / 1e6, nskip["hc_mix"] / 1e6))
    globals()["_SRST_FILL_PLANS"] = None
    if not _RESET_ACTIVE_FLAG:
        return
    _bad = ""
    if not parsed:
        _bad = "no modules"
    elif any(pr[2] < 1 for pr in parsed):
        _bad = "a module has no exchange generation triple"
    else:
        _all_ex = [rec for pr in parsed for s in range(3) for rec in pr[1][s]]
        if len({(p, n, w) for p, n, w in _all_ex}) != len(_all_ex):
            _bad = "duplicate exchange reset entries (shared module?)"
    if _bad:
        _RESET_ACTIVE["disabled"] = _bad
        if RANK == 0:
            log("[reset-active] disabled: %s; the full reset list is kept" % _bad)
        return
    plans = []
    set_bytes = []
    for s in range(3):
        recs = []
        for pr in parsed:
            recs.extend(pr[0])
            recs.extend(pr[1][s])
        set_bytes.append(sum(n for pr in parsed for _, n, _ in pr[1][s]))
        plans.append(ResetFillPlan(_reset_record_blob(recs), device))
    globals()["_SRST_FILL_PLANS"] = plans
    if RANK == 0:
        ne_bytes = sum(n for pr in parsed for _, n, _ in pr[0])
        log("[reset-active] built 3 exchange-set plans: %.2f MB non-exchange + %.2f MB exchange per set "
            "(full %.2f MB, chunks %s)" % (ne_bytes / 1e6, set_bytes[0] / 1e6,
                                          (ne_bytes + sum(set_bytes)) / 1e6, [p.n_chunks for p in plans]))


def _reset_prepare_draft_active_plans(device, target_gen):
    """DSV41_RESET_ACTIVE_DRAFT: split the draft modules' reset blob into non-exchange + one
    exchange set per plan and align those plans with the target active-plan index
    _RESET_ACTIVE["next_set"].  Called at _reset_active_begin_verify right after its synchronize,
    so the draft gens read here are those after this block's draft replay (the target gens are
    those before this block's verify replay); both advance once per block, so the offset is fixed."""
    global _DRAFT_RESET_ALIGNED
    _DRAFT_RESET_ALIGNED = None
    if not _RESET_ACTIVE_DRAFT_FLAG:
        return
    from target_commit_gpu import ResetFillPlan
    dg = (globals().get("_draft_graph") or [None])[0]
    if dg is None or getattr(dg, "_reset_plan", None) is None:
        if RANK == 0:
            log("[reset-active-draft] disabled: no draft graph reset plan")
        return
    dmods = list(getattr(dg, "atts", ())) + list(getattr(dg, "moes", ()))
    if not dmods:
        if RANK == 0:
            log("[reset-active-draft] disabled: no draft modules")
        return
    dgens = [int(m.sk.read_gen()) for m in dmods]
    if len(set(dgens)) != 1:
        if RANK == 0:
            log("[reset-active-draft] disabled: draft gen mismatch %s" % (sorted(set(dgens))[:8],))
        return
    parsed = []
    for m in dmods:
        pr = _reset_parse_module(m.sk.reset_export(0), False)
        if pr is None or pr[2] < 1:
            if RANK == 0:
                log("[reset-active-draft] disabled: unexpected draft reset blob layout")
            return
        parsed.append(pr)
    all_ex = [rec for pr in parsed for s in range(3) for rec in pr[1][s]]
    if len({(p, n, w) for p, n, w in all_ex}) != len(all_ex):
        if RANK == 0:
            log("[reset-active-draft] disabled: duplicate draft exchange entries")
        return
    dplans = []
    set_bytes = []
    for s in range(3):
        recs = []
        for pr in parsed:
            recs.extend(pr[0])
            recs.extend(pr[1][s])
        set_bytes.append(sum(n for pr in parsed for _, n, _ in pr[1][s]))
        dplans.append(ResetFillPlan(_reset_record_blob(recs), device))
    diff = (dgens[0] - int(target_gen) - 1) % 3
    _DRAFT_RESET_ALIGNED = [dplans[(s + diff) % 3] for s in range(3)]
    if RANK == 0:
        ne_bytes = sum(n for pr in parsed for _, n, _ in pr[0])
        log("[reset-active-draft] on: %d draft modules at gen %d (target gen %d, offset %d): "
            "%.2f MB non-exchange + %.2f MB exchange per set (merged draft plan %.2f MB -> %.2f MB)"
            % (len(dmods), dgens[0], int(target_gen), diff, ne_bytes / 1e6, set_bytes[0] / 1e6,
               (ne_bytes + 3 * set_bytes[0]) / 1e6, (ne_bytes + set_bytes[0]) / 1e6))


def _reset_active_begin_verify():
    """DSV41_RESET_ACTIVE_SET: read the 80 modules' launch numbers once before the first verify replay;
    every module must be at the same gen (each verify replay launches all of them once).  Sets
    next_set = (gen + 1) % 3, the exchange generation the next launch will use (core.cuh egen = (gen_sm + 1)
    % EXCHANGE_SETS in the STATIC_NO_START_BARRIER build)."""
    if not _RESET_ACTIVE_FLAG or _RESET_ACTIVE["init"]:
        return
    _RESET_ACTIVE["init"] = True
    if _ADAPT.get("enabled", False) and not _ADAPT.get("runtime", False):
        # (adapt-t) attention modules launch in BOTH verify graphs (T=6 attention reused) while the
        # T=6 MoE modules launch only on T=6 blocks: the two groups' exchange-set parity diverges.
        if not (_ADAPT.get("plans_ready") and _EAGER3["on"] and not _EAGER3["audit"]
                and _reset_side_enabled() and _POST_SIDE_LATE):
            _RESET_ACTIVE["disabled"] = "adapt-t needs the steady side-reset path"
        else:
            mods = globals().get("_STEP_RESET_MODS") or []
            _mids = {id(x) for x in moe}
            try:
                torch.cuda.synchronize(dev)
                _ga = [int(m.sk.read_gen()) for m in mods if id(m) not in _mids]
                _gm = [int(m.sk.read_gen()) for m in mods if id(m) in _mids]
            except Exception as e:
                _ga = _gm = None
                _RESET_ACTIVE["disabled"] = "read_gen failed: %r" % (e,)
            if _ga is not None:
                if not _ga or not _gm or len(set(_ga)) != 1 or len(set(_gm)) != 1:
                    _RESET_ACTIVE["disabled"] = ("gen mismatch attn=%s moe=%s"
                                                 % (sorted(set(_ga))[:8], sorted(set(_gm))[:8]))
                else:
                    _RESET_ACTIVE["next_set"] = (_ga[0] + 1) % 3
                    _ADAPT["moe6_gen"] = int(_gm[0])
                    _ADAPT["moe6_next_set"] = (_gm[0] + 1) % 3
                    _RESET_ACTIVE["enabled"] = True
                    if RANK == 0:
                        log("[adapt-t] reset groups: attn gen %d -> next set %d; T6-MoE gen %d -> next set %d"
                            % (_ga[0], _RESET_ACTIVE["next_set"], _gm[0], _ADAPT["moe6_next_set"]))
                    try:
                        _reset_prepare_draft_active_plans(dev, _ga[0])
                    except Exception as _e:
                        globals()["_DRAFT_RESET_ALIGNED"] = None
                        if RANK == 0:
                            log("[adapt-t] draft active plans unavailable: %r" % (_e,))
        if not _RESET_ACTIVE["enabled"]:
            _ADAPT["enabled"] = False
            _ADAPT["t_cur"] = int(T)
            if RANK == 0 and _RESET_ACTIVE["disabled"]:
                log("[adapt-t] disabled: %s; verify T pinned to %d" % (_RESET_ACTIVE["disabled"], int(T)))
        return
    if not (_EAGER3["on"] and not _EAGER3["audit"] and _reset_side_enabled() and _POST_SIDE_LATE):
        _RESET_ACTIVE["disabled"] = "requires the steady POST_SIDE_LATE + side-reset path"
    elif not globals().get("_SRST_FILL_PLANS"):
        _RESET_ACTIVE["disabled"] = "active plans not built"
    else:
        mods = globals().get("_STEP_RESET_MODS") or []
        try:
            torch.cuda.synchronize(dev)
            gens = [int(m.sk.read_gen()) for m in mods]
        except Exception as e:
            gens = None
            _RESET_ACTIVE["disabled"] = "read_gen failed: %r" % (e,)
        if gens is not None:
            if len(set(gens)) != 1:
                _RESET_ACTIVE["disabled"] = "per-module gen mismatch: %s" % (sorted(set(gens))[:8],)
            else:
                _RESET_ACTIVE["next_set"] = (gens[0] + 1) % 3
                _RESET_ACTIVE["enabled"] = True
                if RANK == 0:
                    log("[reset-active] on: %d modules at gen %d; next verify uses exchange set %d "
                        "(plan chunks %s)" % (len(mods), gens[0], _RESET_ACTIVE["next_set"],
                                             [p.n_chunks for p in globals()["_SRST_FILL_PLANS"]]))
                try:
                    _reset_prepare_draft_active_plans(dev, gens[0])
                except Exception as _e:
                    globals()["_DRAFT_RESET_ALIGNED"] = None
                    if RANK == 0:
                        log("[reset-active-draft] disabled: %r" % (_e,))
    if not _RESET_ACTIVE["enabled"] and RANK == 0 and _RESET_ACTIVE["disabled"]:
        log("[reset-active] disabled: %s; the full reset list is kept" % _RESET_ACTIVE["disabled"])


def _reset_active_advance():
    if _RESET_ACTIVE["enabled"]:
        _RESET_ACTIVE["next_set"] = (_RESET_ACTIVE["next_set"] + 1) % 3


def _reset_active_check():
    if not (_RESET_ACTIVE["enabled"] and _RESET_ACTIVE_CHECK):
        return
    mods = globals().get("_STEP_RESET_MODS") or []
    gens = [int(m.sk.read_gen()) for m in mods]
    exp = (_RESET_ACTIVE["next_set"] - 1) % 3
    if len(set(gens)) != 1 or any(g % 3 != exp for g in gens):
        raise RuntimeError("[reset-active] check: gen values %s, expected one value with parity %d (next_set %d)"
                           % (sorted(set(gens))[:8], exp, _RESET_ACTIVE["next_set"]))
    _RESET_ACTIVE["checked"] += 1
    if RANK == 0 and (_RESET_ACTIVE["checked"] <= 2 or _RESET_ACTIVE["checked"] % 20 == 0):
        log("[reset-active] check block %d: gen %d parity %d next_set %d"
            % (_RESET_ACTIVE["checked"], gens[0], gens[0] % 3, _RESET_ACTIVE["next_set"]))


def _srst_launch():
    """Launch the target reset fill: the active exchange-set plan on the steady side path when
    DSV41_RESET_ACTIVE_SET is enabled, else the full plan."""
    plans = globals().get("_SRST_FILL_PLANS")
    if _ADAPT.get("enabled", False) and not _ADAPT.get("runtime", False) and _ADAPT.get("plans_ready"):
        _sa = _RESET_ACTIVE["next_set"] % 3
        _s6 = _ADAPT.get("moe6_next_set")
        _s6 = _sa if _s6 is None else int(_s6) % 3
        plan = _adapt_target_plan(_sa, _s6)
    elif _RESET_ACTIVE["enabled"] and plans:
        plan = plans[_RESET_ACTIVE["next_set"] % 3]
    else:
        plan = globals().get("_SRST_FILL_PLAN")
    if plan is None:
        raise RuntimeError("_srst_launch: no reset fill plan")
    plan.launch()


def _merged_fill_plan(dg):
    """DSV41_RESET_MERGE_FILL: the current active exchange-set plan + the draft modules' reset plan as one
    ResetFillPlan (built once per plan set), or None when either plan is unavailable.
    DSV41_RESET_ACTIVE_DRAFT: the draft side is its aligned active exchange-set plan instead of
    the full 3-generation blob, indexed with the same _RESET_ACTIVE["next_set"]."""
    from target_commit_gpu import ResetFillPlan
    if _ADAPT.get("enabled", False) and not _ADAPT.get("runtime", False) and _ADAPT.get("plans_ready"):
        return _adapt_merged_fill_plan(dg)
    plans = globals().get("_SRST_FILL_PLANS")
    aligned = globals().get("_DRAFT_RESET_ALIGNED")
    if aligned is not None:
        dplans = aligned
    else:
        dplan = getattr(dg, "_reset_plan", None)
        if dplan is None or not dplan.n_chunks:
            return None
        dplans = [dplan, dplan, dplan]
    if not (plans and all(p is not None and p.n_chunks for p in dplans)):
        return None
    key = tuple(id(p) for p in plans) + tuple(id(p) for p in dplans)
    cache = globals().setdefault("_MERGED_RESET_PLANS", {})
    ent = cache.get(key)
    if ent is None:
        ent = [ResetFillPlan.concat([plans[s], dplans[s]]) for s in range(3)]
        cache.clear()
        cache[key] = ent
    return ent[_RESET_ACTIVE["next_set"] % 3]


def _reset_step_modules(rendezvous=True, target_fill=True):
    """Reset all executed target modules, on the current launch stream, before a whole-chain pass.
    target_fill=False (DSV41_RESET_SIDE_EARLY): the target modules' fill was already queued on the
    dedicated reset side stream; only the Engram KV fill and the rendezvous run here."""
    if _MOE_READY_SEND and not torch.cuda.is_current_stream_capturing():
        _stream = torch.cuda.current_stream().cuda_stream
        _previous = globals().setdefault("_MOE_READY_LAUNCH_STREAM", _stream)
        if _previous != _stream:
            raise RuntimeError("MoE ready-send forbids resets/replays on overlapping streams")
    if os.environ.get("DSV41_E2E_STEP_RESET", "0") != "0":
        # (rebuild 2026-12-10) ONE RESET PER STEP, on the launch stream, before any of the step s launches: the
        # serving build s kernel_begin resets only 2-3 slots and never the 0xFF-prefilled ones (13.ar.242), so a
        # decode step read the previous step s counters/slots and recomputed it (13.ar.234-245). The sync is what
        # makes it a step boundary: every rank s reset has landed before any rank writes into the exchange region.
        _mods = globals().get("_STEP_RESET_MODS")
        if _mods is None:   # (the eager step runs before the GEN setup: build the list on first use)
            _mods = [m for m in ((list(ATTN_TAIL) + list(attn_post) + [f[0] for f in FSUB])
                                 if FUSE else
                                 (list(attn) + list(moe) + list(ATTN_TAIL) + list(attn_post)))
                     if getattr(m, "sk", None) is not None]
            _mods += [m.head_kernel for m in moe if getattr(m, "head_kernel", None) is not None]   # (impl13-headsplit) split L39 head kernel
            globals()["_STEP_RESET_MODS"] = _mods
        _st_rst = torch.cuda.current_stream().cuda_stream
        _rmode = int(os.environ.get("DSV41_E2E_STEP_RESET", "1"))
        _t0r = time.perf_counter()
        if _rmode == 1 and len(_mods) > 1:
            # (rebuild 2026-12-10, 13.ar.251) ONE LAUNCH A STEP: every module s entries collected once, the blob
            # handed to the first module, whose fill kernel the step fires. 80 launches -> 1.
            if globals().get("_SRST_OWNER") is None:
                _mod_blobs = [_la.sk.reset_export(1) for _la in _mods]
                _blob = b"".join(_mod_blobs)
                if _MOE_READY_SEND:
                    # Native ResetEntry is {void*, uint64, uint32} + ABI padding.
                    # Check the actual exported address, length and zero fill;
                    # duplicate private allocations must appear exactly once.
                    import struct
                    _entry = struct.Struct("@PQI4x")
                    if _entry.size != 24 or len(_blob) % _entry.size:
                        raise RuntimeError("MoE ready-send: unsupported ResetEntry ABI")
                    _resets = list(_entry.iter_unpack(_blob))
                    _ready_mods = [m for m in _mods if "-DDSV41_MOE_READY_SEND=1" in getattr(m, "flags", [])]
                    _addresses = [m.sk.get_binding("swiglu_moe_experts.ready") for m in _ready_mods]
                    if not _addresses or len(set(_addresses)) != len(_addresses):
                        raise RuntimeError("MoE ready-send: missing or aliased module scratch")
                    for _ptr in _addresses:
                        if sum(p == _ptr and n == 5760 and v == 0 for p, n, v in _resets) != 1:
                            raise RuntimeError("MoE ready-send: ready scratch missing/duplicated in reset export")
                    globals()["_MOE_READY_RESET_BINDINGS"] = list(zip(_ready_mods, _addresses))
                _owner = _mods[0]
                _owner.sk.reset_share(_blob)
                if os.environ.get("DSV41_FAST_RESET_FILL", "1") == "1":
                    if _RESET_TRIM_FLAG or _RESET_ACTIVE_FLAG:
                        _reset_prepare_plans(_mod_blobs, dev)
                    else:
                        from target_commit_gpu import ResetFillPlan
                        globals()["_SRST_FILL_PLAN"] = ResetFillPlan(_blob, dev)
                torch.cuda.synchronize(dev)
                globals()["_SRST_OWNER"] = _owner
                if RANK == 0:
                    log("[srst] shared reset list: %d modules, %d bytes" % (len(_mods), len(_blob)))
            if _MOE_READY_SEND:
                for _module, _ptr in globals().get("_MOE_READY_RESET_BINDINGS", []):
                    if _module.sk.get_binding("swiglu_moe_experts.ready") != _ptr:
                        raise RuntimeError("MoE ready-send: stale reset export after address change")
            if target_fill:
                _fill_plan = globals().get("_SRST_FILL_PLAN")
                if _fill_plan is not None:
                    _fill_plan.launch()
                else:
                    globals()["_SRST_OWNER"].sk.reset_fire(_st_rst)
        else:
            for _la in _mods:
                if _rmode >= 2:
                    _la.sk.reset_state_mode(_st_rst, _rmode)
                else:
                    _la.sk.reset_state(_st_rst)
        # Engram KV is an external symmetric allocation, NOT a module reset
        # entry. With reader REARM disabled, every generation otherwise retains
        # finite old inputs and a gate may consume them before this step's gather.
        if os.environ.get("DSV41_RESET_EXTERNAL_ENGRAM", "1") != "0":
            for _kv_view, _kv_keep, _kv_mc in EG_KV.values():
                _kv_keep[0].fill_(0xFF)
        _t1r = time.perf_counter()
        # (rebuild 2026-12-10, 13.ar.255) DEVICE-ORDERED RENDEZVOUS instead of sync + host barrier: the all-reduce is
        # queued on the launch stream behind the reset kernel, so this rank s part of it can only complete after its
        # reset has, and the collective completes only when every rank contributed -- i.e. when every rank s reset is
        # done. The host barrier this replaces showed multi-millisecond spikes from rank skew (13.ar.252-254).
        if rendezvous:   # DSV41_SPEC_EAGER_GRAPHS=3: or by the caller right behind a replayed fill
            if WORLD > 1 and os.environ.get("DSV41_P2P_BARRIER", "1") == "1":
                _p2p_barrier().barrier(0)
            else:
                _rdt = globals().get("_RST_RDV")
                if _rdt is None:
                    _rdt = torch.zeros(1, dtype=torch.int32, device=dev)
                    globals()["_RST_RDV"] = _rdt
                if WORLD > 1:
                    dist.all_reduce(_rdt, op=dist.ReduceOp.SUM)
                else:
                    torch.cuda.current_stream().synchronize()
        _t2r = time.perf_counter()
        _t3r = _t2r
        if RANK == 0 and os.environ.get("DSV41_E2E_STEP_RESET_TIME"):
            log("[srst] step %d: queue %.0f us, drain %.0f us, barrier %.0f us (%d modules)"
                % (_STEP_NO[0], (_t1r - _t0r) * 1e6, (_t2r - _t1r) * 1e6, (_t3r - _t2r) * 1e6, len(_mods)))


def _dev_chain_default():
    """The device chain (FINDINGS 13.ar.534, 537-539) is on by default wherever it can run.
    It falls back to the previous path only in a configuration where it cannot run at
    all: its graphs are built from the draft graph, the KV-only writer, GPU commit and
    tables, the incremental refill, the Markov (DSpark) draft, and an Engram
    implementation that exposes the hash and table interface (the batched-mmap one does
    not). An explicit DSV41_SPEC_DEVICE_CHAIN=0 or 1 always wins."""
    _set = os.environ.get("DSV41_SPEC_DEVICE_CHAIN")
    if _set is not None:
        return _set
    _ok = (T == 6
           and os.environ.get("DSV41_E2E_DRAFT", "0") != "0"
           and os.environ.get("DSV41_E2E_SPEC_DSPARK", "0") != "0"
           and os.environ.get("DSV41_DRAFT_GRAPH", "0") == "1"
           and os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1"
           and os.environ.get("DSV41_DRAFT_PREP_KERNEL", "1") == "1"
           and os.environ.get("DSV41_DRAFT_KV_WRITER", "full") == "writer"
           and os.environ.get("DSV41_SPEC_GPU_COMMIT", "0") == "1"
           and os.environ.get("DSV41_SPEC_GPU_TABLES", "0") == "1"
           and os.environ.get("DSV41_SPEC_INPUT_CACHE", "0") == "1"
           and os.environ.get("DSV41_DRAFT_REFILL_MODE", "") == "incremental"
           and os.environ.get("DSV41_PREFIX_KV_GRAPH", "1") == "1"
           and os.environ.get("DSV41_VERIFY_PREP_GRAPH", "1") == "1"
           and os.environ.get("DSV41_SPEC_ENGRAM_IMPL", "scalar") != "batched_mmap"
           and not _GRAPH_ARGMAX_REQUESTED
           and not os.environ.get("DSV41_E2E_DRAFT_CTL")
           and not os.environ.get("DSV41_DRAFT_AUDIT"))
    return "1" if _ok else "0"


# The block's post-verify and pre-verify work runs as CUDA Graphs: commit, accepted-row
# main_x, prefix KV; Markov, Engram and input preparation captured together with the draft.
_DEV_CHAIN_ON = (_dev_chain_default() == "1"
                 and os.environ.get("DSV41_DEVICE_CHAIN_PRECOMPUTE", "1") == "1")
_QD6_BUF = None

# DSV41_SPEC_EAGER_GRAPHS (default 3 since 13.ar.566; "1" the first step, "0" off): the small eager launches around the
# three graphs of a block go into
# the graphs. Every tensor the loop emits or commits keeps its value: each moved piece is the same integer or
# copy arithmetic reading the same numbers, only the host dispatch disappears. "1" captures (a) the draft
# side's input preparation as a graph replayed ahead of the draft graph (DraftHead: positions, the stages'
# tables, the draft input kernel, the pre-verify inputs), (b) the verify rows' argmax and its copy to the
# host at the end of the verify graph, (c) the draft ids' copy to the host at the end of the pre-verify
# work, and (d) the post-verify graph's position / accepted-count inputs through a pinned pair.
_EAGER_GRAPHS = os.environ.get("DSV41_SPEC_EAGER_GRAPHS", "3")   # default 3 (13.ar.566): 624-626 tok/s; 1: 611-612; 0: 548-551
_EAGER_GRAPHS_ON = _EAGER_GRAPHS != "0"
_EAGER_ARGMAX = None      # (device int64 [rows], pinned int64 [rows]): the verify graph's tail fills both
_EAGER_ARGMAX_PLAN = None  # DSV41_VERIFY_TAIL_FAST: Triton argmax plan (target_commit_gpu.ArgmaxPlan)
_EAGER_HEAD_IDS = None     # DSV41_HEAD_ARGMAX: (ids [T] int32, host [T] int32, mapped) from the target head
_DIRECT_ARGMAX = False    # DSV41_DIRECT_ARGMAX=1: verify argmax ids also written straight to mapped pinned host memory
_DIRECT_ARGMAX_DEV = 0    # device pointer of that mapped host buffer
# "2" adds the two step resets with their rank rendezvous: the draft graph opens with its reset fill and
# all-reduce, the verify graph with the step's entry barrier (an all-reduce of ones, the collective
# torch's barrier performs), the target reset fill and its rendezvous. step() then skips its host barrier
# and reset before a replay. Only for the plain serving path: the step diagnoses that re-pin, re-capture or
# replay the graph outside the loop keep the host-side sequence.
_EAGER_GRAPHS_2 = (_EAGER_GRAPHS == "2"
                   and os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1"
                   and os.environ.get("DSV41_E2E_STEP_RESET", "1") == "1"
                   and not os.environ.get("DSV41_VERIFY_GPU_EVENTS")
                   and not os.environ.get("DSV41_E2E_EXTRA_REPLAYS")
                   and not os.environ.get("DSV41_E2E_RECAPTURE_EACH")
                   and not os.environ.get("DSV41_E2E_RECAP_AFTER_INPUTS")
                   and not os.environ.get("DSV41_E2E_PIN_GEN")
                   and not os.environ.get("DSV41_E2E_STEP_GEN_PIN")
                   and not os.environ.get("DSV41_NCU_MOE_OPERANDS")
                   and not os.environ.get("DSV41_STALL_WATCHDOG"))
_EAGER_BARRIER = None
# DSV41_SPEC_PREVERIFY_FUSED=1 (default off): the pre-verify work at the end of the draft tail graph (the Markov
# steps' add and argmax, the verify rows, the Engram hash ids and lookups, the six input rows) in a few kernels
# instead of about a hundred torch launches; the same values are written (preverify_fused.py). Only for the
# graph path with the draft head graph (_EAGER_GRAPHS_DRAFT); ignored elsewhere and said so in the log.
_SPEC_PREVERIFY_FUSED = os.environ.get("DSV41_SPEC_PREVERIFY_FUSED", "0") == "1"
# DSV41_SPEC_GRAPH_NODES=1: a diagnostic that logs, once, how many nodes a capture of the pre-verify work alone
# holds on the default path and on this run's path.
_SPEC_GRAPH_NODES = os.environ.get("DSV41_SPEC_GRAPH_NODES", "0") == "1"
# DSV41_SPEC_HEAD_IN_POSTVERIFY=1 (default off): the draft head graph's work is the end of the post-verify graph
# (draft_head_postverify.py); the draft tail graph then follows the reset fill directly. Only for the plain
# serving path at level 3 of the eager graphs (_EAGER3["on"]); ignored elsewhere and said so in the log.
# DSV41_SPEC_HEAD_IN_POSTVERIFY_CHECK=1: that path also computes the head's four numbers the default way a block
# later and asserts they are the ones the graph used.
_SPEC_HEAD_IN_POSTVERIFY = os.environ.get("DSV41_SPEC_HEAD_IN_POSTVERIFY", "0") == "1"
# DSV41_SPEC_EAGER3_EARLY_DRAFT=1 (default on since 13.ar.600; 0 disables): queue the next block's draft head+tail at the end of
# _eager3_post_verify (right behind the draft reset), instead of after the loop's bookkeeping. The stream
# order is unchanged; only the host wait moves to draft_forward. Fills the GPU-idle gap between the draft
# reset's rendezvous and the draft head (measured 26-400 us a block, the loop's Python under the reset).
_SPEC_EARLY_DRAFT = os.environ.get("DSV41_SPEC_EAGER3_EARLY_DRAFT", "1") == "1"
# DSV41_SPEC_SKIP_DRAFT_WAIT=1 (default 0): on the device-chain + EAGER3 path, _draft_forward_graphed does
# not drain the already-queued draft tail (DraftStageGraph.run was queued with wait=False by _early_draft_launch);
# the host proceeds to _block_launch, queues the verify graph replay behind the tail's after-tail barriers
# (ch2 -> STEP_GEN add -> reset graph -> ch3) and blocks in the early branch's stream synchronize, which drains
# tail + barriers + verify in one wait. The GPU stream order of every op is unchanged; only the host wait moves.
# Guards: steady-state replays only (the early launch was queued with wait=False and tail_graph exists), no audits,
# no HEAD_IN_POST, and the _block_launch early-branch predicate must hold; all other paths call wait_draft().
_SPEC_SKIP_DRAFT_WAIT = os.environ.get("DSV41_SPEC_SKIP_DRAFT_WAIT", "0") == "1"
# DSV41_POST_TIMING=1 (default off): rank 0 logs per-block host perf_counter deltas (microseconds) of the
# draft/verify/post host path as "[post-timing] block N ..." lines and a final median/mean summary. It adds no
# synchronizations and nothing when disabled.
_POST_TIMING = {"on": os.environ.get("DSV41_POST_TIMING", "0") == "1", "cur": {}, "rows": [], "block": -1,
                "skip_logged": False, "summarized": False}
_PT_KEYS = ("wait_drain", "pre_replay", "replay_call", "sync_wait", "post_launch", "early_draft")
def _pt_t0():
    return time.perf_counter() if _POST_TIMING["on"] else None
def _pt_add(name, t0):
    if t0 is not None:
        _POST_TIMING["cur"][name] = _POST_TIMING["cur"].get(name, 0.0) + (time.perf_counter() - t0)
def _pt_flush():
    if not _POST_TIMING["on"] or RANK != 0 or not _POST_TIMING["cur"]:
        return
    _r = _POST_TIMING["cur"]
    _POST_TIMING["rows"].append((_POST_TIMING["block"], dict(_r)))
    log("[post-timing] block %d " % _POST_TIMING["block"] + " ".join(
        "%s %.1f" % (k, 1e6 * _r.get(k, 0.0)) for k in _PT_KEYS))
    _POST_TIMING["cur"] = {}
def _pt_summary():
    if not _POST_TIMING["on"] or RANK != 0 or _POST_TIMING["summarized"] or not _POST_TIMING["rows"]:
        return
    _POST_TIMING["summarized"] = True
    import statistics
    for k in _PT_KEYS:
        _v = sorted(r.get(k, 0.0) for _b, r in _POST_TIMING["rows"])
        log("[post-timing] summary %-13s n=%d median %.1f us mean %.1f us min %.1f max %.1f" % (
            k, len(_v), 1e6 * statistics.median(_v), 1e6 * sum(_v) / len(_v), 1e6 * _v[0], 1e6 * _v[-1]))
# ---------------------------------------------------------------------------
# Host-path fast options (all default off; stream/event/graph order, pinned and device bytes
# and arithmetic are identical to the default path):
#   DSV41_FAST_EARLY_DRAFT=1 : raw cuGraphLaunch / cudaEventRecord / cudaStreamWaitEvent in
#       _early_draft_launch / DraftStageGraph.run (no PyTorch StreamContext/replay wrappers),
#       cached stream pointer, fast _hash_prefix_next, cached reset-queue flag; skips the
#       dead draft-tail event record when DSV41_SPEC_SKIP_DRAFT_WAIT=1.
#   DSV41_FAST_POST_REPLAY=1 : minimal Python between the verify synchronize and the post
#       graph launch in _block_launch (cached views/graphs/flags, raw cuGraphLaunch), raw
#       RESET_SIDE_EVENT wait in _eager3_post_verify, raw verify graph launch, fast runtime
#       adapt decision read.
#   DSV41_HOST_LOOP_TRIM=1   : cached per-block env flags, _STEP_LOGITS tensor views skipped
#       when no diagnostic needs them, fast hash-prefix / bt helpers, rank-0 per-block log
#       buffering (one write at loop end), trace IO deferred to loop end, Python GC off
#       during the loop.
#   DSV41_HOST_TIMING_DETAIL=1 (with DSV41_POST_TIMING=1): sub-span perf_counter timers for
#       early_draft / post-replay / loop bookkeeping, summarised at the end.
_FAST_EARLY_DRAFT = os.environ.get("DSV41_FAST_EARLY_DRAFT", "0") == "1"
_FAST_POST_REPLAY = os.environ.get("DSV41_FAST_POST_REPLAY", "0") == "1"
_HOST_LOOP_TRIM = os.environ.get("DSV41_HOST_LOOP_TRIM", "0") == "1"
_HOST_TIMING_DETAIL = os.environ.get("DSV41_HOST_TIMING_DETAIL", "0") == "1"
_EAGER3_DRAFT_RESET_ONCE = os.environ.get("DSV41_EAGER3_DRAFT_RESET_ONCE", "1") == "1"
_HFL_FAST = _HFL if (_HFL is not None and _HFL.ON) else None
_HFR = {"env_ok": None, "st": None, "main_ptr": None, "side_cs_ptr": None}
_TT_KEYS = (None, "t1", "t2", "t3", "t4", "t5")
_HD_ON = bool(_HOST_TIMING_DETAIL and _POST_TIMING["on"])
_HD = {"cur": {}, "rows": [], "block": -1, "summarized": False}
_HD_KEYS = ("ed_pre", "ed_run", "ed_head", "ed_tail", "ed_after", "p1_replay",
            "post_wait", "loop_pre", "loop_accept", "loop_dev", "loop_log", "loop_trace",
            "verify_replay")


def _hd_add(name, t0):
    if t0 is not None:
        _HD["cur"][name] = _HD["cur"].get(name, 0.0) + (time.perf_counter() - t0)


def _hd_add_val(name, val):
    if _HD_ON:
        _HD["cur"][name] = _HD["cur"].get(name, 0.0) + float(val)


def _hd_flush():
    if not _HD_ON or RANK != 0 or not _HD["cur"]:
        return
    _HD["rows"].append((_HD["block"], dict(_HD["cur"])))
    _HD["cur"] = {}


def _hd_summary():
    if not _HD_ON or RANK != 0 or _HD["summarized"] or not _HD["rows"]:
        return
    _HD["summarized"] = True
    import statistics
    for k in _HD_KEYS:
        _v = [r.get(k, 0.0) for _b, r in _HD["rows"]]
        if not any(_v):
            continue
        _s = sorted(_v)
        log("[post-detail] summary %-12s n=%d median %.1f us mean %.1f us max %.1f" % (
            k, len(_s), 1e6 * statistics.median(_s), 1e6 * sum(_s) / len(_s), 1e6 * _s[-1]))
# DSV41_POST_SIDE_LATE (default on since 13.ar.640; 0 disables): the post-verify graph waits only the draft
# reset fill + its rendezvous (RESET_SIDE_DRAFT_EVENT) and the 38 us / 274.8 MB target reset fill overlaps the
# 136 us post graph (the next draft graph waits the full RESET_SIDE_EVENT); plus the same-order host trims in
# _eager3_post_verify (numpy view of the pinned position/k pair, cached main stream and event handles, once-only
# tables_shared loop, inline replay of an existing per-n graph, numpy reads of the two pinned int lists).
_POST_SIDE_LATE = os.environ.get("DSV41_POST_SIDE_LATE", "1") == "1"
# DSV41_POST_EARLY_LAUNCH=1: replay the post-verify graph (and queue the early draft) right after the
# verify synchronize inside _block_launch, using the pinned numpy argmax/draft views directly, before
# the loop converts them to lists / rebuilds _bt and _STEP_LOGITS. Same k, same pin bytes, same graph
# and stream order; the host bookkeeping that used to sit between the wake and cudaGraphLaunch now runs
# under the replayed post graph. Disabled for audits, POSTN_DEV and HEAD_IN_POST.
_POST_EARLY_LAUNCH = os.environ.get("DSV41_POST_EARLY_LAUNCH", "0") == "1"
# DSV41_POST_HOT_LAUNCH=1 (default 0): replay the per-n post-verify graph inside _block_launch's
# early branch immediately after the verify wait: compare the pinned argmax/draft-id numpy views,
# write the pinned [P, k] pair and call graph.replay(), all before the .tolist() snapshots and the
# loop's Python bookkeeping.  _eager3_post_verify then consumes the precomputed k (_EAGER3_POST_K)
# and skips its own k loop / pin write / replay, while keeping the side-reset wait and the early
# draft launch in the same order.  Same pin bytes, same per-n graph, same stream order; bit-exact.
# Falls back to the normal path when the graph for k+1 is not captured yet or any guard fails.
_POST_HOT_LAUNCH = os.environ.get("DSV41_POST_HOT_LAUNCH", "0") == "1"
# DSV41_POST_SIDE_LATE_WAIT_MERGE (default 0): on the POST_SIDE_LATE path, skip the pre-post-graph
# wait_event(RESET_SIDE_DRAFT_EVENT) and keep only the post-graph wait_event(RESET_SIDE_EVENT).
# The side stream is FIFO: RESET_SIDE_EVENT is recorded after the target fill, which is queued after
# the draft fill + ch1 rendezvous, so the post-graph wait still orders all draft and target resets
# done before head/tail. Post-graph operands are disjoint from both modules' s.resets (given tensors
# are never in s.resets). Off by default so the default path is unchanged.
_POST_SIDE_WAIT_MERGE = os.environ.get("DSV41_POST_SIDE_LATE_WAIT_MERGE", "0") == "1"
# DSV41_POSTN_DEV=1: device-selected post-verify wrapper (postn_graph.py). A 1-thread device kernel
# computes k/n from the verify argmax and draft ids, writes the post pin [P,k] and selects the matching
# per-n PostVerify graph with a raw CU_GRAPH_COND_TYPE_SWITCH node over the pre-captured per-n bodies
# (keep_graph=True); the wrapper is queued behind the verify replay before the host wait, so the host
# round-trip and its graph selection leave the GPU critical path. All per-n kernels are unchanged, so
# the arithmetic is bit-identical; a failed build/node audit falls back to the host-selected path.
_POSTN_DEV = os.environ.get("DSV41_POSTN_DEV", "0") == "1"
_POSTN_AUDIT = os.environ.get("DSV41_POSTN_AUDIT", "0") == "1"
# DSV41_AFTER_TAIL_GRAPH=1: capture ch2 barrier -> STEP_GEN bump -> Engram KV 0xFF fill -> ch3
# barrier as one graph (replayed in place of the per-block launches in _eager3_target_reset).
# With DSV41_RESET_WAIT_LATE the target-fill event is waited on the main stream just before the
# replay (the fill ran under post/head/tail), so ch2/ch3 still order it across ranks.
_AFTER_TAIL_GRAPH = os.environ.get("DSV41_AFTER_TAIL_GRAPH", "0") == "1"
# DSV41_AFTER_TAIL_SIDE=1 (steady blocks; requires RESET_WAIT_LATE + POST_SIDE_LATE + P2P_BARRIER=1 and the
# side-reset path active): move the after-tail ordering (STEP_GEN bump -> Engram KV 0xFF fill -> rank
# barrier) onto the post-verify reset side stream right after the target reset fill, before RESET_SIDE_EVENT.
# The tail graph -> verify graph path then has no after-tail barrier/fill at all; the verify replay waits
# RESET_SIDE_EVENT (recorded after the side barrier, already satisfied under post/head/tail).  The draft
# tail touches neither EG_KV nor STEP_GEN (the only readers/writers are target attn0/13 + moe0/13 and the
# standalone gate, all inside verify; ch1 on the side stream already ordered every rank's verify complete
# before the fill).  Falls back to DSV41_AFTER_TAIL_GRAPH / the eager path per block when the guards fail.
_AFTER_TAIL_SIDE = os.environ.get("DSV41_AFTER_TAIL_SIDE", "0") == "1"
# DSV41_RESET_MERGE_FILL=1 (steady blocks; requires the AFTER_TAIL_SIDE side path + RESET_ACTIVE_SET and the
# P2P barrier): ONE fill kernel executes the target modules' active exchange-set plan followed by the draft
# modules' full reset plan, then STEP_GEN bump + Engram KV fill + a single rank barrier (ch2); the main stream
# waits that side event after the post-verify graph replay (before head/tail) and no wait_event sits between
# the tail graph and the next verify replay.  Draft reset fill + target reset fill cannot race a peer: the
# target exchange plan writes generation (n+1)%3 while every peer in verify n writes n%3, non-exchange reset
# entries are local to this GPU and this GPU's verify n has completed, and the verify's per-layer cross-rank
# waits keep every rank within the same launch; the single barrier orders every rank's fills before any
# rank's head/tail/verify.  Default 0 restores the draft fill -> ch1 barrier -> target fill path.
_RESET_MERGE_FILL = os.environ.get("DSV41_RESET_MERGE_FILL", "0") == "1"

# DSV41_TAIL_PREFETCH=1: while pv_tail_fused runs the Engram rows, its idle warps 1..pf_wmax issue
# cp.async.bulk.prefetch.L2 for the next verify's first-layer weights (read-only; bit-exact).  The ranges
# come from the layer modules' static weight tensors in the order of DSV41_TAIL_PREFETCH_SET (default
# "l0" = l0a+l0m; l0a/l0m/l1a/l1m are attn/moe of layers 0/1); DSV41_TAIL_PREFETCH_MB (default 40) is the
# byte budget, DSV41_TAIL_PREFETCH_WARPS (default 15) the idle warps per Engram block used for issue.
_TAIL_PF_KEYS = {
    "l0a": ("attn", 0, ("wkv_weight", "wkv_scales", "wq_a_weight", "wq_a_scales", "wq_b_weight",
                        "wq_b_scales", "wo_a_weight", "wo_a_scales", "wo_b_weight", "wo_b_scales")),
    "l0m": ("moe", 0, ("gate_weight", "gate_bias", "sgu_weight", "sgu_scales", "sd_weight", "sd_scales",
                       "hc_fn_w")),
    "l1a": ("attn", 1, ("wkv_weight", "wkv_scales", "wq_a_weight", "wq_a_scales", "wq_b_weight",
                        "wq_b_scales", "wo_a_weight", "wo_a_scales", "wo_b_weight", "wo_b_scales")),
    "l1m": ("moe", 1, ("gate_weight", "gate_bias", "sgu_weight", "sgu_scales", "sd_weight", "sd_scales",
                       "hc_fn_w")),
}
_TAIL_PF_GROUPS = {"l0": ("l0a", "l0m"), "l1": ("l1a", "l1m")}


def _tail_prefetch_entries(attn, moe, sets, budget):
    """(DSV41_TAIL_PREFETCH) read-only weight tensors of the named sets, in order, within budget bytes."""
    out, tot, todo = [], 0, []
    for s in sets:
        todo.extend(_TAIL_PF_GROUPS.get(s, (s,)))
    for s in todo:
        if s not in _TAIL_PF_KEYS:
            continue
        kind, L, keys = _TAIL_PF_KEYS[s]
        mods = attn if kind == "attn" else moe
        if L >= len(mods):
            continue
        w = mods[L].w
        for k in keys:
            t = w.get(k)
            if not torch.is_tensor(t) or t.numel() == 0:
                continue
            nb = int(t.numel()) * int(t.element_size())
            if nb > budget - tot:
                nb = max(0, budget - tot)
            if nb <= 0:
                break
            out.append((int(t.data_ptr()), int(nb)))
            tot += nb
            if tot >= budget:
                break
        if tot >= budget:
            break
    return out
# DSV41_FAST_HIST=1 (default on): early-draft history length from the consecutive _DHIST bounds
# instead of building a 256-element list per block.
_FAST_HIST = os.environ.get("DSV41_FAST_HIST", "1") == "1"
# DSV41_RESET_WAIT_LATE (default 0; only with _POST_SIDE_LATE): the target reset fill is not consumed by the draft
# head/tail or pre-verify; wait its event before ch2 in _eager3_target_reset instead of after the post graph, and
# wait only the draft reset + ch1 event (RESET_SIDE_DRAFT_EVENT) before head/tail.  ch2/ch3 still order every
# rank's target fill before any rank's next verify.
_RESET_WAIT_LATE_ON = _RESET_WAIT_LATE and _POST_SIDE_LATE

# DSV41_SPEC_MARKOV_KERNEL (default "3" in this driver since 15 December 2026: B-only 796.09 against 783.09 tok/s,
# the gain in the draft span; outputs bit-identical). "3": each Markov step's product over the head is the kernel
# mk_pair of preverify_fused.py, two lanes to a row in torch.mv's own order of additions, and the add, the argmax and
# the next row stay in the default's second kernel. "1": the product, the add, the argmax and the next row in one
# kernel, also torch.mv's order. "0": torch.mv. "2": a faster order that is NOT bit-identical. Works with or without
# DSV41_SPEC_PREVERIFY_FUSED; only for the graph path with the draft head graph; ignored elsewhere.
_SPEC_MARKOV_KERNEL = os.environ.get("DSV41_SPEC_MARKOV_KERNEL", "3")   # "1", "3": exact order; "2": the faster order
assert _SPEC_MARKOV_KERNEL in ("0", "1", "2", "3"), "DSV41_SPEC_MARKOV_KERNEL: 0, 1, 2 or 3"
# DSV41_SPEC_MARKOV_BF16 (default "0" for bring-up; with DSV41_SPEC_MARKOV_KERNEL=3, TILE=1, FUSED=1): mk_tile_fused_bf16,
# the same arithmetic on the checkpoint's bf16 markov head (66.2 MB read a step instead of 132.4 MB; bit-identical).
# DSV41_SPEC_MARKOV_PINGPONG (default "0"): reverse the slab order on alternate steps (L2 reuse); DSV41_SPEC_MARKOV_SLOG
# (default "1"): 0 skips the slog write; DSV41_SPEC_MARKOV_BLOCKS overrides the grid.
_HEAD_IN_POST = {"on": False, "armed": False, "wrapped": False}
# DSV41_SPEC_EAGER3_EARLY_DRAFT: shared state (module scope) between the spec loop's post-verify hook and
# _draft_forward_graphed (different nested scopes).
_EARLY_DRAFT = {"armed": False, "done": False, "unwaited": False}


def _reset_side_enabled():
    """DSV41_RESET_SIDE_EARLY (default on since 13.ar.628; 0 restores the serial reset): after the verify graph is queued, a side stream waits for
    its completion and runs the draft reset fill -> ch1 rendezvous -> target module reset fill; the main
    stream waits that side stream's event before the post-verify graph so the fill runs in the
    verify->post host gap, not against the post-verify projection.  The Engram KV fill stays after ch2."""
    return (os.environ.get("DSV41_RESET_SIDE_EARLY", "1") == "1"
            and _SPEC_EARLY_DRAFT and _EAGER3["on"] and not _EAGER3["audit"]
            and not _HEAD_IN_POST["on"]
            and os.environ.get("DSV41_E2E_STEP_RESET", "0") == "1"
            and os.environ.get("DSV41_FAST_RESET_FILL", "1") == "1"
            and os.environ.get("DSV41_RESET_EXTERNAL_ENGRAM", "1") != "0")


def _eager3_step_rendezvous():
    """DSV41_SPEC_EAGER_GRAPHS=3: the step reset's rank rendezvous (13.ar.255) for a replayed reset fill: the
    same all-reduce on the same tensor as _reset_step_modules, on the stream behind the fill."""
    if WORLD > 1:
        if os.environ.get("DSV41_P2P_BARRIER", "1") == "1":
            _p2p_barrier().barrier(3)
        else:
            _rdt = globals()["_RST_RDV"]
            dist.all_reduce(_rdt, op=dist.ReduceOp.SUM)
    else:
        torch.cuda.current_stream().synchronize()


def _eager3_draft_rendezvous():
    """DSV41_SPEC_EAGER_GRAPHS=3: the barrier step() does in front of the verify graph, as a device-ordered
    all-reduce queued behind the draft graph: it completes only when every rank's draft graph (with its
    pre-verify tail, which reads the peers' Engram KV) is complete, so the step reset behind it -- the target
    modules' fill and the Engram KV's empty sentinel -- never runs while a peer still reads this rank's."""
    if WORLD > 1:
        if os.environ.get("DSV41_P2P_BARRIER", "1") == "1":
            _p2p_barrier().barrier(2)
        else:
            _rd = globals().get("_EAGER3_DRAFT_RDV")
            if _rd is None:
                _rd = torch.zeros(1, dtype=torch.int32, device=dev)
                globals()["_EAGER3_DRAFT_RDV"] = _rd
            dist.all_reduce(_rd, op=dist.ReduceOp.SUM)
    else:
        torch.cuda.current_stream().synchronize()


def _eager3_draft_reset_queued():
    """DSV41_SPEC_EAGER_GRAPHS=3: True once, after the loop queued the draft modules' reset fill and its rank
    rendezvous behind the verify graph (_eager3_post_verify)."""
    if (_EAGER3["on"] and os.environ.get("DSV41_EAGER3_DRAFT_RESET_ONCE", "1") == "1"
            and globals().get("_EAGER3_DRAFT_RESET_DONE")):
        globals()["_EAGER3_DRAFT_RESET_DONE"] = False
        return True
    return False


def _eager3_take(name):
    """DSV41_SPEC_EAGER_GRAPHS=3: True once, after the loop put the named piece of step() on the stream ahead
    of it (the flag is cleared here, so exactly the next step() skips it)."""
    if globals().get(name):
        globals()[name] = False
        return True
    return False


_EAGER3 = {"on": False, "audit": False}   # DSV41_SPEC_EAGER_GRAPHS=3 for this configuration (set in main)


def _eager_verify_head():
    """First nodes of the verify graph (DSV41_SPEC_EAGER_GRAPHS=2): what step() otherwise does on the host
    before the replay, in the same order."""
    if os.environ.get("DSV41_E2E_STEP_BARRIER") and WORLD > 1:
        if os.environ.get("DSV41_P2P_BARRIER", "1") == "1":
            _p2p_barrier().barrier(4)
        else:
            dist.all_reduce(_EAGER_BARRIER, op=dist.ReduceOp.SUM)
    _reset_step_modules()


def _eager_argmax_tail():
    """End of the verify graph: torch.argmax(logits[:rows], dim=1) and its copy to pinned memory, the same
    kernel and values as the host path's torch.argmax(...).cpu().
    DSV41_VERIFY_TAIL_FAST (default on since 13.ar.616; 0 restores the torch path): a two-kernel Triton argmax with torch.argmax's exact order
    (first maximum; first NaN), same int32 ids copied to pinned memory."""
    _logits, _gpu, _host = _EAGER_ARGMAX
    if _EAGER_HEAD_IDS is not None:
        # DSV41_HEAD_ARGMAX: the target head's gather_f32/refine already wrote each row's greedy id; copy T int32 ids
        # to the pinned host buffer only (no logits reread, no _qv_argmax_part/_reduce kernels). Same ids as
        # torch.argmax of the logits (the refine winner is the argmax of the patched logits; see SPEC).
        # _EAGER_HEAD_IDS[2] = mapped: the head kernel wrote the mapped-pinned host buffer itself (rebound
        # head_refine_ids); nothing to copy or run, so no memcpy node enters the verify graph.
        if not _EAGER_HEAD_IDS[2]:
            _EAGER_HEAD_IDS[1].copy_(_EAGER_HEAD_IDS[0], non_blocking=True)
        return
    if os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1":
        global _EAGER_ARGMAX_PLAN
        _p = _EAGER_ARGMAX_PLAN
        if _p is None:
            from target_commit_gpu import ArgmaxPlan
            _p = ArgmaxPlan(_gpu.shape[0], _logits.shape[1], _gpu,
                            out_host_dev=_DIRECT_ARGMAX_DEV, direct=_DIRECT_ARGMAX)
            _EAGER_ARGMAX_PLAN = _p
        _p.launch(_logits)
        if not _DIRECT_ARGMAX:
            _host.copy_(_gpu, non_blocking=True)
        return
    torch.argmax(_logits[:_gpu.shape[0]], dim=1, out=_gpu)
    _host.copy_(_gpu, non_blocking=True)


_QD_TAIL_PLAN = None
# DSV41_VERIFY_TAIL_OVERLAP=1 (default off): the verify graph's tail qd6 kernel (layers 37..39 streams_out
# mean + FP8 quant) and the argmax tail (logits) are independent.  In the single-segment verify graph
# capture, fork qd6 onto a side stream after the last layer and join it after the argmax tail.  Same
# kernels, same inputs/outputs, bit-exact; hides the ~2.2 us qd6 kernel under the ~5.4 us argmax tail.
_VT_TAIL_OVERLAP = os.environ.get("DSV41_VERIFY_TAIL_OVERLAP", "0") == "1"


def _dev_chain_qd_tail():
    """main_hidden of layers 37-39 for every row and its act_quant, at the end of
    the verify graph. Per-row arithmetic identical to _main_x's quantization.
    DSV41_VERIFY_TAIL_FAST (default on since 13.ar.616; 0 restores the torch path): the same arithmetic in one Triton kernel."""
    global _QD_TAIL_PLAN
    if os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1":
        _p = _QD_TAIL_PLAN
        if _p is None:
            from target_commit_gpu import QDTailPlan
            _srcs = []
            for _L in (37, 38, 39):
                _w = moe[_L - 1].w
                _srcs.append(_w["streams_eg"] if "streams_eg" in _w else _w["streams_out"])
            _p = QDTailPlan(_srcs, _QD6_BUF, T, HID)
            _QD_TAIL_PLAN = _p
        _p.launch()
        return
    _parts = []
    for _L in (37, 38, 39):
        _w = moe[_L - 1].w
        _so = _w["streams_eg"] if "streams_eg" in _w else _w["streams_out"]
        _parts.append(_so.view(T, HC, HID).float().mean(dim=1).bfloat16())
    _z = torch.cat(_parts, dim=-1).float()
    _m = _z.view(_z.shape[0], _z.shape[-1] // 32, 32)
    _s = torch.exp2(torch.ceil(torch.log2(_m.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)))
    _QD6_BUF.copy_(((_m / _s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * _s).reshape(_z.shape))


def capture_graph() -> None:
    """One uncaptured pass over every segment (the warm-up a capture needs), then one graph per segment. The first
    segment's graph opens with a reset_gen: every replay then starts at launch number 1, which is what the kernel's
    start barrier (`hello >= gen`) and its exchange-set parity are relative to."""
    global _CAP, _G, _SEGS, _SX, _SR, _GRAPH_ARGMAX, _EAGER_ARGMAX_PLAN
    assert not _CAP and not _G
    _SEGS = _segments()
    if _DEV_CHAIN_ON:
        assert not _GRAPH_ARGMAX_REQUESTED, "device chain and graph argmax are separate experiments"
        global _QD6_BUF
        _QD6_BUF = torch.empty(T, 3 * HID, dtype=torch.float32, device=dev)
    if _EAGER_GRAPHS_ON:
        # DSV41_SPEC_EAGER_GRAPHS: the verify rows' argmax + host copy as the graph's last nodes
        global _EAGER_ARGMAX, _EAGER_BARRIER, _DIRECT_ARGMAX, _DIRECT_ARGMAX_DEV, _EAGER_HEAD_IDS
        _EAGER_ARGMAX_PLAN = None
        _DIRECT_ARGMAX = False
        _DIRECT_ARGMAX_DEV = 0
        _EAGER_HEAD_IDS = None
        _hid = moe[-1].w.get("head_ids") if (moe and getattr(moe[-1], "head", False)) else None
        if (os.environ.get("DSV41_HEAD_ARGMAX", "0") not in ("", "0") and _hid is not None
                and tuple(_hid.shape) == (T,) and _hid.dtype == torch.int32 and _hid.is_contiguous()
                and os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1"):
            # DSV41_HEAD_ARGMAX: the target head's gather/refine computed each row's greedy id.  When the head's
            # head_refine_ids out buffer was rebound to mapped-pinned memory (head_ids_mapped: a CPU tensor), the
            # head kernel wrote host memory directly and the verify tail has no argmax or copy node at all.
            if bool(getattr(moe[-1], "head_ids_mapped", False)) and _hid.device.type == "cpu":
                _EAGER_HEAD_IDS = (_hid, _hid, True)
                _EAGER_ARGMAX = (moe[-1].w["logits"], _hid, _hid)
            else:
                _hp = torch.zeros(T, dtype=torch.int32, pin_memory=True)
                _EAGER_HEAD_IDS = (_hid, _hp, False)
                _EAGER_ARGMAX = (moe[-1].w["logits"], _hid, _hp)
        elif os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1":
            _host32 = None
            if os.environ.get("DSV41_DIRECT_ARGMAX", "0") == "1":
                try:
                    from target_commit_gpu import alloc_mapped_pinned
                    _host32, _hdev = alloc_mapped_pinned(T, torch.int32)
                    if _host32 is not None and _hdev:
                        _host32.zero_()
                        _DIRECT_ARGMAX = True
                        _DIRECT_ARGMAX_DEV = int(_hdev)
                except Exception:
                    _host32 = None
            if _host32 is None:
                _host32 = torch.zeros(T, dtype=torch.int32, pin_memory=True)
            _EAGER_ARGMAX = (moe[-1].w["logits"], torch.empty(T, dtype=torch.int32, device=dev), _host32)
        else:
            _EAGER_ARGMAX = (moe[-1].w["logits"], torch.empty(T, dtype=torch.int64, device=dev),
                             torch.zeros(T, dtype=torch.int64, pin_memory=True))
        assert not _GRAPH_ARGMAX_REQUESTED and T in (6, 8, 16)
        if _EAGER_GRAPHS_2:
            assert len(_SEGS) == 1, "DSV41_SPEC_EAGER_GRAPHS=2 needs one verify graph"
            _EAGER_BARRIER = torch.ones(1, dtype=torch.float32, device=dev)
    if _GRAPH_ARGMAX_REQUESTED:
        if not (GRAPH and GRAPH_PDL and not (FUSE or SA_FLASHMLA or SA_MEGA_DSM or HOP_ON
                                             or MEGA_GRAPH_SLOTS or MEGA_PROJECTION_SLOTS)
                and T == _GRAPH_ARGMAX_ROWS and a.layers == 40 and moe[-1].head and len(_SEGS) == 1
                and _GEN_N > 0 and int(os.environ.get("DSV41_E2E_SPEC", "0")) > 0
                and os.environ.get("DSV41_SPEC_BATCH_ARGMAX", "0") == "1"
                and float(os.environ.get("DSV41_E2E_SPEC_TEMP", "0")) == 0
                and os.environ.get("DSV41_E2E_EXTRA_REPLAYS", "0") == "0"):
            raise ValueError("DSV41_SPEC_GRAPH_ARGMAX requires native greedy T6 verify in one graph")
        if _GRAPH_ARGMAX is not None:
            torch.cuda.synchronize(dev)  # any previous graph's DMA must be complete before release
        _logits = moe[-1].w["logits"]
        assert _logits.ndim == 2 and _logits.shape[0] == _GRAPH_ARGMAX_ROWS
        _GRAPH_ARGMAX = (_logits, torch.empty(_GRAPH_ARGMAX_ROWS, device=dev, dtype=torch.int64),
                         torch.empty(_GRAPH_ARGMAX_ROWS, pin_memory=True, dtype=torch.int64),
                         torch.cuda.Event())
    def _argmax_tail():
        _logits, _gpu, _host, _ = _GRAPH_ARGMAX
        torch.argmax(_logits, dim=1, out=_gpu)
        _host.copy_(_gpu, non_blocking=True)
    # Allocate Engram fixed scratch BEFORE cuda graph capture (never inside the graph).
    _eg_scratch(dev)
    if DERIVE_MODE == "copy":
        # the frozen values this mode replays: exactly what the host path would write for the same inputs
        torch.cuda.synchronize(dev)
        for _L in EG_LAYERS:
            if 0 < _L < a.layers:
                X_EG_STAGE[_L] = eg_next_x(moe[_L - 1], _L, dev).clone()
        torch.cuda.synchronize(dev)
    # Warmup below is an actual execution, unlike graph recording. It must
    # obey the same counter/mailbox reset contract as step().
    torch.cuda.synchronize(dev)
    if WORLD > 1:
        dist.barrier(GROUP)
    Lm.set_launch_stream()
    _reset_step_modules()
    _CAP = True
    try:
        _SX, _SR = _seg_entry(0)
        for k, (lo, hi) in enumerate(_SEGS):
            if k:
                _SX, _SR = _seg_entry(lo)
            if os.environ.get("DSV41_CAPTURE_GATE_LOG", "0") == "1":
                log("[capture-gate] segment %d warmup begin layers %d..%d" % (k, lo, hi))
            _segment(lo, hi)
        if _GRAPH_ARGMAX_REQUESTED:
            _argmax_tail()
        if _EAGER_GRAPHS_ON:
            _eager_argmax_tail()
        if _DEV_CHAIN_ON and os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1":
            _dev_chain_qd_tail()
        if os.environ.get("DSV41_CAPTURE_GATE_LOG", "0") == "1":
            log("[capture-gate] warmup enqueued; waiting for device completion")
        torch.cuda.synchronize(dev)
        _vt_ov_side = _vt_ov_fork = _vt_ov_join = None
        if (_VT_TAIL_OVERLAP and _DEV_CHAIN_ON and _EAGER_GRAPHS_ON
                and os.environ.get("DSV41_VERIFY_TAIL_FAST", "1") == "1"
                and not _GRAPH_ARGMAX_REQUESTED and len(_SEGS) == 1):
            _vt_ov_side = torch.cuda.Stream(device=dev)
            _vt_ov_fork = torch.cuda.Event()
            _vt_ov_join = torch.cuda.Event()
        _G = []
        for k, (lo, hi) in enumerate(_SEGS):
            g = torch.cuda.CUDAGraph()
            _tail = _GRAPH_ARGMAX_REQUESTED and k == len(_SEGS) - 1
            if GRAPH_PDL:
                g.register_capture_end_hook(
                    lambda graph, count=hi - lo, tail=_tail: _pdl_edges(graph, cross_layer_edges=count,
                                                                       verify_argmax=tail))
            if lo:
                _refresh_entry(lo)   # (12.62.68) outside the graph: the entry's contents, not a copy op
            with torch.cuda.graph(g):
                _SX, _SR = _seg_entry(lo)
                if k == 0 and _EAGER_GRAPHS_2:
                    _eager_verify_head()
                if k == 0 and GRAPH_RESET:
                    _reset_gen()
                _segment(lo, hi)
                if _tail:
                    _argmax_tail()
                if _vt_ov_side is not None and k == len(_SEGS) - 1:
                    # DSV41_VERIFY_TAIL_OVERLAP: qd6 on a side stream forked after the last layer,
                    # joined after the argmax tail (the argmax tail stays on the capture stream).
                    _vt_cur = torch.cuda.current_stream(dev)
                    _vt_ov_fork.record(_vt_cur)
                    _vt_ov_side.wait_event(_vt_ov_fork)
                    with torch.cuda.stream(_vt_ov_side):
                        _dev_chain_qd_tail()
                        _vt_ov_join.record(_vt_ov_side)
                    if _EAGER_GRAPHS_ON:
                        _eager_argmax_tail()
                    _vt_cur.wait_event(_vt_ov_join)
                else:
                    if _DEV_CHAIN_ON and k == len(_SEGS) - 1:
                        _dev_chain_qd_tail()
                    if _EAGER_GRAPHS_ON and k == len(_SEGS) - 1:
                        _eager_argmax_tail()
            _G.append(g)
        if _ADAPT.get("pre_ok") and _ADAPT.get("built"):
            _adapt_prepare_plans_and_capture()
    finally:
        _CAP = False
    if RANK == 0:
        if RANK == 0:
            for _L in [x for x in (0, 2) if x < len(attn)]:   # (LAYERS=2 probes: no layer 2)
                _w0 = attn[_L].w.get("window_cache")
                log("[cap] post-capture L%d wc_ptr=%s" % (_L, int(_w0.data_ptr()) if _w0 is not None else -1))
                try:
                    _sk0 = attn[_L].sk
                    _b = getattr(_sk0, "bufs", None)
                    log("[cap] L%d sk attrs=%s" % (_L, [a for a in dir(_sk0) if not a.startswith("__")][:14]))
                except Exception as _e:
                    log("[cap] L%d sk introspection failed: %s" % (_L, _e))
        if os.environ.get("DSV41_E2E_REBIND_WC_AFTER_CAP"):
            # is the compiled window_cache binding the one the harness holds? point every layer at a fresh
            # zero tensor of the same size; a replay whose logits move proves the binding is live (and the
            # in-place edits we tried should have been visible), one that does not proves it is not.
            for _la in attn:
                _wc = _la.w.get("window_cache")
                if _wc is not None:
                    _fresh = torch.zeros_like(_wc)
                    _wc.copy_(_fresh)          # keep both paths on the same content
                    _la.sk.rebind("window_cache", _fresh.data_ptr())
                    _la.w["window_cache"] = _fresh
            torch.cuda.synchronize(dev)
            log("[rebindcap] window_cache rebound to fresh zero tensors after capture")
        if os.environ.get("DSV41_E2E_ZERO_X_POSTCAP"):
            # the graph's x binding is the global x (get_binding says so). Zero it after capture and before
            # any replay: if the first replay's logits are unchanged, the graph's kernels are not reading x
            # even though the slot holds it.
            x.zero_()
            zeros_R.zero_()
            torch.cuda.synchronize(dev)
            log("[zerox] x and zeros_R zeroed after capture")
        if os.environ.get("DSV41_E2E_ZERO_POSTCAP"):
            # is the window cache read by a REPLAY? wipe it after capture and before any replay; if the
            # replay's logits are unchanged, the graph's attention is not reading this buffer.
            for _la in attn:
                _wc = _la.w.get("window_cache")
                if _wc is not None:
                    _wc.view(torch.uint8).reshape(-1).zero_()
            torch.cuda.synchronize(dev)
            log("[zeropostcap] wiped every layer's window cache after capture")
        log(f"captured {len(_G)} graphs over segments {_SEGS} ({a.layers} layers, "
            f"{sum(h - l + 1 for l, h in _SEGS)} sublayer pairs)")


def _sig():
    """Diagnosis (rank 0): a bitwise fingerprint of the chain's answer after every step.

    A replay of a captured graph must produce the same bits as the launch it replaced, and every step of this harness
    re-runs the SAME token at the SAME position, so all steps must agree with each other. Printing the first step a
    fingerprint changes names the replay count at which a captured graph stops being idempotent -- a question about
    the reset protocol (core.cuh kernel_begin's double-buffered parity), not about the arithmetic."""
    if not SIG or RANK != 0:
        return
    _SIG_IDX[0] += 1
    # every sublayer's two outputs: the first layer that changes between two steps is where the drift starts, and
    # which one of the 80 launches it is decides between "a set was not reset" and "a set was read one launch early"
    cur = {}
    for i in range(a.layers):
        for nm, lay in (("attn", attn[i]), ("moe", moe[i])):
            for t in ("x_out", "streams_out"):
                v = lay.w.get(t)
                if v is not None:
                    cur[f"{nm}{i}.{t}"] = int(v.view(torch.int32).to(torch.int64).sum())
    lay = moe[-1].w.get("logits")
    if lay is not None:
        fp = lay.detach().view(torch.int32).reshape(-1).cpu()
        _SIG_LOG.append((_SIG_IDX[0], int(fp[0]), int(fp.argmax())))
    tb = {}
    for i, (so, xo) in HOPOUT.items():      # the hop's real outputs (the static w holds placeholders on those layers)
        cur[f"hop{i}.so"] = int(so.view(torch.int32).to(torch.int64).sum())
        cur[f"hop{i}.xo"] = int(xo.view(torch.int32).to(torch.int64).sum())
        tb[f"hop{i}.so"] = so.detach()
        tb[f"hop{i}.xo"] = xo.detach()
    for _nm, _t in (("x_in", x), ("zeros_R", zeros_R)):
        cur[_nm] = int(_t.view(torch.int32).to(torch.int64).sum())
    # (FINDINGS 12.59.15) X_EG on EVERY step, not only the baseline's: it is the one value the host (or, in a
    # single-segment graph, the captured derivation) feeds an Engram layer, so whether it drifted is what separates
    # "the input was different" from "the kernel read the same input and wrote different bits". Hashed inside the
    # baseline branch it could never appear in a drift list, which is exactly when the question gets asked.
    cur["X_EG"] = int(X_EG.view(torch.int32).to(torch.int64).sum())
    # (FINDINGS 12.59.18) the hop's INPUT, i.e. the partial the layer's kernel wrote. HOPIN holds the tensor objects
    # handed to AllReduceMHC (capture-time handles to fixed device buffers), so hashing them reads the live memory and
    # separates "the producer kernel wrote something else" from "the hop read the right input and produced other bits".
    for _i, _t in HOPIN.items():
        if torch.is_tensor(_t) and _t.numel():
            cur[f"hopin{_i}"] = int(_t.view(torch.int32).to(torch.int64).sum())
    if _SIG_FIRST[0] is None:
        # do NOT restart `cur`: the baseline must include every layer's outputs (else layers past the detailed
        # range read as "new" and the SIG reports a drift that is only its own scope)
        # every tensor of the first few layers (not just the outputs): attn1 is a Reuse layer, so it reads its source
        # layer's compress_cache / compress_idx, and a drift in one of THOSE with an unchanged x_out names the kernel
        # whose side buffer is not being re-armed. X_EG is the host-written Engram input, hashed to separate "the host
        # fed a different x" from "the kernel read the same x and wrote different bits".
        for i in range(min(3, a.layers)):
            for nm, lay in (("attn", attn[i]), ("moe", moe[i])):
                for k, v in list(lay.w.items()):
                    if torch.is_tensor(v) and v.numel():
                        cur[f"{nm}{i}.{k}"] = int(v.view(torch.int32).to(torch.int64).sum()) \
                            if v.dtype != torch.uint8 else int(v.to(torch.int64).sum())
                b = lay.bufs[0] if lay.bufs else None
                for k, v in (b or {}).items():
                    if torch.is_tensor(v) and v.numel():
                        cur[f"{nm}{i}/buf.{k}"] = int(v.view(torch.int32).to(torch.int64).sum()) \
                            if v.dtype != torch.uint8 else int(v.to(torch.int64).sum())
        _SIG_FIRST[0] = cur
        _SIG_PREV[0] = cur
        if SIG_DIFF:
            _SIG_KEEP[0] = {k: v.clone() for k, v in tb.items()}
        log(f"  sig step {_SIG_IDX[0]:>2}: baseline ({len(cur)} tensors, all {a.layers} layers + layers 0-2 detail)")
        return
    bad = [k for k in cur if _SIG_FIRST[0].get(k) != cur[k]]
    tag = "" if not bad else f"  <- {len(bad)} differ: {bad[:4]}"
    log(f"  sig step {_SIG_IDX[0]:>2}: {'same' if not bad else 'drift'}{tag}")
    if _SIG_PREV[0] is not None:
        chg = [k for k in cur if _SIG_PREV[0].get(k) != cur[k]]
        log(f"    vs prev: {'same' if not chg else f'{len(chg)} differ {chg[:4]}'}")
    _SIG_PREV[0] = cur
    if SIG_SAVE:
        os.makedirs(SIG_SAVE, exist_ok=True)
        with open(os.path.join(SIG_SAVE, f"sig_{_SIG_IDX[0]:02d}.json"), "w") as _fh:
            json.dump(cur, _fh)
    if HOP_PTR and HOP is not None:
        st = HOP._stage_state.tolist()
        sent = int((HOP._mailbox.view(torch.int16) == -32768).sum())
        if len(HOPOUT) <= 8:
            desc = []
            for i, (so, xo) in HOPOUT.items():
                xi = HOPIN.get(i)
                desc.append(f"hop{i} x={xi.data_ptr():#x} so={so.data_ptr():#x} xo={xo.data_ptr():#x}")
            log(f"    ptr stage {st} sentinels {sent}/{HOP._mailbox.numel()} " + " | ".join(desc))
        if _SIG_IDX[0] == 2:
            def _groups(d, f):
                g = {}
                for i, t in d.items():
                    g.setdefault(f(t), []).append(i)
                return {p: ls for p, ls in g.items() if len(ls) > 1}
            xg = _groups(HOPIN, lambda t: t.data_ptr())
            sog = _groups({i: v[0] for i, v in HOPOUT.items()}, lambda t: t.data_ptr())
            xog = _groups({i: v[1] for i, v in HOPOUT.items()}, lambda t: t.data_ptr())
            log(f"    alias stage {st} sent {sent} x {xg} so {sog} xo {xog}")
    if SIG_DIFF and bad and _SIG_IDX[0] <= 4:
        for k in bad:
            ref = (_SIG_KEEP[0] or {}).get(k)
            now = tb.get(k)
            if ref is None or now is None:
                continue
            d = (now.float() - ref.float()).abs().flatten()
            nz = int((d != 0).sum())
            if not nz:
                continue
            idx = torch.nonzero(d).flatten()[:8].tolist()
            rel = d / (ref.float().abs().flatten() + 1e-6)
            log(f"    diff {k}: nz {nz}/{d.numel()} max {float(d.max()):.3e} "
                f"relmax {float(rel.max()):.3e} first {idx}")


_SIG_LOG = []
_SIG_FIRST = [None]
SIG_DIFF = os.environ.get("DSV41_E2E_SIG_DIFF", "0") != "0"
SIG_SAVE = os.environ.get("DSV41_E2E_SIG_SAVE", "")   # a dir: every step's fingerprint as JSON (eager vs graph)
_SIG_KEEP = [None]
_SIG_PREV = [None]
_SIG_IDX = [0]
HOPOUT = {}
HOPOUT_A = {}
# (12.62.68) A segment's entry buffers for a NON-Engram cut, one pair per cut layer: stable, never rotated.
# HOPOUT's tensors are AllReduceMHC._obuf slots keyed by x.data_ptr() (all_reduce_mhc.py _obuf), and the hop's
# mailbox rotates over 3 generations, so a graph that BINDS one of those pointers as a segment entry reads a
# different generation every 3 replays. Measured with DSV41_E2E_SIG_DIFF: hop1.so/hop1.xo drift at replay 3,
# hop2 at 5, hop3 at 8 -- one layer further every 3 steps, which is the generation count. Filling these on the
# host at the boundary (_refresh_entry, after the segment's synchronize) gives the graph a pointer whose
# meaning does not move.
_SEG_ENTRY = {}
_HOP_SNAP = {}      # per layer, the hop's (streams_out, x_out) tensors (the SIG's real per-layer state)
HOPIN = {}       # per layer, the hop's x (the TP partial it publishes)


def step():
    if _MOE_READY_SEND and not torch.cuda.is_current_stream_capturing():
        _stream = torch.cuda.current_stream().cuda_stream
        if globals().setdefault("_MOE_READY_LAUNCH_STREAM", _stream) != _stream:
            raise RuntimeError("MoE ready-send forbids graph replays on overlapping streams")
    _STEP_NO[0] += 1
    # (13.ar.18) DIAGNOSIS: DSV41_E2E_STEP_GEN_PIN keeps the generation constant, so the step's device state no
    # longer advances; the question it answers is whether the step alternation is carried by the generation at all.
    if _eager3_take("_EAGER3_GEN_DONE"):   # DSV41_SPEC_EAGER_GRAPHS=3: the loop put both on the stream ahead
        pass
    else:
        if os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0":
            STEP_GEN.add_(1)   # (12.59.6) every rank the same value: the 3-generation kv reads gen % 3
        if STEP_GEN_OFF is not None:   # (12.59.10) the gate's index, deliberately off: the sentinel's negative control
            STEP_GEN_OFF.copy_(STEP_GEN).add_(GATE_GEN_OFF)
    """One decode step: the layers' launches in order (the last MoE's kernel also runs the head), as 3 graph replays
    joined by the 2 host-side Engram derivations."""
    global _SX, _SR
    if CLR_IDX:                              # diagnosis: the Reuse layers' top-k back to the pre-producer value
        done = set()
        for sa in attn:
            t = sa.w.get("compress_idx")
            if t is not None and t.data_ptr() not in done:
                done.add(t.data_ptr())
                t.fill_(-1)
    if DEBUG:
        print(f"[e2e] rank {RANK} entering the step: rows {T}, positions {int(p[0])}", flush=True)
    if _GEN_PENDING[0]:
        _advance_pos()
    elif _POS_ADV and TABLES is not None:
        # (rebuild 2026-12-09) one token further: the device positions the kernels read, and the window
        # table they address the ring with. The HP path copies _HP_TAB_PIN every step anyway, so the new
        # rows ride that copy; without the HP path window_tables(TABLES) below recomputes from positions.
        _POS_CUR[0] += 1
        positions.add_(1)
        if _HP_TAB_PIN is not None:
            _w = _W_TAB
            _p0 = _POS_CUR[0]
            _loc = [t * _w + (_p0 % _w) for t in range(T)]
            _rows = [t * _w + ((_p0 - j) % _w) for t in range(T) for j in range(_w)]
            _HP_TAB_PIN.copy_(torch.tensor(_loc + _rows, dtype=torch.int32))
    if RANK == 0 and os.environ.get("DSV41_E2E_BUF_PROBE"):
        for _L in (0, 2):
            _b = attn[_L].bufs[0] if attn[_L].bufs else {}
            _wl = _b.get("window_loc") if hasattr(_b, "get") else None
            _wr = _b.get("window_rows") if hasattr(_b, "get") else None
            log("[bufkeys] attn%d: %s" % (_L, sorted(_b.keys())))
            _inf = attn[_L].info
            if isinstance(_inf, dict):
                log("[info] attn%d keys=%s" % (_L, sorted(_inf.keys())))
                _a = _inf.get("args")
                if _a:
                    _win = {k: v for k, v in _a.items() if "window" in str(v) or "pos" in str(v)}
                    log("[info] attn%d slot args (window/pos): %s" % (_L, _win))
                    log("[info] attn%d n args=%d" % (_L, len(_a)))
            log("[buf] attn%d keys=%d wl_ptr=%s tables_wl_ptr=%s same=%s wrows_same=%s"
                % (_L, len(_b), int(_wl.data_ptr()) if _wl is not None else -1,
                   int(TABLES["window_loc"].data_ptr()) if TABLES else -1,
                   (_wl is not None and TABLES is not None
                    and int(_wl.data_ptr()) == int(TABLES["window_loc"].data_ptr())),
                   (_wr is not None and TABLES is not None
                    and int(_wr.data_ptr()) == int(TABLES["window_rows"].data_ptr()))))
    _fpos = os.environ.get("DSV41_E2E_FORCE_POS")
    if _fpos:
        # diagnostic: if the kernel reads our positions tensor, the KV row becomes this value % W.
        positions.fill_(int(_fpos))
    _floc = os.environ.get("DSV41_E2E_FORCE_LOC")
    if _floc and TABLES is not None:
        # diagnostic: pin window_loc to a distinctive row. If the KV write follows it, the kernels
        # read our tensor; if the write stays at row 0, they do not.
        TABLES["window_loc"].fill_(int(_floc))
    if TABLES is not None:                   # once for the step: every attention layer reads these
        if globals().get("_SPEC_GPU_TABLES_ACTIVE", False):
            pass  # Verify metadata kernel already filled the exact bounddeviceviews.
        elif _HP_TAB_BUF is not None:          # (13.ar.163) arm: ONE async H2D copy instead of the device derivation
            _HP_TAB_BUF.copy_(_HP_TAB_PIN, non_blocking=True)
        else:
            Lm.attn_demo.window_tables(TABLES)
        # The DSA layers bound their compressed attention by compress_lengths = (positions+1)//ratio, a
        # pure function of the position. The harness computed it once at load (and per step only under
        # DSM), which is correct for a replayed single step but stale the moment the position moves:
        # a decode loop then attends to the same block count forever. Recompute it whenever the step
        # advances (DSM, POS_ADVANCE, or the generation loop).
        if SA_MEGA_DSM or _POS_ADV or _GEN_PENDING[0]:
            for sa in attn:
                Lm.attn_demo.compress_lengths(sa.w, sa.ratio)
    # The generation loop writes the step's state on the caller's stream (positions, the window table's
    # pinned copy, x) and then replays the graph on the LAUNCH stream: without an ordering the replay
    # can read the previous step's positions and window rows, which is exactly a frozen decode loop.
    if (_POS_ADV or _GEN_PENDING[0] or _GEN_N > 0) and not globals().get("_EAGER3_RESET_DONE"):
        # DSV41_SPEC_EAGER_GRAPHS=3: nothing of this step was enqueued here (the loop put the bump and the
        # reset on this stream ahead), so the drain would only wait for the reset fill
        torch.cuda.synchronize(dev)
    # DSV41_SPEC_EAGER_GRAPHS=2: with a graph to replay, the barrier and the reset are its first nodes
    # (_eager_verify_head); without one (the eager step) they run here as before.
    _eager_head_in_graph = _EAGER_GRAPHS_2 and bool(_G)
    if (os.environ.get("DSV41_E2E_STEP_BARRIER") and WORLD > 1 and not _eager_head_in_graph
            and not _eager3_take("_EAGER3_DRAFT_RDV_DONE")):   # DSV41_SPEC_EAGER_GRAPHS=3: its device-ordered stand-in was queued
        # (rebuild 2026-12-10) the ranks must enter the step together. full_decode.py's header says it plainly:
        # with one process a rank and launch_stream, "nothing on the host lines the ranks up, so a rank can be at
        # launch n+1 while a peer is still at n. sum_store then writes exchange set ..." -- and the exchange
        # protocol is what carries the attention output / residual between ranks. The device sync below orders one
        # rank's own streams only; this orders the ranks.
        dist.barrier()
    Lm.set_launch_stream()                   # (all 80 launches are on this step's stream: cached, see _launch)
    if not _eager_head_in_graph and not _eager3_take("_EAGER3_RESET_DONE"):   # DSV41_SPEC_EAGER_GRAPHS=3: already on the stream
        _reset_step_modules()
    _vev_now = globals().get("_vev")
    if _vev_now and "mid" in _vev_now:
        _vev_now["mid"].record()
    if DRIFT_US is not None and RANK == DRIFT_US[0]:   # (12.59.10) this rank starts its step late: the drift injection
        torch.cuda._sleep(int(DRIFT_US[1] * 1e-6 * _DRIFT_CLK))
    if HOP_ON and HOP is not None and HOP_RESET:
        # (12.59.7) DIAGNOSIS ONLY, and it deadlocks: the ring advances itself -- the publisher reads stage_state[0]
        # (NEXT_STAGE), writes generation `stage`, then sets stage_state[1] = stage; the consumer polls
        # stage_state[1] and re-arms the generation it read. Forcing both words back to 0 and wiping all three
        # generations every step is not a re-arm, it is a protocol reset in the middle of one: a rank that is still
        # polling generation g in step n has its fragments overwritten with sentinels by a rank that already entered
        # step n + 1, so it never sees them, never finishes, never publishes its own contribution, and every rank
        # ends up spinning. Measured (8 ranks, 1 layer, --pdl 1, GATE_LAUNCH=0): step 1 clean, step 2 hangs
        # in the hop with all SMs idle, 7 ranks exit on the watchdog, 1 spins at 100%. The ring needs no per-step
        # host op: 3 generations tolerate a drift of 2 steps, which is the whole point of it.
        HOP._stage_state.zero_()
        HOP._mailbox.view(torch.int16).fill_(-32768)
        if HOP_SYNC:                         # diagnosis: is the re-arm ordered before the replay?
            torch.cuda.synchronize(dev)
    # (13.ar.18) DIAGNOSIS: DSV41_E2E_HEAD_SYNC drains the step's one host-side op (the generation bump) before the
    # graph is launched, so the replay's head (reset_gen) cannot race a kernel still in flight from the host stream.
    # The question it answers is whether the step alternation comes from the step boundary's ordering.
    if os.environ.get("DSV41_E2E_HEAD_SYNC", "0") != "0":
        torch.cuda.synchronize(dev)
    if _G:
        # (13.ar.21) PIN_GEN: zero the per-SM launch number before the replay, so every step runs the graph on the
        # same side of the parity it indexes its double-buffered state with. Measured, that parity is worth 760 us a
        # replay (even 2888-2934, odd 3640-3668), and a step is one replay, so a step pinned to the even side is the
        # whole alternation removed. It is a stream op in front of the replay, i.e. outside the timed interval.
        if os.environ.get("DSV41_E2E_PIN_GEN", "0") != "0":
            # the value written is one less than the launch number the replay will run with, so PIN_GEN=1 makes the
            # replay run on gen 2 (even), the fast side. The sync is not optional: the fill is on the caller's stream
            # and the replay is on the graph's captured one, and unordered the fill lands on either side of it
            # (measured: without it the pin alternated anyway).
            attn[0].sk.zero_gen_sm(torch.cuda.current_stream().cuda_stream,
                                   int(os.environ.get("DSV41_E2E_PIN_GEN", "0")) - 1)
            torch.cuda.synchronize(dev)
        # (13.ar.19) DIAGNOSIS: a step is exactly one cudaGraphLaunch, so a step-index period and a launch-count
        # period are the same thing here. DSV41_E2E_EXTRA_REPLAYS replays the graph again with each replay timed
        # separately: a pair that differs is a property of the launch sequence, not of the step boundary.
        _xf = os.environ.get("DSV41_E2E_EXTRA_REPLAYS", "0") != "0"
        _fe0, _fe1 = torch.cuda.Event(True), torch.cuda.Event(True)
        _gen0 = None
        if _xf:
            _fe0.record()
            if RANK == 0 and os.environ.get("DSV41_E2E_READ_GEN", "0") != "0":
                attn[0].sk.wait()
                _gen0 = attn[0].sk.read_gen()
                log(f"  gen before replay: {_gen0}")
        for k, (lo, hi) in enumerate(_SEGS):
            if lo:
                # The break itself: a host synchronize is what a captured graph cannot contain, and it is the
                # variable under test (FINDINGS 12.59.18). (12.59.18) only an Engram layer's entry needs the
                # re-derivation; a plain cut takes its entry from the previous hop's fixed buffers.
                torch.cuda.synchronize(dev)
                if (not EG_ASYNC) and EG_ON and lo in EG_LAYERS and not EG_X_ON:
                    eg_next_x_batch_into(X_EG, moe[lo - 1], lo, dev)
                    # (12.62.67) R'' too, exactly as the eager path below does. _seg_entry bound R_EG's POINTER into
                    # the graph, so replaying without this refreshes x and leaves R'' at its CAPTURE-TIME contents:
                    # the Engram layer then mixes the wrong residual, and the answer drifts with the number of
                    # replays (measured: EG_ASYNC=0, 40 layers, REPS=1 -> the correct value, REPS=8 -> two different
                    # wrong ones across runs). The eager path never had this because it re-copies R_EG per layer.
                    R_EG.copy_(moe[lo - 1].w["streams_eg"].view(T, HC, HID))
                _refresh_entry(lo)       # (12.62.68) the non-Engram cut's stable pair, from this segment's result
            _G[k].replay()
        _gr = None
        if _xf:
            _fe1.record()
            torch.cuda.synchronize(dev)
            if RANK == 0 and _gen0 is not None:
                _gr = attn[0].sk.read_gen()
                log(f"  gen after replay: {_gr} (delta {_gr - _gen0})")
            # (13.ar.26) DSV41_E2E_PIN_EACH: re-pin the launch number before every replay, so dbuf_par (and egen)
            # is the SAME on every replay. The only difference between two back-to-back replays is which set of the
            # double buffer they use; with the parity held constant that difference is gone. Timing only: a set that
            # is never re-reset does not carry the right accumulators, so correctness is expected to fail here.
            _pin_each = int(os.environ.get("DSV41_E2E_PIN_EACH", "0"))
            for _r in range(int(os.environ.get("DSV41_E2E_EXTRA_REPLAYS", "0"))):
                if _pin_each:
                    attn[0].sk.zero_gen_sm(torch.cuda.current_stream().cuda_stream, _pin_each - 1)
                    torch.cuda.synchronize(dev)
                # (13.ar.46) --flush-l2-mb only flushed inside the timed loop, so the extra-replay probe this
                # section reads was always measured with a warm L2: every "L2 residency does not explain it" reading
                # taken here was taken without the flush. Flush here too, before the replay's event, so a replay that
                # starts cold can be compared with one that starts warm.
                if a.flush_l2_mb > 0:
                    torch.empty(a.flush_l2_mb << 20, dtype=torch.uint8, device=dev).zero_()
                _pe0, _pe1 = torch.cuda.Event(True), torch.cuda.Event(True)
                _pe0.record()
                for k in range(len(_G)):
                    _G[k].replay()
                _pe1.record()
                torch.cuda.synchronize(dev)
                # (13.ar.25) DSV41_E2E_REPLAY_SPAN: split each replay into its prologue and its task phase, using the
                # stamps the kernel already writes (STAMP_START at the SM's first instruction, g.start_barrier after
                # the reset loop and the cross-rank barrier, STAMP_END at the last task). Layer 0 is the first launch
                # of the replay, so it carries the alternation. entry->barrier is the prologue, barrier->end the work.
                _sp = int(os.environ.get("DSV41_E2E_REPLAY_SPAN", "0"))
                if RANK == 0 and _sp:
                    # (13.ar.27) _sp == 1: layer 0 only (prologue vs task phase). _sp == 2: every launch, as one
                    # compact row of (name, entry->end) so a fast replay and a slow replay can be diffed layer by
                    # layer. The span is entry->end on GPU 0: both stamps are globaltimer on that one GPU, so no
                    # cross-rank basis is needed.
                    import numpy as _np2
                    from mirage.mpk.static_harness import Harness as _H2
                    _launches = ([(f"a{i}", attn[i].sk) for i in range(a.layers)] +
                                 [(f"m{i}", moe[i].sk) for i in range(a.layers)])
                    if _sp == 1:
                        _launches = _launches[:1]
                    _parts = []
                    _tot = 0.0
                    for _nm2, _sk2 in _launches:
                        _ld = _sk2.layout()
                        _st = _H2(_sk2)._array(0, "stamps", _np2.int64).reshape(_ld["num_sms"], _ld["num_stamps"])
                        _e = int(_st[:, _ld["stamp_start"]].min())
                        _b = int(_H2(_sk2)._array(0, "start_barrier", _np2.int64)[0])
                        _x = int(_st[:, _ld["stamp_end"]].max())
                        _parts.append((_nm2, (_x - _e) / 1e3, (_b - _e) / 1e3))
                        _tot += (_x - _e) / 1e3
                    if _sp == 1:
                        _nm2, _ee, _eb = _parts[0]
                        log(f"    span entry->bar {_eb:.1f} us  bar->end {_ee - _eb:.1f} us  entry->end {_ee:.1f} us")
                    else:
                        # (13.ar.30) the gap in front of each launch: previous end -> this entry, from the absolute
                        # stamps. A boundary with the Engram torch chain between the two megakernels (EG_LAYERS: the
                        # chain sits after moe[L-1] and before attn[L]) shows it as a gap, a plain boundary does not.
                        _abs, _ret, _str, _ends_by, _pro = [], [], [], {}, []
                        for _nm2, _sk2 in _launches:
                            _ld = _sk2.layout()
                            _st = _H2(_sk2)._array(0, "stamps", _np2.int64).reshape(_ld["num_sms"], _ld["num_stamps"])
                            _abs.append((int(_st[:, _ld["stamp_start"]].min()), int(_st[:, _ld["stamp_end"]].max())))
                            # (13.ar.44) how far apart in time this launch's CTAs retire: with one CTA per SM the
                            # next launch's CTA can only land once the CTA on that SM has retired, so this window
                            # bounds the overlap the boundary in front of this launch can get. Also the same spread
                            # on first instruction, which is the window CTAs land in.
                            _ret.append((int(_st[:, _ld["stamp_end"]].max()) - int(_st[:, _ld["stamp_end"]].min())) / 1e3)
                            # (13.ar.45) the head launch's whole retirement distribution, which the spread alone cannot
                            # describe: a smooth ramp and two groups of equal size have the same max - min.
                            if _nm2 in ("a0", "m0"):
                                _ends_by[_nm2] = _st[:, _ld["stamp_end"]].astype(_np2.int64)
                            _str.append((int(_st[:, _ld["stamp_start"]].max()) - int(_st[:, _ld["stamp_start"]].min())) / 1e3)
                            # (13.ar.45) TASK0 is the first task after the reset loop and the cross-rank start_barrier,
                            # so (TASK0 - START) is this launch's prologue including that barrier, per SM. Its spread
                            # says whether the branch's difference is a wait in front of the work.
                            # (13.ar.45) only SMs that actually ran a task write TASK0 (a CTA with no entry returns
                            # before the stamp), so both the spread and the mean are taken over the non-zero ones:
                            # including the zeros made max - min enormous and the mean meaningless.
                            _t0 = _st[:, _ld["stamp_task0"]].astype(_np2.int64)
                            _s0 = _st[:, _ld["stamp_start"]].astype(_np2.int64)
                            _m = _t0 > 0
                            _dly = (_t0[_m] - _s0[_m]) / 1e3 if _m.any() else _np2.zeros(1)
                            _pro.append(((int(_dly.max()) - float(_dly.min())) if len(_dly) > 1 else 0.0,
                                         float(_dly.mean()), float(_dly.max()), float(_dly.min())))
                        # (13.ar.43) A boundary gap only means anything between launches that actually ran next to
                        # each other, so order by the absolute entry stamp rather than by the node's position in the
                        # list (which is 40 attention nodes then 40 MoE nodes, so a1 - a0 spans a whole m0 and the
                        # probe reported a per-layer number as if it were a boundary). 13.ar.27-30's gaps were read
                        # off that ordering.
                        _ord = sorted(range(len(_abs)), key=lambda _i: _abs[_i][0])
                        _names2 = [_launches[_i][0] for _i in _ord]
                        _span2 = [(_abs[_i][1] - _abs[_i][0]) / 1e3 for _i in _ord]
                        _gap2 = [(_abs[_ord[i]][0] - _abs[_ord[i - 1]][1]) / 1e3 for i in range(1, len(_ord))]
                        _floor = (_abs[_ord[-1]][1] - _abs[_ord[0]][0]) / 1e3
                        log(f"    serial floor {_floor:.1f} us = span sum {sum(_span2):.1f} + gaps {sum(_gap2):.1f}"
                            f"  (gap mean {sum(_gap2) / max(len(_gap2), 1):.2f}, max {max(_gap2) if _gap2 else 0:.2f})")
                        # (13.ar.43) a gap is negative when the launch started before the previous one ended, so the
                        # distribution (not its extremes) is what tells a uniform loss of overlap from a few stalls.
                        _gs = sorted(_gap2)
                        _gq = lambda _p: _gs[min(len(_gs) - 1, int(_p * len(_gs)))]
                        log(f"    overlap per boundary: min {_gs[0]:.1f} p10 {_gq(0.1):.1f} "
                            f"p50 {_gq(0.5):.1f} p90 {_gq(0.9):.1f} max {_gs[-1]:.1f} us"
                            f"  ({sum(1 for _g in _gs if _g >= 0)} of {len(_gs)} boundaries do not overlap)")
                        log("    spans " + " ".join(f"{_n2}={_ee:.0f}" for _n2, _ee in zip(_names2, _span2)))
                        # (13.ar.48) the 80 launches' retirement spreads in execution order. Two things this can show
                        # that the totals cannot: whether the excess alternates launch by launch, and whether it drifts
                        # along the chain (which would point at state that accumulates) rather than being periodic.
                        log("    retspread " + " ".join(f"{_ret[_i]:.0f}" for _i in _ord))
                        log("    landspread " + " ".join(f"{_str[_i]:.0f}" for _i in _ord))
                        _rr = [_ret[_i] for _i in _ord]
                        _ss = [_str[_i] for _i in _ord]
                        _rq = lambda _v, _p: sorted(_v)[min(len(_v) - 1, int(_p * len(_v)))]
                        log(f"    retirement spread: p10 {_rq(_rr, .1):.1f} p50 {_rq(_rr, .5):.1f} "
                            f"p90 {_rq(_rr, .9):.1f} mean {sum(_rr) / len(_rr):.1f} us"
                            f"  | landing spread p50 {_rq(_ss, .5):.1f} mean {sum(_ss) / len(_ss):.1f} us")
                        # (13.ar.44) the head of the chain: attn0 has no predecessor, so its landing spread is the
                        # dispatch rate itself rather than what the previous kernel left behind. If the alternation
                        # is already visible there, it is a per-replay global state; if not, it is generated inside
                        # the chain.
                        log("    head " + " ".join(
                            f"{_names2[_i]}:land={_ss[_i]:.1f}/ret={_rr[_i]:.1f}"
                            for _i in range(min(4, len(_names2)))))
                        _pp = [_pro[_i] for _i in _ord]
                        log(f"    prologue (START->first task, per SM): spread p50 {_rq([_x[0] for _x in _pp], .5):.1f}"
                            f" mean p50 {_rq([_x[1] for _x in _pp], .5):.1f}"
                            f" max p50 {_rq([_x[2] for _x in _pp], .5):.1f} us")
                        log("    prologue a0/m0/a1/m1: " + " ".join(
                            f"{_names2[_i]}:spr={_pp[_i][0]:.1f}/mean={_pp[_i][1]:.1f}/max={_pp[_i][2]:.1f}"
                            for _i in range(min(4, len(_pp)))))
                        for _hn in ("a0", "m0"):
                            _ev = _ends_by.get(_hn)
                            if _ev is None:
                                continue
                            _d = (_ev - _ev.min()) / 1e3
                            _nb = 16
                            _w = max(float(_d.max()) / _nb, 0.5)
                            _cnt = [int(((_d >= _i * _w) & (_d < (_i + 1) * _w)).sum()) for _i in range(_nb)]
                            log(f"    {_hn} retire hist (2us~{_w:.1f}us buckets): " + " ".join(str(_c) for _c in _cnt))
                    # (13.ar.34) the Engram boundary's own breakdown, from CUPTI-free wall stamps on the stream: time
                    # moe[i-1] until the fused kernel starts, the fused kernel itself, and it until attn[i] starts.
                    if os.environ.get("DSV41_E2E_EG_DIVIDE", "0") != "0" and RANK == 0:
                        for _L in EG_LAYERS:
                            if not (0 < _L < a.layers):
                                continue
                            _k = torch.cuda.Event(True)
                            _k.record()
                            torch.cuda.synchronize()
                            _e = []
                            for _ in range(3):
                                _p = torch.cuda.Event(True)
                                _p.record()
                                eg_next_x_into(X_EG[0], moe[_L - 1], _L, dev)
                                _q = torch.cuda.Event(True)
                                _q.record()
                                torch.cuda.synchronize()
                                _e.append(_p.elapsed_time(_q) * 1e3)
                            log(f"    eg-divide L{_L}: fused kernel alone {min(_e):.2f} us (of 3)")
                # (13.ar.47) every rank's own replay time, because the 8 ranks are tied together by the start barrier:
                # if they alternate in opposite phase, the 2-cycle is a convoy on that barrier rather than a state on
                # any one GPU, which is why pinning the per-GPU state (gen parity, L2, clocks) left it in place.
                print(f"[rk] {RANK} {_r + 1} {_pe0.elapsed_time(_pe1) * 1e3:.1f}", flush=True)
                _ga = None
                if RANK == 0 and _gen0 is not None:
                    _ga = attn[0].sk.read_gen()
                if RANK == 0:
                    # the counter was advanced by the launch that ran INSIDE this interval, so the parity printed
                    # here is the one this interval executed with
                    _first = _fe0.elapsed_time(_fe1) * 1e3 if _r == 0 else None
                    _msg = f"  extra replay {_r + 1}: {_pe0.elapsed_time(_pe1) * 1e3:.1f} us"
                    if _ga is not None:
                        _msg += f" (gen {_ga}, parity {_ga & 1})"
                        _gen0 = _ga
                    if _first is not None:
                        _gt = "" if _gr is None else f" (gen {_gr}, parity {_gr & 1})"
                        _msg = f"  step replay: {_first:.1f} us" + _gt + _msg
                    log(_msg)
        return
    _SX, _SR = _seg_entry(0)
    for i in range(a.layers):
        if EG_ON and i in EG_LAYERS:
            if EG_X_ON or EG_NX_INK:
                # Same boundary as _segment(): in-kernel NX produced ALL T rows.
                # The old eager path ignored NX and overwrote only X_EG[0],
                # leaving verify rows 1..T-1 zero before L1/L14 attention.
                pass
            else:
                if not EG_ASYNC:
                    torch.cuda.synchronize(dev)
                eg_next_x_batch_into(X_EG, moe[i - 1], i, dev)
            _SX = moe[i - 1].w["x_out"] if EG_NX_INK else X_EG
            if EG_X_ON:
                _SR = moe[i - 1].w["streams_eg"].view(T, HC, HID)
            elif RBIND:
                # (13.ar.34) DSV41_EG_RBIND: bind R' where the MoE already wrote it instead of copying it into
                # R_EG. streams_eg is a static buffer of the producing layer, so its address is fixed for the
                # graph -- the copy exists only because 12.59.20 could not bind the view while the derive chain
                # was captured. With the derive now one kernel (13.ar.32) there is nothing left to alias, and
                # this removes one memcpy node and its two synchronous edges from every Engram boundary.
                _SR = moe[i - 1].w["streams_eg"].view(T, HC, HID)
            else:
                R_EG.copy_(moe[i - 1].w["streams_eg"].view(T, HC, HID))
                _SR = R_EG
            if os.environ.get("DSV41_E2E_EG_RCHECK", "0") != "0" and RANK == 0:
                torch.cuda.synchronize(dev)
                _so = HOPOUT.get(i - 1, (None, None))[0]
                _eg = moe[i - 1].w["streams_eg"]
                def _fp(t):
                    return int(t.view(torch.int32).to(torch.int64).sum()) if t is not None else None
                log(f"[eg-rcheck] L{i} hop.so ptr={None if _so is None else _so.data_ptr()} fp={_fp(_so)} "
                    f"streams_eg ptr={_eg.data_ptr()} fp={_fp(_eg)} same_ptr={(_so is not None and _so.data_ptr()==_eg.data_ptr())} "
                    f"same_fp={_fp(_so)==_fp(_eg)}")
        _sublayer(i)


def _dsect():
    """(13.ar.351) DETERMINISM FIRST: the draft path s launches are drained after each one. Greedy drafts must be
    reproducible; measured drafts differed across identical runs (a race). DSV41_E2E_DRAFT_SYNC=0 removes this."""
    if os.environ.get("DSV41_E2E_DRAFT_SYNC", "1") != "0":
        torch.cuda.synchronize()


def _draft_reset(mod):
    """(13.ar.344) THE PER-LAUNCH RESET the main chain s step() does for every module. The serving build resets
    only 3 of its buffers in-kernel; the rest are the caller s (13.ar.242/248). Without this, a draft module s
    second launch reuses the first launch s counters/scratch: measured via the KV (non-rope columns frozen at
    the seed s main_x even with x scaled 100x)."""
    if getattr(mod, "sk", None) is not None:
        # All mailbox generations must be sentinel-filled as well: this build
        # has no reader REARM, so mode2 permits stale finite slots after wrap.
        # Every rank drains reset before rendezvous; no publisher can race a peer reset.
        _draft_reset_mode = int(os.environ.get("DSV41_DRAFT_RESET_MODE", "0"))
        mod.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, _draft_reset_mode)
        # (13.ar.351) DRAIN the reset before lining the ranks up: a bare host barrier lets a rank s next launch
        # race a peer s reset through the exchange, which makes the draft s cross-rank sum timing-dependent
        # (measured: identical greedy runs produced different drafts even with per-launch device syncs).
        torch.cuda.synchronize()
        if WORLD > 1:
            dist.barrier()


def _sync():
    """The ranks back in lockstep. A static layer's sum_store collects every rank's part through the exchange regions,
    so all ranks must run the same kernel: their streams are independent, so without this they drift apart.

    DEPRECATED (FINDINGS_correctness.md 12.59, 2026-11-29): the barrier route is abolished on the hop chain. The
    cross-rank reduction is the 3-generation Lamport mailbox (AllReduceMHC): sum_store writes a LOCAL_ONLY partial and
    the hop publishes/polls it. Nothing below should be enabled for a hop run; it stays as the diagnostic/fallback
    path of the pre-hop builds."""
    # torch.cuda.synchronize() waits for THIS process's GPU only: it leaves the ranks free to be at different
    # launches, and sum_store then writes exchange set (n+1)%2 while a peer polls set n%2 (hc_post_combine's 4
    # CTAs never end). The barrier is what launch_func does host-side for a one-process run.
    # With mailbox-driven in-kernel ordering (before resets), the host
    # round trip is only paid when the build has no kernel barrier -- the timed path stays pure otherwise.
    if FULL_SYNC:
        # The decisive variant for a reuse layer: its compress_idx is the SOURCE layer's indexer_topk output, written
        # by the launch before it. A host barrier does not wait for the GPU, so the next launch can read that buffer
        # mid-write; this waits for the kernel to be DONE, then lines the ranks up. (Paid per sublayer: not the
        # timed path.)
        torch.cuda.synchronize()
        dist.barrier()
        return
    if NOSYNC or not FORCE_BAR:
        return
    dist.barrier()


def _wait(layer, tag: str, timeout: float = None):
    """DEBUG: a watchdog over the layer's launch. A thread dumps the spinning kernel's counters and ends the process
    when the launch outlives `timeout` (sk.done() is useless here: its event belongs to launch_func, not
    launch_stream, so it says done at once). DSV41_E2E_ASYNC=1 skips the host synchronize, so the watchdog times the
    launches exactly as the fast path queues them."""
    if not DEBUG:
        return
    import os as _os
    import threading
    timeout = timeout if timeout is not None else float(_os.environ.get("DSV41_E2E_TIMEOUT", "60"))
    fired = []
    t0 = time.monotonic()

    def watchdog():
        while not fired and time.monotonic() - t0 < timeout:
            time.sleep(0.1)
        if not fired:
            log(f"  HUNG at {tag} (>{timeout:g}s)")
            _progress(layer, tag)
            time.sleep(45)          # the other ranks' watchdogs fire a little later: give them their dump first
            _progress(layer, tag + "+45s")   # a second sample: a count that creeps is slowness, a frozen one a deadlock
            time.sleep(30)
            _os._exit(3)

    th = threading.Thread(target=watchdog, daemon=True)
    th.start()
    if _os.environ.get("DSV41_E2E_ASYNC", "0") == "0":
        torch.cuda.synchronize()
    fired.append(1)
    if _os.environ.get("DSV41_E2E_ASYNC", "0") == "0":
        wl = getattr(layer, "sm", layer).w      # (a fused layer's own w is prefixed: its MoE's is the same dict the
        xo = wl.get("x_out")                    #  two-kernel path reads here)
        so = wl.get("streams_out")
        log(f"  ok {tag}: x_out norm {xo.float().norm():.4g} rms {xo.float().square().mean().sqrt():.4g}"
            + (f", streams_out rms {so.float().square().mean().sqrt():.4g}" if so is not None else ""))


if PTRS:                                      # diagnosis: two names on one address would explain a 0xFF write into a
    for li, lay in enumerate(attn):           # buffer nothing resets (o_q: reset -1, by_reader 0)
        seen = {}
        for sd in (lay.bufs or []):
            for nm, t in (sd or {}).items():
                if not torch.is_tensor(t) or t.numel() == 0:
                    continue
                p = t.data_ptr()
                alias = seen.get(p)
                seen[p] = nm
                log(f"  L{li} attn {nm:20s} 0x{p:x} {t.numel() * t.element_size():7d}B"
                    + (f"  ALIASES {alias}" if alias else ""))

if HOP_ON:
    assert not FUSE, "DSV41_E2E_HOP needs DSV41_E2E_FUSE=0 (the two-kernel chain)"
    import sys as _sys
    _sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
    from sgl_nvidia_mega.deepseek_v41.sm103.all_reduce_mhc import AllReduceMHC
    _cfg = json.load(open(os.path.join(a.checkpoint, "config.json")))["text_config"]
    HOP = AllReduceMHC(hidden_size=HID, hc_mult=HC, max_num_tokens=T,
                       top_k=int(_cfg["num_experts_per_tok"]), device=dev, group=GROUP)
    HOP_EPS = float(_cfg["rms_norm_eps"])
    log(f"[hop] AllReduceMHC built: hidden {HID} hc {HC} top_k {int(_cfg['num_experts_per_tok'])} eps {HOP_EPS:g}")
    if HOP_PROF:
        _hop_prof(HOP)
# ---- WO_B_LL: convert each attn layer's wo_b weights to mxfp8_ll layout once ----
WO_B_WQ = WO_B_WS = None
OL_LOCAL = 1024  # G*OL at TP8 (G=1)
if WO_B_LL:
    import sys as _sys
    if HERE not in _sys.path:
        _sys.path.insert(0, HERE)
    _sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
    import wo_b_ll as _wo_b_ll
    assert T == 1, f"DSV41_WO_B_LL measured for B=1/T=1, got T={T}"
    WO_B_WQ, WO_B_WS = [], []
    for _i, _sa in enumerate(attn):
        _w = _sa.w["wo_b_weight"]
        _s = _sa.w["wo_b_scales"]
        _wq, _ws = _wo_b_ll.prepare_wo_b_ll(_w, _s)
        WO_B_WQ.append(_wq)
        WO_B_WS.append(_ws)
        # act K must match weight K
        assert _wq.shape[1] == OL_LOCAL, (_wq.shape, OL_LOCAL)
    log(f"[wo_b_ll] prepared mxfp8 weights for {len(attn)} attn layers (N={WO_B_WQ[0].shape[0]}, K={OL_LOCAL})")

SA_CORES = None
ATTN_TAIL = []
if SA_FLASHMLA:
    import flashmla_attn_core as _fmc
    SA_CORES = []
    for _i, _sa in enumerate(attn):
        _core = _fmc.FlashMlaWoA(dev, max_pos=int(_sa.w["freqs_cis"].shape[0]), mega_swapab=SA_MEGA_SWAPAB)
        _w = _sa.w["wo_a_weight"]
        # (13.ar.501) the OQ tail also takes the shipped fp8 wo_a (act_quant -> gemm_fp8_tile)
        if _w.dtype != torch.bfloat16 and not SA_FLASHMLA_OQ:
            raise SystemExit(f"SA_FLASHMLA needs bf16 wo_a, got {_w.dtype}")
        if SA_FLASHMLA_OQ:
            _core.set_weights(torch.zeros(1024, 4096, dtype=torch.bfloat16, device=dev), _sa.w["freqs_cis"])
            if "o_q" not in _sa.w:
                _sa.w["o_q"] = torch.zeros(T, 8 * 512, dtype=torch.bfloat16, device=dev)
            # (13.ar.496) the compressed top-k rows as well: without them every non-swa layer
            # attends to the window alone
            if _sa.variant != "swa":
                _core.bind_compressed(_sa.w["compress_cache"], _sa.w["compress_idx"],
                                      _sa.w["compress_pages"])
        else:
            _ww = _w if _w.dim() == 2 else _w.view(-1, _w.shape[-1])
            assert _ww.shape[-1] == 4096 and _ww.shape[0] == 1024, _ww.shape
            _core.set_weights(_ww, _sa.w["freqs_cis"])
            if SA_FLASHMLA_EINSUM:
                _core.enable_stock_einsum()
            # Both projection variants consume the same live compressed KV.
            if _sa.variant != "swa":
                _core.bind_compressed(_sa.w["compress_cache"], _sa.w["compress_idx"],
                                      _sa.w["compress_pages"])
        SA_CORES.append(_core)
    log(f"[sa_flashmla] prepared FlashMlaWoA x {len(SA_CORES)} oq={int(SA_FLASHMLA_OQ)}")
    if SA_FLASHMLA_OQ:
        log(f"[sa_flashmla_oq] building StaticAttnTail x {len(attn)}")
        for _i, _sa in enumerate(attn):
            ATTN_TAIL.append(Lm.StaticAttnTail(
                _i, _sa.w, RANK, WORLD, dev, a.out, bool(a.pdl), exchange_pool=pool, heads=8))
        log(f"[sa_flashmla_oq] built {len(ATTN_TAIL)} attn_tail kernels")

attn_post = []
fused_pm = []
if WO_B_LL and WO_B_POST:
    log(f"[wo_b_post] building StaticAttnPost x {len(attn)}")
    for _i, _sa in enumerate(attn):
        attn_post.append(Lm.StaticAttnPost(_i, _sa.w, RANK, WORLD, dev, a.out, bool(a.pdl), exchange_pool=pool))
    log(f"[wo_b_post] built {len(attn_post)} post kernels")
    if WO_B_FUSE_POST:
        log(f"[wo_b_postmoe] building StaticFusedPostMoE x {len(attn)}")
        for _i in range(len(attn)):
            fused_pm.append(Lm.StaticFusedPostMoE(attn_post[_i], moe[_i], pool, WORLD, RANK, dev, out_root=a.out))
        log(f"[wo_b_postmoe] built {len(fused_pm)} post+moe kernels")

_prepare_sublayers()      # (the per-layer tensors _sublayer binds: constant from here on, see its docstring)
if HOP_ON and HOP is not None:
    # (12.59.7) the ring's arming has to be ordered across the ranks, ONCE: the constructor filled every slot with the
    # BF16 negative-zero sentinel on this rank's stream, and the first publish of any rank must not land before every
    # rank's fill (otherwise the same wipe-from-ahead that the per-step reset caused). The symmetric-memory rendezvous
    # orders the allocation, not this fill. Nothing per step: after this the ring advances itself.
    torch.cuda.synchronize(dev)
    dist.barrier()
if os.environ.get("DSV41_E2E_ZERO_PRE"):
    # does attention read w["window_cache"] at all? wipe it before the first step; if the first step's
    # logits are unchanged, the kernel reads some other address for its window.
    for _la in attn:
        _wc = _la.w.get("window_cache")
        if _wc is not None:
            _wc.view(torch.uint8).reshape(-1).zero_()
    torch.cuda.synchronize(dev)
    log("[zeropre] wiped every layer's window cache before the first step")
if os.environ.get("DSV41_E2E_KV_DUMP_BA"):
    # baseline probe, part 1: the cache as the fixture left it, before this eager step runs.
    import numpy as _np0
    for _L0 in (0, 2):
        _wc0 = attn[_L0].w.get("window_cache")
        if _wc0 is not None:
            _np0.save(os.path.join(a.out, f"kv_before_L{_L0}.npy"),
                      _wc0.view(torch.uint8).cpu().numpy())
step()
torch.cuda.synchronize()
if os.environ.get("DSV41_E2E_KV_DUMP_BA"):
    # baseline probe: the window cache as loaded, and again after this one eager step. Which row moves
    # is the row kv_post actually uses -- with no generation loop, no position advance, no extra steps.
    import numpy as _np
    def _dump_kv(tag):
        for _L in (0, 2):
            _wc = attn[_L].w.get("window_cache")
            if _wc is not None:
                _np.save(os.path.join(a.out, f"kv_{tag}_L{_L}.npy"), _wc.view(torch.uint8).cpu().numpy())
    _dump_kv("before")
log("one step done" + (f"; logits {tuple(moe[-1].w['logits'].shape)}" if moe[-1].head else ""))
if os.environ.get("DSV41_E2E_KV_DUMP_BA"):
    _dump_kv("after")
if os.environ.get("DSV41_E2E_HOP_PROBE"):
    # (hop prototype, sgl-nvidia-mega 3-gen mailbox) The L3 sublayer's partials and mHC triplet, as the plugin's
    # AllReduceMHC takes them: print every tensor of the static layer and the 32 fp32 coefficients.
    def _pt(tag, d):
        for k, v in (d or {}).items():
            if torch.is_tensor(v):
                print(f"[probe] {tag}.{k}: shape={tuple(v.shape)} dtype={v.dtype} "
                      f"bytes={v.numel() * v.element_size()}", flush=True)
    _i = a.layers - 1
    _ab = (attn[_i].bufs[0] if attn[_i].bufs else None) or {}
    _mb = (moe[_i].bufs[0] if moe[_i].bufs else None) or {}
    _pt(f"attn{_i}.w", attn[_i].w)
    _pt(f"attn{_i}.bufs[0]", _ab)
    _pt(f"moe{_i}.w", moe[_i].w)
    _pt(f"moe{_i}.bufs[0]", _mb)
    _c = _ab.get("hc_coef")
    if _c is not None:
        print(f"[probe] attn{_i}.hc_coef shape={tuple(_c.shape)} dtype={_c.dtype} "
              f"vals={_c.flatten()[:32].float().tolist()}", flush=True)
    for _n in ("wo_b_part", "oa_q", "o_q", "streams", "streams_out", "x_out", "y_sent",
               "hc_mix", "wo_a_part"):
        for _tag, _d in ((f"attn{_i}.w", attn[_i].w), (f"attn{_i}.bufs[0]", _ab),
                         (f"moe{_i}.w", moe[_i].w), (f"moe{_i}.bufs[0]", _mb)):
            _v = _d.get(_n)
            if torch.is_tensor(_v):
                print(f"[probe] HOP {_tag}.{_n}: shape={tuple(_v.shape)} dtype={_v.dtype} "
                      f"bytes={_v.numel() * _v.element_size()}", flush=True)
if os.environ.get("DSV41_E2E_HOP_SHAPE"):
    # Where the sum_store exchange actually lives: attn.shared, the node buffers, or the fused layer's fresh buffers.
    _i = a.layers - 1
    for _tag, _d in (("attn.shared", getattr(attn[_i], "shared", None)),
                     ("attn.bufs", attn[_i].bufs[0] if attn[_i].bufs else None),
                     ("fused.w", fused[_i].w if FUSE else None),
                     ("fused.bufs", fused[_i].bufs[0] if (FUSE and fused[_i].bufs) else None)):
        if not isinstance(_d, dict):
            print(f"[shape] {_tag}: not a dict ({type(_d).__name__})", flush=True)
            continue
        for _k, _v in _d.items():
            if torch.is_tensor(_v) and ("sent" in _k or _k.split(".")[-1] in ("y", "y_sent", "sent")):
                print(f"[shape] {_tag}.{_k}: {tuple(_v.shape)} {_v.dtype} "
                      f"bytes={_v.numel() * _v.element_size()} "
                      f"finite={bool(torch.isfinite(_v.float()).all())}", flush=True)
if os.environ.get("DSV41_E2E_HOP_RUN"):
    # (hop prototype) Run sgl-nvidia-mega's AllReduceMHC on the static L3 partial and compare it with the static
    # post. x = the local K-sum of wo_b_part (sum_store's pre-cross-rank step); residual = streams; the mHC triplet
    # is the 32 fp32 in hc_coef (pre[HC], post[HC], comb[HC][HC], zeros).
    import sys as _sys
    import json as _json
    _sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
    from sgl_nvidia_mega.deepseek_v41.sm103.all_reduce_mhc import AllReduceMHC
    _i = a.layers - 1
    _cfg = _json.load(open(os.path.join(a.checkpoint, "config.json")))["text_config"]
    _hc = int(_cfg["hc_mult"])
    _hid = int(_cfg["hidden_size"])
    _topk = int(_cfg["num_experts_per_tok"])
    _bufs = (fused[_i].bufs[0] if (FUSE and fused[_i].bufs) else None) or {}
    if FUSE:
        # The fused kernel keeps the sum_store exchange in its own fresh buffers: a.y_sent [tp, T, H] holds each
        # rank's TP-partial (a.wo_b_part is a dead scratch, read back NaN). a.hc_coef/a.y/a.x_out/a.streams_out
        # are the post's I/O; the residual is the previous MoE's streams_out (the actual R the chain passes).
        _src = fused[_i].w
        _parts_t, _coef_t = _bufs["a.y_sent"], _src["a.hc_coef"]
        _gamma_t, _y_t = _src["a.gamma_next"], _src["a.y"]
        _xout_t, _sout_t = _src["a.x_out"], _src["a.streams_out"]
        _prev = moe[_i - 1].w
        _res_t = _prev["streams_eg"] if "streams_eg" in _prev else _prev["streams_out"]
    else:
        _ab = (attn[_i].bufs[0] if attn[_i].bufs else None) or {}
        _parts_t, _coef_t = _ab["wo_b_part"], _ab["hc_coef"]
        _gamma_t, _y_t = attn[_i].w["gamma_next"], attn[_i].w["y"]
        _xout_t, _sout_t = attn[_i].w["x_out"], attn[_i].w["streams_out"]
        _res_t = attn[_i].w["streams"]
    _sent = None
    for _d in (_bufs, (fused[_i].w if FUSE else {}), attn[_i].w):
        for _k, _v in (_d or {}).items():
            if "sent" in _k and torch.is_tensor(_v):
                if RANK == 0:
                    print(f"[hop] SENT candidate {_k}: shape={tuple(_v.shape)} dtype={_v.dtype}", flush=True)
                if _sent is None or _k.startswith("a."):
                    _sent = _v
    _parts = _parts_t.view(torch.bfloat16).view(-1, _hid)             # [K-parts, HID]
    _x = _parts.float().sum(0).to(torch.bfloat16).view(T, _hid).contiguous()
    if _sent is not None:
        # The sum_store's exchange holds each rank's TP-partial: sent [tp x T, N] (the docstring) or [T, tp, N].
        _sv = _sent.view(torch.bfloat16) if _sent.dtype == torch.uint8 else _sent
        _f = _sv.reshape(-1)
        if _f.numel() == WORLD * T * _hid:
            _x = _f.view(WORLD, T, _hid)[RANK].view(T, _hid).contiguous()
        elif _f.numel() == T * WORLD * _hid:
            _x = _f.view(T, WORLD, _hid)[:, RANK].view(T, _hid).contiguous()
        if RANK == 0:
            print(f"[hop] SENT used {tuple(_sv.shape)} -> x {tuple(_x.shape)} "
                  f"finite={bool(torch.isfinite(_x.float()).all())}", flush=True)
    _res = _res_t.view(T, _hc, _hid).contiguous()
    _coef = _coef_t.view(torch.float32)                               # [32]
    _pre = _coef[0:_hc].view(T, _hc).contiguous()
    _post = _coef[_hc:2 * _hc].view(T, _hc).contiguous()
    _comb = _coef[2 * _hc:2 * _hc + _hc * _hc].view(T, _hc, _hc).contiguous()
    _gamma = _gamma_t.contiguous()
    _eps = float(_cfg["rms_norm_eps"])
    log(f"[hop] partials {tuple(_parts.shape)} -> x {tuple(_x.shape)}; residual {tuple(_res.shape)}; "
        f"pre {tuple(_pre.shape)} post {tuple(_post.shape)} comb {tuple(_comb.shape)} eps {_eps:g}")
    _hop = AllReduceMHC(hidden_size=_hid, hc_mult=_hc, max_num_tokens=T, top_k=_topk, device=dev, group=GROUP)
    _so, _xo = _hop(_x, _res, _post, _comb, _pre, _gamma, _eps)
    torch.cuda.synchronize()

    def _cmp(tag, got, ref):
        g = got.detach().float().double().reshape(-1)
        r = ref.detach().float().double().reshape(-1)
        rr = (((g - r) ** 2).sum() / (r ** 2).sum()).sqrt().item()
        beq = (got.detach().view(torch.int16).reshape(-1) == ref.detach().view(torch.int16).reshape(-1)).float().mean().item()
        print(f"[hop] {tag}: got={tuple(got.shape)} ref={tuple(ref.shape)} bit_eq={beq:.4f} relRMS={rr:.3e}", flush=True)

    def _st(tag, t):
        tt = t.detach().float().reshape(-1)
        print(f"[hop] IN {tag}: shape={tuple(t.shape)} finite={bool(torch.isfinite(tt).all())} "
              f"min={tt.min().item():.4g} max={tt.max().item():.4g} mean={tt.mean().item():.4g}", flush=True)

    # A second call on the already-all-reduced y isolates the post/triplet from the partial's all-reduce. It is a
    # parity probe only (the hop all-reduces y again, so its value is not the reference); a finite answer means the
    # mailbox + post run, a NaN means the inputs/triplet are wrong.
    _y = _y_t.view(T, _hid).contiguous()
    _so2, _xo2 = _hop(_y, _res, _post, _comb, _pre, _gamma, _eps)
    torch.cuda.synchronize()
    if RANK == 0:
        for _tag, _t in (("wo_b_part", _parts), ("x_local", _x), ("residual", _res),
                         ("pre", _pre), ("post", _post), ("comb", _comb), ("gamma", _gamma),
                         ("static_x_out", _xout_t),
                         ("static_streams_out", _sout_t),
                         ("hop_x_out", _xo), ("hop_streams_out", _so),
                         ("hop2_y_x_out", _xo2), ("hop2_y_streams_out", _so2)):
            _st(_tag, _t)
        _cmp("x_out", _xo, _xout_t)
        _cmp("streams_out", _so.view(T, _hc * _hid), _sout_t)
    dist.barrier()
if os.environ.get("DSV41_E2E_HOP_POOL"):
    # The real sum_store exchange: the pool's local view (a.y_sent at offset 0, both launch sets). The layer.cu's
    # "exchange" tensors are placeholders; a.wo_b_part is a dead scratch (both read NaN).
    import sys as _sys2
    import json as _json2
    _sys2.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
    from sgl_nvidia_mega.deepseek_v41.sm103.all_reduce_mhc import AllReduceMHC
    _i = a.layers - 1
    _cfg = _json2.load(open(os.path.join(a.checkpoint, "config.json")))["text_config"]
    _hc, _hid, _topk = int(_cfg["hc_mult"]), int(_cfg["hidden_size"]), int(_cfg["num_experts_per_tok"])
    _eps = float(_cfg["rms_norm_eps"])
    _src = fused[_i].w
    _prev = moe[_i - 1].w
    _res = (_prev["streams_eg"] if "streams_eg" in _prev else _prev["streams_out"]).view(T, _hc, _hid).contiguous()
    _coef = _src["a.hc_coef"].view(torch.float32)
    _pre = _coef[0:_hc].view(T, _hc).contiguous()
    _post = _coef[_hc:2 * _hc].view(T, _hc).contiguous()
    _comb = _coef[2 * _hc:2 * _hc + _hc * _hc].view(T, _hc, _hc).contiguous()
    _gamma = _src["a.gamma_next"].contiguous()
    _xout_t, _sout_t = _src["a.x_out"], _src["a.streams_out"]
    _exv = getattr(fused[_i], "exchange_view", None)
    _hop = AllReduceMHC(hidden_size=_hid, hc_mult=_hc, max_num_tokens=T, top_k=_topk, device=dev, group=GROUP)
    _sets = []
    if _exv is not None:
        _setb = _exv.numel() // 2
        for _s in (0, 1):
            _raw = _exv[_s * _setb:_s * _setb + 81920].view(torch.bfloat16)
            _sets.append((_s, _raw.view(WORLD, T, _hid)[RANK].view(T, _hid).contiguous()))
    else:
        _sets.append((None, _src["a.y"].view(T, _hid).contiguous()))
    for _s, _x in _sets:
        _so, _xo = _hop(_x, _res, _post, _comb, _pre, _gamma, _eps)
        torch.cuda.synchronize()
        if RANK == 0:
            print(f"[pool] set={_s} x finite={bool(torch.isfinite(_x.float()).all())} "
                  f"x_out finite={bool(torch.isfinite(_xo.float()).all())}", flush=True)
            for _tag, _g, _r in (("x_out", _xo, _xout_t),
                                 ("streams_out", _so.view(T, _hc * _hid), _sout_t)):
                _gg = _g.detach().float().double().reshape(-1)
                _rr = _r.detach().float().double().reshape(-1)
                _eq = (_g.detach().view(torch.int16).reshape(-1) ==
                       _r.detach().view(torch.int16).reshape(-1)).float().mean().item()
                _rms = (((_gg - _rr) ** 2).sum() / (_rr ** 2).sum()).sqrt().item()
                print(f"[pool] set={_s} {_tag}: bit_eq={_eq:.4f} relRMS={_rms:.3e}", flush=True)
    dist.barrier()
# Which sublayer first went bad. Every layer keeps its own x_out, so one pass locates the break: this is the line
# that turns "the output is NaN" into "L3 or L4, by timing" (FINDINGS_correctness.md §4). Ran on the default path
# too, not only under DEBUG: a run whose numbers are NaN must not read as a clean step.
def _fin(t):
    if t is None:
        return not (SA_MEGA_DSM or MEGA_PROJECTION_SLOTS)
    return t.numel() > 0 and bool(torch.isfinite(t).all())

if MEGA_PROJECTION_SLOTS and os.environ.get("DSV41_E2E_ONE", "0") != "0":
    capture_graph()
    step()
    torch.cuda.synchronize(dev)
    log("Mega projection slots: one CUDA Graph replay done")

bad = []
for i in range(a.layers):
    if not _fin(attn[i].w.get("x_out")):
        bad.append(f"attn L{i}")
    if not _fin(moe[i].w.get("x_out")):
        bad.append(f"moe L{i}")
lg = moe[-1].w.get("logits") if moe[-1].head else None
# The head is built only in the full 40 layer stack (the builder's `_head` guard), so a
# partial run (--layers 1, the crash repro) has no logits and must not be asked for
# them: doing that failed every probe on "head" while every layer it did produce was
# finite. The full stack must still materialize finite logits, and any logits that do
# exist are still checked.
if lg is None:
    if a.layers == 40:
        bad.append("head")
elif not _fin(lg):
    bad.append("head")
if SA_MEGA_DSM or MEGA_PROJECTION_SLOTS:
    failures = [None] * WORLD
    dist.all_gather_object(failures, bad, group=GROUP)
    # Measurement builds (SA_TIME_*) compute on purpose-invalid data; the finiteness gate is off for them.
    if any(failures) and os.environ.get("DSV41_E2E_ALLOW_NONFINITE", "0") != "1":
        raise RuntimeError(f"Mega decode output validation failed by TP rank: {failures}")
    if MEGA_PROJECTION_SLOTS:
        log(f"Mega projection slots: finite validation passed on all {WORLD} TP ranks")
if RANK == 0:
    if bad:
        log(f"NOT FINITE in {len(bad)} sublayers, the first is {bad[0]}: {', '.join(bad[:8])}"
            + (f", ... ({len(bad)})" if len(bad) > 8 else ""))
        # WHERE THE NaN CAME FROM: 0xFF is this codebase's "not written yet" sentinel (config.cuh REARM), so a NaN whose
        # payload is all ones is a buffer nobody wrote, not arithmetic. A real arithmetic NaN has a payload of zeros.
        who = bad[0].split()[0]
        idx = int(bad[0].split("L")[1]) if "L" in bad[0] else None
        lay = (attn if who == "attn" else moe)[idx] if idx is not None else None
        t = lay.w.get("x_out") if lay is not None else None
        if t is not None:
            bits = t.detach().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32).flatten()
            fin = torch.isfinite(t.detach().flatten())
            pat = torch.unique(bits[~fin]).tolist()
            log(f"  {bad[0]} x_out: {int((~fin).sum())}/{t.numel()} not finite; their bit patterns "
                f"{[hex(b & 0xFFFFFFFF) for b in pat[:8]]}")
            if t.dtype == torch.bfloat16:
                cnt = {hex(b & 0xFFFF): int((bits == b).sum()) for b in pat[:4]}
                log(f"  same bits elsewhere in the tensor: {cnt}")
        # The shared tensors: a `reuse` layer reads the source layer's compress_cache/compress_idx by reference, so a
        # reset protocol that fires in the source's launch is visible here. 0xFF is the not-written-yet sentinel.
        # WHICH BUFFER first went non-finite: x_out is the last thing the kernel writes, so a NaN there says nothing
        # about where it started. Every other float tensor this sublayer (and the one before it) wrote is checked, so
        # the first bad value names the node instead of leaving it to inference.
        for L in (max(0, (idx or 0) - 1), idx or 0):
            src = attn if L < (idx or 0) else (attn if who == "attn" else moe)
            lay2 = src[L]
            for nm2, t2 in (lay2.w or {}).items():
                if not torch.is_tensor(t2) or t2.numel() == 0 or not t2.is_floating_point():
                    continue
                nf = int((~torch.isfinite(t2.detach().flatten())).sum())
                if nf:
                    log(f"  {type(lay2).__name__} L{L}.{nm2} {tuple(t2.shape)} {t2.dtype}: {nf}/{t2.numel()} not finite")
        for nm in ("compress_cache", "compress_idx", "candidates", "index_k"):
            for L in (max(0, (idx or 0) - 1), idx or 0):
                tt = (attn[L].w or {}).get(nm) if L < len(attn) else None
                if not torch.is_tensor(tt) or tt.numel() == 0:
                    continue
                bb = tt.detach().view(torch.uint8)
                log(f"  attn L{L}.{nm} {tuple(tt.shape)} {tt.dtype}: 0xFF {int((bb == 0xFF).sum())}/{bb.numel()} bytes, "
                    f"same object as L{idx}: {tt.data_ptr() == attn[idx].w.get(nm, tt).data_ptr()}")
    else:
        log(f"all {a.layers} attn + {a.layers} moe x_out finite"
            + (f", logits {tuple(lg.shape)} finite" if lg is not None else ""))

if DEBUG:   # now the GPU is idle: what the polled buffers hold AFTER the step says whether a producer
            # wrote late (a missing release/order) or never wrote the region at all (a tiling bug)
    with open(f"{a.out}/post_rank{RANK}.txt", "w") as fh:
        for i, lay in enumerate(attn):
            for nm, t in lay.w.items():
                if not torch.is_tensor(t) or t.numel() == 0 or t.dtype != torch.float32:
                    continue
                b = t.detach().view(torch.uint8)
                nff = int((b == 0xFF).sum())
                if nff == 0:
                    continue
                fh.write(f"attn{i}.{nm} {tuple(t.shape)}: 0xFF {nff}/{b.numel()}")
                if t.ndim >= 2 and t.shape[0] == T:
                    per = (b.reshape(T, -1) == 0xFF).sum(1).tolist()
                    fh.write(f" per token {per}")
                fh.write("\n")

    # The exchange region: the ONLY cross-rank state (FINDINGS 4.3), and the one thing the dump above cannot see --
    # it lists the layer's declared tensors, not the region the sum_store publishes into. It is zero-filled at
    # allocation (_exchange_region), so on its own a region that a peer never wrote reads all zero, and a 0xFF here
    # can only have been pushed in by someone: either says which witness failed.
    if pool.buf is not None:
        with open(f"{a.out}/exchange_rank{RANK}.txt", "w") as fh:
            b = pool.buf.detach().contiguous().view(torch.uint8)
            slot = int(pool.slot)
            for k in range(int(pool.taken)):
                r = b[k * slot:(k + 1) * slot]
                nz = int((r != 0).sum())
                nff = int((r == 0xFF).sum())
                fh.write(f"region {k:>2} slot {slot}: nonzero {nz} of {r.numel()}, 0xFF {nff}\n")

    # The kernel's own scratch (wo_a_part, sparse_attn_ml, the exchange y_sent of each layer ...): 0xFF-filled and
    # polled, and invisible to the dumps above. DSV41_RESET_DEBUG=1 makes each layer print their addresses on
    # stderr before the run ([rl] lines: core.cuh / host.cuh), so with the stderr captured to DSV41_E2E_DBGLOG
    # this reads every one of them back IN THIS PROCESS -- the pointers are this process's, so another process
    # cannot read them (dump_buffers.py documents that and is for the standalone case).
    # It is the state at the END of the step, so a NaN cascade smears everything after the first bad layer: to
    # read the census right at the failure, run DSV41_E2E_LAYERS=5, whose last layer is the first one that goes
    # NaN (attn L4), instead of a 6-layer chain where L5 is last.
    # (dbglog, not log: `log` is this module's print helper at line 72, and naming a local `log` here shadowed it
    # -- ast.parse cannot see that, the run fails with "'str' object is not callable" at the census print.)
    dbglog = os.environ.get("DSV41_E2E_DBGLOG")
    if dbglog and os.path.exists(dbglog):
        import ctypes
        import importlib.util
        from cuda.bindings import runtime as rt

        def _dev_bytes(ptr, n):
            """n bytes at a raw device address of THIS process (the layer's own allocation)."""
            buf = ctypes.create_string_buffer(n)
            (err,) = rt.cudaMemcpy(buf, ptr, n, rt.cudaMemcpyKind.cudaMemcpyDeviceToHost)
            if err != rt.cudaError_t.cudaSuccess:
                raise RuntimeError(f"cudaMemcpy({ptr:#x}, {n}): {err}")
            return buf.raw[:n]

        spec = importlib.util.spec_from_file_location(
            "_db", os.path.join(os.path.dirname(os.path.abspath(__file__)), "dump_buffers.py"))
        db = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(db)
        ents = [e for e in db.resets(dbglog) if e["rank"] == RANK]
        # the layer's declarations, for the buffer names: <out>/rank<R>/<attn|moe><layer>_t<T>/build/layer.cu
        def _cu(kind):
            return os.path.join(a.out, f"rank{RANK}", f"{kind}0_t{T}", "build", "layer.cu")
        cu = next((p for p in map(_cu, ("attn", "moe")) if os.path.exists(p)), None)
        decls = db.declarations(cu) if cu else []
        with open(f"{a.out}/buffers_rank{RANK}.txt", "w") as fh:
            if not ents:
                fh.write(f"no [rl] rank {RANK} line in {dbglog}: DSV41_RESET_DEBUG=1 was not on, or the stderr went "
                         "elsewhere\n")
            for label, n, v, rd, n_nan, nff, nz, first in db.analyze(
                    RANK, ents, decls, copy=lambda p, k: _dev_bytes(p, k)):
                fh.write(f"{label} bytes {n} v {v} by_reader {rd}: NaN {n_nan} 0xFF {nff} nonzero {nz}"
                         f" first NaN {first}\n")
        log(f"buffer census -> {a.out}/buffers_rank{RANK}.txt ({len(ents)} reset entries)")

if a.dump:
    # The step above ran every layer once from the deterministic init (random_inputs seeds each tensor's own
    # generator), so two processes with the same arguments start from the same bytes: the dumps must match bit
    # for bit. That is what proves the async (no host synchronize) path equals the fully synchronized one.
    import numpy as np
    os.makedirs(a.dump, exist_ok=True)
    # eight ranks write into this one directory: rank 0 keeps the legacy names, the others suffix their own
    _rsuf = "" if RANK == 0 else f"_r{RANK}"
    for i in range(a.layers):
        for name, lay in (("attn", attn[i]), ("moe", moe[i])):
            for t in ("x_out", "streams_out", "streams_eg", "h_pre"):
                v = lay.w.get(t)
                # HOP: static w placeholders are dead; dump the AllReduceMHC outputs (same names as sgl/fuse dumps)
                if HOP_ON and t in ("x_out", "streams_out"):
                    _hop = (HOPOUT_A if name == "attn" else HOPOUT).get(i)
                    if _hop is not None:
                        so, xo = _hop
                        v = xo.view(T, HID) if t == "x_out" else so.view(T, HC * HID)
                if v is not None:
                    # numpy has no bf16: the raw bits (the CHAINDUMP block does the same)
                    w = v.detach().contiguous().cpu()
                    w = w.view(torch.uint16) if w.dtype == torch.bfloat16 else w
                    w.numpy().tofile(os.path.join(a.dump, f"{name}{i:02d}_{t}{_rsuf}.bin"))
            for t, v in ((lay.bufs or [{}])[0] or {}).items():
                if not torch.is_tensor(v) or v.numel() == 0:   # (a node's own buffers: the Engram re-derivation
                    continue                                   #  reads hc_coef; a census is what localizes a break)
                w = v.detach().contiguous().cpu()
                w = w.view(torch.uint16) if w.dtype == torch.bfloat16 else w
                if w.dtype in (torch.int64, torch.float64):
                    w = w.view(torch.uint8) if w.dtype == torch.int64 else w
                w.numpy().tofile(os.path.join(a.dump, f"{name}{i:02d}_buf_{t}{_rsuf}.bin"))
    if os.environ.get("DSV41_DBG_HEAD"):
        _hl = bool(moe[-1].head)
        _hw = "logits" in moe[-1].w
        log("[dbg] head=%s logits_in_w=%s wkeys=%d rank=%d" % (_hl, _hw, len(moe[-1].w), RANK))
    if moe[-1].head and "logits" in moe[-1].w:
        moe[-1].w["logits"].detach().cpu().contiguous().numpy().tofile(os.path.join(a.dump, "logits.bin"))
    for i, (xv, rv) in enumerate(XIN):        # (DSV41_E2E_DUMPX) the launch inputs: the first divergence, layer by layer
        for tag, v in (("x", xv), ("R", rv)):
            if v is None:
                continue
            w = v.detach().contiguous().cpu()
            w = w.view(torch.uint16) if w.dtype == torch.bfloat16 else w
            w.numpy().tofile(os.path.join(a.dump, f"in{i:02d}_{tag}{_rsuf}.bin"))
    log(f"dumped {a.layers} layers' x_out/streams_out and the logits to {a.dump}")


def _graceful_teardown(timeout_s=None):
    """Ordered exit so NCCL destroy does not hang after CUDA-graph / static-kernel runs.

    Drain GPU, drop graphs, finalize each StaticKernel once, barrier, destroy_process_group —
    all on the main thread (CUDA is not thread-safe here). A daemon watchdog enforces
    DSV41_E2E_TEARDOWN_S seconds (default 30); on timeout or after a clean destroy, os._exit
    so interpreter GC cannot re-enter NCCL/multicast teardown.
    """
    import gc
    import threading
    timeout_s = float(os.environ.get(
        "DSV41_E2E_TEARDOWN_S",
        "30" if timeout_s is None else str(timeout_s),
    ))
    done = threading.Event()

    def _watchdog():
        if not done.wait(timeout_s):
            # Rank-0 log may never flush if the main thread is stuck in NCCL; print unconditionally.
            print(f"[e2e] teardown: timed out after {timeout_s:g}s; hard exit", flush=True)
            os._exit(0)

    threading.Thread(target=_watchdog, daemon=True).start()
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    # Graphs pin streams and captured mailbox/NCCL state; drop them before any collective teardown.
    global _G
    try:
        _G.clear()
    except Exception:
        pass
    try:
        if _ADAPT.get("G4") is not None:
            _ADAPT["G4"] = None
    except Exception:
        pass
    gc.collect()
    seen = set()
    for name in ("fused", "attn", "moe"):
        layers = globals().get(name) or []
        for lay in layers:
            sk = getattr(lay, "sk", None)
            if sk is None or id(sk) in seen:
                continue
            seen.add(id(sk))
            try:
                sk.finalize()
            except Exception:
                pass
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    except Exception as e:
        print(f"[e2e] teardown: {e!r}; hard exit", flush=True)
        os._exit(0)
    done.set()
    log("teardown: process group destroyed")
    # Skip atexit/GC: post-destroy free of graphs/IPC has hung with GPU util at 0.
    os._exit(0)


def _one_step_dumps() -> None:
    """The dumps the timing tail writes, taken while the one step's buffers are still live.

    DSV41_E2E_ONE tears the process group down before the tail, so every dump in the tail (logits, the per-rank
    layer snapshots, the routing pairs) never ran in one-step mode -- which is the only mode the accuracy chase
    uses. Same tensors, same file names; the tail stays for the timing runs.
    """
    if DUMP_LOGITS and RANK == 0:
        last = moe[-1].w
        torch.save({k: last[k].detach().float().cpu() for k in ("x_out", "streams_out", "logits")
                    if last.get(k) is not None}, os.path.join(a.out, DUMP_LOGITS))
        log(f"wrote {os.path.join(a.out, DUMP_LOGITS)}")
    _all = os.environ.get("DSV41_E2E_DUMP_ALL")
    if _all:
        os.makedirs(_all, exist_ok=True)
        _keep = {"positions", "x_out", "streams_out", "h_pre", "hc_coef", "hc_mix",
                 "x_q", "wq_a_part", "qr_q", "wkv_part", "o_q",
                 "wo_a_part", "oa_q", "wo_b_part", "y"}
        torch.cuda.synchronize(dev)
        for _i in range(a.layers):
            for _tag, _lay in (("attn", (fused if FUSE else attn)[_i]), ("moe", (fused if FUSE else moe)[_i])):
                _snap = {}
                for _ns, _ts in (("w", _lay.w), ("buf", (_lay.bufs or [{}])[0] or {})):
                    for _nm in sorted(_keep.intersection(_ts)):
                        _t = _ts[_nm]
                        if torch.is_tensor(_t) and _t.numel():
                            # keep the buffer's own dtype: a byte buffer read through .float() is its bytes
                            _snap[f"{_ns}.{_nm}"] = _t.detach().cpu()
                torch.save(_snap, os.path.join(_all, f"{_tag}{_i:02d}_rank{RANK}.pt"))
        log(f"wrote the per-rank chain dump under {_all}")
    _nodes_dir = os.environ.get("DSV41_E2E_DUMP_NODES")
    if _nodes_dir:
        # The graph tensors by name: the only handles that carry the buffers' real dtypes (a module `bufs` slot is
        # reused, so it holds whatever the last writer left there).
        os.makedirs(_nodes_dir, exist_ok=True)
        _want = {"o_q", "x_q", "wo_a_part", "oa_q", "wo_b_part", "qr_q", "wq_a_part", "wkv_part"}
        torch.cuda.synchronize(dev)
        for _i in range(a.layers):
            for _tag, _lay in (("attn", (fused if FUSE else attn)[_i]), ("moe", (fused if FUSE else moe)[_i])):
                _cap = getattr(_lay, "captured", None) or {}
                _snap = {k: v.detach().cpu() for k, v in _cap.items()
                         if torch.is_tensor(v) and v.numel() and k.split(".", 1)[-1] in _want}
                if _snap:
                    torch.save(_snap, os.path.join(_nodes_dir, f"{_tag}{_i:02d}_rank{RANK}.pt"))
        log(f"wrote the per-node chain dump under {_nodes_dir}")
    _pairs_dir = os.environ.get("DSV41_E2E_DUMP_PAIRS")
    if _pairs_dir and RANK == 0:
        os.makedirs(_pairs_dir, exist_ok=True)
        for _i, _lay in enumerate(fused if FUSE else moe):
            _bufs = {**(_lay.w or {}), **((_lay.bufs or [{}])[0] or {})}
            _p = _bufs.get("m.pairs" if FUSE else "pairs")
            if torch.is_tensor(_p):
                _p.detach().contiguous().cpu().view(torch.uint8).numpy().tofile(
                    os.path.join(_pairs_dir, f"moe{_i:02d}_buf_pairs.bin"))
        log(f"wrote the routing dumps under {_pairs_dir}")


if os.environ.get("DSV41_E2E_ONE", "0") != "0":
    # One step and the verdict. The finite check above is the whole point of this mode: a chain without a barrier
    # can spin in the *next* launch (the drift shows up as a hang once the first step has run), so it must not walk
    # into the warmup's dist.barrier() and the timing loop.
    log("DSV41_E2E_ONE: the one step and its verdict, no timing loop")
    _one_step_dumps()
    _graceful_teardown()

if GRAPH and SA_FLASHMLA:
    # Prefer child graphs from the first step(); parent capture inlines via FlashMlaWoA.run()
    # because nested cuGraphLaunch is unsupported (12.62.101).
    _nchild = sum(1 for c in SA_CORES if c._graph is not None)
    if RANK == 0:
        log(f"[sa_flashmla] before step GRAPH: {_nchild}/{len(SA_CORES)} child graphs (inline under capture)")
if GRAPH:
    capture_graph()

_replay_checks = int(os.environ.get("DSV41_MEGA_CHECK_REPLAYS", "0"))
if _replay_checks:
    if _replay_checks < 2 or not (GRAPH and MEGA_PROJECTION_SLOTS):
        raise ValueError("Mega replay validation requires projection slots, a graph and at least two replays")
    # Separate from timing: compare the complete output bytes on every rank, rather
    # than relying on rank-0 fingerprints. Compare each rank with its own first replay.
    outputs = {}
    for i, (al, ml) in enumerate(zip(attn, moe)):
        for kind, layer in (("attn", al), ("moe", ml)):
            for key in ("x_out", "streams_out"):
                outputs[f"{kind}[{i}].{key}"] = layer.w.get(key)
    if a.layers == 40 or lg is not None:
        outputs["logits"] = lg
    reference = {}
    for replay in range(_replay_checks):
        step()
        bad_replay = []
        for key, output in outputs.items():
            if output is None or not _fin(output):
                bad_replay.append(f"{key}: missing or nonfinite")
                continue
            bits = output.detach().contiguous().reshape(-1).view(torch.uint8)
            if replay == 0:
                reference[key] = bits.clone()
            elif not torch.equal(bits, reference[key]):
                bad_replay.append(f"{key}: differs from replay 1")
        failures = [None] * WORLD
        dist.all_gather_object(failures, bad_replay, group=GROUP)
        if any(failures):
            raise RuntimeError(f"Mega Graph replay {replay + 1} failed by TP rank: {failures}")
    log(f"Mega Graph replay validation: {_replay_checks} finite, bitwise identical replays; "
        f"{len(outputs)} outputs per rank across {WORLD} TP ranks")

for _ in range(a.warmup):
    step()
    _sig()
torch.cuda.synchronize()
dist.barrier()
_route_probes = int(os.environ.get("DSV41_E2E_ROUTE_PROBES", "0"))
if _route_probes:
    if _route_probes < 1 or T != 1 or not FUSE or not GRAPH or len(_G) != 1:
        raise ValueError("route probes require T=1, one fused graph and a positive sample count")
    # Change the first layer's input in place, preserving the graph's addresses. This is
    # a route workload probe at a fixed KV/position, not autoregressive generation.
    candidates = list(dict.fromkeys([dec_tok, *reversed(ids)]))[:_route_probes]
    if len(candidates) != _route_probes:
        raise ValueError("prompt has too few distinct token IDs for the route probe")
    traces = []
    with safe_open(os.path.join(a.checkpoint, idx["embed.weight"]), "pt") as h:
        table = h.get_slice("embed.weight")
        for token in candidates:
            e = table[token:token + 1].view(HID).to(torch.bfloat16)
            v = e.float()
            x[0].copy_((v * torch.rsqrt(v.square().mean() + cfg["norm_eps"]) * g0.float()).to(dev, dtype=torch.bfloat16))
            zeros_R[0].copy_(e.to(dev).expand(HC, HID))
            step()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                rows = []
                for layer in fused:
                    pairs = layer.bufs[0].get("m.pairs", layer.w.get("m.pairs"))
                    rows.append((pairs.view(torch.int64).reshape(-1).cpu() >> 32).tolist())
                if len(rows) != a.layers or any(len(set(r)) != 6 or min(r) < 0 or max(r) >= 384 for r in rows):
                    raise ValueError(f"invalid top-6 routes for input token {token}")
                traces.append({"token": token, "position": pos, "experts": rows})
            dist.barrier()
    if RANK == 0:
        path = os.path.join(a.out, "route_probes.json")
        with open(path, "w") as f:
            json.dump(traces, f)
        log(f"wrote {len(traces)} route probes to {path}")
    # The timing loop must replay the original benchmark input.
    x[0].copy_(X0.to(dev))
    zeros_R[0].copy_(S0.view(HC, HID).to(dev))
    torch.cuda.synchronize(dev)
    dist.barrier()
if a.dump:
    # After graph capture + warmup: dump the live chain the timing loop will replay (eager dump above is pre-graph).
    step()
    torch.cuda.synchronize()
    import numpy as np
    os.makedirs(a.dump, exist_ok=True)
    # eight ranks write into this one directory: rank 0 keeps the legacy names, the others suffix their own
    _rsuf = "" if RANK == 0 else f"_r{RANK}"
    for i in range(a.layers):
        for name, lay in (("attn", attn[i]), ("moe", moe[i])):
            for t in ("x_out", "streams_out", "streams_eg", "h_pre"):
                v = lay.w.get(t)
                if HOP_ON and t in ("x_out", "streams_out"):
                    _hop = (HOPOUT_A if name == "attn" else HOPOUT).get(i)
                    if _hop is not None:
                        so, xo = _hop
                        v = xo.view(T, HID) if t == "x_out" else so.view(T, HC * HID)
                if v is not None:
                    w = v.detach().contiguous().cpu()
                    w = w.view(torch.uint16) if w.dtype == torch.bfloat16 else w
                    w.numpy().tofile(os.path.join(a.dump, f"{name}{i:02d}_{t}{_rsuf}.bin"))
            for t, v in ((lay.bufs or [{}])[0] or {}).items():
                if not torch.is_tensor(v) or v.numel() == 0:
                    continue
                w = v.detach().contiguous().cpu()
                w = w.view(torch.uint16) if w.dtype == torch.bfloat16 else w
                if w.dtype in (torch.int64, torch.float64):
                    w = w.view(torch.uint8) if w.dtype == torch.int64 else w
                w.numpy().tofile(os.path.join(a.dump, f"{name}{i:02d}_buf_{t}{_rsuf}.bin"))
    if os.environ.get("DSV41_DBG_HEAD"):
        _hl = bool(moe[-1].head)
        _hw = "logits" in moe[-1].w
        log("[dbg] head=%s logits_in_w=%s wkeys=%d rank=%d" % (_hl, _hw, len(moe[-1].w), RANK))
    if moe[-1].head and "logits" in moe[-1].w:
        moe[-1].w["logits"].detach().cpu().contiguous().numpy().tofile(os.path.join(a.dump, "logits.bin"))
    if RANK == 0:
        log(f"re-dumped post-graph live chain to {a.dump}")
dist.barrier()
start, end = torch.cuda.Event(True), torch.cuda.Event(True)
evs = []
_evs_all = []   # (13.ar.24) the per-step event pairs when the loop does not synchronize between steps
# DSV41_E2E_NSYS=1: bracket the timed reps for nsys --capture-range=cudaProfilerApi
# (build/warmup stay out of the capture).
_NSYS = os.environ.get("DSV41_E2E_NSYS", "0") != "0"
_NCU_RANGE = os.environ.get("DSV41_E2E_NCU_RANGE", "0") != "0"
_prof = None
if PROFILE:
    import cProfile
    _prof = cProfile.Profile()
    _prof.enable()
def _kv_census(tag: str) -> None:
    """(FINDINGS 12.59.6/12.59.9) diagnosis: the kv's generation isolation, counted rather than argued. A single-generation
    write dirties ONE generation per step, so the dirty generations are the steps taken (up to 3) and a generation nobody
    wrote stays exactly all 0xFF. A three-generation write dirties all three on the FIRST step. Watch it per step
    (DSV41_E2E_KVGEN=2) with DSV41_E2E_GATE_LAUNCH=0 and --warmup 0: nothing re-arms then, so each step adds one."""
    if not EG_ON:
        return
    torch.cuda.synchronize(dev)
    for _hl in sorted(EG_HOST):
        if _hl >= a.layers or _hl not in EG_KV:
            continue
        _kv = EG_KV[_hl][0]                       # [TP*T, W] bf16: generation 0's view of a 3-generation allocation
        _n = _kv.numel() * 2
        _flat = EG_KV[_hl][1][0].view(torch.uint8).flatten()   # the allocation itself (3 generations; the view is 1)
        assert _flat.numel() == 3 * _n, f"kv {_flat.numel()} bytes, expected 3 x {_n}"
        _per = [int((_flat[_g * _n:(_g + 1) * _n] == 0xFF).sum()) for _g in range(3)]
        if RANK == 0:
            log(f"  kvgen[{tag}] L{_hl}: step_gen {int(STEP_GEN.item())} (= gen {int(STEP_GEN.item()) % 3} written "
                f"last), all-0xFF generations {[c == _n for c in _per]} at 0xFF bytes "
                + " ".join(f"{c}/{_n}" for c in _per))


if _NSYS:
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.cudart().cudaProfilerStart()
    log("nsys: cudaProfilerStart (timed reps)")
if _NCU_RANGE:
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.nvtx.range_push("e2e_timed")
    log("ncu: nvtx range_push e2e_timed")
# (13.ar.24) DSV41_E2E_NO_STEP_SYNC: submit the timed steps back to back, each with its own event pair, and
# synchronize once at the end instead of once per step. A serving loop does exactly this -- it never drains between
# tokens -- and the per-step synchronize the harness was doing is what the slow side of the alternation was measured
# after (13.ar.22: a replay that follows another replay costs 2873-2934, one that follows a drain costs 3750-3798).
# The events give the same per-step numbers; the device is simply never idle inside the loop.
_NO_STEP_SYNC = os.environ.get("DSV41_E2E_NO_STEP_SYNC", "0") != "0"
if _GEN_N > 0:
    # (rebuild 2026-12-09) the real generation loop: token -> embedding -> 40 layers -> token.
    _emb_dev = None
    with safe_open(os.path.join(a.checkpoint, idx["embed.weight"]), "pt") as _h:
        _emb_dev = _h.get_slice("embed.weight")[:].to(dev, dtype=torch.bfloat16)  # [V, HID]
    if RANK == 0:   # aliasing check: does the layer hold the SAME buffer the loop advances?
        _p0 = int(positions.data_ptr())
        for _nm, _t in (("positions", positions),
                        ("tables.loc", TABLES["window_loc"] if TABLES else None),
                        ("tables.rows", TABLES["window_rows"] if TABLES else None)):
            if _t is not None:
                log(f"[ptr] {_nm:12s} ptr={int(_t.data_ptr())} ==global:{int(_t.data_ptr())==_p0}")
        for _L in (0, 2, 39):
            if _L < len(attn):
                _w = attn[_L].w
                for _nm in ("positions", "window_loc", "window_rows", "compress_lengths", "index_k"):
                    _t = _w.get(_nm)
                    if _t is not None:
                        log(f"[ptr] attn{_L}.{_nm:16s} ptr={int(_t.data_ptr())} "
                            f"same_as_global={int(_t.data_ptr())==_p0} "
                            f"same_as_table={TABLES is not None and _nm.startswith('window') and int(_t.data_ptr())==int(TABLES[_nm].data_ptr())}")
    if RANK == 0:   # which address does the compiled kernel actually hold for this step's inputs?
        for _L in (0,):
            for _nm in ("x", "positions", "window_cache", "window_loc", "streams"):
                try:
                    _b = int(attn[_L].sk.get_binding(_nm))
                except Exception as _e:
                    _b = -int(1)
                _w = attn[_L].w.get(_nm)
                _g = {"x": x, "positions": positions}.get(_nm)
                log("[bind] attn%d.%-12s kernel=%s  w=%s  global=%s  eg_ok=%s"
                    % (_L, _nm, _b,
                       int(_w.data_ptr()) if _w is not None else -1,
                       int(_g.data_ptr()) if _g is not None else -1,
                       (_b == (int(_w.data_ptr()) if _w is not None else -1))))
    log(f"[gen] {_GEN_N} tokens from position {_POS_CUR[0]}, greedy; embedding table on {dev} "
        f"({_emb_dev.numel() * 2 / 2**30:.1f} GiB)")
    _GEN_LOGITS = moe[-1].w["logits"]
    # (rebuild 2026-12-10, spec decoding) DSV41_E2E_VERIFY_TOK=a,b,c,...: feed those tokens as rows 0..n-1 at
    # positions POS, POS+1, ...; run one step; dump every row's logits (gen_logits_row{t}.npy). This is the verify
    # forward of the speculative loop: row t's logits must equal what a single-token step at POS+t would produce
    # (they are the same forward, just batched).
    # (rebuild 2026-12-10, 13.ar.286) THE SPECULATIVE LOOP (DSV41_E2E_SPEC=<blocks>): draft -> verify in ONE
    # batched T=8 launch (the 13.ar.277-285 verify block: staged window rows, one shared compressed chain, the
    # per-position compressor state) -> greedy chain accept -> commit (the last accepted state copy into the ring,
    # the accepted staging rows into the window ring) -> next draft. The drafter here is the GOLDEN next tokens
    # (GEN_FORCE) -- a perfect drafter, which is what makes the accept/commit bookkeeping checkable: every draft
    # must be accepted and the emitted tokens must be the golden ones.
    _SPEC_N = int(os.environ.get("DSV41_E2E_SPEC", "0"))
    if _SPEC_N:
        _fl = [int(t) for t in os.environ.get("DSV41_E2E_GEN_FORCE", "").split(",") if t.strip()]
        _BLK = T - 1            # proposals per block = rows - 1 (T=6 -> 5, T=8 -> 7)
        _NB = _BLK + 1            # the block's rows: the base token + the drafts
        if _GRAPH_ARGMAX_REQUESTED:
            if _GRAPH_ARGMAX is None or _NB != _GRAPH_ARGMAX_ROWS or _GRAPH_ARGMAX[0].data_ptr() != _GEN_LOGITS.data_ptr():
                raise RuntimeError("graph argmax was not captured against the active verify logits")
        _g0v = globals().get("_g0_dev") or g0.float().to(dev)

        # the block's fixed staging: cache rows through copy 0, one state copy per position, the ring in copy 0
        for _sa in attn:
            _pg = _sa.w.get("compress_pages")
            if _pg is not None:
                _cp = torch.arange(_pg.shape[1], device=dev, dtype=_pg.dtype)
                _pg.copy_(_cp.unsqueeze(0).expand(_pg.shape[0], _pg.shape[1]))
                if T > _NB:
                    _pg[_NB:] = _cp + 2 * _pg.shape[1]       # padding rows: scratch copy (nobody reads)
            _rsx = _sa.w.get("req_slots")
            if _rsx is not None:
                _rsx.copy_(torch.arange(T, dtype=torch.int64, device=dev))
                _sp = _sa.w.get("state_prev")
                if _sp is not None:
                    _sp.copy_(torch.clamp(torch.arange(T, dtype=torch.int64, device=dev) - 1, min=0))
                if os.environ.get("DSV41_E2E_SENT"):   # (13.ar.288) the sentinel: where do the writes land?
                    _rsx.fill_(3); _sp.fill_(3)
                if T > _NB:
                    _rsx[_NB:] = T - 1
                _stx = _sa.w.get("cmp_state")
                if _stx is not None:
                    _stx[0].copy_(_stx[1])                   # the ring as of the eager step
        torch.cuda.synchronize(dev)
        if RANK == 0 and os.environ.get("DSV41_E2E_SPECD"):
            _sa2 = attn[2]
            print("[spec-setup] req", _sa2.w["req_slots"].tolist())
            print("[spec-setup] prev", _sa2.w["state_prev"].tolist())
            print("[spec-setup] pages[0]", _sa2.w["compress_pages"][0].tolist(), "pages[5]", _sa2.w["compress_pages"][5].tolist())
            print("[spec-setup] state copy0 %.5f copy1 %.5f" % (float(_sa2.w["cmp_state"][0].abs().mean()), float(_sa2.w["cmp_state"][1].abs().mean())))
            _sap = attn[2].w["state_prev"]
            print("[spec-setup] req final", _sa2.w["req_slots"].tolist(), "prev", _sap.tolist())

        _gpu_verify_tables = None
        _gpu_verify_tables_mode = os.environ.get("DSV41_SPEC_GPU_TABLES", "0")
        assert _gpu_verify_tables_mode in ("0", "audit", "1")
        if _gpu_verify_tables_mode != "0":
            assert T == 6 and _HP_TAB_BUF is not None and not SA_MEGA_DSM
            from spec_verify_tables_gpu import VerifyTables
            _gpu_verify_tables = VerifyTables(attn,positions,_HP_TAB_BUF,dev)

        _spec_input_mode = os.environ.get("DSV41_SPEC_INPUT_CACHE", "0")
        assert _spec_input_mode in ("0", "audit", "1")
        _spec_norm_rows = {}

        _VEVENTS = os.environ.get("DSV41_VERIFY_GPU_EVENTS", "0") == "1"
        _vev = {}
        if _VEVENTS:
            _vev["start"] = torch.cuda.Event(enable_timing=True)
            _vev["stop"] = torch.cuda.Event(enable_timing=True)
            _vev["mid"] = torch.cuda.Event(enable_timing=True)   # after the reset and its rank rendezvous
            _vev["log"] = open("/tmp/verify_events_rank%d.jsonl" % RANK, "w")

        _skip_verify_prep_sync = os.environ.get("DSV41_SPEC_SKIP_VERIFY_PREP_SYNC", "0") == "1"

        def _reset_side_begin():
            """DSV41_RESET_SIDE_EARLY: after the verify graph replay is queued on the main stream, record
            its completion event, fork the draft reset fill + ch1 rendezvous + target reset fill onto a
            dedicated side stream, and leave the main stream to wait the side event before the post graph."""
            globals()["_AFTER_TAIL_SIDE_THIS"] = False
            _dg = _draft_graph[0] if _draft_graph else None
            _ok = (_reset_side_enabled()
                   and _dg is not None and globals().get("__DRAFT_HEAD") is not None
                   and getattr(_dg, "tail_graph", None) is not None
                   and globals().get("_SRST_FILL_PLAN") is not None
                   and getattr(_dg, "_reset_plan", None) is not None)
            if not _ok:
                globals()["_RESET_SIDE_PENDING"] = False
                return False
            _rside = globals().get("_RESET_SIDE_STREAM")
            if _rside is None:
                _rside = torch.cuda.Stream(device=dev)
                globals()["_RESET_SIDE_STREAM"] = _rside
                globals()["_RESET_SIDE_EVENT"] = torch.cuda.Event()
                globals()["_RESET_VERIFY_EVENT"] = torch.cuda.Event()
                if _POST_SIDE_LATE:
                    globals()["_RESET_SIDE_DRAFT_EVENT"] = torch.cuda.Event()
            _vev = globals()["_RESET_VERIFY_EVENT"]
            _vev.record(torch.cuda.current_stream(dev))
            _rside.wait_event(_vev)
            _merge_ok = (_RESET_MERGE_FILL and _AFTER_TAIL_SIDE
                         and globals().get("_RESET_SIDE_ACTIVE")
                         and _SPEC_EARLY_DRAFT and _RESET_WAIT_LATE_ON and STEP_GEN_OFF is None
                         and not globals().get("_MOE_READY_SEND", False)
                         and globals().get("_SRST_OWNER") is not None
                         and os.environ.get("DSV41_P2P_BARRIER", "1") == "1"
                         and bool(_RESET_ACTIVE.get("enabled"))
                         and getattr(getattr(_dg, "_reset_plan", None), "n_chunks", 0) > 0)
            globals()["_SIDE_MERGED_THIS"] = bool(_merge_ok)
            globals()["_SIDE_EVENT_WAITED_EARLY"] = False
            with torch.cuda.stream(_rside):
                if _merge_ok:
                    # build (torch.cat of the descriptor arrays, first steady block only) on the side
                    # stream so the fill is ordered behind it; never on the main stream after verify.
                    _mplan = _merged_fill_plan(_dg)
                    if _mplan is None:
                        raise RuntimeError("DSV41_RESET_MERGE_FILL: merged reset plan unavailable")
                    _mplan.launch()
                    if os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0":
                        STEP_GEN.add_(1)
                    _EAGER3["reset_fn"](rendezvous=False, target_fill=False)
                    _p2p_barrier().barrier(2)
                    globals()["_AFTER_TAIL_SIDE_THIS"] = True
                    if not globals().get("_MERGED_FILL_LOGGED"):
                        globals()["_MERGED_FILL_LOGGED"] = True
                        if RANK == 0:
                            log("[reset-merge-fill] draft + target reset fill in one kernel, then STEP_GEN bump + "
                                "Engram KV fill + one barrier; RESET_SIDE_EVENT awaited before head/tail")
                else:
                    _dg.reset_fill()
                    _dg.reset_drain()
                    if _POST_SIDE_LATE:
                        globals()["_RESET_SIDE_DRAFT_EVENT"].record(_rside)
                    _srst_launch()
                # DSV41_AFTER_TAIL_SIDE=1: steady-block after-tail ordering on the side stream (hidden under
                # the post/head/tail window).  ch1 above already ordered every rank's verify complete before
                # the target fill/Engram KV fill; barrier(2) below orders every rank's target fill, bump and
                # fill before the verify replay waits RESET_SIDE_EVENT.
                if (not _merge_ok and _AFTER_TAIL_SIDE and globals().get("_RESET_SIDE_ACTIVE")
                        and _SPEC_EARLY_DRAFT and _RESET_WAIT_LATE_ON and STEP_GEN_OFF is None
                        and not globals().get("_MOE_READY_SEND", False)
                        and globals().get("_SRST_OWNER") is not None
                        and os.environ.get("DSV41_P2P_BARRIER", "1") == "1"):
                    if os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0":
                        STEP_GEN.add_(1)
                    _EAGER3["reset_fn"](rendezvous=False, target_fill=False)
                    _p2p_barrier().barrier(2)
                    globals()["_AFTER_TAIL_SIDE_THIS"] = True
                    if not globals().get("_AFTER_TAIL_SIDE_LOGGED"):
                        globals()["_AFTER_TAIL_SIDE_LOGGED"] = True
                        if RANK == 0:
                            log("[after-tail-side] STEP_GEN bump + Engram KV fill + ch2 barrier moved to the "
                                "post-verify side stream (before RESET_SIDE_EVENT)")
            globals()["_RESET_SIDE_EVENT"].record(_rside)
            globals()["_RESET_SIDE_PENDING"] = True
            if not globals().get("_RESET_SIDE_LOGGED"):
                globals()["_RESET_SIDE_LOGGED"] = True
                if RANK == 0:
                    log("[reset-side-early] draft reset fill + ch1 rendezvous + target reset fill forked after "
                        "the verify graph on a side stream; main waits it before the post-verify graph; Engram KV "
                        "fill stays after ch2")
            return True

        def _eager3_target_reset():
            """DSV41_SPEC_EAGER_GRAPHS=3: step()'s generation bump, its step reset and the reset's rank
            rendezvous, on the stream right behind the draft graph (DraftStageGraph.run calls this before it
            waits for the draft graph; at the first block, whose graphs are captured there, the loop calls it
            right after). The reset fill and the rendezvous then run under the loop's bookkeeping and step()'s
            own host work in front of the verify graph, instead of after them. The same statements in the same
            order on the stream as step() uses, behind the barrier's device-ordered stand-in
            (_eager3_draft_rendezvous). step() skips the barrier and all three once. From the second block on
            the fill is one captured replay of the same launches."""
            if globals().get("_EAGER3_GEN_DONE"):
                return                                   # already on the stream for this step
            if globals().pop("_AFTER_TAIL_SIDE_THIS", False):
                # DSV41_AFTER_TAIL_SIDE: the bump, Engram KV fills and rank barrier already ran on the side
                # stream (hidden under post/head/tail); wait its event before the verify replay queued on
                # this stream after the tail graph and take the flags step() skips.
                # DSV41_RESET_MERGE_FILL: the event was already awaited on this stream right after the
                # post-verify graph (before head/tail); skip the redundant wait node here so no stream
                # event sits between the tail graph and the next verify replay.
                _ev = globals().get("_RESET_SIDE_EVENT")
                if _ev is not None and not globals().get("_SIDE_EVENT_WAITED_EARLY"):
                    torch.cuda.current_stream(dev).wait_event(_ev)
                globals()["_SIDE_EVENT_WAITED_EARLY"] = False
                globals()["_EAGER3_GEN_DONE"] = True
                globals()["_EAGER3_RESET_DONE"] = True
                globals()["_EAGER3_DRAFT_RDV_DONE"] = True
                return
            _side_rst = bool(globals().get("_RESET_SIDE_ACTIVE"))
            if (_AFTER_TAIL_GRAPH and _side_rst and STEP_GEN_OFF is None
                    and os.environ.get("DSV41_P2P_BARRIER", "1") == "1"):
                # one graph: ch2 barrier -> STEP_GEN add -> Engram KV 0xFF fill -> ch3 barrier.
                # With RESET_WAIT_LATE the target fill event is waited on the main stream just before
                # this graph replay (the fill ran under post/head/tail), so ch3 orders it across ranks.
                if _RESET_WAIT_LATE_ON:
                    _ev = globals().get("_RESET_SIDE_EVENT")
                    if _ev is not None:
                        torch.cuda.current_stream(dev).wait_event(_ev)
                _g = globals().get("_EAGER3_AFTER_TAIL_GRAPH")
                if _g is None:
                    torch.cuda.synchronize(dev)
                    _g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(_g):
                        _eager3_draft_rendezvous()
                        if os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0":
                            STEP_GEN.add_(1)
                        _EAGER3["reset_fn"](rendezvous=False, target_fill=False)
                        _eager3_step_rendezvous()
                    globals()["_EAGER3_AFTER_TAIL_GRAPH"] = _g
                    if RANK == 0:
                        log("[after-tail-graph] ch2 -> STEP_GEN add -> Engram KV fill -> ch3 captured as one graph")
                _g.replay()
                globals()["_EAGER3_GEN_DONE"] = True
                globals()["_EAGER3_RESET_DONE"] = True
                globals()["_EAGER3_DRAFT_RDV_DONE"] = True
                return
            if _RESET_WAIT_LATE_ON and globals().get("_RESET_SIDE_ACTIVE"):
                _ev = globals().get("_RESET_SIDE_EVENT")
                if _ev is not None:
                    torch.cuda.current_stream(dev).wait_event(_ev)
            _eager3_draft_rendezvous()                   # every rank's draft graph and tail are complete
            if os.environ.get("DSV41_E2E_STEP_GEN_PIN", "0") == "0":
                STEP_GEN.add_(1)
            if STEP_GEN_OFF is not None:
                STEP_GEN_OFF.copy_(STEP_GEN).add_(GATE_GEN_OFF)
            globals()["_EAGER3_GEN_DONE"] = True
            _gkey = "_EAGER3_RESET_GRAPH_SIDE" if _side_rst else "_EAGER3_RESET_GRAPH"
            _g = globals().get(_gkey)
            if _g is None:
                if _side_rst:
                    _EAGER3["reset_fn"](rendezvous=True, target_fill=False)   # target fill is on the side stream
                    _g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(_g):
                        _EAGER3["reset_fn"](rendezvous=False, target_fill=False)
                else:
                    _EAGER3["reset_fn"]()                # this block: eager, rendezvous included, as step() does it
                    _g = torch.cuda.CUDAGraph()          # the same launches, without the rendezvous, as one replay
                    with torch.cuda.graph(_g):
                        _EAGER3["reset_fn"](rendezvous=False)
                torch.cuda.synchronize(dev)
                globals()[_gkey] = _g
            else:
                _g.replay()
                _eager3_step_rendezvous()
            globals()["_EAGER3_RESET_DONE"] = True
            globals()["_EAGER3_DRAFT_RDV_DONE"] = True   # step() skips its barrier once (the stand-in is ahead)

        def _early_draft_launch(_P, _out, _k):
            """DSV41_SPEC_EAGER3_EARLY_DRAFT: queue this block's already-prepared next draft (the head inputs
            _head_into_post_verify writes) without waiting. The loop's bookkeeping then runs under the draft."""
            _hk = globals().get("__DRAFT_HEAD")
            _dg = _draft_graph[0] if _draft_graph else None
            if _hk is None or _dg is None or getattr(_dg, "tail_graph", None) is None:
                return False
            if _HEAD_IN_POST["on"]:
                return False   # the head is already the end of the post-verify graph
            _Pn = int(_P) + int(_k)
            if (_FAST_HIST and _DHIST and _DHIST[-1][0] < _P
                    and _DHIST[-1][0] - _DHIST[0][0] + 1 == len(_DHIST)):
                _hlen = min(_W_TAB, _Pn - _DHIST[0][0] + 1)
            else:
                _hist = [p for p, _ in _DHIST if p < _P] + list(range(_P, _Pn + 1))
                _hlen = len(_hist[-_W_TAB:])
            _t_hd = time.perf_counter() if _HD_ON else None
            _anc = int(_out[_k])
            _hk.set_host(_Pn, _anc, _hash_prefix_next(_out, _k), _hlen)
            _hk.last_host = (_Pn, _anc, _hlen)
            if _FAST_EARLY_DRAFT:
                _fn = globals().get("__PV_FUSED_LAUNCH")
                _tail = _fn if _fn is not None else _device_chain_prepare(_Pn + 1)
                if (_EAGER3["on"] and _EAGER3_DRAFT_RESET_ONCE
                        and globals().get("_EAGER3_DRAFT_RESET_DONE")):
                    globals()["_EAGER3_DRAFT_RESET_DONE"] = False
                    _rq = True
                else:
                    _rq = _eager3_draft_reset_queued()
            else:
                _tail = _device_chain_prepare(_Pn + 1)
                _rq = _eager3_draft_reset_queued()
            _EARLY_DRAFT["unwaited"] = False
            if _HD_ON:
                _hd_add("ed_pre", _t_hd)
                _t_hd = time.perf_counter()
            _dg.run(None, None, prepared=True, tail=_tail, head=_hk.launch,
                    after_tail=_eager3_target_reset, reset_queued=_rq, wait=False, pre=_tail_writer_pre())
            if _HD_ON:
                _hd_add("ed_run", _t_hd)
                _pt = getattr(_dg, "_hpt", None)
                if _pt:
                    for _kk, _vv in _pt.items():
                        _hd_add_val(_kk, _vv)
                    _dg._hpt = None
            _EARLY_DRAFT["armed"] = True
            _EARLY_DRAFT["unwaited"] = True      # wait=False above: drained by wait_draft() or DSV41_SPEC_SKIP_DRAFT_WAIT
            return True

        def _eager3_post_verify(_P, _out, _draft, _precomputed):
            """DSV41_SPEC_EAGER_GRAPHS=3, plain serving path: the first launches after the verify graph.
            The accepted count comes from the two pinned copies the graphs wrote (the verify rows' argmax,
            the draft ids), by the same comparison as the loop's; the post-verify graph of that count is
            replayed at once, then the draft modules' reset fill and its rank rendezvous: the fill must be
            complete on every rank before any rank's draft graph, and every rank's verify graph is complete
            before any rank queues its fill (the draft graph of the same block has crossed ranks with every
            rank since), so the rendezvous can sit here, right after the verify graph. The loop's bookkeeping
            then runs under these. Returns k."""
            _t_post = _pt_t0()
            _pre_k = globals().pop("_EAGER3_POST_K", None)
            if _pre_k is None:
                _k = 0
                _kn = min(len(_draft), int(_ADAPT["t_cur"]) - 1)
                while _k < _kn and _out[_k] == _draft[_k]:
                    _k += 1
            else:
                _k = int(_pre_k)
            _preq = bool(globals().pop("_POSTN_PREQUEUED", False))
            if ((_FAST_EARLY_DRAFT or _FAST_POST_REPLAY) and _pre_k is not None and not _preq
                    and _POST_SIDE_LATE and not _HEAD_IN_POST["on"]
                    and (_POST_SIDE_WAIT_MERGE or _RESET_WAIT_LATE_ON)):
                _c = globals().get("_POST_SIDE_CHAIN")
                _side_rst = bool(globals().get("_RESET_SIDE_PENDING"))
                if (_c is not None and _side_rst and globals().get("_SIDE_MERGED_THIS")):
                    _post = _c.post
                    _post.precomputed = _precomputed
                    globals()["_RESET_SIDE_PENDING"] = False
                    _cs = globals().get("_POST_SIDE_CS")
                    if _cs is None:
                        _cs = torch.cuda.current_stream(dev)
                        globals()["_POST_SIDE_CS"] = _cs
                    _wev = globals()["_RESET_SIDE_EVENT"]
                    _t_pw = time.perf_counter() if _HD_ON else None
                    _wp = _HFR["side_cs_ptr"]
                    if _wp is None:
                        _wp = int(_cs.cuda_stream)
                        _HFR["side_cs_ptr"] = _wp
                    if not (_HFL_FAST is not None and _HFL_FAST.event_wait(_wev, _wp)):
                        _cs.wait_event(_wev)
                    if _HD_ON:
                        _hd_add("post_wait", _t_pw)
                    globals()["_SIDE_EVENT_WAITED_EARLY"] = True
                    globals()["_RESET_SIDE_ACTIVE"] = _side_rst
                    globals()["_EAGER3_DRAFT_RESET_DONE"] = True
                    _pt_add("post_launch", _t_post)
                    if _SPEC_EARLY_DRAFT and _EAGER3["on"] and not _EAGER3["audit"]:
                        _t_ed = _pt_t0()
                        _early_ok = _early_draft_launch(_P, _out, _k)
                        _pt_add("early_draft", _t_ed)
                        if not _early_ok:
                            globals()["_RESET_SIDE_PENDING"] = False
                            if _side_rst:
                                raise RuntimeError("DSV41_RESET_SIDE_EARLY: side reset queued without early draft launch")
                    return _k
            if _preq and _POSTN_AUDIT:
                _pno = globals().get("_POSTN_OBJ")
                if _pno is not None:
                    _dv = _pno.dbg.cpu().tolist()
                    assert _dv[0] == _k and _dv[1] == _P, ("postn device state differs", _dv, _k, _P)
            if _POST_SIDE_LATE:
                _c = globals().get("_POST_SIDE_CHAIN")
                if _c is None:
                    _c = _get_device_chain(globals().get("_VERIFY_PREP_GRAPH"))
                    globals()["_POST_SIDE_CHAIN"] = _c
            else:
                _c = _get_device_chain(globals().get("_VERIFY_PREP_GRAPH"))
            _c.post.precomputed = _precomputed
            if _HEAD_IN_POST["on"]:
                _head_into_post_verify(_c, _P, _out, _k)
            _side_rst = bool(globals().get("_RESET_SIDE_PENDING"))
            if _POST_SIDE_LATE and not _HEAD_IN_POST["on"]:
                _post = _c.post
                _pn = getattr(_post, "pin_np", None)
                if _pn is None and _post.pin is not None:
                    _pn = _post.pin.numpy()
                    _post.pin_np = _pn
                _cs = globals().get("_POST_SIDE_CS")
                if _cs is None:
                    _cs = torch.cuda.current_stream(dev)
                    globals()["_POST_SIDE_CS"] = _cs
                if _side_rst:
                    if not _preq and not (_POST_SIDE_WAIT_MERGE or _RESET_WAIT_LATE_ON):
                        _cs.wait_event(globals()["_RESET_SIDE_DRAFT_EVENT"])
                    globals()["_RESET_SIDE_PENDING"] = False
                if _preq:
                    # the device-selected wrapper (state kernel + conditional SWITCH over the per-n
                    # post graphs) was queued behind the verify replay in _block_launch; its body
                    # writes pos_dev/k_dev-equivalent outputs already. Only tables_shared once.
                    if not getattr(_post, "_ts_done", False):
                        for _d in _post.drafts:
                            _d.tables_shared = True
                        _post._ts_done = True
                else:
                    if _pre_k is not None:
                        # DSV41_POST_HOT_LAUNCH: _block_launch already wrote the pin and replayed
                        # this block's per-n graph (and set tables_shared) right after the wait.
                        pass
                    else:
                        _g = _post.graphs.get(_k + 1)
                        if _pn is not None and _g is not None:
                            _pn[0] = _P
                            _pn[1] = _k
                            if not getattr(_post, "_ts_done", False):
                                for _d in _post.drafts:
                                    _d.tables_shared = True
                                _post._ts_done = True
                            if getattr(_post, "_pin_precopy", False):
                                _post._pin_copy_host()
                            _g.replay()
                        else:
                            _post.run(_k + 1, _P, _k)
                            if _pn is not None:
                                _post._ts_done = True
                if _side_rst:
                    if globals().get("_SIDE_MERGED_THIS"):
                        # DSV41_RESET_MERGE_FILL: the side stream's single barrier event (draft + target
                        # reset fill + Engram KV fill + ch2) is awaited here, before head/tail, so the
                        # tail graph and next verify need no event wait between them.
                        _cs.wait_event(globals()["_RESET_SIDE_EVENT"])
                        globals()["_SIDE_EVENT_WAITED_EARLY"] = True
                    elif _RESET_WAIT_LATE_ON and not _HEAD_IN_POST["on"]:
                        _cs.wait_event(globals()["_RESET_SIDE_DRAFT_EVENT"])
                    else:
                        _cs.wait_event(globals()["_RESET_SIDE_EVENT"])
            else:
                if _side_rst:
                    torch.cuda.current_stream(dev).wait_event(globals()["_RESET_SIDE_EVENT"])
                    globals()["_RESET_SIDE_PENDING"] = False
                _c.post.run(_k + 1, _P, _k)
            if not _side_rst:
                _draft_graph[0].reset_fill()
                _draft_graph[0].reset_drain()
            globals()["_RESET_SIDE_ACTIVE"] = _side_rst
            globals()["_EAGER3_DRAFT_RESET_DONE"] = True   # the draft graph's run() does not repeat it
            _pt_add("post_launch", _t_post)
            if _SPEC_EARLY_DRAFT and _EAGER3["on"] and not _EAGER3["audit"]:
                _t_ed = _pt_t0()
                _early_ok = _early_draft_launch(_P, _out, _k)
                _pt_add("early_draft", _t_ed)
                if not _early_ok:
                    globals()["_RESET_SIDE_PENDING"] = False
                    if _side_rst:
                        raise RuntimeError("DSV41_RESET_SIDE_EARLY: side reset queued without early draft launch")
            return _k

        def _head_into_post_verify(_c, _P, _out, _k):
            """DSV41_SPEC_HEAD_IN_POSTVERIFY=1: the draft head graph's work becomes the end of the post-verify
            graph (draft_head_postverify.py). The next block's head inputs are known here, from the verify result:
            its last processed position is _P + k (rows _P.._P+k are accepted), its anchor the bonus _out[_k] (the
            accepted drafts are _out[:_k]), its hash prefix that of the emitted list as it will be after this block,
            its history length the number of processed positions up to P, at most the ring width (what
            _dev_hist_mirror will record). The host writes them where DraftHead.set_host writes them; the graph
            copies them to the device and runs DraftHead.launch's statements. _draft_forward_graphed then finds the
            head done for the block that follows."""
            _hk = globals().get("__DRAFT_HEAD")
            assert _hk is not None, "the draft head exists: the first block's draft forward ran before its verify"
            _Pn = _P + _k
            if (_FAST_HIST and _DHIST and _DHIST[-1][0] < _P
                    and _DHIST[-1][0] - _DHIST[0][0] + 1 == len(_DHIST)):
                _hlen = min(_W_TAB, _Pn - _DHIST[0][0] + 1)
            else:
                _hist = [p for p, _ in _DHIST if p < _P] + list(range(_P, _Pn + 1))
                _keep = _hist[-_W_TAB:]
                _hlen = len(_keep)
                assert _keep == list(range(_Pn - _hlen + 1, _Pn + 1)), (_P, _k, _keep[:1], _keep[-1:])
            _hk.set_host(_Pn, int(_out[_k]), _hash_prefix_next(_out, _k), _hlen)
            _hk.last_host = (int(_Pn), int(_out[_k]), _hlen)
            _HEAD_IN_POST["armed"] = True
            if not _HEAD_IN_POST["wrapped"]:
                from draft_head_postverify import wrap_post_verify
                wrap_post_verify(_c.post, _hk)
                _HEAD_IN_POST["wrapped"] = True
                log("[head-in-postverify] on: the draft head's work is the end of the post-verify graph; the draft "
                    "graph replays the tail alone")

        def _eager3_verify_replay():
            if _MOE_READY_SEND:
                _stream = torch.cuda.current_stream().cuda_stream
                if globals().setdefault("_MOE_READY_LAUNCH_STREAM", _stream) != _stream:
                    raise RuntimeError("MoE ready-send forbids eager3 replay on a different stream")
            """DSV41_SPEC_EAGER_GRAPHS=3: step() on the plain path once the bump, the step reset with its
            rendezvous and the barrier are on the stream ahead: the statements of step() that remain there --
            the step counter, the launch stream, the two timing events of the extra-replay diagnosis -- and the
            replay. Used only when nothing else in step() could act (see the level's conditions)."""
            _fv = _FAST_POST_REPLAY or _HOST_LOOP_TRIM
            if _fv:
                if globals().get("_EAGER3_GEN_DONE"):
                    globals()["_EAGER3_GEN_DONE"] = False
                if globals().get("_EAGER3_DRAFT_RDV_DONE"):
                    globals()["_EAGER3_DRAFT_RDV_DONE"] = False
                if globals().get("_EAGER3_RESET_DONE"):
                    globals()["_EAGER3_RESET_DONE"] = False
            else:
                _eager3_take("_EAGER3_GEN_DONE")            # what step() would skip, cleared as step() clears it
                _eager3_take("_EAGER3_DRAFT_RDV_DONE")
                _eager3_take("_EAGER3_RESET_DONE")
            _STEP_NO[0] += 1
            Lm.set_launch_stream()
            _reset_active_begin_verify()
            if _fv and _ADAPT.get("runtime", False):
                _gs = _G
                _adapt_host = False
            else:
                _adapt_host = bool(_ADAPT.get("enabled", False) and not _ADAPT.get("runtime", False))
                _adapt_t = int(_ADAPT["t_cur"]) if _adapt_host else int(T)
                _adapt_low = int(_ADAPT["t_low"])
                if _adapt_host and _adapt_t == _adapt_low:
                    _adapt_reset_variants()
                _gs = ([_ADAPT["G4"]] if (_adapt_host and _adapt_t == _adapt_low) else _G)
            _t_vr = time.perf_counter() if _HD_ON else None
            if _fv:
                _mp = _HFR["main_ptr"]
                if _mp is None:
                    _mp = int(torch.cuda.current_stream(dev).cuda_stream)
                    _HFR["main_ptr"] = _mp
                for _g in _gs:
                    if not (_HFL_FAST is not None and _HFL_FAST.graph_launch(_g, _mp)):
                        _g.replay()
                        if _HFL_FAST is not None:
                            _HFL_FAST.mark_warm(_g)
            else:
                for _g in _gs:
                    _g.replay()
            if _HD_ON:
                _hd_add("verify_replay", _t_vr)
            if _fv:
                if _RESET_ACTIVE["enabled"]:
                    _RESET_ACTIVE["next_set"] = (_RESET_ACTIVE["next_set"] + 1) % 3
            else:
                _reset_active_advance()
            if _adapt_host:
                if _adapt_t == _adapt_low:
                    _ADAPT["v_gen"] = int(_ADAPT["v_gen"]) + 1
                elif _adapt_t == int(T) and _ADAPT.get("moe6_gen") is not None:
                    _ADAPT["moe6_gen"] = int(_ADAPT["moe6_gen"]) + 1
                    _ADAPT["moe6_next_set"] = (_ADAPT["moe6_gen"] + 1) % 3

        def _block_launch(_toks, _P):
            """One launch verifying _toks (rows 0.._NB-1) at positions _P..: returns the rows' argmax."""
            _pre_t = time.perf_counter()
            assert _toks is None or len(_toks) == _NB
            assert _P + T <= attn[0].w["freqs_cis"].shape[0], "RoPE capacity exhausted before verify block"
            if (_EAGER3["on"] and globals().get("_EAGER3_RESET_DONE")
                    and not _GEN_PENDING[0] and not _POS_ADV
                    and (TABLES is None or _gpu_verify_tables is not None)):
                # DSV41_SPEC_EAGER_GRAPHS=3: nothing to prepare (the merged draft graph did it), and the bump,
                # the step reset with its rendezvous and the barrier are on the stream ahead (the loop put them
                # there); a drain here would only wait for the reset fill
                _pt_add("pre_replay", _pre_t)
                if not _ADAPT.get("runtime", False):
                    _adapt_decide(_P)
                globals()["_SPEC_GPU_TABLES_ACTIVE"] = _gpu_verify_tables is not None
                _t_rp = _pt_t0()
                try:
                    _eager3_verify_replay()
                finally:
                    globals()["_SPEC_GPU_TABLES_ACTIVE"] = False
                _pt_add("replay_call", _t_rp)
                _side_ok = _reset_side_begin()
                _pn_obj = globals().get("_POSTN_OBJ")
                _pn_use = bool(
                    _pn_obj is not None and getattr(_pn_obj, "ready", False) and _side_ok
                    and _POST_SIDE_LATE and _RESET_WAIT_LATE_ON
                    and not _HEAD_IN_POST["on"] and not _EAGER3["audit"]
                    and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
                    and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
                    and not os.environ.get("DSV41_E2E_DUMPS"))
                globals()["_POSTN_PREQUEUED"] = False
                if _pn_use:
                    # Queue the device-selected post wrapper right behind the verify graph while the
                    # host still waits only for the verify result: the event after the verify replay
                    # wakes the host at verify completion (same point as before); the wrapper and the
                    # reset side stream (queued by _reset_side_begin above) run concurrently.
                    _ev = globals().get("_POSTN_VERIFY_EVT")
                    if _ev is None:
                        _ev = torch.cuda.Event()
                        globals()["_POSTN_VERIFY_EVT"] = _ev
                    _st = torch.cuda.current_stream(dev)
                    if _ADAPT.get("enabled", False) and not _ADAPT.get("runtime", False):
                        _pn_obj.set_cap(int(_ADAPT["t_cur"]) - 1)
                    _ev.record(_st)
                    _pn_obj.launch(_st.cuda_stream)
                    globals()["_POSTN_PREQUEUED"] = True
                _t_sy = _pt_t0()
                if _pn_use:
                    _ev.synchronize()
                elif _side_ok:
                    torch.cuda.current_stream(dev).synchronize()
                else:
                    torch.cuda.synchronize(dev)
                _pt_add("sync_wait", _t_sy)
                _adapt_read_decision(_P)   # patch 03: device-written T (mapped pinned; no copy/sync)
                if not _FAST_POST_REPLAY or _RESET_ACTIVE_CHECK:
                    _reset_active_check()
                if _POST_SIDE_LATE:
                    _a = globals().get("_EAGER_ARGMAX_NP")
                    if _a is None:
                        _a = _EAGER_ARGMAX[2].numpy()
                        globals()["_EAGER_ARGMAX_NP"] = _a
                    _fp = _FAST_POST_REPLAY and _side_ok
                    if _fp and _HFR["env_ok"] is None and globals().get("_DEV_CHAIN_OBJ") is not None:
                        _HFR["env_ok"] = bool(
                            _POST_HOT_LAUNCH and _EAGER3["on"] and not _EAGER3["audit"]
                            and _SPEC_EARLY_DRAFT and not _HEAD_IN_POST["on"] and not _POSTN_DEV
                            and _DEV_CHAIN and _DEV_CHAIN_ON and _EAGER_GRAPHS_DRAFT
                            and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
                            and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
                            and not os.environ.get("DSV41_E2E_DUMPS"))
                    _fst = _HFR["st"] if (_fp and _HFR["env_ok"]) else None
                    if _fst is not None:
                        # DSV41_FAST_POST_REPLAY steady path: cached views/graphs/flags, minimal
                        # Python between the verify synchronize and the post graph launch.
                        _a_f, _hpost, _hvd, _hgraphs, _hpn, _hvd_len, _hpinpre, _hmain, _hhfl = _fst
                        _t_p1 = time.perf_counter() if _HD_ON else None
                        _hkn = int(_ADAPT["t_cur"]) - 1
                        _hnd = _hvd_len if _hvd_len < _hkn else _hkn
                        _hk = 0
                        while _hk < _hnd and _a_f[_hk] == _hvd[_hk]:
                            _hk += 1
                        _hg = _hgraphs.get(_hk + 1)
                        if _hg is not None:
                            _hpost.precomputed = _DEV_CHAIN_ON
                            _hpn[0] = _P
                            _hpn[1] = _hk
                            if _hpinpre:
                                _hpost._pin_copy_host()
                            if not (_hhfl is not None and _hhfl.graph_launch(_hg, _hmain)):
                                _hg.replay()
                                if _hhfl is not None:
                                    _hhfl.mark_warm(_hg)
                            if _HD_ON:
                                _hd_add("p1_replay", _t_p1)
                            _hout = _a_f.tolist()
                            globals()["_EAGER3_PRE_VD"] = _hvd.tolist()
                            globals()["_EAGER3_POST_K"] = _hk
                            return _hout
                    if ((_HFR["env_ok"] if _fp else
                         (_POST_HOT_LAUNCH and _EAGER3["on"] and not _EAGER3["audit"]
                          and _SPEC_EARLY_DRAFT and not _HEAD_IN_POST["on"] and not _POSTN_DEV
                          and _DEV_CHAIN and _DEV_CHAIN_ON and _EAGER_GRAPHS_DRAFT and _side_ok
                          and globals().get("_DEV_CHAIN_OBJ") is not None
                          and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
                          and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
                          and not os.environ.get("DSV41_E2E_DUMPS")))):
                        _t_p1 = time.perf_counter() if _HD_ON else None
                        _hc = globals().get("_POST_SIDE_CHAIN")
                        if _hc is None:
                            _hc = _get_device_chain(globals().get("_VERIFY_PREP_GRAPH"))
                            globals()["_POST_SIDE_CHAIN"] = _hc
                        _hpost = _hc.post
                        _hvd = globals().get("_PIN_DT_NP")
                        if _hvd is None:
                            _hvd = globals()["_DEV_CHAIN_OBJ"].pre.pin_dt.numpy()
                            globals()["_PIN_DT_NP"] = _hvd
                        _hk = 0
                        _hnd = min(int(_hvd.shape[0]), int(_ADAPT["t_cur"]) - 1)
                        while _hk < _hnd and int(_a[_hk]) == int(_hvd[_hk]):
                            _hk += 1
                        _hg = _hpost.graphs.get(_hk + 1)
                        _hpn = getattr(_hpost, "pin_np", None)
                        if _hpn is None and _hpost.pin is not None:
                            _hpn = _hpost.pin.numpy()
                            _hpost.pin_np = _hpn
                        if _hg is not None and _hpn is not None:
                            _hpost.precomputed = _DEV_CHAIN_ON
                            _hpn[0] = _P
                            _hpn[1] = _hk
                            if not getattr(_hpost, "_ts_done", False):
                                for _hd in _hpost.drafts:
                                    _hd.tables_shared = True
                                _hpost._ts_done = True
                            if getattr(_hpost, "_pin_precopy", False):
                                _hpost._pin_copy_host()
                            _t_p1r = time.perf_counter() if _HD_ON else None
                            if _fp:
                                if _HFR["main_ptr"] is None:
                                    _HFR["main_ptr"] = int(torch.cuda.current_stream(dev).cuda_stream)
                                if not (_HFL_FAST is not None and _HFL_FAST.graph_launch(_hg, _HFR["main_ptr"])):
                                    _hg.replay()
                                    if _HFL_FAST is not None:
                                        _HFL_FAST.mark_warm(_hg)
                            else:
                                _hg.replay()
                            if _HD_ON:
                                _hd_add("p1_replay", _t_p1r)
                            if _fp:
                                _HFR["st"] = (_a, _hpost, _hvd, _hpost.graphs, _hpn,
                                              int(_hvd.shape[0]), bool(_hpost._pin_precopy),
                                              _HFR["main_ptr"], _HFL_FAST)
                            # Snapshot the host views now that the post graph is queued: the early
                            # draft launch later overwrites pin_dt and the argmax buffer.
                            _hout = _a.tolist()
                            globals()["_EAGER3_PRE_VD"] = _hvd.tolist()
                            globals()["_EAGER3_POST_K"] = _hk
                            return _hout
                    if (_POST_EARLY_LAUNCH and _EAGER3["on"] and not _EAGER3["audit"]
                            and _SPEC_EARLY_DRAFT and not _HEAD_IN_POST["on"] and not _POSTN_DEV
                            and _DEV_CHAIN and _EAGER_GRAPHS_DRAFT
                            and globals().get("_DEV_CHAIN_OBJ") is not None):
                        _vd_np0 = globals().get("_PIN_DT_NP")
                        if _vd_np0 is None:
                            _vd_np0 = _DEV_CHAIN_OBJ.pre.pin_dt.numpy()
                            globals()["_PIN_DT_NP"] = _vd_np0
                        # Snapshot the host views before the early draft launch can queue the next block's
                        # tail/verify work (which overwrites pin_dt and later the argmax buffer).
                        _a_list = _a.tolist()
                        globals()["_EAGER3_PRE_VD"] = _vd_np0.tolist()
                        _eager3_post_verify(_P, _a, _vd_np0, _DEV_CHAIN_ON)
                        globals()["_EAGER3_POST_DONE"] = True
                        return _a_list
                    return _a.tolist()
                return [int(v) for v in _EAGER_ARGMAX[2].tolist()]   # the graph's tail filled the pinned copy
            # (fix 13.ar.288) DO NOT set _GEN_PENDING: step() then runs positions.add_(1) (the gen loop's own
            # advance), and the rows would be verified at p+1 -- the measured symptom was the row 0 of a block
            # reading an even position (no ckv fire, an empty group row, the state slots parity-flipped).
            _prep_graph = globals().get("_VERIFY_PREP_GRAPH")
            if (_prep_graph is None and os.environ.get("DSV41_VERIFY_PREP_GRAPH", "1") == "1"
                    and _gpu_verify_tables is not None):
                # (13.ar.456) the whole input preparation + table update in one replay
                from verify_prep_graph import VerifyPrepGraph
                _prep_graph = VerifyPrepGraph(_emb_dev, _g0v, cfg["norm_eps"], x, zeros_R,
                                              attn[0], _gpu_verify_tables, dev, T, HC, HID)
                globals()["_VERIFY_PREP_GRAPH"] = _prep_graph
            if _toks is None:
                _chain = _get_device_chain(_prep_graph)
                if os.environ.get("DSV41_DEVICE_CHAIN_MERGE_DRAFT", "1") != "1":
                    _prep_graph.pos.fill_(_P)
                    _chain.pre.set_inputs(_DEV_INPUT["anchor"], _DEV_INPUT["prefix"])
                    _chain.pre.run()
                # Merged mode: those inputs were set and the pre-verify work was
                # replayed together with the draft stages, before this call.
                if os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") == "1":
                    torch.cuda.synchronize(dev)
                    _dl = DRAFT_MOE[-1].w["logits"]
                    _prev_t = torch.tensor([int(_DEV_INPUT["anchor"])], dtype=torch.long, device=dev)
                    _ref_dt = []
                    for _j in range(_NB - 1):
                        _lg = _dl[_j].float() + torch.mv(globals()["_MW2"],
                                                         globals()["_MW1"].index_select(0, _prev_t).squeeze(0))
                        _prev_t = torch.argmax(_lg)[None]
                        _ref_dt.append(int(_prev_t.item()))
                    _got_dt = _chain.pre.dt.tolist()
                    assert _ref_dt == _got_dt, "device-chain Markov ids differ at P%d: %s vs %s" % (_P, _got_dt, _ref_dt)
                    _ref_toks = ([_DEV_INPUT["anchor"]] + _ref_dt + [_ref_dt[-1]] * _NB)[:_NB]
                    for _host, _v in _spec_eg.rows_for(_DEV_INPUT["prefix"], _ref_toks).items():
                        if _host in EG_EMB:
                            assert torch.equal(_v, EG_EMB[_host][:_v.shape[0]]), "device-chain Engram rows differ (host %d)" % _host
                    for _t, _tok in enumerate(_ref_toks):
                        _ev = _emb_dev[_tok].float()
                        _xn = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0v).to(dtype=torch.bfloat16)
                        assert torch.equal(x[_t], _xn) and torch.equal(zeros_R[_t], _emb_dev[_tok].expand(HC, HID)),                             "device-chain verify input row %d differs" % _t
                    log("[device-chain] P%d pre-verify audit bit-equal, draft %s" % (_P, _ref_dt))
            elif _prep_graph is not None:
                _prep_graph.run(_toks, _P)
            _cached_input = None
            if _prep_graph is None and _spec_input_mode != "0":
                for _tok in _toks:
                    if int(_tok) not in _spec_norm_rows:
                        _ev = _emb_dev[_tok].float()
                        _norm = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0v).to(dtype=torch.bfloat16)
                        _spec_norm_rows[int(_tok)] = _norm.detach().clone()
                _normed = torch.stack([_spec_norm_rows[int(_tok)] for _tok in _toks])
                _token_ids = torch.tensor(_toks,dtype=torch.int64,device=dev)
                _raw = torch.index_select(_emb_dev,0,_token_ids)
                _streams = _raw[:,None,:].expand(_NB,HC,HID)
                if _spec_input_mode == "audit":
                    _cached_input = (_normed.clone(),_streams.clone())
                else:
                    x[:_NB].copy_(_normed)
                    zeros_R[:_NB].view(_NB,HC,HID).copy_(_streams)
                    if "x" in attn[0].w:
                        attn[0].w["x"].view(T,HID)[:_NB].copy_(_normed)
                    for _nm in ("streams","R"):
                        if _nm in attn[0].w:
                            _tb = attn[0].w[_nm]
                            if _tb.numel()==T*HC*HID:
                                _tb.view(T,HC,HID)[:_NB].copy_(_streams)
            if _prep_graph is None and _spec_input_mode != "1":
                for _t, _tok in enumerate(_toks):
                    _ev = _emb_dev[_tok].float()
                    _xn = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0v).to(dtype=torch.bfloat16)
                    x[_t].copy_(_xn)
                    zeros_R[_t].copy_(_emb_dev[_tok].expand(HC, HID))
                    if "x" in attn[0].w:
                        attn[0].w["x"].view(T, HID)[_t].copy_(_xn)
                    for _nm in ("streams", "R"):
                        if _nm in attn[0].w:
                            _tb = attn[0].w[_nm]
                            if _tb.numel() == T * HC * HID:
                                _tb.view(T, HC, HID)[_t].copy_(_emb_dev[_tok].expand(HC, HID))
                    if _gpu_verify_tables_mode != "1":
                        positions[_t] = _P + _t
            elif _gpu_verify_tables_mode != "1":
                positions[:_NB].copy_(torch.arange(_P,_P+_NB,dtype=positions.dtype,device=dev))
            if _cached_input is not None:
                assert torch.equal(x[:_NB],_cached_input[0]), "cached scalar norm differs from original formula"
                assert torch.equal(zeros_R[:_NB].view(_NB,HC,HID),_cached_input[1]), "cached embedding streams differ"
            if _gpu_verify_tables_mode != "1":
                for _sa in attn:
                    Lm.attn_demo.compress_lengths(_sa.w, _sa.ratio)
            if _HP_TAB_PIN is not None and _gpu_verify_tables_mode != "1":
                _w = _W_TAB
                _loc, _rows = [], []
                for _t in range(T):
                    if _t < _NB:
                        _loc.append(_w + _t)
                        # (fix 13.ar.286) position _P ALWAYS comes from the staging row W+0 -- this launch writes
                        # it; the ring then holds _P-1 down. The earlier table took position _P from the ring,
                        # which only works for the first block (the eager step had written it).
                        _rows += [_w + _j for _j in range(_t, -1, -1)]
                        _rows += [((_P - 1 - _j) % _w) for _j in range(_w - _t - 1)]
                    else:
                        _loc.append(7 * _w + _t)
                        _rows += [_w + _t] * _w
                _HP_TAB_PIN.copy_(torch.tensor(_loc + _rows, dtype=torch.int32))
            if _gpu_verify_tables is not None and _prep_graph is None:
                _expected_tables = None
                if _gpu_verify_tables_mode == "audit":
                    _expected_tables = (positions.clone(),_HP_TAB_PIN.to(dev),
                                        [(v,v.clone()) for v,_,_ in _gpu_verify_tables.values])
                _gpu_verify_tables(_P)
                if _expected_tables is not None:
                    _ok = torch.equal(positions,_expected_tables[0]) and torch.equal(_HP_TAB_BUF,_expected_tables[1])
                    _ok = _ok and all(torch.equal(v,old) for v,old in _expected_tables[2])
                    _all = [None]*WORLD
                    dist.all_gather_object(_all,_ok,group=GROUP)
                    assert all(_all), "GPUverifytablesdifferfromexacthostformula"
            if _toks is None:
                pass   # the Engram rows were produced inside the pre-verify graph
            elif _spec_eg is not None:
                _spec_engram_candidates(list(_toks))
            elif EG_ON:
                raise RuntimeError("spec verify requires actual-history Engram inputs; fixture-by-position is invalid after rejected drafts")
            # step() already drains the device for _GEN_N > 0, before its existing
            # rank barrier, reset, and graph replay. Keep the outer drain for the
            # event attribution mode (its start event follows verify preparation).
            if not _skip_verify_prep_sync or _VEVENTS or _GEN_N <= 0:
                torch.cuda.synchronize(dev)
            globals()["_SPEC_GPU_TABLES_ACTIVE"] = _gpu_verify_tables is not None
            _syn_t = time.perf_counter()
            _wait_t = 0.0
            try:
                if _VEVENTS:
                    _pre_host = (_syn_t - _pre_t) * 1e3
                    _vev["start"].record()
                    step()
                    _vev["stop"].record()
                else:
                    step()
            finally:
                globals()["_SPEC_GPU_TABLES_ACTIVE"] = False
            if _VEVENTS:
                _drain_t = time.perf_counter()
            if _GRAPH_ARGMAX_REQUESTED:
                if not _G or _GRAPH_ARGMAX[0].data_ptr() != _GEN_LOGITS.data_ptr():
                    raise RuntimeError("graph argmax replay lost its captured logits binding")
                # _G replays on this thread's current stream; step() does not switch it.
                _GRAPH_ARGMAX[3].record(torch.cuda.current_stream(dev))
                _GRAPH_ARGMAX[3].synchronize()
            if not _GRAPH_ARGMAX_REQUESTED or _VEVENTS or os.environ.get("DSV41_NCU_MOE_OPERANDS"):
                torch.cuda.synchronize(dev)
            if _VEVENTS:
                _gpu_ms = _vev["start"].elapsed_time(_vev["stop"])
                _vev["log"].write('{"block":%d,"prep_ms":%.3f,"reset_ms":%.3f,"gpu_ms":%.3f,"drain_ms":%.3f}\n'
                                  % (_P, _pre_host, _vev["start"].elapsed_time(_vev["mid"]), _gpu_ms, (time.perf_counter() - _drain_t) * 1e3))
                _vev["log"].flush()
            if os.environ.get("DSV41_NCU_MOE_OPERANDS") and int(_P) in (27997,28001):
                _dir = os.environ["DSV41_NCU_MOE_OPERANDS"]
                os.makedirs(_dir,exist_ok=True)
                for _li in (0,13,20,39):
                    # This validated path binds MoE x to the attention's x_out.
                    # Check the live pointer rather than trusting named stand-ins.
                    _input = attn[_li].w["x_out"]
                    assert int(moe[_li].sk.get_binding("x")) == _input.data_ptr(), (_li,"MoEinputbindingchanged")
                    _dst = os.path.join(_dir,"P%d_L%d_rank%d.pt" % (_P,_li,RANK))
                    if not os.path.exists(_dst):
                        torch.save(dict(x=_input.detach().cpu(),positions=positions.detach().cpu(),layer=_li,rank=RANK,
                                        flags=moe[_li].flags,
                                        environment={k:v for k,v in os.environ.items() if k.startswith(("DSV41_MOE_","DSV41_MEGA_","STATIC_RING_"))},
                                        routed_rows=moe[_li].sk.read(0,"buf:routed_rows")),_dst)
            if os.environ.get("DSV41_SPEC_BATCH_ARGMAX", "0") == "1":
                if _EAGER_GRAPHS_ON:
                    # DSV41_SPEC_EAGER_GRAPHS: the verify graph's tail took the argmax and copied it to pinned
                    # memory; step() above has waited for the graph
                    _predictions = _EAGER_ARGMAX[2].tolist()
                else:
                    _predictions = (_GRAPH_ARGMAX[2].tolist() if _GRAPH_ARGMAX_REQUESTED
                                    else torch.argmax(_GEN_LOGITS[:_NB], dim=1).cpu().tolist())
                if os.environ.get("DSV41_SPEC_ARGMAX_AUDIT", "0") == "1":
                    _old = [int(torch.argmax(_GEN_LOGITS[_t]).item()) for _t in range(_NB)]
                    assert _predictions == _old, "batched argmax differs from per-row greedy tie break"
                return [int(v) for v in _predictions]
            return [int(torch.argmax(_GEN_LOGITS[_t]).item()) for _t in range(_NB)]

        def _valid_index_rows(_tensor, _valid):
            # Index KV is page-packed: [128*64 data bytes |128*4 scale bytes],
            # not physically interleaved [128,68]. Compare only logical rows.
            _cap = _tensor.shape[1]
            _valid = min(int(_valid), int(_cap))
            _pages = _tensor.contiguous().view(torch.uint8).reshape(-1, 128 * 68)
            _data = _pages[:, :128*64].reshape(-1, 64)[:_valid]
            _scale = _pages[:, 128*64:].reshape(-1, 4)[:_valid]
            return torch.cat((_data, _scale), dim=1)

        _gpu_commit_mode = os.environ.get("DSV41_SPEC_GPU_COMMIT", "0")
        assert _gpu_commit_mode in ("0", "audit", "1")
        _gpu_commit = None
        if _gpu_commit_mode != "0":
            from target_commit_gpu import TargetCommit
            _gpu_commit = TargetCommit(attn, dev)

        def _commit_host(_P, _k):
            """The accepted rows 0.._k: the state copy _k becomes the ring (copy 0); their window staging rows go
            to the ring at position % W. The compressed chains need no commit: they are position-addressed, and the
            next block re-verifies the same positions and overwrites the rejected groups' rows (its cc waits cover
            the whole launch)."""
            for _sa in attn:
                _st = _sa.w.get("cmp_state")
                if _st is not None:
                    # Each staged compressor copy writes only (P+j)%ratio.
                    # Copying the whole final copy also copied an unwritten/stale
                    # opposite parity. Commit the last accepted writer per parity.
                    for _parity in range(_st.shape[1]):
                        _writers = [j for j in range(_k + 1) if (_P + j) % _st.shape[1] == _parity]
                        if _writers:
                            _st[0, _parity].copy_(_st[_writers[-1], _parity])
                _wc = _sa.w.get("window_cache")
                if _wc is not None:
                    _flat = _wc.view(-1, _wc.shape[-1])
                    for _j in range(_k + 1):
                        _flat[(_P + _j) % _W_TAB].copy_(_flat[_W_TAB + _j])
            torch.cuda.synchronize(dev)

        def _commit(_P, _k):
            if _gpu_commit is None:
                return _commit_host(_P, _k)
            _expected = []
            if _gpu_commit_mode == "audit":
                _commit_host(_P, _k)
                # Idempotentcopies:GPUimplementationmustpreserveentireeffective
                # tensors,notjustthenewrows.Noarithmetic/toleranceshere.
                _seen = set()
                for _sa in attn:
                    for _name in ("window_cache", "cmp_state"):
                        _ten = _sa.w.get(_name)
                        if torch.is_tensor(_ten) and _ten.data_ptr() not in _seen:
                            _seen.add(_ten.data_ptr()); _expected.append((_ten,_ten.clone()))
            _gpu_commit(_P, _k)
            torch.cuda.synchronize(dev)
            if _expected:
                _ok = all(torch.equal(_live,_old) for _live,_old in _expected)
                _all = [None]*WORLD
                dist.all_gather_object(_all,_ok,group=GROUP)
                assert all(_all), "GPUcopycommitdiffersfromhostoracle"

        _p0 = int(positions[0].item())                        # the eager step's position (27992)
        _tok0 = int(torch.argmax(_GEN_LOGITS[0]).item())      # the token after the eager step
        _GOLD = [201] + _fl            # 201: the eager step s token; _fl: the tokens forced into the steps after it
        _emitted = [_tok0]
        _PERF = []
        _SPEC_DYNAMIC_EG = os.environ.get("DSV41_E2E_SPEC_DYNAMIC_EG", "1") != "0"
        _spec_eg = None
        if EG_ON and _SPEC_DYNAMIC_EG:
            from spec_engram_inputs import SpecEngramInputs
            _engram_impl = os.environ.get("DSV41_SPEC_ENGRAM_IMPL", "scalar")
            assert _engram_impl in ("scalar", "batched_mmap", "audit", "gpu_sharded")
            if _engram_impl in ("batched_mmap", "audit"):
                from spec_engram_inputs_fast import BatchedSpecEngramInputs
            elif _engram_impl == "gpu_sharded":
                from spec_engram_inputs_gpu import GpuSpecEngramInputs
            assert len(ids) == pos, "spec Engram prompt must match the prefill dump's token count"
            if _engram_impl == "gpu_sharded":
                _spec_eg = GpuSpecEngramInputs(a.checkpoint, tok, dev, GROUP)
            else:
                _spec_eg = (SpecEngramInputs if _engram_impl == "scalar" else BatchedSpecEngramInputs)(a.checkpoint, tok, dev)
            _gpu_eg_audit = _engram_impl == "gpu_sharded" and os.environ.get("DSV41_SPEC_ENGRAM_GPU_AUDIT", "0") == "1"
            _spec_eg_oracle = SpecEngramInputs(a.checkpoint, tok, "cpu") if (_engram_impl == "audit" or _gpu_eg_audit) else None
            if os.environ.get("DSV41_SPEC_ENGRAM_SKIP_FIXTURE", "0") == "1":
                _eg_gate = "skipped (DSV41_SPEC_ENGRAM_SKIP_FIXTURE=1)"
            else:
                _eg_gate = _spec_eg.assert_fixture(ids, dec_tok, {
                    host: os.path.join(PRE, "layers", "step1", "L%02d_eg_emb.f32" % layer)
                    for host, layer in EG_HOST.items() if layer < a.layers})
            if RANK == 0:
                log("[spec-engram] initial fixture bit-equal: %s" % _eg_gate)
        _reference_path = os.environ.get("DSV41_E2E_SPEC_REFERENCE")
        _spec_ref_ids = json.load(open(_reference_path)) if _reference_path else None
        if _spec_ref_ids is not None:
            assert int(_spec_ref_ids[0]) == int(dec_tok)
            if RANK == 0:
                _v0, _i0 = torch.topk(_GEN_LOGITS[0].float(), 5)
                _r0 = int(_spec_ref_ids[1])
                log("[tok0] predicted %d reference %d logit(reference) %.3f top5 %s" % (
                    int(_tok0), _r0, float(_GEN_LOGITS[0].float()[_r0]),
                    [(int(a), round(float(b), 3)) for a, b in zip(_i0.tolist(), _v0.tolist())]))
            assert int(_spec_ref_ids[1]) == int(_tok0)

        def _spec_engram_candidates(_toks):
            if _spec_eg is None:
                return
            # The outstanding bonus is not target-processed yet. Rejected candidates
            # never enter the next call's history.
            # (13.ar.450) the hash reads only the last n-1 tokens. Building the
            # whole prompt list per block is O(prompt) Python work for nothing;
            # the suffix is taken from the same concatenation order instead.
            _tail_n = _spec_eg.layout.max_ngram_size - 1
            _tail_on = os.environ.get("DSV41_SPEC_ENGRAM_TAIL", "1") == "1"
            if _tail_on and _spec_eg_oracle is None:
                _k, _hash_prefix = _tail_n, []
                if _k and len(_emitted) > 1:
                    _take = list(_emitted[-min(_k, len(_emitted) - 1) - 1:-1])
                    _hash_prefix = _take
                    _k -= len(_take)
                if _k:
                    _hash_prefix = [int(dec_tok)] + _hash_prefix
                    _k -= 1
                if _k:
                    _hash_prefix = list(ids[-_k:]) + _hash_prefix
                _prefix = None
            else:
                _prefix = list(ids) + [int(dec_tok)] + list(_emitted[:-1])
                _hash_prefix = _prefix[-_tail_n:] if (_tail_n and _tail_on) else _prefix
            _eg_rows_now = _spec_eg.rows_for(_hash_prefix, _toks)
            if _spec_eg_oracle is not None:
                assert _prefix is not None, "an oracle needs the full prefix"
                _expected_rows = _spec_eg_oracle.rows_for(_prefix, _toks)
                for _host, _values in _eg_rows_now.items():
                    assert torch.equal(_values.cpu(), _expected_rows[_host]), "batched Engram differs from scalar actual-history oracle at host%d" % _host
            for _host, _values in _eg_rows_now.items():
                if _host in EG_EMB and _host < a.layers:
                    EG_EMB[_host][:len(_toks)].copy_(_values)

        _DEV_CHAIN = _dev_chain_default() == "1"
        _DEV_INPUT = {}
        _EAGER_GRAPHS_DRAFT = (_EAGER_GRAPHS_ON and _DEV_CHAIN
                               and os.environ.get("DSV41_DEVICE_CHAIN_MERGE_DRAFT", "1") == "1"
                               and os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1"
                               and os.environ.get("DSV41_DRAFT_PREP_KERNEL", "1") == "1"
                               and os.environ.get("DSV41_DRAFT_TABLES_GPU", "1") == "1"
                               and os.environ.get("DSV41_E2E_TFORCE", "0") == "0"
                               and os.environ.get("DSV41_E2E_DRAFT_CTL", "0") == "0"
                               and os.environ.get("DSV41_DRAFT_AUDIT", "0") != "1")
        if _EAGER_GRAPHS_ON and RANK == 0:
            log("[eager-graphs] on (%s): verify argmax tail, post-verify pinned inputs; draft head graph %s; "
                "resets and step barrier inside the graphs %s"
                % (_EAGER_GRAPHS, "on" if _EAGER_GRAPHS_DRAFT else "off (not this configuration)",
                   _EAGER_GRAPHS_2))
            if (_SPEC_PREVERIFY_FUSED or _SPEC_MARKOV_KERNEL != "0") and RANK == 0 and not _EAGER_GRAPHS_DRAFT:
                log("[preverify-fused] requested (DSV41_SPEC_PREVERIFY_FUSED=%d, DSV41_SPEC_MARKOV_KERNEL=%d) but "
                    "ignored: both need the device chain with the draft head graph (DSV41_SPEC_EAGER_GRAPHS and "
                    "DSV41_DRAFT_GRAPH), which this configuration does not run"
                    % (int(_SPEC_PREVERIFY_FUSED), int(_SPEC_MARKOV_KERNEL)))

        _HP_CACHE = {"n": None, "on": None}

        def _hash_prefix_list(_emitted_of=None):
            """The n-1 tokens before the verify rows: the same suffix as the tail
            path of _spec_engram_candidates. _emitted_of: the emitted list to read
            (DSV41_SPEC_HEAD_IN_POSTVERIFY: the list as it will be after this block)."""
            assert _spec_eg is not None and _spec_eg_oracle is None
            if _HP_CACHE["n"] is None:
                _HP_CACHE["on"] = os.environ.get("DSV41_SPEC_ENGRAM_TAIL", "1") == "1"
                _HP_CACHE["n"] = _spec_eg.layout.max_ngram_size - 1
            assert _HP_CACHE["on"]
            _tail_n = _HP_CACHE["n"]
            if (_HOST_LOOP_TRIM and _emitted_of is None and _tail_n and _tail_n > 0
                    and len(_emitted) - 1 >= _tail_n):
                return _emitted[-_tail_n - 1:-1]
            _k, _prefix = _tail_n, []
            _em = _emitted if _emitted_of is None else _emitted_of
            if _k and len(_em) > 1:
                _take = list(_em[-min(_k, len(_em) - 1) - 1:-1])
                _prefix = _take
                _k -= len(_take)
            if _k:
                _prefix = [int(dec_tok)] + _prefix
                _k -= 1
            if _k:
                _prefix = list(ids[-_k:]) + _prefix
            return _prefix

        def _hash_prefix_next(_out, _k):
            """_hash_prefix_list of (emitted + out[:_k+1]) without copying the whole emitted list:
            only the last tail_n+1 emitted tokens and the block's out[:k+1] can enter the suffix."""
            _tn = _HP_CACHE["n"]
            if _tn is None:
                _hash_prefix_list()
                _tn = _HP_CACHE["n"]
            if ((_FAST_EARLY_DRAFT or _HOST_LOOP_TRIM) and _tn is not None and _tn > 0
                    and type(_out) is list):
                _k = int(_k)
                _ne = len(_emitted)
                if _ne + _k >= _tn:
                    if _k >= _tn:
                        return _out[_k - _tn:_k]
                    return _emitted[_ne - (_tn - _k):] + _out[:_k]
            _suf = list(_emitted[-(_tn + 1):]) + [int(v) for v in _out[:_k + 1]]
            return _hash_prefix_list(_suf)

        def _get_device_chain(prep):
            _c = globals().get("_DEV_CHAIN_OBJ")
            if _c is not None:
                return _c
            from types import SimpleNamespace
            from device_chain_graph import PreVerify, PostVerify
            from prefix_kv_graph import PrefixKvGraph
            assert (_gpu_commit is not None and _gpu_commit_mode == "1"
                    and _draft_kv_mode == "writer" and _draft_graph_mode
                    and _gpu_verify_tables_mode == "1" and _spec_input_mode == "1"
                    and os.environ.get("DSV41_PREFIX_KV_GRAPH", "1") == "1"
                    and _draft_refill_mode == "incremental" and _draft_ring_initialized[0]
                    and T == _NB and not _GRAPH_ARGMAX_REQUESTED), "device chain needs the validated graph path"
            if globals().get("_MW1") is None:
                from safetensors import safe_open as _so
                with _so(os.path.join(a.checkpoint, idx["mtp.2.markov_head.embed.weight"]), "pt") as _h:
                    globals()["_MW1"] = _h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).float()
                with _so(os.path.join(a.checkpoint, idx["mtp.2.markov_head.head.weight"]), "pt") as _h:
                    globals()["_MW2"] = _h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).float()
            _sources = []
            for _L in (37, 38, 39):
                _w = moe[_L - 1].w
                _sources.append(_w["streams_eg"] if "streams_eg" in _w else _w["streams_out"])
            _kv = PrefixKvGraph(_DRAFT_KV_WRITERS,
                                torch.empty(T, HID, dtype=torch.bfloat16, device=dev),
                                torch.empty(T, dtype=torch.int32, device=dev), dev)
            # DSV41_SPEC_MARKOV_BF16: the checkpoint's bf16 markov weights (the fp32 globals above are exact widenings,
            # so this cast reproduces the checkpoint values) for preverify_fused's bit-exact bf16 kernel; the fp32
            # globals stay for the fallback, audit (line ~5446) and draft_small_grid paths.
            _mw1_bf, _mw2_bf = globals().get("_MW1_BF"), globals().get("_MW2_BF")
            if _mw1_bf is None and os.environ.get("DSV41_SPEC_MARKOV_BF16", "0") == "1":
                _mw1_bf = globals()["_MW1"].to(torch.bfloat16).contiguous()
                _mw2_bf = globals()["_MW2"].to(torch.bfloat16).contiguous()
                globals()["_MW1_BF"], globals()["_MW2_BF"] = _mw1_bf, _mw2_bf
            _pre = PreVerify(_spec_eg, EG_EMB, a.layers, globals()["_MW1"], globals()["_MW2"],
                             DRAFT_MOE[-1].w["logits"], T, prep, prep.pos,
                             mw1_bf=_mw1_bf if os.environ.get("DSV41_SPEC_MARKOV_BF16", "0") == "1" else None,
                             mw2_bf=_mw2_bf if os.environ.get("DSV41_SPEC_MARKOV_BF16", "0") == "1" else None)
            _postn = None
            if _POSTN_DEV and not _HEAD_IN_POST["on"] and globals().get("_EAGER_ARGMAX") is not None:
                try:
                    from postn_graph import PostNState
                    _postn = PostNState(dev, globals()["_EAGER_ARGMAX"][1], _pre.dt, _pre.prep.pos,
                                        T, _pre.n_draft, dbg=_POSTN_AUDIT)
                    globals()["_POSTN_OBJ"] = _postn
                    if RANK == 0:
                        log("[postn] device post-verify wrapper requested (DSV41_POSTN_DEV=1, audit=%d)"
                            % int(_POSTN_AUDIT))
                except Exception as _e:
                    _postn = None
                    if RANK == 0:
                        log("[postn] disabled at init: %r" % (_e,))
            _post = PostVerify(_gpu_commit, _DRAFT_KV_TABLES, _DRAFT_KV_WRITERS, _kv, W_PROJ, MN_W, cfg["norm_eps"],
                               T, _W_TAB, globals().get("_QD6_BUF"), _sources, pinned=_EAGER_GRAPHS_ON,
                               proj=globals().get("PROJ_FP8"), postn=_postn,
                               pos_src=(positions if os.environ.get("DSV41_POST_POS_FROM_VERIFY", "0") == "1" else None),
                               proj_shard=globals().get("PROJ_SHARD"))
            _c = SimpleNamespace(pre=_pre, post=_post)
            globals()["_DEV_CHAIN_OBJ"] = _c
            log("[device-chain] ready: precompute=%s" % (_DEV_CHAIN_ON,))
            return _c

        def _device_chain_prepare(_P):
            """Merged draft + pre-verify graph: inputs of the pre-verify work, set
            before the draft replay. Returns the work to capture after the draft."""
            _fn = globals().get("__PV_FUSED_LAUNCH")
            if _fn is not None:
                return _fn
            _pg = globals().get("_VERIFY_PREP_GRAPH")
            if _pg is None:
                from verify_prep_graph import VerifyPrepGraph
                _pg = VerifyPrepGraph(_emb_dev, _g0v, cfg["norm_eps"], x, zeros_R,
                                      attn[0], _gpu_verify_tables, dev, T, HC, HID)
                globals()["_VERIFY_PREP_GRAPH"] = _pg
            _c = _get_device_chain(_pg)
            if _ADAPT.get("enabled", False) and _ADAPT.get("runtime", False):
                _pn0 = globals().get("_POSTN_OBJ")
                if _pn0 is not None:
                    if hasattr(_pn0, "cap_dev"):
                        _pn0.cap_dev = _ADAPT["cap_dev"]   # patch 03: decision kernel writes max_draft = T-1
                    else:
                        _ADAPT["enabled"] = False
                        _ADAPT["host_wait"] = False
                        _ADAPT["t_cur"] = int(T)
                        if RANK == 0:
                            log("[adapt-t] runtime disabled: POSTN_DEV PostNState lacks cap_dev (apply patch 02)")
            if _EAGER_GRAPHS_DRAFT:
                if _SPEC_PREVERIFY_FUSED or _SPEC_MARKOV_KERNEL != "0":
                    _tail = _preverify_fused_launch(_c)
                else:
                    _tail = _c.pre._launch   # DSV41_SPEC_EAGER_GRAPHS: the draft graph's head (DraftHead) writes these inputs
                if _ADAPT.get("enabled", False):
                    _dec = None
                    try:
                        _sc = _adapt_get_scorer(_c)
                        if _ADAPT.get("runtime", False):
                            _dec = _adapt_get_decision(_sc)
                    except Exception as _e:
                        _ADAPT["enabled"] = False
                        _ADAPT["host_wait"] = False
                        _ADAPT["t_cur"] = int(T)
                        if RANK == 0:
                            log("[adapt-t] disabled at scorer init: %r" % (_e,))
                        return _tail
                    _ipvf = False
                    if _dec is not None and os.environ.get("DSV41_ADAPT_IN_PVF", "0") == "1":
                        try:
                            _fobj = globals().get("__PV_FUSED")
                            if _fobj is None or not _fobj.configure_adapt(_sc):
                                raise RuntimeError("preverify_fused tail not built")
                            _ipvf = True
                        except Exception as _e:
                            _ipvf = False
                            if RANK == 0:
                                log("[adapt-t] DSV41_ADAPT_IN_PVF=1 disabled (Triton scorer node stays): %r"
                                    % (_e,))
                        if _ipvf and RANK == 0:
                            log("[adapt-t] scorer+decision fused into pv_tail_fused3 grid (+1 CTA, "
                                "DSV41_ADAPT_IN_PVF=1): the separate _adapt_fused_kernel node is removed")
                    _ov = False
                    if (not _ipvf and _dec is not None
                            and os.environ.get("DSV41_ADAPT_OVERLAP", "0") == "1"):
                        try:
                            _fobj = globals().get("__PV_FUSED")
                            if _fobj is None:
                                raise RuntimeError("preverify_fused tail not built")
                            def _do_adapt(_sc=_sc, _dec=_dec):
                                _sc.run()
                                _dec.launch()
                            _fobj.set_adapt_overlap(_do_adapt)
                            _ov = True
                        except Exception as _e:
                            _ov = False
                            if RANK == 0:
                                log("[adapt-t] DSV41_ADAPT_OVERLAP=1 disabled (serial scorer node stays): %r"
                                    % (_e,))
                        if _ov and RANK == 0:
                            log("[adapt-t] scorer+decision on a side stream after the Markov chain "
                                "(overlaps pv_tail_prefetch + pv_tail_fused3, DSV41_ADAPT_OVERLAP=1)")
                    if _dec is not None:
                        if _ipvf:
                            def _tail_adapt(_base=_tail, _sc=_sc, _dec=_dec):
                                _base()   # pv_tail_fused3_adapt: the +1 block scores and decides T
                                if getattr(_sc, "score_host_ptr_t", None) is None:
                                    _sc.pin_score.copy_(_sc.score_dev, non_blocking=True)
                        elif _ov:
                            def _tail_adapt(_base=_tail):
                                # launch() forks _do_adapt (scorer+decision) after the Markov chain on
                                # its side stream, concurrent with pv_tail_prefetch/pv_tail_fused3, and
                                # joins it before the tail graph ends.
                                _base()
                        else:
                            def _tail_adapt(_base=_tail, _sc=_sc, _dec=_dec):
                                _base()
                                _sc.run()
                                _dec.launch()   # patch 03: rows_dev/cap_dev/t_host = decided T
                    else:
                        def _tail_adapt(_base=_tail, _sc=_sc):
                            _base()
                            _sc.run()
                    globals()["__PV_FUSED_LAUNCH"] = _tail_adapt
                    return _tail_adapt
                return _tail
            _pg.pos.fill_(_P)
            _c.pre.set_inputs(_DEV_INPUT["anchor"], _DEV_INPUT["prefix"])
            return _c.pre._launch

        def _preverify_fused_launch(_c):
            """DSV41_SPEC_PREVERIFY_FUSED / DSV41_SPEC_MARKOV_KERNEL: the tail graph's pre-verify work as
            preverify_fused.PreVerifyFused writes it (see there)."""
            _f = globals().get("__PV_FUSED")
            if _f is None:
                from preverify_fused import PreVerifyFused
                _f = PreVerifyFused(_c.pre, rest_fused=_SPEC_PREVERIFY_FUSED, markov_kernel=_SPEC_MARKOV_KERNEL,
                                    step0_pdl=(os.environ.get("DSV41_MARKOV_PDL", "0") == "1" and bool(a.pdl)
                                               and _EAGER_GRAPHS_DRAFT))
                if os.environ.get("DSV41_TAIL_PREFETCH", "0") == "1":
                    _pf_sets = [s.strip() for s in os.environ.get("DSV41_TAIL_PREFETCH_SET", "l0").split(",")
                                if s.strip()]
                    _pf_mb = float(os.environ.get("DSV41_TAIL_PREFETCH_MB", "40") or 40)
                    _pf_ents = _tail_prefetch_entries(attn, moe, _pf_sets, int(_pf_mb * (1 << 20)))
                    _pf_nb = _f.set_prefetch(_pf_ents)
                    log("[tail-prefetch] %d bytes in %d chunks from %d ranges (set=%s, warps=%d)" % (
                        _pf_nb, _f.pf_nchunks, len(_pf_ents), ",".join(_pf_sets), _f.pf_wmax))
                globals()["__PV_FUSED"] = _f
                log("[preverify-fused] markov kernel %s; rest fused %s: the tail graph's pre-verify work is %s"
                    % (("on (DSV41_SPEC_MARKOV_KERNEL=%d), torch.mv's order: the product by mk_pair, then one kernel "
                        "a step for the rest" % _f.markov_kernel) if _f.markov_kernel == 3 else
                       (("on, %s order (one kernel a step)" % ("torch.mv's" if _f.markov_kernel == 1 else "the faster, "
                        "different")) if _f.markov_kernel else "off (torch.mv + one kernel a step)"),
                       "on" if _f.rest_fused else "off (the default path's torch operations)",
                       ("1 rows/hash kernel, %d Engram lookups, 1 input-norm kernel, the tables and the draft-id copy"
                        % len(_f.lookups)) if _f.rest_fused else "the default path's torch operations"))
            globals()["__PV_FUSED_LAUNCH"] = _f.launch
            return _f.launch

        def _precapture_post_verify(post, P0):
            """DSV41_PRECAPTURE_POSTVERIFY=1: capture every per-n post-verify graph (n=1..rows) once at
            startup, with the same PostVerify.run path the lazy first-use capture takes. The eager
            warm-up launches inside run() execute real work against live buffers, so every mutable
            tensor written by PostVerify._launch(n) is snapshotted (dedup by data_ptr/dtype/shape) and
            restored after capture; the graphs themselves are unaffected. This also loads the cuBLAS
            M=1 path and compiles every Triton specialization (pc_epilogue N=1..rows, tables, commit,
            proj_split M=1..rows, writers), removing the first-use hitches on n=1 and n=5 blocks.
            DSV41_PRECAPTURE_AUDIT=1 verifies each restored tensor bit-for-bit against its snapshot."""
            import time as _pct
            if _HEAD_IN_POST["on"]:
                if RANK == 0:
                    log("[precapture] skipped: DSV41_SPEC_HEAD_IN_POSTVERIFY wraps PostVerify._launch with the head")
                return
            _t0 = _pct.perf_counter()
            _audit = os.environ.get("DSV41_PRECAPTURE_AUDIT", "0") == "1"
            _seen = set()
            _snap = []
            def _snap_t(_t, _name):
                if not torch.is_tensor(_t) or _t.numel() == 0:
                    return
                _key = (_t.data_ptr(), _t.dtype, tuple(_t.shape))
                if _key in _seen:
                    return
                _seen.add(_key)
                _snap.append((_t, _t.detach().clone(), _name))
            for _d in post.drafts:
                for _k in ("window_cache", "positions", "window_loc", "window_rows",
                           "draft_rows", "draft_history_len"):
                    if _k in _d.w:
                        _snap_t(_d.w[_k], "draft.%s" % _k)
            for _t in getattr(post.commit, "windows", []):
                _snap_t(_t, "commit.window")
            for _t in getattr(post.commit, "states", []):
                _snap_t(_t, "commit.state")
            for _nm in ("mx", "xf", "pos", "pos_dev", "k_dev", "hist", "hcnt", "qd6",
                        "proj_part", "proj_out"):
                _t = getattr(post, _nm, None)
                if torch.is_tensor(_t):
                    _snap_t(_t, _nm)
            for _nm in ("xf", "pos"):
                _t = getattr(getattr(post, "kv", None), _nm, None)
                if torch.is_tensor(_t):
                    _snap_t(_t, "kv.%s" % _nm)
            _ts_prev = [(d, bool(getattr(d, "tables_shared", False))) for d in post.drafts]
            _prev_precomputed = bool(post.precomputed)
            _pn_np = post.pin.numpy() if post.pin is not None else None
            _prev_pin = _pn_np.copy() if _pn_np is not None else None
            _captured = []
            try:
                post.precomputed = True
                if torch.is_tensor(getattr(post, "qd6", None)):
                    post.qd6.zero_()
                for _n in range(1, int(post.mx.shape[0]) + 1):
                    if post.graphs.get(_n) is not None:
                        continue
                    post.run(_n, int(P0), int(_n - 1))
                    _captured.append(_n)
                torch.cuda.synchronize(dev)
                if getattr(post, "postn", None) is not None and not post.postn.ready:
                    _ok = post.postn.build_wrapper(post.graphs)
                    if RANK == 0:
                        log("[postn] wrapper %s" % (
                            ("ready: conditional SWITCH over %d per-n post graphs" % len(post.graphs))
                            if _ok else
                            ("unavailable: %s (falling back to host-selected per-n replay)" % post.postn.error)))
            finally:
                for _t, _old, _nm in _snap:
                    _t.copy_(_old)
                if post.pin is not None and _prev_pin is not None:
                    _pn_np[:] = _prev_pin
                post.precomputed = _prev_precomputed
                for _d, _ts in _ts_prev:
                    _d.tables_shared = _ts
                torch.cuda.synchronize(dev)
            if _audit:
                _bad = []
                for _t, _old, _nm in _snap:
                    if _t.is_contiguous() and _old.is_contiguous():
                        _eq = torch.equal(_t.view(torch.uint8), _old.view(torch.uint8))
                    else:
                        _eq = torch.equal(_t, _old)
                    if not _eq:
                        _bad.append("%s(ptr=%#x shape=%s)" % (_nm, _t.data_ptr(), tuple(_t.shape)))
                if _bad:
                    raise RuntimeError("DSV41_PRECAPTURE_AUDIT: restore mismatch: %s" % ", ".join(_bad[:8]))
            if RANK == 0:
                log("[precapture] post-verify graphs %s captured (restored %d tensors%s, %.1f ms)"
                    % (_captured, len(_snap), ", audit ok" if _audit else "", (_pct.perf_counter() - _t0) * 1e3))

        def _dev_hist_mirror(_P, _n):
            """Host list of processed positions; the rows live in the graph's ring."""
            if _HOST_LOOP_TRIM:
                while _DHIST and _DHIST[-1][0] >= _P:
                    _DHIST.pop()
                if _n > 0:
                    _DHIST.extend([(_P + _i, None) for _i in range(_n)])
                if len(_DHIST) > 256:
                    del _DHIST[:len(_DHIST) - 256]
                return
            while _DHIST and _DHIST[-1][0] >= _P:
                _DHIST.pop()
            for _i in range(_n):
                _DHIST.append((_P + _i, None))
            if len(_DHIST) > 256:
                del _DHIST[:len(_DHIST) - 256]

        def _spec_cache_mapping(_verify):
            # Sequential warm is one real sequence plus independent scratch rows.
            # Verify is one causal candidate chain with shared position-addressed KV.
            for _sa in attn:
                _pg = _sa.w.get("compress_pages")
                if _pg is not None:
                    _cp = torch.arange(_pg.shape[1], device=dev, dtype=_pg.dtype)
                    if _verify:
                        _pg.copy_(_cp.unsqueeze(0).expand_as(_pg))
                        if T > _NB:
                            _pg[_NB:] = _cp + 2 * _pg.shape[1]
                    else:
                        _pg.copy_(_cp.unsqueeze(0) + torch.arange(T, device=dev, dtype=_pg.dtype)[:, None] * _pg.shape[1])
                _rs = _sa.w.get("req_slots")
                if _rs is not None:
                    _own = torch.arange(T, dtype=_rs.dtype, device=dev)
                    _rs.copy_(_own)
                    if _verify and T > _NB:
                        _rs[_NB:] = T - 1
                    _prev = _sa.w.get("state_prev")
                    if _prev is not None:
                        _prev.copy_((_own - 1).clamp_min(0) if _verify else _own)
            torch.cuda.synchronize(dev)

        def _seq_step(_tok):
            """One ordinary sequential decode step (the gen loop's convention: position += 1, T=8 rows of the same
            token, greedy). Returns the sampled token. (13.ar.301, DSV41_E2E_SPEC_WARM)"""
            assert int(positions[0].item()) + 1 < attn[0].w["freqs_cis"].shape[0], "RoPE capacity exhausted before warm step"
            _GEN_PENDING[0] = True
            _spec_engram_candidates([int(_tok)])
            _ev = _emb_dev[_tok].float()
            _xn = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0v).to(torch.bfloat16)
            x[0].copy_(_xn)
            zeros_R[0].copy_(_emb_dev[_tok].expand(HC, HID))
            if "x" in attn[0].w:
                attn[0].w["x"].view(T, HID)[0].copy_(_xn)
            for _nm in ("streams", "R"):
                if _nm in attn[0].w:
                    _tb = attn[0].w[_nm]
                    if _tb.numel() == T * HC * HID:
                        _tb.view(T, HC, HID)[0].copy_(_emb_dev[_tok].expand(HC, HID))
            torch.cuda.synchronize(dev)
            step()
            torch.cuda.synchronize(dev)
            _GEN_PENDING[0] = False
            return int(torch.argmax(_GEN_LOGITS[0]).item())

        if os.environ.get("DSV41_E2E_CTL_SAME", "0") != "0" and "DRAFT_CTL" in globals():
            # (13.ar.325) THE SAME-CALL CONTROL: the control layer with the EXACT tensors the main step hands L0
            torch.cuda.synchronize(dev)
            _y_m = attn[0].w["y"].clone()
            _y_c = DRAFT_CTL.run(x, positions, zeros_R)
            torch.cuda.synchronize(dev)
            _d = (_y_c.float() - _y_m.float()).abs()
            if RANK == 0:
                log("[ctl-same] y diff max %.6f absmean %.6f (main absmean %.4f)" %
                    (float(_d.max()), float(_d.mean()), float(_y_m.float().abs().mean())))
        _WARM = int(os.environ.get("DSV41_E2E_SPEC_WARM", "0"))
        if _WARM > 0 and "DRAFT" in globals():
            # (13.ar.301) THE SEQUENTIAL WARMUP: fill the draft stages' 128-row prefix KV rings with the main
            # model's own hidden from the decode positions it runs here (a fixture replay has no prefill hidden,
            # so this is the only way to give the drafter a full window before the blocks).
            _spec_cache_mapping(False)
            # Preserve the eager step at pos before adding later warm positions.
            # The exported prompt tail ends at pos-1, so otherwise pos is a hole.
            _his_add(_p0, _main_x(_main_hidden_rows([0])))
            _H3 = []
            _tokw = _emitted[-1]
            for _i in range(_WARM):
                _prevw = _tokw
                _tokw = _seq_step(_tokw)
                if RANK == 0 and os.environ.get("DSV41_SPEC_LOGIT_AUDIT"):
                    _vals, _ix = torch.topk(_GEN_LOGITS[0].float(), 8)
                    _serial_dir = os.path.join(a.out, "serial_audit")
                    os.makedirs(_serial_dir, exist_ok=True)
                    _serial_rec = dict(position=int(positions[0].item()), input_token=int(_prevw),
                                       predicted=int(_tokw), topk=list(zip(_ix.cpu().tolist(), _vals.cpu().tolist())))
                    with open(os.path.join(_serial_dir, "p%d.json" % int(positions[0].item())), "w") as _sf:
                        json.dump(_serial_rec, _sf)
                _target_export = os.environ.get("DSV41_TARGET_LAYER_EXPORT")
                if _target_export and int(positions[0].item()) == int(os.environ.get("DSV41_TARGET_LAYER_POSITION", "28007")):
                    _target_position = int(positions[0].item())
                    _target_payload = dict(position=_target_position,input_token=int(_prevw),predicted=int(_tokw),layers={},source="graph_copy_nodes_live_postforward")
                    for _li,_v in globals()["_TARGET_LAYER_WRITES"].items():
                        _pp = _v["positions"].detach().cpu().flatten()
                        assert int(_pp[0]) == _target_position, (_li,_pp.tolist(),_target_position)
                        _target_payload["layers"][_li] = dict(x=_v["x"][0].detach().cpu(),R=_v["R"][0].detach().cpu(),position=int(_pp[0]))
                    assert len(_target_payload["layers"]) == a.layers
                    if "_TARGET_MOE0_WRITE" in globals():
                        _v = globals()["_TARGET_MOE0_WRITE"]
                        assert int(_v["positions"][0]) == _target_position
                        _target_payload["moe0"] = dict(x=_v["x"][0].detach().cpu(),R=_v["R"][0].detach().cpu())
                        _m0 = moe[0]
                        _target_payload["engram1"] = dict(pre=_m0.w["streams_out"][0].detach().cpu(),post=_m0.w["streams_eg"][0].detach().cpu(),embedding=EG_EMB[0][0].detach().cpu(),kv_all=_v["eg_kv"].detach().cpu(),step_gen=_v["step_gen"].detach().cpu())
                    if os.environ.get("DSV41_L0_PROJECTION_EXPORT"):
                        _target_payload["attn0_buffers"] = {k:v.detach().cpu() for k,v in attn[0].bufs[0].items() if torch.is_tensor(v)}
                        _target_payload["attn0_cache"] = attn[0].w["window_cache"].detach().cpu()
                        _target_payload["attn0_sink"] = attn[0].w["attn_sink"].detach().cpu()
                        _target_payload["wo_a_dtype"] = str(attn[0].w["wo_a_weight"].dtype)
                        os.makedirs(_target_export,exist_ok=True)
                        torch.save(_target_payload,os.path.join(_target_export,"p%d_rank%d.pt" % (_target_position,RANK)))
                    if RANK == 0:
                        os.makedirs(_target_export,exist_ok=True)
                        torch.save(_target_payload,os.path.join(_target_export,"p%d.pt" % _target_position))
                        log("[target-layer-export] actualgraphinputsnapshots %d layers at position%d input%d" % (a.layers,_target_position,_prevw))
                if _spec_ref_ids is not None:
                    _ref_index = int(positions[0].item()) - pos + 1
                    assert _ref_index < len(_spec_ref_ids), "reference output too short for warm"
                    if _tokw != int(_spec_ref_ids[_ref_index]):
                        raise RuntimeError("reference warm mismatch at position %d: predicted %d expected %d; input=%d" %
                                           (int(positions[0].item()), _tokw, int(_spec_ref_ids[_ref_index]), _prevw))
                # (13.ar.333) the official main_hidden: the input streams' hc mean at layers 37-39
                _H3.append(_main_hidden_rows([0]).float().cpu()[0])   # (13.ar.344) [15360], not [1,15360]
                _emitted.append(_tokw)
                if RANK == 0 and os.environ.get("DSV41_SPEC_SERIAL_ONLY", "0") == "1":
                    with open(os.path.join(a.out, "serial_output_ids.json"), "w") as _serial_f:
                        json.dump([int(dec_tok)] + list(_emitted), _serial_f)
                if RANK == 0 and _i % 32 == 0:
                    log("[warm] step %d token %d" % (_i, _tokw))
            # 13.ar.356: _seq_step has already processed positions[0]. Its sampled bonus
            # belongs at positions[0]+1. Do not relabel the newest hidden as q-1.
            _p0 = int(positions[0].item())
            _hb = torch.stack(_H3[-128:])
            _nh = _hb.shape[0]
            _hpos0 = _p0 + 1 - _nh
            assert _hpos0 + _nh - 1 == int(positions[0].item())
            if RANK == 0:
                log("[warm-position] processed=%d newest_hidden=%d next_bonus=%d" %
                    (_p0, _hpos0 + _nh - 1, _p0 + 1))
            # (13.ar.305) the prefix rows' KV = wkv(main_x) -- the official model.py passes main_x to the attention
            # which "seeds the window KV cache" from it. main_x = main_norm(main_proj(cat of the target layers 37-39
            # hidden)).
            for _c0 in range(0, _nh, T):
                _rows = list(range(_c0, min(_c0 + T, _nh)))
                _mx = _main_x(_hb[_rows].to(dev))
                _his_add(_hpos0 + _rows[0], _mx)
                _pad = _mx[-1:].repeat(T - len(_rows), 1)
                _xf = torch.cat([_mx, _pad], 0).contiguous()
                _posw = torch.full((T,), _hpos0 + _rows[-1], dtype=torch.int32, device=dev)
                _posw[:len(_rows)] = torch.arange(_hpos0 + _rows[0], _hpos0 + _rows[0] + len(_rows),
                                                  dtype=torch.int32, device=dev)
                # (13.ar.315) the prefix KVs go to the SHARED ring (copy 0 s rows p % W): the fill s window_loc
                # written directly (the run s window_tables would rebuild the per-row default)
                _locw = [int(_posw[_i_]) % _W_TAB for _i_ in range(T)]
                for _st in range(3):
                    if globals().get("DRAFT_SMALL_GRID"):
                        # DSV41_SPEC_DRAFT_SMALL_GRID: the five-row stages cannot take these T rows; the six-row prefix-KV
                        # writers fill the ring with the same rows, positions and ring locations (their tables: the stand-ins)
                        if getattr(_DRAFT_KV_WRITERS, "fused", False):
                            if _st == 0:
                                for _dt in _DRAFT_KV_TABLES:
                                    _dt.tables_shared = True
                                    _dt.w["positions"].copy_(_posw)
                                    _dt.w["window_loc"].copy_(torch.tensor(_locw, dtype=torch.int32, device=dev))
                                _wtr = _DRAFT_KV_WRITERS
                                _wtr.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, 0)
                                _wtr.run(_xf, _posw)
                                torch.cuda.synchronize(dev)
                                _sync()
                            continue
                        _dt = _DRAFT_KV_TABLES[_st]
                        _dt.tables_shared = True
                        _dt.w["positions"].copy_(_posw)
                        _dt.w["window_loc"].copy_(torch.tensor(_locw, dtype=torch.int32, device=dev))
                        _wtr = _DRAFT_KV_WRITERS[_st]
                        _wtr.sk.reset_state_mode(torch.cuda.current_stream().cuda_stream, 0)
                        _wtr.run(_xf, _posw)
                        torch.cuda.synchronize(dev)
                        _sync()
                        continue
                    DRAFT[_st].tables_shared = True
                    DRAFT[_st].w["positions"].copy_(_posw)
                    DRAFT[_st].w["window_loc"][:T].copy_(torch.tensor(_locw, dtype=torch.int32, device=dev))
                    _draft_reset(DRAFT[_st])
                    DRAFT[_st].run(_xf, _posw, None)
                    _wait(DRAFT[_st], "draft warm %d" % _st)
                    _sync()
            if RANK == 0:
                log("[warm] filled the draft prefix rings with %d positions %d..%d" % (_nh, _hpos0, _hpos0 + _nh - 1))
        if os.environ.get("DSV41_SPEC_SERIAL_ONLY", "0") == "1":
            if RANK == 0:
                with open(os.path.join(a.out, "serial_output_ids.json"), "w") as _serial_f:
                    json.dump([int(dec_tok)] + list(_emitted), _serial_f)
                log("[serial-gate] %d sequential target steps complete; independent_reference=%s; no batched verify run" % (_WARM, bool(_spec_ref_ids is not None)))
            raise SystemExit(0)
        if os.environ.get("DSV41_E2E_DRAFT", "0") != "0" and "DRAFT" in globals():
            # (13.ar.333) SEED THE DRAFT RING AT _p0: the first block's draft anchors at the last PROCESSED
            # position (model.py's start_pos), whose main_x KV is the window's newest history row (SGLang's
            # target-hidden KV inject). The eager step (or the last warm step) just produced that row.
            _draft_prefix_kv(_p0, [0])
        _spec_cache_mapping(True)
        _block_trace = []
        _defer_trace_io = os.environ.get("DSV41_SPEC_DEFER_TRACE_IO", "0") == "1"

        def _flush_spec_trace():
            with open(os.path.join(a.out, "spec_blocks.json"), "w") as _trace_f:
                json.dump(_block_trace, _trace_f, indent=2)
            with open(os.path.join(a.out, "spec_output_ids.json"), "w") as _trace_f:
                json.dump([int(dec_tok)] + list(_emitted), _trace_f)

        _stock_teacher_root = os.environ.get("DSV41_STOCK_TEACHER_PREFIX")
        _stock_teacher_blocks = None
        _stock_teacher_trace = []
        if _stock_teacher_root:
            # Explicit teacher-prefix diagnostic, NEVER a free-running generation
            # correctness/acceptance result. Restore rejected candidate state and
            # advance target on stock tokens only, recording local predictions.
            assert _spec_ref_ids is None, "teacher-prefix is separate from independent free-running gate"
            _stock_teacher_ids = json.load(open(os.path.join(_stock_teacher_root,"output_ids.json")))
            _stock_all_blocks = json.load(open(os.path.join(_stock_teacher_root,"blocks.json")))
            _stock_teacher_blocks = [b for b in _stock_all_blocks if int(b["anchor_pos"]) >= _p0 + 1]
            assert _stock_teacher_blocks and int(_stock_teacher_blocks[0]["anchor_pos"]) == _p0 + 1
            assert [int(dec_tok)] + _emitted == _stock_teacher_ids[:len(_emitted)+1]
            _SPEC_N = len(_stock_teacher_blocks)
            if RANK == 0:log("[stock-teacher] DIAGNOSTIC_ONLY %d blocks from P%d; target predictions recorded, stock tokens forced for next prefix" % (_SPEC_N,_p0+1))
        # DSV41_SPEC_EAGER_GRAPHS=3 (13.ar.565), only for the plain serving path with the draft head graph and
        # the draft reset's device-ordered rendezvous. A block then runs: verify graph; the post-verify graph,
        # the draft reset fill and its rendezvous as the first launches after it, under the loop's bookkeeping;
        # the draft head graph and the draft graph; then, on the stream right behind the draft graph (before
        # the host even waits for it), the step barrier's device-ordered stand-in (an all-reduce that completes
        # when every rank's draft graph is), the next step's generation bump, step reset and its rendezvous,
        # under the loop's bookkeeping and the replay's own host work; the verify graph. Every launch is the
        # same launch in the same order of guarantees, except that the draft reset fill moves in front of the
        # draft head graph (the head writes the stages' tables and the graph's inputs, which the fill does not
        # touch: the eager path wrote them before its reset too), the step barrier becomes a collective queued
        # behind the draft graph instead of a blocking host call, and step() is reduced to the replay. Diagnoses that replay, re-pin or audit the graph between the loop's launches
        # keep the level-1 host sequence (the strict gate's branch audit keeps the early post-verify launch:
        # it runs after the audit's last barrier).
        _EAGER3["audit"] = int(os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1")) != -1
        _EAGER3["reset_fn"] = _reset_step_modules   # the function itself (the profiler wraps the global name later)
        _EAGER3["on"] = bool(
            _EAGER_GRAPHS == "3" and _EAGER_GRAPHS_DRAFT and WORLD > 1
            and os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1"
            and bool(os.environ.get("DSV41_E2E_STEP_BARRIER"))
            and os.environ.get("DSV41_SPEC_BATCH_ARGMAX", "0") == "1"
            and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
            and not _VEVENTS and not _GRAPH_ARGMAX_REQUESTED
            and not os.environ.get("DSV41_NCU_MOE_OPERANDS")
            and not os.environ.get("DSV41_E2E_EXTRA_REPLAYS") and not os.environ.get("DSV41_E2E_RECAPTURE_EACH")
            and not os.environ.get("DSV41_E2E_RECAP_AFTER_INPUTS") and not os.environ.get("DSV41_E2E_PIN_GEN")
            and not os.environ.get("DSV41_E2E_STEP_GEN_PIN") and not os.environ.get("DSV41_STALL_WATCHDOG")
            and os.environ.get("DSV41_E2E_DISABLE_EAGER3", "0") != "1"
            and not os.environ.get("DSV41_E2E_DUMPS") and not os.environ.get("DSV41_E2E_DLDUMP")
            and not os.environ.get("DSV41_SPEC_DRAFT_RANK") and not os.environ.get("DSV41_SPEC_LOGIT_AUDIT")
            and float(os.environ.get("DSV41_E2E_SPEC_TEMP", "0")) == 0
            and not _STAMP_BLOCKS and _stock_teacher_blocks is None
            # step() has nothing else to do on this path (its remaining statements are _eager3_verify_replay)
            and not CLR_IDX and not DEBUG and DRIFT_US is None
            and not (HOP_ON and HOP is not None and HOP_RESET)
            and not os.environ.get("DSV41_E2E_FORCE_POS") and not os.environ.get("DSV41_E2E_FORCE_LOC")
            and not os.environ.get("DSV41_E2E_HEAD_SYNC") and not os.environ.get("DSV41_E2E_BUF_PROBE"))
        if RANK == 0:
            log("[eager-graphs] level 3 (early post-verify launch, draft reset in front of the head graph, "
                "barrier stand-in and step reset behind the draft graph) %s" % ("on" if _EAGER3["on"] else "off"))
        # DSV41_SPEC_HEAD_IN_POSTVERIFY needs the level-3 path (the post-verify graph is replayed right after the
        # verify graph, from _eager3_post_verify, with the draft head graph); elsewhere it is ignored
        _HEAD_IN_POST["on"] = bool(_SPEC_HEAD_IN_POSTVERIFY and _EAGER3["on"])
        _adapt_activate()
        if _SPEC_HEAD_IN_POSTVERIFY and RANK == 0:
            log("[head-in-postverify] requested (DSV41_SPEC_HEAD_IN_POSTVERIFY=1): %s"
                % ("on" if _HEAD_IN_POST["on"] else "ignored: this configuration does not run the eager graphs at "
                   "level 3 with the draft head graph"))
        _decode_prof = None
        if os.environ.get("DSV41_DECODE_PROFILE", "0") == "1":
            assert _stock_teacher_blocks is None, "measure free-running spec, not teacher-prefix replay"
            from decode_profile import DecodeProfile
            _decode_prof = DecodeProfile(a.out, RANK, WORLD, _SPEC_N)
            # (13.ar.499) the collector: a log of its slow collections, or none at all
            import gc as _gc
            if os.environ.get("DSV41_GC_OFF", "0") == "1":
                _gc.collect()
                _gc.freeze()
                _gc.disable()
                if RANK == 0:
                    log("[gc] frozen and disabled: %d objects in the permanent generation" % _gc.get_freeze_count())
            elif os.environ.get("DSV41_GC_LOG", "0") == "1" and RANK == 0:
                _gc_t = {}

                def _gc_cb(phase, info):
                    if phase == "start":
                        _gc_t[0] = time.perf_counter()
                    elif _gc_t:
                        _ms = (time.perf_counter() - _gc_t[0]) * 1e3
                        if _ms >= 0.5:
                            log("[gc] generation %d collected %d objects in %.2f ms" % (info["generation"], info["collected"], _ms))
                _gc.callbacks.append(_gc_cb)
                log("[gc] thresholds %s" % (_gc.get_threshold(),))
            _draft_refill = _decode_prof.wrap("draft_refill", _draft_refill)
            _draft_forward = _decode_prof.wrap("draft_forward_including_refill", _draft_forward)
            _draft_prefix_kv = _decode_prof.wrap("accepted_prefix_kv", _draft_prefix_kv)
            _block_launch = _decode_prof.wrap("target_verify", _block_launch)
            _commit = _decode_prof.wrap("target_commit", _commit)
            _main_x = _decode_prof.wrap("main_x_projection", _main_x)
            globals()["_draft_reset"] = _decode_prof.wrap("draft_reset", _draft_reset)
            globals()["_reset_step_modules"] = _decode_prof.wrap("target_reset", _reset_step_modules)
            if _spec_eg is not None:
                _spec_engram_candidates = _decode_prof.wrap("actual_history_engram", _spec_engram_candidates)
        # Diagnostic: sample the main thread's Python line every ~1 ms and keep the
        # longest waits inside each decode block that ran long.
        _stall_on = os.environ.get("DSV41_STALL_WATCHDOG", "0") == "1"
        _stall_stop = None
        if _stall_on:
            import sys as _sys, threading as _threading
            _stall_stop = _threading.Event()
            _stall_main = _threading.main_thread().ident
            _stall_samples = []
            _stall_marks = {}
            _stall_cap = []                 # one record per long hold of one Python line by the main thread
            _stall_cap_max = int(os.environ.get("DSV41_STALL_CAPTURE", "60"))
            _stall_cap_ms = float(os.environ.get("DSV41_STALL_CAPTURE_MS", "7.5"))
            _stall_cap_last = [0.0]
            def _stall_read(p):
                try:
                    with open(p) as fh:
                        return fh.read()
                except OSError:
                    return ""
            def _stall_exec_maps():
                out = []
                for line in _stall_read("/proc/self/maps").splitlines():
                    f = line.split(None, 5)
                    if len(f) >= 5 and "x" in f[1]:
                        lo, hi = (int(x, 16) for x in f[0].split("-"))
                        out.append((lo, hi, f[5].strip().rsplit("/", 1)[-1] if len(f) > 5 else "anon"))
                return out
            _stall_trig = os.environ.get("DSV41_STALL_TRIG")
            _stall_block = [-1]
            def _stall_capture(line, held_ms):
                """Threads of this process, and a trigger file for the external tracer (root) that reads
                the main thread's registers and stack."""
                cap = dict(t=time.monotonic(), held_ms=round(held_ms, 3), line=list(line), threads=[])
                for tid in sorted(int(x) for x in os.listdir("/proc/self/task")):
                    st = _stall_read(f"/proc/self/task/{tid}/stat").rsplit(")", 1)[-1].split()
                    cap["threads"].append(dict(tid=tid, comm=_stall_read(f"/proc/self/task/{tid}/comm").strip(),
                                               state=st[0] if st else "?",
                                               wchan=_stall_read(f"/proc/self/task/{tid}/wchan").strip(),
                                               syscall=" ".join(_stall_read(f"/proc/self/task/{tid}/syscall").split()[:8])))
                cap["block"] = _stall_block[0]
                _stall_cap.append(cap)
                if _stall_trig:
                    with open(os.path.join(_stall_trig, "%d_%d" % (os.getpid(), len(_stall_cap))), "w") as fh:
                        fh.write(json.dumps(dict(pid=os.getpid(), held_ms=cap["held_ms"], line=list(line), block=cap["block"])))
            def _stall_thread():
                get = _sys._current_frames
                if _stall_trig:
                    with open(os.path.join(_stall_trig, "wd_%d" % os.getpid()), "w") as fh:
                        fh.write(str(_threading.get_native_id()))
                held = [None, 0.0]          # (own file, own line, inner file, inner line), first seen
                while not _stall_stop.is_set():
                    f = get().get(_stall_main)
                    if f is not None:
                        inner, own, g = f, None, f
                        while g is not None:
                            fn = g.f_code.co_filename
                            if own is None and "site-packages/torch/" not in fn and "/python/mirage/" not in fn:
                                own = g
                            g = g.f_back
                        _fr = []
                        for _g in (inner, inner.f_back, inner.f_back.f_back if inner.f_back else None, own):
                            _fr.extend([_g.f_code.co_filename.rsplit("/", 1)[-1], _g.f_lineno, _g.f_code.co_name] if _g is not None else ["", 0, ""])
                        now = time.perf_counter()
                        _stall_samples.append([now] + _fr)
                        key = (_fr[3], _fr[4], _fr[1], _fr[2])
                        if key != held[0]:
                            held = [key, now]
                        elif now - held[1] > _stall_cap_ms * 1e-3 and now - _stall_cap_last[0] > 0.05 and len(_stall_cap) < _stall_cap_max and _stall_block[0] >= 2:
                            _stall_cap_last[0] = now
                            _stall_capture(key, (now - held[1]) * 1e3)
                    _stall_stop.wait(0.0005)
            _threading.Thread(target=_stall_thread, name="stall-watchdog", daemon=True).start()
            def _stall_begin(_s):
                _stall_block[0] = _s
                _stall_marks[_s] = [time.perf_counter(), None]
            def _stall_end(_s):
                _stall_marks[_s][1] = time.perf_counter()
            def _stall_report():
                _stall_stop.set()
                rows = []
                for _s, (_b, _e) in sorted(_stall_marks.items()):
                    if _e is None:
                        continue
                    inblk = [x for x in _stall_samples if _b <= x[0] <= _e]
                    runs, prev, first, last = [], None, None, None
                    for x in inblk:
                        key = (x[3], x[4], x[1], x[2])
                        if key != prev:
                            if prev is not None:
                                runs.append((last - first + 0.001, prev))
                            prev, first = key, x[0]
                        last = x[0]
                    if prev is not None:
                        runs.append((last - first + 0.001, prev))
                    runs.sort(reverse=True)
                    rows.append(dict(block=_s, wall_ms=(_e - _b) * 1e3, samples=len(inblk),
                                     top=[dict(ms=round(m, 3), own=k[0], own_line=k[1], inner=k[2], inner_line=k[3]) for m, k in runs[:6]]))
                with open(os.path.join(a.out, "stall_watchdog_rank%d.json" % RANK), "w") as _fh:
                    json.dump(dict(pid=os.getpid(), rows=rows, marks={str(k): v for k, v in _stall_marks.items()}, samples=_stall_samples, captures=_stall_cap), _fh)
        else:
            def _stall_begin(_s):
                pass
            def _stall_end(_s):
                pass

        _hl_on = _HOST_LOOP_TRIM
        _hl_gc_on = False
        _hl_branch_mode = 0
        _hl_temp = 0.0
        _hl_draft_on = False
        _hl_draft_rank = False
        _hl_dumps = False
        _hl_sent = False
        _hl_audit = False
        _hl_topk = False
        if _hl_on:
            import gc as _gc_mod
            _hl_gc_on = _gc_mod.isenabled()
            if _hl_gc_on:
                _gc_mod.disable()
            _LOG_STATE["buf"] = []
            if not _defer_trace_io:
                _defer_trace_io = True
            _hl_branch_mode = int(os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1"))
            _hl_temp = float(os.environ.get("DSV41_E2E_SPEC_TEMP", "0"))
            _hl_draft_on = (os.environ.get("DSV41_E2E_DRAFT", "0") != "0" and "DRAFT" in globals())
            _hl_draft_rank = bool(os.environ.get("DSV41_SPEC_DRAFT_RANK"))
            _hl_dumps = bool(os.environ.get("DSV41_E2E_DUMPS"))
            _hl_sent = bool(os.environ.get("DSV41_E2E_SENT"))
            _hl_audit = os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") == "1"
            _hl_topk = bool(os.environ.get("DSV41_SPEC_LOGIT_AUDIT")
                            or (_spec_ref_ids is not None and os.environ.get("DSV41_SPEC_DEFER_TOPK", "0") != "1"))
        try:
            for _s in range(_SPEC_N):
                if _POST_TIMING["on"]:
                    _POST_TIMING["block"] = _s
                    _POST_TIMING["cur"] = {}
                if _HD_ON:
                    _HD["block"] = _s
                    _HD["cur"] = {}
                if _decode_prof is not None:
                    _decode_prof.begin_block(_s)
                _stall_begin(_s)
                _t_hl = time.perf_counter() if _HD_ON else None
                _P = _p0 + 1                                      # the block's first row position
                if _DEV_CHAIN:
                    _DEV_INPUT.update(anchor=int(_emitted[-1]), prefix=_hash_prefix_list())
                if _HD_ON:
                    _hd_add("loop_pre", _t_hl)
                _off = _P - 27991                                 # _GOLD[_off] = the token at _P + 1
                _draft = [_GOLD[_off + j] if 0 <= _off + j < len(_GOLD) else _tok0 for j in range(_BLK)]
                if (_hl_draft_on if _hl_on else
                        (os.environ.get("DSV41_E2E_DRAFT", "0") != "0" and "DRAFT" in globals())):
                    # (13.ar.295) THE DSPARK DRAFT: the draft forward over the anchor repeated (the MTP-style query), then
                    # the Markov walk -- logits_j = base_j + markov_w2(markov_w1[prev]) -- greedily, the reference's
                    # VanillaMarkov step (13.ar.294/295 findings). The prefix KV rings are still empty, so the drafts are
                    # degraded; the walk and the accept/commit bookkeeping are what this run validates.
                    # (13.ar.333) start_pos = _p0, the last PROCESSED position (model.py forward_spec): the draft's
                    # rows sit at _p0+1.. (row 0 = the bonus token at _P), whose main_x KV was just seeded. The old
                    # argument _P put every row one position too far and read an unseeded anchor row.
                    _dl = _draft_forward([_emitted[-1]] * T, _p0)
                    if _EAGER3["on"]:
                        _eager3_target_reset()   # DSV41_SPEC_EAGER_GRAPHS=3: done inside run() from the second block on
                    if _DEV_CHAIN:
                        pass   # the draft forward above already ran; Markov stays on the device
                    else:
                        if "_MW1" not in globals():
                            from safetensors import safe_open as _so
                            globals()["_MW1"] = None
                        if globals()["_MW1"] is None:
                            with safe_open(os.path.join(a.checkpoint, idx["mtp.2.markov_head.embed.weight"]), "pt") as _h:
                                globals()["_MW1"] = _h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).float()
                            with safe_open(os.path.join(a.checkpoint, idx["mtp.2.markov_head.head.weight"]), "pt") as _h:
                                globals()["_MW2"] = _h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).float()
                        _prev = int(_emitted[-1])
                        _dt = []
                        _slog = []
                        if _decode_prof is not None:
                            _markov_range = _decode_prof.span("markov")
                        else:
                            from contextlib import nullcontext
                            _markov_range = nullcontext()
                        with _markov_range:
                            # (13.ar.454) the walk is sequential but its five argmax
                            # results only need to reach the host once, at the end.
                            if os.environ.get("DSV41_MARKOV_DEV", "1") == "1":
                                _prev_t = torch.tensor([int(_prev)], dtype=torch.long, device=dev)
                                _dt_t = torch.empty(_NB - 1, dtype=torch.long, device=dev)
                                for _j in range(_NB - 1):
                                    _lg = _dl[_j].float() + torch.mv(
                                        globals()["_MW2"],
                                        globals()["_MW1"].index_select(0, _prev_t).squeeze(0))
                                    _slog.append(_lg)
                                    _dt_t[_j] = torch.argmax(_lg)
                                    _prev_t = _dt_t[_j:_j + 1]
                                _dt = [int(_x) for _x in _dt_t.tolist()]
                                if os.environ.get("DSV41_SPEC_DRAFT_RANK"):
                                    globals()["_DRAFT_SLOG"] = list(_slog)   # diagnostic 13.ar.558: the draft's logits per step
                                _prev = _dt[-1]
                            else:
                                for _j in range(_NB - 1):
                                    _lg = _dl[_j].float() + torch.mv(globals()["_MW2"], globals()["_MW1"][_prev])
                                    _slog.append(_lg)
                                    _prev = int(torch.argmax(_lg).item())
                                    _dt.append(_prev)
                        globals()["_STEP_LOGITS"] = _slog
                        if RANK == 0:
                            log("[draft] block %d markov drafts at %d: %s (golden drafts %s)" % (_s, _P, _dt, _draft))
                        if os.environ.get("DSV41_E2E_DLDUMP"):
                            import numpy as _npr3
                            # (13.ar.333) the BASE logits of every draft row (the hidden dump lives in _draft_forward,
                            # where its tensors are in scope) and the final per-slot logits after the markov bias.
                            for _jj in range(min(5, _dl.shape[0])):
                                _npr3.save(os.path.join(a.out, "dl_s%d_r%d.npy" % (_s, _jj)), _dl[_jj].float().cpu().numpy())
                            for _jj in range(len(_slog)):
                                _npr3.save(os.path.join(a.out, "dl_l%d.npy" % _jj), _slog[_jj].float().cpu().numpy())
                        if os.environ.get("DSV41_E2E_SPEC_DSPARK", "0") != "0":
                            # (13.ar.298) THE DSPARK DRAFTS AS THE BLOCK S DRAFTS: the verify + accept must still emit the
                            # golden trajectory (spec decoding s correctness is drafter-independent) -- fewer accepts when
                            # the drafter is off, the emitted tokens unchanged. The correctness proof for the DSpark path.
                            # sample_from_anchor=True uses all gamma query outputs rows0..4.
                            # Verify candidates=[outstanding bonus]+five Markov proposals.
                            _draft = _dt[:]
                _slog_dbg = globals().pop("_STEP_LOGITS", None)
                _t0 = time.perf_counter()
                # Six semantic verify rows: outstanding bonus at P plus gamma=5 proposals.
                if _HOST_LOOP_TRIM:
                    _dl = len(_draft)
                    if _dl >= _NB - 1:
                        _bt = [_emitted[-1]] + _draft[:_NB - 1]
                    else:
                        _bt = [_emitted[-1]] + list(_draft) + [_draft[-1]] * (_NB - 1 - _dl)
                else:
                    _bt = ([_emitted[-1]] + list(_draft) + [list(_draft)[-1]] * _NB)[:_NB]
                if _stock_teacher_blocks is not None:
                    _sb = _stock_teacher_blocks[_s]
                    assert _P == int(_sb["anchor_pos"])
                    assert int(_bt[0]) == int(_sb["anchor_token"])
                    _teacher_idx = _P - pos
                    assert [int(dec_tok)] + _emitted == _stock_teacher_ids[:_teacher_idx+1]
                    _teacher_saved = []
                    _teacher_seen = set()
                    for _sa in attn:
                        for _nm in ("window_cache","compress_cache","compress_cache_data","index_k","cmp_state","candidates","compress_idx","compress_pages","req_slots","state_prev"):
                            _ten = _sa.w.get(_nm)
                            if torch.is_tensor(_ten) and _ten.data_ptr() not in _teacher_seen:
                                _teacher_seen.add(_ten.data_ptr()); _teacher_saved.append((_ten,_ten.clone()))
                    _out = _block_launch(_bt, _P)
                    _teacher_k = 0
                    while _teacher_k < _BLK and _draft[_teacher_k] == _out[_teacher_k]:_teacher_k += 1
                    _teacher_rec = dict(stock_block=_sb["block"],anchor_pos=_P,anchor_token=int(_bt[0]),
                                        local_drafts=list(_draft),stock_drafts=_sb["draft_tokens"],
                                        candidates_equal=list(_draft)==_sb["draft_tokens"],
                                        local_accepted=_teacher_k,stock_accepted=_sb["correct_drafts"],
                                        local_bonus=int(_out[_teacher_k]),stock_bonus=_sb["bonus_token"],
                                        target_predict=list(_out),teacher_target_steps=[])
                    for _ten,_old in _teacher_saved:_ten.copy_(_old)
                    _spec_cache_mapping(False)
                    positions.fill_(_P - 1); _POS_CUR[0] = _P - 1
                    for _j in range(int(_sb["correct_drafts"])+1):
                        _q = _P + _j
                        _idx = _q - pos
                        _input = int(_stock_teacher_ids[_idx])
                        _next = int(_stock_teacher_ids[_idx+1]) if _idx+1 < len(_stock_teacher_ids) else int(_sb["bonus_token"])
                        assert _emitted[-1] == _input
                        _pred = _seq_step(_input)
                        _vv,_ii = torch.topk(_GEN_LOGITS[0].float(),2)
                        _teacher_rec["teacher_target_steps"].append(dict(position=_q,input_token=_input,local_prediction=int(_pred),stock_next=_next,equal=int(_pred)==_next,top2=list(zip(_ii.cpu().tolist(),_vv.cpu().tolist()))))
                        _draft_prefix_kv(_q,[0])
                        _emitted.append(_next)
                    _p0 = int(_sb["next_anchor_pos"]) - 1
                    assert int(positions[0].item()) == _p0
                    assert _emitted[-1] == int(_sb["bonus_token"])
                    _spec_cache_mapping(True)
                    _stock_teacher_trace.append(_teacher_rec)
                    if RANK == 0:
                        with open(os.path.join(a.out,"stock_teacher_blocks.json"),"w") as _tf:json.dump(_stock_teacher_trace,_tf,indent=2)
                        log("[stock-teacher] stockblock=%d P=%d drafts_equal=%s local_k=%d stock_k=%d target_matches=%d/%d" % (_sb["block"],_P,_teacher_rec["candidates_equal"],_teacher_k,_sb["correct_drafts"],sum(x["equal"] for x in _teacher_rec["teacher_target_steps"]),len(_teacher_rec["teacher_target_steps"])))
                    continue
                _branch_mode = (_hl_branch_mode if _hl_on
                                else int(os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1")))
                _snapshot_branch = _branch_mode == _s or _branch_mode in (-2, -3)
                _audit_branch = _snapshot_branch
                if _snapshot_branch:
                    torch.cuda.synchronize(dev)
                    _branch_snap = []
                    _seen_state = set()
                    _state_names = ("window_cache", "compress_cache", "compress_cache_data", "index_k", "cmp_state", "candidates", "compress_idx", "compress_pages", "req_slots", "state_prev")
                    for _lay in attn:
                        for _name in _state_names:
                            _tensor = _lay.w.get(_name)
                            if torch.is_tensor(_tensor) and _tensor.data_ptr() not in _seen_state:
                                _seen_state.add(_tensor.data_ptr())
                                _branch_snap.append((_tensor, _tensor.clone()))
                    _branch_x = x.clone()
                    _branch_R = zeros_R.clone()
                    _branch_emitted = list(_emitted)
                    globals()["_BRANCH_CAPTURE_INPUTS"] = {}
                    _branch_input_snapshot = {"positions": positions.detach().cpu()}
                    _branch_input_snapshot["compressor_state0"] = {str(_li): _sa.w["cmp_state"][0].detach().cpu() for _li,_sa in enumerate(attn) if "cmp_state" in _sa.w}
                _out = _block_launch(None if _DEV_CHAIN else _bt, _P)
                # Snapshot this block before early-draft can overwrite the shared
                # pinned IDs with the next block. Acceptance and trace own this list.
                if _POST_SIDE_LATE and _DEV_CHAIN and _EAGER_GRAPHS_DRAFT:
                    _vd_np = globals().get("_PIN_DT_NP")
                    if _vd_np is None:
                        _vd_np = _DEV_CHAIN_OBJ.pre.pin_dt.numpy()
                        globals()["_PIN_DT_NP"] = _vd_np
                    _vd_pre = globals().pop("_EAGER3_PRE_VD", None)
                    _verified_draft = _vd_pre if _vd_pre is not None else _vd_np.tolist()
                else:
                    _verified_draft = ((_DEV_CHAIN_OBJ.pre.pin_dt if _EAGER_GRAPHS_DRAFT
                                        else _DEV_CHAIN_OBJ.pre.dt).tolist()
                                       if _DEV_CHAIN else None)
                _eager3_launched = False
                if _EAGER3["on"] and not _EAGER3["audit"]:
                    # DSV41_SPEC_EAGER_GRAPHS=3: the post-verify graph, the draft reset and its rendezvous
                    # now; the bookkeeping below runs under them
                    _eager3_launched = True
                    if not globals().pop("_EAGER3_POST_DONE", False):
                        _eager3_post_verify(_P, _out, _verified_draft, _DEV_CHAIN_ON)
                if _STAMP_BLOCKS and _s in _STAMP_BLOCKS:
                    from mirage.mpk.static_harness import Harness as _TimingHarness
                    for _li in _STAMP_LAYERS:
                        for _kind, _layer in (("attn", attn[_li]), ("moe", moe[_li])):
                            _th = _TimingHarness(_layer.sk)
                            _rep = dict(block=_s, position=_P, rank=RANK, kind=_kind, layer=_li,
                                        schedule=os.path.join(_layer.out, "schedules", "schedule_gpu%d.json" % RANK),
                                        timing=_th.timing()[0], tasks=_th.task_times()[0],
                                        **({"ws": _th.extra_times()[0]} if os.environ.get("DSV41_STATIC_WAIT_SPLIT") == "1" else {}))
                            with open(os.path.join(a.out, "verify_stamps_b%d_l%d_k%s_r%d.json" % (_s, _li, _kind, RANK)), "w") as _fh:
                                json.dump(_rep, _fh, separators=(",", ":"))
                if _DEV_CHAIN:
                    # The draft ids stayed on the device; the host reads them once,
                    # together with the verify result it already waited for.
                    _draft = _verified_draft
                    # The graph assembled the six verify rows from these draft ids on
                    # the device; rebuild the host copy with the same rule so the
                    # same-state serial audit, the trace and the emitted list see
                    # the tokens that were actually verified.
                    if _HOST_LOOP_TRIM:
                        _dl = len(_draft)
                        if _dl >= _NB - 1:
                            _bt = [_emitted[-1]] + _draft[:_NB - 1]
                        else:
                            _bt = [_emitted[-1]] + list(_draft) + [_draft[-1]] * (_NB - 1 - _dl)
                    else:
                        _bt = ([_emitted[-1]] + list(_draft) + [list(_draft)[-1]] * _NB)[:_NB]
                    if (not _HOST_LOOP_TRIM) or _hl_topk or _hl_temp > 0 or _hl_draft_rank:
                        globals()["_STEP_LOGITS"] = [_DEV_CHAIN_OBJ.pre.slog[_j] for _j in range(_NB - 1)]
                    else:
                        globals().pop("_STEP_LOGITS", None)
                    if RANK == 0:
                        log("[draft] block %d markov drafts at %d: %s (device chain)" % (_s, _P, _draft))
                if _branch_mode == -2:
                    _probe_k = 0
                    while _probe_k < len(_draft) and _out[_probe_k] == _draft[_probe_k]:
                        _probe_k += 1
                    _would_emit = [int(dec_tok)] + list(_emitted) + list(_draft[:_probe_k]) + [int(_out[_probe_k])]
                    assert _spec_ref_ids is not None, "automatic first-fork branch needs independent reference"
                    _audit_branch = _would_emit != _spec_ref_ids[:len(_would_emit)]
                if _audit_branch:
                    _batch_logits = _GEN_LOGITS[:_NB].clone()
                    _batch_bound_inputs = globals()["_BRANCH_CAPTURE_INPUTS"]
                    _batch_engram = {k:v.clone() for k,v in EG_EMB.items()}
                    _batch_layers = []
                    for _li, (_aa, _mm) in enumerate(zip(attn, moe)):
                        for _kind, _lay in (("attn", _aa), ("moe", _mm)):
                            for _name in ("streams_out", "streams_eg", "x_out"):
                                if _name in _lay.w:
                                    _batch_layers.append((_li, _kind, _name, _lay.w[_name][: _NB].clone()))
                    _adu = os.environ.get("DSV41_AUDIT_DUMP_DIR")
                    if _adu and RANK == 0:
                        os.makedirs(_adu, exist_ok=True)
                        _snap = {}
                        for _nm, _vv in (attn[0].bufs[0] or {}).items():
                            if torch.is_tensor(_vv) and _vv.numel():
                                _snap["a0buf_" + _nm] = _vv.detach().cpu().clone()
                        for _nm in ("streams_out", "x_out", "streams", "R", "x", "window_cache", "window_loc", "window_rows", "positions", "o_q"):
                            _vv = attn[0].w.get(_nm)
                            if torch.is_tensor(_vv):
                                if _nm == "window_cache":
                                    _vvv = _vv
                                elif _nm in ("window_loc", "window_rows", "positions"):
                                    _vvv = _vv
                                else:
                                    _vvv = _vv[0] if _vv.dim() >= 1 else _vv
                                _snap["a0w_" + _nm] = _vvv.detach().cpu().clone()
                        torch.save(_snap, os.path.join(_adu, "batch_r0.pt"))
                    if _branch_mode == -3:
                        # Preserve the actual post-verify trajectory before diagnostic
                        # commit/serial replay. Restore it before normal acceptance.
                        _branch_batch_resume = [(_t, _t.clone()) for _t, _old in _branch_snap]
                        _branch_resume_extra = []
                        _resume_seen = set()
                        for _t in [positions, x, zeros_R, _GEN_LOGITS, STEP_GEN, _HP_TAB_PIN, _HP_TAB_BUF] + list(EG_EMB.values()):
                            if torch.is_tensor(_t) and _t.data_ptr() not in _resume_seen:
                                _resume_seen.add(_t.data_ptr())
                                _branch_resume_extra.append((_t, _t.clone()))
                        _branch_cur_pos = _POS_CUR[0]
                    _batch_moe_audit = {}
                    if os.environ.get("DSV41_BRANCH_MOE_AUDIT", "0") == "1":
                        for _li, _mm in enumerate(moe):
                            _batch_moe_audit[_li] = {"w_"+k:v.detach().clone() for k,v in _mm.w.items() if torch.is_tensor(v) and k in ("x", "streams", "streams_out", "x_out", "h_pre")}
                            for _name, _tensor in _mm.bufs[0].items():
                                if torch.is_tensor(_tensor):
                                    _batch_moe_audit[_li]["buf_"+_name] = _tensor.detach().clone()
                            for _name in ("pairs", "routed_rows"):
                                _bytes = _mm.sk.read(0, "buf:" + _name)
                                _batch_moe_audit[_li]["buf_"+_name] = torch.frombuffer(bytearray(_bytes), dtype=torch.uint8).clone()
                    _branch_k = 0
                    while _branch_k < len(_draft) and _out[_branch_k] == _draft[_branch_k]:
                        _branch_k += 1
                    _commit(_P, _branch_k)
                    _branch_committed = []
                    _seen_commit = set()
                    for _li, _sa in enumerate(attn):
                        for _name in ("window_cache", "compress_cache", "index_k", "cmp_state"):
                            _ten = _sa.w.get(_name)
                            if not torch.is_tensor(_ten) or _ten.data_ptr() in _seen_commit:
                                continue
                            _seen_commit.add(_ten.data_ptr())
                            if _name == "window_cache":
                                _val = _ten.view(-1, _ten.shape[-1])[:_W_TAB]
                            elif _name == "cmp_state":
                                _val = _ten[0]
                            else:
                                _cap = _ten.shape[1]
                                _valid = (_P + _branch_k + 1) // max(1, _sa.ratio)
                                _val = (_valid_index_rows(_ten, _valid) if _name == "index_k" else
                                        _ten.reshape(-1, _ten.shape[-1])[:min(_valid, _cap)])
                            _branch_committed.append((_li, _name, _val.clone()))
                    for _tensor, _saved in _branch_snap:
                        _tensor.copy_(_saved)
                    x.copy_(_branch_x)
                    zeros_R.copy_(_branch_R)
                    _spec_cache_mapping(False)
                    positions.fill_(_P - 1)
                    _POS_CUR[0] = _P - 1
                    _branch_report = []
                    for _row, _candidate in enumerate(_bt):
                        globals()["_BRANCH_CAPTURE_INPUTS"] = {}
                        _serial_pred = _seq_step(int(_candidate))
                        if os.environ.get("DSV41_AUDIT_DUMP_DIR") and RANK == 0 and _row < 2:
                            os.makedirs(os.environ["DSV41_AUDIT_DUMP_DIR"], exist_ok=True)
                            _snap = {}
                            for _nm, _vv in (attn[0].bufs[0] or {}).items():
                                if torch.is_tensor(_vv) and _vv.numel():
                                    _snap["a0buf_" + _nm] = _vv.detach().cpu().clone()
                            for _nm in ("streams_out", "x_out", "streams", "R", "x", "window_cache", "window_loc", "window_rows", "positions", "o_q"):
                                _vv = attn[0].w.get(_nm)
                                if torch.is_tensor(_vv):
                                    if _nm == "window_cache" or _nm in ("window_loc", "window_rows", "positions"):
                                        _vvv = _vv
                                    else:
                                        _vvv = _vv[0] if _vv.dim() >= 1 else _vv
                                    _snap["a0w_" + _nm] = _vvv.detach().cpu().clone()
                            torch.save(_snap, os.path.join(os.environ["DSV41_AUDIT_DUMP_DIR"], "serial_r%d.pt" % _row))
                        _serial_bound_inputs = globals()["_BRANCH_CAPTURE_INPUTS"]
                        _bound_report = []
                        for _li in sorted(_batch_bound_inputs):
                            for _name in ("x","R"):
                                _bb = _batch_bound_inputs[_li][_name][_row].float()
                                _ss = _serial_bound_inputs[_li][_name][0].float()
                                _bound_report.append(dict(layer=_li,tensor=_name,bit_equal=torch.equal(_bb,_ss),rel_rms=float((_bb-_ss).norm()/_bb.norm().clamp_min(1e-30))))
                        _eg_equal = {str(_host):torch.equal(_b[_row],EG_EMB[_host][0]) for _host,_b in _batch_engram.items()}
                        _al = _GEN_LOGITS[0].float()
                        _bl = _batch_logits[_row].float()
                        _delta = _al - _bl
                        _forks = []
                        for _li, _kind, _name, _saved in _batch_layers:
                            _live = (attn if _kind == "attn" else moe)[_li].w[_name][0].float().reshape(-1)
                            _reference = _saved[_row].float().reshape(-1)
                            if not torch.equal(_live, _reference):
                                _forks.append(dict(layer=_li,kind=_kind,tensor=_name,rel_rms=float((_live-_reference).norm()/_reference.norm().clamp_min(1e-30)),max_abs=float((_live-_reference).abs().max())))
                        if _forks and _batch_moe_audit:
                            _first = _forks[0]
                            if _first["kind"] == "moe":
                                _li = _first["layer"]
                                _mm = moe[_li]
                                _moe_fork_dir = os.path.join(a.out, "moe_fork")
                                os.makedirs(_moe_fork_dir, exist_ok=True)
                                _live_audit = {"w_"+k:v.detach().cpu() for k,v in _mm.w.items() if torch.is_tensor(v) and k in ("x", "streams", "streams_out", "x_out", "h_pre")}
                                for _name,_tensor in _mm.bufs[0].items():
                                    if torch.is_tensor(_tensor):_live_audit["buf_"+_name]=_tensor.detach().cpu()
                                for _name in ("pairs", "routed_rows"):
                                    _bytes = _mm.sk.read(0, "buf:" + _name)
                                    _live_audit["buf_"+_name] = torch.frombuffer(bytearray(_bytes),dtype=torch.uint8).clone()
                                torch.save(dict(block=_s,position=_P,row=_row,layer=_li,batch={k:v.cpu() for k,v in _batch_moe_audit[_li].items()},serial=_live_audit),
                                           os.path.join(_moe_fork_dir,"b%d_L%d_row%d_rank%d.pt" % (_s,_li,_row,RANK)))
                        _topv, _topi = torch.topk(_al, 8)
                        _rec = dict(engram_input_equal=_eg_equal,bound_inputs=_bound_report,row=_row,position=_P+_row,input_token=int(_candidate),batch_argmax=int(_out[_row]),serial_argmax=int(_serial_pred),logits_bit_equal=torch.equal(_al,_bl),logits_rel_rms=float(_delta.norm()/_bl.norm().clamp_min(1e-30)),logits_max_abs=float(_delta.abs().max()),first_forks=_forks[:12],serial_top8=list(zip(_topi.cpu().tolist(),_topv.cpu().tolist())))
                        if _row == _branch_k:
                            _state_report = []
                            for _li, _name, _saved in _branch_committed:
                                _ten = attn[_li].w[_name]
                                if _name == "window_cache":
                                    _live = _ten.view(-1, _ten.shape[-1])[:_W_TAB]
                                elif _name == "cmp_state":
                                    _live = _ten[0]
                                else:
                                    _live = (_valid_index_rows(_ten, _saved.shape[0]) if _name == "index_k" else
                                             _ten.reshape(-1, _ten.shape[-1])[:_saved.shape[0]])
                                _delta_state = _live.float() - _saved.float()
                                _unequal_rows = (_live != _saved).reshape(_saved.shape[0], -1).any(1).nonzero().reshape(-1).cpu().tolist()
                                _state_report.append(dict(layer=_li,tensor=_name,bit_equal=torch.equal(_live,_saved),mismatch_rows=_unequal_rows[:20],mismatched_count=int((_live!=_saved).sum()),max_abs=float(_delta_state.abs().max()) if _delta_state.numel() else 0.0))
                            _rec["commit_vs_serial"] = _state_report
                        _branch_report.append(_rec)
                        if RANK == 0:
                            log("[verify-branch] %s" % _rec)
                        if _row + 1 < len(_bt):
                            _emitted.append(int(_bt[_row+1]))
                    if RANK == 0:
                        with open(os.path.join(a.out,"verify_branch_audit.json"),"w") as _bf:
                            json.dump(_branch_report,_bf,indent=2)
                    torch.cuda.synchronize(dev)
                    dist.barrier(GROUP)
                    if _branch_mode != -3:
                        raise SystemExit(0)
                    _local_branch_ok = (len(_branch_report) == _NB and
                                        all(_r["logits_bit_equal"] and not _r["first_forks"] for _r in _branch_report) and
                                        all(_st["bit_equal"] for _r in _branch_report for _st in _r.get("commit_vs_serial", [])))
                    _all_ok = [None] * WORLD
                    dist.all_gather_object(_all_ok, bool(_local_branch_ok), group=GROUP)
                    if RANK == 0:
                        with open(os.path.join(a.out,"verify_blocks_audit.jsonl"),"a") as _bf:
                            _bf.write(json.dumps(dict(block=_s,position=_P,all_ranks_ok=_all_ok,rows=_branch_report)) + "\n")
                        log("[verify-all-blocks] block=%d P=%d all_ranks_bit_exact=%s" % (_s,_P,_all_ok))
                    if not all(_all_ok):
                        raise RuntimeError("same-state batched verify/commit differs from serial at block %d; ranks=%s" % (_s,_all_ok))
                    for _t, _saved in _branch_batch_resume:
                        _t.copy_(_saved)
                    for _t, _saved in _branch_resume_extra:
                        _t.copy_(_saved)
                    for _li, _kind, _name, _saved in _batch_layers:
                        (attn if _kind == "attn" else moe)[_li].w[_name][:_NB].copy_(_saved)
                    _emitted[:] = _branch_emitted
                    _POS_CUR[0] = _branch_cur_pos
                    _GEN_PENDING[0] = False
                    globals()["_BRANCH_CAPTURE_INPUTS"] = None
                    torch.cuda.synchronize(dev)
                    dist.barrier(GROUP)

                if (_hl_draft_rank if _hl_on else os.environ.get("DSV41_SPEC_DRAFT_RANK")) and globals().get("_DRAFT_SLOG"):
                    # (13.ar.558) diagnostic: where the target's token stands in the draft's own logits, per position
                    _sl_all = globals()["_DRAFT_SLOG"]
                    _rk = [int((_sl.float() > _sl[int(_out[j])]).sum().item()) for j, _sl in enumerate(_sl_all)]
                    with open(os.path.join(a.out, "draft_rank.jsonl"), "a") as _fh:
                        _fh.write(json.dumps(dict(block=_s, draft=[int(x) for x in _draft][:len(_rk)], target=[int(x) for x in _out][:len(_rk)], rank=_rk)) + "\n")
                if _EAGER3["on"] and not _eager3_launched:
                    # DSV41_SPEC_EAGER_GRAPHS=3 after a branch audit: its replays are undone and the ranks
                    # are lined up (the audit's last barrier); the same launches as the plain path
                    _eager3_launched = True
                    _eager3_post_verify(_P, _out, _draft, _DEV_CHAIN_ON and _branch_mode == -1)
                _row_topk = []
                if (_hl_topk if _hl_on else
                        (os.environ.get("DSV41_SPEC_LOGIT_AUDIT") or _spec_ref_ids is not None and
                         os.environ.get("DSV41_SPEC_DEFER_TOPK", "0") != "1")):
                    for _r in range(_NB):
                        _values, _indices = torch.topk(_GEN_LOGITS[_r].float(), 8)
                        _row_topk.append(list(zip(_indices.cpu().tolist(), _values.cpu().tolist())))
                _k = 0
                _t_hl = time.perf_counter() if _HD_ON else None
                _TEMP = _hl_temp if _hl_on else float(os.environ.get("DSV41_E2E_SPEC_TEMP", "0"))
                if _TEMP > 0 and _slog_dbg is not None:
                    # (13.ar.297) THE CHAIN REJECTION SAMPLING (the reference s AcceptSampling): accept draft j with
                    # probability min(1, p_target(t_j)/p_draft(t_j)); on the first rejection, the replacement comes from
                    # the normalized residual (p_target - p_draft)+. Temperature T on both distributions.
                    _vl = _GEN_LOGITS
                    while _k < _BLK:
                        _pd = torch.softmax(_slog_dbg[_k] / _TEMP, -1)
                        _pt = torch.softmax(_vl[_k].float() / _TEMP, -1)
                        _tj = int(_draft[_k])
                        _u = float(torch.rand(()))
                        if _u < min(1.0, float(_pt[_tj] / _pd[_tj].clamp_min(1e-9))):
                            _k += 1
                            continue
                        _res = (_pt - _pd).clamp_min(0)
                        _bonus = int(torch.multinomial(_res / _res.sum().clamp_min(1e-30), 1))
                        break
                    else:
                        _bonus = int(torch.argmax(_vl[_k].float()))
                else:
                    _kn = min(len(_draft), int(_ADAPT["t_cur"]) - 1)
                    while _k < _kn and _out[_k] == _draft[_k]:
                        _k += 1
                    _bonus = _out[_k]
                if _HD_ON:
                    _hd_add("loop_accept", _t_hl)
                _t1 = time.perf_counter()
                if (_hl_dumps if _hl_on else os.environ.get("DSV41_E2E_DUMPS")):
                    _db = os.path.join(a.out, "spec")
                    os.makedirs(_db, exist_ok=True)
                    for _t in range(_NB):
                        np.save(os.path.join(_db, "b%d_p%d_row%d_logits.npy" % (_s, _P + _t, _t)),
                                _GEN_LOGITS[_t].float().cpu().numpy())
                    # (13.ar.288) the block s caches/state, for the byte comparison against the sequential run
                    for _L2 in (2, 20):
                        for _nm in ("compress_cache", "compress_idx", "cmp_state", "window_cache"):
                            _t2 = attn[_L2].w.get(_nm)
                            if _t2 is not None:
                                np.save(os.path.join(_db, "b%d_L%d_%s.npy" % (_s, _L2, _nm)),
                                        _t2.view(torch.uint8).cpu().numpy())
                _t_hl = time.perf_counter() if _HD_ON else None
                if _DEV_CHAIN:
                    _chain = _get_device_chain(globals()["_VERIFY_PREP_GRAPH"])
                    # After a same-state serial audit the verify graph's tail is stale.
                    _chain.post.precomputed = _DEV_CHAIN_ON and _branch_mode == -1
                    _audit = ((_hl_audit and _s < 12) if _hl_on
                              else (os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") == "1" and _s < 12))
                    if _audit:
                        _commit(_P, _k)
                        _draft_prefix_kv(_P, list(range(_k + 1)))
                        torch.cuda.synchronize(dev)
                        _ref = _main_x(_main_hidden_rows(list(range(_k + 1)))).clone()
                        _ring = [d.w["window_cache"].clone() for d in DRAFT]
                        # Every attention layer that owns compressor state (sliding-window and ratio-1 layers have none).
                        _cmp_layers = [l for l in range(a.layers) if torch.is_tensor(attn[l].w.get("cmp_state"))]
                        assert _cmp_layers, "no attention layer exposes compressor state"
                        _state = [(l, attn[l].w["cmp_state"].clone()) for l in _cmp_layers]
                    else:
                        _dev_hist_mirror(_P, _k + 1)
                    if not _eager3_launched:   # DSV41_SPEC_EAGER_GRAPHS=3: already replayed above
                        _chain.post.run(_k + 1, _P, _k)
                    if _audit:
                        torch.cuda.synchronize(dev)
                        _ok = (torch.equal(_chain.post.mx[:_k + 1], _ref)
                               and all(torch.equal(x, d.w["window_cache"]) for x, d in zip(_ring, DRAFT))
                               and all(torch.equal(x, attn[l].w["cmp_state"]) for l, x in _state))
                        _all = [None] * WORLD
                        dist.all_gather_object(_all, bool(_ok), group=GROUP)
                        assert all(_all), "device-chain post-verify differs from the eager path at block %d: %s" % (_s, _all)
                        if RANK == 0:
                            log("[device-chain] block %d rows %d post-verify audit bit-equal" % (_s, _k + 1))
                else:
                    _commit(_P, _k)
                    if (_hl_draft_on if _hl_on else
                        (os.environ.get("DSV41_E2E_DRAFT", "0") != "0" and "DRAFT" in globals())):
                        _draft_prefix_kv(_P, list(range(_k + 1)))
                if _HD_ON:
                    _hd_add("loop_dev", _t_hl)
                _t2 = time.perf_counter()
                _PERF.append((_t1 - _t0, _t2 - _t1))
                if RANK == 0 and (_hl_sent if _hl_on else os.environ.get("DSV41_E2E_SENT")):
                    _mq = attn[2].w["cmp_state"]
                    print("[sent] post-block copy means:", [round(float(_mq[c].abs().mean()), 4) for c in range(8)])
                _t_hl = time.perf_counter() if _HD_ON else None
                if RANK == 0:
                    log("[spec] block %d at pos %d: accepted %d/%d, emitted %s, next %d (launch %.1f ms, commit %.1f ms)"
                        % (_s, _P, _k, len(_draft), _draft[:_k], _bonus, 1e3 * (_t1 - _t0), 1e3 * (_t2 - _t1)))
                _emitted.extend(_draft[:_k])
                _emitted.append(_bonus)
                if _HOST_LOOP_TRIM:
                    _block_trace.append(dict(block=_s, anchor_pos=_P, anchor_token=int(_bt[0]), draft_tokens=_draft,
                                             target_predict=_out, target_topk=_row_topk,
                                             correct_drafts=_k, bonus_token=_bonus, accept_len=_k+1))
                else:
                    _block_trace.append(dict(block=_s, anchor_pos=_P, anchor_token=int(_bt[0]), draft_tokens=list(_draft),
                                             target_predict=list(_out), target_topk=_row_topk,
                                             correct_drafts=_k, bonus_token=_bonus, accept_len=_k+1))
                if _HD_ON:
                    _hd_add("loop_log", _t_hl)
                if RANK == 0 and not _defer_trace_io:
                    _flush_spec_trace()
                if _spec_ref_ids is not None:
                    _actual_prefix = [int(dec_tok)] + list(_emitted)
                    _expected_prefix = _spec_ref_ids[:len(_actual_prefix)]
                    if _actual_prefix != _expected_prefix:
                        # Retain rank-local history to locate the first cross-rank fork,
                        # not just the block at which the serial prefix rejects it.
                        with open(os.path.join(a.out, "spec_failure_rank%d.json" % RANK), "w") as _failure_f:
                            json.dump(dict(rank=RANK, block=_s, actual=_actual_prefix,
                                           expected=_expected_prefix, blocks=_block_trace), _failure_f)
                        _mismatch = next((i for i, (x, y) in enumerate(zip(_actual_prefix, _expected_prefix)) if x != y), min(len(_actual_prefix), len(_expected_prefix)))
                        # The accepted drafts and bonus are predictions of rows 0..k;
                        # the first wrong token need not be the bonus (row k).
                        _bad_row = _mismatch - (len(_actual_prefix) - (_k + 1))
                        _bad_topk = None
                        if 0 <= _bad_row <= _k and _TEMP == 0:
                            if _row_topk:
                                _bad_topk = _row_topk[_bad_row]
                            else:
                                _values, _indices = torch.topk(_GEN_LOGITS[_bad_row].float(), 8)
                                _bad_topk = list(zip(_indices.cpu().tolist(), _values.cpu().tolist()))
                        raise RuntimeError(
                            f"reference spec mismatch after block {_s} at generated offset {_mismatch}; "
                            f"verify_row={_bad_row}, actual={_actual_prefix[_mismatch:_mismatch+1]}, "
                            f"expected={_expected_prefix[_mismatch:_mismatch+1]}, topk={_bad_topk}")
                _p0 = _P + _k                                     # the last consumed position
                _pt_flush()
                if _HD_ON:
                    _hd_flush()
                _stall_end(_s)
                if _decode_prof is not None:
                    _decode_prof.end_block(_k + 1)
        finally:
            if _hl_on:
                _b = _LOG_STATE["buf"]
                _LOG_STATE["buf"] = None
                if _b:
                    sys.stdout.write("".join(_b))
                    try:
                        sys.stdout.flush()
                    except Exception:
                        pass
                if _hl_gc_on:
                    try:
                        _gc_mod.enable()
                    except Exception:
                        pass
            if _POST_TIMING["on"] and _POST_TIMING["cur"]:
                _pt_flush()
            if _HD_ON and _HD["cur"]:
                _hd_flush()
            _pt_summary()
            _hd_summary()
            if _decode_prof is not None:
                _decode_prof.finish(completed=False)
            if _stall_on:
                _stall_report()
            if RANK == 0 and _defer_trace_io and _block_trace:
                _flush_spec_trace()
        if _stock_teacher_blocks is not None:
            if RANK == 0:
                _matches = sum(b["candidates_equal"] for b in _stock_teacher_trace)
                _local_a = sum(b["local_accepted"] for b in _stock_teacher_trace)
                _stock_a = sum(b["stock_accepted"] for b in _stock_teacher_trace)
                _summary = dict(mode="teacher_prefix_diagnostic_NOT_free_running",blocks=len(_stock_teacher_trace),same_candidates_blocks=_matches,
                                same_candidate_tokens=sum(x==y for b in _stock_teacher_trace for x,y in zip(b["local_drafts"],b["stock_drafts"])),
                                proposed=5*len(_stock_teacher_trace),local_accepted=_local_a,stock_accepted=_stock_a,
                                local_acceptance=_local_a/(5*len(_stock_teacher_trace)),stock_acceptance=_stock_a/(5*len(_stock_teacher_trace)),
                                teacher_target_matches=sum(x["equal"] for b in _stock_teacher_trace for x in b["teacher_target_steps"]),
                                teacher_target_steps=sum(len(b["teacher_target_steps"]) for b in _stock_teacher_trace))
                with open(os.path.join(a.out,"stock_teacher_summary.json"),"w") as _tf:json.dump(_summary,_tf,indent=2)
                log("[stock-teacher] COMPLETE_DIAGNOSTIC %s" % _summary)
            raise SystemExit(0)
        if RANK == 0:
            if _spec_ref_ids is not None:
                _checked = [int(dec_tok)] + list(_emitted)
                _ok = _checked == _spec_ref_ids[:len(_checked)]
                _gold_status = "INDEPENDENT_OK" if _ok else "INDEPENDENT_MISMATCH"
            elif len(_GOLD) >= 1 + len(_emitted):
                _ok = _emitted == _GOLD[1:1 + len(_emitted)]
                _gold_status = "OK" if _ok else "MISMATCH"
            else:
                _gold_status = "UNAVAILABLE_REFERENCE_TOO_SHORT"
            log("[spec] emitted %d tokens: %s (golden prefix: %s)"
                % (len(_emitted), _emitted, _gold_status))
            if _PERF:
                log("[spec] per block: launch %.2f ms, commit %.2f ms (avg over %d)"
                    % (1e3 * sum(x for x, y in _PERF) / len(_PERF), 1e3 * sum(y for x, y in _PERF) / len(_PERF),
                       len(_PERF)))
        raise SystemExit(0)
    _VT = [int(t) for t in os.environ.get("DSV41_E2E_VERIFY_TOK", "").split(",") if t.strip()]
    if _VT:
        assert len(_VT) <= T, f"VERIFY_TOK: {len(_VT)} tokens for T={T}"
        import numpy as _npv
        _base = int(positions[0].item())
        for _t, _tok in enumerate(_VT):
            _ev = _emb_dev[_tok].float()
            _g0v = globals().get("_g0_dev") or g0.float().to(dev)
            _xr = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0v).to(dtype=torch.bfloat16)
            x[_t].copy_(_xr)
            zeros_R[_t].copy_(_emb_dev[_tok].expand(HC, HID))
            if "x" in attn[0].w:
                attn[0].w["x"].view(T, HID)[_t].copy_(_xr)
            for _nm in ("streams", "R"):
                if _nm in attn[0].w:
                    _tb = attn[0].w[_nm]
                    if _tb.numel() == T * HC * HID:
                        _tb.view(T, HC, HID)[_t].copy_(_emb_dev[_tok].expand(HC, HID))
            positions[_t] = _base + _t
        # (fix 2026-12-10) compress_lengths is a per-row function of the position ((p+1)//ratio) and step()
        # recomputes it only when the generation loop advances. The verify block sets positions itself: without
        # this every row keeps the eager step s value and misses the latents of the groups completed by the rows
        # before it -- the L2-onward fork (row t s own group s latent is part of its attention).
        for _sa in attn:
            Lm.attn_demo.compress_lengths(_sa.w, _sa.ratio)
        if _HP_TAB_PIN is not None:
            # (rebuild 2026-12-10, structure) THE VERIFY BLOCK IS AN EXTEND, NOT A RING OVERWRITE. The reference
            # (SGLang TARGET_VERIFY) writes every verify token to its own fresh cache slot (out_cache_loc) and each
            # query reads its causal window THROUGH THE SLOT MAP; the ring slot of position p-W is never touched
            # while an earlier row still needs it. A position-addressed ring cannot do that: writing row t at
            # p_t % W overwrites the slot holding p_t-W, which is the OLDEST position of every earlier row's window.
            # So the block's rows go to STAGING slots (window_cache region 1, flat W+t) and every row's table is the
            # pristine ring (positions p0 .. p0+t-127, region 0 -- untouched during the launch) plus the staging
            # rows p0+1 .. p0+t. Row 0's own KV (p0) is already in the ring from the previous step. After
            # acceptance the harness commits the accepted staging rows into the ring at p % W.
            # Needs -DKVP_LOC_FROM_POS=0: kv_post must honour window_loc instead of computing t*W + p % W.
            _w = _W_TAB
            _loc = []
            _rows = []
            for _t in range(T):
                if _t < len(_VT):
                    _loc.append(_w + _t)
                    # (fix 2026-12-10) wr[j] = row of position p_t - j, NEWEST FIRST (sparse_attn.cuh
                    # L1388: "wr[j] the cache row of position p - j, j < W ... newest first", wr[0] is
                    # "this launch's row"). The staging rows therefore come first (W+t .. W+1), then the
                    # ring's history (base .. base - (W-1-t)). The first version listed the ring first,
                    # putting the newest row at the list's end.
                    _rows += [_w + _j for _j in range(_t, 0, -1)]
                    _rows += [((_base - _j) % _w) for _j in range(_w - _t)]
                else:
                    _loc.append(7 * _w + _t)      # padding row: its own unused region, read by nobody
                    _rows += [_w + _t] * _w
            _HP_TAB_PIN.copy_(torch.tensor(_loc + _rows, dtype=torch.int32))
        # (fix 13.ar.282) THE COMPRESSED PATH S PER-ROW COPIES: compress_cache / index_k / cmp_state are [T][...]
        # with an identity pages table (kernel row t = copy t) and the load s req_slots = [1, 0, ...] (T=1
        # semantics). The fixture fills copy 0 only, so rows >= 1 score/attend against an EMPTY history (topk
        # degenerates to [0..511]) and the state ring s pairing splits across copies (row 1 s pool reads zeros
        # while row 0 s write landed in copy 1) -- the L2 residual and the wrong latent at group 13996 both come
        # from there. The reference (TARGET_VERIFY) writes each verify token s group to fresh cache slots and
        # reads through the slot map: the rows of ONE request share one chain. Share copy 0 (pages identity for
        # every row) and the load s state copy (req_slots all equal) -- the compressor s row-ordered ring (the
        # unconditional wait) then pairs the rows exactly as the sequential steps do.
        # (13.ar.283) every layer that has the table shares it -- INCLUDING the reuse layers (L3..L7, ...): they
        # have no compressor/indexer of their own but their sparse_attn reads the source layer s cache THROUGH
        # THEIR OWN compress_pages, and an unfixed copy is the first fork (L0..L2 exact, L3 relRMS 0.28).
        for _sa in attn:
            _pg = _sa.w.get("compress_pages")
            if _pg is not None:
                _cp = torch.arange(_pg.shape[1], device=dev, dtype=_pg.dtype)
                _pg.copy_(_cp.unsqueeze(0).expand(_pg.shape[0], _pg.shape[1]))
                # (fix 13.ar.284) THE PADDING ROWS (positions left at the eager step s) RUN EVERY NODE TOO: at a
                # ratio-1 layer they fire ((p+1) % 1 == 0) and their ckv_post / index_k_post stores land on the
                # SHARED chain -- rows 6,7 (garbage x) clobbered copy0 rows 27992/27993, which rows 0..5 of the
                # same launch read (measured: L20 row0 0.023 and row1 0.019 vs the sequential steps; L19 exact).
                # Send the padding rows cache rows AND state to copy 2 (read by nobody): their garbage lands in
                # scratch and the real chain (copy0/1) matches the sequential run exactly.
                if T > len(_VT):
                    _pc = _pg.shape[1]
                    _pg[len(_VT):] = _cp + 2 * _pc
            _rsx = _sa.w.get("req_slots")
            if _rsx is not None:
                # (fix 13.ar.285) PER-POSITION STATE STAGING (the reference's per-position compressor state): row t
                # writes state copy t, and the pool's other ring slot comes from copy t-1 (state_prev). Row 0 reads
                # copy 0, the committed ring -- so the same-copy read IS the ring for it. The copies are per-block
                # scratch; after acceptance the harness commits copy k (the last accepted row) into copy 0. This is
                # what makes the SPEC loop's blocks independent: a rejected row can no longer clobber the state the
                # next block's first pool reads (with a single shared copy, rows k+2 of the same block did).
                _rsx.copy_(torch.arange(T, dtype=torch.int64, device=dev))
                _sp = _sa.w.get("state_prev")
                if _sp is not None:
                    _sp.copy_(torch.clamp(torch.arange(T, dtype=torch.int64, device=dev) - 1, min=0))
                if T > len(_VT):
                    _rsx[len(_VT):] = T - 1   # padding rows share the last copy: their state is junk nobody reads
                _stx = _sa.w.get("cmp_state")
                if _stx is not None:
                    # the ring as of the eager step: the load put the fixture in copy  (= req_pool_indices[0],
                    # 1 here) and the eager's row 0 added position 27992's kv to slot 0 there. copy 0 becomes it.
                    _stx[0].copy_(_stx[1])
        if os.environ.get("DSV41_E2E_BUFD"):
            os.makedirs(os.path.join(a.out, "bufd"), exist_ok=True)   # (13.ar.283) rank0 may save before the later makedirs
            _rs = attn[2].w.get("req_slots")
            if _rs is not None and RANK == 0:
                import numpy as _npr
                _npr.save(os.path.join(a.out, "bufd", "req_slots_v.npy"), _rs.cpu().numpy())
                print("[req_slots]", _rs.cpu().numpy().tolist(), flush=True)
            for _bnm in ("latent", "cmp_part"):
                _bt = (attn[2].bufs[0].get(_bnm) if getattr(attn[2], "bufs", None) else None)
                if _bt is not None and RANK == 0:
                    import numpy as _npr
                    _npr.save(os.path.join(a.out, "bufd", "%s_v.npy" % _bnm), _bt.float().cpu().numpy())

            # the compressed path s per-row buffers, for the batch-vs-sequential byte comparison
            import numpy as _npb2
            _bd2 = os.path.join(a.out, "bufd")
            os.makedirs(_bd2, exist_ok=True)
            for _L2 in (2, 20):
                for _nm in ("compress_cache", "compress_idx", "compress_lengths", "index_k", "cmp_state", "latent"):
                    _t2 = attn[_L2].w.get(_nm)
                    if _t2 is not None:
                        _npb2.save(os.path.join(_bd2, "L%d_%s_v.npy" % (_L2, _nm)),
                                   _t2.detach().float().cpu().numpy())
        if EG_ON:
            # (fix 2026-12-10, 13.ar.278) THE VERIFY BLOCK S ENGRAM ROWS: the Engram layers (1, 14) REPLACE the
            # residual from the gathered rows, and row t of the block needs step t+1 s rows (the position it
            # verifies). The load-time EG_EMB holds step 1 s rows in row 0 only, and the GEN loop broadcasts one
            # step s rows over all T -- fine for one token a step, wrong for a block: rows >= 1 gate on zeros /
            # step-1 rows, which is exactly a fork at L1 with L0 exact (measured).
            for _L in sorted(EG_HOST):
                if _L >= a.layers:
                    continue
                for _t in range(len(_VT)):
                    _f = os.path.join(PRE, "layers", "step%d" % (_t + 1), "L%02d_eg_emb.f32" % EG_HOST[_L])
                    if os.path.exists(_f):
                        _row = torch.from_numpy(_np.fromfile(_f, dtype=_np.float32)).to(dev).bfloat16()
                        EG_EMB[_L][_t].copy_(_row)
        torch.cuda.synchronize(dev)
        step()
        torch.cuda.synchronize(dev)
        # (fix 13.ar.281) THE POST-STEP DUMP of the compressed path. The bufd block above runs BEFORE step(), so
        # its tensors are the EAGER step s leftovers -- every batch-vs-sequential comparison of them read the
        # wrong phase (13.ar.280 s contradiction: tasks all run, yet the ring looked untouched). Dump after the
        # sync instead (_p suffix) to see what the verify launch actually wrote.
        if os.environ.get("DSV41_E2E_BUFD"):
            import numpy as _npp
            _bdd = os.path.join(a.out, "bufd")
            os.makedirs(_bdd, exist_ok=True)
            for _L2 in (2, 20):
                for _nm in ("compress_cache", "compress_idx", "compress_lengths", "index_k", "cmp_state"):
                    _t2 = attn[_L2].w.get(_nm)
                    if _t2 is not None:
                        _npp.save(os.path.join(_bdd, "L%d_%s_p.npy" % (_L2, _nm)),
                                  _t2.detach().float().cpu().numpy())
            if RANK == 0:
                _rsp = attn[2].w.get("req_slots")
                if _rsp is not None:
                    print("[req_slots post]", _rsp.cpu().numpy().tolist(), flush=True)
        # (rebuild 2026-12-10, structure-verify) THE LAYER-BY-LAYER FORK POINT: for every layer dump the streams
        # the layer returns (20480, the tensor the reference table maps to the fixture L{LL}_st) and the MoE
        # sublayer's x_out (5120, L{LL}_mpost_x), per row. Row t at position 27992+t must equal fixture step t+1.
        # Probe self-check: row 0 must match step 1 in every layer, or the dump is misbound.
        for _L in (0, 1, 2, 20, 37, 38, 39):
            # the attention sublayer's own output: splits a layer-0 fork into "window attention" vs "MoE/mHC"
            # (13.ar.331) THE EXACT HIDDEN the head consumes: the MoE s x_out (the mHC post s next input, gamma
            # normed) -- what the model s forward returns as hidden_states; dumped for 37-39 via the moe loop below
            # (13.ar.318) the LAYER INPUT x (the hc collapse of the residual streams) -- the exact main_hidden the
            # DSpark draft s main_proj consumes
            _xv = attn[_L].w.get("x")
            if _xv is not None:
                _npv.save(os.path.join(a.out, "gen_xin%02d.npy" % _L), _xv.view(-1, HID).float().cpu().numpy())
            _xov = attn[_L].w.get("x_out")
            if _xov is not None:
                _npv.save(os.path.join(a.out, "gen_xo%02d.npy" % _L),
                          _xov.view(-1, HID).float().cpu().numpy())
            _wcv = attn[_L].w.get("window_cache")
            if _wcv is not None:
                # the raw bytes: staging rows (region 1, flat W+t) and the ring rows this launch read
                _npv.save(os.path.join(a.out, "gen_wc%02d.npy" % _L),
                          _wcv.view(torch.uint8).cpu().numpy())
            _qb = (attn[_L].bufs[0].get("wq_b_part") if getattr(attn[_L], "bufs", None) else None)
            if _qb is not None:
                _npv.save(os.path.join(a.out, "gen_qb%02d.npy" % _L),
                          _qb.float().cpu().numpy())
        for _L in range(len(attn)):
            _st = attn[_L].w.get("streams_out")
            if _st is not None:
                _npv.save(os.path.join(a.out, "gen_st%02d.npy" % _L),
                          _st.view(-1, HC * HID).float().cpu().numpy())
            if _L < len(moe):
                _mo = moe[_L].w.get("x_out")
                _mxo_src = _mo
                if _mo is not None:
                    _npv.save(os.path.join(a.out, "gen_mo%02d.npy" % _L),
                              _mo.view(-1, HID).float().cpu().numpy())
                if _L in (37, 38, 39) and _mxo_src is not None:
                    _npv.save(os.path.join(a.out, "gen_mox%02d.npy" % _L),
                              _mxo_src.view(-1, HID).float().cpu().numpy())
        for _t in range(len(_VT)):
            _npv.save(os.path.join(a.out, "gen_logits_row%d.npy" % _t),
                      _GEN_LOGITS.reshape(-1, _GEN_LOGITS.shape[-1])[_t].float().cpu().numpy())
        if RANK == 0:
            log("[vtok] verify forward over %d rows at %d..%d done" % (len(_VT), _base, _base + len(_VT) - 1))
        raise SystemExit(0)
    # (rebuild 2026-12-10) the per-step reset (see step()): every module of the step, so the counters and the 0xFF
    # slots of all 40 layers are reset once before the step s launches instead of the serving build never doing it.
    if EG_ON:
        # (rebuild 2026-12-10, 13.ar.256) every step's Engram rows, once: the fixture's files, in step order.
        _eg_pre = {}
        for _L in sorted(EG_HOST):
            if _L >= a.layers:
                continue
            _rows = []
            for _st in range(_GEN_N + 1):
                _f = os.path.join(PRE, "layers", f"step{_st + 1}", f"L{EG_HOST[_L]:02d}_eg_emb.f32")
                if not os.path.exists(_f):
                    break
                _rows.append(torch.from_numpy(__import__("numpy").fromfile(_f, dtype=np.float32)).to(dev).bfloat16())
            if len(_rows) == _GEN_N + 1:
                _eg_pre[_L] = torch.stack(_rows)
        globals()["_EG_PRE"] = _eg_pre if _eg_pre else None
    _STEP_RESET = os.environ.get("DSV41_E2E_STEP_RESET", "0") != "0"
    # (rebuild 2026-12-10, 13.ar.256) the per-step diagnostics (the 517 KB logits copy, the KV dumps, the three
    # `.item()` syncs) are off by default: each one drains the step's replay and writes to disk, and together they
    # were ~2 ms of the wall time the TPOT line is measured on. Validation runs set DSV41_E2E_DUMPS=1.
    _DUMPS = os.environ.get("DSV41_E2E_DUMPS", "0") != "0"
    _STEP_RESET_MODS = [m for m in ((list(ATTN_TAIL) + list(attn_post) + [f[0] for f in FSUB])
                                   if FUSE else
                                   (list(attn) + list(moe) + list(ATTN_TAIL) + list(attn_post)))
                        if getattr(m, "sk", None) is not None]
    _STEP_RESET_MODS += [m.head_kernel for m in moe if getattr(m, "head_kernel", None) is not None]   # (impl13-headsplit) split L39 head kernel
    _g0_dev = g0.float().to(dev)                      # the layer-0 norm gamma, on the device (g0 is host)
    _toks, _dev_us, _wall_us, _lhs = [], [], [], []
    if RANK == 0:   # the head input as the fixture left it, before any decode step runs
        import numpy as _npz
        _npz.save(os.path.join(a.out, "headin_pre.npy"),
                  moe[-1].w["x_out"].view(T, HID).float().cpu().numpy())
    for _i in range(_GEN_N):
        if os.environ.get("DSV41_E2E_PRELOAD"):
            # (rebuild 2026-12-09) THE STEP INPUT IS A ONE-LAUNCH-LATE SNAPSHOT (measured: the ring rows hold
            # K(token i-1) at position i, while the kernel's x slot points at the global x and that tensor holds
            # the right token). Write step i+1's input BEFORE step i: step i reads the snapshot taken at the
            # START of the previous launch, so it is unaffected, and step i+1 then finds this step's token.
            _pl = [int(t) for t in os.environ["DSV41_E2E_GEN_FORCE"].split(",") if t.strip()]                 if os.environ.get("DSV41_E2E_GEN_FORCE") else []
            if _i < len(_pl):
                _pt = _pl[_i]
                _pe = _emb_dev[_pt].float()
                _px = (_pe * torch.rsqrt(_pe.square().mean() + cfg["norm_eps"]) * _g0_dev).to(dtype=torch.bfloat16)
                x[0].copy_(_px)
                zeros_R[0].copy_(_emb_dev[_pt].expand(HC, HID))
                if "x" in attn[0].w:
                    attn[0].w["x"].view(T, HID)[0].copy_(_px)
                for _nm in ("streams", "R"):
                    if _nm in attn[0].w:
                        _t = attn[0].w[_nm]
                        if _t.numel() == T * HC * HID:
                            _t.view(T, HC, HID)[0].copy_(_emb_dev[_pt].expand(HC, HID))
                torch.cuda.synchronize(dev)
                if RANK == 0:
                    log("[preload] i=%d wrote token %d for step %d" % (_i, _pt, _i + 1))
        if os.environ.get("DSV41_E2E_XFILL"):
            # (rebuild 2026-12-09) the mHC post's `sent` arrives through the sum_store mailbox in the exchange
            # region, documented as 0xFF-filled and re-armed by its reader. With REARM off nothing re-arms it,
            # so the post consumes the previous launch's attention output (measured: corr 0.99978 with exactly
            # that combination). Refill the region with the sentinel before the replay so its poll must wait.
            for _la in attn:
                _xv = getattr(_la, "exchange_view", None)
                if _xv is not None and _xv.numel():
                    _xv.view(torch.uint8).fill_(0xFF)
            torch.cuda.synchronize(dev)
            if RANK == 0 and _i == 0:
                log("[xfill] refilled every layer's exchange region with 0xFF before each replay")
        _abs = int(os.environ.get("DSV41_E2E_ZERO_SLOT_ABS", "-1"))
        if _abs >= 0:
            # (rebuild 2026-12-10) wipe one ABSOLUTE ring row (never written by this step) before the replay.
            # If a step's output does not move, that step's attention is not reading this cache tensor.
            for _la in attn:
                _wc = _la.w.get("window_cache")
                if _wc is not None:
                    _u = _wc.view(torch.uint8)
                    _rs = _u.numel() // _u.shape[1]
                    _u.reshape(-1)[_abs * _rs:(_abs + 1) * _rs].zero_()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                log("[zabs] i=%d wiped absolute KV row %d in every layer" % (_i, _abs))
        if os.environ.get("DSV41_E2E_ZERO_SELF_SLOT"):
            # (rebuild 2026-12-10) does the attention read the KV row its own kv_post writes in this launch?
            # Zero exactly that row before the replay. If the read is ordered after the write the zero is
            # overwritten and the step is bit-identical; if the attention reads first, the zero reaches the
            # output -- and at step >= 1 that is the "self slot stale" case the oracle prices at 20.9 pct.
            _p = int(positions[0].item())
            _r = _p % int(Lm.attn_demo.W)
            for _la in attn:
                _wc = _la.w.get("window_cache")
                if _wc is not None:
                    _u = _wc.view(torch.uint8)
                    _rs = _u.numel() // _u.shape[1]
                    _u.reshape(-1)[_r * _rs:(_r + 1) * _rs].zero_()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                log("[zself] i=%d wiped the self KV row %d (position %d) in every layer" % (_i, _r, _p))
        _ff = os.environ.get("DSV41_E2E_FFILL")
        if _ff:
            # (rebuild 2026-12-09) candidate fix, harness side only: the kv_post path consumes the PREVIOUS launch's
            # parts (measured: the ring row is K(token i-1) while the position is i), i.e. its 0xFF poll passes on a
            # buffer the previous launch left behind. Refill the named node buffers with the 0xFF sentinel before the
            # replay so the poll has to wait for THIS launch's producer. Names: comma-separated (e.g. wkv_part).
            for _nm in _ff.split(","):
                _nm = _nm.strip()
                if not _nm:
                    continue
                for _la in attn:
                    _b = _la.bufs[0] if getattr(_la, "bufs", None) else None
                    _t = _b.get(_nm) if hasattr(_b, "get") else None
                    if _t is not None:
                        _t.view(torch.uint8).fill_(0xFF)
            torch.cuda.synchronize(dev)
            if RANK == 0 and _i == 0:
                log("[ffill] refilled %s in every layer before each replay" % _ff)
        if RANK == 0 and os.environ.get("DSV41_E2E_INP_PROBE"):
            # (rebuild 2026-12-09) WHICH buffer does the step actually read? The KV rows say the token lags one
            # step while the position advances: print the kernel's slots and the content of every candidate.
            try:
                _kx = int(attn[0].sk.get_binding("x"))
                _ks = int(attn[0].sk.get_binding("streams"))
            except Exception:
                _kx, _ks = -1, -1
            _parts = []
            for _nm, _t in (("x", x), ("w.x", attn[0].w.get("x")), ("zeros_R", zeros_R),
                            ("w.streams", attn[0].w.get("streams"))):
                if _t is not None:
                    _v = _t.reshape(-1)[:HID].float()
                    _parts.append("%s=%d(n=%.4f,s=%.4f)" % (_nm, int(_t.data_ptr()), float(_v.norm()), float(_v.sum())))
            log("[inp] i=%d kernel.x=%d kernel.streams=%d " % (_i, _kx, _ks) + " ".join(_parts))
        _wall0 = time.perf_counter()
        _e0, _e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        _e0.record()
        if RANK == 0 and _i == 0:
            _p = [int(attn[_L].w["window_cache"].data_ptr()) for _L in (0, 2)]
            _n = sum(1 for _la in attn if _la.w.get("window_cache") is not None)
            log("[loop] layers with window_cache=%d  L0=%d L2=%d" % (_n, _p[0], _p[1]))
            _xw = attn[0].w.get("x")
            log("[xptr] global x=%d  attn0.w[x]=%s  same=%s  zeros_R=%d  attn0.w[R]=%s"
                % (int(x.data_ptr()),
                   int(_xw.data_ptr()) if _xw is not None else -1,
                   (_xw is not None and int(_xw.data_ptr()) == int(x.data_ptr())),
                   int(zeros_R.data_ptr()),
                   int(attn[0].w["streams"].data_ptr()) if "streams" in attn[0].w else -1))
        if os.environ.get("DSV41_E2E_ZERO_WIN_ROW") and _i <= 2:
            # did step 1 read the KV row step 0 just wrote? wipe exactly that row (the position step 0 ran
            # at) and compare step 1 against a normal run.
            # (rebuild 2026-12-09) the row stride is the LAST dim of the cache (528 = D + D/32 for this
            # layout); the earlier 576/separate-scale offsets addressed row 96 instead and proved nothing.
            _r = _POS_CUR[0] % _W_TAB
            for _la in attn:
                _wc = _la.w.get("window_cache")
                if _wc is not None:
                    _u = _wc.view(torch.uint8)
                    _rs = _u.numel() // _u.shape[1]
                    _fl = _u.reshape(-1)
                    _fl[_r * _rs:(_r + 1) * _rs].zero_()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                log("[zerowin] i=%d wiped KV row %d (%d B/row) in every layer" % (_i, _r, _rs))
        if os.environ.get("DSV41_E2E_ZERO_X_STEP1") and _i == 1:
            # is a LATER replay still reading x? wipe it and compare this step's logits with the normal run.
            x.zero_()
            zeros_R.zero_()
            torch.cuda.synchronize(dev)
            log("[zerox1] x zeroed before step 1")
        if os.environ.get("DSV41_E2E_RECAPTURE_EACH") and _i > 0:
            # 13.ar.231: only the first replay reads the harness's updates. Re-capture the step's graphs so
            # every step's graph is instantiated against the state written just above; a run that follows
            # the golden trajectory with this on proves the diagnosis (and is the slow reference path).
            globals()["_G"] = []
            capture_graph()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                log(f"[recap] re-captured graphs before step {_i}")
        # (rebuild 2026-12-09) THE STEP'S ENGRAM ROWS. The Engram layers (1, 14) REPLACE the residual, so a decode
        # step must feed that step's gathered rows -- full_decode does exactly this (``_eg_step_rows(step_no, L)``).
        # The harness loaded them once, for the verify step's T candidates: a sequential decode then repeats the
        # first step's residual for ever, which is a frozen model whatever the KV or the position does.
        if EG_ON:
            for _L in sorted(EG_HOST):
                if _L >= a.layers:
                    continue
                _shift = int(os.environ.get("DSV41_E2E_EG_SHIFT", "0"))
                # (rebuild 2026-12-10, 13.ar.256) PRELOADED at start-up: the fixture's rows are static, so the step
                # does a device-to-device copy instead of a read + a host conversion + an H2D (the last ~0.2 ms of
                # the wall budget the TPOT line is measured on).
                _pre = globals().get("_EG_PRE")
                if _pre is not None and _L in _pre and 0 <= _i + _shift < _pre[_L].shape[0]:
                    EG_EMB[_L].copy_(_pre[_L][_i + _shift].view(1, -1).expand(T, -1))
                else:
                    _f = os.path.join(PRE, "layers", f"step{_i + 1 + _shift}", f"L{EG_HOST[_L]:02d}_eg_emb.f32")
                    if os.path.exists(_f):
                        _row = torch.from_numpy(__import__("numpy").fromfile(_f, dtype=np.float32)).to(dev).bfloat16()
                        # copy INTO the bound tensor: a replay uses the address captured at capture, so
                        # replacing the object would not reach the graph
                        EG_EMB[_L].copy_(_row.view(1, -1).expand(T, -1))
        if RANK == 0 and os.environ.get("DSV41_E2E_EGBIND") and _i == 0:
            # (rebuild 2026-12-10) does the per-step Engram row tensor reach the graph? The whole chain repeating
            # the previous step s trajectory points at layer 1 s Engram REPLACE: if the graph holds a different
            # address than EG_EMB, every step re-feeds the capture-time rows whatever the host writes.
            for _L in sorted(EG_HOST):
                if _L >= a.layers:
                    continue
                _w = attn[_L].w.get("eg_emb")
                _b = -1
                try:
                    _b = int(attn[_L].sk.get_binding("eg_emb"))
                except Exception:
                    pass
                log("[egbind] L%d kernel=%d w=%d EG_EMB=%d ok=%s" % (
                    _L, _b, int(_w.data_ptr()) if _w is not None else -1, int(EG_EMB[_L].data_ptr()),
                    _b == int(EG_EMB[_L].data_ptr())))
        if os.environ.get("DSV41_E2E_RECAP_AFTER_INPUTS") and _i > 0:
            # (rebuild 2026-12-10) RECAPTURE WITH THIS STEP'S INPUTS: the input tensors (x, streams, the Engram
            # rows for this step, the tables) are all written by now, one line above. If a graph replay bakes the
            # values its kernels read at capture (the evidence for window_cache and the earlier RECAPTURE_EACH
            # order is consistent with that), capturing here makes every step's replay run on this step's data.
            globals()["_G"] = []
            capture_graph()
            torch.cuda.synchronize(dev)
            if RANK == 0:
                log("[recap] re-captured graphs AFTER this step's inputs, before step %d" % _i)
        _ph_t = [time.perf_counter()] if (RANK == 0 and os.environ.get("DSV41_E2E_PHASE_TIME")) else None
        _GEN_PENDING[0] = _i > 0    # step 0 runs at the fixture's position; later steps advance
        if _ph_t:
            _ph_t.append(time.perf_counter())
        step()                      # runs the 40 layers at the current position, writes logits
        if _ph_t:
            _ph_t.append(time.perf_counter())
        _GEN_PENDING[0] = False
        _e1.record()
        if RANK == 0 and int(os.environ.get("DSV41_E2E_ZERO_ROW", "0")) == -2 and _i == 1:
            torch.cuda.synchronize(dev)
            log("[kvck] after step1, L0 cache byte-sum = %.1f"
                % float(attn[0].w["window_cache"].view(torch.uint8).float().sum()))
        # the head runs on the host (see _head_logits): recompute it from the last layer's x, which
        # the replay just wrote, instead of reading the capture-time copy in w["logits"].
        # the step is enqueued on its own launch stream; the host head below runs on the caller stream,
        # so without this the read races the replay and returns the PREVIOUS step s buffers (measured:
        # step k s output equalled step k-1 s sample, bit for bit).
        torch.cuda.synchronize(dev)
        if RANK == 0 and os.environ.get("DSV41_E2E_BUFD"):
            # (rebuild 2026-12-09) WHICH buffer lags: x_q (act_quant of x) and the wkv GEMM's K parts, right after
            # the step. Compare with the quantized x of this token vs the previous one, computed on the host.
            import numpy as _npb
            _bd = os.path.join(a.out, "bufd")
            os.makedirs(_bd, exist_ok=True)
            _b0 = attn[0].bufs[0] if getattr(attn[0], "bufs", None) else {}
            for _nm in ("x_q", "wkv_part", "wq_a_part", "hc_coef", "hc_mix"):
                pass
            for _L2 in (2, 20):
                for _nm in ("compress_cache", "compress_idx", "compress_lengths", "index_k", "cmp_state", "latent"):
                    _t = attn[_L2].w.get(_nm)
                    if _t is not None:
                        _npb.save(os.path.join(_bd, "L%d_%s_%d.npy" % (_L2, _nm, _i)),
                                  _t.detach().float().cpu().numpy())
            for _nm in ("y", "x_out", "streams_out"):
                _t = attn[0].w.get(_nm)
                if _t is not None:
                    _npb.save(os.path.join(_bd, "%s_%d.npy" % (_nm, _i)),
                              _t.detach().float().cpu().numpy())
        if RANK == 0:
            import numpy as _npl
            for _L in (0, 1, 5, 20, 39):
                _st = attn[_L].w.get("streams_out")
                if _st is not None:
                    _npl.save(os.path.join(a.out, f"sens_s{_L:02d}_{_i}.npy"),
                              _st.float().cpu().numpy())
                for _tag, _lst in (("a", attn), ("m", moe)):
                    _t = _lst[_L].w.get("x_out") if _L < len(_lst) else None
                    if _t is not None:
                        _npl.save(os.path.join(a.out, f"sens_{_tag}{_L:02d}_{_i}.npy"),
                                  _t.float().cpu().numpy())
        if RANK == 0:
            import numpy as _nph
            _hin = moe[-1].w["x_out"].view(T, HID)
            _nph.save(os.path.join(a.out, f"headin_{_i}.npy"), _hin.float().cpu().numpy())
        # The head's input is the LAST ATTENTION POST's x, the tensor the eager path hands its own head
        # call -- not moe[-1].w["x_out"], which the decode step never rewrites (measured: identical before
        # and after a step, which is why every step's logits were the initial eager step's).
        # DSV41_E2E_GEN_HEAD_HOST=1 (default): recompute the head on the host from the attention post's
        # x_out. 0: trust the kernel -- if the last MoE carries the head nodes it writes w["logits"] itself.
        if os.environ.get("DSV41_E2E_GEN_HEAD_HOST", "1") != "0":
            _hsrc = None
            if attn_post and "x_out" in attn_post[-1].w:
                _hsrc = attn_post[-1].w["x_out"].view(T, HID)
            elif "x_out" in moe[-1].w:
                _hsrc = moe[-1].w["x_out"].view(T, HID)
            _GEN_LOGITS.copy_(_head_logits(len(moe) - 1, _hsrc))
        torch.cuda.synchronize(dev)
        if os.environ.get("DSV41_E2E_ZERO_ROW") and _i == 0:
            # destructive probe: wipe the row this step just wrote. If the next step's logits change, the
            # attention really reads that row; if they do not, the KV it writes is never consumed.
            _L = int(os.environ["DSV41_E2E_ZERO_ROW"])
            if _L == -2:   # every layer's cache, wiped
                for _la in attn:
                    _wc2 = _la.w.get("window_cache")
                    if _wc2 is not None:
                        _wc2.view(torch.uint8).reshape(-1).zero_()
                torch.cuda.synchronize(dev)
                if RANK == 0:
                    log("[zerorow] wiped every layer's window cache")
                _L = -1
            _wc = attn[_L].w.get("window_cache")
            if _wc is not None:
                _r = (_POS_CUR[0] % _W_TAB) if _L >= 0 else -1
                _flat = _wc.view(torch.uint8).ravel()
                if _r < 0:   # -1: wipe the whole cache of this layer (does attention read it at all?)
                    _flat.zero_()
                else:
                    _flat[_r * 576:(_r + 1) * 576].zero_()
                    _flat[128 * 576 + _r * 8: 128 * 576 + (_r + 1) * 8].zero_()
                torch.cuda.synchronize(dev)
                if RANK == 0:
                    log(f"[zerorow] wiped L{_L} row {_r} (position {_POS_CUR[0]})")
                if RANK == 0 and int(os.environ.get("DSV41_E2E_ZERO_ROW", "0")) == -2:
                    _ck = float(attn[0].w["window_cache"].view(torch.uint8).float().sum())
                    log("[kvck] after wipe, L0 cache byte-sum = %.1f" % _ck)
        if _ph_t:
            _ph_t.append(time.perf_counter())
        _tok = int(torch.argmax(_GEN_LOGITS[0]).item())          # greedy sample (drains the step)
        if _ph_t:
            _ph_t.append(time.perf_counter())
        _force = os.environ.get("DSV41_E2E_GEN_FORCE")
        # GEN_FORCE may be a comma list: the token fed into step _i+1 is entry _i. That lets a run follow
        # the golden trajectory exactly (201, 361, 38783, ...) and compare each step's logits with the
        # reference's, which separates "the context is wrong" from "the sampler is wrong".
        _fl = [int(t) for t in _force.split(",") if t.strip()] if _force else []
        if _fl and _i < len(_fl):
            _tok = _fl[_i]
            if RANK == 0:
                log(f"[gen] step{_i} sample overridden: feeding {_tok} into step {_i + 1}")
        elif _force and (_i == 0 or _i + 1 < _GEN_N):
            # diagnostic: feed a FIXED token into step 1, so two runs that differed at step 0 are
            # directly comparable at step 1 (identical step-1 logits == step 0's KV was invisible).
            _tok = int(_force) + (_i & 1) * 1000   # two far-apart tokens, so the chain cannot hide the change
            if RANK == 0:
                log(f"[gen] step0 sample overridden: feeding {_tok} into step 1")
        _ev = _emb_dev[_tok].float()                     # [HID]
        _xn = (_ev * torch.rsqrt(_ev.square().mean() + cfg["norm_eps"]) * _g0_dev).to(dtype=torch.bfloat16)
        x[0].copy_(_xn)
        zeros_R[0].copy_(_emb_dev[_tok].expand(HC, HID))
        # The layer's kernels read the tensors THEY were bound to, and a replay uses the binding captured
        # at capture time: attn[0].w["x"] / ["streams"] are different buffers from the globals above
        # (measured: x=...2720 vs w[x]=...7136). Write the step's input into the layer's own buffers too,
        # otherwise every step replays the capture-time input and the whole chain ignores the token.
        if "x" in attn[0].w:
            attn[0].w["x"].view(T, HID)[0].copy_(_xn)
        for _nm in ("streams", "R"):
            if _nm in attn[0].w:
                _t = attn[0].w[_nm]
                if _t.numel() == T * HC * HID:
                    _t.view(T, HC, HID)[0].copy_(_emb_dev[_tok].expand(HC, HID))
        if _ph_t:
            _ph_t.append(time.perf_counter())
        torch.cuda.synchronize(dev)
        if _ph_t:
            _ph_t.append(time.perf_counter())
        if RANK == 0 and _ph_t:
            _d = [(b - a) * 1e6 for a, b in zip(_ph_t, _ph_t[1:])]
            log("[phase] step %d: pre %.0f | step-enqueue %.0f | step-sync %.0f | argmax+item %.0f | writes %.0f | sync %.0f us"
                % (_i, _d[0], _d[1], _d[2], _d[3], _d[4], _d[5]))
        if RANK == 0 and _DUMPS:
            import numpy as _npx
            _npx.save(os.path.join(a.out, f"xin_{_i}.npy"),
                      x[0].float().cpu().numpy())
            log("[xin] step%d tok=%d x_norm=%.4f x_sum=%.4f"
                % (_i, _tok, float(x[0].float().norm()), float(x[0].float().sum())))
        _wall = (time.perf_counter() - _wall0) * 1e6
        if RANK == 0 and _DUMPS:   # this step's first layers, for the fixture's per-step reference rows
            import numpy as _np
            for _L in (0, 1, 2):
                if _L < len(attn):
                    _v = attn[_L].w.get("x_out")
                    if _v is not None:
                        _np.save(os.path.join(a.out, f"gen_L{_L:02d}_{_i}.npy"),
                                 _v.float().cpu().numpy())
        if RANK == 0 and _DUMPS:
            # (rebuild 2026-12-10, structure-verify) the SEQUENTIAL reference for a verify row: every layer's
            # streams_out and attention x_out after this step, so row t of a batched verify can be compared with
            # the same token/position computed one step at a time.
            import numpy as _npg
            for _L in range(len(attn)):
                _stg = attn[_L].w.get("streams_out")
                if _stg is not None:
                    _npg.save(os.path.join(a.out, "gen_st%02d_%d.npy" % (_L, _i)),
                              _stg.view(-1, HC * HID).float().cpu().numpy())
                _xog = attn[_L].w.get("x_out")
                if _xog is not None:
                    _npg.save(os.path.join(a.out, "gen_xo%02d_%d.npy" % (_L, _i)),
                              _xog.view(-1, HID).float().cpu().numpy())
                if _L in (0, 20):
                    _wcg = attn[_L].w.get("window_cache")
                    if _wcg is not None:
                        _npg.save(os.path.join(a.out, "gen_wc%02d_%d.npy" % (_L, _i)),
                                  _wcg.view(torch.uint8).cpu().numpy())
                _qbg = (attn[_L].bufs[0].get("wq_b_part") if getattr(attn[_L], "bufs", None) else None)
                if _qbg is not None and _L == 0:
                    _npg.save(os.path.join(a.out, "gen_qb%02d_%d.npy" % (_L, _i)),
                              _qbg.float().cpu().numpy())
        if RANK == 0 and _DUMPS:   # the full distribution per step, for the golden top-k comparison
            import numpy as _np
            _np.save(os.path.join(a.out, f"gen_logits_{_i}.npy"),
                     _GEN_LOGITS[0].float().cpu().numpy())
            # (13.ar.288) the same per-step caches the spec block dumps: the sequential reference for the
            # multi-block byte comparison
            _gd = os.path.join(a.out, "cache"); os.makedirs(_gd, exist_ok=True)
            for _L2 in (2, 20):
                for _nm in ("compress_cache", "compress_idx", "cmp_state", "window_cache"):
                    _t2 = attn[_L2].w.get(_nm)
                    if _t2 is not None:
                        _np.save(os.path.join(_gd, f"s{_i}_L{_L2}_{_nm}.npy"),
                                 _t2.view(torch.uint8).cpu().numpy())
        if _DUMPS:
            _lh = int(_GEN_LOGITS[0].view(torch.int32).to(torch.int64).sum().item())
            _lm = float(_GEN_LOGITS[0].max().item())
        else:
            _lh, _lm = 0, float("nan")
        _toks.append(_tok); _wall_us.append(_wall); _dev_us.append(_e0.elapsed_time(_e1) * 1e3)
        _lhs.append(_lh)
        if RANK == 0 and _DUMPS and (_i < 8 or _i == _GEN_N - 1):
            if RANK == 0:   # did the step's KV write land, and does it survive to the next step?
                import numpy as _np
                _wc = attn[0].w.get("window_cache")
                if _wc is not None:
                    if os.environ.get("DSV41_E2E_KV_LOC_PROBE"):
                        _lw = attn[0].w.get("window_loc")
                        if _lw is not None:
                            log("[kvloc] step%d kernel window_loc=%s" % (_i, _lw.tolist()))
                    _flat = _wc.view(torch.uint8)
                    _np.save(os.path.join(a.out, f"kv_full_{_i}.npy"),
                             _flat.cpu().numpy())
                    if _i == 0:
                        _loc0 = int(TABLES["window_loc"][0].item())
                        _row0 = int(TABLES["window_rows"][0][0].item())
                        log("[kvcache] shape=%s loc=%d rows00=%d bytes=%d"
                            % (tuple(_wc.shape), _loc0, _row0, _flat.numel()))
            if RANK == 0:   # which candidate tensor actually moves between steps?
                _parts = []
                for _nm, _t in (("moe39.x_out", moe[-1].w.get("x_out")),
                                ("moe39.streams", moe[-1].w.get("streams_out")),
                                ("attn39.x_out", attn[-1].w.get("x_out")),
                                ("attn39.streams", attn[-1].w.get("streams_out"))):
                    if _t is not None:
                        _parts.append(f"{_nm}={float(_t.float().abs().sum()):.1f}")
                log("[cand] " + "  ".join(_parts))
            _wl = int(TABLES["window_loc"][0].item()) if TABLES is not None else -1
            _wr = int(TABLES["window_rows"][0, 0].item()) if TABLES is not None else -1
            log(f"[win] i={_i} W={_W_TAB} loc={_wl} rows[0][0]={_wr} pos={int(positions[0].item())}")
            log(f"[gen] {_i:3d} pos {int(positions[0].item())} tok {_tok:6d} step {_dev_us[-1]:8.1f} us  "
                f"wall {_wall:8.1f} us  logits_sum {_lh}  max {_lm:.4f}  "
                f"{'SAME' if _i and _lh == _lhs[-2] else 'CHANGED'}")
    if RANK == 0:
        import statistics as _st
        # token 0 pays the embedding table's first touch (144-179 ms) and is not a steady-state
        # token: the TPOT statistics start at token 1, and say so rather than averaging it in.
        _w = sorted(_wall_us[1:] if len(_wall_us) > 1 else _wall_us)
        _d = sorted(_dev_us[1:] if len(_dev_us) > 1 else _dev_us)
        _res = {"tokens": _toks, "us_wall": [round(v, 1) for v in _wall_us],
                "us_step": [round(v, 1) for v in _dev_us],
                "tpot_median_us": round(_st.median(_w), 1), "tpot_mean_us": round(_st.mean(_w), 1),
                "tpot_min_us": round(_w[0], 1), "tpot_p90_us": round(_w[int(0.9 * (len(_w) - 1))], 1),
                "step_median_us": round(_st.median(_d), 1),
                "tokens_per_s": round(1e6 / _st.median(_w), 1),
                "tokens_per_s_mean": round(1e6 / _st.mean(_w), 1),
                "n_tokens_counted": len(_w)}
        with open(os.path.join(a.out, "gen_tokens.json"), "w") as _f:
            json.dump(_res, _f, indent=1)
        log(f"[gen] TPOT median {_res['tpot_median_us']} us  mean {_res['tpot_mean_us']}  "
            f"min {_res['tpot_min_us']}  p90 {_res['tpot_p90_us']}  = {_res['tokens_per_s']} tok/s "
            f"(median; {_res['tokens_per_s_mean']} on the mean; token 0 excluded, n={_res['n_tokens_counted']})")
        log(f"[gen] first token (embedding table first touch): {_wall_us[0]:.0f} us -- excluded")
        log(f"[gen] device step median {_res['step_median_us']} us (sampler excluded)")
        log(f"[gen] tokens: {_toks}")
    dist.barrier()
    if RANK == 0:
        for _l in fused + attn + moe:
            _l.sk.finalize()
    dist.barrier()
    dist.destroy_process_group()
    os._exit(0)

for _ in range(a.reps):
    if a.flush_l2_mb > 0:
        torch.empty(a.flush_l2_mb << 20, dtype=torch.uint8, device=dev).zero_()
    if not _NO_STEP_SYNC:
        torch.cuda.synchronize()
    if HOSTT:
        _HW.clear()
    # (13.ar.23) DSV41_E2E_SPACER=<cycles>: one trivial kernel on the step's stream just before the timed region.
    # The alternation flips once per graph launch (13.ar.21) and the step's replay is always the same side of it, so
    # the question here is what a kernel that is NOT a graph launch does to that phase: if the replay after it is fast
    # every step, the flip is cheap to absorb outside the timed region; if nothing moves, it is keyed to the graph
    # launch itself and no kernel inserted before it can help.
    if os.environ.get("DSV41_E2E_SPACER", "0") != "0":
        torch.cuda._sleep(int(os.environ.get("DSV41_E2E_SPACER", "0")))
    if _NO_STEP_SYNC:
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    step()
    end.record()
    if _STAMP_BLOCKS and _STAMP_N[0] in _STAMP_BLOCKS:
        from mirage.mpk.static_harness import Harness as _TimingHarness
        for _li in _STAMP_LAYERS:
            for _kind, _layer in (("attn", attn[_li]), ("moe", moe[_li])):
                _th = _TimingHarness(_layer.sk)
                _rep = dict(block=_STAMP_N[0], position=pos, rank=RANK, kind=_kind, layer=_li,
                            schedule=os.path.join(_layer.out, "schedules", "schedule_gpu%d.json" % RANK),
                            timing=_th.timing()[0], tasks=_th.task_times()[0])
                with open(os.path.join(a.out, "verify_stamps_b%d_l%d_k%s_r%d.json" % (_STAMP_N[0], _li, _kind, RANK)), "w") as _fh:
                    json.dump(_rep, _fh, separators=(",", ":"))
    _STAMP_N[0] += 1
    if _NO_STEP_SYNC:
        _evs_all.append((start, end))
    else:
        torch.cuda.synchronize()
    # (FINDINGS 12.59.16) DIAGNOSIS: a cross-rank step barrier. torch.cuda.synchronize() above is per-rank, so the
    # step boundary is only a local one: this rank can finish step n, sync, and enter step n+1 while a peer is still
    # polling in step n -- and the ring re-arms every fragment it consumed at the end of a step, so the generation
    # this rank then publishes is the exact one the peer is waiting for. A host barrier closes that window; the
    # question it answers is whether the drift is purely "no step barrier" or something inside the ring itself.
    if STEP_BAR:
        import torch.distributed as _d
        _d.barrier()
        torch.cuda.synchronize()
    _sig()
    if os.environ.get("DSV41_E2E_KVGEN", "0") == "2":   # per step: exactly one generation per step, under the same sync
        _kv_census(f"step {_ + 1}")
    if not _NO_STEP_SYNC:
        evs.append(start.elapsed_time(end) * 1e3)
    # (13.ar.22) DSV41_E2E_CLOCKS: the SM and memory clock and the power draw right after the step, next to its time.
    # The slow steps run every kernel ~25% slower (13.ar.18), with the host-side gap unchanged, and the penalty scales
    # with the layer count (175 us at 10, 730 at 40) -- the signature of a throughput difference and not of a stall,
    # so the clock is read at the step instead of sampled from outside (a 3.4 ms step alternating at ~147 Hz aliases
    # against any sampler slower than the step).
    if os.environ.get("DSV41_E2E_CLOCKS", "0") != "0" and RANK == 0:
        if _NVB is None:
            import pynvml as _nv
            _nv.nvmlInit()
            _NVB = (_nv, _nv.nvmlDeviceGetHandleByIndex(0))
        _nv, _h = _NVB
        _sm = _nv.nvmlDeviceGetClockInfo(_h, _nv.NVML_CLOCK_SM)
        _mem = _nv.nvmlDeviceGetClockInfo(_h, _nv.NVML_CLOCK_MEM)
        _pw = _nv.nvmlDeviceGetPowerUsage(_h) / 1000.0
        log(f"  clk {_ + 1}: sm {_sm} mem {_mem} pwr {_pw:.0f} W  step {evs[-1]:.1f} us")
    if os.environ.get("DSV41_E2E_STEPS", "0") != "0" and RANK == 0 and not _NO_STEP_SYNC:
        log(f"  step {_ + 1}: {evs[-1]:.1f} us")
    if os.environ.get("DSV41_E2E_STEP_SPANS", "0") != "0" and RANK == 0 and not FUSE:
        from mirage.mpk.static_harness import Harness as _H
        _as = sum(_H(attn[_i].sk).span_us() for _i in range(a.layers))
        _ms = sum(_H(moe[_i].sk).span_us() for _i in range(a.layers))
        log(f"  step {_ + 1} spans: attn {_as:.1f} moe {_ms:.1f} sum {_as + _ms:.1f} "
            f"gap {evs[-1] - _as - _ms:.1f} us")
        json.dump({"step": _ + 1, "step_us": evs[-1],
                   "attn": [_H(attn[_i].sk).span_us() for _i in range(a.layers)],
                   "moe": [_H(moe[_i].sk).span_us() for _i in range(a.layers)]},
                  open(os.path.join(a.out, "step_spans_%d.json" % (_ + 1)), "w"))
        # (13.ar.12) the same step split by launch segment: entry -> barrier is the prologue (the reset loop for the
        # OTHER buffer set, and, on a start-barrier build, the wait for the last rank); barrier -> end is the tasks.
        # start_barrier is one word written by every SM, so it holds the LAST SM's prologue end; stamp_start's min is
        # the FIRST SM's entry. Both terms are differences inside one launch on one GPU, so no cross-rank basis.
        _sk = {}
        for _tag, _sks in (("attn", [attn[_i].sk for _i in range(a.layers)]),
                           ("moe", [moe[_i].sk for _i in range(a.layers)])):
            _e, _b, _n = 0, 0, 0
            for _sk1 in _sks:
                _d = _sk1.layout()
                _st = _H(_sk1)._array(0, "stamps", _np.int64).reshape(_d["num_sms"], _d["num_stamps"])
                _e0 = int(_st[:, _d["stamp_start"]].min())
                _b0 = int(_H(_sk1)._array(0, "start_barrier", _np.int64)[0])
                _e1 = int(_st[:, _d["stamp_end"]].max())
                _e += _b0 - _e0
                _b += _e1 - _b0
                _n += 1
            _sk[_tag] = (_e / 1e3, _b / 1e3)
        log(f"  step {_ + 1} segs: attn prologue {_sk['attn'][0]:.1f} work {_sk['attn'][1]:.1f} | "
            f"moe prologue {_sk['moe'][0]:.1f} work {_sk['moe'][1]:.1f} us")
    if os.environ.get("DSV41_E2E_STEP_CURVE", "0") != "0" and RANK == 0 and not FUSE:
        # (13.ar.16) is the slow step's 700 us injected at the step boundary, or accumulated layer by layer?
        # Print every launch's own span for this step, so the two shapes separate: a boundary offset makes layer 0
        # already slow and the rest follow; accumulation makes the early layers fast and the late ones slow by a
        # growing amount. Per-launch spans are within one GPU, so no cross-rank timer basis is involved.
        from mirage.mpk.static_harness import Harness as _HC
        _curve = [(_HC(attn[_i].sk).span_us(), _HC(moe[_i].sk).span_us()) for _i in range(a.layers)]
        log("  step %d curve: " % (_ + 1) + " ".join("%.0f/%.0f" % (av, mv) for av, mv in _curve))
        json.dump({"step": _ + 1, "step_us": evs[-1], "curve": _curve},
                  open(os.path.join(a.out, "step_curve_%d.json" % (_ + 1)), "w"))
    if HOSTT and RANK == 0:
        at, mo = _HW.get("attn", 0.0) * 1e6, _HW.get("moe", 0.0) * 1e6
        fu = _HW.get("fused", 0.0) * 1e6            # (--fuse-sublayers: one launch a layer, attn and moe above are 0)
        prep = _HW.get("sa_flash_prep", 0.0) * 1e6
        rep = _HW.get("sa_flash_replay", 0.0) * 1e6
        wob = _HW.get("sa_flash_wob", 0.0) * 1e6
        sf = prep + rep + wob
        log(f"  host per step: attn {at:.0f} prep {prep:.0f} replay {rep:.0f} wob {wob:.0f} "
            f"moe {mo:.0f} total {at + sf + mo:.0f} of {evs[-1]:.0f} us "
            f"({100 * (at + sf + mo) / evs[-1]:.0f}%)")
        if Lm.HT_ON:
            tot = sum(Lm.HT.values()) * 1e6
            log("  fused host by section: " + ", ".join(f"{k} {v * 1e6:.0f}" for k, v in Lm.HT.items()) +
                f" (sum {tot:.0f} us a step = {tot / a.layers:.1f} us a launch)")
if _NCU_RANGE:
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    log("ncu: nvtx range_pop e2e_timed")
if _NSYS:
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    log("nsys: cudaProfilerStop")
if HOP_PROF and _HOP_SPANS:
    _per = {}
    for _n, _s, _e in _HOP_SPANS:
        _per.setdefault(_n, []).append(_s.elapsed_time(_e) * 1e3)
    _steps = max(1, a.reps)
    if RANK == 0:
        for _n, _v in _per.items():
            _v.sort()
            _tot = sum(_v)
            log(f"  hopprof {_n}: median {_v[len(_v) // 2]:.2f} us  n {len(_v)}  total {_tot / 1e3:.2f} ms "
                f"({_tot / _steps:.1f} us a step, {100 * _tot / (sum(sum(x) for x in _per.values())):.0f}% of the hop)")
# (13.ar.28) DSV41_E2E_POST_HASH: a fingerprint of the logits AFTER the timed loop, which is the only place a
# host-side write racing an in-flight replay could show up. The loop's one host write is STEP_GEN.add_(1) (the kv's
# generation index); with no per-step synchronize it lands while the previous replay may still be reading that word.
# Equal hashes between NOSYNC=0 and NOSYNC=1 over the same reps is what makes the no-sync measurement a measurement
# rather than a different computation.
if os.environ.get("DSV41_E2E_POST_HASH", "0") != "0":
    torch.cuda.synchronize()
    import hashlib as _hl
    _lf = moe[-1].w["logits"].detach().float().cpu()
    _h = _hl.sha256(_lf.numpy().tobytes()).hexdigest()[:16]
    _am = int(_lf.argmax(dim=-1)[0])
    if RANK == 0:
        log(f"  post-loop logits: sha256 {_h} argmax {_am} sum {float(_lf.sum()):+.6f} "
            f"absmax {float(_lf.abs().max()):.6f}")
if _NO_STEP_SYNC:
    # (13.ar.24) the loop never drained, so the per-step times come from its event pairs now
    torch.cuda.synchronize()
    evs = [s0.elapsed_time(e0) * 1e3 for s0, e0 in _evs_all]
    # (13.ar.100) DIAGNOSIS: every rank's ordered step list. The step is one replay on each rank, and the
    # alternation was localised to attn0 by 13.ar.44 but never compared across the eight ranks (13.ar.45's closing
    # proposal): if all eight drop on the same steps the 2-cycle is one global convoy; if one rank's list is flat or
    # out of phase, the step time is that rank's max and the lag is a load imbalance to find.
    if os.environ.get("DSV41_E2E_RANK_STEPS", "0") != "0":
        print("[rank %d] steps_ordered " % RANK + " ".join("%.1f" % x for x in evs), flush=True)
    if RANK == 0 and os.environ.get("DSV41_E2E_STEPS", "0") != "0":
        for _i, _v in enumerate(evs):
            log(f"  step {_i + 1}: {_v:.1f} us")
evs.sort()
med = evs[len(evs) // 2]
if _prof is not None:
    _prof.disable()
    if RANK == 0:
        import pstats
        st = pstats.Stats(_prof)
        st.sort_stats("tottime")
        print(f"\n[e2e] cProfile over {a.reps} steps, top 25 by self time (accumulated over all {a.reps} steps):",
              flush=True)
        st.print_stats(25)
        print("[e2e] top 25 by cumulative time:", flush=True)
        st.sort_stats("cumulative")
        st.print_stats(25)
_mean = sum(evs) / len(evs)
if _POS_ADV:
    log(f"[pos] POS_ADVANCE: {a.reps} steps from position {STEP_POS} to {_POS_CUR[0]} "
        f"(consecutive tokens, not one steady-state step)")
log(f"{a.layers} layers at position {pos}: median step {med:.1f} us = {med / 1000:.2f} ms "
    f"(min {evs[0]:.1f}, p10 {evs[len(evs) // 10]:.1f}, p90 {evs[9 * len(evs) // 10]:.1f}); {1e6 / med:.0f} tok/s")
log(f"  mean step {_mean:.1f} us = {_mean / 1000:.2f} ms ({1e6 / _mean:.0f} tok/s): the throughput number when the steps "
    f"alternate; the median of a two-peaked sample is one peak, not the rate")
if os.environ.get("DSV41_E2E_KVGEN", "0") != "0":
    _kv_census("end")
if RANK == 0:
    os.makedirs(a.out, exist_ok=True)
    json.dump({"row": row["id"], "pos": pos, "layers": a.layers, "tp": WORLD, "reps": a.reps,
               "step_us_median": med, "step_us_p10": evs[len(evs) // 10], "step_us_p90": evs[9 * len(evs) // 10],
               "step_us_min": evs[0], "step_us_all": [round(x, 1) for x in evs],
               "tok_s": 1e6 / med, "variants": variants[:a.layers]},
              open(os.path.join(a.out, "e2e_decode.json"), "w"), indent=1)
    log(f"wrote {os.path.join(a.out, 'e2e_decode.json')}")
    if DUMP_LOGITS:
        # The last sublayer's output is the chain's answer for any layer count (logits only exist when the last MoE has
        # the head, i.e. at the model's own depth): both spellings must agree bit for bit.
        last = moe[-1].w
        torch.save({k: last[k].detach().float().cpu() for k in ("x_out", "streams_out", "logits") if last.get(k) is not None},
                   os.path.join(a.out, DUMP_LOGITS))
        log(f"wrote {os.path.join(a.out, DUMP_LOGITS)}")
    if CHAINDUMP:
        os.makedirs(CHAINDUMP, exist_ok=True)
        for li in range(a.layers):
            for pre, lay in (("attn", attn[li]), ("moe", moe[li])):
                for key in ("x_out", "streams_out"):
                    t = lay.w.get(key)
                    if t is not None:
                        # raw bf16 bytes, as the chain dump writes them (numpy has no bf16: view as uint16)
                        t.detach().contiguous().cpu().view(torch.uint16).numpy().tofile(
                            os.path.join(CHAINDUMP, f"{pre}{li}_{key}.bin"))
        log(f"wrote the chain dump to {CHAINDUMP}")

# Capture attention boundary tensors outside the timing region, with dtype and rank retained.
_dump_attn = os.environ.get("DSV41_E2E_DUMP_ATTN_LAYER")
if _dump_attn is None and os.environ.get("DSV41_E2E_DUMP_ATTN0", "0") == "1":
    _dump_attn = "0"
if _dump_attn is not None:
    _dump_attn_i = int(_dump_attn)
    if not 0 <= _dump_attn_i < a.layers:
        raise ValueError("attention dump layer must be within the configured layer count")
    layer = attn[_dump_attn_i]
    names = {"positions", "x_out", "streams_out", "h_pre", "hc_coef", "hc_mix",
             "x_q", "wq_a_part", "qr_q", "wq_b_part", "wkv_part", "o_q",
             "wo_a_part", "oa_q", "wo_b_part", "y"}
    torch.cuda.synchronize(dev)
    if _dump_attn_i == PIN_LAYER and PIN_INPUT is not None:
        _dump_x, _dump_r = PIN_INPUT
    elif _dump_attn_i == 0:
        _dump_x, _dump_r = x, zeros_R
    else:
        _prev = moe[_dump_attn_i - 1].w
        _dump_x, _dump_r = _prev.get("x_out"), _prev.get("streams_out")
    snapshot = {name: tensor.detach().cpu() for name, tensor in
                (("input_x", _dump_x), ("input_streams", _dump_r)) if tensor is not None}
    for namespace, tensors in (("w", layer.w), ("buf", (layer.bufs or [{}])[0] or {})):
        for name in sorted(names.intersection(tensors)):
            tensor = tensors[name]
            if torch.is_tensor(tensor) and tensor.numel():
                snapshot[f"{namespace}.{name}"] = tensor.detach().cpu()
    torch.save(snapshot, os.path.join(a.out, f"attn{_dump_attn_i}_rank{RANK}.pt"))

# Every layer's boundary buffers on every rank, so each stage can be diffed
# against the reference path rank by rank instead of on one rank alone.
_dump_all = os.environ.get("DSV41_E2E_DUMP_ALL")
if _dump_all:
    os.makedirs(_dump_all, exist_ok=True)
    _names = {"positions", "x_out", "streams_out", "h_pre", "hc_coef", "hc_mix",
              "x_q", "wq_a_part", "qr_q", "wq_b_part", "wkv_part", "o_q",
              "wo_a_part", "oa_q", "wo_b_part", "y"}
    torch.cuda.synchronize(dev)
    for _i, _layer in enumerate(fused if FUSE else attn):
        _snap = {}
        for _ns, _tensors in (("w", _layer.w), ("buf", (_layer.bufs or [{}])[0] or {})):
            for _name in sorted(_names.intersection(_tensors)):
                _t = _tensors[_name]
                if torch.is_tensor(_t) and _t.numel():
                    _snap[f"{_ns}.{_name}"] = _t.detach().cpu()
        torch.save(_snap, os.path.join(_dump_all, f"attn{_i:02d}_rank{RANK}.pt"))
        _moe = (fused if FUSE else moe)[_i]
        _snap = {}
        for _ns, _tensors in (("w", _moe.w), ("buf", (_moe.bufs or [{}])[0] or {})):
            for _name in sorted(_names.intersection(_tensors)):
                _t = _tensors[_name]
                if torch.is_tensor(_t) and _t.numel():
                    _snap[f"{_ns}.{_name}"] = _t.detach().cpu()
        torch.save(_snap, os.path.join(_dump_all, f"moe{_i:02d}_rank{RANK}.pt"))
    log(f"wrote the per-rank chain dump under {_dump_all}")

# The routing decision of every layer, named like the reference dump, so the
# first layer whose expert set or route weights move is named directly.
_pairs_dump = os.environ.get("DSV41_E2E_DUMP_PAIRS")
if _pairs_dump and RANK == 0:
    os.makedirs(_pairs_dump, exist_ok=True)
    for _i, _layer in enumerate(fused if FUSE else moe):
        _bufs = {**(_layer.w or {}), **((_layer.bufs or [{}])[0] or {})}
        _pairs = _bufs.get("m.pairs" if FUSE else "pairs")
        if torch.is_tensor(_pairs):
            _pairs.detach().contiguous().cpu().view(torch.uint8).numpy().tofile(
                os.path.join(_pairs_dump, f"moe{_i:02d}_buf_pairs.bin"))
    log(f"wrote {len(fused if FUSE else moe)} routing dumps under {_pairs_dump}")

# Keep rank-local MoE rows separate: only their cross-rank sum represents
# the same logical experts in both TP layouts.
if os.environ.get("DSV41_E2E_DUMP_MOE0", "0") == "1":
    layer = fused[0] if FUSE else moe[0]
    prefix = "m." if FUSE else ""
    buffers = {**layer.w, **layer.bufs[0]}
    keys = ("pairs", "routed_rows", "sd_part")
    torch.save({k: buffers[prefix + k].detach().cpu() for k in keys},
               os.path.join(a.out, f"moe0_rank{RANK}.pt"))
# (13.ar.47) the --task-times dump runs one step, and that step's branch decides whether the per-task table shows
# the fast or the slow replay. The alternation is one replay long, so a fixed number of un-timed replays before the dump
# selects the branch: DSV41_TT_PREROLL=1 runs one replay first and makes the dump slow. Measurement only.
if a.task_times and int(os.environ.get("DSV41_TT_PREROLL", "0")):
    for _pr in range(int(os.environ.get("DSV41_TT_PREROLL", "0"))):
        if os.environ.get("DSV41_E2E_PIN_EACH"):
            attn[0].sk.zero_gen_sm(torch.cuda.current_stream().cuda_stream,
                                   int(os.environ["DSV41_E2E_PIN_EACH"]) - 1)
        _pr0, _pr1 = torch.cuda.Event(True), torch.cuda.Event(True)
        _pr0.record()
        for _k in range(len(_G)):
            _G[_k].replay()
        _pr1.record()
        torch.cuda.synchronize(dev)
        log(f"  preroll {_pr + 1}: {_pr0.elapsed_time(_pr1) * 1e3:.1f} us")
if a.task_times:
    # The span's own composition: per SM, the tasks it ran and how long each took (an entry's start to the next entry's
    # start; the last one's end is its own last warp). Needs the timing build (DSV41_STATIC_TIMING=1).
    import numpy as _np
    from mirage.mpk.static_harness import Harness
    step()
    torch.cuda.synchronize()
    dist.barrier()
    def _plan_of(outdir):
        """A single-sublayer build's own lists: per SM, its (graph_idx, pos) entries in order, and graph_idx -> name."""
        d = json.load(open(os.path.join(outdir, "schedules", "schedule_gpu0.json")))
        nm = {int(k): v["name"] for k, v in d["nodes"].items()}
        per = [[(int(d["all_tasks"][t]["node"]), tuple(d["all_tasks"][t]["pos"])) for t in q]
               for q in d["worker_task_queues"]]
        return per, nm
    out = {}
    for i in range(a.layers):
        if not FUSE:      # the two-kernel chain: the same per-task table, two layers (attn then its moe)
            for tag, lay in (("attn", attn[i]), ("moe", moe[i])):
                tt = Harness(lay.sk).task_times()[0]
                per_sm, node_names = _plan_of(lay.out)
                rows = []
                for sm, entries in enumerate(tt):
                    lst = per_sm[sm]
                    proc = []
                    for k, (st, en, s0, s1) in enumerate(entries):
                        if not st or k >= len(lst):
                            break
                        proc.append({"node": node_names[lst[k][0]], "nid": int(lst[k][0]), "pos": list(lst[k][1]),
                                     "start": int(st), "end": int(en), "stage0": int(s0), "stage1": int(s1)})
                    for k in range(len(proc) - 1):
                        proc[k]["busy"] = proc[k + 1]["start"] - proc[k]["start"]
                    if proc:
                        proc[-1]["busy"] = max(0, proc[-1]["end"] - proc[-1]["start"])
                    rows.append({"sm": sm, "tasks": proc})
                out[f"{tag}{i}"] = {"t0": min(r["tasks"][0]["start"] for r in rows if r["tasks"]), "rows": rows}
            continue
        sk = fused[i].sk
        tt = Harness(sk).task_times()[0]           # this rank's GPU: [sm][entry] = (start, last warp end, st0, st1)
        rows = []
        for sm, entries in enumerate(tt):
            lst = fused[i].per_sm[sm]
            proc = []
            for k, (st, en, s0, s1) in enumerate(entries):
                if not st or k >= len(lst):
                    break
                proc.append({"node": fused[i].node_names[lst[k][0]], "nid": int(lst[k][0]), "pos": list(lst[k][1]),
                             "start": int(st), "end": int(en), "stage0": int(s0), "stage1": int(s1)})
            for k in range(len(proc) - 1):         # how long the SM spent on the entry: to the next entry's start
                proc[k]["busy"] = proc[k + 1]["start"] - proc[k]["start"]
            if proc:
                proc[-1]["busy"] = max(0, proc[-1]["end"] - proc[-1]["start"])
            rows.append({"sm": sm, "tasks": proc})
        out[f"fused{i}"] = {"t0": min(r["tasks"][0]["start"] for r in rows if r["tasks"]),
                            "rows": rows}
        if RANK == 0:
            busy = {f"sm{r['sm']}": sum(t["busy"] for t in r["tasks"]) / 1e3 for r in rows}
            tot = sum(busy.values())
            worst = sorted(busy.items(), key=lambda kv: -kv[1])[:3]
            many = sorted(rows, key=lambda r: -sum(t["busy"] for t in r["tasks"]))[0]
            print(f"[tasks] fused{i}: {len(rows)} SMs, task-busy total {tot:.1f} us, mean {tot / len(busy):.1f}, "
                  f"worst " + " ".join(f"{k} {v:.0f}" for k, v in worst), flush=True)
            print("[tasks]    its heaviest SM runs: " + "  ".join(
                f"{t['node']} {t['busy'] / 1e3:.1f}" for t in many["tasks"]), flush=True)
    if RANK == 0:
        json.dump(out, open(a.task_times, "w"))


if a.spans:
    # Per-launch attribution. The spans must be read AFTER the launches finish: span_us() is a host read of the
    # kernel's own stamps, so calling it inside the loop would synchronize and destroy the very gaps being measured.
    # Every kernel stamps [start barrier, last SM end] in globaltimer, so the values survive to be read here.
    from mirage.mpk.static_harness import Harness
    step()
    torch.cuda.synchronize()
    dist.barrier()
    names, spans = [], []
    if FUSE:                       # one kernel a layer: the fused launch's own span (the two sublayers' kernels did not run)
        for i in range(a.layers):
            names.append(f"fused{i}")
            spans.append(Harness(fused[i].sk).span_us())
    else:
        for i in range(a.layers):
            names += [f"attn{i}", f"moe{i}"]
            spans += [Harness(attn[i].sk).span_us(), Harness(moe[i].sk).span_us()]
        # (13.ar.192) DIAGNOSTIC: the absolute globaltimer interval of each launch, so the gaps between them can be
        # decomposed. Without it a launch's span says nothing about where it started relative to its neighbours.
        if os.environ.get("DSV41_SPAN_ABS") and RANK == 0:
            import sys as _s
            prev_end = None
            for i in range(a.layers):
                for tag, h in (("attn", attn[i]), ("moe", moe[i])):
                    st, en = max(Harness(h.sk).timing())
                    gap = "" if prev_end is None else f" gap={st - prev_end}"
                    print(f"[abs] {tag}{i} start={st} end={en} span={en - st}{gap}", file=_s.stderr, flush=True)
                    prev_end = en
            # (13.ar.192) DIAGNOSTIC: per-SM end stamps for the launches named in DSV41_SPAN_SMS, so an outlier span
            # can be attributed to a straggler task or to every SM finishing late.
            want = os.environ.get("DSV41_SPAN_SMS", "")
            _sel = {}
            for _spec in [w for w in want.split(",") if w]:
                for _i in range(a.layers):
                    if _spec == f"attn{_i}":
                        _sel[_spec] = attn[_i]
                    elif _spec == f"moe{_i}":
                        _sel[_spec] = moe[_i]
            for _nm, _h in _sel.items():
                import numpy as _npx
                _hh = Harness(_h.sk)
                _lay = _hh.layout
                _st = _hh._array(0, "start_barrier", _npx.int64)[0]
                _sm = _hh._array(0, "stamps", _npx.int64).reshape(_lay["num_sms"], _lay["num_stamps"])
                _end = _sm[:, _lay["stamp_end"]]
                _beg = _sm[:, _lay["stamp_start"]] if "stamp_start" in _lay else _sm[:, 0]
                _used = _end > 0
                _e = _npx.sort(_end[_used] - _st) / 1e3
                _b = _npx.sort(_beg[_used] - _st) / 1e3
                if _e.size:
                    _idx = _npx.nonzero(_used)[0]
                    _order = _npx.argsort(_end[_used] - _st)
                    print(f"[smv] {_nm} " + " ".join(f"{int(_idx[k])}:{(_end[_used] - _st)[k] / 1e3:.1f}"
                                                     for k in _order),
                          file=_s.stderr, flush=True)
                    print(f"[sms] {_nm} nsm={_e.size} end p0={_e[0]:.2f} p50={_e[_e.size//2]:.2f} "
                          f"p90={_e[int(_e.size*0.9)]:.2f} p100={_e[-1]:.2f} | "
                          f"start p0={_b[0]:.2f} p50={_b[_b.size//2]:.2f} p100={_b[-1]:.2f}",
                          file=_s.stderr, flush=True)
    if RANK == 0:
        tot = sum(spans)
        for n, v in zip(names, spans):
            print(f"[span] {n:8s} {v:8.1f} us", flush=True)
        print(f"[span] sum {tot:.1f} us over {len(spans)} launches; the timed step was {med:.1f} us "
              f"-> host gaps {med - tot:.1f} us ({100 * (med - tot) / med:.1f}%)", flush=True)
        top = sorted(zip(spans, names), reverse=True)[:8]
        print("[span] the 8 heaviest: " + "  ".join(f"{n} {v:.0f}" for v, n in top), flush=True)
        attn_sum = sum(v for n, v in zip(names, spans) if n.startswith("attn"))
        moe_sum = tot - attn_sum
        # Per-SM spread: a launch's span is either one long list (imbalance: fixable by moving tasks) or every list
        # finishing late (the work itself). Read the end stamp of each SM, keep the ones that ran.
        import numpy as _np
        for _tag, _sk in (("attn0", attn[0].sk), ("moe0", moe[0].sk), ("attn1", attn[1].sk), ("moe1", moe[1].sk)):
            try:
                _h = Harness(_sk)
                _lay = _h.layout
                _st = _h._array(0, "stamps", _np.int64).reshape(_lay["num_sms"], _lay["num_stamps"])
                _s0 = int(_h._array(0, "start_barrier", _np.int64)[0])
                _d = (_st[:, _lay["stamp_end"]] - _s0) / 1e3
                _d = _d[_d > 0]
                if _d.size:
                    _top = _np.argsort(_d)[-5:][::-1]
                    print(f"[span] {_tag} per-SM end: n {_d.size} min {_d.min():.1f} p50 {_np.median(_d):.1f} "
                          f"p90 {_np.percentile(_d, 90):.1f} max {_d.max():.1f} us | slowest lists "
                          + " ".join(f"{int(i)}:{_d[i]:.1f}" for i in _top), flush=True)
            except Exception as _e:
                print(f"[span] {_tag} per-SM end unavailable ({_e})", flush=True)
        print(f"[span] attention total {attn_sum:.1f} us ({100 * attn_sum / med:.0f}% of the step), "
              f"MoE total {moe_sum:.1f} us ({100 * moe_sum / med:.0f}%)", flush=True)
        os.makedirs(a.out, exist_ok=True)
        json.dump({"spans_us": dict(zip(names, spans)), "sum_us": tot, "step_us_median": med},
                  open(os.path.join(a.out, "spans.json"), "w"), indent=1)

if os.environ.get("DSV41_E2E_EGX_CHECK", "0") != "0":
    # (13.ar.32) DIAGNOSIS: with DSV41_EG_X the gate's NX writes X_EG device-side, and the e2e run lands at relRMS 0.19
    # against golden while the host chain is 0.041. The NX block itself is bit-exact against SGLang's hc_combine_norm
    # (test_nx.py: 5120/5120 bits). So the difference is in what e2e hands it. This compares the gate's X_EG against the
    # host chain run with the two candidate `pre` vectors -- hc_coef[:HC] (what the host path uses) and h_pre (what
    # SGLang's mhc_pre publishes and what mhc_check's x_ref uses) -- and prints the two vectors.
    step()
    torch.cuda.synchronize()
    dist.barrier()
    if RANK == 0:
        import numpy as _np4
        def _rr4(x, y):
            x = x.float().reshape(-1)
            y = y.float().reshape(-1)
            return float(((x - y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()))
        for _L in EG_LAYERS:
            if not (0 < _L < a.layers):
                continue
            _host = moe[_L - 1]
            _c = _host.bufs[0].get("hc_coef")
            if _c is None:
                log(f"[egx] L{_L}: no hc_coef")
                continue
            _cf = _c.view(torch.float32).reshape(-1) if _c.dtype != torch.float32 else _c.reshape(-1)
            _hp = _host.w["h_pre"].reshape(-1)[:HC].float()
            _R = _streams_eg_row(_host)
            _t1 = torch.empty(T, HID, dtype=torch.bfloat16, device=dev)
            _apply_pre_into(_t1, _R, _cf[:HC], _L, "attn", dev)
            _t2 = torch.empty(T, HID, dtype=torch.bfloat16, device=dev)
            _apply_pre_into(_t2, _R, _hp, _L, "attn", dev)
            _got = X_EG[0] if isinstance(X_EG, (list, tuple)) else X_EG
            log(f"[egx] L{_L}: norms  R {float(_R.float().norm()):.4f}  chain1 {float(_t1.float().norm()):.4f}"
                f"  chain2 {float(_t2.float().norm()):.4f}  X_EG {float(_got.float().norm()):.4f}"
                f"  finite {bool(torch.isfinite(_got).all())}/{bool(torch.isfinite(_R).all())}")
            log(f"[egx] L{_L}: gate vs hc_coef-chain {_rr4(_got, _t1):.6f}   gate vs h_pre-chain {_rr4(_got, _t2):.6f}"
                f"   hc_coef vs h_pre chain {_rr4(_t1, _t2):.6f}")
            log(f"[egx] L{_L}: hc_coef[:HC] {_cf[:HC].float().tolist()}")
            log(f"[egx] L{_L}: h_pre        {_hp.tolist()}   max|d| {float((_cf[:HC].float() - _hp).abs().max()):.3e}")
if os.environ.get("DSV41_E2E_NXINK_CHECK", "0") != "0":
    # (13.ar.35) the in-kernel gate writes x_out itself; this compares it against the same arithmetic done on the
    # buffers it read, so a difference is attributable to the gate's inputs (gamma's dtype, the sum order) rather than
    # to the wiring.
    step()
    torch.cuda.synchronize()
    dist.barrier()
    if RANK == 0:
        def _rr5(x, y):
            x = x.float().reshape(-1)
            y = y.float().reshape(-1)
            return float(((x - y).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()))
        import engram_pre_norm as _pn5
        for _L in EG_LAYERS:
            if not (0 < _L < a.layers):
                continue
            _m = moe[_L - 1]
            _R = _m.w["streams_eg"].reshape(-1)
            _hp = _m.w["h_pre"].reshape(-1)[:HC].float().contiguous()
            _g32 = _read(f"layers.{_L}.attn_norm.weight").float().to(dev).contiguous()
            _got = _m.w["x_out"].reshape(-1)
            _ref = torch.empty(HID, dtype=torch.bfloat16, device=dev)
            _pn5.engram_pre_norm(_R, _hp, _g32, _ref, float(cfg["norm_eps"]))
            torch.cuda.synchronize()
            _gbf = _g32.bfloat16().float().contiguous()
            _refbf = torch.empty(HID, dtype=torch.bfloat16, device=dev)
            _pn5.engram_pre_norm(_R, _hp, _gbf, _refbf, float(cfg["norm_eps"]))
            torch.cuda.synchronize()
            log(f"[nxink] L{_L}: x_out vs ref(fp32 gamma) {_rr5(_got, _ref):.6f}"
                f"   vs ref(bf16 gamma) {_rr5(_got, _refbf):.6f}"
                f"   fp32-vs-bf16 gamma {_rr5(_ref, _refbf):.6f}")
            log(f"[nxink] L{_L}: norms x_out {float(_got.float().norm()):.4f} ref {float(_ref.float().norm()):.4f}"
                f"  R {float(_R.float().norm()):.4f}  pre {_hp.tolist()}")
            # (13.ar.35) R'' itself: the reference chain's dump of the same layer. With GATE_ON the attention gathers
            # the engram kv (DSV41_ENGRAM=2) instead of the MoE, so if the two gathers disagree this is where it shows.
            import numpy as _np5
            _f = os.path.join(PRE, "layers", "step1", f"L{_L:02d}_eg_x.f32")
            if os.path.exists(_f):
                _gx = torch.from_numpy(_np5.fromfile(_f, dtype=_np5.float32)).to(dev)
                _gx = _gx.bfloat16().reshape(-1)
                log(f"[nxink] L{_L}: dump {_gx.numel()}  R'' {_R.numel()}  x_out {_got.numel()}")
                if _gx.numel() == _R.numel():
                    log(f"[nxink] L{_L}: R'' vs golden {_rr5(_R, _gx):.6f}"
                        f"  bits {(_gx.view(torch.int16) == _R.view(torch.int16)).sum().item()}/{_R.numel()}"
                        f"  norms golden {float(_gx.float().norm()):.4f} ours {float(_R.float().norm()):.4f}")
if a.skew:
    # Where the inter-launch gap actually goes, per GPU per launch. Every kernel stamps STAMP_START (t_start: the SM's
    # first instruction, before the TP start barrier and before the reset loop) and STAMP_END (its last task), and writes
    # g.start_barrier after the barrier and the resets -- so three quantities that the 17.8 us/launch gap is made of:
    #   launch->entry   unknown (no stamp before the kernel exists)
    #   entry->barrier  the start barrier's wait for the last rank + this launch's resets   <- the suspect
    #   barrier->end    the kernel's own work (this is what span_us reports)
    # and the gap between two launches, per GPU: start(n + 1) - end(n).
    import numpy as _np
    from mirage.mpk.static_harness import Harness
    step()
    torch.cuda.synchronize()
    dist.barrier()
    lay = []
    if FUSE:
        lay = [(f"fused{i}", fused[i].sk) for i in range(a.layers)]
    else:
        for i in range(a.layers):
            lay += [(f"attn{i}", attn[i].sk), (f"moe{i}", moe[i].sk)]
    rows = []   # (name, [(entry, barrier, end) per GPU])
    for nm, sk in lay:
        lay_d = sk.layout()
        per = []
        for g in range(sk.num_gpus):
            st = Harness(sk)._array(g, "stamps", _np.int64).reshape(lay_d["num_sms"], lay_d["num_stamps"])
            per.append((int(st[:, lay_d["stamp_start"]].min()), int(Harness(sk)._array(g, "start_barrier", _np.int64)[0]),
                        int(st[:, lay_d["stamp_end"]].max())))
        rows.append((nm, per))
    if RANK == 0 and rows:
        # (B68) where each launch's time goes INSIDE the kernel, measured from that launch's own entry stamp:
        #   entry -> barrier  the prologue: the reset loop and the cross-rank start barrier
        #   barrier -> end    the task phase; compare with --task-times' t0..last-end span
        #   entry -> end      the launch's whole span; step_us / layers - this = the inter-kernel gap.
        # Every term is a difference within one launch on one GPU, so globaltimer needs no cross-rank basis.
        def _arr(i, j):
            return _np.array([[(p_[i] - p_[j]) / 1e3 for p_ in per] for _, per in rows])
        for _nm, _a in (("entry->barrier", _arr(1, 0)), ("barrier->end", _arr(2, 1)), ("entry->end", _arr(2, 0))):
            print("[span] %-15s per launch: p50 %6.2f mean %6.2f p90 %6.2f max %6.2f"
                  % (_nm, _np.median(_a), _a.mean(), _np.percentile(_a, 90), _a.max()), flush=True)
    # The barrier's 6.3 us: is it a fixed cost, or this rank waiting for a laggard? Each process only sees its own GPU's
    # stamps, so gather them: per launch, the spread of the barriers across the 8 ranks is exactly how long the first
    # rank to arrive waited, and the spread of the ends is the skew the next barrier has to absorb.
    _t = torch.tensor([[p[0], p[1], p[2]] for _, per in rows for p in per], dtype=torch.int64,
                      device=f"cuda:{torch.cuda.current_device()}")
    _all = [torch.zeros_like(_t) for _ in range(WORLD)]
    dist.all_gather(_all, _t)
    _all = torch.stack(_all).cpu().numpy()          # (WORLD, launches, 3)
    if RANK == 0:
        bar_spread = (_all[:, :, 1].max(axis=0) - _all[:, :, 1].min(axis=0)) / 1e3
        end_spread = (_all[:, :, 2].max(axis=0) - _all[:, :, 2].min(axis=0)) / 1e3
        ent_spread = (_all[:, :, 0].max(axis=0) - _all[:, :, 0].min(axis=0)) / 1e3
        q = lambda x: (f"p50 {_np.median(x):5.1f}  p90 {_np.percentile(x, 90):5.1f}  mean {x.mean():5.1f}  "
                       f"max {x.max():6.1f}")
        print(f"[skew] across {WORLD} ranks, per launch: barrier spread {q(bar_spread)}", flush=True)
        print(f"[skew]                                entry spread  {q(ent_spread)}", flush=True)
        print(f"[skew]                                end spread    {q(end_spread)}", flush=True)
        gap_r = [None] * (len(rows) - 1)
        for k in range(1, len(rows)):
            prev_end = _all[:, k - 1, 2]
            gap_r[k - 1] = ((_all[:, k, 1] - prev_end) / 1e3)
        gap_r = _np.array(gap_r)
        print(f"[skew] prev end -> this barrier (per rank) {q(gap_r.ravel())}", flush=True)
        wo = _np.argsort(-gap_r.max(axis=0))[:10]
        print("[skew] the 10 worst launches (rank-mean gap us): " +
              "  ".join(f"{rows[k + 1][0]} {gap_r[:, k].mean():.0f}" for k in wo), flush=True)
    if RANK == 0:
        bc, sk_e, gap = [], [], []
        for k, (nm, per) in enumerate(rows):
            e = _np.array([p[0] for p in per], dtype=_np.int64)
            b = _np.array([p[1] for p in per], dtype=_np.int64)
            d = _np.array([p[2] for p in per], dtype=_np.int64)
            bc.append((b - e) / 1e3)                      # entry -> past the barrier (per GPU)
            sk_e.append((d.max() - d.min()) / 1e3)        # ends' skew
            if k:
                prev_end = _np.array([p[2] for p in rows[k - 1][1]], dtype=_np.int64)
                gap.append((b - prev_end) / 1e3)          # last launch's end -> this launch's barrier
        bc, sk_e, gap = (_np.array(x) for x in (bc, sk_e, gap))
        f = lambda x, t: (f"{t:22s} mean {x.mean():7.1f} us  p50 {_np.median(x):6.1f}  p90 {_np.percentile(x, 90):6.1f}  "
                          f"max {x.max():6.1f}")
        print(f"[skew] {len(rows)} launches on {len(rows[0][1])} GPUs", flush=True)
        print("[skew] " + f(bc, "entry->past barrier"), flush=True)
        print("[skew] " + f(sk_e[1:], "ends' skew (max-min)"), flush=True)
        print("[skew] " + f(gap, "prev end->barrier"), flush=True)
        work = _np.array([[(p[2] - p[1]) / 1e3 for p in per] for _, per in rows])
        print(f"[skew] sum(barrier->end) {work.max(axis=1).sum():.1f} us; the timed step was {med:.1f} us -> "
              f"gaps {med - work.max(axis=1).sum():.1f} us", flush=True)
        print(f"[skew] sum(entry->barrier) {bc.sum():.1f} us over {bc.size} launches = "
              f"{bc.sum() / len(rows):.1f} us/launch", flush=True)
        # the worst layers by barrier cost, and by ends' skew
        wb = sorted(zip(bc.mean(axis=1), [n for n, _ in rows]), reverse=True)[:6]
        ws = sorted(zip(sk_e[1:], [n for n, _ in rows[1:]]), reverse=True)[:6]
        print("[skew] the 6 costliest barriers: " + "  ".join(f"{n} {v:.0f}" for v, n in wb), flush=True)
        print("[skew] the 6 most skewed ends:  " + "  ".join(f"{n} {v:.0f}" for v, n in ws), flush=True)
        # one layer in full: the distribution across the 8 ranks
        for nm in (("fused0", "fused20") if FUSE else ("attn0", "moe0", "attn20", "moe20")):
            k = [i for i, (n, _) in enumerate(rows) if n == nm][0]
            per = rows[k][1]
            print(f"[skew] {nm:6s} entry->barrier per GPU " + " ".join(f"{c:.1f}" for c in bc[k]) +
                  f" | ends " + " ".join(f"{(p[2] - p[1]) / 1e3:.1f}" for p in per), flush=True)
        json.dump({"barrier_us": bc.tolist(), "end_skew_us": sk_e[1:].tolist(), "gap_us": gap.tolist(),
                   "names": [n for n, _ in rows], "step_us_median": med},
                  open(os.path.join(a.out, "skew.json"), "w"), indent=1)

_graceful_teardown()

