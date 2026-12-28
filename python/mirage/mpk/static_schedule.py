"""Schedule files -> layer.cu -> built, loaded and given the tensors of every GPU.

A schedule file (schedule_gpu<g>.json, written by compiler.compile_plan) has:
  nodes                per graph node: name, grid, params, counter, buf, inputs (the node writing each input: its grid, counter,
                       buf, params; null: graph input)
  all_tasks            per task: node, pos (grid position), deps (the task ids it waits for)
  worker_task_queues   per SM, the task ids in the order the SM runs them
  info                 cluster_size (CTAs per cluster of the launch), gpu

layer.cu = five parts, each written by one function below:
  header_code     the kernel-wide sizes (tokens per step, GPUs, SMs: config.cuh), the exchange region's layout (from the layers:
                  StaticMegakernel.exchange_layout), StaticTask {node, x, y, z} (one entry of an SM's list), StaticNode /
                  StaticParams / StaticBufSlots / StaticMapSlots (a node's grid, counter, output buffer slot, params, own buffer
                  slots and map slots as template constants), the structs the host code receives; static_megakernel/core.cuh and
                  the used task types' files (tasks/<name>.cuh)
  smem_code       the launch's dynamic shared memory: the most any node's task type needs (its smem_<name>)
  task_tables     per GPU, the entries of every SM's list one after another, and where each SM's list begins
  kernel_code     layer_kernel: kernel_begin, a loop over this SM's entries with one `case` per node that calls the node's task
                  function static_mk::run_<name> with its node, params, buffer and map slots and its inputs' producers as template
                  arguments, kernel_end (core.cuh)
  host_code       HOST_CODE below: init (also the per-SM task tables on each GPU), one launch on every GPU, wait, the kernel's
                  instrumentation buffers by name (read by a test harness: static_harness.py), Python; the buffers and maps are
                  static_megakernel/host.cuh's, from the layers' slot args (host_slot_args)

  write_schedule(path, nodes, all_tasks, queues, info)      checks the lists cannot deadlock, writes the file
  generate_code(pk, schedules) -> str                       layer.cu
  compile_static(pk, schedule_paths, gpu_tensors, out_dir, extra_flags) -> StaticKernel
"""
import glob
import hashlib
from functools import lru_cache
import importlib.util
import json
import os
import shutil
import subprocess
import sysconfig
from typing import Dict, List, Optional

# (13.ar.98) NODRY: comma-separated task names whose per-SM first-task dry pass (the warm flag) is skipped:
# the generated loop declares `warm_{idx} = true` for them, so no task of that node runs its stand-in pass.
# At B = 1 most nodes get one task per SM, so a dry pass never amortises.
# (13.ar.164/165) act_quant: the MoE launch's only dry pass, -14.5 us paired on the 40-layer step (3 arms against 2
# controls, every dump bit-identical).
# (13.ar.166) hc_post_combine: -57.3 us paired (2054.1/2054.1 against 1996.8/1996.9, and the arms' p90 is below the
# controls' min). Its stand-in is the one dry pass here that fills nothing: the code after it is written to run "while
# the sums are on their way", but with warm = false every wait is skipped, so on the SMs where this node is last (the
# tail of 4 of the 8 attention kinds) the pass is pure serial execution added to the launch's span. The node is also
# the only 4-CTA one, so it is the one whose dry pass repeats on 4 SMs at once. Bit-identical.
# What else carries a dry pass, and why it is not in the list: enumerating the schedule entries with dry = YES gives
# q_norm (all layers, screened: +0.2, neutral), topk_route (+10.1) and sum_store (+14.2) -- both measurably WORSE with
# the pass off, their code stays cold -- and engram_gate (L0 only). gemm_tile, gemm_fp8_tile, sparse_attn and hc_coef
# have no dry pass at all, so an arm naming them is a no-op and reads exactly on the control; they are not evidence
# either way. So this list is not "all single-task nodes", it is the ones whose stand-in buys nothing.
# (13.ar.167) indexer_topk and engram_gate join it: A B B A at 40 layers, 24 steps, the two arms 1990.6/1990.7
# against controls 1995.6/2000.7 (-7.5 us; both arms beat both controls on median, min and p90, and the arms agree to
# 0.1 us). indexer_topk is the longest node that carries a dry pass (28.6 us of pass on the index layers) and it has
# one task per SM, so its stand-in is a whole extra pass; engram_gate is L0's only dry node.
# NODRY= (explicitly empty) restores the pass for every name.
NO_DRY_TASKS = frozenset(t for t in os.environ.get('NODRY',
                                                  'act_quant,hc_post_combine,indexer_topk').split(',') if t)


# ---------------- schedule file ----------------
def _writer_overlap_stage0_build() -> bool:
    """(ar738, DSV41_DRAFT_WRITER_OVERLAP_STAGE0) StaticAttn scopes DSV41__WO_STAGE0_BUILD=1 around the
    draft stage-0 (mtp.0) attention build: codegen then makes every task except sparse_attn bypass the
    deferred griddepcontrol.wait, so the stage-0 front runs in the prefix-KV writer's PDL window (only
    sparse_attn reads the writer's window_cache rows and keeps the wait)."""
    return os.environ.get("DSV41__WO_STAGE0_BUILD", "0") not in ("", "0")


def check_deadlock_free(all_tasks: List[dict], queues: List[List[int]], groups: List[List[int]] = ()) -> None:
    """Raise unless every task can run.
      1. every task is in exactly one SM's list
      2. put an edge a -> b for "b waits for a": b depends on a (deps), or a is right before b in an SM's list (the SM runs b
         only after a). The tasks of a concurrent group (they wait for each other while they run) count as one: they start only
         when every one of them can start. Remove, again and again, the tasks nothing waits on any more (a topological sort).
         If some tasks never get removed, they wait for each other in a circle: that plan would hang on the GPU."""
    num_tasks = len(all_tasks)
    rep_of = list(range(num_tasks))                  # a group's tasks -> its first task
    for group in groups:
        for t in group:
            rep_of[t] = group[0]
    seen = [0] * num_tasks
    for sm_list in queues:
        for t in sm_list:
            seen[t] += 1
    wrong = [t for t in range(num_tasks) if seen[t] != 1]
    if wrong:
        raise ValueError(f"tasks {wrong[:8]} are in {[seen[t] for t in wrong[:8]]} lists, must be in 1")

    edges = [(d, t) for t in range(num_tasks) for d in all_tasks[t]["deps"]]
    edges += [(sm_list[i - 1], sm_list[i]) for sm_list in queues for i in range(1, len(sm_list))]
    edges = {(rep_of[a], rep_of[b]) for a, b in edges if rep_of[a] != rep_of[b]}
    vertices = set(rep_of)
    successors: Dict[int, List[int]] = {}
    waiting_for = {v: 0 for v in vertices}
    for a, b in edges:
        successors.setdefault(a, []).append(b)
        waiting_for[b] += 1
    ready = [v for v in vertices if waiting_for[v] == 0]
    done = 0
    while ready:
        v = ready.pop()
        done += 1
        for s in successors.get(v, []):
            waiting_for[s] -= 1
            if waiting_for[s] == 0:
                ready.append(s)
    if done != len(vertices):
        stuck = [t for t in range(num_tasks) if waiting_for[rep_of[t]] > 0]
        raise ValueError(f"the task lists can deadlock: {len(stuck)} of {num_tasks} tasks wait for each other in a circle")


def check_twoshot_deadlock_free(gpus: List[tuple], kinds: Dict[int, str]) -> None:
    """Raise unless the GPUs' lists together can run with the cross-GPU waits of STATIC_AR_TWOSHOT (core.cuh).
    gpus: per GPU (all_tasks, queues, groups) as check_deadlock_free takes them. kinds: graph_idx -> "send" (allreduce_send)
    or "twoshot" (an hc_post, hc_post_mix or sum_gpus reading an allreduce_send node's output).
    The waits, per GPU g, task t (the same task on GPU o: the task of the same node and grid position there):
      - t waits for its deps and for the task before it on its SM (as check_deadlock_free); a dep of an allreduce_send
        node: also for that send task on every GPU (the sums of every GPU land on g)
      - a two-shot task runs in two steps: step 1 (the owner's add + multicast) starts when t could start; t ends only
        after step 1 of the same task on every other GPU (step 2 polls the owners' sums; every GPU counts as an owner)
    Example (2 GPUs): GPU 0 SM 3 = [hc_post_mix 5, hc_post_mix 7], GPU 1 SM 3 = [hc_post_mix 7, hc_post_mix 5]:
    GPU 0's task 5 waits for GPU 1's task 5 (step 1), which is behind GPU 1's task 7, which waits for GPU 0's task 7,
    which is behind GPU 0's task 5: a circle (each GPU's lists alone pass check_deadlock_free). The same lists on every
    GPU always pass. The vertices: ("E", g, t) = task t on GPU g ended, ("S", g, t) = its step 1 done (two-shot tasks)."""
    succ: Dict[tuple, List[tuple]] = {}
    verts = set()
    reps, ids = [], []   # per GPU: task -> its group's first task; (node, pos) -> task id
    for all_tasks, queues, groups in gpus:
        rep = list(range(len(all_tasks)))
        for group in groups:
            for t in group:
                rep[t] = group[0]
        reps.append(rep)
        ids.append({(d["node"], tuple(d["pos"])): i for i, d in enumerate(all_tasks)})

    def edge(a, b):
        if a != b:
            succ.setdefault(a, []).append(b)
            verts.update((a, b))

    for g, (all_tasks, queues, groups) in enumerate(gpus):
        rep = reps[g]
        two = lambda t: kinds.get(all_tasks[t]["node"]) == "twoshot"
        end = lambda t: ("E", g, rep[t])
        entry = lambda t: ("S", g, t) if two(t) else end(t)
        for t, d in enumerate(all_tasks):
            verts.add(end(t))
            for p in d["deps"]:
                edge(end(p), entry(t))
                if kinds.get(all_tasks[p]["node"]) == "send":
                    key = (all_tasks[p]["node"], tuple(all_tasks[p]["pos"]))
                    for o in range(len(gpus)):
                        if o != g and key in ids[o]:
                            edge(("E", o, reps[o][ids[o][key]]), entry(t))
            if two(t):
                edge(("S", g, t), end(t))
                key = (d["node"], tuple(d["pos"]))
                for o in range(len(gpus)):
                    if o != g and key in ids[o]:
                        edge(("S", o, ids[o][key]), end(t))
        for sm_list in queues:
            for a, b in zip(sm_list, sm_list[1:]):
                edge(end(a), entry(b))
    waiting = {v: 0 for v in verts}
    for a, bs in succ.items():
        for b in bs:
            waiting[b] += 1
    ready = [v for v, n in waiting.items() if n == 0]
    done = 0
    while ready:
        v = ready.pop()
        done += 1
        for s in succ.get(v, []):
            waiting[s] -= 1
            if waiting[s] == 0:
                ready.append(s)
    if done != len(verts):
        stuck = sorted((v[1], gpus[v[1]][0][v[2]]["node"], tuple(gpus[v[1]][0][v[2]]["pos"])) for v, n in waiting.items()
                       if n > 0 and v[0] == "S")
        raise ValueError(f"STATIC_AR_TWOSHOT: the GPUs' task lists can deadlock across GPUs ({len(verts) - done} of "
                         f"{len(verts)} steps wait in a circle; two-shot tasks (gpu, node, pos) among them: {stuck[:6]}). "
                         f"A two-shot task waits for the same task on every other GPU: give the GPUs lists with the same "
                         f"order of these tasks (e.g. the same lists)")


def write_schedule(path: str, nodes: Dict[str, dict], all_tasks: List[dict], queues: List[List[int]], info: dict,
                   groups: List[List[int]] = ()) -> None:
    check_deadlock_free(all_tasks, queues, groups)
    doc = {"nodes": nodes, "all_tasks": all_tasks, "worker_task_queues": queues, "info": info}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def code_tag() -> str:
    """The version of the kernel templates a cost record measured: the md5 of include/mirage/static_megakernel/*.cuh and tasks/*.cuh (first 12
    hex digits). the cost records carry it ("code"); search.Costs(code=code_tag()) uses only the records of these templates,
    so times measured with other kernel code are not mixed in."""
    from ..kernel import get_key_paths
    _, include_path, _ = get_key_paths()
    h = hashlib.md5()
    root = os.path.join(include_path, "mirage", "static_megakernel")
    for path in sorted(glob.glob(os.path.join(root, "*.cuh")) + glob.glob(os.path.join(root, "tasks", "*.cuh"))):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


# ---------------- code generation ----------------
THREADS = 256   # one CTA of 256 threads per SM (runtime.cuh: the warp roles)
MAX_TASKS_PER_SM = 64   # entries of an SM's task table (config.cuh): its list, then an end entry
STAGE_SLOT = 1 + THREADS // 32   # timing build, per list entry: start, each warp's end, then 2 stage stamps (KernelLocals::stage_stamps)
# (wait-split measurement, default off) DSV41_STATIC_WAIT_SPLIT=1 with the timing build: STATIC_WS_SLOTS more
# slots per list entry after the two stage stamps (the tasks' fine-grained marks, include/mirage/static_megakernel/
# runtime.cuh WS_ON); the generated layer.cu then defines STATIC_WAIT_SPLIT. Without the variable nothing changes.
WAIT_SPLIT = os.environ.get("DSV41_STATIC_WAIT_SPLIT", "0") == "1"
WS_SLOTS = 32
TIME_SLOTS = STAGE_SLOT + 2 + (WS_SLOTS if WAIT_SPLIT else 0)
# STATIC_MAPS_PTR: the kernel takes the tensor maps as a POINTER to a device copy instead of `__grid_constant__ Maps` by
# value. The maps are the launch's parameter block: MAX_MAPS (52 on a fused layer) x 128 B, i.e. 6.6 KB copied into the
# command buffer on every cudaLaunchKernelEx -- measured 17 us a launch of host time, 53% of the 852 us gap between 40
# launches (FINDINGS 12.56). A pointer is 8 B; the TMA instructions read the map from global memory instead of the
# parameter space (both are legal operands of cp.async.bulk.tensor, and the maps are read-only after init).
MAPS_PTR = os.environ.get("STATIC_MAPS_PTR", "0") != "0"


def config_checks(used: List[str], tokens: int = 8, max_bufs: Optional[int] = None,
                  max_counter_lines: Optional[int] = None, max_maps: Optional[int] = None) -> List[str]:
    """static_asserts that the Python copies of the kernel's sizes (here and in static_megakernel.py) are config.cuh's and the
    used task types'."""
    from .static_megakernel import (HC_MIX_STRIDE, MAX_BUFS, MAX_MAPS, MAX_SUM_PARTS, NODE_COUNTER_LINES, ring_stages,
                                    SF_CHUNK)
    checks = [f"static_mk::MAX_TASKS_PER_SM == {MAX_TASKS_PER_SM}", f"static_mk::MAX_BUFS == {max_bufs or MAX_BUFS}",
              f"static_mk::MAX_MAPS == {max_maps or MAX_MAPS}", f"static_mk::NODE_COUNTER_LINES == {max_counter_lines or NODE_COUNTER_LINES}",
              f"static_mk::SMAX == {ring_stages(tokens)}", f"static_mk::SF_CHUNK == {SF_CHUNK}"]
    if "sum_send" in used:
        checks.append(f"static_mk::MAX_SUM_PARTS == {MAX_SUM_PARTS}")
    if "hc_pre" in used:
        checks.append(f"static_mk::HC_MIX_STRIDE == {HC_MIX_STRIDE}")
    return [f"static_assert({' && '.join(checks)}, \"the Python copies of the kernel's sizes (static_schedule.py, "
            'static_megakernel.py)");']


def ar_twoshot(node_names, tokens: int, num_gpus: int) -> bool:
    """The all-reduce of allreduce_send -> hc_post / hc_post_mix / sum_gpus as a two-shot by token (core.cuh
    STATIC_AR_TWOSHOT, defined by header_code): a graph of T 64 on 4 GPUs (GLM-5.3-Flash's TP4 layers at bs 64) with an
    allreduce_send and without sum_rmsnorm (it reads only the one-shot layout, e.g. Kimi K3's MoE)."""
    names = set(node_names)
    return tokens == 64 and num_gpus == 4 and "allreduce_send" in names and "sum_rmsnorm" not in names


def reset_sms(schedule: dict) -> List[int]:
    """The SMs whose first task waits for another node's tasks (it has dependencies), or that have none: where a
    STATIC_NO_START_BARRIER kernel resets the next launch's buffer set, off the path (core.cuh kernel_begin)."""
    queues, tasks = schedule["worker_task_queues"], schedule["all_tasks"]
    return [sm for sm, q in enumerate(queues) if not q or tasks[q[0]]["deps"]]


def header_code(pk, nodes: Dict[str, dict], num_gpus: int, num_lists: int, profile: bool = False,
                schedules: List[dict] = ()) -> List[str]:
    set_bytes, hello, offsets, sizes = pk.exchange_layout()
    used = sorted({n["name"] for n in nodes.values()})
    rs = reset_sms(schedules[0]) if len(schedules) == 1 else []
    mask = [sum(1 << (sm - 64 * w) for sm in rs if sm // 64 == w) for w in range(4)]
    return [f"// layer.cu -- generated by mirage.mpk.static_schedule.compile_static from the graph and {num_gpus} "
            f"schedule.json files"] + (["#define STATIC_TIMING_BUILD 1   // timing hooks (e.g. GEMM stage stamps)"] if profile else []) + (
            [f"#define STATIC_WAIT_SPLIT 1   // wait-split measurement: {WS_SLOTS} more stamp slots per list entry (runtime.cuh WS_ON)",
             f"#define STATIC_WS_SLOTS {WS_SLOTS}"] if profile and WAIT_SPLIT else []) + [
            "#include <cuda.h>", "#include <cuda_runtime.h>", "#include <initializer_list>", "#include <map>",
            "#include <string>", "#include <vector>", "",
            "// the kernel-wide sizes (config.cuh): tokens per step and GPUs (the graph's: StaticMegakernel.tokens, num_gpus), SMs (the",
            "// schedules' task lists per GPU)",
            f"#define STATIC_TOKENS {pk.tokens}", f"#define STATIC_GPUS {num_gpus}", f"#define STATIC_SMS {num_lists}",
            f"#define STATIC_MIN_BLOCKS {int(os.environ.get('DSV41_STATIC_MIN_BLOCKS', '1'))}"] + (
            ["#define STATIC_DEFER_PDL_WAIT 1   // deferred griddepcontrol.wait behind weight prefill",
             ""] if os.environ.get("DSV41_DEFER_PDL_WAIT", "1") not in ("", "0") else [""]) + (
            ["#define STATIC_WRITER_OVERLAP_STAGE0 1   // ar738: stage-0 draft attn skips the writer PDL wait except sparse_attn",
             ""] if _writer_overlap_stage0_build() else []) + (
            ["#define STATIC_DEFER_PDL_GT_SAFE 1   // graph-input gemm_tile weight prefill before the PDL wait",
             ""] if (os.environ.get("DSV41_DEFER_PDL_WAIT", "1") not in ("", "0")
                    and os.environ.get("DSV41_DEFER_PDL_GT_SAFE", "1") not in ("", "0")) else []) + (
            ["// K3 (DSV41_XQ_PREWAIT_WARM): x_q graph-input act_quant dry pass before the deferred PDL wait",
             "#if defined(STATIC_X_FLAG)",
             "#undef ACT_XQ_PREWAIT",
             "#define ACT_XQ_PREWAIT 0",
             "#else",
             "#define ACT_XQ_PREWAIT 1",
             "#endif", ""] if any(xq_prewait_dry(n) for n in nodes.values()) else []) + (
            # the polls' sleep between rounds (runtime.cuh poll_pause): a layer of few tasks and short chains waits 0 (spin);
            # StaticMegakernel.poll_ns (None: runtime.cuh's defaults)
            [f"#define STATIC_CNT_POLL_NS {int(pk.poll_ns)}",
             f"#define STATIC_POLL_NS {int(pk.poll_ns)}", ""] if getattr(pk, "poll_ns", None) is not None else []) + (
            ["#define STATIC_AR_TWOSHOT 1   // the all-reduce as a two-shot by token (core.cuh; ar_twoshot)", ""]
            if ar_twoshot(used, pk.tokens, num_gpus) else []) + (
            [f"#define STATIC_MAX_BUFS {pk.max_bufs}   // buffer slots (config.cuh MAX_BUFS; StaticMegakernel.max_bufs)", ""]
            if getattr(pk, "max_bufs", None) else []) + (
            [f"#define STATIC_MAX_MAPS {pk.max_maps}   // tensor map slots (config.cuh MAX_MAPS; StaticMegakernel.max_maps)", ""]
            if getattr(pk, "max_maps", None) else []) + (
            [f"#define STATIC_NODE_COUNTER_LINES {pk.max_counter_lines}   // counter lines (config.cuh NODE_COUNTER_LINES; "
             "StaticMegakernel.max_counter_lines)", ""]
            if getattr(pk, "max_counter_lines", None) else []) + [
            "// the exchange region's layout (static_megakernel.py exchange_layout): one set's bytes, the start barrier's slots, per",
            "// buffer slot its offset and bytes (an exchange buffer; else 0)",
            f"#define STATIC_EXCHANGE_SET {set_bytes}", f"#define STATIC_EXCHANGE_HELLO {hello}",
            f"#define STATIC_EXCHANGE_OFFSETS {{{', '.join(map(str, offsets))}}}",
            f"#define STATIC_EXCHANGE_BYTES {{{', '.join(map(str, sizes))}}}", "",
            "// one GPU: the SMs whose first task waits for other tasks (or that have none), a bit each (reset_sms)",
            f"#define STATIC_RESET_SMS_N {len(rs)}",
            *[f"#define STATIC_RESET_SMS_MASK{w} {m}ull" for w, m in enumerate(mask)], "",
            *([f"#define STATIC_L2_PREFETCH {len(pk._prefetch)}   // the weights kernel_begin prefetches into L2 "
               "(StaticMegakernel.l2_prefetch_weights)", ""] if getattr(pk, "_prefetch", None) else []),
            "struct StaticTask { int node, x, y, z; };   // one entry of an SM's list: the graph node and the task's grid position",
            "// a node: its grid, its first counter (-1: none) and its output buffer slot (-1: none); as an input's producer also its",
            "// params (v, then a 0)",
            "template <int X, int Y, int Z, int C = -1, int B = -1, int... P> struct StaticNode {",
            "  static constexpr int x = X, y = Y, z = Z, counter = C, buf = B;",
            "  static constexpr int v[sizeof...(P) + 1] = {P..., 0};",
            "};",
            "template <int... P> struct StaticParams { static constexpr int v[sizeof...(P) + 1] = {P..., 0}; };   // a node's params",
            "template <int... S> struct StaticBufSlots { static constexpr int v[sizeof...(S) + 1] = {S..., -1}; };   // a node's buffer slots (G::buf)",
            "template <int... S> struct StaticMapSlots { static constexpr int v[sizeof...(S) + 1] = {S..., -1}; };   // a node's map slots (Maps::m)",
            "",
            "// what the host code sees of one GPU / of all GPUs",
            "struct StaticGpuView {",
            "  int gpu;                                  // CUDA device index",
            "  std::map<std::string, void *> tensors;    // the graph's tensors on this GPU, by name",
            "};",
            "struct StaticContext { int num_gpus = 0, num_lists = 0; std::vector<StaticGpuView> gpus; };",
            '#include "mirage/static_megakernel/core.cuh"'] + \
        [f'#include "mirage/static_megakernel/tasks/{name}.cuh"' for name in used] + \
        config_checks(used, pk.tokens, getattr(pk, "max_bufs", None), getattr(pk, "max_counter_lines", None),
                      getattr(pk, "max_maps", None)) + [""]


def task_tables(schedules: List[dict]) -> List[str]:
    """Per GPU g two C++ arrays:
      static_tasks_gpu<g>       the entries of SM 0's list, then SM 1's, ...: {node, x, y, z}
      static_list_begin_gpu<g>  SM k's entries are [begin[k], begin[k + 1])
    Example: SM 0 = [topk_route task 0, moe_experts task 0, allreduce_send task 0] -> {31, 0, 0, 0}, {36, 0, 0, 0}, {37, 0, 0, 0}; begin = {0, 3, ..}.
    static_init copies them into a per-SM table on each GPU (max_tasks entries per SM, the rest node = -1)."""
    lines = []
    for g, schedule in enumerate(schedules):
        entries, begin = [], [0]
        for sm_list in schedule["worker_task_queues"]:
            for t in sm_list:
                task = schedule["all_tasks"][t]
                entries.append("{%d, %d, %d, %d}" % (task["node"], *task["pos"]))
            begin.append(len(entries))
        lines.append(f"static const StaticTask static_tasks_gpu{g}[] = {{{', '.join(entries)}}};")
        lines.append(f"static const int static_list_begin_gpu{g}[] = {{{', '.join(map(str, begin))}}};")
    return lines


def task_args(node: dict, *, with_maps: bool = True) -> str:
    """A node's template arguments: the node (StaticNode: grid, counter, buffer slot), its params, its own buffer slots and map slots, and per input
    the node that writes it (with its params; StaticNode<0, 0, 0> for a graph input)."""
    def snode(grid, counter, buf, params=()):
        return "StaticNode<%s>" % ", ".join(str(v) for v in list(grid) + [counter, buf] + list(params))
    args = [snode(node["grid"], node["counter"], node["buf"]), "StaticParams<%s>" % ", ".join(str(p) for p in node["params"]),
            "StaticBufSlots<%s>" % ", ".join(str(v) for v in node["buf_slots"])]
    if with_maps:
        args.append("StaticMapSlots<%s>" % ", ".join(str(v) for v in node["map_slots"]))
    args += [snode(i["grid"], i["counter"], i["buf"], i["params"]) if i else "StaticNode<0, 0, 0>" for i in node["inputs"]]
    return ", ".join(args)


def task_call(node: dict) -> str:
    """One node's call in the kernel loop: static_mk::run_<name> with its template arguments (task_args).
    static_mk::run_topk_route<StaticNode<8, 1, 1, -1, 2>, StaticParams<896, 16>, StaticBufSlots<1>, StaticMapSlots<>, StaticNode<7, 14, 1, -1, 0, 0, 7168, 896, 0>, StaticNode<0, 0, 0>>(maps, g, L, tk)"""
    return f"static_mk::run_{node['name']}<{task_args(node)}>(maps, g, L, tk)"


def smem_code(nodes: Dict[str, dict], name="STATIC_SMEM_BYTES", *, helper=True) -> List[str]:
    """STATIC_SMEM_BYTES: the launch's dynamic shared memory, for the most any node's task type needs from the 1024-aligned base
    (static_mk::smem_<name> with the node's template arguments; config.cuh smem_launch_bytes adds the alignment)."""
    needs = [f"static_mk::smem_{node['name']}<{task_args(node)}>()" for _, node in sorted(nodes.items(), key=lambda kv: int(kv[0]))]
    lines = ["constexpr int static_smem_need(std::initializer_list<int> v) { int m = 0; for (int x : v) m = x > m ? x : m; return m; }"] if helper else []
    return lines + [f"constexpr int {name} = static_mk::smem_launch_bytes(static_smem_need({{{', '.join(needs)}}}));",
                    f'static_assert({name} <= 227 * 1024, "the dynamic shared memory of one SM");', ""]


def xq_prewait_dry(node: dict) -> bool:
    """(K3, DSV41_XQ_PREWAIT_WARM / K3MOE, DSV41_MOE_XQ_PREWAIT_WARM) x_q's graph-input act_quant node
    (act_quant_layer prewait_warm): its first task on an SM runs the no-load stand-in pass before the
    deferred PDL wait, then the real pass (tasks/act_quant.cuh ACT_XQ_PREWAIT; its task body calls
    pdl_wait_task itself)."""
    return (node["name"] == "act_quant" and bool(node.get("dry"))
            and len(node.get("params") or []) == 1
            and (node.get("inputs") or [None])[0] is None
            and os.environ.get("DSV41_DEFER_PDL_WAIT", "1") not in ("", "0")
            and "-DSTATIC_X_FLAG" not in os.environ.get("DSV41_STATIC_FLAGS", "").split())


def is_hc_mix(node: dict) -> bool:
    """(ar.717 sched2) the mHC mix GEMM (gemm_tile K=20480, N=128, grid x=1, non-polled):
    params len 4 in old graphs or len 10 after G4/J3 ([0, 20480, 128, 0, 0, 0, 0, 0, 0, 1]).
    Explicitly never PDL-prewait-safe: prewaiting hc_mix was closed negative (ar.680/685)."""
    if node.get("name") != "gemm_tile":
        return False
    p = node.get("params") or []
    grid = node.get("grid") or [1, 1, 1]
    return len(p) >= 4 and p[0] == 0 and p[1] == 20480 and p[3] == 0 and grid[0] == 1


def pdl_prewait_safe(node: dict) -> bool:
    """(attn-persist, DSV41_DEFER_PDL_WAIT) a node whose task may enter before
    griddepcontrol.wait: its loader issues the weight TMA stages (static memory)
    and then calls pdl_wait_task() before the first activation, counter, or
    cross-kernel read. Only non-fused gemm_fp8_tile mode 0 and non-polled
    gemm_tile mode 0 are covered; everything else waits before the task."""
    if is_hc_mix(node):
        return False   # (ar.717 sched2) keep hc_mix waiting: never PDL-prewait-safe
    name = node["name"]
    p = node.get("params") or []
    ins = node.get("inputs") or []
    if xq_prewait_dry(node):
        return True   # K3: its no-load stand-in pass runs before the wait, the real pass calls pdl_wait_task
    if not ins or not isinstance(ins[0], dict):
        # graph-input gemm_tile also preloads weights when GT_SAFE is on
        if (name == "gemm_tile" and len(p) == 4 and p[0] == 0 and p[3] == 0
                and os.environ.get("DSV41_DEFER_PDL_WAIT", "1") not in ("", "0")
                and os.environ.get("DSV41_DEFER_PDL_GT_SAFE", "1") not in ("", "0")):
            return True
        return False
    if name == "gemm_fp8_tile":
        # non-fused, no weights_after: len 4 {mode,K,N,groups}, groups != 0
        return len(p) == 4 and p[0] == 0 and p[3] != 0
    if name == "gemm_tile":
        return len(p) == 4 and p[0] == 0 and p[3] == 0
    return False


def _pdl_first_rank(node: dict, keep_hs_q: bool = False, demote_hc_mix: bool = False,
                    gate_first: bool = False) -> tuple:
    """(moe-overlap, DSV41_PDL_ORDER) dispatch priority of a list whose first task is `node` when the kernel is
    launched through PDL: the hardware dispatches the downstream CTAs in blockIdx order as the previous grid's SMs
    free, so blockIdx 0 gets the longest prefill window. Keep the scheduler's order for every prefilling or critical
    first task (its HEFT cost already ranks them), and move the weightless tasks that are NOT on the t=0 path -- the
    second act_quant (hs_q, produced after the shared gate_up), q_norm (after wq_a), and the 1-row-block gemm_tile
    hc_mix / weights_proj (after the previous sublayer's streams) -- to the end of the dispatch order: they are
    resident anyway by the time their producers finish, and their slots go to weight-prefilling GEMMs."""
    name = node["name"]
    p = node.get("params") or []
    grid = node.get("grid") or [1, 1, 1]
    if name == "q_norm":
        # (ar738) the writer-overlap stage-0 build skips the node's PDL wait and needs its critical-path CTA
        # resident in the writer's PDL window, so keep q_norm lists in the early (rank 0) dispatch order.
        return (0, 0) if _writer_overlap_stage0_build() else (1, 0)
    if name == "act_quant" and len(p) != 1:
        # (M3) DSV41_EG_GATE_DEDICATED=1 on the Engram-gate MoE layers only (pdl_order_schedules sets keep_hs_q):
        # keep the hs_q lists at their base blockIdx so the 24 routed-expert CTAs past SWIGLU_CTA_CAP=sms-24 (the
        # Engram-gate CTAs, hand_plan's last 24 lists) are the base SMs 124..147 with no hs_q/sum_store task; every
        # other layer keeps the dispatch order below.
        if keep_hs_q:
            return (0, 0)
        return (1, 0)   # hs_q (the len-1 act_quant is x_q, on the t=0 path)
    if gate_first and name == "act_quant" and len(p) == 1:
        # (ar718, DSV41_PDL_GATE_FIRST default ON since ar718 combo; env "0" disables) the MoE x_q (len-1 act_quant) is non-safe: it
        # waits at griddepcontrol.wait like topk_route, so its SM launch position does
        # not buy prefill. Rank it just after every other prefill/critical list of rank 0
        # so the 48 router gate CTAs shift from blockIdx 12..59 to 6..53 and prefill
        # their 5 weight stages on earlier-freed SMs. topk_route (blocks 0..5) stays
        # first: it is the t=0 critical path. x_q (~2.5 us) has ~4 us slack before the
        # expert front needs it. List permutation only: deadlock-free.
        return (0, 1)
    if is_hc_mix(node):
        # (ar.717 sched2; DSV41_PDL_HC_MIX_DEMOTE=1, default off) J3 made hc_mix params len 10,
        # so the old len-4 test missed it; preserve the old len-4 behavior and demote the
        # len-10 sharded mix only when asked (MoE hc_mix-first lists; demotion-only, never prewait).
        if len(p) == 4 or demote_hc_mix:
            return (1, 0)
    return (0, 0)


def pdl_order_schedules(schedules: List[dict]) -> None:
    """Permute each GPU's SM lists so the PDL dispatch order (blockIdx) matches the prefill priority: earliest SMs (the
    first freed by the previous grid) run the tasks that can use the tail window to prefetch weights and that feed the
    serial front. In-place; updates one_task_per_sm tasks' x to the list's new SM so the compiler's invariant (task x
    runs on SM x) still holds. Deadlock-free by construction: every list keeps its exact task order and every task
    stays in exactly one list; only the list index changes. Gated by DSV41_PDL_ORDER=1; call before header_code so the
    reset_sms mask follows the permuted lists."""
    ONE_TASK = {"swiglu_moe_experts", "scaled_moe_experts", "moe_experts"}
    for schedule in schedules:
        nodes, tasks, queues = schedule["nodes"], schedule["all_tasks"], schedule["worker_task_queues"]
        nlist = len(queues)
        # (M3) DSV41_EG_GATE_DEDICATED=1: only the Engram-gate MoE layers (they carry an engram_gate node) keep the
        # hs_q lists at their base blockIdx so the 24 non-serving routed-expert CTAs are the gate SM lists.
        keep_hs_q = (os.environ.get("DSV41_EG_GATE_DEDICATED", "1") not in ("", "0")
                     and any(nd.get("name") == "engram_gate" for nd in nodes.values()))
        demote_hc_mix = os.environ.get("DSV41_PDL_HC_MIX_DEMOTE", "0") not in ("", "0")
        demote_sa = os.environ.get("DSV41_PDL_DEMOTE_SA", "0") not in ("", "0")
        has_indexer = any(nd.get("name") == "indexer_score" for nd in nodes.values())
        # (ar718, DSV41_PDL_GATE_FIRST default ON since ar718 combo; env "0" disables) router-gate-first dispatch on
        # MoE layers without the Engram gate (whose M3 dedicated placement keeps its
        # hs_q/base-SM contract): x_q is demoted behind the router gate's lists.
        gate_first = (os.environ.get("DSV41_PDL_GATE_FIRST", "1") not in ("", "0")
                      and any(nd.get("name") == "topk_route" for nd in nodes.values())
                      and not any(nd.get("name") == "engram_gate" for nd in nodes.values()))

        def _list_rank(sm):
            q = queues[sm]
            if not q:
                return (9, 0)
            nd = nodes[str(tasks[q[0]]["node"])]
            r = _pdl_first_rank(nd, keep_hs_q, demote_hc_mix, gate_first)
            # (ar.717 sched2; DSV41_PDL_DEMOTE_SA=1, default off) on index layers demote only
            # single sparse_attn lists whose split is compressed (z > 0, runtime waits topk);
            # keep window z=0 (no topk wait), score/indexer_q/indexer_topk lists early.
            if (demote_sa and has_indexer and nd.get("name") == "sparse_attn"
                    and len(q) == 1):
                pos = tasks[q[0]].get("pos") or []
                if len(pos) > 2 and pos[2] > 0:
                    return (1, 0)
            return r
        order = sorted(range(nlist), key=lambda sm: (_list_rank(sm), sm))
        new_queues = [queues[sm] for sm in order]
        for new_sm, sm in enumerate(order):
            for ti in queues[sm]:
                task = tasks[ti]
                nd = nodes[str(task["node"])]
                if (nd["name"] in ONE_TASK and tuple(nd.get("grid") or ()) == (nlist, 1, 1)
                        and task["pos"][0] == sm):
                    task["pos"][0] = new_sm
        schedule["worker_task_queues"] = new_queues


def skip_dry(node: dict) -> bool:
    """The node's per-SM first-task dry pass is skipped (NODRY), except for a folded MoE hc_post_combine
    (DSV41_MOE_FOLD_SEND_HCP): its send half carries the sum_store node's warm=false stand-in pass that ar.167
    measured load-bearing, while its post's own stand-in stays skipped. A folded node is recognized by the 4
    extra ints after the standard BUF_SLOTS (tasks/hc_post_combine.cuh FOLD_BASE)."""
    if node["name"] not in NO_DRY_TASKS:
        return False
    if node["name"] == "hc_post_combine":
        p = node.get("params") or []
        b = node.get("buf_slots") or []
        norm = len(p) >= 3 and p[2] != 0
        xq = len(p) >= 7 and p[6] == 1
        if len(b) > 2 + (3 if norm else 0) + (1 if xq else 0):
            return False
    return True


def case_code(idx: str, node: dict) -> str:
    """One node's case in the kernel loop. A node whose task type has a dry pass (its layer's `dry`): the task function gets
    `warm` last: false for the node's first task on this SM (its code is not in the instruction cache yet: the task first runs
    its own code on stand-in inputs, no global stores, while its inputs are on their way; the same instructions as the real pass),
    true for the later ones (kernel_code keeps one flag per such node). The flag is a register of the kernel loop, so deciding
    costs almost nothing (checking whether the inputs have already landed would cost loads and a CTA barrier per task).
      case 29: static_mk::run_topk_route<...>(maps, g, L, tk, warm_29); warm_29 = true; break;"""
    run = task_call(node)
    if xq_prewait_dry(node):
        # K3: the prewait-safe task: stand-in pass before the deferred PDL wait, real pass after
        run = run.replace("static_mk::run_act_quant<", "static_mk::run_act_quant_prewait<", 1)
    if not node["dry"]:
        return f"      case {idx}: {run}; break;"
    return f"      case {idx}: {run[:-1]}, warm_{idx}); warm_{idx} = true; break;"


def mega_attention_node(nodes: Dict[str, dict]):
    matches = [(int(idx), n) for idx, n in nodes.items()
               if n["name"] == "sparse_attn" and tuple(n["params"][8:9]) == (6,)]
    if len(matches) > 1:
        raise ValueError("a static layer supports only one dedicated Mega attention stage")
    return matches[0] if matches else None


MOE_STAGE_NODE = "swiglu_moe_experts"


def moe_stage_node(nodes: Dict[str, dict]):
    """The expert node a DSV41_MOE_SLOT plan gives its own launch (the layer is cut at it), or None."""
    matches = [(int(idx), n) for idx, n in nodes.items() if n["name"] == MOE_STAGE_NODE]
    if len(matches) > 1:
        raise ValueError("a static layer supports only one dedicated MoE stage")
    return matches[0] if matches else None


def kernel_code(nodes: Dict[str, dict], profile: bool = False, *, name="layer_kernel",
                resume=False, stage_filter=None, slot_lists=None, slot_pdl=False) -> List[str]:
    """layer_kernel:
        __global__ void __launch_bounds__(256, STATIC_MIN_BLOCKS) layer_kernel(const __grid_constant__ static_mk::Maps maps, static_mk::G g, StaticTask const *static_tasks) {
          static_mk::KernelLocals L; static_mk::kernel_begin(g, L);
          StaticTask const *my = static_tasks + blockIdx.x * (static_mk::MAX_TASKS_PER_SM);   // this SM's list
          for (int ti = 0; ti < static_mk::MAX_TASKS_PER_SM; ti++) {
            StaticTask const tk = my[ti];
            if (tk.node < 0) break;
            switch (tk.node) {
              case 26: static_mk::run_gemm_tile<StaticNode<7, 14, 1, -1, 0>, StaticParams<0, 7168, 896, 0>, ...>(maps, g, L, tk); break;
              ...                                                 // one case per node (task_call)
            }
          }
          static_mk::kernel_end(g, L);
        }
    profile: the timing build: one more kernel parameter, static_times, and per list entry ti thread 0 writes the task's start and
    lane 0 of every warp writes when its warp left the task (globaltimer ns; plain stores). Without profile the kernel is unchanged."""
    lines = ["", "// ---- the kernel ----"]
    if profile:
        lines += ["__device__ __forceinline__ unsigned long long static_now() { unsigned long long t; "
                  "asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }",
                  f"#define STATIC_TIME(ti) (static_times + ((size_t)blockIdx.x * (static_mk::MAX_TASKS_PER_SM) + (ti)) * {TIME_SLOTS})"]
    extra = ", unsigned long long *static_times" if profile else ""
    maps_param = "static_mk::Maps const *static_maps" if MAPS_PTR else "const __grid_constant__ static_mk::Maps maps"
    entry = ("kernel_resume<true>" if slot_pdl else "kernel_resume") if resume else "kernel_begin"
    lines += [f"__global__ void __launch_bounds__({THREADS}, STATIC_MIN_BLOCKS) {name}({maps_param}, static_mk::G g, "
              f"StaticTask const *static_tasks{extra}) {{"]
    list_id = "blockIdx.x"
    if slot_lists is not None:
        lines += [f"  int const list_id = {name}_lists[blockIdx.x];"]
        list_id = "list_id"
    # (nbar-prologue) bring this SM's task-table line into the SM's L1 while kernel_begin's
    # barrier init and launch-number load run: the first entry is read right after the CTA
    # barrier, and the table is cold in it (written once at init, evicted between blocks).
    # Up to 8 entries (128 B) are the first line; the loop's end sentinel for an 8-task list
    # is entry 8, the second line. A non-blocking hint; no value or output changes.
    lines += [f"  StaticTask const *const my_pf = static_tasks + {list_id} * (static_mk::MAX_TASKS_PER_SM);",
              "  if (threadIdx.x == 0) {",
              "    asm volatile(\"prefetch.global.L1 [%0];\" ::\"l\"(my_pf) : \"memory\");",
              "    asm volatile(\"prefetch.global.L1 [%0];\" ::\"l\"(my_pf + 8) : \"memory\");",
              "  }"]
    lines.append(f"  static_mk::KernelLocals L; static_mk::{entry}(g, L"
                 + (", list_id);" if slot_lists is not None else ");"))
    if MAPS_PTR:
        # (STATIC_MAPS_PTR) the task code below is unchanged: every task takes `Maps const &`, and the maps are in device
        # memory (static_maps_upload, refreshed on a rebind) instead of in the launch's parameter block.
        lines.append("  static_mk::Maps const &maps = *static_maps;")
    lines.append(f"  StaticTask const *my = static_tasks + {list_id} * (static_mk::MAX_TASKS_PER_SM);")
    if slot_lists is not None:
        lines.insert(lines.index("// ---- the kernel ----") + 1,
                     f"__device__ __constant__ int {name}_lists[] = {{{', '.join(map(str, slot_lists))}}};")
    lines += [f"  bool warm_{idx} = {'true' if skip_dry(node) and not xq_prewait_dry(node) else 'false'};   // a task of node {idx} ran on this SM: its code is in the instruction cache"
              for idx, node in sorted(nodes.items(), key=lambda kv: int(kv[0])) if node["dry"]]
    defer_pdl = os.environ.get("DSV41_DEFER_PDL_WAIT", "1") not in ("", "0")
    if defer_pdl:
        if _writer_overlap_stage0_build():
            wait_nodes = sorted(int(i) for i, nd in nodes.items() if nd.get("name") == "sparse_attn")
            if not wait_nodes:
                raise ValueError("DSV41_DRAFT_WRITER_OVERLAP_STAGE0: layer has no sparse_attn node to guard the writer wait")
            lines += ["  // (ar738) draft writer-overlap stage0: only sparse_attn reads the writer's window_cache rows;",
                      "  // every other task may run in the writer's PDL window (its node counters still order it).",
                      "  auto pdl_wait_needed = [](int node) {",
                      "    switch (node) {"]
            lines += [f"      case {i}: return true;" for i in wait_nodes]
            lines += ["      default: return false;", "    }", "  };"]
        else:
            safe = [idx for idx, node in nodes.items() if pdl_prewait_safe(node)]
            lines += ["  // nodes whose task body calls pdl_wait_task() after its weight prefill",
                      "  auto pdl_wait_needed = [](int node) {",
                      "    switch (node) {"]
            if safe:
                for i in safe:
                    if xq_prewait_dry(nodes[i]):
                        lines += [f"      case {i}:", "#if defined(STATIC_X_FLAG)", "        return true;",
                                  "#else", "        return false;", "#endif"]
                    else:
                        lines.append(f"      case {i}: return false;")
            lines += ["      default: return true;", "    }", "  };"]
    lines += [
             "  for (int ti = 0; ti < static_mk::MAX_TASKS_PER_SM; ti++) {",
             "    StaticTask const tk = my[ti];",
             "    if (tk.node < 0) break;"]
    if defer_pdl:
        lines += ["#ifdef STATIC_DEFER_PDL_WAIT",
                  "    if (pdl_wait_needed(tk.node)) static_mk::pdl_wait_cta();",
                  "#endif"]
    if stage_filter is not None:
        op = ">=" if not resume else "<="
        lines.append(f"    if (tk.node {op} {stage_filter}) continue;")
    if profile:
        lines.append("    if (threadIdx.x == 0) STATIC_TIME(ti)[0] = static_now();")
        if WAIT_SPLIT:   # the wait-split slots are zeroed per task (the serving launch path does not clear the buffer)
            lines.append(f"    if (threadIdx.x == 0) {{ for (int ws_i = 0; ws_i < STATIC_WS_SLOTS; ++ws_i) STATIC_TIME(ti)[{STAGE_SLOT + 2} + ws_i] = 0; }}")
            lines.append("    __syncthreads();")
        lines.append(f"    L.stage_stamps = STATIC_TIME(ti) + {STAGE_SLOT};   // e.g. GEMM tasks: [0] first load issued, [1] first stage landed")
    lines.append("    switch (tk.node) {")
    for idx, node in sorted(nodes.items(), key=lambda kv: int(kv[0])):
        lines.append(case_code(idx, node))
    lines.append("    }")
    if profile:
        lines.append("    if ((threadIdx.x & 31) == 0) STATIC_TIME(ti)[1 + threadIdx.x / 32] = static_now();   // this warp left the task")
    lines.append("  }")
    if slot_pdl:
        lines.append('  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");')
    lines += ["  static_mk::kernel_end(g, L);", "}", ""]
    return lines


def launch_code(cs: int, *, name="layer_kernel", grid="static_mk::NSM", smem="@SMEM@") -> str:
    """Launch the static grid with the schedule's hardware cluster size (1: plain; 2 or 8: DSMEM groups)."""
    if cs == 1:
        return (f"{name}<<<{grid}, @THREADS@, (int)({smem}), s.stream>>>"
                "(@LAUNCH_ARGS@, s.tasks STATIC_TIMES_ARG);")
    return "\n    ".join([
        "{",
        "  cudaLaunchConfig_t cfg = {};",
        f"  cfg.gridDim = dim3({grid});",
        "  cfg.blockDim = dim3(@THREADS@);",
        f"  cfg.dynamicSmemBytes = (size_t)({smem});",
        "  cfg.stream = s.stream;",
        "  cudaLaunchAttribute at[1];",
        "  at[0].id = cudaLaunchAttributeClusterDimension;",
        f"  at[0].val.clusterDim.x = {cs};",
        "  at[0].val.clusterDim.y = 1;",
        "  at[0].val.clusterDim.z = 1;",
        "  cfg.attrs = at;",
        "  cfg.numAttrs = 1;",
        f"  ST_CK(cudaLaunchKernelEx(&cfg, {name}, @LAUNCH_ARGS@, (StaticTask const *)s.tasks STATIC_TIMES_ARG));",
        "}"])


def cluster_size(schedules: List[dict]) -> int:
    """The CTAs per cluster the schedules were compiled for (compiler.compile_plan; the same on every GPU)."""
    sizes = {int(s["info"]["cluster_size"]) for s in schedules}
    if len(sizes) != 1:
        raise ValueError(f"the GPUs' schedules have different cluster sizes {sorted(sizes)}")
    cs = sizes.pop()
    if cs not in (1, 2, 8):
        raise ValueError(f"unsupported static cluster size {cs}")
    for g, schedule in enumerate(schedules):
        n = len(schedule["worker_task_queues"])
        if not n or n % cs:
            raise ValueError(f"GPU {g}: cluster size {cs} requires a nonzero multiple of {cs} CTA lists, got {n}")
    return cs


def host_code(pk, schedules: List[dict], profile: bool = False, projection_slots=(), collect_slots=(),
              moe_mid=None) -> List[str]:
    """HOST_CODE with every @NAME@ replaced: the slot args (StaticMegakernel.host_slot_args, e.g. {"buf.0": "out router_logits
    401408 255 1"}), the number of GPUs and of SMs (lists)."""
    args = pk.host_slot_args()
    args_code = ", ".join('{"%s", "%s"}' % (k, v) for k, v in args.items())
    num_gpus = len(schedules)
    cs = 1 if projection_slots else cluster_size(schedules)
    mega = mega_attention_node(schedules[0]["nodes"])
    moe_stage = moe_stage_node(schedules[0]["nodes"]) if getattr(pk, "moe_stage_slot", False) else None
    collect = bool(collect_slots)
    # (MoE stage + collector slot) the collector is chained after the experts' launch and the mid stage's, not launched
    # from the resume slot list: the layer is cut three times.
    compose = bool(moe_stage and collect)
    resume_slots = () if compose else (projection_slots or collect_slots[1:])
    stage_launch = ""
    if mega:
        stage_launch = ("launch_mega_attention(s.stream, static_host::gpu_state(gpu).g);\n    " +
                        launch_code(cs).replace("layer_kernel", "layer_kernel_resume"))
    elif compose:
        if MAPS_PTR:
            raise ValueError("the dedicated MoE stage takes the maps by value (STATIC_MAPS_PTR off)")
        post_name, _, post_lists, post_width, _ = collect_slots[1]
        chain = ["launch_moe_stage(s.stream, static_host::gpu_state(gpu).maps, static_host::gpu_state(gpu).g);"]
        if moe_mid:
            chain.append(launch_code(post_width, name=moe_mid))
        chain.append(launch_code(post_width, name=post_name, grid=len(post_lists)))
        stage_launch = "\n    ".join(chain)
    elif moe_stage:
        if MAPS_PTR:
            raise ValueError("the dedicated MoE stage takes the maps by value (STATIC_MAPS_PTR off)")
        stage_launch = ("launch_moe_stage(s.stream, static_host::gpu_state(gpu).maps, static_host::gpu_state(gpu).g);\n    " +
                        launch_code(cs).replace("layer_kernel", "layer_kernel_resume"))
    if resume_slots:
        stage_launch = "\n    ".join(launch_code(width, name=name, grid=len(lists), smem=smem)
                                      for name, _, lists, width, smem in resume_slots)
    slot_setup = []
    for i, (name, _, lists, width, smem) in enumerate(collect_slots or resume_slots):
        if not collect or i != 0:  # the producer's shared-memory attribute is set by static_setup_gpu
            slot_setup.append(f"ST_CK(cudaFuncSetAttribute({name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem}));")
        if width > 1:
            slot_setup.append(f"""{{
    cudaLaunchAttribute attr = {{}};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = {width};
    attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {{}};
    cfg.gridDim = dim3({len(lists)});
    cfg.blockDim = dim3(@THREADS@);
    cfg.dynamicSmemBytes = {smem};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    int active = 0;
    ST_CK(cudaOccupancyMaxActiveClusters(&active, reinterpret_cast<const void *>({name}), &cfg));
    if (active < {len(lists) // width}) {{
      fprintf(stderr, "{name}: needs {len(lists) // width} resident clusters, got %d\\n", active);
      exit(1);
    }}
  }}""")
    if collect and cs == 1:
        # Both halves preserve the original full CTA grid, including the
        # producer's reset barrier and the collector's intra-grid task waits.
        for name, _, lists, _, smem in collect_slots:
            slot_setup.append(f"""{{
    int per_sm = 0, sms = 0;
    ST_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, {name}, @THREADS@, {smem}));
    ST_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, g_dev0 + g));
    if (per_sm < 1 || sms < {len(lists)}) {{
      fprintf(stderr, "{name}: needs {len(lists)} resident CTAs, device has %d SMs (%d active blocks/SM)\\n", sms, per_sm);
      exit(1);
    }}
  }}""")
    fill = {
        "@LAUNCH@": launch_code(cs) + ("\n    " + stage_launch if stage_launch else ""),
        "@MEGA_CODE@": "\n".join(mega_stage_code(mega[1])) if mega
                       else ("\n".join(moe_stage_code(moe_stage[1], resume_name=moe_mid or "layer_kernel_resume"))
                             if moe_stage else ""),
        "@MEGA_SETUP@": "setup_mega_attention();" if mega
                        else ("\n  ".join(["setup_moe_stage();"] + slot_setup) if moe_stage
                              else "\n  ".join(slot_setup)),
        "@MEGA_CHECK@": ('if (pdl) return "staged Mega kernels require stream ordering (PDL off)";'
                         if mega or moe_stage or projection_slots or collect else ""),
        "@MEGA_STREAM@": stage_launch.replace("s.stream", "stream"),
        "@MEGA_RESUME_OCCUPANCY@": (
            "int resume_clusters = 0;\n    "
            "ST_CK(cudaOccupancyMaxActiveClusters(&resume_clusters, "
            "reinterpret_cast<const void *>(layer_kernel_resume), &cfg));\n    "
            "resident_clusters = std::min(resident_clusters, resume_clusters);" if mega else ""
        ),
        "@CLUSTER@": str(cs),
        "@INIT@": f"static_host_init(g_ctx, std::map<std::string, std::string>{{{args_code}}});",
        "@ARGS@": f"std::map<std::string, std::string>{{{args_code}}}",
        "@LAUNCH_ARGS@": "g_st[gpu].maps_dev, static_host::gpu_state(gpu).g" if MAPS_PTR
                         else "static_host::gpu_state(gpu).maps, static_host::gpu_state(gpu).g",
        "@MAPS_PTR@": "true" if MAPS_PTR else "false",
        "@THREADS@": str(THREADS), "@SMEM@": "STATIC_SMEM_BYTES",
        "@TASKS@": ", ".join(f"static_tasks_gpu{g}" for g in range(num_gpus)),
        "@MAX_TASKS@": "static_mk::MAX_TASKS_PER_SM",
        "@BEGINS@": ", ".join(f"static_list_begin_gpu{g}" for g in range(num_gpus)),
        "@PROFILE@": "1" if profile else "0", "@SLOTS@": str(TIME_SLOTS), "@WARPS@": str(THREADS // 32),
    }
    code = HOST_CODE
    for placeholder, value in fill.items():
        code = code.replace(placeholder, value)
    kernel_name = "mega_slot_attn" if projection_slots else getattr(pk, "static_kernel_name", "layer_kernel")
    if kernel_name != "layer_kernel":
        code = code.replace("layer_kernel", kernel_name)
    return [code]


def mega_stage_code(node: dict) -> List[str]:
    tokens, heads, splits = node["grid"]
    if heads != 1 or splits not in (2, 10) or splits != (10 if node["params"][5] > 0 else 2):
        raise ValueError(f"invalid Mega attention grid {node['grid']}")
    kernel = f"static_mk::sparse_attn_mega_kernel<{task_args(node, with_maps=False)}>"
    smem = f"static_mk::sa_mega_smem<StaticParams<{', '.join(map(str, node['params']))}>>()"
    return [f"static auto const mega_attention = {kernel};", f"""
static cudaLaunchConfig_t mega_attention_config(cudaStream_t stream, cudaLaunchAttribute &attr) {{
  attr = {{}};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = {splits};
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {{}};
  cfg.gridDim = dim3({splits}, {tokens}, 1);
  cfg.blockDim = dim3(static_mk::SA_MEGA_THREADS);
  cfg.dynamicSmemBytes = {smem};
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cfg;
}}
static void setup_mega_attention() {{
  cudaLaunchAttribute attr;
  auto cfg = mega_attention_config(nullptr, attr);
  ST_CK(cudaFuncSetAttribute(mega_attention, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)cfg.dynamicSmemBytes));
  if ({splits} > 8) {{
    ST_CK(cudaFuncSetAttribute(mega_attention, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }}
  ST_CK(cudaFuncSetAttribute(layer_kernel_resume, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             STATIC_SMEM_BYTES));
  int active = 0;
  ST_CK(cudaOccupancyMaxActiveClusters(&active, reinterpret_cast<const void *>(mega_attention), &cfg));
  if (active < 1) {{
    fprintf(stderr, "Mega attention requires a resident {splits}-CTA cluster\\n");
    exit(1);
  }}
}}
static void launch_mega_attention(cudaStream_t stream, static_mk::G const &g) {{
  cudaLaunchAttribute attr;
  auto cfg = mega_attention_config(stream, attr);
  ST_CK(cudaLaunchKernelEx(&cfg, mega_attention, g));
}}
"""]


def moe_stage_code(node: dict, resume_name: str = "layer_kernel_resume") -> List[str]:
    """The expert node as a kernel of its own: one CTA per plan entry (the node's grid is that upper bound), each running
    the entries of its own block of the plan order (tasks/swiglu_moe_experts.cuh moe_stage_kernel)."""
    entries = int(node["grid"][0])
    args = task_args(node)
    kernel = f"static_mk::moe_stage_kernel<{args}>"
    smem = f"static_mk::smem_moe_stage<{args}>()"
    lines = [f"static auto const moe_experts = {kernel};",
            f"static constexpr int MOE_STAGE_ENTRIES = {entries};",
            f"static constexpr int MOE_STAGE_SMEM = {smem};", """
static void setup_moe_stage() {
  ST_CK(cudaFuncSetAttribute(moe_experts, cudaFuncAttributeMaxDynamicSharedMemorySize, MOE_STAGE_SMEM));
  ST_CK(cudaFuncSetAttribute(layer_kernel_resume, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             STATIC_SMEM_BYTES));
  int per_sm = 0;
  ST_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_experts, @THREADS@, MOE_STAGE_SMEM));
  if (per_sm < 1) {
    fprintf(stderr, "MoE stage: no resident CTA at %d bytes of shared memory\\n", MOE_STAGE_SMEM);
    exit(1);
  }
}
static void launch_moe_stage(cudaStream_t stream, static_mk::Maps maps, static_mk::G g) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(MOE_STAGE_ENTRIES, 1, 1);
  cfg.blockDim = dim3(@THREADS@);
  cfg.dynamicSmemBytes = (size_t)(MOE_STAGE_SMEM);
  cfg.stream = stream;
  ST_CK(cudaLaunchKernelEx(&cfg, moe_experts, maps, g));
}
"""]
    # layer_kernel_resume is the second half of a two-way cut; a collector plan puts the mid stage there instead
    return [line.replace("layer_kernel_resume", resume_name) for line in lines]


def mega_projection_slots(pk, schedules):
    """Partition an attention plan while preserving its task IDs, DSM ranks and buffer ABI."""
    spec = getattr(pk, "mega_projection_nodes", None)
    if spec is None:
        return ()
    if cluster_size(schedules) != 8:
        raise ValueError("Mega projection slots require the clustered wo_a, wo_b and mHC variants")
    nodes = schedules[0]["nodes"]
    slot_index = {idx: stage for stage, (_, idx) in enumerate(spec, 1)}
    if len(slot_index) != 3 or not all(str(idx) in nodes for idx in slot_index):
        raise ValueError("Mega projection slots require three distinct nodes in the compiled schedule")
    for schedule in schedules:
        tasks = schedule["all_tasks"]
        for task in tasks:
            if any(slot_index.get(tasks[d]["node"], 0) > slot_index.get(task["node"], 0) for d in task["deps"]):
                raise ValueError("Mega projection cut crosses a reverse dependency")
    slots = []
    for stage, (name, idx) in enumerate(spec, 1):
        width = 1 if idx in getattr(pk, "mega_projection_scalar_nodes", ()) else 8
        placement = None
        for schedule in schedules:
            tasks = schedule["all_tasks"]
            queues = schedule["worker_task_queues"]
            counts = [sum(tasks[t]["node"] == idx for t in q) for q in queues]
            lists = []
            for start in range(0, len(counts), width):
                group = counts[start:start + width]
                if any(group):
                    if len(group) != width or len(set(group)) != 1:
                        raise ValueError(f"{name}: task counts differ inside a launch group")
                    lists.extend(range(start, start + width))
            if not lists or (placement is not None and lists != placement):
                raise ValueError(f"{name}: empty or rank-dependent CTA placement")
            placement = lists
        slots.append((name, {str(idx): nodes[str(idx)]}, placement, width, f"STATIC_SLOT_{stage}_SMEM"))
    return slots


def downstream_collect_slots(pk, schedules):
    """Cut a producer plan at a collector and move its task dependency closure.

    Both stages retain the original CTA IDs, queues, maps, counters and buffer
    layout. Independent inputs (e.g. Engram KV projection) stay in the producer.
    """
    spec = getattr(pk, "static_collect_slot", None)
    if spec is None:
        return ()
    collect_name, root = spec
    pre_name = getattr(pk, "static_kernel_name", "layer_kernel")
    if not collect_name.isidentifier() or collect_name == pre_name or "layer_kernel" in collect_name:
        raise ValueError(f"invalid collector kernel name: {collect_name}")
    nodes = schedules[0]["nodes"]
    if str(root) not in nodes:
        raise ValueError(f"collector node {root} is missing from the schedule")
    downstream = {root}
    edges = set()
    for schedule in schedules:
        tasks = schedule["all_tasks"]
        edges.update((tasks[d]["node"], task["node"]) for task in tasks for d in task["deps"])
        if not any(task["node"] == root for task in tasks):
            raise ValueError(f"collector node {root} has no scheduled tasks")
    while True:
        added = {consumer for producer, consumer in edges if producer in downstream} - downstream
        if not added:
            break
        downstream.update(added)
    pre = {idx: node for idx, node in nodes.items() if int(idx) not in downstream}
    post = {idx: node for idx, node in nodes.items() if int(idx) in downstream}
    if not pre or not any(str(p) in pre and c in downstream for p, c in edges):
        raise ValueError("collector needs a dependency from the producer stage")
    width = cluster_size(schedules)
    lists = range(len(schedules[0]["worker_task_queues"]))
    return ((pre_name, pre, lists, width, "STATIC_SMEM_BYTES"),
            (collect_name, post, lists, width, "STATIC_COLLECT_SMEM_BYTES"))


def generate_code(pk, schedules: List[dict], profile: bool = False) -> str:
    """layer.cu for pk's graph and one schedule per GPU. All GPUs run the same kernel, so their nodes (grids, params) and number
    of SM lists must be the same; only their task tables differ. profile: the timing build (kernel_code)."""
    nodes = schedules[0]["nodes"]
    if len(schedules) != pk.num_gpus:
        raise ValueError(f"{len(schedules)} schedules, the graph is divided over {pk.num_gpus} GPUs (StaticMegakernel.num_gpus)")
    for g, schedule in enumerate(schedules):
        if schedule["nodes"] != nodes:
            raise ValueError(f"schedule of GPU {g}: nodes differ from GPU 0's (one kernel for every GPU)")
        if len(schedule["worker_task_queues"]) != len(schedules[0]["worker_task_queues"]):
            raise ValueError("every GPU needs the same number of task lists")
    if os.environ.get("DSV41_PDL_ORDER", "1") not in ("", "0"):
        # (moe-overlap) PDL dispatch-order list permutation: plain, cluster-1 layer kernels only (not Mega slot /
        # staged-MoE plans, whose code generators rely on the compiler's list ordering).
        if (not getattr(pk, "moe_stage_slot", False)
                and all(s.get("info", {}).get("cluster_size", 1) == 1 for s in schedules)
                and mega_attention_node(nodes) is None):
            pdl_order_schedules(schedules)
    lines = header_code(pk, nodes, len(schedules), len(schedules[0]["worker_task_queues"]), profile, schedules)
    mega = mega_attention_node(nodes)
    slots = mega_projection_slots(pk, schedules)
    collect_slots = downstream_collect_slots(pk, schedules)
    moe_stage = moe_stage_node(nodes) if getattr(pk, "moe_stage_slot", False) else None
    moe_mid = None   # (MoE stage on a collector plan) the producer's nodes past the experts, a launch of their own
    if moe_stage:
        if mega or slots or profile:
            raise ValueError("the dedicated MoE stage requires a plan with no in-kernel Mega attention, no projection"
                             " slots and profiling off")
        idx = moe_stage[0]
        for schedule in schedules:
            tasks = schedule["all_tasks"]
            for task in tasks:
                side = (task["node"] > idx) - (task["node"] < idx)
                if any(((tasks[d]["node"] > idx) - (tasks[d]["node"] < idx)) > side
                       for d in task["deps"]):
                    raise ValueError("MoE stage launch cut crosses a reverse dependency")
        if collect_slots:
            # Three cuts on one plan: the producer up to the experts, the experts on their own grid, the producer's nodes
            # past them, then the collector. One shared-memory layout (the union's maximum: every task type sizes its own)
            # serves all four launches, and each keeps the producer's CTA lists, cluster width and order -- stream order is
            # the only barrier across a cut, which is why these plans run with PDL off.
            pre_name, cut_pre, _, width, _ = collect_slots[0]
            post_name, post, _, post_width, _ = collect_slots[1]
            if width != post_width:
                raise ValueError(f"the collector's CTA groups ({post_width}) differ from the producer's ({width})")
            pre = {k: n for k, n in cut_pre.items() if int(k) < idx}
            mid = {k: n for k, n in cut_pre.items() if int(k) > idx}
            if not pre:
                raise ValueError("MoE stage: no node before the experts to produce its inputs")
            moe_mid = f"{pre_name}_mid" if mid else None
            # every launch takes the one merged size, so the collector's attribute and launch use it too
            collect_slots = tuple((nm, nd, ls, w, "STATIC_SMEM_BYTES") for nm, nd, ls, w, _ in collect_slots)
            lines += smem_code({**pre, **mid, **post})
            lines += task_tables(schedules)
            lines += kernel_code(pre, name=pre_name, slot_pdl=True)
            if mid:
                lines += kernel_code(mid, name=moe_mid, resume=True, slot_pdl=True)
            lines += kernel_code(post, name=post_name, resume=True, slot_pdl=True)
        else:
            pre = {k: n for k, n in nodes.items() if int(k) < idx}
            post = {k: n for k, n in nodes.items() if int(k) > idx}
            lines += smem_code({**pre, **post})
            lines += task_tables(schedules)
            lines += kernel_code(pre, stage_filter=idx)
            lines += kernel_code(post, name="layer_kernel_resume", resume=True, stage_filter=idx)
    elif collect_slots:
        if mega or slots or profile:
            raise ValueError("collector slots require an unstaged, non-profiled producer plan")
        (pre_name, pre, _, _, _), (post_name, post, _, _, post_smem) = collect_slots
        lines += smem_code(pre)
        lines += smem_code(post, post_smem, helper=False)
        lines += task_tables(schedules)
        lines += kernel_code(pre, name=pre_name, slot_pdl=True)
        lines += kernel_code(post, name=post_name, resume=True, slot_pdl=True)
    elif slots:
        if mega or profile:
            raise ValueError("Mega projection slots require in-kernel sparse attention and profiling off")
        downstream = {idx for _, slot_nodes, *_ in slots for idx in slot_nodes}
        pre = {idx: node for idx, node in nodes.items() if idx not in downstream}
        lines += smem_code(pre)
        for _, slot_nodes, _, _, smem in slots:
            lines += smem_code(slot_nodes, smem, helper=False)
        lines += task_tables(schedules)
        lines += kernel_code(pre, name="mega_slot_attn", slot_pdl=True)
        for name, slot_nodes, lists, _, _ in slots:
            lines += kernel_code(slot_nodes, name=name, resume=True, slot_lists=lists, slot_pdl=True)
    elif mega:
        idx, _ = mega
        if profile:
            raise ValueError("dedicated Mega attention has no per-task profile layout")
        for schedule in schedules:
            tasks = schedule["all_tasks"]
            for task in tasks:
                side = (task["node"] > idx) - (task["node"] < idx)
                if any(((tasks[d]["node"] > idx) - (tasks[d]["node"] < idx)) > side
                       for d in task["deps"]):
                    raise ValueError("Mega attention launch cut crosses a reverse dependency")
        pre = {k: n for k, n in nodes.items() if int(k) < idx}
        post = {k: n for k, n in nodes.items() if int(k) > idx}
        lines += smem_code({**pre, **post})
        lines += task_tables(schedules)
        lines += kernel_code(pre, stage_filter=idx)
        lines += kernel_code(post, name="layer_kernel_resume", resume=True, stage_filter=idx)
    else:
        lines += smem_code(nodes)
        lines += task_tables(schedules)
        lines += kernel_code(nodes, profile, name=getattr(pk, "static_kernel_name", "layer_kernel"),
                             slot_pdl=getattr(pk, "static_kernel_signal_dependents", False))
    lines += host_code(pk, schedules, profile, projection_slots=slots, collect_slots=collect_slots, moe_mid=moe_mid)
    return "\n".join(lines)


HOST_CODE = r"""
// ---- host: all GPUs of this process ----
#include <Python.h>
#include "mirage/static_megakernel/host.cuh"
#define ST_CK(x)                                                                                    \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      fprintf(stderr, "layer: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));                  \
      exit(1);                                                                                      \
    }                                                                                               \
  } while (0)
static StaticTask const *const static_tasks_of[static_mk::GPUS] = {@TASKS@};
static int const *const static_list_begin[static_mk::GPUS] = {@BEGINS@};
// (STATIC_MAPS_PTR) the device copy of the maps the kernel reads, per GPU, and its dirty flag: a rebind that changes a
// tensor map re-uploads it (one 6.6 KB H2D on that GPU's stream, before the next launch -- rebinds are not per step).
static bool const static_maps_ptr = @MAPS_PTR@;
struct StaticGpu {
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;                // recorded right before the kernel (static_elapsed)
  cudaEvent_t end = nullptr;                  // recorded after the kernel (static_wait, static_done, static_elapsed)
  StaticTask *tasks = nullptr;                // the per-SM task table on the GPU
  unsigned long long *times = nullptr;        // timing build: the per-task times
  static_mk::Maps *maps_dev = nullptr;        // (STATIC_MAPS_PTR) the device copy of the maps
  bool maps_dirty = false;
};
#define STATIC_PROFILE @PROFILE@
#if STATIC_PROFILE
#define STATIC_TIMES_ARG , s.times
#else
#define STATIC_TIMES_ARG
#endif
static size_t const static_times_count = (size_t)static_mk::NSM * (@MAX_TASKS@) * @SLOTS@;   // timing build: per SM, per list entry
static std::vector<StaticGpu> g_st;
@MEGA_CODE@
static StaticContext g_ctx;
static unsigned long long g_launches = 0;
static int g_dev0 = 0;   // the CUDA device of GPU 0 (set_device_func; GPU g = device g_dev0 + g)

// (STATIC_MAPS_PTR) the maps the kernel reads: one device copy per GPU, uploaded after init and again before the next
// launch after a rebind (a rebind that changes a tensor map is rare: it is the step's own tensors being handed over).
static void static_maps_alloc() {
  if (!static_maps_ptr) return;
  using namespace static_host;
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    ST_CK(cudaMalloc(reinterpret_cast<void **>(&g_st[g].maps_dev), sizeof(static_mk::Maps)));
    ST_CK(cudaMemcpy(g_st[g].maps_dev, &static_host::gpu_state(g).maps, sizeof(static_mk::Maps), cudaMemcpyHostToDevice));
    g_st[g].maps_dirty = false;
  }
}
static void static_maps_dirty() {
  if (!static_maps_ptr) return;
  for (size_t g = 0; g < g_st.size(); g++) g_st[g].maps_dirty = true;
}
static void static_maps_flush() {
  if (!static_maps_ptr) return;
  using namespace static_host;
  for (size_t g = 0; g < g_st.size(); g++) {
    if (!g_st[g].maps_dirty) continue;
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    ST_CK(cudaMemcpyAsync(g_st[g].maps_dev, &static_host::gpu_state(g).maps, sizeof(static_mk::Maps), cudaMemcpyHostToDevice,
                          g_st[g].stream));
    g_st[g].maps_dirty = false;
  }
}

// local GPU g (device g_dev0 + g) running GPU `lists`' task lists: a stream, two events, the kernel's shared memory size, the
// per-SM task table on the GPU (max_tasks entries per SM: the SM's list, then node = -1); the view the host code gets (its
// tensors)
static void static_setup_gpu(int g, int lists, std::map<std::string, void *> const &tensors) {
  ST_CK(cudaSetDevice(g_dev0 + g));
  ST_CK(cudaStreamCreate(&g_st[g].stream));
  ST_CK(cudaEventCreate(&g_st[g].start));
  ST_CK(cudaEventCreate(&g_st[g].end));
  ST_CK(cudaFuncSetAttribute(layer_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(@SMEM@)));
  @MEGA_SETUP@
#if @CLUSTER@ == 8
  {
    // The persistent schedule (including kernel_begin's grid-wide reset barrier) needs one resident wave.
    cudaLaunchAttribute at = {};
    at.id = cudaLaunchAttributeClusterDimension;
    at.val.clusterDim.x = @CLUSTER@;
    at.val.clusterDim.y = 1;
    at.val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_mk::NSM);
    cfg.blockDim = dim3(@THREADS@);
    cfg.dynamicSmemBytes = (size_t)(@SMEM@);
    cfg.stream = g_st[g].stream;
    cfg.attrs = &at;
    cfg.numAttrs = 1;
    int resident_clusters = 0;
    ST_CK(cudaOccupancyMaxActiveClusters(&resident_clusters, reinterpret_cast<const void *>(layer_kernel), &cfg));
    @MEGA_RESUME_OCCUPANCY@
    if (static_mk::NSM / @CLUSTER@ > resident_clusters) {
      fprintf(stderr, "layer: GPU %d: %d CTA lists need %d resident 8-CTA clusters, device supports %d; "
                      "rebuild the graph and plan for at most %d CTA lists\n",
              lists, static_mk::NSM, static_mk::NSM / @CLUSTER@, resident_clusters, resident_clusters * @CLUSTER@);
      exit(1);
    }
  }
#endif
  int const max_tasks = (int)(@MAX_TASKS@);
  std::vector<StaticTask> table((size_t)static_mk::NSM * max_tasks, StaticTask{-1, 0, 0, 0});
  for (int sm = 0; sm < static_mk::NSM; sm++) {
    int const b = static_list_begin[lists][sm], n = static_list_begin[lists][sm + 1] - b;
    if (n > max_tasks - 1) {
      fprintf(stderr, "layer: GPU %d SM %d: %d tasks, at most %d\n", lists, sm, n, max_tasks - 1);
      exit(1);
    }
    for (int i = 0; i < n; i++) table[(size_t)sm * max_tasks + i] = static_tasks_of[lists][b + i];
  }
  ST_CK(cudaMalloc(&g_st[g].tasks, table.size() * sizeof(StaticTask)));
  ST_CK(cudaMemcpy(g_st[g].tasks, table.data(), table.size() * sizeof(StaticTask), cudaMemcpyHostToDevice));
  StaticGpuView &v = g_ctx.gpus[g];
  v.gpu = g_dev0 + g;
  v.tensors = tensors;
}

// timing build: the times buffer is allocated after the layer's buffers, so those keep the addresses of the normal build (the
// buffers' addresses change the layer's time)
static void static_alloc_times() {
  if (STATIC_PROFILE)
    for (size_t g = 0; g < g_st.size(); g++) {
      ST_CK(cudaSetDevice(g_dev0 + (int)g));
      ST_CK(cudaMalloc(&g_st[g].times, static_times_count * sizeof(unsigned long long)));
    }
}

// every GPU of the layer in this process: per GPU static_setup_gpu; then static_host_init (peer access, the multicast exchange
// region)
static void static_init(std::vector<std::map<std::string, void *>> const &tensors) {
  int const n = static_mk::GPUS;
  if ((int)tensors.size() != n) {
    fprintf(stderr, "layer: built for %d GPUs, got tensors for %zu\n", n, tensors.size());
    exit(1);
  }
  g_st.assign(n, StaticGpu());
  g_ctx.num_gpus = n;
  g_ctx.num_lists = static_mk::NSM;
  g_ctx.gpus.assign(n, StaticGpuView());
  for (int g = 0; g < n; g++) static_setup_gpu(g, g, tensors[g]);
  @INIT@
  static_maps_alloc();
  static_alloc_times();
}

// GPU `rank` of the layer in a process of its own (a serving framework's TP rank): this GPU only (device g_dev0), its rank's
// task lists, static_host_init_rank with the caller's exchange region (mc: its multicast address, rv: this GPU's copy,
// peers: every rank's copy mapped in this process, or none)
static void static_init_rank(int rank, std::map<std::string, void *> const &tensors, unsigned char *mc, unsigned char *rv,
                             std::vector<unsigned char *> const &peers) {
  if (rank < 0 || rank >= static_mk::GPUS) {
    fprintf(stderr, "layer: rank %d of %d GPUs\n", rank, static_mk::GPUS);
    exit(1);
  }
  static_host::host_set_active_slot(0);
  g_st.assign(1, StaticGpu());
  g_ctx.num_gpus = 1;
  g_ctx.num_lists = static_mk::NSM;
  g_ctx.gpus.assign(1, StaticGpuView());
  static_setup_gpu(0, rank, tensors);
  static_host_init_rank(g_ctx, @ARGS@, rank, mc, rv, peers);
  static_maps_alloc();
  static_alloc_times();
}

// (DSV41_SHARE_MODULES v2) one more layer of this module's kind: its own host context (G, Maps, buffers, resets,
// counters, exchange region) under `slot`; the task table, streams and code are shared (identical layer.cu and rank).
static void static_init_rank_slot(int slot, int rank, std::map<std::string, void *> const &tensors, unsigned char *mc,
                                  unsigned char *rv, std::vector<unsigned char *> const &peers) {
  if (rank < 0 || rank >= static_mk::GPUS) {
    fprintf(stderr, "layer: rank %d of %d GPUs\n", rank, static_mk::GPUS);
    exit(1);
  }
  static_host::host_set_active_slot(slot);
  if (g_st.empty()) {
    g_st.assign(1, StaticGpu());
    g_ctx.num_gpus = 1;
    g_ctx.num_lists = static_mk::NSM;
    g_ctx.gpus.assign(1, StaticGpuView());
    static_setup_gpu(0, rank, tensors);
    static_host_init_rank(g_ctx, @ARGS@, rank, mc, rv, peers);
    static_maps_alloc();
    static_alloc_times();
  } else {
    g_ctx.gpus[0].tensors = tensors;
    static_host_init_rank(g_ctx, @ARGS@, rank, mc, rv, peers);
  }
}

// one launch on every GPU: per GPU the resets on its stream; wait for every GPU (so all GPUs start together); then per
// GPU: event, kernel, event. Serving mode (STATIC_RESET_IN_KERNEL: the kernel resets its own buffers): no host step and no
// host wait; per GPU on its stream the flush of flush_bytes (> 0; L2 emptied) and the GPUs' line-up (host.cuh
// static_host_prelude), then event, kernel, event (the events time the launch as a server sees it: static_elapsed)
static void static_launch(size_t flush_bytes, int slot = 0) {
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  fprintf(stderr, "MoE ready-send requires the STEP_RESET launch_stream path, not static_launch\\n");
  abort();
#endif
  static_host::host_set_active_slot(slot);
  int const n = (int)g_st.size();
  static_maps_flush();   // (STATIC_MAPS_PTR) a rebind since the last launch, on each GPU's own stream
  for (int g = 0; g < n; g++) {
    StaticGpu &s = g_st[g];
    ST_CK(cudaSetDevice(g_dev0 + g));
    static_host_reset(g, s.stream, g_launches);
    if (STATIC_PROFILE) ST_CK(cudaMemsetAsync(s.times, 0, static_times_count * sizeof(unsigned long long), s.stream));
  }
#ifndef STATIC_RESET_IN_KERNEL
  (void)flush_bytes;
  for (int g = 0; g < n; g++) {
    ST_CK(cudaSetDevice(g_dev0 + g));
    ST_CK(cudaStreamSynchronize(g_st[g].stream));
  }
#endif
  for (int gpu = 0; gpu < n; gpu++) {
    StaticGpu &s = g_st[gpu];
    ST_CK(cudaSetDevice(g_dev0 + gpu));
#ifdef STATIC_RESET_IN_KERNEL
    static_host_prelude(gpu, s.stream, flush_bytes, (unsigned)(g_launches + 1));
#endif
    ST_CK(cudaEventRecord(s.start, s.stream));
    @LAUNCH@
    ST_CK(cudaGetLastError());
    ST_CK(cudaEventRecord(s.end, s.stream));
  }
  g_launches++;
}

// one launch on the caller's stream, for a layer inside another framework's step (one GPU, the serving build
// -DSTATIC_RESET_IN_KERNEL: the kernel resets its own buffers): no host resets, no sync, no event, so a CUDA graph can capture
// it between the framework's kernels. pdl: a programmatic launch (PDL): the kernel's start (its resets, the barrier over the
// SMs) overlaps the previous kernel; it waits for that kernel before reading its output (core.cuh kernel_begin).
static const char *static_launch_stream(cudaStream_t stream, bool pdl, int slot = 0) {
#ifndef STATIC_RESET_IN_KERNEL
  return "launch_stream needs the serving build (-DSTATIC_RESET_IN_KERNEL)";
#else
  if (g_st.size() != 1) return "launch_stream: one GPU in this process (a layer built for one GPU, or init_rank_func)";
  static_host::host_set_active_slot(slot);
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  if (const char *e = static_host_ready_stream(0, stream)) return e;
#endif
  int const gpu = 0;
  StaticGpu &s = g_st[0];
  ST_CK(cudaSetDevice(g_dev0));
  @MEGA_CHECK@
  static_maps_flush();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_mk::NSM);
  cfg.blockDim = dim3(@THREADS@);
  cfg.dynamicSmemBytes = (size_t)(@SMEM@);
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (@CLUSTER@ > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = @CLUSTER@;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  ST_CK(cudaLaunchKernelEx(&cfg, layer_kernel, @LAUNCH_ARGS@, (StaticTask const *)s.tasks STATIC_TIMES_ARG));
  @MEGA_STREAM@
  g_launches++;
  return nullptr;
#endif
}

// (a whole step as ONE graph) zero what kernel_begin's start barrier compares against: the launch number, this GPU's
// arrival count, and its hello slot (the peers' hello slots are the peers' own copies: each rank zeroes its own). The
// barrier is `hello >= gen` on a launch number that only ever grows, so a replay whose first launch reads the previous
// replay's 40 never waits at all -- which is exactly how the multi-replay drift was measured (FINDINGS 12.45.4): the
// arithmetic was fine, the ORDERING of the ranks was what the host's old inter-launch spacing had been providing.
// Reset once per replay, on the stream the launches are captured on, and every replay starts where the first one did.
// (13.ar.108) the launch state a shared module carries is per layer. `gen` is the launch number and `g.arrive` counts
// the SMs done with their resets over all launches of THIS slot -- core.cuh waits on `arrive - gen * gridDim.x`, so
// the two must advance together or the wait is skipped. Point both at `slot`'s copy: a layer that builds its module
// uses slot 0 exactly as before, and a layer sharing it uses its own, so each advances once a step.
static const char *static_set_slot(int r, unsigned slot) {
#ifdef STATIC_NO_START_BARRIER
  if (slot >= STATIC_SHARE_SLOTS) return "set_slot: slot out of range";
  std::vector<static_host::GpuState> &sl = static_host::gpu_slot();
  if (r < 0 || (size_t)r >= sl.size()) return "set_slot: no such GPU";
  static_host::GpuState &s = sl[(size_t)r];
  s.g.gen_sm = s.gen_sm_all + (size_t)slot * static_mk::NSM;
#ifdef STATIC_RESET_IN_KERNEL
  s.g.gen_ptr = s.gen_ptr_all + slot;
  s.g.arrive = s.arrive_all + slot;
#endif
  return nullptr;
#else
  (void)r; (void)slot;
  return "set_slot needs the multi-CTA serving build (-DSTATIC_NO_START_BARRIER)";
#endif
}

static const char *static_reset_gen(cudaStream_t stream) {
#ifdef STATIC_RESET_IN_KERNEL
  if (g_st.size() != 1) return "reset_gen: one GPU in this process (a layer built for one GPU, or init_rank_func)";
  static_host::GpuState &s = static_host::gpu_state(0);
  ST_CK(cudaSetDevice(g_dev0));
  // (13.ar.108) every slot: with a shared module one slot belongs to each layer of the kind, and a replay that
  // reset one of them alone would start the others from the previous replay's count.
  ST_CK(cudaMemsetAsync(s.g.gen_ptr, 0, sizeof(unsigned) * STATIC_SHARE_SLOTS, stream));
  ST_CK(cudaMemsetAsync(s.g.arrive, 0, sizeof(unsigned) * STATIC_SHARE_SLOTS, stream));
  ST_CK(cudaMemsetAsync(reinterpret_cast<unsigned char *>(s.g.rv) + static_mk::EXCHANGE_HELLO, 0,
                        (size_t)static_mk::GPUS * 16, stream));
  return nullptr;
#else
  (void)stream;
  return "reset_gen needs the serving build (-DSTATIC_RESET_IN_KERNEL)";
#endif
}

// (13.ar.21) zero the per-SM launch number only. The measured alternation follows the parity of this counter
// (13.ar.19/20: even replays 2888-2934 us, odd 3640-3668), so a step that starts every replay from the same number
// starts every replay on the same side of it. This does NOT touch the arrival count or the hello slots the documented
// deadlock came from (FINDINGS 12.59): with STATIC_NO_START_BARRIER there is no cross-rank hello wait to break.
static const char *static_zero_gen_sm(cudaStream_t stream, unsigned value) {
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  return "MoE ready-send forbids generation pin/reset";
#endif
#ifdef STATIC_RESET_IN_KERNEL
  if (g_st.size() != 1) return "zero_gen_sm: one GPU in this process (a layer built for one GPU, or init_rank_func)";
  static_host::GpuState &s = static_host::gpu_state(0);
  ST_CK(cudaSetDevice(g_dev0));
  // one unsigned a SM: the launch after this one reads value + 1. The source must outlive the copy -- this is an
  // async H2D on the caller's stream, and a local buffer dies before the copy runs (that mistake made the fill take
  // whatever was on the freed stack, so the pin silently did nothing).
  static std::vector<unsigned> src;
  size_t const n = (size_t)static_mk::NSM * STATIC_SHARE_SLOTS;
  if (src.size() != n) src.assign(n, 0u);
  src.assign(n, value);
  ST_CK(cudaMemcpyAsync(s.g.gen_sm, src.data(), src.size() * sizeof(unsigned), cudaMemcpyHostToDevice, stream));
  return nullptr;
#else
  (void)stream; (void)value;
  return "zero_gen_sm needs the serving build (-DSTATIC_RESET_IN_KERNEL)";
#endif
}

// (13.ar.20) the launch number of GPU 0's layer (SM 0's): read after a replay, it says how many launches the replay
// advanced `gen` by, which decides the parity the double-buffered state is indexed with. A whole-step graph is one
// cudaGraphLaunch, so this is the only observation of the replay counter there is.
static const char *static_read_gen(unsigned *out) {
#ifdef STATIC_RESET_IN_KERNEL
  if (g_st.size() != 1) return "read_gen: one GPU in this process (a layer built for one GPU, or init_rank_func)";
  static_host::GpuState &s = static_host::gpu_state(0);
  ST_CK(cudaSetDevice(g_dev0));
  // STATIC_NO_START_BARRIER keeps the launch number per SM (core.cuh: gen_sm), and that is the one that decides
  // dbuf_par in that build; gen_ptr is only the pre-barrier counter and reads 0 here.
  ST_CK(cudaMemcpy(out, s.g.gen_sm, sizeof(unsigned), cudaMemcpyDeviceToHost));
  return nullptr;
#else
  (void)out;
  return "read_gen needs the serving build (-DSTATIC_RESET_IN_KERNEL)";
#endif
}

// per GPU the time between the last launch's two events, in microseconds (after static_wait)
static cudaError_t static_elapsed(std::vector<float> &us) {
  us.assign(g_st.size(), 0.f);
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    float ms = 0.f;
    cudaError_t const e = cudaEventElapsedTime(&ms, g_st[g].start, g_st[g].end);
    if (e != cudaSuccess) return e;
    us[g] = ms * 1000.f;
  }
  return cudaSuccess;
}

// wait for every GPU's end event
static cudaError_t static_wait() {
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    cudaError_t const e = cudaEventSynchronize(g_st[g].end);
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

// whether every GPU's end event has passed (no wait)
static cudaError_t static_done(bool *done) {
  *done = true;
  for (size_t g = 0; g < g_st.size(); g++) {
    ST_CK(cudaSetDevice(g_dev0 + (int)g));
    cudaError_t const e = cudaEventQuery(g_st[g].end);
    if (e == cudaErrorNotReady) {
      *done = false;
    } else if (e != cudaSuccess) {
      return e;
    }
  }
  return cudaSuccess;
}

// GPU g's instrumentation buffer `name` (the kernel's: host.cuh static_host_buffer; the timing build's "task_times"), copied
// on a non-blocking stream (readable while a launch has not finished)
static cudaError_t static_read(int g, std::string const &name, std::vector<char> &out) {
  void const *p = nullptr;
  size_t bytes = 0;
  if (name == "task_times" && STATIC_PROFILE) {
    p = g_st[g].times;
    bytes = static_times_count * sizeof(unsigned long long);
  } else {
    static_host_buffer(g, name, p, bytes);
  }
  if (!p) return cudaErrorInvalidValue;
  out.resize(bytes);
  ST_CK(cudaSetDevice(g_dev0 + g));
  cudaStream_t nb;
  cudaError_t e = cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);
  if (e != cudaSuccess) return e;
  e = cudaMemcpyAsync(out.data(), p, bytes, cudaMemcpyDeviceToHost, nb);
  if (e == cudaSuccess) e = cudaStreamSynchronize(nb);
  cudaStreamDestroy(nb);
  return e;
}

static void static_finalize(int slot = 0) {
  static_host_finalize(g_ctx, slot);
  if (static_host::static_host_has_live_slots()) return;   // other layer slots of a shared module remain
  for (size_t g = 0; g < g_st.size(); g++) {
    StaticGpu &s = g_st[g];
    cudaSetDevice(g_dev0 + (int)g);
    if (s.tasks) cudaFree(s.tasks);
    if (s.times) cudaFree(s.times);
    cudaEventDestroy(s.start);
    cudaEventDestroy(s.end);
    cudaStreamDestroy(s.stream);
  }
  g_st.clear();
}

// ---- Python binding: module __mirage_static_launcher ----
static PyObject *py_init(PyObject *self, PyObject *args) {
  PyObject *py_names, *py_ptrs;
  if (!PyArg_ParseTuple(args, "OO", &py_names, &py_ptrs)) return NULL;
  if (!PyList_Check(py_names) || !PyList_Check(py_ptrs) || PyList_Size(py_names) != PyList_Size(py_ptrs)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: one list per GPU");
    return NULL;
  }
  std::vector<std::map<std::string, void *>> tensors(PyList_Size(py_names));
  for (Py_ssize_t g = 0; g < PyList_Size(py_names); g++) {
    PyObject *nl = PyList_GetItem(py_names, g), *pl = PyList_GetItem(py_ptrs, g);
    if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
      PyErr_SetString(PyExc_TypeError, "bad tensor lists");
      return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_Size(nl); i++) {
      const char *s = PyUnicode_AsUTF8(PyList_GetItem(nl, i));
      if (!s) return NULL;
      tensors[g][s] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
    }
  }
  if (PyErr_Occurred()) return NULL;
  static_init(tensors);
  Py_RETURN_NONE;
}
static PyObject *py_init_rank(PyObject *self, PyObject *args) {
  int rank;
  PyObject *nl, *pl;
  unsigned long long mc, rv;
  PyObject *pv = NULL;
  if (!PyArg_ParseTuple(args, "iOOKK|O", &rank, &nl, &pl, &mc, &rv, &pv)) return NULL;
  std::vector<unsigned char *> peers;
  if (pv != NULL && pv != Py_None) {
    if (!PyList_Check(pv)) {
      PyErr_SetString(PyExc_TypeError, "peers: a list of every rank's exchange region address");
      return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_Size(pv); i++)
      peers.push_back(reinterpret_cast<unsigned char *>(PyLong_AsUnsignedLongLong(PyList_GetItem(pv, i))));
  }
  if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: this GPU's lists");
    return NULL;
  }
  std::map<std::string, void *> tensors;
  for (Py_ssize_t i = 0; i < PyList_Size(nl); i++) {
    const char *s = PyUnicode_AsUTF8(PyList_GetItem(nl, i));
    if (!s) return NULL;
    tensors[s] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
  }
  if (PyErr_Occurred()) return NULL;
  static_host::host_set_active_slot(0);
  static_init_rank(rank, tensors, reinterpret_cast<unsigned char *>(mc), reinterpret_cast<unsigned char *>(rv), peers);
  Py_RETURN_NONE;
}
static PyObject *py_init_rank_slot(PyObject *self, PyObject *args) {
  int slot, rank;
  PyObject *nl, *pl;
  unsigned long long mc, rv;
  PyObject *pv = NULL;
  if (!PyArg_ParseTuple(args, "iiOOKK|O", &slot, &rank, &nl, &pl, &mc, &rv, &pv)) return NULL;
  std::vector<unsigned char *> peers;
  if (pv != NULL && pv != Py_None) {
    if (!PyList_Check(pv)) {
      PyErr_SetString(PyExc_TypeError, "peers: a list of every rank's exchange region address");
      return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_Size(pv); i++)
      peers.push_back(reinterpret_cast<unsigned char *>(PyLong_AsUnsignedLongLong(PyList_GetItem(pv, i))));
  }
  if (!PyList_Check(nl) || !PyList_Check(pl) || PyList_Size(nl) != PyList_Size(pl)) {
    PyErr_SetString(PyExc_TypeError, "names / pointers: this GPU's lists");
    return NULL;
  }
  std::map<std::string, void *> tensors;
  for (Py_ssize_t i = 0; i < PyList_Size(nl); i++) {
    const char *s = PyUnicode_AsUTF8(PyList_GetItem(nl, i));
    if (!s) return NULL;
    tensors[s] = PyLong_AsVoidPtr(PyList_GetItem(pl, i));
  }
  if (PyErr_Occurred()) return NULL;
  static_init_rank_slot(slot, rank, tensors, reinterpret_cast<unsigned char *>(mc), reinterpret_cast<unsigned char *>(rv), peers);
  Py_RETURN_NONE;
}
static PyObject *py_launch(PyObject *self, PyObject *args) {
  unsigned long long flush_bytes = 0;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "|Ki", &flush_bytes, &slot)) return NULL;
  static_launch((size_t)flush_bytes, slot);
  Py_RETURN_NONE;
}
static PyObject *py_elapsed(PyObject *self, PyObject *args) {
  std::vector<float> us;
  cudaError_t const err = static_elapsed(us);
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "event times not readable: %s", cudaGetErrorString(err)); return NULL; }
  PyObject *out = PyList_New((Py_ssize_t)us.size());
  for (size_t g = 0; g < us.size(); g++) PyList_SetItem(out, (Py_ssize_t)g, PyFloat_FromDouble(us[g]));
  return out;
}
static PyObject *py_set_device(PyObject *self, PyObject *args) {
  int d;
  if (!PyArg_ParseTuple(args, "i", &d)) return NULL;
  if (!g_st.empty()) { PyErr_SetString(PyExc_RuntimeError, "set_device before init"); return NULL; }
  g_dev0 = d;
  Py_RETURN_NONE;
}
static PyObject *py_get_binding(PyObject *self, PyObject *args) {
  const char *name;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "s|i", &name, &slot)) return NULL;
  if (g_st.size() != 1) { PyErr_SetString(PyExc_RuntimeError, "get_binding: a layer built for one GPU"); return NULL; }
  static_host::host_set_active_slot(slot);
  unsigned long long p = static_host_get_binding(0, name);
  return PyLong_FromUnsignedLongLong(p);
}
static PyObject *py_rebind(PyObject *self, PyObject *args) {
  const char *name;
  unsigned long long ptr;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "sK|i", &name, &ptr, &slot)) return NULL;
  if (g_st.size() != 1) { PyErr_SetString(PyExc_RuntimeError, "rebind: a layer built for one GPU"); return NULL; }
  static_host::host_set_active_slot(slot);
  ST_CK(cudaSetDevice(g_dev0));
  if (!static_host_rebind(0, name, reinterpret_cast<void *>(ptr))) {
    PyErr_Format(PyExc_KeyError, "rebind: no buffer slot or tensor map reads graph tensor %s", name);
    return NULL;
  }
  static_maps_dirty();
  Py_RETURN_NONE;
}
static PyObject *py_reset_state(PyObject *self, PyObject *args) {
  (void)self;
  int gpu = 0, slot = 0;
  unsigned long long stream;
  if (!PyArg_ParseTuple(args, "iK|i", &gpu, &stream, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  static_host_reset_state(gpu, reinterpret_cast<cudaStream_t>(stream), 0);
  Py_RETURN_NONE;
}
static PyObject *py_reset_state_mode(PyObject *self, PyObject *args) {
  (void)self;
  int gpu = 0, mode = 0, slot = 0;
  unsigned long long stream;
  if (!PyArg_ParseTuple(args, "iKi|i", &gpu, &stream, &mode, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  static_host_reset_state(gpu, reinterpret_cast<cudaStream_t>(stream), mode);
  Py_RETURN_NONE;
}
static PyObject *py_reset_export(PyObject *self, PyObject *args) {
  (void)self;
  int gpu = 0, mode = 0, slot = 0;
  if (!PyArg_ParseTuple(args, "i|ii", &gpu, &mode, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  std::vector<static_host::ResetEntry> e;
  static_host_collect_resets(gpu, e, mode);
  return PyBytes_FromStringAndSize((char const *)e.data(), (Py_ssize_t)(sizeof(static_host::ResetEntry) * e.size()));
}
static PyObject *py_reset_share(PyObject *self, PyObject *args) {
  (void)self;
  int gpu = 0, slot = 0;
  Py_buffer buf;
  if (!PyArg_ParseTuple(args, "iy*|i", &gpu, &buf, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  static_host_reset_share(gpu, buf.buf, (size_t)buf.len);
  PyBuffer_Release(&buf);
  Py_RETURN_NONE;
}
static PyObject *py_reset_fire(PyObject *self, PyObject *args) {
  (void)self;
  int gpu = 0, slot = 0;
  unsigned long long stream;
  if (!PyArg_ParseTuple(args, "iK|i", &gpu, &stream, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  if (const char *e = static_host_ready_stream(gpu, reinterpret_cast<cudaStream_t>(stream))) {
    PyErr_SetString(PyExc_RuntimeError, e); return NULL;
  }
#endif
  static_host_reset_fire(gpu, reinterpret_cast<cudaStream_t>(stream));
  Py_RETURN_NONE;
}
static PyObject *py_launch_stream(PyObject *self, PyObject *args) {
  unsigned long long stream;
  int pdl;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "Kp|i", &stream, &pdl, &slot)) return NULL;
  const char *err = static_launch_stream(reinterpret_cast<cudaStream_t>(stream), pdl != 0, slot);
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_reset_gen(PyObject *self, PyObject *args) {
  unsigned long long stream;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "K|i", &stream, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  const char *err = static_reset_gen(reinterpret_cast<cudaStream_t>(stream));
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_zero_gen_sm(PyObject *self, PyObject *args) {
  unsigned long long stream;
  unsigned value = 0;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "K|Ii", &stream, &value, &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  const char *err = static_zero_gen_sm(reinterpret_cast<cudaStream_t>(stream), value);
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_set_slot(PyObject *self, PyObject *args) {
  (void)self;
  int r = 0, hs = 0;
  unsigned slot = 0;
  if (!PyArg_ParseTuple(args, "iI|i", &r, &slot, &hs)) return NULL;
  static_host::host_set_active_slot(hs);
  const char *err = static_set_slot(r, slot);
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_read_gen(PyObject *self, PyObject *args) {
  (void)self;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "|i", &slot)) return NULL;
  static_host::host_set_active_slot(slot);
  unsigned v = 0;
  const char *err = static_read_gen(&v);
  if (err) { PyErr_SetString(PyExc_RuntimeError, err); return NULL; }
  return PyLong_FromUnsignedLong(v);
}
static PyObject *py_wait(PyObject *self, PyObject *args) {
  cudaError_t err;
  Py_BEGIN_ALLOW_THREADS
  err = static_wait();
  Py_END_ALLOW_THREADS
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "layer kernel failed: %s", cudaGetErrorString(err)); return NULL; }
  Py_RETURN_NONE;
}
static PyObject *py_done(PyObject *self, PyObject *args) {
  bool done = false;
  cudaError_t const err = static_done(&done);
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "layer kernel failed: %s", cudaGetErrorString(err)); return NULL; }
  return PyBool_FromLong(done);
}
static PyObject *py_read(PyObject *self, PyObject *args) {
  int g;
  const char *name;
  int slot = 0;
  if (!PyArg_ParseTuple(args, "is|i", &g, &name, &slot)) return NULL;
  if (g < 0 || g >= (int)g_st.size()) { PyErr_Format(PyExc_IndexError, "GPU %d: the layer runs on %zu", g, g_st.size()); return NULL; }
  static_host::host_set_active_slot(slot);
  std::vector<char> h;
  cudaError_t const err = static_read(g, name, h);
  if (err == cudaErrorInvalidValue) { PyErr_Format(PyExc_KeyError, "no instrumentation buffer %s", name); return NULL; }
  if (err != cudaSuccess) { PyErr_Format(PyExc_RuntimeError, "%s of GPU %d not readable: %s", name, g, cudaGetErrorString(err)); return NULL; }
  return PyBytes_FromStringAndSize(h.data(), (Py_ssize_t)h.size());
}
// the sizes a test harness needs to read the instrumentation buffers (config.cuh, and the timing build's per-entry slots)
static PyObject *py_layout(PyObject *self, PyObject *args) {
  using namespace static_mk;
#ifdef STATIC_RESET_IN_KERNEL
  PyObject *const serving = Py_True;
#else
  PyObject *const serving = Py_False;
#endif
  return Py_BuildValue("{s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:O,s:i,s:i,s:i,s:O}",
                       "num_gpus", static_mk::GPUS, "num_sms", static_mk::NSM,
                       "counter_lines", NODE_COUNTER_LINES, "counters_per_line", NCNT / NODE_COUNTER_LINES,
                       "num_stamps", NSTAMP, "stamp_start", STAMP_START, "stamp_task0", STAMP_TASK0, "stamp_task1", STAMP_TASK1,
                       "stamp_end", STAMP_END, "profile", STATIC_PROFILE ? Py_True : Py_False,
                       "max_tasks", (int)(@MAX_TASKS@), "time_slots", @SLOTS@, "warps", @WARPS@, "serving", serving);
}
static PyObject *py_finalize(PyObject *self, PyObject *args) {
  int slot = 0;
  if (!PyArg_ParseTuple(args, "|i", &slot)) return NULL;
  static_finalize(slot);
  Py_RETURN_NONE;
}
static PyMethodDef StaticMethods[] = {
  {"init_func", py_init, METH_VARARGS, "the graph's tensors of every GPU (names, pointers): the buffers and maps"},
  {"init_rank_func", py_init_rank, METH_VARARGS,
   "(rank, names, pointers, multicast address, local address[, every rank's address]): one GPU of the layer in a process of its own, the exchange region the caller's"},
  {"init_rank_slot_func", py_init_rank_slot, METH_VARARGS,
   "(slot, rank, names, pointers, multicast address, local address[, every rank's address]): one more layer's host context in this module (DSV41_SHARE_MODULES)"},
  {"launch_func", py_launch, METH_VARARGS, "one launch on every GPU ([flush bytes]: serving mode, L2 emptied on the stream first)"},
  {"elapsed_func", py_elapsed, METH_NOARGS, "per GPU the microseconds between the events around the last launch's kernel"},
  {"set_device_func", py_set_device, METH_VARARGS, "(device): the CUDA device of GPU 0, before init_func"},
  {"launch_stream_func", py_launch_stream, METH_VARARGS, "(stream, pdl): one launch on the caller's stream (one GPU, serving build)"},
  {"reset_state_mode_func", py_reset_state_mode, METH_VARARGS, "(gpu, stream, mode): reset_state with mode 2 = skip the exchange region"},
  {"reset_export_func", py_reset_export, METH_VARARGS, "(gpu[, mode]) -> bytes: this module s reset entries (ResetEntry x n)"},
  {"reset_share_func", py_reset_share, METH_VARARGS, "(gpu, blob): make blob this module s shared reset list"},
  {"reset_fire_func", py_reset_fire, METH_VARARGS, "(gpu, stream): launch the shared list s fill kernel once"},
  {"reset_state_func", py_reset_state, METH_VARARGS,
   "(gpu, stream): queue this layer s per-step reset -- every buffer the host-reset build resets before each launch "
   "(counters, exchange generations, 0xFF slots) -- once on the caller's stream (a decode step: one reset, then the "
   "whole step s launches ordered behind it; FINDINGS 13.ar.248)"},
  {"reset_gen_func", py_reset_gen, METH_VARARGS,
   "(stream): zero the launch number, the arrival count and this GPU's hello slot, on the caller's stream (a whole-step "
   "CUDA graph: inside the capture, so every replay starts where the first launch of the first replay did)"},
  {"zero_gen_sm_func", py_zero_gen_sm, METH_VARARGS,
   "(stream): zero the per-SM launch number on the caller's stream, so every replay starts on the same parity"},
  {"set_slot_func", py_set_slot, METH_VARARGS,
   "(gpu, slot): point GPU gpu's launch number and arrival count at slot's copy (DSV41_SHARE_MODULES: one slot a layer, "
   "so a shared module's counters advance once a step per layer as they did when each layer owned a module)"},
  {"read_gen_func", py_read_gen, METH_VARARGS,
   "the launch number GPU 0's layer has reached: after a replay, how many launches that replay advanced it by"},
  {"rebind_func", py_rebind, METH_VARARGS, "(name, pointer): graph tensor name read at that address from the next launch on (one GPU)"},
  {"get_binding_func", py_get_binding, METH_VARARGS, "(name) -> the address the kernel's slot holds"},
  {"wait_func", py_wait, METH_NOARGS, "wait for every GPU"},
  {"done_func", py_done, METH_NOARGS, "whether every GPU has finished the last launch (no wait)"},
  {"read_func", py_read, METH_VARARGS, "(gpu, name): an instrumentation buffer's bytes (also while a launch has not finished)"},
  {"layout_func", py_layout, METH_NOARGS, "the sizes of the instrumentation buffers"},
  {"finalize_func", py_finalize, METH_VARARGS, "free everything"},
  {NULL, NULL, 0, NULL}};
static struct PyModuleDef StaticModuleDef = {PyModuleDef_HEAD_INIT, "__mirage_static_launcher", NULL, -1, StaticMethods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit___mirage_static_launcher(void) { return PyModule_Create(&StaticModuleDef); }
"""


class StaticKernel:
    """The built layer, driving len(schedule_paths) GPUs from this process: launch, wait, and the kernel's instrumentation buffers
    for a test harness (static_harness.Harness: L2 emptied, timeout, spans, task times)."""

    def __init__(self, module, num_gpus: int, cu_path: str, so_path: str, slot: int = 0):
        self.module = module
        self.num_gpus = num_gpus
        self.cu_path = cu_path
        self.so_path = so_path
        self.slot = int(slot)   # (DSV41_SHARE_MODULES v2) this layer's host context in a shared module
        self._finalized = False

    def with_slot(self, slot: int, gpu_tensors, device: int, rank: int, exchange):
        """(DSV41_SHARE_MODULES v2) one more layer of this module's kind: initialise its own host context (G, Maps,
        buffers, resets, counters, exchange region) under `slot`, sharing the compiled code and task table. Returns a
        StaticKernel view for the new slot; bit-exact with a module of its own."""
        assert rank is not None and len(gpu_tensors) == 1 and exchange is not None
        names = list(gpu_tensors[0].keys())
        pointers = [t.data_ptr() for t in gpu_tensors[0].values()]
        self.module.init_rank_slot_func(int(slot), int(rank), names, pointers, int(exchange[0]), int(exchange[1]),
                                        [int(x) for x in exchange[2]] if len(exchange) > 2 else None)
        return StaticKernel(self.module, 1, self.cu_path, self.so_path, slot)

    def launch(self, flush_bytes: int = 0):
        """One launch on every GPU: per GPU the resets, then (every GPU's resets done) the kernel. Serving mode (layout()
        "serving": built with -DSTATIC_RESET_IN_KERNEL): the kernel resets its own buffers, no host step or wait; flush_bytes > 0:
        L2 emptied on each GPU's stream first, then the GPUs lined up (more than one), then the kernel."""
        self.module.launch_func(int(flush_bytes), int(self.slot))

    def elapsed_us(self) -> List[float]:
        """Per GPU the microseconds between the events right before and after the last launch's kernel (after wait). In serving
        mode with flush_bytes > 0 the launch is queued while the flush runs, so this is the kernel as a server sees it."""
        return self.module.elapsed_func()

    def get_binding(self, name: str) -> int:
        """The address this layer's compiled kernel holds for graph tensor `name` right now (~0 if none).
        A CUDA graph replays the binding its capture saw, so this is how to tell which tensor the
        device actually reads."""
        return int(self.module.get_binding_func(name, int(self.slot)))

    def rebind(self, name: str, ptr: int):
        """Graph tensor `name` (read by pointer or through a tensor map) at device address ptr from the next launch on (one GPU):
        a layer inside another framework's step reads the framework's own buffers, no copy. A CUDA graph captures the address
        bound at its capture."""
        self.module.rebind_func(name, int(ptr), int(self.slot))

    def launch_stream(self, stream: int, pdl: bool = True):
        """One launch on the caller's CUDA stream (torch.cuda.current_stream().cuda_stream), capturable in a CUDA graph: a layer
        built for one GPU with -DSTATIC_RESET_IN_KERNEL, inside another framework's step; pdl: a programmatic launch."""
        self.module.launch_stream_func(int(stream), bool(pdl), int(self.slot))

    def reset_gen(self, stream: int):
        """Zero the launch number, this GPU's arrival count and its hello slot, on the caller's stream (captured in a
        whole-step CUDA graph: the start barrier is `hello >= gen` on a counter that only grows, so without this the
        second replay of a graph does not wait for its peers at all -- FINDINGS 12.45.4)."""
        self.module.reset_gen_func(int(stream), int(self.slot))

    def reset_state(self, stream: int):
        """(rebuild 2026-12-10) Queue this layer s per-step reset on the caller s stream: every buffer the host-reset
        build resets before each launch (the node counters, the exchange generations, the 0xFF-prefilled slots).
        The serving build s kernel_begin does not reset them (13.ar.242), so without this a decode step recomputes
        the previous one; with it the step s launches are ordered behind a single reset."""
        self.module.reset_state_func(0, int(stream), int(self.slot))

    def reset_export(self, mode: int = 0) -> bytes:
        """(rebuild 2026-12-10) this module s reset entries as bytes (12-16 B records): the harness concatenates every
        layer s and hands the blob to one module, so a step s reset is ONE launch (13.ar.251)."""
        return self.module.reset_export_func(0, int(mode), int(self.slot))

    def reset_share(self, blob: bytes):
        """Make `blob` this module s shared reset list (the fill kernel fired once a step)."""
        self.module.reset_share_func(0, blob, int(self.slot))

    def reset_fire(self, stream: int):
        """Launch the shared reset list s fill kernel once on the caller s stream."""
        self.module.reset_fire_func(0, int(stream), int(self.slot))

    def reset_state_mode(self, stream: int, mode: int = 0):
        """reset_state with a mode: 2 skips the exchange region (only the counters and the 0xFF slots)."""
        self.module.reset_state_mode_func(0, int(stream), int(mode), int(self.slot))

    def zero_gen_sm(self, stream: int, value: int = 0):
        """Set the per-SM launch number to `value` on the caller's stream (13.ar.21). The launch after this one reads
        `value + 1`, so value = 1 makes it 2: the even side, measured 760 us faster a replay than the odd side."""
        self.module.zero_gen_sm_func(int(stream), int(value), int(self.slot))

    def set_slot(self, slot: int, gpu: int = 0):
        """(13.ar.108) Point this GPU's launch number and arrival count at `slot`'s copy. One slot a layer of a shared
        module: each then advances once a step, as it did when the layer had a module of its own."""
        self.module.set_slot_func(int(gpu), int(slot), int(self.slot))

    def read_gen(self) -> int:
        """The launch number this GPU's layer has reached (after a replay: how many launches it advanced)."""
        return int(self.module.read_gen_func(int(self.slot)))

    def wait(self):
        """Wait for every GPU; RuntimeError if a kernel failed."""
        self.module.wait_func()

    def done(self) -> bool:
        """Whether every GPU has finished the last launch (no wait); RuntimeError if a kernel failed."""
        return self.module.done_func()

    def read(self, gpu: int, name: str) -> bytes:
        """GPU gpu's instrumentation buffer `name` (layout() gives the sizes), also while a launch has not finished:
        "counters"       uint32 [counter_lines][counters_per_line], the nodes' task counters
        "stamps"         int64 [num_sms][num_stamps], globaltimer ns per SM (stamp_start, stamp_task0, stamp_task1, stamp_end)
        "start_barrier"  int64 [1], globaltimer ns of the last SM past the start barrier
        "task_times"     timing build: uint64 [num_sms][max_tasks][time_slots] per list entry: start, each warp's end, 2 stage
                         stamps"""
        return self.module.read_func(int(gpu), name, int(self.slot))

    def layout(self) -> dict:
        """The sizes of the instrumentation buffers (read)."""
        return self.module.layout_func()

    def finalize(self):
        if not self._finalized:
            self.module.finalize_func(int(self.slot))
            self._finalized = True


@lru_cache(maxsize=None)
def _flashmla_source_id(root: str) -> str:
    """Fingerprint the vendored headers once per build process."""
    from pathlib import Path
    source = Path(root)
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*")):
        if path.suffix not in (".h", ".hpp", ".cuh", ".inl") or not path.is_file():
            continue
        digest.update(str(path.relative_to(source)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def compile_command(cu_path: str, so_path: str, extra_flags: Optional[List[str]] = None) -> List[str]:
    """-O3 -std=c++17, the GPU's own arch, -lcuda, plus what a Python extension
    needs (-shared, -fPIC, the Python headers)."""
    import torch
    from ..kernel import get_key_paths
    _, include_path, _ = get_key_paths()
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"{major}{minor}a" if major >= 9 else f"{major}{minor}"
    scheme = sysconfig.get_default_scheme() if hasattr(sysconfig, "get_default_scheme") else sysconfig._get_default_scheme()
    if scheme == "posix_local":
        scheme = "posix_prefix"
    python_include = sysconfig.get_paths(scheme=scheme)["include"]
    flashmla = os.environ.get("DSV41_SA_FLASHMLA_FUSED", "0") == "1"
    flags = list(extra_flags or [])
    if flashmla:
        root = os.path.abspath(os.path.join(include_path, "..", "third_party", "FlashMLA", "csrc"))
        if not os.path.isfile(os.path.join(root, "cuda_kernels", "sm100", "decode", "sparse", "head64", "kernel.cuh")):
            raise FileNotFoundError(f"fused FlashMLA source missing: {root}")
        flags += [f"-DDSV41_FLASHMLA_SOURCE_ID={_flashmla_source_id(root)}",
                  "-DDSV41_SA_FLASHMLA_FUSED", "-DFLASH_MLA_IS_BUILD_ON_CUDA",
                  "--expt-relaxed-constexpr", "--expt-extended-lambda", f"-I{root}",
                  f"-I{root}/3rdparty/cutlass/include", f"-I{root}/3rdparty/kerutils/include"]
    argv = ([shutil.which("nvcc"), "-O3", "-std=c++20" if flashmla else "-std=c++17", "-gencode",
             f"arch=compute_{arch},code=sm_{arch}",
             f"-I{include_path}", f"-I{python_include}",
             "-shared", "-Xcompiler=-fPIC", "-lcuda", cu_path, "-o", so_path]
            + flags)
    # (13.ar.480) the compile-time contract lives in `flags`, which nothing recorded: a
    # regenerated layer.cu could not be recompiled elsewhere (sizes, arch suffix, serving
    # mode, sparse_attn grid each surfaced only as the next static_assert). Write it out.
    try:
        with open(cu_path + ".argv", "w") as f:
            f.write("\n".join(str(a) for a in argv) + "\n")
    except OSError:
        pass
    return argv


# ---- deferred builds --------------------------------------------------------------------------------
# A fused chain is N layers whose layer.cu differs only in the plan tables (the kernel body is identical),
# so each one costs its own ~9.7 s nvcc while the host sits idle. With defer=True the .cu is written and
# the nvcc is queued on a pool; finish_static() waits for it and does the importlib load. The load has to
# stay on the calling thread: it is what touches CUDA and the caller's exchange region.
_BUILD_POOL = None


def _pool():
    """the build pool: MIRAGE_STATIC_JOBS workers (default 16). Created once per process."""
    global _BUILD_POOL
    if _BUILD_POOL is None:
        import concurrent.futures as _cf
        n = int(os.environ.get("MIRAGE_STATIC_JOBS", "16"))
        _BUILD_POOL = _cf.ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="mirage-nvcc")
    return _BUILD_POOL


class DeferredStatic:
    """A layer whose layer.cu is on disk and whose nvcc is queued: finish_static(this) waits and loads it.
    Everything the load needs is captured here, because the caller's build scope is gone by then."""
    __slots__ = ("cu_path", "so_path", "gpu_tensors", "device", "rank", "exchange", "num_gpus", "future")

    def __init__(self, cu_path, so_path, gpu_tensors, device, rank, exchange, num_gpus, future):
        self.cu_path, self.so_path, self.gpu_tensors = cu_path, so_path, gpu_tensors
        self.device, self.rank, self.exchange = device, rank, exchange
        self.num_gpus, self.future = num_gpus, future

    def __repr__(self):
        return "DeferredStatic(%s)" % os.path.basename(os.path.dirname(self.so_path))


def _build_so(cu_path, so_path, command, extra_flags):
    """the nvcc + build-cache step, safe on a worker thread (no CUDA, no caller state)"""
    cache = os.environ.get("MIRAGE_STATIC_BUILD_CACHE")
    if cache:
        import fcntl
        os.makedirs(cache, exist_ok=True)
        with open(cu_path, "rb") as f:
            h = hashlib.md5(f.read())
        h.update(" ".join(command[1:5] + list(extra_flags or [])).encode())   # -O3 .. the arch, the flags
        h.update(code_tag().encode())
        for arg in command:
            if arg.startswith("-DDSV41_FLASHMLA_SOURCE_ID="):
                h.update(arg.encode())
        cached = os.path.join(cache, h.hexdigest() + sysconfig.get_config_var("EXT_SUFFIX"))
        with open(cached + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)   # another process building the same layer: wait for it
            if not os.path.exists(cached):
                print("building the layer:", " ".join(command), flush=True)
                subprocess.check_call(command)
                shutil.copy(so_path, cached + ".tmp")
                os.replace(cached + ".tmp", cached)
            else:
                print("the layer from the build cache: %s" % cached, flush=True)
                shutil.copy(cached, so_path)
    else:
        print("building the layer:", " ".join(command), flush=True)
        subprocess.check_call(command)


def _load_static(cu_path, so_path, gpu_tensors, device, rank, exchange, num_gpus):
    """import the built .so and bind it: the part that must run on the caller's thread."""
    spec = importlib.util.spec_from_file_location("__mirage_static_launcher", so_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = [list(tensors.keys()) for tensors in gpu_tensors]
    pointers = [[t.data_ptr() for t in tensors.values()] for tensors in gpu_tensors]
    module.set_device_func(int(device))
    if rank is None:
        module.init_func(names, pointers)
        return StaticKernel(module, num_gpus, cu_path, so_path)
    module.init_rank_func(int(rank), names[0], pointers[0], int(exchange[0]), int(exchange[1]),
                          [int(p) for p in exchange[2]] if len(exchange) > 2 else None)
    return StaticKernel(module, 1, cu_path, so_path)


def finish_static(d):
    """wait for a deferred build's nvcc, then load it. Returns the StaticKernel compile_static would have."""
    if not isinstance(d, DeferredStatic):
        return d
    d.future.result()          # re-raises a failed nvcc here, on the caller's thread
    return _load_static(d.cu_path, d.so_path, d.gpu_tensors, d.device, d.rank, d.exchange, d.num_gpus)


def finish_all(built):
    """finish_static for every element of a list built with defer=True: waits for every nvcc, then loads."""
    return [finish_static(d) for d in built]


# ---- build-phase accounting (MIRAGE_BUILD_TIMING=1 prints it at exit) --------------------------------
_PHASE = {}


def _phase(name, seconds):
    _PHASE[name] = _PHASE.get(name, 0.0) + seconds


def _report_phases():
    if _PHASE and os.environ.get("MIRAGE_BUILD_TIMING") == "1":
        total = sum(_PHASE.values())
        for k, v in sorted(_PHASE.items(), key=lambda kv: -kv[1]):
            print(f"[build-timing] {k:22s} {v:8.1f} s  {100.0 * v / total:5.1f}%", flush=True)
        print(f"[build-timing] {'TOTAL':22s} {total:8.1f} s", flush=True)


if os.environ.get("MIRAGE_BUILD_TIMING") == "1":
    import atexit as _atexit
    _atexit.register(_report_phases)

def compile_static(pk, schedule_paths: List[str], gpu_tensors: Optional[List[dict]] = None, out_dir: Optional[str] = None,
                   extra_flags: Optional[List[str]] = None, profile: bool = False, device: int = 0, rank: Optional[int] = None,
                   exchange: Optional[tuple] = None, defer: bool = False):
    """  1. read the schedule files; write <out_dir>/layer.cu = generate_code
       2. nvcc it into a Python extension (compile_command) and load it
       3. init_func: every GPU's tensors (gpu_tensors[g] = {name: torch tensor on GPU g}) -> static_init -> static_host_init
    rank: one GPU of a layer built for len(schedule_paths) GPUs, in a process of its own (a serving framework's TP rank):
    gpu_tensors = [this GPU's tensors], exchange = (multicast address, this GPU's address[, every rank's address]) of the
    exchange region the caller allocated over the ranks (2 x the layout's set bytes, zero-filled: exchange_region_bytes), e.g.
    torch symmetric memory (every rank's address: its buffer_ptrs; core.cuh STATIC_AR_TWOSHOT needs them) ->
    init_rank_func -> static_init_rank -> static_host_init_rank
    profile: the timing build (static_harness.Harness.task_times). device: the CUDA device of GPU 0 (GPU g = device + g; a layer
    built for one GPU inside another framework's process: that process's device). MIRAGE_STATIC_BUILD_CACHE (a directory): the
    builds by the md5 of layer.cu, the flags and the kernel templates (code_tag); the same layer.cu (e.g. every KDA layer of a
    model, every rank) is compiled once and copied, and each copy is loaded on its own (its own host state)."""
    num_gpus = len(schedule_paths)
    gpu_tensors = gpu_tensors or [dict(pk._model_tensors)]
    assert len(gpu_tensors) == (1 if rank is not None else num_gpus), "one tensor dict per GPU of this process"
    assert rank is None or (0 <= rank < num_gpus and exchange is not None), "rank: of the layer's GPUs, with the exchange region"
    out_dir = out_dir or os.path.dirname(os.path.abspath(schedule_paths[0]))
    os.makedirs(out_dir, exist_ok=True)

    schedules = []
    for path in schedule_paths:
        with open(path) as f:
            schedules.append(json.load(f))
    cu_path = os.path.join(out_dir, "layer.cu")
    so_path = os.path.join(out_dir, "layer" + sysconfig.get_config_var("EXT_SUFFIX"))
    import time as _t
    _tg = _t.perf_counter()
    _src = generate_code(pk, schedules, profile)
    with open(cu_path, "w") as f:
        f.write(_src)
    _phase("generate_code", _t.perf_counter() - _tg)

    cu_path, so_path = os.path.abspath(cu_path), os.path.abspath(so_path)
    command = compile_command(cu_path, so_path, extra_flags)
    if defer:
        # queue the nvcc and hand back a handle: the caller builds the whole chain, then finish_static()s it
        return DeferredStatic(cu_path, so_path, gpu_tensors, device, rank, exchange, num_gpus,
                              _pool().submit(_build_so, cu_path, so_path, command, extra_flags))
    import time as _t
    _t0 = _t.perf_counter()
    _build_so(cu_path, so_path, command, extra_flags)
    _t1 = _t.perf_counter()
    k = _load_static(cu_path, so_path, gpu_tensors, device, rank, exchange, num_gpus)
    _phase("nvcc", _t1 - _t0)
    _phase("load", _t.perf_counter() - _t1)
    return k
