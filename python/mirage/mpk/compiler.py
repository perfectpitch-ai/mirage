"""Plan -> one schedule file per GPU (schedule_gpu<g>.json), which static_schedule.py turns into layer.cu.

A plan:  {"grids": {graph_idx: grid},                     e.g. {26: (7, 14, 1), 28: (28, 8, 1), 30: (12, 8, 1)}
          "lists": per GPU, per SM, the ordered (graph_idx, grid position) of the SM's tasks}
Nodes not in "grids" keep the grid their layer method gave them. A one_task_per_sm node's task x must be in SM x's list.

compile_plan:
  1. apply_grids     each node in the plan: its grid must be one of candidate_grids; kn_graph.regrid
  2. per GPU:
       gpu_tasks        every grid position of every node (split-over-GPU nodes: only this GPU's part), with its slices (box)
       add_dependencies a task waits for the tasks of other nodes whose output slices overlap its input slices
       lists_of_gpu     the plan's lists as task ids (every task exactly once; one_task_per_sm task x on SM x; the tasks of a
                        concurrent group on different SMs)
       write_schedule   deadlock check; the file: the nodes (grid, params, the grids of their inputs' producers), the tasks
                        ({node, position, deps}), the per-SM lists
"""
import itertools
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import static_schedule

Box = Tuple[Tuple[int, int], ...]        # per tensor dimension, [lo, hi)


@dataclass
class Node:
    graph_idx: int
    name: str                     # the registered task name, e.g. "gemm_tile"
    params: List[int]
    grid: Tuple[int, int, int]
    inputs: list                  # DTensors
    outputs: list
    info: dict                    # what the layer method declared (static_megakernel._add_node): input_maps, changeable_grid_dims,
                                  # rows_split_over_gpus, one_task_per_sm, concurrent_along_axis, ...


def graph_nodes(pk) -> List[Node]:
    """The graph's static-schedule nodes (the ones pk._static_nodes has), in graph order, with their grid and params now."""
    nodes = []
    for graph_idx, info in sorted(pk._static_nodes.items()):
        name, params, grid, num_inputs, num_outputs, tensors = pk.kn_graph.get_task_info(graph_idx)
        assert name == info["name"], f"graph node {graph_idx} is {name}, its record says {info['name']}"
        nodes.append(Node(graph_idx, name, list(params), tuple(grid), tensors[:num_inputs],
                          tensors[num_inputs:num_inputs + num_outputs], info))
    return nodes


def tname(pk, tensor) -> str:
    return pk._tensor_names[tensor.guid]


def dims(tensor) -> List[int]:
    return [tensor.dim(i) for i in range(tensor.num_dims)]


# (11-20) a graph tensor that a node writes through a buffer slot instead of as its output (hc_post_combine's x, the next
# sublayer's input) -> one of that node's outputs: its readers in the same kernel then wait for that node (the DSv4.1 LM head
# behind the last MoE post, moe_demo.head_nodes). Empty unless a graph registers such a tensor
PRODUCER_ALIAS: Dict[int, int] = {}


def producer_of(tensor, nodes: List[Node]) -> Optional[Node]:
    """The node with `tensor` among its outputs (None: a graph input; PRODUCER_ALIAS: the node of the output it stands for)."""
    g = PRODUCER_ALIAS.get(tensor.guid, tensor.guid)
    return next((n for n in nodes if any(t.guid == g for t in n.outputs)), None)


def candidate_grids(node: Node) -> List[Tuple[int, int, int]]:
    """The grids the compiler may give the node: on each changeable grid dim a (unit u, optionally between min and max units per
    task, optionally the length it splits when no tensor map uses it), every size s such that every tensor dimension that axis
    cuts splits into s blocks of a whole number of units; the other axes as they are.
    GEMM, K = 7168, changeable grid dim y with unit 128: 7168 / 128 = 56 units -> y in 1, 2, 4, 7, 8, 14, 28, 56.
    latent_up, K = 3584 = 28 units of 128, 2 to 5 units per task -> y in 7 (4 units), 14 (2 units)."""
    tensors = node.inputs + node.outputs
    per_axis = []
    for axis in range(3):
        if axis not in node.info["changeable_grid_dims"]:
            per_axis.append([node.grid[axis]])
            continue
        spec = node.info["changeable_grid_dims"][axis]
        unit, lo, hi, length = (spec, 1, None, None) if isinstance(spec, int) else (tuple(spec) + (None,))[:4]
        cut = [dims(t)[m[axis]] for t, m in zip(tensors, node.info["input_maps"]) if m[axis] >= 0] or ([length] if length else [])
        if not cut:
            raise ValueError(f"node {node.graph_idx} ({node.name}): grid axis {axis} is changeable but no tensor map uses it")
        units = min(d // unit for d in cut)
        per_axis.append([s for s in range(1, units + 1) if all(d % (s * unit) == 0 for d in cut)
                         and all(lo <= d // (s * unit) and (hi is None or d // (s * unit) <= hi) for d in cut)])
    return list(itertools.product(*per_axis))


def apply_grids(pk, grids: Dict[int, tuple], validate: bool = True) -> List[Node]:
    """Regrid every node the plan gives a grid (kn_graph.regrid, params unchanged); returns the nodes as they are then.

    validate=False keeps each node's own grid without checking it against candidate_grids: a graph that fuses several
    sublayers (FINDINGS 12.49) is built with the grids its sublayers chose, and candidate_grids' derivation assumes one
    sublayer's maps (it refuses e.g. a MoE gemm_fp8_tile that the fused build hands a different y split). Callers that
    synthesize a plan must pass the grids the build already used."""
    for n in graph_nodes(pk):
        if n.graph_idx not in grids:
            continue
        grid = tuple(grids[n.graph_idx])
        if validate and grid not in candidate_grids(n):
            raise ValueError(f"node {n.graph_idx} ({n.name}): grid {grid} is not one of {candidate_grids(n)}")
        pk.kn_graph.regrid(n.graph_idx, grid, n.params)
    return graph_nodes(pk)


def owned_row_blocks(num_blocks: int, gpu: int, num_gpus: int) -> Tuple[int, int]:
    """The blocks [lo, hi) GPU `gpu` computes when num_blocks are split over num_gpus GPUs.
    28 blocks, 8 GPUs: GPU 0 -> [0, 3), GPU 1 -> [3, 7), GPU 2 -> [7, 10), ... (3 or 4 blocks)."""
    return (num_blocks * gpu) // num_gpus, (num_blocks * (gpu + 1)) // num_gpus


def owned_positions(n: "Node", grid_x: int, gpu: int, num_gpus: int) -> Tuple[int, int]:
    """The grid-x positions [lo, hi) GPU `gpu` computes of node n with grid_x positions. A rows_split_over_gpus node is split over the
    GPUs in the blocks of its declared grid (info gpu_split_blocks), whatever its grid now, so that every node split this way gives a
    GPU the same rows: latent_down declared (28, 1, 1); with grid x 56 (64-row tasks) GPU 1 owns blocks 3..6 = positions 6..13,
    the rows sum_quant_send task 3..6 of GPU 1 reads. Other nodes: all positions."""
    if not n.info["rows_split_over_gpus"]:
        return 0, grid_x
    blocks = n.info["gpu_split_blocks"]
    if grid_x % blocks != 0:
        raise ValueError(f"node {n.graph_idx} ({n.name}): grid x {grid_x} is not a multiple of its GPU split blocks {blocks}")
    lo, hi = owned_row_blocks(blocks, gpu, num_gpus)
    return lo * (grid_x // blocks), hi * (grid_x // blocks)


def box(tensor, tensor_map: tuple, grid: tuple, pos: tuple) -> Box:
    """The slice of `tensor` task `pos` touches (MPK's rule): for each grid axis a with tensor_map[a] = d >= 0, dimension d is
    cut in grid[a] equal blocks and the task gets block pos[a]; dimensions no axis cuts are whole.
    Router output [8, 896], map (1, -1, -1), grid (7, 14, 1), task (2, 5): ((0, 8), (256, 384)); grid y cuts nothing, so all
    14 K parts write the same columns (each its own partial sum)."""
    ranges = [(0, d) for d in dims(tensor)]
    for axis, d in enumerate(tensor_map):
        if d >= 0:
            if dims(tensor)[d] % grid[axis] != 0:
                raise ValueError(f"tensor dimension {d} ({dims(tensor)[d]}) does not divide into grid[{axis}] = {grid[axis]} blocks")
            block = dims(tensor)[d] // grid[axis]
            ranges[d] = (pos[axis] * block, (pos[axis] + 1) * block)
    return tuple(ranges)


@dataclass
class Task:
    id: int                       # index in this GPU's task list
    node: int                     # graph_idx
    pos: Tuple[int, int, int]
    reads: List[Tuple[str, Box]]  # (tensor name, slice)
    writes: List[Tuple[str, Box]]
    deps: List[int] = field(default_factory=list)


def gpu_tasks(pk, nodes: List[Node], gpu: int, num_gpus: int) -> List[Task]:
    """Every task GPU `gpu` computes: every grid position of every node (graph order, then position order); for a rows_split_over_gpus
    node only its part of grid x (latent_down grid (28, 8, 1): GPU 0 gets positions (0..2, 0..7, 0); owned_positions); for a
    parts_split_over_gpus node only its part of grid y (hc_mix grid (1, 32, 1): GPU 0 gets y 0..3)."""
    tasks = []
    for n in nodes:
        if n.info.get("ghost"):
            continue   # (DSV41_STATIC_QUANT_IN_COMBINE) a node with no task here: the kernel before wrote its buffer
        lo, hi = owned_positions(n, n.grid[0], gpu, num_gpus)
        # parts_split_over_gpus: grid axis y (the K-part axis of a slots GEMM) is split over the GPUs in blocks of
        # the declared grid's y (owned_row_blocks); every other axis keeps its full range.
        plo, phi = (owned_row_blocks(n.grid[1], gpu, num_gpus)
                    if n.info.get("parts_split_over_gpus") else (0, n.grid[1]))
        tensors = n.inputs + n.outputs
        # Slot-written tensors may differ in shape from the producer's graph output.
        # Runtime waits for the whole producer, so use its full output box here too.
        alias_reads = {}
        for i, t in enumerate(n.inputs):
            source = PRODUCER_ALIAS.get(t.guid)
            producer = producer_of(t, nodes) if source is not None else None
            if producer is not None:
                out = next(out for out in producer.outputs if out.guid == source)
                alias_reads[i] = (tname(pk, out), tuple((0, d) for d in dims(out)))
        grouped_publish = n.info.get("cluster_rank_axes") and in_cluster_pairs(n)
        for pos in itertools.product(*(range(size) for size in n.grid)):
            if not (lo <= pos[0] < hi and plo <= pos[1] < phi):
                continue
            slices = [(tname(pk, t), box(t, m, n.grid, pos)) for t, m in zip(tensors, n.info["input_maps"])]
            for i, read in alias_reads.items():
                slices[i] = read
            task = Task(len(tasks), n.graph_idx, tuple(pos), slices[:len(n.inputs)], slices[len(n.inputs):])
            # Any score CTA can be the final writer. Model every chunk as
            # writing token t's logical topk outputs, so readers depend on ALL
            # chunks despite the unscheduled topk node retaining its identity.
            for out in n.info.get("fused_topk_outputs", ()):
                bounds = tuple((pos[0], pos[0] + 1) if d == 0 else (0, out.dim(d))
                               for d in range(out.num_dims))
                task.writes.append((tname(pk, out), bounds))
            if n.info.get("publish_split_k") and not grouped_publish and pos[1] == n.grid[1] - 1:
                # Same tile, earlier K parts. These are adjacent in product order (grid z is one).
                assert n.grid[2] == 1
                task.deps = list(range(task.id - pos[1], task.id))
            tasks.append(task)
    return tasks


def overlaps(a: Box, b: Box) -> bool:
    return all(a0 < b1 and b0 < a1 for (a0, a1), (b0, b1) in zip(a, b))


def add_dependencies(tasks: List[Task]) -> None:
    """task.deps = the tasks of other nodes that write a slice overlapping a slice the task reads.
    Route task t reads router_logits rows [t, t + 1), all columns; router task (x, y) writes all rows, columns
    [128 x, 128 x + 128): they overlap, so topk_route t waits for all 7 x 14 router tasks."""
    writers: Dict[str, List[Tuple[Box, Task]]] = {}
    for t in tasks:
        for name, b in t.writes:
            writers.setdefault(name, []).append((b, t))
    for t in tasks:
        t.deps = sorted(set(t.deps) | {w.id for name, b in t.reads for wb, w in writers.get(name, [])
                                       if w.node != t.node and overlaps(b, wb)})


def cluster_group_rank(node: Node, pos: tuple) -> Tuple[tuple, int]:
    """Split a task coordinate into cluster-group coordinates and a mixed-radix CTA rank.

    For example, ((0, 4), (1, 2)) packs four consecutive row tiles with two splits each.
    """
    key = list(pos)
    rank = 0
    axes = node.info.get("cluster_rank_axes") or ((1, 8),)  # legacy wo_a placement
    for axis, radix in axes:
        key[axis], digit = divmod(pos[axis], radix)
        rank = rank * radix + digit
    return (node.graph_idx, *key), rank


def concurrent_groups(tasks: List[Task], nodes: List[Node], proposed_clusters: bool = False) -> List[List[int]]:
    """Groups that share a runtime barrier; all member queues must be able to arrive."""
    groups: Dict[tuple, List[int]] = {}
    by_idx = {n.graph_idx: n for n in nodes}
    for t in tasks:
        n = by_idx[t.node]
        a = n.info["concurrent_along_axis"]
        if n.info.get("cluster_rank_axes") and (proposed_clusters or in_cluster_pairs(n)):
            key, _ = cluster_group_rank(n, t.pos)
        elif a is not None:
            key = (t.node,) + tuple(p for i, p in enumerate(t.pos) if i != a)
        else:
            continue
        groups.setdefault(key, []).append(t.id)
    return list(groups.values())


def lists_of_gpu(tasks: List[Task], nodes: List[Node], plan_lists: List[list], num_sms: int, gpu: int,
                 cluster_size: Optional[int] = None) -> List[List[int]]:
    """Per SM, the task ids in the order the SM runs them: the plan's tasks ((graph_idx, position) -> task id). Checks: every
    task in exactly one list; a one_task_per_sm node's task x in SM x's list; the tasks of a concurrent group on different SMs."""
    by_pos = {(t.node, t.pos): t.id for t in tasks}
    if len(plan_lists) != num_sms:
        raise ValueError(f"GPU {gpu}: the plan has {len(plan_lists)} SM lists, the GPU has {num_sms} SMs")
    per_sm_node = {n.graph_idx for n in nodes if n.info["one_task_per_sm"]}
    for n in nodes:
        if n.graph_idx in per_sm_node and n.grid[0] != num_sms:
            raise ValueError(f"node {n.graph_idx} ({n.name}): one task per SM needs grid x = {num_sms}, it has {n.grid[0]}")
    ghost = {n.graph_idx for n in nodes if n.info.get("ghost")}   # no task of this kernel: a plan entry of it is dropped
    lists, sm_of = [], {}
    for sm in range(num_sms):
        sm_list = []
        for node, pos in plan_lists[sm]:
            if node in ghost:
                continue   # (DSV41_STATIC_QUANT_IN_COMBINE) the plan was made from the node's grid; it has no task here
            if (node, tuple(pos)) not in by_pos:
                raise ValueError(f"GPU {gpu} SM {sm}: the plan lists task {tuple(pos)} of node {node}, "
                                 f"which is not a task of this GPU")
            if node in per_sm_node and pos[0] != sm:
                raise ValueError(f"GPU {gpu} SM {sm}: the plan lists task {tuple(pos)} of node {node}; "
                                 f"one task per SM: task x runs on SM x")
            sm_list.append(by_pos[(node, tuple(pos))])
            sm_of[sm_list[-1]] = sm
        lists.append(sm_list)
    counts = Counter(i for sm_list in lists for i in sm_list)
    missing = sorted(set(t.id for t in tasks) - set(counts))
    twice = sorted(i for i, c in counts.items() if c > 1)
    if missing or twice:
        first_missing = [(tasks[i].node, tasks[i].pos) for i in missing[:5]]
        raise ValueError(f"GPU {gpu}: plan lists miss {len(missing)} tasks (first {first_missing}) "
                         f"and list {len(twice)} twice (first {twice[:5]})")
    clustered = {n.graph_idx: n for n in nodes if in_cluster_pairs(n)}
    for group in concurrent_groups(tasks, nodes):
        sms = [sm_of[t] for t in group]
        if len(set(sms)) != len(group):
            raise ValueError(f"GPU {gpu}: tasks {[(tasks[t].node, tasks[t].pos) for t in group]} must run at the same time, "
                             f"on different SMs; the plan puts some on the same SM")
        n = clustered.get(tasks[group[0]].node)
        if n is None:
            continue
        axes = n.info.get("cluster_rank_axes")
        axis = n.info["concurrent_along_axis"]
        width = math.prod(radix for _, radix in axes) if axes else n.grid[axis]
        ranks = [(cluster_group_rank(n, tasks[t].pos)[1] if axes else tasks[t].pos[axis]) for t in group]
        if ((cluster_size is not None and cluster_size != width)
                or width not in (2, 8) or len(group) != width or len({sm // width for sm in sms}) != 1
                or ((axes or width == 8) and any(sm % width != rank for sm, rank in zip(sms, ranks)))):
            raise ValueError(f"GPU {gpu}: node {n.graph_idx} cluster tasks need all {width} ranks of one cluster; "
                             f"ranks {ranks}, lists {sms}, launch cluster size {cluster_size}")
    return lists


def in_cluster_pairs(node: Node) -> bool:
    """The node uses the cluster variant selected through cluster_pair_params (either width)."""
    return node.info["cluster_pair_params"] is not None and list(node.params) == list(node.info["cluster_pair_params"])


def wo_a_cluster_requested(node: Node) -> bool:
    """The wo_a graph builder opts in via cluster params on its split-K axis."""
    return (node.name == "gemm_tile" and node.info["concurrent_along_axis"] == 1
            and node.info["cluster_pair_params"] is not None)


def can_pair(node: Node, grid: Optional[tuple] = None) -> bool:
    """The node supports two-way clustered groups with `grid` or its own grid."""
    a = node.info["concurrent_along_axis"]
    return (not wo_a_cluster_requested(node) and not node.info.get("cluster_rank_axes")
            and node.info["cluster_pair_params"] is not None
            and a is not None and (grid or node.grid)[a] == 2)


def pair_clusters(nodes: List[Node], paired: set, plan_lists: List[list], num_sms: int, gpu: int,
                  width: int = 2) -> List[list]:
    """Renumber lists to put each clustered group on all ranks of one hardware cluster.

    Eight-way groups use grid y as CTA rank. Two-way groups keep the original placement rule: any order within a pair.
    Groups already occupying a cluster keep it; other groups take the lowest free cluster. Unconstrained lists keep their
    indices where possible. A one_task_per_sm task follows its list and takes the new CTA index.
    """
    by_idx = {n.graph_idx: n for n in nodes}
    if not paired:
        return plan_lists
    if num_sms % width:
        raise ValueError(f"GPU {gpu}: cluster size {width} requires a multiple of {width} CTA lists, got {num_sms}")
    if len(plan_lists) != num_sms:
        raise ValueError(f"GPU {gpu}: expected {num_sms} CTA lists, got {len(plan_lists)}")
    window_pairs = {n.graph_idx for n in nodes if width == 8 and n.name == "sparse_attn"
                    and n.info["concurrent_along_axis"] == 2 and n.grid[2] == 2}
    group_entries: Dict[tuple, list] = {}
    group_of_sm: Dict[int, tuple] = {}
    for sm, sm_list in enumerate(plan_lists):
        if any(node in window_pairs for node, _ in sm_list) and any(node in paired for node, _ in sm_list):
            raise ValueError(f"GPU {gpu} CTA list {sm}: overlaps a wo_a 8-CTA group and a window pair; "
                             "place their tasks on disjoint lists")
        for node, pos in sm_list:
            if node not in paired:
                continue
            a = by_idx[node].info["concurrent_along_axis"]
            key = (node,) + tuple(p for i, p in enumerate(pos) if i != a)
            if group_of_sm.setdefault(sm, key) != key:
                raise ValueError(f"GPU {gpu} CTA list {sm}: holds tasks of two cluster groups "
                                 f"({group_of_sm[sm]} and {key})")
            group_entries.setdefault(key, []).append((pos[a], sm))
    group_sms, new_of = {}, {}
    taken_clusters = set()
    for key, entries in group_entries.items():
        if width == 8:
            entries.sort()
        sms = [sm for _, sm in entries]
        if len(set(sms)) != width or sorted(rank for rank, _ in entries) != list(range(width)):
            raise ValueError(f"GPU {gpu}: cluster group {key} needs ranks 0..{width - 1} on {width} distinct lists; "
                             f"got (rank, list) {entries}")
        group_sms[key] = sms
        k = sms[0] // width
        if all(sm // width == k for sm in sms):
            taken_clusters.add(k)
            new_of.update((sm, k * width + rank if width == 8 else sm) for rank, sm in enumerate(sms))
    taken = set(new_of.values())
    free_clusters = iter(k for k in range(num_sms // width) if k not in taken_clusters)
    for sms in sorted(group_sms.values(), key=min):
        if sms[0] in new_of:
            continue
        base = next(free_clusters) * width
        new_of.update((sm, base + rank) for rank, sm in enumerate(sms))
        taken.update(range(base, base + width))
    rest = [sm for sm in range(num_sms) if sm not in new_of]
    for sm in rest:
        if sm not in taken:
            new_of[sm] = sm
            taken.add(sm)
    free = iter(i for i in range(num_sms) if i not in taken)
    for sm in rest:
        if sm not in new_of:
            new_of[sm] = next(free)
    if all(new_of[sm] == sm for sm in range(num_sms)):
        return plan_lists
    lists: List[list] = [None] * num_sms
    for sm in range(num_sms):
        new = new_of[sm]
        # a one_task_per_sm task takes its list's new index (task x runs on SM x); the other tasks keep their positions
        moved = lambda node, pos: (new,) + tuple(pos[1:]) if by_idx[node].info["one_task_per_sm"] else tuple(pos)
        lists[new] = [(node, moved(node, pos)) for node, pos in plan_lists[sm]]
    print(f"GPU {gpu}: cluster pairing moved {sum(new_of[sm] != sm for sm in range(num_sms))} SM lists", flush=True)
    return lists


def node_table(nodes: List[Node]) -> Dict[str, dict]:
    """What the kernel's case for each node needs: its name, grid, params, its first counter and its output buffer slot (-1:
    none; static_megakernel._add_node), its own buffer and map slots and whether it has a dry pass, and per input the node that writes it (grid,
    counter, buffer slot, params; None for a graph input). topk_route after the router in 14 K parts: {"name": "topk_route",
    "grid": [8, 1, 1], "params": [896, 16], "counter": -1, "buf": 2, "inputs": [{"grid": [7, 14, 1], "counter": -1, "buf": 0,
    "params": [0, 7168, 896, 0]}, None], "buf_slots": [1], "map_slots": [], "dry": True}."""
    table = {}
    for n in nodes:
        if n.info.get("fused_into_score") is not None:
            continue  # logical producer kept above; no dead topk case/SMEM frame
        producers = [producer_of(t, nodes) for t in n.inputs]
        table[str(n.graph_idx)] = {"name": n.name, "grid": list(n.grid), "params": list(n.params),
                                   "counter": n.info["counter"], "buf": n.info["buf"],
                                   "inputs": [{"grid": list(p.grid), "counter": p.info["counter"],
                                               "buf": p.info["buf"], "params": list(p.params)} if p else None
                                              for p in producers],
                                   "buf_slots": list(n.info["buf_slots"]), "map_slots": list(n.info["map_slots"]),
                                   "dry": n.info["dry"]}
    return table


def twoshot_kinds(pk, nodes: List[Node]) -> Dict[int, str]:
    """The nodes of the cross-GPU waits of STATIC_AR_TWOSHOT (core.cuh; static_schedule.ar_twoshot: T 64 on 4 GPUs,
    allreduce_send, no sum_rmsnorm): graph_idx -> "send" (allreduce_send), "twoshot" (an hc_post, hc_post_mix or
    sum_gpus reading an allreduce_send node's output: task x waits for task x of the other GPUs). Empty without the
    two-shot."""
    if not static_schedule.ar_twoshot([n.name for n in nodes], pk.tokens, pk.num_gpus):
        return {}
    kinds = {n.graph_idx: "send" for n in nodes if n.name == "allreduce_send"}
    for n in nodes:
        a = producer_of(n.inputs[0], nodes) if n.inputs else None
        if n.name in ("hc_post", "hc_post_mix", "sum_gpus") and a is not None and a.name == "allreduce_send":
            kinds[n.graph_idx] = "twoshot"
    return kinds if "twoshot" in kinds.values() else {}


def compile_plan(pk, plan: dict, out_dir: str, validate_grids: bool = True) -> Tuple[List[str], dict]:
    """Returns (schedule paths in GPU order, {"grids": {name#graph_idx: grid}, "cluster_size": size}). For pk's GPUs
    and SMs (StaticMegakernel.num_gpus, num_sms); an SM's list holds at most static_schedule.MAX_TASKS_PER_SM - 1 tasks (then
    the end entry). With STATIC_AR_TWOSHOT (static_schedule.ar_twoshot) the GPUs' lists together must not deadlock with its
    cross-GPU waits (static_schedule.check_twoshot_deadlock_free)."""
    num_gpus, num_sms, max_tasks = pk.num_gpus, pk._num_sms(), static_schedule.MAX_TASKS_PER_SM - 1
    if len(plan["lists"]) != num_gpus:
        raise ValueError(f"the plan has lists for {len(plan['lists'])} GPUs, compiling for {num_gpus}")
    os.makedirs(out_dir, exist_ok=True)
    nodes = apply_grids(pk, {int(k): v for k, v in plan["grids"].items()}, validate=validate_grids)
    paired = {n.graph_idx for n in nodes if can_pair(n)}
    wo_a = [n for n in nodes if wo_a_cluster_requested(n)]
    placed = [n for n in nodes if n.info.get("cluster_rank_axes")]
    plan_lists, cluster_size = plan["lists"], 1
    if not plan.get("cluster_launch", True) and any(n.info.get("requires_cluster") for n in nodes):
        raise ValueError("the plan disables clustering for a node that requires a clustered launch")
    if plan.get("cluster_launch", True):
        if wo_a or placed:
            cluster_size = 8
            for n in wo_a:
                if n.grid[1] != cluster_size or in_cluster_pairs(n):
                    raise ValueError(f"node {n.graph_idx} (wo_a): 8-CTA clustering requires grid y = 8 "
                                     "and cluster_pair_params distinct from the base params")
            for n in placed:
                axes = n.info["cluster_rank_axes"]
                if (n.info["cluster_pair_params"] is None or in_cluster_pairs(n)
                        or math.prod(radix for _, radix in axes) != cluster_size
                        or len({axis for axis, _ in axes}) != len(axes)
                        or any(axis not in range(3) or radix < 2 or n.grid[axis] % radix for axis, radix in axes)):
                    raise ValueError(f"node {n.graph_idx} ({n.name}): invalid 8-CTA rank axes {axes} for grid {n.grid}")
            if num_sms % cluster_size:
                raise ValueError(f"wo_a requires a resident 8-CTA grid; got {num_sms} CTA lists. "
                                 f"Build the graph and plan with a multiple of 8 (at most "
                                 f"{num_sms // 8 * 8} for this plan); launch setup checks actual residency.")
            clustered = {n.graph_idx for n in wo_a}
            plan_lists = [pair_clusters(nodes, clustered, lists, num_sms, gpu, width=8)
                          for gpu, lists in enumerate(plan_lists)]
            # A pair's cluster-wide barriers would also wait for the other six CTAs. Use its global-memory path.
            if paired:
                print("8-CTA launch: using the non-cluster path for 2-CTA groups", flush=True)
            for n in wo_a + placed:
                n.params = list(n.info["cluster_pair_params"])
        elif paired:
            try:
                plan_lists = [pair_clusters(nodes, paired, lists, num_sms, gpu) for gpu, lists in enumerate(plan_lists)]
                cluster_size = 2
                for n in nodes:
                    if n.graph_idx in paired:
                        n.params = list(n.info["cluster_pair_params"])
            except ValueError as e:
                print(f"plain launch: the cluster pairs do not fit ({e})", flush=True)
    table = node_table(nodes)
    info = {"grids": {f"{n.name}#{n.graph_idx}": list(n.grid) for n in nodes}, "cluster_size": cluster_size}
    kinds = twoshot_kinds(pk, nodes)
    paths, per_gpu = [], []
    for gpu in range(num_gpus):
        tasks = gpu_tasks(pk, nodes, gpu, num_gpus)
        add_dependencies(tasks)
        lists = lists_of_gpu(tasks, nodes, plan_lists[gpu], num_sms, gpu, cluster_size)
        if os.environ.get("DSV41_STATIC_PLAN_REBALANCE", "") == "after" and cluster_size == 1:
            from .plan_rebalance import rebalance_after
            lists = rebalance_after(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_PRELUDE_EXTRACT", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import extract_prelude
            lists = extract_prelude(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_SCORE_BEFORE_WQB", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import score_before_wqb
            lists = score_before_wqb(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_INDEXER_HOIST", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import indexer_hoist
            lists = indexer_hoist(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_PRELUDE_HOIST", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import prelude_hoist
            lists = prelude_hoist(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_MOE_SD_STACK", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import moe_sd_stack
            lists = moe_sd_stack(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_DRAFT_STACK", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import draft_moe_sd_stack
            lists = draft_moe_sd_stack(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_L0_HOIST", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import engram_hoist
            lists = engram_hoist(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        if os.environ.get("DSV41_STATIC_PLAN_DRAFT_FRONT", "0") == "1" and cluster_size == 1:
            from .plan_rebalance import draft_attn_front_pack
            lists = draft_attn_front_pack(tasks, nodes, lists, num_sms, concurrent_groups(tasks, nodes))
        longest = max(len(sm_list) for sm_list in lists)
        if longest > max_tasks:
            raise ValueError(f"GPU {gpu}: an SM has {longest} tasks, at most {max_tasks}")
        all_tasks = [{"node": t.node, "pos": list(t.pos), "deps": t.deps} for t in tasks]
        groups = concurrent_groups(tasks, nodes)
        paths.append(os.path.join(out_dir, f"schedule_gpu{gpu}.json"))
        static_schedule.write_schedule(paths[-1], table, all_tasks, lists, {"cluster_size": cluster_size, "gpu": gpu},
                                       groups)
        if kinds:
            per_gpu.append((all_tasks, lists, groups))
    if kinds:   # the cross-GPU waits of the two-shot (task x waits for task x of the other GPUs)
        static_schedule.check_twoshot_deadlock_free(per_gpu, kinds)
    launch = f"cluster launch ({cluster_size} CTAs)" if cluster_size > 1 else "plain launch"
    print(f"plan: grids {info['grids']} | {launch}", flush=True)
    return paths, info


def write_plan_file(path: str, plan: dict) -> None:
    doc = {"grids": {str(k): list(v) for k, v in plan["grids"].items()},
           "lists": [[[[node, list(pos)] for node, pos in sm_list] for sm_list in gpu_lists] for gpu_lists in plan["lists"]]}
    if "cluster_launch" in plan:   # optional: false = the plain launch even when the cluster pairs fit (compile_plan)
        doc["cluster_launch"] = bool(plan["cluster_launch"])
    with open(path, "w") as f:
        json.dump(doc, f)


def plan_from_file(path: str) -> dict:
    with open(path) as f:
        doc = json.load(f)
    plan = {"grids": {int(k): tuple(v) for k, v in doc["grids"].items()},
            "lists": [[[(node, tuple(pos)) for node, pos in sm_list] for sm_list in gpu_lists] for gpu_lists in doc["lists"]]}
    if "cluster_launch" in doc:
        plan["cluster_launch"] = bool(doc["cluster_launch"])
    return plan
