"""StaticMegakernel: a PersistentKernel whose graph is built into one generated kernel with a static per-SM task schedule
(compiler.py -> static_schedule.py), instead of MPK's runtime.

Its layers (one graph node each, as MPK's layers) keep what compiler.py and the code generator need about the node: its slices,
its changeable grid axes, and what its task type's kernel template reads and writes, declared here, inside the layer, not by the
caller: its output buffer (in this GPU's memory, or in the cross-GPU exchange region), scratch buffers, graph tensors it reads by
pointer, tensor maps, counters. Each buffer gets a buffer slot (an index into G::buf), each tensor map a map slot (an index into
Maps::m); the generated host code (static_megakernel/host.cuh) allocates or binds them, the task function reads them by slot
(its StaticNode, StaticBufSlots and StaticMapSlots template arguments). The kernel templates are in
include/mirage/static_megakernel/: core.cuh (the layer state, the kernel's start and end), host.cuh, tasks/<name>.cuh (one task
type each: its body and run_<name>). Each layer adds its node with a default grid (no K split); compiler.compile_plan regrids
to the plan. The sizes come from the graph: each layer reads them from its tensors and puts those its kernel template needs in
the node's params; the kernel-wide ones (tokens per step, GPUs) are the StaticMegakernel's (tokens, num_gpus), which the
generated layer defines (config.cuh).
"""
import os
import math
import struct

import torch

from ..core import *
from ..kernel import TBGraph
from .persistent_kernel import PersistentKernel

# the kernel's limits (config.cuh MAX_BUFS, MAX_MAPS, NODE_COUNTER_LINES, SMAX = the ring's stages; core.cuh Combine)
MAX_BUFS, MAX_MAPS, NODE_COUNTER_LINES, RING_STAGES = 24, 32, 16, 5   # RING_STAGES: T <= 16's (ring_stages)
# (FINDINGS 12.59.13) the exchange region's generations: it is the CROSS-RANK state, so a rank one launch behind must
# land in a generation nobody is reading. Two sets made that "the other set" -- which is the one a launch n reader
# polls, so a lagging peer's write was invisible and the reader accepted an n - 2 value that is not a sentinel; three
# make an unwritten generation read as 0xFF, so a lagging consumer waits (the Engram kv's argument, 12.59.8).
# core.cuh's EXCHANGE_SETS must equal this.
EXCHANGE_GENERATIONS = 3


def _flag_int(name: str, default: int, env: str = "DSV41_STATIC_FLAGS") -> int:
    """-D<name>=<int> in the layer build's flags (DSV41_STATIC_FLAGS, dsv41_static_layer.py), or `default`. The Python
    mirror of a C++ task constant has to read the value the compile gets, or the grid and the kernel disagree (and
    the generated static_asserts in the task headers catch it)."""
    for tok in os.environ.get(env, "").split():
        if tok.startswith("-D" + name + "="):
            return int(tok.split("=", 1)[1])
    return default


def _w2_pair_box2_enabled() -> bool:
    """(SWIGLU_W2_PAIR_BOX2, default ON since ar.717 combo) True unless explicitly disabled: an explicit
    -DSWIGLU_W2_PAIR_BOX2=<0|1> in DSV41_STATIC_FLAGS or DSV41_MOE_STATIC_FLAGS wins (MOE flags last), else
    env DSV41_SWIGLU_W2_PAIR_BOX2=0 (or empty; alias DSV41_MOE_W2_PAIR_BOX2 /
    DSV41_STATIC_SWIGLU_W2_PAIR_BOX2) disables; otherwise enabled. The build flags add
    -DSWIGLU_W2_PAIR_BOX2=1 by default in dsv41_static_layer / moe demo so the C++ macro (default 0) agrees."""
    explicit = None
    for _env in ("DSV41_STATIC_FLAGS", "DSV41_MOE_STATIC_FLAGS"):
        for _tok in os.environ.get(_env, "").split():
            if _tok.startswith("-DSWIGLU_W2_PAIR_BOX2="):
                explicit = int(_tok.split("=", 1)[1]) != 0
    if explicit is not None:
        return explicit
    for _en in ("DSV41_SWIGLU_W2_PAIR_BOX2", "DSV41_MOE_W2_PAIR_BOX2", "DSV41_STATIC_SWIGLU_W2_PAIR_BOX2"):
        if os.environ.get(_en, "1") in ("", "0"):
            return False
    return True


def _w13_mt4_tma1_enabled() -> bool:
    """(SWIGLU_W13_MT4_TMA1, default OFF) True when enabled: an explicit
    -DSWIGLU_W13_MT4_TMA1=<0|1> in DSV41_STATIC_FLAGS or DSV41_MOE_STATIC_FLAGS wins
    (MOE last), else env DSV41_SWIGLU_W13_MT4_TMA1=1 (alias DSV41_MOE_W13_MT4_TMA1=1)
    enables. The MoE builders (StaticMoE / demo.build) add -DSWIGLU_W13_MT4_TMA1=1 so
    the C++ macro (default 0) agrees, and swiglu_moe_experts_layer appends the w13mt4
    map for the pad_features=32 standard layout only."""
    explicit = None
    for _env in ("DSV41_STATIC_FLAGS", "DSV41_MOE_STATIC_FLAGS"):
        for _tok in os.environ.get(_env, "").split():
            if _tok.startswith("-DSWIGLU_W13_MT4_TMA1="):
                explicit = int(_tok.split("=", 1)[1]) != 0
    if explicit is not None:
        return explicit
    return any(os.environ.get(_en, "1") not in ("", "0")
               for _en in ("DSV41_SWIGLU_W13_MT4_TMA1", "DSV41_MOE_W13_MT4_TMA1"))


def _w2_tail_tma1_enabled() -> bool:
    """(SWIGLU_W2_TAIL_TMA1, default OFF) True when enabled: an explicit
    -DSWIGLU_W2_TAIL_TMA1=<0|1> in DSV41_STATIC_FLAGS or DSV41_MOE_STATIC_FLAGS wins
    (MOE last), else env DSV41_SWIGLU_W2_TAIL_TMA1=1 (alias
    DSV41_MOE_W2_TAIL_TMA1=1) enables. The MoE builders (StaticMoE / demo.build)
    add -DSWIGLU_W2_TAIL_TMA1=1 so the C++ macro (default 0) agrees, and
    swiglu_moe_experts_layer appends the two w2tail maps for the standard
    pad_features=32 TP8 shape only."""
    explicit = None
    for _env in ("DSV41_STATIC_FLAGS", "DSV41_MOE_STATIC_FLAGS"):
        for _tok in os.environ.get(_env, "").split():
            if _tok.startswith("-DSWIGLU_W2_TAIL_TMA1="):
                explicit = int(_tok.split("=", 1)[1]) != 0
    if explicit is not None:
        return explicit
    return any(os.environ.get(_en, "1") not in ("", "0")
               for _en in ("DSV41_SWIGLU_W2_TAIL_TMA1", "DSV41_MOE_W2_TAIL_TMA1"))


def ring_stages(tokens: int) -> int:
    """The GEMM weight ring's stages (config.cuh SMAX) at T tokens: 5, 4 at T = 32, 3 at T = 64 (the activation's T x 256 B
    a stage). STATIC_RING_STAGES_T16 overrides the T <= 16 depth on the C++ side, so the mirror follows it here."""
    t16 = int(os.environ.get("STATIC_RING_STAGES_T16", "5"))
    return t16 if tokens <= 16 else 4 if tokens == 32 else 3
COMBINE = {"slots": 0, "add": 1, "store": 2, "store_bf16": 3}
SF_CHUNK = 512   # one MX scale chunk (config.cuh): 128 rows x 4 B
MAX_SUM_PARTS = 14   # the most K parts sum_send adds (tasks/sum_send.cuh)
HC_MIX_STRIDE = 32   # floats per (part, token) of hc_post_mix's mixes
# DSA constants (dsa_common.cuh, tasks/dsa_index_topk.cuh):
#   DSA_TOPK_BINS        the bins of a token histogram of the index scores (TOPK_BINS)
#   DSA_TOPK_REC         the ints of a chunk record of the top-k count node (TOPK_REC)
#   DSA_TOPK_CH          the positions of a top-k chunk (TOPK_CH)
#   DSA_INDEX_KEY_BYTES  the bytes of one key in the index cache: 128 e4m3 values and 4 scale bytes (index_page_bytes)
DSA_TOPK_BINS, DSA_TOPK_REC, DSA_TOPK_CH, DSA_INDEX_KEY_BYTES = 4096, 19, 1024, 132


def zq_bytes(tokens: int, width: int) -> int:
    """tasks/sum_quant_send.cuh zq_bytes: z_q [tokens][width] e4m3, then its scale chunks (one per 128 columns). Also the
    layout of act_quant's and q_norm's x_q."""
    return tokens * width + width // 128 * SF_CHUNK


def at_most_parts(p, most: int):
    """Narrow GEMM node p's changeable K parts (grid y) to at most `most`, a consumer's limit (it adds the parts in registers):
    p's tasks then take at least K / unit / most pieces of K, as sum_send_layer does for MAX_SUM_PARTS."""
    spec = p.info["changeable_grid_dims"].get(1)
    if spec is not None:
        unit, lo, hi = (spec, 1, None) if isinstance(spec, int) else tuple(spec)
        p.info["changeable_grid_dims"][1] = (unit, max(lo, -(-(p.inputs[1].dim(1) // unit) // most)), hi)


def zq32_bytes(tokens: int, width: int) -> int:
    """tasks/group_quant.cuh zq32_bytes: z_q [tokens][width] e4m3, then its fp32 scales [width / 128][tokens]."""
    return tokens * width + (width // 128) * tokens * 4


def w8_scale_chunks(scale: torch.Tensor) -> torch.Tensor:
    """An e4m3 weight's block scales [N / 32, K / 32] (e8m0, one per 32 x 32 block) -> the scale chunks gemm_fp8_tile reads
    (tasks/gemm_fp8_tile.cuh), uint8 [N / 128, K / 128, 512]: one chunk per 128 x 128 tile, in the layout of the MMA's scale copy
    (tcgen05.cp 32x128b.warpx4): the scale of row r and K columns 32 j .. + 31 of the tile at byte 16 (r % 32) + 4 (r // 32) + j.
    Rows in one block of 32 share a scale, so the chunk's 32 lines of 16 B are the same."""
    n32, k32 = scale.shape
    assert n32 % 4 == 0 and k32 % 4 == 0, "whole 128 x 128 tiles"
    b = scale.contiguous().view(torch.uint8).view(n32 // 4, 4, k32 // 4, 4)   # [row tile][r // 32][K tile][j]
    line = b.permute(0, 2, 1, 3)                                              # [row tile][K tile][r // 32][j]: one 16-B line
    return line.unsqueeze(2).expand(n32 // 4, k32 // 4, 32, 4, 4).reshape(n32 // 4, k32 // 4, SF_CHUNK).contiguous()


def float_bits(v: float) -> int:
    """An fp32 value as the int of its bits (a param; the kernel template reads it with __int_as_float)."""
    return struct.unpack("<i", struct.pack("<f", v))[0]


class StaticMegakernel(PersistentKernel):

    def __init__(self, num_gpus: int = 1, num_sms: int = None):
        """num_gpus: the GPUs the layer is divided over (a rows-split node's GPUs, an exchange buffer's slots; config.cuh GPUS).
        num_sms: the SMs of one GPU, one task list each (config.cuh NSM); None: the current device's.
        PersistentKernel.__init__ takes MPK's serving configuration (mode, workers, schedulers, batch limits, paging, meta
        tensors); the static path reads none of it (no runtime scheduler: every SM runs its own task list), so it gets MPK's
        defaults, with test_mode allocating the meta tensors it checks."""
        super().__init__(**PersistentKernel.get_default_init_parameters(), test_mode=True)
        self.num_gpus = num_gpus
        self.num_sms = num_sms
        self.tokens = None        # tokens per step: the first dimension of the layers' token-major tensors (_tokens; config.cuh T)
        self.poll_ns = None       # the waits' sleep between polls, ns (runtime.cuh STATIC_*POLL_NS: cnt_wait and the tasks
                                  # that pause with poll_pause; the others keep their own sleeps); None: their defaults
        self.moe_rows_poll = False   # (C12, 11-18) the layer is built with -DMOE_ROWS_POLL: swiglu_moe_experts' rows 0xFF
                                     # before the launch, polled and re-armed by sum_store (tasks/sum_store.cuh)
        self._static_nodes = {}   # graph index -> what compiler.py needs about a node (_add_node)
        self._bufs = []           # G::buf slot -> {"kind": out | exchange | scratch | tensor, ...} (_add_node, _scratch, _tensor_slot)
        self._maps = []           # Maps::m slot -> (kind, source, dims) (_map)
        self._prefetch = []       # the weights kernel_begin prefetches into L2 (l2_prefetch_weights): (tensor, bytes)
        self._counter_lines = 0   # counter lines given out (_add_node)

    def _num_sms(self):
        if self.num_sms is None:
            self.num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        return self.num_sms

    def _tokens(self, n: int) -> int:
        """Tokens per step: the first layer's tensors set it, every other layer's must agree. Returns it."""
        if self.tokens is None:
            self.tokens = n
        if n != self.tokens:
            raise ValueError(f"a layer's tensors have {n} tokens, the graph's earlier layers {self.tokens}")
        return n

    def _dtypes(self, layer: str, **tensors) -> None:
        """tensors: argument name = (tensor, dtype). Raises unless each tensor has the dtype the task type's kernel reads or writes
        it as."""
        for name, (t, want) in tensors.items():
            if t.dtype != want:
                raise ValueError(f"{layer}: {name} is {t.dtype}, its kernel uses {want}")

    def _add_node(self, name: str, grid_dim: tuple, block_dim: tuple, tensors: list, input_maps: list, params: list,
                  changeable_grid_dims: dict = None, rows_split_over_gpus: bool = False, one_task_per_sm: bool = False,
                  concurrent_along_axis: int = None, cluster_pair_params: list = None, out_buffer=None, exchange: bool = False,
                  counters: int = 0, buf_slots: tuple = (), map_slots: tuple = (), dry: bool = False,
                  cost_inputs: tuple = (), cluster_rank_axes: tuple = (),
                  parts_split_over_gpus: bool = False):
        """Add one node, as MPK's layers do (customized + register_task), and keep for compiler.py what the graph does not hold:
          input_maps              input_maps[i] = which dimension of tensors[i] each grid axis cuts (MPK's input_map,
                                  TBGraph.new_input: (1, -1, -1) = grid x cuts dim 1); a task's slices follow from the input
                                  maps and the grid, for any grid. The compiler gets the dependencies from these slices. A
                                  task must not wait at run time for a task outside them. If it does, a plan that
                                  passes check_deadlock_free can hang
          changeable_grid_dims    {grid axis: unit or (unit, min units, max units[, length])}: the grid axes the compiler may
                                  change; one task gets a whole number of units of each dimension that axis cuts (gemm_tile:
                                  {1: 128}, K in whole 128-column pieces), optionally between min and max units; length: what
                                  the axis splits when no input map uses it (sparse_mla over pool ids: its index slots); the
                                  other axes keep grid_dim
          rows_split_over_gpus    grid axis x is divided among the GPUs: each GPU computes its part, in blocks of grid_dim's x
                                  whatever the grid becomes (compiler.owned_positions)
          parts_split_over_gpus   grid axis y (K parts) is divided among the GPUs in blocks of grid_dim's y
                                  (compiler.gpu_tasks); the task arithmetic and output layout are unchanged. A consumer
                                  reading the node's output must gather the peers' parts itself (hc_coef: hc_mix_tp_gather)
          one_task_per_sm         grid x = the number of SMs; task x runs on SM x (the plan puts it in SM x's list)
          concurrent_along_axis   tasks that differ only in this grid axis exchange data while they run: they must run at the
                                  same time, on different SMs
          cluster_pair_params     when such a group has 2 tasks, the compiler may put them on the 2 CTAs of one cluster (CTAs 2k,
                                  2k + 1; the kernel then launched in clusters of 2) and give the node these params (the task body
                                  that swaps through shared memory); compiler.compile_plan decides
          cluster_rank_axes       ordered (grid axis, radix) pairs for an explicitly placed 8-CTA group;
                                  the mixed-radix remainder is the CTA rank (compiler.cluster_group_rank)
          out_buffer              the node's output lives in a buffer slot (G::buf; StaticNode::buf): a function node -> (bytes,
                                  reset byte before each launch or -1, re-armed by its reader), evaluated with the node's grid
                                  when the layer is built (host_slot_args); its consumers read it through the slot. Re-armed by
                                  its reader: the one task that reads each value writes 0xFF back after use (REARM), so a
                                  STATIC_RESET_IN_KERNEL host fills it only once
          exchange                the output buffer is in the cross-GPU exchange region (every GPU's copy at the same offset,
                                  two sets; written with multicast stores): the data a task sends to every GPU
          counters                the node's counters (u32; the first is StaticNode::counter; one 128-B line per 32, since
                                  counters in one line contend): its tasks count there, its consumers wait on them
          buf_slots               the buffer slots (G::buf) the task function reads besides its inputs' (StaticBufSlots), in the
                                  order its kernel template reads them: _scratch, _tensor_slot or another node's buffer
          map_slots               the map slots (Maps::m) the task function reads (StaticMapSlots), in that order: _map
          dry                     the task type has a dry pass (run_<name> takes `warm`; static_schedule.case_code)
          cost_inputs             the inputs whose producer's grid changes the task's time (topk_route: the router's K parts, which
                                  it adds); their producers' grids are part of its cost key (search.cost_key), the others not"""
        from .static_schedule import THREADS
        if tuple(block_dim) != (THREADS, 1, 1):   # one kernel for every node: its CTAs have THREADS threads (the warp roles)
            raise ValueError(f"{name}: block_dim {tuple(block_dim)}; every task runs on the kernel's ({THREADS}, 1, 1) threads")
        tb_graph = TBGraph(CyTBGraph(grid_dim, block_dim, 1, 64))
        for t, m in zip(tensors, input_maps):
            tb_graph.new_input(t, m, -1, True)
        self.kn_graph.customized(tensors, tb_graph)
        self.kn_graph.register_task(tb_graph, name, params)
        idx = self.kn_graph.get_num_operators() - 1
        for b in self._bufs:   # the scratch buffers the layer method made for this node (_scratch, before this call)
            if b["kind"] == "scratch" and "node" not in b:
                b["node"] = idx
        buf = -1
        if out_buffer is not None:
            buf = self._new_buf({"kind": "exchange" if exchange else "out", "node": idx, "fill": out_buffer})
        counter = -1
        if counters:
            lines = (counters + 31) // 32
            ml = getattr(self, "max_counter_lines", NODE_COUNTER_LINES)   # a graph may raise it (the generated layer then defines STATIC_NODE_COUNTER_LINES)
            assert self._counter_lines + lines <= ml, f"more than {ml} counter lines (StaticMegakernel.max_counter_lines, config.cuh NODE_COUNTER_LINES)"
            counter = 32 * self._counter_lines; self._counter_lines += lines
        self._static_nodes[idx] = dict(
            name=name, input_maps=list(input_maps), changeable_grid_dims=dict(changeable_grid_dims or {}),
            rows_split_over_gpus=rows_split_over_gpus, gpu_split_blocks=grid_dim[0], one_task_per_sm=one_task_per_sm,
            parts_split_over_gpus=parts_split_over_gpus,
            concurrent_along_axis=concurrent_along_axis, cluster_pair_params=cluster_pair_params,
            cluster_rank_axes=tuple(cluster_rank_axes),
            buf=buf, out_buffer=out_buffer, exchange=exchange, counter=counter, buf_slots=list(buf_slots), map_slots=list(map_slots),
            dry=dry,
            cost_inputs=list(cost_inputs))

    # ---- buffer slots (G::buf) and map slots (Maps::m) ----
    def _new_buf(self, entry: dict) -> int:
        mb = getattr(self, "max_bufs", MAX_BUFS)   # a graph may raise it (the generated layer then defines STATIC_MAX_BUFS)
        assert len(self._bufs) < mb, f"more than {mb} buffer slots (StaticMegakernel.max_bufs, config.cuh MAX_BUFS)"
        if "fill" in entry:
            # A reader-re-armed fill ("by_reader", the reader writes the 0xFF back for the next launch) is emitted as a
            # kernel-reset one: config.cuh REARM is off because its one-reader assumption is not enforceable (the split
            # combine, the q slots and mHC all have several consumers, and a re-arm that lands during another reader's
            # load turns its input into NaN). kernel_begin then fills the buffer before the start barrier, which is the
            # semantics the host-reset build was validated with -- same bytes, one memset per launch, no host work.
            f = entry["fill"]

            def _fill(n, f=f, kind=entry.get("kind")):
                nbytes, value, reader = f(n)
                # Only the scratch buffers (sparse_attn's split partials: every split task reads the other shares' and
                # re-arms them -- several readers, which REARM's one-reader contract forbids). Output slots keep it: the
                # exchange ones must (a local kernel_begin fill would wipe a peer's already-landed contribution), and
                # the "out" slots measured no corruption with it.
                return (nbytes, value, reader if kind != "scratch" else False)

            entry = dict(entry, fill=_fill)
        self._bufs.append(entry)
        return len(self._bufs) - 1

    def _scratch(self, name: str, nbytes, reset: int = -1, by_reader: bool = False) -> int:
        """A buffer only the node's tasks use (allocated by the host code; reset before each launch to the byte `reset`, -1: none),
        made by a layer method before its _add_node, which gives it the node. nbytes: an int, or a function of the node as compiled
        (0: no buffer). by_reader: each byte's one reader re-arms it (REARM; host.cuh: a serving host fills it once). Returns its
        buffer slot."""
        size = nbytes if callable(nbytes) else (lambda n: nbytes)
        return self._new_buf({"kind": "scratch", "name": name, "fill": lambda n: (size(n), reset, by_reader)})

    def _tensor_slot(self, tensor: DTensor) -> int:
        """The buffer slot of a graph tensor the task reads or writes by pointer (the same tensor again: the same slot)."""
        for i, b in enumerate(self._bufs):
            if b["kind"] == "tensor" and b["guid"] == tensor.guid:
                return i
        nbytes = 1
        for d in range(tensor.num_dims):
            nbytes *= tensor.dim(d)
        return self._new_buf({"kind": "tensor", "guid": tensor.guid, "fill": lambda n: (nbytes, -1, False)})

    def _map(self, kind: str, source: tuple, dims: tuple) -> int:
        """A tensor map slot (Maps::m; the same map again: the same slot). source: ("t", tensor) a graph tensor or a node's output
        by its tensor; ("b", buffer slot, byte offset); ("x", exchange buffer slot, byte offset, set) in the exchange region's set.
        kind and dims as host.cuh reads them: bf16 (rows, K, box rows), wblk (MXFP4 pieces, box pieces), wblk8 (e4m3 pieces, box
        pieces), sf (chunks, box chunks), act8 (K bytes, rows), act8kt (K bytes, rows, K tiles; box 8 rows), w8kt (K bytes, rows,
        K tiles; box 128 rows). Returns the slot."""
        key = (kind, (source[0], source[1].guid) + tuple(source[2:]) if source[0] == "t" else tuple(source), tuple(dims))
        for i, m in enumerate(self._maps):
            if m[3] == key:
                return i
        mm = getattr(self, "max_maps", MAX_MAPS)   # a fused graph may raise it (the layer then defines STATIC_MAX_MAPS)
        assert len(self._maps) < mm, f"more than {mm} tensor maps (StaticMegakernel.max_maps, config.cuh MAX_MAPS)"
        self._maps.append((kind, source, tuple(dims), key))
        return len(self._maps) - 1

    def _gemm_map(self, tensor: DTensor, box_rows: tuple) -> int:
        """The map slots of a bf16 [rows, K] tensor, one per box row count in box_rows (consecutive slots; the same tensor and
        boxes again: the same slots). Returns the first."""
        rows, K = tensor.dim(0), tensor.dim(1)
        for i in range(len(self._maps) - len(box_rows) + 1):
            if all(self._maps[i + j][3] == ("bf16", ("t", tensor.guid), (rows, K, b)) for j, b in enumerate(box_rows)):
                return i
        mm = getattr(self, "max_maps", MAX_MAPS)
        assert len(self._maps) + len(box_rows) <= mm, f"more than {mm} tensor maps (StaticMegakernel.max_maps, config.cuh MAX_MAPS)"
        first = len(self._maps)
        for b in box_rows:
            self._maps.append(("bf16", ("t", tensor), (rows, K, b), ("bf16", ("t", tensor.guid), (rows, K, b))))
        return first

    def exchange_layout(self):
        """The exchange region's layout, from the exchange buffers: the ones below 256 KB (smallest first, then by slot), the start
        barrier's slots, the larger ones (the same order); each 4096-aligned. Returns (one set's bytes, the start barrier's offset in
        a set, per buffer slot its offset, per buffer slot its bytes). Keep this order: the buffers' offsets change the layer's time
        (laid out in slot order instead, the same kernel is slower)."""
        from .compiler import graph_nodes
        nodes = {n.graph_idx: n for n in graph_nodes(self)}
        mb = getattr(self, "max_bufs", MAX_BUFS)
        offsets, sizes, end = [0] * mb, [0] * mb, 0
        align = lambda v: (v + 4095) // 4096 * 4096
        for i, b in enumerate(self._bufs):
            if b["kind"] == "exchange":
                sizes[i] = b["fill"](nodes[b["node"]])[0]
        order = sorted((i for i in range(len(self._bufs)) if sizes[i]), key=lambda i: (sizes[i], i))
        hello = None
        for i in order:
            if hello is None and sizes[i] >= 256 * 1024:
                hello, end = end, align(end + self.num_gpus * 16)
            offsets[i] = end
            end = align(end + sizes[i])
        if hello is None:
            hello, end = end, align(end + self.num_gpus * 16)
        return end, hello, offsets, sizes

    def l2_prefetch_weights(self, budget_mb: float = 64.0,
                            stop_at: tuple = ("kda_decode", "sparse_mla", "scaled_moe_experts")) -> int:
        """STATIC_L2_PREFETCH (core.cuh kernel_begin): the layer's first GEMMs' weights (gemm_tile's weight, scaled_gemm_tile's
        weight and its scales, gemm_fp8_tile's weight and its scales; graph inputs) in graph order, those before the first node
        of a kind in stop_at (the
        attention or expert core: the GEMMs after it run long after the start, and their weights in flight at the start
        would take bandwidth from the first GEMMs) and within budget_mb (the tensor that crosses it: its first bytes up to
        it, whole MB), prefetched into L2 by the CTAs that start before the previous kernel ends (PDL): they claim 1 MB
        batches while they wait at the start barrier, so the first GEMMs read L2 (in flight during the previous kernel's
        tail, they also slow it: a smaller budget trades the one for the other). Call once the graph is built. Returns the
        bytes listed."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        size = {bfloat16: 2, float16: 2, float32: 4, int32: 4, int64: 8, uint8: 1}
        seen, total, self._prefetch = set(), 0, []
        for n in nodes:
            if n.name in stop_at:
                break
            ws = {"gemm_tile": n.inputs[1:2], "scaled_gemm_tile": n.inputs[1:3],
                  "gemm_fp8_tile": n.inputs[1:3]}.get(n.name, [])
            for t in ws:
                if t.guid in seen or producer_of(t, nodes) is not None:
                    continue
                seen.add(t.guid)
                b = size[t.dtype]
                for d in range(t.num_dims):
                    b *= t.dim(d)
                if len(self._prefetch) == 8:   # core.cuh MAX_PF ranges
                    return total
                left = int(budget_mb * 2 ** 20) - total
                if b > left:   # the first whole MB of it that fit
                    if left >= 2 ** 20:
                        self._prefetch.append((t, left // 2 ** 20 * 2 ** 20))
                        total += left // 2 ** 20 * 2 ** 20
                    return total
                self._prefetch.append((t, b))
                total += b
        return total

    def host_slot_args(self) -> dict:
        """The host code's slot args (host.cuh): "buf.<slot>" -> "<kind> <name> <bytes> <reset> <by reader>" (the node outputs with
        their nodes' grids now), "map.<slot>" -> "<kind> <source> <dims...>"."""
        from .compiler import graph_nodes
        nodes = {n.graph_idx: n for n in graph_nodes(self)}
        names = self._tensor_names   # guid -> the graph tensor's name
        args = {}
        for slot, b in enumerate(self._bufs):
            n = nodes.get(b.get("node"))
            nbytes, reset, by_reader = b["fill"](n)
            name = {"out": lambda: names[n.outputs[0].guid],
                    "exchange": lambda: b.get("name") or names[n.outputs[0].guid],
                    "scratch": lambda: b["name"], "tensor": lambda: names[b["guid"]]}[b["kind"]]()
            args[f"buf.{slot}"] = f"{b['kind']} {name} {nbytes} {reset} {int(by_reader)}" + \
                (" 1" if b.get("skip_reset_export") else "")
        set_bytes = self.exchange_layout()[0]
        for slot, (kind, source, dims, _) in enumerate(self._maps):
            if source[0] == "t":
                src = f"t:{names[source[1].guid]}"
            elif source[0] == "b":
                src = f"b:{source[1]}+{source[2]}"
            else:   # an exchange buffer: its set 0 copy is buffer slot source[1]; set k at + k sets
                src = f"b:{source[1]}+{source[2] + source[3] * set_bytes}"
            args[f"map.{slot}"] = " ".join([kind, src] + [str(d) for d in dims])
        for i, (t, b) in enumerate(self._prefetch):   # STATIC_L2_PREFETCH: "pf.<i>" -> "t:<name> <bytes>"
            args[f"pf.{i}"] = f"t:{names[t.guid]} {b}"
        return args

    def gemm_tile_layer(
        self,
        input: DTensor,     # [T, K] bf16
        weight: DTensor,    # [N, K] bf16
        output: DTensor,    # [T, N] fp32 ("add": int64 fixed point; "store_bf16": bf16; its buffer holds what `combine` says)
        combine: str = "slots",   # how the K parts are combined (gemm_tile.cuh Combine): "slots" (one 0xFF-prefilled slot per
                                  # K part, the reader adds them), "add" (fixed-point atomic add, a counter per 128-row block),
                                  # "store" (plain stores, one K part, a counter of tasks), "store_bf16" (the same in bf16: a
                                  # layer's final output; the compiler may use 64-row tiles)
        rows_split_over_gpus: bool = False,   # each GPU computes its part of the weight's rows (latent_down, latent_up)
        input_polled: bool = False,   # the input is a node's 0xFF-prefilled bf16 buffer, polled per 16 B straight into the ring's
                                      # stages (each task starts on its columns as soon as they are written, without a counter)
        reader_rearms: bool = True,   # "slots": the one reader of each value re-arms it (REARM); False when several tasks read
                                      # the same values (kda_decode's f_a / g_a): the kernel or the host then refills the buffer
        skip_seq: tuple = None,   # (seq_lens [T] int32, L): in a launch where every token has seq_lens <= L, each task only
                                  # counts itself (its readers read nothing then, e.g. the indexer q of dsa_index_score skip_k)
        block_dim: tuple = (256, 1, 1),
        output_mxfp8: bool = False,  # B=1: the last K part publishes the quantized output tile
        inverse_rope: tuple = None,  # (positions, freqs), applied while staging the polled BF16 input
        staged_rotated: bool = False,  # mode-6 attention completed; use its BF16 node buffer via TMA
        parts_split_over_gpus: bool = False,  # grid y (K parts) split across the GPUs (hc_mix TP shard; compiler.gpu_tasks)
        exchange_bf16: bool = False,  # (I3 1b, DSV41_HEAD_EPI_EXCH) the epilogue writes this GPU's [T, N] rows as bf16
                                      # straight into the node's own exchange buffer ([GPUS][T][N] bf16, 0xFF, re-armed by
                                      # gather_f32): no slots buffer and no allreduce_send node. Requires combine="slots",
                                      # one K part and a bf16 output; bit-exact with allreduce_send's pack_bf16x8.
    ):
        """Task (x, y) = weight rows [R x, R x + R) times K part y. Default grid: R = 128 rows, K in 1 part (polled: the fewest K
        parts with at most RING_STAGES K tiles per task); the compiler may change grid x to R = 64 rows (the kernel template has a
        64-row tile, MMA M = 64) and grid y (K parts), in whole 128-column pieces, at least 2 per task ("store": one K part, 128 rows,
        no options; polled: 128 rows, at most RING_STAGES pieces per task, as the whole K part is written into the stages up front).
        The weight and the activation reach the task through tensor maps (map slots in Maps::m: the weight's 128- and 64-row boxes, the
        activation's; polled: the weight's 128-row box only), the output through the node's buffer slot. params = [mode, K, N,
        polled (0 / 1)[, L of skip_seq]] [, 0 x 5, 1: exchange epilogue of parts_split_over_gpus, 2: the node's own exchange
        buffer (exchange_bf16)]; map_slots = [weight map slot,
        activation map slot (-1: polled)]; buf_slots = [seq_lens of skip_seq] or none."""
        assert input.num_dims == 2 and weight.num_dims == 2 and weight.dim(1) == input.dim(1)
        assert output.num_dims == 2 and output.dim(1) == weight.dim(0) and weight.dim(0) % 128 == 0 and weight.dim(1) % 128 == 0
        mode, N, K, T, GPUS = COMBINE[combine], weight.dim(0), weight.dim(1), self._tokens(input.dim(0)), self.num_gpus
        assert inverse_rope is None or (output_mxfp8 and input_polled and K == 4096)
        assert not parts_split_over_gpus or (combine == "slots" and not input_polled and not output_mxfp8
                                              and skip_seq is None and not rows_split_over_gpus and not staged_rotated), \
            "parts_split_over_gpus needs a non-polled slots GEMM (hc_mix): per-task arithmetic and output layout unchanged"
        assert not exchange_bf16 or (combine == "slots" and not input_polled and not output_mxfp8
                                     and not parts_split_over_gpus and not rows_split_over_gpus
                                     and skip_seq is None and inverse_rope is None and not staged_rotated), \
            "exchange_bf16: a non-polled slots GEMM with one K part and the rows on one GPU"
        assert not output_mxfp8 or (((T == 1 or (os.environ.get("DSV41_MXA_TANY", "0") == "1" and T <= (32 if T <= 16 else 64)))
                                     and combine == "slots" and input_polled == (inverse_rope is not None)
                                     and not rows_split_over_gpus and skip_seq is None))
        if staged_rotated and not (output_mxfp8 and not input_polled and inverse_rope is None
                                   and (GPUS, K, N) == (8, 4096, 1024)):
            raise ValueError("staged rotated wo_a requires TP8 and clustered 1024 x 4096 BF16-to-MXFP8")
        self._dtypes("gemm_tile_layer", input=(input, bfloat16), weight=(weight, bfloat16),
                     output=(output, bfloat16 if exchange_bf16 else
                             uint8 if output_mxfp8 else {"add": int64, "store_bf16": bfloat16}.get(combine, float32)))
        if input_polled:
            from .compiler import graph_nodes, producer_of
            p = producer_of(input, graph_nodes(self))
            ready = (inverse_rope is not None and p is not None and p.name == "sparse_attn"
                     and len(p.params) > 9 and p.params[9] == 1)
            if p is None or p.info["buf"] < 0 or (not ready and p.info["out_buffer"](p)[1] != 0xFF):
                raise ValueError(f"gemm_tile_layer: a polled input needs a 0xFF-prefilled buffer or share-ready attention; it comes from "
                                 f"{p.name if p else 'the graph inputs'}")
            assert combine == "slots", "polled: the K parts in slots"
        assert skip_seq is None or (combine == "add" and not input_polled), "skip_seq: an \"add\" GEMM, not polled"
        # (LOCAL48, HC_MIX_LOCAL48, default off; C++ config.cuh) compact the sharded hc_mix's local slots
        # buffer to the 2 * NMIX = 48 columns hc_coef reads, mirroring J3's compact exchange buffer:
        # [K parts][T][48] fp32 (gemm_tile.cuh writes only cols < 48 at stride 48; hc_coef's gather copies
        # 48 columns at stride 48; hc_coef_task reads stride 48). Columns 48 .. 127 are never read.
        _local48 = bool(parts_split_over_gpus) and _flag_int("HC_MIX_LOCAL48", 0) == 1
        if _local48:
            assert _flag_int("HC_MIX_COMPACT48", 1) == 1 and N == 128 and combine == "slots", \
                "HC_MIX_LOCAL48: compact local hc_mix slots need combine='slots', HC_MIX_COMPACT48 and N == 128"
        _slots_cols = 48 if _local48 else N
        if exchange_bf16:   # [GPUS][T][N] bf16 in the exchange region, 0xFF (gather_f32 polls and re-arms it)
            out_buffer = lambda n: (GPUS * T * N * 2, 0xFF, True)
        elif combine == "slots" and input_polled and inverse_rope is None:   # this GPU's rows only: [K parts][T][N / GPUS] fp32 (gemm_tile.cuh, run_gemm_tile)
            assert rows_split_over_gpus and N % (128 * GPUS) == 0, "polled: the rows split over the GPUs, whole 128-row blocks"
            out_buffer = lambda n: (n.grid[1] * T * (N // GPUS) * 4, 0xFF, True)
        elif combine == "slots":   # [K parts][T][N] fp32 (HC_MIX_LOCAL48: [K parts][T][48]), 0xFF (the reader polls the slots and re-arms them)
            out_buffer = lambda n, _cols=_slots_cols: (n.grid[1] * T * _cols * 4, 0xFF, reader_rearms)
        elif combine == "add":     # [T][N] int64 fixed point, 0 before each launch
            out_buffer = lambda n: (T * N * 8, 0, False)
        elif combine == "store_bf16":   # [T][N] bf16, every value written each launch
            out_buffer = lambda n: (T * N * 2, -1, False)
        else:                      # [T][N] fp32, every value written each launch
            out_buffer = lambda n: (T * N * 4, -1, False)
        assert combine != "add" or N // 128 <= 32, "one counter per 128-row block, at most 32"
        tiles = K // 128
        if input_polled:
            parts = next(y for y in range(1, tiles + 1) if tiles % y == 0 and tiles // y <= ring_stages(T))
            params, map_slots = [mode, K, N, 1], [self._gemm_map(weight, (128,)), -1]
            changeable = {1: (128, 2, ring_stages(T))}
        else:
            parts = 1
            # The dedicated DSM stage writes the rotated BF16 activation to its node buffer.
            from .compiler import graph_nodes, producer_of
            p = producer_of(input, graph_nodes(self)) if os.environ.get("DSV41_SA_MEGA_DSM", "0") == "1" else None
            dsm_input = p is not None and p.name == "sparse_attn" and p.params[8:9] == [6]
            if staged_rotated and not (dsm_input and p.info["buf"] >= 0 and p.info["counter"] >= 0):
                raise ValueError("staged rotated wo_a requires a mode-6 attention producer")
            w_map = self._gemm_map(weight, (128, 64))
            a_map = (self._map("bf16", ("b", p.info["buf"], 0), (T, K, max(T, 8))) if dsm_input
                     else self._gemm_map(input, (max(T, 8),)))
            params, map_slots = [mode, K, N, 0], [w_map, a_map]
            changeable = ({} if exchange_bf16 else
                          {"store": {}, "store_bf16": {0: (64, 1, 2)}}.get(combine, {0: (64, 1, 2), 1: (128, 2, None)}))
        buf_slots = []
        mx_cluster = staged_rotated or (output_mxfp8 and os.environ.get("DSV41_WOA_CLUSTER", "0") == "1")
        cluster_params = None
        counters = {"slots": 0, "add": N // 128, "store": 1, "store_bf16": 1}[combine]
        if skip_seq is not None:
            self._dtypes("gemm_tile_layer", seq_lens=(skip_seq[0], int32))
            params = params + [skip_seq[1]]
            buf_slots = [self._tensor_slot(skip_seq[0])]
        if output_mxfp8:
            params += [0, 1]
            changeable = {1: (128, 2, ring_stages(T) if input_polled else None)}
            counters = 1 + N // 128
            stage_ready = staged_rotated or os.environ.get("DSV41_WOB_STAGE_READY", "0") == "1"
            share_ready = inverse_rope is not None and os.environ.get("DSV41_WOA_SHARE_READY", "0") == "1"
            params += [int(stage_ready), int(share_ready)]
            if stage_ready:
                counters += N // 128  # individual MXFP8 tile counters
            out_buffer = lambda n: (zq_bytes(T, N), -1, False)
            buf_slots = [] if staged_rotated else [self._scratch("woa_mx_parts", lambda n: n.grid[1] * N * 4)]
            if mx_cluster:
                assert (staged_rotated or share_ready) and stage_ready and GPUS == 8 and N == 1024
                parts, changeable = 8, {}
                if not staged_rotated:
                    map_slots[1] = self._map("bf16", ("b", p.info["buf"], 0), (T, K, 8))
                cluster_params = params + [2 if staged_rotated else 1]
                if staged_rotated:
                    params += [3]  # Invalid for execution: the compiler must select the clustered variant.
        if inverse_rope is not None:
            pos, freqs = inverse_rope
            self._dtypes("gemm_tile_layer", positions=(pos, int32), freqs=(freqs, float32))
            buf_slots += [self._tensor_slot(pos), self._tensor_slot(freqs)]
        if parts_split_over_gpus:
            # PARAMS[9] = 1 -> run_gemm_tile also multicasts each task's [T][N] fp32 tile of its K part (split y)
            # into the exchange buffer in BUF_SLOTS[0] (the local slots buffer keeps its baseline layout/bits,
            # or the compact-48 layout with HC_MIX_LOCAL48).
            assert len(params) == 4, "parts_split_over_gpus: slots GEMM with the default 4 params"
            params = params + [0] * 5 + [1]
        if exchange_bf16:
            # PARAMS[9] = 2 -> run_gemm_tile's epilogue writes bf16 into the node's own exchange buffer (SELF::buf,
            # [GPUS][T][N]) and writes no slots (the LM head's allreduce_send is not built; gather_f32 reads it).
            assert len(params) == 4, "exchange_bf16: slots GEMM with the default 4 params"
            params = params + [0] * 5 + [2]
        self._add_node("gemm_tile", (N // 128, parts, 1), block_dim, [input, weight, output],
                       [(-1, 1, -1), (0, 1, -1), (1, -1, -1)], params,
                       # K: at least 2 tiles of 128 per task (the two MMA issuers take the stages in turn, runtime.cuh issue_job;
                       # with one stage issuer 1 has no MMA and its stale accumulator would be added)
                       changeable_grid_dims=changeable, rows_split_over_gpus=rows_split_over_gpus, out_buffer=out_buffer,
                       exchange=exchange_bf16,
                       concurrent_along_axis=1 if mx_cluster else None, cluster_pair_params=cluster_params,
                       counters=counters, map_slots=map_slots, buf_slots=buf_slots,
                       parts_split_over_gpus=parts_split_over_gpus)
        idx = self.kn_graph.get_num_operators() - 1
        if parts_split_over_gpus:
            _mixcols = 48 if _flag_int("HC_MIX_COMPACT48", 1) else N   # (J3) hc_coef reads 2 * NMIX = 48 columns
            if _mixcols != N:
                assert N == 128, "HC_MIX_COMPACT48: the sharded hc_mix GEMM is N = 128 (48 of 128 columns read)"
            if _flag_int("HC_MIX_LOCAL48", 0) == 1:   # (LOCAL48) the local slots buffer is compact-48 too
                assert _mixcols == 48, "HC_MIX_LOCAL48 needs HC_MIX_COMPACT48"
            exslot = self._new_buf({
                "kind": "exchange", "node": idx, "name": "hc_mix_x",
                "fill": lambda n, T=T, _mixcols=_mixcols: (n.grid[1] * T * _mixcols * 4, 0xFF, True)})
            self._static_nodes[idx]["buf_slots"] = [exslot]
            self._static_nodes[idx]["shard_exch"] = exslot
        if staged_rotated:
            self._static_nodes[idx]["requires_cluster"] = True

    def scaled_gemm_tile_layer(
        self,
        input: DTensor,     # [T, K] e4m3 bytes (uint8): a group_quant node's output (then its fp32 scales [K / 128][T])
        weight: DTensor,    # [N, K] e4m3 bytes (uint8), in 128 x 128 pieces [N / 128][K / 128] (fp8_fp32scale_weights)
        weight_scales: DTensor,   # the checkpoint's fp32 block scales: [N / 128, K / 128], or [N / 256, K / 128, 2] (gate_up)
        output: DTensor,    # [T, N] fp32 ("add": int64 fixed point; "store_bf16": bf16; its buffer holds what `combine` says)
        combine: str = "add",   # as gemm_tile_layer: "slots", "add", "store" or "store_bf16" (a layer's final output)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare an FP8 GEMM with fp32 scales (tasks/scaled_gemm_tile.cuh).

        Task (x, y) computes 128 weight rows and K part y.
        Each piece has its own accumulator. The epilogue applies weight and activation scales before it adds the partial sums.
        Grid y divides K into parts of whole 128-column tiles. The "store" and "store_bf16" modes require one K part.
        The scale values come from the checkpoint. Their layout selects the scale for each weight row:
          BlockScales: [N / 128, K / 128], one scale per piece (pack_w2).
          GateUpScales: [N / 256, K / 128, 2], separate gate and up scales (pack_w13).
        A GateUpScales piece holds 64 gate rows, then 64 up rows.
        Tensor maps load weights and activations. Pointers load fp32 weight scales.
        Weight maps cover one or two pieces. Activation maps cover one or two K tiles, in both exchange sets.
        params = [mode, K, N, scale layout (0 BlockScales, 1 GateUpScales)].
        buf_slots = [weight scale buffer slot]. map_slots = [weight map slot, activation map slot].
        """
        from .compiler import graph_nodes, producer_of
        assert input.num_dims == 2 and weight.num_dims == 2 and weight.dim(1) == input.dim(1)
        mode, N, K, T = COMBINE[combine], weight.dim(0), weight.dim(1), self._tokens(input.dim(0))
        self._dtypes("scaled_gemm_tile_layer", input=(input, uint8), weight=(weight, uint8), weight_scales=(weight_scales, float32),
                     output=(output, {"add": int64, "store_bf16": bfloat16}.get(combine, float32)))
        assert output.num_dims == 2 and output.dim(0) == input.dim(0) and output.dim(1) == N and N % 128 == 0 and K % 128 == 0
        q = producer_of(input, graph_nodes(self))
        # The task reads the zq32 layout in the exchange region and waits for the counter of the producer. The producer is
        # a group_quant node, or a node with the same output (dsa_q_norm_quant).
        if q is None or not q.info["exchange"] or q.info["counter"] < 0 or q.info["out_buffer"](q)[0] != zq32_bytes(T, K):
            raise ValueError("scaled_gemm_tile_layer: the input must be the z_q output of a group_quant node (or of a node "
                             "with the same output: the zq32 layout in the exchange region, a counter of its tasks)")
        if any(n.name == "allreduce_send" and n.info["buf_slots"][0] == q.info["buf"] for n in graph_nodes(self)):
            raise ValueError("scaled_gemm_tile_layer: an allreduce_send node already re-arms this input after moe_experts; add the "
                             "scaled_gemm_tile node before it (allreduce_send_layer re-arms z_q only when moe_experts is its only reader)")
        dims = tuple(weight_scales.dim(i) for i in range(weight_scales.num_dims))
        layouts = {(N // 128, K // 128): 0, (N // 256, K // 128, 2): 1}
        if dims not in layouts:
            raise ValueError(f"scaled_gemm_tile_layer: weight scales {dims}, expected one of {list(layouts)}")
        layout = layouts[dims]
        assert combine != "add" or N // 128 <= 32, "one counter per 128-row block, at most 32"
        out_buffer = {"slots": lambda n: (n.grid[1] * T * N * 4, 0xFF, True),   # as gemm_tile_layer (not polled)
                      "add": lambda n: (T * N * 8, 0, False),
                      "store": lambda n: (T * N * 4, -1, False),
                      "store_bf16": lambda n: (T * N * 2, -1, False)}[combine]
        pieces = N // 128 * (K // 128)
        wmap = self._map("wblk8", ("t", weight), (pieces, 1))
        assert self._map("wblk8", ("t", weight), (pieces, 2)) == wmap + 1
        amap = None
        for kind, dims in (("act8", (K, T)), ("act8kt", (K, T, 2))):   # set 0, then set 1; the same maps as moe_experts' z_q
            for s in (0, 1):
                m = self._map(kind, ("x", q.info["buf"], 0, s), dims)
                amap = m if amap is None else amap
                assert m == amap + (2 if kind == "act8kt" else 0) + s, "scaled_gemm_tile: the four activation maps in consecutive slots"
        self._add_node("scaled_gemm_tile", (N // 128, 1, 1), block_dim, [input, weight, weight_scales, output],
                       # the input whole: each task waits until all group_quant tasks are counted
                       [(-1, -1, -1), (0, 1, -1), (-1, -1, -1), (1, -1, -1)], [mode, K, N, layout],
                       changeable_grid_dims={1: (128, 1, None)} if combine in ("slots", "add") else {},
                       out_buffer=out_buffer, counters={"slots": 0, "add": N // 128, "store": 1, "store_bf16": 1}[combine],
                       buf_slots=[self._tensor_slot(weight_scales)], map_slots=[wmap, amap])

    def topk_route_layer(
        self,
        input: DTensor,     # router logits [T, N] fp32: the E experts' rows, then padding (N >= E, e.g. a router padded to whole
                            # 128-row tiles)
        bias: DTensor,      # score correction bias [E] fp32
        output: DTensor,    # routing pairs [T, K x sub_experts + shared_experts] int64
        routed_scaling_factor: float = None,   # multiplies the routed weights (None: no scaling)
        sub_experts: int = 1,   # each expert is this many experts of the expert bank (its intermediate in parts): expert e gives
                                # the pairs (e sub_experts + j, weight), j < sub_experts
        shared_experts: int = 0,   # bank experts every token also gets, after its routed pairs: (E sub_experts + s, 1.0), s <
                                   # shared_experts (a shared expert run in the experts node's queue, e.g. GLM-5.3-Flash's as 2)
        valid_rows: int = None,    # the live rows (default all T): a serving framework's speculative verify step of fewer rows
                                   # than T; a row past them is not routed (its routed pairs: the shared experts, or expert 0,
                                   # at weight 0: no expert of its own is streamed)
        score_func: str = "sigmoid",   # "sigmoid" (K3, GLM) or "sqrtsoftplus" (DeepSeek-V4's gate, below)
        block_dim: tuple = (256, 1, 1),
        idle_row0: bool = False,   # (11-21, with valid_rows < T, no shared experts) an idle row's pairs: row 0's experts at
                                   # weight 0, not expert 0 (params[7] = 1: tasks/topk_route.cuh COPY0)
        runtime_rows: bool = False,  # (DSV41_ADAPT_RUNTIME_ROWS) live rows read at run time from a device int32 graph
                                   # tensor `rows` ([1]), one T-row build serving full and shorter live-row verify
                                   # steps (params[7] = 1 COPY0, params[8] = 1 RT_ROWS)
        rows: DTensor = None,      # [1] int32 graph tensor: live row count (1 .. T); buffer slot 1 (after bias)
    ):
        """Task t = token t: adds the router's partial sums of row t, top K ((output.dim(1) - shared_experts) / sub_experts)
        of the E experts (bias.dim(0)). params = [E, K], [E, K, the routed scaling factor as fp32 bits], with sub-experts [E, K,
        the scaling factor's bits (0: none), sub_experts], with shared experts [E, K, bits, sub_experts, shared_experts],
        with valid_rows < T [E, K, bits, sub_experts, shared_experts, valid_rows]; "sqrtsoftplus" adds a 7th param, 1 (0s in
        the unused places). "sqrtsoftplus" is DeepSeek-V4's Gate.forward as torch computes it (tasks/topk_route.cuh SCORE 1):
        scores sqrt(softplus(logit)), weights = scores / (sum + 1e-20) with the 6 scores summed in torch's order, and the pairs
        of a token sorted by expert id (the order MoE.forward adds the experts in); K must be 6."""
        T, E, DUP, SH = self._tokens(input.dim(0)), bias.dim(0), sub_experts, shared_experts
        self._dtypes("topk_route_layer", input=(input, float32), bias=(bias, float32), output=(output, int64))
        assert input.num_dims == 2 and input.dim(1) >= E and input.dim(1) % 4 == 0 and bias.num_dims == 1
        assert output.num_dims == 2 and output.dim(0) == T and DUP >= 1 and SH >= 0 and (output.dim(1) - SH) % DUP == 0
        if runtime_rows:
            assert rows is not None and SH == 0 and valid_rows is None and not idle_row0, \
                "runtime_rows: needs rows, no shared_experts/valid_rows/idle_row0"
            self._dtypes("topk_route_layer", rows=(rows, int32))
            assert rows.num_dims == 1 and rows.dim(0) == 1, "topk_route_layer: runtime_rows rows must be [1]"
        K = (output.dim(1) - SH) // DUP
        if routed_scaling_factor is not None and not (math.isfinite(routed_scaling_factor) and routed_scaling_factor > 0):
            # the kernel reads the fp32 bits 0 as "no scaling": 0.0 would not scale
            raise ValueError(f"topk_route_layer: routed_scaling_factor must be finite and > 0 (or None), not {routed_scaling_factor}")
        params = [E, K] if routed_scaling_factor is None else [E, K, float_bits(routed_scaling_factor)]
        if DUP > 1 or SH > 0:
            params = params + [0] * (3 - len(params)) + [DUP]
        if SH > 0:
            params.append(SH)
        if valid_rows is not None and valid_rows != T:
            if not 0 < valid_rows < T:
                raise ValueError(f"topk_route_layer: valid_rows {valid_rows} must be in 1 .. {T}")
            params = params + [0] * (5 - len(params)) + [valid_rows]
        if score_func == "sqrtsoftplus":
            # (13.ar.333) K = 3: the DSpark draft's dspark_num_experts_per_tok = 3
            if K not in (6, 3):
                raise ValueError(f"topk_route_layer: sqrtsoftplus takes K = 6 (or 3 for the DSpark draft; "
                                 f"torch's sum order is fitted for both), not {K}")
            params = params + [0] * (6 - len(params)) + [1]
        elif score_func != "sigmoid":
            raise ValueError(f"topk_route_layer: score_func 'sigmoid' or 'sqrtsoftplus', not {score_func!r}")
        if idle_row0:
            assert valid_rows is not None and valid_rows < T and SH == 0, "idle_row0: valid_rows < T, no shared experts"
            params = params + [0] * (7 - len(params)) + [1]
        if runtime_rows:
            params = params + [0] * (7 - len(params)) + [1]   # params[7] = 1: COPY0 idle rows
            params = params + [0] * (8 - len(params)) + [1]   # params[8] = 1: RT_ROWS (rows slot read at run time)
        _pairs_bytes = T * (K * DUP + SH) * 8 + (-T * (K * DUP + SH) * 8) % 16
        _rt = bool(runtime_rows)
        self._add_node("topk_route", (output.dim(0), 1, 1), block_dim,
                       [input, bias, output] + ([rows] if _rt else []),
                       [(0, -1, -1), (-1, -1, -1), (0, -1, -1)] + ([(-1, -1, -1)] if _rt else []), params,
                       # the pairs, u64, polled by every moe_experts task. (DSV41_SPEC_DRAFT_SMALL_GRID) a row count whose pairs are
                       # not whole 16-B words (T = 5, K = 3: 120 bytes): the host reset list takes only whole 16-B words (host.cuh
                       # static_host_reset), so the buffer is padded to the next one; the pairs themselves are the first T (K DUP + SH)
                       out_buffer=lambda n: (_pairs_bytes, 0xFF, False),
                       buf_slots=[self._tensor_slot(bias)] + ([self._tensor_slot(rows)] if _rt else []),
                       dry=True, cost_inputs=[0])   # adds the router's K parts

    def sum_quant_send_layer(
        self,
        input: DTensor,     # latent z [T, L] fp32
        output: DTensor,    # z_q [T, L] e4m3 bytes (uint8)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x = columns [128 x, 128 x + 128) of z: adds latent_down's partial sums, MXFP8, sends to every GPU. Divided among
        the GPUs like latent_down's rows. Its output (z_q, then its scale chunks) is in the exchange region: every GPU writes its
        columns into every GPU's copy; 0xFF before the first launch, re-armed by the node after moe_experts (allreduce_send).
        params = [L] (z's width)."""
        T, L = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("sum_quant_send_layer", input=(input, float32), output=(output, uint8))
        assert input.num_dims == 2 and output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, L) and L % 128 == 0
        self._add_node("sum_quant_send", (output.dim(1) // 128, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [L], rows_split_over_gpus=True,
                       out_buffer=lambda n: (zq_bytes(T, L), 0xFF, True), exchange=True, cost_inputs=[0])   # adds latent_down's K parts

    def group_quant_layer(
        self,
        input: DTensor,     # x [T, L] bf16: a graph input (each GPU has all of x), or a node's output (h_s of silu_and_mul)
        output: DTensor,    # z_q [T, L] e4m3 bytes (uint8)
        token_tiles: int = 1,   # each 128-column group in this many tasks of T / token_tiles tokens (grid y; a multiple of
                                # 8 tokens each): at T = 64 a task of all tokens quantizes 8 tokens a warp, on L / 128 SMs
        block_dim: tuple = (256, 1, 1),
    ):
        """Quantize one 128-column group per task, with a separate scale for each token.

        Use s = max(amax, 1e-10) / 448 and q = e4m3(x / s).
        Store z_q in this GPU's exchange region, followed by fp32 scales [L / 128][T].
        Before each launch, fill the output with 0xFF for scaled_moe_experts to poll.
        Each task increments the completion counter after all its stores.
        scaled_gemm_tile waits for all these tasks before its TMA loads.
        params = [L]. buf_slots = [x's buffer slot], or [-1] if a node produces x.
        """
        from .compiler import graph_nodes, producer_of
        T, L = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("group_quant_layer", input=(input, bfloat16), output=(output, uint8))
        assert input.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, L) and L % 128 == 0
        p = producer_of(input, graph_nodes(self))
        if p is not None and (p.info["buf"] < 0 or p.info["counter"] < 0 or p.info["exchange"]):
            raise ValueError(f"group_quant_layer: x from {p.name}: it must be a node's output buffer on this GPU (not in the "
                             f"exchange region) whose node counts its tasks")
        assert token_tiles == 1 or (T % token_tiles == 0 and T // token_tiles % 8 == 0)
        self._add_node("group_quant", (L // 128, token_tiles, 1), block_dim, [input, output],
                       # x from a node: each task waits until all its tasks are counted
                       [(1, -1, -1) if p is None else (-1, -1, -1), (1, -1, -1)], [L],
                       out_buffer=lambda n: (zq32_bytes(T, L), 0xFF, False), exchange=True,
                       counters=1, buf_slots=[-1 if p is not None else self._tensor_slot(input)])

    def act_quant_layer(
        self,
        input: DTensor,     # x [T, K]: bf16, a graph input; or fp32, a gemm_fp8_tile node's output in slots (its K parts)
        output: DTensor,    # x_q [T, K] e4m3 bytes (uint8)
        block_dim: tuple = (256, 1, 1),
        swiglu_limit: float = None,   # x = SwiGLU of a gemm_fp8_tile's gate | up K parts, clamped at this limit (below)
        poll: bool = False,   # (11-20) x a graph tensor 0xFF before the launch, written in it (engram_rows): polled, re-armed
        ghost: bool = False,  # (DSV41_STATIC_QUANT_IN_COMBINE) no task: the kernel before's hc_post_combine writes this buffer
        prewait_warm: bool = False,  # (K3, DSV41_XQ_PREWAIT_WARM / K3MOE, DSV41_MOE_XQ_PREWAIT_WARM) graph-input x_q only: dry pass + its own deferred PDL wait
    ):
        """Task (t, y) = token t, columns [y K / C, (y + 1) K / C) (default C = 1 for x a graph input, K / 2048 for a GEMM's K
        parts): DeepSeek-V4.1's act_quant of row t (per 32 columns a power-of-2 scale, e8m0), into the node's buffer
        (x_q, then its scale chunks: per 128 columns 4 scale bytes per row, the layout gemm_fp8_tile's MMA reads; every byte
        written each launch); the node's counter counts the tasks. x a graph input (read by pointer), or a GEMM's K parts
        (wo_a's output before wo_b), added in part order (polled) and rounded to bf16 first. params = [K].
        prewait_warm (K3): a graph-input node whose first task on an SM runs a no-load stand-in pass before the deferred
        PDL wait (dry=True, tasks/act_quant.cuh ACT_XQ_PREWAIT; static_schedule.xq_prewait_dry).
        swiglu_limit L: input = a gemm_fp8_tile's K parts [T, 2 I] of gate (columns [0, I)) and up ([I, 2 I)); x = bf16(silu(
        min(gate, L)) * clamp(up, -L, L)) with gate and up rounded to bf16 first (model.py Expert.forward, the shared expert);
        output [T, K], K >= I a multiple of 256 (the next GEMM's K), columns [I, K) zero. One task per token. params = [K, I, L's
        fp32 bits]."""
        T, K = self._tokens(input.dim(0)), input.dim(1)
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if swiglu_limit is not None:   # tasks/act_quant.cuh act_quant_swiglu_task
            I, KO = K // 2, output.dim(1)
            if p is None or p.name != "gemm_fp8_tile" or p.params[0] != COMBINE["slots"]:
                raise ValueError("act_quant_layer: with swiglu_limit, x must be a gemm_fp8_tile node's output in slots")
            self._dtypes("act_quant_layer", input=(input, float32), output=(output, uint8))
            assert input.num_dims == 2 and output.num_dims == 2 and output.dim(0) == T and K == 2 * I
            assert I % 32 == 0 and KO % 256 == 0 and I <= KO, "whole 32-column groups of h; K: whole warps of 8 columns"
            assert math.isfinite(swiglu_limit) and swiglu_limit > 0
            at_most_parts(p, 10)   # tasks/act_quant.cuh: at most 10 K parts
            self._add_node("act_quant", (T, 1, 1), block_dim, [input, output], [(0, -1, -1), (0, -1, -1)],
                           [KO, I, float_bits(swiglu_limit)], out_buffer=lambda n: (zq_bytes(T, KO), -1, False), counters=1,
                           cost_inputs=[0], dry=True)
            return
        if ghost:
            # (DSV41_STATIC_QUANT_IN_COMBINE) x_q is written by the kernel before: the hc_post_combine that writes x also
            # quantizes it (tasks/hc_post_combine.cuh HCP_WRITE_XQ), into this node's buffer. So the node keeps its output
            # buffer (its consumers' maps and pointer) and has NO tasks and NO counter here (counter < 0 in the kernel:
            # gemm_fp8_tile and swiglu_moe_experts then wait for nothing -- the CTA's griddepcontrol.wait is past).
            # x stays an input of the node (the graph's record; the node never runs)
            assert p is None and not poll, "act_quant_layer: ghost with x a graph input (written by the kernel before)"
            self._dtypes("act_quant_layer", input=(input, bfloat16), output=(output, uint8))
            assert input.num_dims == 2 and output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, K)
            # the grid is that of the by-pointer act_quant (a plan may still regrid it: whole warps of 512 columns)
            self._add_node("act_quant", (T, 1, 1), block_dim, [input, output], [(0, 1, -1), (0, 1, -1)], [K],
                           changeable_grid_dims={1: (512, 1, None)},
                           out_buffer=lambda n: (zq_bytes(T, K), -1, False), counters=0,
                           buf_slots=[self._tensor_slot(input)])
            # (the x slot is never read by the kernel: it keeps "x" a tensor this kernel's host can rebind, which
            # the chain does for every kernel -- dsv41_static_layer._bind_x)
            self._static_nodes[self.kn_graph.get_num_operators() - 1]["ghost"] = True
            return
        if poll:   # (x written by engram_rows' multicast stores: polled, no wait on a node)
            assert p is None or p.name == "engram_rows", "act_quant_layer: poll with x a graph tensor or engram_rows' output"
            p = None
        nc = 2048   # a task's columns (the parts path: whole 128-column blocks, at most one pass of 2048)
        # A GEMM's K parts in slots (gemm_tile: params [mode, K, N, polled], the same slots layout and the same params
        # 0/2 act_quant.cuh reads): the parts path. Any other input is read by pointer, including a NODE's bf16 [T, K]
        # output -- the fused graph's MoE x is the attention's mHC post (FINDINGS 12.49), and the wait on that node
        # comes from the input map's slices (a task's token is the dim the grid cuts), not from `poll`.
        fused = p is not None and p.name in ("gemm_fp8_tile", "gemm_tile") and p.params[0] == COMBINE["slots"]
        if fused:
            self._dtypes("act_quant_layer", input=(input, float32), output=(output, uint8))
            # the widest whole-128-block slice of K that divides it: 2048 normally, but attention's wo_a output is only
            # G OL columns (TP4 2048, TP8 1024) and tasks/act_quant.cuh runs any NC of whole 128-column blocks
            nc = next(n for n in (2048, 1024, 512, 256, 128) if K % n == 0)
            buf_slots = []
            at_most_parts(p, 10)   # tasks/act_quant.cuh: at most 10 K parts
        else:               # tasks/act_quant.cuh reads x by pointer
            self._dtypes("act_quant_layer", input=(input, bfloat16), output=(output, uint8))
            buf_slots = [self._tensor_slot(input)]
        assert input.num_dims == 2 and output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, K)
        assert fused or K % 512 == 0   # tasks/act_quant.cuh: 16 columns per thread, 2 per 32-column group, whole warps
        assert not prewait_warm or (p is None and not poll), \
            "act_quant_layer: prewait_warm needs the graph-input act_quant (not fused, not polled)"
        if not fused:         # (token, column slice): slices of whole warps' 512 columns; default one per token
            grid, maps, changeable = (T, 1, 1), [(0, 1, -1), (0, 1, -1)], {1: (512, 1, None)}
        else:                 # (token, column slice): a task polls only its columns' K parts; slices of whole 128-column blocks
            grid, maps, changeable = (T, K // nc, 1), [(0, 1, -1), (0, 1, -1)], {1: (nc, 1, None)}
        self._add_node("act_quant", grid, block_dim, [input, output], maps, [K] + ([0, 0, 1] if poll else []),
                       changeable_grid_dims=changeable,
                       out_buffer=lambda n: (zq_bytes(T, K), -1, False), counters=1, buf_slots=buf_slots,
                       cost_inputs=[0] if fused else [],   # adds the GEMM's K parts
                       dry=fused or prewait_warm)   # K parts: its first task on an SM runs once dry while the parts are on their way

    def gemm_fp8_tile_layer(
        self,
        input: DTensor,           # x_q [T, K] e4m3 bytes (uint8): an act_quant or q_norm node's output (x_q, then its scale chunks)
        weight: DTensor,          # [N, K] e4m3 bytes (uint8)
        weight_scales: DTensor,   # [N / 128, K / 128, 512] uint8: per 128 x 128 tile its scale chunk (w8_scale_chunks)
        output: DTensor,          # [T, N] fp32 ("add": int64 fixed point; its buffer holds what `combine` says, as gemm_tile_layer's)
        combine: str = "slots",   # how the K parts are combined (core.cuh Combine), as gemm_tile_layer's
        groups: int = 1,          # G > 1: x_q [T, G K]; group g's N / G weight rows times x_q's columns [g K, (g + 1) K) (wo_a)
        weights_after: DTensor = None,   # a node's output: the weight loads wait until that node finished a task (timing only)
        block_dim: tuple = (256, 1, 1),
        tap: DTensor = None,      # fused act_quant: a graph tensor that gets x_q in act_quant's layout (for the checks)
        publish: bool = False,    # output is the peer mailbox [num_gpus * T, N] bf16
        warp_mxfp8: bool = False, # B=1 wo_b: fragment-packed weight, register MMA, same mailbox
        swiglu_limit: float = None,  # B=1 shared down: fuse clamped SwiGLU and MXFP8 from split gate/up
        producer_quant: bool = False,  # native wo_a: last split owns BF16 -> MXFP8
        weight_valid_k: int = None,  # w8kt map global K bytes when fewer than K (stored columns after are zeros)
    ):
        """Task (x, y) = weight rows [128 x, 128 x + 128) times K part y: DeepSeek-V4.1's fp8_gemm (e4m3 x e4m3, a weight scale per
        32 x 32 block and an activation scale per token and 32 columns, applied by the MMA; fp32 accumulation). Default grid: K in
        1 part; the compiler may change grid y (K parts) in whole 256-column pieces
        (a ring stage holds 2 K tiles of 128), at least 2 per task ("store": one K part, no options). 128-row tasks only (the
        block-scaled MMA has M = 128). The weight, its scale chunks, x_q and x_q's scale chunks reach the task through tensor maps
        (map slots in Maps::m, each box 2 K tiles), the output through the node's buffer slot. Grouped (G > 1, wo_a: model.py
        L788-789, einsum "bsgd,grd->bsgr" over o's G groups of heads): a task of group g's rows reads x_q from column g K on.
        weights_after: the loads of
        the weights wait until that tensor's node finished a task, so that the launch's first microseconds of HBM go to the
        nodes on the way to x_q; a timing hint, not a dependency. Fused act_quant (input fp32: a gemm_fp8_tile node's K parts
        in slots, wo_a's before wo_b): no act_quant node between the GEMMs; each task adds the parts of its own K slice
        (polled) and quantizes them as act_quant does, into its shared memory. params = [mode, K, N, G] (+ [W] with W = that
        node's counter + 1; + [W, 1] fused)."""
        fold = swiglu_limit is not None
        assert input.num_dims == 2 and weight.num_dims == 2
        assert fold or weight.dim(1) * groups == input.dim(1)
        assert output.num_dims == 2 and output.dim(1) == weight.dim(0)
        mode, N, K, T = COMBINE[combine], weight.dim(0), weight.dim(1), self._tokens(input.dim(0))
        KA = groups * K   # x_q's width
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        # fused act_quant: x is a GEMM node's K parts in slots (fp32, wo_a's before wo_b; gemm_fp8_tile's, or gemm_tile's when
        # wo_a runs in bf16 -- §10 of FINDINGS_correctness.md, the same [K parts][T][N] fp32 layout and the same params[0]/[2]):
        # each task adds and quantizes its own K slice of x (tasks/gemm_fp8_tile.cuh fp8_fused_act) instead of an act_quant node
        mx_epilogue = p is not None and p.name == "gemm_tile" and len(p.params) > 5 and p.params[5] == 1
        pq_input = p is not None and p.info.get("producer_quant", False)
        fused = (p is not None and p.name in ("gemm_fp8_tile", "gemm_tile")
                 and p.params[0] == COMBINE["slots"] and not mx_epilogue and not pq_input)
        if producer_quant and ((T, self.num_gpus, N, K, groups, combine) !=
                              (6, 8, 1024, 4096, 1, "slots") or fused or publish or
                              warp_mxfp8 or tap is not None or fold):
            raise ValueError("producer quant: native T6 TP8 4096->1024 slots only")
        if os.environ.get("DSV41_G8_DIAG", "0") == "1":
            # the exact operands of gemm_fp8_tile.cuh's x_q static_assert, evaluated here so
            # that one build names the failing clause instead of nvcc's line number.
            def _g8(v):
                if v is None:
                    return "graph-input"
                inf = getattr(v, "info", {}) or {}
                return ("%s grid=%s params=%s counter=%s buf=%s"
                        % (v.name, tuple(v.grid), tuple(v.params), inf.get("counter"), inf.get("buf")))
            _prm = list(p.params) if p is not None else []
            _p_x = _prm[0] if len(_prm) > 0 else -1
            _p_y = _prm[1] if len(_prm) > 1 else -1
            _pc = (p.info or {}).get("counter", -1) if p is not None else -1
            _pb = (p.info or {}).get("buf", -1) if p is not None else -1
            _px = p.grid[0] if p is not None else -1
            _why = []
            if not fused and p is not None:
                if _pc is None or _pc < 0:
                    _why.append("counter<0")
                if _pb is None or _pb < 0:
                    _why.append("buf<0")
                if _px != T:
                    _why.append("producer_x=%d!=T=%d" % (_px, T))
                if _p_x != groups * K and _p_x * _p_y != groups * K:
                    _why.append("width=%d not G*K=%d" % (_p_x, groups * K))
            print("[g8d] %s N=%d K=%d G=%d T=%d fused=%d producer[%s] %s"
                  % ("FAIL" if _why else "ok", N, K, groups, T, int(fused),
                     ",".join(_why) if _why else "clauses-hold", _g8(p)), flush=True)
        self._dtypes("gemm_fp8_tile_layer", input=(input, float32 if fused else uint8), weight=(weight, uint8),
                     weight_scales=(weight_scales, uint8),
                     output=(output, uint8 if producer_quant else bfloat16 if publish and output.dtype != float32 else int64 if combine == "add" else float32))
        assert N % 128 == 0 and K % 256 == 0 and K >= 512, "128-row tasks; K in stages of 2 tiles of 128, at least 2 per task"
        assert groups >= 1 and N % (128 * groups) == 0, "groups of whole 128-row blocks"
        assert weight_valid_k is None or (weight_valid_k % 128 == 0 and 0 < weight_valid_k <= K), \
            f"gemm_fp8_tile_layer: weight_valid_k {weight_valid_k} not a whole 128-byte tile count in 1 .. {K}"
        assert weight_scales.num_dims == 3 and (weight_scales.dim(0), weight_scales.dim(1), weight_scales.dim(2)) == \
            (N // 128, K // 128, SF_CHUNK)
        # the same output layout; the width: act_quant's and q_norm's params[0], sparse_attn's H D (tasks/gemm_fp8_tile.cuh);
        # fused: the GEMM's N
        width = {"act_quant": lambda: p.params[0], "q_norm": lambda: p.params[0],
                 "sparse_attn": lambda: p.params[0] * p.params[1], "gemm_fp8_tile": lambda: p.params[2],
                 "gemm_tile": lambda: p.params[2]}   # bf16 wo_a's K parts: the same params[0]/[2] meanings
        if fold:
            if (T, self.num_gpus, N) != (1, 8, 5120) or (input.dim(1), K) not in ((640, 512), (1152, 768)) or \
                    not fused or p.name != "gemm_fp8_tile" or combine != "slots" or groups != 1 or \
                    publish or warp_mxfp8 or tap is not None or not math.isfinite(swiglu_limit) or swiglu_limit <= 0:
                raise ValueError("shared SwiGLU fold requires B=1 TP8 or TP4 shared GEMMs on eight GPUs")
        elif p is None or p.name not in width or (p.name in ("gemm_fp8_tile", "gemm_tile") and not (fused or mx_epilogue or pq_input)) or width[p.name]() != KA:
            raise ValueError(f"gemm_fp8_tile_layer: x_q must be an act_quant, q_norm or sparse_attn node's output of width {KA}, "
                             f"or a gemm_fp8_tile node's K parts in slots; it comes from {p.name if p else 'the graph inputs'}")
        assert tap is None or (fused and tap.num_dims == 1 and tap.dim(0) == zq_bytes(T, KA)), \
            "tap: fused act_quant only, act_quant's layout (x_q, then its scale chunks)"
        if fused:
            assert groups == 1, "fused act_quant: one group"
            at_most_parts(p, 10 if fold else 4)  # shared fold uses the baseline SwiGLU part reducer
            # no one reader re-arms x's parts now (every task of a K slice polls them): the launch's resets fill them
            nbytes = lambda n, N=p.params[2]: (n.grid[1] * T * N * 4, 0xFF, False)
            p.info["out_buffer"] = nbytes
            self._bufs[p.info["buf"]]["fill"] = nbytes
        if combine == "slots":     # [K parts][T][N] fp32, 0xFF (the reader polls the slots and re-arms them)
            out_buffer = lambda n: (n.grid[1] * T * N * 4, 0xFF, True)
        elif combine == "add":     # [T][N] int64 fixed point, 0 before each launch
            out_buffer = lambda n: (T * N * 8, 0, False)
        else:                      # [T][N] fp32, every value written each launch
            out_buffer = lambda n: (T * N * 4, -1, False)
        assert combine != "add" or N // 128 <= 32, "one counter per 128-row block, at most 32"
        if publish:
            GPUS = self.num_gpus
            # (13.ar.602) T == 6: the native verify chain's wo_b publishes into the
            # mailbox from its epilogue (DSV41_WOB_EPI_PUBLISH); same 16-B bf16
            # vectors, same bits as sum_store's send.
            assert GPUS == 8 and T in (1, 6) and combine == "slots"
            assert output.dim(0) == GPUS * T, "mailbox output: [num_gpus * T, N] bf16"
            element_bytes = 4 if output.dtype == float32 else 2
            out_buffer = lambda n: (GPUS * T * N * element_bytes, 0xFF, True)  # re-armed by hc_post_combine
        if warp_mxfp8:
            assert publish and not fused and groups == 1 and (p.name == "act_quant" or mx_epilogue) and tap is None
            assert not (p is not None and p.info.get("ghost")), "gemm_fp8_tile_layer: warp MXFP8 wo_b with a counted x_q"
            # Graph dimensions stay logical; the device reads fragment-packed weight bytes.
            map_slots = []
        else:
            if weight_valid_k is None:
                wmap = self._map("w8kt", ("t", weight), (K, N, 2))
            else:
                wmap = self._map("w8kt", ("t", weight), (K, N, 2, N, int(weight_valid_k) // 128))
            map_slots = [wmap, self._map("sf", ("t", weight_scales), ((N // 128) * (K // 128), 2))]
            if not fused:
                map_slots += [self._map("act8kt", ("t", input), (KA, T, 2)), self._map("sf", ("b", p.info["buf"], T * KA), (KA // 128, 2))]
        # the scales: grid x cuts their row blocks; grid y not (its unit of 256 columns does not cut K / 128 chunks), and as a
        # graph input they have no producer to wait for. x_q: a task waits for all of its producer's tasks (its counter), so
        # that it depends on all of them (x_q whole); fused: on the K parts of its own K slice (polled)
        whole = not fused or fold   # shared down reads both halves of all gate/up parts
        wafter = 0
        if weights_after is not None:
            nodes = graph_nodes(self)
            pa = producer_of(weights_after, nodes)
            if pa is not None and pa.info.get("ghost"):
                weights_after = None   # (DSV41_STATIC_QUANT_IN_COMBINE) x_q has no task here: no "after its first task"
            else:
                assert pa is not None and pa.info["counter"] >= 0, "weights_after: a node's output, the node with a counter"
            # the wait is no dependency the compiler sees: that node must be an ancestor (every plan the deadlock check
            # accepts then runs its tasks before this node's)
            seen, todo = set(), [input]
            while todo:
                q = producer_of(todo.pop(), nodes)
                if q is not None and q.graph_idx not in seen:
                    seen.add(q.graph_idx)
                    todo += q.inputs
            assert pa.graph_idx in seen, "weights_after: a node this GEMM depends on"
            wafter = pa.info["counter"] + 1
        params = [mode, K, N, groups] + ([0, 0, 1] if warp_mxfp8 else [wafter, 1] if fused else [wafter] if wafter else [])
        if fold:
            params += [0, 0, float_bits(swiglu_limit)]  # slots 6/7 remain reserved for warp MXFP8
        if producer_quant:
            params = [mode, K, N, groups, wafter, 0, 0, 0, 0, 1]
            out_buffer = lambda n: (zq_bytes(T, N), -1, False)
        pq_scratch = [self._scratch("woa_earlier_parts", lambda n: (n.grid[1] - 1) * T * N * 4)] if producer_quant else []
        weight_ptrs = [self._tensor_slot(weight), self._tensor_slot(weight_scales)] if warp_mxfp8 else []
        wob_cluster = int(os.environ.get("DSV41_WOB_CLUSTER", "0")) if warp_mxfp8 else 0
        if wob_cluster not in (0, 1, 2) or (wob_cluster == 2 and (N, K) != (5120, 1024)):
            raise ValueError(f"unsupported wo_b cluster mode {wob_cluster} for N={N}, K={K}")
        native_wob = wob_cluster == 2
        grid = (N // 64, 4, 1) if native_wob else (N // 128, 1, 1)
        self._add_node("gemm_fp8_tile", grid, block_dim, [input, weight, weight_scales, output],
                       [(-1, -1, -1) if whole else (-1, 1, -1), (0, 1, -1),
                        (-1 if native_wob else 0, -1, -1), (1, -1, -1)], params,
                       # Native wo_b has a fixed four-way split and packs scales in 128-row chunks.
                       changeable_grid_dims={1: (256, 2, RING_STAGES // 2 if fused else None)}
                       if combine != "store" and not native_wob and not fold else {},
                       cluster_pair_params=params + [wob_cluster] if wob_cluster else None,
                       cluster_rank_axes=((0, 2), (1, 4)) if native_wob else ((0, 4), (1, 2)) if wob_cluster else (),
                       out_buffer=out_buffer, exchange=publish,
                       counters=1 + N // 128 if producer_quant else N // 128 if publish else {"slots": 0, "add": N // 128, "store": 1}[combine],
                       map_slots=map_slots,
                       # Publish reserves slot 0 for the optional fused-activation tap.
                       buf_slots=([self._tensor_slot(tap) if tap is not None else -1] if tap is not None or publish else []) +
                                 # (13.ar.602) the full [K parts][T][N] slots, the legacy wo_b_part
                                 # name and bits (every split stores; the last publishes too).
                                 ([self._scratch("wo_b_part", lambda n: n.grid[1] * T * N * 4)]
                                  if publish else []) + weight_ptrs + pq_scratch,
                       cost_inputs=[0] if fused else [],   # fused: adds x's K parts
                       dry=fused)   # fused: `warm` lets a task copy the previous one's x_q
        if producer_quant:
            info = self._static_nodes[self.kn_graph.get_num_operators() - 1]
            info["producer_quant"] = True
            info["publish_split_k"] = True  # compiler adds last-split -> earlier-part dependencies
            info["changeable_grid_dims"] = {1: (256, 8, 8)}  # unchanged 2048 K/part
        if publish:
            info = self._static_nodes[self.kn_graph.get_num_operators() - 1]
            info["publish_split_k"] = True
            if native_wob:
                info["requires_cluster"] = True

    def q_norm_layer(
        self,
        input: DTensor,     # wq_a's output [T, K] fp32: a gemm_fp8_tile node's K parts in slots
        gamma: DTensor,     # q_norm's weight [K] bf16
        output: DTensor,    # qr_q [T, K] e4m3 bytes (uint8)
        eps: float = 1e-20,   # norm_eps
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's q_norm and the act_quant of its output (wq_b's linear quantizes qr): wq_a's K parts
        added (polled), rounded to bf16, RMSNorm (gamma, eps), act_quant's formula per 32 columns; into the node's buffer as
        act_quant's (qr_q, then its scale chunks), read by the wq_b GEMMs; the node's counter counts the tasks. params = [K, eps
        (fp32 bits)]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "gemm_fp8_tile" or p.params[0] != COMBINE["slots"]:
            raise ValueError(f"q_norm_layer: the input must be a gemm_fp8_tile node's output in slots; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        at_most_parts(p, 10)   # tasks/q_norm.cuh: at most 10 K parts
        T, K = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("q_norm_layer", input=(input, float32), gamma=(gamma, bfloat16), output=(output, uint8))
        assert gamma.num_dims == 1 and gamma.dim(0) == K and (output.dim(0), output.dim(1)) == (T, K)
        assert K % 256 == 0 and K <= 2048   # tasks/q_norm.cuh: 8 columns per thread, 256 per warp, at most 8 warps
        self._add_node("q_norm", (T, 1, 1), block_dim, [input, gamma, output], [(0, -1, -1), (-1, -1, -1), (0, -1, -1)],
                       [K, float_bits(eps)], out_buffer=lambda n: (zq_bytes(T, K), -1, False), counters=1,
                       buf_slots=[self._tensor_slot(gamma)], cost_inputs=[0],   # adds wq_a's K parts
                       dry=True)   # its first task on an SM runs once dry while wq_a's parts are on their way

    def kv_post_layer(
        self,
        input: DTensor,       # wkv's output [T, D] fp32: a gemm_fp8_tile node's K parts in slots
        gamma: DTensor,       # kv_norm's weight [D] bf16
        positions: DTensor,   # [T] int32: each token's position
        freqs: DTensor,       # [rows, RD / 2, 2] fp32: this layer's RoPE table (cos, sin per pair), freqs_cis as real
        output: DTensor,      # the window cache [T, W, D + D / 32] uint8: per row D e4m3 bytes, then D / 32 e8m0 scales. Its
                              # rows are read as one list, so a serving layer rebinds it to the framework's pool
        window_loc: DTensor = None,   # [T] int32: each token's row of that list (a graph tensor, set before the launch)
        eps: float = 1e-20,   # norm_eps
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's window K (model.py _window_kv): wkv's K parts added (polled), rounded to bf16,
        RMSNorm (gamma, eps) -> bf16, RoPE at the token's position p on the last RD columns -> bf16, act_quant's formula per 32
        columns into row window_loc[t] of the window cache (the official keeps the bf16 dequantization of the same bytes). The
        cache is a graph tensor kept across launches, written by pointer (only that row). The node's counter t counts token t's
        task. params = [D, W, RD, eps (fp32 bits)]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "gemm_fp8_tile" or p.params[0] != COMBINE["slots"]:
            raise ValueError(f"kv_post_layer: the input must be a gemm_fp8_tile node's output in slots; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        at_most_parts(p, 10)   # tasks/kv_post.cuh: at most 10 K parts
        T, D = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("kv_post_layer", input=(input, float32), gamma=(gamma, bfloat16), positions=(positions, int32),
                     freqs=(freqs, float32), output=(output, uint8), window_loc=(window_loc, int32))
        W, RD = output.dim(1), 2 * freqs.dim(1)
        assert D == 512 and RD == 64   # tasks/kv_post.cuh: 8 columns per thread (threads 0..63); RoPE on threads 56..63
        assert gamma.num_dims == 1 and gamma.dim(0) == D
        assert positions.num_dims == 1 and positions.dim(0) == T and freqs.num_dims == 3 and freqs.dim(2) == 2
        mega = output.dim(2) == 584
        assert output.num_dims == 3 and (output.dim(0), output.dim(2)) in ((T, D + D // 32), (T, 584)) and W >= 1
        assert not mega or W == 128
        assert window_loc.num_dims == 1 and window_loc.dim(0) == T
        self._add_node("kv_post", (T, 1, 1), block_dim, [input, gamma, positions, freqs, output],
                       [(0, -1, -1), (-1, -1, -1), (0, -1, -1), (-1, -1, -1), (0, -1, -1)],
                       [D, W, RD, float_bits(eps)] + ([1] if mega else []),
                       counters=T, buf_slots=[self._tensor_slot(gamma), self._tensor_slot(positions), self._tensor_slot(freqs),
                                              self._tensor_slot(output), self._tensor_slot(window_loc)], cost_inputs=[0])   # adds wkv's K parts

    def sparse_attn_layer(
        self,
        q: DTensor,             # q [T, H * D] fp32: wq_b's output in slots (a gemm_fp8_tile node's 1 or 2 K parts); its bf16
                                # rounding and RoPE are done here
        window_cache: DTensor,  # [T, W, D + D / 32] uint8: a kv_post node's output (the graph tensor it writes)
        positions: DTensor,     # [T] int32: each token's position
        freqs: DTensor,         # [rows, RD / 2, 2] fp32: this layer's RoPE table (cos, sin per pair), freqs_cis as real
        attn_sink: DTensor,     # [H] fp32
        output: DTensor,        # o [T, H * D]: bf16 values (output_bf16), or e4m3 bytes (uint8) + its scale chunks
        output_bf16: bool = False,       # write o as plain bf16 instead of act_quant's e4m3 + scale chunks: SGLang's wo_a
                                          # is a bf16 linear when the checkpoint's wo_a scale layout is not 128 x 128
                                          # (wo_a_fp8_gemm_enabled dequantizes wo_a to bf16 at load), so o is not
                                          # quantized there; the quantized path loses ~1.7% of |o| (3.8% of the sublayer
                                          # output) against SGLang
        window_rows: DTensor = None,      # [T, W] int32: the rows of window_cache (as one list) of positions p, p - 1, ..: a
                                          # graph tensor, set before the launch
        compress_cache: DTensor = None,   # [T, CAP, 288] uint8: the group's compressed KV, per row 512 e2m1 (low nibble
                                          # first) then 32 e4m3 scales (one per 16); a graph tensor read by pointer
        compress_pages: DTensor = None,   # [T, CAP / 128] int32: position j at row pages[t][j / 128] * 128 + j % 128 of compress_cache
        compress_idx: DTensor = None,     # [T, NC] int32: the compressed rows each token attends to after its window, in the
                                          # list's order (the indexer's: ascending), -1 padded; a graph tensor
        block_dim: tuple = (256, 1, 1),
        window_lengths: DTensor = None,   # mode 6: [T] int32, valid prefix of window_rows
        compress_lengths: DTensor = None, # mode 6 sparse: [T] int32, prefix bound for compress_idx
        draft_rows: DTensor = None,       # draft-only [T,5] int32: window-cache row IDs, attention order, -1 padded
        draft_history_len: DTensor = None, # draft-only [T] int32: valid newest-first history prefix in window_rows
    ):
        """Task (t, g): token t, heads [16 g, 16 g + 16): DeepSeek-V4.1's attention in a decode step: sparse_attn over the
        window, then (compress_cache and compress_idx, the compressed layers) the NC = 512 compressed rows of compress_idx (the
        official's list, model.py L775-779: window, then the compressed ids; blocks of 64, arithmetic as kernel.py's),
        o / (sum + exp(sink - max)), the inverse RoPE at the token's position, act_quant's formula per 32 columns (model.py
        L781-787); into the node's buffer as act_quant's (o_q, then its scale chunks), read by wo_a. The node's counter counts
        the tasks. params = [H, D, W, RD, softmax scale D^-0.5 (fp32 bits)] (+ [NC, CAP] with compressed KV). The compressed
        inputs are graph tensors read by pointer, not the node's inputs: they must be ready before the launch (a Reuse layer's
        group state). When no node writes them (a Reuse layer) and H >= 64, each compressed row is dequantized once per token: the
        token's tasks split the pairs, into a scratch buffer, while q is on its way (sparse_attn.cuh sa_bf16k). With compressed KV
        and H < 64 (fewer tasks per token than pairs: TP2, TP4) the grid is (T, H / 16, 1 + NC / 128): task (t, g, s) pair s of the
        list alone, then the group's tasks exchange their partials and each combines a share (sparse_attn.cuh, split)."""
        from .compiler import graph_nodes, producer_of
        pq, pkv = producer_of(q, graph_nodes(self)), producer_of(window_cache, graph_nodes(self))
        if pq is None or pq.name != "gemm_fp8_tile" or pq.params[0] != COMBINE["slots"]:
            raise ValueError(f"sparse_attn_layer: q must be a gemm_fp8_tile node's output in slots; it comes from "
                             f"{pq.name if pq else 'the graph inputs'}")
        if pkv is None or pkv.name != "kv_post":
            raise ValueError(f"sparse_attn_layer: the window cache must be a kv_post node's output; it comes from "
                             f"{pkv.name if pkv else 'the graph inputs'}")
        at_most_parts(pq, 2)   # tasks/sparse_attn.cuh: q from at most 2 K parts
        T, N, H = self._tokens(q.dim(0)), q.dim(1), attn_sink.dim(0)
        self._dtypes("sparse_attn_layer", q=(q, float32), window_cache=(window_cache, uint8),
                     positions=(positions, int32),
                     freqs=(freqs, float32), attn_sink=(attn_sink, float32),
                     output=(output, bfloat16 if output_bf16 else uint8))
        D, W, RD = N // H, window_cache.dim(1), 2 * freqs.dim(1)
        # heads per task: the MMA tile's 16 rows, of which H may be 8 (TP8), cut further by SA_HEAD_TASK
        # (sparse_attn.cuh SA_HL) so one node covers H / HL CTAs.
        HL = min(H, 16, _flag_int("SA_HEAD_TASK", 16))
        assert q.num_dims == 2 and N == H * D and H % HL == 0 and attn_sink.num_dims == 1
        assert D == 512 and W == 128 and RD == 64   # tasks/sparse_attn.cuh: 8 warps of 64 columns, of 16 window positions
        v4 = window_cache.dim(2) == 584
        mega_dsm = os.environ.get("DSV41_SA_MEGA_DSM", "0") == "1"
        raw_bf16 = not mega_dsm and os.environ.get("DSV41_WOA_INVERSE_ROPE", "0") == "1"
        if mega_dsm and not (H == HL == 8 and v4 and output_bf16):
            raise ValueError("DSV41_SA_MEGA_DSM requires 8 local heads, V4 KV pools and BF16 output")
        flashmla = os.environ.get("DSV41_SA_FLASHMLA_FUSED", "0") == "1"
        if flashmla and (mega_dsm or T != 1 or H != 8 or HL != 8 or not v4 or not output_bf16):
            raise ValueError("fused FlashMLA requires B=1, H=8, native KV and the BF16 inverse-RoPE output slot")
        draft_mode = draft_rows is not None or draft_history_len is not None
        if draft_mode:
            if (draft_rows is None or draft_history_len is None or not output_bf16 or v4 or mega_dsm or flashmla
                    or raw_bf16 or any(x is not None for x in (compress_cache, compress_idx, compress_pages))):
                raise ValueError("draft full context requires both draft tables, window-only e4m3 KV and rotated BF16 output")
            if draft_rows.num_dims != 2 or (draft_rows.dim(0), draft_rows.dim(1)) != (T, 5):
                raise ValueError(f"draft_rows must have shape ({T}, 5)")
            if draft_history_len.num_dims != 1 or draft_history_len.dim(0) != T:
                raise ValueError(f"draft_history_len must have shape ({T},)")
            self._dtypes("sparse_attn_layer", draft_rows=(draft_rows, int32), draft_history_len=(draft_history_len, int32))
            if any(producer_of(x, graph_nodes(self)) is not None for x in (draft_rows, draft_history_len)):
                raise ValueError("draft tables must be host-filled graph inputs, ready before the launch")
        raw_share_ready = raw_bf16 and os.environ.get("DSV41_WOA_SHARE_READY", "0") == "1"
        _raw_t_ok = T == 1 or os.environ.get("DSV41_WOA_RAW_BF16_TANY", "0") == "1"
        assert not raw_bf16 or (output_bf16 and _raw_t_ok and H == 8 and v4)
        assert window_cache.num_dims == 3 and (window_cache.dim(0), window_cache.dim(2)) in ((T, D + D // 32), (T, 584))
        assert window_rows.num_dims == 2 and (window_rows.dim(0), window_rows.dim(1)) == (T, W)
        self._dtypes("sparse_attn_layer", window_rows=(window_rows, int32))
        assert positions.num_dims == 1 and positions.dim(0) == T and freqs.num_dims == 3 and freqs.dim(2) == 2
        assert output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, N)
        # params [H, D, W, RD, scale] + [NC, CAP, BF16O]: always 3, so BF16O keeps its index 7
        bfo = 1 if output_bf16 else 0
        extra, slots, ctensors = [0, 0, bfo], [], []
        counters, concurrent, splits = 1, None, 1
        if compress_cache is not None or compress_idx is not None:
            assert compress_cache is not None and compress_idx is not None, "the compressed cache and its ids together"
            self._dtypes("sparse_attn_layer", compress_cache=(compress_cache, uint8), compress_idx=(compress_idx, int32))
            NC, CAP = compress_idx.dim(1), compress_cache.dim(1)
            assert compress_cache.num_dims == 3 and (compress_cache.dim(0), compress_cache.dim(2)) == (T, 584 if v4 else D // 2 + D // 16)
            assert compress_idx.num_dims == 2 and compress_idx.dim(0) == T and NC % 128 == 0 and 0 < NC <= 512
            assert compress_pages is not None and (compress_pages.dim(0), compress_pages.dim(1)) == (T, CAP // 128)
            self._dtypes("sparse_attn_layer", compress_pages=(compress_pages, int32))
            extra, slots = [NC, CAP, bfo], [self._tensor_slot(compress_cache), self._tensor_slot(compress_idx),
                                       self._tensor_slot(compress_pages)]
            ctensors = [compress_cache, compress_idx]   # inputs: a node that writes them this launch is waited for
            nodes = graph_nodes(self)
            if flashmla or mega_dsm:
                assert CAP > 0 and CAP % 128 == 0 and compress_pages.num_dims == 2
            elif producer_of(compress_cache, nodes) is None and producer_of(compress_idx, nodes) is None and H // HL >= NC // 128:
                # a Reuse layer (both ready at the launch) with a task per pair or more (sparse_attn.cuh sa_bf16k, the same
                # test; H 64): the compressed K dequantized once per token while q is on its way, by the token's tasks (pair
                # c by task (t, c)), into a bf16 buffer [T][NC][520] the pairs copy from; a counter per (token, pair) says it
                # is there. The token's tasks run at the same time. Fewer tasks (H 32, 16) keep the dequant in the pair loop
                # (2 or 4 pairs in a task's prologue would outlast its wait)
                slots.append(self._scratch("sparse_attn_kbf16", T * NC * 520 * 2))
                counters, concurrent = 1 + T * (NC // 128), 1
            elif H // HL < NC // 128:
                # a task per pair (the window's, then NC / 128 compressed): its block maxima to the others first (into
                # sparse_attn_ml, 0xFF before each launch: polled), then its O (but its own share) and block sums into the
                # partials (fp32: O [T][H / 16][splits][16][D], 0xFF: polled by the share's one reader, which re-arms it;
                # maxima and sums [..][16][4]), and each combines its share of the columns. They run at the same time
                # (concurrent_along_axis 2)
                compressed64 = T == 1 and H == HL == 8 and os.environ.get("DSV41_SA_COMPRESSED64", "0") == "1"
                splits = 1 + NC // (64 if compressed64 else 128)
                compact = (not compressed64 and T == 1 and H == HL == 8
                           and os.environ.get("DSV41_SA_COMPACT_PARTIALS", "0") == "1")
                tiles = (H // HL) * 16  # Softmax metadata still uses the 16-row MMA tile.
                part_rows = H if compact else tiles
                slots.append(self._scratch("sparse_attn_part", T * part_rows * splits * D * 4, reset=0xFF, by_reader=True))
                slots.append(self._scratch("sparse_attn_ml", T * tiles * splits * 4 * 4, reset=0xFF))
                counters, concurrent = 1, 2
                if compressed64:
                    extra.append(3)
                elif compact:
                    extra.append(4)
                elif T == 1 and H == HL == 8 and os.environ.get("DSV41_SA_LOCAL_SOFTMAX", "0") == "1":
                    extra.append(2)  # compressed split-local max; one merge after PV
        elif not draft_mode and not mega_dsm and T == 1 and H == HL == 8 and os.environ.get("DSV41_SA_WINDOW64", "0") == "1":
            # Two 64-key CTAs, with the existing in-FUSE partial reduction and output epilogue.
            splits, concurrent = 2, 2
            slots = [-1, -1, -1,
                     self._scratch("sparse_attn_part", T * 16 * splits * D * 4, reset=0xFF, by_reader=True),
                     self._scratch("sparse_attn_ml", T * 16 * splits * 4 * 4, reset=0xFF)]
        if flashmla:
            nc = extra[0]
            assert nc % 64 == 0
            splits, concurrent, counters = (W + nc) // 64, 2, 2
            slots = (slots if ctensors else [-1, -1, -1]) + [
                self._scratch("flashmla_o_partial", splits * H * D * 4),
                self._scratch("flashmla_lse_partial", splits * H * 4),
            ]
            extra = extra[:3] + [7]
        if mega_dsm:
            lengths = [("window_lengths", window_lengths)]
            if ctensors:
                lengths.append(("compress_lengths", compress_lengths))
            elif compress_lengths is not None:
                raise ValueError("DSM window-only attention has no compressed lengths")
            for name, tensor in lengths:
                if tensor is None or tensor.num_dims != 1 or tensor.dim(0) != T:
                    raise ValueError(f"sparse_attn_layer: {name} must have shape ({T},)")
                self._dtypes("sparse_attn_layer", **{name: (tensor, int32)})
            slots = (slots if ctensors else [-1, -1, -1]) + [self._tensor_slot(window_lengths),
                                                             self._tensor_slot(compress_lengths) if ctensors else -1]
            splits = 10 if ctensors else 2
            extra.append(6)
        length_inputs = [tensor for _, tensor in lengths] if mega_dsm else []
        stage_ready = (T == 1 and H == HL == 8 and not output_bf16 and bool(ctensors)
                       and splits > 1 and len(extra) == 3
                       and os.environ.get("DSV41_SA_WOA_STAGE_READY", "0") == "1")
        if stage_ready:
            extra.append(5)
            counters += splits  # aggregate completion followed by one counter per output share
        # (13.ar.59) the share-ready machinery publishes and polls one share per split task; with a single task per
        # head (SA_HEAD_TASK below 8, splits 1) there is no share to publish, so it is off rather than an error. The
        # arithmetic is unchanged: it only removes the partial/ready handshake between CTAs.
        raw_share_ready = raw_share_ready and splits > 1
        if raw_share_ready:
            assert splits > 1 and (flashmla or (extra[3:] == [2] if ctensors else splits == 2))
            counters += splits
        # (C16 ar726; default off, env DSV41_SPARSE_GROUP_RELEASE=1 -> -DSPARSE_GROUP_RELEASE=1;
        # an explicit -DSPARSE_GROUP_RELEASE=... in DSV41_STATIC_FLAGS wins) The 60-task
        # T=6 TP8 fp8 split sparse_attn (grid T x H/HL x splits = 6 x 2 x 5, H=8 HL=4,
        # NC=512, fp8 o_q) counts its two head groups (grid y = 0/1, 30 tasks each) in
        # two counter words: the kernel predicate in sparse_attn.cuh / gemm_fp8_tile.cuh
        # uses the same fields and falls back to the single counter for every other
        # shape (the 12-task window-only swa layers, draft, other T/TP, bf16 output).
        _sgr = os.environ.get("DSV41_SPARSE_GROUP_RELEASE", "0") not in ("", "0")
        for _tok in os.environ.get("DSV41_STATIC_FLAGS", "").split():
            if _tok.split("=", 1)[0] == "-DSPARSE_GROUP_RELEASE":
                _sgr = _tok not in ("-DSPARSE_GROUP_RELEASE=0",)
        if (_sgr and T == 6 and H == 8 and HL == 4 and splits == 5
                and not draft_mode and not mega_dsm and not flashmla and not output_bf16
                and len(extra) == 3 and counters == 1 and concurrent == 2
                and extra[:2] == [NC, CAP] and NC == 512):
            counters = 2
        params = [H, D, W, RD, float_bits(D ** -0.5)] + extra
        if raw_share_ready:
            if len(params) == 8:
                params.append(0)  # split mode; the compiler can select window clustering
            params.append(1)
        if draft_mode:
            assert splits == 1 and not ctensors and params[5:] == [0, 0, 1]
            params += [0, 0, 5]  # indices 8/9 unchanged (zero); draft-only tail count at 10
            slots = [self._tensor_slot(draft_rows), self._tensor_slot(draft_history_len)]
        window_cluster_params = params[:8] + [1] + params[9:]
        self._add_node("sparse_attn", (T, H // HL, splits), block_dim,
                       [q, window_cache, positions, freqs, attn_sink] + ctensors + length_inputs + [output],
                       [(0, 1, -1), (0, -1, -1), (0, -1, -1), (-1, -1, -1), (-1, -1, -1)]
                       + [(0, -1, -1)] * (len(ctensors) + len(length_inputs)) + [(0, 1, -1)],
                       params,
                       out_buffer=lambda n: (T * N * 2 if output_bf16 else zq_bytes(T, N),
                                             0xFF if raw_bf16 and not raw_share_ready else -1, False), counters=counters,
                       concurrent_along_axis=concurrent,
                       cluster_pair_params=(window_cluster_params
                                            if not mega_dsm and not flashmla and not ctensors and splits == 2
                                            and os.environ.get("DSV41_SA_WINDOW64_CLUSTER", "0") == "1" else None),
                       buf_slots=[self._tensor_slot(window_cache), self._tensor_slot(positions), self._tensor_slot(freqs),
                                  self._tensor_slot(attn_sink), self._tensor_slot(window_rows)] + slots,
                       dry=not draft_mode and not mega_dsm and not flashmla and os.environ.get("SA_DRY", "1") != "0")   # its first task on an SM runs S .. the tail once on stand-ins while its inputs are on their way (SA_DRY=0, measurement: no dry pass)

    def sum_store_layer(
        self,
        input: DTensor,     # wo_b's output [T, N] fp32: a gemm_fp8_tile node's K parts in slots
        output: DTensor,    # y [T, N] bf16: the layer's output (a graph tensor); None with `sent`: only the sending half, the
                            # buffer's reader (hc_post_combine) adds the GPUs' sums
        sent: DTensor = None,     # num_gpus > 1: [num_gpus x T, N] bf16, the exchange buffer the GPUs' sums go through
        block_dim: tuple = (256, 1, 1),
        routed: DTensor = None,   # DeepSeek-V4.1's MoE: an expert node's routed rows [T x RK, N] fp32, added first
        partial: DTensor = None,  # (DSV41_E2E_HOP) [T, N] bf16: ONLY the local K-sum, no exchange and no cross-rank;
                                  # the hop all-reduces it with sgl-nvidia-mega's mailbox. output/sent must be None.
        external: bool = False,   # (B24) input is a graph tensor [T,N] fp32 already reduced locally (mxfp8_ll); P=1
    ):
        """Task x: columns [128 x, 128 x + 128) (default; the compiler may give a task 1..8 such blocks): DeepSeek-V4.1's
        attention output (model.py L790, x = wo_b(o)): wo_b's K parts added in part order (polled) -> bf16 -> y, written by
        pointer. The node's counter counts the tasks. params = [N].
        num_gpus > 1 (attention TP, each GPU's y a partial sum): the all-reduce is in the task. It first sends this GPU's sums of
        its columns (bf16) to every GPU, into the node's buffer in the exchange region, then adds the GPUs' sums in GPU order
        (fp32) -> bf16 -> y: the official RowParallelLinear's rounding points (fp8_gemm's bf16 output, the parts added in fp32).
        The node's outputs are then that buffer's tensor and y (still written by pointer): a node that reads y waits for the
        all-reduce. Every GPU must run the same plan.
        routed (the MoE: model.py MoE.forward): the routed rows of an expert node (moe_experts, swiglu_moe_experts: its buffer
        written by plain stores, its counter counting its tasks), row t RK + k the token's k-th expert in ascending id. A task
        waits for all the expert node's tasks, then adds a token's RK rows in order, then the input's K parts (the shared
        expert's). params = [N, RK]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if external:
            if p is not None:
                raise ValueError("sum_store_layer(external=True): input must be a graph tensor (no in-kernel producer)")
            if routed is not None or partial is not None:
                raise ValueError("sum_store_layer(external=True): no routed/partial")
        else:
            if p is None or p.name != "gemm_fp8_tile" or p.params[0] != COMBINE["slots"]:
                raise ValueError(f"sum_store_layer: the input must be a gemm_fp8_tile node's output in slots; it comes from "
                                 f"{p.name if p else 'the graph inputs'}")
            at_most_parts(p, 16)   # tasks/sum_store.cuh: at most 16 K parts
        T, N, GPUS = self._tokens(input.dim(0)), input.dim(1), self.num_gpus
        self._dtypes("sum_store_layer", input=(input, float32))
        assert input.num_dims == 2 and N % 128 == 0
        _rk = 0
        if routed is not None:
            _q = producer_of(routed, graph_nodes(self))
            if _q is None or _q.name not in ("moe_experts", "swiglu_moe_experts"):
                raise ValueError("sum_store_layer: routed must be an expert node's output (moe_experts, swiglu_moe_experts)")
            self._dtypes("sum_store_layer", routed=(routed, float32))
            assert routed.num_dims == 2 and routed.dim(1) == N and routed.dim(0) % T == 0
            _rk = routed.dim(0) // T
        ready_slots = []
        if getattr(self, "moe_ready_send", False) and _rk:
            slots = _q.info["buf_slots"]
            if _q.name != "swiglu_moe_experts" or len(slots) != 3:
                raise ValueError("MoE ready-send requires the registered W2 ready scratch")
            ready_slots = [slots[2]]
        if partial is not None:
            assert output is None and sent is None, \
                "sum_store_layer: partial is the local-only output (no output/sent)"
            self._dtypes("sum_store_layer", partial=(partial, bfloat16))
            assert partial.num_dims == 2 and (partial.dim(0), partial.dim(1)) == (T, N)
            _t = [input] + ([routed] if _rk else []) + [partial]
            self._add_node("sum_store", (N // 128, 1, 1), block_dim, _t,
                           [(1, -1, -1)] * len(_t), [N, _rk, 1],
                           changeable_grid_dims={0: (128, 1, 8)}, counters=1,
                           buf_slots=[self._tensor_slot(partial)] + ([-1] + ready_slots if ready_slots else []),
                           cost_inputs=[0], dry=True)
            return
        if output is not None:
            self._dtypes("sum_store_layer", output=(output, bfloat16))
            assert output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, N)
        elif GPUS == 1 or sent is None:
            raise ValueError("sum_store_layer: output None (only the sending half) needs num_gpus > 1 and `sent`")
        rk = 0
        if routed is not None:
            q = producer_of(routed, graph_nodes(self))
            if q is None or q.name not in ("moe_experts", "swiglu_moe_experts"):
                raise ValueError("sum_store_layer: routed must be an expert node's output (moe_experts, swiglu_moe_experts)")
            self._dtypes("sum_store_layer", routed=(routed, float32))
            assert routed.num_dims == 2 and routed.dim(1) == N and routed.dim(0) % T == 0
            rk = routed.dim(0) // T
        tp = {}
        if GPUS > 1:
            if sent is None:
                raise ValueError("sum_store_layer: with num_gpus > 1, `sent` (the exchange buffer's tensor, [num_gpus x T, N])")
            fp32_mailbox = sent.dtype == float32
            if fp32_mailbox and (not rk or output is not None):
                raise ValueError("FP32 mailbox requires routed send-only sum_store")
            self._dtypes("sum_store_layer", sent=(sent, float32 if fp32_mailbox else bfloat16))
            assert sent.num_dims == 2 and (sent.dim(0), sent.dim(1)) == (GPUS * T, N)
            element_bytes = 4 if fp32_mailbox else 2
            lamport = bool(rk and output is None and not fp32_mailbox and
                           os.environ.get("DSV41_MOE_LAMPORT", "0") == "1")
            sentinel = 0x8000 if lamport else 0xFF
            tp = dict(out_buffer=lambda n: (GPUS * T * N * element_bytes, sentinel, True), exchange=True)
        outputs = [t for t in ([sent, output] if GPUS > 1 else [output]) if t is not None]   # y an output: its readers wait
        tensors = [input] + ([routed] if rk else []) + outputs
        if external:
            # params [N] only: C++ sum_store registration uses params.size() as num_inputs.
            # EXTERNAL is detected in the kernel via buf_slots[1] (host-filled part).
            y_slot = -1 if output is None else self._tensor_slot(output)
            part_slot = self._tensor_slot(input)
            imap = [(1, -1, -1)] * len(tensors)
            self._add_node("sum_store", (N // 128, 1, 1), block_dim, tensors, imap, [N],
                           changeable_grid_dims={0: (128, 1, 8)}, counters=1,
                           buf_slots=[y_slot, part_slot], cost_inputs=[0], dry=True, **tp)
            return
        # (F3) targeted non-exchange reader re-arm: when enabled, mark the producer's 0xFF slots buffer
        # so host reset plans/loops skip it; sum_store's in-kernel reader re-arms its 16-B slots after
        # the one real read (the C++ F3 gate requires exactly these shape/send-only conditions).
        if (_flag_int("F3_READER_REARM", 1) == 1 and GPUS == 8 and T == 6 and N == 5120
                and output is None and sent is not None and rk in (0, 6)
                and not fp32_mailbox and not lamport
                and p is not None and p.name == "gemm_fp8_tile" and p.params[0] == COMBINE["slots"]):
            _fill = p.info["out_buffer"](p) if p.info.get("out_buffer") is not None else None
            _bs = p.info.get("buf", -1)
            if _fill is not None and _fill[1] == 0xFF and _fill[2] and _bs >= 0:
                self._bufs[_bs]["skip_reset_export"] = True
        self._add_node("sum_store", (N // 128, 1, 1), block_dim, tensors,
                       [(1, -1, -1)] * len(tensors), [N] + ([rk] if rk else []),
                       changeable_grid_dims={0: (128, 1, 8)}, counters=1,
                       buf_slots=[-1 if output is None else self._tensor_slot(output)] +
                                 ([-1] + ready_slots if ready_slots else []),
                       cost_inputs=[0],   # adds wo_b's K parts
                       dry=True,          # its first task on an SM runs once dry while wo_b's parts are on their way
                       **tp)

    def indexer_q_layer(
        self,
        input: DTensor,       # the indexer wq_b's output [T, H * HD] fp32: a gemm_fp8_tile node's K parts in slots
        positions: DTensor,   # [T] int32: each token's position
        freqs: DTensor,       # [rows, RD / 2, 2] fp32: the layer's RoPE table (cos, sin per pair), freqs_cis as real
        output: DTensor,      # q_idx [T, H * HD] bf16: the fp4 query's values (the node's buffer)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's indexer query (model.py Indexer.forward): the indexer wq_b's K parts added
        (polled), bf16, RoPE at p on each head's last RD columns, bf16, fp4_act_quant per 32 columns (E8M0); the dequantized
        values as bf16 into the node's buffer. The node's counter t counts token t's task. params = [H, HD, RD]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "gemm_fp8_tile" or p.params[0] != COMBINE["slots"]:
            raise ValueError(f"indexer_q_layer: the input must be a gemm_fp8_tile node's output in slots; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        at_most_parts(p, 4)   # tasks/indexer_q.cuh: at most 4 K parts
        T, N = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("indexer_q_layer", input=(input, float32), positions=(positions, int32), freqs=(freqs, float32),
                     output=(output, bfloat16))
        HD, RD = 128, 2 * freqs.dim(1)
        assert N == 32 * HD and RD == 64   # tasks/indexer_q.cuh: 16 columns per thread
        assert output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, N)
        self._add_node("indexer_q", (T, 1, 1), block_dim, [input, positions, freqs, output],
                       [(0, -1, -1), (0, -1, -1), (-1, -1, -1), (0, -1, -1)], [N // HD, HD, RD],
                       out_buffer=lambda n: (T * N * 2, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(positions), self._tensor_slot(freqs)], cost_inputs=[0])

    def index_k_post_layer(
        self,
        input: DTensor,       # wk's output [T, HD] fp32: a gemm_tile node's K parts in slots (wk times the latent)
        gamma: DTensor,       # k_norm's weight [HD] bf16
        positions: DTensor,   # [T] int32: each token's position
        freqs: DTensor,       # [rows, RD / 2, 2] fp32: the layer's RoPE table
        output: DTensor,      # the index K cache [T, CAP, HD / 2 + HD / 32] uint8: per position HD e2m1 (low nibble first),
                              # then HD / 32 e8m0 scales
        ratio: int,           # the layer's compress ratio R: a token writes row p / R when (p + 1) % R == 0
        pages: DTensor = None,   # [T, CAP / 128] int32: the cache's page table (tasks/indexer_common.cuh)
        eps: float = 1e-20,   # norm_eps
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's index keys (model.py Indexer.forward, a layer that compresses its own KV): when
        token t's group completed, wk's K parts added (polled), bf16, RMSNorm (gamma, eps) -> bf16, RoPE at p + 1 - R on the
        last RD columns -> bf16, fp4_act_quant per 32 columns (E8M0) into row p / R of token t's index K cache (a graph tensor
        kept across launches, written by pointer). The node's counter t counts token t's task. params = [HD, RD, R, CAP,
        eps (fp32 bits)]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "gemm_tile" or p.params[0] != COMBINE["slots"]:
            raise ValueError(f"index_k_post_layer: the input must be a gemm_tile node's output in slots; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        at_most_parts(p, 8)   # tasks/index_k_post.cuh: at most 8 K parts
        T, HD = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("index_k_post_layer", input=(input, float32), gamma=(gamma, bfloat16), positions=(positions, int32),
                     freqs=(freqs, float32), output=(output, uint8))
        RD, CAP = 2 * freqs.dim(1), output.dim(1)
        assert HD == 128 and RD == 64 and ratio >= 1   # tasks/index_k_post.cuh: 4 columns per lane of warp 0
        assert gamma.num_dims == 1 and gamma.dim(0) == HD
        assert output.num_dims == 3 and (output.dim(0), output.dim(2)) == (T, HD // 2 + HD // 32)
        self._add_node("index_k_post", (T, 1, 1), block_dim, [input, gamma, positions, freqs, output],
                       [(0, -1, -1), (-1, -1, -1), (0, -1, -1), (-1, -1, -1), (0, -1, -1)],
                       [HD, RD, ratio, CAP, float_bits(eps)], counters=T,
                       buf_slots=[self._tensor_slot(gamma), self._tensor_slot(positions), self._tensor_slot(freqs),
                                  self._tensor_slot(output), self._tensor_slot(pages)], cost_inputs=[0])

    def indexer_score_layer(
        self,
        q: DTensor,           # q_idx [T, H * HD] bf16: an indexer_q node's output
        weights: DTensor,     # weights_proj's output [T, NW] fp32 (NW >= H, the first H used): a gemm_tile node's K parts in
                              # slots (weights_proj's [H, dim] weight padded to whole 128-row blocks)
        index_k: DTensor,     # the index K cache [T, CAP, HD / 2 + HD / 32] uint8: an index_k_post node's output, or (a
                              # Reindex layer) a graph input
        positions: DTensor,   # [T] int32: each token's position
        output: DTensor,      # scores [T, CAP] bf16 (the node's buffer): positions < (p + 1) / R written
        ratio: int,           # the layer's compress ratio R: token t scores positions 0 .. (p + 1) / R - 1
        candidates: DTensor = None,   # [T, CAP / 8] uint8, a byte per block of 8 positions (0 = out): a Reindex layer's
                                      # mask from L20 (a graph input); positions outside score -inf
        pages: DTensor = None,   # [T, CAP / 128] int32: the index K cache's page table (tasks/indexer_common.cuh)
        chunks: int = None,   # token t's tasks (default CAP / 256): chunk c = positions [CH c, CH c + CH), CH = 256 x
                              # ceil(CAP / 256 / chunks)
        top_blocks: int = 2048,   # (IS_CAND_PACK) candidate blocks per token the mask producer keeps (topk TOPB)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (t, c): token t, chunk c of its positions: DeepSeek-V4.1's indexer scores (model.py Indexer.forward):
        bf16(sum over heads of bf16(relu(bf16(q_h . k)) x w_h)), w_h = bf16(weights_proj) x 2^-6. The node's counter t counts
        token t's tasks. params = [H, HD, CAP, R, CAND] (+ [1, TOPB] with -DIS_CAND_PACK=1 and candidates:
        candidate-packed score, tasks/indexer_score.cuh IS_CAND_PACK; exact dense-layout score row)."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        pq, pw = producer_of(q, nodes), producer_of(weights, nodes)
        if pq is None or pq.name != "indexer_q":
            raise ValueError(f"indexer_score_layer: q must be an indexer_q node's output; it comes from "
                             f"{pq.name if pq else 'the graph inputs'}")
        if pw is None or pw.name != "gemm_tile" or pw.params[0] != COMBINE["slots"]:
            raise ValueError(f"indexer_score_layer: the weights must be a gemm_tile node's output in slots; they come from "
                             f"{pw.name if pw else 'the graph inputs'}")
        at_most_parts(pw, 8)   # tasks/indexer_score.cuh: at most 8 K parts
        T, HD = self._tokens(q.dim(0)), 128
        H, CAP = q.dim(1) // HD, index_k.dim(1)
        self._dtypes("indexer_score_layer", q=(q, bfloat16), weights=(weights, float32), index_k=(index_k, uint8),
                     positions=(positions, int32), output=(output, bfloat16))
        assert H == 32 and weights.num_dims == 2 and weights.dim(1) >= H and CAP % 256 == 0 and ratio >= 1
        assert index_k.num_dims == 3 and (index_k.dim(0), index_k.dim(2)) == (T, HD // 2 + HD // 32)
        assert output.num_dims == 2 and (output.dim(0), output.dim(1)) == (T, CAP)
        cand = [] if candidates is None else [candidates]
        if candidates is not None:
            self._dtypes("indexer_score_layer", candidates=(candidates, uint8))
            assert candidates.num_dims == 2 and (candidates.dim(0), candidates.dim(1)) == (T, CAP // 8)
        # (IS_CAND_PACK) mirror of tasks/indexer_score.cuh IS_CAND_PACK: the
        # candidate-packed score's extra params [PACK=1, TOPB]; the Python flag
        # is the same -DIS_CAND_PACK=1 in DSV41_STATIC_FLAGS the C++ compile gets.
        pack = candidates is not None and _flag_int("IS_CAND_PACK", 0) == 1
        if pack:
            assert int(top_blocks) > 0, "indexer_score_layer (IS_CAND_PACK): top_blocks must match the candidate producer"
        params = [H, HD, CAP, ratio, int(candidates is not None)]
        if pack:
            params += [1, int(top_blocks)]
        # the output's map: token t's row (a task writes its chunk of it; chunks need not divide CAP)
        self._add_node("indexer_score", (T, chunks or CAP // 256, 1), block_dim,
                       [q, weights, index_k, positions] + cand + [output],
                       [(0, -1, -1), (0, -1, -1), (0, -1, -1), (0, -1, -1)] + [(0, -1, -1)] * len(cand) + [(0, -1, -1)],
                       params,
                       out_buffer=lambda n: (T * CAP * 2, -1, False),
                       # (IS_SHARDS) the arrival counter split over S words (indexer_score.cuh): T * S counters, still
                       # one 128-B line while T * S <= 32, read by indexer_topk's cnt_wait_shards
                       counters=T * _flag_int("IS_SHARDS", 1),
                       buf_slots=[self._tensor_slot(index_k), self._tensor_slot(positions), self._tensor_slot(pages)]
                       + [self._tensor_slot(c) for c in cand])

    def indexer_topk_layer(
        self,
        scores: DTensor,      # [T, CAP] bf16: an indexer_score node's output
        positions: DTensor,   # [T] int32: each token's position
        output: DTensor,      # compress_idx [T, KTOP] int32 (a graph tensor): the selected positions in order (without the
                              # window's offset; sparse_attn_layer's compress_idx), -1 after
        ratio: int,           # the layer's compress ratio R
        candidates_out: DTensor = None,   # L20 (the candidate source): [T, CAP / 8] uint8 graph tensor, the candidate blocks
                                          # of 8 (1 = kept) for the Reindex layers, written by pointer
        top_blocks: int = 2048,           # candidate_topk_blocks
        candidates: DTensor = None,       # (C3, Reindex layers) [T, CAP / 8] uint8 candidate mask graph input (the same tensor
                                          # indexer_score read): candidate-pruned top-k over the masked-in blocks only
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's indexer top-k (model.py Indexer.forward, select_candidate_blocks): the
        min(KTOP, (p + 1) / R) best positions of token t's scores in position order (ties at the last: the lowest positions),
        -1 after; with candidates_out also L20's candidate blocks; with candidates (a Reindex layer) the score's -inf
        positions outside the mask are skipped (tasks/indexer_topk.cuh CAND). The node's counter t counts token t's task.
        params = [CAP, KTOP, R, CSRC, TOPB, CAND]."""
        from .compiler import graph_nodes, producer_of
        ps = producer_of(scores, graph_nodes(self))
        if ps is None or ps.name != "indexer_score":
            raise ValueError(f"indexer_topk_layer: the scores must be an indexer_score node's output; they come from "
                             f"{ps.name if ps else 'the graph inputs'}")
        T, CAP, KTOP = self._tokens(scores.dim(0)), scores.dim(1), output.dim(1)
        self._dtypes("indexer_topk_layer", scores=(scores, bfloat16), positions=(positions, int32), output=(output, int32))
        assert output.num_dims == 2 and output.dim(0) == T and 0 < KTOP <= CAP and CAP % 8 == 0
        slots = [self._tensor_slot(positions), self._tensor_slot(output)]
        if candidates_out is not None:
            self._dtypes("indexer_topk_layer", candidates_out=(candidates_out, uint8))
            assert candidates_out.num_dims == 2 and (candidates_out.dim(0), candidates_out.dim(1)) == (T, CAP // 8)
            slots.append(self._tensor_slot(candidates_out))
        if candidates is not None:
            assert candidates_out is None, "indexer_topk_layer: candidates input and candidates_out are exclusive"
            assert _flag_int("IT_CTAS", 1) == 1 and _flag_int("IT_CLUSTER", 0) == 0, \
                "indexer_topk_layer: candidate-pruned top-k needs the single-CTA path (IT_CTAS=1, IT_CLUSTER=0)"
            if _flag_int("IS_FUSED_TOPK", 0):
                raise ValueError("indexer_topk_layer: candidate-pruned top-k is not compatible with IS_FUSED_TOPK")
            self._dtypes("indexer_topk_layer", candidates=(candidates, uint8))
            assert candidates.num_dims == 2 and (candidates.dim(0), candidates.dim(1)) == (T, CAP // 8)
            # Reuse the slot indexer_score created for the same graph tensor (no new buffer slot).
            slots.append(self._tensor_slot(candidates))
        # (13.ar.199) IT_CSRC_SPLIT: CSRC layers get grid (T, 2, 1) -- y=0 topk, y=1 mask -- without the
        # IT_CTAS position-split scratch/co-residency path. hand_plan topk_first places each on its own SM.
        SPLIT = _flag_int("IT_CSRC_SPLIT", 1) and candidates_out is not None
        CTAS = 2 if SPLIT else _flag_int("IT_CTAS", 1)
        if CTAS > 1 and not SPLIT and not _flag_int("IT_CLUSTER", 0):
            # scratch: per-token hist + cta counts + sel (tasks/indexer_topk.cuh it_cta_scratch_bytes)
            # host.cuh resets are uint4 stores: bytes must be a multiple of 16
            nbytes = T * (258 + 3 * CTAS + KTOP + 4) * 4
            nbytes = (nbytes + 15) // 16 * 16
            slots.append(self._scratch(
                "indexer_topk.scratch",
                nbytes,
                reset=0x00,
            ))
        # (C3) the candidate mask is read by pointer from BUF_SLOTS[2] (like
        # candidates_out); the node's graph inputs stay scores, positions and
        # its output (graph.c's indexer_topk io count is 2, 1).
        self._add_node("indexer_topk", (T, CTAS, 1), block_dim, [scores, positions, output],
                       [(0, -1, -1), (0, -1, -1), (0, -1, -1)],
                       [CAP, KTOP, ratio, int(candidates_out is not None), top_blocks, int(candidates is not None)],
                       counters=T, buf_slots=slots,
                       concurrent_along_axis=(1 if CTAS > 1 and not SPLIT else None),
                       dry=True)   # IT_CTAS>1: hand_plan topk_first co-locates CTAs so dry barrier joins
        if _flag_int("IS_FUSED_TOPK", 0):
            # Logical topk node retains producer identity and readycounter. No
            # tasks (including CSRC y=1) remain; score's last CTA owns both.
            if _flag_int("IT_TMEM", 0) or __import__("os").environ.get("DSV41_STATIC_IT_TMEM", "0") == "1":
                raise ValueError("IS_FUSED_TOPK is incompatible with topk-only-queue IT_TMEM")
            if CTAS != (2 if SPLIT else 1) or _flag_int("IT_REG", 0) or _flag_int("IT_CLUSTER", 0):
                raise ValueError("IS_FUSED_TOPK needs shared-memory one-CTA exact topk")
            topk_idx = self.kn_graph.get_num_operators() - 1
            topk_info = self._static_nodes[topk_idx]
            topk_info["ghost"] = True
            # One new private scratch slot; legacy graphs have exact MAX_BUFS budgets.
            self.max_bufs = getattr(self, "max_bufs", MAX_BUFS) + 1
            last = self._scratch("indexer_score.lastfinisher", ((T * 4 + 15) // 16) * 16,
                                 reset=0x00, by_reader=False)
            self._bufs[last]["node"] = ps.graph_idx
            ps.info["buf_slots"] += [last, self._tensor_slot(output)]
            if candidates_out is not None:
                ps.info["buf_slots"].append(self._tensor_slot(candidates_out))
            self.kn_graph.regrid(ps.graph_idx, ps.grid,
                                 ps.params + [KTOP, int(candidates_out is not None), top_blocks, topk_info["counter"]])
            ps.info["fused_topk_outputs"] = [output] + ([] if candidates_out is None else [candidates_out])
            topk_info["fused_into_score"] = ps.graph_idx


    def compressor_layer(
        self,
        input: DTensor,       # the compressor's GEMM output [T, NW] fp32: a gemm_tile node's K parts in slots, x times wkv
                              # (NW = D, ratio 1) or [wkv; wgate] (NW = 2 D, ratio 2)
        gamma: DTensor,       # the compressor's norm weight [D] bf16
        positions: DTensor,   # [T] int32: each token's position
        output: DTensor,      # the latent [T, D] bf16 (the node's buffer): rows of tokens whose group completed
        ratio: int,           # the compress ratio R (1 or 2)
        req_slots: DTensor = None,   # R = 2: [T] int64, each token's row in the state (a graph tensor, set before the launch)
        state_prev: DTensor = None,  # R = 2 (optional): [T] int64, the row whose state copy the pool's OTHER slot
                                     # comes from (a verify block stages one state copy per position; serving leaves it
                                     # unbound and the row reads its own copy)
        state: DTensor = None,   # R = 2: the pooling state [slots, R, 2, D] fp32 (per slot and ring row kv | score; a graph tensor kept
                                 # across launches, read and written by pointer)
        eps: float = 1e-20,   # norm_eps
        ckv_freqs: DTensor = None,    # (C4 fusion, with ckv_output/ckv_pages) the layer's RoPE table, written by this node
        ckv_output: DTensor = None,   # the compressed KV cache [T, CAP, D / 2 + D / 16 or 584] uint8: this node also writes ckv_post's row
        ckv_pages: DTensor = None,    # [T, CAP / 128] int32: the compressed cache's page table
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's compressor (model.py Compressor.forward, decode). R = 1: wkv's K parts added ->
        bf16 -> RMSNorm -> latent. R = 2: the K parts added (fp32) into slot p % 2 of the state; when (p + 1) % 2 == 0 the
        softmax over the 2 slots per column, the weighted sum -> bf16 -> RMSNorm -> latent. The node's counter counts its
        tasks (wk's gemm_tile and ckv_post wait for T). params = [D, R, eps (fp32 bits)]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "gemm_tile" or p.params[0] != COMBINE["slots"]:
            raise ValueError(f"compressor_layer: the input must be a gemm_tile node's output in slots; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        at_most_parts(p, 8)   # tasks/compressor.cuh: at most 8 K parts
        T, D = self._tokens(input.dim(0)), output.dim(1)
        self._dtypes("compressor_layer", input=(input, float32), gamma=(gamma, bfloat16), positions=(positions, int32),
                     output=(output, bfloat16))
        assert D == 512 and ratio in (1, 2) and input.dim(1) == (D if ratio == 1 else 2 * D)
        assert gamma.num_dims == 1 and gamma.dim(0) == D and output.num_dims == 2 and output.dim(0) == T
        slots = [self._tensor_slot(gamma), self._tensor_slot(positions)]
        if ratio > 1:
            assert state is not None, "compressor_layer: ratio 2 keeps a state"
            self._dtypes("compressor_layer", state=(state, float32))
            assert state.num_dims == 4 and (state.dim(1), state.dim(2), state.dim(3)) == (ratio, 2, D)
            assert req_slots is not None and req_slots.num_dims == 1 and req_slots.dim(0) == T
            self._dtypes("compressor_layer", req_slots=(req_slots, int64))
            if state_prev is not None:
                self._dtypes("compressor_layer", state_prev=(state_prev, int64))
                assert state_prev.num_dims == 1 and state_prev.dim(0) == T
            slots += [self._tensor_slot(state), self._tensor_slot(req_slots),
                      -1 if state_prev is None else self._tensor_slot(state_prev)]
        # (C4) ckv_post fused into the compressor task: the same bf16 norm values
        # are quantized to the compressed KV row before the task releases (8
        # columns per thread, two threads per 16-column group); ckv_post keeps
        # its node, wait and per-token counter release.
        fused = ckv_freqs is not None or ckv_output is not None or ckv_pages is not None
        params = [D, ratio, float_bits(eps)]
        if fused:
            assert ckv_freqs is not None and ckv_output is not None and ckv_pages is not None, \
                "compressor_layer: ckv fusion needs ckv_freqs, ckv_output and ckv_pages"
            self._dtypes("compressor_layer", ckv_freqs=(ckv_freqs, float32), ckv_output=(ckv_output, uint8),
                         ckv_pages=(ckv_pages, int32))
            RD, CAP = 2 * ckv_freqs.dim(1), ckv_output.dim(1)
            mega = ckv_output.dim(2) == 584
            assert D == 512 and RD == 64 and CAP % 128 == 0
            assert ckv_output.num_dims == 3 and (ckv_output.dim(0), ckv_output.dim(2)) in ((T, D // 2 + D // 16), (T, 584))
            assert ckv_pages.num_dims == 2 and (ckv_pages.dim(0), ckv_pages.dim(1)) == (T, CAP // 128)
            slots += [self._tensor_slot(ckv_freqs), self._tensor_slot(ckv_output), self._tensor_slot(ckv_pages)]
            params += [RD, CAP, int(mega)]   # param 3 RD != 0 marks the fused form
        self._add_node("compressor", (T, 1, 1), block_dim, [input, gamma, positions, output],
                       [(0, -1, -1), (-1, -1, -1), (0, -1, -1), (0, -1, -1)], params,
                       out_buffer=lambda n: (T * D * 2, -1, False), counters=1, buf_slots=slots, cost_inputs=[0])

    def ckv_post_layer(
        self,
        input: DTensor,       # the latent [T, D] bf16: a compressor node's output
        positions: DTensor,   # [T] int32: each token's position
        freqs: DTensor,       # [rows, RD / 2, 2] fp32: the layer's RoPE table
        output: DTensor,      # the compressed KV cache [T, CAP, D / 2 + D / 16] uint8 (a graph tensor): per row D e2m1 (low
                              # nibble first), then D / 16 e4m3 scales
        ratio: int,           # the compress ratio R: a token writes position p / R when (p + 1) % R == 0
        pages: DTensor = None,   # [T, CAP / 128] int32: position j at row pages[t][j / 128] * 128 + j % 128 of the cache
        fused: bool = False,  # (C4) the compressor task already wrote the row (compressor_layer ckv_output): this task only waits for
                              # the compressor's counter and releases token t's ckv counter
        block_dim: tuple = (256, 1, 1),
    ):
        """Task t = token t: DeepSeek-V4.1's compressed KV write (model.py Attention._compress_kv): when token t's group
        completed, the latent's RoPE at p + 1 - R on the last RD columns -> bf16 -> fp4 per 16 columns with an E4M3 scale into
        row p / R of token t's compressed KV cache (written by pointer). The node's counter t counts token t's task (sparse_attn
        waits for it). params = [D, RD, R, CAP]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        if p is None or p.name != "compressor":
            raise ValueError(f"ckv_post_layer: the input must be a compressor node's output; it comes from "
                             f"{p.name if p else 'the graph inputs'}")
        T, D = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("ckv_post_layer", input=(input, bfloat16), positions=(positions, int32), freqs=(freqs, float32),
                     output=(output, uint8))
        RD, CAP = 2 * freqs.dim(1), output.dim(1)
        assert D == 512 and RD == 64 and ratio == p.params[1]
        mega = output.dim(2) == 584
        assert output.num_dims == 3 and (output.dim(0), output.dim(2)) in ((T, D // 2 + D // 16), (T, 584))
        # the latent whole: a task waits for all of the compressor's tasks (its counter)
        assert CAP % 128 == 0 and pages is not None and pages.num_dims == 2 and (pages.dim(0), pages.dim(1)) == (T, CAP // 128)
        self._dtypes("ckv_post_layer", pages=(pages, int32))
        if fused:
            assert len(p.params) >= 5 and p.params[3] == RD and p.params[4] == CAP, \
                "ckv_post_layer(fused=True): the compressor must carry the same fused ckv parameters"
        params = [D, RD, ratio, CAP]
        if mega or fused:
            params.append(1 if mega else 0)
        if fused:
            params.append(1)
        self._add_node("ckv_post", (T, 1, 1), block_dim, [input, positions, freqs, output],
                       [(-1, -1, -1), (0, -1, -1), (-1, -1, -1), (0, -1, -1)], params, counters=T,
                       buf_slots=[self._tensor_slot(positions), self._tensor_slot(freqs), self._tensor_slot(output),
                                  self._tensor_slot(pages)])

    def situ_and_mul_layer(
        self,
        input: DTensor,     # shared gate_up [T, 2 * SHR] int64 fixed point (a gemm_tile node's output, combine "add")
        output: DTensor,    # h_s [T, SHR] bf16
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x = h_s features [F x, F x + F), from the gate and up columns of those features in shared gate_up (blocks of 128
        columns: 64 gate, then their 64 up). Default F = 64 (12 tasks); the compiler may give F = 32, 64, 96 or 128 (24, 12, 8, 6
        tasks): grid x in units of 32 columns, at most 8 per task of the input (F = 128 reads 256 input columns)."""
        T, SHR = self._tokens(input.dim(0)), output.dim(1)
        self._dtypes("situ_and_mul_layer", input=(input, int64), output=(output, bfloat16))
        assert input.num_dims == 2 and output.num_dims == 2 and input.dim(1) == 2 * SHR and output.dim(0) == T and SHR % 64 == 0
        self._add_node("situ_and_mul", (output.dim(1) // 64, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [], changeable_grid_dims={0: (32, 1, 8)},
                       out_buffer=lambda n: (T * SHR * 2, -1, False), counters=1,   # h_s bf16; a count of tasks
                       cost_inputs=[0])   # waits for shared gate_up's K parts

    def silu_and_mul_layer(
        self,
        input: DTensor,     # shared gate_up [T, 2 * SHR] int64 fixed point (a gemm_tile or scaled_gemm_tile node, combine "add")
        output: DTensor,    # h_s [T, SHR] bf16
        swiglu_limit: float = None,   # gate clamped to at most this, up to [-limit, limit] first (GLM-5.3-Flash: 10); None: none
        block_dim: tuple = (256, 1, 1),
    ):
        """Compute h_s = bf16(SiLU(gate) * up) for the shared expert. params = [] or [the swiglu limit as fp32 bits].

        Task x writes features [F x, F x + F). Each input block holds 64 gate values, then 64 up values.
        The default F is 64. The compiler can select F = 32, 64, 96, or 128 when SHR is divisible by F.
        The grid uses units of 32 input columns, with at most 8 units per task.
        F = 128 reads 256 input columns. tasks/silu_and_mul.cuh implements this task.
        situ_and_mul_layer implements K3's different activation, SiTU.
        """
        T, SHR = self._tokens(input.dim(0)), output.dim(1)
        self._dtypes("silu_and_mul_layer", input=(input, int64), output=(output, bfloat16))
        assert input.num_dims == 2 and output.num_dims == 2 and input.dim(1) == 2 * SHR and output.dim(0) == T and SHR % 64 == 0
        assert swiglu_limit is None or (math.isfinite(swiglu_limit) and swiglu_limit > 0)
        self._add_node("silu_and_mul", (output.dim(1) // 64, 1, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [] if swiglu_limit is None else [float_bits(swiglu_limit)],
                       changeable_grid_dims={0: (32, 1, 8)},
                       out_buffer=lambda n: (T * SHR * 2, -1, False), counters=1,   # h_s bf16; a count of tasks
                       cost_inputs=[0])   # waits for shared gate_up's K parts

    def moe_experts_layer(
        self,
        z_q: DTensor, pairs: DTensor,        # z_q uint8 (sum_quant_send's output), the routing pairs int64 (topk_route's)
        w13: DTensor, w13_scales: DTensor,   # MXFP4 weights and their scales, uint8 (the scales read through the tensor maps only)
        w2: DTensor, w2_scales: DTensor,
        output: DTensor,    # R [T x K, L] fp32: this GPU's routed rows, one per (token, routed expert k); allreduce_send adds a
                            # token's K in order (shared down is its own gemm_tile node)
        block_dim: tuple = (256, 1, 1),
    ):
        """One task per SM (task x on SM x); the SMs take the expert work from a queue at run time; the output rows are the
        node's buffer. Declares what its kernel template (tasks/moe_experts.cuh ExpertSlots) reads: h_q and its scales (scratch),
        the tensor maps of the expert weights and scales, of z_q (both sets of the exchange region) and of h_q; its counters: the
        SMs done, the queue's next entry, per expert slot (T x K of them) the W13 items done (one line, one line, T x K / 32 lines).
        Sizes: E experts and K per token (pairs, topk_route's params), L = z_q's width, IR = the expert intermediate on this GPU
        (w13 [E, 2 IR, L / 2] MXFP4 bytes, w2 [E, L, IR / 2]; their scales one byte per 32 values); params = [IR]."""
        T, K, L = self._tokens(pairs.dim(0)), pairs.dim(1), z_q.dim(1)
        E, IR = w13.dim(0), w13.dim(1) // 2
        NSLOT, KT_L, KT2 = T * K, L // 128, IR // 128
        self._dtypes("moe_experts_layer", z_q=(z_q, uint8), pairs=(pairs, int64), w13=(w13, uint8), w13_scales=(w13_scales, uint8),
                     w2=(w2, uint8), w2_scales=(w2_scales, uint8), output=(output, float32))
        assert w13.num_dims == 3 and (w13.dim(1), w13.dim(2)) == (2 * IR, L // 2) and IR % 128 == 0 and L % 128 == 0
        assert w2.num_dims == 3 and (w2.dim(0), w2.dim(1), w2.dim(2)) == (E, L, IR // 2)
        assert (w13_scales.dim(0), w13_scales.dim(1), w13_scales.dim(2)) == (E, 2 * IR, L // 32)
        assert (w2_scales.dim(0), w2_scales.dim(1), w2_scales.dim(2)) == (E, L, IR // 32)
        assert (output.dim(0), output.dim(1)) == (T * K, L)
        from .compiler import graph_nodes, producer_of
        zq = producer_of(z_q, graph_nodes(self))
        if zq is None or not zq.info["exchange"]:
            raise ValueError("moe_experts_layer: z_q must be a node's output in the exchange region (sum_quant_send_layer)")
        route = producer_of(pairs, graph_nodes(self))
        if route is None or route.name != "topk_route" or list(route.params) != [E, K]:
            raise ValueError(f"moe_experts_layer: the pairs must be a topk_route node's over the {E} experts of w13")
        nbytes = lambda t: t.dim(0) * t.dim(1) * t.dim(2)
        hq = self._scratch("moe_experts.h_q", NSLOT * T * IR)                        # every row written before its counter lets W2 read it
        hsf = self._scratch("moe_experts.h_q_scales", NSLOT * KT2 * SF_CHUNK, 0)     # the scale chunks' unused bytes stay 0
        w13_pieces, w2_pieces = nbytes(w13) // 8192, nbytes(w2) // 8192              # MXFP4: 128 x 128 pieces of 8 KB, scales 512 B each
        maps = []
        for weight, scales, pieces in ((w13, w13_scales, w13_pieces), (w2, w2_scales, w2_pieces)):
            maps += [self._map("wblk", ("t", weight), (pieces, 1)), self._map("wblk", ("t", weight), (pieces, 2)),
                      self._map("sf", ("t", scales), (pieces, 1)), self._map("sf", ("t", scales), (pieces, 2))]
        for kind, offset, dims in (("act8", 0, (L, T)), ("act8kt", 0, (L, T, 2)), ("sf", T * L, (KT_L, KT_L))):
            first = self._map(kind, ("x", zq.info["buf"], offset, 0), dims)      # z_q in set 0, then set 1 (the next slot)
            assert self._map(kind, ("x", zq.info["buf"], offset, 1), dims) == first + 1
            maps.append(first)
        maps += [self._map("act8kt", ("b", hq, 0), (IR, NSLOT * T, KT2)), self._map("sf", ("b", hsf, 0), (NSLOT * KT2, KT2))]
        tensors = [z_q, pairs, w13, w2, output]
        self._add_node("moe_experts", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors),
                       [IR], one_task_per_sm=True, out_buffer=lambda n: (T * K * L * 4, -1, False), counters=32 * 2 + NSLOT,
                       buf_slots=[hq, hsf], map_slots=maps)

    def scaled_moe_experts_layer(
        self,
        z_q: DTensor, pairs: DTensor,        # z_q uint8 (group_quant's output), the routing pairs int64 (topk_route's)
        w13: DTensor, w13_scales: DTensor,   # e4m3 weights (uint8) and their fp32 block scales (read by pointer)
        w2: DTensor, w2_scales: DTensor,
        output: DTensor,    # R [T x K, L] fp32: this GPU's routed rows, one per (token, routed expert k); allreduce_send adds a
                            # token's K in order
        swiglu_limit: float = None,   # gate clamped to at most this, up to [-limit, limit] first (GLM-5.3-Flash: 10); None: none
        prof: DTensor = None,   # int64 [SMs, 256], a graph input: per-SM stamps of the node's phases (scaled_moe::moe_prof_event:
                                # W13 items, W2 tiles, the ring switch, the W2 loaders' waits); None: none compiled in
        last: DTensor = None,   # T = 64: int32 [1 + 40], a graph tensor the launches share (zeros at first): the node writes the
                                # experts its queue took first, and the next launch brings their W13 weights into L2 while its
                                # routing lands (scaled_moe::Slots PFE, LAST); None: the bank's first 40 experts
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the routed FP8 experts in tasks/scaled_moe_experts.cuh.

        Weights retain the checkpoint's e4m3 bytes and fp32 scales for 128 x 128 blocks.
        Activations x and h use e4m3, with an fp32 scale per token and 128 values. The expert activation is SiLU.
        One task runs on each SM. The SMs take expert work from a shared queue and write routed output rows.
        buf_slots: the scratch buffers for h_q and its scales, and the fp32 weight scales (by pointer).
        map_slots: the tensor maps of the weights, of z_q in both exchange sets, and of h_q (scaled_moe::Slots).
        Counters track completed SMs, the next queue entry and completed W13 items per expert slot.
        The first two counters each reserve 32 words. The third reserves NSLOT words, then the pair counters of single-item W13
        entries (num_sms / 2 words; a layer of few live rows: topk_route's valid_rows, e.g. 1 or 2 of T = 8).
        E is the expert count. K is the experts per token. L is the hidden width.
        IR is this GPU's expert intermediate width: 128 or 256. GLM-5.3 therefore needs TP8 or TP16. A wider intermediate (GLM-5.3-
        Flash at TP4: 512) is sub-experts: topk_route_layer(sub_experts=) and a bank of E x sub_experts experts; then E and K here
        are the bank's (topk_route's times sub_experts). A shared expert can be in the bank too (topk_route_layer(shared_experts=),
        its sub-experts after the routed ones, every token's, weight 1): its rows are then the last of each token's in R.
        Weight layouts from fp8_fp32scale_weights:
          w13: [E, 2 IR, L] e4m3 bytes; scales: [E, IR / 128, L / 128, 2] fp32 (gate, up).
          w2: [E, L, IR] e4m3 bytes; scales: [E, L / 128, IR / 128] fp32.
        z_q must come from group_quant_layer. params = [IR] or [IR, the swiglu limit as fp32 bits].
        """
        from .compiler import graph_nodes, producer_of
        T, K, L = self._tokens(pairs.dim(0)), pairs.dim(1), z_q.dim(1)
        E, IR = w13.dim(0), w13.dim(1) // 2
        # expert slots (scaled_moe::Slots NSLOT): at most every pair its own expert, at most every expert of the bank (T = 64)
        NSLOT, KT_L, KT2 = min(T * K, (E + 31) // 32 * 32), L // 128, IR // 128
        self._dtypes("scaled_moe_experts_layer", z_q=(z_q, uint8), pairs=(pairs, int64), w13=(w13, uint8),
                     w13_scales=(w13_scales, float32), w2=(w2, uint8), w2_scales=(w2_scales, float32), output=(output, float32))
        dims = lambda t: tuple(t.dim(i) for i in range(t.num_dims))
        assert dims(w13) == (E, 2 * IR, L) and dims(w2) == (E, L, IR) and IR % 128 == 0 and L % 128 == 0 and KT2 <= 2
        assert dims(w13_scales) == (E, IR // 128, KT_L, 2) and dims(w2_scales) == (E, KT_L, KT2)
        assert (output.dim(0), output.dim(1)) == (T * K, L)
        if any(n.name in ("moe_experts", "scaled_moe_experts") for n in graph_nodes(self)):
            # the expert phase switch runs once per kernel (KernelLocals::ring_relaid): a second expert node would skip it
            raise ValueError("scaled_moe_experts_layer: the graph already has an expert node; one expert node per graph")
        zq = producer_of(z_q, graph_nodes(self))
        if zq is None or zq.name != "group_quant":
            raise ValueError("scaled_moe_experts_layer: z_q must be a group_quant node's output")
        route = producer_of(pairs, graph_nodes(self))
        dup = route.params[3] if route is not None and len(route.params) >= 4 and route.params[3] > 1 else 1
        shared = route.params[4] if route is not None and len(route.params) >= 5 else 0   # (params[5]: its live rows)
        if route is None or route.name != "topk_route" or [p * dup + shared for p in route.params[:2]] != [E, K]:
            raise ValueError(f"scaled_moe_experts_layer: the pairs must be a topk_route node's over the {E} experts of w13")
        assert swiglu_limit is None or (math.isfinite(swiglu_limit) and swiglu_limit > 0)
        hq = self._scratch("scaled_moe_experts.h_q", NSLOT * T * IR)          # every row written before its counter lets W2 read it
        # the single-item W13 entries (scaled_moe::Slots SINGLE: the live rows' slots have at most num_sms W13 items, and h_q's
        # scales can hold their amax too: T >= 8 as the buffer is; a layer of fewer tokens has it sized for both)
        live = route.params[5] if len(route.params) >= 6 and route.params[5] > 0 else T
        nsm = self._num_sms()
        single = (live * (K - shared) + shared) * (IR // 64) <= nsm and (T < 8 or 2 * NSLOT * KT2 >= 3 * nsm)
        hsf_floats = NSLOT * T * KT2
        if T < 8:   # whole 16-B words: W2 copies a slot's scales as such (T = 1: 8 bytes a slot)
            hsf_floats = -(-max(hsf_floats, nsm * T // 2 + nsm * T if single else 0) // 4) * 4
        hsf = self._scratch("scaled_moe_experts.h_q_scales", hsf_floats * 4)   # written before its counter lets W2 read it
        w13_pieces, w2_pieces = E * 2 * IR * L // 16384, E * L * IR // 16384   # one 128 x 128 e4m3 piece: 16 KB
        bufs = [hq, hsf, self._tensor_slot(w13_scales), self._tensor_slot(w2_scales)]
        if prof is not None:   # buffer slot 4 (scaled_moe::Slots PROF)
            self._dtypes("scaled_moe_experts_layer", prof=(prof, int64))
            assert (prof.dim(0), prof.dim(1)) == (self._num_sms(), 384), "prof: [SMs, scaled_moe::MOE_PROF_WORDS] int64"
            bufs.append(self._tensor_slot(prof))
        if last is not None:   # buffer slot 5 (scaled_moe::Slots LAST)
            self._dtypes("scaled_moe_experts_layer", last=(last, int32))
            assert T == 64 and last.dim(0) == 1 + 40, "last: int32 [1 + scaled_moe::Slots PFE], a T = 64 layer"
            bufs += ([-1] if prof is None else []) + [self._tensor_slot(last)]
        maps = [self._map("wblk8", ("t", w13), (w13_pieces, 1)), self._map("wblk8", ("t", w13), (w13_pieces, 2)),
                self._map("wblk8", ("t", w2), (w2_pieces, 1)), self._map("wblk8", ("t", w2), (w2_pieces, 2))]
        for kind, dims_ in (("act8", (L, T)), ("act8kt", (L, T, 2))):
            first = self._map(kind, ("x", zq.info["buf"], 0, 0), dims_)       # z_q in set 0, then set 1 (the next slot)
            assert self._map(kind, ("x", zq.info["buf"], 0, 1), dims_) == first + 1
            maps.append(first)
        maps.append(self._map("act8kt", ("b", hq, 0), (IR, NSLOT * T, KT2)))
        tensors = [z_q, pairs, w13, w2, output]
        pairc = nsm // 2 if single else 0   # the pair counters of the single-item W13 entries
        self._add_node("scaled_moe_experts", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors),
                       [IR] if swiglu_limit is None else [IR, float_bits(swiglu_limit)], one_task_per_sm=True,
                       out_buffer=lambda n: (T * K * L * 4, -1, False),
                       counters=32 * 2 + NSLOT + pairc, buf_slots=bufs, map_slots=maps)

    def swiglu_moe_experts_layer(
        self,
        x_q: DTensor, pairs: DTensor,        # x_q uint8 (act_quant's output of x), the routing pairs int64 (topk_route's)
        w13: DTensor, w13_scales: DTensor,   # MXFP4 weights and their scales, uint8, in pieces (below)
        w2: DTensor, w2_scales: DTensor,
        output: DTensor,    # R [T x K, L] fp32: this GPU's routed rows, one per (token, routed expert k)
        swiglu_limit: float,   # the SwiGLU clamp (model.py Expert: up to [-L, L], gate to <= L)
        block_dim: tuple = (256, 1, 1),
        *, mega_w2_pack: bool = False, pad_features: int = 0, w2_tail: DTensor = None,
    ):
        """Declare DeepSeek-V4.1's routed experts (tasks/swiglu_moe_experts.cuh): moe_experts' queue, table and roles, with
        h = bf16(silu(gate) up) after gate and up are rounded to bf16 and clamped, act_quant's formula for h_q, W2 through the
        weight ring, and R's row = the routing weight x W2's result (SGLang's and vLLM's order; the official model.py applies the
        weight to h before W2). One task per SM.
        Sizes: E experts and K per token (pairs; topk_route's DeepSeek-V4 gate, which sorts a token's pairs by expert id: R's row
        (t, k) is the token's k-th expert in ascending id), L = x_q's width, I = this GPU's expert intermediate (a multiple of
        64), IRP = I padded to whole 128 tiles (W2's K; h_q's columns [I, IRP) stay 0: zeroed scratch no task writes).
        Weights (uint8), 128 x 128 MXFP4 pieces (8 KB: [128 rows][64 B]) with a 512-B scale chunk each, in piece order:
          w13 [E, 2 I, L / 2]: per expert I / 64 items of 64 gate rows then the same 64 up rows, each in L / 128 K pieces;
          w13_scales [E, 2 I, L / 32] the chunks in the same order;
          w2 [E, L, IRP / 2]: per expert L / 128 output tiles, each in IRP / 128 K pieces (columns [I, IRP) zero);
          w2_scales [E, L, IRP / 32].
        mega_w2_pack selects FlashInfer's row-major shuffled W2 and the matching ordered 128x8 MMA path. Its scale
        chunks use the same piece order, with the 32-row shuffle applied before interleave.
        params = [I, clamp's fp32 bits, optional W2 layout]."""
        from .compiler import graph_nodes, producer_of
        T, K, L = self._tokens(pairs.dim(0)), pairs.dim(1), x_q.dim(1)
        E, I = w13.dim(0), w13.dim(1) // 2
        IRP = -(-I // 128) * 128
        NSLOT, KT_L, KT2 = T * K, L // 128, IRP // 128
        self._dtypes("swiglu_moe_experts_layer", x_q=(x_q, uint8), pairs=(pairs, int64), w13=(w13, uint8),
                     w13_scales=(w13_scales, uint8), w2=(w2, uint8), w2_scales=(w2_scales, uint8), output=(output, float32))
        dims = lambda t: tuple(t.dim(i) for i in range(t.num_dims))
        assert I % 64 == 0 and L % 128 == 0 and KT2 >= 3, "whole 64-feature items; W2 in at least 2 ring stages"
        assert pad_features == 0 or (pad_features == 32 and not mega_w2_pack), \
            "swiglu_moe_experts_layer: pad_features is E4's TP8 32-feature zero pad only"
        assert dims(w13) == (E, 2 * I, L // 2) and dims(w13_scales) == (E, 2 * I, L // 32)
        assert dims(w2) == (E, L, IRP // 2) and dims(w2_scales) == (E, L, IRP // 32)
        assert dims(output) == (T * K, L)
        assert math.isfinite(swiglu_limit) and swiglu_limit > 0
        nodes = graph_nodes(self)
        if any(n.name in ("moe_experts", "scaled_moe_experts", "swiglu_moe_experts") for n in nodes):
            # the expert phase switch runs once per kernel (KernelLocals::ring_relaid): a second expert node would skip it
            raise ValueError("swiglu_moe_experts_layer: the graph already has an expert node; one expert node per graph")
        xq = producer_of(x_q, nodes)
        if xq is None or xq.name != "act_quant" or list(xq.params) != [L]:
            raise ValueError("swiglu_moe_experts_layer: x_q must be an act_quant node's output of x (a graph input)")
        route = producer_of(pairs, nodes)
        _rlen = len(route.params) if route is not None else 0
        # (9: + params[8] = 1 RT_ROWS, runtime live rows with COPY0 params[7] = 1)
        if route is None or route.name != "topk_route" or _rlen not in (7, 8, 9) or \
                list(route.params[:2]) != [E, K] or route.params[6] != 1 or \
                (_rlen == 9 and (route.params[7] != 1 or route.params[8] != 1)):   # (8: + idle rows on row 0's experts)
            raise ValueError(f"swiglu_moe_experts_layer: the pairs must be a topk_route node's with the DeepSeek-V4 gate "
                             f"(score_func 'sqrtsoftplus') over the {E} experts of w13")
        if mega_w2_pack and T > 8:
            raise ValueError("FlashInfer W2 requires at most eight token columns")
        ready = getattr(self, "moe_ready_send", False)
        if ready and ((T, K, E, L) != (6, 6, 384, 5120) or mega_w2_pack
                      or self.moe_rows_poll or getattr(self, "moe_stage_slot", False)):
            raise ValueError("MoE ready-send supports only resident main T6 top6 legacy routing/W2")
        ready_bufs = ([self._scratch("swiglu_moe_experts.ready", T * K * (L // 128) * 4,
                                    reset=0, by_reader=False)] if ready else [])
        hq_rows = NSLOT * max(8, T)  # per-expert MMA tile padding; six graph rows remain six.
        hq = self._scratch("swiglu_moe_experts.h_q", hq_rows * IRP)              # zeroed once: columns [I, IRP) stay 0
        hsf = self._scratch("swiglu_moe_experts.h_q_scales", NSLOT * KT2 * SF_CHUNK)   # the chunks' unused bytes stay 0
        maps = []
        for down, (weight, scales) in enumerate(((w13, w13_scales), (w2, w2_scales))):
            pieces = weight.dim(0) * weight.dim(1) * weight.dim(2) // 8192
            if down and mega_w2_pack:
                maps += [self._map("mega_w2", ("t", weight), (E, L, IRP, n)) for n in (1, 2)]
            else:
                maps += [self._map("wblk", ("t", weight), (pieces, n)) for n in (1, 2)]
            maps += [self._map("sf", ("t", scales), (pieces, n)) for n in (1, 2)]
        maps += [self._map("act8", ("t", x_q), (L, T)), self._map("act8kt", ("t", x_q), (L, T, 2)),
                 self._map("sf", ("b", xq.info["buf"], T * L), (KT_L, KT_L)),
                 self._map("act8kt", ("b", hq, 0), (IRP, hq_rows, 2)), self._map("sf", ("b", hsf, 0), (NSLOT * KT2, 1)),
                 self._map("act8", ("b", hq, 0), (IRP, hq_rows)), self._map("sf", ("b", hsf, 0), (NSLOT * KT2, 2))]
        # (SWIGLU_W2_PAIR_BOX2, default ON since ar.717 combo; explicit =0 in flags or
        # DSV41_SWIGLU_W2_PAIR_BOX2=0 disables) two 4-D maps over the existing [E][OT2][KT2] piece / chunk
        # order let load_w2_pair_job load a W2 tile pair's same-K weight pieces (and scale chunks) with
        # one TMA each (boxes {128,128,1,2} / {128,4,1,2}); node map slots 15, 16 (C++ Slots W2P/W2PSF).
        w2_box2 = _w2_pair_box2_enabled() and not mega_w2_pack
        if w2_box2:
            assert (L // 128) % 2 == 0, \
                "swiglu_moe_experts_layer: SWIGLU_W2_PAIR_BOX2 pairs consecutive W2 output tiles (even L/128)"
            ntiles = E * (L // 128)
            maps += [self._map("w2pair", ("t", w2), (ntiles, KT2)),
                     self._map("w2pairsf", ("t", w2_scales), (ntiles, KT2))]
        # (SWIGLU_W13_MT4_TMA1, default OFF) single-box 3-D 16U4_ALIGN16B view of the
        # existing w13 tensor for the 32-feature pad item (mt = I/64 - 1): each 8-KB
        # piece is two 4096-B halves (gate 64 rows | up 64 rows) whose first 32 rows
        # are the real rows for that item; gd={128,32,2*pieces}, gs={64,4096},
        # box={128,64,4} reads gate/up of two consecutive pieces and TMA zero-fills
        # rows 32..63 of each half. Appended after the optional W2 pair maps: node map
        # slot 15 without them, 17 with them (C++ Slots W13T4). No weight repack, no
        # memory change; SMEM image, expect bytes and TMA issue count unchanged.
        if _w13_mt4_tma1_enabled() and pad_features == 32 and not mega_w2_pack:
            assert (L // 128) % 2 == 0, \
                "swiglu_moe_experts_layer: SWIGLU_W13_MT4_TMA1 needs an even W13 K-tile count (L % 256 == 0)"
            pieces = w13.dim(0) * w13.dim(1) * w13.dim(2) // 8192
            assert pieces == E * (I // 64) * (L // 128), \
                "swiglu_moe_experts_layer: SWIGLU_W13_MT4_TMA1 needs the standard [E][2 I][L/2] w13 layout"
            maps += [self._map("w13mt4", ("t", w13), (pieces,))]
        # (SWIGLU_W2_TAIL_TMA1, default OFF) two UINT8 maps over the derived
        # [E][OT2][128 rows][32 B] W2 residual tensor: gd={32,128,E*OT2},
        # gs={32,4096}, boxes {128,128,1} (single) / {128,128,2} (tile pair);
        # bytes 32..127 of each 128-B SMEM row are OOB zero-filled, matching the
        # baseline 16U4_ALIGN16B SMEM image. Appended after the optional w13mt4
        # map: node map slot 15/17/18 depending on the pair and w13 flags (C++
        # W2TailSlots). Only the standard TP8 pad shape (PAD=32, I=320, KT2=3).
        w2_tail_on = (_w2_tail_tma1_enabled() and pad_features == 32 and not mega_w2_pack
                      and I == 320 and IRP // 128 == 3)
        if w2_tail_on:
            assert w2_tail is not None, \
                "swiglu_moe_experts_layer: SWIGLU_W2_TAIL_TMA1 needs the derived w2_tail tensor"
            assert w2_tail.dtype == uint8 and dims(w2_tail) == (E, L // 128, 128, 32), \
                "swiglu_moe_experts_layer: w2_tail must be uint8 [E, L/128, 128, 32]"
            assert (L // 128) % 2 == 0, \
                "swiglu_moe_experts_layer: SWIGLU_W2_TAIL_TMA1 pairs consecutive W2 output tiles (even L/128)"
            ntiles = E * (L // 128)
            maps += [self._map("w2tail", ("t", w2_tail), (ntiles, 1)),
                     self._map("w2tail", ("t", w2_tail), (ntiles, 2))]
        tensors = [x_q, pairs, w13, w2, output]
        if w2_tail_on:
            tensors.append(w2_tail)
        # (DSV41_MOE_SLOT) the node's own launch: grid = the plan's entry upper bound, min(E, T K) experts x (MT13 + OT2)
        # entries -- a bound from the routing's shape, as Mega's max_ctas is, not from the SM count. Without the flag the
        # node stays in the resident kernel, one task per SM. See tasks/swiglu_moe_experts.cuh moe_stage_kernel.
        entries = (min(E, T * K) * (I // 64 + L // 128)) if getattr(self, "moe_stage_slot", False) else None
        self._add_node("swiglu_moe_experts", (entries, 1, 1) if entries else (self._num_sms(), 1, 1), block_dim,
                       tensors, [(-1, -1, -1)] * len(tensors),
                       ([I, float_bits(swiglu_limit), 0, pad_features] if pad_features
                        else [I, float_bits(swiglu_limit)] + ([1] if mega_w2_pack else [])),
                       one_task_per_sm=entries is None,
                       out_buffer=(lambda n: (T * K * L * 4, 0xFF, True)) if self.moe_rows_poll else   # (C12: polled, re-armed)
                       # (DSV41_HOP_GRAPH) reset even when not polled: the graph replay read a stale routed_rows at
                       # its third replay (only the MoE's sum_store reads these rows; the attention hop was stable).
                       (lambda n: (T * K * L * 4, 0, False)), counters=32 * 2 + NSLOT, buf_slots=[hq, hsf] + ready_bufs,
                       map_slots=maps)

    # ---- after moe_experts (tasks/allreduce_send.cuh, sum_rmsnorm.cuh, sum_gpus.cuh, sum_send.cuh, residual_add.cuh). The
    # graph tensors between them (the sent partial sums, sum_rmsnorm's Rn, sum_gpus's Ssum, latent_up's K parts, sum_send's o)
    # stand for the buffers the bodies use; their input maps give the dependencies.
    def allreduce_send_layer(
        self,
        input: DTensor,         # fp32 [T x G, W], a node's output buffer: G rows per token (added in order), e.g. this GPU's routed
                                # rows R [T x 16, LAT] (moe_experts, scaled_moe_experts) or S [T, H] (the shared down node)
        output: DTensor,        # what is sent: [T, W] bf16 (its buffer: [num_gpus][T][W] bf16 in the exchange region)
        num_tasks: int = None,  # slices of the partial sum; default: one per task of the producer (as its grid is now)
        block_dim: tuple = (256, 1, 1),
        dest_mc: DTensor = None,  # (11-20, DSV41_ENGRAM=2) with output a graph tensor [num_gpus T, W] bf16 (its local copy):
                                  # the rows go there instead of into the exchange region, through dest_mc (a graph tensor
                                  # bound to its multicast address); its reader re-arms it
        gen: DTensor = None,      # (12.59.6) [1] int32, read on the device: the 3-generation kv's generation. The tensor
                                  # is three generations long; with gen each store lands in exactly one, the one its
                                  # reader polls. Without it every store goes to generation 0 (the demos' one set).
    ):
        """Task x: slice x of this GPU's partial sum (bf16) to every GPU, into this GPU's slot of the node's output (in the exchange
        region), once the input's producer is done (all its tasks, counted in its counter). params = [W, G, FX]. When the producer is
        moe_experts or scaled_moe_experts, re-arm z_q here only if that producer is its sole reader.
        buf_slots = [z_q's buffer slot] enables re-arm; [-1] disables it. With other readers, reset z_q before each launch instead.
        Declare all other z_q readers before this call so the reader check sees them."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        # a gemm_tile node's K parts in slots (no counter: each part is polled, tasks/allreduce_send.cuh)
        # (polled: rows of this GPU only, the same layout with one GPU)
        slots_src = (p is not None and p.name == "gemm_tile" and p.params[0] == COMBINE["slots"] and
                     (p.params[3] == 0 or self.num_gpus == 1))
        # (11-20, DSv4.1's Engram wkv) a gemm_fp8_tile node's K parts in slots (one group, no fused input, no weights_after):
        # the same [K parts][T][N] fp32 layout, polled, added in order and re-armed the same way; params[3] = 2 says so
        fp8_slots = (p is not None and p.name == "gemm_fp8_tile" and p.params[0] == COMBINE["slots"] and len(p.params) == 4
                     and p.params[3] == 1)
        slots_src = slots_src or fp8_slots
        if p is None or p.info["buf"] < 0 or (p.info["counter"] < 0 and not slots_src):
            raise ValueError(f"allreduce_send_layer: the input must be a node's output buffer whose node counts its tasks, or a "
                             f"gemm_tile node's output in slots; it comes from {p.name if p else 'the graph inputs'}")
        GPUS = self.num_gpus
        T, W = self._tokens(output.dim(0) // (GPUS if dest_mc is not None else 1)), output.dim(1)
        fx = input.dtype == int64   # a COMBINE_ADD GEMM's sums (its K parts): a task per 128-column block, after its parts
        if fx:
            if p.name not in ("gemm_tile", "scaled_gemm_tile") or p.params[0] != 1:
                raise ValueError("allreduce_send_layer: an int64 input is a COMBINE_ADD GEMM's output")
            assert W % 128 == 0 and input.dim(0) == T
            self._dtypes("allreduce_send_layer", output=(output, bfloat16))
            num_tasks = W // 128
        else:
            self._dtypes("allreduce_send_layer", input=(input, float32), output=(output, bfloat16))
        assert input.dim(0) % T == 0 and input.dim(1) == W and W % 8 == 0
        assert not slots_src or input.dim(0) == T, "allreduce_send_layer: a gemm_tile input has one row per token"
        rearm = -1
        if p.name in ("moe_experts", "scaled_moe_experts"):   # z_q: its first input; another reader (scaled_gemm_tile) can still read it
            zq = p.inputs[0]
            readers = [n for n in graph_nodes(self) if any(t.guid == zq.guid for t in n.inputs)]
            if len(readers) == 1:
                rearm = producer_of(zq, graph_nodes(self)).info["buf"]
        if dest_mc is not None:   # into a graph tensor (tasks/allreduce_send.cuh TO_T): params[4] = 1
            assert slots_src and not fx and output.dim(0) == GPUS * T, "allreduce_send into a tensor: a GEMM's K parts in slots"
            self._dtypes("allreduce_send_layer", dest_mc=(dest_mc, bfloat16))
            _p = [W, 1, 0, 2 if fp8_slots else 0, 1]
            _slots = [-1, self._tensor_slot(dest_mc), self._tensor_slot(output)]
            if gen is not None:   # (12.59.6) params {5: flag, 6: the counter's slot}: one generation, not all three
                self._dtypes("allreduce_send_layer", gen=(gen, int32))
                assert gen.num_dims == 1 and gen.dim(0) == 1, "allreduce_send_layer: gen is the [1] int32 step counter"
                _p += [1, len(_slots)]
                _slots += [self._tensor_slot(gen)]
            self._add_node("allreduce_send", (num_tasks or p.grid[0] * p.grid[1] * p.grid[2], 1, 1), block_dim, [input, output],
                           [(-1, -1, -1)] * 2, _p, buf_slots=_slots, cost_inputs=[0])
            return
        self._add_node("allreduce_send", (num_tasks or p.grid[0] * p.grid[1] * p.grid[2], 1, 1), block_dim, [input, output],
                       [(-1, -1, -1)] * 2, [W, input.dim(0) // T, int(fx)] + ([2] if fp8_slots else []),
                       out_buffer=lambda n: (GPUS * T * W * 2, 0xFF, True), exchange=True, buf_slots=[rearm],
                       cost_inputs=[0] if slots_src else [])   # slots: adds the GEMM's K parts

    def sum_rmsnorm_layer(
        self,
        input: DTensor,         # R as sent (allreduce_send's output, bf16)
        gamma: DTensor,         # RMSNorm weight [L] bf16
        output: DTensor,        # Rn [T, L] bf16
        recompute: bool = False,
        eps: float = 1e-5,
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): part x of R's columns for token y (1, 2 or 4 parts: the compiler picks): add R over the GPUs, RMSNorm.
        The tasks of a token need the sum of squares of the whole row. Default: they run at the same time on different SMs and
        swap their sums through a scratch buffer, ss_part (params [0, eps]); with 2 parts the compiler may put the pair on one cluster,
        where they swap in shared memory (params [2, eps], compile_plan). recompute: each task adds the squares of the whole row
        itself (params [1, eps]; no swap, so no rule on where the tasks run). eps: as its fp32 bits (float_bits)."""
        T, L = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("sum_rmsnorm_layer", input=(input, bfloat16), gamma=(gamma, bfloat16), output=(output, bfloat16))
        assert gamma.dim(0) == L and L % 64 == 0 and L // 16 <= 256   # tasks/sum_rmsnorm.cuh rn_threads
        e = float_bits(eps)
        self._add_node("sum_rmsnorm", (4, T, 1), block_dim, [input, gamma, output],
                       [(-1, -1, -1), (-1, -1, -1), (1, 0, -1)], [1 if recompute else 0, e],
                       changeable_grid_dims={0: (L // 4, 1, 4)},   # whole quarters: 1, 2 or 4 tasks per token
                       concurrent_along_axis=None if recompute else 0, cluster_pair_params=None if recompute else [2, e],
                       out_buffer=lambda n: (T * L * 2, 0xFF, False),   # Rn bf16, polled by every latent_up task of its columns
                       buf_slots=[self._tensor_slot(gamma),   # ss_part: read in mode 0 only
                                  self._scratch("sum_rmsnorm.ss_part", lambda n: T * 4 * 4 if n.params[0] == 0 else 0, 0xFF)])

    def sum_gpus_layer(
        self,
        input: DTensor,         # S as sent (allreduce_send's output, bf16)
        output: DTensor,        # Ssum [T, H] bf16
        parts: int = 8,         # tasks per token, each H / parts columns
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): part x of S for token y: add S over the GPUs."""
        T, H = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("sum_gpus_layer", input=(input, bfloat16), output=(output, bfloat16))
        assert H % (8 * parts) == 0 and H // parts // 8 <= 256   # tasks/sum_gpus.cuh: one 8-column vector per thread of a part
        self._add_node("sum_gpus", (parts, T, 1), block_dim, [input, output], [(-1, -1, -1), (1, 0, -1)], [],
                       out_buffer=lambda n: (T * H * 2, 0xFF, True))   # Ssum bf16, polled and re-armed by residual_add

    def sum_send_layer(
        self,
        input: DTensor,         # [T, H] fp32: a gemm_tile node's output in slots (its K parts), its rows split over the GPUs
        output: DTensor,        # o [T, H] bf16: each GPU sends its own rows to every GPU
        slices: int = 14,       # tasks per row block, each 128 / slices of the block's 128 16-B vectors
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (x, y): row block x (this GPU's blocks, as its producer's), slice y of `slices` of the block's vectors: adds the K
        parts, sends to every GPU."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(input, graph_nodes(self))
        assert p is not None and p.name == "gemm_tile" and p.params[0] == COMBINE["slots"] and p.info["rows_split_over_gpus"], \
            "sum_send_layer: the input is a gemm_tile node's output in slots, its rows split over the GPUs"
        T, H = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("sum_send_layer", input=(input, float32), output=(output, bfloat16))
        assert (output.dim(0), output.dim(1)) == (T, H) and H % (128 * self.num_gpus) == 0
        # at most MAX_SUM_PARTS K parts: the producer's tasks take at least K / 128 / MAX_SUM_PARTS pieces of K
        spec = p.info["changeable_grid_dims"].get(1)
        if spec is not None:
            unit, lo, hi = (spec, 1, None) if isinstance(spec, int) else tuple(spec)
            p.info["changeable_grid_dims"][1] = (unit, max(lo, -(-(p.inputs[0].dim(1) // unit) // MAX_SUM_PARTS)), hi)
        assert p.grid[1] <= MAX_SUM_PARTS, f"sum_send_layer: the producer has {p.grid[1]} K parts, at most {MAX_SUM_PARTS}"
        assert 1 <= slices <= 128   # tasks/sum_send.cuh
        self._add_node("sum_send", (H // 128, slices, 1), block_dim, [input, output],
                       [(1, -1, -1), (1, -1, -1)], [], rows_split_over_gpus=True,
                       out_buffer=lambda n: (T * H * 2, 0xFF, True), exchange=True,   # [GPUS][T][H / GPUS] bf16
                       cost_inputs=[0])   # adds the GEMM's K parts

    def residual_add_layer(
        self,
        addend: DTensor,        # S [T, H] bf16, sum_gpus's output buffer
        *,                      # the other arguments by keyword
        input: DTensor = None,  # o [T, H] bf16: this GPU's part, sent by sum_send (every GPU's part arrives through the exchange region),
                                # or a second sum_gpus node's output (GLM-5.3: the routed sum). None: one sum, as in an attention layer
        residual: DTensor,      # [T, H] bf16 (a graph input)
        output: DTensor,        # y [T, H] bf16
        block_dim: tuple = (256, 1, 1),
    ):
        """Task x of the SMs: slice x of y = bf16(bf16(input + addend) + residual), or y = bf16(addend + residual) with no
        input. The residual is a graph input. params = [H]. buf_slots: [residual, output]."""
        T, H = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("residual_add_layer", addend=(addend, bfloat16), residual=(residual, bfloat16), output=(output, bfloat16),
                     **({"input": (input, bfloat16)} if input is not None else {}))
        assert (residual.dim(0), residual.dim(1)) == (T, H) and H % (8 * self.num_gpus) == 0
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        a = producer_of(addend, nodes)
        if a is None or a.name != "sum_gpus":
            raise ValueError("residual_add_layer: the addend from sum_gpus")
        if input is not None:
            o = producer_of(input, nodes)
            if o is None or o.name not in ("sum_send", "sum_gpus"):
                raise ValueError("residual_add_layer: the input from sum_send or sum_gpus")
        if producer_of(residual, nodes) is not None:
            raise ValueError("residual_add_layer: the residual must be a graph input")
        tensors = [addend, residual, output] if input is None else [addend, input, residual, output]
        self._add_node("residual_add", (self._num_sms(), 1, 1), block_dim, tensors, [(-1, -1, -1)] * len(tensors), [H],
                       buf_slots=[self._tensor_slot(residual), self._tensor_slot(output)])

    def _producer(self, layer: str, tensor: DTensor, names: tuple, allow_none: bool = False):
        """Return the node that writes `tensor`. Raise ValueError if the name of that node is not in `names`. With
        allow_none, a graph input (no node writes it) gives None instead of an error."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(tensor, graph_nodes(self))
        if (p is None and not allow_none) or (p is not None and p.name not in names):
            raise ValueError(f"{layer}: the input must be the output of a {' or '.join(names)} node"
                             + (", or a graph input" if allow_none else ""))
        return p

    def _fx_producer(self, layer: str, tensor: DTensor):
        """Return the COMBINE_ADD GEMM node (gemm_tile or scaled_gemm_tile) that writes `tensor` (int64 fixed point [T, N])."""
        p = self._producer(layer, tensor, ("gemm_tile", "scaled_gemm_tile"))
        if p.params[0] != COMBINE["add"]:
            raise ValueError(f"{layer}: the input must be the output of a GEMM node with combine='add'")
        return p

    def _scratch_slot(self, node, name: str) -> int:
        """Return the buffer slot of the scratch buffer `name` of `node` (_scratch). A fused build prefixes a
        sublayer's scratch names ("a.hc_ssq": two sublayers' scratch must not collide, FINDINGS 12.52), so the name
        is matched as a suffix too."""
        for i, b in enumerate(self._bufs):
            if b["kind"] == "scratch" and b.get("node") == node.graph_idx and \
                    (b["name"] == name or b["name"].endswith("." + name)):
                return i
        raise ValueError(f"node {node.graph_idx} ({node.name}) has no scratch buffer {name}")

    def dsa_q_norm_quant_layer(
        self,
        qkva: DTensor,      # the fused A projection [T, N] int64 fixed point: q_a in columns [0, QL), then kv_a
        gamma: DTensor,     # q_a_layernorm weight [QL] fp32 (QL = q_lora_rank: 2048, or 1536 in GLM-5.3-Flash)
        output: DTensor,    # z_q [T, QL] e4m3 bytes (uint8): q_c quantized, as a group_quant node writes it; or q_c [T, QL]
                            # bf16 itself (GLM-5.3-Flash: the input of its bf16 indexer wq_b, a gemm_tile)
        eps: float = 1e-5,
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the MLA q_a_layernorm with the quantization of its output (tasks/dsa_q_norm_quant.cuh). Task t is token t:
        q_c = bf16(RMSNorm(bf16(q_a)) * gamma), computed in fp32. Then z_q = e4m3(q_c / s) with one scale for each 128
        columns (s = max(amax, 1e-10) / 448, as group_quant). The output is in the exchange region in the zq32 layout
        (z_q, then the scales [QL / 128][T]). scaled_gemm_tile reads it after the counter. A reader that polls 16-byte
        units (scaled_moe_experts) must not read it. Thus the host does not fill the buffer with 0xFF before a launch.
        A bf16 output: the node writes q_c [T, QL] bf16 to its own buffer instead (a gemm_tile reads it after the counter).
        params = [QL, eps bits, 1 if the output is bf16 else 0]. buf_slots: [gamma]. One counter: the count of the tasks."""
        self._fx_producer("dsa_q_norm_quant_layer", qkva)
        T, QL = self._tokens(output.dim(0)), output.dim(1)
        bf = output.dtype == bfloat16
        self._dtypes("dsa_q_norm_quant_layer", qkva=(qkva, int64), gamma=(gamma, float32),
                     output=(output, bfloat16 if bf else uint8))
        assert QL in (1536, 2048) and QL <= qkva.dim(1) and gamma.dim(0) == QL
        self._add_node("dsa_q_norm_quant", (T, 1, 1), block_dim, [qkva, output], [(-1, -1, -1), (0, -1, -1)],
                       [QL, float_bits(eps), int(bf)],
                       out_buffer=lambda n: (T * QL * 2, -1, False) if bf else (zq32_bytes(T, QL), -1, False),
                       exchange=not bf, counters=1,
                       buf_slots=[self._tensor_slot(gamma)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_kv_write_layer(
        self,
        qkva: DTensor,          # the fused A projection [T, N] int64 fixed point: kv_c in columns [kv0, kv0 + 512), k_pe after
        gamma: DTensor,         # kv_a_layernorm weight [512] fp32
        cos_sin: DTensor,       # the RoPE table [positions, 64] bf16 (cos 32, then sin 32); None with rope = 0
        seq_lens: DTensor,      # [T] int32: the token of this step is at position seq_lens - 1 (<= 0: an idle slot)
        block_table: DTensor,   # [T, MAXP] int32
        cache: DTensor,         # the latent cache [pages x page, 512 + rope] bf16 (a graph input that the node writes in place)
        kv0: int,               # the first kv_c column of qkva (q_lora_rank)
        page: int = 64,
        eps: float = 1e-5,
        rope: int = 64,         # qk_rope_head_dim: 64, or 0 (GLM-5.3-Flash: no k_pe, rows of 512)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the latent cache write (tasks/dsa_kv_write.cuh). Task t writes the cache row of position seq_lens[t] - 1:
        [bf16(RMSNorm(kv_c) * gamma) | bf16(RoPE(k_pe))]. params = [kv0, page, MAXP, eps bits, rope]. buf_slots: [gamma, cos_sin
        (seq_lens in its place with rope = 0: not read), seq_lens, block_table, cache]. One counter: the count of the tasks."""
        self._fx_producer("dsa_kv_write_layer", qkva)
        T = self._tokens(qkva.dim(0))
        assert rope in (0, 64) and (cos_sin is None) == (rope == 0)
        self._dtypes("dsa_kv_write_layer", qkva=(qkva, int64), gamma=(gamma, float32), seq_lens=(seq_lens, int32),
                     block_table=(block_table, int32), cache=(cache, bfloat16),
                     **({"cos_sin": (cos_sin, bfloat16)} if rope else {}))
        assert kv0 + 512 + rope <= qkva.dim(1) and gamma.dim(0) == 512 and cache.dim(1) == 512 + rope
        assert cache.dim(0) % page == 0 and seq_lens.dim(0) == T and block_table.dim(0) == T
        assert rope == 0 or cos_sin.dim(1) == 64
        self._add_node("dsa_kv_write", (T, 1, 1), block_dim, [qkva, cache], [(-1, -1, -1), (-1, -1, -1)],
                       [kv0, page, block_table.dim(1), float_bits(eps), rope], counters=1,
                       buf_slots=[self._tensor_slot(gamma), self._tensor_slot(cos_sin if rope else seq_lens),
                                  self._tensor_slot(seq_lens), self._tensor_slot(block_table), self._tensor_slot(cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_index_k_write_layer(
        self,
        kw: DTensor,            # the indexer projection x [wk | weights_proj]^T [T, N] int64 fixed point (k: columns [0, 128))
        k_norm_weight: DTensor,  # [128] fp32
        k_norm_bias: DTensor,    # [128] fp32
        cos_sin: DTensor, seq_lens: DTensor, block_table: DTensor,
        index_cache: DTensor,   # [pages, page x 132] uint8 (a graph input that the node writes in place)
        page: int = 64,
        eps: float = 1e-6,
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the indexer key write (tasks/dsa_index_k_write.cuh). Task t writes the key of position seq_lens[t] - 1.
        The task applies LayerNorm to the 128 dims and RoPE to dims [0, 64). Then it quantizes the key to e4m3 with a UE8M0
        scale and writes it in the index-cache page layout. params = [page, MAXP, eps bits]. buf_slots: [k_norm_weight,
        k_norm_bias, cos_sin, seq_lens, block_table, index_cache]. One counter: the count of the tasks."""
        self._fx_producer("dsa_index_k_write_layer", kw)
        T = self._tokens(kw.dim(0))
        self._dtypes("dsa_index_k_write_layer", kw=(kw, int64), k_norm_weight=(k_norm_weight, float32),
                     k_norm_bias=(k_norm_bias, float32), cos_sin=(cos_sin, bfloat16), seq_lens=(seq_lens, int32),
                     block_table=(block_table, int32), index_cache=(index_cache, uint8))
        assert page == 64 and index_cache.dim(1) == page * DSA_INDEX_KEY_BYTES and kw.dim(1) >= 128
        self._add_node("dsa_index_k_write", (T, 1, 1), block_dim, [kw, index_cache], [(-1, -1, -1), (-1, -1, -1)],
                       [page, block_table.dim(1), float_bits(eps)], counters=1,
                       buf_slots=[self._tensor_slot(k_norm_weight), self._tensor_slot(k_norm_bias), self._tensor_slot(cos_sin),
                                  self._tensor_slot(seq_lens), self._tensor_slot(block_table), self._tensor_slot(index_cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_kpool_update_layer(
        self,
        kw: DTensor,            # the indexer projection x [wk | gate | weights_proj]^T [T, N] int64 fixed point (k: columns
                                # [0, 128), the compress gate: [128, 256))
        k_norm_weight: DTensor,  # [128] fp32
        k_norm_bias: DTensor,   # [128] fp32
        ape: DTensor,           # index_kpool_compress_ape [4, 128] fp32
        seq_lens: DTensor,
        req_slots: DTensor,     # [T] int64: the tail row of each token's request (SGLang: req_pool_indices; < 0: idle)
        pooled_block_table: DTensor,   # [T, MAXPP] int32: page of each 64 pools (SGLang: pooled_real_page_table)
        tail_k: DTensor,        # [R, RING, 128] bf16: each request's last keys (slot = position % RING), written in place
        tail_score: DTensor,    # [R, RING, 128] bf16: their compress gates
        pooled_cache: DTensor,  # [pages, page x 132] uint8: the pooled keys, e4m3 then fp32 scales (written in place)
        page: int = 64,
        eps: float = 1e-6,
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the pooled indexer key update of GLM-5.3-Flash (tasks/dsa_kpool_update.cuh, SGLang's
        kpool_decode_update_and_maybe_write_cache). Task t: k = LayerNorm(k) (bf16); at position p = seq_lens[t] - 1 with
        p % 4 = 3, the pool p / 4 (the tail's 3 earlier keys and this one) -> the pooled cache; then (k, gate) -> tail slot
        p % RING. params = [page, MAXPP, RING, eps bits]. buf_slots: [k_norm_weight, k_norm_bias, ape, seq_lens,
        req_slots, pooled_block_table, tail_k, tail_score, pooled_cache]. One counter: the count of the tasks."""
        self._fx_producer("dsa_kpool_update_layer", kw)
        T = self._tokens(kw.dim(0))
        self._dtypes("dsa_kpool_update_layer", kw=(kw, int64), k_norm_weight=(k_norm_weight, float32),
                     k_norm_bias=(k_norm_bias, float32), ape=(ape, float32), seq_lens=(seq_lens, int32),
                     req_slots=(req_slots, int64), pooled_block_table=(pooled_block_table, int32),
                     tail_k=(tail_k, bfloat16), tail_score=(tail_score, bfloat16), pooled_cache=(pooled_cache, uint8))
        RING = tail_k.dim(1)
        assert page == 64 and pooled_cache.dim(1) == page * DSA_INDEX_KEY_BYTES and kw.dim(1) >= 256
        assert (ape.dim(0), ape.dim(1)) == (4, 128) and RING >= 4 and tail_k.dim(2) == 128
        assert tuple(tail_score.dim(i) for i in range(3)) == tuple(tail_k.dim(i) for i in range(3))
        assert seq_lens.dim(0) == T and req_slots.dim(0) == T and pooled_block_table.dim(0) == T
        self._add_node("dsa_kpool_update", (T, 1, 1), block_dim, [kw, pooled_cache], [(-1, -1, -1), (-1, -1, -1)],
                       [page, pooled_block_table.dim(1), RING, float_bits(eps)], counters=1,
                       buf_slots=[self._tensor_slot(k_norm_weight), self._tensor_slot(k_norm_bias), self._tensor_slot(ape),
                                  self._tensor_slot(seq_lens), self._tensor_slot(req_slots),
                                  self._tensor_slot(pooled_block_table), self._tensor_slot(tail_k),
                                  self._tensor_slot(tail_score), self._tensor_slot(pooled_cache)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_q_absorb_layer(
        self,
        qb: DTensor,            # q_b [T, NH x (NOPE + ROPE)] int64 fixed point (for each head: NOPE nope, then ROPE rope;
                                # GLM-5.3: 192 + 64, GLM-5.3-Flash: 256 + 0)
        w_uk: DTensor,          # W_UK [NH, NOPE, 512] bf16 (from kv_b_proj, dequantized)
        cos_sin: DTensor,       # the RoPE table (None with ROPE = 0)
        seq_lens: DTensor,
        output: DTensor,        # q [T, NH, 512 + ROPE] bf16 (the sparse_mla query)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the absorbed query (tasks/dsa_q_absorb.cuh). Task h * 4 + cb computes latent columns [128 cb, 128 cb + 128)
        of head h for all tokens. With ROPE = 64, the task with cb = 0 also writes the rotated q_pe at position
        seq_lens[t] - 1: cos_sin must have at least max(seq_lens) rows. params = [NH, NOPE, ROPE]. buf_slots: [w_uk, cos_sin
        (seq_lens in its place with ROPE = 0: not read), seq_lens]. One counter: the count of the tasks."""
        self._fx_producer("dsa_q_absorb_layer", qb)
        T, NH, NOPE = self._tokens(qb.dim(0)), w_uk.dim(0), w_uk.dim(1)
        ROPE = qb.dim(1) // NH - NOPE
        assert qb.dim(1) % NH == 0 and ROPE in (0, 64) and NOPE % 64 == 0 and (cos_sin is None) == (ROPE == 0)
        self._dtypes("dsa_q_absorb_layer", qb=(qb, int64), w_uk=(w_uk, bfloat16), seq_lens=(seq_lens, int32),
                     output=(output, bfloat16), **({"cos_sin": (cos_sin, bfloat16)} if ROPE else {}))
        assert w_uk.dim(2) == 512 and (output.dim(0), output.dim(1), output.dim(2)) == (T, NH, 512 + ROPE)
        # (T = 64: each task half the tokens, NH x 8 tasks: 64 tasks of all 64 tokens left more than half the SMs idle)
        self._add_node("dsa_q_absorb", (NH * 4, 2 if T == 64 and ROPE == 0 else 1, 1), block_dim, [qb, output],
                       [(-1, -1, -1), (-1, -1, -1)],
                       [NH, NOPE, ROPE], out_buffer=lambda n: (T * NH * (512 + ROPE) * 2, -1, False), counters=1,
                       buf_slots=[self._tensor_slot(w_uk), self._tensor_slot(cos_sin if ROPE else seq_lens),
                                  self._tensor_slot(seq_lens)],
                       cost_inputs=[0])   # waits for the GEMM's K parts

    def dsa_index_score_layer(
        self,
        iq: DTensor,            # wq_b(q_c) [T, 32 x 128] int64 fixed point
        kw: DTensor,            # the indexer projection (w: columns 128 + h; flash: 256 + h)
        index_cache: DTensor,   # written by dsa_index_k_write (flash: the pooled cache, by dsa_kpool_update)
        cos_sin: DTensor,       # the RoPE table (flash: None)
        seq_lens: DTensor,
        block_table: DTensor,   # [T, MAXP] int32 with MAXP x page >= MAXCTX (seq_lens <= MAXCTX; flash: of the pools)
        output: DTensor,        # scores [T, MAXCTX] fp32 (bf16 values; flash: of the pools, MAXCTX pools)
        chunks: int = 16,       # tasks per token, MAXCTX / chunks positions each (whole pages of 64, at most 16)
        page: int = 64,
        flash: bool = False,    # GLM-5.3-Flash: Hadamard q, fp32 head weights, the pooled keys (seq_lens / 4 pools)
        skip_k: int = 0,        # the TOPK of the dsa_index_topk that reads the scores: a token of at most skip_k entries
                                # computes none (the top-k takes all its entries); 0: every token scores
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the index scores (tasks/dsa_index_score.cuh). Task (c, t) computes the scores of chunk c of the context of
        token t. The compiler can change the chunk count (grid x). Each chunk holds a whole number of 64-position pages, from 1
        to 16. Each slot t must be a different request. params = [32, MAXCTX, page, MAXP, flash[, skip_k]]. buf_slots: [cos_sin,
        seq_lens, block_table, index_cache, the token histograms (a scratch buffer, zero before each launch)]. Counters: one for
        each token (its chunks)."""
        self._fx_producer("dsa_index_score_layer", iq)
        self._fx_producer("dsa_index_score_layer", kw)
        self._producer("dsa_index_score_layer", index_cache, ("dsa_kpool_update" if flash else "dsa_index_k_write",))
        T, MAXCTX = self._tokens(output.dim(0)), output.dim(1)
        assert (cos_sin is None) == flash
        self._dtypes("dsa_index_score_layer", iq=(iq, int64), kw=(kw, int64), index_cache=(index_cache, uint8),
                     seq_lens=(seq_lens, int32), block_table=(block_table, int32), output=(output, float32),
                     **({} if flash else {"cos_sin": (cos_sin, bfloat16)}))
        assert iq.dim(1) == 32 * 128 and MAXCTX % (chunks * page) == 0 and page == 64
        assert kw.dim(1) >= (256 if flash else 128) + 32
        assert MAXCTX // chunks <= 16 * page, "at most 1024 positions in a chunk (the page slots in shared memory)"
        assert block_table.dim(1) * page >= MAXCTX, "the block table must cover MAXCTX positions (its row stride may be more)"
        # the token histograms of the high 12 bits of the score keys (dsa_index_topk reads them), zero before each launch
        hist = self._scratch("dsa_index_score.hist", T * DSA_TOPK_BINS * 4, 0)
        self._add_node("dsa_index_score", (chunks, T, 1), block_dim, [iq, kw, index_cache, output],
                       [(-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (1, 0, -1)],
                       [32, MAXCTX, page, block_table.dim(1), int(flash)] + ([skip_k] if skip_k else []),
                       changeable_grid_dims={0: (page, 1, 16)}, out_buffer=lambda n: (T * MAXCTX * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(seq_lens if flash else cos_sin), self._tensor_slot(seq_lens),
                                  self._tensor_slot(block_table), self._tensor_slot(index_cache), hist])

    def dsa_index_topk_layer(
        self,
        scores: DTensor,        # the dsa_index_score output [T, MAXCTX]
        seq_lens: DTensor,
        output: DTensor,        # indices [T, TOPK] int32: a graph input that the node writes in place (the next "shared"
                                # layers read it)
        unit: int = 1,          # positions per scored entry: 1, or 4 (GLM-5.3-Flash: the pools; n = seq_lens / 4)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the indexer top-k (tasks/dsa_index_topk.cuh) as two nodes. Both nodes have the grid (MAXCTX / 1024, T).
        The count node: task (c, t) writes the record of chunk c of token t. It reads the token histograms of the score node
        and waits for all the chunks of token t (its input map of the scores is the whole row). buf_slots: [seq_lens, the
        token histograms].
        The write node: task (c, t) writes the selected positions of chunk c. buf_slots: [seq_lens, output, the scores].
        The output holds the positions of the TOPK largest scores of token t in ascending order. For a shorter context, it
        holds all positions, then -1. MAXCTX is at most 32 x 1024 (one lane of a warp for each chunk record). params = [TOPK,
        MAXCTX, mode (0 count, 1 write), unit]. Counters of each node: one for each token."""
        p = self._producer("dsa_index_topk_layer", scores, ("dsa_index_score",))
        T, TOPK, MAXCTX = self._tokens(output.dim(0)), output.dim(1), scores.dim(1)
        self._dtypes("dsa_index_topk_layer", scores=(scores, float32), seq_lens=(seq_lens, int32), output=(output, int32))
        assert 0 < TOPK <= MAXCTX and MAXCTX % DSA_TOPK_CH == 0
        assert MAXCTX <= 32 * DSA_TOPK_CH, "dsa_index_topk_layer: MAXCTX <= 32768 (the write node: a lane for each chunk)"
        CHK, REC = MAXCTX // DSA_TOPK_CH, DSA_TOPK_REC   # tasks per token; ints per chunk record
        records = self.new_tensor(dims=(T, CHK * REC), dtype=int32, name=f"dsa_index_topk.records.{len(self._static_nodes)}")
        self._add_node("dsa_index_topk", (CHK, T, 1), block_dim, [scores, records], [(-1, 0, -1), (-1, 0, -1)],
                       [TOPK, MAXCTX, 0, unit], out_buffer=lambda n: (T * CHK * REC * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(seq_lens), self._scratch_slot(p, "dsa_index_score.hist")])
        self._add_node("dsa_index_topk", (CHK, T, 1), block_dim, [records, output], [(-1, 0, -1), (-1, 0, -1)],
                       [TOPK, MAXCTX, 1, unit], counters=T,
                       buf_slots=[self._tensor_slot(seq_lens), self._tensor_slot(output), p.info["buf"]])   # [2]: the scores

    def sparse_mla_layer(
        self,
        q: DTensor,             # [T, NH, 512 + ROPE] bf16 (the dsa_q_absorb output; ROPE = 64, or 0 in GLM-5.3-Flash)
        cache: DTensor,         # the latent cache [pages x page, 512 + ROPE] bf16 (written by dsa_kv_write first)
        indices: DTensor,       # [T, TOPK] int32: a dsa_index_topk node's output, or a graph input (a "shared" layer)
        block_table: DTensor, seq_lens: DTensor,
        output: DTensor,        # [T, NH, 512] fp32. NOTE: this shape is not the shape of the node buffer. The tensor gives
                                # the name of the buffer. The buffer holds o [T, S, NH, 512], then lse [T, S, NH]
                                # (S = the split count after compilation). Only dsa_mla_merge (or dsa_o_absorb) reads it.
        softmax_scale: float,   # 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)
        splits: int = 16,       # tasks per token, TOPK / splits index slots each (whole tiles of 64)
        page: int = 64,
        kpool: int = 1,         # 1: indices holds positions; 4 (GLM-5.3-Flash): pool ids (dsa_index_topk unit 4), expanded
                                # in place to their 4 positions, then the tail (the up to 3 positions after the pools)
        slots: int = None,      # kpool 4: the index slots (TOPK: >= 4 x pools + 3, whole tiles of 64 per split)
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare sparse MLA decode (tasks/sparse_mla.cuh). Task (s, t) computes split s of token t for the NH heads on this
        GPU. The compiler can change the split count (grid x). Each split holds a whole number of 64-slot tiles. The output
        tensor names the node buffer: o [T, S, NH, 512], then lse [T, S, NH] (see `output`). params = [NH, TOPK, page, MAXP,
        pages, softmax scale bits, ROPE, kpool, indices columns]. buf_slots: [cache, block_table, seq_lens, indices].
        Counters: one for each token (its splits)."""
        self._producer("sparse_mla_layer", q, ("dsa_q_absorb",))
        self._producer("sparse_mla_layer", cache, ("dsa_kv_write",))
        self._producer("sparse_mla_layer", indices, ("dsa_index_topk",), allow_none=True)
        T, NH, NIDX = self._tokens(q.dim(0)), q.dim(1), indices.dim(1)
        TOPK = NIDX if kpool == 1 else slots
        assert kpool == 1 or (kpool == 4 and TOPK >= kpool * NIDX + kpool - 1)
        self._dtypes("sparse_mla_layer", q=(q, bfloat16), cache=(cache, bfloat16), indices=(indices, int32),
                     block_table=(block_table, int32), seq_lens=(seq_lens, int32), output=(output, float32))
        assert q.dim(2) in (512, 576) and cache.dim(1) == q.dim(2)
        assert NH <= 16 and TOPK % (64 * splits) == 0 and cache.dim(0) % page == 0
        self._add_node("sparse_mla", (splits, T, 1), block_dim, [q, cache, indices, output],
                       [(-1, -1, -1), (-1, -1, -1), (1, 0, -1) if kpool == 1 else (-1, 0, -1), (-1, 0, -1)],
                       [NH, TOPK, page, block_table.dim(1), cache.dim(0) // page, float_bits(softmax_scale), q.dim(2) - 512,
                        kpool, NIDX],
                       # TOPK: kpool 4 splits the slots, not indices; T = 64: 4 splits at most (dsa_mla_merge's 8-token
                       # tasks have a lane per lse)
                       changeable_grid_dims={0: (64, -(-TOPK // 256) if T == 64 else 1, None, TOPK)},
                       out_buffer=lambda n: (T * n.grid[0] * NH * 513 * 4, -1, False), counters=T,
                       buf_slots=[self._tensor_slot(cache), self._tensor_slot(block_table), self._tensor_slot(seq_lens),
                                  self._tensor_slot(indices)])

    def dsa_mla_merge_layer(
        self,
        input: DTensor,         # the sparse_mla output
        output: DTensor,        # o_lat [T, NH, 512] bf16
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the split merge (tasks/dsa_mla_merge.cuh). Task (h, y) merges the sparse_mla splits of head h of the tokens
        [G y, G y + G): G = 1, or 8 at T = 64 (NH x 8 tasks, one round of the SMs, instead of NH x 64).
        params = [NH]. Counters: one for each head (dsa_o_absorb waits for the tasks of its head)."""
        self._producer("dsa_mla_merge_layer", input, ("sparse_mla",))
        T, NH = self._tokens(output.dim(0)), output.dim(1)
        self._dtypes("dsa_mla_merge_layer", input=(input, float32), output=(output, bfloat16))
        assert output.dim(2) == 512
        G = 8 if T == 64 else 1
        self._add_node("dsa_mla_merge", (NH, T // G, 1), block_dim, [input, output], [(-1, 0, -1), (1, 0, -1)], [NH],
                       out_buffer=lambda n: (T * NH * 512 * 2, -1, False), counters=NH)

    def dsa_o_absorb_layer(
        self,
        input: DTensor,         # o_lat [T, NH, 512] bf16 (the dsa_mla_merge output), or the sparse_mla output (no merge node)
        w_uv: DTensor,          # W_UV [NH, 512, 256] bf16 (from kv_b_proj, dequantized)
        output: DTensor,        # v [T, NH x 256] bf16 (the o_proj input, through group_quant)
        o_lat: DTensor = None,  # with the sparse_mla output: o_lat [T, NH, 512] bf16, the merged splits as a graph tensor
        block_dim: tuple = (256, 1, 1),
    ):
        """Declare the value up-projection (tasks/dsa_o_absorb.cuh). Task h * 4 + cb computes value columns [64 cb, 64 cb + 64)
        of head h for all tokens. params = [NH]. buf_slots: [w_uv]. One counter: the count of the tasks. With the sparse_mla
        output as input, each task merges its head's splits itself (dsa_mla_merge's math; task cb 0 also writes o_lat):
        params = [NH, 1], buf_slots: [w_uv, o_lat]."""
        merge = self._producer("dsa_o_absorb_layer", input, ("dsa_mla_merge", "sparse_mla")).name == "sparse_mla"
        T, NH = self._tokens(input.dim(0)), input.dim(1)
        self._dtypes("dsa_o_absorb_layer", input=(input, float32 if merge else bfloat16), w_uv=(w_uv, bfloat16),
                     output=(output, bfloat16))
        assert (w_uv.dim(0), w_uv.dim(1), w_uv.dim(2)) == (NH, 512, 256) and output.dim(1) == NH * 256
        assert merge == (o_lat is not None), "dsa_o_absorb_layer: o_lat with (and only with) the sparse_mla output"
        bufs = [self._tensor_slot(w_uv)]
        if merge:
            self._dtypes("dsa_o_absorb_layer", o_lat=(o_lat, bfloat16))
            bufs.append(self._tensor_slot(o_lat))
        self._add_node("dsa_o_absorb", (NH * 4, 2 if T == 64 else 1, 1), block_dim, [input, output],   # (as dsa_q_absorb)
                       [(-1, -1, -1), (-1, -1, -1)],
                       [NH, 1] if merge else [NH], out_buffer=lambda n: (T * NH * 256 * 2, -1, False), counters=1,
                       buf_slots=bufs)

    # ---- GLM-5.3-Flash: mHC (tasks/hc_post_mix.cuh, hc_pre.cuh, hc_post.cuh) and KDA (tasks/kda_decode.cuh). The residual is
    # HC streams [T, HC H] (bf16, stream i = columns [i H, i H + H)); a sublayer's body -> a gemm_tile -> allreduce_send ->
    # hc_post_mix (its mHC post and the next sublayer's mixes) -> hc_pre (the next sublayer's pre), or -> hc_post.
    def hc_pre_layer(
        self,
        mix: DTensor,           # an hc_post_mix node's mixes
        residual: DTensor,      # [T, HC H] bf16, the same streams
        hc_small: DTensor,      # fp32 [>= NMIX + 3]: hc_*_base [NMIX], then hc_*_scale [3]
        gamma: DTensor,         # [H] bf16: the sublayer's input RMSNorm weight
        output: DTensor,        # x [T, H] bf16: the sublayer's input
        export: tuple,          # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors: post and comb finished into them
        rms_eps: float = 1e-5, hc_eps: float = 1e-6, norm_eps: float = 1e-5, post_mult: float = 2.0,
        sinkhorn_iters: int = 20,
        block_dim: tuple = (256, 1, 1),
    ):
        """Tasks (t, 0) and (t, 1) of token t: pre / post / comb from the mixes, x = RMSNorm(sum_i pre_i R_i) gamma (SGLang's
        fused norm) by task (t, 0) into its buffer (a graph tensor output binds it), post and comb (Sinkhorn) finished by
        task (t, 1) into export's two graph tensors (SGLang's MHCState h_post, h_res: the sublayer's post runs after the
        layer, in a serving framework); its counter counts its 2 T tasks. Streams from hc_post_mix in this layer: the tasks
        wait for all of its tasks."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(mix, graph_nodes(self))
        if p is None or p.name != "hc_post_mix":
            raise ValueError("hc_pre_layer: mix must be an hc_post_mix node's mixes")
        HC, H, NMIX = p.params
        T = self._tokens(output.dim(0))
        assert hc_small.dim(0) >= NMIX + 3
        self._dtypes("hc_pre_layer", mix=(mix, float32), residual=(residual, bfloat16), hc_small=(hc_small, float32),
                     gamma=(gamma, bfloat16), output=(output, bfloat16))
        h_post, h_res = export
        self._dtypes("hc_pre_layer", h_post=(h_post, float32), h_res=(h_res, float32))
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        slots = [self._tensor_slot(t) for t in (residual, hc_small, gamma, h_post, h_res)]
        params = [H, float_bits(rms_eps), float_bits(hc_eps), float_bits(norm_eps), float_bits(post_mult), sinkhorn_iters]
        self._add_node("hc_pre", (T, 2, 1), block_dim, [mix, residual, output], [(0, -1, -1), (0, -1, -1), (0, -1, -1)],
                       params, out_buffer=lambda n: (T * H * 2, -1, False), counters=1,
                       cost_inputs=[0],   # adds the mixes' K parts
                       buf_slots=slots)

    def hc_post_layer(
        self,
        sent: DTensor,          # [T, H] bf16: an allreduce_send node's output (the sublayer output's partial sums)
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams
        output: DTensor,        # [T, HC H] bf16: the new streams
        coef: tuple,            # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors, post and comb finished (the sublayer's
                                # pre ran before the layer: SGLang's MHCState)
        parts: int = 0,         # tasks per token, each H / parts columns (a thread per 8 columns, at most 256); 0: 4, or 2
                                # when 4 T tasks are more than the SMs (T = 64: 256 tasks ran in two rounds of the SMs,
                                # the second starting ~4 us after the sums landed)
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (q, t): columns [q C, q C + C) of token t: out = sum over the GPUs, R'_j = sum_i comb[i][j] R_i + post_j out.
        Counters: one per token, its Q tasks (an hc_pre of the next sublayer in this layer waits on them)."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        s = producer_of(sent, nodes)
        if s is None or s.name != "allreduce_send":
            raise ValueError("hc_post_layer: sent from an allreduce_send node")
        T, H = self._tokens(sent.dim(0)), sent.dim(1)
        HC = residual.dim(1) // H
        if not parts:
            parts = 2 if 4 * T > self._num_sms() and H // 16 <= 256 else 4
        self._dtypes("hc_post_layer", sent=(sent, bfloat16), residual=(residual, bfloat16), output=(output, bfloat16))
        h_post, h_res = coef
        self._dtypes("hc_post_layer", h_post=(h_post, float32), h_res=(h_res, float32))
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        slots = [self._tensor_slot(t) for t in (residual, output, h_post, h_res)]
        self._add_node("hc_post", (parts, T, 1), block_dim, [sent, residual, h_res, output],
                       [(1, 0, -1), (-1, 0, -1), (-1, 0, -1), (-1, 0, -1)], [H, HC], counters=T, buf_slots=slots)

    def hc_post_mix_layer(
        self,
        sent: DTensor,          # [T, H] bf16: an allreduce_send node's output (the sublayer output's partial sums)
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams
        coef: tuple,            # (h_post [T, HC], h_res [T, HC HC]) fp32 graph tensors: the sublayer's, finished
        fn: DTensor,            # [NMIX, HC H] fp32: the next sublayer's hc_*_fn
        output: DTensor,        # [T, HC H] bf16: the new streams R'
        mix: DTensor,           # [T, HC_MIX_STRIDE] fp32 (a stand-in: the buffer holds [H / 32][T][HC_MIX_STRIDE]): the
                                # partial mixes for hc_pre
        block_dim: tuple = (256, 1, 1),
    ):
        """hc_post (MODE 1) and the next sublayer's partial mixes in one task type (tasks/hc_post_mix.cuh): task s = columns
        [32 s, 32 s + 32) of every stream and token: the sum over the GPUs, R' of those columns, their partial mixes with fn
        (hc_pre adds them). params = [HC, H, NMIX]. Counter: one, every task counts
        there."""
        from .compiler import graph_nodes, producer_of
        s = producer_of(sent, graph_nodes(self))
        if s is None or s.name != "allreduce_send":
            raise ValueError("hc_post_mix_layer: sent from an allreduce_send node")
        T, H, NMIX = self._tokens(sent.dim(0)), sent.dim(1), fn.dim(0)
        HC = residual.dim(1) // H
        h_post, h_res = coef
        assert NMIX == HC * (HC + 2) and fn.dim(1) == HC * H and H % 32 == 0
        assert (h_post.dim(0), h_post.dim(1), h_res.dim(0), h_res.dim(1)) == (T, HC, T, HC * HC)
        self._dtypes("hc_post_mix_layer", sent=(sent, bfloat16), residual=(residual, bfloat16), h_post=(h_post, float32),
                     h_res=(h_res, float32), fn=(fn, float32), output=(output, bfloat16), mix=(mix, float32))
        self._add_node("hc_post_mix", (H // 32, 1, 1), block_dim, [sent, residual, h_res, fn, mix, output],
                       [(1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1)], [HC, H, NMIX],
                       out_buffer=lambda n: (n.grid[0] * T * HC_MIX_STRIDE * 4, 0xFF, False), counters=1,
                       buf_slots=[self._tensor_slot(residual), self._tensor_slot(output), self._tensor_slot(h_post),
                                  self._tensor_slot(h_res), self._tensor_slot(fn)])

    # ---- DeepSeek-V4.1: mHC with the coefficients of a sublayer computed beside it (model.py Block: its input was collapsed with
    # the previous sublayer's pre): hc_mix -> hc_coef at the start, the body, the sending half of the all-reduce (sum_store) ->
    # hc_post_combine at the end (the sums land, the post, the next sublayer's input).
    def hc_mix_layer(
        self,
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams (a graph tensor)
        fn: DTensor,            # [NMIX, HC H] fp32: this sublayer's hc_*_fn
        mix: DTensor,           # [T, HC_MIX_STRIDE] fp32 (a stand-in: the buffer holds [H / 32][T][HC_MIX_STRIDE])
        block_dim: tuple = (256, 1, 1),
    ):
        """Task s = columns [32 s, 32 s + 32) of every stream and token: their partial mixes with fn (hc_coef adds them).
        params = [HC, H, NMIX]."""
        T, NMIX = self._tokens(residual.dim(0)), fn.dim(0)
        HC, H = 4, residual.dim(1) // 4
        assert NMIX == HC * (HC + 2) and fn.dim(1) == HC * H and H % 32 == 0
        self._dtypes("hc_mix_layer", residual=(residual, bfloat16), fn=(fn, float32), mix=(mix, float32))
        self._add_node("hc_mix", (H // 32, 1, 1), block_dim, [residual, fn, mix], [(-1, -1, -1)] * 3, [HC, H, NMIX],
                       out_buffer=lambda n: (n.grid[0] * T * HC_MIX_STRIDE * 4, 0xFF, False),
                       buf_slots=[self._tensor_slot(residual), self._tensor_slot(fn)])

    def hc_coef_layer(
        self,
        mix: DTensor,           # a gemm_tile node's K parts: [T, 128], rows 0 .. 23 (fn's bf16 part) and 24 .. 47 (the rest)
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams (their sum of squares)
        hc_small: DTensor,      # fp32 [>= NMIX + 3]: hc_*_base [NMIX], then hc_*_scale [3]
        h_pre: DTensor,         # [T, HC] fp32: pre, a graph tensor (the framework's state when it runs the next boundary)
        output: DTensor,        # [T, 32] fp32: the coefficients (its buffer): pre [HC], post [HC], comb [HC HC], 0s
        rms_eps: float = 1e-20, hc_eps: float = 1e-6, post_mult: float = 2.0, sinkhorn_iters: int = 20,
        block_dim: tuple = (256, 1, 1),
        h_post: DTensor = None, # [T, HC] fp32, with h_comb [T, HC HC] fp32: post and comb for a framework that runs the post itself
        h_comb: DTensor = None,
    ):
        """Task t: token t's pre, post and comb from the mixes (model.py hc_mixes, kernel.py hc_split_sinkhorn). Its counter
        counts its T tasks. params = [rms_eps, hc_eps, post_mult (fp32 bits), Sinkhorn iterations]."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(mix, graph_nodes(self))
        if p is None or p.name != "gemm_tile":
            raise ValueError("hc_coef_layer: mix must be a gemm_tile node's output")
        HC, NMIX = 4, 24
        T = self._tokens(output.dim(0))
        assert hc_small.dim(0) >= NMIX + 3 and output.dim(1) == 32 and (h_pre.dim(0), h_pre.dim(1)) == (T, HC)
        self._dtypes("hc_coef_layer", mix=(mix, float32), hc_small=(hc_small, float32), h_pre=(h_pre, float32),
                     output=(output, float32))
        _shard = bool(p.info.get("parts_split_over_gpus", False))
        _params = [float_bits(rms_eps), float_bits(hc_eps), float_bits(post_mult), sinkhorn_iters]
        if _shard:
            _params += [1]
        _slots = [self._tensor_slot(hc_small), self._tensor_slot(h_pre), self._tensor_slot(residual),
                  -1 if h_post is None else self._tensor_slot(h_post),
                  -1 if h_comb is None else self._tensor_slot(h_comb)]
        if _shard:
            _exslot = p.info.get("shard_exch")
            assert _exslot is not None, "hc_coef_layer: sharded hc_mix has no exchange buffer slot"
            _slots.append(_exslot)
        self._add_node("hc_coef", (T, 1, 1), block_dim, [mix, output], [(0, -1, -1), (0, -1, -1)],
                       _params,
                       out_buffer=lambda n: (T * 32 * 4, -1, False), counters=1, cost_inputs=[0],
                       buf_slots=_slots)

    def hc_post_combine_layer(
        self,
        sent: DTensor,          # [num_gpus x T, H] bf16: the exchange buffer of the node that sent the partial sums
        residual: DTensor,      # [T, HC H] bf16: the sublayer's input streams
        coef: DTensor,          # an hc_coef node's coefficients
        output: DTensor,        # [T, HC H] bf16: the new streams (a graph tensor)
        x: DTensor = None,      # [T, H] bf16: the next sublayer's input (a graph tensor); None: the post only (the framework
                                # collapses the streams: Engram rewrites them first, or the head reads them)
        gamma: DTensor = None,  # [H] bf16: the next sublayer's RMSNorm weight
        norm_eps: float = 1e-20,
        parts: int = 8,         # tasks per token, each H / parts columns outside cluster mode
        block_dim: tuple = (256, 1, 1),
        cluster: bool = False,
        xq: DTensor = None,   # (DSV41_STATIC_QUANT_IN_COMBINE) the NEXT kernel's x_q buffer [zq_bytes(T, H)] uint8, a graph
                              # tensor: the post also writes act_quant's x_q of its x there (its 6th buffer slot, params[6] = 1)
        fold_part: DTensor = None,    # (DSV41_MOE_FOLD_SEND_HCP) the shared-down slots GEMM's output [T, H] fp32
        fold_routed: DTensor = None,  # (fold) swiglu_moe_experts' routed rows [T RK, H] fp32
        fold_rk: int = 0,             # (fold) RK (the routed rows per token)
        per_token_cnt: bool = False,  # (DSV41_EG_EPOST, engram-host MoE): one counter word per token (params[7] = 1)
    ):
        """Task (q, t): columns of token t: the sums over the GPUs, R', and with x the next sublayer's input (tasks of a token
        exchange their sums of squares, so they run at the same time). Its counter counts its tasks. params = [H, HC, NORM,
        norm_eps (fp32 bits)]. DSV41_HC_ONE_TASK=1 (default off; outside cluster mode): grid (1, T, 1), one task per token
        that does the four parts' work itself (the kernel's hc_post_combine_one_task); ssq is then not read.
        (DSV41_MOE_FOLD_SEND_HCP) fold_part / fold_routed: the MoE sum_store's send half is folded into this node (no
        sum_store node): the node owns the mailbox exchange buffer (`sent` a fresh tensor, named by the host as before),
        its inputs are [fold_part (SEND), coef (RES, unused: residual is BUF_SLOTS[0]), fold_routed (COEF)],
        and BUF_SLOTS gets 4 extra ints {fold_rk, coef slot, coef counter, coef need} after the normal
        slots for the kernel template (tasks/hc_post_combine.cuh FOLD_BASE).
        per_token_cnt (DSV41_EG_EPOST=1, Python default off): the node gets T counters, task (q, t) increments word
        SELF::counter + t (params[7] = 1, hc_post_combine.cuh EPOST), so an Engram gate task (i, t) waits on its token's
        post only; the non-cluster, non-one-task, post-only (not norm) build with parts > 1."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        s, c = producer_of(sent, nodes), producer_of(coef, nodes)
        fold = fold_part is not None or fold_routed is not None or fold_rk != 0
        if fold:
            if fold_part is None or fold_routed is None or not fold_rk:
                raise ValueError("hc_post_combine_layer: fold needs fold_part, fold_routed and fold_rk")
            if s is not None:
                raise ValueError("hc_post_combine_layer: fold: sent must be a fresh mailbox tensor (this node owns the exchange buffer)")
            if c is None or c.name != "hc_coef" or c.info["buf"] < 0 or c.info["counter"] < 0:
                raise ValueError("hc_post_combine_layer: fold: coef from an hc_coef node")
        elif (s is None or not s.info["exchange"] or
                (s.name != "sum_store" and not s.info.get("publish_split_k")) or
                c is None or c.name != "hc_coef"):
            raise ValueError("hc_post_combine_layer: sent from a mailbox producer, coef from hc_coef")
        H, GPUS = sent.dim(1), self.num_gpus
        T, HC = sent.dim(0) // GPUS, residual.dim(1) // H
        norm = x is not None
        assert (gamma is not None) == norm and output.dim(1) == HC * H
        self._dtypes("hc_post_combine_layer", sent=(sent, float32 if sent.dtype == float32 else bfloat16), residual=(residual, bfloat16), coef=(coef, float32),
                     output=(output, bfloat16))
        slots = [self._tensor_slot(residual), self._tensor_slot(output)]
        if norm:
            self._dtypes("hc_post_combine_layer", x=(x, bfloat16), gamma=(gamma, bfloat16))
            # (ar742/ar739 HC_SSQ_PAD, default ON; env DSV41_HC_SSQ_PAD=0 or -DHC_SSQ_PAD=0 disables; an explicit
            # -DHC_SSQ_PAD=... in the build flag envs wins): one 128-B line per token's Q sums of
            # squares (tasks/hc_post_combine.cuh SSQ_STRIDE; bit-exact).
            _ssq_pad = os.environ.get("DSV41_HC_SSQ_PAD", "1") not in ("", "0")
            for _tok in (os.environ.get("DSV41_STATIC_FLAGS", "").split()
                         + os.environ.get("DSV41_MOE_STATIC_FLAGS", "").split()):
                if _tok.split("=", 1)[0] == "-DHC_SSQ_PAD":
                    _ssq_pad = _tok == "-DHC_SSQ_PAD" or _tok.split("=", 1)[1] not in ("", "0")
            _ssq_stride = (((parts + 31) // 32) * 32) if _ssq_pad else parts
            slots += [self._tensor_slot(gamma), self._tensor_slot(x),
                      self._scratch("hc_ssq", T * _ssq_stride * 4, reset=0xFF)]
            if xq is not None:
                assert xq.num_dims == 1 and xq.dim(0) == zq_bytes(T, H), "hc_post_combine_layer: xq is act_quant's layout of x"
                self._dtypes("hc_post_combine_layer", xq_out=(xq, uint8))
                slots.append(self._tensor_slot(xq))
        cluster = cluster and norm
        # DSV41_HC_ONE_TASK=1 (default off): outside cluster mode one task per token (grid (1, T, 1)) does the four
        # parts' work in one CTA. The scratch keeps its size (the kernel's slot 4 must exist; it is not read).
        one_task = os.environ.get("DSV41_HC_ONE_TASK", "0") == "1" and not cluster
        if per_token_cnt and (cluster or one_task or norm or parts <= 1 or xq is not None):
            raise ValueError("hc_post_combine_layer: per_token_cnt needs the non-cluster, non-one-task, no-norm, no-xq "
                             "four-part post (parts > 1)")
        data_ranks = int(os.environ.get("DSV41_HCP_DATA_RANKS", "4")) if cluster else 0
        if cluster and (data_ranks not in (4, 5) or H % (data_ranks * 8) or (data_ranks == 5 and H != 5120)):
            raise ValueError(f"hc_post_combine: unsupported partition of H={H} over {data_ranks} data ranks")
        if fold:
            pp, pr = producer_of(fold_part, nodes), producer_of(fold_routed, nodes)
            if (cluster or one_task or (T, GPUS, H, HC, parts) != (6, 8, 5120, 4, 4) or
                    sent.num_dims != 2 or sent.dim(0) != GPUS * T or sent.dtype != bfloat16 or
                    int(fold_rk) < 1 or int(fold_rk) > 16 or
                    getattr(self, "moe_rows_poll", False) or getattr(self, "moe_ready_send", False) or
                    getattr(self, "moe_stage_slot", False) or
                    os.environ.get("DSV41_MOE_LAMPORT", "0") == "1" or
                    os.environ.get("DSV41_MOE_FP32_MAILBOX", "0") == "1"):
                raise ValueError("hc_post_combine_layer: fold: T6 TP8 H5120 HC4 four-part fallback bf16 post only, no cluster/one-task/Lamport/fp32/rows-poll/ready-send")
            if (pp is None or pp.name != "gemm_fp8_tile" or len(pp.params) < 4 or pp.params[0] != COMBINE["slots"]
                    or pp.info["buf"] < 0 or not (1 <= pp.grid[1] <= 16)):
                raise ValueError("hc_post_combine_layer: fold: fold_part must be a shared-down slots gemm_fp8_tile output")
            if pr is None or pr.name != "swiglu_moe_experts" or pr.info["buf"] < 0 or pr.info["counter"] < 0:
                raise ValueError("hc_post_combine_layer: fold: fold_routed must be swiglu_moe_experts' routed rows")
            if (fold_part.num_dims, fold_part.dim(0), fold_part.dim(1)) != (2, T, H) or \
                    (fold_routed.num_dims, fold_routed.dim(0), fold_routed.dim(1)) != (2, T * int(fold_rk), H):
                raise ValueError("hc_post_combine_layer: fold: fold_part [T, H], fold_routed [T RK, H]")
            self._dtypes("hc_post_combine_layer", fold_part=(fold_part, float32), fold_routed=(fold_routed, float32))
            slots += [int(fold_rk), int(c.info["buf"]), int(c.info["counter"]),
                      int(c.grid[0] * c.grid[1] * c.grid[2])]   # tasks/hc_post_combine.cuh FOLD_BASE ..
        params = [H, HC, int(norm), float_bits(norm_eps)]
        if xq is not None:
            assert not cluster, "hc_post_combine_layer: x_q from the fallback post (HCP_WRITE_XQ: no cluster mode)"
            params = params + [0, 0, 1]   # params[6] = 1: this post also writes the next kernel's x_q
        if per_token_cnt:
            # params[4..6] = 0 (no cluster width / data ranks / x_q), params[7] = 1 (hc_post_combine.cuh EPOST)
            assert len(params) <= 7
            params = params + [0] * (7 - len(params)) + [1]
        if (not fold and os.environ.get("DSV41_MOE_LAMPORT", "0") == "1" and s.name == "sum_store"
                and len(s.params) > 1 and s.params[1] > 0 and sent.dtype == bfloat16
                and s.info["out_buffer"](s)[1] != 0x8000):
            raise ValueError("Lamport mHC requires a send-only routed sum_store")
        if fold:
            # The mailbox exchange buffer belongs to this node (host_slot_args names it by the tensor name).
            self._add_node("hc_post_combine", (parts, T, 1), block_dim,
                           [fold_part, coef, fold_routed, output],
                           [(1, -1, -1), (-1, -1, -1), (1, -1, -1), (-1, -1, -1)], params,
                           counters=T if per_token_cnt else 1, concurrent_along_axis=0 if norm else None, buf_slots=slots,
                           dry=True,   # the send half keeps sum_store's warm=false dry pass (static_schedule.nodry)
                           out_buffer=lambda n: (GPUS * T * H * 2, 0xFF, True), exchange=True)
            info = self._static_nodes[self.kn_graph.get_num_operators() - 1]
            self._bufs[info["buf"]]["name"] = self._tensor_names[sent.guid]
            return
        cluster_params = params + [8, data_ranks] if cluster else None
        self._add_node("hc_post_combine", (8 if cluster else (1 if one_task else parts), T, 1), block_dim,
                       [sent, residual, coef, output],
                       # Each data rank reads H/4; conservatively model every rank as waiting on the full mailbox.
                       [(-1 if cluster else 1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1)], params,
                       cluster_pair_params=cluster_params,
                       cluster_rank_axes=((0, 8),) if cluster else (),
                       counters=T if per_token_cnt else 1, concurrent_along_axis=0 if norm else None, buf_slots=slots,
                       dry=os.environ.get("HC_DRY", "0") != "0")   # its first task on an SM runs once dry (the MoE gains, the attention loses)

    def engram_gate_layer(
        self,
        kv: DTensor,            # [T, W] bf16: an allreduce_send node's output (its buffer [num_gpus][T][W]: GPU r's W columns)
        streams: DTensor,       # R' [T, HC H] bf16: a node's output (the mHC post's new streams)
        weight: DTensor,        # [HC, H] fp32: q_weight x k_weight (a graph tensor)
        output: DTensor,        # R'' [T, HC H] bf16 (a graph tensor)
        eps: float = 1e-20,
        clamp: float = 1e-6,
        block_dim: tuple = (256, 1, 1),
        pre: DTensor = None,    # (11-20, kv a graph tensor) with gamma and x: the next sublayer's input from R'' as the post
        gamma: DTensor = None,  # computes it (pre [T, HC] fp32: the next sublayer's coefficients, gamma [H] bf16, x [T, H]
        x: DTensor = None,      # bf16; tasks/engram_gate.cuh NX)
        norm_eps: float = 1e-20,
        gen: DTensor = None,   # [1] int32: the step's generation, read on the device (3-generation kv)
    ):
        """DeepSeek-V4.1's Engram gate (tasks/engram_gate.cuh), task (x, y) = copy x of token y: its stream in R' and the
        token's gathered row of kv (one key of H per copy, then the value) -> R'' = h + gate value. After all the producer's
        tasks (its counter) and kv's vectors from every GPU (polled, re-armed). params = [H, HC, eps, clamp (fp32 bits)]
        [, TEN: 1, W][, NX: 1, norm_eps][, gen: 1, gen slot][, NX4: 1, nxsum slot, EPOST: 1].
        DSV41_EG_NX4=1 (default ON since ar.717 combo, 0 disables; needs NX and HC == 4; C++ param default 0): split the NX RMSNorm/x_out across the 4 copies
        (each owns the columns of original warps i and i+4 = 1280 columns; warp sums exchanged through a T*8 fp32 scratch
        with a second per-token counter SELF::counter + T + y, summed in the exact q = 0..7 fp32 order);
        DSV41_EG_EPOST=1 (default off; C++ default 0): waits on the post's per-token counters (producer hc_post_combine
        with params[7] = 1 from DSV41_EG_EPOST, target Q) instead of all its tasks."""
        from .compiler import graph_nodes, producer_of
        nodes = graph_nodes(self)
        s, p = producer_of(kv, nodes), producer_of(streams, nodes)
        ten = s is None   # (11-20, DSV41_ENGRAM=2) kv a graph tensor [GPUs T, W] another kernel gathered (one set)
        # (FINDINGS 12.59.5) external streams: R' from a graph input (the hop's so written by another kernel) has no
        # in-kernel producer counter; the gate kernel runs after the hop on the same stream, so the data is complete
        # and the wait is skipped (engram_gate.cuh: POST::counter < 0).
        if (s is not None and s.name != "allreduce_send") or (p is not None and p.info["counter"] < 0):
            raise ValueError("engram_gate_layer: kv from an allreduce_send node or a graph tensor, R' from a node that counts "
                             "its tasks (or from a graph input, the external-streams mode)")
        GPUS, W = self.num_gpus, kv.dim(1)
        T, HC, H = self._tokens(kv.dim(0) // (GPUS if ten else 1)), weight.dim(0), weight.dim(1)
        # (13.ar.36) NX no longer needs kv as a graph tensor: with kv in the exchange region the block reads R''
        # from this kernel's own `output`, and the token-wide barrier is this node's counter (counters= and
        # concurrent_along_axis below), not the tensor-kv path's. It still needs pre and gamma.
        nx = x is not None
        assert not nx or (pre is not None and gamma is not None), "the next input needs pre and gamma"
        _nx4v = os.environ.get("DSV41_EG_NX4", "1")
        if _nx4v not in ("", "0", "1"):
            raise ValueError(f"engram_gate_layer: DSV41_EG_NX4={_nx4v!r} (0 or 1)")
        nx4 = _nx4v == "1"   # (C++ param default 0; Python enables by default since ar.717 combo)
        if nx4 and not nx:
            raise ValueError("engram_gate_layer: DSV41_EG_NX4=1 needs the NX next input (pre, gamma, x)")
        if nx4 and (HC != 4 or H % 8 != 0 or (H // 8) % HC != 0):
            raise ValueError("engram_gate_layer: DSV41_EG_NX4 needs HC=4 copies and whole 8-column vectors per copy")
        # (DSV41_EG_EPOST) the post producer's params[7] = 1 marks its per-token counters
        epost = p is not None and p.name == "hc_post_combine" and len(p.params) > 7 and p.params[7] == 1
        if epost:
            _px, _py, _pz = p.grid
            if _py != T or _pz != 1 or _px < 1:
                raise ValueError("engram_gate_layer: DSV41_EG_EPOST post grid must be (Q, T, 1)")
        assert streams.dim(1) == HC * H and output.dim(1) == HC * H and (HC + 1) * H == GPUS * W and H % 8 == 0
        self._dtypes("engram_gate_layer", kv=(kv, bfloat16), streams=(streams, bfloat16), weight=(weight, float32),
                     output=(output, bfloat16))
        # params 6/7 are the NX (flag, norm_eps) pair whichever builder ran, so the exchange-region build pads 4/5
        # with zeros where the tensor-kv build keeps (flag, W).
        params = [H, HC, float_bits(eps), float_bits(clamp)] + \
            ([1, W] if ten else ([0, 0] if nx else [])) + \
            ([1, float_bits(norm_eps)] if nx else [])
        # slot 3 is kv's pointer in the tensor-kv build; the exchange-region build addresses kv by its inline
        # offset instead, so it repeats `output` there only to keep the NX slots (4/5/6) where engram_gate.cuh
        # reads them.
        slots = [self._tensor_slot(streams), self._tensor_slot(weight), self._tensor_slot(output)] + \
            ([self._tensor_slot(kv)] if ten else ([self._tensor_slot(output)] if nx else [])) + \
            ([self._tensor_slot(pre), self._tensor_slot(gamma), self._tensor_slot(x)] if nx else [])
        if gen is not None:   # (FINDINGS 12.59.6) the 3-generation kv: the reader's generation, read on the device
            assert ten, "engram_gate_layer: gen needs tensor-kv (TEN)"
            self._dtypes("engram_gate_layer", gen=(gen, int32))
            # params 6/7 = NX (flag, norm_eps); params 8/9 = gen (flag, slot).
            # engram_gate.cuh reads both: NX via PARAMS[6/7], gen via PARAMS[8/9].
            # When NX is absent, pad 6/7 with zeros so gen stays at 8/9.
            if x is None:
                params += [0, 0, 1, len(slots)]
            else:
                params += [1, len(slots)]
            slots += [self._tensor_slot(gen)]
        # (DSV41_EG_NX4 / DSV41_EG_EPOST) fixed tail params[10..12]: the extra scratch slot comes
        # after the gen slot so params[9] (the gen slot index) is unchanged.
        # params[11] is the entry's POSITION in this node's StaticBufSlots list
        # (slot_at<BUF_SLOTS, PARAMS::v[11]>() indexes that list, whose values are the
        # G::buf slots), not the G::buf slot number returned by _scratch().
        nx4_slot = -1
        nx4_bufv = -1
        if nx4:
            nx4_bufv = len(slots)
            nx4_slot = self._scratch(f"engram_gate.nx4_sum_{len(self._static_nodes)}", T * 8 * 4)
            slots.append(nx4_slot)
            assert slots[nx4_bufv] == nx4_slot and 0 <= nx4_bufv < len(slots)
        if nx4 or epost:
            if len(params) < 13:
                params += [0] * (13 - len(params))
            params[10] = 1 if nx4 else 0   # NX4 flag
            params[11] = int(nx4_bufv)     # NX4 warp-sum scratch BUF_SLOTS position (-1: none)
            params[12] = 1 if epost else 0  # EPOST flag
        self._add_node("engram_gate", (HC, T, 1), block_dim, [kv, streams, weight, output],
                       [(-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (1, 0, -1)],
                       params, buf_slots=slots,
                       # (13.ar.36) the NX block needs a token's HC tasks at once whichever kv producer fed them, so
                       # the counters and the concurrency come with nx, not with ten. (NX4 adds a second per-token
                       # counter at SELF::counter + T + y for the warp-sum exchange.)
                       counters=(2 * T if nx4 else T) if (ten or nx) else 0,
                       concurrent_along_axis=0 if (ten or nx) else None,
                       dry=True)   # its first task on an SM runs once dry (its code warm by the real pass)

    def engram_rows_layer(
        self,
        ids: DTensor,           # [T, C] int64 (a graph tensor): the layer's hash ids; rows ids_stride apart in memory
        weight: DTensor,        # [rows, DIM] uint8: this GPU's rows of the table (fp8 e4m3), rows [starts[r], starts[r + 1])
        scale: DTensor,         # [rows, DIM / BS] uint8: their e8m0 scales
        output: DTensor,        # [T, C DIM] bf16: this GPU's copy of a symmetric buffer (0xFF before; its reader re-arms it)
        output_mc: DTensor,     # bound to output's multicast address
        starts: DTensor,        # [GPUS + 1] int64: each GPU's first row, then the table's size
        ids_stride: int,
        block: int = 32,
        block_dim: tuple = (256, 1, 1),
        peer: int = 0,          # P > 0 (SGLang's PEER_READ layout): weight / scale = w_bias / s_bias [P] int64, starts [P];
                                # every row read from its owner's shard in place, output this GPU's buffer only
    ):
        """(11-20, DSV41_EG_ROWS=1) DeepSeek-V4.1's Engram table lookup (tasks/engram_rows.cuh): task t = token t's C rows;
        each row this GPU holds dequantized as SGLang's engram_gather into every GPU's copy of output (multicast). Its reader:
        an act_quant_layer(poll=True). params = [C, DIM, BS, ids_stride]."""
        T, C = self._tokens(ids.dim(0)), ids.dim(1)
        DIM = output.dim(1) // C
        if peer:
            assert peer & (peer - 1) == 0 and weight.dim(0) == scale.dim(0) == starts.dim(0) == peer
            self._dtypes("engram_rows_layer", weight=(weight, int64), scale=(scale, int64))
        else:
            assert starts.num_dims == 1 and starts.dim(0) == self.num_gpus + 1 and weight.dim(1) == DIM
            assert scale.dim(1) * block == DIM
            self._dtypes("engram_rows_layer", weight=(weight, uint8), scale=(scale, uint8))
        assert output.dim(0) == T and output.dim(1) == C * DIM and ids_stride >= C
        self._dtypes("engram_rows_layer", ids=(ids, int64), output=(output, bfloat16), starts=(starts, int64))
        self._add_node("engram_rows", (T, 1, 1), block_dim, [ids, weight, scale, output],
                       [(0, -1, -1), (-1, -1, -1), (-1, -1, -1), (0, -1, -1)],
                       [C, DIM, block, ids_stride] + ([1, peer] if peer else []),
                       buf_slots=[self._tensor_slot(ids), self._tensor_slot(weight), self._tensor_slot(scale),
                                  self._tensor_slot(output), self._tensor_slot(output_mc), self._tensor_slot(starts)])

    def gather_f32_layer(
        self,
        input: DTensor,         # [T, W] bf16: an allreduce_send node's output (its buffer [num_gpus][T][W]: GPU r's row), or
                                # a gemm_tile node's exchange_bf16 output (its own exchange buffer, same layout)
        output: DTensor,        # [T, num_gpus N] fp32 (a graph tensor): GPU r's first N columns at [r N, r N + N)
        parts: int = 16,        # tasks per token
        block_dim: tuple = (256, 1, 1),
        ids: DTensor = None,    # [T] int32 (a graph tensor): also each token's torch.argmax of its row (DSV41_HEAD_ARGMAX)
    ):
        """(11-20, the DeepSeek-V4.1 LM head) task (x, y): part x of token y's gathered row: the GPUs' rows as sent by an
        allreduce_send node or a gemm_tile node's exchange_bf16 epilogue (polled per
        16 B, re-armed), as fp32 into the output. params = [N] (+ [1] with ids: the parts' (value, index) in the node's buffer
        [T][parts] u64, a counter a token, the last part's task reduces them)."""
        from .compiler import graph_nodes, producer_of
        s = producer_of(input, graph_nodes(self))
        direct = (s is not None and s.name == "gemm_tile" and len(s.params) >= 10 and s.params[9] == 2)
        if s is None or (s.name != "allreduce_send" and not direct):
            raise ValueError("gather_f32_layer: rows sent by an allreduce_send node or a gemm_tile exchange epilogue")
        T, W, GPUS = self._tokens(input.dim(0)), input.dim(1), self.num_gpus
        N = output.dim(1) // GPUS
        assert output.dim(1) == GPUS * N and N <= W and N % 8 == 0 and output.dim(0) == T
        assert not direct or (s.params[0] == COMBINE["slots"] and s.params[2] == W and s.grid[1] == 1
                              and s.info["exchange"] and s.info["out_buffer"](s)[0] == GPUS * T * W * 2), \
            "gather_f32_layer: a gemm_tile exchange epilogue (slots mode, one K part, [GPUS][T][W] bf16 exchange buffer)"
        assert (GPUS * N // 8 + parts - 1) // parts <= 4 * 256, "tasks/gather_f32.cuh: at most 4 vectors a thread"
        self._dtypes("gather_f32_layer", input=(input, bfloat16), output=(output, float32))
        if ids is None:
            self._add_node("gather_f32", (parts, T, 1), block_dim, [input, output], [(-1, -1, -1), (1, 0, -1)], [N],
                           buf_slots=[self._tensor_slot(output)])
            return
        assert ids.num_dims == 1 and ids.dim(0) == T, "gather_f32_layer: ids [T] int32"
        self._dtypes("gather_f32_layer", ids=(ids, int32))
        # the node's own output: the parts (its buffer, named logits_am: not a graph tensor's name), then the two graph tensors
        am = self.new_tensor(dims=(T, parts), dtype=int64, name="logits_am")
        self._add_node("gather_f32", (parts, T, 1), block_dim, [input, am, output, ids],
                       [(-1, -1, -1), (1, 0, -1), (1, 0, -1), (-1, 0, -1)], [N, 1],
                       buf_slots=[self._tensor_slot(output), self._tensor_slot(ids)], counters=T,
                       out_buffer=lambda n: (T * parts * 8, -1, False))

    def dsv41_mhc_nodes(self, a, w: dict, sent: DTensor, cluster: bool = False, shard_mix: bool = False,
                        fold_part: DTensor = None, fold_routed: DTensor = None, fold_rk: int = 0):
        """The mHC nodes of a DeepSeek-V4.1 sublayer whose tensors w holds them (the sublayer's sum_store only sends): a(name) =
        the graph tensor. streams, hc_fn, hc_small, h_pre, streams_out; gamma_next and x_out when the next sublayer's input is
        computed here. The buffer slots are then exactly the graph's. fold_part/fold_routed/fold_rk (DSV41_MOE_FOLD_SEND_HCP):
        fold the MoE sum_store send half into hc_post_combine_layer (see there)."""
        T = w["streams"].shape[0]
        self.max_bufs = 64   # (until the slots are known, below)
        mix = self.new_tensor(dims=(T, 128), dtype=float32, name="hc_mix")
        self.gemm_tile_layer(input=a("streams"), weight=a("hc_fn_w"), output=mix,
                             parts_split_over_gpus=shard_mix)     # the mixes, fn as bf16 rows hi | lo
        # (F3) the sharded hc_mix local slots are fully overwritten by hc_coef's TP8 gather
        # before any read, so its 0xFF host reset is unneeded: mark the buffer to skip the reset.
        if (_flag_int("F3_READER_REARM", 1) == 1 and shard_mix and T == 6 and self.num_gpus == 8):
            from .compiler import graph_nodes, producer_of
            _p = producer_of(mix, graph_nodes(self))
            if (_p is not None and _p.name == "gemm_tile" and _p.info.get("parts_split_over_gpus")
                    and _p.info.get("buf", -1) >= 0):
                _f = _p.info["out_buffer"](_p)
                if _f[1] == 0xFF and _f[2]:
                    self._bufs[_p.info["buf"]]["skip_reset_export"] = True
        coef = self.new_tensor(dims=(T, 32), dtype=float32, name="hc_coef")
        self.hc_coef_layer(mix=mix, residual=a("streams"), hc_small=a("hc_small"), h_pre=a("h_pre"), output=coef)
        norm = "gamma_next" in w
        # (DSV41_STATIC_QUANT_IN_COMBINE) the layer builder puts an "xq_out" tensor in w when the next kernel takes
        # its x_q from this post (dsv41_static_layer._xq_prepare): the post writes it besides x
        xq = a("xq_out") if (norm and torch.is_tensor(w.get("xq_out"))) else None
        # (DSV41_EG_EPOST, default off) the Engram host MoE's post (no next-input norm; w carries the Engram tensors)
        # publishes a per-token counter word, which its engram_gate task (i, t) waits on (target Q) instead of all
        # T * Q post tasks. Bit-exact: each token's Q post tasks have stored all HC streams' columns of that token
        # before word t reaches Q, the same release/acquire as before with a smaller wait target.
        _epost = (os.environ.get("DSV41_EG_EPOST", "0") == "1" and not norm
                  and ("eg_qk" in w or "eg_kv" in w))
        self.hc_post_combine_layer(sent=sent, residual=a("streams"), coef=coef, output=a("streams_out"),
                                   x=a("x_out") if norm else None, gamma=a("gamma_next") if norm else None,
                                   parts=8 if cluster and norm else int(os.environ.get("HC_PARTS", 4)),
                                   cluster=cluster, xq=xq,
                                   fold_part=fold_part, fold_routed=fold_routed, fold_rk=fold_rk,
                                   per_token_cnt=_epost)
        self.max_bufs = len(self._bufs)

    def dsv41_mhc_stats_nodes(self, a, w: dict):
        """Only mHC's coefficients beside the sublayer (the framework runs the all-reduce and the post): the mixes (a gemm_tile of
        the streams with hc_fn_w) -> hc_coef -> the graph tensors h_pre, h_post, h_comb."""
        T = w["streams"].shape[0]
        self.max_bufs = 64   # (until the slots are known, below)
        mix = self.new_tensor(dims=(T, 128), dtype=float32, name="hc_mix")
        self.gemm_tile_layer(input=a("streams"), weight=a("hc_fn_w"), output=mix)
        coef = self.new_tensor(dims=(T, 32), dtype=float32, name="hc_coef")
        self.hc_coef_layer(mix=mix, residual=a("streams"), hc_small=a("hc_small"), h_pre=a("h_pre"), output=coef,
                           h_post=a("h_post"), h_comb=a("h_comb"))
        self.max_bufs = len(self._bufs)

    # ---- GLM-5.3-Flash KDA (tasks/kda_decode.cuh): a KDA sublayer is in_proj (a gemm_tile in slots) -> kda_decode ->
    # o_proj -> allreduce_send -> hc_post_mix -> hc_pre (the next sublayer's input).
    def kda_decode_layer(
        self,
        proj: DTensor,          # [T, NPROJ] fp32: the merged projection, a gemm_tile node's output in slots; columns
                                # [q HL D | k HL D | v HL D | b HL | f_a D | g_a D | pad]
        conv_weight: DTensor,   # [3 HL D, 4] fp32: the q | k | v short-conv weights of this GPU's heads
        f_b: DTensor,           # [HL D, D] bf16
        g_b: DTensor,           # [HL D, D] bf16
        small: DTensor,         # fp32 [>= HL D + HL + D]: dt_bias [HL D], A_log [HL], o_norm weight [D]
        conv_state: DTensor,    # [NR, 3 x 3 HL D] bf16: per state row the last 3 inputs [3][3 HL D] (oldest first; SGLang's
                                # KDA pool)
        rec_state: DTensor,     # [NS, HL D D] fp32: per state slot the [HL][V][K] recurrent state
        rows: DTensor,          # [T] int32: the state slot of each request
        output: DTensor,        # o [T, HL D] bf16 (after the gated o_norm)
        requests_per_task: int = 1,   # RP: 2 / 4 / 8 = a decode step's requests 2 / 4 / 8 per task: T / RP tasks per head,
                                      # one wave of the SMs at T = 16 / 32 / 64 (tasks/kda_decode.cuh RP); the default
                                      # grid, a plan may take RP 1, 2 or 4 (T = 64: also 8; grid x)
        lower_bound: float = -5.0, norm_eps: float = 1e-5,
        block_dim: tuple = (256, 1, 1),
    ):
        """Task (r, h): request r, local head h (RP > 1: requests RP r .. RP r + RP - 1): short conv, gates, the delta rule
        on the state, gated RMSNorm (tasks/kda_decode.cuh); the conv window and the state are updated in place.
        params = [HL, D, lower bound, o_norm eps, 1 (the conv layout)]; RP = T / grid x."""
        from .compiler import graph_nodes, producer_of
        p = producer_of(proj, graph_nodes(self))
        if p is None or p.name != "gemm_tile" or p.params[0] != COMBINE["slots"] or p.params[3] != 0:
            raise ValueError("kda_decode_layer: proj must be a gemm_tile node's output in slots")
        T, HLD, D = self._tokens(output.dim(0)), output.dim(1), f_b.dim(1)
        HL = HLD // D
        # the kernel indexes these by the head count and head dim: other shapes would be read silently wrong
        assert (conv_weight.dim(0), conv_weight.dim(1)) == (3 * HLD, 4)
        assert (f_b.dim(0), g_b.dim(0), g_b.dim(1)) == (HLD, HLD, D)
        assert small.dim(0) >= HLD + HL + D
        assert conv_state.dim(1) == 3 * HLD * 3 and rec_state.dim(1) == HLD * D
        slots = [conv_weight, f_b, g_b, small, conv_state, rec_state, rows]
        self._dtypes("kda_decode_layer", proj=(proj, float32), conv_weight=(conv_weight, float32), f_b=(f_b, bfloat16),
                     g_b=(g_b, bfloat16), small=(small, float32), conv_state=(conv_state, bfloat16),
                     rec_state=(rec_state, float32), rows=(rows, int32), output=(output, bfloat16))
        params = [HL, D, float_bits(lower_bound), float_bits(norm_eps), 1]   # 1: the conv layout [3][3 HL D]
        RP = requests_per_task
        if RP not in (1, 2, 4, 8) or T % RP:
            raise ValueError(f"kda_decode_layer: requests_per_task {RP}: 1, 2, 4 or 8 (one token per request)")
        self._add_node("kda_decode", (T // RP, HL, 1), block_dim, [proj, output], [(0, -1, -1), (0, 1, -1)], params,
                       # o, 0xFF before each launch, written in whole 16-B stores: the o_proj GEMM waits for all tasks (its
                       # counter) or polls o (input_polled)
                       out_buffer=lambda n: (T * HLD * 2, 0xFF, False), counters=1,
                       # a decode step: 1 .. 4 requests per task (T = 64: .. 8)
                       changeable_grid_dims={0: (1, 1, 8 if T == 64 else 4)},
                       cost_inputs=[0],   # adds the projection's K parts
                       buf_slots=[self._tensor_slot(t) for t in slots])

    # ---- the generated layer (static_schedule.py) ----
    def compile_static(self, schedule_paths, gpu_tensors=None, out_dir=None, extra_flags=None, profile=False, device=0,
                       rank=None, exchange=None, defer=False):
        """Build the graph as it is now, one schedule.json per GPU (static_schedule.compile_static); profile: the timing build
        (per-task start / end stamps, static_harness.Harness.task_times); device: the CUDA device of GPU 0. rank / exchange:
        GPU `rank` alone in this process with the caller's exchange region (multicast address, local address[, every rank's
        address]), e.g. one TP rank of a serving framework (exchange_region_bytes).
        defer: only write the .cu and queue the nvcc; returns a static_schedule.DeferredStatic that
        static_schedule.finish_static() turns into the StaticKernel once the whole chain is queued."""
        from .static_schedule import compile_static
        return compile_static(self, schedule_paths, gpu_tensors, out_dir, extra_flags=extra_flags, profile=profile,
                              device=device, rank=rank, exchange=exchange, defer=defer)

    def exchange_region_bytes(self) -> int:
        """The exchange region a rank-alone build needs from its caller (compile_static rank / exchange): every
        generation (EXCHANGE_GENERATIONS; core.cuh EXCHANGE_SETS)."""
        return EXCHANGE_GENERATIONS * self.exchange_layout()[0]
