"""Opt-in device chain around speculative verify (default off).

PreVerify: Markov walk -> verify-row ids -> Engram lookup -> verify input
preparation, in one CUDA Graph. The draft ids stay on the device; the host
supplies only the anchor token, the n-1 hash-prefix tokens and the position.

PostVerify: target commit -> accepted-row main_x -> draft history append ->
draft KV tables -> three prefix-KV writers, one CUDA Graph per accepted-row
count (1..6). Every operator keeps the eager path's shape and order, so the
arithmetic is the eager arithmetic; only the host dispatch disappears.
"""
import os

import torch


def _graph_kernel_node_count(graph):
    """(kernel nodes, total nodes) of a keep_graph CUDAGraph; stream-capture event/wait nodes are excluded."""
    import ctypes
    lib = ctypes.CDLL("libcudart.so.13")
    lib.cudaGraphGetNodes.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
    lib.cudaGraphGetNodes.restype = ctypes.c_int
    lib.cudaGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.cudaGraphNodeGetType.restype = ctypes.c_int
    h = ctypes.c_void_p(graph.raw_cuda_graph())
    n = ctypes.c_size_t(0)
    rc = lib.cudaGraphGetNodes(h, None, ctypes.byref(n))
    if rc != 0:
        raise RuntimeError("cudaGraphGetNodes failed with %d" % rc)
    tot = int(n.value)
    if tot == 0:
        return 0, 0
    arr = (ctypes.c_void_p * tot)()
    rc = lib.cudaGraphGetNodes(h, arr, ctypes.byref(n))
    if rc != 0:
        raise RuntimeError("cudaGraphGetNodes failed with %d" % rc)
    k = 0
    for i in range(tot):
        t = ctypes.c_int(-1)
        rc = lib.cudaGraphNodeGetType(arr[i], ctypes.byref(t))
        if rc != 0:
            raise RuntimeError("cudaGraphNodeGetType failed with %d" % rc)
        if t.value == 0:   # cudaGraphNodeTypeKernel
            k += 1
    return k, tot
import triton
import triton.language as tl
from triton.language.extra import libdevice

# DSV41_EARLY_DRAFT_TRIM (default off): write the pinned pre-verify hash prefix through a cached numpy view
# of the same pinned buffer instead of torch's per-element __setitem__/zero_ dispatch. Same int64 values.
_EARLY_DRAFT_TRIM = os.environ.get("DSV41_EARLY_DRAFT_TRIM", "1") == "1"
# DSV41_POSTTAIL_HCNT_FUSE=1 (default OFF): fold the post-projection epilogue's trailing
# `self.hcnt += n` elementwise kernel into _pc_epilogue_kernel.  Every CTA loads HCNT at its start;
# each CTA increments a self-clearing grid ticket after its loads/stores (the atomic increment value
# depends on the loaded hc so the load precedes the increment in program order); the last CTA
# (old == GRID_TOTAL-1) stores hc + N to HCNT and resets the ticket to 0.  All CTAs therefore used
# the pre-increment hc for the history ring indices and the final HCNT equals the torch add's value.
# One fewer graph node/kernel in every post body; same values, same order. With POST_COMMIT_FUSED=0
# the flag has no effect (torch path unchanged).
_POSTTAIL_HCNT_FUSE = os.environ.get("DSV41_POSTTAIL_HCNT_FUSE", "0") == "1"
# DSV41_POST_COMBINE_SQUARE (default ON since ar740; env 0 disables): the fixed-shape post graph's combine kernel also writes
# sq = proj_out*proj_out (__fmul_rn(acc, acc), bit-identical to torch.square on the same proj_out) and the
# graph drops the separate square kernel node.  Only rows < n are written; rows >= n are never read by the
# dyn epilogue (mean[min(t, n-1)]) and are overwritten by the n=1/2/3 fixups.  The n=1/2/3 fixup graphs keep
# their torch square+mean path.
_POST_COMBINE_SQUARE = os.environ.get("DSV41_POST_COMBINE_SQUARE", "1") == "1"

# DSV41_POST_COMMIT_FUSED (default ON since 13.ar.634): the post-projection RMS epilogue, the
# mx/xf copies, the history append and the KV buffer copies as one Triton kernel
# instead of ~12 torch elementwise kernels + D2D copies.  The square and mean
# stay torch's own kernels (their reduction order is torch's), and the kernel
# evaluates ((prod * rsqrt(mean + eps)) * mn_w).bfloat16() in the same fp32
# order; all outputs are bit-identical to the torch path.
@triton.jit
def _pc_epilogue_kernel(MEAN, PROD, MN_W, MX, XF, HIST, HCNT, KV_XF, KV_POS, POS_DEV,
                        TICKET,
                        N: tl.constexpr, T: tl.constexpr, HID: tl.constexpr,
                        BLOCK: tl.constexpr, HIST_ROWS: tl.constexpr, EPS: tl.constexpr,
                        KV_COPY: tl.constexpr, FUSE_HCNT: tl.constexpr,
                        GRID_TOTAL: tl.constexpr):
    t = tl.program_id(0)
    b = tl.program_id(1)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HID
    rs = tl.minimum(t, N - 1)
    mean = tl.load(MEAN + rs)
    inv = libdevice.rsqrt(mean + EPS)
    v = tl.load(PROD + rs * HID + offs, mask=mask, other=0.0)
    w = tl.load(MN_W + offs, mask=mask, other=0.0)
    y = ((v * inv) * w).to(tl.bfloat16)
    tl.store(XF + t * HID + offs, y, mask=mask)
    if KV_COPY:
        tl.store(KV_XF + t * HID + offs, y, mask=mask)
        if b == 0:
            p = tl.load(POS_DEV)
            tl.store(KV_POS + t, p + rs)
    hc = tl.load(HCNT)
    if t < N:
        tl.store(MX + t * HID + offs, y, mask=mask)
        idx = ((hc + t) % HIST_ROWS).to(tl.int32)
        tl.store(HIST + idx * HID + offs, y, mask=mask)
    if FUSE_HCNT:
        # intra-CTA barrier: every thread's hc load and history store is done before the CTA's ticket
        # increment.  The increment value depends on the loaded hc so the load precedes the atomic in
        # program order too; only the last CTA (old == GRID_TOTAL - 1) writes the new value and clears
        # the ticket for the next replay.  No CTA writes HCNT before the last one, so every CTA's hc is
        # the pre-increment value used by the torch `hcnt += n` path.
        tl.debug_barrier()
        inc = tl.where(hc >= 0, 1, 0).to(tl.int32)
        old = tl.atomic_add(TICKET, inc)
        if old == GRID_TOTAL - 1:
            tl.store(HCNT, hc + N)
            tl.store(TICKET, (old - (GRID_TOTAL - 1)).to(tl.int32))



@triton.jit
def _pc_epilogue_dyn_kernel(MEAN, PROD, MN_W, MX, XF, HIST, HCNT, KV_XF, KV_POS, POS_DEV, N_PTR,
                            T: tl.constexpr, HID: tl.constexpr, BLOCK: tl.constexpr,
                            HIST_ROWS: tl.constexpr, EPS: tl.constexpr, KV_COPY: tl.constexpr,
                            FIX_HCNT: tl.constexpr):
    # DSV41_POST_FIXED_OPT: fixed-shape epilogue whose row count n is read from device memory (N_PTR),
    # identical per-element arithmetic to _pc_epilogue_kernel with N = n.  The fixed graph's projection
    # block (0,0) already added n to HCNT, so every epilogue (fixed body and host fixups) uses
    # FIX_HCNT=True to recover the pre-increment hcnt as HCNT - n: the history ring index equals the
    # original graph value bit for bit.
    t = tl.program_id(0)
    b = tl.program_id(1)
    n = tl.load(N_PTR)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HID
    rs = tl.minimum(t, n - 1)
    mean = tl.load(MEAN + rs)
    inv = libdevice.rsqrt(mean + EPS)
    v = tl.load(PROD + rs * HID + offs, mask=mask, other=0.0)
    w = tl.load(MN_W + offs, mask=mask, other=0.0)
    y = ((v * inv) * w).to(tl.bfloat16)
    tl.store(XF + t * HID + offs, y, mask=mask)
    if KV_COPY:
        tl.store(KV_XF + t * HID + offs, y, mask=mask)
        if b == 0:
            p = tl.load(POS_DEV)
            tl.store(KV_POS + t, p + rs)
    # t < n as a store mask (no runtime scalar branch): identical guard to the constexpr per-n kernel.
    mrow = mask & (t < n)
    tl.store(MX + t * HID + offs, y, mask=mrow)
    hc = tl.load(HCNT)
    if FIX_HCNT:
        hc = hc - n.to(tl.int64)
    idx = ((hc + t) % HIST_ROWS).to(tl.int32)
    tl.store(HIST + idx * HID + offs, y, mask=mrow)


class PostCommitFused:
    """Descriptor plan for the fused post-projection epilogue (DSV41_POST_COMMIT_FUSED)."""

    BLOCK = 512
    NUM_WARPS = 4

    def __init__(self, mx, xf, hist, hcnt, kv_xf, kv_pos, pos_dev, mn_w, eps, T, HID, kv_copy=True,
                 fuse_hcnt=False):
        T, HID = int(T), int(HID)
        def ok(t, dtype, shape):
            return (isinstance(t, torch.Tensor) and t.dtype == dtype and t.is_contiguous()
                    and tuple(t.shape) == tuple(shape))
        if not ok(mx, torch.bfloat16, (T, HID)) or not ok(xf, torch.bfloat16, (T, HID)):
            raise ValueError("PostCommitFused: bad mx/xf")
        if not (isinstance(hist, torch.Tensor) and hist.dtype == torch.bfloat16 and hist.is_contiguous()
                and hist.ndim == 2 and hist.shape[1] == HID and hist.shape[0] > 0):
            raise ValueError("PostCommitFused: bad hist")
        if not ok(hcnt, torch.int64, (1,)):
            raise ValueError("PostCommitFused: bad hcnt")
        if not ok(mn_w, torch.float32, (HID,)):
            raise ValueError("PostCommitFused: bad mn_w")
        if not ok(pos_dev, torch.int32, (1,)):
            raise ValueError("PostCommitFused: bad pos_dev")
        if kv_copy:
            if not ok(kv_xf, torch.bfloat16, (T, HID)) or not ok(kv_pos, torch.int32, (T,)):
                raise ValueError("PostCommitFused: bad kv buffers")
        if HID % self.BLOCK:
            raise ValueError("PostCommitFused: HID not a multiple of BLOCK")
        self.T, self.HID = T, HID
        self.mx, self.xf, self.hist, self.hcnt = mx, xf, hist, hcnt
        self.kv_xf, self.kv_pos, self.pos_dev = kv_xf, kv_pos, pos_dev
        self.mn_w = mn_w
        self.eps = float(eps)
        self.hist_rows = int(hist.shape[0])
        self.kv_copy = bool(kv_copy)
        self.fuse_hcnt = bool(fuse_hcnt)
        self.ticket = (torch.zeros(1, dtype=torch.int32, device=self.hcnt.device)
                       if self.fuse_hcnt else None)
        self.grid_total = int(self.T) * (int(self.HID) // int(self.BLOCK))

    def launch(self, prod, mean, n):
        n = int(n)
        if not 1 <= n <= self.T:
            raise ValueError("PostCommitFused: n out of range")
        if not (isinstance(prod, torch.Tensor) and prod.dtype == torch.float32 and prod.is_contiguous()
                and tuple(prod.shape) == (n, self.HID)):
            raise ValueError("PostCommitFused: bad prod")
        if not (isinstance(mean, torch.Tensor) and mean.dtype == torch.float32 and mean.is_contiguous()
                and mean.numel() == n):
            raise ValueError("PostCommitFused: bad mean")
        _pc_epilogue_kernel[(self.T, self.HID // self.BLOCK)](
            mean, prod, self.mn_w, self.mx, self.xf, self.hist, self.hcnt,
            self.kv_xf, self.kv_pos, self.pos_dev,
            self.ticket if self.ticket is not None else self.hcnt,
            N=n, T=self.T, HID=self.HID, BLOCK=self.BLOCK, HIST_ROWS=self.hist_rows,
            EPS=self.eps, KV_COPY=self.kv_copy, FUSE_HCNT=self.fuse_hcnt,
            GRID_TOTAL=self.grid_total, num_warps=self.NUM_WARPS)



    def launch_dyn(self, prod, mean, n_dev, fix_hcnt=False):
        """DSV41_POST_FIXED_OPT: fixed-shape epilogue reading N_PTR (n_dev, int32 device [1]).  prod may be
        the full [T,HID] proj_out or a [>=1,HID] matrix (fixup n=1); mean numel in 1..T; the kernel only
        reads rows/means with index min(t, n-1) < n, exactly the original per-n epilogue operands."""
        import torch
        if not (isinstance(prod, torch.Tensor) and prod.dtype == torch.float32 and prod.is_contiguous()
                and prod.ndim == 2 and prod.shape[1] == self.HID
                and 1 <= prod.shape[0] <= self.T):
            raise ValueError("PostCommitFused: bad prod for dyn")
        if not (isinstance(mean, torch.Tensor) and mean.dtype == torch.float32 and mean.is_contiguous()
                and 1 <= mean.numel() <= self.T):
            raise ValueError("PostCommitFused: bad mean for dyn")
        if not (isinstance(n_dev, torch.Tensor) and n_dev.dtype == torch.int32 and n_dev.is_contiguous()
                and n_dev.numel() == 1 and n_dev.device == prod.device):
            raise ValueError("PostCommitFused: bad n_dev")
        if not self.kv_copy:
            raise ValueError("PostCommitFused: dyn epilogue requires kv_copy")
        _pc_epilogue_dyn_kernel[(self.T, self.HID // self.BLOCK)](
            mean, prod, self.mn_w, self.mx, self.xf, self.hist, self.hcnt,
            self.kv_xf, self.kv_pos, self.pos_dev, n_dev,
            T=self.T, HID=self.HID, BLOCK=self.BLOCK, HIST_ROWS=self.hist_rows,
            EPS=self.eps, KV_COPY=self.kv_copy, FIX_HCNT=bool(fix_hcnt), num_warps=self.NUM_WARPS)

class PreVerify:
    def __init__(self, spec_eg, eg_emb, n_layers, mw1, mw2, logits, n_rows, prep, pos_dev):
        dev = logits.device
        self.spec_eg, self.eg_emb, self.n_layers, self.prep = spec_eg, eg_emb, n_layers, prep
        self.mw1, self.mw2, self.logits = mw1, mw2, logits
        self.pos_dev = pos_dev
        self.n_draft = n_rows - 1
        self.ngram = spec_eg.layout.max_ngram_size
        self.anchor = torch.zeros(1, dtype=torch.int64, device=dev)
        self.prefix = torch.zeros(max(self.ngram - 1, 1), dtype=torch.int64, device=dev)
        self.pin_prefix = torch.zeros(self.prefix.numel(), dtype=torch.int64, pin_memory=True)
        self._pin_prefix_np = self.pin_prefix.numpy() if _EARLY_DRAFT_TRIM else None
        self.plen = torch.zeros(1, dtype=torch.int64, device=dev)
        self.dt = torch.zeros(self.n_draft, dtype=torch.int64, device=dev)
        self.slog = torch.empty(self.n_draft, logits.shape[-1], dtype=torch.float32, device=dev)
        self.graph = None
        # DSV41_SPEC_EAGER_GRAPHS: the draft ids also go to a pinned host buffer inside the graph, so the
        # host reads them after the draft graph without a launch and a synchronising copy.
        self.pin_dt = None

    def set_inputs(self, anchor, hash_prefix):
        assert 0 <= len(hash_prefix) <= self.prefix.numel()
        self.anchor.fill_(int(anchor))
        self.pin_prefix.zero_()
        if hash_prefix:
            self.pin_prefix[self.prefix.numel() - len(hash_prefix):] = torch.as_tensor(hash_prefix, dtype=torch.int64)
        self.prefix.copy_(self.pin_prefix, non_blocking=True)
        self.plen.fill_(len(hash_prefix))

    def _launch(self):
        dev = self.dt.device
        prev = self.anchor
        for j in range(self.n_draft):
            torch.add(self.logits[j].float(),
                      torch.mv(self.mw2, self.mw1.index_select(0, prev).squeeze(0)), out=self.slog[j])
            torch.argmax(self.slog[j], dim=0, keepdim=True, out=self.dt[j:j + 1])
            prev = self.dt[j:j + 1]
        parts = [self.anchor, self.dt]
        if self.n_draft + 1 < self.prep.ids.numel():
            parts.append(self.dt[-1:].expand(self.prep.ids.numel() - 1 - self.n_draft))
        rows = torch.cat(parts)
        self.prep.ids.copy_(rows)
        n, count = self.ngram, rows.numel()
        off = torch.arange(n, device=dev)[None, :]
        pos = self.plen[:, None] + torch.arange(count, device=dev)[:, None]
        idx = pos - off
        valid = idx >= 0
        gather = torch.where(valid & (idx < self.plen), idx, idx - self.plen + (n - 1)).clamp(0, n - 1 + count)
        full = torch.cat([self.prefix, rows])
        tokens = torch.where(valid, full[gather], torch.zeros((), dtype=torch.int64, device=dev))
        hashes, _ = self.spec_eg.hasher.hash_windows(tokens, ~valid)
        for i, layer in enumerate(self.spec_eg.layout.layer_ids):
            host = int(layer) - 1
            if host in self.eg_emb and host < self.n_layers:
                self.eg_emb[host][:count].copy_(
                    self.spec_eg.tables[layer].lookup(hashes[:, i].contiguous()).reshape(count, -1))
        self.prep.pos.copy_(self.pos_dev)
        self.prep._launch()
        if self.pin_dt is not None:
            self.pin_dt.copy_(self.dt, non_blocking=True)

    def set_inputs_host(self, anchor, hash_prefix):
        """DSV41_SPEC_EAGER_GRAPHS: only the host half of set_inputs. The graph copies the pinned prefix to the
        device and fills anchor / plen from the pinned staging buffer (DraftHead)."""
        _pn = self._pin_prefix_np
        if _pn is not None:
            _n = _pn.shape[0]
            _pn[:] = 0
            if hash_prefix:
                _pn[_n - len(hash_prefix):] = hash_prefix
            return
        self.pin_prefix.zero_()
        if hash_prefix:
            self.pin_prefix[self.prefix.numel() - len(hash_prefix):] = torch.as_tensor(hash_prefix, dtype=torch.int64)

    def run(self):
        if self.graph is None:
            self._launch()               # real work for this block, and the capture warm-up
            torch.cuda.synchronize(self.dt.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._launch()
            torch.cuda.synchronize(self.dt.device)
            return
        self.graph.replay()


class PostVerify:
    def __init__(self, commit, drafts, writers, kv_buffers, w_proj, mn_w, eps, rows, width, qd6=None, sources=None,
                 pinned=False, proj=None, writer_overlap=False):
        dev = w_proj.device
        self.commit, self.drafts, self.writers, self.kv = commit, drafts, writers, kv_buffers
        self.w_proj, self.mn_w, self.eps, self.width = w_proj, mn_w, eps, width
        # DSV41_STATIC_PROJ_FP8 (e2e_decode.py; default on since 13.ar.635): proj is a proj_fp8.ProjFp8 whose n >= 2 product is
        # bit-identical to qd6[:n] @ w_proj.t(). n == 1 stays on cuBLAS. Fixed workspaces so the per-n graph
        # capture records their addresses.
        self.proj = proj
        self.proj_part = self.proj_out = None
        if proj is not None:
            self.proj_part = torch.empty((max((proj.splits(n) for n in range(2, rows + 1)), default=0) * rows, w_proj.shape[0]),
                                         dtype=torch.float32, device=dev)
            self.proj_out = torch.empty((rows, w_proj.shape[0]), dtype=torch.float32, device=dev)
        self.proj_sq = (torch.empty((rows, w_proj.shape[0]), dtype=torch.float32, device=dev)
                        if (proj is not None and _POST_COMBINE_SQUARE) else None)
        self.qd6 = qd6 if qd6 is not None else torch.empty(rows, 3 * w_proj.shape[0], dtype=torch.float32, device=dev)
        self.sources = sources            # layer outputs 36..38, for the in-graph main_hidden
        # True: the verify graph's tail already filled qd6 (it is stale after a
        # same-state serial replay, so audits recompute it here instead).
        self.precomputed = qd6 is not None
        self.mx = torch.empty(rows, w_proj.shape[0], dtype=torch.bfloat16, device=dev)
        self.xf = torch.empty_like(self.mx)
        self.pos = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.pos_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.k_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        # DSV41_POST_FIXED_OPT: main k_dev/n_dev = k/k+1 written by the fixed graph's projection block (0,0);
        # read by combine/epilogue/fixups.  side_k_dev/side_n_dev are written by the side-stream kn kernel
        # for the draft tables/commit that run concurrently with the projection.
        self.n_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.side_k_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.side_n_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.fixed_graphs = None
        self.hist = torch.empty(256, w_proj.shape[0], dtype=torch.bfloat16, device=dev)
        self.hcnt = torch.zeros(1, dtype=torch.int64, device=dev)
        self.graphs = {}
        # DSV41_DEVICE_DISPATCHED_POST (e2e_decode.py; default off): per-n graphs captured with device inputs only
        # (no pinned pos/k H2D copies; pos_dev/k_dev written before the selected graph runs) and keep_graph=True so
        # their raw cudaGraph_t can be embedded under the parent switch conditional node.
        self.graphs_dev = {}
        self._dev_inputs = False
        # DSV41_SPEC_EAGER_GRAPHS (pinned=True): position and k reach the graph through one pinned pair that
        # the graph copies to the device, instead of two host launches before every replay.
        self.pin = torch.zeros(2, dtype=torch.int32, pin_memory=True) if pinned else None
        # DSV41_POSTVERIFY_SIDE_STREAM (default off): the draft tables and the target commit do not read
        # the projection, so they ride a side stream under the 128 us main_x GEMM. The three prefix-KV
        # writers still wait for xf (the GEMM RMS) and for those tables. Same kernels, same values.
        self.side_stream = None
        self.side_on = os.environ.get("DSV41_POSTVERIFY_SIDE_STREAM", "1") == "1"
        if self.side_on:
            self.side_stream = torch.cuda.Stream(device=dev)
        # DSV41_POST_KV_DIRECT (default off): on the side-stream path the projection epilogue still supports the
        # direct prefix-KV writes (_pc_epilogue_kernel KV_COPY, used by the non-side path since 13.ar.634). With
        # this flag the epilogue stores the writer's xf and pos buffers itself, so _run_writers skips its two D2D
        # copies (xf [T,HID] bf16, pos [T] int32). Same bits: the epilogue writes y[t] = y[min(t,n-1)] to XF and
        # KV_XF, and pos_dev + min(t, n-1) to KV_POS, which is what the xf copy and _pv_tables_kernel's self.pos
        # (pos_dev + (i if i < n else n - 1)) hold; the writers read the same kv.xf/kv.pos buffers either way.
        self.kv_direct = os.environ.get("DSV41_POST_KV_DIRECT", "1") == "1"
        # DSV41_POST_WRITER_RESET_EARLY (default off): on the side-stream path launch the writer modules' reset
        # fill (static_reset_fill_kernel) on the side stream under the projection, instead of between the epilogue
        # and the writer launch in _run_writers. The reset list holds only the writer module's internal counters /
        # exchange slots / 0xFF-prefilled buffers (attached input tensors are never in it); it is disjoint from the
        # projection operands and outputs, mx/xf/hist, the draft tables, the target commit windows and the writer's
        # input tensors, and the current stream waits the side stream before the writer runs, so the reset is
        # ordered before the writer launch and after the previous block's replay (same stream order).
        self.writer_reset_early = os.environ.get("DSV41_POST_WRITER_RESET_EARLY", "1") == "1"
        # DSV41_POST_WRITERS_OVERLAP_HEAD (default off; set by e2e_decode.py only on the plain steady level-3
        # path): the prefix-KV writer launches are NOT recorded in this post-verify graph. The epilogue's direct
        # kv.xf/kv.pos writes (and the early writer reset on the side branch) stay in the graph; DraftStageGraph.run
        # launches _launch_writers on a dedicated stream ordered after this graph's completion by a main-stream
        # event, concurrently with the draft-head graph, and the main stream waits that writer's completion event
        # before the draft tail graph. Same kernels, buffers and arithmetic; audit paths keep the writers here.
        self.writer_overlap = bool(writer_overlap)
        # DSV41_FUSED_PV_TABLES (default on since 13.ar.613; 0 restores the torch path): the draft
        # pos/window tables and integer fills as one kernel, with the same values and the same place
        # in the graph before _commit_dev.
        self.tables_plan = None
        if os.environ.get("DSV41_FUSED_PV_TABLES", "1") == "1":
            from target_commit_gpu import PostVerifyTables
            self.tables_plan = PostVerifyTables(self.pos_dev, self.pos, self.drafts, self.width)
        # DSV41_POST_COMMIT_FUSED (default on): fuse the post-projection RMS epilogue,
        # copies and history append (plus the kv copies when not on the side stream).
        self.pc_plan = None
        if os.environ.get("DSV41_POST_COMMIT_FUSED", "1") == "1":
            self.pc_plan = PostCommitFused(self.mx, self.xf, self.hist, self.hcnt,
                                           self.kv.xf, self.kv.pos, self.pos_dev, self.mn_w,
                                           self.eps, self.mx.shape[0], self.mx.shape[1],
                                           kv_copy=(not self.side_on) or self.kv_direct,
                                           fuse_hcnt=_POSTTAIL_HCNT_FUSE)

    def _fill_qd6(self):
        hid = self.mx.shape[1]
        parts = [s.view(s.shape[0], -1, hid).float().mean(dim=1).bfloat16() for s in self.sources]
        z = torch.cat(parts, dim=-1).float()
        m = z.view(z.shape[0], z.shape[-1] // 32, 32)
        s = torch.exp2(torch.ceil(torch.log2(m.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)))
        self.qd6.copy_(((m / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).reshape(z.shape))

    def _fill_tables_commit(self, n):
        """Draft stages pos/window tables and the target commit. Reads only pos_dev/k_dev."""
        if self.tables_plan is not None:
            self.tables_plan.launch(self.pos_dev, self.pos, n)
            self.commit.run_device(self.pos_dev, self.k_dev)
            return
        dev = self.pos.device
        base = self.pos_dev + (n - 1)
        self.pos.copy_(base.expand(self.pos.numel()))
        self.pos[:n].copy_(self.pos_dev + torch.arange(n, dtype=torch.int32, device=dev))
        loc = (self.pos % self.width).to(torch.int32)
        rows = (self.pos[:, None] - torch.arange(self.width, device=dev)) % self.width
        for d in self.drafts:
            d.w["positions"].copy_(self.pos)
            d.w["window_loc"].copy_(loc)
            d.w["window_rows"].copy_(rows)
            if "draft_rows" in d.w:
                d.w["draft_rows"].fill_(-1)
                d.w["draft_history_len"].zero_()
        self.commit.run_device(self.pos_dev, self.k_dev)

    def _project_rows(self, n):
        """Accepted-row main_x: the cuBLAS large-K GEMM plus RMS in the eager path order."""
        dev = self.pos.device
        if self.proj is not None and n >= 2:
            # The fp8 split-K product in cuBLAS's accumulation order: the same fp32 bits as the GEMM above, which
            # the fused epilogue below (pc_plan) or the eager RMS then consumes.
            self.proj.run(self.qd6, n, self.proj_part, self.proj_out,
                          torch.cuda.current_stream(dev).cuda_stream)
            mx = self.proj_out[:n]
        else:
            mx = self.qd6[:n] @ self.w_proj.t()
        if self.pc_plan is not None:
            mean = mx.square().mean(-1, keepdim=True)
            self.pc_plan.launch(mx, mean, n)
            if not self.pc_plan.fuse_hcnt:
                self.hcnt += n
            return
        mx = (mx * torch.rsqrt(mx.square().mean(-1, keepdim=True) + self.eps) * self.mn_w).bfloat16()
        self.mx[:n].copy_(mx)
        self.xf[:n].copy_(self.mx[:n])
        self.xf[n:].copy_(self.mx[n - 1:n])
        self.hist.index_copy_(0, (self.hcnt + torch.arange(n, device=dev)) % self.hist.shape[0], self.mx[:n])
        self.hcnt += n

    def _run_writers(self):
        if not (self.pc_plan is not None and self.pc_plan.kv_copy):
            self.kv.xf.copy_(self.xf)
            self.kv.pos.copy_(self.pos)
        if self.writer_overlap:
            # DSV41_POST_WRITERS_OVERLAP_HEAD: the kv copies (when the epilogue did not write directly) stay in
            # the graph; the writer launches move to DraftStageGraph.run's writer stream (_launch_writers).
            return
        self._launch_writers()

    def _launch_writers(self):
        """Launch the prefix-KV writers on the current stream: the original _run_writers tail (reset first
        unless the side branch already reset them early), usable from the post graph or the overlap side stream."""
        dev = self.pos.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        _reset_done = self.writer_reset_early and self.side_on
        for w in self.writers:
            if not _reset_done:
                w.sk.reset_state_mode(stream, 0)
            w.run(self.kv.xf, self.kv.pos)

    def prime_writers(self):
        """DSV41_DRAFT_TAIL_STRUCT: bind the writers' x / positions pointers without launching, so a later
        CUDA graph capture of _launch_writers records the kernel arguments without rebinding inside capture."""
        for w in self.writers:
            for name, t in (("x", self.kv.xf), ("positions", self.kv.pos)):
                ptr = t.data_ptr()
                if w.binds.get(name) != ptr:
                    w.sk.rebind(name, ptr)
                    w.binds[name] = ptr

    def _launch(self, n):
        dev = self.pos.device
        if not self.side_on:
            if self.pin is not None and not self._dev_inputs:
                self.pos_dev.copy_(self.pin[0:1], non_blocking=True)
                self.k_dev.copy_(self.pin[1:2], non_blocking=True)
            if not self.precomputed:
                self._fill_qd6()
            self._project_rows(n)
            self._fill_tables_commit(n)
            self._run_writers()
            return
        # Side stream: pin pair -> tables -> commit, under the projection on the default stream.
        # The pinned pos/k H2D copies stay on the main stream BEFORE the side-stream fork: both the
        # side-stream tables/commit and the main-stream _pc_epilogue_kernel read pos_dev/k_dev.
        cur = torch.cuda.current_stream(dev)
        side = self.side_stream
        if self.pin is not None and not self._dev_inputs:
            self.pos_dev.copy_(self.pin[0:1], non_blocking=True)
            self.k_dev.copy_(self.pin[1:2], non_blocking=True)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            if self.writer_reset_early:
                # DSV41_POST_WRITER_RESET_EARLY: the writer reset fill joins the side-stream work under the
                # projection; cur waits `side` before _run_writers launches the writer.
                sst = torch.cuda.current_stream(dev).cuda_stream
                for w in self.writers:
                    w.sk.reset_state_mode(sst, 0)
            self._fill_tables_commit(n)
        if not self.precomputed:
            self._fill_qd6()
        self._project_rows(n)
        cur.wait_stream(side)
        self._run_writers()

    def _launch_fixed_body(self, kn_fn, out_ids, draft_ids, cap):
        """DSV41_POST_FIXED_OPT: captured body of the single fixed-shape device-n post graph.
        No main-stream kn/dispatch kernel: the projection split kernel itself derives k/n from the
        device argmax/draft ids (same capped leading-match rule), writes the main k_dev/n_dev and
        advances HCNT by n from block (0,0); combine, square, mean and the dyn epilogue follow on the
        main stream.  The side stream forks at body start and runs writer reset, a tiny kn kernel,
        the draft tables and the target commit concurrently under the projection.  The prefix-KV
        writers stay out (writer_overlap) as in the device-input per-n bodies."""
        dev = self.pos.device
        cur = torch.cuda.current_stream(dev)
        stream = cur.cuda_stream
        side = self.side_stream
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            if self.writer_reset_early:
                sst = torch.cuda.current_stream(dev).cuda_stream
                for w in self.writers:
                    w.sk.reset_state_mode(sst, 0)
            # device = -1: the current CUDA device is validated in capture_fixed_graphs (no
            # cudaSetDevice inside the graph capture).
            kn_fn(self.side_k_dev, self.side_n_dev, out_ids, draft_ids, cap, -1,
                  torch.cuda.current_stream(dev).cuda_stream)
            self.tables_plan.launch_dev(self.pos_dev, self.pos, self.side_n_dev)
            self.commit.run_device(self.pos_dev, self.side_k_dev)
        _use_sq = bool(_POST_COMBINE_SQUARE and self.proj_sq is not None
                       and hasattr(self.proj, "dyn_sq_supported") and self.proj.dyn_sq_supported())
        self._fixed_use_sq = _use_sq
        if _use_sq:
            self.proj.run_dyn(self.qd6, out_ids, draft_ids, cap, self.hcnt,
                              self.k_dev, self.n_dev, self.proj_part, self.proj_out, stream,
                              sq=self.proj_sq)
            sq = self.proj_sq
        else:
            self.proj.run_dyn(self.qd6, out_ids, draft_ids, cap, self.hcnt,
                              self.k_dev, self.n_dev, self.proj_part, self.proj_out, stream)
            sq = self.proj_out.square()
        mean = sq.mean(-1, keepdim=True)
        self.pc_plan.launch_dyn(self.proj_out, mean, self.n_dev, fix_hcnt=True)
        self._fixed_sq_ref = sq
        self._fixed_mean_ref = mean
        cur.wait_stream(side)

    def capture_fixed_graphs(self, out_ids, draft_ids, kn_fn, cap=None):
        """DSV41_POST_FIXED_OPT: capture the fixed-shape device-n post graph and the two host fixup graphs.

        Fixed graph (replaces the CUDA conditional parent graph): no main kn node; the projection
        split kernel derives k (with the adaptive cap clamp) and n from out_ids/draft_ids itself and
        writes k_dev/n_dev/HCNT, then exact per-n arithmetic in one fixed shape:
          - proj_split_dyn (M = n body using proj_accum_tile_opt<M> with __launch_bounds__(128,1),
            S = 10 for n == 6 else 8, fixed grid (R/128, 10)) + proj_combine_dyn, bit-identical to
            ProjFp8.run for n = 2..6 and a no-op for n < 2;
          - square over [T,HID] and mean over [6,HID] (torch kernels with the 128x4 config, identical
            per-row arithmetic to the per-n mean for n = 4, 5, 6);
          - _pc_epilogue_dyn_kernel with n_dev and FIX_HCNT=True (HCNT already advanced by proj;
            identical to the per-n epilogue for every n);
          - side stream: writer resets + side kn (k_dev/n_dev) + draft tables + target commit.
        Fixup graphs (enqueued on the main stream before the draft tail graph when the host k needs them):
          - fix1  (n == 1, k == 0): the original cuBLAS n=1 projection + square + mean + dyn epilogue
            (FIX_HCNT) into the same outputs; overwrites the fixed graph outputs with the exact cuBLAS bits;
          - fix23 (n in {2,3}, k in {1,2}): square over proj_out[:3] + mean (256x2 config) + dyn epilogue
            (FIX_HCNT); per-row arithmetic identical to the torch mean for n = 2 and n = 3.
        Any validation/capture/node-count failure raises; the caller falls back to the conditional parent graph.
        """
        import torch
        dev = self.pos.device
        if self.fixed_graphs is not None:
            return self.fixed_graphs
        rows, hid = int(self.mx.shape[0]), int(self.mx.shape[1])
        if rows != 6 or hid != 5120:
            raise RuntimeError("capture_fixed_graphs: requires rows=6 HID=5120, got %dx%d" % (rows, hid))
        if self.proj is None or not hasattr(self.proj, "dyn_supported") or not self.proj.dyn_supported():
            raise RuntimeError("capture_fixed_graphs: ProjFp8 dyn launch unavailable or non-default variant on")
        if self.qd6.shape != (rows, self.proj.C) or not self.qd6.is_contiguous():
            raise RuntimeError("capture_fixed_graphs: bad qd6 %s" % (tuple(self.qd6.shape),))
        if self.w_proj.dtype != torch.float32 or self.w_proj.shape[1] != self.proj.C:
            raise RuntimeError("capture_fixed_graphs: bad w_proj")
        if self.pc_plan is None or not self.pc_plan.kv_copy or self.pc_plan.T != rows:
            raise RuntimeError("capture_fixed_graphs: requires the fused post epilogue with kv_copy")
        if self.tables_plan is None:
            raise RuntimeError("capture_fixed_graphs: requires the fused post tables")
        if not (self.side_on and self.writer_reset_early and self.writer_overlap and self.kv_direct):
            raise RuntimeError("capture_fixed_graphs: requires side stream + early writer reset + writer overlap + kv_direct")
        if not (isinstance(out_ids, torch.Tensor) and out_ids.dtype in (torch.int32, torch.int64)
                and out_ids.is_contiguous() and out_ids.numel() == rows):
            raise RuntimeError("capture_fixed_graphs: bad out_ids")
        if not (isinstance(draft_ids, torch.Tensor) and draft_ids.dtype == torch.int64
                and draft_ids.is_contiguous() and draft_ids.numel() == rows - 1):
            raise RuntimeError("capture_fixed_graphs: bad draft_ids")
        if cap is not None and not (isinstance(cap, torch.Tensor) and cap.dtype == torch.int32
                                    and cap.is_contiguous() and cap.numel() >= 1
                                    and int(cap.device.index or 0) == int(dev.index or 0)):
            raise RuntimeError("capture_fixed_graphs: bad cap tensor")
        if int(out_ids.device.index or 0) != int(dev.index or 0):
            raise RuntimeError("capture_fixed_graphs: out_ids on another device")
        if int(torch.cuda.current_device()) != int(dev.index or 0):
            raise RuntimeError("capture_fixed_graphs: current CUDA device differs from the post device")
        # keep the kn/proj inputs alive for the captured graph nodes
        self._fixed_out_ids_ref = out_ids
        self._fixed_draft_ids_ref = draft_ids
        self._fixed_cap_ref = cap
        # Warm up the dyn epilogue Triton kernel (FIX_HCNT=True) on dummy buffers outside capture,
        # so no JIT compilation happens inside a CUDA graph capture.
        n6 = torch.full((1,), 6, dtype=torch.int32, device=dev)
        T, H = rows, hid
        def _z(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=dev)
        prod_d = _z((T, H), torch.float32)
        mean_d = _z((T,), torch.float32)
        mn_d = _z((H,), torch.float32)
        mx_d = _z((T, H), torch.bfloat16)
        xf_d = _z((T, H), torch.bfloat16)
        hist_d = _z((self.hist.shape[0], H), torch.bfloat16)
        hcnt_d = torch.full((1,), 1024, dtype=torch.int64, device=dev)
        kxf_d = _z((T, H), torch.bfloat16)
        kpos_d = _z((T,), torch.int32)
        posd_d = _z((1,), torch.int32)
        _pc_epilogue_dyn_kernel[(T, H // self.pc_plan.BLOCK)](
            mean_d, prod_d, mn_d, mx_d, xf_d, hist_d, hcnt_d, kxf_d, kpos_d, posd_d, n6,
            T=T, HID=H, BLOCK=self.pc_plan.BLOCK, HIST_ROWS=self.pc_plan.hist_rows,
            EPS=self.pc_plan.eps, KV_COPY=True, FIX_HCNT=True, num_warps=self.pc_plan.NUM_WARPS)
        torch.cuda.synchronize(dev)
        del prod_d, mean_d, mn_d, mx_d, xf_d, hist_d, hcnt_d, kxf_d, kpos_d, posd_d, n6
        # Fixed-shape device-n post graph.
        torch.cuda.synchronize(dev)
        g_fixed = torch.cuda.CUDAGraph(keep_graph=True)
        self._dev_inputs = True
        try:
            with torch.cuda.graph(g_fixed):
                self._launch_fixed_body(kn_fn, out_ids, draft_ids, cap)
        finally:
            self._dev_inputs = False
        torch.cuda.synchronize(dev)
        k_fixed, n_fixed = _graph_kernel_node_count(g_fixed)
        n_expect = (7 if getattr(self, "_fixed_use_sq", False) else 8) + len(self.writers)
        if k_fixed != n_expect:
            raise RuntimeError("capture_fixed_graphs: fixed graph has %d kernel nodes (of %d), expected %d "
                               "(proj 2 + square 1 + mean 1 + epilogue 1 + tables 1 + commit 1 + side kn 1 + "
                               "writer resets %d)" % (k_fixed, n_fixed, n_expect, len(self.writers)))
        # n == 1 fixup: exact cuBLAS projection + square + mean + dyn epilogue (FIX_HCNT reads HCNT - 1).
        g_fix1 = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g_fix1):
            mx1 = self.qd6[:1] @ self.w_proj.t()
            sq1 = mx1.square()
            mean1 = sq1.mean(-1, keepdim=True)
            self.pc_plan.launch_dyn(mx1, mean1, self.n_dev, fix_hcnt=True)
        torch.cuda.synchronize(dev)
        k_fix1, n_fix1 = _graph_kernel_node_count(g_fix1)
        # cuBLAS's M=1 matmul may be 1 or more kernel nodes (observed 2 on B300 => 5 total with
        # square/mean/epilogue); accept the matmul-plus-tail range instead of a single count.
        if not (4 <= k_fix1 <= 8):
            raise RuntimeError("capture_fixed_graphs: fix1 graph has %d kernel nodes (of %d), expected 4..8"
                               % (k_fix1, n_fix1))
        self._fix1_refs = (mx1, sq1, mean1)
        # n in {2,3} fixup: exact 256x2 mean over proj_out[:3] + dyn epilogue (FIX_HCNT reads HCNT - n).
        g_fix23 = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g_fix23):
            sq3 = self.proj_out[:3].square()
            mean3 = sq3.mean(-1, keepdim=True)
            self.pc_plan.launch_dyn(self.proj_out, mean3, self.n_dev, fix_hcnt=True)
        torch.cuda.synchronize(dev)
        k_fix23, n_fix23 = _graph_kernel_node_count(g_fix23)
        if not (3 <= k_fix23 <= 6):
            raise RuntimeError("capture_fixed_graphs: fix23 graph has %d kernel nodes (of %d), expected 3..6"
                               % (k_fix23, n_fix23))
        self._fix23_refs = (sq3, mean3)
        self.fixed_graphs = {"fixed": g_fixed, "fix1": g_fix1, "fix23": g_fix23,
                             "nodes": k_fixed, "total_nodes": n_fixed,
                             "fix1_nodes": k_fix1, "fix23_nodes": k_fix23}
        if os.environ.get("DSV41_POST_FIXED_OPT_LOG", "0") == "1":
            print("[post-fixed-opt] node counts fixed=%d/%d fix1=%d/%d fix23=%d/%d"
                  % (k_fixed, n_fixed, k_fix1, n_fix1, k_fix23, n_fix23), flush=True)
        return self.fixed_graphs

    def capture_dev_graphs(self):
        """DSV41_DEVICE_DISPATCHED_POST: capture one device-inputs graph per accepted count n = 1..T.

        The body is the exact `_launch(n)` of the normal per-n graph minus the two pinned pos/k H2D copies (the
        host-queued 4-B pinned pos_dev copy and the dispatch kernel's k_dev store provide them before the graph
        runs).  All ar714 post-verify work (direct-KV epilogue stores, early writer reset on the side stream,
        fused tables/commit, writers) stays in the captured body unconditionally.  Called once at block 0 after
        the normal per-n graphs exist (their kernels/shapes are already compiled and captured).  The capture
        records launches only (nothing executes).  keep_graph=True keeps each cudaGraph_t live for the parent
        conditional graph; the returned graphs are never replayed directly."""
        if self.graphs_dev:
            return self.graphs_dev
        dev = self.pos.device
        n_rows = int(self.mx.shape[0])
        missing = [n for n in range(1, n_rows + 1) if n not in self.graphs]
        if missing:
            raise RuntimeError("capture_dev_graphs: per-n post graphs missing: %s" % (missing,))
        for n in range(1, n_rows + 1):
            torch.cuda.synchronize(dev)
            _g = torch.cuda.CUDAGraph(keep_graph=True)
            self._dev_inputs = True
            try:
                with torch.cuda.graph(_g):
                    self._launch(n)
            finally:
                self._dev_inputs = False
            self.graphs_dev[n] = _g
        torch.cuda.synchronize(dev)
        return self.graphs_dev

    def run(self, n, position, k):
        """n accepted rows (k+1) at `position`. Returns True when the work was
        done by an eager launch (first use of this n), False when by a replay."""
        assert 1 <= n <= self.mx.shape[0]
        if self.pin is not None:
            self.pin[0] = int(position)      # the previous replay has completed: _block_launch synchronised
            self.pin[1] = int(k)
        else:
            self.pos_dev.fill_(int(position))
            self.k_dev.fill_(int(k))
        for d in self.drafts:
            d.tables_shared = True
        graph = self.graphs.get(n)
        if graph is None:
            self._launch(n)               # this block's real work, and the capture warm-up
            torch.cuda.synchronize(self.pos.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._launch(n)
            self.graphs[n] = graph
            # (precapture_post) the per-n post graphs are captured on first use; a first-use capture of a
            # later n (e.g. n=1 at block 39) lands inside the timed loop and costs ~3.7 ms + page faults.
            # Capture the remaining accepted-count variants right after the first capture (block 0, outside
            # the measured window). Capture records kernels, it does not execute them, so state is untouched.
            if (os.environ.get("DSV41_PRECAPTURE_POST", "1") == "1"
                    and not getattr(self, "_pre_captured", False)):
                self._pre_captured = True
                if self.proj is not None:
                    try:
                        _ = self.qd6[:1] @ self.w_proj.t()
                        torch.cuda.synchronize(self.pos.device)
                    except Exception:
                        pass
                for _m in range(1, int(self.mx.shape[0]) + 1):
                    if _m in self.graphs:
                        continue
                    try:
                        _gg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(_gg):
                            self._launch(_m)
                        self.graphs[_m] = _gg
                    except Exception:
                        break
            return True
        graph.replay()
        return False
