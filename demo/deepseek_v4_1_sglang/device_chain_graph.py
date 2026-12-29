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
import triton
import triton.language as tl
from triton.language.extra import libdevice

# DSV41_POST_COMMIT_FUSED (default ON since 13.ar.634): the post-projection RMS epilogue, the
# mx/xf copies, the history append and the KV buffer copies as one Triton kernel
# instead of ~12 torch elementwise kernels + D2D copies.  The square and mean
# stay torch's own kernels (their reduction order is torch's), and the kernel
# evaluates ((prod * rsqrt(mean + eps)) * mn_w).bfloat16() in the same fp32
# order; all outputs are bit-identical to the torch path.
@triton.jit
def _pc_epilogue_kernel(MEAN, PROD, MN_W, MX, XF, KV_XF, KV_POS, POS_DEV,
                        N: tl.constexpr, T: tl.constexpr, HID: tl.constexpr,
                        BLOCK: tl.constexpr, EPS: tl.constexpr,
                        KV_COPY: tl.constexpr):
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
    if t < N:
        tl.store(MX + t * HID + offs, y, mask=mask)


class PostCommitFused:
    """Descriptor plan for the fused post-projection epilogue (DSV41_POST_COMMIT_FUSED)."""

    BLOCK = 512
    NUM_WARPS = 4

    def __init__(self, mx, xf, hist, hcnt, kv_xf, kv_pos, pos_dev, mn_w, eps, T, HID, kv_copy=True):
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
            mean, prod, self.mn_w, self.mx, self.xf,
            self.kv_xf, self.kv_pos, self.pos_dev,
            N=n, T=self.T, HID=self.HID, BLOCK=self.BLOCK,
            EPS=self.eps, KV_COPY=self.kv_copy, num_warps=self.NUM_WARPS)

    def fused_eligible(self, prod, n):
        """DSV41_POST_CHAIN_FUSE: True when the fused CUDA post-RMS epilogue
        (proj_fp8.cu post_rms_epilogue_launch) accepts this input (fp32
        contiguous [n,5120], aligned as its float4/uint2 accesses require)."""
        if not self.kv_copy or self.HID != 5120 or not (1 <= int(n) <= 6):
            return False
        if not (isinstance(prod, torch.Tensor) and prod.dtype == torch.float32
                and prod.is_contiguous() and tuple(prod.shape) == (n, self.HID)):
            return False
        ptrs = (prod.data_ptr(), self.mn_w.data_ptr(), self.pos_dev.data_ptr(),
                self.mx.data_ptr(), self.xf.data_ptr(), self.kv_xf.data_ptr(),
                self.kv_pos.data_ptr())
        if ptrs[0] % 16 or ptrs[1] % 16 or any(p % 8 for p in ptrs[3:6]) \
                or ptrs[6] % 4 or ptrs[2] % 4:
            return False
        import proj_fp8 as _pf
        return getattr(_pf.load(), "post_rms_epilogue_launch", None) is not None

    def launch_fused(self, prod, n, stream):
        """DSV41_POST_CHAIN_FUSE: one CUDA kernel replacing
        `mx.square().mean(-1, keepdim=True)` and this plan's epilogue
        bit-exactly (ATen mean tree + rsqrt.approx.f32 + cvt.rn.bf16)."""
        import proj_fp8 as _pf
        rc = _pf.load().post_rms_epilogue_launch(
            prod.data_ptr(), self.mn_w.data_ptr(), self.pos_dev.data_ptr(),
            self.mx.data_ptr(), self.xf.data_ptr(), self.kv_xf.data_ptr(),
            self.kv_pos.data_ptr(), int(n), int(self.T), int(self.HID),
            float(self.eps), 1, int(stream))
        return rc == 0


class PreVerify:
    def __init__(self, spec_eg, eg_emb, n_layers, mw1, mw2, logits, n_rows, prep, pos_dev,
                 mw1_bf=None, mw2_bf=None):
        dev = logits.device
        self.spec_eg, self.eg_emb, self.n_layers, self.prep = spec_eg, eg_emb, n_layers, prep
        self.mw1, self.mw2, self.logits = mw1, mw2, logits
        # DSV41_SPEC_MARKOV_BF16: the checkpoint's bf16 markov weights for preverify_fused's bf16 kernel; the fp32
        # tensors above stay untouched for the fallback, audit and diagnostic paths.
        self.mw1_bf, self.mw2_bf = mw1_bf, mw2_bf
        self.pos_dev = pos_dev
        self.n_draft = n_rows - 1
        self.ngram = spec_eg.layout.max_ngram_size
        self.anchor = torch.zeros(1, dtype=torch.int64, device=dev)
        self.prefix = torch.zeros(max(self.ngram - 1, 1), dtype=torch.int64, device=dev)
        self.pin_prefix = torch.zeros(self.prefix.numel(), dtype=torch.int64, pin_memory=True)
        # DSV41_FAST_PIN_WRITES (default 1): write the pinned prefix through a cached numpy view
        # (same int64 words, no torch.as_tensor allocation / zero_ kernel).
        self._fast_pin = os.environ.get("DSV41_FAST_PIN_WRITES", "1") == "1"
        self._pin_prefix_np = None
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
        if self._fast_pin:
            pn = self._pin_prefix_np
            if pn is None:
                pn = self.pin_prefix.numpy()
                self._pin_prefix_np = pn
            pn[:] = 0
            n = len(hash_prefix)
            if n:
                pn[pn.shape[0] - n:] = hash_prefix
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
                 pinned=False, proj=None, postn=None, pos_src=None, proj_shard=None):
        # DSV41_PROJ_MMA_SHARD (proj.shard True, proj_shard=ProjShard): w_proj may be None
        # (no rank holds the full fp32 weight); the full [rows, 5120] fp32 output lives in
        # the TP-group symmetric proj_shard.local buffer and every rank still sees the
        # same widths/allocations as the full path.
        self._proj_sharded = bool(proj is not None and getattr(proj, "shard", False))
        if self._proj_sharded:
            if proj_shard is None:
                raise ValueError("PostVerify: sharded proj needs proj_shard")
            if (proj_shard.rows != rows or proj_shard.R_local != proj.R
                    or proj_shard.R_global != proj.R_global):
                raise ValueError("PostVerify: proj_shard shape (%d, %d, %d) != (%d, %d, %d)"
                                 % (proj_shard.rows, proj_shard.R_local, proj_shard.R_global,
                                    rows, proj.R, proj.R_global))
            _R_DIM = int(proj_shard.R_global)
            dev = proj_shard.device
            self._proj_sync_mode = (0 if os.environ.get("DSV41_PROJ_MMA_SHARD_SYNC", "flag") == "barrier"
                                    else 1)
        else:
            _R_DIM = int(w_proj.shape[0])
            dev = w_proj.device
            self._proj_sync_mode = 1
        self.proj_shard = proj_shard
        self.commit, self.drafts, self.writers, self.kv = commit, drafts, writers, kv_buffers
        self.w_proj, self.mn_w, self.eps, self.width = w_proj, mn_w, eps, width
        # DSV41_STATIC_PROJ_FP8 (e2e_decode.py; default on since 13.ar.635): proj is a proj_fp8.ProjFp8 whose n >= 2 product is
        # bit-identical to qd6[:n] @ w_proj.t(). n == 1 stays on cuBLAS. Fixed workspaces so the per-n graph
        # capture records their addresses.
        self.proj = proj
        self.proj_n1 = os.environ.get("DSV41_PROJ_FP8_N1", "0") == "1"
        self.proj_part = self.proj_out = None
        if proj is not None:
            self.proj_part = torch.empty((max((proj.splits(n) for n in range(2, rows + 1)), default=0) * rows,
                                          (proj.R if self._proj_sharded else w_proj.shape[0])),
                                         dtype=torch.float32, device=dev)
            self.proj_out = (proj_shard.local if self._proj_sharded
                             else torch.empty((rows, w_proj.shape[0]), dtype=torch.float32, device=dev))
        self.qd6 = qd6 if qd6 is not None else torch.empty(rows, 3 * _R_DIM, dtype=torch.float32, device=dev)
        self.sources = sources            # layer outputs 36..38, for the in-graph main_hidden
        # True: the verify graph's tail already filled qd6 (it is stale after a
        # same-state serial replay, so audits recompute it here instead).
        self.precomputed = qd6 is not None
        self.mx = torch.empty(rows, _R_DIM, dtype=torch.bfloat16, device=dev)
        self.xf = torch.empty_like(self.mx)
        self.pos = torch.zeros(rows, dtype=torch.int32, device=dev)
        # DSV41_POSTN_DEV (postn not None): the device state kernel writes [P, k] into the two int32
        # scalars the tables/commit kernels read and selects the matching per-n graph by a conditional
        # SWITCH node; the host pinned pin copy is skipped and the graphs are captured keep_graph=True.
        self.postn = postn
        self.keep_graph = postn is not None
        if postn is not None:
            self.pin_dev = postn.post_pin
            self.pos_dev = self.pin_dev[0:1]
            self.k_dev = self.pin_dev[1:2]
            self.pin = None
        else:
            # DSV41_PIN_ONE_COPY: pos_dev and k_dev are two halves of one 2-int32 device buffer, so
            # the post graph's two 4-byte pinned H2D copies become one 8-byte copy (same values at
            # the same addresses the tables/commit kernels read; one graph node less).
            self.pin_dev = torch.zeros(2, dtype=torch.int32, device=dev)
            self.pos_dev = self.pin_dev[0:1]
            self.k_dev = self.pin_dev[1:2]
            # DSV41_SPEC_EAGER_GRAPHS (pinned=True): position and k reach the graph through one pinned pair that
            # the graph copies to the device, instead of two host launches before every replay.
            self.pin = torch.zeros(2, dtype=torch.int32, pin_memory=True) if pinned else None
        # DSV41_POST_PIN_PRECOPY=1: the pinned [P, k] pair is copied to the device on the current stream
        # right before the post graph replay (outside the graph) instead of as the graph's first H2D
        # memcpy node. Same 8 bytes, same stream order (before all graph kernels), one less graph node
        # and no memcpy-node launch/join latency inside the graph.
        self._pin_precopy = (os.environ.get("DSV41_POST_PIN_PRECOPY", "0") == "1"
                             and self.pin is not None and not self.keep_graph)
        self.hist = torch.empty(256, _R_DIM, dtype=torch.bfloat16, device=dev)
        self.hcnt = torch.zeros(1, dtype=torch.int64, device=dev)
        self.graphs = {}
        # DSV41_POSTVERIFY_SIDE_STREAM (default off): the draft tables and the target commit do not read
        # the projection, so they ride a side stream under the 128 us main_x GEMM. The three prefix-KV
        # writers still wait for xf (the GEMM RMS) and for those tables. Same kernels, same values.
        self.side_stream = None
        self.side_on = os.environ.get("DSV41_POSTVERIFY_SIDE_STREAM", "0") == "1"
        if self.side_on:
            self.side_stream = torch.cuda.Stream(device=dev)
        # DSV41_POST_TABLES_SIDE=1: pin copies + draft tables + target commit ride a side stream
        # under the projection; the epilogue (which reads pos_dev and the tables) waits that side
        # stream before running. Same nodes/values, hidden under proj_split.
        self.tbl_stream = None
        self.tbl_side = os.environ.get("DSV41_POST_TABLES_SIDE", "0") == "1"
        if self.tbl_side and not self.side_on:
            self.tbl_stream = torch.cuda.Stream(device=dev)
        # DSV41_PV_WRITERS_PARALLEL=1: the three prefix-KV writers (each a 26-task module) run on
        # three side streams forked after the epilogue and joined after the last one. With the
        # writer kernels built at num_sms=26 (DSV41_DRAFT_KV_WRITER_SMS=26) the 78 CTAs fit on
        # 78 of the 132 SMs and really overlap; streams are created here, before graph capture.
        self._wr_par = os.environ.get("DSV41_PV_WRITERS_PARALLEL", "0") == "1"
        self.writer_streams = None
        if self._wr_par and self.writers:
            self.writer_streams = [torch.cuda.Stream(device=dev) for _ in self.writers]
        # (draft-head-next) DSV41_PV_WRITER_RESET_EARLY=1: queue the writer modules' per-step reset
        # fills at the start of the post-verify graph (on their own streams, under the projection/
        # tables) instead of between the epilogue and the writer kernel. Same reset calls, streams
        # and order before each writer launch; only the issue time moves -> bit-identical.
        self._wr_early = (os.environ.get("DSV41_PV_WRITER_RESET_EARLY", "0") == "1"
                          and self._wr_par and bool(self.writers))
        # DSV41_PV_WRITER_IN_TAIL=1 (implied by DSV41_DRAFT_ATTN0_PDL_FRONT=1): launch the fused prefix-KV
        # writer at the FRONT of the draft tail graph (DraftStageGraph.run's pre hook) instead of the end of
        # the post-verify graph.  Its reset stays in the post graph (queued on the tables side stream under
        # the projection); the post graph still fills kv.xf / kv.pos in place.  In the tail graph the writer
        # precedes draft attention 0 with a programmatic edge (the writer's PDL_TRIGGER=1 fires at its
        # start), so with DSV41_DRAFT_ATTN0_PDL_FRONT=1 the attention-0 front chain starts on the 54 SMs the
        # writer leaves free while it streams.
        self._wr_in_tail = ((os.environ.get("DSV41_PV_WRITER_IN_TAIL", "0") == "1"
                             or os.environ.get("DSV41_DRAFT_ATTN0_PDL_FRONT", "0") == "1")
                            and bool(self.writers) and getattr(self.writers, "fused", False)
                            and os.environ.get("DSV41_DEVICE_CHAIN_MERGE_DRAFT", "1") != "0"
                            and os.environ.get("DSV41_E2E_DRAFT", "1") != "0"
                            and os.environ.get("DSV41_DRAFT_GRAPH", "1") == "1"
                            and os.environ.get("DSV41_SPEC_EAGER_GRAPHS", "3") == "3"
                            and os.environ.get("DSV41_SPEC_EAGER3_EARLY_DRAFT", "1") != "0"
                            and os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1"
                            and bool(os.environ.get("DSV41_E2E_STEP_BARRIER"))
                            and os.environ.get("DSV41_SPEC_BATCH_ARGMAX", "0") == "1"
                            and os.environ.get("DSV41_DEVICE_CHAIN_AUDIT", "0") != "1"
                            and os.environ.get("DSV41_VERIFY_BRANCH_AUDIT", "-1") == "-1"
                            and os.environ.get("DSV41_E2E_DISABLE_EAGER3", "0") != "1"
                            and os.environ.get("DSV41_SPEC_HEAD_IN_POSTVERIFY", "0") == "0"
                            and os.environ.get("DSV41_SPEC_DEVICE_CHAIN", "1") != "0"
                            and os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1"
                            and os.environ.get("DSV41_DRAFT_PREP_KERNEL", "1") == "1"
                            and os.environ.get("DSV41_DRAFT_TABLES_GPU", "1") != "0"
                            and os.environ.get("DSV41_E2E_TFORCE", "0") == "0"
                            and os.environ.get("DSV41_E2E_DRAFT_CTL", "0") == "0"
                            and os.environ.get("DSV41_DRAFT_AUDIT", "0") != "1"
                            and os.environ.get("DSV41_DRAFT_KV_WRITER", "full") == "writer"
                            and os.environ.get("DSV41_SPEC_GPU_COMMIT", "0") == "1"
                            and os.environ.get("DSV41_SPEC_GPU_TABLES", "0") == "1"
                            and os.environ.get("DSV41_SPEC_INPUT_CACHE", "0") == "1"
                            and os.environ.get("DSV41_DRAFT_REFILL_MODE", "") == "incremental"
                            and os.environ.get("DSV41_PREFIX_KV_GRAPH", "1") != "0"
                            and os.environ.get("DSV41_VERIFY_PREP_GRAPH", "1") != "0"
                            and os.environ.get("DSV41_SPEC_ENGRAM_IMPL", "scalar") != "batched_mmap")
        if self._wr_in_tail and not self._wr_early:
            self._wr_early = True
        if self._wr_in_tail and self._wr_par and not self.writer_streams and self.writers:
            self.writer_streams = [torch.cuda.Stream(device=dev) for _ in self.writers]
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
                                           kv_copy=not self.side_on)
        # DSV41_POST_CHAIN_FUSE (default off): the fused CUDA post-RMS epilogue
        # replaces torch square+mean and the Triton _pc_epilogue_kernel with one
        # kernel, bit-exactly (same stream / no synchronization change; works with
        # the writer in the post graph or in the draft tail graph).
        self._chain_fuse = (os.environ.get("DSV41_POST_CHAIN_FUSE", "0") == "1"
                            and self.pc_plan is not None)
        # DSV41_FUSED_TABLES_COMMIT=1: one launch for the draft pos/window tables and the target commit
        # (target_commit_gpu.FusedTablesCommit: the same values, K = n - 1 read from n_vals[n]).
        self.fc_plan = None
        if (os.environ.get("DSV41_FUSED_TABLES_COMMIT", "0") == "1"
                and self.tables_plan is not None and self.commit is not None):
            from target_commit_gpu import FusedTablesCommit
            self.fc_plan = FusedTablesCommit(self.commit, self.tables_plan)
        # DSV41_POST_POS_FROM_VERIFY=1 (needs DSV41_FUSED_TABLES_COMMIT=1 and the verify tables on the device,
        # not TAIL_SINGLESTREAM): the post graph's P is positions[0], written for this block by the verify
        # tables (P + t) before the verify replay and not rewritten until the next block's tail graph (after
        # this post graph on the stream).  k is fixed per n (FusedTablesCommit's K = n - 1), so the graph's
        # 8-byte pinned H2D copy node is dropped with its ~6 us dependency gap before pv_tables.
        self._pos_from_verify = False
        if (os.environ.get("DSV41_POST_POS_FROM_VERIFY", "0") == "1"
                and os.environ.get("DSV41_TAIL_SINGLESTREAM", "0") != "1"
                and self.fc_plan is not None and self.pin is not None
                and isinstance(pos_src, torch.Tensor) and pos_src.dtype == torch.int32
                and pos_src.is_contiguous() and pos_src.numel() >= 1):
            self.pos_dev = pos_src[0:1]
            if self.pc_plan is not None:
                self.pc_plan.pos_dev = self.pos_dev
            self._pos_from_verify = True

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
            _fc = getattr(self, "fc_plan", None)
            if _fc is not None:
                _fc.launch(self.pos_dev, self.pos, n)
            else:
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

    def _project_rows(self, n, side_wait=None):
        """Accepted-row main_x: the cuBLAS large-K GEMM plus RMS in the eager path order."""
        dev = self.pos.device
        if self._proj_sharded:
            # DSV41_PROJ_MMA_SHARD: local [n, 640] MMA slice (same per-column arithmetic
            # and split order as the full-R launch) + push-combine into the symmetric
            # [rows, 5120] proj_out, ordered by the in-kernel release/acquire flag epoch
            # (sync_mode 1) or the symmetric hdl.barrier (sync_mode 0).  Every rank's
            # proj_out[:n] then holds all 5120 columns, bit-identical to baseline.
            self.proj.run_shard_push(self.qd6, n, self.proj_part, self.proj_out,
                                     self.proj_shard.peer_ptrs, self.proj_shard.epoch_ctr,
                                     int(self.proj_shard.rank), int(self.proj_shard.world),
                                     int(self.proj_shard.rows),
                                     torch.cuda.current_stream(dev).cuda_stream,
                                     self._proj_sync_mode,
                                     mc_va=getattr(self.proj_shard, "mc", 0),
                                     ctr_va=getattr(self.proj_shard, "ctr_va", None))
            if self._proj_sync_mode == 0:
                self.proj_shard.barrier()
            mx = self.proj_out[:n]
        elif self.proj is not None and (n >= 2 or getattr(self, "proj_n1", False)):
            # The fp8 split-K product in cuBLAS's accumulation order: the same fp32 bits as the GEMM above, which
            # the fused epilogue below (pc_plan) or the eager RMS then consumes.
            # DSV41_PROJ_FP8_N1=1 also uses it for n == 1: main_x feeds only the draft KV ring (proposals),
            # never the target verify; target outputs are unchanged, proposals may differ in the last bits
            # (acceptance must be A/B checked).
            self.proj.run(self.qd6, n, self.proj_part, self.proj_out,
                          torch.cuda.current_stream(dev).cuda_stream)
            mx = self.proj_out[:n]
        else:
            mx = self.qd6[:n] @ self.w_proj.t()
        if self.pc_plan is not None:
            if self._chain_fuse and self.pc_plan.fused_eligible(mx, n):
                cur = torch.cuda.current_stream(dev)
                if side_wait is not None:
                    side_wait()
                if self.pc_plan.launch_fused(mx, n, cur.cuda_stream):
                    return
            mean = mx.square().mean(-1, keepdim=True)
            if side_wait is not None:
                side_wait()
            self.pc_plan.launch(mx, mean, n)
            return
        if side_wait is not None:
            side_wait()
        mx = (mx * torch.rsqrt(mx.square().mean(-1, keepdim=True) + self.eps) * self.mn_w).bfloat16()
        self.mx[:n].copy_(mx)
        self.xf[:n].copy_(self.mx[:n])
        self.xf[n:].copy_(self.mx[n - 1:n])
        self.hist.index_copy_(0, (self.hcnt + torch.arange(n, device=dev)) % self.hist.shape[0], self.mx[:n])
        self.hcnt += n

    def _writer_resets_early(self):
        if not getattr(self, "_wr_early", False) or not self.writer_streams:
            return
        cur = torch.cuda.current_stream(self.pos.device)
        for w, s in zip(self.writers, self.writer_streams):
            s.wait_stream(cur)
            with torch.cuda.stream(s):
                w.sk.reset_state_mode(torch.cuda.current_stream(self.pos.device).cuda_stream, 0)

    def _writer_resets_on(self, stream):
        for w in self.writers:
            w.sk.reset_state_mode(stream, 0)

    def launch_writer_in_tail(self, bind_only=False):
        """DSV41_PV_WRITER_IN_TAIL: the writers launched at the front of the draft tail graph.
        pdl=True lets the following draft attention launch programmatically (the writer's
        -DSTATIC_PDL_TRIGGER=1 raises griddepcontrol.launch_dependents at its start).
        bind_only=True only binds the writer's x / positions pointers (host-only) so the
        captures bake the stable kv.xf / kv.pos addresses without executing the kernel."""
        for w in self.writers:
            if bind_only:
                w.bind(self.kv.xf, self.kv.pos)
            else:
                w.run(self.kv.xf, self.kv.pos, pdl=True)

    def _run_writers(self):
        dev = self.pos.device
        if not (self.pc_plan is not None and self.pc_plan.kv_copy):
            self.kv.xf.copy_(self.xf)
            self.kv.pos.copy_(self.pos)
        if getattr(self, "_wr_in_tail", False):
            # the writer kernel is launched in the tail graph; the post graph keeps only the kv copies
            # above and the writer reset's completion (queued on the tables side stream below).
            if self.tbl_stream is None and not self.side_on:
                self._writer_resets_on(torch.cuda.current_stream(dev).cuda_stream)
            return
        if self._wr_par and self.writer_streams is not None:
            cur = torch.cuda.current_stream(dev)
            _early = bool(getattr(self, "_wr_early", False))
            for w, s in zip(self.writers, self.writer_streams):
                s.wait_stream(cur)
                with torch.cuda.stream(s):
                    if not _early:
                        w.sk.reset_state_mode(torch.cuda.current_stream(dev).cuda_stream, 0)
                    w.run(self.kv.xf, self.kv.pos)
            for s in self.writer_streams:
                cur.wait_stream(s)
            return
        stream = torch.cuda.current_stream(dev).cuda_stream
        for w in self.writers:
            w.sk.reset_state_mode(stream, 0)
            w.run(self.kv.xf, self.kv.pos)

    def _launch(self, n):
        dev = self.pos.device
        _wat = bool(getattr(self, "_wr_in_tail", False))
        if not _wat:
            self._writer_resets_early()
        if self.tbl_stream is not None:
            # pin copies + tables + commit on the side stream under the projection; the epilogue
            # waits it before reading pos_dev / the tables. Same values, same graph nodes.
            cur = torch.cuda.current_stream(dev)
            side = self.tbl_stream
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                if self.pin is not None and not self._pin_precopy and not self._pos_from_verify:
                    self.pin_dev.copy_(self.pin, non_blocking=True)
                self._fill_tables_commit(n)
                if _wat:
                    self._writer_resets_on(side.cuda_stream)
            if not self.precomputed:
                self._fill_qd6()
            self._project_rows(n, side_wait=lambda: cur.wait_stream(side))
            self._run_writers()
            return
        if not self.side_on:
            if self.pin is not None and not self._pin_precopy and not self._pos_from_verify:
                self.pin_dev.copy_(self.pin, non_blocking=True)
            if not self.precomputed:
                self._fill_qd6()
            self._project_rows(n)
            self._fill_tables_commit(n)
            self._run_writers()
            return
        # Side stream: pin pair -> tables -> commit, under the projection on the default stream.
        cur = torch.cuda.current_stream(dev)
        side = self.side_stream
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            if self.pin is not None and not self._pin_precopy and not self._pos_from_verify:
                self.pin_dev.copy_(self.pin, non_blocking=True)
            self._fill_tables_commit(n)
            if _wat:
                self._writer_resets_on(side.cuda_stream)
        if not self.precomputed:
            self._fill_qd6()
        self._project_rows(n)
        cur.wait_stream(side)
        self._run_writers()

    def _pin_copy_host(self):
        """DSV41_POST_PIN_PRECOPY=1: copy the pinned [P, k] pair to pos_dev/k_dev on the current
        stream before the post graph's eager launches or replay. Same values and ordering (before
        every graph kernel) as the graph's former first H2D memcpy node."""
        if (not getattr(self, "_pin_precopy", False) or self.pin is None
                or getattr(self, "_pos_from_verify", False)):
            return
        try:
            from target_commit_gpu import h2d_async
            _st = torch.cuda.current_stream(self.pos.device).cuda_stream
            if h2d_async(self.pin_dev.data_ptr(), self.pin.data_ptr(),
                         self.pin.numel() * self.pin.element_size(), _st):
                return
        except Exception:
            pass
        self.pin_dev.copy_(self.pin, non_blocking=True)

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
            if self._pin_precopy:
                self._pin_copy_host()
            self._launch(n)               # this block's real work, and the capture warm-up
            torch.cuda.synchronize(self.pos.device)
            graph = torch.cuda.CUDAGraph(keep_graph=True) if self.keep_graph else torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._launch(n)
            self.graphs[n] = graph
            return True
        if self._pin_precopy:
            self._pin_copy_host()
        graph.replay()
        return False
