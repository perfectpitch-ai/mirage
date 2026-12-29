"""First draft-graph experiment: capture the same six stage launches.
All six module reset lists are still fully reset before any publication, followed
by an explicit rank rendezvous. A captured graph simply removes stage-by-stage
host submissions/synchronization; no precision or producer/consumer math changes.
"""
from pathlib import Path
import os
import torch
import torch.distributed as dist

# DSV41_EARLY_DRAFT_TRIM (default off): lowered host cost of the per-block draft head / pre-verify inputs.
# The cached numpy views alias the same pinned buffers (so values and graph replays are unchanged), the
# four stage ints and the pre-verify hash prefix share one pinned/device staging buffer (one H2D copy),
# and the env lookups of this hot path are read once. With the flag unset every path below is the old one.
_EARLY_DRAFT_TRIM = os.environ.get("DSV41_EARLY_DRAFT_TRIM", "1") == "1"
_DH_SIDE_COPY_ENV = os.environ.get("DSV41_DRAFT_HEAD_SIDE_COPY", "1") == "1"
_DH_FUSED_ENV = os.environ.get("DSV41_DRAFT_HEAD_FUSED", "1") == "1"
# DSV41_DRAFT_HEAD_PREP_FUSED (default off): the DraftHead graph's _dh_tables_kernel and _prep as one launch
# (draft_prep_kernel._dh_prep_kernel, grid na+1+T). Same values, same inputs, one fewer graph node.
_DH_PREP_FUSED_ENV = os.environ.get("DSV41_DRAFT_HEAD_PREP_FUSED", "1") == "1"
_VERIFY_GPU_EVENTS_ENV = os.environ.get("DSV41_VERIFY_GPU_EVENTS", "0") == "1"
# DSV41_MERGE_RESET_TAIL (e2e_decode.py; default ON): keep the tail graph's raw cudaGraph_t so the combined
# tail+reset graph's node count can be asserted against tail + reset (graph-node identity, no extra nodes).
_MERGE_TAIL_ENV = os.environ.get("DSV41_MERGE_RESET_TAIL", "1") == "1"
# DSV41_PDL_WRITER_STAGE0=1 (default ON): keep draft stage 0's PDL attribute on the writer -> stage0
# edge captured in tail_graph_w / the combined tail_reset graph (the default forces att0.pdl=False so
# the graph edge is full completion). With the flag on, the writer kernel (built with PDL_TRIGGER=1)
# triggers its launch_dependents at entry and stage 0 may launch its CTAs on the writer's free SMs
# (54 of 148 busy) and run its pre-wait-safe task preludes before griddepcontrol.wait; every task that
# reads the writer's window_cache is non-safe (sparse_attn / kv_post etc.) and still waits
# griddepcontrol.wait for the writer grid to finish. Only the edge type changes; node set/arithmetic
# identical. PDL_WRITER_STAGE0_LOG=1 prints the capture decision.
_PDL_WRITER_STAGE0 = os.environ.get("DSV41_PDL_WRITER_STAGE0", "1") == "1"


class DraftStageGraph:
    def __init__(self,atts,moes,device):
        self.atts,self.moes,self.device=atts,moes,device
        self.x=torch.empty_like(atts[0].w['x'])
        self.R=torch.empty_like(atts[0].w['streams']).view(atts[0].T,4,5120)
        self.graph=None
        # DSV41_SPEC_EAGER_GRAPHS=2: reset() is captured as the graph's first nodes, so a replay does not
        # run it on the host first (the first, warm-up launch still does).
        self.graph_reset=False
        self.reset_owner=atts[0]
        # Full mode0 includes all exchange generations, unlike unsafe mode2.
        blob=b''.join(m.sk.reset_export(0) for m in [*atts,*moes])
        self.reset_owner.sk.reset_share(blob)
        # DSV41_FAST_RESET_FILL (default on since 13.ar.611; 0 restores the single reset_fire kernel):
        # the same entries and words, chunked over the grid.
        self._reset_plan=None
        if os.environ.get("DSV41_FAST_RESET_FILL","1")=="1":
            from target_commit_gpu import ResetFillPlan
            self._reset_plan=ResetFillPlan(blob,device)
        self.reset_rendezvous=torch.zeros(1,dtype=torch.int32,device=device)
        # DSV41_MERGE_RESET_TAIL (default off, e2e_decode.py): the tail callable of the last tail capture and
        # the optional combined tail+reset graph captured once the steady reset body exists. When tail_reset_graph
        # is set, run() replays it in place of tail_graph and records that the reset was already part of the replay.
        self._tail_fn=None
        self.tail_reset_graph=None
        self._tail_reset_replayed=False
        self._ts_writers=None
        torch.cuda.synchronize(device)

    def reset(self):
        self.reset_fill()
        self.reset_drain()

    def reset_fill(self):
        """The reset fill of every stage module, on the current stream."""
        if self._reset_plan is not None:
            self._reset_plan.launch()
        else:
            self.reset_owner.sk.reset_fire(torch.cuda.current_stream(self.device).cuda_stream)

    def reset_drain(self):
        """Every rank's reset fill has landed before any rank continues on its stream."""
        # Conservative first experiment. Device collective can replace this pair
        # only after independent long gate proves exactness.
        if os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1":
            # Reset fill completes before this rank contributes. Completion of
            # the allreduce onthecurrentstreammeansallranksresetbeforereplay.
            if os.environ.get("DSV41_P2P_BARRIER", "1") == "1" and dist.is_initialized():
                from target_commit_gpu import get_p2p_barrier
                get_p2p_barrier(dist.group.WORLD, self.device).barrier(1)
            elif dist.is_initialized():
                dist.all_reduce(self.reset_rendezvous,op=dist.ReduceOp.SUM)
            else:
                torch.cuda.current_stream(self.device).synchronize()
        else:
            torch.cuda.synchronize(self.device)
            if dist.is_initialized():dist.barrier()

    def _launch(self):
        stream=torch.cuda.current_stream(self.device).cuda_stream
        x,R=self.x,self.R
        for attn,moe in zip(self.atts,self.moes):
            attn.run(x,attn.w['positions'],R)
            x=attn.w['x_out'];R=attn.w['streams_out'].view(attn.T,4,5120)
            moe.run(x,R)
            x=moe.w['x_out'];R=moe.w['streams_out'].view(moe.T,4,5120)
        return self.moes[-1].w['logits']

    def run(self,x,R,prepared=False,tail=None,head=None,after_tail=None,reset_queued=False,wait=True,
            writers_overlap=None, tail_struct=False, pin_dt_copy=None, pre_tail_graph=None,
            rows_copy=None):
        # DSV41_DRAFT_TAIL_STRUCT (default off): replay the DraftHead graph on a side stream concurrently
        # with the post-verify graph and capture the prefix-KV writer launch as the first node of a second
        # draft-tail graph (tail_graph_w), so the steady block has no raw writer launch and no writer
        # events. The first (block-0) tail_graph stays writer-free; tail_graph_w is captured once at block 0
        # (capture-only, nothing executed) and replayed from the first post-verify early draft on.
        # DSV41_POST_FIXED_OPT: pre_tail_graph is an optional host fixup graph (n <= 3 post corrections) replayed
        # on the main stream after the post graph and before the draft tail graph, so the tail (writer +
        # stages) waits the fixed output bits; with tail_struct it is queued before the head completion
        # wait so the head graph on its side stream overlaps the fixup.
        # pin_dt_copy=(pinned_tensor, dt_tensor) queues the 40 B draft-id D2H copy on a side stream behind
        # the tail graph event (DSV41_PIN_DT_OUT_OF_GRAPH) instead of capturing it inside the graph.
        # rows_copy=(pinned_rows, rows_dev) queues the scorer's 4 B T_ACTIVE D2H copy on the same side stream
        # behind the same tail event (DSV41_ADAPT_PIN_ROWS_SIDE), ordered by the same completion event.
        # wait=False (DSV41_SPEC_EAGER3_EARLY_DRAFT): queue the head/tail and after_tail but do not
        # synchronize here; wait_draft() later waits for the draft graph alone (the same event).
        # reset_queued (DSV41_SPEC_EAGER_GRAPHS=3): the caller already put this block's reset fill and its
        # rendezvous on the stream, so they are not repeated here (the capture launches still reset)
        # (13.ar.465) prepared=True: the caller already filled x/R
        # DSV41_SPEC_EAGER_GRAPHS: head is the device work the host path does before this call (the stages'
        # tables, the draft input kernel, the pre-verify inputs). It is captured as a graph of its own and
        # replayed first, so the order on the stream is the host path's: head, reset, stage launches. It is
        # NOT put in front of the stages inside their graph: measured, the draft logits are then all NaN
        # although every input the head writes is bit-equal to the host path's (DSV41_SPEC_EAGER_GRAPHS).
        self._rows_side_copy = False
        _hobj = getattr(head, "__self__", None) if head is not None else None
        if _EARLY_DRAFT_TRIM:
            _dh_side = (_DH_SIDE_COPY_ENV and _DH_FUSED_ENV
                        and _hobj is not None and hasattr(_hobj, "side_copy"))
        else:
            _dh_side = (os.environ.get("DSV41_DRAFT_HEAD_SIDE_COPY", "1") == "1"
                        and os.environ.get("DSV41_DRAFT_HEAD_FUSED", "1") == "1"
                        and _hobj is not None and hasattr(_hobj, "side_copy"))
        if not prepared:
            self.x.copy_(x);self.R.view_as(R).copy_(R)
        _tail_was_none = getattr(self,"tail_graph",None) is None
        _ts_post = getattr(writers_overlap, "__self__", None) if writers_overlap is not None else None
        _ts_valid = bool(tail_struct and writers_overlap is not None and head is not None and tail is not None
                         and not getattr(self,"_tail_struct_failed",False)
                         and _ts_post is not None and hasattr(_ts_post,"prime_writers")
                         and getattr(_ts_post,"writer_reset_early",False) and getattr(_ts_post,"side_on",False))
        if _ts_valid and not _tail_was_none and getattr(self,"tail_graph_w",None) is None:
            _ts_valid = False                            # capture failed at block 0: keep the old path
        if _ts_valid:
            # kept for the DSV41_MERGE_RESET_TAIL composition: the combined tail+reset graph capture in
            # e2e_decode._eager3_target_reset replays this callback first (writer -> stages -> tail -> reset).
            self._ts_writers = writers_overlap
        _pre_tail_done = False
        if pre_tail_graph is not None and not _ts_valid:
            # Non-tail_struct fallback (head/writer run serially on the main/wo streams): run the fixup
            # before the head graph and before the writer pre-event so the writers see the fixed kv.xf/pos.
            pre_tail_graph.replay()
            _pre_tail_done = True
        if head is not None:
            if getattr(self,"head_graph",None) is None:
                from dsv41_static_layer import set_launch_stream
                set_launch_stream();head();torch.cuda.synchronize(self.device)
                self.head_graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.head_graph):
                    set_launch_stream();head()
                torch.cuda.synchronize(self.device)
            if _ts_valid:
                # DSV41_DRAFT_TAIL_STRUCT: the head graph runs on its own stream, ordered only behind
                # the head-input H2D copy, concurrently with the post-verify graph (whose output it does
                # not read: the head writes the draft stages' tables/inputs and pre.prep.pos/anchor/plen;
                # post writes the target commit, its own pos and the writer stand-ins). The main stream
                # waits the head completion event before the draft tail graph.
                _cur = torch.cuda.current_stream(self.device)
                if getattr(self,"_hs_stream",None) is None:
                    self._hs_stream = torch.cuda.Stream(device=self.device)
                    self._head_done = torch.cuda.Event()
                if _dh_side:
                    _sev = _hobj.side_copy()
                    self._hs_stream.wait_event(_sev)
                else:
                    _sev0 = torch.cuda.Event()
                    _sev0.record(_cur)
                    self._hs_stream.wait_event(_sev0)
                with torch.cuda.stream(self._hs_stream):
                    self.head_graph.replay()
                    self._head_done.record(self._hs_stream)
                if pre_tail_graph is not None:
                    pre_tail_graph.replay()
                    _pre_tail_done = True
                _cur.wait_event(self._head_done)
            elif _dh_side:
                _sev = _hobj.side_copy()
                torch.cuda.current_stream(self.device).wait_event(_sev)
            if writers_overlap is not None and not _ts_valid:
                # DSV41_POST_WRITERS_OVERLAP_HEAD: the post-verify graph no longer launches the prefix-KV writers
                # (PostVerify._run_writers returned after its kv copies). Run them here on a dedicated stream
                # concurrently with the draft-head graph. The pre-event is recorded on the current stream after
                # everything already queued there (the post-verify graph's kv.xf/kv.pos writes and early writer
                # reset) and before the head graph replay, so the writer starts once the post graph ends while the
                # head graph runs. The current stream waits the writer's completion event before the tail graph,
                # so window_cache and the writer state are ordered exactly as when the writers were in post.
                _cur=torch.cuda.current_stream(self.device)
                if getattr(self,"_wo_stream",None) is None:
                    self._wo_stream=torch.cuda.Stream(device=self.device)
                    self._wo_pre=torch.cuda.Event()
                    self._wo_done=torch.cuda.Event()
                self._wo_pre.record(_cur)
                self.head_graph.replay()
                self._wo_stream.wait_event(self._wo_pre)
                with torch.cuda.stream(self._wo_stream):
                    writers_overlap()
                    self._wo_done.record(self._wo_stream)
                _cur.wait_event(self._wo_done)
            elif not _ts_valid:
                self.head_graph.replay()
            head=None
        elif writers_overlap is not None:
            raise RuntimeError("DSV41_POST_WRITERS_OVERLAP_HEAD: writers_overlap requires the head graph replay")
        _first=(tail is None and self.graph is None) or (tail is not None and getattr(self,"tail_graph",None) is None)
        if (not self.graph_reset or _first) and not reset_queued:
            self.reset()
        if self.graph is None:
            # Real warm launch before capture must obey same reset protocol.
            from dsv41_static_layer import set_launch_stream
            set_launch_stream();self._launch();torch.cuda.synchronize(self.device)
            self.reset()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                set_launch_stream()
                if self.graph_reset:self.reset()
                self._launch()
            torch.cuda.synchronize(self.device)
            self.reset()
        _ev = _VERIFY_GPU_EVENTS_ENV if _EARLY_DRAFT_TRIM else os.environ.get("DSV41_VERIFY_GPU_EVENTS", "0") == "1"
        if _ev and not hasattr(self, "_ev"):
            import time
            self._ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True),
                        open("/tmp/draft_events_rank%s.jsonl" % os.environ.get("LOCAL_RANK", "0"), "a"))
        if _ev:
            self._ev[0].record()
        # tail: extra device work that depends only on the draft logits (the
        # pre-verify graph). It is captured after the six stage launches, so the
        # host does not synchronize between the draft and that work.
        if tail is not None:
            self._tail_fn=tail
            if getattr(self,"tail_graph",None) is None:
                from dsv41_static_layer import set_launch_stream
                set_launch_stream();self._launch();tail();torch.cuda.synchronize(self.device)
                self.reset()
                self.tail_graph=torch.cuda.CUDAGraph(keep_graph=_MERGE_TAIL_ENV)
                with torch.cuda.graph(self.tail_graph):
                    set_launch_stream()
                    if self.graph_reset:self.reset()
                    self._launch();tail()
                torch.cuda.synchronize(self.device)
                if _ts_valid and getattr(self,"tail_graph_w",None) is None:
                    # Capture only (nothing runs): the prefix-KV writer launch first, then the six draft
                    # stages and the pre-verify tail. Stage 0 is launched without the programmatic
                    # dependency attribute so the graph edge writer -> stage 0 is full completion (the
                    # writer's window_cache rows must be visible before attention reads them); the
                    # remaining stage edges keep their programmatic PDL attributes. The writer's x /
                    # positions pointers are bound before capture so nothing rebinds inside capture.
                    try:
                        _ts_post.prime_writers()
                        from dsv41_static_layer import set_launch_stream as _sls_ts
                        _att0 = self.atts[0]
                        _pdl0 = getattr(_att0,"pdl",None)
                        _tw = torch.cuda.CUDAGraph(keep_graph=_MERGE_TAIL_ENV)
                        _wo_s0 = os.environ.get("DSV41_DRAFT_WRITER_OVERLAP_STAGE0", "1") not in ("", "0")
                        _keep_pdl0 = bool(_PDL_WRITER_STAGE0 and (_wo_s0 or getattr(_att0, "pdl", False)))
                        if _pdl0 is not None and bool(_pdl0) != _keep_pdl0:
                            _att0.pdl = _keep_pdl0
                        try:
                            with torch.cuda.graph(_tw):
                                _sls_ts()
                                if self.graph_reset:self.reset()
                                writers_overlap()
                                self._launch()
                                tail()
                        finally:
                            if _pdl0 is not None:
                                _att0.pdl = _pdl0
                        torch.cuda.synchronize(self.device)
                        self.tail_graph_w = _tw
                        if os.environ.get("DSV41_PDL_WRITER_STAGE0_LOG", "0") == "1":
                            print("[pdl-writer-stage0] on=%d (att0.pdl was %r, kept=%s)"
                                  % (int(_PDL_WRITER_STAGE0), _pdl0, _keep_pdl0), flush=True)
                    except Exception as _e:                 # noqa: BLE001 (fall back to the old writer path)
                        self._tail_struct_failed = True
                        if not getattr(self,"_tail_struct_err_logged",False):
                            self._tail_struct_err_logged = True
                            print("[draft-tail-struct] writer-in-tail capture failed, keeping the side-stream "
                                  "writer path: %r" % (_e,), flush=True)
                self.reset()
            # DSV41_MERGE_RESET_TAIL / DSV41_DRAFT_TAIL_STRUCT composition:
            # - tail_reset_graph (merge_reset_tail) contains the draft tail (prefixed by the writer node when
            #   tail_struct is active) followed by the steady reset body; preferred whenever it exists.
            # - tail_graph_w (tail_struct) is the writer + draft tail graph, used before the combined graph is
            #   captured or if the combined capture fell back.
            # - tail_graph is the plain draft tail graph.
            # _tail_reset_replayed tells _eager3_target_reset that the reset body was already in the replay.
            if pre_tail_graph is not None and not _pre_tail_done:
                pre_tail_graph.replay()
                _pre_tail_done = True
            _use_tail_w = bool(_ts_valid and not _tail_was_none and getattr(self,"tail_graph_w",None) is not None)
            _mg=getattr(self,"tail_reset_graph",None)
            if _mg is not None:
                _mg.replay()
                self._tail_reset_replayed=True
            elif _use_tail_w:
                self.tail_graph_w.replay()
                self._tail_reset_replayed=False
            else:
                self.tail_graph.replay()
                self._tail_reset_replayed=False
            if ((pin_dt_copy is not None or rows_copy is not None)
                    and getattr(self,"_pin_dt_out_stream",None) is None):
                self._pin_dt_out_stream = torch.cuda.Stream(device=self.device)
                self._pin_dt_out_done = torch.cuda.Event()
            if after_tail is None:
                if wait:
                    torch.cuda.synchronize(self.device)
            else:
                # DSV41_SPEC_EAGER_GRAPHS=3: the step barrier's stand-in, then the next step's generation bump
                # and step reset (with its rank rendezvous) go on the stream right behind the draft graph,
                # before the host waits; the wait is for the draft graph alone (an event recorded in front of
                # them), so they run under the host's bookkeeping instead of after it
                if getattr(self,"_e3_ev",None) is None:
                    self._e3_ev=torch.cuda.Event()
                self._e3_ev.record(torch.cuda.current_stream(self.device))
                if pin_dt_copy is not None or rows_copy is not None:
                    self._pin_dt_out_stream.wait_event(self._e3_ev)
                    with torch.cuda.stream(self._pin_dt_out_stream):
                        if pin_dt_copy is not None:
                            _pin_t, _dt_t = pin_dt_copy
                            _pin_t.copy_(_dt_t, non_blocking=True)
                        if rows_copy is not None:
                            _rows_p, _rows_d = rows_copy
                            _rows_p.copy_(_rows_d, non_blocking=True)
                            self._rows_side_copy = True
                    self._pin_dt_out_done.record(self._pin_dt_out_stream)
                after_tail()
                if wait:
                    self._e3_ev.synchronize()
            if _ev:
                self._ev[1].record(); self._ev[1].synchronize()
                self._ev[2].write('{"replay_ms": %.3f}\n' % self._ev[0].elapsed_time(self._ev[1])); self._ev[2].flush()
            return self.moes[-1].w['logits']
        self.graph.replay();torch.cuda.synchronize(self.device)
        if _ev:
            self._ev[1].record(); self._ev[1].synchronize()
            self._ev[2].write('{"replay_ms": %.3f}\n' % self._ev[0].elapsed_time(self._ev[1])); self._ev[2].flush()
        return self.moes[-1].w['logits']

    def wait_draft(self):
        """DSV41_SPEC_EAGER3_EARLY_DRAFT: the wait run() skipped (wait=False). Draft graph alone."""
        ev = getattr(self, "_e3_ev", None)
        if ev is not None:
            ev.synchronize()


class DraftHead:
    """DSV41_SPEC_EAGER_GRAPHS: the device work in front of the draft stage launches, as one graph of its own.

    The same values the host path writes, in the same places: the draft rows' positions, the three stages'
    positions / window_loc / window_rows / draft_rows / draft_history_len, the draft input kernel (it reads
    the ids buffer), and the pre-verify graph's inputs (position, anchor token, hash prefix, prefix length).
    The host writes one pinned int64 row per block -- [P, anchor, hash-prefix length, history length] --
    and (PreVerify.set_inputs_host) the pinned hash prefix; the graph copies both to the device first.
    Everything after those copies is the host path's arithmetic on integers, so the values are the same.

    P is the last processed position: the draft rows sit at P+1 .. P+T, the window lists the ring rows of
    P .. P-127, and the verify rows of the block at P+1 on. The class writes what the host path writes;
    DraftStageGraph.run replays it as its own graph ahead of the draft graph (see there why not inside).
    """
    NOISE = 128799

    def __init__(self, prep_kernel, atts, T, w_tab, pre, dev):
        self.pk, self.atts, self.pre, self.prep = prep_kernel, list(atts), pre, pre.prep
        self.T, self.W = int(T), int(w_tab)
        self.pin = torch.zeros(4, dtype=torch.int64, pin_memory=True)
        self.stage = torch.zeros_like(self.pin, device=dev)
        self._pin_np = None
        self._comb_pin = None
        self._comb_dev = None
        if _EARLY_DRAFT_TRIM:
            # One pinned / device staging buffer holds the four stage ints followed by the pre-verify hash
            # prefix. The slices keep the exact shapes, dtypes and addresses the graphs use; one H2D copy
            # replaces the two of side_copy. PreVerifyFused resolves pre.prefix at launch time, so rebinding
            # these views before any capture is value- and address-stable for the captured graphs.
            _np = self.pre.prefix.numel()
            self._comb_pin = torch.zeros(4 + _np, dtype=torch.int64, pin_memory=True)
            self._comb_dev = torch.zeros(4 + _np, dtype=torch.int64, device=dev)
            self.pin = self._comb_pin[:4]
            self.stage = self._comb_dev[:4]
            self.pre.pin_prefix = self._comb_pin[4:]
            self.pre.prefix = self._comb_dev[4:]
            self.pre._pin_prefix_np = self.pre.pin_prefix.numpy()
            self._pin_np = self.pin.numpy()
        self.pos = torch.zeros(self.T, dtype=torch.int32, device=dev)
        self.one_T = torch.arange(1, self.T + 1, dtype=torch.int64, device=dev)
        self.hist = torch.arange(self.W, dtype=torch.int64, device=dev)
        self.dloc = torch.arange(self.W, self.W + self.T, dtype=torch.int32, device=dev)
        self.drows = torch.arange(self.W, self.W + 5, dtype=torch.int32, device=dev).expand(self.T, -1)
        self.pre.pin_dt = torch.zeros(self.pre.n_draft, dtype=torch.int64, pin_memory=True)

    def set_host(self, P, anchor, hash_prefix, history_len):
        """Host only. The previous draft graph has completed (its replay is followed by a synchronize)."""
        _pn = self._pin_np
        if _pn is not None:
            _pn[0] = int(P)
            _pn[1] = int(anchor)
            _pn[2] = len(hash_prefix)
            _pn[3] = int(history_len)
        else:
            self.pin[0] = int(P)
            self.pin[1] = int(anchor)
            self.pin[2] = len(hash_prefix)
            self.pin[3] = int(history_len)
        self.pre.set_inputs_host(anchor, hash_prefix)

    def side_copy(self):
        """DSV41_DRAFT_HEAD_SIDE_COPY: queue the two small pinned H2D copies on a side stream and
        return the event recorded behind them; the caller's stream waits it before replaying the head."""
        dev = self.stage.device
        st = getattr(self, "_side_stream", None)
        if st is None:
            st = torch.cuda.Stream(device=dev)
            self._side_stream = st
            self._side_ev = torch.cuda.Event()
        if self._comb_dev is not None:
            # DSV41_EARLY_DRAFT_TRIM: stage + prefix in one copy; the same ordering (both copies complete
            # before the event, and the caller's stream waits the event before the head graph replay).
            with torch.cuda.stream(st):
                self._comb_dev.copy_(self._comb_pin, non_blocking=True)
            self._side_ev.record(st)
            return self._side_ev
        with torch.cuda.stream(st):
            self.stage.copy_(self.pin, non_blocking=True)
            self.pre.prefix.copy_(self.pre.pin_prefix, non_blocking=True)
        self._side_ev.record(st)
        return self._side_ev

    def launch(self):
        if (_DH_FUSED_ENV if _EARLY_DRAFT_TRIM else os.environ.get("DSV41_DRAFT_HEAD_FUSED", "1") == "1"):
            if getattr(self, "_dh_plan", None) is None:
                from target_commit_gpu import DraftHeadTables
                self._dh_plan = DraftHeadTables(self.stage, self.pos, self.atts, self.pk.ids,
                                                self.prep.pos, self.pre.anchor, self.pre.plen,
                                                self.T, self.W, self.NOISE)
            _side_copy = _DH_SIDE_COPY_ENV if _EARLY_DRAFT_TRIM else os.environ.get("DSV41_DRAFT_HEAD_SIDE_COPY", "1") == "1"
            if not _side_copy:
                self.stage.copy_(self.pin, non_blocking=True)
            if _DH_PREP_FUSED_ENV:
                # DSV41_DRAFT_HEAD_PREP_FUSED: the table/ids/prep-input kernel and the draft input norm as
                # one launch (grid na+1+T); the prep programs take the anchor from STAGE, not from the ids
                # buffer program 0 writes, so the single grid has no cross-program dependency.
                if getattr(self, "_dhp_plan", None) is None:
                    from draft_prep_kernel import DraftHeadPrepFusedPlan
                    self._dhp_plan = DraftHeadPrepFusedPlan(self._dh_plan, self.pk)
                self._dhp_plan.launch()
            else:
                self._dh_plan.launch()
                self.pk.launch()
            if not _side_copy:
                self.pre.prefix.copy_(self.pre.pin_prefix, non_blocking=True)
            return
        T, W = self.T, self.W
        self.stage.copy_(self.pin, non_blocking=True)
        P = self.stage[0:1]
        # _pos = torch.arange(P + 1, P + 1 + T, dtype=int32)
        self.pos.copy_(P + self.one_T)
        one_history = ((P - self.hist) % W).to(torch.int32)
        for a in self.atts:
            a.w["positions"].copy_(self.pos)
            a.w["window_loc"][:T].copy_(self.dloc)
            a.w["window_rows"][:T].copy_(one_history)
            a.w["draft_rows"].copy_(self.drows)
            a.w["draft_history_len"].copy_(self.stage[3])
        # the draft input: ids = [anchor, NOISE * (T-1)]; the kernel writes the graph's x and R
        self.pk.ids.fill_(self.NOISE)
        self.pk.ids[0:1].copy_(self.stage[1:2])
        self.pk.launch()
        # the pre-verify inputs (_device_chain_prepare / PreVerify.set_inputs)
        self.prep.pos.copy_(P + 1)
        self.pre.anchor.copy_(self.stage[1:2])
        self.pre.prefix.copy_(self.pre.pin_prefix, non_blocking=True)
        self.pre.plen.copy_(self.stage[2:3])
