"""First draft-graph experiment: capture the same six stage launches.
All six module reset lists are still fully reset before any publication, followed
by an explicit rank rendezvous. A captured graph simply removes stage-by-stage
host submissions/synchronization; no precision or producer/consumer math changes.
"""
from pathlib import Path
import os
import torch
import torch.distributed as dist


class DraftStageGraph:
    def __init__(self,atts,moes,device):
        self.atts,self.moes,self.device=atts,moes,device
        self.x=torch.empty_like(atts[0].w['x'])
        self.R=torch.empty_like(atts[0].w['streams']).view(atts[0].T,4,5120)
        self.graph=None
        # DSV41_SPEC_EAGER_GRAPHS=2: reset() is captured as the graph's first nodes, so a replay does not
        # run it on the host first (the first, warm-up launch still does).
        self.graph_reset=False
        self._ev_recorded=False   # DSV41_SKIP_E3_EV: whether _e3_ev was recorded for the last tail replay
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
        # host-path flags cached once (they are fixed configuration, read per block otherwise)
        self._dh_side_env=(os.environ.get("DSV41_DRAFT_HEAD_SIDE_COPY","1")=="1"
                           and os.environ.get("DSV41_DRAFT_HEAD_FUSED","1")=="1")
        self._ev_on=os.environ.get("DSV41_VERIFY_GPU_EVENTS","0")=="1"
        self._dev_reset=os.environ.get("DSV41_DRAFT_DEVICE_RESET","0")=="1"
        self._p2p_on=os.environ.get("DSV41_P2P_BARRIER","1")=="1"
        # DSV41_HEAD_SIDE_STREAM=1: replay the draft head graph on its own stream so it overlaps the
        # post-verify graph (proj/writers); the main stream waits its event before the tail graph.
        self._head_side=os.environ.get("DSV41_HEAD_SIDE_STREAM","0")=="1"
        # DSV41_HEAD_COPY_IN_GRAPH=1: capture the head's two pinned H2D copies inside the head graph
        # (DraftHead.launch's !_side_copy path) instead of two eager torch .copy_() calls on a side
        # stream before the replay.  Same values, same streams' order; removes ~10-15 us host dispatch
        # from the post-replay -> head/tail host path (measured ~35 us in nsys).
        self._head_copy_in_graph=os.environ.get("DSV41_HEAD_COPY_IN_GRAPH","0")=="1"
        self.head_stream=torch.cuda.Stream(device=device) if self._head_side else None
        self._head_ev=torch.cuda.Event() if self._head_side else None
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
        if self._dev_reset:
            # Reset fill completes before this rank contributes. Completion of
            # the allreduce onthecurrentstreammeansallranksresetbeforereplay.
            if self._p2p_on and dist.is_initialized():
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

    def run(self,x,R,prepared=False,tail=None,head=None,after_tail=None,reset_queued=False,wait=True,pre=None):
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
        _hobj = getattr(head, "__self__", None) if head is not None else None
        _dh_side = self._dh_side_env and _hobj is not None and hasattr(_hobj, "side_copy")
        if not prepared:
            self.x.copy_(x);self.R.view_as(R).copy_(R)
        if head is not None:
            if _dh_side and self._head_copy_in_graph:
                _hobj._copy_in_graph = True
            if getattr(self,"head_graph",None) is None:
                from dsv41_static_layer import set_launch_stream
                set_launch_stream();head();torch.cuda.synchronize(self.device)
                self.head_graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.head_graph):
                    set_launch_stream();head()
                torch.cuda.synchronize(self.device)
            if _dh_side and not self._head_copy_in_graph:
                _sev = _hobj.side_copy()
                if self._head_side:
                    hs = self.head_stream
                    hs.wait_event(_sev)
                    with torch.cuda.stream(hs):
                        self.head_graph.replay()
                    self._head_ev.record(hs)
                    torch.cuda.current_stream(self.device).wait_event(self._head_ev)
                else:
                    torch.cuda.current_stream(self.device).wait_event(_sev)
                    self.head_graph.replay()
            elif _dh_side and self._head_copy_in_graph and self._head_side:
                hs = self.head_stream
                with torch.cuda.stream(hs):
                    self.head_graph.replay()
                self._head_ev.record(hs)
                torch.cuda.current_stream(self.device).wait_event(self._head_ev)
            else:
                self.head_graph.replay()
            head=None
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
        _ev = self._ev_on
        if _ev and not hasattr(self, "_ev"):
            self._ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True),
                        open("/tmp/draft_events_rank%s.jsonl" % os.environ.get("LOCAL_RANK", "0"), "a"))
        if _ev:
            self._ev[0].record()
        # tail: extra device work that depends only on the draft logits (the
        # pre-verify graph). It is captured after the six stage launches, so the
        # host does not synchronize between the draft and that work.
        if tail is not None:
            if getattr(self,"tail_graph",None) is None:
                from dsv41_static_layer import set_launch_stream
                set_launch_stream();self._launch();tail();torch.cuda.synchronize(self.device)
                self.reset()
                self.tail_graph=torch.cuda.CUDAGraph()
                if os.environ.get("DSV41_MARKOV_PDL","0")=="1":
                    # (DSV41_MARKOV_PDL) verify/repair the programmatic (PDL) edge draft stage 5 -> markov step 0
                    from preverify_fused import tail_pdl_capture_hook
                    self.tail_graph.register_capture_end_hook(tail_pdl_capture_hook)
                with torch.cuda.graph(self.tail_graph):
                    set_launch_stream()
                    if self.graph_reset:self.reset()
                    self._launch();tail()
                torch.cuda.synchronize(self.device)
                self.reset()
            if pre is not None and getattr(self,"pre_tail_graph",None) is None:
                # (DSV41_PV_WRITER_IN_TAIL) steady tail graph with the prefix-KV writer as its first
                # node: a programmatic edge to draft attention 0 lets attention-0 CTAs launch on the
                # SMs the writer leaves free and (with DSV41_DRAFT_ATTN0_PDL_FRONT) run the packed front
                # chain while the writer streams.  Captured without a warm execution: the writer's
                # inputs kv.xf / kv.pos are produced by the post-verify graph replayed ahead of this
                # graph in stream order; pre(True) binds the writer's buffers host-side so the capture
                # bakes the stable kv.xf / kv.pos addresses.  pre is passed only by the early-draft
                # launch (which runs after the post graph); the first block's direct call passes
                # pre=None and uses tail_graph, whose ring is warm/refill-seeded (no post graph has
                # populated kv.xf / kv.pos yet -- running the writer then would read uninitialized
                # positions and index the RoPE table out of bounds).
                from dsv41_static_layer import set_launch_stream
                pre(True)
                _g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(_g):
                    set_launch_stream()
                    if self.graph_reset:self.reset()
                    pre()
                    self._launch();tail()
                torch.cuda.synchronize(self.device)
                self.pre_tail_graph=_g
                self.reset()
            _pg=getattr(self,"pre_tail_graph",None)
            if pre is None or _pg is None:
                self.tail_graph.replay()
            else:
                _pg.replay()
            if after_tail is None:
                if wait:
                    torch.cuda.synchronize(self.device)
            else:
                # DSV41_SPEC_EAGER_GRAPHS=3: the step barrier's stand-in, then the next step's generation bump
                # and step reset (with its rank rendezvous) go on the stream right behind the draft graph,
                # before the host waits; the wait is for the draft graph alone (an event recorded in front of
                # them), so they run under the host's bookkeeping instead of after it.
                # DSV41_SKIP_E3_EV=1: when wait=False and the steady path never awaits the event
                # (DSV41_SPEC_SKIP_DRAFT_WAIT=1), do not put a dead event-record node between the tail graph
                # and the next verify graph; wait_draft() falls back to a stream synchronize if ever called.
                _skip_ev = (os.environ.get("DSV41_SKIP_E3_EV","0")=="1" and not wait and after_tail is not None)
                if _skip_ev:
                    self._ev_recorded=False
                else:
                    if getattr(self,"_e3_ev",None) is None:
                        self._e3_ev=torch.cuda.Event()
                    self._e3_ev.record(torch.cuda.current_stream(self.device))
                    self._ev_recorded=True
                after_tail()
                if wait:
                    if self._ev_recorded:
                        self._e3_ev.synchronize()
                    else:
                        torch.cuda.current_stream(self.device).synchronize()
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
        if not getattr(self, "_ev_recorded", True):
            torch.cuda.current_stream(self.device).synchronize()
            return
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
        self._pin_np = self.pin.numpy()
        self._fast_pin = os.environ.get("DSV41_FAST_PIN_WRITES", "1") == "1"
        self._fused = os.environ.get("DSV41_DRAFT_HEAD_FUSED", "1") == "1"
        self._side_copy_on = os.environ.get("DSV41_DRAFT_HEAD_SIDE_COPY", "1") == "1"
        self.stage = torch.zeros_like(self.pin, device=dev)
        self.pos = torch.zeros(self.T, dtype=torch.int32, device=dev)
        self.one_T = torch.arange(1, self.T + 1, dtype=torch.int64, device=dev)
        self.hist = torch.arange(self.W, dtype=torch.int64, device=dev)
        self.dloc = torch.arange(self.W, self.W + self.T, dtype=torch.int32, device=dev)
        self.drows = torch.arange(self.W, self.W + 5, dtype=torch.int32, device=dev).expand(self.T, -1)
        # PreVerifyFused may already have installed a mapped-pinned buffer (DSV41_TAIL_SINGLESTREAM);
        # pv_tail_fused3 writes it directly, so keep it instead of replacing it.
        if self.pre.pin_dt is None:
            self.pre.pin_dt = torch.zeros(self.pre.n_draft, dtype=torch.int64, pin_memory=True)

    def set_host(self, P, anchor, hash_prefix, history_len):
        """Host only. The previous draft graph has completed (its replay is followed by a synchronize)."""
        if self._fast_pin:
            pn = self._pin_np
            pn[0] = int(P)
            pn[1] = int(anchor)
            pn[2] = len(hash_prefix)
            pn[3] = int(history_len)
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
        with torch.cuda.stream(st):
            self.stage.copy_(self.pin, non_blocking=True)
            self.pre.prefix.copy_(self.pre.pin_prefix, non_blocking=True)
        self._side_ev.record(st)
        return self._side_ev

    def launch(self):
        if self._fused:
            if getattr(self, "_dh_plan", None) is None:
                from target_commit_gpu import DraftHeadTables
                self._dh_plan = DraftHeadTables(self.stage, self.pos, self.atts, self.pk.ids,
                                                self.prep.pos, self.pre.anchor, self.pre.plen,
                                                self.T, self.W, self.NOISE)
            _side_copy = self._side_copy_on and not getattr(self, "_copy_in_graph", False)
            if not _side_copy:
                self.stage.copy_(self.pin, non_blocking=True)
            self._dh_plan.launch()
            self.pk.launch()
            if not _side_copy:
                self.pre.prefix.copy_(self.pre.pin_prefix, non_blocking=True)
            if getattr(self.pre, "tables_in_head", False):
                # DSV41_TAIL_SINGLESTREAM: the verify tables depend only on prep.pos written above;
                # run them in the head graph (hidden under the post-verify graph) instead of as a
                # side-stream fork inside the tail graph.
                self.pre.prep.tables.run_dev(self.pre.pos_dev)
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
        if getattr(self.pre, "tables_in_head", False):
            self.pre.prep.tables.run_dev(self.pre.pos_dev)
