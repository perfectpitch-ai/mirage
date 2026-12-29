"""Draft history KV-only subgraph, reusing the exact existing Mirage tasks.
No query, attention, output projection, MoE or collective is required to seed
KV derived from main_x. Split-K and act-quant grids are copied from the original
stage plan rather than chosen by a new planner. Unused unless explicitly enabled.
"""
import os
from pathlib import Path
import torch
from mirage.core import uint8, float32
from mirage.mpk import compiler, plan_gen
from mirage.mpk.static_megakernel import StaticMegakernel


def _writer_extra_flags(flags):
    """DSV41_DRAFT_KV_WRITER_EXTRA_FLAGS (default 0): the writer module is built
    outside dsv41_static_layer's flag helper and keeps only -DSTATIC_* from the
    stage flags, so the bit-exact codegen switches the attention/GEMM builds get
    through DSV41_STATIC_FLAGS (EXTRA) are dropped here: FP8_ISSUER_FREE (round
    21: a parity warp waits only for its own ring stages), DSV41_EPI_T_UNROLL
    (round 151), DSV41_FP8_POLL_RELAXED, DSV41_FP8_LOADER_ROLL.  "1" adds the
    default set, a "-D..." string adds literal flags, 0 leaves the build as is."""
    v = os.environ.get("DSV41_DRAFT_KV_WRITER_EXTRA_FLAGS", "0").strip()
    if not v or v == "0":
        return
    want = (["-DFP8_ISSUER_FREE=1", "-DDSV41_EPI_T_UNROLL=1",
             "-DDSV41_FP8_POLL_RELAXED=1", "-DDSV41_FP8_LOADER_ROLL=1"]
            if v == "1" else v.split())
    for f in want:
        if f not in flags:
            flags.append(f)


class DraftKvWriter:
    def __init__(self, stage, out, device):
        self.w = {k:stage.w[k] for k in ('x','wkv_weight','wkv_scales','kv_norm_weight','positions','freqs_cis','window_cache','window_loc')}
        self.T = self.w['positions'].numel()
        self.device = device
        self.binds = {}
        self.rows = self.T
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        # DSV41_DRAFT_KV_WRITER_SMS (default 0 = the whole GPU): build the 26-task writer
        # module for a bounded SM count. With 26, each writer launches 26 CTAs instead of
        # 132 (106 empty lists in the full build) and three writers on three streams fit on
        # 78 of 132 SMs concurrently (180 KiB smem/CTA allows one CTA per SM). Same kernels,
        # same tasks, same values; only the grid / SM placement changes.
        _wsms = int(os.environ.get("DSV41_DRAFT_KV_WRITER_SMS", "0") or 0)
        if _wsms > 0:
            sms = min(sms, _wsms)
        mpk = StaticMegakernel(num_gpus=1, num_sms=sms)
        attached = {}
        def attach(name):
            if name not in attached:
                attached[name] = mpk.attach_input(torch_tensor=self.w[name],name=name)
            return attached[name]
        originals = compiler.graph_nodes(stage.info['mpk'])
        original_grids = stage.info['plan']['grids']
        source = {}
        for n in originals:
            if n.outputs:
                name = compiler.tname(stage.info['mpk'],n.outputs[0])
                if name in ('x_q','wkv_part','window_cache'):
                    source[name] = tuple(original_grids.get(n.graph_idx,original_grids.get(str(n.graph_idx),n.grid)))
        # (r23 draft rows64) accept a stage built with 64-row wkv tiles (DSV41_DRAFT_FP8_ROWS64_NAMES=wkv_part):
        # the writer's own wkv node must then be built rows64 too (its weight map is w8tm64/w8kt64 and its grid x
        # is N/64; same per-output arithmetic).  A legacy N/128 stage grid is upgraded when the env asks for it.
        _Nw = int(self.w['wkv_weight'].shape[0])
        _g0w = source['wkv_part']
        _w64 = (os.environ.get("DSV41_DRAFT_KV_WRITER_WKV_ROWS64", "0") == "1"
                or int(_g0w[0]) == _Nw // 64)
        if _w64:
            assert _Nw % 64 == 0 and int(_g0w[0]) in (_Nw // 64, _Nw // 128), (
                "draft kv writer: wkv grid %s does not match N=%d" % (_g0w, _Nw))
            source['wkv_part'] = (_Nw // 64, int(_g0w[1]) if len(_g0w) > 1 else 1,
                                  int(_g0w[2]) if len(_g0w) > 2 else 1)
        xq = mpk.new_tensor(dims=(self.T,5120),dtype=uint8,name='x_q')
        mpk.act_quant_layer(input=attach('x'),output=xq)
        part = mpk.new_tensor(dims=(self.T,512),dtype=float32,name='wkv_part')
        mpk.gemm_fp8_tile_layer(input=xq,weight=attach('wkv_weight'),weight_scales=attach('wkv_scales'),output=part,
                                rows64=_w64)
        mpk.kv_post_layer(input=part,gamma=attach('kv_norm_weight'),positions=attach('positions'),freqs=attach('freqs_cis'),output=attach('window_cache'),window_loc=attach('window_loc'))
        # DSV41_DRAFT_KV_WRITER_WKV_PARTS (default 0 = the stage's own wkv grid, K parts in grid.y): 5 makes the
        # writer's wkv_part grid (N/128, 5) = 20 tasks of K=1024 (nst=4 = SMAX, so every weight stage preloads
        # before the x_q wait) and raises the 26-task module to 12+20+6 = 38 tasks one per SM
        # (DSV41_DRAFT_KV_WRITER_SMS>=38; 3 x 38 = 114 <= 132 SMs).  NUMERIC/GOLDEN-GATED: kv_post adds the K
        # parts in part order, so 5 parts changes the fp32 sum order in the draft ring (last bits); the emitted
        # target sequence must be golden-checked (48/48 + 80-block prefix + acceptance A/B).  The same
        # WKV_PARTS=5 env on the stages' build changes the stage wkv grids too (and the writers copy them).
        _wkvp = int(os.environ.get("DSV41_DRAFT_KV_WRITER_WKV_PARTS", "0") or 0)
        if _wkvp > 0:
            _K = int(stage.w['wkv_weight'].shape[1])
            assert _K % (256 * _wkvp) == 0, "DRAFT_KV_WRITER_WKV_PARTS: K %d not divisible by 256*%d" % (_K, _wkvp)
            g0 = source['wkv_part']
            source['wkv_part'] = (int(g0[0]), int(_wkvp), int(g0[2]) if len(g0) > 2 else 1)
        nodes = compiler.graph_nodes(mpk)
        grids = {n.graph_idx:source[compiler.tname(mpk,n.outputs[0])] for n in nodes}
        plan = plan_gen.round_robin_plan(mpk,grids)
        paths,info = compiler.compile_plan(mpk,plan,str(Path(out)/'schedules'))
        flags = ['-DSTATIC_RESET_IN_KERNEL', '-DKVP_LOC_FROM_POS=0']
        if os.environ.get("DSV41_WSCALE16", "0") == "1":   # (DSV41_WSCALE16) the wkv weight-scale map sf16
            flags.append("-DDSV41_WSCALE16=1")
        # (DSV41_XSF128) this module is built outside dsv41_static_layer's flag helper: its kernel must get
        # the same activation-scale layout macro as the sf128 map static_megakernel.py picks for T <= 8,
        # or its mbarrier.tx count disagrees with the TMA box (hang; not bit-exact).
        if os.environ.get("DSV41_XSF128", "0") == "1" and self.T <= 8:
            flags.append("-DFP8_XSF128=1")
        # e2e_decode adds -DFP8_PREFETCH_LATE=2 to DSV41_STATIC_FLAGS (gemm_fp8_tile's later stages' L2
        # prefetches issued by the idle epilogue warps); the stage.flags copy below keeps only -DSTATIC_* and
        # so dropped it. Same boxes / same cache hint / no change to loads or arithmetic (bit-exact).
        _wpl = os.environ.get("DSV41_DRAFT_KV_WRITER_PREFETCH_LATE", "2").strip()
        if _wpl and _wpl != "0":
            flags.append(f"-DFP8_PREFETCH_LATE={_wpl}")
        if os.environ.get("DSV41_DRAFT_KV_PLANE", "0") == "1":
            flags.append("-DKV_PLANE_DRAFT=1")
        flags += [f for f in stage.flags if f.startswith('-DSTATIC_') and not f.startswith('-DSTATIC_EXCHANGE_') and not f.startswith('-DSTATIC_RESET_IN_KERNEL')]
        _writer_extra_flags(flags)
        self.sk = mpk.compile_static(paths,gpu_tensors=[self.w],out_dir=str(Path(out)/'build'),extra_flags=flags,device=device.index)
        self.bufs = [{}]
        self.info = dict(info,mpk=mpk,plan=plan)
        self.grid_contract = source
        torch.cuda.synchronize(device)

    def bind(self,x,positions):
        """Host-only pointer binding for the writer's x / positions slots (no launch)."""
        assert tuple(x.shape)==(self.T,5120) and x.dtype==torch.bfloat16 and x.is_contiguous()
        for name,t in [('x',x),('positions',positions)]:
            ptr=t.data_ptr()
            if self.binds.get(name)!=ptr:
                self.sk.rebind(name,ptr);self.binds[name]=ptr

    def run(self,x,positions,R=None,pdl=False):
        self.bind(x,positions)
        self.sk.launch_stream(torch.cuda.current_stream(self.device).cuda_stream,pdl)
        return self.w['window_cache']


class FusedDraftKvWriter:
    """DSV41_DRAFT_KV_WRITER_FUSED=1: the three prefix-KV writers as ONE static module.

    The three stages project the SAME x [T, 5120] with their own wkv weights, so the module has ONE
    act_quant (grid from stage 0) feeding three gemm_fp8_tile nodes and three kv_post nodes.  Tasks:
    12 act_quant + 3 x 8 wkv (grid y=2) + 3 x 6 kv_post = 54 (with y=5: 12 + 3 x 20 + 18 = 90), all
    <= 132 SMs, one launch and one reset_state_mode instead of three.  Every task body is the
    existing one with the same arguments, grids and reset semantics; the values are bit-exact to
    calling DraftKvWriter three times (same K-part order, same 0xFF polls, same kv_post arithmetic).
    window_loc/weights/freqs/window_cache are per stage; x and positions are the shared tensors the
    three single-module writers bind from run()'s arguments anyway.
    """

    fused = True

    def __init__(self, stages, out, device):
        assert len(stages) == 3, "FusedDraftKvWriter: three stages"
        self.stages = list(stages)
        self.device = device
        self.binds = {}
        self.T = int(self.stages[0].T)
        self.rows = self.T
        w = {"x": self.stages[0].w["x"], "positions": self.stages[0].w["positions"]}
        for k, s in enumerate(self.stages):
            for key in ("wkv_weight", "wkv_scales", "kv_norm_weight", "freqs_cis", "window_cache", "window_loc"):
                w["%s_%d" % (key, k)] = s.w[key]
        self.w = w

        def src_grids(s):
            inf = s.info
            originals = compiler.graph_nodes(inf["mpk"])
            og = inf["plan"]["grids"]
            res = {}
            for n in originals:
                if n.outputs:
                    nm = compiler.tname(inf["mpk"], n.outputs[0])
                    if nm in ("x_q", "wkv_part", "window_cache"):
                        res[nm] = tuple(og.get(n.graph_idx, og.get(str(n.graph_idx), n.grid)))
            return res

        src = [src_grids(s) for s in self.stages]
        for _g in src:
            if "x_q" not in _g:
                _g["x_q"] = (int(self.T), 1, 1)   # DSV41_DRAFT_FUSED_ACTQ: source stage has no act_quant node
        # DSV41_DRAFT_KV_WRITER_WKV_ROWS64=1: build the three wkv gemm_fp8_tile nodes with 64-row
        # weight tiles (rows64=True: w8kt64 map, grid x = N / 64 = 8, same K parts y = 2) instead of
        # the 128-row default (grid x = 4).  Same per-row arithmetic (the target attn wkv_part already
        # uses this rows64 path, bit-exact); 24 -> 48 wkv tasks, 54 -> 78 tasks, still <= 132 SMs.
        # (r23 draft rows64 fix) the stage's own wkv gemm may ALREADY be rows64 when the draft stages are built
        # with DSV41_DRAFT_FP8_ROWS64_NAMES=wkv_part: its grid x is N/64 instead of N/128.  The writer node below
        # is built with rows64=_w64, so when either side asks for rows64 both use the N/64 grid (same per-output
        # arithmetic; only the task split changes, bit-exact).  A grid of neither shape is a real mismatch.
        _w64 = os.environ.get("DSV41_DRAFT_KV_WRITER_WKV_ROWS64", "0") == "1"
        for k in range(3):
            g0 = src[k]["wkv_part"]
            _N = int(w["wkv_weight_%d" % k].shape[0])
            assert _N % 64 == 0 and int(g0[0]) in (_N // 64, _N // 128), (
                "DRAFT_KV_WRITER_WKV_ROWS64: wkv grid %s does not match N=%d" % (g0, _N))
            if int(g0[0]) == _N // 64:
                _w64 = True
        if _w64:
            for k in range(3):
                g0 = src[k]["wkv_part"]
                _N = int(w["wkv_weight_%d" % k].shape[0])
                src[k]["wkv_part"] = (_N // 64, int(g0[1]) if len(g0) > 1 else 1,
                                      int(g0[2]) if len(g0) > 2 else 1)
        _wkvp = int(os.environ.get("DSV41_DRAFT_KV_WRITER_WKV_PARTS", "0") or 0)
        if _wkvp > 0:
            _K = int(self.stages[0].w["wkv_weight"].shape[1])
            assert _K % (256 * _wkvp) == 0, "DRAFT_KV_WRITER_WKV_PARTS: K %d not divisible by 256*%d" % (_K, _wkvp)
            for k in range(3):
                g0 = src[k]["wkv_part"]
                src[k]["wkv_part"] = (int(g0[0]), int(_wkvp), int(g0[2]) if len(g0) > 2 else 1)
        # one task per SM of the fused module (54 at y=2, 90 at y=5; all fit on 132 SMs)
        total = 1
        for d in (1, 2):
            total *= src[0]["x_q"][d] if len(src[0]["x_q"]) > d and src[0]["x_q"][d] else 1
        total *= int(src[0]["x_q"][0])
        for k in range(3):
            for nm in ("wkv_part", "window_cache"):
                g = src[k][nm]
                p = 1
                for v in g[:3]:
                    p *= int(v) if v else 1
                total += p
        dev_sms = torch.cuda.get_device_properties(device).multi_processor_count
        sms = min(dev_sms, total)
        mpk = StaticMegakernel(num_gpus=1, num_sms=sms)
        mpk.max_bufs = max(64, 24 + 6 * 3)
        attached = {}

        def attach(name):
            if name not in attached:
                attached[name] = mpk.attach_input(torch_tensor=w[name], name=name)
            return attached[name]

        xq = mpk.new_tensor(dims=(self.T, 5120), dtype=uint8, name="x_q")
        mpk.act_quant_layer(input=attach("x"), output=xq)
        for k in range(3):
            pk = mpk.new_tensor(dims=(self.T, 512), dtype=float32, name="wkv_part_%d" % k)
            mpk.gemm_fp8_tile_layer(input=xq, weight=attach("wkv_weight_%d" % k),
                                    weight_scales=attach("wkv_scales_%d" % k), output=pk,
                                    rows64=_w64)
            mpk.kv_post_layer(input=pk, gamma=attach("kv_norm_weight_%d" % k), positions=attach("positions"),
                              freqs=attach("freqs_cis_%d" % k), output=attach("window_cache_%d" % k),
                              window_loc=attach("window_loc_%d" % k))
        name_grid = {"x_q": tuple(src[0]["x_q"])}
        for k in range(3):
            name_grid["wkv_part_%d" % k] = tuple(src[k]["wkv_part"])
            name_grid["window_cache_%d" % k] = tuple(src[k]["window_cache"])
        nodes = compiler.graph_nodes(mpk)
        grids = {}
        for n in nodes:
            if n.outputs:
                grids[n.graph_idx] = name_grid[compiler.tname(mpk, n.outputs[0])]
        plan = plan_gen.round_robin_plan(mpk, grids)
        paths, info = compiler.compile_plan(mpk, plan, str(Path(out) / "schedules"))
        flags = ["-DSTATIC_RESET_IN_KERNEL", "-DKVP_LOC_FROM_POS=0"]
        if os.environ.get("DSV41_WSCALE16", "0") == "1":   # (DSV41_WSCALE16) the wkv weight-scale map sf16
            flags.append("-DDSV41_WSCALE16=1")
        # (DSV41_XSF128) this module is built outside dsv41_static_layer's flag helper: its kernel must get
        # the same activation-scale layout macro as the sf128 map static_megakernel.py picks for T <= 8,
        # or its mbarrier.tx count disagrees with the TMA box (hang; not bit-exact).
        if os.environ.get("DSV41_XSF128", "0") == "1" and self.T <= 8:
            flags.append("-DFP8_XSF128=1")
        _wpl = os.environ.get("DSV41_DRAFT_KV_WRITER_PREFETCH_LATE", "2").strip()
        if _wpl and _wpl != "0":
            flags.append(f"-DFP8_PREFETCH_LATE={_wpl}")
        if os.environ.get("DSV41_DRAFT_KV_PLANE", "0") == "1":
            flags.append("-DKV_PLANE_DRAFT=1")
        _sflags = list(getattr(self.stages[0], "flags", []))
        flags += [f for f in _sflags if f.startswith("-DSTATIC_") and not f.startswith("-DSTATIC_EXCHANGE_")
                  and not f.startswith("-DSTATIC_RESET_IN_KERNEL")]
        _writer_extra_flags(flags)
        self.sk = mpk.compile_static(paths, gpu_tensors=[self.w], out_dir=str(Path(out) / "build"),
                                     extra_flags=flags, device=device.index)
        self.bufs = [{}]
        self.info = dict(info, mpk=mpk, plan=plan)
        self.grid_contract = [dict(x) for x in src]
        self.window_caches = [self.w["window_cache_%d" % k] for k in range(3)]
        torch.cuda.synchronize(device)

    def __iter__(self):
        return iter([self])

    def __getitem__(self, i):
        return self

    def __len__(self):
        return 1

    def bind(self, x, positions):
        """Host-only pointer binding for the writer's x / positions slots (no launch)."""
        assert tuple(x.shape) == (self.T, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
        for name, t in (("x", x), ("positions", positions)):
            ptr = t.data_ptr()
            if self.binds.get(name) != ptr:
                self.sk.rebind(name, ptr)
                self.binds[name] = ptr

    def run(self, x, positions, R=None, pdl=False):
        self.bind(x, positions)
        self.sk.launch_stream(torch.cuda.current_stream(self.device).cuda_stream, pdl)
        return self.window_caches
