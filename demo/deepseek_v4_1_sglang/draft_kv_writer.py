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


def _sass3_writer_flags(flags):
    """ar724 SASS3 audit (default OFF; DSV41_SASS3_DRAFT_WRITER_ELECT=1):
    the draft six-row KV writers copy only -DSTATIC_* from the attention stage flags,
    so they miss the gemm_fp8_tile lowering the attention kernels default to since
    ar722/ar723. Append the same bit-exact gemm_fp8 flags to the writer build:
    GATE_WARP_ISSUE (warp-wide elect issue/load), FP8_PREFETCH_LATE=2 (epilogue L2
    prefetch), FP8_PREFETCH_ROLL / FP8_EPI_PREFETCH_SKIP (rolled prefetch loops).
    Explicit flags already present win (no duplicate macro)."""
    if os.environ.get("DSV41_SASS3_DRAFT_WRITER_ELECT", "1") not in ("", "0"):
        for f in ("-DGATE_WARP_ISSUE=1", "-DFP8_PREFETCH_LATE=2",
                  "-DFP8_PREFETCH_ROLL=1", "-DFP8_EPI_PREFETCH_SKIP=1"):
            if not any(x.split("=", 1)[0] == f.split("=", 1)[0] for x in flags):
                flags.append(f)
    return flags


class DraftKvWriter:
    def __init__(self, stage, out, device):
        self.w = {k:stage.w[k] for k in ('x','wkv_weight','wkv_scales','kv_norm_weight','positions','freqs_cis','window_cache','window_loc')}
        self.T = self.w['positions'].numel()
        self.device = device
        self.binds = {}
        self.rows = self.T
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        mpk = StaticMegakernel(num_gpus=1, num_sms=sms)
        attached = {}
        def attach(name):
            if name not in attached:
                attached[name] = mpk.attach_input(torch_tensor=self.w[name],name=name)
            return attached[name]
        xq = mpk.new_tensor(dims=(self.T,5120),dtype=uint8,name='x_q')
        mpk.act_quant_layer(input=attach('x'),output=xq)
        part = mpk.new_tensor(dims=(self.T,512),dtype=float32,name='wkv_part')
        mpk.gemm_fp8_tile_layer(input=xq,weight=attach('wkv_weight'),weight_scales=attach('wkv_scales'),output=part)
        mpk.kv_post_layer(input=part,gamma=attach('kv_norm_weight'),positions=attach('positions'),freqs=attach('freqs_cis'),output=attach('window_cache'),window_loc=attach('window_loc'))
        originals = compiler.graph_nodes(stage.info['mpk'])
        original_grids = stage.info['plan']['grids']
        source = {}
        for n in originals:
            if n.outputs:
                name = compiler.tname(stage.info['mpk'],n.outputs[0])
                if name in ('x_q','wkv_part','window_cache'):
                    source[name] = tuple(original_grids.get(n.graph_idx,original_grids.get(str(n.graph_idx),n.grid)))
        nodes = compiler.graph_nodes(mpk)
        grids = {n.graph_idx:source[compiler.tname(mpk,n.outputs[0])] for n in nodes}
        plan = plan_gen.round_robin_plan(mpk,grids)
        paths,info = compiler.compile_plan(mpk,plan,str(Path(out)/'schedules'))
        flags = ['-DSTATIC_RESET_IN_KERNEL', '-DKVP_LOC_FROM_POS=0'] + [f for f in stage.flags if f.startswith('-DSTATIC_') and not f.startswith('-DSTATIC_EXCHANGE_') and not f.startswith('-DSTATIC_RESET_IN_KERNEL')]
        flags = _sass3_writer_flags(flags)
        self.sk = mpk.compile_static(paths,gpu_tensors=[self.w],out_dir=str(Path(out)/'build'),extra_flags=flags,device=device.index)
        self.bufs = [{}]
        self.info = dict(info,mpk=mpk,plan=plan)
        self.grid_contract = source
        torch.cuda.synchronize(device)

    def run(self,x,positions,R=None):
        assert tuple(x.shape)==(self.T,5120) and x.dtype==torch.bfloat16 and x.is_contiguous()
        for name,t in [('x',x),('positions',positions)]:
            ptr=t.data_ptr()
            if self.binds.get(name)!=ptr:
                self.sk.rebind(name,ptr);self.binds[name]=ptr
        self.sk.launch_stream(torch.cuda.current_stream(self.device).cuda_stream,False)
        return self.w['window_cache']


class FusedDraftKvWriter:
    """DSV41_DRAFT_KV_WRITER_FUSED=1 (H100 port): the three prefix-KV writers as ONE static module.
    The three stages project the same x [T,5120] with their own wkv weights, so the module has one
    act_quant (grid from stage 0), three gemm_fp8_tile nodes and three kv_post nodes (54 tasks at T=6).
    Same task bodies, grids, reset semantics and arithmetic as DraftKvWriter x3; bit-exact.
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
                _g["x_q"] = (int(self.T), 1, 1)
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
                                    weight_scales=attach("wkv_scales_%d" % k), output=pk)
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
        flags = ["-DSTATIC_RESET_IN_KERNEL", "-DKVP_LOC_FROM_POS=0"] + [
            f for f in self.stages[0].flags
            if f.startswith("-DSTATIC_") and not f.startswith("-DSTATIC_EXCHANGE_")
            and not f.startswith("-DSTATIC_RESET_IN_KERNEL")]
        _wpl = os.environ.get("DSV41_DRAFT_KV_WRITER_PREFETCH_LATE", "2").strip()
        if _wpl and _wpl != "0":
            flags.append("-DFP8_PREFETCH_LATE=%s" % _wpl)
        flags = _sass3_writer_flags(flags)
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

    def run(self, x, positions, R=None):
        assert tuple(x.shape) == (self.T, 5120) and x.dtype == torch.bfloat16 and x.is_contiguous()
        for name, t in (("x", x), ("positions", positions)):
            ptr = t.data_ptr()
            if self.binds.get(name) != ptr:
                self.sk.rebind(name, ptr)
                self.binds[name] = ptr
        self.sk.launch_stream(torch.cuda.current_stream(self.device).cuda_stream, False)
        return self.window_caches
