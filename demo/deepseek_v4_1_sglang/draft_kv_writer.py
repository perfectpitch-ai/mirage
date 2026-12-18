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
