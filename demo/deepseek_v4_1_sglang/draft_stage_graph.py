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
        self.reset_owner=atts[0]
        # Full mode0 includes all exchange generations, unlike unsafe mode2.
        blob=b''.join(m.sk.reset_export(0) for m in [*atts,*moes])
        self.reset_owner.sk.reset_share(blob)
        self.reset_rendezvous=torch.zeros(1,dtype=torch.int32,device=device)
        torch.cuda.synchronize(device)

    def reset(self):
        self.reset_owner.sk.reset_fire(torch.cuda.current_stream(self.device).cuda_stream)
        # Conservative first experiment. Device collective can replace this pair
        # only after independent long gate proves exactness.
        if os.environ.get("DSV41_DRAFT_DEVICE_RESET", "0") == "1":
            # Reset fill completes before this rank contributes. Completion of
            # the allreduce onthecurrentstreammeansallranksresetbeforereplay.
            if dist.is_initialized():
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

    def run(self,x,R,prepared=False):
        # (13.ar.465) prepared=True: the caller already filled x/R
        if not prepared:
            self.x.copy_(x);self.R.view_as(R).copy_(R)
        self.reset()
        if self.graph is None:
            # Real warm launch before capture must obey same reset protocol.
            from dsv41_static_layer import set_launch_stream
            set_launch_stream();self._launch();torch.cuda.synchronize(self.device)
            self.reset()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                set_launch_stream();self._launch()
            torch.cuda.synchronize(self.device)
            self.reset()
        self.graph.replay();torch.cuda.synchronize(self.device)
        return self.moes[-1].w['logits']
