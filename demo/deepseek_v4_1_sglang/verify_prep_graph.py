"""Capture the per-block verify input preparation in one CUDA graph.

Same per-row arithmetic as the host loop (one row gather, float, scalar mean,
rsqrt, gamma, bf16, copy into x / zeros_R / the first attention layer's x and
streams), then the integer table kernel. Only the host dispatch disappears.
"""
import torch


class VerifyPrepGraph:
    def __init__(self,emb,g0v,eps,x,zeros_R,attn0,tables,device,T,HC,HID):
        self.device=device;self.T=int(T);self.HC=int(HC);self.HID=int(HID)
        self.emb=emb;self.g0v=g0v;self.eps=eps
        self.x=x;self.zeros_R=zeros_R;self.attn0=attn0;self.tables=tables
        self.ids=torch.zeros(self.T,dtype=torch.long,device=device)
        self.pos=torch.zeros(1,dtype=torch.int32,device=device)
        self.graph=None

    def _launch(self):
        T,HC,HID=self.T,self.HC,self.HID
        for t in range(T):
            ev=torch.index_select(self.emb,0,self.ids[t:t+1])[0]
            evf=ev.float()
            xn=(evf*torch.rsqrt(evf.square().mean()+self.eps)*self.g0v).to(torch.bfloat16)
            self.x[t].copy_(xn)
            self.zeros_R[t].copy_(ev.expand(HC,HID))
            if "x" in self.attn0.w:
                self.attn0.w["x"].view(T,HID)[t].copy_(xn)
            for nm in ("streams","R"):
                if nm in self.attn0.w:
                    tb=self.attn0.w[nm]
                    if tb.numel()==T*HC*HID:
                        tb.view(T,HC,HID)[t].copy_(ev.expand(HC,HID))
        self.tables.run_dev(self.pos)

    def run(self,ids,pos):
        self.ids.copy_(torch.as_tensor(ids,dtype=torch.long))
        self.pos.fill_(int(pos))
        if self.graph is None:
            self._launch();torch.cuda.synchronize(self.device)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._launch()
            torch.cuda.synchronize(self.device)
        self.graph.replay()
