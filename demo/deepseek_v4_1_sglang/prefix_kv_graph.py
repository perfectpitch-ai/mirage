"""Capture the three prefix-KV writer launches (reset + run) in one graph.
Same kernels, same tensors, same order; only the host dispatch disappears. The
writers read the stages' positions/window_loc/window_rows tables, which the caller
still fills per block (unchanged), and their x/pos come from stable buffers here.
"""
import torch


class PrefixKvGraph:
    def __init__(self,writers,xf,pos,device):
        self.writers=list(writers)
        self.device=device
        self.xf=torch.empty_like(xf)
        self.pos=torch.empty_like(pos)
        self.graph=None

    def _launch(self):
        stream=torch.cuda.current_stream(self.device).cuda_stream
        for w in self.writers:
            w.sk.reset_state_mode(stream,0)
            w.run(self.xf,self.pos)

    def run(self,xf,pos):
        self.xf.copy_(xf);self.pos.copy_(pos)
        if self.graph is None:
            self._launch();torch.cuda.synchronize(self.device)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._launch()
            torch.cuda.synchronize(self.device)
        self.graph.replay()
