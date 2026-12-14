"""Lossless target window/parity commit in one GPU launch; opt-in experimental.
Pointer tables own references to all tensors. Compressed/index caches are already
position-addressed and are intentionally not modified here. No math rounding.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _commit(WPTR,SPTR,SRATIO,POS,K,NW:tl.constexpr,NS:tl.constexpr,ROW:tl.constexpr=528,BLOCK:tl.constexpr=4096):
    entry=tl.program_id(0)
    offsets=tl.arange(0,BLOCK)
    if entry<NW:
        base=tl.load(WPTR+entry).to(tl.pointer_type(tl.uint8))
        j=offsets//ROW;c=offsets%ROW
        mask=(j<=K)&(offsets<(K+1)*ROW)
        value=tl.load(base+(128+j)*ROW+c,mask=mask,other=0)
        tl.store(base+((POS+j)%128)*ROW+c,value,mask=mask)
    else:
        state=entry-NW
        if state<NS:
            base=tl.load(SPTR+state).to(tl.pointer_type(tl.float32))
            ratio=tl.load(SRATIO+state)
            # State shape [copies,ratio,2,512]; each parity has1024float.
            parity=offsets//1024;c=offsets%1024
            last=K-((POS+K-parity)%ratio)
            mask=(parity<ratio)&(last>=0)&(offsets<ratio*1024)
            value=tl.load(base+last*ratio*1024+parity*1024+c,mask=mask,other=0)
            tl.store(base+parity*1024+c,value,mask=mask)


@triton.jit
def _commit_dev(WPTR,SPTR,SRATIO,PP,KP,NW:tl.constexpr,NS:tl.constexpr,ROW:tl.constexpr=528,BLOCK:tl.constexpr=4096):
    # Same copies as _commit, with the position and the accepted count read from
    # device memory so the launch can live in a CUDA Graph.
    entry=tl.program_id(0)
    offsets=tl.arange(0,BLOCK)
    POS=tl.load(PP)
    K=tl.load(KP)
    if entry<NW:
        base=tl.load(WPTR+entry).to(tl.pointer_type(tl.uint8))
        j=offsets//ROW;c=offsets%ROW
        mask=(j<=K)&(offsets<(K+1)*ROW)
        value=tl.load(base+(128+j)*ROW+c,mask=mask,other=0)
        tl.store(base+((POS+j)%128)*ROW+c,value,mask=mask)
    else:
        state=entry-NW
        if state<NS:
            base=tl.load(SPTR+state).to(tl.pointer_type(tl.float32))
            ratio=tl.load(SRATIO+state)
            parity=offsets//1024;c=offsets%1024
            last=K-((POS+K-parity)%ratio)
            mask=(parity<ratio)&(last>=0)&(offsets<ratio*1024)
            value=tl.load(base+last*ratio*1024+parity*1024+c,mask=mask,other=0)
            tl.store(base+parity*1024+c,value,mask=mask)


@triton.jit
def _commit_dev(WPTR,SPTR,SRATIO,PP,KP,NW:tl.constexpr,NS:tl.constexpr,ROW:tl.constexpr=528,BLOCK:tl.constexpr=4096):
    # Same copies as _commit, with the position and the accepted count read from
    # device memory so the launch can live in a CUDA Graph.
    entry=tl.program_id(0)
    offsets=tl.arange(0,BLOCK)
    POS=tl.load(PP)
    K=tl.load(KP)
    if entry<NW:
        base=tl.load(WPTR+entry).to(tl.pointer_type(tl.uint8))
        j=offsets//ROW;c=offsets%ROW
        mask=(j<=K)&(offsets<(K+1)*ROW)
        value=tl.load(base+(128+j)*ROW+c,mask=mask,other=0)
        tl.store(base+((POS+j)%128)*ROW+c,value,mask=mask)
    else:
        state=entry-NW
        if state<NS:
            base=tl.load(SPTR+state).to(tl.pointer_type(tl.float32))
            ratio=tl.load(SRATIO+state)
            parity=offsets//1024;c=offsets%1024
            last=K-((POS+K-parity)%ratio)
            mask=(parity<ratio)&(last>=0)&(offsets<ratio*1024)
            value=tl.load(base+last*ratio*1024+parity*1024+c,mask=mask,other=0)
            tl.store(base+parity*1024+c,value,mask=mask)


class TargetCommit:
    def __init__(self,layers,device):
        windows={};states={}
        for layer in layers:
            w=layer.w['window_cache']
            assert w.is_contiguous() and w.dtype==torch.uint8 and w.shape[-1]==528
            windows[w.data_ptr()]=w
            state=layer.w.get('cmp_state')
            if state is not None:
                assert state.is_contiguous() and state.dtype==torch.float32
                assert tuple(state.shape[-2:])==(2,512) and state.shape[1] in (1,2)
                states[state.data_ptr()]=state
        self.windows=list(windows.values());self.states=list(states.values())
        self.window_ptrs=torch.tensor(list(windows),dtype=torch.int64,device=device)
        self.state_ptrs=torch.tensor(list(states),dtype=torch.int64,device=device)
        self.ratios=torch.tensor([s.shape[1] for s in self.states],dtype=torch.int32,device=device)

    def __call__(self,position,k):
        assert 0<=k<=63      # gamma = T-1 for every whitelisted T (1..64); kernel is generic in K
        _commit[(len(self.windows)+len(self.states),)](self.window_ptrs,self.state_ptrs,self.ratios,position,k,len(self.windows),len(self.states))

    def run_device(self,position,k):
        """position, k: int32 [1] device tensors (graph-capturable)."""
        assert position.dtype==torch.int32 and k.dtype==torch.int32 and position.numel()==k.numel()==1
        _commit_dev[(len(self.windows)+len(self.states),)](self.window_ptrs,self.state_ptrs,self.ratios,position,k,len(self.windows),len(self.states))

    def run_device(self,position,k):
        """position, k: int32 [1] device tensors (graph-capturable)."""
        assert position.dtype==torch.int32 and k.dtype==torch.int32 and position.numel()==k.numel()==1
        _commit_dev[(len(self.windows)+len(self.states),)](self.window_ptrs,self.state_ptrs,self.ratios,position,k,len(self.windows),len(self.states))
