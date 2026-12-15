"""Lossless target window/parity commit in one GPU launch; opt-in experimental.
Pointer tables own references to all tensors. Compressed/index caches are already
position-addressed and are intentionally not modified here. No math rounding.
"""
import struct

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


# ----------------------------------------------------------------------------
# DSV41_FAST_RESET_FILL (default on since 13.ar.611; 0 restores the original fill): balanced reset fill for the per-step reset lists.
# The same ResetEntry list (pointer, bytes, 32-bit word) as static_reset_fill_kernel,
# but each entry is split into fixed-size chunks and the chunk descriptors are launched
# as one grid: every program writes one chunk with 8-byte stores. Same bytes, same
# values, same stream position as the single kernel it replaces; only the work
# distribution changes. The descriptor arrays are built once (before any graph capture).
@triton.jit
def _reset_fill_chunks64(PTRS, NB, WORDS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ptr = tl.load(PTRS + pid).to(tl.pointer_type(tl.uint64))
    n = tl.load(NB + pid)
    w = tl.load(WORDS + pid).to(tl.uint64)
    w64 = w | (w << 32)
    offs = tl.arange(0, BLOCK)
    tl.store(ptr + offs, w64, mask=offs < (n // 8))


class ResetFillPlan:
    """Chunked descriptor plan for a reset-export blob (ResetEntry x n, 24-byte records)."""
    CHUNK_BYTES = 16384
    NUM_WARPS = 4

    def __init__(self, blob, device, chunk_bytes=None):
        rec = struct.Struct("@PQI4x")
        if len(blob) % rec.size:
            raise ValueError("ResetFillPlan: blob %d bytes is not %d-byte records" % (len(blob), rec.size))
        chunk = int(chunk_bytes or self.CHUNK_BYTES)
        assert chunk % 16 == 0 and chunk > 0
        ptrs, nbs, words = [], [], []
        for ptr, nbytes, word in rec.iter_unpack(blob):
            if nbytes == 0:
                continue
            if ptr % 8 or nbytes % 8:
                raise ValueError("ResetFillPlan: entry %#x/%d not 8-byte aligned" % (ptr, nbytes))
            off = 0
            left = nbytes
            while left > 0:
                take = chunk if left > chunk else left
                ptrs.append(ptr + off)
                nbs.append(take)
                words.append(word)
                off += take
                left -= take
        self.n_chunks = len(ptrs)
        self.chunk_bytes = chunk
        self.block = chunk // 8
        self.num_warps = self.NUM_WARPS
        if self.n_chunks:
            self.ptrs = torch.tensor(ptrs, dtype=torch.int64, device=device)
            self.nbs = torch.tensor(nbs, dtype=torch.int32, device=device)
            self.words = torch.tensor(words, dtype=torch.int64, device=device)
        else:
            self.ptrs = self.nbs = self.words = None

    def launch(self):
        if self.n_chunks:
            _reset_fill_chunks64[(self.n_chunks,)](
                self.ptrs, self.nbs, self.words, BLOCK=self.block, num_warps=self.num_warps)
