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


# ----------------------------------------------------------------------------
# DSV41_FUSED_PV_TABLES (default on since 13.ar.613; 0 restores the torch path): the post-verify draft tables and their
# integer fills as one kernel instead of ~24 torch nodes (kernels + D2D copies).
# Values are identical to PostVerify._fill_tables_commit's torch arithmetic:
#   pos[i] = pos_dev + (i if i < n else n - 1)
#   loc = pos % width; rows[i, j] = (pos[i] - j) % width (floor modulo)
#   draft_rows = -1, draft_history_len = 0
# Writes go to the same tensors, on the same stream slot before _commit_dev; the
# graph arguments are the existing device tensors plus descriptor arrays built
# once in __init__ (nothing is allocated or synchronized inside the graph).
def _next_pow2(x):
    return 1 << max(0, int(x) - 1).bit_length()


@triton.jit
def _pv_tables_kernel(POS_DEV, SELF_POS, N_PTR, POS_PTR, WLOC_PTR, WROWS_PTR, DROWS_PTR, HLEN_PTR,
                      T: tl.constexpr, W: tl.constexpr, TP: tl.constexpr, TW_N: tl.constexpr,
                      TW_PAD: tl.constexpr, DR_N: tl.constexpr, DR_PAD: tl.constexpr):
    d = tl.program_id(0)
    pos_dev = tl.load(POS_DEV)
    n = tl.load(N_PTR)
    offs_t = tl.arange(0, TP)
    mt = offs_t < T
    vals = tl.where(offs_t < n, pos_dev + offs_t, pos_dev + (n - 1))
    tl.store(SELF_POS + offs_t, vals, mask=mt & (d == 0))
    pos_p = tl.load(POS_PTR + d).to(tl.pointer_type(tl.int32))
    wloc_p = tl.load(WLOC_PTR + d).to(tl.pointer_type(tl.int32))
    wrows_p = tl.load(WROWS_PTR + d).to(tl.pointer_type(tl.int32))
    drows_p = tl.load(DROWS_PTR + d).to(tl.pointer_type(tl.int32))
    hlen_p = tl.load(HLEN_PTR + d).to(tl.pointer_type(tl.int32))
    tl.store(pos_p + offs_t, vals, mask=mt)
    loc = vals % W
    loc = tl.where(loc < 0, loc + W, loc)
    tl.store(wloc_p + offs_t, loc, mask=mt)
    offs_tw = tl.arange(0, TW_PAD)
    row = offs_tw // W
    col = offs_tw % W
    prow = tl.where(row < n, pos_dev + row, pos_dev + (n - 1))
    x = prow - col
    r = x % W
    r = tl.where(r < 0, r + W, r)
    tl.store(wrows_p + offs_tw, r, mask=offs_tw < TW_N)
    offs_dr = tl.arange(0, DR_PAD)
    tl.store(drows_p + offs_dr, tl.full((DR_PAD,), -1, tl.int32), mask=offs_dr < DR_N)
    tl.store(hlen_p + offs_t, tl.zeros((TP,), tl.int32), mask=mt)


class PostVerifyTables:
    """Descriptor plan for the fused draft pos/window tables and fills."""

    def __init__(self, pos_dev, pos, drafts, width):
        def ok(t, shape):
            return (isinstance(t, torch.Tensor) and t.dtype == torch.int32 and t.is_contiguous()
                    and tuple(t.shape) == tuple(shape))
        rows = int(pos.numel())
        W = int(width)
        if not ok(pos_dev, (1,)) or not ok(pos, (rows,)) or not drafts or W <= 0:
            raise ValueError("PostVerifyTables: unsupported pos/pos_dev/width/drafts")
        dev = pos.device
        pp, wl, wr, dr, hl = [], [], [], [], []
        dr_n = None
        for d in drafts:
            w = d.w
            pos_t, loc_t, rows_t = w.get("positions"), w.get("window_loc"), w.get("window_rows")
            dr_t, hl_t = w.get("draft_rows"), w.get("draft_history_len")
            if not ok(pos_t, (rows,)) or not ok(loc_t, (rows,)) or not ok(rows_t, (rows, W)):
                raise ValueError("PostVerifyTables: draft positions/window_loc/window_rows mismatch")
            if not ok(dr_t, (rows, 5)) or not ok(hl_t, (rows,)):
                raise ValueError("PostVerifyTables: draft_rows/draft_history_len mismatch")
            if dr_n is None:
                dr_n = dr_t.numel()
            elif dr_t.numel() != dr_n:
                raise ValueError("PostVerifyTables: draft_rows sizes differ")
            pp.append(pos_t.data_ptr())
            wl.append(loc_t.data_ptr())
            wr.append(rows_t.data_ptr())
            dr.append(dr_t.data_ptr())
            hl.append(hl_t.data_ptr())
        self.nd = len(drafts)
        self.T = rows
        self.W = W
        self.TP = _next_pow2(rows)
        self.TW_N = rows * W
        self.TW_PAD = _next_pow2(self.TW_N)
        self.DR_N = int(dr_n)
        self.DR_PAD = _next_pow2(self.DR_N)
        self.pos_ptrs = torch.tensor(pp, dtype=torch.int64, device=dev)
        self.wloc_ptrs = torch.tensor(wl, dtype=torch.int64, device=dev)
        self.wrows_ptrs = torch.tensor(wr, dtype=torch.int64, device=dev)
        self.drows_ptrs = torch.tensor(dr, dtype=torch.int64, device=dev)
        self.hlen_ptrs = torch.tensor(hl, dtype=torch.int64, device=dev)
        self.n_vals = [None] + [torch.tensor([i], dtype=torch.int32, device=dev)
                                for i in range(1, rows + 1)]

    def launch(self, pos_dev, pos, n):
        _pv_tables_kernel[(self.nd,)](
            pos_dev, pos, self.n_vals[n], self.pos_ptrs, self.wloc_ptrs, self.wrows_ptrs,
            self.drows_ptrs, self.hlen_ptrs,
            T=self.T, W=self.W, TP=self.TP, TW_N=self.TW_N, TW_PAD=self.TW_PAD,
            DR_N=self.DR_N, DR_PAD=self.DR_PAD, num_warps=4)
