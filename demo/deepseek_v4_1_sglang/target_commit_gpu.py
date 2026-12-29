"""Lossless target window/parity commit in one GPU launch; opt-in experimental.
Pointer tables own references to all tensors. Compressed/index caches are already
position-addressed and are intentionally not modified here. No math rounding.
"""
import os
import struct

import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Mapped pinned host memory for direct device stores (verify-tail argmax ids, draft dt),
# and a raw pinned H2D async copy helper for the post-verify pin pair.
# cudaHostAllocMapped + cudaHostGetDevicePointer gives a kernel a device pointer to host
# memory; the host reads the same bytes through a torch CPU tensor/frombuffer view. The
# host reads only after the owning stream/graph has been synchronized. Returns (None, 0)
# on failure so callers keep the normal copy path.
_MAPPED_KEEP = []
_CUDART = None


def _cudart():
    global _CUDART
    if _CUDART is not None:
        return _CUDART or None
    import ctypes, ctypes.util, glob
    cands = [None]                      # already-loaded global symbols (torch links cudart)
    try:
        import torch as _t
        _td = os.path.dirname(_t.__file__)
        _sp = os.path.dirname(_td)
        cands += glob.glob(os.path.join(_td, "lib", "libcudart*.so*"))
        cands += glob.glob(os.path.join(_sp, "nvidia", "**", "libcudart.so*"), recursive=True)
    except Exception:
        pass
    cands += [ctypes.util.find_library("cudart"), "libcudart.so", "libcudart.so.13",
              "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so",
              "/usr/local/cuda/lib64/libcudart.so.13", "/usr/local/cuda/lib64/libcudart.so.12"]
    cands += glob.glob("/usr/local/cuda*/lib64/libcudart.so*")
    for nm in cands:
        try:
            lib = ctypes.CDLL(nm) if nm else ctypes.CDLL(None)
            if hasattr(lib, "cudaHostAlloc") and hasattr(lib, "cudaHostGetDevicePointer"):
                lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
                lib.cudaHostAlloc.restype = ctypes.c_int
                lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
                lib.cudaHostGetDevicePointer.restype = ctypes.c_int
                _CUDART = lib
                return lib
        except OSError:
            pass
    _CUDART = False
    return None


def alloc_mapped_pinned(n, dtype=torch.int32):
    """(host tensor view, device pointer int) over cudaHostAllocMapped memory; (None, 0) on failure."""
    try:
        lib = _cudart()
        if not lib:
            return None, 0
        import ctypes
        itemsize = torch.empty(0, dtype=dtype).element_size()
        n = int(n)
        nbytes = max(1, n) * itemsize
        hp = ctypes.c_void_p()
        rc = lib.cudaHostAlloc(ctypes.byref(hp), nbytes, 2)      # cudaHostAllocMapped
        if rc != 0:
            return None, 0
        dp = ctypes.c_void_p()
        rc = lib.cudaHostGetDevicePointer(ctypes.byref(dp), hp, 0)
        if rc != 0:
            return None, 0
        ct = ctypes.c_int32 if dtype == torch.int32 else ctypes.c_int64
        arr = (ct * n).from_address(hp.value)
        view = memoryview(arr).cast("B")
        t = torch.frombuffer(view, dtype=dtype, count=n)
        _MAPPED_KEEP.append((arr, view, hp, dp, t))
        return t, int(dp.value) if dp.value else int(hp.value)
    except Exception:
        return None, 0


def h2d_async(dst_ptr, src_ptr, nbytes, stream):
    """Raw cudaMemcpyAsync HostToDevice from pinned host memory; False if libcudart is unavailable."""
    try:
        lib = _cudart()
        if not lib or not hasattr(lib, "cudaMemcpyAsync"):
            return False
        import ctypes
        fn = lib.cudaMemcpyAsync
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        return fn(ctypes.c_void_p(int(dst_ptr)), ctypes.c_void_p(int(src_ptr)), int(nbytes), 1,
                  ctypes.c_void_p(int(stream))) == 0
    except Exception:
        return False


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


@triton.jit
def _reset_fill_chunks64_p(PTRS, NB, WORDS, NCHUNKS: tl.constexpr, NPROGS: tl.constexpr,
                           BLOCK: tl.constexpr):
    """DSV41_RESET_FILL_GRID: the same chunk fill with a bounded persistent grid.
    Each program walks chunks pid, pid+NPROGS, ...; the same (ptr, bytes, word)
    bytes are written, only the work distribution changes. A small grid leaves
    SM warp slots free so proj_split can co-reside with the target reset fill."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    c = pid
    while c < NCHUNKS:
        ptr = tl.load(PTRS + c).to(tl.pointer_type(tl.uint64))
        n = tl.load(NB + c)
        w = tl.load(WORDS + c).to(tl.uint64)
        w64 = w | (w << 32)
        tl.store(ptr + offs, w64, mask=offs < (n // 8))
        c += NPROGS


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
        # DSV41_RESET_FILL_GRID (default 0 = the current one-program-per-chunk launch):
        # a bounded persistent grid over the same descriptors; 132/264/528/1056/2112
        # are the candidate grids (H100: 132 SMs). Optional WARPS/BLOCK tuning applies
        # only when the persistent grid is selected, so the default launch is unchanged.
        self.grid = int(os.environ.get("DSV41_RESET_FILL_GRID", "0") or 0)
        if self.grid < 0:
            raise ValueError("DSV41_RESET_FILL_GRID must be >= 0")
        if self.grid > 0:
            self.num_warps = int(os.environ.get("DSV41_RESET_FILL_WARPS", str(self.num_warps)) or self.num_warps)
            self.block = int(os.environ.get("DSV41_RESET_FILL_BLOCK", str(self.block)) or self.block)
            if self.num_warps not in (1, 2, 4, 8):
                raise ValueError("DSV41_RESET_FILL_WARPS: unsupported num_warps %d" % self.num_warps)
            if self.block <= 0 or (self.block & (self.block - 1)) != 0:
                raise ValueError("DSV41_RESET_FILL_BLOCK must be a positive power of two")
            if self.block < chunk // 8:
                raise ValueError("DSV41_RESET_FILL_BLOCK %d is below chunk/8 = %d (one tile per chunk)"
                                 % (self.block, chunk // 8))
        if self.n_chunks:
            self.ptrs = torch.tensor(ptrs, dtype=torch.int64, device=device)
            self.nbs = torch.tensor(nbs, dtype=torch.int32, device=device)
            self.words = torch.tensor(words, dtype=torch.int64, device=device)
        else:
            self.ptrs = self.nbs = self.words = None

    def launch(self):
        if self.n_chunks:
            if self.grid > 0:
                _reset_fill_chunks64_p[(self.grid,)](
                    self.ptrs, self.nbs, self.words, NCHUNKS=self.n_chunks, NPROGS=self.grid,
                    BLOCK=self.block, num_warps=self.num_warps)
            else:
                _reset_fill_chunks64[(self.n_chunks,)](
                    self.ptrs, self.nbs, self.words, BLOCK=self.block, num_warps=self.num_warps)

    @classmethod
    def concat(cls, plans):
        """DSV41_RESET_MERGE_FILL: one ResetFillPlan executing the concatenated chunk lists of `plans`
        (same descriptors, same bytes/words, same grid/warps/block settings; one kernel instead of one
        launch per plan).  The descriptor arrays are concatenated once on the device."""
        plans = [p for p in plans if p is not None and p.n_chunks]
        if not plans:
            return None
        first = plans[0]
        obj = cls.__new__(cls)
        obj.chunk_bytes = first.chunk_bytes
        obj.block = first.block
        obj.num_warps = first.num_warps
        obj.grid = first.grid
        obj.n_chunks = sum(p.n_chunks for p in plans)
        if len(plans) == 1:
            obj.ptrs, obj.nbs, obj.words = first.ptrs, first.nbs, first.words
        else:
            obj.ptrs = torch.cat([p.ptrs for p in plans])
            obj.nbs = torch.cat([p.nbs for p in plans])
            obj.words = torch.cat([p.words for p in plans])
        return obj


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


# ----------------------------------------------------------------------------
# DSV41_FUSED_TABLES_COMMIT (default off): PostVerifyTables' draft pos/window
# tables and TargetCommit's target window/state commit as ONE grid of
# NW + NS + ND programs.  Both kernels are integer copies of the same values
# into disjoint tensors; this one launch overlaps the two independent work sets
# (3 + 43 + 3 programs on 132 SMs) and removes one graph node.  Each branch is
# the verbatim body of _commit_dev (BLOCK = 4096) or _pv_tables_kernel
# (TP / TW_PAD / DR_PAD); the accepted count is read from N_PTR (n_vals[n] = n):
# K = n - 1, the same int32 value the per-n graph's k_dev holds.  Every stored
# word is identical.
@triton.jit
def _fused_tables_commit_kernel(WPTR, SPTR, SRATIO, PP, NW: tl.constexpr, NS: tl.constexpr,
                                N_PTR, SELF_POS, POS_PTR, WLOC_PTR, WROWS_PTR, DROWS_PTR, HLEN_PTR,
                                T: tl.constexpr, W: tl.constexpr, TP: tl.constexpr, TW_N: tl.constexpr,
                                TW_PAD: tl.constexpr, DR_N: tl.constexpr, DR_PAD: tl.constexpr,
                                ROW: tl.constexpr = 528, BLOCK: tl.constexpr = 4096):
    entry = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    if entry < NW:
        POS = tl.load(PP)
        K = (tl.load(N_PTR) - 1).to(tl.int32)   # k = n - 1 (the per-n graph's k_dev value)
        base = tl.load(WPTR + entry).to(tl.pointer_type(tl.uint8))
        j = offsets // ROW
        c = offsets % ROW
        mask = (j <= K) & (offsets < (K + 1) * ROW)
        value = tl.load(base + (128 + j) * ROW + c, mask=mask, other=0)
        tl.store(base + ((POS + j) % 128) * ROW + c, value, mask=mask)
    elif entry < NW + NS:
        POS = tl.load(PP)
        K = (tl.load(N_PTR) - 1).to(tl.int32)
        state = entry - NW
        base = tl.load(SPTR + state).to(tl.pointer_type(tl.float32))
        ratio = tl.load(SRATIO + state)
        parity = offsets // 1024
        c = offsets % 1024
        last = K - ((POS + K - parity) % ratio)
        mask = (parity < ratio) & (last >= 0) & (offsets < ratio * 1024)
        value = tl.load(base + last * ratio * 1024 + parity * 1024 + c, mask=mask, other=0)
        tl.store(base + parity * 1024 + c, value, mask=mask)
    else:
        d = entry - (NW + NS)
        pos_dev = tl.load(PP)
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


class FusedTablesCommit:
    """DSV41_FUSED_TABLES_COMMIT: one launch for PostVerifyTables + TargetCommit commit_dev."""

    BLOCK = 4096
    NUM_WARPS = 4

    def __init__(self, commit, tables_plan):
        if commit is None or tables_plan is None:
            raise ValueError("FusedTablesCommit: missing commit or tables plan")
        tp = tables_plan
        for nm in ("window_ptrs", "state_ptrs", "ratios"):
            t = getattr(commit, nm, None)
            if not (isinstance(t, torch.Tensor) and t.is_contiguous()):
                raise ValueError("FusedTablesCommit: bad commit %s" % nm)
        for nm in ("pos_ptrs", "wloc_ptrs", "wrows_ptrs", "drows_ptrs", "hlen_ptrs"):
            if not (isinstance(getattr(tp, nm, None), torch.Tensor) and getattr(tp, nm).is_contiguous()):
                raise ValueError("FusedTablesCommit: bad tables %s" % nm)
        if max(int(tp.TW_N), int(tp.TW_PAD), int(tp.DR_N), int(tp.DR_PAD), int(tp.T)) > self.BLOCK:
            raise ValueError("FusedTablesCommit: table length exceeds BLOCK")
        if not isinstance(tp.n_vals, list) or not tp.n_vals or tp.n_vals[0] is not None:
            raise ValueError("FusedTablesCommit: bad n_vals")
        self.commit, self.tp = commit, tp
        self.nw, self.ns, self.nd = len(commit.windows), len(commit.states), int(tp.nd)
        if self.nw + self.ns + self.nd <= 0:
            raise ValueError("FusedTablesCommit: empty grid")

    def launch(self, pos_dev, pos, n):
        tp, c = self.tp, self.commit
        _fused_tables_commit_kernel[(self.nw + self.ns + self.nd,)](
            c.window_ptrs, c.state_ptrs, c.ratios, pos_dev, NW=self.nw, NS=self.ns,
            N_PTR=tp.n_vals[int(n)], SELF_POS=pos,
            POS_PTR=tp.pos_ptrs, WLOC_PTR=tp.wloc_ptrs, WROWS_PTR=tp.wrows_ptrs,
            DROWS_PTR=tp.drows_ptrs, HLEN_PTR=tp.hlen_ptrs,
            T=tp.T, W=tp.W, TP=tp.TP, TW_N=tp.TW_N, TW_PAD=tp.TW_PAD,
            DR_N=tp.DR_N, DR_PAD=tp.DR_PAD, BLOCK=self.BLOCK, num_warps=self.NUM_WARPS)


# ----------------------------------------------------------------------------
# DSV41_FUSED_QD_TAIL (default off): the verify graph's tail (main_hidden mean of
# layers 36..38 streams + per-32 FP8 quantisation, feeding the post-verify projection)
# as one Triton kernel instead of 23 torch kernels.  Exact arithmetic of
# _dev_chain_qd_tail, including the mean-summation order and the E4M3 conversion,
# verified bit-equal on the real streams dumps and over all bf16 inputs.
@triton.jit
def _qv_qd_tail_kernel(SRC_PTRS, OUT, T: tl.constexpr, HC: tl.constexpr, HID: tl.constexpr,
                       BLOCK: tl.constexpr, NG: tl.constexpr, ORDER: tl.constexpr):
    t = tl.program_id(0)
    p = tl.program_id(1)
    b = tl.program_id(2)
    base = tl.load(SRC_PTRS + p).to(tl.pointer_type(tl.bfloat16))
    offs = b * BLOCK + tl.arange(0, BLOCK)
    o0 = (t * HC + 0) * HID + offs
    o1 = (t * HC + 1) * HID + offs
    o2 = (t * HC + 2) * HID + offs
    o3 = (t * HC + 3) * HID + offs
    v0 = tl.load(base + o0).to(tl.float32)
    v1 = tl.load(base + o1).to(tl.float32)
    v2 = tl.load(base + o2).to(tl.float32)
    v3 = tl.load(base + o3).to(tl.float32)
    if ORDER == 0:
        ssum = ((v0 + v1) + v2) + v3
    elif ORDER == 1:
        ssum = (v0 + v1) + (v2 + v3)
    elif ORDER == 2:
        ssum = ((v0 + v2) + v1) + v3
    elif ORDER == 3:
        ssum = ((v0 + v3) + v1) + v2
    else:
        ssum = (v0 + v2) + (v1 + v3)
    zf = (ssum * 0.25).to(tl.bfloat16).to(tl.float32)
    z2 = tl.reshape(zf, (NG, 32))
    amax = tl.max(tl.abs(z2), axis=1)
    amax = tl.maximum(amax, 1e-4)
    sc = tl.exp2(tl.ceil(tl.log2(amax / 448.0)))
    q = z2 / sc[:, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    q = q.to(tl.float8e4nv).to(tl.float32) * sc[:, None]
    q = tl.reshape(q, (BLOCK,))
    tl.store(OUT + (t * 3 + p) * HID + offs, q)


class QDTailPlan:
    ORDER = 0
    BLOCK = 256
    NUM_WARPS = 4

    def __init__(self, sources, out, T, HID):
        if len(sources) != 3:
            raise ValueError("QDTailPlan: expected 3 sources")
        if not (isinstance(out, torch.Tensor) and out.dtype == torch.float32 and out.is_contiguous()
                and tuple(out.shape) == (int(T), 3 * int(HID))):
            raise ValueError("QDTailPlan: bad output tensor")
        dev = out.device
        T, HID = int(T), int(HID)
        ptrs = []
        HC = None
        for s in sources:
            if not (isinstance(s, torch.Tensor) and s.dtype == torch.bfloat16 and s.is_contiguous()
                    and s.numel() % (T * HID) == 0):
                raise ValueError("QDTailPlan: source tensor mismatch")
            hc = s.numel() // (T * HID)
            if HC is None:
                HC = hc
            elif hc != HC:
                raise ValueError("QDTailPlan: source HC differs")
            ptrs.append(s.data_ptr())
        if HC != 4:
            raise ValueError("QDTailPlan: expected HC=4, got %r" % (HC,))
        if HID % self.BLOCK:
            raise ValueError("QDTailPlan: HID not a multiple of BLOCK")
        self.T, self.HC, self.HID = T, HC, HID
        self.block = self.BLOCK
        self.ng = self.BLOCK // 32
        self.nblk = HID // self.BLOCK
        self.src_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=dev)
        self.out = out

    def launch(self):
        _qv_qd_tail_kernel[(self.T, 3, self.nblk)](
            self.src_ptrs, self.out, T=self.T, HC=self.HC, HID=self.HID,
            BLOCK=self.block, NG=self.ng, ORDER=self.ORDER, num_warps=self.NUM_WARPS)


# ----------------------------------------------------------------------------
# DSV41_TRITON_ARGMAX (default off): the verify graph's torch.argmax(logits, dim=1)
# (one kernel, 6 CTAs, 33.4 us) as two small Triton kernels: a block-partial argmax
# over the vocabulary (many CTAs) and a tiny merge, with torch.argmax's exact order
# (first maximum wins; the first NaN wins).
@triton.jit
def _qv_argmax_part(LOGITS, PVAL, PIDX, PNAN, T: tl.constexpr, VOCAB: tl.constexpr,
                    BLOCK: tl.constexpr, NCH: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    mask = offs < VOCAB
    v = tl.load(LOGITS + t * VOCAB + offs, mask=mask, other=0.0)
    nans = mask & (v != v)
    any_nan = tl.max(nans.to(tl.int32), axis=0)
    vsafe = tl.where(nans, -float("inf"), v)
    maxv = tl.max(tl.where(mask, vsafe, -float("inf")), axis=0)
    first_idx = tl.min(tl.where(mask & (vsafe == maxv), offs, 0x7fffffff), axis=0)
    nan_idx = tl.min(tl.where(nans, offs, 0x7fffffff), axis=0)
    base = t * NCH + c
    tl.store(PVAL + base, maxv)
    tl.store(PNAN + base, any_nan)
    tl.store(PIDX + base, tl.where(any_nan != 0, nan_idx, first_idx))


@triton.jit
def _qv_argmax_reduce(PVAL, PIDX, PNAN, OUT, OUT_HOST_PTR, T: tl.constexpr, NCH: tl.constexpr,
                      NPAD: tl.constexpr, DIRECT: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.arange(0, NPAD)
    mask = offs < NCH
    pnan = tl.load(PNAN + t * NCH + offs, mask=mask, other=0)
    pval = tl.load(PVAL + t * NCH + offs, mask=mask, other=-float("inf"))
    pidx = tl.load(PIDX + t * NCH + offs, mask=mask, other=0x7fffffff)
    any_nan = tl.max(pnan, axis=0)
    nan_idx = tl.min(tl.where((pnan != 0) & mask, pidx, 0x7fffffff), axis=0)
    vsafe = tl.where(pnan != 0, -float("inf"), pval)
    maxv = tl.max(tl.where(mask, vsafe, -float("inf")), axis=0)
    first_idx = tl.min(tl.where(mask & (pnan == 0) & (vsafe == maxv), pidx, 0x7fffffff), axis=0)
    val = tl.where(any_nan != 0, nan_idx, first_idx)
    tl.store(OUT + t, val)
    if DIRECT:
        # DSV41_DIRECT_ARGMAX: also write the id straight into mapped pinned host memory
        # (no 24 B D2H memcpy node at the end of the verify graph).
        oh = tl.load(OUT_HOST_PTR).to(tl.pointer_type(tl.int32))
        tl.store(oh + t, val)


class ArgmaxPlan:
    BLOCK = 2048
    NUM_WARPS = 4

    def __init__(self, rows, vocab, out_ids, block=None, out_host_dev=0, direct=False):
        if not (isinstance(out_ids, torch.Tensor) and out_ids.dtype == torch.int32
                and out_ids.is_contiguous() and tuple(out_ids.shape) == (int(rows),)):
            raise ValueError("ArgmaxPlan: bad out_ids")
        self.rows, self.vocab = int(rows), int(vocab)
        self.block = int(block or self.BLOCK)
        self.warps = self.NUM_WARPS
        self.nch = (self.vocab + self.block - 1) // self.block
        self.npad = _next_pow2(self.nch)
        dev = out_ids.device
        self.pval = torch.empty(self.rows * self.nch, dtype=torch.float32, device=dev)
        self.pidx = torch.empty(self.rows * self.nch, dtype=torch.int32, device=dev)
        self.pnan = torch.empty(self.rows * self.nch, dtype=torch.int32, device=dev)
        self.out = out_ids
        self.direct = bool(direct and int(out_host_dev or 0) != 0)
        # Device int64 scalar holding the mapped-pinned device address (none when not direct).
        if self.direct:
            self.out_host_ptr = torch.tensor([int(out_host_dev)], dtype=torch.int64, device=dev)
        else:
            self.out_host_ptr = out_ids

    def launch(self, logits):
        if not (logits.dtype == torch.float32 and logits.is_contiguous()
                and tuple(logits.shape) == (self.rows, self.vocab)):
            raise ValueError("ArgmaxPlan: logits mismatch")
        _qv_argmax_part[(self.rows, self.nch)](
            logits, self.pval, self.pidx, self.pnan,
            T=self.rows, VOCAB=self.vocab, BLOCK=self.block, NCH=self.nch, num_warps=self.warps)
        _qv_argmax_reduce[(self.rows,)](
            self.pval, self.pidx, self.pnan, self.out, self.out_host_ptr,
            T=self.rows, NCH=self.nch, NPAD=self.npad, DIRECT=self.direct, num_warps=1)


# ----------------------------------------------------------------------------
# DSV41_P2P_BARRIER (default on since 13.ar.618; 0 restores dist.all_reduce): the three one-int barrier all-reduces in the
# block (draft reset rendezvous, draft->target rendezvous, target->verify rendezvous)
# replaced by a stream-ordered symmetric-memory barrier kernel on a dedicated
# signal-pad allocation. Same barrier semantics: the preceding work on this rank's
# stream is ordered before arrival, and no rank continues until every rank has
# arrived. Allocated lazily once (outside graph capture) with a small symmetric
# buffer; per-channel barrier calls follow the current torch CUDA stream and are
# graph-capturable.
class P2PBarrier:
    def __init__(self, group_name, device):
        from torch._C._distributed_c10d import _SymmetricMemory
        self.buf = _SymmetricMemory.empty_strided_p2p((256,), (1,), torch.uint8, device, group_name)
        self.hdl = _SymmetricMemory.rendezvous(self.buf)

    def barrier(self, channel=0):
        self.hdl.barrier(int(channel))


_P2P_BARRIERS = {}


def get_p2p_barrier(group, device):
    gname = group.group_name
    key = (gname, str(device))
    b = _P2P_BARRIERS.get(key)
    if b is None:
        b = P2PBarrier(gname, device)
        _P2P_BARRIERS[key] = b
    return b

# ----------------------------------------------------------------------------
# DSV41_PROJ_MMA_SHARD (default off; e2e_decode.py / proj_fp8.py / device_chain_graph.py):
# TP-group symmetric full-mx buffer + push-combine epoch flags.  Every rank owns an
# identical symmetric allocation of rows * R_global fp32 (the full [rows, 5120] mx)
# followed by `world` int32 flags.  Rank r's proj_combine_push_kernel writes its
# combined [n, R_local=640] column slice into every rank's buffer at col_off =
# r * 640 via the P2P-mapped peer_ptrs, then (flag mode) publishes epoch to
# flags[r] in every peer with st.release.sys and spins on its local flags[0..7]
# with ld.acquire.sys until all equal the epoch.  `epoch_ctr` is a per-rank
# device int32 bumped once per launch inside the push kernel; ranks execute identical
# launch sequences (block loop, precapture warm-ups), so the epochs stay aligned
# without host involvement (valid inside CUDA graph replay).  sync_mode=0 keeps
# only the push and orders ranks with hdl.barrier(channel) (opt451 pattern).
# Allocated/prepared in __init__ outside graph capture, collectively in the same
# order on every rank.
class ProjShard:
    def __init__(self, rows, R_local, R_global, device, group, channel=0):
        from torch._C._distributed_c10d import _SymmetricMemory
        self.rows, self.R_local, self.R_global = int(rows), int(R_local), int(R_global)
        self.device, self.channel = device, int(channel)
        self.world = int(group.size())
        if self.world != 8 or self.R_global != self.R_local * self.world:
            raise ValueError("ProjShard: need WORLD=8 and R_global = 8 * R_local, got %d / %d / %d"
                             % (self.world, self.R_global, self.R_local))
        data_bytes = self.rows * self.R_global * 4
        self.data_bytes = data_bytes
        self.flags_off = data_bytes
        # 16-byte flag slots: the multicast push publishes one v4.f32 {epoch x4} per
        # source rank (stride 16); the unicast v2 push uses word 0 of slots at
        # data_bytes + rank*4 (inside the same 16*8-byte area).
        nbytes = data_bytes + self.world * 16 + 16
        self.buf = _SymmetricMemory.empty_strided_p2p((nbytes,), (1,), torch.uint8, device,
                                                      group.group_name)
        self.hdl = _SymmetricMemory.rendezvous(self.buf)
        if int(self.hdl.world_size) != self.world:
            raise RuntimeError("ProjShard: symmetric world %d != %d" % (int(self.hdl.world_size), self.world))
        self.rank = int(self.hdl.rank)
        try:
            self.mc = int(getattr(self.hdl, "multicast_ptr", 0) or 0)
        except Exception:
            self.mc = 0
        # Keep the remote views alive: peer_ptrs holds the P2P-mapped device addresses of
        # all ranks' buffers (get_buffer(rank) works for the local rank too).
        self._remote = [self.hdl.get_buffer(r, (nbytes,), torch.uint8) for r in range(self.world)]
        self.peer_ptrs = torch.tensor([int(t.data_ptr()) for t in self._remote],
                                      dtype=torch.int64, device=device)
        self.local = self.buf[:data_bytes].view(torch.float32).view(self.rows, self.R_global)
        self.epoch_ctr = torch.zeros(1, dtype=torch.int32, device=device)
        # DSV41_PROJ_MMA_SHARD_FUSED: monotone per-rank counters for the fused split+push
        # kernel, one 128-B cache line (32 u32) per counter: [0, NG)*32 jg arrivals for S=8,
        # [NG, 2*NG)*32 for S=10, rank_done at 2*NG*32, rank_epoch at 2*NG*32+32
        # (NG = R_local/32 = 20 -> 1345/4096 ints used).  Zeroed with the buffer before the
        # init barrier; not part of the precapture snapshot restore (monotone across replays).
        self.ctr = None
        self.ctr_va = None
        if os.environ.get("DSV41_PROJ_MMA_SHARD_FUSED", "0") == "1":
            self.ctr = torch.zeros(4096, dtype=torch.int32, device=device)
            self.ctr_va = int(self.ctr.data_ptr())
        self.buf.zero_()
        torch.cuda.synchronize(device)
        # Every rank's buffer must be zeroed (data + flags) before any rank can push
        # into a peer (precapture warm-ups run at startup and may be skewed).
        import torch.distributed as _dist
        if _dist.is_initialized():
            _dist.barrier(group=group)

    def barrier(self):
        self.hdl.barrier(self.channel)

# ----------------------------------------------------------------------------
# DSV41_DRAFT_HEAD_FUSED (default on since 13.ar.623; 0 restores the torch path): the draft head graph's integer tables, ids
# and pre-verify inputs as one Triton kernel instead of 17 torch elementwise
# kernels + ~10 small D2D copies.  Values are identical to DraftHead.launch's torch
# arithmetic:
#   pos[t] = int32(stage[0] + 1 + t)
#   window_loc[t] = int32(W + t)
#   window_rows[t, j] = int32(floor_mod(stage[0] - j, W))
#   draft_rows[t, d] = int32(W + d)
#   draft_history_len[t] = int32(stage[3])
#   ids[0] = stage[1], ids[t>0] = NOISE (int64)
#   prep.pos[0] = int32(stage[0] + 1); pre.anchor[0] = stage[1]; pre.plen[0] = stage[2]
# Stage is the device copy the graph's H2D copy fills; the descriptors are built
# once in __init__ (nothing allocated or synchronized inside the graph).
@triton.jit
def _dh_tables_kernel(STAGE, SELF_POS, POS_PTRS, WLOC_PTRS, WROWS_PTRS, DROWS_PTRS, HLEN_PTRS,
                      IDS, PREP_POS, PRE_ANCHOR, PRE_PLEN,
                      T: tl.constexpr, W: tl.constexpr, TP: tl.constexpr, TW_N: tl.constexpr,
                      TW_PAD: tl.constexpr, DR_N: tl.constexpr, DR_PAD: tl.constexpr,
                      NOISE: tl.constexpr):
    pid = tl.program_id(0)
    p = tl.load(STAGE + 0)
    offs_t = tl.arange(0, TP)
    mt = offs_t < T
    posv = (p + 1 + offs_t).to(tl.int32)
    if pid == 0:
        tl.store(SELF_POS + offs_t, posv, mask=mt)
        anchor = tl.load(STAGE + 1)
        anchor_v = tl.zeros((TP,), tl.int64) + anchor
        noise = tl.full((TP,), NOISE, tl.int64)
        idsv = tl.where(offs_t == 0, anchor_v, noise)
        tl.store(IDS + offs_t, idsv, mask=mt)
        tl.store(PREP_POS + 0, (p + 1).to(tl.int32))
        tl.store(PRE_ANCHOR + 0, anchor)
        tl.store(PRE_PLEN + 0, tl.load(STAGE + 2))
    else:
        d = pid - 1
        pos_p = tl.load(POS_PTRS + d).to(tl.pointer_type(tl.int32))
        wloc_p = tl.load(WLOC_PTRS + d).to(tl.pointer_type(tl.int32))
        wrows_p = tl.load(WROWS_PTRS + d).to(tl.pointer_type(tl.int32))
        drows_p = tl.load(DROWS_PTRS + d).to(tl.pointer_type(tl.int32))
        hlen_p = tl.load(HLEN_PTRS + d).to(tl.pointer_type(tl.int32))
        tl.store(pos_p + offs_t, posv, mask=mt)
        tl.store(wloc_p + offs_t, W + offs_t, mask=mt)
        offs_tw = tl.arange(0, TW_PAD)
        col = offs_tw % W
        x = p - col
        r = x % W
        r = tl.where(r < 0, r + W, r)
        tl.store(wrows_p + offs_tw, r.to(tl.int32), mask=offs_tw < TW_N)
        offs_dr = tl.arange(0, DR_PAD)
        tl.store(drows_p + offs_dr, W + (offs_dr % 5), mask=offs_dr < DR_N)
        hl = tl.load(STAGE + 3).to(tl.int32)
        tl.store(hlen_p + offs_t, tl.zeros((TP,), tl.int32) + hl, mask=mt)


class DraftHeadTables:
    """Descriptor plan for DraftHead's fused integer tables, ids and pre-verify inputs."""

    def __init__(self, stage, self_pos, atts, ids, prep_pos, pre_anchor, pre_plen, T, W, noise):
        T, W = int(T), int(W)
        def ok(t, dtype, shape):
            return (isinstance(t, torch.Tensor) and t.dtype == dtype and t.is_contiguous()
                    and tuple(t.shape) == tuple(shape))
        if not (isinstance(stage, torch.Tensor) and stage.dtype == torch.int64 and stage.is_contiguous()
                and tuple(stage.shape) == (4,)):
            raise ValueError("DraftHeadTables: bad stage")
        dev = stage.device
        if not ok(self_pos, torch.int32, (T,)):
            raise ValueError("DraftHeadTables: bad self_pos")
        if not ok(ids, torch.int64, (T,)):
            raise ValueError("DraftHeadTables: bad ids")
        if not ok(prep_pos, torch.int32, (1,)):
            raise ValueError("DraftHeadTables: bad prep_pos")
        if not ok(pre_anchor, torch.int64, (1,)) or not ok(pre_plen, torch.int64, (1,)):
            raise ValueError("DraftHeadTables: bad pre anchor/plen")
        if not atts:
            raise ValueError("DraftHeadTables: no draft attention stages")
        pp, wl, wr, dr, hl = [], [], [], [], []
        for a in atts:
            w = a.w
            pos_t, loc_t = w.get("positions"), w.get("window_loc")
            rows_t, dr_t, hl_t = w.get("window_rows"), w.get("draft_rows"), w.get("draft_history_len")
            if not ok(pos_t, torch.int32, (T,)) or not (isinstance(loc_t, torch.Tensor)
                    and loc_t.dtype == torch.int32 and loc_t.is_contiguous() and loc_t.numel() >= T):
                raise ValueError("DraftHeadTables: draft positions/window_loc mismatch")
            if not ok(rows_t, torch.int32, (T, W)) or not ok(dr_t, torch.int32, (T, 5)) or not ok(hl_t, torch.int32, (T,)):
                raise ValueError("DraftHeadTables: draft window_rows/draft_rows/draft_history_len mismatch")
            pp.append(pos_t.data_ptr()); wl.append(loc_t.data_ptr()); wr.append(rows_t.data_ptr())
            dr.append(dr_t.data_ptr()); hl.append(hl_t.data_ptr())
        self.T, self.W, self.na = T, W, len(atts)
        self.stage, self.self_pos, self.ids = stage, self_pos, ids
        self.prep_pos, self.pre_anchor, self.pre_plen = prep_pos, pre_anchor, pre_plen
        self.TP = _next_pow2(T)
        self.TW_N = T * W
        self.TW_PAD = _next_pow2(self.TW_N)
        self.DR_N = T * 5
        self.DR_PAD = _next_pow2(self.DR_N)
        self.pos_ptrs = torch.tensor(pp, dtype=torch.int64, device=dev)
        self.wloc_ptrs = torch.tensor(wl, dtype=torch.int64, device=dev)
        self.wrows_ptrs = torch.tensor(wr, dtype=torch.int64, device=dev)
        self.drows_ptrs = torch.tensor(dr, dtype=torch.int64, device=dev)
        self.hlen_ptrs = torch.tensor(hl, dtype=torch.int64, device=dev)
        self.noise = int(noise)

    def launch(self):
        _dh_tables_kernel[(self.na + 1,)](
            self.stage, self.self_pos, self.pos_ptrs, self.wloc_ptrs, self.wrows_ptrs,
            self.drows_ptrs, self.hlen_ptrs, self.ids, self.prep_pos, self.pre_anchor,
            self.pre_plen, T=self.T, W=self.W, TP=self.TP, TW_N=self.TW_N,
            TW_PAD=self.TW_PAD, DR_N=self.DR_N, DR_PAD=self.DR_PAD, NOISE=self.noise,
            num_warps=4)
