"""Bit-exact fp8 projection for the post-verify graph (accepted rows n >= 2).

Replaces `qd6[:n] @ W_PROJ.t()` (cuBLAS, fp32 W read at ~2.5 TB/s) by a two-kernel split-K on the checkpoint's
e4m3 weight and per-32x32 fp32 scales, with cuBLAS's accumulation order for this shape (see proj_fp8.cu), so the
output is bit-identical. n == 1 stays on cuBLAS (its accumulation order is a different one).

The module is built once from proj_fp8.cu with the same flags as the static layers (nvcc -O3 -std=c++17, sm_103a)
and cached by the sha256 of the source + flags + nvcc version under MIRAGE_STATIC_BUILD_CACHE/proj_fp8.

`python proj_fp8.py <checkpoint-dir>` is the unit test: real weight, real /tmp/probe_data.pt qd6 rows and 24
synthetic inputs, full [n, R] outputs for n = 2..6 against cuBLAS (torch.equal).
"""
import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "proj_fp8.cu")
_FLAGS = ["-O3", "-std=c++17", "-shared", "-Xcompiler=-fPIC"]
if os.environ.get("DSV41_PROJ_FP8_NO_PREFETCH", "0") == "1":
    # A/B escape hatch: restore the original single-load loop (same arithmetic).
    _FLAGS = _FLAGS + ["-DPROJ_NO_PREFETCH=1"]
if os.environ.get("DSV41_PROJ_FP8_TM", "0") == "1":
    # DSV41_PROJ_FP8_TM=1: tile-major weight layout [tile128][kt][128][16] (kernel and
    # ProjFp8.__init__ must agree; the flag is part of the build-cache key).
    _FLAGS = _FLAGS + ["-DPROJ_TM_LAYOUT=1"]


def _arch_flags():
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"{major}{minor}a" if major >= 9 else f"{major}{minor}"
    except Exception:
        arch = "90a"
    return ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]
SHAPE = (5120, 15360)          # the shape whose cuBLAS accumulation order was measured and reproduced
NT = 128                       # output columns per CTA (isolated timing: 64/128 best)
_lib = None


def _nvcc():
    """nvcc on PATH as for the static layers; else the toolkit the tree is built with."""
    return shutil.which("nvcc") or "/usr/local/cuda-13.5/bin/nvcc"


def _so_path():
    with open(_SRC, "rb") as f:
        body = f.read()
    try:
        ver = subprocess.run([_nvcc(), "--version"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        ver = ""
    h = hashlib.sha256(body + "|".join(_FLAGS + _arch_flags()).encode() + b"|" + ver.encode()).hexdigest()[:16]
    cache = os.environ.get("MIRAGE_STATIC_BUILD_CACHE")
    if cache:
        os.makedirs(os.path.join(cache, "proj_fp8"), exist_ok=True)
        return os.path.join(cache, "proj_fp8", "proj_fp8_%s.so" % h), True
    return os.path.join(tempfile.gettempdir(), "proj_fp8_%d_%s.so" % (os.getpid(), h)), False


def load():
    """Build (once per source revision, under a lock shared by the ranks) and bind proj_launch."""
    global _lib
    if _lib is not None:
        return _lib
    path, shared = _so_path()
    if shared:
        lock = open(path + ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            need = not os.path.exists(path)
        except OSError:
            need = True
    else:
        lock, need = None, True
    if need:
        tmp = path + ".%d.tmp" % os.getpid()
        r = subprocess.run([_nvcc()] + _FLAGS + _arch_flags() + [_SRC, "-o", tmp], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("proj_fp8 nvcc failed:\n%s%s" % (r.stdout[-2000:], r.stderr[-4000:]))
        shutil.copyfile(tmp, path + ".tmp.%d" % os.getpid())
        os.replace(path + ".tmp.%d" % os.getpid(), path)
        os.remove(tmp)
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    lib = ctypes.CDLL(path)
    lib.proj_launch.restype = ctypes.c_int
    lib.proj_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    for _fn in ("proj_launch_ws", "proj_launch_ws64", "proj_launch_ws160"):
        if hasattr(lib, _fn):
            getattr(lib, _fn).restype = ctypes.c_int
            getattr(lib, _fn).argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    if hasattr(lib, "proj_launch_ws2"):
        lib.proj_launch_ws2.restype = ctypes.c_int
        lib.proj_launch_ws2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    if hasattr(lib, "proj_launch_opt"):
        lib.proj_launch_opt.restype = ctypes.c_int
        lib.proj_launch_opt.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    if hasattr(lib, "proj_launch_dyn"):
        lib.proj_launch_dyn.restype = ctypes.c_int
        lib.proj_launch_dyn.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p])
    if hasattr(lib, "proj_launch_dyn_sq"):
        lib.proj_launch_dyn_sq.restype = ctypes.c_int
        lib.proj_launch_dyn_sq.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p])
    if hasattr(lib, "proj_dyn_prepare"):
        lib.proj_dyn_prepare.restype = ctypes.c_int
        lib.proj_dyn_prepare.argtypes = []
    if hasattr(lib, "proj_prepare"):
        lib.proj_prepare.restype = ctypes.c_int
        lib.proj_prepare.argtypes = []
        lib.proj_prepare()
    lib._path = path
    _lib = lib
    return lib


class ProjFp8:
    """The fp8 weight layouts plus the launch. w_u8: e4m3 weight viewed as uint8 [R, C] (any device);
    scale: the [R//32, C//32] e8m0 block scales (any device)."""

    def __init__(self, w_u8, scale, dev):
        R, C = w_u8.shape
        if (R, C) != SHAPE:
            raise ValueError("proj_fp8: shape %s is not the measured %s" % ((R, C), SHAPE))
        self.lib = load()
        # DSV41_PROJ_DYN_OCC3 (default off): configure the dyn projection kernel for a 59392 B dynamic
        # shared-memory request once, before any CUDA graph capture (caps occupancy at 3 CTAs/SM).
        self._occ3_rc = 0
        if hasattr(self.lib, "proj_dyn_prepare"):
            try:
                import torch
                with torch.cuda.device(dev):
                    self._occ3_rc = int(self.lib.proj_dyn_prepare())
            except Exception:
                self._occ3_rc = -1
        # DSV41_PROJ_FP8_WS=1: the warp-specialised producer/consumer split kernel
        # (same arithmetic, same bits; falls back to proj_launch when not eligible).
        self.use_ws = (os.environ.get("DSV41_PROJ_FP8_WS", "0") == "1"
                       and hasattr(self.lib, "proj_launch_ws"))
        # DSV41_PROJ_FP8_WS_NS: optional comma list of n values that use the WS kernel (e.g. "1,2,3,4,5"
        # keeps the old split kernel for n=6 when it measures faster); default = all n.
        _ns = os.environ.get("DSV41_PROJ_FP8_WS_NS", "").strip()
        self.ws_ns = set(int(v) for v in _ns.split(",") if v.strip()) if _ns else None
        # DSV41_PROJ_FP8_WS_NT64 / _NT160: wider-grid WS instantiations (same arithmetic/chunk order;
        # NT=64 fits n=2..5 and n=1 at 640 CTAs in one wave; NT=160 is for n=6 at 320 CTAs, 1.24 balance).
        self.ws_nt64 = os.environ.get("DSV41_PROJ_FP8_WS_NT64", "0") == "1"
        self.ws_nt160 = os.environ.get("DSV41_PROJ_FP8_WS_NT160", "0") == "1"
        # DSV41_PROJ_FP8_CB=1|2|4: columns per consumer/producer thread (each thread handles CB
        # adjacent 128-column tiles and reuses the shared-memory q tile across them; same fmaf
        # order per output column, bit-identical).  DSV41_PROJ_FP8_CB_NS restricts the n values
        # (comma list, e.g. "4,5,6"; the others keep CB=1).
        self.ws_cb = int(os.environ.get("DSV41_PROJ_FP8_CB", "1") or 1)
        if self.ws_cb not in (1, 2, 4):
            raise ValueError("DSV41_PROJ_FP8_CB: expected 1, 2 or 4")
        _cbns = os.environ.get("DSV41_PROJ_FP8_CB_NS", "").strip()
        self.ws_cb_ns = set(int(v) for v in _cbns.split(",") if v.strip()) if _cbns else None
        # DSV41_PROJ_FP8_TM=1: tile-major weight layout [tile128][kt][128][16] (built when the
        # module is compiled with -DPROJ_TM_LAYOUT=1; uses the same 128-column tile indexing for
        # every CB, so CB per-n gating still works with one layout).
        self.ws_tm = os.environ.get("DSV41_PROJ_FP8_TM", "0") == "1"
        self.ws2 = hasattr(self.lib, "proj_launch_ws2")
        # DSV41_PROJ_N4_OPT (default ON since ar718 combo; env "0" disables): register-lean bit-identical kernel for the default split-K
        # path (proj_launch_opt; same arithmetic, split schedule and combine as proj_launch,
        # lower live register set and low-occupancy launch bounds).  _NS optionally restricts
        # the n values (comma list, default all); _NT selects 64 or 128 columns per CTA
        # (default NT=128, the same grid as proj_launch).  Not used on the WS/CB/TM paths.
        self.n4_opt = os.environ.get("DSV41_PROJ_N4_OPT", "1") not in ("", "0")
        _ons = os.environ.get("DSV41_PROJ_N4_OPT_NS", "").strip()
        self.n4_opt_ns = set(int(v) for v in _ons.split(",") if v.strip()) if _ons else None
        _ont = os.environ.get("DSV41_PROJ_N4_OPT_NT", "").strip()
        self.n4_opt_nt = int(_ont) if _ont else NT
        if self.n4_opt_nt not in (64, 128):
            raise ValueError("DSV41_PROJ_N4_OPT_NT: expected 64 or 128")
        self.R, self.C = R, C
        if self.ws_tm:
            self.w16 = w_u8.detach().to("cpu", non_blocking=False).view(R // 128, 128, C // 16, 16) \
                .permute(0, 2, 1, 3).contiguous().view(-1).to(dev)   # w16TM[((tile*KT+kt)*128+col)*16+k16]
        else:
            self.w16 = w_u8.detach().to("cpu", non_blocking=False).view(R, C // 16, 16).permute(1, 0, 2).contiguous() \
                .view(-1).to(dev)                      # w16[(kt*R + j)*16 + k16] = W[j][16*kt + k16]
        self.sp = scale.detach().float().contiguous().to(dev)   # sp[(j//32)*(C//32) + k//32]

    @staticmethod
    def splits(n):
        return 10 if n == 6 else 8

    def run(self, q, n, partial, out, stream):
        """q [>=n][C] fp32 (row stride C, last dim contiguous), partial [>= S*n][R], out [>=n][R];
        stream = torch.cuda.current_stream(dev).cuda_stream (the graph capture stream during capture)."""
        if q.stride(-1) != 1 or q.stride(0) != self.C or partial.stride(-1) != 1 or out.stride(-1) != 1:
            raise ValueError("proj_fp8: bad layout q %s partial %s out %s" %
                             (q.stride(), partial.stride(), out.stride()))
        use_ws = self.use_ws and (self.ws_ns is None or n in self.ws_ns)
        S = self.splits(n)
        _cb_n = (self.ws_cb if (self.ws_cb_ns is None or n in self.ws_cb_ns) else 1)
        use_cb = self.ws2 and (self.ws_tm or _cb_n != 1)
        if use_cb:
            rc = self.lib.proj_launch_ws2(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(),
                                          partial.data_ptr(), out.data_ptr(), n, S, self.R, self.C,
                                          NT, _cb_n, int(self.ws_tm), stream)
            if rc != 0:
                raise RuntimeError("proj_fp8 ws2 launch failed: %d" % rc)
        elif use_ws:
            fn, nt = self.lib.proj_launch_ws, NT
            if self.ws_nt64 and n != 6 and hasattr(self.lib, "proj_launch_ws64"):
                fn, nt = self.lib.proj_launch_ws64, 64
            elif self.ws_nt160 and n == 6 and hasattr(self.lib, "proj_launch_ws160"):
                fn, nt = self.lib.proj_launch_ws160, 160
            rc = fn(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                    out.data_ptr(), n, S, self.R, self.C, nt, stream)
            if rc in (-3, -4):
                fn, nt = self.lib.proj_launch_ws, NT
                rc = fn(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                        out.data_ptr(), n, S, self.R, self.C, nt, stream)
            if rc in (-3, -4) and n != 1:
                rc = self.lib.proj_launch(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                                          out.data_ptr(), n, S, self.R, self.C, NT, stream)
        else:
            if (self.n4_opt and hasattr(self.lib, "proj_launch_opt")
                    and (self.n4_opt_ns is None or n in self.n4_opt_ns)):
                rc = self.lib.proj_launch_opt(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(),
                                              partial.data_ptr(), out.data_ptr(), n, S, self.R, self.C,
                                              self.n4_opt_nt, stream)
            else:
                rc = self.lib.proj_launch(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                                          out.data_ptr(), n, S, self.R, self.C, NT, stream)
        if rc != 0:
            raise RuntimeError("proj_fp8 launch failed: %d" % rc)

    def dyn_supported(self):
        # DSV41_POST_FIXED_OPT: the fixed-shape device-n launch needs the default per-n split kernel semantics
        # (the warp-specialised / CB / tile-major variants are separate env experiments).
        return bool(hasattr(self.lib, "proj_launch_dyn") and not self.use_ws
                    and self.ws_cb == 1 and not self.ws_tm)

    def dyn_sq_supported(self):
        # DSV41_POST_COMBINE_SQUARE: the rebuilt library exports proj_launch_dyn_sq (combine+square fusion).
        return bool(hasattr(self.lib, "proj_launch_dyn_sq") and self.dyn_supported())

    def run_dyn(self, q, out_ids, draft_ids, cap, hcnt, k_dev, n_dev, partial, out, stream, sq=None):
        """DSV41_POST_FIXED_OPT: fixed launch (grid (R/128, 10), max shmem).  The split kernel derives
        k (leading accepted drafts, clamped to cap[0]-1 when cap is not None) and n = k+1 from the
        device argmax / draft ids itself (same rule as dpost_dispatch_kernel), writes k_dev/n_dev and
        advances HCNT by n from block (0,0).  Bit-identical to run(q, n, ...) for n = 2..6 and a no-op
        for n < 2; partial layout is per-n (partial[(split*n + i)*R + j]).  q [>=6][C] fp32, out >=6xR."""
        import torch
        for _t, _name in ((hcnt, "hcnt"), (k_dev, "k_dev"), (n_dev, "n_dev")):
            if not (isinstance(_t, torch.Tensor) and _t.is_contiguous() and _t.numel() == 1
                    and _t.device == q.device):
                raise ValueError("proj_fp8: bad %s" % _name)
        if hcnt.dtype != torch.int64 or k_dev.dtype != torch.int32 or n_dev.dtype != torch.int32:
            raise ValueError("proj_fp8: bad dyn scalar dtypes")
        if out_ids.dtype not in (torch.int32, torch.int64) or not out_ids.is_contiguous():
            raise ValueError("proj_fp8: bad out_ids")
        if draft_ids.dtype != torch.int64 or not draft_ids.is_contiguous():
            raise ValueError("proj_fp8: bad draft_ids")
        if cap is not None and not (isinstance(cap, torch.Tensor) and cap.dtype == torch.int32
                                    and cap.is_contiguous() and cap.numel() >= 1 and cap.device == q.device):
            raise ValueError("proj_fp8: bad cap")
        if q.stride(-1) != 1 or q.stride(0) != self.C or partial.stride(-1) != 1 or out.stride(-1) != 1:
            raise ValueError("proj_fp8: bad layout q %s partial %s out %s" %
                             (q.stride(), partial.stride(), out.stride()))
        if q.shape[0] < 6 or out.shape[0] < 6:
            raise ValueError("proj_fp8: dyn launch needs 6-row q/out buffers")
        if sq is not None:
            if not (isinstance(sq, torch.Tensor) and sq.dtype == torch.float32 and sq.is_contiguous()
                    and tuple(sq.shape) == tuple(out.shape)):
                raise ValueError("proj_fp8: bad sq for dyn launch")
        out_i64 = 1 if out_ids.dtype == torch.int64 else 0
        cap_ptr = ctypes.c_void_p(int(cap.data_ptr())) if cap is not None else ctypes.c_void_p(0)
        if sq is not None and hasattr(self.lib, "proj_launch_dyn_sq"):
            rc = self.lib.proj_launch_dyn_sq(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(),
                                             partial.data_ptr(), out.data_ptr(), sq.data_ptr(),
                                             out_ids.data_ptr(), out_i64, draft_ids.data_ptr(),
                                             int(draft_ids.numel()), cap_ptr,
                                             hcnt.data_ptr(), k_dev.data_ptr(), n_dev.data_ptr(),
                                             self.R, self.C, NT, int(stream))
        else:
            rc = self.lib.proj_launch_dyn(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(),
                                          partial.data_ptr(), out.data_ptr(),
                                          out_ids.data_ptr(), out_i64, draft_ids.data_ptr(),
                                          int(draft_ids.numel()), cap_ptr,
                                          hcnt.data_ptr(), k_dev.data_ptr(), n_dev.data_ptr(),
                                          self.R, self.C, NT, int(stream))
        if rc != 0:
            raise RuntimeError("proj_fp8 dyn launch failed: %d" % rc)


if __name__ == "__main__":
    import torch
    from safetensors import safe_open
    ck = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
    import json
    idx = json.load(open(os.path.join(ck, "model.safetensors.index.json")))["weight_map"]
    dev = torch.device("cuda:0")
    with safe_open(os.path.join(ck, idx["mtp.0.main_proj.weight"]), "pt") as h:
        w_u8 = h.get_slice("mtp.0.main_proj.weight")[:].view(torch.uint8)
    with safe_open(os.path.join(ck, idx["mtp.0.main_proj.scale"]), "pt") as h:
        sc = h.get_slice("mtp.0.main_proj.scale")[:].float()
    R, C = w_u8.shape
    W = (w_u8.view(torch.float8_e4m3fn).float().view(R // 32, 32, C // 32, 32) * sc[:, None, :, None]).reshape(R, C).to(dev)
    P = ProjFp8(w_u8, sc, dev)
    print("lib", P.lib._path, flush=True)
    pd = torch.load("/tmp/probe_data.pt", weights_only=False)
    real = pd["qd6"].to(dev)
    std = real.std().item()
    inputs = [real] + [(torch.randn((6, C), generator=torch.Generator().manual_seed(100 + i)).to(dev) * std *
                        (0.1 if i % 4 == 0 else 3.0 if i % 4 == 1 else 1.0)) for i in range(24)]
    stream = torch.cuda.current_stream(dev).cuda_stream
    bad = 0
    for ii, x in enumerate(inputs):
        for n in range(2, 7):
            q = x[:n].contiguous()
            out, part = torch.empty((n, R), device=dev), torch.empty((P.splits(n) * n, R), device=dev)
            P.run(q, n, part, out, stream)
            torch.cuda.synchronize()
            if not torch.equal(out, q @ W.t()):
                bad += int((out != q @ W.t()).sum().item())
                print("MISMATCH input %d n=%d" % (ii, n), flush=True)
    if "--dyn" in sys.argv:
        # DSV41_POST_FIXED_OPT unit: fixed-shape dyn launch (grid (R/128, 10), max shmem, local k/n)
        # vs cuBLAS for every n = 2..6 (full [n, R] tensor identical) and n = 1 no-op, plus the HCNT add.
        bad_d = 0
        dt_d = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int64, device=dev)
        for ii, x in enumerate(inputs):
            q6 = x[:6].contiguous()
            for n in range(2, 7):
                out_ids = torch.tensor([11, 22, 33, 44, 55, 66], dtype=torch.int32, device=dev)
                out_ids[:n - 1] = dt_d[:n - 1]
                if n - 1 < 5:
                    out_ids[n - 1] = 999          # first mismatch at index n-1 -> k = n-1
                hcnt = torch.tensor([100], dtype=torch.int64, device=dev)
                k_dev = torch.zeros(1, dtype=torch.int32, device=dev)
                n_dev = torch.zeros(1, dtype=torch.int32, device=dev)
                out_d = torch.empty((6, R), device=dev)
                part_d = torch.empty((10 * 6, R), device=dev)
                P.run_dyn(q6, out_ids, dt_d, None, hcnt, k_dev, n_dev, part_d, out_d, stream)
                torch.cuda.synchronize()
                ref = q6[:n] @ W.t()
                if (not torch.equal(out_d[:n], ref) or int(k_dev.item()) != n - 1
                        or int(n_dev.item()) != n or int(hcnt.item()) != 100 + n):
                    bad_d += 1
                    print("DYN MISMATCH input %d n=%d k=%d n=%d hcnt=%d" % (
                        ii, n, int(k_dev), int(n_dev), int(hcnt)), flush=True)
        out_ids = torch.tensor([99, 99, 99, 99, 99, 99], dtype=torch.int32, device=dev)
        n_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        k_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        hcnt = torch.tensor([100], dtype=torch.int64, device=dev)
        q6 = inputs[0][:6].contiguous()
        out_s = torch.full((6, R), 7.0, device=dev)
        part_s = torch.full((10 * 6, R), 3.0, device=dev)
        P.run_dyn(q6, out_ids, dt_d, None, hcnt, k_dev, n_dev, part_s, out_s, stream)
        torch.cuda.synchronize()
        if not torch.equal(out_s, torch.full((6, R), 7.0, device=dev)):
            bad_d += int((out_s != 7.0).sum().item())
        if not torch.equal(part_s, torch.full((10 * 6, R), 3.0, device=dev)):
            bad_d += int((part_s != 3.0).sum().item())
        if int(n_dev.item()) != 1 or int(k_dev.item()) != 0 or int(hcnt.item()) != 101:
            bad_d += 1
        print("DYN inputs %d n=2..6 + n=1 noop TOTAL_BAD %d" % (len(inputs), bad_d), flush=True)
        bad += bad_d
    print("inputs %d n=2..6 TOTAL_BAD %d" % (len(inputs), bad), flush=True)
    opt_bad = 0
    if hasattr(P.lib, "proj_launch_opt"):
        extra = [torch.randn((6, C), generator=torch.Generator().manual_seed(700 + i)).to(dev) * std * s
                 for i, s in enumerate((0.5, 1.0, 4.0, 64.0, 1e-3, 1e3, 0.0, 1.0))]
        for ii, x in enumerate(inputs + extra):
            for n in range(1, 7):
                q = x[:n].contiguous()
                S = P.splits(n)
                o0, o1 = torch.empty((n, R), device=dev), torch.empty((n, R), device=dev)
                p0, p1 = torch.empty((S * n, R), device=dev), torch.empty((S * n, R), device=dev)
                rc0 = P.lib.proj_launch(q.data_ptr(), P.w16.data_ptr(), P.sp.data_ptr(),
                                        p0.data_ptr(), o0.data_ptr(), n, S, R, C, NT, stream)
                rc1 = P.lib.proj_launch_opt(q.data_ptr(), P.w16.data_ptr(), P.sp.data_ptr(),
                                            p1.data_ptr(), o1.data_ptr(), n, S, R, C,
                                            P.n4_opt_nt, stream)
                torch.cuda.synchronize()
                if (rc0 != 0 or rc1 != 0
                        or not torch.equal(o0.view(torch.int32), o1.view(torch.int32))
                        or not torch.equal(p0.view(torch.int32), p1.view(torch.int32))):
                    opt_bad += 1
                    print("OLD/NEW MISMATCH input %d n=%d rc %d %d" % (ii, n, rc0, rc1), flush=True)
        print("inputs %d n=1..6 old-vs-new partial+out bitwise bad %d" % (len(inputs) + len(extra), opt_bad), flush=True)
    print("rc=0" if (bad == 0 and opt_bad == 0) else "rc=1", flush=True)
    sys.exit(0 if (bad == 0 and opt_bad == 0) else 1)
