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
    for _fn in ("proj_launch_ws", "proj_launch_ws64", "proj_launch_ws160", "proj_launch_mma"):
        if hasattr(lib, _fn):
            getattr(lib, _fn).restype = ctypes.c_int
            getattr(lib, _fn).argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    if hasattr(lib, "proj_launch_mma_split"):
        lib.proj_launch_mma_split.restype = ctypes.c_int
        lib.proj_launch_mma_split.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
                                              + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_dest_par_launch"):
        lib.proj_combine_push_dest_par_launch.restype = ctypes.c_int
        lib.proj_combine_push_dest_par_launch.argtypes = ([ctypes.c_void_p] * 4
                                                          + [ctypes.c_int] * 10
                                                          + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_mc_par_launch"):
        lib.proj_combine_push_mc_par_launch.restype = ctypes.c_int
        lib.proj_combine_push_mc_par_launch.argtypes = ([ctypes.c_void_p] * 4
                                                        + [ctypes.c_int] * 11
                                                        + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_launch"):
        lib.proj_combine_push_launch.restype = ctypes.c_int
        lib.proj_combine_push_launch.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 10
                                                 + [ctypes.c_void_p])
    if hasattr(lib, "proj_launch_mma16_split"):
        lib.proj_launch_mma16_split.restype = ctypes.c_int
        lib.proj_launch_mma16_split.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
                                                + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_mc_launch"):
        lib.proj_combine_push_mc_launch.restype = ctypes.c_int
        lib.proj_combine_push_mc_launch.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 11
                                                    + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_dest_launch"):
        lib.proj_combine_push_dest_launch.restype = ctypes.c_int
        lib.proj_combine_push_dest_launch.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 10
                                                      + [ctypes.c_void_p])
    if hasattr(lib, "proj_launch_ws2"):
        lib.proj_launch_ws2.restype = ctypes.c_int
        lib.proj_launch_ws2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    if hasattr(lib, "proj_prepare"):
        lib.proj_prepare.restype = ctypes.c_int
        lib.proj_prepare.argtypes = []
        lib.proj_prepare()
    if hasattr(lib, "post_rms_epilogue_launch"):
        lib.post_rms_epilogue_launch.restype = ctypes.c_int
        lib.post_rms_epilogue_launch.argtypes = ([ctypes.c_void_p] * 7
                                                 + [ctypes.c_int] * 3 + [ctypes.c_float]
                                                 + [ctypes.c_int] + [ctypes.c_void_p])
    if hasattr(lib, "proj_launch_mma_split_pf"):
        lib.proj_launch_mma_split_pf.restype = ctypes.c_int
        lib.proj_launch_mma_split_pf.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int] * 5
                                                 + [ctypes.c_void_p])
    if hasattr(lib, "proj_combine_push_mc_rel_launch"):
        lib.proj_combine_push_mc_rel_launch.restype = ctypes.c_int
        lib.proj_combine_push_mc_rel_launch.argtypes = ([ctypes.c_void_p] * 4
                                                        + [ctypes.c_int] * 12
                                                        + [ctypes.c_void_p])
    if hasattr(lib, "proj_mma_split_push_launch"):
        lib.proj_mma_split_push_launch.restype = ctypes.c_int
        lib.proj_mma_split_push_launch.argtypes = ([ctypes.c_void_p] * 7
                                                   + [ctypes.c_int] * 12
                                                   + [ctypes.c_void_p])
    lib._path = path
    _lib = lib
    return lib


class ProjFp8:
    """The fp8 weight layouts plus the launch. w_u8: e4m3 weight viewed as uint8 [R, C] (any device);
    scale: the [R//32, C//32] e8m0 block scales (any device)."""

    def __init__(self, w_u8, scale, dev, shard_rank=None, shard_world=None, R_global=None):
        R, C = w_u8.shape
        # DSV41_PROJ_MMA_SHARD (e2e_decode.py): shard_rank/shard_world/R_global select the
        # TP8 column-sharded MMA form: w_u8/scale hold only this rank's R_local = R_global/world
        # rows (640) and R/32 scale rows (20) of the [5120, 15360] weight; wm packing below
        # is the same [j16][k32][lane][16 B] view of those rows, byte-identical to the slice
        # of the full layout.  Default None keeps the full-shape path unchanged.
        self.shard = (shard_rank is not None or shard_world is not None or R_global is not None)
        if self.shard:
            if shard_rank is None or shard_world is None or R_global is None:
                raise ValueError("proj_fp8: shard needs shard_rank, shard_world and R_global")
            self.shard_rank, self.shard_world, self.R_global = int(shard_rank), int(shard_world), int(R_global)
            if (self.R_global, C) != SHAPE or self.R_global != self.shard_world * R or (R % 32) != 0:
                raise ValueError("proj_fp8 shard: (R_local=%d, C=%d, R_global=%d, world=%d) inconsistent with %s"
                                 % (R, C, self.R_global, self.shard_world, SHAPE))
            if tuple(scale.shape) != (R // 32, C // 32):
                raise ValueError("proj_fp8 shard: scale shape %s != (%d, %d)"
                                 % (tuple(scale.shape), R // 32, C // 32))
        elif (R, C) != SHAPE:
            raise ValueError("proj_fp8: shape %s is not the measured %s" % ((R, C), SHAPE))
        self.lib = load()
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
        # DSV41_PROJ_FP8_MMA=1: tensor-core (mma.sync.m16n8k16 f16 pair) projection on the
        # checkpoint's e4m3 weight and per-32x32 fp32 scales.  q stays fp32 in memory and is
        # carried through a two-term f16 split (hi + lo, ~2^-22 relative) with an exact 2^-2
        # power-of-two pre-scale; accuracy is fp32-order noise (~1e-6 relative), not bit-exact.
        # Needs its own packed weight layout (built below) and only touches proj_fp8.so.
        self.use_mma = (os.environ.get("DSV41_PROJ_FP8_MMA", "0") == "1"
                        and hasattr(self.lib, "proj_launch_mma"))
        if self.shard and not self.use_mma:
            raise ValueError("proj_fp8 shard: requires DSV41_PROJ_FP8_MMA=1 and proj_launch_mma")
        self.R, self.C = R, C
        self.wm = None
        if self.use_mma:
            # mma A-fragment layout [j16=R/16][k32=C/32][lane=32][16 B]: lane = 4*gid + tig,
            # words a0..a3 = W[16*j16 + {gid, gid+8}, 32*k32 + {0, 16} + 4*tig + 0..3] (see proj_fp8.cu)
            self.wm = w_u8.detach().to("cpu", non_blocking=False).view(R // 16, 2, 8, C // 32, 2, 4, 4) \
                .permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(-1).to(dev)
        elif self.ws_tm:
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
        S = self.splits(n)
        if self.use_mma:
            rc = self.lib.proj_launch_mma(q.data_ptr(), self.wm.data_ptr(), self.sp.data_ptr(),
                                          partial.data_ptr(), out.data_ptr(), n, S, self.R, self.C,
                                          NT, stream)
            if rc != 0:
                raise RuntimeError("proj_fp8 mma launch failed: %d" % rc)
            return
        use_ws = self.use_ws and (self.ws_ns is None or n in self.ws_ns)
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
            rc = self.lib.proj_launch(q.data_ptr(), self.w16.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                                      out.data_ptr(), n, S, self.R, self.C, NT, stream)
        if rc != 0:
            raise RuntimeError("proj_fp8 launch failed: %d" % rc)

    def run_shard_push(self, q, n, partial, out_local, peer_ptrs, epoch_ctr,
                       my_rank, world, rows, stream, sync_mode=1,
                       push_style=None, push_threads=None, mc_va=None, ctr_va=None):
        """DSV41_PROJ_MMA_SHARD graph path: split-only local MMA projection
        (R = R_local = 640, same per-column arithmetic and split order as the full
        R=5120 launch) followed by proj_combine_push_kernel, which combines the S
        partials in proj_combine_kernel's ascending-s __fadd_rn order and writes
        rank's [n, R_local] slice into every rank's symmetric [rows, R_global]
        buffer at col_off = my_rank * R_local.  sync_mode=1 publishes/waits on
        the release/acquire flag epoch inside the kernel; sync_mode=0 pushes only
        and the caller orders ranks with the symmetric hdl.barrier."""
        if not self.shard:
            raise ValueError("proj_fp8.run_shard_push: ProjFp8 is not column-sharded")
        if not self.use_mma:
            raise ValueError("proj_fp8.run_shard_push: requires the MMA path")
        if q.stride(-1) != 1 or q.stride(0) != self.C or partial.stride(-1) != 1:
            raise ValueError("proj_fp8 shard: bad q/partial layout %s %s" % (q.stride(), partial.stride()))
        if out_local.stride(-1) != 1 or out_local.stride(0) != self.R_global:
            raise ValueError("proj_fp8 shard: bad out_local layout %s" % (out_local.stride(),))
        if not hasattr(self.lib, "proj_launch_mma_split"):
            raise RuntimeError("proj_fp8 shard: shard kernels missing from %s"
                               % getattr(self.lib, "_path", "?"))
        if push_style is None:
            push_style = os.environ.get("DSV41_PROJ_MMA_SHARD_PUSH", "multi").strip() or "multi"
        if push_threads is None:
            push_threads = int(os.environ.get("DSV41_PROJ_MMA_SHARD_PUSH_THREADS", "256") or 256)
        if push_style not in ("multi", "single", "multicast"):
            raise ValueError("proj_fp8 shard: bad push style %r" % (push_style,))
        _push_fn = {"multi": getattr(self.lib, "proj_combine_push_dest_launch", None),
                    "single": getattr(self.lib, "proj_combine_push_launch", None),
                    "multicast": getattr(self.lib, "proj_combine_push_mc_launch", None)}[push_style]
        if os.environ.get("DSV41_PROJ_PUSH_FLAG_PAR", "0") == "1":
            _par = {"multi": "proj_combine_push_dest_par_launch",
                    "multicast": "proj_combine_push_mc_par_launch"}.get(push_style)
            if _par is not None and hasattr(self.lib, _par):
                _push_fn = getattr(self.lib, _par)
        _rel_mode = 0
        _rel_env = os.environ.get("DSV41_PROJ_PUSH_REL", "0").strip().lower()
        if push_style == "multicast" and _rel_env not in ("", "0", "off"):
            if not hasattr(self.lib, "proj_combine_push_mc_rel_launch"):
                raise RuntimeError("proj_fp8 shard: DSV41_PROJ_PUSH_REL requested but the "
                                   "mc_rel symbol is missing from %s"
                                   % getattr(self.lib, "_path", "?"))
            _push_fn = self.lib.proj_combine_push_mc_rel_launch
            _rel_mode = 2 if _rel_env in ("2", "counter") else 1
        if _push_fn is None:
            raise RuntimeError("proj_fp8 shard: %s push kernel missing from %s"
                               % (push_style, getattr(self.lib, "_path", "?")))
        _push_arg2 = None
        _mc_fence_sys = 0
        if push_style == "multicast":
            if not mc_va:
                raise RuntimeError("proj_fp8 shard: multicast push requested but the symmetric "
                                   "allocation has no NVLS multicast address (multicast_ptr=0)")
            _push_arg2 = int(mc_va)
            _mc_fence_sys = (1 if os.environ.get("DSV41_PROJ_MMA_SHARD_MC_FENCE", "gpu") == "sys"
                             else 0)
        S = self.splits(n)
        if partial.numel() < S * n * self.R:
            raise ValueError("proj_fp8 shard: partial has %d < %d elements"
                             % (partial.numel(), S * n * self.R))
        if int(world) != self.shard_world or int(my_rank) < 0 or int(my_rank) >= int(world):
            raise ValueError("proj_fp8 shard: bad rank/world %d/%d (shard world %d)"
                             % (int(my_rank), int(world), self.shard_world))
        if os.environ.get("DSV41_PROJ_MMA_SHARD_FUSED", "0") == "1":
            if not mc_va:
                raise RuntimeError("proj_fp8 shard: fused split+push requested but the symmetric "
                                   "allocation has no NVLS multicast address (multicast_ptr=0)")
            if ctr_va is None:
                raise RuntimeError("proj_fp8 shard: fused split+push needs the ProjShard ctr "
                                   "buffer (target_commit_gpu.ProjShard.ctr_va)")
            if not hasattr(self.lib, "proj_mma_split_push_launch"):
                raise RuntimeError("proj_fp8 shard: fused kernel missing from %s"
                                   % getattr(self.lib, "_path", "?"))
            _fp = int(os.environ.get("DSV41_PROJ_MMA_SHARD_FUSED_P", "4") or 4)
            _mcf = (1 if os.environ.get("DSV41_PROJ_MMA_SHARD_MC_FENCE", "gpu") == "sys" else 0)
            rc = self.lib.proj_mma_split_push_launch(
                q.data_ptr(), self.wm.data_ptr(), self.sp.data_ptr(), partial.data_ptr(),
                int(ctr_va), int(mc_va), out_local.data_ptr(),
                n, S, self.R, self.R_global, self.C, int(my_rank) * self.R, int(my_rank),
                int(world), int(rows), int(sync_mode), int(_fp), int(_mcf), stream)
            if rc != 0:
                raise RuntimeError("proj_fp8 shard fused split+push launch failed: %d" % rc)
            return
        _split16 = (os.environ.get("DSV41_PROJ_MMA_SHARD_SPLIT16", "0") == "1"
                    and hasattr(self.lib, "proj_launch_mma16_split"))
        _pf_env = os.environ.get("DSV41_PROJ_MMA_SHARD_PF", "0").strip().lower()
        if _pf_env in ("", "0", "off"):
            _pf_env = None
        if _split16:
            _pf = int(os.environ.get("DSV41_PROJ_MMA_SHARD_PREFETCH", "4") or 4)
            rc = self.lib.proj_launch_mma16_split(q.data_ptr(), self.wm.data_ptr(),
                                                  self.sp.data_ptr(), partial.data_ptr(),
                                                  n, S, self.R, self.C, _pf, stream)
        elif _pf_env is not None:
            if not hasattr(self.lib, "proj_launch_mma_split_pf"):
                raise RuntimeError("proj_fp8 shard: DSV41_PROJ_MMA_SHARD_PF requested but the "
                                   "split_pf symbol is missing from %s"
                                   % getattr(self.lib, "_path", "?"))
            _pfv = 4 if _pf_env in ("1", "on") else int(_pf_env)
            rc = self.lib.proj_launch_mma_split_pf(q.data_ptr(), self.wm.data_ptr(),
                                                   self.sp.data_ptr(), partial.data_ptr(),
                                                   n, S, self.R, self.C, _pfv, stream)
        else:
            rc = self.lib.proj_launch_mma_split(q.data_ptr(), self.wm.data_ptr(), self.sp.data_ptr(),
                                                partial.data_ptr(), n, S, self.R, self.C, stream)
        if rc != 0:
            raise RuntimeError("proj_fp8 shard split launch failed: %d" % rc)
        if push_style == "multicast":
            if _rel_mode:
                rc = _push_fn(
                    partial.data_ptr(), _push_arg2, out_local.data_ptr(), epoch_ctr.data_ptr(),
                    n, S, self.R, self.R_global, int(my_rank) * self.R, int(my_rank), int(world),
                    int(rows), int(sync_mode), int(push_threads), int(_rel_mode),
                    int(_mc_fence_sys), stream)
            else:
                rc = _push_fn(
                    partial.data_ptr(), _push_arg2, out_local.data_ptr(), epoch_ctr.data_ptr(),
                    n, S, self.R, self.R_global, int(my_rank) * self.R, int(my_rank), int(world),
                    int(rows), int(sync_mode), int(push_threads), int(_mc_fence_sys), stream)
        else:
            rc = _push_fn(
                partial.data_ptr(), peer_ptrs.data_ptr(), out_local.data_ptr(), epoch_ctr.data_ptr(),
                n, S, self.R, self.R_global, int(my_rank) * self.R, int(my_rank), int(world),
                int(rows), int(sync_mode), int(push_threads), stream)
        if rc != 0:
            raise RuntimeError("proj_fp8 shard combine_push launch failed: %d" % rc)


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
    # DSV41_PROJ_FP8_MMA=1: the tensor-core path is ~fp32-accurate, not bit-exact: check a
    # relative tolerance on n = 1..6 (the default path keeps its bit-exact n = 2..6 gate).
    mma = os.environ.get("DSV41_PROJ_FP8_MMA", "0") == "1"
    ns = range(1, 7) if mma else range(2, 7)
    bad = 0
    worst_rel = worst_mrel = 0.0
    for ii, x in enumerate(inputs):
        for n in ns:
            q = x[:n].contiguous()
            out, part = torch.empty((n, R), device=dev), torch.empty((P.splits(n) * n, R), device=dev)
            P.run(q, n, part, out, stream)
            torch.cuda.synchronize()
            ref = q @ W.t()
            if mma:
                d = (out - ref).float()
                rel = (d.norm() / ref.norm().clamp_min(1e-30)).item()
                mrel = (d.abs().max() / ref.abs().max().clamp_min(1e-30)).item()
                worst_rel, worst_mrel = max(worst_rel, rel), max(worst_mrel, mrel)
                if not (rel < 1e-4 and mrel < 5e-4):
                    bad += 1
                    print("MMA MISMATCH input %d n=%d rel_l2 %.3e max_rel %.3e" % (ii, n, rel, mrel), flush=True)
            elif not torch.equal(out, ref):
                bad += int((out != ref).sum().item())
                print("MISMATCH input %d n=%d" % (ii, n), flush=True)
    if mma:
        print("mma worst rel_l2 %.3e max_rel %.3e" % (worst_rel, worst_mrel), flush=True)
    print("inputs %d n=%s TOTAL_BAD %d" % (len(inputs), "1..6" if mma else "2..6", bad), flush=True)
    print("rc=0" if bad == 0 else "rc=1", flush=True)
    sys.exit(0 if bad == 0 else 1)
