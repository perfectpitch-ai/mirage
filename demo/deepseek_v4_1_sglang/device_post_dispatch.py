"""DSV41_DEVICE_DISPATCHED_POST: Python binding to the device-dispatched post-verify graph helper.

`device_post_dispatch.cu` is compiled once with nvcc into a cached .so (the same pattern as proj_fp8.py and
preverify_fused.py).  `DevicePostDispatch` wraps the C API:
  dpost_create(child_graphs, out_ids, draft_ids, k_dev, device)
  dpost_launch(state, stream)
  dpost_destroy(state)
The six child graphs are device_chain_graph.PostVerify's per-n device-input graphs (captured with
torch.cuda.CUDAGraph(keep_graph=True), so raw_cuda_graph() stays live).  They are embedded as the switch
bodies; the dispatch kernel computes k from the device argmax / draft ids, writes k_dev and sets the
conditional handle, so no host read of k is needed before the post graph is queued.  pos_dev is written by a
4-byte pinned H2D copy queued on the main stream ahead of the graph launch.
"""
import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "device_post_dispatch.cu")
_FLAGS = ["-O3", "-std=c++17", "-shared", "-Xcompiler=-fPIC"]

# SASS6_POST_DISPATCH (default OFF; env "1" enables): inject a branchless parallel-load compare for the
# serving ndraft==5 shape into the dispatch kernel source. Unset/0 leaves the .cu bytes, _FLAGS and the
# build-cache key byte-identical to the baseline.
_SASS6_POST_DISPATCH = os.environ.get("DSV41_SASS6_POST_DISPATCH", "1") not in ("", "0")
_S6_OLD_LOOP = """  int k = 0;
  for (int j = 0; j < ndraft; ++j) {
    long long o = out_i64 ? (long long)((const int64_t*)out_ids)[j]
                          : (long long)((const int32_t*)out_ids)[j];
    long long d = (long long)((const int64_t*)draft_ids)[j];
    if (o == d) ++k;
    else break;
  }
"""
_S6_NEW_LOOP = """  int k = 0;
  if (ndraft == 5) {
    long long o0, o1, o2, o3, o4, d0, d1, d2, d3, d4;
    if (out_i64) {
      const int64_t* oo = (const int64_t*)out_ids;
      const int64_t* dd = (const int64_t*)draft_ids;
      o0 = (long long)oo[0]; o1 = (long long)oo[1]; o2 = (long long)oo[2]; o3 = (long long)oo[3]; o4 = (long long)oo[4];
      d0 = (long long)dd[0]; d1 = (long long)dd[1]; d2 = (long long)dd[2]; d3 = (long long)dd[3]; d4 = (long long)dd[4];
    } else {
      const int32_t* oo = (const int32_t*)out_ids;
      const int64_t* dd = (const int64_t*)draft_ids;
      o0 = (long long)oo[0]; o1 = (long long)oo[1]; o2 = (long long)oo[2]; o3 = (long long)oo[3]; o4 = (long long)oo[4];
      d0 = (long long)dd[0]; d1 = (long long)dd[1]; d2 = (long long)dd[2]; d3 = (long long)dd[3]; d4 = (long long)dd[4];
    }
    int m = (o0 == d0) ? 1 : 0;
    k = m;
    m = m & ((o1 == d1) ? 1 : 0); k += m;
    m = m & ((o2 == d2) ? 1 : 0); k += m;
    m = m & ((o3 == d3) ? 1 : 0); k += m;
    m = m & ((o4 == d4) ? 1 : 0); k += m;
  } else {
    for (int j = 0; j < ndraft; ++j) {
      long long o = out_i64 ? (long long)((const int64_t*)out_ids)[j]
                            : (long long)((const int32_t*)out_ids)[j];
      long long d = (long long)((const int64_t*)draft_ids)[j];
      if (o == d) ++k;
      else break;
    }
  }
"""


def _source_body():
    with open(_SRC, "rb") as f:
        body = f.read()
    if _SASS6_POST_DISPATCH:
        old = _S6_OLD_LOOP.encode()
        if body.count(old) != 1:
            raise RuntimeError("SASS6_POST_DISPATCH: dispatch loop anchor missing/duplicated")
        body = body.replace(old, _S6_NEW_LOOP.encode())
    return body


def _nvcc():
    return shutil.which("nvcc") or "/usr/local/cuda-13.5/bin/nvcc"


def _arch_flags():
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"{major}{minor}a" if major >= 9 else f"{major}{minor}"
    except Exception:
        arch = "103a"
    return ["-gencode", f"arch=compute_{arch},code=sm_{arch}"]


def _so_path():
    body = _source_body()
    try:
        ver = subprocess.run([_nvcc(), "--version"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        ver = ""
    h = hashlib.sha256(body + "|".join(_FLAGS + _arch_flags()).encode() + b"|" + ver.encode()).hexdigest()[:16]
    cache = os.environ.get("MIRAGE_STATIC_BUILD_CACHE")
    if cache:
        os.makedirs(os.path.join(cache, "device_post_dispatch"), exist_ok=True)
        return os.path.join(cache, "device_post_dispatch", "device_post_dispatch_%s.so" % h), True
    return os.path.join(tempfile.gettempdir(), "device_post_dispatch_%d_%s.so" % (os.getpid(), h)), False


_lib = None


def load():
    """Build (once per source revision, under a lock shared by the ranks) and bind the dpost_* entries."""
    global _lib
    if _lib is not None:
        return _lib
    path, shared = _so_path()
    if shared:
        lock = open(path + ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        need = not os.path.exists(path)
    else:
        lock, need = None, True
    if need:
        tmp = path + ".%d.tmp" % os.getpid()
        _src_path = _SRC
        _tmp_cu = None
        if _SASS6_POST_DISPATCH:
            _tmp_cu = path + ".%d.cu" % os.getpid()
            with open(_tmp_cu, "wb") as _f:
                _f.write(_source_body())
            _src_path = _tmp_cu
        r = subprocess.run([_nvcc()] + _FLAGS + _arch_flags() + [_src_path, "-o", tmp],
                           capture_output=True, text=True)
        if _tmp_cu is not None:
            try:
                os.remove(_tmp_cu)
            except OSError:
                pass
        if r.returncode != 0:
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
            raise RuntimeError("device_post_dispatch nvcc failed:\n%s%s" % (r.stdout[-2000:], r.stderr[-4000:]))
        shutil.copyfile(tmp, path + ".tmp.%d" % os.getpid())
        os.replace(path + ".tmp.%d" % os.getpid(), path)
        os.remove(tmp)
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    lib = ctypes.CDLL(path)
    lib.dpost_create.restype = ctypes.c_void_p
    lib.dpost_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int)]
    lib.dpost_launch.restype = ctypes.c_int
    lib.dpost_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.dpost_destroy.restype = None
    lib.dpost_destroy.argtypes = [ctypes.c_void_p]
    lib.dpost_error_string.restype = ctypes.c_char_p
    lib.dpost_error_string.argtypes = [ctypes.c_int]
    if hasattr(lib, "dpost_kn_launch"):
        lib.dpost_kn_launch.restype = ctypes.c_int
        lib.dpost_kn_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_void_p]
    _lib = lib
    return lib


def kn_launch(k_dev, n_dev, out_ids, draft_ids, cap, device, stream):
    import torch
    # DSV41_POST_FIXED_OPT: launch dpost_kn_kernel on `stream` (graph-capturable) to fill k_dev / n_dev.
    lib = load()
    if not hasattr(lib, "dpost_kn_launch"):
        raise RuntimeError("device_post_dispatch: dpost_kn_launch unavailable")
    if cap is not None and (not isinstance(cap, torch.Tensor) or cap.dtype != torch.int32
                            or not cap.is_contiguous() or cap.numel() < 1):
        raise ValueError("kn_launch: cap must be a contiguous int32 tensor (>=1 elem)")
    out_i64 = 1 if out_ids.dtype == torch.int64 else 0
    cap_ptr = ctypes.c_void_p(int(cap.data_ptr())) if cap is not None else ctypes.c_void_p(0)
    rc = lib.dpost_kn_launch(ctypes.c_void_p(int(k_dev.data_ptr())), ctypes.c_void_p(int(n_dev.data_ptr())),
                             ctypes.c_void_p(int(out_ids.data_ptr())), out_i64,
                             ctypes.c_void_p(int(draft_ids.data_ptr())), int(draft_ids.numel()),
                             cap_ptr, int(device), ctypes.c_void_p(int(stream)))
    if rc != 0:
        msg = lib.dpost_error_string(rc).decode("utf-8", "replace")
        raise RuntimeError("dpost_kn_launch failed rc=%d: %s" % (rc, msg))


class DevicePostDispatch:
    """Owns the parent switch graph (dispatch kernel -> conditional node over the per-n post graphs)."""

    def __init__(self, child_graphs, out_ids, draft_ids, k_dev, device, cap=None):
        if not child_graphs:
            raise ValueError("DevicePostDispatch: no child graphs")
        import torch
        for t in (out_ids, draft_ids, k_dev):
            if not hasattr(t, "data_ptr"):
                raise ValueError("DevicePostDispatch: expected tensors for the device inputs")
        if out_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("DevicePostDispatch: out_ids must be int32 or int64")
        if cap is not None:
            if (not isinstance(cap, torch.Tensor) or cap.dtype != torch.int32
                    or not cap.is_contiguous() or cap.numel() < 1):
                raise ValueError("DevicePostDispatch: cap must be a contiguous int32 tensor (>=1 elem)")
        self._lib = load()
        n = len(child_graphs)
        arr = (ctypes.c_void_p * n)(*[int(g) for g in child_graphs])
        out_i64 = 1 if out_ids.dtype == torch.int64 else 0
        rc = ctypes.c_int(0)
        cap_ptr = (ctypes.c_void_p(int(cap.data_ptr())) if cap is not None
                   else ctypes.c_void_p(0))
        ptr = self._lib.dpost_create(arr, n,
                                     ctypes.c_void_p(int(out_ids.data_ptr())), out_i64,
                                     ctypes.c_void_p(int(draft_ids.data_ptr())), int(draft_ids.numel()),
                                     ctypes.c_void_p(int(k_dev.data_ptr())), cap_ptr,
                                     int(device), ctypes.byref(rc))
        if not ptr or rc.value != 0:
            msg = self._lib.dpost_error_string(rc.value).decode("utf-8", "replace")
            raise RuntimeError("DevicePostDispatch: build failed rc=%d: %s" % (rc.value, msg))
        self._h = ctypes.c_void_p(ptr)
        self.cap = cap   # keep the device cap tensor alive for the parent graph
        self.nchild = n
        self.out_i64 = out_i64
        self.ndraft = int(draft_ids.numel())

    def launch(self, stream):
        rc = self._lib.dpost_launch(self._h, ctypes.c_void_p(int(stream)))
        if rc != 0:
            msg = self._lib.dpost_error_string(rc).decode("utf-8", "replace")
            raise RuntimeError("DevicePostDispatch: launch failed rc=%d: %s" % (rc, msg))

    def close(self):
        if getattr(self, "_h", None):
            self._lib.dpost_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
