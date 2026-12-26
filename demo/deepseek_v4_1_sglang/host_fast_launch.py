"""Optional raw-CUDA host helpers for the per-block speculative-decode hot path.

Default off: active only with DSV41_FAST_EARLY_DRAFT=1, DSV41_FAST_POST_REPLAY=1 or
DSV41_HOST_LOOP_TRIM=1.  Every helper returns False instead of raising; the caller then
runs the exact PyTorch statement it replaces.  No graph topology, kernel parameter,
stream order, event order, pinned/device byte or arithmetic changes: the helpers issue
the same cuGraphLaunch(exec, stream) / cudaEventRecord(ev, stream) /
cudaStreamWaitEvent(stream, ev, 0) on the same handles and stream pointers PyTorch's
wrappers use, without the Python wrapper / StreamContext / hook bookkeeping.

Stream pointer 0 is a valid stream pointer (the legacy default stream); only None marks
"not cached yet".  Cached handles live on the graph/event object, or in a dict keyed by
id with a strong reference to the object held for the process lifetime.
"""
import ctypes
import os

ON = (os.environ.get("DSV41_FAST_EARLY_DRAFT", "0") == "1"
      or os.environ.get("DSV41_FAST_POST_REPLAY", "0") == "1"
      or os.environ.get("DSV41_HOST_LOOP_TRIM", "0") == "1")

_RT = None
_DV = None
_CVOID = ctypes.c_void_p
_STREAM_CACHE = {}
_EV_STRONG = {}


def _init():
    global _RT, _DV
    for _nm in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            rt = ctypes.CDLL(_nm)
            rt.cudaEventRecord.argtypes = [_CVOID, _CVOID]
            rt.cudaEventRecord.restype = ctypes.c_int
            rt.cudaStreamWaitEvent.argtypes = [_CVOID, _CVOID, ctypes.c_uint]
            rt.cudaStreamWaitEvent.restype = ctypes.c_int
            rt.cudaStreamSynchronize.argtypes = [_CVOID]
            rt.cudaStreamSynchronize.restype = ctypes.c_int
            _RT = rt
            break
        except Exception:
            pass
    for _nm in ("libcuda.so.1", "libcuda.so"):
        try:
            dv = ctypes.CDLL(_nm)
            dv.cuGraphLaunch.argtypes = [_CVOID, _CVOID]
            dv.cuGraphLaunch.restype = ctypes.c_int
            _DV = dv
            break
        except Exception:
            pass


if ON:
    try:
        _init()
    except Exception:
        _RT = _DV = None


def _sp(stream_ptr):
    p = int(stream_ptr)
    h = _STREAM_CACHE.get(p)
    if h is None:
        h = _CVOID(p)
        _STREAM_CACHE[p] = h
    return h


def _ep(ev):
    p = getattr(ev, "_hfl_ptr", None)
    if p is not None:
        return p
    ent = _EV_STRONG.get(id(ev))
    if ent is not None and ent[0] is ev:
        return ent[1]
    v = 0
    try:
        v = int(ev.cuda_event)
    except Exception:
        return None
    if not v:
        return None
    p = _CVOID(v)
    try:
        ev._hfl_ptr = p
    except Exception:
        _EV_STRONG[id(ev)] = (ev, p)
    return p


def mark_warm(g):
    """Called after a PyTorch replay: the graph exec is instantiated and hooks (none) have run,
    so the next call may use raw cuGraphLaunch on the cached exec handle."""
    try:
        g._hfl_warm = True
    except Exception:
        pass


def graph_launch(g, stream_ptr):
    if not ON or _DV is None or g is None or stream_ptr is None:
        return False
    try:
        if getattr(g, "_hfl_noraw", False):
            return False
        p = getattr(g, "_hfl_exec", None)
        if p is None:
            if not getattr(g, "_hfl_warm", False):
                try:
                    g._hfl_warm = True
                except Exception:
                    pass
                return False
            try:
                e = int(g.raw_cuda_graph_exec())
            except Exception:
                e = 0
            if not e:
                try:
                    g._hfl_fail = getattr(g, "_hfl_fail", 0) + 1
                    if g._hfl_fail >= 2:
                        g._hfl_noraw = True
                except Exception:
                    pass
                return False
            p = _CVOID(e)
            try:
                g._hfl_exec = p
            except Exception:
                return False
        return _DV.cuGraphLaunch(p, _sp(stream_ptr)) == 0
    except Exception:
        return False


def event_record(ev, stream_ptr, stream_obj=None):
    if not ON or _RT is None or ev is None or stream_ptr is None:
        return False
    try:
        p = _ep(ev)
        if p is None:
            if stream_obj is None:
                return False
            ev.record(stream_obj)
            return True
        return _RT.cudaEventRecord(p, _sp(stream_ptr)) == 0
    except Exception:
        return False


def event_wait(ev, stream_ptr):
    if not ON or _RT is None or ev is None or stream_ptr is None:
        return False
    try:
        p = _ep(ev)
        if p is None:
            return False
        return _RT.cudaStreamWaitEvent(_sp(stream_ptr), p, 0) == 0
    except Exception:
        return False


def stream_sync(stream_ptr):
    if not ON or _RT is None or stream_ptr is None:
        return False
    try:
        return _RT.cudaStreamSynchronize(_sp(stream_ptr)) == 0
    except Exception:
        return False
