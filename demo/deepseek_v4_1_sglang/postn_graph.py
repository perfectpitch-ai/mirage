"""Device-selected post-verify graph (DSV41_POSTN_DEV=1) for opt27/current device chain.

Problem: the host waits for the verify graph's pinned argmax, computes the accepted
count n = k + 1 in Python, then replays one of six per-n PostVerify CUDA graphs.  That
host round-trip (sync wake + Python compare + cudaGraphLaunch) leaves the GPU idle
between the verify graph tail and the first post-verify kernel for ~30-55 us/block
(nsys opt23 all-rank median: argmax_end -> first post kernel 54.6 us; D2H end ->
first post node 35.1 us).

This module removes both the host graph selection and the round-trip while keeping
every existing per-n post-verify body bit-identical:

  * a 1-thread CUDA kernel `postn_state_kernel` reads the verify argmax
    (`_EAGER_ARGMAX[1]`, int32[6]) and the draft ids (`pre.dt`, int64[5]) on device,
    computes the same k as the host loop, writes the post pin `[P, k]` (int32[2],
    the existing `pos_dev` / `k_dev` pair) and calls `cudaGraphSetConditional` with
    n = k + 1;
  * each per-n PostVerify graph is captured once with `keep_graph=True` and with its
    pinned H2D pin copy skipped (`PostVerify(postn=...)`: `pin_dev` points at the
    device post_pin, `pin=None`);
  * a raw driver graph wrapper is built once:
        state kernel (child graph) -> conditional SWITCH(n)
            body[0] = empty, body[n] = child graph node -> post graph n
    instantiated once with `cuGraphInstantiateWithFlags` and launched with
    `cuGraphLaunch` on the current stream.

`e2e_decode._block_launch` queues this wrapper behind the verify graph *before* the
host synchronizes: it records an event after the verify replay, queues the wrapper,
then waits only that event (so the host still wakes at verify completion and runs the
existing head/tail/bookkeeping path while the post work executes).  If anything in
the wrapper build or the child-node audit fails, `ready` stays False and the existing
host-selected path runs unchanged (per-n graphs still work: PostVerify.run fills the
device pin host-side when `pin is None`).

API availability verified read-only on the remote box (driver 580.196.07, CUDA
toolkit 12.9, torch 2.15.0+cu132, cuda-bindings 13.5.1):
  libcuda.so.1 exports cuGraphCreate, cuGraphConditionalHandleCreate, cuGraphAddNode,
  cuGraphAddChildGraphNode, cuGraphAddEmptyNode, cuGraphGetNodes, cuGraphNodeGetType,
  cuGraphInstantiateWithFlags, cuGraphLaunch, cuCtxGetCurrent;
  cuda.h (12.9) has CU_GRAPH_NODE_TYPE_CONDITIONAL=13 and
  CU_GRAPH_COND_TYPE_SWITCH=2, CUDA_CONDITIONAL_NODE_PARAMS and CUgraphNodeParams;
  cuda_device_runtime_api.h has `cudaGraphSetConditional(handle, value)`.
Torch also exposes native conditional capture (`CUDAGraph.begin_capture_to_if_node`
/ `end_capture_to_conditional_node`, see torch/_higher_order_ops/
cudagraph_conditional_nodes.py), but the raw SWITCH wrapper keeps the multi-stream
per-n post bodies untouched.  cuda.h documents that conditional bodies may contain
kernel/empty/child-graph/memset/memcpy/conditional nodes recursively (we audit).
"""
import ctypes
import hashlib
import os
import shutil
import subprocess

import torch

_LIB = None

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void postn_state_kernel(
    const int32_t* __restrict__ out_ids,
    const int64_t* __restrict__ dt_ids,
    const int32_t* __restrict__ p_ptr,
    int32_t* __restrict__ pin_dev,
    int32_t* __restrict__ dbg,
    int T, int n_draft,
    const int32_t* __restrict__ cap_ptr, int max_draft,
    uint64_t handle, int use_handle) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int md = max_draft;
  if (cap_ptr) {
    int c0 = cap_ptr[0];
    if (c0 >= 0 && c0 < md) md = c0;
  }
  if (md < 0) md = 0;
  if (md > n_draft) md = n_draft;
  int k = 0;
  while (k < md && (int64_t)out_ids[k] == dt_ids[k]) ++k;
  int n = k + 1;
  if (n > T) n = T;
  int P = p_ptr ? p_ptr[0] : 0;
  pin_dev[0] = (int32_t)P;
  pin_dev[1] = (int32_t)k;
  if (dbg) { dbg[0] = k; dbg[1] = P; }
  if (use_handle) {
    cudaGraphSetConditional((cudaGraphConditionalHandle)handle, (unsigned int)n);
  }
}

extern "C" int postn_state_launch(
    const void* out_ids, const void* dt_ids, const void* p_ptr,
    void* pin_dev, void* dbg, int T, int n_draft,
    const void* cap_ptr, int max_draft,
    uint64_t handle, int use_handle, void* stream) {
  postn_state_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
      (const int32_t*)out_ids, (const int64_t*)dt_ids, (const int32_t*)p_ptr,
      (int32_t*)pin_dev, (int32_t*)dbg, T, n_draft,
      (const int32_t*)cap_ptr, max_draft, handle, use_handle);
  return (int)cudaGetLastError();
}
"""


def _nvcc():
    return shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"


def build(verbose=False):
    """Compile (once per source revision/arch) and load the state kernel library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    try:
        _maj, _min = torch.cuda.get_device_capability(0)
        _arch = f"{_maj}{_min}a" if _maj >= 9 else f"{_maj}{_min}"
    except Exception:
        _arch = "90a"
    try:
        ver = subprocess.run([_nvcc(), "--version"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        ver = ""
    h = hashlib.sha256((_CUDA_SRC + "|" + _arch + "|" + ver).encode()).hexdigest()[:16]
    cache = os.environ.get("MIRAGE_STATIC_BUILD_CACHE")
    if cache:
        d = os.path.join(cache, "postn")
        os.makedirs(d, exist_ok=True)
        so = os.path.join(d, "postn_%s.so" % h)
    else:
        import tempfile
        d = tempfile.gettempdir()
        so = os.path.join(d, "postn_%d_%s.so" % (os.getpid(), h))
    sig = so + ".sig"
    need = not (os.path.exists(so) and os.path.exists(sig) and open(sig).read().strip() == h)
    if need:
        cu = so + ".postn_%d.cu" % os.getpid()
        open(cu, "w").write(_CUDA_SRC)
        flags = ["-O3", "-std=c++17", "-gencode", "arch=compute_%s,code=sm_%s" % (_arch, _arch),
                 "-shared", "-Xcompiler=-fPIC"]
        r = subprocess.run([_nvcc()] + flags + [cu, "-o", so], capture_output=True, text=True)
        if r.returncode != 0:
            # cudaGraphSetConditional is a device builtin; some toolkits need the device runtime.
            r = subprocess.run([_nvcc()] + flags + ["-rdc=true", "-lcudadevrt", cu, "-o", so],
                               capture_output=True, text=True)
        try:
            os.remove(cu)
        except OSError:
            pass
        if r.returncode != 0:
            raise RuntimeError("postn nvcc failed:\n%s%s" % (r.stdout[-2000:], r.stderr[-3000:]))
        open(sig, "w").write(h)
    if verbose:
        print("[postn] kernel lib", so, flush=True)
    lib = ctypes.CDLL(so)
    v, i = ctypes.c_void_p, ctypes.c_int
    lib.postn_state_launch.argtypes = [v, v, v, v, v, i, i, v, i, ctypes.c_uint64, i, v]
    lib.postn_state_launch.restype = i
    _LIB = lib
    return lib


# ---------------------------------------------------------------------------
# Driver API: parent graph with one conditional SWITCH node over child graphs
# ---------------------------------------------------------------------------
class _NodeParams(ctypes.Structure):
    # CUDA 12.9 cuda.h CUgraphNodeParams: type(int32) + reserved0[3] + union(232) + reserved2(8)
    _fields_ = [("type", ctypes.c_int32),
                ("reserved0", ctypes.c_int32 * 3),
                ("payload", ctypes.c_uint8 * 232),
                ("reserved2", ctypes.c_int64)]


class _CondParams(ctypes.Structure):
    # cuda.h: CUgraphConditionalHandle handle; CUgraphConditionalNodeType type; unsigned size;
    # CUgraph *phGraph_out; CUcontext ctx;
    _fields_ = [("handle", ctypes.c_uint64),
                ("type", ctypes.c_int32),
                ("size", ctypes.c_uint32),
                ("phGraph_out", ctypes.POINTER(ctypes.c_void_p)),
                ("ctx", ctypes.c_void_p)]


CU_GRAPH_NODE_TYPE_CONDITIONAL = 13
CU_GRAPH_COND_TYPE_SWITCH = 2
# cuda.h conditional body allowed node types (recursively): kernel, memcpy, memset,
# child graph, empty, conditional.  Event-record/wait, host, alloc/free are rejected.
_ALLOWED_CHILD_TYPES = {0, 1, 2, 4, 5, 13}


class DriverGraph:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        L = self.lib
        v, u, ul, i = ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_int
        L.cuGraphCreate.argtypes = [ctypes.POINTER(v), u]
        L.cuGraphDestroy.argtypes = [v]
        L.cuGraphConditionalHandleCreate.argtypes = [ctypes.POINTER(ctypes.c_uint64), v, v, u, u]
        L.cuGraphAddNode.argtypes = [ctypes.POINTER(v), v, ctypes.POINTER(v), ctypes.c_size_t,
                                     ctypes.POINTER(_NodeParams)]
        L.cuGraphAddChildGraphNode.argtypes = [ctypes.POINTER(v), v, ctypes.POINTER(v),
                                               ctypes.c_size_t, v]
        L.cuGraphAddEmptyNode.argtypes = [ctypes.POINTER(v), v, ctypes.POINTER(v), ctypes.c_size_t]
        L.cuGraphGetNodes.argtypes = [v, ctypes.POINTER(v), ctypes.POINTER(ctypes.c_size_t)]
        L.cuGraphNodeGetType.argtypes = [v, ctypes.POINTER(i)]
        L.cuGraphInstantiateWithFlags.argtypes = [ctypes.POINTER(v), v, ul]
        L.cuGraphLaunch.argtypes = [v, v]
        L.cuCtxGetCurrent.argtypes = [ctypes.POINTER(v)]
        L.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(v), ctypes.c_int]
        self._keep = []
        ctx = ctypes.c_void_p(0)
        rc = L.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            # make sure torch's primary context is current on this thread, else retain it
            try:
                torch.cuda.init()
                torch.cuda.set_device(torch.cuda.current_device())
            except Exception:
                pass
            rc = L.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            ord_ = int(torch.cuda.current_device())
            dev = ctypes.c_int(0)
            rc = L.cuDeviceGet(ctypes.byref(dev), ord_)
            if rc == 0:
                rc = L.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), ord_)
        if rc != 0 or not ctx.value:
            raise RuntimeError("postn: no current CUDA context (rc=%d ctx=%r)" % (rc, ctx.value))
        self._ctx = ctx

    @staticmethod
    def _expect(rc, what):
        if rc != 0:
            raise RuntimeError("postn driver: %s failed rc=%d" % (what, rc))

    def ctx(self):
        return self._ctx

    def node_types(self, raw_graph):
        n = ctypes.c_size_t(0)
        self._expect(self.lib.cuGraphGetNodes(ctypes.c_void_p(int(raw_graph)), None, ctypes.byref(n)),
                     "cuGraphGetNodes(count)")
        nodes = (ctypes.c_void_p * max(1, n.value))()
        if n.value:
            self._expect(self.lib.cuGraphGetNodes(ctypes.c_void_p(int(raw_graph)), nodes, ctypes.byref(n)),
                         "cuGraphGetNodes")
        out = []
        t = ctypes.c_int(0)
        for idx in range(n.value):
            self._expect(self.lib.cuGraphNodeGetType(ctypes.c_void_p(nodes[idx]), ctypes.byref(t)),
                         "cuGraphNodeGetType")
            out.append(t.value)
        return out

    def audit_child(self, name, raw_graph):
        types = self.node_types(raw_graph)
        bad = sorted({t for t in types if t not in _ALLOWED_CHILD_TYPES})
        if bad:
            raise RuntimeError("postn: child graph %s has disallowed node types %s (all %s; allowed %s)"
                               % (name, bad, sorted(set(types)), sorted(_ALLOWED_CHILD_TYPES)))
        return len(types)

    def launch(self, ex, stream_ptr):
        self._expect(self.lib.cuGraphLaunch(ex, ctypes.c_void_p(int(stream_ptr))), "cuGraphLaunch")


def capture_keep_begin():
    return torch.cuda.CUDAGraph(keep_graph=True)


class PostNState:
    """Device accept state + raw SWITCH wrapper over the per-n PostVerify graphs."""

    def __init__(self, dev, out_ids, dt_ids, p_pos, rows, n_draft, dbg=False):
        self.dev = dev
        self.rows = int(rows)
        self.n_draft = int(n_draft)
        self.out_ids = out_ids            # int32[T] verify argmax (device)
        self.dt_ids = dt_ids              # int64[n_draft] draft ids (device)
        self.p_pos = p_pos                # int32[1] current block row-0 position (device)
        # exactly the layout PostVerify.pos_dev / k_dev expect (two int32 scalars)
        self.post_pin = torch.zeros(2, dtype=torch.int32, device=dev)
        self.dbg = torch.zeros(2, dtype=torch.int32, device=dev)
        # (adapt-t) per-block cap on the accepted drafts (T_eff - 1): read by the state kernel on device.
        # Default n_draft == the existing uncapped behaviour; set_cap(md) writes it on the current stream.
        self.cap_dev = torch.full((1,), int(n_draft), dtype=torch.int32, device=dev)
        self._dbg = bool(dbg)
        self.lib = None
        self.driver = None
        self.parent = None
        self.exec = None
        self.state_template = None
        self.ready = False
        self.error = None

    def _launch_state(self, handle=0, use_handle=0):
        s = torch.cuda.current_stream(self.dev).cuda_stream
        rc = self.lib.postn_state_launch(
            ctypes.c_void_p(self.out_ids.data_ptr()),
            ctypes.c_void_p(self.dt_ids.data_ptr()),
            ctypes.c_void_p(self.p_pos.data_ptr()) if self.p_pos is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(self.post_pin.data_ptr()),
            ctypes.c_void_p(self.dbg.data_ptr()) if self._dbg else ctypes.c_void_p(0),
            self.rows, self.n_draft,
            ctypes.c_void_p(self.cap_dev.data_ptr()), self.n_draft,
            int(handle), int(use_handle),
            ctypes.c_void_p(int(s)))
        if rc != 0:
            raise RuntimeError("postn_state_launch failed rc=%d" % rc)

    def set_cap(self, max_draft):
        """(adapt-t) cap the accepted-draft count on device (T_eff - 1; <= n_draft)."""
        self.cap_dev.fill_(int(max_draft))

    def _capture_state(self, handle):
        # warm launch (also loads the kernel) without touching the handle
        self._launch_state(0, 0)
        torch.cuda.synchronize(self.dev)
        g = capture_keep_begin()
        s = torch.cuda.Stream(device=self.dev)
        with torch.cuda.stream(s):
            g.capture_begin(capture_error_mode="thread_local")
            try:
                self._launch_state(int(handle), 1)
            finally:
                g.capture_end()
        torch.cuda.synchronize(self.dev)
        self.state_template = g
        self._state_stream = s
        return int(g.raw_cuda_graph())

    def build_wrapper(self, post_graphs):
        """post_graphs: {n: torch.cuda.CUDAGraph(keep_graph=True)} for n=1..rows.
        Returns True and sets ready; on any failure stores error and leaves ready False."""
        try:
            self.lib = build()
            dg = DriverGraph()
            raws = {}
            for n in range(1, self.rows + 1):
                g = post_graphs.get(n)
                if g is None:
                    raise RuntimeError("post graph %d missing" % n)
                raw = int(g.raw_cuda_graph())
                dg.audit_child("post_%d" % n, raw)
                raws[n] = raw
            # the state kernel must receive the handle created inside the SAME parent graph,
            # so create parent+handle here, capture the state template with that handle, then
            # add the nodes and instantiate.
            parent = ctypes.c_void_p(0)
            dg._expect(dg.lib.cuGraphCreate(ctypes.byref(parent), 0), "cuGraphCreate")
            handle = ctypes.c_uint64(0)
            dg._expect(dg.lib.cuGraphConditionalHandleCreate(ctypes.byref(handle), parent, dg.ctx(), 0, 0),
                       "cuGraphConditionalHandleCreate")
            state_raw = self._capture_state(handle.value)
            dg.audit_child("state", state_raw)
            # build_switch creates its own parent; instead populate this one with the same code
            parent, ex = self._populate(dg, parent, handle, state_raw, raws)
            self.driver = dg
            self.parent = parent
            self.exec = ex
            self.ready = True
            return True
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)
            self.ready = False
            return False

    def _populate(self, dg, parent, handle, state_raw, raws):
        L = dg.lib
        state_node = ctypes.c_void_p(0)
        dg._expect(L.cuGraphAddChildGraphNode(ctypes.byref(state_node), parent, None, 0,
                                              ctypes.c_void_p(int(state_raw))),
                   "cuGraphAddChildGraphNode(state)")
        rows = self.rows
        bodies = (ctypes.c_void_p * (rows + 1))()
        params = _NodeParams()
        params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL
        cp = _CondParams(int(handle.value), CU_GRAPH_COND_TYPE_SWITCH, rows + 1,
                         ctypes.cast(bodies, ctypes.POINTER(ctypes.c_void_p)), dg.ctx())
        ctypes.memmove(ctypes.byref(params.payload), ctypes.byref(cp), ctypes.sizeof(cp))
        cond = ctypes.c_void_p(0)
        dg._expect(L.cuGraphAddNode(ctypes.byref(cond), parent, ctypes.byref(state_node), 1,
                                    ctypes.byref(params)), "cuGraphAddNode(conditional)")
        empty = ctypes.c_void_p(0)
        dg._expect(L.cuGraphAddEmptyNode(ctypes.byref(empty), ctypes.c_void_p(bodies[0]), None, 0),
                   "body[0] empty")
        for n in range(1, rows + 1):
            ch = ctypes.c_void_p(0)
            dg._expect(L.cuGraphAddChildGraphNode(ctypes.byref(ch), ctypes.c_void_p(bodies[n]),
                                                  None, 0, ctypes.c_void_p(int(raws[n]))),
                       "body[%d] child post graph" % n)
        ex = ctypes.c_void_p(0)
        dg._expect(L.cuGraphInstantiateWithFlags(ctypes.byref(ex), parent, 0),
                   "cuGraphInstantiateWithFlags")
        dg._keep.append((parent, bodies, params, cond, handle))
        return parent, ex

    def launch(self, stream_ptr=None):
        if stream_ptr is None:
            stream_ptr = torch.cuda.current_stream(self.dev).cuda_stream
        self.driver.launch(self.exec, int(stream_ptr))
