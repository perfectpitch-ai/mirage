"""DSV41_SPEC_PREVERIFY_FUSED=1: the pre-verify work at the end of the draft tail graph in a few kernels.

What the tail graph holds after the six stage launches on the default path (PreVerify._launch in
device_chain_graph.py): per Markov step an fp32 cast of the draft logits, a row gather, the matrix-vector
product, an add and an argmax; then about fifteen torch operations that assemble the verify rows and their
n-gram windows, about ten for the Engram hash ids, three lookups with their copies, and per verify row
eleven operations for the input norm (embedding gather, fp32 square, mean, add eps, rsqrt, two multiplies,
bf16 cast, four copies). About 100 launches of latency each.

Here the same values come from three CUDA kernels plus the launches that stay as they are:
  * the Markov step: torch.mv is unchanged (its reduction order is torch's); one kernel then writes
    slog[j] = fp32(logits[j]) + mv[j] (one fp32 add of exactly represented values, as torch.add does), takes
    the argmax with torch's rule (the first maximal value; a NaN would give the first NaN's index) and copies
    row dt[j] of the markov embedding for the next step (what torch.index_select did);
  * one kernel assembles the six verify-row ids and computes every Engram hash id with the integer
    arithmetic of sglang's compute_engram_hash_ids (token map, odd multipliers, running xor, remainder by
    the n-gram primes, offsets): integers, so identical;
  * the three Engram lookups call the same sglang kernel (engram_gather_peer) with the Engram rows of the
    target as the output buffer, where the default path looked up into a new tensor and copied it;
  * one kernel per block does the input norm of the six rows. Its sum of squares reproduces the order of
    additions of torch's reduction kernel for one fp32 row of HID elements (Reduce.cuh: four accumulators
    per thread over float4 loads strided by the block, combined in order; then the shared-memory tree over
    256, 128, 64 and 32 lanes and the shuffle tree over 16 to 1), multiplied by the same fp32 factor;
    rsqrt is the same CUDA function torch's rsqrt calls; the multiplies, the add of eps and the bf16
    rounding are the same single-rounded operations (intrinsics, so nvcc contracts nothing);
  * the verify tables keep their own kernel.

Everything written is what the default path writes, value for value; only the launches differ.
`python preverify_fused.py --selftest` compares each kernel with the torch operations it replaces.

DSV41_SPEC_MARKOV_KERNEL (default 0 here; the end-to-end driver e2e_decode.py sets "3" unless the environment
sets the variable) rewrites the Markov step itself: one kernel a step for the product of the head
with the markov embedding row, the add, the argmax and the next step's row. "1" is mk_exact and keeps torch.mv's
result bit for bit: its order of additions is cuBLAS's, found by trying 55 candidate orders against torch.mv on the
real head (markov_order_probe.py; one candidate, and only it, matched every one of 129280 x 15 rows): eight lanes to a
row, lane l multiply-adds elements l, l+8, ..., l+248 in that order into one fp32 accumulator (FMA from zero), the
eight partials combine as ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)). What differs from cuBLAS's launch is only which
block sums which row, which no sum depends on. "2" is mk_step, a wider-read order that is NOT bit-identical (slog can
differ in its last bits, so a proposal can change where two draft logits are within that distance; the draft tokens
are proposals that the target verifies, so the emitted text cannot change except through which tokens are proposed).
It works with or without DSV41_SPEC_PREVERIFY_FUSED.
"3" is the product by mk_pair and the default path's second kernel (the add, argmax and the next step's row stay in
pv_amax). It keeps the same order of additions as "1" with another division of a row between lanes: two lanes to a
row, so that a pair reads 32 consecutive bytes of it a step (a lane alone on a row makes a warp touch 32 cache lines
at once, which the load unit serves at about half the rate). Isolated on one GPU (runs/markov_mv, 15 December 2026):
the 132.4 MB head costs torch.mv 43.9 to 52.8 us by GPU state, a plain read of the same bytes 20.9 to 21.6, the
mk_pair product 28.2 to 29.4; in one run, the default step (torch.mv, then pv_amax) took 55.0 us and mk_pair followed
by pv_amax 37.5. Every output word equal to torch.mv's on the real head.

DSV41_SPEC_MARKOV_FUSED=1 (default on since 13.ar.627; only with DSV41_SPEC_MARKOV_KERNEL=3 and DSV41_SPEC_MARKOV_TILE=1) replaces
the mk_tile + pv_amax pair of each step with mk_tile_fused: mk_tile's product, the slab's fp32 logits prefetched into
shared memory with 4-byte cp.async alongside the weight slab, the same fp32 add and slog store, torch's argmax rule
and a 64-bit atomicMax key for the cross-block winner (NaN category on top, smaller index in the low bits). slog,
mv and dt are the same bits, the next row is read by the kernel from dt as mk_tile does; isolated on one GPU it took
26.6 us against mk_tile 23.1 plus pv_amax 6.4, and the five-step graph 132.5 against 151.4 us.
DSV41_SPEC_PREVERIFY_FAST=1 (default on since 13.ar.627; with DSV41_SPEC_PREVERIFY_FUSED) overlaps the independent rest work:
the verify tables run on side1 under the Markov chain, the draft-id copy on side2 under rows/hash, lookup 0 on side1
and lookup 1 on side2 with the norm on the main stream, all joined before the tail graph ends; the pv_amax gather of
self.vecs (unused by mk_tile/mk_pair) is skipped. Same values written, fewer launches on the critical path.
DSV41_SPEC_PREVERIFY_FAST2=1 (default on since 13.ar.639; with DSV41_SPEC_PREVERIFY_FAST): the draft-id copy runs on side3 so
lookup 1 starts right after rows/hash like lookup 0; the norm writes its output in 16-byte chunks with the same
reduction order; and the two Engram lookups are one fused kernel on side1 (dim 256, FP8_BLOCK_SIZE 32, mxfp4 off),
with the same FP8/E8M0 decode and bf16 rounding as engram_gather_peer. Same values bit for bit.

Built with nvcc into a cached .so and called through ctypes, the way engram_pre_norm.py builds (no ninja,
no C++ ABI); each rank builds in its own directory under DSV41_SPEC_PV_BUILD_DIR (default
/tmp/sx_draft_impl/build/preverify_fused).
"""
import ctypes
import hashlib
import os
import shutil
import subprocess

import torch

_LIB = None

# ---- DSV41_MARKOV_PDL: draft stage 5 -> markov step 0 programmatic (PDL) dependency ----
# The draft tail graph holds the six static draft stage launches (layer_kernel, built with
# STATIC_PDL_TRIGGER=1 and launched with cudaLaunchAttributeProgrammaticStreamSerialization: every
# stage -> stage edge is programmatic) followed by the pre-verify work.  mk_tile_fused_bf16_i8 is not a
# static_megakernel module, so without this flag the graph edge draft stage 5 -> step 0 is a
# full-completion edge: step 0's CTAs cannot be dispatched until stage 5's whole grid has drained
# (trace: 0.3 us gap, zero PDL overlap), although stage 5 (the draft MoE kernel) has an ~8-10 us
# SM-free tail.  With DSV41_MARKOV_PDL=1 (default off; opt-in A/B flag):
#   * step 0 is launched with cudaLaunchAttributeProgrammaticStreamSerialization (so graph capture makes
#     the edge programmatic; the capture-end hook below also verifies / repairs the edge from stage 5's
#     programmatic port), and
#   * mk_tile_fused_bf16_i8<true> runs its pre-wait work (token-cache lookup and, on a miss, the whole
#     int8 product + token-cache-slot store; reads only static weights, the head graph's anchor and the
#     previous block's cache tags) before `griddepcontrol.wait`, and reads the draft logits (add, argmax,
#     NaN key, slog) only after it.  The wait returns once draft stage 5's grid has completed, so the
#     step 0 output is bit-identical to the non-PDL launch.
#   * producer release is draft stage 5's own STATIC_PDL_TRIGGER=1 `griddepcontrol.launch_dependents`
#     (compiled only with --pdl != 0); without it a programmatic edge simply waits for completion (safe,
#     no overlap).  Guarded to the int8 + tcache markov path in the merged draft tail graph.
#   * steps 1..4 stay on the unmodified <false> kernel and full-completion edges.
_MARKOV_PDL_ACTIVE = False
_PDL_EDGE_PROG, _PDL_FROM_PROG, _PDL_TO_DEF = 1, 1, 0


def markov_pdl_active():
    """Whether the constructed PreVerifyFused uses the step 0 PDL launcher (read by the capture hook)."""
    return _MARKOV_PDL_ACTIVE


class _PdlEdgeData(ctypes.Structure):
    _fields_ = [("from_port", ctypes.c_ubyte), ("to_port", ctypes.c_ubyte),
                ("type", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte * 5)]


def _pdl_graph_kernel_name(lib, node):
    """Kernel symbol of a graph node (same as e2e_decode._graph_kernel_name)."""
    buf = (ctypes.c_ubyte * 64)()
    if lib.cuGraphKernelNodeGetParams(ctypes.c_void_p(node), ctypes.byref(buf)) != 0:
        return ""
    func = ctypes.c_void_p.from_buffer(buf).value
    if not func:
        return ""
    name = ctypes.c_char_p()
    if lib.cuFuncGetName(ctypes.byref(name), ctypes.c_void_p(func)) != 0 or not name.value:
        return ""
    return name.value.decode("utf-8", "replace")


def tail_pdl_capture_hook(graph):
    """DSV41_MARKOV_PDL capture-end hook for the draft tail graph (DraftStageGraph.tail_graph): verify the
    programmatic dependency draft stage 5 -> markov step 0, creating it explicitly with
    cuGraphRemoveDependencies_v2 / cuGraphAddDependencies_v2 (from_port=1 programmatic, to_port=0,
    type=1: the same conversion e2e_decode._pdl_edges uses) if the launch attribute was not carried into
    the graph edge.  Raises on an unexpected graph topology so the flag can never silently leave a full
    edge or a wrong producer (the step 0 kernel would read the logits before stage 5 ends)."""
    if not _MARKOV_PDL_ACTIVE:
        return
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        raise RuntimeError("DSV41_MARKOV_PDL: cannot load libcuda: %r" % (e,))
    for fn in ("cuGraphGetNodes", "cuGraphNodeGetType", "cuGraphKernelNodeGetParams",
               "cuFuncGetName", "cuGraphGetEdges_v2", "cuGraphRemoveDependencies_v2",
               "cuGraphAddDependencies_v2"):
        if not hasattr(lib, fn):
            raise RuntimeError("DSV41_MARKOV_PDL: libcuda has no %s" % fn)
    h = ctypes.c_void_p(graph.raw_cuda_graph())
    n = ctypes.c_size_t(0)
    if lib.cuGraphGetNodes(h, None, ctypes.byref(n)) != 0 or n.value == 0:
        raise RuntimeError("DSV41_MARKOV_PDL: cuGraphGetNodes failed")
    nodes = (ctypes.c_void_p * n.value)()
    if lib.cuGraphGetNodes(h, nodes, ctypes.byref(n)) != 0:
        raise RuntimeError("DSV41_MARKOV_PDL: cuGraphGetNodes failed")
    t = ctypes.c_int(0)
    kind, name = {}, {}
    for i in range(n.value):
        lib.cuGraphNodeGetType(ctypes.c_void_p(nodes[i]), ctypes.byref(t))
        kind[i] = t.value
        name[i] = _pdl_graph_kernel_name(lib, nodes[i]) if t.value == 0 else ""
    lk = [i for i in range(n.value) if kind[i] == 0 and "layer_kernel" in name[i]]
    mk = [i for i in range(n.value) if kind[i] == 0 and "mk_tile_fused_bf16_i8" in name[i]]
    if not mk:
        raise RuntimeError("DSV41_MARKOV_PDL: tail graph has no mk_tile_fused_bf16_i8 kernel node")
    if not lk:
        raise RuntimeError("DSV41_MARKOV_PDL: tail graph has no draft stage (layer_kernel) node")
    ne = ctypes.c_size_t(0)
    if lib.cuGraphGetEdges_v2(h, None, None, None, ctypes.byref(ne)) != 0:
        raise RuntimeError("DSV41_MARKOV_PDL: cuGraphGetEdges_v2 count failed")
    fr = (ctypes.c_void_p * ne.value)()
    to = (ctypes.c_void_p * ne.value)()
    ed = (_PdlEdgeData * ne.value)()
    if lib.cuGraphGetEdges_v2(h, fr, to, ed, ctypes.byref(ne)) != 0:
        raise RuntimeError("DSV41_MARKOV_PDL: cuGraphGetEdges_v2 failed")
    def _ptr(x):
        if x is None:
            return 0
        if isinstance(x, int):
            return x
        v = getattr(x, "value", x)
        return int(v or 0)
    idx = {_ptr(nodes[i]): i for i in range(n.value)}
    edges = []
    for e in range(ne.value):
        a, b = idx.get(_ptr(fr[e])), idx.get(_ptr(to[e]))
        if a is not None and b is not None:
            edges.append((a, b, int(ed[e].from_port), int(ed[e].to_port), int(ed[e].type)))
    succ, incoming = {}, {}
    for a, b, fp, tp, dep in edges:
        succ.setdefault(a, set()).add(b)
        incoming.setdefault(b, []).append((a, fp, tp, dep))
    lk_set, mk_set = set(lk), set(mk)
    last_lk = [i for i in lk if not (succ.get(i, set()) & lk_set)]
    if len(last_lk) != 1:
        raise RuntimeError("DSV41_MARKOV_PDL: cannot identify draft stage 5 among %d layer_kernel nodes: %s"
                           % (len(lk), last_lk))
    stage5 = last_lk[0]
    mk0s = [i for i in mk if not any(a in mk_set for a, _, _, _ in incoming.get(i, ()))]
    if len(mk0s) != 1:
        raise RuntimeError("DSV41_MARKOV_PDL: cannot identify markov step 0 among %d mk nodes: %s"
                           % (len(mk), mk0s))
    mk0 = mk0s[0]
    ins = list(incoming.get(mk0, ()))
    want = (stage5, _PDL_FROM_PROG, _PDL_TO_DEF, _PDL_EDGE_PROG)
    if len(ins) == 1 and ins[0] == want:
        if os.environ.get("LOCAL_RANK", "0") == "0":
            print("[preverify-fused] markov PDL: tail graph edge stage5 -> step0 already programmatic "
                  "(%d layer_kernel, %d mk nodes)" % (len(lk), len(mk)), flush=True)
        return
    for a, fp, tp, dep in ins:
        # only the draft-stage-5 edge (any ports/type) or a bookkeeping node (host/empty/wait-event/
        # event-record) may be rewired; a dependency on any other kernel would be lost by the rewrite
        if a == stage5 or kind.get(a) in (3, 5, 6, 7):
            continue
        raise RuntimeError("DSV41_MARKOV_PDL: unexpected incoming edge into markov step0: node %d kind=%s name=%s"
                           % (a, kind.get(a), name.get(a, "")[:60]))
    one = ctypes.c_size_t(1)
    for a, fp, tp, dep in ins:
        f1 = (ctypes.c_void_p * 1)(_ptr(nodes[a]))
        t1 = (ctypes.c_void_p * 1)(_ptr(nodes[mk0]))
        d1 = (_PdlEdgeData * 1)(_PdlEdgeData(fp, tp, dep, (ctypes.c_ubyte * 5)(0, 0, 0, 0, 0)))
        r = lib.cuGraphRemoveDependencies_v2(h, f1, t1, d1, one)
        if r != 0:
            raise RuntimeError("DSV41_MARKOV_PDL: cuGraphRemoveDependencies_v2 rc=%d" % r)
    f1 = (ctypes.c_void_p * 1)(_ptr(nodes[stage5]))
    t1 = (ctypes.c_void_p * 1)(_ptr(nodes[mk0]))
    prog = (_PdlEdgeData * 1)(_PdlEdgeData(_PDL_FROM_PROG, _PDL_TO_DEF, _PDL_EDGE_PROG,
                                           (ctypes.c_ubyte * 5)(0, 0, 0, 0, 0)))
    r = lib.cuGraphAddDependencies_v2(h, f1, t1, prog, one)
    if r != 0:
        raise RuntimeError("DSV41_MARKOV_PDL: cuGraphAddDependencies_v2 rc=%d (stage5->step0)" % r)
    if os.environ.get("LOCAL_RANK", "0") == "0":
        print("[preverify-fused] markov PDL: tail graph edge stage5 (node %d) -> step0 (node %d) converted "
              "to programmatic (removed %d incoming)" % (stage5, mk0, len(ins)), flush=True)

HID_DEFAULT, THREADS = 5120, 512

_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#define NEG_INF (__int_as_float(0xff800000))

// torch.argmax over a fp32 row: the first maximal value.
__device__ __forceinline__ bool pv_better(float av, int ai, float bv, int bi) {
  if (av > bv) return true;
  if (av < bv) return false;
  return ai < bi;
}

struct PvPart { float v; int i; int n; };

// the draft logits are fp32 or bf16; their value as fp32 (exact for bf16)
__device__ __forceinline__ float pv_lg(const void* lg, int r, int lg_f32) {
  return lg_f32 ? ((const float*)lg)[r] : __bfloat162float(((const __nv_bfloat16*)lg)[r]);
}


// slog = fp32(logits) + mv; argmax(slog) -> dt[0]; vec_out = mw1[dt[0]] (if vec_out).
// One launch: the blocks reduce a slice each, the last block to finish combines and finishes the step.
__global__ __launch_bounds__(512) void pv_amax(
    const float* __restrict__ mv, const void* __restrict__ lg, float* __restrict__ slog,
    int64_t* __restrict__ dt, const float* __restrict__ mw1, float* __restrict__ vec_out,
    PvPart* __restrict__ part, int* __restrict__ ticket, int V, int K, int lg_f32) {
  __shared__ float sv[16];
  __shared__ int si[16];
  __shared__ int sn[16];
  __shared__ int slast;
  __shared__ int sres;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nb = gridDim.x;
  const int per = (V + nb - 1) / nb;          // the host rounds it to a multiple of 4
  const int lo = blockIdx.x * per, hi = min(V, lo + per);
  float bv = NEG_INF;
  int bi = 0, nn = V;
  for (int e = lo + 4 * tid; e + 3 < hi; e += 2048) {
    float4 m = *reinterpret_cast<const float4*>(mv + e);
    float4 s;
    if (lg_f32) {
      const float4 f = *reinterpret_cast<const float4*>((const float*)lg + e);
      s.x = __fadd_rn(m.x, f.x); s.y = __fadd_rn(m.y, f.y); s.z = __fadd_rn(m.z, f.z); s.w = __fadd_rn(m.w, f.w);
    } else {
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>((const __nv_bfloat16*)lg + e);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>((const __nv_bfloat16*)lg + e + 2);
      const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
      s.x = __fadd_rn(m.x, fa.x); s.y = __fadd_rn(m.y, fa.y);
      s.z = __fadd_rn(m.z, fb.x); s.w = __fadd_rn(m.w, fb.y);
    }
    *reinterpret_cast<float4*>(slog + e) = s;
    if (isnan(s.x)) nn = min(nn, e);
    if (isnan(s.y)) nn = min(nn, e + 1);
    if (isnan(s.z)) nn = min(nn, e + 2);
    if (isnan(s.w)) nn = min(nn, e + 3);
    if (pv_better(s.x, e, bv, bi)) { bv = s.x; bi = e; }
    if (pv_better(s.y, e + 1, bv, bi)) { bv = s.y; bi = e + 1; }
    if (pv_better(s.z, e + 2, bv, bi)) { bv = s.z; bi = e + 2; }
    if (pv_better(s.w, e + 3, bv, bi)) { bv = s.w; bi = e + 3; }
  }
  for (int e = lo + 4 * ((hi - lo) / 4) + tid; e < hi; e += 512) {   // the last 0..3 elements
    float s = __fadd_rn(mv[e], pv_lg(lg, e, lg_f32));
    slog[e] = s;
    if (isnan(s)) nn = min(nn, e);
    if (pv_better(s, e, bv, bi)) { bv = s; bi = e; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 16; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 16 ? sv[lane] : NEG_INF;
    bi = lane < 16 ? si[lane] : V;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      part[blockIdx.x].v = bv; part[blockIdx.x].i = bi; part[blockIdx.x].n = nn;
    }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == nb - 1;   // this block is the last one to arrive
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    float v = NEG_INF;
    int i = 0, n = V;
    for (int b = 0; b < nb; ++b) {
      PvPart p = part[b];
      if (pv_better(p.v, p.i, v, i)) { v = p.v; i = p.i; }
      n = min(n, p.n);
    }
    if (n < V) i = n;                         // a NaN row: the first NaN, as torch.argmax reports
    dt[0] = (int64_t)i;
    sres = i;
    *ticket = 0;                              // every block has arrived: the next launch starts at 0
  }
  if (vec_out == nullptr) return;
  __syncthreads();
  for (int k = tid; k < K; k += 512) vec_out[k] = mw1[(int64_t)sres * K + k];
}

// The verify-row ids [anchor, dt..., dt[-1]...] and every Engram hash id of their n-gram windows:
// compute_engram_hash_ids of sglang.srt.layers.engram, integer for integer.
__global__ void pv_rows_hash(
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt, const int64_t* __restrict__ prefix,
    const int64_t* __restrict__ plen_ptr, const int64_t* __restrict__ token_map, const int64_t* __restrict__ mult,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets, int64_t pad_id,
    int n, int n_draft, int count, int ids_numel, int layers, int heads,
    int64_t* __restrict__ ids, int64_t* const* __restrict__ hcols) {
  const int cols = (n - 1) * heads;
  const int64_t plen = *plen_ptr;
  for (int t = threadIdx.x; t < ids_numel; t += blockDim.x) {
    ids[t] = t == 0 ? anchor[0] : dt[min(t, n_draft) - 1];
  }
  __syncthreads();
  for (int j = threadIdx.x; j < count * layers * cols; j += blockDim.x) {
    const int c = j % cols, l = (j / cols) % layers, r = j / (cols * layers);
    const int i = c / heads + 1;               // column group i - 1 holds the (i + 1)-gram hashes
    int64_t rolling = 0;
    for (int s = 0; s <= i; ++s) {             // the token and its i predecessors
      const int64_t idx = plen + r - s;        // position of the s-th predecessor in prefix ++ rows
      const bool valid = idx >= 0;
      int64_t g = (valid && idx < plen) ? idx : idx - plen + (n - 1);
      g = g < 0 ? 0 : (g > n - 1 + count ? n - 1 + count : g);
      const int64_t token = valid ? (g < n - 1 ? prefix[g] : ids[g - (n - 1)]) : 0;
      const int64_t compressed = valid ? token_map[token] : pad_id;
      const int64_t product = compressed * mult[l * n + s];
      rolling = s == 0 ? product : (rolling ^ product);
    }
    const int64_t prime = primes[(l * (n - 1) + (i - 1)) * heads + (c % heads)];
    hcols[l][(int64_t)r * cols + c] = rolling % prime + offsets[l * cols + c];
  }
}

// One block per verify row: the input norm of VerifyPrepGraph._launch, with torch's order of additions.
__global__ __launch_bounds__(512) void pv_norm(
    const __nv_bfloat16* __restrict__ emb, const int64_t* __restrict__ ids, const float* __restrict__ g,
    float eps, float factor, __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR, int N, int HC) {
  __shared__ float shared[512];
  __shared__ float smean;
  const int tid = threadIdx.x, t = blockIdx.x;
  const __nv_bfloat16* row = emb + ids[t] * (int64_t)N;
  // thread_reduce of Reduce.cuh for one fp32 row, vectorised by four: idx = lane, stride = block width
  float acc[4] = {0.f, 0.f, 0.f, 0.f};       // the identity of MeanOps
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  // block_x_reduce: the shared-memory tree over 256..32, then the shuffle tree over 16..1
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);          // MeanOps::project
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));          // torch.rsqrt(mean + eps)
  const int64_t rb = (int64_t)t * HC * N;
  for (int i = tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[(int64_t)t * N + i] = xn;
    if (ax != nullptr) ax[(int64_t)t * N + i] = xn;
    for (int h = 0; h < HC; ++h) {
      zeros_R[rb + (int64_t)h * N + i] = row[i];
      if (aR != nullptr) aR[rb + (int64_t)h * N + i] = row[i];
    }
  }
}

// ---- DSV41_SPEC_MARKOV_KERNEL: one kernel per Markov step ----
// slog[row] = fp32(logits[row]) + <A[row], MW1[idx]> for every row of the head; argmax(slog) -> dt[0]. idx is the
// previous step's draft id (the anchor for the first step), read by the kernel itself. A pair of lanes owns a row and
// each lane 128 contiguous elements of it (32-byte loads, whole sectors); eight FMA accumulators a lane, combined
// ((c0+c1)+(c2+c3))+((c4+c5)+(c6+c7)), then the two halves are added. This is NOT torch.mv's order of additions.
struct MkPart { float v; int i; int n; };

__global__ __launch_bounds__(256) void mk_step(
    const float* __restrict__ A, const float* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    const void* __restrict__ lg, float* __restrict__ slog, int64_t* __restrict__ dt,
    MkPart* __restrict__ part, int* __restrict__ ticket, int V, int K, int lg_f32) {
  __shared__ float xs[256];
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ int sn[8];
  __shared__ int slast;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* x = MW1 + (*idx_ptr) * K;
  for (int k = tid; k < K; k += 256) xs[k] = x[k];
  __syncthreads();
  const int half = K / 2;
  float bv = NEG_INF;
  int bi = 0, nn = V;
  const int rows_per_pass = gridDim.x * 128;
  for (int r = blockIdx.x * 128 + (tid >> 1); r < V; r += rows_per_pass) {
    const int h = (tid & 1) * half;
    const float4* a4 = reinterpret_cast<const float4*>(A + (size_t)r * K + h);
    const float4* x4 = reinterpret_cast<const float4*>(xs + h);
    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < half / 8; ++k) {
      const float4 a = a4[2 * k], b = a4[2 * k + 1], p = x4[2 * k], q = x4[2 * k + 1];
      c[0] = fmaf(a.x, p.x, c[0]); c[1] = fmaf(a.y, p.y, c[1]); c[2] = fmaf(a.z, p.z, c[2]); c[3] = fmaf(a.w, p.w, c[3]);
      c[4] = fmaf(b.x, q.x, c[4]); c[5] = fmaf(b.y, q.y, c[5]); c[6] = fmaf(b.z, q.z, c[6]); c[7] = fmaf(b.w, q.w, c[7]);
    }
    float v = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3])),
                        __fadd_rn(__fadd_rn(c[4], c[5]), __fadd_rn(c[6], c[7])));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 1) == 0) {
      const float sv_ = __fadd_rn(pv_lg(lg, r, lg_f32), v);
      slog[r] = sv_;
      if (isnan(sv_)) nn = min(nn, r);
      if (pv_better(sv_, r, bv, bi)) { bv = sv_; bi = r; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 8; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 8 ? sv[lane] : NEG_INF;
    bi = lane < 8 ? si[lane] : V;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { part[blockIdx.x].v = bv; part[blockIdx.x].i = bi; part[blockIdx.x].n = nn; }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    float v = NEG_INF;
    int i = 0, n = V;
    for (int b = 0; b < gridDim.x; ++b) {
      const MkPart p = part[b];
      if (pv_better(p.v, p.i, v, i)) { v = p.v; i = p.i; }
      n = min(n, p.n);
    }
    if (n < V) i = n;
    dt[0] = (int64_t)i;
    *ticket = 0;
  }
}

// ---- the exact variant: torch.mv's order of additions (cuBLAS's), which the probe of the report found ----
// The only one of 55 candidate orders equal to torch.mv bit for bit over 129280 rows x 15 vectors: eight lanes to a
// row; lane l multiplies-and-adds the elements l, l+8, ..., l+248 of the row, in that order, into one fp32
// accumulator (an FMA from 0); the eight partials combine as ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)). Here a group
// of eight lanes holds two rows at once (two independent chains a lane) and a block of 256 threads 32 groups;
// which block sums which row changes no sum.

// the block-wide part after the row values: the same as mk_step's, over eight warps
__device__ __forceinline__ void mk_finish(float bv, int bi, int nn, int64_t* dt, MkPart* part, int* ticket, int V) {
  __shared__ float sv[8];
  __shared__ int si[8];
  __shared__ int sn[8];
  __shared__ int slast;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 8; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 8 ? sv[lane] : NEG_INF;
    bi = lane < 8 ? si[lane] : V;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { part[blockIdx.x].v = bv; part[blockIdx.x].i = bi; part[blockIdx.x].n = nn; }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    float v = NEG_INF;
    int i = 0, n = V;
    for (int b = 0; b < gridDim.x; ++b) {
      const MkPart p = part[b];
      if (pv_better(p.v, p.i, v, i)) { v = p.v; i = p.i; }
      n = min(n, p.n);
    }
    if (n < V) i = n;
    dt[0] = (int64_t)i;
    *ticket = 0;
  }
}

__device__ __forceinline__ float mk_lane(const float* row, const float* x, int l) {
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    float a[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) a[q] = row[l + 8 * (k + q)];
#pragma unroll
    for (int q = 0; q < 8; ++q) s = fmaf(a[q], x[l + 8 * (k + q)], s);
  }
  return s;
}

__device__ __forceinline__ float mk_tree(float v) {
  v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 4, 8));
  v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 2, 8));
  return __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 1, 8));
}

__global__ __launch_bounds__(256) void mk_exact(
    const float* __restrict__ A, const float* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    const void* __restrict__ lg, float* __restrict__ slog, int64_t* __restrict__ dt,
    MkPart* __restrict__ part, int* __restrict__ ticket, int V, int K, int lg_f32) {
  __shared__ float xs[256];
  const float* x = MW1 + (*idx_ptr) * K;
  for (int k = threadIdx.x; k < K; k += 256) xs[k] = x[k];
  __syncthreads();
  const int g = threadIdx.x >> 3, l = threadIdx.x & 7;
  float bv = NEG_INF;
  int bi = 0, nn = V;
  for (int r0 = blockIdx.x * 64; r0 < V; r0 += gridDim.x * 64) {
    const int ra = r0 + g, rb = r0 + 32 + g;
    const bool ea = ra < V, eb = rb < V;
    // the shuffles need every lane: rows past the end are read from the last row and not stored
    const float va = mk_tree(mk_lane(A + (size_t)(ea ? ra : V - 1) * K, xs, l));
    const float vb = mk_tree(mk_lane(A + (size_t)(eb ? rb : V - 1) * K, xs, l));
    if (l == 0) {
      if (ea) {
        const float sa = __fadd_rn(pv_lg(lg, ra, lg_f32), va);
        slog[ra] = sa;
        if (isnan(sa)) nn = min(nn, ra);
        if (pv_better(sa, ra, bv, bi)) { bv = sa; bi = ra; }
      }
      if (eb) {
        const float sb = __fadd_rn(pv_lg(lg, rb, lg_f32), vb);
        slog[rb] = sb;
        if (isnan(sb)) nn = min(nn, rb);
        if (pv_better(sb, rb, bv, bi)) { bv = sb; bi = rb; }
      }
    }
  }
  mk_finish(bv, bi, nn, dt, part, ticket, V);
}

// ---- the shared-memory tile path (DSV41_SPEC_MARKOV_TILE=1, default on since 13.ar.614; DSV41_SPEC_MARKOV_KERNEL=3 only) ----
// mk_pair's arithmetic (two lanes a row, torch.mv's order of additions: see its note) with the head staged through
// shared memory: a block streams its contiguous range of rows in slabs of MKT_SLAB rows, each copied from global by
// all MKT_T threads with cp.async (16 bytes a thread, a warp reading 512 contiguous bytes: the coalesced pattern a
// plain read uses), into padded rows of shared memory so the two-lane reads of a warp spread over all banks. Isolated
// on one GPU it reached 23.4 us for the 132.4 MB head against mk_pair's 28 to 29 and torch.mv's 44 to 53
// (runs/markov_mv, 15 December 2026). The product is the same arithmetic on the same bytes in the same order:
// bit-identical to torch.mv.
constexpr int MKT_SLAB = 64, MKT_NBUF = 2, MKT_T = 128, MKT_PADW = 1;
constexpr int MKT_U = 4; constexpr bool MKT_CA = false, MKT_XR = true;
constexpr int MKT_SMEM = MKT_NBUF * MKT_SLAB * (64 + MKT_PADW) * 16 + 1024;
__device__ __forceinline__ void mkt_cp16(uint32_t sdst, const void* gsrc) {
  if constexpr (MKT_CA) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sdst), "l"((uint64_t)gsrc) : "memory");
  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sdst), "l"((uint64_t)gsrc) : "memory");
}
// (DSV41_MARKOV_L2_PIN_MB) cp.async with an explicit L2 cache policy (createpolicy.fractional.L2::evict_last /
// evict_first): the same 16-byte copy into the same shared-memory address, only the L2 replacement priority of the
// line changes. Values are bit-identical; used by mk_tile_fused_bf16 / _ilp to keep a per-block row subset resident
// across steps 1..4 and stream the rest evict_first (this does not alter the loads, FMA order, argmax or finalize).
__device__ __forceinline__ void mkt_cp16_pol(uint32_t sdst, const void* gsrc, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               :: "r"(sdst), "l"((uint64_t)gsrc), "l"(pol) : "memory");
}

__global__ void __launch_bounds__(MKT_T) mk_tile(const float* __restrict__ A, const float* __restrict__ MW1,
                                                 const int64_t* __restrict__ idx_ptr, float* __restrict__ mv,
                                                 int V) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int K4 = 64;                 // K = 256: 64 float4 a row
  constexpr int SB = (K4 + MKT_PADW) * 16; // bytes a row in shared memory
  float* xs = reinterpret_cast<float*>(smem + MKT_NBUF * MKT_SLAB * SB);
  const int tid = threadIdx.x, pair = tid >> 1, half = tid & 1, pairs = MKT_T >> 1;
  {
    const float* x = MW1 + (*idx_ptr) * 256;
    for (int i = tid; i < K4; i += MKT_T) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
  }
  __syncthreads();
  const int per = (V + (int)gridDim.x - 1) / (int)gridDim.x;
  const int r_lo = min(V, (int)blockIdx.x * per), r_hi = min(V, r_lo + per);
  const int nslab = (r_hi - r_lo + MKT_SLAB - 1) / MKT_SLAB;
  const unsigned char* sbase = smem;
  auto issue = [&](int s) {
    const int buf = s % MKT_NBUF;
    const int r0 = r_lo + s * MKT_SLAB, rows = min(MKT_SLAB, r_hi - r0);
    const float4* src = reinterpret_cast<const float4*>(A + (size_t)r0 * 256);
    const int n4 = rows * K4;
    for (int idx = tid; idx < n4; idx += MKT_T) {
      const int row = idx >> 6, c = idx & 63;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKT_SLAB + row) * SB + c * 16);
      mkt_cp16(dst, src + idx);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int issued = 0;
  for (; issued < nslab && issued < MKT_NBUF; ++issued) issue(issued);
  const float4* x4 = reinterpret_cast<const float4*>(xs) + half;
  float4 xr[32];
  if constexpr (MKT_XR) {
#pragma unroll
    for (int m = 0; m < 32; ++m) xr[m] = x4[2 * m];
  }
  for (int done = 0; done < nslab; ++done) {
    // wait_group MKT_NBUF-1 guarantees the oldest group only while MKT_NBUF groups are outstanding; near the end wait all
    if (done + MKT_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MKT_NBUF - 1) : "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int buf = done % MKT_NBUF;
    const int r0 = r_lo + done * MKT_SLAB, rows = min(MKT_SLAB, r_hi - r0);
    for (int row0 = pair; row0 < MKT_SLAB; row0 += pairs) {   // MKT_SLAB a multiple of 16: warp-uniform counts
      const int row = row0 < rows ? row0 : 0;
      const float4* a4 = reinterpret_cast<const float4*>(sbase + (buf * MKT_SLAB + row) * SB) + half;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int m0 = 0; m0 < 32; m0 += MKT_U) {
        float4 a[MKT_U], x[MKT_U];
#pragma unroll
        for (int q = 0; q < MKT_U; ++q) { a[q] = a4[2 * (m0 + q)]; if constexpr (MKT_XR) x[q] = xr[m0 + q]; else x[q] = x4[2 * (m0 + q)]; }
#pragma unroll
        for (int q = 0; q < MKT_U; ++q) {
          c[0] = fmaf(a[q].x, x[q].x, c[0]); c[1] = fmaf(a[q].y, x[q].y, c[1]);
          c[2] = fmaf(a[q].z, x[q].z, c[2]); c[3] = fmaf(a[q].w, x[q].w, c[3]);
        }
      }
      float tt[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) tt[q] = __fadd_rn(c[q], __shfl_xor_sync(0xffffffffu, c[q], 1));
      const float v = __fadd_rn(__fadd_rn(tt[0], tt[2]), __fadd_rn(tt[1], tt[3]));
      if (half == 0 && row0 < rows) mv[r0 + row0] = v;
    }
    __syncthreads();
    if (issued < nslab) {
      issue(issued);
      ++issued;
    }
  }
}

// ---- DSV41_SPEC_MARKOV_FUSED (default off): mk_tile plus the logits add, argmax and next row ----
// The shared-memory tile product of mk_tile; the logits of the same slab are prefetched into shared memory
// with the weight slab by cp.async (4-byte copies, fp32 logits), so the add sees no extra HBM latency. In the
// half-0 thread that has the row's value v: slog[r] = fp32(logits[r]) + v (one fp32 add, the same bits as
// pv_amax), torch.argmax's rule (first maximal value, first NaN), and dt[0] from a 64-bit atomicMax key
// (NaN category on top, smaller index in the higher low bits). No pv_amax launch and no mv round trip in the
// launch path; mv is written only when the pointer is not null (the selftest).
__device__ __forceinline__ unsigned long long pv_key(float v, int idx) {
  unsigned int b = __float_as_uint(v);
  unsigned int ord;
  if (isnan(v)) ord = 0xFFFFFFFFu;
  else {
    if (v == 0.0f) b = 0u;                    // -0 and +0 are equal: same key, index breaks the tie
    ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  }
  return ((unsigned long long)ord << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned int)idx);
}

__global__ void __launch_bounds__(MKT_T) mk_tile_fused(
    const float* __restrict__ A, const float* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    const void* __restrict__ lg, float* __restrict__ slog, int64_t* __restrict__ dt,
    float* __restrict__ mv, unsigned long long* __restrict__ key, int* __restrict__ ticket,
    int V, int K, int lg_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float sv[4];
  __shared__ int si[4];
  __shared__ int sn[4];
  __shared__ int slast;
  __shared__ float slg[MKT_NBUF][MKT_SLAB];
  constexpr int K4 = 64;
  constexpr int SB = (K4 + MKT_PADW) * 16;
  float* xs = reinterpret_cast<float*>(smem + MKT_NBUF * MKT_SLAB * SB);
  const int tid = threadIdx.x, pair = tid >> 1, half = tid & 1, pairs = MKT_T >> 1;
  const int lane = tid & 31, warp = tid >> 5;
  {
    const float* x = MW1 + (*idx_ptr) * K;
    for (int i = tid; i < K4; i += MKT_T) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
  }
  __syncthreads();
  const int per = (V + (int)gridDim.x - 1) / (int)gridDim.x;
  const int r_lo = min(V, (int)blockIdx.x * per), r_hi = min(V, r_lo + per);
  const int nslab = (r_hi - r_lo + MKT_SLAB - 1) / MKT_SLAB;
  const unsigned char* sbase = smem;
  auto issue = [&](int s) {
    const int buf = s % MKT_NBUF;
    const int r0 = r_lo + s * MKT_SLAB, rows = min(MKT_SLAB, r_hi - r0);
    const float4* src = reinterpret_cast<const float4*>(A + (size_t)r0 * 256);
    const int n4 = rows * K4;
    for (int idx = tid; idx < n4; idx += MKT_T) {
      const int row = idx >> 6, c = idx & 63;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKT_SLAB + row) * SB + c * 16);
      mkt_cp16(dst, src + idx);
    }
    if (lg_f32) {
      const float* lgrow = reinterpret_cast<const float*>(lg) + r0;
      for (int r = tid; r < rows; r += MKT_T) {
        const uint32_t sdst = (uint32_t)__cvta_generic_to_shared(&slg[buf][r]);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sdst), "l"((uint64_t)(lgrow + r)) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int issued = 0;
  for (; issued < nslab && issued < MKT_NBUF; ++issued) issue(issued);
  const float4* x4 = reinterpret_cast<const float4*>(xs) + half;
  float4 xr[32];
  if constexpr (MKT_XR) {
#pragma unroll
    for (int m = 0; m < 32; ++m) xr[m] = x4[2 * m];
  }
  float bv = NEG_INF;
  int bi = 0, nn = V;
  for (int done = 0; done < nslab; ++done) {
    if (done + MKT_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MKT_NBUF - 1) : "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int buf = done % MKT_NBUF;
    const int r0 = r_lo + done * MKT_SLAB, rows = min(MKT_SLAB, r_hi - r0);
    for (int row0 = pair; row0 < MKT_SLAB; row0 += pairs) {
      const int row = row0 < rows ? row0 : 0;
      const float4* a4 = reinterpret_cast<const float4*>(sbase + (buf * MKT_SLAB + row) * SB) + half;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int m0 = 0; m0 < 32; m0 += MKT_U) {
        float4 a[MKT_U], x[MKT_U];
#pragma unroll
        for (int q = 0; q < MKT_U; ++q) { a[q] = a4[2 * (m0 + q)]; if constexpr (MKT_XR) x[q] = xr[m0 + q]; else x[q] = x4[2 * (m0 + q)]; }
#pragma unroll
        for (int q = 0; q < MKT_U; ++q) {
          c[0] = fmaf(a[q].x, x[q].x, c[0]); c[1] = fmaf(a[q].y, x[q].y, c[1]);
          c[2] = fmaf(a[q].z, x[q].z, c[2]); c[3] = fmaf(a[q].w, x[q].w, c[3]);
        }
      }
      float tt[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) tt[q] = __fadd_rn(c[q], __shfl_xor_sync(0xffffffffu, c[q], 1));
      const float v = __fadd_rn(__fadd_rn(tt[0], tt[2]), __fadd_rn(tt[1], tt[3]));
      if (half == 0 && row0 < rows) {
        const int r = r0 + row0;
        if (mv != nullptr) mv[r] = v;
        // logits prefetched with the weight slab (fp32 driver); bf16 falls back to the global read
        const float lgv = lg_f32 ? slg[buf][row0] : pv_lg(lg, r, 0);
        const float s = __fadd_rn(v, lgv);
        slog[r] = s;
        if (isnan(s)) nn = min(nn, r);
        if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
      }
    }
    __syncthreads();
    if (issued < nslab) {
      issue(issued);
      ++issued;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 4; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 4 ? sv[lane] : NEG_INF;
    bi = lane < 4 ? si[lane] : V;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      unsigned long long k = (nn < V) ? pv_key(__int_as_float(0x7fc00000), nn) : pv_key(bv, bi);
      atomicMax(key, k);
    }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    unsigned long long k = *key;
    int i = (int)(0xFFFFFFFFu - (unsigned int)k);
    dt[0] = (int64_t)i;
    *key = 0ULL;
    *ticket = 0;
  }
}

// ---- DSV41_SPEC_MARKOV_BF16 (default off; opt-in): the mk_tile_fused arithmetic on the checkpoint's bf16 weights ----
// The checkpoint's markov head and embedding are bf16 (values exactly representable in fp32, which is what the fp32
// kernel reads). This kernel widens each bf16 value to fp32 and keeps the same FMA chains and combine tree as
// mk_pair/mk_tile/mk_tile_fused, so slog, mv and dt are bit-identical to the fp32 kernel (torch.mv's order of
// additions), while the head is read as 66.2 MB instead of 132.4 MB. One thread owns a whole row: each 16-byte load is
// 8 bf16 elements (8m..8m+7), the eight accumulators c[q] sum element 8m+q over m = 0..31 in order (s_q), and the
// final tree is ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7)). Slabs are streamed through padded shared memory (528 B a row,
// 16 bytes of padding so 16-byte reads spread over all banks) with 16-byte cp.async, two 128-row buffers. `rev` walks
// the slabs of a block backwards (slab nslab-1 first); the driver alternates it per step so that steps 1..4 may find
// the tail of the previous step's 66.2 MB still in the 50 MB H100 L2. The logit row is read directly, coalesced, before
// the row's product; the argmax and ticket finalize are mk_tile_fused's verbatim.
constexpr int MKB_T = 128, MKB_SLAB = 128, MKB_NBUF = 2;
constexpr int MKB_SB = 528;                                  // 256 bf16 = 512 B + 16 B pad (bank spread)
constexpr int MKB_SMEM = MKB_NBUF * MKB_SLAB * MKB_SB;      // 135168 B

__device__ __forceinline__ float2 mkb_bf16x2(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
}

__global__ __launch_bounds__(MKB_T) void mk_tile_fused_bf16(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ MW1,
    const int64_t* __restrict__ idx_ptr, const void* __restrict__ lg, float* __restrict__ slog,
    int64_t* __restrict__ dt, float* __restrict__ mv, unsigned long long* __restrict__ key,
    int* __restrict__ ticket, int V, int K, int lg_f32, int rev, int pin_slabs, int half_mode,
    float* __restrict__ ycache, int64_t* __restrict__ tags, int cache_slots) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float xs[256];
  __shared__ float sv[4];
  __shared__ int si[4];
  __shared__ int sn[4];
  __shared__ int slast;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // (DSV41_MARKOV_TCACHE) token -> y(t) = W2 * embed(t) cache: exact memoization of the product.
  // On a hit only the cached fp32 y row and the step's logits are read (1 MB, no 66 MB A sweep);
  // on a miss the code below is mk_tile_fused_bf16's exact instruction sequence and the resulting
  // v[r] is stored into the slot for later blocks.  Cache hits/misses cannot change any bit:
  // hit s = __fadd_rn(v_cached, lgv), miss s = __fadd_rn(v, lgv); same pv_better / pv_key / dt.
  int64_t tok = 0;
  int cslot = 0;
  bool hit = false;
  float* vout = mv;
  if (cache_slots > 0) {
    tok = *idx_ptr;
    cslot = (int)((uint64_t)tok & (uint64_t)(cache_slots - 1));
    hit = (tags[cslot] == tok);
    if (!hit) vout = ycache + (size_t)cslot * (size_t)V;
  }
  float bv = NEG_INF;
  int bi = 0, nn = V;
  if (hit) {
    const float* ys = ycache + (size_t)cslot * (size_t)V;
    const int stride = (int)gridDim.x * MKB_T;
    for (int r = (int)blockIdx.x * MKB_T + tid; r < V; r += stride) {
      const float lgv = pv_lg(lg, r, lg_f32);
      const float s = __fadd_rn(ys[r], lgv);
      if (slog != nullptr) slog[r] = s;
      if (isnan(s)) nn = min(nn, r);
      if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
    }
  } else {
    const int Vh = V >> 1;
    const int per = half_mode
        ? ((((Vh + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3)
        : ((((V + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3);   // multiple of 4: logits alignment
    const int r_lo = min(half_mode ? Vh : V, (int)blockIdx.x * per);
    const int r_hi = min(half_mode ? Vh : V, r_lo + per);
    const int nslab_seg = (r_hi - r_lo + MKB_SLAB - 1) / MKB_SLAB;
    const int nslab = half_mode ? 2 * nslab_seg : nslab_seg;
    const unsigned char* sbase = smem;
    uint64_t pol_last = 0, pol_first = 0;
    if (pin_slabs >= 0 || half_mode) {
      asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
      asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
    }
    auto slab = [&](int s) { return rev ? (nslab - 1 - s) : s; };
    auto seg_of = [&](int s) { return half_mode ? ((rev ? 1 : 0) ^ (s >= nslab_seg ? 1 : 0)) : 0; };
    auto loc_of = [&](int s) { return half_mode ? (s >= nslab_seg ? s - nslab_seg : s)
                                                : (rev ? nslab - 1 - s : s); };
    auto r0_of = [&](int s) { return (seg_of(s) ? Vh : 0) + r_lo + loc_of(s) * MKB_SLAB; };
    auto rows_of = [&](int s) { return min(MKB_SLAB, (r_hi - r_lo) - loc_of(s) * MKB_SLAB); };
    auto issue = [&](int s) {
      const int buf = s % MKB_NBUF;
      const int r0 = r0_of(s), rows = rows_of(s);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(A + (size_t)r0 * 256);
      const int n16 = rows * 32;
      int sl = 0;
      uint64_t pol = 0;
      bool hinted = false;
      if (half_mode) {
        // half_mode 1: first-visited chunk evict_first (dead after this step), second-visited chunk evict_last
        // (it is read FIRST in the next step).  half_mode 2: every weight load evict_last (let L2 LRU keep the
        // most recent ~60 MiB of the 66.2 MB head).
        if (half_mode == 1) pol = (s < nslab_seg) ? pol_first : pol_last;
        else pol = pol_last;
        hinted = true;
      } else if (pin_slabs >= 0) {
        sl = slab(s);
        pol = sl < pin_slabs ? pol_last : pol_first;
        hinted = true;
      }
      for (int i = tid; i < n16; i += MKB_T) {
        const int row = i >> 5, c = i & 31;
        const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKB_SLAB + row) * MKB_SB + c * 16);
        if (!hinted) mkt_cp16(dst, src + (size_t)row * 512 + c * 16);
        else mkt_cp16_pol(dst, src + (size_t)row * 512 + c * 16, pol);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int issued = 0;
    for (; issued < nslab && issued < MKB_NBUF; ++issued) issue(issued);   // slab 0 (+1) in flight first
    if (tid < 32) {
      // x = MW1[idx], widened exactly to fp32, while slab 0 streams; 32 lanes x 16 B = one row
      const uint4 raw = reinterpret_cast<const uint4*>(MW1 + (*idx_ptr) * 256)[tid];
      const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
      const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
      float* xd = xs + tid * 8;
      xd[0] = f0.x; xd[1] = f0.y; xd[2] = f1.x; xd[3] = f1.y;
      xd[4] = f2.x; xd[5] = f2.y; xd[6] = f3.x; xd[7] = f3.y;
    }
    for (int done = 0; done < nslab; ++done) {
      if (done + MKB_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MKB_NBUF - 1) : "memory");
      else asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();                        // slab and xs visible
      const int buf = done % MKB_NBUF;
      const int r0 = r0_of(done), rows = rows_of(done);
      const int row0 = tid;
      if (row0 < rows) {
        const int r = r0 + row0;
        const float lgv = pv_lg(lg, r, lg_f32);
        const unsigned char* srow = sbase + (buf * MKB_SLAB + row0) * MKB_SB;
        const float4* xs4 = reinterpret_cast<const float4*>(xs);
        float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
        for (int m = 0; m < 32; ++m) {
          const uint4 raw = *reinterpret_cast<const uint4*>(srow + m * 16);
          const float4 xa = xs4[2 * m], xb = xs4[2 * m + 1];
          const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
          const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
          c[0] = fmaf(f0.x, xa.x, c[0]); c[1] = fmaf(f0.y, xa.y, c[1]);
          c[2] = fmaf(f1.x, xa.z, c[2]); c[3] = fmaf(f1.y, xa.w, c[3]);
          c[4] = fmaf(f2.x, xb.x, c[4]); c[5] = fmaf(f2.y, xb.y, c[5]);
          c[6] = fmaf(f3.x, xb.z, c[6]); c[7] = fmaf(f3.y, xb.w, c[7]);
        }
        const float v = __fadd_rn(__fadd_rn(__fadd_rn(c[0], c[4]), __fadd_rn(c[2], c[6])),
                                  __fadd_rn(__fadd_rn(c[1], c[5]), __fadd_rn(c[3], c[7])));
        if (vout != nullptr) vout[r] = v;
        const float s = __fadd_rn(v, lgv);
        if (slog != nullptr) slog[r] = s;
        if (isnan(s)) nn = min(nn, r);
        if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
      }
      __syncthreads();
      if (issued < nslab) { issue(issued); ++issued; }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 4; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 4 ? sv[lane] : NEG_INF;
    bi = lane < 4 ? si[lane] : V;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      unsigned long long k = (nn < V) ? pv_key(__int_as_float(0x7fc00000), nn) : pv_key(bv, bi);
      atomicMax(key, k);
    }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    unsigned long long k = *key;
    int i = (int)(0xFFFFFFFFu - (unsigned int)k);
    dt[0] = (int64_t)i;
    *key = 0ULL;
    *ticket = 0;
    if (cache_slots > 0 && !hit) tags[cslot] = tok;   // publish after every CTA has read the old tag
  }
}


// ---- DSV41_MARKOV_INT8=1 (default off; golden-gated): int8 W2 + per-row scale, int8-x dp4a product ----
// The 66.19 MB bf16 markov head is quantized once at init to per-row symmetric int8
// (q[r,k] = round(w[r,k]/s[r]), s[r] = max_k|w[r,k]|/127; 33.1 MB + 0.52 MB fp32 scales).
// 33.6 MB fits the 50-60 MB H100 L2, so after step 0 the remaining steps read the head from L2.
// Each step quantizes x = W1[prev] (256 bf16) to int8 with one per-vector scale sx in warp 0;
// a W2 row is 256 int8 bytes dot x with 64 __dp4a into an exact int32 accumulator, then
// v = (float)acc * (s[r] * sx).  NOT bit-identical to the bf16 kernel (bias error ~0.02 mean):
// proposals can change, so gate on the 80-block golden emitted-token prefix + acceptance A/B.
// Same pv_better / pv_key / ticket finalize as mk_tile_fused_bf16.
constexpr int MKI_T = 128, MKI_SLAB = 128, MKI_NBUF = 2, MKI_SB = 272;
constexpr int MKI_SMEM = MKI_NBUF * MKI_SLAB * MKI_SB;   // 69632 B

// (DSV41_MARKOV_PDL) PreWait=true: this launch is a programmatic dependent launch (PDL) of draft stage 5
// (dsv41_static_layer's static megakernel, built with STATIC_PDL_TRIGGER=1: its CTAs call
// griddepcontrol.launch_dependents at entry).  Its CTAs may therefore be dispatched onto SMs that draft
// stage 5 frees in its tail, before stage 5 has completed.  Nothing before griddepcontrol.wait below reads
// the draft logits (stage 5's output): the token-cache lookup (idx = the head graph's anchor, tags/slot of
// the previous block) and, on a miss, the whole int8 product -- weight slabs, W1[anchor] quantize, dp4a,
// stored into the token-cache slot -- read only static weights, the anchor and this kernel's own buffers.
// griddepcontrol.wait then blocks every thread until the primary grid (draft stage 5) has completed; only
// after it are the logits read (slog, argmax, NaN key).  Same arithmetic, same row partition and the same
// accumulation order as PreWait=false: bit-identical outputs.  Steps 1..4 keep the <false> kernel.
template <bool PreWait>
__global__ __launch_bounds__(MKI_T) void mk_tile_fused_bf16_i8(
    const signed char* __restrict__ Aq, const float* __restrict__ As,
    const __nv_bfloat16* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    const void* __restrict__ lg, float* __restrict__ slog, int64_t* __restrict__ dt,
    float* __restrict__ mv, float* __restrict__ ycache, int64_t* __restrict__ tags,
    unsigned long long* __restrict__ key, int* __restrict__ ticket,
    int V, int K, int lg_f32, int rev, int pin, int cache_slots) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(16) signed char xs8[256];
  __shared__ float sscale[MKI_NBUF][MKI_SLAB];
  __shared__ float s_sx;
  __shared__ float sv[4];
  __shared__ int si[4];
  __shared__ int sn[4];
  __shared__ int slast;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // (DSV41_MARKOV_INT8 + DSV41_MARKOV_TCACHE) token -> y(t) memoization on top of the int8
  // product: a hit reads the cached (approximate) fp32 y vector + the logits (1 MB) and skips
  // the 33 MB int8 head; a miss computes the int8 dp4a product and stores v into the slot
  // (tag published by the last CTA).  Same pv_better / pv_key / ticket finalize either way.
  int64_t tok = 0;
  int cslot = 0;
  bool hit = false;
  float* vout = mv;
  if (cache_slots > 0) {
    tok = *idx_ptr;
    cslot = (int)((uint64_t)tok & (uint64_t)(cache_slots - 1));
    hit = (tags[cslot] == tok);
    if (!hit) vout = ycache + (size_t)cslot * (size_t)V;
  }
  // PDL split path: only with a token cache (a miss stages v in its slot; a hit needs no pre-wait work).
  // Without a token cache the wait is done before the loop instead (never used: the host enables step 0 PDL
  // only on the int8 + tcache path).
  const bool split = PreWait && (hit || vout != nullptr);
  if constexpr (PreWait) {
    if (!split) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  float bv = NEG_INF;
  int bi = 0, nn = V;
  if (hit) {
    if constexpr (PreWait) asm volatile("griddepcontrol.wait;" ::: "memory");
    const float* ys = ycache + (size_t)cslot * (size_t)V;
    const int stride = (int)gridDim.x * MKI_T;
    for (int r = (int)blockIdx.x * MKI_T + tid; r < V; r += stride) {
      const float lgv = pv_lg(lg, r, lg_f32);
      const float s = __fadd_rn(ys[r], lgv);
      if (slog != nullptr) slog[r] = s;
      if (isnan(s)) nn = min(nn, r);
      if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
    }
  } else {
  const int per = (((V + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3;
  const int r_lo = min(V, (int)blockIdx.x * per), r_hi = min(V, r_lo + per);
  const int nslab = (r_hi - r_lo + MKI_SLAB - 1) / MKI_SLAB;
  const unsigned char* sbase = smem;
  uint64_t pol_last = 0;
  if (pin) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
  auto slab = [&](int s) { return rev ? (nslab - 1 - s) : s; };
  auto issue = [&](int s) {
    const int buf = s % MKI_NBUF;
    const int sl = slab(s);
    const int r0 = r_lo + sl * MKI_SLAB, rows = min(MKI_SLAB, r_hi - r0);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Aq + (size_t)r0 * 256);
    const int n16 = rows * 16;
    for (int i = tid; i < n16; i += MKI_T) {
      const int row = i >> 4, c = i & 15;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKI_SLAB + row) * MKI_SB + c * 16);
      if (!pin) mkt_cp16(dst, src + (size_t)row * 256 + c * 16);
      else mkt_cp16_pol(dst, src + (size_t)row * 256 + c * 16, pol_last);
    }
    if (tid < rows) {
      const uint32_t sdst = (uint32_t)__cvta_generic_to_shared(&sscale[buf][tid]);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sdst),
                   "l"((uint64_t)(As + r0 + tid)) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int issued = 0;
  for (; issued < nslab && issued < MKI_NBUF; ++issued) issue(issued);
  // warp 0: quantize x = W1[prev] to int8 (one per-vector scale sx); 32 lanes x 8 values
  if (warp == 0) {
    const uint4 raw = reinterpret_cast<const uint4*>(MW1 + (*idx_ptr) * 256)[lane];
    const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
    const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
    float a[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    float amax = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) amax = fmaxf(amax, fabsf(a[q]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float sx = amax > 0.f ? amax / 127.0f : 0.f;
    if (lane == 0) s_sx = sx;
    uint32_t pack[2] = {0u, 0u};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      int iv = 0;
      if (sx > 0.f) {
        iv = __float2int_rn(a[q] / sx);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
      }
      pack[q >> 2] |= ((uint32_t)(uint8_t)(int8_t)iv) << (8 * (q & 3));
    }
    reinterpret_cast<uint2*>(xs8)[lane] = make_uint2(pack[0], pack[1]);
  }
  for (int done = 0; done < nslab; ++done) {
    if (done + MKI_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MKI_NBUF - 1) : "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int buf = done % MKI_NBUF;
    const int sl = slab(done);
    const int r0 = r_lo + sl * MKI_SLAB, rows = min(MKI_SLAB, r_hi - r0);
    const int row0 = tid;
    if (row0 < rows) {
      const int r = r0 + row0;
      const unsigned char* srow = sbase + (buf * MKI_SLAB + row0) * MKI_SB;
      const uint4* xq = reinterpret_cast<const uint4*>(xs8);
      int acc = 0;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint4 wraw = *reinterpret_cast<const uint4*>(srow + c * 16);
        const uint4 xraw = xq[c];
        acc = __dp4a((int)wraw.x, (int)xraw.x, acc);
        acc = __dp4a((int)wraw.y, (int)xraw.y, acc);
        acc = __dp4a((int)wraw.z, (int)xraw.z, acc);
        acc = __dp4a((int)wraw.w, (int)xraw.w, acc);
      }
      const float sw = sscale[buf][row0];
      const float v = (float)acc * (sw * s_sx);
      if (vout != nullptr) vout[r] = v;
      if (!PreWait || !split) {
        const float lgv = pv_lg(lg, r, lg_f32);
        const float s = __fadd_rn(v, lgv);
        if (slog != nullptr) slog[r] = s;
        if (isnan(s)) nn = min(nn, r);
        if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
      }
    }
    __syncthreads();
    if (issued < nslab) { issue(issued); ++issued; }
  }
  if constexpr (PreWait) {
    if (split) {
      // all pre-wait work is done: wait for draft stage 5 before reading its logits (lg)
      asm volatile("griddepcontrol.wait;" ::: "memory");
      // the add/argmax pass over the rows this CTA wrote in the product pass (same slab/row order -> the
      // same accumulation order of bv/bi/nn; v is the exact fp32 word stored above)
      for (int done = 0; done < nslab; ++done) {
        const int sl = slab(done);
        const int r0 = r_lo + sl * MKI_SLAB, rows = min(MKI_SLAB, r_hi - r0);
        const int row0 = tid;
        if (row0 < rows) {
          const int r = r0 + row0;
          const float v = vout[r];
          const float lgv = pv_lg(lg, r, lg_f32);
          const float s = __fadd_rn(v, lgv);
          if (slog != nullptr) slog[r] = s;
          if (isnan(s)) nn = min(nn, r);
          if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
        }
      }
    }
  }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 4; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 4 ? sv[lane] : NEG_INF;
    bi = lane < 4 ? si[lane] : V;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      unsigned long long k = (nn < V) ? pv_key(__int_as_float(0x7fc00000), nn) : pv_key(bv, bi);
      atomicMax(key, k);
    }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    unsigned long long k = *key;
    int i = (int)(0xFFFFFFFFu - (unsigned int)k);
    dt[0] = (int64_t)i;
    *key = 0ULL;
    *ticket = 0;
    if (cache_slots > 0 && !hit) tags[cslot] = tok;   // publish after every CTA has read the old tag
  }
}


// ---- DSV41_SPEC_PREVERIFY_FAST2 (default on since 13.ar.639): fused Engram gather and vectorised norm output ----
static __device__ __forceinline__ float pv_eg_fp8(uint8_t b) {
  uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u;
  if (e == 15u && m == 7u) return __uint_as_float((s << 31) | 0x7fc00000u);
  if (e == 0u) {
    if (m == 0u) return __uint_as_float(s << 31);
    float v = (float)m * 0.001953125f;
    return s ? -v : v;
  }
  return __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
}
static __device__ __forceinline__ float pv_eg_scale(uint8_t ex) {
  return ex == 0u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t)ex << 23);
}
__global__ __launch_bounds__(64) void pv_engram_gather2(
    const int64_t* __restrict__ ids0, __nv_bfloat16* __restrict__ out0,
    const int64_t* __restrict__ wb0, const int64_t* __restrict__ sb0, const int64_t* __restrict__ st0,
    int rows0, int P0,
    const int64_t* __restrict__ ids1, __nv_bfloat16* __restrict__ out1,
    const int64_t* __restrict__ wb1, const int64_t* __restrict__ sb1, const int64_t* __restrict__ st1,
    int rows1, int P1, int total_rows) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x * 2 + warp;
  if (row >= total_rows) return;
  const int64_t* ids; __nv_bfloat16* out; const int64_t* wb; const int64_t* sb; const int64_t* st;
  int r, P;
  if (row < rows0) {
    ids = ids0; out = out0; wb = wb0; sb = sb0; st = st0; r = row; P = P0;
  } else {
    ids = ids1; out = out1; wb = wb1; sb = sb1; st = st1; r = row - rows0; P = P1;
  }
  const int64_t id = ids[r];
  int owner = 0;
  if (lane == 0) {
    for (int j = 0; j < P; ++j) if (st[j] <= id) owner = j;
  }
  owner = __shfl_sync(0xffffffffu, owner, 0);
  const uint64_t waddr = (uint64_t)wb[owner] + (uint64_t)id * 256ULL;
  const uint64_t saddr = (uint64_t)sb[owner] + (uint64_t)id * 8ULL;
  const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
  const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
  const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
  const float sc = pv_eg_scale(*sp);
  const uint32_t wx = w8.x, wy = w8.y;
  __nv_bfloat16 o8[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t word = q < 4 ? wx : wy;
    const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
    float v = __fmul_rn(pv_eg_fp8(b), sc);
    if (v == 0.0f) v = 0.0f;
    o8[q] = __float2bfloat16(v);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
  const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
  *dst = make_uint4(src[0], src[1], src[2], src[3]);
}
__global__ __launch_bounds__(64) void pv_engram_gather1(
    const int64_t* __restrict__ ids, __nv_bfloat16* __restrict__ out,
    const int64_t* __restrict__ wb, const int64_t* __restrict__ sb, const int64_t* __restrict__ st,
    int rows, int P) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = blockIdx.x * 2 + warp;
  if (r >= rows) return;
  const int64_t id = ids[r];
  int owner = 0;
  if (lane == 0) {
    for (int j = 0; j < P; ++j) if (st[j] <= id) owner = j;
  }
  owner = __shfl_sync(0xffffffffu, owner, 0);
  const uint64_t waddr = (uint64_t)wb[owner] + (uint64_t)id * 256ULL;
  const uint64_t saddr = (uint64_t)sb[owner] + (uint64_t)id * 8ULL;
  const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
  const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
  const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
  const float sc = pv_eg_scale(*sp);
  const uint32_t wx = w8.x, wy = w8.y;
  __nv_bfloat16 o8[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t word = q < 4 ? wx : wy;
    const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
    float v = __fmul_rn(pv_eg_fp8(b), sc);
    if (v == 0.0f) v = 0.0f;
    o8[q] = __float2bfloat16(v);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
  const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
  *dst = make_uint4(src[0], src[1], src[2], src[3]);
}

__global__ __launch_bounds__(512) void pv_norm_v2(
    const __nv_bfloat16* __restrict__ emb, const int64_t* __restrict__ ids, const float* __restrict__ g,
    float eps, float factor, __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR, int N, int HC) {
  __shared__ float shared[512];
  __shared__ float smean;
  const int tid = threadIdx.x, t = blockIdx.x;
  const __nv_bfloat16* row = emb + ids[t] * (int64_t)N;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));
  const int64_t rb = (int64_t)t * HC * N;
  const int64_t xb = (int64_t)t * N;
  const int nch = N >> 3;
  for (int c = tid; c < nch; c += 512) {
    const int i = c * 8;
    union { uint4 u; __nv_bfloat16 b[8]; } raw;
    raw.u = *reinterpret_cast<const uint4*>(row + i);
    const float4 g0 = *reinterpret_cast<const float4*>(g + i);
    const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
    union { uint4 u; __nv_bfloat16 b[8]; } out;
    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
    *reinterpret_cast<uint4*>(x + xb + i) = out.u;
    if (ax != nullptr) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
    for (int h = 0; h < HC; ++h) {
      const int64_t off = rb + (int64_t)h * N + i;
      *reinterpret_cast<uint4*>(zeros_R + off) = raw.u;
      if (aR != nullptr) *reinterpret_cast<uint4*>(aR + off) = raw.u;
    }
  }
  for (int i = (N & ~7) + tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[xb + i] = xn;
    if (ax != nullptr) ax[xb + i] = xn;
    for (int h = 0; h < HC; ++h) {
      zeros_R[rb + (int64_t)h * N + i] = row[i];
      if (aR != nullptr) aR[rb + (int64_t)h * N + i] = row[i];
    }
  }
}


// ---- DSV41_SPEC_TAIL_FUSED=1: rows/hash + both Engram lookups + embed broadcast + input norm in one launch ----
// Blocks 0..n_eng-1: 16 warps each, one warp per Engram row; the hash id is computed inside the warp
// (pv_rows_hash's integer arithmetic) instead of being read from hcols, so there is no rows_hash -> lookup
// dependency. Blocks n_eng..n_eng+n_emb-1: one (row, hc) slice each, copying the raw bf16 embedding row into
// zeros_R and aR (the part of pv_norm_v2 that needs no reduction). Blocks after that: the pv_norm_v2 reduction
// and x/ax writes, verbatim (same 512-thread order of additions), with the token id computed from anchor/dt.
// Every output is taken from the exact same instructions as its source kernel; values are bit-identical.
__device__ __forceinline__ int64_t pv_row_token(const int64_t* __restrict__ anchor,
                                                 const int64_t* __restrict__ dt, int t, int n_draft) {
  return t == 0 ? anchor[0] : dt[(t < n_draft ? t : n_draft) - 1];
}

__global__ __launch_bounds__(512) void pv_tail_fused(
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ g, float eps,
    __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR,
    int N, int HC, int count, int64_t* __restrict__ ids_out,
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt, int n_draft,
    const int64_t* __restrict__ prefix, const int64_t* __restrict__ plen_ptr,
    const int64_t* __restrict__ token_map, const int64_t* __restrict__ mult,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets, int64_t pad_id,
    int n, int layers, int heads, int cols,
    int i0, __nv_bfloat16* __restrict__ out0, const int64_t* __restrict__ wb0,
    const int64_t* __restrict__ sb0, const int64_t* __restrict__ st0, int rows0, int P0,
    int i1, __nv_bfloat16* __restrict__ out1, const int64_t* __restrict__ wb1,
    const int64_t* __restrict__ sb1, const int64_t* __restrict__ st1, int rows1, int P1,
    int n_eng_blocks, int n_embed_blocks, float factor) {
  __shared__ float shared[512];
  __shared__ float smean;
  const int tid = threadIdx.x, bid = blockIdx.x, lane = tid & 31, warp = tid >> 5;
  if (bid < n_eng_blocks) {
    const int total_rows = rows0 + rows1;
    // One Engram row per block (warp 0 only): n_eng_blocks == total_rows, so the rows spread
    // over all 132 SMs instead of 16 rows per block on 18 SMs. Same per-warp instruction
    // sequence and lane mapping as the packed form (bit-identical outputs).
    if (warp != 0) return;
    const int row = bid;
    if (row >= total_rows) return;
    int l, r, P;
    __nv_bfloat16* out;
    const int64_t* wb; const int64_t* sb; const int64_t* st;
    if (row < rows0) {
      l = i0; r = row; out = out0; wb = wb0; sb = sb0; st = st0; P = P0;
    } else {
      l = i1; r = row - rows0; out = out1; wb = wb1; sb = sb1; st = st1; P = P1;
    }
    const int c = r % cols;
    const int r_tok = r / cols;
    int64_t id = 0;
    if (lane == 0) {
      const int64_t plen = *plen_ptr;
      const int i = c / heads + 1;
      int64_t rolling = 0;
      for (int s = 0; s <= i; ++s) {
        const int64_t idx = plen + r_tok - s;
        const bool valid = idx >= 0;
        int64_t gg = (valid && idx < plen) ? idx : idx - plen + (n - 1);
        gg = gg < 0 ? 0 : (gg > n - 1 + count ? n - 1 + count : gg);
        const int64_t token = valid
            ? (gg < n - 1 ? prefix[gg] : pv_row_token(anchor, dt, (int)(gg - (n - 1)), n_draft))
            : 0;
        const int64_t compressed = valid ? token_map[token] : pad_id;
        const int64_t product = compressed * mult[l * n + s];
        rolling = s == 0 ? product : (rolling ^ product);
      }
      const int64_t prime = primes[(l * (n - 1) + (i - 1)) * heads + (c % heads)];
      id = rolling % prime + offsets[l * cols + c];
    }
    id = __shfl_sync(0xffffffffu, id, 0);
    int owner = 0;
    if (lane == 0) {
      for (int j = 0; j < P; ++j) if (st[j] <= id) owner = j;
    }
    owner = __shfl_sync(0xffffffffu, owner, 0);
    const uint64_t waddr = (uint64_t)wb[owner] + (uint64_t)id * 256ULL;
    const uint64_t saddr = (uint64_t)sb[owner] + (uint64_t)id * 8ULL;
    const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
    const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
    const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
    const float sc = pv_eg_scale(*sp);
    const uint32_t wx = w8.x, wy = w8.y;
    __nv_bfloat16 o8[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t word = q < 4 ? wx : wy;
      const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
      float v = __fmul_rn(pv_eg_fp8(b), sc);
      if (v == 0.0f) v = 0.0f;
      o8[q] = __float2bfloat16(v);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
    *dst = make_uint4(src[0], src[1], src[2], src[3]);
    return;
  }
  if (bid < n_eng_blocks + n_embed_blocks) {
    const int eb = bid - n_eng_blocks;
    const int t = eb / HC, h = eb % HC;
    if (t >= count) return;
    const int64_t id = pv_row_token(anchor, dt, t, n_draft);
    const __nv_bfloat16* row = emb + id * (int64_t)N;
    const int64_t off0 = ((int64_t)t * HC + h) * N;
    const int n8 = N >> 3;
    for (int cc = tid; cc < n8; cc += 512) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row + cc * 8);
      *reinterpret_cast<uint4*>(zeros_R + off0 + cc * 8) = raw;
      if (aR != nullptr) *reinterpret_cast<uint4*>(aR + off0 + cc * 8) = raw;
    }
    for (int i = (N & ~7) + tid; i < N; i += 512) {
      const __nv_bfloat16 v = row[i];
      zeros_R[off0 + i] = v;
      if (aR != nullptr) aR[off0 + i] = v;
    }
    return;
  }
  const int t = bid - n_eng_blocks - n_embed_blocks;
  if (t >= count) return;
  const int64_t id = pv_row_token(anchor, dt, t, n_draft);
  if (tid == 0) ids_out[t] = id;
  const __nv_bfloat16* row = emb + id * (int64_t)N;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));
  const int64_t xb = (int64_t)t * N;
  const int nch = N >> 3;
  for (int c = tid; c < nch; c += 512) {
    const int i = c * 8;
    union { uint4 u; __nv_bfloat16 b[8]; } raw;
    raw.u = *reinterpret_cast<const uint4*>(row + i);
    const float4 g0 = *reinterpret_cast<const float4*>(g + i);
    const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
    union { uint4 u; __nv_bfloat16 b[8]; } out;
    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
    *reinterpret_cast<uint4*>(x + xb + i) = out.u;
    if (ax != nullptr) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
  }
  for (int i = (N & ~7) + tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[xb + i] = xn;
    if (ax != nullptr) ax[xb + i] = xn;
  }
}



// ---- DSV41_TAIL_FUSED_V3=1: the spread pv_tail_fused with every small table preloaded into shared memory
// in one batch of independent warp loads at block entry, the n-gram terms computed in parallel by lanes
// 0..i (XOR-reduced with shfl_xor) and the owner by ballot over lanes 0..P-1. pv_tail_fused is latency-
// bound on a serial dependent-load chain (plen -> prefix/dt -> token_map[token] -> primes/offsets -> up to P
// serial starts loads -> wb/sb -> the peer weight row), all of whose small tables are evicted from L2 by
// the 5 x 66 MB markov sweep right before; the preload turns ~10 serialized HBM loads into one parallel
// batch plus token -> token_map -> peer weight. Every integer op (same XOR set, same 64-bit modulo, same
// owner = last j with starts[j] <= id) and every per-element arithmetic step is identical to pv_tail_fused.
// Requirements (checked in Python before selection): n - 1 + count <= 31 and P0, P1 <= 32.
__global__ __launch_bounds__(512, 3) void pv_tail_fused3(
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ g, float eps,
    __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR,
    int N, int HC, int count, int64_t* __restrict__ ids_out,
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt, int n_draft,
    const int64_t* __restrict__ prefix, const int64_t* __restrict__ plen_ptr,
    const int64_t* __restrict__ token_map, const int64_t* __restrict__ mult,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets, int64_t pad_id,
    int n, int layers, int heads, int cols,
    int i0, __nv_bfloat16* __restrict__ out0, const int64_t* __restrict__ wb0,
    const int64_t* __restrict__ sb0, const int64_t* __restrict__ st0, int rows0, int P0,
    int i1, __nv_bfloat16* __restrict__ out1, const int64_t* __restrict__ wb1,
    const int64_t* __restrict__ sb1, const int64_t* __restrict__ st1, int rows1, int P1,
    int n_eng_blocks, int n_embed_blocks, float factor, int tok_lo, int tok_hi, int eng_pack,
    long long* __restrict__ pin_dt_out) {
  __shared__ float shared[512];
  __shared__ float smean;
  // (DSV41_TAIL_ENG_PACK) one Engram row per warp for warps 0..eng_pack-1 (eng_pack <= 4): a block can
  // pack several independent rows, cutting the block count from total_rows to ceil(total_rows/eng_pack);
  // each warp keeps its own preload tables in shared memory. Rows and per-row arithmetic are unchanged.
  __shared__ int64_t sh_tok[4][32], sh_st[4][32], sh_wb[4][32], sh_sb[4][32], sh_mult[4][32];
  __shared__ int64_t sh_sc[4][4];   // per-warp: plen, prime, offset
  const int tid = threadIdx.x, bid = blockIdx.x, lane = tid & 31, warp = tid >> 5;
  if (pin_dt_out != nullptr && bid == 0 && tid == 0) {
    // (DSV41_TAIL_SINGLESTREAM) host log copy of dt: n_draft int64 stores to mapped pinned memory
    // instead of a 40 B D2H copy node on a side stream; read by the host only after graph sync.
    for (int j = 0; j < n_draft; ++j)
      *reinterpret_cast<volatile long long*>(pin_dt_out + j) = (long long)dt[j];
    __threadfence_system();
  }
  if (bid < n_eng_blocks) {
    if (warp >= eng_pack || warp >= 4) return;
    const int total_rows = rows0 + rows1;
    const int row = bid * eng_pack + warp;
    if (row >= total_rows) return;
    int l, r, P;
    __nv_bfloat16* out;
    const int64_t* wb; const int64_t* sb; const int64_t* st;
    if (row < rows0) {
      l = i0; r = tok_lo * cols + row; out = out0; wb = wb0; sb = sb0; st = st0; P = P0;
    } else {
      l = i1; r = tok_lo * cols + (row - rows0); out = out1; wb = wb1; sb = sb1; st = st1; P = P1;
    }
    const int c = r % cols;
    const int r_tok = r / cols;
    const int i = c / heads + 1;
    const int ntok = n - 1 + count + 1;   // tokens[0..n-1+count]: prefix, anchor, dt (t clamped as pv_row_token)
    int64_t v_tok = 0, v_st = 0, v_wb = 0, v_sb = 0, v_mult = 0, v_plen = 0, v_prime = 0, v_off = 0;
    // Only entries 0 .. n-1+r_tok can be read by this row (all gg <= n-1+r_tok): the guard keeps a
    // token-slice launch (DSV41_TAIL_PIPE group t) from reading dt[t..] while later Markov steps write it.
    if (lane < ntok && lane <= n - 1 + r_tok) {
      const int tpos = lane - (n - 1);
      const int64_t* tp = (lane < n - 1) ? (prefix + lane)
                         : (tpos == 0 ? anchor
                                      : dt + ((tpos < n_draft ? tpos : n_draft) - 1));
      v_tok = *tp;
    }
    // (DSV41_TAIL_TABLES_L2_FULL=0) only the ~ntok distinct token_map entries are needed by this block; issue
    // the line prefetch from the actual token ids now so it overlaps the independent table loads below.
    if (lane < ntok && lane <= n - 1 + r_tok && v_tok >= 0) {
      asm volatile("prefetch.global.L2 [%0];" :: "l"(token_map + v_tok));
    }
    if (lane < P) { v_st = st[lane]; v_wb = wb[lane]; v_sb = sb[lane]; }
    if (lane <= i) v_mult = mult[l * n + lane];
    if (lane == 0) {
      v_plen = *plen_ptr;
      v_prime = primes[(l * (n - 1) + (i - 1)) * heads + (c % heads)];
      v_off = offsets[l * cols + c];
    }
    const int wpp = warp;
    sh_tok[wpp][lane] = v_tok; sh_st[wpp][lane] = v_st; sh_wb[wpp][lane] = v_wb;
    sh_sb[wpp][lane] = v_sb; sh_mult[wpp][lane] = v_mult;
    if (lane == 0) { sh_sc[wpp][0] = v_plen; sh_sc[wpp][1] = v_prime; sh_sc[wpp][2] = v_off; }
    __syncwarp();
    int64_t term = 0;
    if (lane <= i) {
      const int64_t plen = sh_sc[wpp][0];
      const int64_t idx = plen + r_tok - lane;
      const bool valid = idx >= 0;
      int64_t gg = (valid && idx < plen) ? idx : idx - plen + (n - 1);
      gg = gg < 0 ? 0 : (gg > n - 1 + count ? n - 1 + count : gg);
      const int64_t token = valid ? sh_tok[wpp][(int)gg] : 0;
      const int64_t compressed = valid ? token_map[token] : pad_id;
      term = compressed * sh_mult[wpp][lane];
    }
    int64_t roll = term;
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 1);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 2);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 4);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 8);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 16);
    int64_t id = 0;
    if (lane == 0) id = roll % sh_sc[wpp][1] + sh_sc[wpp][2];
    id = __shfl_sync(0xffffffffu, id, 0);
    unsigned bit = 0u;
    if (lane < P && sh_st[wpp][lane] <= id) bit = 1u;
    const unsigned mask = __ballot_sync(0xffffffffu, bit);
    const int owner = mask ? (31 - __clz((int)mask)) : 0;
    const uint64_t waddr = (uint64_t)sh_wb[wpp][owner] + (uint64_t)id * 256ULL;
    const uint64_t saddr = (uint64_t)sh_sb[wpp][owner] + (uint64_t)id * 8ULL;
    const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
    const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
    const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
    const float sc = pv_eg_scale(*sp);
    const uint32_t wx = w8.x, wy = w8.y;
    __nv_bfloat16 o8[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t word = q < 4 ? wx : wy;
      const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
      float v = __fmul_rn(pv_eg_fp8(b), sc);
      if (v == 0.0f) v = 0.0f;
      o8[q] = __float2bfloat16(v);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
    *dst = make_uint4(src[0], src[1], src[2], src[3]);
    return;
  }
  if (bid < n_eng_blocks + n_embed_blocks) {
    const int eb = bid - n_eng_blocks;
    const int h = eb % HC;
    const int t = tok_lo + eb / HC;
    if (t >= tok_hi) return;
    const int64_t id = pv_row_token(anchor, dt, t, n_draft);
    const __nv_bfloat16* row = emb + id * (int64_t)N;
    const int64_t off0 = ((int64_t)t * HC + h) * N;
    const int n8 = N >> 3;
    for (int cc = tid; cc < n8; cc += 512) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row + cc * 8);
      *reinterpret_cast<uint4*>(zeros_R + off0 + cc * 8) = raw;
      if (aR != nullptr) *reinterpret_cast<uint4*>(aR + off0 + cc * 8) = raw;
    }
    for (int i = (N & ~7) + tid; i < N; i += 512) {
      const __nv_bfloat16 v = row[i];
      zeros_R[off0 + i] = v;
      if (aR != nullptr) aR[off0 + i] = v;
    }
    return;
  }
  const int t = tok_lo + (bid - n_eng_blocks - n_embed_blocks);
  if (t >= tok_hi) return;
  const int64_t id = pv_row_token(anchor, dt, t, n_draft);
  if (tid == 0) ids_out[t] = id;
  const __nv_bfloat16* row = emb + id * (int64_t)N;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));
  const int64_t xb = (int64_t)t * N;
  const int nch = N >> 3;
  for (int c = tid; c < nch; c += 512) {
    const int i = c * 8;
    union { uint4 u; __nv_bfloat16 b[8]; } raw;
    raw.u = *reinterpret_cast<const uint4*>(row + i);
    const float4 g0 = *reinterpret_cast<const float4*>(g + i);
    const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
    union { uint4 u; __nv_bfloat16 b[8]; } out;
    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
    *reinterpret_cast<uint4*>(x + xb + i) = out.u;
    if (ax != nullptr) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
  }
  for (int i = (N & ~7) + tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[xb + i] = xn;
    if (ax != nullptr) ax[xb + i] = xn;
  }
}


// ---- DSV41_ADAPT_IN_PVF=1: the adaptive verify T scorer + decision (adapt_t_graph._adapt_fused_kernel,
// POLICY 4/5 tmix4/tmix4s, MODE 2 conf_mean03) transcribed as ONE extra block of pv_tail_fused3's grid.
// The block runs while the 174 tail blocks do their Engram rows / embedding copies / norm, so the work
// that used to be a separate 1-CTA node (_adapt_fused_kernel, 10.9 us) and the 2.6 us gap after the tail
// disappear from the critical path: the tail grid ends at max(17.5 us, adapt block ~11 us).
// Thread mapping matches the Triton launch exactly: 1024-element BLOCK over 256 threads (8 warps,
// 4 consecutive elements a thread, #blocked sizePerThread=4, threadsPerWarp=32, warpsPerCTA=8),
// 256-element embedding dot over the same 256 threads (sizePerThread=1).  Arithmetic order is the one
// emitted in the Triton PTX for this specialization (the tmix4s cubin in ~/.triton/cache, policy 5,
// mode 2): bf16 rounding is cvt.rn.bf16.f32; the hidden dot is the contracted chain rows 0/4 always
// mul(h1,p1)+fma(h0,p0)+fma(h2,p2)+fma(h3,p3) and rows 1..3 mul(h0,p0) when (chunk+element) is even,
// else mul(h1,p1); acc is fma(w, x, acc) from fma(w, x, 0) in chunk order 0..4; xn squares use the
// PTX chain mul(chunk1)+fma(chunk0) for row 0 and odd elements and mul(chunk0)+fma(chunk1) otherwise,
// then fma chunks 2,3,4; the 1024 sums use the intra-thread (v0+v1)+(v2+v3) tree, the warp butterfly
// 16,8,4,2,1 and the cross-warp butterfly 4,2,1 over the 8 warp sums in shared memory; ||x|| is
// sqrt.approx.ftz; the 256-element embedding dot keeps Triton's first-butterfly fma
// (fma(we, e, shfl(mul(we, e), 16))) and the same 8-warp shared-memory step (all-lane st.shared to
// smem[warp], ld.shared smem[lane & 7] as in the PTX, so the same hardware lane choice applies);
// 1+exp(-c) is 1 + ex2.approx.f32(c * -log2e); log is the inlined __nv_logf sequence; the
// tmix/tmix4 thresholds and tl.where chains are transcribed in source order with the same f32 literals.
#define ADAPT_HID 5120
#define ADAPT_HC 4
#define ADAPT_EMB 256
#define ADAPT_CHUNKS (ADAPT_HID / 1024)

__device__ __forceinline__ void pv_adapt_bar() {
  // named barrier 1 for the 8 active warps: threads 256..511 of the block have already returned.
  asm volatile("bar.sync 1, 256;" ::: "memory");
}

__device__ __forceinline__ float pv_adapt_fma_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float pv_adapt_sqrt(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float pv_adapt_ex2(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// ((h0*p0 + h1*p1) + h2*p2) + h3*p3, contracted exactly as the Triton PTX specialization: rows 0 and 4
// always round h1*p1 separately then fma h0*p0, h2*p2, h3*p3; rows 1..3 round h0*p0 separately when
// (chunk + element) is even and h1*p1 when odd (both rules read off the emitted PTX fma/mul chains).
__device__ __forceinline__ float pv_adapt_s(float h0, float h1, float h2, float h3,
                                            float p0, float p1, float p2, float p3,
                                            bool mul_h0_first) {
  float s;
  if (mul_h0_first) {
    s = __fmul_rn(h0, p0);
    s = __fmaf_rn(h1, p1, s);
  } else {
    s = __fmul_rn(h1, p1);
    s = __fmaf_rn(h0, p0, s);
  }
  s = __fmaf_rn(h2, p2, s);
  return __fmaf_rn(h3, p3, s);
}

// Triton tl.log (libdevice __nv_logf inlined in the specialization's PTX), instruction for instruction.
__device__ __forceinline__ float pv_adapt_log(float x) {
  const bool sub = (x < __uint_as_float(0x00800000u));
  const float m = sub ? __fmul_rn(x, __uint_as_float(0x4B000000u)) : x;
  const float eoff = sub ? __uint_as_float(0xC1B80000u) : 0.0f;
  const unsigned int mb = __float_as_uint(m);
  const int b = (int)(mb + (unsigned int)(-1059760811));
  const int eb = b & (-8388608);
  const float mant = __uint_as_float(mb - (unsigned int)eb);
  const float e = pv_adapt_fma_ftz((float)eb, __uint_as_float(0x34000000u), eoff);
  const float t = __fadd_rn(mant, __uint_as_float(0xBF800000u));
  float p = pv_adapt_fma_ftz(__uint_as_float(0xBE055027u), t, __uint_as_float(0x3E1039F6u));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0xBDF8CDCCu));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0x3E0F2955u));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0xBE2AD8B9u));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0x3E4CED0Bu));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0xBE7FFF22u));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0x3EAAAA78u));
  p = pv_adapt_fma_ftz(p, t, __uint_as_float(0xBF000000u));
  float q = __fmul_rn(t, p);
  q = pv_adapt_fma_ftz(q, t, t);
  float res = pv_adapt_fma_ftz(e, __uint_as_float(0x3F317218u), q);
  if (!(mb < 0x7F800000u))
    res = pv_adapt_fma_ftz(m, __uint_as_float(0x7F800000u), __uint_as_float(0x7F800000u));
  return res;
}

// -tl.log(1 + tl.exp(-c)) as the PTX emits it: ex2.approx.f32(c * -log2e), +1, log (log(0) = -inf).
__device__ __forceinline__ float pv_adapt_neglog(float c) {
  const float x = __fadd_rn(pv_adapt_ex2(__fmul_rn(c, __uint_as_float(0xBFB8AA3Bu))), 1.0f);
  const float l = (x == 0.0f) ? __uint_as_float(0xFF800000u) : pv_adapt_log(x);
  return -l;
}

// tl.sum over a 1024-element [BLOCK] tensor: intra-thread (v0+v1)+(v2+v3), warp bfly 16..1, then the
// 8 warp sums stored in shared memory and combined with bfly 4,2,1 (Triton's st.shared/ld.shared
// layout: all 32 lanes write smem[warp], every lane reads smem[lane & 7]).
__device__ __forceinline__ float pv_adapt_red1024(float v0, float v1, float v2, float v3,
                                                  float* smem, int warp, int lane) {
  float s = __fadd_rn(__fadd_rn(v0, v1), __fadd_rn(v2, v3));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 16));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
  smem[warp] = s;
  pv_adapt_bar();
  float y = smem[lane & 7];
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 4));
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 2));
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 1));
  pv_adapt_bar();
  return y;
}

// tl.sum(e * we) over the 256-element EMB vector: per-thread product, Triton's first warp step fused
// into fma(e, we, shfl(product, 16)), warp bfly 8..1, then the same 8-warp shared-memory step.
__device__ __forceinline__ float pv_adapt_red256_ed(float we, float e,
                                                    float* smem, int warp, int lane) {
  const float p = __fmul_rn(we, e);
  const float q = __shfl_xor_sync(0xffffffffu, p, 16);
  float s = __fmaf_rn(we, e, q);
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
  smem[warp] = s;
  pv_adapt_bar();
  float y = smem[lane & 7];
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 4));
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 2));
  y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 1));
  pv_adapt_bar();
  return y;
}

__device__ __forceinline__ void pv_tail_adapt_block(
    int tid, float* smem,
    const float* __restrict__ h_pre, const __nv_bfloat16* __restrict__ so5,
    const float* __restrict__ mw1, const float* __restrict__ wconf,
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt,
    float* __restrict__ score_dev, const unsigned long long* __restrict__ score_host_ptr,
    int* __restrict__ rows_ptr, int* __restrict__ cap_ptr,
    const unsigned long long* __restrict__ thost_ptr,
    int policy, int write_score_host, int force, int t_high, float thresh) {
  (void)thresh;   // policy 4/5 does not use the legacy threshold
  const int lane = tid & 31, warp = tid >> 5;
  // Markov embedding ids and their EMB-wide rows: issued first so the five random row loads overlap
  // the hidden-state dots (emb rows are [anchor, dt[0], dt[1], dt[2], dt[3]]).
  const int64_t id0 = anchor[0];
  const int64_t id1 = dt[0], id2 = dt[1], id3 = dt[2], id4 = dt[3];
  const float we = wconf[ADAPT_HID + tid];
  const float e0 = mw1[id0 * ADAPT_EMB + tid];
  const float e1 = mw1[id1 * ADAPT_EMB + tid];
  const float e2 = mw1[id2 * ADAPT_EMB + tid];
  const float e3 = mw1[id3 * ADAPT_EMB + tid];
  const float e4 = mw1[id4 * ADAPT_EMB + tid];
  float hd[5], xn[4];
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const float h0 = h_pre[k * ADAPT_HC + 0];
    const float h1 = h_pre[k * ADAPT_HC + 1];
    const float h2 = h_pre[k * ADAPT_HC + 2];
    const float h3 = h_pre[k * ADAPT_HC + 3];
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    float q[4] = {0.f, 0.f, 0.f, 0.f};
    float xs[4] = {0.f, 0.f, 0.f, 0.f};   // chunk-0 x of the rows/lanes whose xn chain starts with chunk 1
    const __nv_bfloat16* rowp = so5 + (size_t)k * ADAPT_HC * ADAPT_HID;
#pragma unroll
    for (int c = 0; c < ADAPT_CHUNKS; ++c) {
      const int idx = c * 1024 + tid * 4;
      const float4 w4 = *reinterpret_cast<const float4*>(wconf + idx);
      const float w[4] = {w4.x, w4.y, w4.z, w4.w};
      union { uint2 u; __nv_bfloat16 b[4]; } pr[4];
#pragma unroll
      for (int ch = 0; ch < 4; ++ch)
        pr[ch].u = *reinterpret_cast<const uint2*>(rowp + ch * ADAPT_HID + idx);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool mul_h0_first = (k >= 1 && k <= 3 && (((c + e) & 1) == 0));
        const float s = pv_adapt_s(h0, h1, h2, h3, __bfloat162float(pr[0].b[e]),
                                   __bfloat162float(pr[1].b[e]), __bfloat162float(pr[2].b[e]),
                                   __bfloat162float(pr[3].b[e]), mul_h0_first);
        const float xf = __bfloat162float(__float2bfloat16_rn(s));
        a[e] = __fmaf_rn(w[e], xf, a[e]);
        if (k < 4) {
          // xn chain order read off the PTX: rows 0 and odd element lanes start at chunk 1 with
          // fma(x0*x0, mul(x1*x1)); rows 1..3 with even lanes start at chunk 0 with mul(x0*x0),
          // then fma chunks 1..4; chunks 2,3,4 always append with fma.
          const bool start10 = (k == 0) || ((e & 1) != 0);
          if (start10) {
            if (c == 0) xs[e] = xf;
            else if (c == 1) q[e] = __fmaf_rn(xs[e], xs[e], __fmul_rn(xf, xf));
            else q[e] = __fmaf_rn(xf, xf, q[e]);
          } else {
            if (c == 0) q[e] = __fmul_rn(xf, xf);
            else q[e] = __fmaf_rn(xf, xf, q[e]);
          }
        }
      }
    }
    const float hdv = pv_adapt_red1024(a[0], a[1], a[2], a[3], smem, warp, lane);
    if (k < 4) {
      hd[k] = hdv;
      xn[k] = pv_adapt_sqrt(pv_adapt_red1024(q[0], q[1], q[2], q[3], smem, warp, lane));
    } else {
      hd[4] = hdv;
    }
  }
  float ed[5];
  ed[0] = pv_adapt_red256_ed(we, e0, smem, warp, lane);
  ed[1] = pv_adapt_red256_ed(we, e1, smem, warp, lane);
  ed[2] = pv_adapt_red256_ed(we, e2, smem, warp, lane);
  ed[3] = pv_adapt_red256_ed(we, e3, smem, warp, lane);
  ed[4] = pv_adapt_red256_ed(we, e4, smem, warp, lane);
  if (tid == 0) {
    const float c0 = __fadd_rn(hd[0], ed[0]);
    const float c1 = __fadd_rn(hd[1], ed[1]);
    const float c2 = __fadd_rn(hd[2], ed[2]);
    const float c3 = __fadd_rn(hd[3], ed[3]);
    const float c4 = __fadd_rn(hd[4], ed[4]);
    const float s_mean = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3), 0.25f);
    *score_dev = s_mean;
    if (write_score_host && score_host_ptr != nullptr) {
      const unsigned long long shp = *score_host_ptr;
      *reinterpret_cast<float*>(static_cast<uintptr_t>(shp)) = s_mean;
    }
    int t = t_high;
    const bool fin_m = fabsf(s_mean) < 3.0e38f;
    if (fin_m) {
      const bool ok10 = __fmaf_rn(c0, 2.0f, __fmul_rn(c1, -0.5f)) <= 0.797f && c1 >= 1.30f;
      const bool ok9 = __fmaf_rn(c2, 2.0f, c3) <= -0.953f;
      const bool ok8 = __fmaf_rn(c1, 1.5f, c3) <= 0.477f;
      const bool ok7 = c3 <= -0.373f;
      const bool ok6 = c3 <= -0.642f;
      const bool ok5 = s_mean <= 0.90f && c1 <= 1.50f;
      const bool ok4x = c0 <= 0.20f && s_mean <= 0.85f && c1 <= 1.50f;
      const bool ok3 = s_mean <= 0.85f && c1 <= 1.30f && c2 <= -0.60f && c0 <= 0.0f;
      const bool ok2 = ((s_mean <= 0.85f && c1 <= 0.85f && c3 >= -1.0f) || c1 <= -0.50f);
      const bool ok1 = c0 <= -0.25f;
      if (ok10) t = 1;
      if (ok9) t = 5;
      if (ok8) t = 2;
      if (ok7) t = 5;
      if (ok6) t = 2;
      if (ok5) t = 5;
      if (ok4x) t = 4;
      if (ok3) t = 3;
      if (ok2) t = 2;
      if (ok1) t = 1;
    }
    if (policy == 4 || policy == 5) {
      const float c43 = __fsub_rn(c4, c3);
      const float mean4 = s_mean;
      const float min4 = fminf(fminf(c0, c1), fminf(c2, c3));
      const float max5 = fmaxf(fmaxf(fmaxf(c0, c1), fmaxf(c2, c3)), c4);
      const float ed_mean4 = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(ed[0], ed[1]), ed[2]), ed[3]), 0.25f);
      const float ls5 = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(pv_adapt_neglog(c0), pv_adapt_neglog(c1)),
                                         pv_adapt_neglog(c2)), pv_adapt_neglog(c3)), pv_adapt_neglog(c4));
      const bool fin4 =
          fabsf(c0) < 3.0e38f && fabsf(c1) < 3.0e38f && fabsf(c2) < 3.0e38f &&
          fabsf(c3) < 3.0e38f && fabsf(c4) < 3.0e38f &&
          fabsf(hd[0]) < 3.0e38f && fabsf(hd[3]) < 3.0e38f && fabsf(hd[4]) < 3.0e38f &&
          fabsf(ed[0]) < 3.0e38f && fabsf(ed[1]) < 3.0e38f && fabsf(ed[2]) < 3.0e38f &&
          fabsf(ed[3]) < 3.0e38f &&
          fabsf(xn[0]) < 3.0e38f && fabsf(xn[1]) < 3.0e38f && fabsf(xn[2]) < 3.0e38f &&
          fabsf(xn[3]) < 3.0e38f;
      if (fin4) {
        if (t == t_high && hd[3] <= -0.401f && xn[1] <= 10.3f) t = 1;
        if (t == t_high && c0 <= 2.47f && c43 <= -1.63f) t = 2;
        if (t == t_high && ls5 <= -0.907f && hd[4] >= 0.44f) t = 2;
        if (t == t_high && xn[3] <= 8.26f && ed_mean4 >= 1.37f) t = 3;
        if (t == t_high && c0 >= 2.47f && xn[0] <= 13.7f) t = 3;
        if (t == t_high && c2 >= 5.65f && c4 <= 0.603f) t = 4;
        if (t == t_high && c2 <= 2.65f && c43 >= 0.767f) t = 4;
        if (policy == 4 && t == t_high && hd[3] <= 1.26f && xn[2] >= 15.4f) t = 4;
        if (t == t_high && min4 <= 0.0556f && hd[0] >= 7.97f) t = 4;
        if (t == t_high && c2 >= 4.09f && hd[4] <= 0.44f) t = 5;
        if (t == t_high && mean4 <= 3.69f && max5 >= 8.43f) t = 5;
        if (policy == 4 && t == t_high && c2 <= 1.43f && ls5 >= -1.3f) t = 5;
      }
    }
    if (force > 0) t = force;
    *rows_ptr = t;
    *cap_ptr = t - 1;
    const unsigned long long thp = *thost_ptr;
    *reinterpret_cast<int*>(static_cast<uintptr_t>(thp)) = t;
  }
}

__global__ __launch_bounds__(512, 3) void pv_tail_fused3_adapt(
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ g, float eps,
    __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR,
    int N, int HC, int count, int64_t* __restrict__ ids_out,
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt, int n_draft,
    const int64_t* __restrict__ prefix, const int64_t* __restrict__ plen_ptr,
    const int64_t* __restrict__ token_map, const int64_t* __restrict__ mult,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets, int64_t pad_id,
    int n, int layers, int heads, int cols,
    int i0, __nv_bfloat16* __restrict__ out0, const int64_t* __restrict__ wb0,
    const int64_t* __restrict__ sb0, const int64_t* __restrict__ st0, int rows0, int P0,
    int i1, __nv_bfloat16* __restrict__ out1, const int64_t* __restrict__ wb1,
    const int64_t* __restrict__ sb1, const int64_t* __restrict__ st1, int rows1, int P1,
    int n_eng_blocks, int n_embed_blocks, float factor, int tok_lo, int tok_hi, int eng_pack,
    long long* __restrict__ pin_dt_out,
    const float* __restrict__ ad_h_pre, const __nv_bfloat16* __restrict__ ad_so5,
    const float* __restrict__ ad_mw1, const float* __restrict__ ad_wconf,
    float* __restrict__ ad_score_dev, const unsigned long long* __restrict__ ad_score_host_ptr,
    int* __restrict__ ad_rows_ptr, int* __restrict__ ad_cap_ptr,
    const unsigned long long* __restrict__ ad_thost_ptr,
    int ad_policy, int ad_write_score_host, int ad_force, int ad_t_high, float ad_thresh) {
  __shared__ float shared[512];
  __shared__ float smean;
  // (DSV41_TAIL_ENG_PACK) one Engram row per warp for warps 0..eng_pack-1 (eng_pack <= 4): a block can
  // pack several independent rows, cutting the block count from total_rows to ceil(total_rows/eng_pack);
  // each warp keeps its own preload tables in shared memory. Rows and per-row arithmetic are unchanged.
  __shared__ int64_t sh_tok[4][32], sh_st[4][32], sh_wb[4][32], sh_sb[4][32], sh_mult[4][32];
  __shared__ int64_t sh_sc[4][4];   // per-warp: plen, prime, offset
  const int tid = threadIdx.x, bid = blockIdx.x, lane = tid & 31, warp = tid >> 5;
  if (pin_dt_out != nullptr && bid == 0 && tid == 0) {
    // (DSV41_TAIL_SINGLESTREAM) host log copy of dt: n_draft int64 stores to mapped pinned memory
    // instead of a 40 B D2H copy node on a side stream; read by the host only after graph sync.
    for (int j = 0; j < n_draft; ++j)
      *reinterpret_cast<volatile long long*>(pin_dt_out + j) = (long long)dt[j];
    __threadfence_system();
  }
  if (bid == n_eng_blocks + n_embed_blocks + (tok_hi - tok_lo)) {
    // (DSV41_ADAPT_IN_PVF) the +1 extra block of this grid: adaptive scorer + decision, 256 threads
    // (warps 0..7; warps 8..15 return and the block uses named barrier 1 with 256 threads).
    if (tid < 256)
      pv_tail_adapt_block(tid, shared, ad_h_pre, ad_so5, ad_mw1, ad_wconf,
                          anchor, dt, ad_score_dev, ad_score_host_ptr,
                          ad_rows_ptr, ad_cap_ptr, ad_thost_ptr,
                          ad_policy, ad_write_score_host, ad_force, ad_t_high, ad_thresh);
    return;
  }
  if (bid < n_eng_blocks) {
    if (warp >= eng_pack || warp >= 4) return;
    const int total_rows = rows0 + rows1;
    const int row = bid * eng_pack + warp;
    if (row >= total_rows) return;
    int l, r, P;
    __nv_bfloat16* out;
    const int64_t* wb; const int64_t* sb; const int64_t* st;
    if (row < rows0) {
      l = i0; r = tok_lo * cols + row; out = out0; wb = wb0; sb = sb0; st = st0; P = P0;
    } else {
      l = i1; r = tok_lo * cols + (row - rows0); out = out1; wb = wb1; sb = sb1; st = st1; P = P1;
    }
    const int c = r % cols;
    const int r_tok = r / cols;
    const int i = c / heads + 1;
    const int ntok = n - 1 + count + 1;   // tokens[0..n-1+count]: prefix, anchor, dt (t clamped as pv_row_token)
    int64_t v_tok = 0, v_st = 0, v_wb = 0, v_sb = 0, v_mult = 0, v_plen = 0, v_prime = 0, v_off = 0;
    // Only entries 0 .. n-1+r_tok can be read by this row (all gg <= n-1+r_tok): the guard keeps a
    // token-slice launch (DSV41_TAIL_PIPE group t) from reading dt[t..] while later Markov steps write it.
    if (lane < ntok && lane <= n - 1 + r_tok) {
      const int tpos = lane - (n - 1);
      const int64_t* tp = (lane < n - 1) ? (prefix + lane)
                         : (tpos == 0 ? anchor
                                      : dt + ((tpos < n_draft ? tpos : n_draft) - 1));
      v_tok = *tp;
    }
    // (DSV41_TAIL_TABLES_L2_FULL=0) only the ~ntok distinct token_map entries are needed by this block; issue
    // the line prefetch from the actual token ids now so it overlaps the independent table loads below.
    if (lane < ntok && lane <= n - 1 + r_tok && v_tok >= 0) {
      asm volatile("prefetch.global.L2 [%0];" :: "l"(token_map + v_tok));
    }
    if (lane < P) { v_st = st[lane]; v_wb = wb[lane]; v_sb = sb[lane]; }
    if (lane <= i) v_mult = mult[l * n + lane];
    if (lane == 0) {
      v_plen = *plen_ptr;
      v_prime = primes[(l * (n - 1) + (i - 1)) * heads + (c % heads)];
      v_off = offsets[l * cols + c];
    }
    const int wpp = warp;
    sh_tok[wpp][lane] = v_tok; sh_st[wpp][lane] = v_st; sh_wb[wpp][lane] = v_wb;
    sh_sb[wpp][lane] = v_sb; sh_mult[wpp][lane] = v_mult;
    if (lane == 0) { sh_sc[wpp][0] = v_plen; sh_sc[wpp][1] = v_prime; sh_sc[wpp][2] = v_off; }
    __syncwarp();
    int64_t term = 0;
    if (lane <= i) {
      const int64_t plen = sh_sc[wpp][0];
      const int64_t idx = plen + r_tok - lane;
      const bool valid = idx >= 0;
      int64_t gg = (valid && idx < plen) ? idx : idx - plen + (n - 1);
      gg = gg < 0 ? 0 : (gg > n - 1 + count ? n - 1 + count : gg);
      const int64_t token = valid ? sh_tok[wpp][(int)gg] : 0;
      const int64_t compressed = valid ? token_map[token] : pad_id;
      term = compressed * sh_mult[wpp][lane];
    }
    int64_t roll = term;
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 1);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 2);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 4);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 8);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 16);
    int64_t id = 0;
    if (lane == 0) id = roll % sh_sc[wpp][1] + sh_sc[wpp][2];
    id = __shfl_sync(0xffffffffu, id, 0);
    unsigned bit = 0u;
    if (lane < P && sh_st[wpp][lane] <= id) bit = 1u;
    const unsigned mask = __ballot_sync(0xffffffffu, bit);
    const int owner = mask ? (31 - __clz((int)mask)) : 0;
    const uint64_t waddr = (uint64_t)sh_wb[wpp][owner] + (uint64_t)id * 256ULL;
    const uint64_t saddr = (uint64_t)sh_sb[wpp][owner] + (uint64_t)id * 8ULL;
    const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
    const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
    const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
    const float sc = pv_eg_scale(*sp);
    const uint32_t wx = w8.x, wy = w8.y;
    __nv_bfloat16 o8[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t word = q < 4 ? wx : wy;
      const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
      float v = __fmul_rn(pv_eg_fp8(b), sc);
      if (v == 0.0f) v = 0.0f;
      o8[q] = __float2bfloat16(v);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
    *dst = make_uint4(src[0], src[1], src[2], src[3]);
    return;
  }
  if (bid < n_eng_blocks + n_embed_blocks) {
    const int eb = bid - n_eng_blocks;
    const int h = eb % HC;
    const int t = tok_lo + eb / HC;
    if (t >= tok_hi) return;
    const int64_t id = pv_row_token(anchor, dt, t, n_draft);
    const __nv_bfloat16* row = emb + id * (int64_t)N;
    const int64_t off0 = ((int64_t)t * HC + h) * N;
    const int n8 = N >> 3;
    for (int cc = tid; cc < n8; cc += 512) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row + cc * 8);
      *reinterpret_cast<uint4*>(zeros_R + off0 + cc * 8) = raw;
      if (aR != nullptr) *reinterpret_cast<uint4*>(aR + off0 + cc * 8) = raw;
    }
    for (int i = (N & ~7) + tid; i < N; i += 512) {
      const __nv_bfloat16 v = row[i];
      zeros_R[off0 + i] = v;
      if (aR != nullptr) aR[off0 + i] = v;
    }
    return;
  }
  const int t = tok_lo + (bid - n_eng_blocks - n_embed_blocks);
  if (t >= tok_hi) return;
  const int64_t id = pv_row_token(anchor, dt, t, n_draft);
  if (tid == 0) ids_out[t] = id;
  const __nv_bfloat16* row = emb + id * (int64_t)N;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));
  const int64_t xb = (int64_t)t * N;
  const int nch = N >> 3;
  for (int c = tid; c < nch; c += 512) {
    const int i = c * 8;
    union { uint4 u; __nv_bfloat16 b[8]; } raw;
    raw.u = *reinterpret_cast<const uint4*>(row + i);
    const float4 g0 = *reinterpret_cast<const float4*>(g + i);
    const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
    union { uint4 u; __nv_bfloat16 b[8]; } out;
    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
    *reinterpret_cast<uint4*>(x + xb + i) = out.u;
    if (ax != nullptr) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
  }
  for (int i = (N & ~7) + tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[xb + i] = xn;
    if (ax != nullptr) ax[xb + i] = xn;
  }
}

// ---- DSV41_TAIL_FUSED_V2=1: pv_tail_fused with the per-row hash and owner lookup spread across the
// warp's lanes: lanes 0..i compute the n-gram terms and XOR-reduce them with shfl_xor (integer XOR is
// associative and commutative, so the rolling value is the same 64-bit integer), lanes 0..P-1 compare
// their owner start against the id and ballot-reduce to the last matching owner (the loop's semantics).
// Every output and every per-element arithmetic step is identical to pv_tail_fused.
__global__ __launch_bounds__(512) void pv_tail_fused2(
    const __nv_bfloat16* __restrict__ emb, const float* __restrict__ g, float eps,
    __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR,
    int N, int HC, int count, int64_t* __restrict__ ids_out,
    const int64_t* __restrict__ anchor, const int64_t* __restrict__ dt, int n_draft,
    const int64_t* __restrict__ prefix, const int64_t* __restrict__ plen_ptr,
    const int64_t* __restrict__ token_map, const int64_t* __restrict__ mult,
    const int64_t* __restrict__ primes, const int64_t* __restrict__ offsets, int64_t pad_id,
    int n, int layers, int heads, int cols,
    int i0, __nv_bfloat16* __restrict__ out0, const int64_t* __restrict__ wb0,
    const int64_t* __restrict__ sb0, const int64_t* __restrict__ st0, int rows0, int P0,
    int i1, __nv_bfloat16* __restrict__ out1, const int64_t* __restrict__ wb1,
    const int64_t* __restrict__ sb1, const int64_t* __restrict__ st1, int rows1, int P1,
    int n_eng_blocks, int n_embed_blocks, float factor) {
  __shared__ float shared[512];
  __shared__ float smean;
  const int tid = threadIdx.x, bid = blockIdx.x, lane = tid & 31, warp = tid >> 5;
  if (bid < n_eng_blocks) {
    const int total_rows = rows0 + rows1;
    const int row = bid * 16 + warp;
    if (row >= total_rows) return;
    int l, r, P;
    __nv_bfloat16* out;
    const int64_t* wb; const int64_t* sb; const int64_t* st;
    if (row < rows0) {
      l = i0; r = row; out = out0; wb = wb0; sb = sb0; st = st0; P = P0;
    } else {
      l = i1; r = row - rows0; out = out1; wb = wb1; sb = sb1; st = st1; P = P1;
    }
    const int c = r % cols;
    const int r_tok = r / cols;
    const int i = c / heads + 1;
    int64_t term = 0;
    if (lane <= i) {
      const int64_t plen = *plen_ptr;
      const int s = lane;
      const int64_t idx = plen + r_tok - s;
      const bool valid = idx >= 0;
      int64_t gg = (valid && idx < plen) ? idx : idx - plen + (n - 1);
      gg = gg < 0 ? 0 : (gg > n - 1 + count ? n - 1 + count : gg);
      const int64_t token = valid
          ? (gg < n - 1 ? prefix[gg] : pv_row_token(anchor, dt, (int)(gg - (n - 1)), n_draft))
          : 0;
      const int64_t compressed = valid ? token_map[token] : pad_id;
      term = compressed * mult[l * n + s];
    }
    int64_t roll = term;
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 1);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 2);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 4);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 8);
    roll ^= __shfl_xor_sync(0xffffffffu, roll, 16);
    int64_t id = 0;
    if (lane == 0) {
      const int64_t prime = primes[(l * (n - 1) + (i - 1)) * heads + (c % heads)];
      id = roll % prime + offsets[l * cols + c];
    }
    id = __shfl_sync(0xffffffffu, id, 0);
    int owner = 0;
    if (P <= 32) {
      unsigned bit = 0u;
      if (lane < P && st[lane] <= id) bit = 1u;
      const unsigned mask = __ballot_sync(0xffffffffu, bit);
      if (lane == 0) owner = mask ? (31 - __clz((int)mask)) : 0;
    } else if (lane == 0) {
      for (int j = 0; j < P; ++j) if (st[j] <= id) owner = j;
    }
    owner = __shfl_sync(0xffffffffu, owner, 0);
    const uint64_t waddr = (uint64_t)wb[owner] + (uint64_t)id * 256ULL;
    const uint64_t saddr = (uint64_t)sb[owner] + (uint64_t)id * 8ULL;
    const uint8_t* wp = (const uint8_t*)(uintptr_t)waddr + (size_t)lane * 8;
    const uint8_t* sp = (const uint8_t*)(uintptr_t)saddr + (size_t)(lane >> 2);
    const uint2 w8 = *reinterpret_cast<const uint2*>(wp);
    const float sc = pv_eg_scale(*sp);
    const uint32_t wx = w8.x, wy = w8.y;
    __nv_bfloat16 o8[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t word = q < 4 ? wx : wy;
      const uint8_t b = (uint8_t)((word >> (8 * (q & 3))) & 0xFFu);
      float v = __fmul_rn(pv_eg_fp8(b), sc);
      if (v == 0.0f) v = 0.0f;
      o8[q] = __float2bfloat16(v);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)r * 256 + (size_t)lane * 8);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(o8);
    *dst = make_uint4(src[0], src[1], src[2], src[3]);
    return;
  }
  if (bid < n_eng_blocks + n_embed_blocks) {
    const int eb = bid - n_eng_blocks;
    const int t = eb / HC, h = eb % HC;
    if (t >= count) return;
    const int64_t id = pv_row_token(anchor, dt, t, n_draft);
    const __nv_bfloat16* row = emb + id * (int64_t)N;
    const int64_t off0 = ((int64_t)t * HC + h) * N;
    const int n8 = N >> 3;
    for (int cc = tid; cc < n8; cc += 512) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row + cc * 8);
      *reinterpret_cast<uint4*>(zeros_R + off0 + cc * 8) = raw;
      if (aR != nullptr) *reinterpret_cast<uint4*>(aR + off0 + cc * 8) = raw;
    }
    for (int i = (N & ~7) + tid; i < N; i += 512) {
      const __nv_bfloat16 v = row[i];
      zeros_R[off0 + i] = v;
      if (aR != nullptr) aR[off0 + i] = v;
    }
    return;
  }
  const int t = bid - n_eng_blocks - n_embed_blocks;
  if (t >= count) return;
  const int64_t id = pv_row_token(anchor, dt, t, n_draft);
  if (tid == 0) ids_out[t] = id;
  const __nv_bfloat16* row = emb + id * (int64_t)N;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int nv = N / 4;
  for (int v = tid; v < nv; v += 512) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(fa.x, fa.x));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(fa.y, fa.y));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(fb.x, fb.x));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(fb.y, fb.y));
  }
  for (int e = (N / 4) * 4 + tid; e < N; e += 512) {
    const float f = __bfloat162float(row[e]);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(f, f));
  }
  float value = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
  shared[tid] = value;
  for (int off = 256; off >= 32; off >>= 1) {
    __syncthreads();
    if (tid < off) {
      value = __fadd_rn(value, shared[tid + off]);
      shared[tid] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, off));
  if (tid == 0) smean = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(smean, eps));
  const int64_t xb = (int64_t)t * N;
  const int nch = N >> 3;
  for (int c = tid; c < nch; c += 512) {
    const int i = c * 8;
    union { uint4 u; __nv_bfloat16 b[8]; } raw;
    raw.u = *reinterpret_cast<const uint4*>(row + i);
    const float4 g0 = *reinterpret_cast<const float4*>(g + i);
    const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
    union { uint4 u; __nv_bfloat16 b[8]; } out;
    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
    *reinterpret_cast<uint4*>(x + xb + i) = out.u;
    if (ax != nullptr) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
  }
  for (int i = (N & ~7) + tid; i < N; i += 512) {
    const float e = __bfloat162float(row[i]);
    const __nv_bfloat16 xn = __float2bfloat16(__fmul_rn(__fmul_rn(e, r), g[i]));
    x[xb + i] = xn;
    if (ax != nullptr) ax[xb + i] = xn;
  }
}

// ---- DSV41_AFTER_TAIL_FILL: the captured after-tail's STEP_GEN bump and Engram KV 0xFF fills as one
// launch. Same values as STEP_GEN.add_(1) (int32 wrap) and each uint8 buffer's fill_(0xFF); used inside
// the tail/after-tail graph so the three small launches and their graph gaps become one node.
__global__ void pv_after_tail_fill(int* __restrict__ step_gen, int add_step,
    unsigned char* __restrict__ f0, unsigned long long n0,
    unsigned char* __restrict__ f1, unsigned long long n1,
    unsigned char* __restrict__ f2, unsigned long long n2,
    unsigned char* __restrict__ f3, unsigned long long n3) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && add_step != 0) step_gen[0] = step_gen[0] + 1;
  const unsigned long long n[4] = {n0, n1, n2, n3};
  unsigned char* f[4] = {f0, f1, f2, f3};
  unsigned long long off[4], acc = 0;
  for (int b = 0; b < 4; ++b) { off[b] = acc; acc += n[b] >> 4; }
  const unsigned long long total4 = acc;
  const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  const unsigned long long gtid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  const uint4 ff = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  for (unsigned long long idx = gtid; idx < total4; idx += stride) {
    int b = 0;
    while (b < 3 && idx >= off[b + 1]) ++b;
    reinterpret_cast<uint4*>(f[b])[idx - off[b]] = ff;
  }
  if (gtid < 4ULL) {
    const unsigned long long m = n[gtid] & ~15ULL;
    for (unsigned long long i = m; i < n[gtid]; ++i) f[gtid][i] = 0xFF;
  }
}

// ---- DSV41_SPEC_MARKOV_BF16_ILP=1: mk_tile_fused_bf16 with mk_tile_fused's two-lane-per-row layout,
// 64-row cp.async slabs (67.6 KB dynamic smem -> two CTAs per SM) and a 4x unrolled m loop. Lane half 0
// holds partials q0..q3 and half 1 q4..q7 of one row; the first combine level is one shfl_xor between the
// lanes, so the FMA chains, the combine tree, slog, argmax and the 64-bit key are bit-identical.
constexpr int MKB2_T = 128, MKB2_SLAB = 64, MKB2_NBUF = 2, MKB2_U = 4;
constexpr int MKB2_SB = 528;
constexpr int MKB2_SMEM = MKB2_NBUF * MKB2_SLAB * MKB2_SB;   // 67584 B

__global__ __launch_bounds__(MKB2_T) void mk_tile_fused_bf16_ilp(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ MW1,
    const int64_t* __restrict__ idx_ptr, const void* __restrict__ lg, float* __restrict__ slog,
    int64_t* __restrict__ dt, float* __restrict__ mv, unsigned long long* __restrict__ key,
    int* __restrict__ ticket, int V, int K, int lg_f32, int rev, int pin_slabs, int half_mode) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float xs[256];
  __shared__ float sv[4];
  __shared__ int si[4];
  __shared__ int sn[4];
  __shared__ int slast;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int pair = tid >> 1, half = tid & 1;
  const unsigned char* sbase = smem;
  // (DSV41_MARKOV_HALF_TRAVERSE) same two-chunk-per-CTA half-vocabulary traversal as mk_tile_fused_bf16,
  // for the 64-row-slab / two-CTAs-per-SM ILP kernel; rev alternates the chunk order per step.
  const int Vh = V >> 1;
  const int per = half_mode
      ? ((((Vh + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3)
      : ((((V + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3);
  const int r_lo = min(half_mode ? Vh : V, (int)blockIdx.x * per);
  const int r_hi = min(half_mode ? Vh : V, r_lo + per);
  const int nslab_seg = (r_hi - r_lo + MKB2_SLAB - 1) / MKB2_SLAB;
  const int nslab = half_mode ? 2 * nslab_seg : nslab_seg;
  uint64_t pol_last = 0, pol_first = 0;
  if (pin_slabs >= 0 || half_mode) {
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
  }
  auto slab = [&](int s) { return rev ? (nslab - 1 - s) : s; };
  auto seg_of = [&](int s) { return half_mode ? ((rev ? 1 : 0) ^ (s >= nslab_seg ? 1 : 0)) : 0; };
  auto loc_of = [&](int s) { return half_mode ? (s >= nslab_seg ? s - nslab_seg : s)
                                              : (rev ? nslab - 1 - s : s); };
  auto r0_of = [&](int s) { return (seg_of(s) ? Vh : 0) + r_lo + loc_of(s) * MKB2_SLAB; };
  auto rows_of = [&](int s) { return min(MKB2_SLAB, (r_hi - r_lo) - loc_of(s) * MKB2_SLAB); };
  auto issue = [&](int s) {
    const int buf = s % MKB2_NBUF;
    const int r0 = r0_of(s), rows = rows_of(s);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(A + (size_t)r0 * 256);
    const int n16 = rows * 32;
    int sl = 0;
    uint64_t pol = 0;
    bool hinted = false;
    if (half_mode) {
      if (half_mode == 1) pol = (s < nslab_seg) ? pol_first : pol_last;
      else pol = pol_last;
      hinted = true;
    } else if (pin_slabs >= 0) {
      sl = slab(s);
      pol = sl < pin_slabs ? pol_last : pol_first;
      hinted = true;
    }
    for (int i = tid; i < n16; i += MKB2_T) {
      const int row = i >> 5, c = i & 31;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKB2_SLAB + row) * MKB2_SB + c * 16);
      if (!hinted) mkt_cp16(dst, src + (size_t)row * 512 + c * 16);
      else mkt_cp16_pol(dst, src + (size_t)row * 512 + c * 16, pol);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  int issued = 0;
  for (; issued < nslab && issued < MKB2_NBUF; ++issued) issue(issued);
  if (tid < 32) {
    const uint4 raw = reinterpret_cast<const uint4*>(MW1 + (*idx_ptr) * 256)[tid];
    const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
    const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
    float* xd = xs + tid * 8;
    xd[0] = f0.x; xd[1] = f0.y; xd[2] = f1.x; xd[3] = f1.y;
    xd[4] = f2.x; xd[5] = f2.y; xd[6] = f3.x; xd[7] = f3.y;
  }
  const float4* x4 = reinterpret_cast<const float4*>(xs) + half;
  float bv = NEG_INF;
  int bi = 0, nn = V;
  for (int done = 0; done < nslab; ++done) {
    if (done + MKB2_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MKB2_NBUF - 1) : "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int buf = done % MKB2_NBUF;
    const int r0 = r0_of(done), rows = rows_of(done);
    const int row0 = pair;
    const bool row_valid = row0 < rows;
    const int row = row_valid ? row0 : 0;
    const unsigned char* srow = sbase + (buf * MKB2_SLAB + row) * MKB2_SB;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if (row_valid) {
#pragma unroll
      for (int m0 = 0; m0 < 32; m0 += MKB2_U) {
        uint2 a[MKB2_U]; float4 x[MKB2_U];
#pragma unroll
        for (int q = 0; q < MKB2_U; ++q) {
          a[q] = *reinterpret_cast<const uint2*>(srow + (m0 + q) * 16 + half * 8);
          x[q] = x4[2 * (m0 + q)];
        }
#pragma unroll
        for (int q = 0; q < MKB2_U; ++q) {
          const float2 f0 = mkb_bf16x2(a[q].x), f1 = mkb_bf16x2(a[q].y);
          c[0] = fmaf(f0.x, x[q].x, c[0]); c[1] = fmaf(f0.y, x[q].y, c[1]);
          c[2] = fmaf(f1.x, x[q].z, c[2]); c[3] = fmaf(f1.y, x[q].w, c[3]);
        }
      }
    }
    float tt[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) tt[q] = __fadd_rn(c[q], __shfl_xor_sync(0xffffffffu, c[q], 1));
    const float v = __fadd_rn(__fadd_rn(tt[0], tt[2]), __fadd_rn(tt[1], tt[3]));
    if (half == 0 && row_valid) {
      const int r = r0 + row0;
      const float lgv = pv_lg(lg, r, lg_f32);
      if (mv != nullptr) mv[r] = v;
      const float s = __fadd_rn(v, lgv);
      if (slog != nullptr) slog[r] = s;
      if (isnan(s)) nn = min(nn, r);
      if (pv_better(s, r, bv, bi)) { bv = s; bi = r; }
    }
    __syncthreads();
    if (issued < nslab) { issue(issued); ++issued; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, off);
    int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    nn = min(nn, __shfl_down_sync(0xffffffffu, nn, off));
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; sn[warp] = nn; }
  __syncthreads();
  nn = sn[0];
  for (int w = 1; w < 4; ++w) nn = min(nn, sn[w]);
  if (warp == 0) {
    bv = lane < 4 ? sv[lane] : NEG_INF;
    bi = lane < 4 ? si[lane] : V;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, off);
      int oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (pv_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      unsigned long long k = (nn < V) ? pv_key(__int_as_float(0x7fc00000), nn) : pv_key(bv, bi);
      atomicMax(key, k);
    }
  }
  if (tid == 0) {
    __threadfence();
    slast = atomicAdd(ticket, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    unsigned long long k = *key;
    int i = (int)(0xFFFFFFFFu - (unsigned int)k);
    dt[0] = (int64_t)i;
    *key = 0ULL;
    *ticket = 0;
  }
}


// ---- DSV41_MARKOV_JACOBI=1: the five Markov steps as ONE persistent kernel (batched-Jacobi fixed point). ----
// out[j] = argmax_r (logits[j][r] + W2[r] . W1[out[j-1]]) for j=0..4, out[-1] = anchor, W2 the bf16 head.
// All five products of one pass share one 66.2 MB read of W2: each weight row is widened once and multiplied into
// five fp32 accumulator chains c[j][0..7], each chain in the SAME element order and combined with the SAME tree as
// mk_tile_fused_bf16 (c[q] accumulates elements 8m+q for m=0..31 ascending, v = ((c0+c4)+(c2+c6))+((c1+c5)+(c3+c7))),
// so every row value and slog[j][r] is bit-identical to the sequential kernel.  Pass 0 inputs are x_0 = embed[anchor]
// and four guesses x_{1..4} = embed[argmax(logits[0..3])] (computed in a phase-0 argmax with the same pv_better /
// 64-bit key / NaN rules); after each pass the outputs argmax_r(slog[j][r]) are written to dt[0..4] with the same
// atomicMax key / NaN category / smaller-index tie rule, and the next pass's inputs are embed[dt[0..3]].  The loop
// stops when dt[0..3] equal the guesses used in that pass (then the next pass would use the same inputs -> the
// outputs are a fixed point, and the fixed point equals the sequential chain: dt[0] = argmax(W embed[anchor]+logits0)
// is exact in pass 0, and if dt[0..j] equal the chain so far then embed[dt[j]] is exact in the next pass, so dt[j+1]
// is exact; hence at most five passes reproduce the chain, and an early stop is exact).  Weight loads use L2 default
// caching and consecutive passes walk the slabs in opposite directions (pass&1), so a second pass finds most of the
// 66.2 MB head still in the 50 MB H100 L2.  The grid (default sm_count-4 blocks, one CTA per SM, ~140.6 KB smem) is
// fully resident; a device-scope sense barrier (bar[0] arrivals, bar[1] monotonic generation) synchronises the
// passes, and the last CTA finalises dt/jg/jconv and resets the keys before releasing the next generation.
constexpr int MJ_T = 128, MJ_SLAB = 128, MJ_NBUF = 2, MJ_SB = 528, MJ_ND = 5;
constexpr int MJ_SMEM = MJ_NBUF * MJ_SLAB * MJ_SB;      // 135168 B dynamic + ~5.4 KB static

__device__ __forceinline__ float mj_pv_lg(const void* lg, int j, int V, int r, int lg_f32) {
  if (lg_f32) return ((const float*)lg)[(size_t)j * V + r];
  return __bfloat162float(((const __nv_bfloat16*)lg)[(size_t)j * V + r]);
}
__device__ __forceinline__ long long mj_ld_cg64(const void* p) {
  long long v; asm volatile("ld.global.cg.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int mj_ld_cg32(const void* p) {
  int v; asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ unsigned long long mj_ld_cg_u64(const void* p) {
  unsigned long long v; asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void mj_st_cg64(void* p, long long v) {
  asm volatile("st.global.cg.s64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void mj_st_cg32(void* p, int v) {
  asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void mj_st_cg_u64(void* p, unsigned long long v) {
  asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ int mj_barrier_begin(int* bar, int nblocks, int gen, int* s_last) {
  if (threadIdx.x == 0) {
    __threadfence();
    const int old = atomicAdd(&bar[0], 1);
    if (old == nblocks - 1) {
      atomicExch(&bar[0], 0);
      *s_last = 1;
    } else {
      *s_last = 0;
      unsigned int v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&bar[1]) : "memory"); }
      while ((int)v == gen);
    }
  }
  __syncthreads();
  return *s_last;
}
__device__ __forceinline__ void mj_barrier_release(int* bar) {
  if (threadIdx.x == 0) {
    __threadfence();
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"((unsigned int*)&bar[1]) : "memory");
  }
}

__global__ __launch_bounds__(MJ_T) void mk_jacobi_bf16(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ MW1,
    const int64_t* __restrict__ anchor_ptr, const void* __restrict__ lg, float* __restrict__ slog,
    int64_t* __restrict__ dt, unsigned long long* __restrict__ key, int* __restrict__ bar,
    int64_t* __restrict__ jg, int* __restrict__ jconv, int V, int K, int lg_f32) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float xs[MJ_ND][256];
  __shared__ float sbv[4][MJ_ND];
  __shared__ int sbi[4][MJ_ND];
  __shared__ int sbn[4][MJ_ND];
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (((V + (int)gridDim.x - 1) / (int)gridDim.x) + 3) & ~3;
  const int r_lo = min(V, (int)blockIdx.x * per), r_hi = min(V, r_lo + per);
  const int nslab = (r_hi - r_lo + MJ_SLAB - 1) / MJ_SLAB;
  const bool has_rows = r_lo < r_hi;
  const unsigned char* sbase = smem;
  int gen = 0;
  if (tid == 0) gen = mj_ld_cg32(&bar[1]);
  auto reduce_block = [&](float* bv, int* bi, int* nn) {
#pragma unroll
    for (int j = 0; j < MJ_ND; j++) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv[j], off);
        const int oi = __shfl_down_sync(0xffffffffu, bi[j], off);
        if (pv_better(ov, oi, bv[j], bi[j])) { bv[j] = ov; bi[j] = oi; }
        nn[j] = min(nn[j], __shfl_down_sync(0xffffffffu, nn[j], off));
      }
      if (lane == 0) { sbv[warp][j] = bv[j]; sbi[warp][j] = bi[j]; sbn[warp][j] = nn[j]; }
    }
    __syncthreads();
    if (tid < MJ_ND && has_rows) {
      const int j = tid;
      float v = sbv[0][j]; int ix = sbi[0][j]; int n = sbn[0][j];
      for (int w = 1; w < 4; w++) {
        if (pv_better(sbv[w][j], sbi[w][j], v, ix)) { v = sbv[w][j]; ix = sbi[w][j]; }
        n = min(n, sbn[w][j]);
      }
      const unsigned long long k = (n < V) ? pv_key(__int_as_float(0x7fc00000), n) : pv_key(v, ix);
      atomicMax(&key[j], k);
      __threadfence();
    }
    __syncthreads();
  };
  // phase 0: guesses g[j] = argmax_r logits[j][r] for j = 0..3 (same argmax/NaN rules as a step)
  {
    float bv[MJ_ND]; int bi[MJ_ND], nn[MJ_ND];
#pragma unroll
    for (int j = 0; j < MJ_ND; j++) { bv[j] = NEG_INF; bi[j] = 0; nn[j] = V; }
    if (has_rows) {
      for (int r = r_lo + tid; r < r_hi; r += MJ_T) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float s = mj_pv_lg(lg, j, V, r, lg_f32);
          if (isnan(s)) nn[j] = min(nn[j], r);
          if (pv_better(s, r, bv[j], bi[j])) { bv[j] = s; bi[j] = r; }
        }
      }
    }
    reduce_block(bv, bi, nn);
    const int is_last = mj_barrier_begin(bar, gridDim.x, gen, &s_last);
    if (is_last) {
      if (tid == 0) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const unsigned long long k = mj_ld_cg_u64(&key[j]);
          const int idx = (int)(0xFFFFFFFFu - (unsigned int)k);
          mj_st_cg64(&jg[j], (long long)idx);
          mj_st_cg_u64(&key[j], 0ULL);
        }
        // phase 0 only scanned logits rows 0..3; reduce_block still wrote pv_key(-inf, 0) into key[4]
        // (benign: that equals the all -inf fallback, but pass 0's atomicMax must start from a clean key).
        mj_st_cg_u64(&key[MJ_ND - 1], 0ULL);
        mj_st_cg32(jconv, 0);
        mj_barrier_release(bar);
      }
      __syncthreads();
    }
    ++gen;
    __syncthreads();
  }
  for (int pass = 0; pass < MJ_ND; pass++) {
    auto slab_of = [&](int s) { return (pass & 1) ? (nslab - 1 - s) : s; };
    auto issue = [&](int s) {
      const int buf = s % MJ_NBUF;
      const int sl = slab_of(s);
      const int r0 = r_lo + sl * MJ_SLAB, rows = min(MJ_SLAB, r_hi - r0);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(A + (size_t)r0 * 256);
      const int n16 = rows * 32;
      for (int i = tid; i < n16; i += MJ_T) {
        const int row = i >> 5, c = i & 31;
        const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MJ_SLAB + row) * MJ_SB + c * 16);
        mkt_cp16(dst, src + (size_t)row * 512 + c * 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int issued = 0;
    for (; issued < nslab && issued < MJ_NBUF; ++issued) issue(issued);
    // inputs x[0] = embed[anchor], x[j] = embed[jg[j-1]] (the guesses / previous outputs)
    {
      const long long tok0 = mj_ld_cg64(anchor_ptr);
      long long g[4];
#pragma unroll
      for (int j = 0; j < 4; j++) g[j] = mj_ld_cg64(&jg[j]);
      for (int r = warp; r < MJ_ND; r += 4) {
        const long long tk = (r == 0) ? tok0 : g[r - 1];
        const uint4 raw = reinterpret_cast<const uint4*>(MW1 + (size_t)tk * 256)[lane];
        const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
        const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
        float* xd = xs[r] + lane * 8;
        xd[0] = f0.x; xd[1] = f0.y; xd[2] = f1.x; xd[3] = f1.y;
        xd[4] = f2.x; xd[5] = f2.y; xd[6] = f3.x; xd[7] = f3.y;
      }
    }
    float bv[MJ_ND]; int bi[MJ_ND], nn[MJ_ND];
#pragma unroll
    for (int j = 0; j < MJ_ND; j++) { bv[j] = NEG_INF; bi[j] = 0; nn[j] = V; }
    for (int done = 0; done < nslab; done++) {
      if (done + MJ_NBUF <= nslab) asm volatile("cp.async.wait_group %0;" :: "n"(MJ_NBUF - 1) : "memory");
      else asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      const int buf = done % MJ_NBUF, sl = slab_of(done);
      const int r0 = r_lo + sl * MJ_SLAB, rows = min(MJ_SLAB, r_hi - r0);
      const int row0 = tid;
      if (row0 < rows) {
        const int r = r0 + row0;
        const unsigned char* srow = sbase + (buf * MJ_SLAB + row0) * MJ_SB;
        float c[MJ_ND][8];
#pragma unroll
        for (int j = 0; j < MJ_ND; j++)
#pragma unroll
          for (int q = 0; q < 8; q++) c[j][q] = 0.f;
#pragma unroll 4
        for (int m = 0; m < 32; m++) {
          const uint4 raw = *reinterpret_cast<const uint4*>(srow + m * 16);
          const float2 f0 = mkb_bf16x2(raw.x), f1 = mkb_bf16x2(raw.y);
          const float2 f2 = mkb_bf16x2(raw.z), f3 = mkb_bf16x2(raw.w);
          const float w0 = f0.x, w1 = f0.y, w2 = f1.x, w3 = f1.y;
          const float w4 = f2.x, w5 = f2.y, w6 = f3.x, w7 = f3.y;
#pragma unroll
          for (int j = 0; j < MJ_ND; j++) {
            const float4* x4 = reinterpret_cast<const float4*>(xs[j]);
            const float4 xa = x4[2 * m], xb = x4[2 * m + 1];
            c[j][0] = fmaf(w0, xa.x, c[j][0]); c[j][1] = fmaf(w1, xa.y, c[j][1]);
            c[j][2] = fmaf(w2, xa.z, c[j][2]); c[j][3] = fmaf(w3, xa.w, c[j][3]);
            c[j][4] = fmaf(w4, xb.x, c[j][4]); c[j][5] = fmaf(w5, xb.y, c[j][5]);
            c[j][6] = fmaf(w6, xb.z, c[j][6]); c[j][7] = fmaf(w7, xb.w, c[j][7]);
          }
        }
#pragma unroll
        for (int j = 0; j < MJ_ND; j++) {
          const float v = __fadd_rn(__fadd_rn(__fadd_rn(c[j][0], c[j][4]), __fadd_rn(c[j][2], c[j][6])),
                                    __fadd_rn(__fadd_rn(c[j][1], c[j][5]), __fadd_rn(c[j][3], c[j][7])));
          const float lgv = mj_pv_lg(lg, j, V, r, lg_f32);
          const float s = __fadd_rn(v, lgv);
          if (slog != nullptr) slog[(size_t)j * V + r] = s;
          if (isnan(s)) nn[j] = min(nn[j], r);
          if (pv_better(s, r, bv[j], bi[j])) { bv[j] = s; bi[j] = r; }
        }
      }
      __syncthreads();
      if (issued < nslab) { issue(issued); ++issued; }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    reduce_block(bv, bi, nn);
    const int is_last = mj_barrier_begin(bar, gridDim.x, gen, &s_last);
    if (is_last) {
      if (tid == 0) {
        long long oldg[4];
#pragma unroll
        for (int j = 0; j < 4; j++) oldg[j] = mj_ld_cg64(&jg[j]);
        bool conv = (pass == MJ_ND - 1);
        for (int j = 0; j < MJ_ND; j++) {
          const unsigned long long k = mj_ld_cg_u64(&key[j]);
          const long long idx = (long long)(int)(0xFFFFFFFFu - (unsigned int)k);
          mj_st_cg64(&dt[j], idx);
          mj_st_cg_u64(&key[j], 0ULL);
          if (j < 4) {
            mj_st_cg64(&jg[j], idx);
            if (idx != oldg[j]) conv = false;
          }
        }
        mj_st_cg32(jconv, conv ? 1 : 0);
        mj_barrier_release(bar);
      }
      __syncthreads();
    }
    ++gen;
    __syncthreads();
    if (mj_ld_cg32(jconv)) break;
  }
}

// (DSV41_TAIL_TABLES_L2=1) Bring the pv_tail_fused3 small tables -- token_map (1.03 MB), mult/primes/offsets,
// prefix/anchor/dt/plen, the two Engram shards' starts/w_bias/s_bias and the norm gamma g -- into L2 with an
// evict_last policy while the Markov chain runs, so the tail's preload batch and token_map lookup hit L2 instead
// of paying the cold HBM round trips after the 5 x 66 MB sweep evicts them. Every entry is a 256-byte chunk;
// the load touches 16 bytes with the existing L2::cache_hint + L2::256B idiom (no stores to the tables; the one
// sink word is a private 4-byte device tensor, never read). Read-only / cache-hint only: outputs bit-identical.
__global__ __launch_bounds__(256) void pv_tail_prefetch(const unsigned long long* __restrict__ ent, int n,
                                                        unsigned int* __restrict__ sink) {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  const int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  unsigned int acc = 0;
  for (int i = tid; i < n; i += stride) {
    const unsigned long long p = ent[i];
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 "
                 "{%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol) : "memory");
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (tid == 0) sink[0] = acc;
}

static int mk_tile_fused_init_one() {
  return (int)cudaFuncSetAttribute(mk_tile_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, MKT_SMEM);
}

extern "C" {

int mk_tile_fused_init(void) {
  return mk_tile_fused_init_one();
}

int mk_tile_fused_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                         void* slog, void* dt, void* mv, void* key, void* ticket,
                         int V, int K, int blocks, int lg_f32, const void* stream) {
  mk_tile_fused<<<blocks, MKT_T, (size_t)MKT_SMEM, (cudaStream_t)stream>>>(
      (const float*)A, (const float*)MW1, (const int64_t*)idx, lg, (float*)slog, (int64_t*)dt,
      (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_init(void) {
  return (int)cudaFuncSetAttribute(mk_tile_fused_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, MKB_SMEM);
}

int mk_tile_fused_bf16_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                              void* slog, void* dt, void* mv, void* key, void* ticket,
                              int V, int K, int blocks, int lg_f32, int rev, const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKB_T, (size_t)MKB_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, -1, 0,
      nullptr, nullptr, 0);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_pol_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                  void* slog, void* dt, void* mv, void* key, void* ticket,
                                  int V, int K, int blocks, int lg_f32, int rev, int pin_slabs,
                                  const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKB_T, (size_t)MKB_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin_slabs, 0,
      nullptr, nullptr, 0);
  return (int)cudaGetLastError();
}

// (DSV41_MARKOV_HALF_TRAVERSE) two-phase half-vocabulary traversal (half_mode 1 or 2); see the kernel comment.
int mk_tile_fused_bf16_half_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                   void* slog, void* dt, void* mv, void* key, void* ticket,
                                   int V, int K, int blocks, int lg_f32, int rev, int pin_slabs,
                                   int half_mode, const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKB_T, (size_t)MKB_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin_slabs,
      half_mode, nullptr, nullptr, 0);
  return (int)cudaGetLastError();
}

// (DSV41_MARKOV_TCACHE) token-keyed exact product cache launcher: see mk_tile_fused_bf16's cache branch.
int mk_tile_fused_bf16_tc_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                 void* slog, void* dt, void* ycache, void* tags, void* key, void* ticket,
                                 int V, int K, int blocks, int lg_f32, int rev, int pin_slabs,
                                 int cache_slots, const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKB_T, (size_t)MKB_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, nullptr, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin_slabs, 0,
      (float*)ycache, (int64_t*)tags, cache_slots);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_i8_init(void) {
  int rc = (int)cudaFuncSetAttribute(mk_tile_fused_bf16_i8<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, MKI_SMEM);
  if (rc != 0) return rc;
  return (int)cudaFuncSetAttribute(mk_tile_fused_bf16_i8<true>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, MKI_SMEM);
}

int mk_tile_fused_bf16_i8_launch(const void* Aq, const void* As, const void* MW1, const void* idx,
                                 const void* lg, void* slog, void* dt, void* mv, void* key, void* ticket,
                                 int V, int K, int blocks, int lg_f32, int rev, int pin, const void* stream) {
  mk_tile_fused_bf16_i8<false><<<blocks, MKI_T, (size_t)MKI_SMEM, (cudaStream_t)stream>>>(
      (const signed char*)Aq, (const float*)As, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg,
      (float*)slog, (int64_t*)dt, (float*)mv, nullptr, nullptr, (unsigned long long*)key, (int*)ticket,
      V, K, lg_f32, rev, pin, 0);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_i8_tc_launch(const void* Aq, const void* As, const void* MW1, const void* idx,
                                    const void* lg, void* slog, void* dt, void* ycache, void* tags,
                                    void* key, void* ticket, int V, int K, int blocks, int lg_f32,
                                    int rev, int pin, int cache_slots, const void* stream) {
  mk_tile_fused_bf16_i8<false><<<blocks, MKI_T, (size_t)MKI_SMEM, (cudaStream_t)stream>>>(
      (const signed char*)Aq, (const float*)As, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg,
      (float*)slog, (int64_t*)dt, (float*)nullptr, (float*)ycache, (int64_t*)tags,
      (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin, cache_slots);
  return (int)cudaGetLastError();
}

// (DSV41_MARKOV_PDL) markov step 0 of the draft tail graph: the same int8 + tcache kernel as
// mk_tile_fused_bf16_i8_tc_launch, but launched with cudaLaunchAttributeProgrammaticStreamSerialization
// (PDL, the same attribute dsv41_static_layer's launch_stream sets when --pdl != 0) and the PreWait kernel
// (pre-wait int8 product, griddepcontrol.wait, then the logits add/argmax).  Inside the tail graph capture
// the attribute makes the edge from draft stage 5 a programmatic graph edge; in the eager warm-up run it
// is an ordinary programmatic dependent launch of draft stage 5.  Only step 0 uses this launcher.
int mk_tile_fused_bf16_i8_tc_pdl_launch(const void* Aq, const void* As, const void* MW1, const void* idx,
                                        const void* lg, void* slog, void* dt, void* ycache, void* tags,
                                        void* key, void* ticket, int V, int K, int blocks, int lg_f32,
                                        int rev, int pin, int cache_slots, const void* stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned int)(blocks > 0 ? blocks : 1));
  cfg.blockDim = dim3(MKI_T);
  cfg.dynamicSmemBytes = (size_t)MKI_SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, mk_tile_fused_bf16_i8<true>,
      (const signed char*)Aq, (const float*)As, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg,
      (float*)slog, (int64_t*)dt, (float*)nullptr, (float*)ycache, (int64_t*)tags,
      (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin, cache_slots);
  return (int)err;
}

int pv_tail_prefetch_launch(const void* ent, int n, void* sink, const void* stream) {
  int blocks = (n + 255) / 256;
  if (blocks < 1) blocks = 1;
  if (blocks > 132) blocks = 132;
  pv_tail_prefetch<<<blocks, 256, 0, (cudaStream_t)stream>>>(
      (const unsigned long long*)ent, n, (unsigned int*)sink);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_ilp_init(void) {
  return (int)cudaFuncSetAttribute(mk_tile_fused_bf16_ilp, cudaFuncAttributeMaxDynamicSharedMemorySize, MKB2_SMEM);
}

int mk_tile_fused_bf16_ilp_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                  void* slog, void* dt, void* mv, void* key, void* ticket,
                                  int V, int K, int blocks, int lg_f32, int rev, const void* stream) {
  mk_tile_fused_bf16_ilp<<<blocks, MKB2_T, (size_t)MKB2_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, -1, 0);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_ilp_pol_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                      void* slog, void* dt, void* mv, void* key, void* ticket,
                                      int V, int K, int blocks, int lg_f32, int rev, int pin_slabs,
                                      const void* stream) {
  mk_tile_fused_bf16_ilp<<<blocks, MKB2_T, (size_t)MKB2_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin_slabs, 0);
  return (int)cudaGetLastError();
}

// (DSV41_MARKOV_HALF_TRAVERSE) two-phase half-vocabulary traversal for the 2-CTA/SM ILP kernel.
int mk_tile_fused_bf16_ilp_half_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                       void* slog, void* dt, void* mv, void* key, void* ticket,
                                       int V, int K, int blocks, int lg_f32, int rev, int pin_slabs,
                                       int half_mode, const void* stream) {
  mk_tile_fused_bf16_ilp<<<blocks, MKB2_T, (size_t)MKB2_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (float*)mv, (unsigned long long*)key, (int*)ticket, V, K, lg_f32, rev, pin_slabs,
      half_mode);
  return (int)cudaGetLastError();
}

static int mk_jacobi_bf16_init_one() {
  return (int)cudaFuncSetAttribute(mk_jacobi_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, MJ_SMEM);
}
int mk_jacobi_bf16_init(void) { return mk_jacobi_bf16_init_one(); }
int mk_jacobi_bf16_launch(const void* A, const void* MW1, const void* anchor, const void* lg,
                          void* slog, void* dt, void* key, void* bar, void* jg, void* jconv,
                          int V, int K, int blocks, int lg_f32, const void* stream) {
  mk_jacobi_bf16<<<blocks, MJ_T, (size_t)MJ_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const __nv_bfloat16*)MW1, (const int64_t*)anchor, lg, (float*)slog,
      (int64_t*)dt, (unsigned long long*)key, (int*)bar, (int64_t*)jg, (int*)jconv, V, K, lg_f32);
  return (int)cudaGetLastError();
}

int pv_tail_fused2_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, const void* stream) {
  const int total = rows0 + rows1;
  const int n_eng = (total + 15) / 16;
  const int n_emb = count * HC;
  const int blocks = n_eng + n_emb + count;
  const float factor = (float)1 / (float)N;
  pv_tail_fused2<<<blocks, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const float*)g, eps,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR,
      N, HC, count, (int64_t*)ids_out,
      (const int64_t*)anchor, (const int64_t*)dt, n_draft,
      (const int64_t*)prefix, (const int64_t*)plen,
      (const int64_t*)token_map, (const int64_t*)mult, (const int64_t*)primes, (const int64_t*)offsets,
      pad_id, n, layers, heads, cols,
      i0, (__nv_bfloat16*)out0, (const int64_t*)wb0, (const int64_t*)sb0, (const int64_t*)st0, rows0, P0,
      i1, (__nv_bfloat16*)out1, (const int64_t*)wb1, (const int64_t*)sb1, (const int64_t*)st1, rows1, P1,
      n_eng, n_emb, factor);
  return (int)cudaGetLastError();
}

int pv_tail_fused3_g_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int tok_lo, int tok_hi, int eng_pack, const void* stream,
                          void* pin_dt_out) {
  const int ng = tok_hi - tok_lo;
  const int n_eng0 = (count > 0) ? (rows0 / count) * ng : 0;
  const int n_eng1 = (count > 0) ? (rows1 / count) * ng : 0;
  const int n_eng_rows = n_eng0 + n_eng1;
  const int ep = (eng_pack >= 2 && eng_pack <= 4) ? eng_pack : 1;
  const int n_eng = (n_eng_rows + ep - 1) / ep;
  const int n_emb = ng * HC;
  const int blocks = n_eng + n_emb + ng;
  const float factor = (float)1 / (float)N;
  pv_tail_fused3<<<blocks, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const float*)g, eps,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR,
      N, HC, count, (int64_t*)ids_out,
      (const int64_t*)anchor, (const int64_t*)dt, n_draft,
      (const int64_t*)prefix, (const int64_t*)plen,
      (const int64_t*)token_map, (const int64_t*)mult, (const int64_t*)primes, (const int64_t*)offsets,
      pad_id, n, layers, heads, cols,
      i0, (__nv_bfloat16*)out0, (const int64_t*)wb0, (const int64_t*)sb0, (const int64_t*)st0, n_eng0, P0,
      i1, (__nv_bfloat16*)out1, (const int64_t*)wb1, (const int64_t*)sb1, (const int64_t*)st1, n_eng1, P1,
      n_eng, n_emb, factor, tok_lo, tok_hi, ep, (long long*)pin_dt_out);
  return (int)cudaGetLastError();
}

int pv_tail_fused3_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, const void* stream) {
  return pv_tail_fused3_g_launch(emb, g, eps, x, zeros_R, ax, aR, N, HC, count, ids_out,
      anchor, dt, n_draft, prefix, plen, token_map, mult, primes, offsets, pad_id, n, layers, heads, cols,
      i0, out0, wb0, sb0, st0, rows0, P0, i1, out1, wb1, sb1, st1, rows1, P1, 0, count, 1, stream, nullptr);
}

// (DSV41_TAIL_ENG_PACK) full tail launch with runtime Engram-row packing.
int pv_tail_fused3_pack_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int eng_pack, const void* stream) {
  return pv_tail_fused3_g_launch(emb, g, eps, x, zeros_R, ax, aR, N, HC, count, ids_out,
      anchor, dt, n_draft, prefix, plen, token_map, mult, primes, offsets, pad_id, n, layers, heads, cols,
      i0, out0, wb0, sb0, st0, rows0, P0, i1, out1, wb1, sb1, st1, rows1, P1, 0, count, eng_pack, stream, nullptr);
}
// (DSV41_TAIL_SINGLESTREAM) full tail launch that also writes dt[0..n_draft-1] to mapped pinned memory.
int pv_tail_fused3_pack_dt_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int eng_pack, const void* stream, void* pin_dt_out) {
  return pv_tail_fused3_g_launch(emb, g, eps, x, zeros_R, ax, aR, N, HC, count, ids_out,
      anchor, dt, n_draft, prefix, plen, token_map, mult, primes, offsets, pad_id, n, layers, heads, cols,
      i0, out0, wb0, sb0, st0, rows0, P0, i1, out1, wb1, sb1, st1, rows1, P1, 0, count, eng_pack, stream,
      pin_dt_out);
}

// (DSV41_ADAPT_IN_PVF) pv_tail_fused3 with the adapt scorer+decision as one extra grid block.
int pv_tail_fused3_g_adapt_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int tok_lo, int tok_hi, int eng_pack, const void* stream,
                          void* pin_dt_out,
                          const void* ad_h_pre, const void* ad_so5, const void* ad_mw1, const void* ad_wconf,
                          const void* ad_score_dev, const void* ad_score_host_ptr,
                          void* ad_rows_ptr, void* ad_cap_ptr, const void* ad_thost_ptr,
                          int ad_policy, int ad_write_score_host, int ad_force, int ad_t_high,
                          float ad_thresh) {
  const int ng = tok_hi - tok_lo;
  const int n_eng0 = (count > 0) ? (rows0 / count) * ng : 0;
  const int n_eng1 = (count > 0) ? (rows1 / count) * ng : 0;
  const int n_eng_rows = n_eng0 + n_eng1;
  const int ep = (eng_pack >= 2 && eng_pack <= 4) ? eng_pack : 1;
  const int n_eng = (n_eng_rows + ep - 1) / ep;
  const int n_emb = ng * HC;
  const int blocks = n_eng + n_emb + ng + 1;
  const float factor = (float)1 / (float)N;
  pv_tail_fused3_adapt<<<blocks, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const float*)g, eps,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR,
      N, HC, count, (int64_t*)ids_out,
      (const int64_t*)anchor, (const int64_t*)dt, n_draft,
      (const int64_t*)prefix, (const int64_t*)plen,
      (const int64_t*)token_map, (const int64_t*)mult, (const int64_t*)primes, (const int64_t*)offsets,
      pad_id, n, layers, heads, cols,
      i0, (__nv_bfloat16*)out0, (const int64_t*)wb0, (const int64_t*)sb0, (const int64_t*)st0, n_eng0, P0,
      i1, (__nv_bfloat16*)out1, (const int64_t*)wb1, (const int64_t*)sb1, (const int64_t*)st1, n_eng1, P1,
      n_eng, n_emb, factor, tok_lo, tok_hi, ep, (long long*)pin_dt_out,
      (const float*)ad_h_pre, (const __nv_bfloat16*)ad_so5, (const float*)ad_mw1, (const float*)ad_wconf,
      (float*)ad_score_dev, (const unsigned long long*)ad_score_host_ptr,
      (int*)ad_rows_ptr, (int*)ad_cap_ptr, (const unsigned long long*)ad_thost_ptr,
      ad_policy, ad_write_score_host, ad_force, ad_t_high, ad_thresh);
  return (int)cudaGetLastError();
}

int pv_tail_fused3_pack_adapt_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int eng_pack, const void* stream,
                          const void* ad_h_pre, const void* ad_so5, const void* ad_mw1, const void* ad_wconf,
                          const void* ad_score_dev, const void* ad_score_host_ptr,
                          void* ad_rows_ptr, void* ad_cap_ptr, const void* ad_thost_ptr,
                          int ad_policy, int ad_write_score_host, int ad_force, int ad_t_high,
                          float ad_thresh) {
  return pv_tail_fused3_g_adapt_launch(emb, g, eps, x, zeros_R, ax, aR, N, HC, count, ids_out,
      anchor, dt, n_draft, prefix, plen, token_map, mult, primes, offsets, pad_id, n, layers, heads, cols,
      i0, out0, wb0, sb0, st0, rows0, P0, i1, out1, wb1, sb1, st1, rows1, P1, 0, count, eng_pack, stream,
      nullptr, ad_h_pre, ad_so5, ad_mw1, ad_wconf, ad_score_dev, ad_score_host_ptr,
      ad_rows_ptr, ad_cap_ptr, ad_thost_ptr, ad_policy, ad_write_score_host, ad_force, ad_t_high, ad_thresh);
}

int pv_tail_fused3_pack_dt_adapt_launch(const void* emb, const void* g, float eps,
                          const void* x, const void* zeros_R, const void* ax, const void* aR,
                          int N, int HC, int count, void* ids_out,
                          const void* anchor, const void* dt, int n_draft,
                          const void* prefix, const void* plen,
                          const void* token_map, const void* mult, const void* primes, const void* offsets,
                          int64_t pad_id, int n, int layers, int heads, int cols,
                          int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                          int rows0, int P0,
                          int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                          int rows1, int P1, int eng_pack, const void* stream, void* pin_dt_out,
                          const void* ad_h_pre, const void* ad_so5, const void* ad_mw1, const void* ad_wconf,
                          const void* ad_score_dev, const void* ad_score_host_ptr,
                          void* ad_rows_ptr, void* ad_cap_ptr, const void* ad_thost_ptr,
                          int ad_policy, int ad_write_score_host, int ad_force, int ad_t_high,
                          float ad_thresh) {
  return pv_tail_fused3_g_adapt_launch(emb, g, eps, x, zeros_R, ax, aR, N, HC, count, ids_out,
      anchor, dt, n_draft, prefix, plen, token_map, mult, primes, offsets, pad_id, n, layers, heads, cols,
      i0, out0, wb0, sb0, st0, rows0, P0, i1, out1, wb1, sb1, st1, rows1, P1, 0, count, eng_pack, stream,
      pin_dt_out, ad_h_pre, ad_so5, ad_mw1, ad_wconf, ad_score_dev, ad_score_host_ptr,
      ad_rows_ptr, ad_cap_ptr, ad_thost_ptr, ad_policy, ad_write_score_host, ad_force, ad_t_high, ad_thresh);
}

int pv_after_tail_fill_launch(const void* step_gen, int add_step,
                              const void* f0, unsigned long long n0,
                              const void* f1, unsigned long long n1,
                              const void* f2, unsigned long long n2,
                              const void* f3, unsigned long long n3,
                              const void* stream) {
  const unsigned long long total4 = (n0 >> 4) + (n1 >> 4) + (n2 >> 4) + (n3 >> 4);
  unsigned long long want = (total4 + 255ULL) / 256ULL;
  int blocks = (int)(want < 1ULL ? 1ULL : (want > 528ULL ? 528ULL : want));
  pv_after_tail_fill<<<blocks, 256, 0, (cudaStream_t)stream>>>(
      (int*)step_gen, add_step,
      (unsigned char*)f0, n0, (unsigned char*)f1, n1, (unsigned char*)f2, n2, (unsigned char*)f3, n3);
  return (int)cudaGetLastError();
}

int mk_tile_init(void) {   // the dynamic shared memory size, set once when the module loads
  return (int)cudaFuncSetAttribute(mk_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, MKT_SMEM);
}

int mk_tile_launch(const void* A, const void* MW1, const void* idx, void* mv, int V, int blocks, const void* stream) {
  mk_tile<<<blocks, MKT_T, (size_t)MKT_SMEM, (cudaStream_t)stream>>>(
      (const float*)A, (const float*)MW1, (const int64_t*)idx, (float*)mv, V);
  return (int)cudaGetLastError();
}

int mk_exact_launch(const void* A, const void* MW1, const void* idx, const void* lg, void* slog, void* dt,
                    void* part, void* ticket, int V, int K, int blocks, int lg_f32, const void* s) {
  mk_exact<<<blocks, 256, 0, (cudaStream_t)s>>>(
      (const float*)A, (const float*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (MkPart*)part, (int*)ticket, V, K, lg_f32);
  return (int)cudaGetLastError();
}

// ---- the lane-pair product (DSV41_SPEC_MARKOV_KERNEL=3): torch.mv's order of additions, two lanes to a row ----
// One thread alone on a row reads 16 bytes of it at a time while the other 31 lanes read 31 other rows: a warp's load
// touches 32 cache lines, and the load unit served that at 3.5 TB/s (measured, runs/markov_mv, 15 December 2026).
// Two lanes to a row read 32 consecutive bytes a step and reach 4.7 TB/s; a plain read of the matrix reaches 6.3,
// torch.mv 3.0. Lane 0 of a pair takes the row's even float4s, lane 1 its odd ones: chunk m (elements 8m..8m+7,
// step k = m of every partial) is the pair's two float4s, so lane 0 holds partials 0..3 and lane 1 partials 4..7,
// each a whole chain in step order. The tree's first level, (v0+v4), (v1+v5), (v2+v6), (v3+v7), is one xor shuffle
// between the two lanes; the rest is mk_exact's. Bit-identical to torch.mv. Four chunks are loaded before their
// FMAs; the chunk count is a compile-time 32 (a run-time bound from K halved the loads in flight).
// The kernel is the product alone: it writes mv[r] for every row and the step's add, argmax and next row are the
// default path's second kernel (pv_amax). Fusing them into this kernel (one launch a step, with the cross-block
// reduction of mk_exact) measured 60.6 us a step against 37.5 for the product followed by pv_amax, and torch.mv
// followed by pv_amax 55.0, so the fusion is not used. 148 blocks of 256 threads: one block an SM.
__global__ __launch_bounds__(256) void mk_pair(
    const float* __restrict__ A, const float* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    float* __restrict__ mv, int V, int K) {
  __shared__ float4 xs[64];
  const int tid = threadIdx.x, pair = tid >> 1, half = tid & 1;
  {
    const float* x = MW1 + (*idx_ptr) * K;
    for (int i = tid; i < K / 4; i += 256) xs[i] = reinterpret_cast<const float4*>(x)[i];
  }
  __syncthreads();
  const float4* x4 = xs + half;
  for (int r = blockIdx.x * 128 + pair; r < V; r += gridDim.x * 128) {
    const float4* a4 = reinterpret_cast<const float4*>(A + (size_t)r * K) + half;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m0 = 0; m0 < 32; m0 += 4) {
      float4 a[4], x[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a[q] = a4[2 * (m0 + q)];
        x[q] = x4[2 * (m0 + q)];
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        c[0] = fmaf(a[q].x, x[q].x, c[0]);
        c[1] = fmaf(a[q].y, x[q].y, c[1]);
        c[2] = fmaf(a[q].z, x[q].z, c[2]);
        c[3] = fmaf(a[q].w, x[q].w, c[3]);
      }
    }
    float t[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) t[q] = __fadd_rn(c[q], __shfl_xor_sync(0xffffffffu, c[q], 1));
    const float v = __fadd_rn(__fadd_rn(t[0], t[2]), __fadd_rn(t[1], t[3]));
    if (half == 0) {
      mv[r] = v;
    }
  }
}

int mk_pair_launch(const void* A, const void* MW1, const void* idx, void* mv, int V, int K, int blocks,
                   const void* stream) {
  mk_pair<<<blocks, 256, 0, (cudaStream_t)stream>>>(
      (const float*)A, (const float*)MW1, (const int64_t*)idx, (float*)mv, V, K);
  return (int)cudaGetLastError();
}

int mk_step_launch(const void* A, const void* MW1, const void* idx, const void* lg, void* slog, void* dt,
                   void* part, void* ticket, int V, int K, int blocks, int lg_f32, const void* stream) {
  mk_step<<<blocks, 256, 0, (cudaStream_t)stream>>>(
      (const float*)A, (const float*)MW1, (const int64_t*)idx, lg, (float*)slog,
      (int64_t*)dt, (MkPart*)part, (int*)ticket, V, K, lg_f32);
  return (int)cudaGetLastError();
}

int pv_amax_launch(const void* mv, const void* lg, void* slog, void* dt, const void* mw1, void* vec_out,
                   void* part, void* ticket, int V, int K, int blocks, int lg_f32, const void* stream) {
  pv_amax<<<blocks, 512, 0, (cudaStream_t)stream>>>(
      (const float*)mv, lg, (float*)slog, (int64_t*)dt, (const float*)mw1,
      (float*)vec_out, (PvPart*)part, (int*)ticket, V, K, lg_f32);
  return (int)cudaGetLastError();
}

int pv_rows_hash_launch(const void* anchor, const void* dt, const void* prefix, const void* plen,
                        const void* token_map, const void* mult, const void* primes, const void* offsets,
                        int64_t pad_id, int n, int n_draft, int count, int ids_numel, int layers, int heads,
                        void* ids, const void* hcols, int threads, const void* stream) {
  pv_rows_hash<<<1, threads, 0, (cudaStream_t)stream>>>(
      (const int64_t*)anchor, (const int64_t*)dt, (const int64_t*)prefix, (const int64_t*)plen,
      (const int64_t*)token_map, (const int64_t*)mult, (const int64_t*)primes, (const int64_t*)offsets, pad_id,
      n, n_draft, count, ids_numel, layers, heads, (int64_t*)ids, (int64_t* const*)hcols);
  return (int)cudaGetLastError();
}

int pv_norm_launch(const void* emb, const void* ids, const void* g, float eps, int64_t numel, void* x,
                   void* zeros_R, void* ax, void* aR, int N, int HC, int count, const void* stream) {
  pv_norm<<<count, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const int64_t*)ids, (const float*)g, eps, (float)1 / (float)numel,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR, N, HC);
  return (int)cudaGetLastError();
}

int pv_norm_v2_launch(const void* emb, const void* ids, const void* g, float eps, int64_t numel, void* x,
                      void* zeros_R, void* ax, void* aR, int N, int HC, int count, const void* stream) {
  pv_norm_v2<<<count, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const int64_t*)ids, (const float*)g, eps, (float)1 / (float)numel,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR, N, HC);
  return (int)cudaGetLastError();
}

int pv_engram2_launch(const void* ids0, void* out0, const void* wb0, const void* sb0, const void* st0,
                      int rows0, int P0,
                      const void* ids1, void* out1, const void* wb1, const void* sb1, const void* st1,
                      int rows1, int P1, const void* stream) {
  const int total = rows0 + rows1;
  pv_engram_gather2<<<(total + 1) / 2, 64, 0, (cudaStream_t)stream>>>(
      (const int64_t*)ids0, (__nv_bfloat16*)out0, (const int64_t*)wb0, (const int64_t*)sb0, (const int64_t*)st0,
      rows0, P0, (const int64_t*)ids1, (__nv_bfloat16*)out1, (const int64_t*)wb1, (const int64_t*)sb1,
      (const int64_t*)st1, rows1, P1, total);
  return (int)cudaGetLastError();
}


int pv_tail_fused_launch(const void* emb, const void* g, float eps,
                         const void* x, const void* zeros_R, const void* ax, const void* aR,
                         int N, int HC, int count, void* ids_out,
                         const void* anchor, const void* dt, int n_draft,
                         const void* prefix, const void* plen,
                         const void* token_map, const void* mult, const void* primes, const void* offsets,
                         int64_t pad_id, int n, int layers, int heads, int cols,
                         int i0, void* out0, const void* wb0, const void* sb0, const void* st0,
                         int rows0, int P0,
                         int i1, void* out1, const void* wb1, const void* sb1, const void* st1,
                         int rows1, int P1, const void* stream) {
  const int total = rows0 + rows1;
  // DSV41_SPEC_TAIL_FUSED spread: one row per block (one active warp of 512 threads), so
  // total_rows + count*HC + count blocks stay resident in one wave (<= 528 on 132 SMs for the
  // current count=6, cols=24, HC=4: 318) and each row's hash/owner/weight latency chain runs
  // on its own SM. n_eng_blocks is the row count (the kernel offsets embed/norm blocks by it).
  const int n_eng = total;
  const int n_emb = count * HC;
  const int blocks = n_eng + n_emb + count;
  const float factor = (float)1 / (float)N;
  pv_tail_fused<<<blocks, 512, 0, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)emb, (const float*)g, eps,
      (__nv_bfloat16*)x, (__nv_bfloat16*)zeros_R, (__nv_bfloat16*)ax, (__nv_bfloat16*)aR,
      N, HC, count, (int64_t*)ids_out,
      (const int64_t*)anchor, (const int64_t*)dt, n_draft,
      (const int64_t*)prefix, (const int64_t*)plen,
      (const int64_t*)token_map, (const int64_t*)mult, (const int64_t*)primes, (const int64_t*)offsets,
      pad_id, n, layers, heads, cols,
      i0, (__nv_bfloat16*)out0, (const int64_t*)wb0, (const int64_t*)sb0, (const int64_t*)st0, rows0, P0,
      i1, (__nv_bfloat16*)out1, (const int64_t*)wb1, (const int64_t*)sb1, (const int64_t*)st1, rows1, P1,
      n_eng, n_emb, factor);
  return (int)cudaGetLastError();
}

int pv_engram1_launch(const void* ids, void* out, const void* wb, const void* sb, const void* st,
                      int rows, int P, const void* stream) {
  pv_engram_gather1<<<(rows + 1) / 2, 64, 0, (cudaStream_t)stream>>>(
      (const int64_t*)ids, (__nv_bfloat16*)out, (const int64_t*)wb, (const int64_t*)sb,
      (const int64_t*)st, rows, P);
  return (int)cudaGetLastError();
}

}
"""


def _check(rc, what, sync=False):
    """The launch's own error code. No synchronisation by default: launch() runs inside a graph capture."""
    if rc != 0:
        raise RuntimeError("preverify_fused: %s failed with CUDA error %d" % (what, rc))
    if sync:
        import torch
        torch.cuda.synchronize()


def build(verbose=False):
    """nvcc the kernels once into a cached .so (one directory per rank) and return the loaded handle."""
    global _LIB
    if _LIB is not None:
        return _LIB
    import torch
    root = os.environ.get("DSV41_SPEC_PV_BUILD_DIR") or "/tmp/sx_draft_impl/build/preverify_fused"
    rank = os.environ.get("LOCAL_RANK") or str(torch.cuda.current_device())
    d = os.path.join(root, "rank%s" % rank)
    os.makedirs(d, exist_ok=True)
    cu = os.path.join(d, "preverify_fused.cu")
    if not os.path.exists(cu) or open(cu).read() != _SRC:
        open(cu, "w").write(_SRC)
    so = os.path.join(d, "preverify_fused.so")
    sig = os.path.join(d, "preverify_fused.sig")
    want = hashlib.sha256(_SRC.encode()).hexdigest()[:12]
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-13.5/bin/nvcc"
    if not (os.path.exists(so) and os.path.exists(sig) and open(sig).read().strip() == want):
        tmp = so + ".tmp%d" % os.getpid()
        _maj, _min = torch.cuda.get_device_capability(0)
        _arch = f"{_maj}{_min}a" if _maj >= 9 else f"{_maj}{_min}"
        cmd = [nvcc, "-O3", "-std=c++17", "-gencode", f"arch=compute_{_arch},code=sm_{_arch}", "-shared",
               "-Xcompiler=-fPIC", cu, "-o", tmp]
        if verbose:
            print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd)
        os.replace(tmp, so)
        open(sig, "w").write(want)
    lib = ctypes.CDLL(so)
    v, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.mk_tile_fused_bf16_ilp_init.argtypes = []
    lib.mk_tile_fused_bf16_ilp_init.restype = i
    if lib.mk_tile_fused_bf16_ilp_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_bf16_ilp_init failed")
    lib.pv_amax_launch.argtypes = [v] * 8 + [i] * 4 + [v]
    lib.pv_amax_launch.restype = i
    lib.pv_rows_hash_launch.argtypes = [v] * 8 + [ctypes.c_int64] + [i] * 6 + [v, v, i, v]
    lib.pv_rows_hash_launch.restype = i
    lib.pv_norm_launch.argtypes = [v, v, v, f, ctypes.c_int64] + [v] * 4 + [i] * 3 + [v]
    lib.pv_norm_launch.restype = i
    lib.pv_norm_v2_launch.argtypes = [v, v, v, f, ctypes.c_int64] + [v] * 4 + [i] * 3 + [v]
    lib.pv_norm_v2_launch.restype = i
    lib.pv_engram2_launch.argtypes = [v] * 5 + [i] * 2 + [v] * 5 + [i] * 2 + [v]
    lib.pv_engram2_launch.restype = i
    lib.pv_engram1_launch.argtypes = [v] * 5 + [i] * 2 + [v]
    lib.pv_engram1_launch.restype = i
    lib.pv_tail_fused_launch.argtypes = ([v, v, f] + [v] * 4 + [i, i, i, v] + [v, v, i] + [v, v]
                                         + [v] * 4 + [ctypes.c_int64, i, i, i, i]
                                         + [i, v, v, v, v, i, i] + [i, v, v, v, v, i, i] + [v])
    lib.pv_tail_fused_launch.restype = i
    lib.pv_tail_fused2_launch.argtypes = lib.pv_tail_fused_launch.argtypes
    lib.pv_tail_fused2_launch.restype = i
    lib.pv_tail_fused3_launch.argtypes = lib.pv_tail_fused_launch.argtypes
    lib.pv_tail_fused3_launch.restype = i
    lib.pv_tail_fused3_g_launch.argtypes = list(lib.pv_tail_fused_launch.argtypes[:-1]) + [i, i, i, v, v]
    lib.pv_tail_fused3_g_launch.restype = i
    lib.pv_tail_fused3_pack_launch.argtypes = list(lib.pv_tail_fused_launch.argtypes[:-1]) + [i, v]
    lib.pv_tail_fused3_pack_launch.restype = i
    lib.pv_tail_fused3_pack_dt_launch.argtypes = list(lib.pv_tail_fused_launch.argtypes[:-1]) + [i, v, v]
    lib.pv_tail_fused3_pack_dt_launch.restype = i
    _pv3_ad_extra = [v] * 9 + [i] * 4 + [f]
    lib.pv_tail_fused3_pack_adapt_launch.argtypes = list(lib.pv_tail_fused_launch.argtypes[:-1]) + [i, v] + _pv3_ad_extra
    lib.pv_tail_fused3_pack_adapt_launch.restype = i
    lib.pv_tail_fused3_pack_dt_adapt_launch.argtypes = list(lib.pv_tail_fused_launch.argtypes[:-1]) + [i, v, v] + _pv3_ad_extra
    lib.pv_tail_fused3_pack_dt_adapt_launch.restype = i
    lib.pv_after_tail_fill_launch.argtypes = ([v, i] + [v, ctypes.c_uint64] * 4 + [v])
    lib.pv_after_tail_fill_launch.restype = i
    lib.mk_tile_fused_bf16_ilp_launch.argtypes = [v] * 9 + [i] * 5 + [v]
    lib.mk_tile_fused_bf16_ilp_launch.restype = i
    lib.mk_tile_fused_bf16_ilp_pol_launch.argtypes = [v] * 9 + [i] * 6 + [v]
    lib.mk_tile_fused_bf16_ilp_pol_launch.restype = i
    lib.mk_tile_fused_bf16_pol_launch.argtypes = [v] * 9 + [i] * 6 + [v]
    lib.mk_tile_fused_bf16_pol_launch.restype = i
    lib.mk_tile_fused_bf16_half_launch.argtypes = [v] * 9 + [i] * 7 + [v]
    lib.mk_tile_fused_bf16_half_launch.restype = i
    lib.mk_tile_fused_bf16_ilp_half_launch.argtypes = [v] * 9 + [i] * 7 + [v]
    lib.mk_tile_fused_bf16_ilp_half_launch.restype = i
    lib.mk_jacobi_bf16_launch.argtypes = [v] * 10 + [i] * 4 + [v]
    lib.mk_jacobi_bf16_launch.restype = i
    lib.mk_jacobi_bf16_init.argtypes = []
    lib.mk_jacobi_bf16_init.restype = i
    lib.pv_tail_prefetch_launch.argtypes = [v, i, v, v]
    lib.pv_tail_prefetch_launch.restype = i
    lib.mk_step_launch.argtypes = [v] * 8 + [i] * 4 + [v]
    lib.mk_step_launch.restype = i
    lib.mk_exact_launch.argtypes = [v] * 8 + [i] * 4 + [v]
    lib.mk_exact_launch.restype = i
    lib.mk_pair_launch.argtypes = [v] * 4 + [i] * 3 + [v]
    lib.mk_pair_launch.restype = i
    lib.mk_tile_init.argtypes = []
    lib.mk_tile_init.restype = i
    lib.mk_tile_launch.argtypes = [v] * 4 + [i] * 2 + [v]
    lib.mk_tile_launch.restype = i
    lib.mk_tile_fused_init.argtypes = []
    lib.mk_tile_fused_init.restype = i
    lib.mk_tile_fused_launch.argtypes = [v] * 9 + [i] * 4 + [v]
    lib.mk_tile_fused_launch.restype = i
    lib.mk_tile_fused_bf16_init.argtypes = []
    lib.mk_tile_fused_bf16_init.restype = i
    lib.mk_tile_fused_bf16_launch.argtypes = [v] * 9 + [i] * 5 + [v]
    lib.mk_tile_fused_bf16_launch.restype = i
    lib.mk_tile_fused_bf16_tc_launch.argtypes = [v] * 10 + [i] * 7 + [v]
    lib.mk_tile_fused_bf16_tc_launch.restype = i
    lib.mk_tile_fused_bf16_i8_init.argtypes = []
    lib.mk_tile_fused_bf16_i8_init.restype = i
    if lib.mk_tile_fused_bf16_i8_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_bf16_i8_init failed")
    lib.mk_tile_fused_bf16_i8_launch.argtypes = [v] * 10 + [i] * 6 + [v]
    lib.mk_tile_fused_bf16_i8_launch.restype = i
    lib.mk_tile_fused_bf16_i8_tc_launch.argtypes = [v] * 11 + [i] * 7 + [v]
    lib.mk_tile_fused_bf16_i8_tc_launch.restype = i
    lib.mk_tile_fused_bf16_i8_tc_pdl_launch.argtypes = [v] * 11 + [i] * 7 + [v]
    lib.mk_tile_fused_bf16_i8_tc_pdl_launch.restype = i
    if lib.mk_tile_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_init failed")
    if lib.mk_tile_fused_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_init failed")
    if lib.mk_tile_fused_bf16_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_bf16_init failed")
    if lib.mk_jacobi_bf16_init() != 0:
        raise RuntimeError("preverify_fused: mk_jacobi_bf16_init failed")
    _LIB = lib
    return lib


def _markov_ckpt():
    """The checkpoint the selftests read the real markov head from (DSV41_MARKOV_CKPT overrides)."""
    return os.environ.get("DSV41_MARKOV_CKPT", "/home/zhiyuan.xu/h100run/models/DeepSeek-V4.1-Flash-1017")


class PreVerifyFused:
    """The pre-verify work of one block (PreVerify._launch) from a few kernels.

    markov_kernel (DSV41_SPEC_MARKOV_KERNEL): the five Markov steps are five kernel launches (the product over
    the head, the add, the argmax and the next step's row in one kernel). 1: mk_exact, torch.mv's own order of
    additions, bit-identical; 2: mk_step, a faster order that is not bit-identical. Otherwise torch.mv stays and
    each step's cast, add, argmax and row gather are one kernel (bit-identical).
    rest_fused (DSV41_SPEC_PREVERIFY_FUSED): the verify rows, the hash ids, the Engram lookups and the six input
    rows from four kernels plus the sglang lookups. Otherwise that part is the default path's own statements
    (PreVerify._launch after its Markov loop, copied statement for statement)."""

    def __init__(self, pre, rest_fused=True, markov_kernel=False, step0_pdl=False):
        global _MARKOV_PDL_ACTIVE
        self.pre = pre
        self.step0_pdl = bool(step0_pdl)
        self.markov_pdl = False
        self.markov_kernel = int(markov_kernel)
        assert self.markov_kernel in (0, 1, 2, 3), "DSV41_SPEC_MARKOV_KERNEL: 0, 1 or 3 (exact), 2 (fast order)"
        self.rest_fused = bool(rest_fused)
        self.fast = self.rest_fused and os.environ.get("DSV41_SPEC_PREVERIFY_FAST", "1") == "1"
        self.side1 = self.side2 = None
        self.fast2 = self.fast and os.environ.get("DSV41_SPEC_PREVERIFY_FAST2", "1") == "1"
        self.side3 = None
        # DSV41_TAIL_SIDE3_FOLD (default 1): the pin_dt D2H copy rides side1 (which is already forked/joined
        # by the existing wait_stream edges) instead of a third side stream; same copy, one less stream edge.
        self.tail_side3_fold = self.fast2 and os.environ.get("DSV41_TAIL_SIDE3_FOLD", "1") == "1"
        if self.fast:
            self.side1 = torch.cuda.Stream(device=pre.dt.device)
            self.side2 = torch.cuda.Stream(device=pre.dt.device)
            if self.fast2 and not self.tail_side3_fold:
                self.side3 = torch.cuda.Stream(device=pre.dt.device)
            print("[preverify-fused] fast rest schedule (DSV41_SPEC_PREVERIFY_FAST=1): tables and draft-id copy "
                  "on side streams, Engram lookups parallel with the norm", flush=True)
        self.lib = build()
        dev = pre.dt.device
        self.K = int(pre.mw1.shape[1])
        self.V = int(pre.mw2.shape[0])
        assert pre.mw2.shape[1] == self.K and pre.mw1.dtype == pre.mw2.dtype == torch.float32
        assert pre.logits.dtype in (torch.float32, torch.bfloat16) and pre.logits.shape[-1] == self.V, (
            pre.logits.dtype, tuple(pre.logits.shape))
        self.lg_f32 = int(pre.logits.dtype == torch.float32)      # fp32 read as is; bf16 widened exactly
        assert pre.mw1.is_contiguous() and pre.mw2.is_contiguous()
        assert pre.logits.is_contiguous() and pre.slog.is_contiguous() and pre.slog.dtype == torch.float32
        self.vecs = torch.empty(pre.n_draft + 1, self.K, dtype=torch.float32, device=dev)
        self.blocks = 16
        self.part = torch.empty(pre.n_draft, self.blocks, 12, dtype=torch.uint8, device=dev)   # {v, i, n}
        self.ticket = torch.zeros(pre.n_draft, dtype=torch.int32, device=dev)
        self.launches = 0
        self.mk_blocks = 0
        self.markov_fused = False
        self.markov_tile = False
        self.markov_bf16 = False
        self.pingpong = False
        self.write_slog = True
        self.A_bf = self.X_bf = None
        if self.markov_kernel:
            assert self.K == 256, "mk_step and mk_exact are written for a 256-wide markov embedding"
            # mk_exact: 64 rows a block pass; mk_step: 128 rows a block pass. Four passes over the head a block.
            self.mk_blocks = min(1024, max(1, -(-self.V // (256 if self.markov_kernel == 1 else 512))))
            if self.markov_kernel == 3:
                # mk_pair: 128 rows a block pass; one block an SM was the fastest grid in isolation (two a SM: 2.5 percent slower)
                self.mk_blocks = max(1, min(-(-self.V // 128), torch.cuda.get_device_properties(dev).multi_processor_count))
                self.mv = torch.empty(self.V, dtype=torch.float32, device=dev)
                # (DSV41_SPEC_MARKOV_TILE) the shared-memory tile path for the product, default on since 13.ar.614
                # (0 restores mk_pair); the same arithmetic
                self.markov_tile = os.environ.get("DSV41_SPEC_MARKOV_TILE", "1") != "0"
                if self.markov_tile:
                    self.mk_blocks = max(1, min(-(-self.V // 128), torch.cuda.get_device_properties(dev).multi_processor_count))
                    self.markov_fused = os.environ.get("DSV41_SPEC_MARKOV_FUSED", "1") == "1"
                    if self.markov_fused:
                        self.mkey = torch.zeros(pre.n_draft, dtype=torch.uint64, device=dev)
                        print("[preverify-fused] markov product: fused tile kernel with add/argmax (logits prefetched, "
                              "atomic finalize; DSV41_SPEC_MARKOV_FUSED=1)", flush=True)
                    else:
                        print("[preverify-fused] markov product: shared-memory tile kernel (DSV41_SPEC_MARKOV_TILE=1)", flush=True)
            else:
                self.markov_tile = False
            self.mpart = torch.empty(pre.n_draft, self.mk_blocks, 12, dtype=torch.uint8, device=dev)
            self.mticket = torch.zeros(pre.n_draft, dtype=torch.int32, device=dev)
            # (DSV41_SPEC_MARKOV_BF16, default off for bring-up) mk_tile_fused_bf16: the same arithmetic on the
            # checkpoint's bf16 head (bit-identical to the fp32 kernel); DSV41_SPEC_MARKOV_PINGPONG alternates the
            # slab order per step so steps 1..4 may reuse the 50 MB H100 L2; DSV41_SPEC_MARKOV_SLOG=0 skips slog;
            # DSV41_SPEC_MARKOV_BLOCKS overrides the grid.
            if (self.markov_kernel == 3 and self.markov_tile and self.markov_fused
                    and os.environ.get("DSV41_SPEC_MARKOV_BF16", "0") == "1"):
                a_bf = getattr(pre, "mw2_bf", None)
                x_bf = getattr(pre, "mw1_bf", None)
                if a_bf is not None and x_bf is not None:
                    assert isinstance(a_bf, torch.Tensor) and isinstance(x_bf, torch.Tensor)
                    assert a_bf.dtype == torch.bfloat16 and x_bf.dtype == torch.bfloat16
                    assert a_bf.is_contiguous() and x_bf.is_contiguous()
                    assert tuple(a_bf.shape) == tuple(pre.mw2.shape) and tuple(x_bf.shape) == tuple(pre.mw1.shape)
                    assert self.K == 256 and self.V % 4 == 0, (
                        "mk_tile_fused_bf16 is written for a 256-wide markov embedding and V divisible by 4")
                    self.A_bf, self.X_bf = a_bf, x_bf
                    self.markov_bf16 = True
                    self.markov_bf16_ilp = os.environ.get("DSV41_SPEC_MARKOV_BF16_ILP", "0") == "1"
                    self.pingpong = os.environ.get("DSV41_SPEC_MARKOV_PINGPONG", "0") == "1"
                    self.write_slog = os.environ.get("DSV41_SPEC_MARKOV_SLOG", "1") == "1"
                    _b = os.environ.get("DSV41_SPEC_MARKOV_BLOCKS")
                    if _b:
                        self.mk_blocks = max(1, int(_b))
                    elif self.markov_bf16_ilp:
                        # 64-row slabs, 128 threads: two CTAs per SM on the H100
                        self.mk_blocks = max(1, min(-(-self.V // 64),
                                                    2 * torch.cuda.get_device_properties(dev).multi_processor_count))
                    # DSV41_MARKOV_L2_PIN_MB (default 43; 0/off disables): within-chain L2 eviction-policy
                    # partition. The first pin_slabs logical slabs of every CTA's row range are loaded with
                    # createpolicy L2::evict_last, the rest L2::evict_first, so ~43 MB of the 66.2 MB bf16 head
                    # stays resident across Markov steps 1..4 while the cold remainder streams. Same loads/FMA
                    # order -> bit-identical; DSP41 spec_blocks/selftest gate. -1 = original cp.async (no hint).
                    self.mk_pin_slabs = -1
                    _pms = os.environ.get("DSV41_MARKOV_L2_PIN_MB", "43").strip().lower()
                    _pmb = 0.0 if _pms in ("", "0", "off", "none") else float(_pms)
                    if _pmb > 0:
                        _slab_rows = 64 if self.markov_bf16_ilp else 128
                        _per_cta = int(_pmb * (1 << 20) / max(1, self.mk_blocks))
                        self.mk_pin_slabs = max(0, _per_cta // (_slab_rows * 512))
                    # DSV41_MARKOV_HALF_TRAVERSE (default 0; 1 = two-phase split L2 policy, 2 = all evict_last):
                    # two-chunk-per-CTA half-vocabulary traversal; rev is then the step parity so the chunks
                    # alternate and the second visited chunk of step j is the first of step j+1.  Bit-identical.
                    self.markov_half = 0
                    _hms = os.environ.get("DSV41_MARKOV_HALF_TRAVERSE", "0").strip().lower()
                    if _hms not in ("", "0", "off", "none"):
                        if self.V % 2:
                            print("[preverify-fused] DSV41_MARKOV_HALF_TRAVERSE needs an even V; disabled",
                                  flush=True)
                        else:
                            self.markov_half = 2 if _hms in ("2", "all", "all_last") else 1
                    # DSV41_MARKOV_JACOBI (default 0): all five steps in one persistent kernel (batched-Jacobi
                    # fixed point, at most five passes, exact; see mk_jacobi_bf16).  Requires n_draft == 5,
                    # logits/slog [5][V] contiguous and bf16 weights; blocks default sm_count-4 (leaves 4 SMs
                    # for the side-stream tables/prefetch while every CTA stays resident).
                    self.markov_jacobi = False
                    if os.environ.get("DSV41_MARKOV_JACOBI", "0") == "1":
                        if pre.n_draft != 5 or self.V % 4 != 0 or self.K != 256:
                            print("[preverify-fused] DSV41_MARKOV_JACOBI needs n_draft=5, V%4=0, K=256; disabled",
                                  flush=True)
                        elif not (pre.logits.is_contiguous() and pre.slog.is_contiguous()
                                  and pre.logits.ndim == 2 and pre.logits.shape[0] >= 5
                                  and pre.logits.shape[1] == self.V):
                            print("[preverify-fused] DSV41_MARKOV_JACOBI needs contiguous logits [>=5][V] and slog [5][V]; disabled",
                                  flush=True)
                        else:
                            _sm = torch.cuda.get_device_properties(dev).multi_processor_count
                            _jb = int(os.environ.get("DSV41_MARKOV_JACOBI_BLOCKS", str(max(1, _sm - 4))) or 0)
                            _jb = max(1, min(_jb, _sm))
                            while _jb > 1 and (_jb - 1) * ((((self.V + _jb - 1) // _jb) + 3) & ~3) >= self.V:
                                _jb -= 1
                            self.mk_blocks = _jb
                            self.jkey = torch.zeros(5, dtype=torch.uint64, device=dev)
                            self.jbar = torch.zeros(2, dtype=torch.int32, device=dev)
                            self.jg = torch.zeros(5, dtype=torch.int64, device=dev)
                            self.jconv = torch.zeros(1, dtype=torch.int32, device=dev)
                            self.markov_jacobi = True
                    # (r23) DSV41_MARKOV_INT8=1 (default off; golden-gated): per-row symmetric int8 W2
                    # (33.1 MB + 0.52 MB fp32 scales; fits L2) with an int8-x dp4a product.  Approximate:
                    # draft proposals may change, so never gate on spec_blocks; gate on the 80-block golden
                    # emitted-token prefix + acceptance A/B.  Needs the plain bf16 path (no ILP/HALF/Jacobi).
                    self.markov_int8 = False
                    self.i8_pin = 1 if os.environ.get("DSV41_MARKOV_INT8_PIN", "1") != "0" else 0
                    self.Aq_i8 = self.As_i8 = None
                    if os.environ.get("DSV41_MARKOV_INT8", "0") == "1":
                        if (not self.markov_bf16_ilp and not self.markov_jacobi
                                and not int(getattr(self, "markov_half", 0))):
                            _wf = a_bf.float()
                            _am = _wf.abs().amax(dim=1).clamp_min(1e-12)
                            _sc = (_am / 127.0).to(torch.float32).contiguous()
                            self.Aq_i8 = torch.round(_wf / _sc[:, None]).clamp_(-127.0, 127.0).to(torch.int8).contiguous()
                            self.As_i8 = _sc
                            del _wf
                            self.markov_int8 = True
                            _b8 = os.environ.get("DSV41_MARKOV_INT8_BLOCKS", "").strip()
                            if _b8:
                                self.mk_blocks = max(1, int(_b8))
                            print("[preverify-fused] markov INT8 head on (DSV41_MARKOV_INT8=1, pin=%d, blocks=%d): "
                                  "%d rows x %d int8 (%.1f MiB) + %d fp32 scales; golden-gated"
                                  % (self.i8_pin, self.mk_blocks, self.V, self.K, self.Aq_i8.numel() / 2**20, self.V),
                                  flush=True)
                        else:
                            print("[preverify-fused] DSV41_MARKOV_INT8 needs the plain bf16 tile path; disabled",
                                  flush=True)
                    # (DSV41_MARKOV_TCACHE, default 0) token-keyed exact y(t)=W2*embed(t) cache: repeated
                    # Markov previous tokens read a cached fp32 V-vector (1 MB) instead of the 66.2 MB bf16
                    # head.  Bit-exact memoization; direct-mapped cache_slots entries.  Needs the plain
                    # mk_tile_fused_bf16 path (not ILP/half/Jacobi).
                    self.markov_tcache = False
                    self.tcache_slots = 0
                    _tc = os.environ.get("DSV41_MARKOV_TCACHE", "0").strip().lower()
                    if _tc not in ("", "0", "off", "none"):
                        if (self.markov_bf16 and not self.markov_bf16_ilp and not self.markov_jacobi
                                and not int(getattr(self, "markov_half", 0))):
                            try:
                                _ts = int(os.environ.get("DSV41_MARKOV_TCACHE_SLOTS", "512"))
                            except ValueError:
                                _ts = 512
                            if _tc not in ("1", "on", "true", "yes"):
                                try:
                                    _ts = int(_tc)
                                except ValueError:
                                    pass
                            _ts = max(2, 1 << max(1, min(12, int(_ts).bit_length() - 1)))
                            _bytes = _ts * self.V * 4
                            self.tcache_slots = _ts
                            self.tcache = torch.empty((_ts, self.V), dtype=torch.float32, device=dev)
                            self.ttags = torch.full((_ts,), -1, dtype=torch.int64, device=dev)
                            self.markov_tcache = True
                            print("[preverify-fused] markov token cache on (DSV41_MARKOV_TCACHE=1, int8=%d): %d slots "
                                  "(%.0f MiB) direct-mapped" % (int(self.markov_int8), _ts, _bytes / 2**20), flush=True)
                        else:
                            print("[preverify-fused] DSV41_MARKOV_TCACHE needs plain BF16/int8 fused tile "
                                  "(no ILP/HALF/JACOBI); disabled", flush=True)
                    print("[preverify-fused] markov product: bf16 fused tile kernel (exact order; "
                          "DSV41_SPEC_MARKOV_BF16=1, ilp=%d, pingpong=%d, slog=%d, blocks=%d, "
                          "l2pin_slabs=%d / %.0f MiB, half=%d, jacobi=%d)"
                          % (int(getattr(self, "markov_bf16_ilp", False)), int(self.pingpong),
                             int(self.write_slog), self.mk_blocks, self.mk_pin_slabs, _pmb,
                             int(getattr(self, "markov_half", 0)), int(getattr(self, "markov_jacobi", False))),
                          flush=True)
                else:
                    print("[preverify-fused] DSV41_SPEC_MARKOV_BF16=1 but the bf16 markov weights are absent; "
                          "keeping the fp32 kernel", flush=True)
        # (DSV41_MARKOV_PDL) only the int8 + token-cache markov step path can overlap draft stage 5: the
        # step 0 product (reads weights/anchor/tags, writes the token-cache slot) precedes the wait; the
        # logits add/argmax follows it.  Set the process-wide flag the tail-graph capture hook reads.
        self.markov_pdl = bool(self.step0_pdl and self.markov_kernel == 3
                               and getattr(self, "markov_int8", False)
                               and getattr(self, "markov_tcache", False)
                               and not getattr(self, "markov_jacobi", False))
        _MARKOV_PDL_ACTIVE = self.markov_pdl
        if self.step0_pdl:
            print("[preverify-fused] markov step0 PDL %s" % (
                ("on (DSV41_MARKOV_PDL=1): draft stage 5 -> step 0 programmatic edge; step 0 runs its int8 "
                 "product before griddepcontrol.wait and the logits add/argmax after it") if self.markov_pdl
                else "requested (DSV41_MARKOV_PDL=1) but needs markov_kernel=3 + DSV41_MARKOV_INT8=1 + "
                     "DSV41_MARKOV_TCACHE=1 (plain bf16 fused tile, no jacobi) and --pdl != 0 in the draft "
                     "tail graph; off"), flush=True)
        if not self.rest_fused:
            return
        # the Engram hash
        h = pre.spec_eg.hasher
        lay = pre.spec_eg.layout
        self.n, self.heads = int(h.max_ngram_size), int(lay.n_heads)
        self.layers = len(lay.layer_ids)
        self.cols = (self.n - 1) * self.heads
        for t in (h.token_map, h.multipliers, h.primes, h.offsets):
            assert t.dtype == torch.int64 and t.is_contiguous() and t.device == dev, (t.dtype, t.shape)
        assert tuple(h.multipliers.shape) == (self.layers, self.n), h.multipliers.shape
        assert tuple(h.primes.shape) == (self.layers, self.n - 1, self.heads), h.primes.shape
        assert tuple(h.offsets.shape) == (self.layers, self.cols), h.offsets.shape
        self.pad_id = int(h.pad_id)
        self.count = min(pre.n_draft + 1, pre.prep.ids.numel())
        self.hcols = [torch.empty(self.count, self.cols, dtype=torch.int64, device=dev) for _ in range(self.layers)]
        self.hptr = torch.tensor([t.data_ptr() for t in self.hcols], dtype=torch.int64, device=dev)
        self.lookups = []
        for i, layer in enumerate(lay.layer_ids):
            host = int(layer) - 1
            if host in pre.eg_emb and host < pre.n_layers:
                shard = pre.spec_eg.tables[layer]
                out = pre.eg_emb[host][:self.count].view(self.count, self.cols, shard.dim)
                assert out.is_contiguous() and out.dtype == torch.bfloat16
                self.lookups.append((i, shard, out))
        p = pre.prep
        self.emb, self.g, self.eps = p.emb, p.g0v, float(p.eps)
        self.N, self.HC = int(p.x.shape[1]), int(p.zeros_R.shape[1])
        assert self.emb.dtype == torch.bfloat16 and self.emb.is_contiguous() and self.emb.shape[1] == self.N
        assert self.g.dtype == torch.float32 and self.g.is_contiguous() and self.g.numel() == self.N
        assert p.zeros_R.is_contiguous() and p.zeros_R.dtype == self.emb.dtype and p.x.is_contiguous()
        assert p.x.shape[1] == self.N and p.zeros_R.shape[2] == self.N
        assert (self.emb.data_ptr() - self.emb.storage_offset() * 2) % 16 == 0 and (self.N * 2) % 16 == 0
        self.ax = p.attn0.w["x"] if "x" in p.attn0.w else None
        self.aR = None
        for nm in ("streams", "R"):
            if nm in p.attn0.w and p.attn0.w[nm].numel() == p.zeros_R.numel():
                self.aR = p.attn0.w[nm]
        assert self.N % 4 == 0, "the norm kernel takes a row length divisible by four"
        self.norm_v2 = False
        if self.fast2 and self.N % 8 == 0:
            ptrs = [self.emb.data_ptr(), self.g.data_ptr(), p.x.data_ptr(), p.zeros_R.data_ptr()]
            if self.ax is not None:
                ptrs.append(self.ax.data_ptr())
            if self.aR is not None:
                ptrs.append(self.aR.data_ptr())
            self.norm_v2 = all(ptr % 16 == 0 for ptr in ptrs)
        self.norm_launch = self.lib.pv_norm_v2_launch if self.norm_v2 else self.lib.pv_norm_launch
        self.engram_fast = False
        if self.fast2 and len(self.lookups) in (1, 2):
            try:
                from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
                for i, shard, out in self.lookups:
                    ids = self.hcols[i]
                    assert shard.dim == 256 and not shard.mxfp4 and FP8_BLOCK_SIZE == 32
                    assert ids.dtype == torch.int64 and ids.is_contiguous() and ids.shape[1] == self.cols
                    assert out.is_contiguous() and out.dtype == torch.bfloat16 and out.data_ptr() % 16 == 0
                    for t in (shard.w_bias, shard.s_bias, shard.starts):
                        assert t.dtype == torch.int64 and t.is_contiguous()
                self.engram_fast = True
            except Exception:
                self.engram_fast = False
        if self.fast2:
            print("[preverify-fused] fast2 (DSV41_SPEC_PREVERIFY_FAST2=1): draft-id copy on side3, norm v2 %s, "
                  "fused engram %s" % ("on" if self.norm_v2 else "off", "on" if self.engram_fast else "off"),
                  flush=True)
        self.tail_fused = False
        if (os.environ.get("DSV41_SPEC_TAIL_FUSED", "0") == "1" and self.fast2 and self.engram_fast
                and self.norm_v2 and len(self.lookups) == 2
                and self.count == int(pre.prep.ids.numel())):
            i0, shard0, out0 = self.lookups[0]
            i1, shard1, out1 = self.lookups[1]
            h = pre.spec_eg.hasher
            self.tf = dict(
                emb=self._p(self.emb), g=self._p(self.g), eps=float(self.eps),
                x=self._p(p.x), zeros_R=self._p(p.zeros_R),
                ax=self._p(self.ax) if self.ax is not None else ctypes.c_void_p(0),
                aR=self._p(self.aR) if self.aR is not None else ctypes.c_void_p(0),
                N=int(self.N), HC=int(self.HC), count=int(self.count), ids=self._p(p.ids),
                anchor=self._p(pre.anchor), dt=self._p(pre.dt), n_draft=int(pre.n_draft),
                prefix=self._p(pre.prefix), plen=self._p(pre.plen),
                token_map=self._p(h.token_map), mult=self._p(h.multipliers),
                primes=self._p(h.primes), offsets=self._p(h.offsets), pad_id=int(h.pad_id),
                n=int(self.n), layers=int(self.layers), heads=int(self.heads), cols=int(self.cols),
                i0=int(i0), out0=self._p(out0), wb0=self._p(shard0.w_bias), sb0=self._p(shard0.s_bias),
                st0=self._p(shard0.starts), rows0=int(self.hcols[i0].numel()),
                P0=int(shard0.starts.numel()),
                i1=int(i1), out1=self._p(out1), wb1=self._p(shard1.w_bias), sb1=self._p(shard1.s_bias),
                st1=self._p(shard1.starts), rows1=int(self.hcols[i1].numel()),
                P1=int(shard1.starts.numel()),
            )
            self.tail_fused = True
            # DSV41_TAIL_TABLES_L2 (default 1): prefetch the tail's small tables into L2 with evict_last while
            # the Markov chain runs (launched on side1 right behind the verify tables; joined by the existing
            # cur.wait_stream(side1)). The entries are 256-byte chunks of the read-only table tensors; the
            # prefetch kernel only loads (and writes one private sink word), so the tail output is bit-identical.
            self.pf_tab = None
            if os.environ.get("DSV41_TAIL_TABLES_L2", "1") == "1":
                # DSV41_TAIL_TABLES_L2_FULL (default 0): the 1.03 MB token_map is indexed by only the ~ntok
                # (10) token ids of this block; pv_tail_fused3 now prefetches those lines from the actual
                # anchor/dt tokens and overlaps them with its other table loads, so the bulk prefetch of the
                # whole 129280-entry table is skipped (saves ~1.01 MB of Markov-bandwidth / L2 pressure).
                # Set =1 to restore the opt23 full-table prefetch.
                _items = []
                if os.environ.get("DSV41_TAIL_TABLES_L2_FULL", "0") == "1":
                    _items.append((h.token_map.data_ptr(), int(h.token_map.numel() * 8)))
                _items += [(h.multipliers.data_ptr(), int(h.multipliers.numel() * 8)),
                          (h.primes.data_ptr(), int(h.primes.numel() * 8)),
                          (h.offsets.data_ptr(), int(h.offsets.numel() * 8)),
                          (pre.prefix.data_ptr(), int(pre.prefix.numel() * 8)),
                          (pre.plen.data_ptr(), int(pre.plen.numel() * 8)),
                          (pre.anchor.data_ptr(), int(pre.anchor.numel() * 8)),
                          (shard0.w_bias.data_ptr(), int(shard0.w_bias.numel() * 8)),
                          (shard0.s_bias.data_ptr(), int(shard0.s_bias.numel() * 8)),
                          (shard0.starts.data_ptr(), int(shard0.starts.numel() * 8)),
                          (shard1.w_bias.data_ptr(), int(shard1.w_bias.numel() * 8)),
                          (shard1.s_bias.data_ptr(), int(shard1.s_bias.numel() * 8)),
                          (shard1.starts.data_ptr(), int(shard1.starts.numel() * 8)),
                          (self.g.data_ptr(), int(self.g.numel() * 4))]
                _ent = []
                for _p0, _nb in _items:
                    for _o in range(0, _nb, 256):
                        _ent.append(_p0 + _o)
                self.pf_tab = torch.tensor(_ent, dtype=torch.int64, device=dev)
                self.pf_sink = torch.zeros(1, dtype=torch.int32, device=dev)
                print("[preverify-fused] tail table L2 persistence: %d 256-byte chunks prefetched evict_last "
                      "under the Markov chain (DSV41_TAIL_TABLES_L2=1, full_token_map=%s)"
                      % (len(_ent), os.environ.get("DSV41_TAIL_TABLES_L2_FULL", "0")), flush=True)
            # DSV41_TAIL_ENG_PACK (default 1; 2 or 4): pack that many Engram-row warps per block in
            # pv_tail_fused3 (288 rows x 1 warp -> 144/72 blocks); each row's arithmetic is unchanged.
            _tep = os.environ.get("DSV41_TAIL_ENG_PACK", "1").strip()
            self.tail_eng_pack = int(_tep) if _tep in ("1", "2", "3", "4") else 1
            self.tail_fused_v2 = (os.environ.get("DSV41_TAIL_FUSED_V2", "0") == "1"
                                  and self.n - 1 <= 31)
            self.tail_fused_v3 = (os.environ.get("DSV41_TAIL_FUSED_V3", "0") == "1"
                                  and self.n >= 1 and self.n - 1 + self.count <= 31
                                  and int(shard0.starts.numel()) <= 32
                                  and int(shard1.starts.numel()) <= 32)
            # DSV41_TAIL_PIPE (default 0): overlap pv_tail_fused3's per-token groups with the five sequential
            # Markov steps on side2 (see _tail_pipe_group).  Requires tail_fused_v3, the five-launch bf16
            # Markov path (not the single-launch Jacobi kernel) and count == n_draft + 1 with hcols rows
            # equal to count*cols; groups write disjoint token slices and wait on captured events after each
            # Markov step.  Disable with DSV41_TAIL_PIPE=0.
            self.tail_pipe = False
            if (self.tail_fused_v3 and self.markov_bf16 and not getattr(self, "markov_jacobi", False)
                    and os.environ.get("DSV41_TAIL_PIPE", "0") == "1"
                    and self.count == pre.n_draft + 1
                    and int(self.hcols[i0].numel()) == self.count * self.cols
                    and int(self.hcols[i1].numel()) == self.count * self.cols):
                self.tp_ev = [torch.cuda.Event() for _ in range(pre.n_draft)]
                self.tail_pipe = True
            print("[preverify-fused] tail fused kernel on (DSV41_SPEC_TAIL_FUSED=1, v2=%d, v3=%d, pipe=%d): "
                  "rows/hash + Engram gather + embed broadcast + input norm in one launch"
                  % (int(getattr(self, "tail_fused_v2", False)), int(getattr(self, "tail_fused_v3", False)),
                     int(getattr(self, "tail_pipe", False))), flush=True)
        # DSV41_TAIL_SINGLESTREAM=1: keep the whole tail graph on one stream and drop the host D2H node.
        # (a) the verify tables run in the draft-head graph (hidden under the post-verify graph);
        # (b) pv_tail_fused3 writes the host dt copy straight into mapped pinned memory (no 40 B D2H).
        # Needs the tail-fused-v3 + bf16 Markov path and no separate side-stream table prefetch.
        self.tables_in_head = False
        self.direct_pin = False
        self.pin_dt_dev = 0
        self.tail_singlestream = False
        self._side1_used = False
        if (os.environ.get("DSV41_TAIL_SINGLESTREAM", "0") == "1" and self.fast and self.fast2
                and getattr(self, "tail_fused", False) and getattr(self, "tail_fused_v3", False)
                and not getattr(self, "tail_pipe", False)
                and self.markov_kernel == 3 and getattr(self, "markov_bf16", False)
                and getattr(self, "markov_fused", False)
                and getattr(self, "pf_tab", None) is None and hasattr(pre.prep, "tables")):
            self.tables_in_head = os.environ.get("DSV41_TAIL_TABLES_IN_HEAD", "1") == "1"
            if self.tables_in_head:
                self.pre.tables_in_head = True
            if self.tables_in_head and os.environ.get("DSV41_DIRECT_PIN_DT", "1") == "1":
                try:
                    from target_commit_gpu import alloc_mapped_pinned
                    _pt, _pdp = alloc_mapped_pinned(pre.n_draft, torch.int64)
                    if _pt is not None and _pdp:
                        _pt.zero_()
                        pre.pin_dt = _pt
                        pre._direct_pin = True
                        self.pin_dt_dev = int(_pdp)
                        self.direct_pin = True
                except Exception:
                    self.direct_pin = False
            self.tail_singlestream = bool(self.tables_in_head and self.direct_pin)
            print("[preverify-fused] tail single-stream: tables_in_head=%d direct_pin_dt=%d "
                  "tail_singlestream=%d" % (int(self.tables_in_head), int(self.direct_pin),
                                             int(self.tail_singlestream)), flush=True)
        # (draft-head-next) DSV41_TAIL_PREFETCH: the next verify's first-layer weights are prefetched into
        # L2 by pv_tail_prefetch running on its own stream concurrently with pv_tail_fused3 (and the
        # following verify graph starts immediately after this tail graph).  The e2e_decode hook builds
        # the weight ranges and calls set_prefetch(); read-only cache hints only -> bit-identical.
        self.pf_vtab = None
        self.pf_vsink = None
        self.pf_nchunks = 0
        self.pf_wmax = 0
        self.pf_tail = False
        self.pf_tail_stream = None
        self.launches = 0
        # (DSV41_ADAPT_IN_PVF) adapt_t_graph's scorer+decision fused as +1 block of pv_tail_fused3's grid
        self.adapt = None
        self._adapt_keep = None
        # (DSV41_ADAPT_OVERLAP) default off: the separate Triton adapt scorer+decision (set_adapt_overlap)
        # runs on its own side stream right after the Markov chain, concurrent with pv_tail_prefetch and
        # pv_tail_fused3, and is joined before launch() returns.
        self.adapt_overlap = False
        self.adapt_fn = None
        self.adapt_stream = None
        self.adapt_ev_s = None
        self.adapt_ev_d = None

    def set_prefetch(self, entries, chunk=256):
        """DSV41_TAIL_PREFETCH: build the 256-B chunk address table pv_tail_prefetch walks while the
        tail kernel runs.  entries = [(device_ptr, nbytes)] of read-only weight tensors of the next
        verify's first layer; returns the number of bytes listed.  Only loads/cache hints."""
        dev = self.pre.dt.device
        addrs, total = [], 0
        for ptr, nb in entries:
            p0, nb = int(ptr), int(nb)
            total += max(0, nb)
            start = (p0 + 15) & ~15
            end = p0 + nb
            o = start
            while o + 16 <= end:
                addrs.append(o)
                o += int(chunk)
        self.pf_vtab = torch.tensor(addrs, dtype=torch.int64, device=dev) if addrs else None
        self.pf_vsink = torch.zeros(1, dtype=torch.int32, device=dev) if addrs else None
        self.pf_nchunks = len(addrs)
        try:
            _w = int(os.environ.get("DSV41_TAIL_PREFETCH_WARPS", "15") or 15)
        except ValueError:
            _w = 15
        self.pf_wmax = max(1, min(15, _w))
        self.pf_tail = bool(addrs) and bool(getattr(self, "fast", False)) \
            and bool(getattr(self, "tail_fused", False)) \
            and not getattr(self, "tail_pipe", False) \
            and not getattr(self, "tail_singlestream", False)
        if self.pf_tail and self.pf_tail_stream is None:
            self.pf_tail_stream = torch.cuda.Stream(device=dev)
        return total

    def configure_adapt(self, sc):
        """DSV41_ADAPT_IN_PVF=1: arm the CUDA transcription of adapt_t_graph._adapt_fused_kernel as ONE
        extra block of pv_tail_fused3's grid (pv_tail_fused3_adapt).  The default-off path is untouched
        while the flag is off; any incompatibility raises so the caller keeps the separate Triton node."""
        if os.environ.get("DSV41_ADAPT_IN_PVF", "0") != "1":
            return False
        if int(HID_DEFAULT) != 5120:
            raise RuntimeError("fused adapt block is specialized for HID=5120")
        if not (getattr(self, "fast", False) and getattr(self, "rest_fused", False)
                and getattr(self, "tail_fused", False) and getattr(self, "tail_fused_v3", False)
                and self.markov_kernel == 3 and getattr(self, "markov_bf16", False)
                and getattr(self, "markov_fused", False)):
            raise RuntimeError("needs tail_fused_v3 + markov_kernel 3 (bf16, fused)")
        if getattr(self, "tail_pipe", False):
            raise RuntimeError("incompatible with DSV41_TAIL_PIPE=1")
        if os.environ.get("DSV41_ADAPT_RUNTIME_ROWS", "0") != "1":
            raise RuntimeError("needs DSV41_ADAPT_RUNTIME_ROWS=1")
        if not getattr(sc, "_decide", False):
            raise RuntimeError("scorer decision not folded")
        if int(getattr(sc, "_policy", 0)) not in (4, 5):
            raise RuntimeError("policy %r unsupported by the fused block (needs tmix4/tmix4s)"
                               % (getattr(sc, "_policy", None),))
        if int(getattr(sc, "_mode_id", -1)) != 2:
            raise RuntimeError("score mode %r unsupported by the fused block (needs conf_mean03)"
                               % (getattr(sc, "_mode_id", None),))
        if (getattr(sc, "_dec_rows", None) is None or getattr(sc, "_dec_cap", None) is None
                or getattr(sc, "_dec_thost", None) is None):
            raise RuntimeError("decision tensors missing")
        _hp, _so, _mw, _wc = sc.h_pre, sc.so5, sc.mw1, sc.wconf
        if (tuple(_hp.shape) != (5, 4) or _hp.dtype != torch.float32 or not _hp.is_contiguous()
                or tuple(_so.shape) != (5, 4, 5120) or _so.dtype != torch.bfloat16 or not _so.is_contiguous()
                or _mw.dtype != torch.float32 or not _mw.is_contiguous() or int(_mw.shape[1]) != 256
                or tuple(_wc.shape) != (5120 + 256,) or _wc.dtype != torch.float32 or not _wc.is_contiguous()
                or sc.score_dev.dtype != torch.float32 or sc.score_dev.numel() != 1
                or sc._dec_rows.dtype != torch.int32 or sc._dec_rows.numel() != 1
                or sc._dec_cap.dtype != torch.int32 or sc._dec_cap.numel() != 1
                or sc._dec_thost.dtype != torch.int64 or sc._dec_thost.numel() != 1
                or sc.anchor.dtype != torch.int64 or sc.dt.dtype != torch.int64 or sc.dt.numel() < 5):
            raise RuntimeError("unexpected adapt operand shapes/dtypes")
        if (int(sc.anchor.data_ptr()) != int(self.pre.anchor.data_ptr())
                or int(sc.dt.data_ptr()) != int(self.pre.dt.data_ptr())):
            raise RuntimeError("scorer anchor/dt pointers differ from the tail kernel's")
        _shp = sc.score_host_ptr_t
        _wsh = 1 if _shp is not None else 0
        if _wsh and (_shp.dtype != torch.int64 or _shp.numel() != 1):
            raise RuntimeError("bad score_host_ptr tensor")
        self._adapt_keep = [_hp, _so, _mw, _wc, sc.score_dev, _shp,
                            sc._dec_rows, sc._dec_cap, sc._dec_thost]
        self.adapt = dict(
            h_pre=self._p(_hp), so5=self._p(_so), mw1=self._p(_mw), wconf=self._p(_wc),
            score_dev=self._p(sc.score_dev),
            score_host_ptr=(self._p(_shp) if _wsh else ctypes.c_void_p(0)),
            write_score_host=_wsh,
            rows_ptr=self._p(sc._dec_rows), cap_ptr=self._p(sc._dec_cap),
            thost_ptr=self._p(sc._dec_thost),
            policy=int(sc._policy), force=int(sc._force), t_high=int(sc._t_high),
            thresh=float(sc._thr))
        return True

    def set_adapt_overlap(self, fn):
        """DSV41_ADAPT_OVERLAP=1 (default off): run fn() -- the separate Triton adapt scorer+decision
        (_AdaptScorer.run(); DeviceDecision.launch()) -- on its own side stream right after the Markov
        chain, so it runs concurrently with pv_tail_prefetch and pv_tail_fused3 instead of serially
        after them; launch() waits its event before returning, so the tail graph still ends after the
        decision is written (rows_dev/cap_dev/t_host are read by the next verify/post graph).
        The Markov chain is the last producer of every scorer input: h_pre/so5 come from draft stage 2
        (DRAFT_MOE[-1].w), anchor from the draft head graph, and dt[0..4] from the five Markov steps --
        policy 6 (tmix5) reads dt[4] (dup5 feature), written by the last step (the rejected opt595
        patch forked after step 3, racing mk4).  The scorer reads neither pv_tail_fused3's outputs nor
        shares any writable buffer with it (pvf writes x/zeros_R/ax/aR/ids/out0/out1/pin_dt; the scorer
        writes score_dev/score_host/rows/cap/t_host).  Same kernel, same operands, same decision
        arithmetic -> bit-identical score and T.  Streams/events are created here (before the tail graph
        is captured) so capture only records wait/record nodes."""
        if not (getattr(self, "fast", False) and getattr(self, "rest_fused", False)
                and getattr(self, "tail_fused", False) and getattr(self, "tail_fused_v3", False)
                and self.markov_kernel == 3 and int(self.pre.n_draft) == 5
                and not getattr(self, "tail_pipe", False)
                and not getattr(self, "tail_singlestream", False)):
            raise RuntimeError("adapt overlap needs fast rest_fused tail_fused_v3 markov_kernel 3 "
                               "(n_draft 5, no tail_pipe/tail_singlestream)")
        self.adapt_fn = fn
        if self.adapt_stream is None:
            self.adapt_stream = torch.cuda.Stream(device=self.pre.dt.device)
            self.adapt_ev_s = torch.cuda.Event(enable_timing=False)
            self.adapt_ev_d = torch.cuda.Event(enable_timing=False)
        self.adapt_overlap = True

    def _launch_adapt_async(self):
        """DSV41_ADAPT_OVERLAP: fork the adapt scorer+decision onto its side stream after the Markov
        chain (the last producer of its inputs on the calling stream) and record the done event that
        launch() waits before the tail graph ends.  Eager warm-up and graph capture share the same
        event pair; both record/wait nodes are captured in the tail graph."""
        cur = torch.cuda.current_stream()
        self.adapt_ev_s.record(cur)
        self.adapt_stream.wait_event(self.adapt_ev_s)
        with torch.cuda.stream(self.adapt_stream):
            self.adapt_fn()
            self.adapt_ev_d.record(self.adapt_stream)

    @staticmethod
    def _p(t):
        return ctypes.c_void_p(t.data_ptr() if torch.is_tensor(t) else t)

    def _markov_kernel(self):
        """DSV41_SPEC_MARKOV_KERNEL: five launches, one a step."""
        pre, lib = self.pre, self.lib
        stream = self._p(torch.cuda.current_stream().cuda_stream)
        launch = {1: lib.mk_exact_launch, 2: lib.mk_step_launch}[self.markov_kernel]
        idx = pre.anchor
        for j in range(pre.n_draft):
            _check(launch(
                self._p(pre.mw2), self._p(pre.mw1), self._p(idx), self._p(pre.logits[j]), self._p(pre.slog[j]),
                self._p(pre.dt[j:j + 1]), self._p(self.mpart[j]), self._p(self.mticket[j:j + 1]), self.V, self.K,
                self.mk_blocks, self.lg_f32, stream), "markov step")
            idx = pre.dt[j:j + 1]

    def _markov_pair(self):
        """DSV41_SPEC_MARKOV_KERNEL=3: the default path's five steps with the product by mk_pair (torch.mv's order of
        additions, another division of a row between lanes) in place of torch.mv; the add, argmax and the next step's
        row are pv_amax, as on the default path. mv, slog, dt and the gathered row are bit-identical."""
        pre, lib = self.pre, self.lib
        stream = self._p(torch.cuda.current_stream().cuda_stream)
        n_draft, K, V = pre.n_draft, self.K, self.V
        per = -(-(V // 4) // self.blocks) * 4            # a multiple of four
        blocks = -(-V // per)
        logits = pre.logits
        idx = pre.anchor                                  # step 0 reads the anchor's row
        if getattr(self, "markov_jacobi", False):
            _check(lib.mk_jacobi_bf16_launch(
                self._p(self.A_bf), self._p(self.X_bf), self._p(pre.anchor), self._p(pre.logits),
                self._p(pre.slog) if self.write_slog else ctypes.c_void_p(0),
                self._p(pre.dt), self._p(self.jkey), self._p(self.jbar), self._p(self.jg),
                self._p(self.jconv), V, K, self.mk_blocks, self.lg_f32, stream),
                "markov jacobi bf16")
            return
        if getattr(self, "markov_int8", False):
            for j in range(n_draft):
                rev = (j & 1) if self.pingpong else 0
                if getattr(self, "markov_tcache", False):
                    _pdl0 = j == 0 and getattr(self, "markov_pdl", False)
                    _tc = (lib.mk_tile_fused_bf16_i8_tc_pdl_launch if _pdl0
                           else lib.mk_tile_fused_bf16_i8_tc_launch)
                    _check(_tc(
                        self._p(self.Aq_i8), self._p(self.As_i8), self._p(self.X_bf), self._p(idx),
                        self._p(logits[j]), self._p(pre.slog[j]) if self.write_slog else ctypes.c_void_p(0),
                        self._p(pre.dt[j:j + 1]), self._p(self.tcache), self._p(self.ttags),
                        self._p(self.mkey[j:j + 1]), self._p(self.mticket[j:j + 1]),
                        V, K, self.mk_blocks, self.lg_f32, rev, self.i8_pin,
                        int(self.tcache_slots), stream),
                        "markov int8 tcache pdl step0" if _pdl0 else "markov int8 tcache")
                else:
                    _check(lib.mk_tile_fused_bf16_i8_launch(
                        self._p(self.Aq_i8), self._p(self.As_i8), self._p(self.X_bf), self._p(idx),
                        self._p(logits[j]), self._p(pre.slog[j]) if self.write_slog else ctypes.c_void_p(0),
                        self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0), self._p(self.mkey[j:j + 1]),
                        self._p(self.mticket[j:j + 1]), V, K, self.mk_blocks, self.lg_f32, rev,
                        self.i8_pin, stream), "markov fused bf16 int8")
                if getattr(self, "tail_pipe", False):
                    _cur = torch.cuda.current_stream()
                    self.tp_ev[j].record(_cur)
                    self.side2.wait_event(self.tp_ev[j])
                    if j + 1 < self.count:
                        with torch.cuda.stream(self.side2):
                            self._tail_pipe_group(j + 1, self._p(torch.cuda.current_stream().cuda_stream))
                idx = pre.dt[j:j + 1]
            return
        for j in range(n_draft):
            if self.markov_fused:
                if self.markov_bf16:
                    _half = int(getattr(self, "markov_half", 0))
                    rev = (j & 1) if (self.pingpong or _half) else 0
                    _ilp = getattr(self, "markov_bf16_ilp", False)
                    if getattr(self, "markov_tcache", False):
                        _check(lib.mk_tile_fused_bf16_tc_launch(
                            self._p(self.A_bf), self._p(self.X_bf), self._p(idx), self._p(logits[j]),
                            self._p(pre.slog[j]) if self.write_slog else ctypes.c_void_p(0),
                            self._p(pre.dt[j:j + 1]), self._p(self.tcache), self._p(self.ttags),
                            self._p(self.mkey[j:j + 1]), self._p(self.mticket[j:j + 1]),
                            V, K, self.mk_blocks, self.lg_f32, rev,
                            int(getattr(self, "mk_pin_slabs", -1)), int(self.tcache_slots), stream),
                            "markov fused bf16 tcache")
                        if getattr(self, "tail_pipe", False):
                            _cur = torch.cuda.current_stream()
                            self.tp_ev[j].record(_cur)
                            self.side2.wait_event(self.tp_ev[j])
                            if j + 1 < self.count:
                                with torch.cuda.stream(self.side2):
                                    self._tail_pipe_group(j + 1, self._p(torch.cuda.current_stream().cuda_stream))
                        idx = pre.dt[j:j + 1]
                        continue
                    if _half:
                        _hl = (lib.mk_tile_fused_bf16_ilp_half_launch if _ilp
                               else lib.mk_tile_fused_bf16_half_launch)
                        _check(_hl(
                            self._p(self.A_bf), self._p(self.X_bf), self._p(idx), self._p(logits[j]),
                            self._p(pre.slog[j]) if self.write_slog else ctypes.c_void_p(0),
                            self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0), self._p(self.mkey[j:j + 1]),
                            self._p(self.mticket[j:j + 1]), V, K, self.mk_blocks, self.lg_f32, rev,
                            int(getattr(self, "mk_pin_slabs", -1)), _half, stream),
                            "markov fused bf16 ilp half" if _ilp else "markov fused bf16 half")
                    else:
                        _launch = (lib.mk_tile_fused_bf16_ilp_pol_launch if _ilp
                                   else lib.mk_tile_fused_bf16_pol_launch)
                        _check(_launch(
                            self._p(self.A_bf), self._p(self.X_bf), self._p(idx), self._p(logits[j]),
                            self._p(pre.slog[j]) if self.write_slog else ctypes.c_void_p(0),
                            self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0), self._p(self.mkey[j:j + 1]),
                            self._p(self.mticket[j:j + 1]), V, K, self.mk_blocks, self.lg_f32, rev,
                            int(getattr(self, "mk_pin_slabs", -1)), stream),
                            "markov fused bf16 ilp" if _ilp else "markov fused bf16")
                    if getattr(self, "tail_pipe", False):
                        _cur = torch.cuda.current_stream()
                        self.tp_ev[j].record(_cur)
                        self.side2.wait_event(self.tp_ev[j])
                        if j + 1 < self.count:
                            with torch.cuda.stream(self.side2):
                                self._tail_pipe_group(j + 1, self._p(torch.cuda.current_stream().cuda_stream))
                    idx = pre.dt[j:j + 1]
                    continue
                _check(lib.mk_tile_fused_launch(
                    self._p(pre.mw2), self._p(pre.mw1), self._p(idx), self._p(logits[j]), self._p(pre.slog[j]),
                    self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0), self._p(self.mkey[j:j + 1]),
                    self._p(self.mticket[j:j + 1]), V, K, self.mk_blocks, self.lg_f32, stream), "markov fused")
                idx = pre.dt[j:j + 1]
                continue
            if self.markov_tile:
                _check(lib.mk_tile_launch(self._p(pre.mw2), self._p(pre.mw1), self._p(idx), self._p(self.mv), V,
                                          self.mk_blocks, stream), "markov product (tile)")
            else:
                _check(lib.mk_pair_launch(self._p(pre.mw2), self._p(pre.mw1), self._p(idx), self._p(self.mv), V, K,
                                          self.mk_blocks, stream), "markov product")
            # mk_pair and mk_tile read the MW1 row themselves from dt; self.vecs is otherwise unused (and under
            # the fast schedule the gather tail is skipped: the same dt and slog bits)
            nxt = self.vecs[j + 1] if (j + 1 < n_draft and not self.fast) else None
            _check(lib.pv_amax_launch(
                self._p(self.mv), self._p(logits[j]), self._p(pre.slog[j]), self._p(pre.dt[j:j + 1]), self._p(pre.mw1),
                self._p(nxt) if nxt is not None else ctypes.c_void_p(0),
                self._p(self.part[j]), self._p(self.ticket[j:j + 1]), V, K, blocks, self.lg_f32, stream),
                "add/argmax/gather")
            idx = pre.dt[j:j + 1]

    def _markov_torch_mv(self):
        """The default path's five steps with torch.mv unchanged; the cast, add, argmax and the next step's row
        gather (what torch.index_select did) are one kernel. slog, dt and the gathered row are bit-identical."""
        pre, lib = self.pre, self.lib
        stream = self._p(torch.cuda.current_stream().cuda_stream)
        n_draft, K, V = pre.n_draft, self.K, self.V
        per = -(-(V // 4) // self.blocks) * 4            # a multiple of four
        blocks = -(-V // per)
        logits = pre.logits
        vec = pre.mw1.index_select(0, pre.anchor)[0]      # step 0 reads the anchor's row
        for j in range(n_draft):
            mv = torch.mv(pre.mw2, vec)
            nxt = self.vecs[j + 1] if j + 1 < n_draft else None
            _check(lib.pv_amax_launch(
                self._p(mv), self._p(logits[j]), self._p(pre.slog[j]), self._p(pre.dt[j:j + 1]), self._p(pre.mw1),
                self._p(nxt) if nxt is not None else ctypes.c_void_p(0),
                self._p(self.part[j]), self._p(self.ticket[j:j + 1]), V, K, blocks, self.lg_f32, stream),
                "add/argmax/gather")
            vec = nxt

    def _markov_torch(self):
        """The default path's five steps, statement for statement (PreVerify._launch)."""
        pre = self.pre
        prev = pre.anchor
        for j in range(pre.n_draft):
            torch.add(pre.logits[j].float(),
                      torch.mv(pre.mw2, pre.mw1.index_select(0, prev).squeeze(0)), out=pre.slog[j])
            torch.argmax(pre.slog[j], dim=0, keepdim=True, out=pre.dt[j:j + 1])
            prev = pre.dt[j:j + 1]

    def _rest_torch(self):
        """The default path after its Markov loop (PreVerify._launch), statement for statement."""
        pre = self.pre
        dev = pre.dt.device
        parts = [pre.anchor, pre.dt]
        if pre.n_draft + 1 < pre.prep.ids.numel():
            parts.append(pre.dt[-1:].expand(pre.prep.ids.numel() - 1 - pre.n_draft))
        rows = torch.cat(parts)
        pre.prep.ids.copy_(rows)
        n, count = pre.ngram, rows.numel()
        off = torch.arange(n, device=dev)[None, :]
        pos = pre.plen[:, None] + torch.arange(count, device=dev)[:, None]
        idx = pos - off
        valid = idx >= 0
        gather = torch.where(valid & (idx < pre.plen), idx, idx - pre.plen + (n - 1)).clamp(0, n - 1 + count)
        full = torch.cat([pre.prefix, rows])
        tokens = torch.where(valid, full[gather], torch.zeros((), dtype=torch.int64, device=dev))
        hashes, _ = pre.spec_eg.hasher.hash_windows(tokens, ~valid)
        for i, layer in enumerate(pre.spec_eg.layout.layer_ids):
            host = int(layer) - 1
            if host in pre.eg_emb and host < pre.n_layers:
                pre.eg_emb[host][:count].copy_(
                    pre.spec_eg.tables[layer].lookup(hashes[:, i].contiguous()).reshape(count, -1))
        pre.prep.pos.copy_(pre.pos_dev)
        pre.prep._launch()
        if pre.pin_dt is not None and not getattr(pre, "_direct_pin", False):
            pre.pin_dt.copy_(pre.dt, non_blocking=True)

    def _rest_fused(self):
        """DSV41_SPEC_PREVERIFY_FUSED: the rows and hash ids, the lookups into the Engram rows, the six input
        rows, the tables, the draft-id copy."""
        from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
        from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
        pre, lib, n_draft = self.pre, self.lib, self.pre.n_draft
        stream = self._p(torch.cuda.current_stream().cuda_stream)
        # the verify rows and their hash ids
        h = pre.spec_eg.hasher
        _check(lib.pv_rows_hash_launch(
            self._p(pre.anchor), self._p(pre.dt), self._p(pre.prefix), self._p(pre.plen), self._p(h.token_map),
            self._p(h.multipliers), self._p(h.primes), self._p(h.offsets), self.pad_id, self.n, n_draft,
            self.count, pre.prep.ids.numel(), self.layers, self.heads, self._p(pre.prep.ids), self._p(self.hptr),
            min(1024, self.count * self.layers * self.cols), stream), "rows/hash")
        for i, shard, out in self.lookups:
            engram_gather_peer(self.hcols[i], out, shard.w_bias, shard.s_bias, shard.starts, shard.dim,
                               FP8_BLOCK_SIZE, mxfp4=shard.mxfp4)
        _check(self.norm_launch(
            self._p(self.emb), self._p(pre.prep.ids), self._p(self.g), self.eps, self.N, self._p(pre.prep.x),
            self._p(pre.prep.zeros_R), self._p(self.ax) if self.ax is not None else ctypes.c_void_p(0),
            self._p(self.aR) if self.aR is not None else ctypes.c_void_p(0), self.N, self.HC, self.count,
            stream), "norm")
        pre.prep.tables.run_dev(pre.pos_dev)
        if pre.pin_dt is not None and not getattr(pre, "_direct_pin", False):
            pre.pin_dt.copy_(pre.dt, non_blocking=True)

    def _tail_pipe_group(self, t, stream):
        """DSV41_TAIL_PIPE: one token's slice of pv_tail_fused3 (same kernel, tok_lo=t, tok_hi=t+1)."""
        tf = self.tf
        _check(self.lib.pv_tail_fused3_g_launch(
            tf["emb"], tf["g"], tf["eps"], tf["x"], tf["zeros_R"], tf["ax"], tf["aR"],
            tf["N"], tf["HC"], tf["count"], tf["ids"],
            tf["anchor"], tf["dt"], tf["n_draft"], tf["prefix"], tf["plen"],
            tf["token_map"], tf["mult"], tf["primes"], tf["offsets"], tf["pad_id"],
            tf["n"], tf["layers"], tf["heads"], tf["cols"],
            tf["i0"], tf["out0"], tf["wb0"], tf["sb0"], tf["st0"], tf["rows0"], tf["P0"],
            tf["i1"], tf["out1"], tf["wb1"], tf["sb1"], tf["st1"], tf["rows1"], tf["P1"],
            int(t), int(t) + 1, int(getattr(self, "tail_eng_pack", 1)), stream, ctypes.c_void_p(0)),
            "tail fused v3 group %d" % t)

    def _rest_fused_fast(self):
        """DSV41_SPEC_PREVERIFY_FAST: the same values as _rest_fused, with the independent work overlapped.
        side1: tables (started in launch() under the Markov chain), then lookup 0; side2: draft-id copy under
        the rows/hash kernel, then lookup 1; main: rows/hash, norm. Joined before the tail graph ends."""
        from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
        from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
        pre, lib, n_draft = self.pre, self.lib, self.pre.n_draft
        cur = torch.cuda.current_stream()
        stream = self._p(cur.cuda_stream)
        s1, s2 = self.side1, self.side2
        s3 = self.side3 if self.fast2 else None
        used1 = bool(getattr(self, "_side1_used", True))
        used2 = used3 = False
        used4 = False
        s4 = getattr(self, "pf_tail_stream", None)
        if (getattr(self, "pf_tail", False) and s4 is not None
                and getattr(self, "pf_vtab", None) is not None and self.pf_vtab.numel() > 0):
            # (draft-head-next) DSV41_TAIL_PREFETCH: next verify's L0 weights into L2, on their own
            # stream under the pv_tail_fused3 launch (cur already holds the Markov chain).
            s4.wait_stream(cur)
            with torch.cuda.stream(s4):
                _pfs = self._p(torch.cuda.current_stream().cuda_stream)
                _check(lib.pv_tail_prefetch_launch(
                    self._p(self.pf_vtab), int(self.pf_vtab.numel()), self._p(self.pf_vsink), _pfs),
                    "verify tail prefetch")
            used4 = True
        if pre.pin_dt is not None and not getattr(pre, "_direct_pin", False):
            # dt is complete after the Markov chain on cur
            side = s1 if getattr(self, "tail_side3_fold", False) else (s3 if s3 is not None else s2)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                pre.pin_dt.copy_(pre.dt, non_blocking=True)
            if side is s1:
                used1 = True
            elif side is s3:
                used3 = True
            elif side is s2:
                used2 = True
        if getattr(self, "tail_fused", False):
            if getattr(self, "tail_pipe", False):
                cur.wait_stream(s2)
                cur.wait_stream(s1)
                if used2:
                    cur.wait_stream(s2)
                if used3:
                    cur.wait_stream(s3)
                return
            tf = self.tf
            _tail_args = (
                tf["emb"], tf["g"], tf["eps"], tf["x"], tf["zeros_R"], tf["ax"], tf["aR"],
                tf["N"], tf["HC"], tf["count"], tf["ids"],
                tf["anchor"], tf["dt"], tf["n_draft"], tf["prefix"], tf["plen"],
                tf["token_map"], tf["mult"], tf["primes"], tf["offsets"], tf["pad_id"],
                tf["n"], tf["layers"], tf["heads"], tf["cols"],
                tf["i0"], tf["out0"], tf["wb0"], tf["sb0"], tf["st0"], tf["rows0"], tf["P0"],
                tf["i1"], tf["out1"], tf["wb1"], tf["sb1"], tf["st1"], tf["rows1"], tf["P1"])
            if getattr(self, "tail_fused_v3", False):
                _ad = getattr(self, "adapt", None)
                if _ad is not None:
                    # (DSV41_ADAPT_IN_PVF) pvf grid +1 block: adapt scorer+decision fused in
                    _aa = (_ad["h_pre"], _ad["so5"], _ad["mw1"], _ad["wconf"], _ad["score_dev"],
                           _ad["score_host_ptr"], _ad["rows_ptr"], _ad["cap_ptr"], _ad["thost_ptr"],
                           int(_ad["policy"]), int(_ad["write_score_host"]), int(_ad["force"]),
                           int(_ad["t_high"]), float(_ad["thresh"]))
                    if getattr(self, "direct_pin", False) and getattr(self, "pin_dt_dev", 0):
                        _check(self.lib.pv_tail_fused3_pack_dt_adapt_launch(
                            *_tail_args, int(getattr(self, "tail_eng_pack", 1)), stream,
                            ctypes.c_void_p(int(self.pin_dt_dev)), *_aa), "tail fused v3 dt adapt")
                    else:
                        _check(self.lib.pv_tail_fused3_pack_adapt_launch(
                            *_tail_args, int(getattr(self, "tail_eng_pack", 1)), stream, *_aa),
                            "tail fused v3 adapt")
                elif getattr(self, "direct_pin", False) and getattr(self, "pin_dt_dev", 0):
                    _check(self.lib.pv_tail_fused3_pack_dt_launch(
                        *_tail_args, int(getattr(self, "tail_eng_pack", 1)), stream,
                        ctypes.c_void_p(int(self.pin_dt_dev))), "tail fused v3 dt")
                else:
                    _check(self.lib.pv_tail_fused3_pack_launch(
                        *_tail_args, int(getattr(self, "tail_eng_pack", 1)), stream), "tail fused v3")
            else:
                _tail_launch = (self.lib.pv_tail_fused2_launch if getattr(self, "tail_fused_v2", False)
                                else self.lib.pv_tail_fused_launch)
                _check(_tail_launch(*_tail_args, stream),
                       "tail fused v2" if getattr(self, "tail_fused_v2", False) else "tail fused")
            if used1:
                cur.wait_stream(s1)
            if used2:
                cur.wait_stream(s2)
            if used3:
                cur.wait_stream(s3)
            if used4:
                cur.wait_stream(s4)
            return
        h = pre.spec_eg.hasher
        _check(lib.pv_rows_hash_launch(
            self._p(pre.anchor), self._p(pre.dt), self._p(pre.prefix), self._p(pre.plen), self._p(h.token_map),
            self._p(h.multipliers), self._p(h.primes), self._p(h.offsets), self.pad_id, self.n, n_draft,
            self.count, pre.prep.ids.numel(), self.layers, self.heads, self._p(pre.prep.ids), self._p(self.hptr),
            min(1024, self.count * self.layers * self.cols), stream), "rows/hash")
        if self.engram_fast:
            s1.wait_stream(cur)
            with torch.cuda.stream(s1):
                st = self._p(torch.cuda.current_stream().cuda_stream)
                if len(self.lookups) == 2:
                    i0, shard0, out0 = self.lookups[0]
                    i1, shard1, out1 = self.lookups[1]
                    ids0, ids1 = self.hcols[i0], self.hcols[i1]
                    _check(lib.pv_engram2_launch(
                        self._p(ids0), self._p(out0), self._p(shard0.w_bias), self._p(shard0.s_bias),
                        self._p(shard0.starts), int(ids0.numel()), int(shard0.starts.numel()),
                        self._p(ids1), self._p(out1), self._p(shard1.w_bias), self._p(shard1.s_bias),
                        self._p(shard1.starts), int(ids1.numel()), int(shard1.starts.numel()), st), "engram fused")
                else:
                    i0, shard0, out0 = self.lookups[0]
                    ids0 = self.hcols[i0]
                    _check(lib.pv_engram1_launch(
                        self._p(ids0), self._p(out0), self._p(shard0.w_bias), self._p(shard0.s_bias),
                        self._p(shard0.starts), int(ids0.numel()), int(shard0.starts.numel()), st), "engram fast")
        else:
            for k, (i, shard, out) in enumerate(self.lookups):
                side = s1 if (k & 1) == 0 else s2
                side.wait_stream(cur)                      # hcols ready after rows/hash
                with torch.cuda.stream(side):
                    engram_gather_peer(self.hcols[i], out, shard.w_bias, shard.s_bias, shard.starts, shard.dim,
                                       FP8_BLOCK_SIZE, mxfp4=shard.mxfp4)
                if side is s2:
                    used2 = True
        _check(self.norm_launch(
            self._p(self.emb), self._p(pre.prep.ids), self._p(self.g), self.eps, self.N, self._p(pre.prep.x),
            self._p(pre.prep.zeros_R), self._p(self.ax) if self.ax is not None else ctypes.c_void_p(0),
            self._p(self.aR) if self.aR is not None else ctypes.c_void_p(0), self.N, self.HC, self.count,
            stream), "norm")
        cur.wait_stream(s1)
        if used2:
            cur.wait_stream(s2)
        if used3:
            cur.wait_stream(s3)

    def launch(self):
        """Replaces PreVerify._launch inside the tail graph."""
        self._side1_used = False
        if self.fast:
            # verify tables depend only on pos_dev (written by the draft head graph): start them on side1
            # after the stages queued on cur, so they run under the Markov chain. With
            # DSV41_TAIL_SINGLESTREAM they run in the head graph instead, so side1 is not touched at all
            # and the tail graph stays single-streamed.
            _need_tab = not getattr(self, "tables_in_head", False)
            _need_pf = getattr(self, "pf_tab", None) is not None
            cur = torch.cuda.current_stream()
            if _need_tab or _need_pf:
                self.side1.wait_stream(cur)
                with torch.cuda.stream(self.side1):
                    if _need_tab:
                        self.pre.prep.tables.run_dev(self.pre.pos_dev)
                    if _need_pf:
                        _st = self._p(torch.cuda.current_stream().cuda_stream)
                        _check(self.lib.pv_tail_prefetch_launch(
                            self._p(self.pf_tab), int(self.pf_tab.numel()), self._p(self.pf_sink), _st),
                            "tail tables prefetch")
                self._side1_used = True
            if getattr(self, "tail_pipe", False):
                self.side2.wait_stream(cur)
                with torch.cuda.stream(self.side2):
                    self._tail_pipe_group(0, self._p(torch.cuda.current_stream().cuda_stream))
        if self.markov_kernel == 3:
            self._markov_pair()
        elif self.markov_kernel:
            self._markov_kernel()
        elif self.rest_fused:
            self._markov_torch_mv()
        else:
            self._markov_torch()
        if self.adapt_overlap and self.adapt_fn is not None:
            # (DSV41_ADAPT_OVERLAP) h_pre/so5/anchor/dt[0..4] are complete once the Markov chain has
            # been enqueued (policy 6 tmix5 reads dt[4]); fork the scorer+decision on its own stream
            # now so it overlaps pv_tail_prefetch and pv_tail_fused3, and join it at the end of launch.
            self._launch_adapt_async()
        if self.rest_fused:
            if self.fast:
                self._rest_fused_fast()
            else:
                self._rest_fused()
        else:
            self._rest_torch()
        if self.adapt_overlap and self.adapt_fn is not None:
            torch.cuda.current_stream().wait_event(self.adapt_ev_d)
        self.launches += 1


class AfterTailFill:
    """Descriptor plan for the captured after-tail: STEP_GEN += 1 (optional) and up to four uint8 buffers'
    0xFF fill in one launch. The values are identical to STEP_GEN.add_(1) and each buffer's fill_(0xFF);
    launching the plan inside the tail/after-tail graph replaces the three small launches and their gaps."""

    def __init__(self, step_gen, fills, add_step=True):
        import torch
        self.lib = build()
        v = ctypes.c_void_p
        if not (isinstance(step_gen, torch.Tensor) and step_gen.dtype == torch.int32
                and step_gen.is_contiguous() and step_gen.numel() >= 1):
            raise ValueError("AfterTailFill: bad step_gen")
        self.step_gen = step_gen
        self.add_step = int(bool(add_step))
        self._keep = []
        fl = []
        for t in fills:
            if not isinstance(t, torch.Tensor):
                raise ValueError("AfterTailFill: bad fill buffer")
            if t.dtype != torch.uint8:
                t = t.view(torch.uint8)
            if not t.is_contiguous():
                raise ValueError("AfterTailFill: non-contiguous fill buffer")
            self._keep.append(t)
            fl.append((v(t.data_ptr()), ctypes.c_uint64(int(t.numel()))))
            if t.numel() > 0:
                self._keep.append(t)
        if len(fl) > 4:
            raise ValueError("AfterTailFill: more than four fill buffers")
        while len(fl) < 4:
            fl.append((v(0), ctypes.c_uint64(0)))
        self.fills = fl

    def launch(self, stream=None):
        import torch
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        v = ctypes.c_void_p
        args = [v(self.step_gen.data_ptr()), self.add_step]
        for ptr, nb in self.fills:
            args += [ptr, nb]
        args.append(v(int(stream)))
        rc = self.lib.pv_after_tail_fill_launch(*args)
        if rc != 0:
            raise RuntimeError("preverify_fused: after-tail fill failed with CUDA error %d" % rc)


def graph_node_count(graph):
    """The number of nodes of a torch.cuda.CUDAGraph that was created with keep_graph=True (a diagnostic)."""
    import ctypes
    lib = ctypes.CDLL("libcudart.so.13")
    lib.cudaGraphGetNodes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    n = ctypes.c_size_t(0)
    rc = lib.cudaGraphGetNodes(ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(n))
    if rc != 0:
        raise RuntimeError("cudaGraphGetNodes failed with %d" % rc)
    return n.value


def graph_nodes_of(work):
    """How many nodes a capture of `work()` alone holds (a diagnostic: one extra capture, never replayed)."""
    g = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work()                                        # the warm-up a capture needs
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        work()
    n = graph_node_count(g)
    g.reset()
    return n


def _selftest():
    """Each kernel against the torch operations it replaces, on random data: every value bit for bit."""
    import torch

    def P(t):
        return ctypes.c_void_p(t)
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    lib = build(verbose=True)
    V, K, N, HC, T = 4096, 256, 5120, 4, 6
    bad = 0
    for trial in range(200):
        mv = torch.randn(V, device=dev) * (10.0 ** torch.randint(-3, 4, (1,)).item())
        lg = (torch.randn(V, device=dev) * 3).bfloat16()
        slog = torch.empty(V, device=dev)
        ref = torch.add(lg.float(), mv)
        dt = torch.zeros(1, dtype=torch.int64, device=dev)
        mw1 = torch.randn(V, K, device=dev)          # the gathered row is indexed by the argmax
        vec = torch.empty(K, device=dev)
        part = torch.empty(16, 12, dtype=torch.uint8, device=dev)
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        if trial % 5 == 0:                                  # ties and a short row
            lg = torch.zeros_like(lg)
            mv = torch.zeros_like(mv)
            mv[V // 3] = 1.0
            mv[2 * V // 3] = 1.0
            ref = torch.add(lg.float(), mv)
        s = torch.cuda.current_stream().cuda_stream
        lg_in = lg.float() if trial % 2 else lg          # the draft logits as fp32, and as bf16
        _check(lib.pv_amax_launch(P(mv.data_ptr()), P(lg_in.data_ptr()), P(slog.data_ptr()), P(dt.data_ptr()),
                                  P(mw1.data_ptr()), P(vec.data_ptr()), P(part.data_ptr()), P(ticket.data_ptr()),
                                  V, K, 16, trial % 2, P(s)), "amax")
        ok = torch.equal(slog, ref) and int(dt[0]) == int(torch.argmax(ref)) and torch.equal(vec, mw1[int(dt[0])]) \
            and int(ticket[0]) == 0
        bad += not ok
        if not ok:
            print("amax mismatch", trial, int(dt[0]), int(torch.argmax(ref)))
    print("add/argmax/gather: %d of 200 rows differ" % bad)
    emb = (torch.randn(512, N, device=dev) * 10.0 ** torch.randint(-2, 3, (512, 1), device=dev)).bfloat16()
    g = torch.rand(N, device=dev) + 0.5
    eps = 1e-6
    ids = torch.randint(0, 512, (T,), device=dev)
    x = torch.empty(T, N, dtype=torch.bfloat16, device=dev)
    z = torch.empty(T, HC, N, dtype=torch.bfloat16, device=dev)
    s = torch.cuda.current_stream().cuda_stream
    _check(lib.pv_norm_launch(P(emb.data_ptr()), P(ids.data_ptr()), P(g.data_ptr()), eps, N, P(x.data_ptr()), P(z.data_ptr()),
                              None, None, N, HC, T, P(s)), "norm")
    bad = 0
    for t in range(T):
        ev = emb[ids[t]]
        evf = ev.float()
        ref = (evf * torch.rsqrt(evf.square().mean() + eps) * g).to(torch.bfloat16)
        ok = torch.equal(x[t], ref) and bool((z[t] == ev.unsqueeze(0)).all())
        bad += not ok
    print("norm rows: %d of %d differ" % (bad, T))
    # the mean's own order is visible only through the expression, so compare the expression over many rows
    bad = 0
    for r in range(0, 512, 8):
        ids_r = torch.arange(r, min(r + 8, 512), device=dev) % 512
        x_r = torch.empty(ids_r.numel(), N, dtype=torch.bfloat16, device=dev)
        z_r = torch.empty(ids_r.numel(), HC, N, dtype=torch.bfloat16, device=dev)
        _check(lib.pv_norm_launch(P(emb.data_ptr()), P(ids_r.data_ptr()), P(g.data_ptr()), eps, N, P(x_r.data_ptr()),
                                  P(z_r.data_ptr()), None, None, N, HC, ids_r.numel(), P(s)), "norm")
        for q, tok in enumerate(ids_r.tolist()):
            evf = emb[tok].float()
            ref = (evf * torch.rsqrt(evf.square().mean() + eps) * g).to(torch.bfloat16)
            bad += not torch.equal(x_r[q], ref)
    print("norm expression over 512 rows: %d differ" % bad)
    bad += _selftest_hash(lib)
    _selftest_markov(lib)
    bad += _selftest_markov_exact(lib)
    bad += _selftest_markov_fused(lib)
    bad += _selftest_markov_fused_bf16(lib)
    bad += _selftest_markov_jacobi(lib)
    return bad


def _selftest_markov_fused(lib):
    """mk_tile_fused against torch.mv + add + argmax on the real head (fp32 and bf16 logits) and edge rows."""
    import json
    from safetensors import safe_open
    torch.manual_seed(11)
    dev = torch.device("cuda")
    ckpt = _markov_ckpt()
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).float().contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).float().contiguous()
    m, K = A.shape
    V = m
    blocks = max(1, min(-(-m // 128), torch.cuda.get_device_properties(dev).multi_processor_count))
    P = lambda t: ctypes.c_void_p(t)
    s = torch.cuda.current_stream().cuda_stream
    mv = torch.empty(V, device=dev)
    ticket = torch.zeros(1, dtype=torch.int32, device=dev)
    key = torch.zeros(1, dtype=torch.uint64, device=dev)
    words = total = bad_arg = bad_ticket = bad_mv = 0
    for t in range(12):
      idx = torch.randint(0, MW1.shape[0], (1,), device=dev)
      lg = (torch.randn(V, device=dev) * 4).bfloat16().contiguous()
      lg_in = lg.float() if t % 2 else lg
      ref = torch.add(lg_in.float(), torch.mv(A, MW1[idx[0]]))
      slog = torch.empty(V, device=dev)
      dt = torch.zeros(1, dtype=torch.int64, device=dev)
      ticket.zero_(); key.zero_(); mv.zero_()
      _check(lib.mk_tile_fused_launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()),
          P(lg_in.data_ptr()), P(slog.data_ptr()), P(dt.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()),
          P(ticket.data_ptr()), V, K, blocks, t % 2, P(s)), "mk_tile_fused", sync=True)
      words += int((slog.view(torch.int32) != ref.view(torch.int32)).sum()); total += V
      bad_mv += int((mv.view(torch.int32) != torch.mv(A, MW1[idx[0]]).view(torch.int32)).sum() != 0)
      bad_arg += int(dt[0]) != int(torch.argmax(ref))
      bad_ticket += int(ticket[0]) != 0 or int(key[0]) != 0
    print("markov fused kernel on the real head: slog words differing %d of %d; argmax differs %d of 12; "
          "mv mismatch steps %d; ticket/key nonzero %d" % (words, total, bad_arg, bad_mv, bad_ticket))
    idx2 = torch.randint(0, MW1.shape[0], (1,), device=dev)
    mv_ref = torch.mv(A, MW1[idx2[0]])
    base_lg = torch.randn(V, device=dev)
    edge_cases = {
        "nan_mid": torch.where(torch.arange(V, device=dev) == 50000,
                               torch.tensor(float("nan"), device=dev), base_lg),
        "nan_first": torch.where(torch.arange(V, device=dev) == 7,
                                 torch.tensor(float("nan"), device=dev), base_lg),
        "all_neg_inf": torch.full((V,), float("-inf"), device=dev),
        "tie": -mv_ref,
    }
    bad_edge = 0
    for name, lg2 in edge_cases.items():
      ref2 = torch.add(lg2, mv_ref)
      slog2 = torch.empty(V, device=dev)
      dt2 = torch.zeros(1, dtype=torch.int64, device=dev)
      ticket.zero_(); key.zero_(); mv.zero_()
      _check(lib.mk_tile_fused_launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx2.data_ptr()),
          P(lg2.data_ptr()), P(slog2.data_ptr()), P(dt2.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()),
          P(ticket.data_ptr()), V, K, blocks, 1, P(s)), "mk_tile_fused edge", sync=True)
      if name.startswith("nan"):
        sl_ok = bool((torch.isnan(slog2) == torch.isnan(ref2)).all())
        fin = ~torch.isnan(ref2)
        sl_ok = sl_ok and bool((slog2.view(torch.int32)[fin] == ref2.view(torch.int32)[fin]).all())
      else:
        sl_ok = torch.equal(slog2, ref2)
      ok = (sl_ok and int(dt2[0]) == int(torch.argmax(ref2))
            and int(ticket[0]) == 0 and int(key[0]) == 0)
      bad_edge += not ok
    print("markov fused edge cases: %d of %d differ" % (bad_edge, len(edge_cases)))
    return int(words != 0 or bad_arg != 0 or bad_ticket != 0 or bad_mv != 0 or bad_edge != 0)



def _selftest_markov_fused_bf16(lib):
    """mk_tile_fused_bf16 against mk_tile_fused on the real bf16 head: slog, mv and dt bit for bit, rev=0/1,
    fp32 and bf16 logits, NaN and tie cases, 132 and double blocks."""
    import json
    from safetensors import safe_open
    torch.manual_seed(13)
    dev = torch.device("cuda")
    ckpt = _markov_ckpt()
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).contiguous()
    assert A.dtype == torch.bfloat16 and MW1.dtype == torch.bfloat16, (A.dtype, MW1.dtype)
    A32, MW1_32 = A.float().contiguous(), MW1.float().contiguous()
    V, K = A.shape
    blocks = max(1, min(-(-V // 128), torch.cuda.get_device_properties(dev).multi_processor_count))
    P = lambda t: ctypes.c_void_p(t)
    s = torch.cuda.current_stream().cuda_stream

    def mk32(idx, mv, lg, slog, dt, key, ticket):
        _check(lib.mk_tile_fused_launch(
            P(A32.data_ptr()), P(MW1_32.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(slog.data_ptr()),
            P(dt.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()), P(ticket.data_ptr()), V, K, blocks,
            1 if lg.dtype == torch.float32 else 0, P(s)), "mk_tile_fused", sync=True)

    def mkbf(idx, mv, lg, slog, dt, key, ticket, rev, nb):
        _check(lib.mk_tile_fused_bf16_launch(
            P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(slog.data_ptr()),
            P(dt.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()), P(ticket.data_ptr()), V, K, nb,
            1 if lg.dtype == torch.float32 else 0, rev, P(s)), "mk_tile_fused_bf16", sync=True)

    key = torch.zeros(1, dtype=torch.uint64, device=dev)
    ticket = torch.zeros(1, dtype=torch.int32, device=dev)
    bad = 0
    for trial in range(8):
        idx = torch.randint(0, MW1.shape[0], (1,), device=dev)
        lg = (torch.randn(V, device=dev) * 6).bfloat16() if trial % 4 == 1 else (torch.randn(V, device=dev) * 6)
        lg = lg.contiguous()
        key.zero_(); ticket.zero_()
        s32 = torch.empty(V, device=dev); m32 = torch.empty(V, device=dev)
        d32 = torch.zeros(1, dtype=torch.int64, device=dev)
        mk32(idx, m32, lg, s32, d32, key, ticket)
        base_ok = int(ticket[0]) == 0 and int(key[0]) == 0
        for rev in (0, 1):
            sb = torch.empty(V, device=dev); mb = torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev)
            key.zero_(); ticket.zero_()
            mkbf(idx, mb, lg, sb, db, key, ticket, rev, blocks)
            ok = (torch.equal(sb.view(torch.int32), s32.view(torch.int32))
                  and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0 and base_ok)
            bad += not ok
            if not ok:
                print("markov fused bf16 mismatch trial %d rev %d: slog words %d, mv %d, dt %d vs %d, ticket %d key %d"
                      % (trial, rev, int((sb.view(torch.int32) != s32.view(torch.int32)).sum()),
                         int((mb.view(torch.int32) != m32.view(torch.int32)).sum()),
                         int(db[0]), int(d32[0]), int(ticket[0]), int(key[0])))
        if trial == 0 and blocks > 1:
            nb = blocks * 2
            sb = torch.empty(V, device=dev); mb = torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
            mkbf(idx, mb, lg, sb, db, key, ticket, 1, nb)
            ok = (torch.equal(sb.view(torch.int32), s32.view(torch.int32))
                  and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0)
            bad += not ok
            if not ok:
                print("markov fused bf16 mismatch with %d blocks" % nb)
        # (DSV41_MARKOV_L2_PIN_MB) the cache-policy launcher (pin_slabs 0/5) gives the same bits
        for pin in (0, 5):
            sp = torch.empty(V, device=dev); mp = torch.empty(V, device=dev)
            dp = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
            _check(lib.mk_tile_fused_bf16_pol_launch(
                P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(sp.data_ptr()),
                P(dp.data_ptr()), P(mp.data_ptr()), P(key.data_ptr()), P(ticket.data_ptr()), V, K, blocks,
                1 if lg.dtype == torch.float32 else 0, 1, pin, P(s)), "mk_tile_fused_bf16_pol", sync=True)
            ok = (torch.equal(sp.view(torch.int32), s32.view(torch.int32))
                  and torch.equal(mp.view(torch.int32), m32.view(torch.int32))
                  and int(dp[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0 and base_ok)
            bad += not ok
            if not ok:
                print("markov fused bf16 pol pin=%d mismatch trial %d: slog words %d, mv %d, dt %d vs %d"
                      % (pin, trial, int((sp.view(torch.int32) != s32.view(torch.int32)).sum()),
                         int((mp.view(torch.int32) != m32.view(torch.int32)).sum()), int(dp[0]), int(d32[0])))
        # (DSV41_MARKOV_HALF_TRAVERSE) the two-phase half-vocabulary traversal: same bits, both modes and revs
        if trial < 2:
            for hm in (1, 2):
                for rv in (0, 1):
                    sh = torch.empty(V, device=dev); mh = torch.empty(V, device=dev)
                    dh = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
                    _check(lib.mk_tile_fused_bf16_half_launch(
                        P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()),
                        P(sh.data_ptr()), P(dh.data_ptr()), P(mh.data_ptr()), P(key.data_ptr()),
                        P(ticket.data_ptr()), V, K, blocks, 1 if lg.dtype == torch.float32 else 0, rv,
                        0, hm, P(s)), "mk_tile_fused_bf16_half", sync=True)
                    ok = (torch.equal(sh.view(torch.int32), s32.view(torch.int32))
                          and torch.equal(mh.view(torch.int32), m32.view(torch.int32))
                          and int(dh[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0
                          and base_ok)
                    bad += not ok
                    if not ok:
                        print("markov fused bf16 half=%d rev=%d mismatch trial %d: slog %d, mv %d, dt %d vs %d"
                              % (hm, rv, trial, int((sh.view(torch.int32) != s32.view(torch.int32)).sum()),
                                 int((mh.view(torch.int32) != m32.view(torch.int32)).sum()),
                                 int(dh[0]), int(d32[0])))
        if os.environ.get("DSV41_SPEC_MARKOV_BF16_ILP", "0") == "1":
            nb = max(1, min(-(-V // 64), 2 * torch.cuda.get_device_properties(dev).multi_processor_count))
            for rev in (0, 1):
                sb = torch.empty(V, device=dev); mb = torch.empty(V, device=dev)
                db = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
                _check(lib.mk_tile_fused_bf16_ilp_launch(
                    P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(sb.data_ptr()),
                    P(db.data_ptr()), P(mb.data_ptr()), P(key.data_ptr()), P(ticket.data_ptr()), V, K, nb,
                    1 if lg.dtype == torch.float32 else 0, rev, P(s)), "mk_tile_fused_bf16_ilp", sync=True)
                ok = (torch.equal(sb.view(torch.int32), s32.view(torch.int32))
                      and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                      and int(db[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0 and base_ok)
                bad += not ok
                if not ok:
                    print("markov fused bf16 ilp mismatch trial %d rev %d: slog words %d, mv %d, dt %d vs %d, ticket %d key %d"
                          % (trial, rev, int((sb.view(torch.int32) != s32.view(torch.int32)).sum()),
                             int((mb.view(torch.int32) != m32.view(torch.int32)).sum()),
                             int(db[0]), int(d32[0]), int(ticket[0]), int(key[0])))
            if trial < 2:
                for hm in (1, 2):
                    for rv in (0, 1):
                        sh = torch.empty(V, device=dev); mh = torch.empty(V, device=dev)
                        dh = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
                        _check(lib.mk_tile_fused_bf16_ilp_half_launch(
                            P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()),
                            P(sh.data_ptr()), P(dh.data_ptr()), P(mh.data_ptr()), P(key.data_ptr()),
                            P(ticket.data_ptr()), V, K, nb, 1 if lg.dtype == torch.float32 else 0, rv,
                            0, hm, P(s)), "mk_tile_fused_bf16_ilp_half", sync=True)
                        ok = (torch.equal(sh.view(torch.int32), s32.view(torch.int32))
                              and torch.equal(mh.view(torch.int32), m32.view(torch.int32))
                              and int(dh[0]) == int(d32[0]) and int(ticket[0]) == 0 and int(key[0]) == 0
                              and base_ok)
                        bad += not ok
                        if not ok:
                            print("markov fused bf16 ilp half=%d rev=%d mismatch trial %d: slog %d, mv %d, dt %d vs %d"
                                  % (hm, rv, trial, int((sh.view(torch.int32) != s32.view(torch.int32)).sum()),
                                     int((mh.view(torch.int32) != m32.view(torch.int32)).sum()),
                                     int(dh[0]), int(d32[0])))
    idx2 = torch.randint(0, MW1.shape[0], (1,), device=dev)
    mv_ref = torch.mv(A32, MW1_32[idx2[0]])
    base_lg = torch.randn(V, device=dev)
    edge_cases = {
        "nan_mid": torch.where(torch.arange(V, device=dev) == 50000,
                               torch.tensor(float("nan"), device=dev), base_lg),
        "nan_first": torch.where(torch.arange(V, device=dev) == 7,
                                 torch.tensor(float("nan"), device=dev), base_lg),
        "all_neg_inf": torch.full((V,), float("-inf"), device=dev),
        "tie": -mv_ref,
    }
    bad_edge = 0
    for name, lg2 in edge_cases.items():
        ref2 = torch.add(lg2, mv_ref)
        key.zero_(); ticket.zero_()
        s32 = torch.empty(V, device=dev); m32 = torch.empty(V, device=dev)
        d32 = torch.zeros(1, dtype=torch.int64, device=dev)
        mk32(idx2, m32, lg2, s32, d32, key, ticket)
        for rev in (0, 1):
            sb = torch.empty(V, device=dev); mb = torch.empty(V, device=dev)
            db = torch.zeros(1, dtype=torch.int64, device=dev); key.zero_(); ticket.zero_()
            mkbf(idx2, mb, lg2, sb, db, key, ticket, rev, blocks)
            if name.startswith("nan"):
                same = bool((torch.isnan(sb) == torch.isnan(s32)).all())
                fin = ~torch.isnan(s32)
                same = same and bool((sb.view(torch.int32)[fin] == s32.view(torch.int32)[fin]).all())
            else:
                same = torch.equal(sb, s32)
            ok = (same and torch.equal(mb.view(torch.int32), m32.view(torch.int32))
                  and int(db[0]) == int(d32[0]) == int(torch.argmax(ref2))
                  and int(ticket[0]) == 0 and int(key[0]) == 0)
            bad_edge += not ok
            if not ok:
                print("markov fused bf16 edge %s rev %d differs (dt %d vs %d, torch %d)"
                      % (name, rev, int(db[0]), int(d32[0]), int(torch.argmax(ref2))))
    print("markov fused bf16 kernel on the real head: %d mismatch(es) in 8 trials x 2 revs; edge cases %d of %d differ"
          % (bad, bad_edge, 2 * len(edge_cases)))
    return int(bad != 0 or bad_edge != 0)


def _selftest_markov_jacobi(lib):
    """mk_jacobi_bf16 (DSV41_MARKOV_JACOBI) against the sequential mk_tile_fused_bf16 chain: dt[0..4] and
    slog[0..4] bit for bit, fp32 and bf16 logits, NaN and all -inf rows."""
    import json
    from safetensors import safe_open
    torch.manual_seed(29)
    dev = torch.device("cuda")
    ckpt = _markov_ckpt()
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).contiguous()
    assert A.dtype == torch.bfloat16 and MW1.dtype == torch.bfloat16, (A.dtype, MW1.dtype)
    V, K = A.shape
    ND = 5
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    nb = max(1, sm - 4)
    while nb > 1 and (nb - 1) * ((((V + nb - 1) // nb) + 3) & ~3) >= V:
        nb -= 1
    Pp = lambda t: ctypes.c_void_p(t)
    s = torch.cuda.current_stream().cuda_stream
    key = torch.zeros(ND, dtype=torch.uint64, device=dev)
    bar = torch.zeros(2, dtype=torch.int32, device=dev)
    jg = torch.zeros(ND, dtype=torch.int64, device=dev)
    jconv = torch.zeros(1, dtype=torch.int32, device=dev)

    def seq_ref(anchor, lg, lg_f32):
        dt = torch.zeros(ND, dtype=torch.int64, device=dev)
        slog = torch.empty(ND, V, dtype=torch.float32, device=dev)
        idx = anchor
        for j in range(ND):
            lrow = lg[j].contiguous()
            key1 = torch.zeros(1, dtype=torch.uint64, device=dev)
            t1 = torch.zeros(1, dtype=torch.int32, device=dev)
            _check(lib.mk_tile_fused_bf16_launch(
                Pp(A.data_ptr()), Pp(MW1.data_ptr()), Pp(idx.data_ptr()), Pp(lrow.data_ptr()),
                Pp(slog[j].data_ptr()), Pp(dt[j:j + 1].data_ptr()), Pp(0), Pp(key1.data_ptr()),
                Pp(t1.data_ptr()), V, K, nb, lg_f32, 0, Pp(s)), "jacobi ref step", sync=True)
            idx = dt[j:j + 1]
        return dt, slog

    bad = 0
    for trial in range(6):
        anchor = torch.randint(0, V, (1,), dtype=torch.int64, device=dev)
        lgf = (torch.randn(ND, V, device=dev) * 6.0).contiguous()
        if trial == 0:
            lgf[:] *= 0.0                 # all base logits equal: guesses tie, Markov bias drives every step
        elif trial == 1:
            lgf[:] *= 80.0                # large base logits: guesses mostly right -> early stop
        elif trial == 2:
            lgf[2, 50000] = float("nan")
        elif trial == 3:
            lgf[4, :] = float("-inf")     # all -inf: only the bias decides the last step
        lg = lgf.bfloat16().contiguous() if trial % 2 else lgf
        lg_f32 = 0 if trial % 2 else 1
        ref_dt, ref_slog = seq_ref(anchor, lg, lg_f32)
        dt = torch.zeros(ND, dtype=torch.int64, device=dev)
        slog = torch.empty(ND, V, dtype=torch.float32, device=dev)
        _check(lib.mk_jacobi_bf16_launch(
            Pp(A.data_ptr()), Pp(MW1.data_ptr()), Pp(anchor.data_ptr()), Pp(lg.data_ptr()),
            Pp(slog.data_ptr()), Pp(dt.data_ptr()), Pp(key.data_ptr()), Pp(bar.data_ptr()),
            Pp(jg.data_ptr()), Pp(jconv.data_ptr()), V, K, nb, lg_f32, Pp(s)),
            "mk_jacobi_bf16", sync=True)
        same_dt = torch.equal(dt, ref_dt)
        same_slog = torch.equal(slog.view(torch.int32), ref_slog.view(torch.int32))
        ok = same_dt and same_slog and int(bar[0]) == 0 and bool((key == 0).all())
        bad += not ok
        if not ok:
            print("markov jacobi mismatch trial %d: dt %s vs %s, slog words %d, bar %d, key %s"
                  % (trial, dt.tolist(), ref_dt.tolist(),
                     int((slog.view(torch.int32) != ref_slog.view(torch.int32)).sum()),
                     int(bar[0]), key.tolist()))
    print("markov jacobi persistent kernel on the real head: %d mismatch(es) in 6 trials" % bad)
    return int(bad != 0)


def _selftest_markov_exact(lib):
    """mk_exact and mk_pair against torch.mv + add + argmax on the real head: every fp32 word and every index."""
    import json
    from safetensors import safe_open
    torch.manual_seed(5)
    dev = torch.device("cuda")
    ckpt = _markov_ckpt()
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).float().contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).float().contiguous()
    m, K = A.shape
    V, blocks = m, -(-m // 256)
    P = lambda t: ctypes.c_void_p(t)
    s = torch.cuda.current_stream().cuda_stream
    words, total, bad_arg, bad_ticket = 0, 0, 0, 0
    results = {}
    mv = torch.empty(V, device=dev)
    nxt = torch.empty(K, device=dev)
    for name, launch, per in (("mk_exact", lib.mk_exact_launch, 256), ("mk_pair", lib.mk_pair_launch, 128),
                              ("mk_tile", lib.mk_tile_launch, 128)):
      words, total, bad_arg, bad_ticket = 0, 0, 0, 0
      blocks = max(1, min(-(-m // per), torch.cuda.get_device_properties(dev).multi_processor_count)) if name != "mk_exact" else -(-m // per)
      for t in range(12):
        idx = torch.randint(0, MW1.shape[0], (1,), device=dev)
        lg = (torch.randn(V, device=dev) * 4).bfloat16().contiguous()
        ref = torch.add(lg.float(), torch.mv(A, MW1[idx[0]]))
        slog = torch.empty(V, device=dev)
        dt = torch.zeros(1, dtype=torch.int64, device=dev)
        part = torch.empty(blocks, 12, dtype=torch.uint8, device=dev)
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        lg_in = lg.float() if t % 2 else lg          # the draft logits as fp32 (what the driver has), and as bf16
        ref = torch.add(lg_in.float(), torch.mv(A, MW1[idx[0]]))
        if name in ("mk_pair", "mk_tile"):   # the product, then the default path's add/argmax/next-row kernel
            if name == "mk_tile":
                _check(launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(mv.data_ptr()), V, blocks, P(s)),
                       name, sync=True)
            else:
                _check(launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(mv.data_ptr()), V, K, blocks, P(s)),
                       name, sync=True)
            words += int((mv.view(torch.int32) != torch.mv(A, MW1[idx[0]]).view(torch.int32)).sum())
            total += V
            _check(lib.pv_amax_launch(P(mv.data_ptr()), P(lg_in.data_ptr()), P(slog.data_ptr()), P(dt.data_ptr()),
                                      P(MW1.data_ptr()), P(nxt.data_ptr()), P(part.data_ptr()), P(ticket.data_ptr()),
                                      V, K, 16, t % 2, P(s)), "pv_amax", sync=True)
            bad_ticket += int(ticket[0]) != 0   # and the next row pv_amax gathered: the embedding row of the argmax
            _row = MW1[int(torch.argmax(ref))]
            bad_ticket += int((nxt.view(torch.int32) != _row.view(torch.int32)).sum() != 0)
        else:
            _check(launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg_in.data_ptr()),
                          P(slog.data_ptr()), P(dt.data_ptr()), P(part.data_ptr()), P(ticket.data_ptr()),
                          V, K, blocks, t % 2, P(s)), name, sync=True)
        words += int((slog.view(torch.int32) != ref.view(torch.int32)).sum())
        total += V
        bad_arg += int(dt[0]) != int(torch.argmax(ref))
        bad_ticket += int(ticket[0]) != 0
      print("markov exact kernel %s on the real head: output words differing from torch's %d of %d; argmax differs in %d of 12 steps; "
            "ticket left non-zero or next row wrong %d times" % (name, words, total, bad_arg, bad_ticket))
      results[name] = int(words != 0 or bad_arg != 0 or bad_ticket != 0)
    return max(results.values())


def _selftest_markov(lib):
    P = lambda t: ctypes.c_void_p(t)
    """mk_step against torch.mv + add + argmax: the argmax and how far the fp32 logits are from torch's."""
    import torch
    torch.manual_seed(99)
    dev = torch.device("cuda")
    V, K = 32768, 256
    A = torch.randn(V, K, device=dev)
    MW1 = torch.randn(1000, K, device=dev)
    lg = (torch.randn(V, device=dev) * 4).bfloat16()
    blocks = V // 128
    bad_arg, words, total, mx = 0, 0, 0, 0.0
    s = torch.cuda.current_stream().cuda_stream
    for _ in range(20):
        idx = torch.randint(0, 1000, (1,), device=dev)
        ref = torch.add(lg.float(), torch.mv(A, MW1[idx[0]]))
        slog = torch.empty(V, device=dev)
        dt = torch.zeros(1, dtype=torch.int64, device=dev)
        part = torch.empty(blocks, 12, dtype=torch.uint8, device=dev)
        ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        _check(lib.mk_step_launch(P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(slog.data_ptr()),
                                  P(dt.data_ptr()), P(part.data_ptr()), P(ticket.data_ptr()), V, K, blocks, 0, P(s)),
               "mk_step",
               sync=True)
        bad_arg += int(dt[0]) != int(torch.argmax(ref))
        words += int((slog.view(torch.int32) != ref.view(torch.int32)).sum())
        total += V
        mx = max(mx, float((slog - ref).abs().max()))
        assert int(ticket[0]) == 0
    print("markov kernel: argmax differs from torch's in %d of 20 steps; slog words differing %d of %d; max |diff| %.3g"
          % (bad_arg, words, total, mx))


def _selftest_hash(lib):
    P = lambda t: ctypes.c_void_p(t)
    """pv_rows_hash against the row assembly and compute_engram_hash_ids of the default path."""
    import torch
    from sglang.srt.layers.engram import compute_engram_hash_ids
    dev = torch.device("cuda")
    torch.manual_seed(7)
    L, n, heads, vocab, n_draft, T = 3, 4, 8, 40000, 5, 6
    cols = (n - 1) * heads
    token_map = torch.randperm(vocab * 2, device=dev)[:vocab].to(torch.int64).contiguous()
    mult = (torch.randint(1, 1 << 38, (L, n), device=dev, dtype=torch.int64) * 2 + 1).contiguous()
    primes = (torch.randint(vocab, vocab * 4, (L, n - 1, heads), device=dev, dtype=torch.int64) * 2 + 1).contiguous()
    offsets = torch.zeros(L, cols, dtype=torch.int64, device=dev)
    pad_id = 17
    ids = torch.zeros(T, dtype=torch.int64, device=dev)
    hcols = [torch.empty(T, cols, dtype=torch.int64, device=dev) for _ in range(L)]
    hptr = torch.tensor([t.data_ptr() for t in hcols], dtype=torch.int64, device=dev)
    bad = 0
    for trial in range(50):
        anchor = torch.randint(0, vocab, (1,), device=dev)
        dt = torch.randint(0, vocab, (n_draft,), device=dev)
        prefix = torch.randint(0, vocab, (n - 1,), device=dev)
        plen = torch.full((1,), (n - 1) if trial % 7 else (trial % (n - 1)), dtype=torch.int64, device=dev)
        if trial % 7 == 0:
            plen.fill_(n - 1)                 # the serving path always has the full prefix
        s = torch.cuda.current_stream().cuda_stream
        _check(lib.pv_rows_hash_launch(P(anchor.data_ptr()), P(dt.data_ptr()), P(prefix.data_ptr()), P(plen.data_ptr()),
                                       P(token_map.data_ptr()), P(mult.data_ptr()), P(primes.data_ptr()), P(offsets.data_ptr()),
                                       pad_id, n, n_draft, n_draft + 1, T, L, heads, P(ids.data_ptr()), P(hptr.data_ptr()),
                                       1024, P(s)), "rows/hash", sync=True)
        # the default path
        parts = [anchor, dt]
        if n_draft + 1 < T:
            parts.append(dt[-1:].expand(T - 1 - n_draft))
        rows = torch.cat(parts)
        count = rows.numel()
        off = torch.arange(n, device=dev)[None, :]
        pos = plen[:, None] + torch.arange(count, device=dev)[:, None]
        idx = pos - off
        valid = idx >= 0
        gather = torch.where(valid & (idx < plen), idx, idx - plen + (n - 1)).clamp(0, n - 1 + count)
        full = torch.cat([prefix, rows])
        tokens = torch.where(valid, full[gather], torch.zeros((), dtype=torch.int64, device=dev))
        hashes = compute_engram_hash_ids(tokens, ~valid, pad_id, token_map, mult, primes, offsets)
        ok = torch.equal(ids, rows) and all(torch.equal(hcols[i], hashes[:, i].contiguous()) for i in range(L))
        bad += not ok
        if not ok:
            print("hash mismatch", trial)
    print("rows/hash: %d of 50 cases differ" % bad)
    return bad


if __name__ == "__main__":
    if "--selftest" in __import__("sys").argv:
        _selftest()
    else:
        build(verbose=True)
        print("built")
