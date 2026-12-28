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

DSV41_SPEC_MARKOV_BF16=1 (default on since 13.ar.643; 0 disables; with DSV41_SPEC_MARKOV_FUSED): when every fp32 word of the Markov head
is exactly a BF16 value (the checkpoint stores markov_head.head.weight as BF16 and the driver widens it), a BF16
copy is kept at setup and mk_tile_fused_bf16 streams the head in half the bytes, widening in the shared-memory
load with the same FMA order; same slog/dt bits. Grid up to twice the SM count (296).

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
# DSV41_MARKOV_HIT_SKIP_XS (default ON since ar718 combo; env "0" disables; draft3 ar718): compile mk_tile_fused_bf16 with the Markov cache-hit
# path skipping the W1 row load into shared memory and the 32 x float4 shared->register preload (both are only
# read by the miss/streaming branch). Same kernel signature, same hit/miss outputs bit for bit; affects the
# build hash/command only (the default build compiles the original body unchanged).
_MKBF_HIT_SKIP = os.environ.get("DSV41_MARKOV_HIT_SKIP_XS", "1") not in ("", "0")
# DSV41_SASS6_PREVERIFY_BITMOVE (default OFF; C13 sass6): compile the bf16->f32
# widenings in mk_tile_fused_bf16 / pv_norm_v2 / pv_norm / pv_amax as exact bit
# moves (low half << 16, high half masked), the same bits as __bfloat1622float2
# / __bfloat162float and without the PRMT+IMAD high-half sequence. With this flag
# off _SRC is byte-identical to the original source (same build hash); when set,
# the rewrite below changes _SRC before build() hashes/writes it (so the cached
# .so rebuilds when the flag toggles).
_SASS6_PV_BITMOVE = os.environ.get("DSV41_SASS6_PREVERIFY_BITMOVE", "1") not in ("", "0")
# DSV41_SASS6_PV_NORM (default OFF; C14 sass6): N=5120/HC=4 specialisation of pv_norm_v2
# (same reduction tree/order, unrolled chunks, hoisted null checks, bit-move widening).
# DSV41_SASS6_MKBF (default OFF; C14 sass6): mk_tile_fused_bf16 bit-move widening in the
# miss loop and monotonic-row branchless per-row argmax update (hit and miss scans).
_SASS6_PV_NORM = os.environ.get("DSV41_SASS6_PV_NORM", "1") not in ("", "0")
_SASS6_MKBF = os.environ.get("DSV41_SASS6_MKBF", "1") not in ("", "0")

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


// ---- DSV41_SPEC_MARKOV_BF16 (default on since 13.ar.643; 0 disables): exact BF16 copy of the fp32 Markov head ----
// The checkpoint stores markov_head.head.weight as BF16; the e2e driver widens it to fp32. When every
// fp32 word is exactly representable as BF16 (the lower 16 mantissa bits are zero), the head can be
// streamed as BF16 (half the HBM bytes) and widened exactly in shared-memory loads with identical FMA
// order. Same arithmetic, same slog/dt bits.
constexpr int MKBF_SLAB = 64, MKBF_NBUF = 2, MKBF_T = 128, MKBF_U = 4;
constexpr int MKBF_K4B = 32, MKBF_SB = (MKBF_K4B + 1) * 16;      // padded BF16 row bytes 528
constexpr int MKBF_SMEM = MKBF_NBUF * MKBF_SLAB * MKBF_SB + 1024;
// DSV41_MARKOV_GRID (default off): hit_blocks > 0 lets a cache hit use only the first hit_blocks
// blocks of the grid (the remaining blocks exit right after the shared hit flag is published), so
// the hit path's atomicMax/atomicAdd traffic on the single key/ticket words is halved while a miss
// keeps the full grid and its streaming bandwidth. Rows are split evenly over the active blocks;
// all blocks agree on sh_hit (tags are stable during the launch), and the last active block resets
// key/ticket exactly as before.
__global__ void __launch_bounds__(MKBF_T) mk_tile_fused_bf16(
    const __nv_bfloat16* __restrict__ A, const float* __restrict__ MW1, const int64_t* __restrict__ idx_ptr,
    const void* __restrict__ lg, float* __restrict__ slog, int64_t* __restrict__ dt,
    float* __restrict__ mv, unsigned long long* __restrict__ key, int* __restrict__ ticket,
    float* __restrict__ cache, int* __restrict__ tags, int nslots,
    int V, int K, int lg_f32, int hit_blocks) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float sv[4];
  __shared__ int si[4];
  __shared__ int sn[4];
  __shared__ int slast;
  __shared__ float slg[MKBF_NBUF][MKBF_SLAB];
  constexpr int K4 = 64;
  float* xs = reinterpret_cast<float*>(smem + MKBF_NBUF * MKBF_SLAB * MKBF_SB);
  const int tid = threadIdx.x, pair = tid >> 1, half = tid & 1, pairs = MKBF_T >> 1;
  const int lane = tid & 31, warp = tid >> 5;
  // MARKOV_TCACHE: a direct-mapped cache of y = W2 * W1[tok] keyed by the input token.
  // All blocks of a launch see the same tag (the previous launch publishes it only after
  // every block has finished), so they agree on hit/miss; the hit path reads the cached
  // fp32 vector instead of streaming the bf16 head. Same y bits, same logits add and argmax.
  __shared__ int sh_tok, sh_slot, sh_hit;
#ifdef MKBF_HIT_SKIP
  if (tid == 0) {
    sh_tok = (int)idx_ptr[0];
    sh_slot = (nslots > 0) ? (sh_tok & (nslots - 1)) : 0;
    sh_hit = (nslots > 0 && cache != nullptr && tags != nullptr && tags[sh_slot] == sh_tok) ? 1 : 0;
  }
  __syncthreads();
#else
  {
    const float* x = MW1 + (*idx_ptr) * K;
    for (int i = tid; i < K4; i += MKBF_T) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
  }
  __syncthreads();
  if (tid == 0) {
    sh_tok = (int)idx_ptr[0];
    sh_slot = (nslots > 0) ? (sh_tok & (nslots - 1)) : 0;
    sh_hit = (nslots > 0 && cache != nullptr && tags != nullptr && tags[sh_slot] == sh_tok) ? 1 : 0;
  }
  __syncthreads();
#endif
  const int nb_active = (hit_blocks > 0 && sh_hit && hit_blocks < (int)gridDim.x)
                        ? hit_blocks : (int)gridDim.x;
  if ((int)blockIdx.x >= nb_active) return;
  const int per = (V + nb_active - 1) / nb_active;
  const int r_lo = min(V, (int)blockIdx.x * per), r_hi = min(V, r_lo + per);
  const int nslab = (r_hi - r_lo + MKBF_SLAB - 1) / MKBF_SLAB;
  const unsigned char* sbase = smem;
  auto issue = [&](int s) {
    const int buf = s % MKBF_NBUF;
    const int r0 = r_lo + s * MKBF_SLAB, rows = min(MKBF_SLAB, r_hi - r0);
    const uint4* src = reinterpret_cast<const uint4*>(A + (size_t)r0 * 256);
    const int n4 = rows * MKBF_K4B;
    for (int idx = tid; idx < n4; idx += MKBF_T) {
      const int row = idx >> 5, c = idx & 31;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(sbase + (buf * MKBF_SLAB + row) * MKBF_SB + c * 16);
      mkt_cp16(dst, src + idx);
    }
    if (lg_f32) {
      const float* lgrow = reinterpret_cast<const float*>(lg) + r0;
      for (int r = tid; r < rows; r += MKBF_T) {
        const uint32_t sdst = (uint32_t)__cvta_generic_to_shared(&slg[buf][r]);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sdst), "l"((uint64_t)(lgrow + r)) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#ifdef MKBF_HIT_SKIP
  float4 xr[32];
  if (!sh_hit) {
    const float* x = MW1 + (int64_t)sh_tok * K;
    for (int i = tid; i < K4; i += MKBF_T) reinterpret_cast<float4*>(xs)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
    const float4* x4 = reinterpret_cast<const float4*>(xs) + half;
#pragma unroll
    for (int m = 0; m < 32; ++m) xr[m] = x4[2 * m];
  }
#else
  const float4* x4 = reinterpret_cast<const float4*>(xs) + half;
  float4 xr[32];
#pragma unroll
  for (int m = 0; m < 32; ++m) xr[m] = x4[2 * m];
#endif
  float bv = NEG_INF;
  int bi = 0, nn = V;
  if (sh_hit) {
    const float* __restrict__ cr = cache + (size_t)sh_slot * V;
    for (int r = r_lo + tid; r < r_hi; r += MKBF_T) {
      float const v = cr[r];
      if (mv != nullptr) mv[r] = v;
      const float lgv = lg_f32 ? ((const float*)lg)[r] : pv_lg(lg, r, 0);
      const float ss = __fadd_rn(v, lgv);
      slog[r] = ss;
      if (isnan(ss)) nn = min(nn, r);
      if (pv_better(ss, r, bv, bi)) { bv = ss; bi = r; }
    }
  } else {
  int issued = 0;
  for (; issued < nslab && issued < MKBF_NBUF; ++issued) issue(issued);
  for (int done = 0; done < nslab; ++done) {
    if (done + MKBF_NBUF <= nslab) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int buf = done % MKBF_NBUF;
    const int r0 = r_lo + done * MKBF_SLAB, rows = min(MKBF_SLAB, r_hi - r0);
    for (int row0 = pair; row0 < MKBF_SLAB; row0 += pairs) {
      const int row = row0 < rows ? row0 : 0;
      const unsigned char* rb = sbase + (buf * MKBF_SLAB + row) * MKBF_SB;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int m0 = 0; m0 < 32; m0 += MKBF_U) {
        float4 a[MKBF_U], x[MKBF_U];
#pragma unroll
        for (int q = 0; q < MKBF_U; ++q) {
          const int m = m0 + q;
          union { uint2 u; __nv_bfloat162 h[2]; } cv;
          cv.u = *reinterpret_cast<const uint2*>(rb + m * 16 + half * 8);
          const float2 f0 = __bfloat1622float2(cv.h[0]);
          const float2 f1 = __bfloat1622float2(cv.h[1]);
          a[q].x = f0.x; a[q].y = f0.y; a[q].z = f1.x; a[q].w = f1.y;
          x[q] = xr[m];
        }
#pragma unroll
        for (int q = 0; q < MKBF_U; ++q) {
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
        if (nslots > 0 && cache != nullptr) cache[(size_t)sh_slot * V + r] = v;
        if (mv != nullptr) mv[r] = v;
        const float lgv = lg_f32 ? slg[buf][row0] : pv_lg(lg, r, 0);
        const float ss = __fadd_rn(v, lgv);
        slog[r] = ss;
        if (isnan(ss)) nn = min(nn, r);
        if (pv_better(ss, r, bv, bi)) { bv = ss; bi = r; }
      }
    }
    __syncthreads();
    if (issued < nslab) {
      issue(issued);
      ++issued;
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
    slast = atomicAdd(ticket, 1) == nb_active - 1;
  }
  __syncthreads();
  if (!slast) return;
  __threadfence();
  if (tid == 0) {
    unsigned long long k = *key;
    int i = (int)(0xFFFFFFFFu - (unsigned int)k);
    dt[0] = (int64_t)i;
    if (nslots > 0 && tags != nullptr && cache != nullptr) tags[sh_slot] = sh_tok;
    *key = 0ULL;
    *ticket = 0;
  }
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
  return (int)cudaFuncSetAttribute(mk_tile_fused_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, MKBF_SMEM);
}

int mk_tile_fused_bf16_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                              void* slog, void* dt, void* mv, void* key, void* ticket,
                              void* cache, void* tags, int nslots,
                              int V, int K, int blocks, int lg_f32, const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKBF_T, (size_t)MKBF_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const float*)MW1, (const int64_t*)idx, lg, (float*)slog, (int64_t*)dt,
      (float*)mv, (unsigned long long*)key, (int*)ticket, (float*)cache, (int*)tags, nslots,
      V, K, lg_f32, 0);
  return (int)cudaGetLastError();
}

int mk_tile_fused_bf16_hit_launch(const void* A, const void* MW1, const void* idx, const void* lg,
                                  void* slog, void* dt, void* mv, void* key, void* ticket,
                                  void* cache, void* tags, int nslots,
                                  int V, int K, int blocks, int lg_f32, int hit_blocks, const void* stream) {
  mk_tile_fused_bf16<<<blocks, MKBF_T, (size_t)MKBF_SMEM, (cudaStream_t)stream>>>(
      (const __nv_bfloat16*)A, (const float*)MW1, (const int64_t*)idx, lg, (float*)slog, (int64_t*)dt,
      (float*)mv, (unsigned long long*)key, (int*)ticket, (float*)cache, (int*)tags, nslots,
      V, K, lg_f32, hit_blocks);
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

int pv_engram1_launch(const void* ids, void* out, const void* wb, const void* sb, const void* st,
                      int rows, int P, const void* stream) {
  pv_engram_gather1<<<(rows + 1) / 2, 64, 0, (cudaStream_t)stream>>>(
      (const int64_t*)ids, (__nv_bfloat16*)out, (const int64_t*)wb, (const int64_t*)sb,
      (const int64_t*)st, rows, P);
  return (int)cudaGetLastError();
}

}
"""
if _SASS6_PV_BITMOVE:
    # C13 sass6: exact bit-move bf16->f32 widening (same bits as __bfloat1622float2 /
    # __bfloat162float; removes PRMT+IMAD high-half sequence). Each replacement asserts
    # its anchor count so a future source edit cannot silently miss a site.
    _pv_helper = r'''#define NEG_INF (__int_as_float(0xff800000))

// exact bf16 -> f32 widening by bit moves: a bf16 is the top 16 bits of its
// fp32 value, so low half << 16 and high half masked are the exact values
// (same bits as __bfloat1622float2 incl. NaN payloads, signed zero, subnormals)
__device__ __forceinline__ float2 pv_bf16x2_to_f2(uint32_t w) {
  return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
__device__ __forceinline__ float pv_bf16_at(uint4 const &u, int e) {
  uint32_t const w = e < 2 ? u.x : (e < 4 ? u.y : (e < 6 ? u.z : u.w));
  return (e & 1) ? __uint_as_float(w & 0xffff0000u) : __uint_as_float(w << 16);
}
'''
    _pv_old_neg = "#define NEG_INF (__int_as_float(0xff800000))\n"
    assert _SRC.count(_pv_old_neg) == 1
    _SRC = _SRC.replace(_pv_old_neg, _pv_helper)
    _pv_old_amax = r'''      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>((const __nv_bfloat16*)lg + e);
      const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>((const __nv_bfloat16*)lg + e + 2);
      const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
'''
    _pv_new_amax = r'''      const float2 fa = pv_bf16x2_to_f2(*reinterpret_cast<const uint32_t*>((const __nv_bfloat16*)lg + e));
      const float2 fb = pv_bf16x2_to_f2(*reinterpret_cast<const uint32_t*>((const __nv_bfloat16*)lg + e + 2));
'''
    assert _SRC.count(_pv_old_amax) == 1
    _SRC = _SRC.replace(_pv_old_amax, _pv_new_amax)
    _pv_old_pair = r'''    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(row + 4 * v + 2);
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
'''
    _pv_new_pair = r'''    const float2 fa = pv_bf16x2_to_f2(*reinterpret_cast<const uint32_t*>(row + 4 * v));
    const float2 fb = pv_bf16x2_to_f2(*reinterpret_cast<const uint32_t*>(row + 4 * v + 2));
'''
    assert _SRC.count(_pv_old_pair) == 2
    _SRC = _SRC.replace(_pv_old_pair, _pv_new_pair)
    _pv_old_norm = r'''    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[0]), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[1]), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[2]), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[3]), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[4]), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[5]), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[6]), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(__bfloat162float(raw.b[7]), r), g1.w));
'''
    _pv_new_norm = r'''    out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 0), r), g0.x));
    out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 1), r), g0.y));
    out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 2), r), g0.z));
    out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 3), r), g0.w));
    out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 4), r), g1.x));
    out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 5), r), g1.y));
    out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 6), r), g1.z));
    out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(pv_bf16_at(raw.u, 7), r), g1.w));
'''
    assert _SRC.count(_pv_old_norm) == 1
    _SRC = _SRC.replace(_pv_old_norm, _pv_new_norm)
if _SASS6_PV_NORM or _SASS6_MKBF:
    # C14 sass6 transforms (composable with the C13 PREVERIFY_BITMOVE transform above):
    # each replacement asserts its anchor count, and only selected transforms touch _SRC.
    def _s6_rep(src, old, new, count, what):
        got = src.count(old)
        if got != count:
            raise RuntimeError("SASS6 injection %s: expected %d matches, got %d" % (what, count, got))
        return src.replace(old, new)
    _s6 = _SRC
    if _SASS6_PV_NORM:
        _norm_helper = """// SASS6_PV_NORM: N=5120, HC=4 specialisation of pv_norm_v2 (same reduction tree, same arithmetic
// order, constexpr shapes, hoisted null checks, bit-move bf16 widening, unrolled copies).
static __device__ __forceinline__ void pv_norm_v2_spec5120(
    const __nv_bfloat16* __restrict__ emb, const int64_t* __restrict__ ids, const float* __restrict__ g,
    float eps, float factor, __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ zeros_R,
    __nv_bfloat16* __restrict__ ax, __nv_bfloat16* __restrict__ aR, float* shared, float* smean_p) {
  const int tid = threadIdx.x, t = blockIdx.x;
  const __nv_bfloat16* row = emb + ids[t] * (int64_t)5120;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    const int v = tid + it * 512;
    if (v < 1280) {
      const uint2 wu = *reinterpret_cast<const uint2*>(row + 4 * v);
      const float f0 = __uint_as_float(wu.x << 16);
      const float f1 = __uint_as_float(wu.x & 0xffff0000u);
      const float f2 = __uint_as_float(wu.y << 16);
      const float f3 = __uint_as_float(wu.y & 0xffff0000u);
      acc[0] = __fadd_rn(acc[0], __fmul_rn(f0, f0));
      acc[1] = __fadd_rn(acc[1], __fmul_rn(f1, f1));
      acc[2] = __fadd_rn(acc[2], __fmul_rn(f2, f2));
      acc[3] = __fadd_rn(acc[3], __fmul_rn(f3, f3));
    }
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
  if (tid == 0) *smean_p = __fmul_rn(value, factor);
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(*smean_p, eps));
  const int64_t rb = (int64_t)t * 4 * 5120;
  const int64_t xb = (int64_t)t * 5120;
  const bool has_ax = ax != nullptr, has_aR = aR != nullptr;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int c = tid + it * 512;
    if (c < 640) {
      const int i = c * 8;
      const uint4 raw = *reinterpret_cast<const uint4*>(row + i);
      const float4 g0 = *reinterpret_cast<const float4*>(g + i);
      const float4 g1 = *reinterpret_cast<const float4*>(g + i + 4);
      const float e0 = __uint_as_float(raw.x << 16);
      const float e1 = __uint_as_float(raw.x & 0xffff0000u);
      const float e2 = __uint_as_float(raw.y << 16);
      const float e3 = __uint_as_float(raw.y & 0xffff0000u);
      const float e4 = __uint_as_float(raw.z << 16);
      const float e5 = __uint_as_float(raw.z & 0xffff0000u);
      const float e6 = __uint_as_float(raw.w << 16);
      const float e7 = __uint_as_float(raw.w & 0xffff0000u);
      union { uint4 u; __nv_bfloat16 b[8]; } out;
      out.b[0] = __float2bfloat16(__fmul_rn(__fmul_rn(e0, r), g0.x));
      out.b[1] = __float2bfloat16(__fmul_rn(__fmul_rn(e1, r), g0.y));
      out.b[2] = __float2bfloat16(__fmul_rn(__fmul_rn(e2, r), g0.z));
      out.b[3] = __float2bfloat16(__fmul_rn(__fmul_rn(e3, r), g0.w));
      out.b[4] = __float2bfloat16(__fmul_rn(__fmul_rn(e4, r), g1.x));
      out.b[5] = __float2bfloat16(__fmul_rn(__fmul_rn(e5, r), g1.y));
      out.b[6] = __float2bfloat16(__fmul_rn(__fmul_rn(e6, r), g1.z));
      out.b[7] = __float2bfloat16(__fmul_rn(__fmul_rn(e7, r), g1.w));
      *reinterpret_cast<uint4*>(x + xb + i) = out.u;
      if (has_ax) *reinterpret_cast<uint4*>(ax + xb + i) = out.u;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int64_t off = rb + (int64_t)h * 5120 + i;
        *reinterpret_cast<uint4*>(zeros_R + off) = raw;
        if (has_aR) *reinterpret_cast<uint4*>(aR + off) = raw;
      }
    }
  }
}

"""
        _sig = "__global__ __launch_bounds__(512) void pv_norm_v2("
        _s6 = _s6_rep(_s6, _sig, _norm_helper + _sig, 1, "pv_norm_v2 helper")
        _pos = _s6.index(_sig)
        _head, _tail = _s6[:_pos], _s6[_pos:]
        _old_shared = "  __shared__ float smean;\n"
        _new_shared = ("  __shared__ float smean;\n"
                       "  if (N == 5120 && HC == 4) { pv_norm_v2_spec5120(emb, ids, g, eps, factor, x, zeros_R, ax, aR, shared, &smean); return; }\n")
        _tail = _s6_rep(_tail, _old_shared, _new_shared, 1, "pv_norm_v2 dispatch")
        _s6 = _head + _tail
    if _SASS6_MKBF:
        _start = _s6.index("__global__ void __launch_bounds__(MKBF_T) mk_tile_fused_bf16(")
        _end = _s6.index("static int mk_tile_fused_init_one()", _start)
        _seg = _s6[_start:_end]
        _old_widen = """          union { uint2 u; __nv_bfloat162 h[2]; } cv;
          cv.u = *reinterpret_cast<const uint2*>(rb + m * 16 + half * 8);
          const float2 f0 = __bfloat1622float2(cv.h[0]);
          const float2 f1 = __bfloat1622float2(cv.h[1]);
          a[q].x = f0.x; a[q].y = f0.y; a[q].z = f1.x; a[q].w = f1.y;"""
        _new_widen = """          const uint2 wu = *reinterpret_cast<const uint2*>(rb + m * 16 + half * 8);
          a[q].x = __uint_as_float(wu.x << 16);
          a[q].y = __uint_as_float(wu.x & 0xffff0000u);
          a[q].z = __uint_as_float(wu.y << 16);
          a[q].w = __uint_as_float(wu.y & 0xffff0000u);"""
        _seg = _s6_rep(_seg, _old_widen, _new_widen, 1, "mkbf bf16 widening")
        _seg = _s6_rep(_seg, "if (pv_better(ss, r, bv, bi)) { bv = ss; bi = r; }",
                       "if (ss > bv) { bv = ss; bi = r; }", 2, "mkbf monotonic update")
        _s6 = _s6[:_start] + _seg + _s6[_end:]
    _SRC = _s6
if _MKBF_HIT_SKIP:
    # The compile-time switch only alters mk_tile_fused_bf16's cache-hit prologue; prepending the define
    # changes _SRC before build() hashes/writes it, so the cached .so rebuilds when the flag toggles.
    _SRC = "#define MKBF_HIT_SKIP 1\n" + _SRC
if _SASS6_PV_BITMOVE:
    _SRC = "#define SASS6_PV_BITMOVE 1\n" + _SRC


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
        cmd = [nvcc, "-O3", "-std=c++17", "-gencode", "arch=compute_103a,code=sm_103a", "-shared",
               "-Xcompiler=-fPIC", cu, "-o", tmp]
        if verbose:
            print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd)
        os.replace(tmp, so)
        open(sig, "w").write(want)
    lib = ctypes.CDLL(so)
    v, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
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
    lib.mk_tile_fused_bf16_launch.argtypes = [v] * 11 + [i] * 5 + [v]
    lib.mk_tile_fused_bf16_launch.restype = i
    lib.mk_tile_fused_bf16_hit_launch.argtypes = [v] * 11 + [i] * 6 + [v]
    lib.mk_tile_fused_bf16_hit_launch.restype = i
    if lib.mk_tile_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_init failed")
    if lib.mk_tile_fused_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_init failed")
    if lib.mk_tile_fused_bf16_init() != 0:
        raise RuntimeError("preverify_fused: mk_tile_fused_bf16_init failed")
    _LIB = lib
    return lib


class PreVerifyFused:
    """The pre-verify work of one block (PreVerify._launch) from a few kernels.

    markov_kernel (DSV41_SPEC_MARKOV_KERNEL): the five Markov steps are five kernel launches (the product over
    the head, the add, the argmax and the next step's row in one kernel). 1: mk_exact, torch.mv's own order of
    additions, bit-identical; 2: mk_step, a faster order that is not bit-identical. Otherwise torch.mv stays and
    each step's cast, add, argmax and row gather are one kernel (bit-identical).
    rest_fused (DSV41_SPEC_PREVERIFY_FUSED): the verify rows, the hash ids, the Engram lookups and the six input
    rows from four kernels plus the sglang lookups. Otherwise that part is the default path's own statements
    (PreVerify._launch after its Markov loop, copied statement for statement)."""

    def __init__(self, pre, rest_fused=True, markov_kernel=False, pin_dt_out_of_graph=None):
        self.pre = pre
        if pin_dt_out_of_graph is None:
            pin_dt_out_of_graph = os.environ.get("DSV41_PIN_DT_OUT_OF_GRAPH", "1") == "1"
        self.pin_dt_out_of_graph = bool(pin_dt_out_of_graph)
        self.pin_dt_copy_enqueued = False
        self.mk_bf_hit_blocks = 0
        self.markov_kernel = int(markov_kernel)
        assert self.markov_kernel in (0, 1, 2, 3), "DSV41_SPEC_MARKOV_KERNEL: 0, 1 or 3 (exact), 2 (fast order)"
        self.rest_fused = bool(rest_fused)
        self.fast = self.rest_fused and os.environ.get("DSV41_SPEC_PREVERIFY_FAST", "1") == "1"
        self.side1 = self.side2 = None
        self.fast2 = self.fast and os.environ.get("DSV41_SPEC_PREVERIFY_FAST2", "1") == "1"
        self.side3 = None
        if self.fast:
            self.side1 = torch.cuda.Stream(device=pre.dt.device)
            self.side2 = torch.cuda.Stream(device=pre.dt.device)
            if self.fast2:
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
        # DSV41_ADAPT_EARLY_MARKOV (policy b300): the adaptive scorer only reads dt[0..3], so it can
        # be launched on a side stream right after Markov step 3 and joined at the tail end, hiding the
        # ~10 us scorer kernel under Markov step 4 and the rest-fused tail.
        self.adapt_early = None
        self.adapt_stream = None
        self.adapt_ev = None
        self._adapt_early_armed = False
        self.launches = 0
        self.mk_blocks = 0
        self.markov_fused = False
        self.markov_bf16 = False
        self.mw2_bf = None
        self.mk_blocks_bf16 = 0
        self.mk_bf_slots = 0
        self.mk_bf_cache = None
        self.mk_bf_tags = None
        self.markov_tile = False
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
                        if os.environ.get("DSV41_SPEC_MARKOV_BF16", "1") == "1":
                            _wb = pre.mw2.to(torch.bfloat16)
                            _exact = torch.equal(_wb.float().view(torch.int32), pre.mw2.view(torch.int32))
                            if _exact:
                                self.mw2_bf = _wb.contiguous()
                                _sm = int(torch.cuda.get_device_properties(dev).multi_processor_count)
                                _v128 = max(1, -(-self.V // 128))
                                _def_blocks = max(1, min(_v128, 2 * _sm))
                                self.mk_blocks_bf16 = _def_blocks
                                # DSV41_MARKOV_GRID (default off): "N" sets the Markov BF16 grid to N
                                # blocks; "hitN" keeps the default grid for misses and lets a cache hit
                                # run on only the first N blocks (fewer key/ticket atomics).
                                _grid_env = os.environ.get("DSV41_MARKOV_GRID", "").strip()
                                if _grid_env:
                                    try:
                                        if _grid_env.startswith("hit"):
                                            _hb = int(_grid_env[3:].strip() or str(_sm))
                                            self.mk_bf_hit_blocks = max(1, min(_hb, _def_blocks))
                                        else:
                                            _nb = int(_grid_env)
                                            self.mk_blocks_bf16 = max(1, min(_nb, max(1, min(self.V, 4 * _sm))))
                                    except ValueError:
                                        raise ValueError("DSV41_MARKOV_GRID: expected a block count or hit<N> "
                                                         "(e.g. 148, hit148), got %r" % (_grid_env,))
                                self.markov_bf16 = True
                                _slots = int(os.environ.get("DSV41_MARKOV_TCACHE_SLOTS", "1024"))
                                self.mk_bf_slots = _slots if _slots > 1 and (_slots & (_slots - 1)) == 0 else 0
                                self.mk_bf_cache = (torch.empty((self.mk_bf_slots, self.V), dtype=torch.float32, device=dev)
                                                    if self.mk_bf_slots else None)
                                self.mk_bf_tags = (torch.full((self.mk_bf_slots,), -1, dtype=torch.int32, device=dev)
                                                   if self.mk_bf_slots else None)
                                print("[preverify-fused] markov bf16 exact: head stored bf16, grid %d "
                                      "(DSV41_SPEC_MARKOV_BF16=1), token cache slots %d" %
                                      (self.mk_blocks_bf16, self.mk_bf_slots), flush=True)
                                if self.mk_bf_hit_blocks:
                                    print("[preverify-fused] markov bf16 hit-grid: %d of %d blocks active on cache hits "
                                          "(DSV41_MARKOV_GRID=%s)" %
                                          (self.mk_bf_hit_blocks, self.mk_blocks_bf16, _grid_env), flush=True)
                                elif _grid_env:
                                    print("[preverify-fused] markov bf16 grid override: %d blocks (DSV41_MARKOV_GRID=%s)" %
                                          (self.mk_blocks_bf16, _grid_env), flush=True)
                            else:
                                print("[preverify-fused] markov bf16 exact: head is not bf16-exact; keeping fp32",
                                      flush=True)
                    else:
                        print("[preverify-fused] markov product: shared-memory tile kernel (DSV41_SPEC_MARKOV_TILE=1)", flush=True)
            else:
                self.markov_tile = False
            self.mpart = torch.empty(pre.n_draft, self.mk_blocks, 12, dtype=torch.uint8, device=dev)
            self.mticket = torch.zeros(pre.n_draft, dtype=torch.int32, device=dev)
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
        self.launches = 0

    @staticmethod
    def _p(t):
        return ctypes.c_void_p(t.data_ptr() if torch.is_tensor(t) else t)

    def set_early_adapt(self, fn):
        """Install the adaptive scorer launch callable on a side stream after Markov step 3."""
        self.adapt_early = fn
        if fn is None:
            return
        if self.adapt_stream is None:
            self.adapt_stream = torch.cuda.Stream(device=self.pre.dt.device)
            self.adapt_ev = torch.cuda.Event()

    def early_adapt_ready(self):
        """True when the five-step Markov path reaches step 3 before the scorer inputs are complete."""
        return (self.markov_kernel == 3 and self.rest_fused and self.fast
                and int(self.pre.n_draft) >= 4)

    def _early_adapt_after_step(self, j):
        if j != 3 or self.adapt_early is None:
            return
        cur = torch.cuda.current_stream()
        self.adapt_ev.record(cur)
        self.adapt_stream.wait_event(self.adapt_ev)
        self._adapt_early_armed = True
        with torch.cuda.stream(self.adapt_stream):
            self.adapt_early()

    def _early_adapt_join(self):
        if self._adapt_early_armed:
            cur = torch.cuda.current_stream()
            cur.wait_stream(self.adapt_stream)
            self._adapt_early_armed = False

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
        for j in range(n_draft):
            if self.markov_fused:
                if self.markov_bf16:
                    if self.mk_bf_hit_blocks:
                        _check(lib.mk_tile_fused_bf16_hit_launch(
                            self._p(self.mw2_bf), self._p(pre.mw1), self._p(idx), self._p(logits[j]),
                            self._p(pre.slog[j]), self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0),
                            self._p(self.mkey[j:j + 1]), self._p(self.mticket[j:j + 1]),
                            self._p(self.mk_bf_cache) if self.mk_bf_slots else ctypes.c_void_p(0),
                            self._p(self.mk_bf_tags) if self.mk_bf_slots else ctypes.c_void_p(0),
                            self.mk_bf_slots, V, K, self.mk_blocks_bf16, self.lg_f32,
                            self.mk_bf_hit_blocks, stream), "markov fused bf16 hit-grid")
                    else:
                        _check(lib.mk_tile_fused_bf16_launch(
                            self._p(self.mw2_bf), self._p(pre.mw1), self._p(idx), self._p(logits[j]),
                            self._p(pre.slog[j]), self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0),
                            self._p(self.mkey[j:j + 1]), self._p(self.mticket[j:j + 1]),
                            self._p(self.mk_bf_cache) if self.mk_bf_slots else ctypes.c_void_p(0),
                            self._p(self.mk_bf_tags) if self.mk_bf_slots else ctypes.c_void_p(0),
                            self.mk_bf_slots, V, K, self.mk_blocks_bf16, self.lg_f32, stream), "markov fused bf16")
                else:
                    _check(lib.mk_tile_fused_launch(
                        self._p(pre.mw2), self._p(pre.mw1), self._p(idx), self._p(logits[j]), self._p(pre.slog[j]),
                        self._p(pre.dt[j:j + 1]), ctypes.c_void_p(0), self._p(self.mkey[j:j + 1]),
                        self._p(self.mticket[j:j + 1]), V, K, self.mk_blocks, self.lg_f32, stream), "markov fused")
                idx = pre.dt[j:j + 1]
                self._early_adapt_after_step(j)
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
            self._early_adapt_after_step(j)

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
        if pre.pin_dt is not None and not self.pin_dt_out_of_graph:
            pre.pin_dt.copy_(pre.dt, non_blocking=True)
            self.pin_dt_copy_enqueued = True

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
        if pre.pin_dt is not None and not self.pin_dt_out_of_graph:
            pre.pin_dt.copy_(pre.dt, non_blocking=True)
            self.pin_dt_copy_enqueued = True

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
        used2 = used3 = False
        if pre.pin_dt is not None and not self.pin_dt_out_of_graph:   # dt is complete after the Markov chain on cur
            side = s3 if s3 is not None else s2
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                pre.pin_dt.copy_(pre.dt, non_blocking=True)
            if side is s3:
                used3 = True
            else:
                used2 = True
            self.pin_dt_copy_enqueued = True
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
        self._adapt_early_armed = False
        if self.fast:
            # verify tables depend only on pos_dev (written by the draft head graph): start them on side1
            # after the stages queued on cur, so they run under the Markov chain
            cur = torch.cuda.current_stream()
            self.side1.wait_stream(cur)
            with torch.cuda.stream(self.side1):
                self.pre.prep.tables.run_dev(self.pre.pos_dev)
        if self.markov_kernel == 3:
            self._markov_pair()
        elif self.markov_kernel:
            self._markov_kernel()
        elif self.rest_fused:
            self._markov_torch_mv()
        else:
            self._markov_torch()
        if self.rest_fused:
            if self.fast:
                self._rest_fused_fast()
            else:
                self._rest_fused()
        else:
            self._rest_torch()
        self._early_adapt_join()
        if self.pin_dt_out_of_graph and self.pin_dt_copy_enqueued:
            raise RuntimeError("DSV41_PIN_DT_OUT_OF_GRAPH: the in-graph draft-id copy was queued")
        self.launches += 1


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
    bad += _selftest_markov_bf16(lib)
    bad += _selftest_markov_hitgrid(lib)
    return bad


def _selftest_markov_fused(lib):
    """mk_tile_fused against torch.mv + add + argmax on the real head (fp32 and bf16 logits) and edge rows."""
    import json
    from safetensors import safe_open
    torch.manual_seed(11)
    dev = torch.device("cuda")
    ckpt = "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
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


def _selftest_markov_exact(lib):
    """mk_exact and mk_pair against torch.mv + add + argmax on the real head: every fp32 word and every index."""
    import json
    from safetensors import safe_open
    torch.manual_seed(5)
    dev = torch.device("cuda")
    ckpt = "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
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


def _selftest_markov_hitgrid(lib):
    """DSV41_MARKOV_GRID=hitN path: mk_tile_fused_bf16_hit_launch with hit_blocks < grid gives the same
    slog/dt/key/ticket (and cache/tags) as the default launch on a cache hit and on a miss."""
    P = lambda t: ctypes.c_void_p(t)
    torch.manual_seed(23)
    dev = torch.device("cuda")
    V, K, M, nslots, blocks = 4096, 256, 128, 64, 32
    hit_blocks = blocks // 2
    A = torch.randn(V, K, device=dev).bfloat16().contiguous()
    MW1 = torch.randn(M, K, device=dev).contiguous()
    s = torch.cuda.current_stream().cuda_stream
    bad = 0
    for trial in range(8):
        tok = int(torch.randint(0, M, (1,)).item())
        idx = torch.tensor([tok], dtype=torch.int64, device=dev)
        lg = (torch.randn(V, device=dev) * 3).bfloat16().contiguous()
        slot = tok & (nslots - 1)
        cache0 = torch.randn(nslots, V, device=dev) if trial % 2 else torch.zeros(nslots, V, device=dev)
        tags0 = torch.full((nslots,), -1, dtype=torch.int32, device=dev)
        if trial % 2:
            tags0[slot] = tok
        res = []
        for hb in (0, hit_blocks):
            cache = cache0.clone(); tags = tags0.clone()
            slog = torch.empty(V, device=dev)
            dt = torch.zeros(1, dtype=torch.int64, device=dev)
            key = torch.zeros(1, dtype=torch.uint64, device=dev)
            ticket = torch.zeros(1, dtype=torch.int32, device=dev)
            _check(lib.mk_tile_fused_bf16_hit_launch(
                P(A.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()), P(lg.data_ptr()), P(slog.data_ptr()),
                P(dt.data_ptr()), P(0), P(key.data_ptr()), P(ticket.data_ptr()), P(cache.data_ptr()),
                P(tags.data_ptr()), nslots, V, K, blocks, 0, hb, P(s)), "mk_bf16 hit-grid", sync=True)
            res.append((slog, dt, key, ticket, cache, tags))
        ok = (torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])
              and int(res[0][2]) == 0 and int(res[1][2]) == 0
              and int(res[0][3]) == 0 and int(res[1][3]) == 0
              and torch.equal(res[0][4], res[1][4]) and torch.equal(res[0][5], res[1][5]))
        bad += not ok
        if not ok:
            print("markov hit-grid mismatch", trial, "hit" if trial % 2 else "miss")
    print("markov hit-grid kernel (hit_blocks=%d of %d): %d of 8 cases differ" % (hit_blocks, blocks, bad))
    return bad


def _selftest_markov_bf16(lib):
    """mk_tile_fused_bf16 against torch.mv + add + argmax on the real head (fp32 and bf16 logits) and edge rows."""
    import json
    from safetensors import safe_open
    torch.manual_seed(13)
    dev = torch.device("cuda")
    ckpt = "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
    idx_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.head.weight"]), "pt") as h:
        A = h.get_slice("mtp.2.markov_head.head.weight")[:].to(dev).float().contiguous()
    with safe_open(os.path.join(ckpt, idx_map["mtp.2.markov_head.embed.weight"]), "pt") as h:
        MW1 = h.get_slice("mtp.2.markov_head.embed.weight")[:].to(dev).float().contiguous()
    A_bf = A.to(torch.bfloat16).contiguous()
    exact = torch.equal(A_bf.float().view(torch.int32), A.view(torch.int32))
    V, K = A.shape
    P = lambda t: ctypes.c_void_p(t)
    s = torch.cuda.current_stream().cuda_stream
    blocks = max(1, min(-(-V // 128), 2 * torch.cuda.get_device_properties(dev).multi_processor_count))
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
        _check(lib.mk_tile_fused_bf16_launch(P(A_bf.data_ptr()), P(MW1.data_ptr()), P(idx.data_ptr()),
            P(lg_in.data_ptr()), P(slog.data_ptr()), P(dt.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()),
            P(ticket.data_ptr()), P(0), P(0), 0, V, K, blocks, t % 2, P(s)), "mk_tile_fused_bf16", sync=True)
        words += int((slog.view(torch.int32) != ref.view(torch.int32)).sum()); total += V
        bad_mv += int((mv.view(torch.int32) != torch.mv(A, MW1[idx[0]]).view(torch.int32)).sum() != 0)
        bad_arg += int(dt[0]) != int(torch.argmax(ref))
        bad_ticket += int(ticket[0]) != 0 or int(key[0]) != 0
    print("markov fused bf16 kernel on the real head (exact=%s, blocks=%d): slog words differing %d of %d; "
          "argmax differs %d of 12; mv mismatch steps %d; ticket/key nonzero %d"
          % (exact, blocks, words, total, bad_arg, bad_mv, bad_ticket))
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
        _check(lib.mk_tile_fused_bf16_launch(P(A_bf.data_ptr()), P(MW1.data_ptr()), P(idx2.data_ptr()),
            P(lg2.data_ptr()), P(slog2.data_ptr()), P(dt2.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()),
            P(ticket.data_ptr()), P(0), P(0), 0, V, K, blocks, 1, P(s)), "mk_tile_fused_bf16 edge", sync=True)
        if name.startswith("nan"):
            sl_ok = bool((torch.isnan(slog2) == torch.isnan(ref2)).all())
            fin = ~torch.isnan(ref2)
            sl_ok = sl_ok and bool((slog2.view(torch.int32)[fin] == ref2.view(torch.int32)[fin]).all())
        else:
            sl_ok = torch.equal(slog2, ref2)
        ok = (sl_ok and int(dt2[0]) == int(torch.argmax(ref2))
              and int(ticket[0]) == 0 and int(key[0]) == 0)
        bad_edge += not ok
    print("markov fused bf16 edge cases: %d of %d differ" % (bad_edge, len(edge_cases)))
    # DSV41_MARKOV_HIT_SKIP_XS: exercise the token-cache hit branch and the write-on-miss path (the plain
    # tests above pass nslots=0 so they only cover the miss branch). Same slog/dt/mv bits on hit and miss.
    nslots = 16
    cache = torch.empty((nslots, V), dtype=torch.float32, device=dev)
    tags = torch.full((nslots,), -1, dtype=torch.int32, device=dev)
    def run_cache(tok):
        idx_t = torch.tensor([int(tok)], dtype=torch.int64, device=dev)
        lg_in = (torch.randn(V, device=dev) * 4).bfloat16().contiguous()
        ref = torch.add(lg_in.float(), torch.mv(A, MW1[idx_t[0]]))
        slog_c = torch.empty(V, device=dev)
        dt_c = torch.zeros(1, dtype=torch.int64, device=dev)
        ticket.zero_(); key.zero_(); mv.zero_()
        _check(lib.mk_tile_fused_bf16_launch(P(A_bf.data_ptr()), P(MW1.data_ptr()), P(idx_t.data_ptr()),
            P(lg_in.data_ptr()), P(slog_c.data_ptr()), P(dt_c.data_ptr()), P(mv.data_ptr()), P(key.data_ptr()),
            P(ticket.data_ptr()), P(cache.data_ptr()), P(tags.data_ptr()), nslots, V, K, blocks, 0, P(s)),
            "mk_tile_fused_bf16 cache", sync=True)
        ok = (bool((slog_c.view(torch.int32) == ref.view(torch.int32)).all())
              and int(dt_c[0]) == int(torch.argmax(ref))
              and int(ticket[0]) == 0 and int(key[0]) == 0
              and bool(torch.equal(mv.view(torch.int32), ref.view(torch.int32)))
              and int(tags[int(idx_t[0]) & (nslots - 1)]) == int(idx_t[0]))
        return ok
    tok_a = int(idx2[0])
    if tok_a + nslots < MW1.shape[0]:
        tok_b = tok_a + nslots
    elif tok_a >= nslots:
        tok_b = tok_a - nslots
    else:
        tok_b = tok_a
    bad_cache = int(not (run_cache(tok_a) and run_cache(tok_a) and run_cache(tok_b)))
    print("markov fused bf16 token cache hit/miss: %d differing" % bad_cache)
    return int((not exact) or words != 0 or bad_arg != 0 or bad_ticket != 0 or bad_mv != 0
               or bad_edge != 0 or bad_cache != 0)

if __name__ == "__main__":
    if "--selftest" in __import__("sys").argv:
        _selftest()
    else:
        build(verbose=True)
        print("built")
