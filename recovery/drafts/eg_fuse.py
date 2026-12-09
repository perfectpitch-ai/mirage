"""The Engram pre-combine + RMSNorm for EVERY row as ONE kernel (13.ar.248).

`_apply_pre_into` in e2e_decode.py spends 13-17 torch launches per row per Engram site:
  y_t = sum_k pre[t,k] R[t,k,:]  (sequential over HC, fp32)
  y_t = bf16(y_t) -> fp32
  x_t = bf16(y_t * rsqrt(mean(y_t^2) + eps) * gamma)
With T rows and two sites that is 2*T*13 ~ 208 graph nodes (~1 ms at T=8). This is the same
arithmetic in one launch per site: block t computes row t, so the whole derive is 2 launches.

The arithmetic matches `_apply_pre_into` / hc_pre.cuh: a sequential sum over HC (the order
`torch.sum(dim=0)` uses on a [HC, HID] tensor), one bf16 round before the sum of squares, then
two fp32 multiplies (y * rn * gamma) before the final bf16. Only the reduction ORDER of the mean
differs from torch's tree -- it moves the last bits of rn, and the golden gate is the arbiter.

Build: nvcc into a cached .so, called through ctypes (no ninja, no C++ ABI, same as the layers).
Selftest: `python3 eg_fuse.py --selftest --hid 1536 --hc 4 --t 8` compares against the torch chain.
"""
import ctypes
import hashlib
import os
import subprocess
import sys

_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// One block per candidate row. HID is a runtime argument (the model's hidden), HC a small loop.
extern "C" __global__ __launch_bounds__(256) void eg_derive_kernel(
    const __nv_bfloat16 *__restrict__ R,   // [T, HC*HID]
    const float *__restrict__ pre,         // [T, 32]; row t's first HC entries
    const float *__restrict__ gamma,       // [HID]
    __nv_bfloat16 *__restrict__ x,         // [T, HID]
    int hid, int hc, float eps) {
  extern __shared__ __nv_bfloat16 sy[];    // [HID]
  int const t = blockIdx.x, tid = threadIdx.x;
  size_t const rowoff = (size_t)t * (size_t)hc * (size_t)hid;
  float const *p = pre + (size_t)t * 32;

#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();         // accept being launched before the previous kernel ends
#endif
  float ss = 0.f;
  for (int i = tid; i < hid; i += 256) {
    float y = 0.f;
    for (int k = 0; k < hc; ++k) y += p[k] * __bfloat162float(R[rowoff + (size_t)k * hid + i]);
    __nv_bfloat16 const b = __float2bfloat16(y);   // the bf16 round trip the chain does explicitly
    sy[i] = b;
    float const f = __bfloat162float(b);
    ss += f * f;
  }
  // block reduction (warp shuffle, then one smem slot per warp)
  __shared__ float sred[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) sred[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sred[tid] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) sred[0] = v;
  }
  __syncthreads();
  float const rn = rsqrtf(sred[0] / (float)hid + eps);   // rsqrtf: the same instruction torch uses
  for (int i = tid; i < hid; i += 256) {
    x[(size_t)t * hid + i] =
        __float2bfloat16(__bfloat162float(sy[i]) * rn * gamma[i]);
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();  // release the next kernel once x is written
#endif
}

// host trampoline: ctypes cannot spell <<<grid, block, smem, stream>>>
extern "C" int eg_derive(const void *R, const void *pre, const void *gamma, void *x,
                         int hid, int hc, float eps, void *stream, int smem, int T) {
  eg_derive_kernel<<<T, 256, smem, (cudaStream_t)stream>>>(
      (const __nv_bfloat16 *)R, (const float *)pre, (const float *)gamma,
      (__nv_bfloat16 *)x, hid, hc, eps);
  return (int)cudaGetLastError();
}
"""


def _cached_so():
    here = os.path.dirname(os.path.abspath(__file__))
    cache = os.environ.get("DSV41_STATIC_BUILD_CACHE") or os.path.join(here, ".eg_fuse_cache")
    os.makedirs(cache, exist_ok=True)
    tag = hashlib.md5(_SRC.encode()).hexdigest()[:16]
    so = os.path.join(cache, f"eg_fuse_{tag}.so")
    if os.path.exists(so):
        return so
    cu = os.path.join(cache, f"eg_fuse_{tag}.cu")
    with open(cu, "w") as f:
        f.write(_SRC)
    nvcc = os.environ.get("NVCC", "/usr/local/cuda-13.5/bin/nvcc")
    inc = "-I/usr/local/cuda/include"
    cmd = [nvcc, "-O3", "-std=c++17", "-arch=sm_103a", inc,
           "--shared", "-Xcompiler", "-fPIC", "-o", so, cu]
    print("building eg_fuse:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    return so


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(_cached_so())
        _LIB.eg_derive.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                   ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _LIB.eg_derive.restype = ctypes.c_int
    return _LIB


def derive(R, pre, gamma, out, hc=None, stream=None):
    """R [T, HC*HID] bf16, pre [T, 32] fp32 (row t's first HC are the mix), gamma [HID] fp32,
    out [T, HID] bf16 -- one launch.

    `hc` defaults to pre's row width; the e2e path passes HC (4) because hc_coef is [T, 32] and only
    the first HC entries are the mix. `stream` is a torch.cuda.Stream or None (current). Capturable:
    every op is a kernel on that stream.
    """
    import torch
    T = int(pre.shape[0])
    hid = int(gamma.numel())
    hc = min(int(pre.shape[1]), 32) if hc is None else int(hc)
    assert R.shape[0] == T and out.numel() == T * hid, "eg_fuse: shape mismatch"
    s = torch.cuda.current_stream() if stream is None else stream
    smem = hid * 2  # bf16 staging
    lib = _lib()
    rc = lib.eg_derive(R.data_ptr(), pre.data_ptr(), gamma.data_ptr(), out.data_ptr(),
                       hid, hc, float(_eps()), ctypes.c_void_p(s.cuda_stream), smem, T)
    if rc != 0:
        raise RuntimeError(f"eg_derive launch failed: {rc}")


_EP = [1e-6]


def _eps():
    import torch
    return _EP[0]


def set_eps(e):
    _EP[0] = float(e)


# ---- selftest against the torch chain ---------------------------------------------------------
def _selftest(hid, hc, t):
    import torch
    dev = "cuda"
    torch.manual_seed(0)
    R = torch.randn(t, hc * hid, dtype=torch.bfloat16, device=dev)
    pre = torch.randn(t, 32, dtype=torch.float32, device=dev)
    gamma = torch.randn(hid, dtype=torch.float32, device=dev)
    out = torch.empty(t, hid, dtype=torch.bfloat16, device=dev)
    set_eps(1e-6)
    derive(R, pre, gamma, out)
    ref = []
    for tt in range(t):
        y = (pre[tt, :hc, None] * R[tt].float().view(hc, hid)).sum(0)
        yb = y.bfloat16().float()
        ref.append((yb * torch.rsqrt(yb.square().mean() + 1e-6) * gamma).bfloat16())
    ref = torch.stack(ref)
    d = (out.float() - ref.float()).abs()
    print(f"hid={hid} hc={hc} t={t}: max|d|={d.max().item():.3e}  mean|d|={d.mean().item():.3e}  "
          f"bit-equal={(out == ref).float().mean().item():.4f}")
    return d.max().item()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--hid", type=int, default=1536)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--t", type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        _selftest(a.hid, a.hc, a.t)
