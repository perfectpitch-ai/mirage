"""The Engram pre-combine + RMSNorm as one kernel (FINDINGS 13.ar.30/31).

`_apply_pre_into` in e2e_decode.py expresses `y = sum_k pre_k R''_k`, one bf16 round trip, then
`x = y rsqrt(mean(y^2) + eps) gamma` as 14-17 separate torch launches over HC*HID elements -- about 20K, since T is 1.
That chain costs ~52 us at each Engram boundary (two a step, ~105 us measured), almost all of it launch overhead, and it
cannot be made programmatic: a torch kernel emits no `griddepcontrol.launch_dependents`, so the edge in front of the
next attention megakernel has to stay synchronous.

This is the same arithmetic in one launch, with the PDL handshake a torch kernel cannot do:
  cudaGridDependencySynchronize()            accept being launched before the previous kernel has finished
  ... compute and store x ...
  cudaTriggerProgrammaticLaunchCompletion()  release the next kernel once x is written
so both of its graph edges can become programmatic dependencies.

The arithmetic matches `hc_pre.cuh` / SGLang's `hc_combine_norm` (what `mhc_check.py`'s `x_ref` uses): a sequential sum
over HC (the same order as `torch.sum(dim=0)` on a [HC, HID] tensor), one bf16 round before the sum of squares, and two
fp32 multiplies (`y * rn * gamma`) before the final bf16. Only the reduction order of the mean differs from torch's
tree, which moves the last bits of `rn`; that is verified against the golden logits rather than assumed.

Built with nvcc into a cached .so and called through ctypes, the same way the layers are built, so it needs no ninja and
no C++ ABI: `python engram_pre_norm.py --selftest` compiles it and checks it against the torch chain.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys

HID, HC = 5120, 4

_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>

template <int HC, int H, int NT>
__global__ __launch_bounds__(NT) void engram_pre_norm_kernel(
    const __nv_bfloat16 *__restrict__ R,
    const float *__restrict__ pre,
    const float *__restrict__ gamma,
    __nv_bfloat16 *__restrict__ x,
    float eps) {
  static_assert(H % NT == 0, "H must divide the block");
  constexpr int NV = H / NT;
  __shared__ __nv_bfloat16 sy[H];
  __shared__ float sred[NT / 32];
  int const tid = threadIdx.x;
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    int const i = tid + NT * j;
    float y = 0.f;
#pragma unroll
    for (int k = 0; k < HC; ++k) y += pre[k] * __bfloat162float(R[(size_t)k * H + i]);
    __nv_bfloat16 const b = __float2bfloat16(y);   // the bf16 round trip the chain does explicitly
    sy[i] = b;
    float const f = __bfloat162float(b);
    ss += f * f;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) sred[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < NT / 32) ? sred[tid] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (tid == 0) sred[0] = v;
  }
  __syncthreads();
  float const rn = rsqrtf(sred[0] / (float)H + eps);
#pragma unroll
  for (int j = 0; j < NV; ++j) {
    int const i = tid + NT * j;
    x[i] = __float2bfloat16(__bfloat162float(sy[i]) * rn * gamma[i]);
  }
#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

extern "C" void engram_pre_norm_launch(const void *R, const float *pre, const float *gamma, void *x, float eps,
                                       cudaStream_t stream) {
  constexpr int HC = 4, H = 5120, NT = 1024;
  engram_pre_norm_kernel<HC, H, NT><<<1, NT, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(R), pre, gamma, reinterpret_cast<__nv_bfloat16 *>(x), eps);
}
"""

_LIB = None


def _build_dir() -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".build", "engram_pre_norm")
    os.makedirs(d, exist_ok=True)
    return d


def build(verbose: bool = False):
    """nvcc the kernel once into a cached .so and return the loaded handle."""
    global _LIB
    if _LIB is not None:
        return _LIB
    d = _build_dir()
    cu = os.path.join(d, "engram_pre_norm.cu")
    if not os.path.exists(cu) or open(cu).read() != _SRC:
        open(cu, "w").write(_SRC)
    so = os.path.join(d, "engram_pre_norm.so")
    sig = os.path.join(d, "engram_pre_norm.sig")
    want = hashlib.sha256(_SRC.encode()).hexdigest()[:12]
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-13.5/bin/nvcc"
    import torch as _torch
    _maj, _min = _torch.cuda.get_device_capability(0)
    _arch = f"{_maj}{_min}a" if _maj >= 9 else f"{_maj}{_min}"
    if not (os.path.exists(so) and os.path.exists(sig) and open(sig).read().strip() == want):
        cmd = [nvcc, "-O3", "-std=c++17", "-gencode", f"arch=compute_{_arch},code=sm_{_arch}", "-shared",
               "-Xcompiler=-fPIC", "-lcuda", cu, "-o", so]
        if verbose:
            print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd)
        open(sig, "w").write(want)
    lib = ctypes.CDLL(so)
    lib.engram_pre_norm_launch.restype = None
    lib.engram_pre_norm_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_float, ctypes.c_void_p]
    _LIB = lib
    return lib


def engram_pre_norm(R, pre, gamma, x, eps):
    """x <- bf16(bf16(sum_k pre_k R_k) * rsqrt(mean(.) + eps) * gamma), in one launch on the current stream."""
    import torch
    lib = build()
    lib.engram_pre_norm_launch(ctypes.c_void_p(R.data_ptr()), ctypes.c_void_p(pre.data_ptr()),
                               ctypes.c_void_p(gamma.data_ptr()), ctypes.c_void_p(x.data_ptr()),
                               ctypes.c_float(float(eps)),
                               ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return x


def _selftest():
    import torch
    dev = torch.device("cuda")
    torch.manual_seed(0)
    R = torch.randn(HC * HID, device=dev, dtype=torch.bfloat16)
    pre = torch.rand(HC, device=dev, dtype=torch.float32) + 0.1
    g = torch.randn(HID, device=dev, dtype=torch.float32) * 0.5 + 1.0
    eps = 1e-20
    x = torch.zeros(HID, device=dev, dtype=torch.bfloat16)
    engram_pre_norm(R, pre, g, x, eps)
    torch.cuda.synchronize()
    y = (R.view(HC, HID).float() * pre[:, None]).sum(0)
    y = y.bfloat16().float()
    ref = (y * torch.rsqrt(y.square().mean() + eps) * g).bfloat16()
    rf, gf = ref.float(), x.float()
    rr = ((rf - gf).pow(2).mean().sqrt() / rf.pow(2).mean().sqrt()).item()
    bits = int((ref.view(torch.int16) == x.view(torch.int16)).sum())
    cos = torch.nn.functional.cosine_similarity(rf, gf, dim=0).item()
    print(f"single kernel vs the torch chain: relRMS {rr:.3e}  bits {bits}/{HID}  cos {cos:+.9f}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        build(verbose=True)
        print("built")
