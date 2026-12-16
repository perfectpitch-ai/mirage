// Bit-exact fp8 replacement for the post-verify cuBLAS projection (accepted rows n >= 2).
// W = e4m3 [R,C] with per-32x32 fp32 block scales. The accumulation order is the one cuBLAS uses for this shape
// (M=6: 10 K-chunks of 1536; M=2..5: 8 chunks of 1920): per chunk a sequential fmaf chain ascending in k from +0,
// then the partials combined by sequential fp32 adds p0 + p1 + ... The output is bit-identical to q @ W.t() (fp32 W).
// Contract: q [M][C] fp32; w16 [(kt*R + j)*16 + k16] = W[j][16*kt + k16]; sp [(j/32)*(C/32) + k/32] fp32;
// partial [S*M][R] fp32; out [M][R] fp32.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

__device__ __forceinline__ float4 fp8x4_to_f32(uint32_t w, float s) {
  uint32_t h0, h1;
  uint16_t lo = (uint16_t)(w & 0xFFFFu), hi = (uint16_t)(w >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
  float2 f0 = __half22float2(*reinterpret_cast<__half2 *>(&h0));
  float2 f1 = __half22float2(*reinterpret_cast<__half2 *>(&h1));
  return make_float4(__fmul_rn(f0.x, s), __fmul_rn(f0.y, s),
                     __fmul_rn(f1.x, s), __fmul_rn(f1.y, s));
}

// q [M][C] fp32 (row stride C); w16 [C/16][R][16] fp8 e4m3 (w16[(kt*R+j)*16 + k16]);
// sp [R/32][C/32] fp32; partial [S][M][R] fp32. One thread per output column, NT columns per CTA.
// Accumulation: per split, sequential fmaf ascending in k from +0 (cuBLAS split-K order).
template <int M, int NT>
__global__ void proj_split_kernel(const float *__restrict__ q,
                                  const uint8_t *__restrict__ w16,
                                  const float *__restrict__ sp,
                                  float *__restrict__ partial,
                                  int R, int C, int S) {
  extern __shared__ float qsh[];
  int const tid = threadIdx.x;
  int const split = blockIdx.y;
  int const chunk = C / S;              // multiple of 16
  int const j = (int)blockIdx.x * NT + tid; // output column (one per thread)
  int const chunk4 = chunk >> 2;
  for (int idx = tid; idx < M * chunk4; idx += NT) {
    int const r = idx / chunk4, c4 = idx - r * chunk4;
    float4 const v = *reinterpret_cast<float4 const *>(
        q + (size_t)r * C + (size_t)split * chunk + (size_t)4 * c4);
    *reinterpret_cast<float4 *>(qsh + (size_t)r * chunk + (size_t)4 * c4) = v;
  }
  __syncthreads();
  float acc[M];
#pragma unroll
  for (int i = 0; i < M; i++) acc[i] = 0.f;
  int const jb = j >> 5;                 // scale row block
  float const *const sprow = sp + (size_t)jb * (C / 32);
  int const kt0 = split * (chunk >> 4), nkt = chunk >> 4;
#pragma unroll 1
  for (int t = 0; t < nkt; t++) {
    int const kt = kt0 + t;
    uint4 const v = *reinterpret_cast<uint4 const *>(
        w16 + ((size_t)kt * R + j) * 16);
    float const scale = sprow[kt >> 1];
    float4 const a0 = fp8x4_to_f32(v.x, scale);
    float4 const a1 = fp8x4_to_f32(v.y, scale);
    float4 const a2 = fp8x4_to_f32(v.z, scale);
    float4 const a3 = fp8x4_to_f32(v.w, scale);
    float const wv[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                          a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
    int const qbase = t * 16;
#pragma unroll
    for (int g = 0; g < 4; g++) {
      float4 qv[M];
#pragma unroll
      for (int i = 0; i < M; i++) {
        qv[i] = *reinterpret_cast<float4 const *>(
            qsh + (size_t)i * chunk + qbase + 4 * g);
      }
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        float const w = wv[4 * g + kk];
#pragma unroll
        for (int i = 0; i < M; i++) {
          float const qq = kk == 0 ? qv[i].x : kk == 1 ? qv[i].y : kk == 2 ? qv[i].z : qv[i].w;
          acc[i] = __fmaf_rn(qq, w, acc[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < M; i++) {
    partial[((size_t)split * M + i) * R + j] = acc[i];
  }
}

__global__ void proj_combine_kernel(const float *__restrict__ partial,
                                    float *__restrict__ out, int M, int S, int R) {
  int const idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= M * R) return;
  int const j = idx % R, i = idx / R;
  float acc = partial[(size_t)i * R + j];
  for (int s = 1; s < S; s++) {
    acc = __fadd_rn(acc, partial[((size_t)s * M + i) * R + j]);
  }
  out[(size_t)i * R + j] = acc;
}

extern "C" int proj_launch(const float *q, const uint8_t *w16, const float *sp,
                           float *partial, float *out, int M, int S, int R,
                           int C, int nt, void *stream) {
  int const chunk = C / S;
  if (C % S != 0 || chunk % 16 != 0 || R % nt != 0 || M < 1 || M > 6) return -2;
  if (M * chunk * (int)sizeof(float) > 46 * 1024) return -3;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / nt, S);
  size_t const shmem = (size_t)M * chunk * sizeof(float);
#define PROJ_LAUNCH(MM, NTT) \
  if (M == MM && nt == NTT) proj_split_kernel<MM, NTT><<<grid, NTT, shmem, st>>>(q, w16, sp, partial, R, C, S);
#define PROJ_NT(MM) PROJ_LAUNCH(MM, 32) else PROJ_LAUNCH(MM, 64) else PROJ_LAUNCH(MM, 128) else PROJ_LAUNCH(MM, 256)
  if (0) {}
  PROJ_NT(1) else PROJ_NT(2) else PROJ_NT(3) else PROJ_NT(4) else PROJ_NT(5) else PROJ_NT(6)
  else return -1;
#undef PROJ_NT
#undef PROJ_LAUNCH
  int const total = M * R;
  proj_combine_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, M, S, R);
  return (int)cudaGetLastError();
}
