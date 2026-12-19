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

// One 16-k tile of the sequential fmaf chain: identical arithmetic to the original
// inline body (fp8 -> f16 -> f32, __fmul_rn(scale), then __fmaf_rn ascending in k).
// The caller keeps the per-output-column accumulator order, so pre-fetching the
// next tile's weight/scale does not change any rounding.
template <int M>
__device__ __forceinline__ void proj_accum_tile(float const *__restrict__ qsh,
                                                float *acc, uint4 const v,
                                                float const scale, int const chunk,
                                                int const qbase) {
  float4 const a0 = fp8x4_to_f32(v.x, scale);
  float4 const a1 = fp8x4_to_f32(v.y, scale);
  float4 const a2 = fp8x4_to_f32(v.z, scale);
  float4 const a3 = fp8x4_to_f32(v.w, scale);
  float const wv[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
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
#ifdef PROJ_NO_PREFETCH
#pragma unroll 1
  for (int t = 0; t < nkt; t++) {
    int const kt = kt0 + t;
    uint4 const v = *reinterpret_cast<uint4 const *>(
        w16 + ((size_t)kt * R + j) * 16);
    float const scale = sprow[kt >> 1];
    proj_accum_tile<M>(qsh, acc, v, scale, chunk, t * 16);
  }
#else
  // Unroll-4 software pipeline: issue four independent weight/scale loads per
  // iteration (hiding the ~500-cycle HBM latency with the low-warp grid), then
  // consume them in the original ascending-k order. nkt is 120 (S=8) or 96 (S=10),
  // both divisible by 4; the tail loop keeps arbitrary chunk sizes safe.
  int t = 0;
#pragma unroll 1
  for (; t + 4 <= nkt; t += 4) {
    int const kt = kt0 + t;
    uint4 const v0 = *reinterpret_cast<uint4 const *>(w16 + ((size_t)(kt + 0) * R + j) * 16);
    uint4 const v1 = *reinterpret_cast<uint4 const *>(w16 + ((size_t)(kt + 1) * R + j) * 16);
    uint4 const v2 = *reinterpret_cast<uint4 const *>(w16 + ((size_t)(kt + 2) * R + j) * 16);
    uint4 const v3 = *reinterpret_cast<uint4 const *>(w16 + ((size_t)(kt + 3) * R + j) * 16);
    float const s0 = sprow[(kt + 0) >> 1];
    float const s1 = sprow[(kt + 1) >> 1];
    float const s2 = sprow[(kt + 2) >> 1];
    float const s3 = sprow[(kt + 3) >> 1];
    proj_accum_tile<M>(qsh, acc, v0, s0, chunk, (t + 0) * 16);
    proj_accum_tile<M>(qsh, acc, v1, s1, chunk, (t + 1) * 16);
    proj_accum_tile<M>(qsh, acc, v2, s2, chunk, (t + 2) * 16);
    proj_accum_tile<M>(qsh, acc, v3, s3, chunk, (t + 3) * 16);
  }
#pragma unroll 1
  for (; t < nkt; ++t) {
    int const kt = kt0 + t;
    uint4 const v = *reinterpret_cast<uint4 const *>(
        w16 + ((size_t)kt * R + j) * 16);
    float const scale = sprow[kt >> 1];
    proj_accum_tile<M>(qsh, acc, v, scale, chunk, t * 16);
  }
#endif
#pragma unroll
  for (int i = 0; i < M; i++) {
    partial[((size_t)split * M + i) * R + j] = acc[i];
  }
}


// ---------------------------------------------------------------------------
// DSV41_PROJ_FP8_WS: warp-specialised producer/consumer variant of proj_split_kernel.
// CTA of 2*NT threads: NT consumers (one output column each, identical fmaf chain),
// NT producers streaming raw e4m3 uint4 tiles into a 4-stage shared-memory ring.
// The consumers run the unchanged proj_accum_tile<M> on the unchanged raw bytes and
// scales, in the same ascending-k order per split, so every partial bit is identical
// to proj_split_kernel. Producers decouple the HBM load latency from the dependent
// fmaf chain and double the active warps; the ring is 4 * NT * 16 B (8 KiB at NT=128).
// Named barriers: 1..4 full slots, 5..8 empty slots, count = 2*NT (both warp groups).
// Asymmetric protocol (no circular wait): producers bar.arrive a full slot and continue;
// consumers bar.sync it. Consumers bar.arrive an empty slot and continue; producers bar.sync it.
// bar.arrive has no memory-ordering guarantee, so a CTA fence precedes each arrival/wait.
__device__ __forceinline__ void proj_bar_sync(int id, int count) {
  __threadfence_block();
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
  __threadfence_block();
}

__device__ __forceinline__ void proj_bar_arrive(int id, int count) {
  __threadfence_block();
  asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ uint4 proj_ld_w16(const uint8_t *__restrict__ w16, int kt, int R, int j) {
  return *reinterpret_cast<uint4 const *>(w16 + ((size_t)kt * R + j) * 16);
}

template <int M, int NT, int NS>
__global__ void __launch_bounds__(2 * NT) proj_split_ws_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ w16,
    const float *__restrict__ sp, float *__restrict__ partial,
    int R, int C, int S) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int const tid = threadIdx.x;
  int const split = blockIdx.y;
  int const chunk = C / S;
  int const chunk4 = chunk >> 2;
  float *const qsh = reinterpret_cast<float *>(smem_raw);
  unsigned char *const ring = smem_raw + (size_t)M * chunk * sizeof(float);
  for (int idx = tid; idx < M * chunk4; idx += 2 * NT) {
    int const r = idx / chunk4, c4 = idx - r * chunk4;
    float4 const v = *reinterpret_cast<float4 const *>(
        q + (size_t)r * C + (size_t)split * chunk + (size_t)4 * c4);
    *reinterpret_cast<float4 *>(qsh + (size_t)r * chunk + (size_t)4 * c4) = v;
  }
  __syncthreads();
  int const kt0 = split * (chunk >> 4), nkt = chunk >> 4;
  constexpr int NSYNC = 2 * NT;
  if (tid >= NT) {
    int const p = tid - NT;
    int const j = (int)blockIdx.x * NT + p;
    uint4 b0 = proj_ld_w16(w16, kt0 + 0, R, j);
    uint4 b1 = proj_ld_w16(w16, kt0 + 1, R, j);
    uint4 b2 = proj_ld_w16(w16, kt0 + 2, R, j);
    uint4 b3 = proj_ld_w16(w16, kt0 + 3, R, j);
#pragma unroll 1
    for (int t = 0; t < nkt; t += 4) {
      if (t >= 4) proj_bar_sync(5, NSYNC);
      *reinterpret_cast<uint4 *>(ring + (size_t)0 * NT * 16 + p * 16) = b0;
      if (t + 4 < nkt) b0 = proj_ld_w16(w16, kt0 + t + 4, R, j);
      proj_bar_arrive(1, NSYNC);
      if (t >= 4) proj_bar_sync(6, NSYNC);
      *reinterpret_cast<uint4 *>(ring + (size_t)1 * NT * 16 + p * 16) = b1;
      if (t + 5 < nkt) b1 = proj_ld_w16(w16, kt0 + t + 5, R, j);
      proj_bar_arrive(2, NSYNC);
      if (t >= 4) proj_bar_sync(7, NSYNC);
      *reinterpret_cast<uint4 *>(ring + (size_t)2 * NT * 16 + p * 16) = b2;
      if (t + 6 < nkt) b2 = proj_ld_w16(w16, kt0 + t + 6, R, j);
      proj_bar_arrive(3, NSYNC);
      if (t >= 4) proj_bar_sync(8, NSYNC);
      *reinterpret_cast<uint4 *>(ring + (size_t)3 * NT * 16 + p * 16) = b3;
      if (t + 7 < nkt) b3 = proj_ld_w16(w16, kt0 + t + 7, R, j);
      proj_bar_arrive(4, NSYNC);
    }
    return;
  }
  int const j = (int)blockIdx.x * NT + tid;
  float acc[M];
#pragma unroll
  for (int i = 0; i < M; i++) acc[i] = 0.f;
  int const jb = j >> 5;
  float const *const sprow = sp + (size_t)jb * (C / 32);
  for (int t = 0; t < nkt; ++t) {
    int const s = t & 3;
    proj_bar_sync(1 + s, NSYNC);
    uint4 const v = *reinterpret_cast<uint4 const *>(
        ring + (size_t)s * NT * 16 + tid * 16);
    if (t + 4 < nkt) proj_bar_arrive(5 + s, NSYNC);
    float const scale = sprow[(kt0 + t) >> 1];
    proj_accum_tile<M>(qsh, acc, v, scale, chunk, t * 16);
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

extern "C" int proj_launch_ws(const float *q, const uint8_t *w16, const float *sp,
                              float *partial, float *out, int M, int S, int R,
                              int C, int nt, void *stream) {
  int const chunk = C / S;
  if (C % S != 0 || chunk % 16 != 0 || R % nt != 0 || M < 1 || M > 6) return -2;
  if (nt != 128 || ((chunk >> 4) % 4) != 0 || (chunk >> 4) < 4) return -4;
  size_t const shmem = (size_t)M * chunk * sizeof(float) + (size_t)4 * nt * 16;
  if (shmem > 48 * 1024) return -3;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / nt, S);
#define PROJ_WS_LAUNCH(MM) \
  if (M == MM) proj_split_ws_kernel<MM, 128, 4><<<grid, 256, shmem, st>>>(q, w16, sp, partial, R, C, S);
  if (0) {}
  PROJ_WS_LAUNCH(1) else PROJ_WS_LAUNCH(2) else PROJ_WS_LAUNCH(3) else PROJ_WS_LAUNCH(4)
  else PROJ_WS_LAUNCH(5) else PROJ_WS_LAUNCH(6) else return -1;
#undef PROJ_WS_LAUNCH
  int const total = M * R;
  proj_combine_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, M, S, R);
  return (int)cudaGetLastError();
}

// DSV41_PROJ_FP8_WS_NT64 / _NT160: the same warp-specialised kernel instantiated with NT=64 (2 consumer +
// 2 producer warps, grid R/64 x S = 640 CTAs for S=8; fits one wave on 132 SMs at 5-6 CTAs/SM) or NT=160
// (5+5 warps, grid 32 x S = 320 CTAs for S=10, fits 3 CTAs/SM).  The producer/consumer arithmetic, the
// split count S (cuBLAS's chunk order) and the combine are unchanged, so the output bits are identical
// (checked by `python proj_fp8.py <ckpt>` -> TOTAL_BAD 0).  NT must be a multiple of 32.
#define PROJ_DEFINE_WS_NT(NAME, NTT, NTW) \
extern "C" int NAME(const float *q, const uint8_t *w16, const float *sp, \
                    float *partial, float *out, int M, int S, int R, \
                    int C, int nt, void *stream) { \
  int const chunk = C / S; \
  if (C % S != 0 || chunk % 16 != 0 || R % NTT != 0 || M < 1 || M > 6) return -2; \
  if (nt != NTT || ((chunk >> 4) % 4) != 0 || (chunk >> 4) < 4) return -4; \
  size_t const shmem = (size_t)M * chunk * sizeof(float) + (size_t)4 * NTT * 16; \
  if (shmem > 48 * 1024) return -3; \
  cudaStream_t st = (cudaStream_t)stream; \
  dim3 const grid(R / NTT, S); \
  if (0) {} \
  if (M == 1) proj_split_ws_kernel<1, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  else if (M == 2) proj_split_ws_kernel<2, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  else if (M == 3) proj_split_ws_kernel<3, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  else if (M == 4) proj_split_ws_kernel<4, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  else if (M == 5) proj_split_ws_kernel<5, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  else proj_split_ws_kernel<6, NTT, 4><<<grid, NTW, shmem, st>>>(q, w16, sp, partial, R, C, S); \
  int const total = M * R; \
  proj_combine_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, M, S, R); \
  return (int)cudaGetLastError(); \
}
PROJ_DEFINE_WS_NT(proj_launch_ws64, 64, 128)
PROJ_DEFINE_WS_NT(proj_launch_ws160, 160, 320)
#undef PROJ_DEFINE_WS_NT
