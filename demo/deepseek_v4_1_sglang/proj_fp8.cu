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
#include <stdlib.h>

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
// DSV41_PROJ_N4_OPT (proj_fp8.py, default ON since ar718 combo; env 0 disables): bit-identical register-lean fast path
// for the default split-K kernel.  proj_split_kernel<4,128> materialises all 16 converted
// weight floats (wv[16]) before the 4x4 fmaf sweep, on top of the four prefetched uint4
// tiles (16 regs) and the q tile (M float4 = 16 regs at M=4).  That live set does not fit
// the 40 registers ptxas keeps for M=4 (the ar717 nsys capture shows proj_split_kernel
// 40x8x128: 40 regs/thread at M=4, 84 us; 44 regs at M=2, 50 us; 56 regs at M=6, 67 us),
// so the prefetched weight loads are sunk and the cold-HBM post-verify projection loses
// memory-level parallelism.  Here each 4-k weight group is converted and consumed in
// place (12 fewer live floats), and __launch_bounds__(NT, 1) lets ptxas schedule for the
// real 2-3 CTAs/SM grid instead of the 7-CTA shared-memory occupancy cap.  The arithmetic
// per output column is unchanged: fp8x4_to_f32 (cvt.rn.f16x2.e4m3x2 -> f32 ->
// __fmul_rn(scale)) on the same bytes, then __fmaf_rn ascending in k from +0, the same
// S/chunk boundaries (S=8 for n=2..5, S=10 for n=6) and the same combine order, so every
// partial and output bit equals proj_split_kernel for M = 1..6.
template <int M>
__device__ __forceinline__ void proj_accum_tile_opt(float const *__restrict__ qsh,
                                                    float *acc, uint4 const v,
                                                    float const scale, int const chunk,
                                                    int const qbase) {
#pragma unroll
  for (int g = 0; g < 4; g++) {
    uint32_t const wg = (g == 0) ? v.x : (g == 1) ? v.y : (g == 2) ? v.z : v.w;
    float4 const a = fp8x4_to_f32(wg, scale);
    float4 qv[M];
#pragma unroll
    for (int i = 0; i < M; i++) {
      qv[i] = *reinterpret_cast<float4 const *>(
          qsh + (size_t)i * chunk + qbase + 4 * g);
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      float const w = kk == 0 ? a.x : kk == 1 ? a.y : kk == 2 ? a.z : a.w;
#pragma unroll
      for (int i = 0; i < M; i++) {
        float const qq = kk == 0 ? qv[i].x : kk == 1 ? qv[i].y : kk == 2 ? qv[i].z : qv[i].w;
        acc[i] = __fmaf_rn(qq, w, acc[i]);
      }
    }
  }
}

template <int M, int NT>
__global__ void __launch_bounds__(NT, 1) proj_split_kernel_opt(
    const float *__restrict__ q, const uint8_t *__restrict__ w16,
    const float *__restrict__ sp, float *__restrict__ partial,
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
    proj_accum_tile_opt<M>(qsh, acc, v, scale, chunk, t * 16);
  }
#else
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
    proj_accum_tile_opt<M>(qsh, acc, v0, s0, chunk, (t + 0) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v1, s1, chunk, (t + 1) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v2, s2, chunk, (t + 2) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v3, s3, chunk, (t + 3) * 16);
  }
#pragma unroll 1
  for (; t < nkt; ++t) {
    int const kt = kt0 + t;
    uint4 const v = *reinterpret_cast<uint4 const *>(
        w16 + ((size_t)kt * R + j) * 16);
    float const scale = sprow[kt >> 1];
    proj_accum_tile_opt<M>(qsh, acc, v, scale, chunk, t * 16);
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

extern "C" int proj_launch_opt(const float *q, const uint8_t *w16, const float *sp,
                               float *partial, float *out, int M, int S, int R,
                               int C, int nt, void *stream) {
  int const chunk = C / S;
  if (C % S != 0 || chunk % 16 != 0 || R % nt != 0 || M < 1 || M > 6) return -2;
  if (M * chunk * (int)sizeof(float) > 46 * 1024) return -3;
  if (nt != 64 && nt != 128) return -1;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / nt, S);
  size_t const shmem = (size_t)M * chunk * sizeof(float);
#define PROJ_OPT_LAUNCH(MM, NTT) \
  if (M == MM && nt == NTT) proj_split_kernel_opt<MM, NTT><<<grid, NTT, shmem, st>>>(q, w16, sp, partial, R, C, S);
#define PROJ_OPT_NT(MM) PROJ_OPT_LAUNCH(MM, 64) else PROJ_OPT_LAUNCH(MM, 128)
  if (0) {}
  PROJ_OPT_NT(1) else PROJ_OPT_NT(2) else PROJ_OPT_NT(3) else PROJ_OPT_NT(4) else PROJ_OPT_NT(5) else PROJ_OPT_NT(6)
  else return -1;
#undef PROJ_OPT_NT
#undef PROJ_OPT_LAUNCH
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

// ---------------------------------------------------------------------------
// DSV41_PROJ_FP8_CB (columns-per-thread register blocking) and DSV41_PROJ_FP8_TM
// (tile-major weight layout).  The kernel keeps the 128+128 = 256-thread
// warp-specialised shape (four consumer warps 0..3 and four producer warps 4..7,
// so every SMSP has one consumer and one producer warp), but each thread owns CB
// adjacent 128-column tiles: consumer tid p handles output columns
// (blockIdx.x*CB + c)*128 + p for c = 0..CB-1.  The q chunk is therefore loaded
// from shared memory once per tile and reused across CB columns (the LDS.128 q
// loads are the kernel's bottleneck for n >= 4: 24 per tile per column at M=6),
// while the per-column fmaf order (ascending k per split, split combine in
// ascending s) and the scale multiply are unchanged, so every partial bit is
// identical.  Grid is (R/(128*CB), S); shared ring holds 4 * 128*CB tiles.
// TM=1 reads weights from the tile-major layout [tile128][kt][128][16] built by
// proj_fp8.py when DSV41_PROJ_FP8_TM=1 (byte permutation only, same addresses
// per element, and a contiguous 2 KiB stride per CTA/tile).
#ifndef PROJ_TM_LAYOUT
#define PROJ_TM_LAYOUT 0
#endif

template <int M, int CB>
__device__ __forceinline__ void proj_accum_tile_cb(float const *__restrict__ qsh,
                                                   float acc[CB][M],
                                                   uint4 const v[CB],
                                                   float const sc[CB],
                                                   int const chunk, int const qbase) {
#pragma unroll
  for (int g = 0; g < 4; g++) {
    float4 qv[M];
#pragma unroll
    for (int i = 0; i < M; i++) {
      qv[i] = *reinterpret_cast<float4 const *>(qsh + (size_t)i * chunk + qbase + 4 * g);
    }
#pragma unroll
    for (int c = 0; c < CB; c++) {
      uint32_t const wg = (g == 0) ? v[c].x : (g == 1) ? v[c].y : (g == 2) ? v[c].z : v[c].w;
      float4 const a = fp8x4_to_f32(wg, sc[c]);
      float const wv[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        float const w = wv[kk];
#pragma unroll
        for (int i = 0; i < M; i++) {
          float const qq = (kk == 0) ? qv[i].x : (kk == 1) ? qv[i].y : (kk == 2) ? qv[i].z : qv[i].w;
          acc[c][i] = __fmaf_rn(qq, w, acc[c][i]);
        }
      }
    }
  }
}

template <int M, int NT, int NS, int CB, int TM>
__global__ void __launch_bounds__(2 * NT, (CB > 2 ? 1 : 2)) proj_split_ws_cb_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ w16,
    const float *__restrict__ sp, float *__restrict__ partial,
    int R, int C, int S) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int const tid = threadIdx.x;
  int const split = blockIdx.y;
  int const chunk = C / S;
  int const chunk4 = chunk >> 2;
  float *const qsh = reinterpret_cast<float *>(smem_raw);
  constexpr int W = NT * CB;             // output columns per CTA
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
    int const KTOT = C >> 4;
    size_t const stride = TM ? (size_t)NT * 16 : (size_t)R * 16;
    const uint8_t *base[CB];
#pragma unroll
    for (int c = 0; c < CB; c++) {
      int const tile = (int)blockIdx.x * CB + c;
      int const j = tile * NT + p;
      if (TM) base[c] = w16 + ((size_t)tile * KTOT * NT + p) * 16;
      else    base[c] = w16 + (size_t)j * 16;
    }
    uint4 b[4][CB];
#pragma unroll
    for (int u = 0; u < 4; u++) {
#pragma unroll
      for (int c = 0; c < CB; c++)
        b[u][c] = *reinterpret_cast<uint4 const *>(base[c] + (size_t)(kt0 + u) * stride);
    }
#pragma unroll 1
    for (int t = 0; t < nkt; t += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        if (t >= 4) proj_bar_sync(5 + u, NSYNC);
#pragma unroll
        for (int c = 0; c < CB; c++)
          *reinterpret_cast<uint4 *>(ring + ((size_t)(u * W + c * NT) + p) * 16) = b[u][c];
        if (t + 4 + u < nkt) {
#pragma unroll
          for (int c = 0; c < CB; c++)
            b[u][c] = *reinterpret_cast<uint4 const *>(base[c] + (size_t)(kt0 + t + 4 + u) * stride);
        }
        proj_bar_arrive(1 + u, NSYNC);
      }
    }
    return;
  }
  int j[CB];
  float const *sprow[CB];
#pragma unroll
  for (int c = 0; c < CB; c++) {
    j[c] = ((int)blockIdx.x * CB + c) * NT + tid;
    sprow[c] = sp + (size_t)(j[c] >> 5) * (C / 32);
  }
  float acc[CB][M];
#pragma unroll
  for (int c = 0; c < CB; c++)
#pragma unroll
    for (int i = 0; i < M; i++) acc[c][i] = 0.f;
  // Consecutive 16-k tiles t, t+1 share the same 32-k scale (kt0 is even).
  float sc[CB];
#pragma unroll
  for (int c = 0; c < CB; c++) sc[c] = sprow[c][kt0 >> 1];
#pragma unroll 1
  for (int t = 0; t < nkt; t++) {
    int const s = t & 3;
    proj_bar_sync(1 + s, NSYNC);
    uint4 v[CB];
#pragma unroll
    for (int c = 0; c < CB; c++)
      v[c] = *reinterpret_cast<uint4 const *>(ring + ((size_t)(s * W + c * NT) + tid) * 16);
    if (t + 4 < nkt) proj_bar_arrive(5 + s, NSYNC);
    proj_accum_tile_cb<M, CB>(qsh, acc, v, sc, chunk, t * 16);
    if ((t & 1) != 0 && t + 1 < nkt) {
      int const sk = (kt0 + t + 1) >> 1;
#pragma unroll
      for (int c = 0; c < CB; c++) sc[c] = sprow[c][sk];
    }
  }
#pragma unroll
  for (int c = 0; c < CB; c++)
#pragma unroll
    for (int i = 0; i < M; i++)
      partial[((size_t)split * M + i) * R + j[c]] = acc[c][i];
}

template <int M, int CBV, int TMV>
static inline void proj_ws_cb_set_attr_one() {
  cudaFuncSetAttribute(proj_split_ws_cb_kernel<M, 128, 4, CBV, TMV>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, 128 * 1024);
}

template <int CBV, int TMV>
static inline void proj_ws_cb_set_attr_cb() {
  proj_ws_cb_set_attr_one<1, CBV, TMV>();
  proj_ws_cb_set_attr_one<2, CBV, TMV>();
  proj_ws_cb_set_attr_one<3, CBV, TMV>();
  proj_ws_cb_set_attr_one<4, CBV, TMV>();
  proj_ws_cb_set_attr_one<5, CBV, TMV>();
  proj_ws_cb_set_attr_one<6, CBV, TMV>();
}

extern "C" int proj_prepare(void) {
  if constexpr (PROJ_TM_LAYOUT != 0) {
    proj_ws_cb_set_attr_cb<1, 1>();
    proj_ws_cb_set_attr_cb<2, 1>();
    proj_ws_cb_set_attr_cb<4, 1>();
  } else {
    proj_ws_cb_set_attr_cb<1, 0>();
    proj_ws_cb_set_attr_cb<2, 0>();
    proj_ws_cb_set_attr_cb<4, 0>();
  }
  return 0;
}

template <int M, int CBV, int TMV>
static inline void proj_ws_cb_launch_one(dim3 const grid, size_t const shmem, cudaStream_t const st,
                                         const float *q, const uint8_t *w16, const float *sp,
                                         float *partial, int R, int C, int S) {
  proj_split_ws_cb_kernel<M, 128, 4, CBV, TMV><<<grid, 256, shmem, st>>>(q, w16, sp, partial, R, C, S);
}

template <int CBV, int TMV>
static inline void proj_ws_cb_launch_m(int const M, dim3 const grid, size_t const shmem,
                                       cudaStream_t const st,
                                       const float *q, const uint8_t *w16, const float *sp,
                                       float *partial, int R, int C, int S) {
  switch (M) {
    case 1: proj_ws_cb_launch_one<1, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
    case 2: proj_ws_cb_launch_one<2, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
    case 3: proj_ws_cb_launch_one<3, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
    case 4: proj_ws_cb_launch_one<4, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
    case 5: proj_ws_cb_launch_one<5, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
    default: proj_ws_cb_launch_one<6, CBV, TMV>(grid, shmem, st, q, w16, sp, partial, R, C, S); break;
  }
}

extern "C" int proj_launch_ws2(const float *q, const uint8_t *w16, const float *sp,
                               float *partial, float *out, int M, int S, int R,
                               int C, int nt, int cb, int tm, void *stream) {
  int const chunk = C / S;
  if (C % S != 0 || chunk % 16 != 0 || M < 1 || M > 6 || nt != 128) return -2;
  if ((cb != 1 && cb != 2 && cb != 4) || tm != PROJ_TM_LAYOUT) return -4;
  if (((chunk >> 4) % 4) != 0 || (chunk >> 4) < 4) return -4;
  int const width = 128 * cb;
  if (R % width != 0) return -2;
  size_t const shmem = (size_t)M * chunk * sizeof(float) + (size_t)4 * width * 16;
  if (shmem > 128 * 1024) return -3;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / width, S);
  if constexpr (PROJ_TM_LAYOUT != 0) {
    if (cb == 1) proj_ws_cb_launch_m<1, 1>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
    else if (cb == 2) proj_ws_cb_launch_m<2, 1>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
    else proj_ws_cb_launch_m<4, 1>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
  } else {
    if (cb == 1) proj_ws_cb_launch_m<1, 0>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
    else if (cb == 2) proj_ws_cb_launch_m<2, 0>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
    else proj_ws_cb_launch_m<4, 0>(M, grid, shmem, st, q, w16, sp, partial, R, C, S);
  }
  int const total = M * R;
  proj_combine_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, M, S, R);
  return (int)cudaGetLastError();
}


// ---------------------------------------------------------------------------
// DSV41_POST_FIXED_OPT: fixed-shape device-n projection for the single fixed-shape post graph.
// One launch grid (R/128, 10) and fixed shared-memory size (max over n) serve every n = 2..6:
// every block derives k (leading accepted drafts, capped by cap_ptr when non-null) and n = k+1
// from the device argmax / draft ids at kernel entry (no separate kn/dispatch kernel), picks
// S = 10 for n == 6 else 8 (exactly splits(n)), exits immediately for n < 2 and for splits >= S,
// and runs the exact per-n template body (M = n) with runtime S.  The case bodies use
// proj_accum_tile_opt<M> (the default ar718 opt path, bit-identical to proj_accum_tile) and the
// kernel keeps proj_split_kernel_opt's __launch_bounds__(NT,1), so each partial bit and the
// sequential combine order are identical to the per-n projection.  Block (0,0) also writes
// k_dev/n_dev and advances HCNT by n; every main-stream kernel after proj reads the outputs
// (epilogue reads HCNT - n for the pre-increment history index).
template <int M, int NT>
__device__ __forceinline__ void proj_split_body_dyn(const float *__restrict__ q,
                                                    const uint8_t *__restrict__ w16,
                                                    const float *__restrict__ sp,
                                                    float *__restrict__ partial,
                                                    int R, int C, int S,
                                                    float *const qsh) {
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
    proj_accum_tile_opt<M>(qsh, acc, v, scale, chunk, t * 16);
  }
#else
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
    proj_accum_tile_opt<M>(qsh, acc, v0, s0, chunk, (t + 0) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v1, s1, chunk, (t + 1) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v2, s2, chunk, (t + 2) * 16);
    proj_accum_tile_opt<M>(qsh, acc, v3, s3, chunk, (t + 3) * 16);
  }
#pragma unroll 1
  for (; t < nkt; ++t) {
    int const kt = kt0 + t;
    uint4 const v = *reinterpret_cast<uint4 const *>(
        w16 + ((size_t)kt * R + j) * 16);
    float const scale = sprow[kt >> 1];
    proj_accum_tile_opt<M>(qsh, acc, v, scale, chunk, t * 16);
  }
#endif
#pragma unroll
  for (int i = 0; i < M; i++) {
    partial[((size_t)split * M + i) * R + j] = acc[i];
  }
}

// Same leading-equality scan and adaptive-row cap as dpost_dispatch_kernel/dpost_kn_kernel.
__device__ __forceinline__ int dpost_k_local(const void *__restrict__ out_ids, int out_i64,
                                             const void *__restrict__ draft_ids, int ndraft,
                                             const int32_t *__restrict__ cap_ptr) {
  int k = 0;
  for (int j = 0; j < ndraft; ++j) {
    long long o = out_i64 ? (long long)((const int64_t *)out_ids)[j]
                          : (long long)((const int32_t *)out_ids)[j];
    long long d = (long long)((const int64_t *)draft_ids)[j];
    if (o == d) ++k;
    else break;
  }
  if (cap_ptr) {
    int max_k = (int)cap_ptr[0] - 1;
    if (max_k < 0) max_k = 0;
    if (max_k > ndraft) max_k = ndraft;
    if (k > max_k) k = max_k;
  }
  return k;
}

template <int NT>
__global__ void __launch_bounds__(NT, 1) proj_split_dyn_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ w16,
    const float *__restrict__ sp, float *__restrict__ partial,
    const void *__restrict__ out_ids, int out_i64,
    const void *__restrict__ draft_ids, int ndraft,
    const int32_t *__restrict__ cap_ptr, int64_t *__restrict__ hcnt,
    int *__restrict__ k_dev, int *__restrict__ n_dev,
    int R, int C) {
  extern __shared__ float qsh[];
  __shared__ int s_n;
  if (threadIdx.x == 0) {
    int const k = dpost_k_local(out_ids, out_i64, draft_ids, ndraft, cap_ptr);
    int const n = k + 1;
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      *k_dev = k;
      *n_dev = n;
      *hcnt = *hcnt + (int64_t)n;
    }
    s_n = n;
  }
  __syncthreads();
  int const n = s_n;
  if (n < 2 || n > 6) return;
  int const S = (n == 6) ? 10 : 8;
  if ((int)blockIdx.y >= S) return;
  switch (n) {
    case 2: proj_split_body_dyn<2, NT>(q, w16, sp, partial, R, C, S, qsh); break;
    case 3: proj_split_body_dyn<3, NT>(q, w16, sp, partial, R, C, S, qsh); break;
    case 4: proj_split_body_dyn<4, NT>(q, w16, sp, partial, R, C, S, qsh); break;
    case 5: proj_split_body_dyn<5, NT>(q, w16, sp, partial, R, C, S, qsh); break;
    default: proj_split_body_dyn<6, NT>(q, w16, sp, partial, R, C, S, qsh); break;
  }
}

// DSV41_PROJ_DYN_OCC3 (default ON since ar740; env 0 disables): launch the fixed-shape dyn projection with 59392 B dynamic shared
// memory (opt-in configured once by proj_dyn_prepare) so every SM hosts at most 3 CTAs instead of 4.
// The 400-CTA grid then caps every SM at the balanced 3-CTA load even when the target reset fill tail
// leaves SMs partially busy at post launch (ar736 nsys: proj_split_dyn 62 us normally vs 52.9 us on the
// rare balanced launches; old proj_split_kernel_opt 52.6 us).  The kernel only uses the first 38400 B
// of qsh, so all arithmetic and outputs are unchanged.
static int g_proj_dyn_occ3 = 0;
extern "C" int proj_dyn_prepare() {
  g_proj_dyn_occ3 = 0;
  const char *e = getenv("DSV41_PROJ_DYN_OCC3");
  if (e != NULL && (e[0] == '\0' || (e[0] == '0' && e[1] == '\0'))) return 0;
  cudaError_t rc = cudaFuncSetAttribute((const void *)proj_split_dyn_kernel<128>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, 59392);
  if (rc != cudaSuccess) return (int)rc;
  g_proj_dyn_occ3 = 1;
  return 0;
}

__global__ void proj_combine_dyn_kernel(const float *__restrict__ partial,
                                        float *__restrict__ out,
                                        const int *__restrict__ n_dev, int R) {
  int const n = *n_dev;
  if (n < 2 || n > 6) return;
  int const M = n;
  int const S = (n == 6) ? 10 : 8;
  int const idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= M * R) return;
  int const j = idx % R, i = idx / R;
  float acc = partial[(size_t)i * R + j];
  for (int s = 1; s < S; s++) {
    acc = __fadd_rn(acc, partial[((size_t)s * M + i) * R + j]);
  }
  out[(size_t)i * R + j] = acc;
}

// DSV41_POST_COMBINE_SQUARE (default off): same combine arithmetic plus the exact torch-square product
// (__fmul_rn(acc, acc), identical to torch's elementwise square of proj_out) written to sq, removing the
// separate square kernel node from the fixed post graph.  Only rows < n are written; rows >= n are not
// read by the dyn epilogue (it indexes mean[min(t, n-1)]) or overwritten by the n=1/2/3 fixups.
__global__ void proj_combine_dyn_sq_kernel(const float *__restrict__ partial,
                                           float *__restrict__ out,
                                           float *__restrict__ sq,
                                           const int *__restrict__ n_dev, int R) {
  int const n = *n_dev;
  if (n < 2 || n > 6) return;
  int const M = n;
  int const S = (n == 6) ? 10 : 8;
  int const idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= M * R) return;
  int const j = idx % R, i = idx / R;
  float acc = partial[(size_t)i * R + j];
  for (int s = 1; s < S; s++) {
    acc = __fadd_rn(acc, partial[((size_t)s * M + i) * R + j]);
  }
  out[(size_t)i * R + j] = acc;
  sq[(size_t)i * R + j] = __fmul_rn(acc, acc);
}

// Fixed launch shape: grid (R/nt, 10), nt = 128, shmem = max over n of M*chunk(n)*4.
// Partial layout matches the per-n split kernel: partial[((split*n + i)*R + j)].
extern "C" int proj_launch_dyn(const float *q, const uint8_t *w16, const float *sp,
                               float *partial, float *out,
                               const void *out_ids, int out_i64,
                               const void *draft_ids, int ndraft,
                               const int32_t *cap_ptr, int64_t *hcnt,
                               int *k_dev, int *n_dev,
                               int R, int C, int nt, void *stream) {
  if (!q || !w16 || !sp || !partial || !out || !out_ids || !draft_ids ||
      !hcnt || !k_dev || !n_dev) return -100;
  if (nt != 128 || R % nt != 0 || C % 16 != 0) return -2;
  if ((C / 8) % 16 != 0 || (C / 10) % 16 != 0) return -2;
  if (ndraft <= 0 || ndraft > 5) return -100;
  size_t const shmem8 = (size_t)5 * (size_t)(C / 8) * sizeof(float);
  size_t const shmem10 = (size_t)6 * (size_t)(C / 10) * sizeof(float);
  size_t const shmem_req = shmem8 > shmem10 ? shmem8 : shmem10;
  if (shmem_req > 48 * 1024) return -3;
  size_t const shmem = g_proj_dyn_occ3 ? (size_t)59392 : shmem_req;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / nt, 10);
  proj_split_dyn_kernel<128><<<grid, 128, shmem, st>>>(q, w16, sp, partial, out_ids, out_i64,
                                                      draft_ids, ndraft, cap_ptr, hcnt,
                                                      k_dev, n_dev, R, C);
  int const total = 6 * R;
  proj_combine_dyn_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, n_dev, R);
  return (int)cudaGetLastError();
}

// DSV41_POST_COMBINE_SQUARE: proj_launch_dyn with the combine also writing sq = proj_out*proj_out.
extern "C" int proj_launch_dyn_sq(const float *q, const uint8_t *w16, const float *sp,
                                  float *partial, float *out, float *sq,
                                  const void *out_ids, int out_i64,
                                  const void *draft_ids, int ndraft,
                                  const int32_t *cap_ptr, int64_t *hcnt,
                                  int *k_dev, int *n_dev,
                                  int R, int C, int nt, void *stream) {
  if (!q || !w16 || !sp || !partial || !out || !sq || !out_ids || !draft_ids ||
      !hcnt || !k_dev || !n_dev) return -100;
  if (nt != 128 || R % nt != 0 || C % 16 != 0) return -2;
  if ((C / 8) % 16 != 0 || (C / 10) % 16 != 0) return -2;
  if (ndraft <= 0 || ndraft > 5) return -100;
  size_t const shmem8 = (size_t)5 * (size_t)(C / 8) * sizeof(float);
  size_t const shmem10 = (size_t)6 * (size_t)(C / 10) * sizeof(float);
  size_t const shmem_req = shmem8 > shmem10 ? shmem8 : shmem10;
  if (shmem_req > 48 * 1024) return -3;
  size_t const shmem = g_proj_dyn_occ3 ? (size_t)59392 : shmem_req;
  cudaStream_t st = (cudaStream_t)stream;
  dim3 const grid(R / nt, 10);
  proj_split_dyn_kernel<128><<<grid, 128, shmem, st>>>(q, w16, sp, partial, out_ids, out_i64,
                                                      draft_ids, ndraft, cap_ptr, hcnt,
                                                      k_dev, n_dev, R, C);
  int const total = 6 * R;
  proj_combine_dyn_sq_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, sq, n_dev, R);
  return (int)cudaGetLastError();
}
