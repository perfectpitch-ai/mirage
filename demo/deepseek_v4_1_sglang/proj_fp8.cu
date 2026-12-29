// Bit-exact fp8 replacement for the post-verify cuBLAS projection (accepted rows n >= 2).
// W = e4m3 [R,C] with per-32x32 fp32 block scales. The accumulation order is the one cuBLAS uses for this shape
// (M=6: 10 K-chunks of 1536; M=2..5: 8 chunks of 1920): per chunk a sequential fmaf chain ascending in k from +0,
// then the partials combined by sequential fp32 adds p0 + p1 + ... The output is bit-identical to q @ W.t() (fp32 W).
// Contract: q [M][C] fp32; w16 [(kt*R + j)*16 + k16] = W[j][16*kt + k16]; sp [(j/32)*(C/32) + k/32] fp32;
// partial [S*M][R] fp32; out [M][R] fp32.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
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
// DSV41_PROJ_FP8_MMA: tensor-core post-verify projection (Hopper mma.sync).
//
// Each warp handles one 32-row output-column group (jgroup = blockIdx.x) and one
// K split (blockIdx.y): two 16-row weight tiles that share one fp32 block scale
// sp[jgroup][k32] (the checkpoint's 32x32 scale blocks).  One k32 chunk is two
// m16n8k16 f16 tensor-core MMAs (A = e4m3 weight bytes converted exactly to f16:
// bytes 0,1 of each 4-byte word for the first MMA, bytes 2,3 for the second;
// B = up to 6 q tokens padded to the MMA's 8 columns - cols >= M are zero),
// accumulated in fp32 and scaled by the block scale.  q is carried as a
// two-term f16 split (hi + lo: ~2^-22 relative error, ~fp32 fidelity) with a
// fixed 2^-2 exponent pre-scale folded into the weight scale (exact power of
// two), so no per-token q scales are needed.  Partials have the same
// [S][M][R] layout and the same proj_combine_kernel as the scalar kernels.
//
// Weight layout wm (built by proj_fp8.py when DSV41_PROJ_FP8_MMA=1):
//   [j16 = R/16][k32 = C/32][lane = 32][16 bytes]
//   lane l = 4*gid + tig; the 4 words a0,a1,a2,a3 (bytes ascending in k):
//     a0 = W[16*j16 + gid,     32*k32 + 4*tig + 0..3]
//     a1 = W[16*j16 + 8 + gid, 32*k32 + 4*tig + 0..3]
//     a2 = W[16*j16 + gid,     32*k32 + 16 + 4*tig + 0..3]
//     a3 = W[16*j16 + 8 + gid, 32*k32 + 16 + 4*tig + 0..3]
// (the mma.sync e4m3 m16n8k32 A-fragment byte order of hop_mx_gemm /
// gemm_fp8_tile.cuh; each (j16, k32) block is 512 contiguous bytes).
#define PROJ_MMA_QPRE 0.25f      // q exponent pre-scale 2^-2 (exact; folded into ws as *4)
#define PROJ_MMA_QPOST 4.0f
#define PROJ_MMA_QCLAMP 200000.f // |q| * QPRE <= 50000 < 65504 (f16 max)

__device__ __forceinline__ uint4 proj_mma_ldw(const uint8_t *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// One 32-bit word (4 e4m3 bytes, low byte first) -> its two f16x2 halves: the
// same conversion mma.sync.m16n8k32.e4m3 emits (F2FP.F16.E4M3.UNPACK_B / .H1).
__device__ __forceinline__ void proj_mma_cvt_e4m3x4(uint32_t w, uint32_t &lo,
                                                     uint32_t &hi) {
  asm("{\n.reg .b16 bl, bh;\nmov.b32 {bl, bh}, %2;\n"
      "cvt.rn.f16x2.e4m3x2 %0, bl;\ncvt.rn.f16x2.e4m3x2 %1, bh;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
}

template <bool ACC>
__device__ __forceinline__ void proj_mma_f16(float (&c)[4], uint32_t const a0,
                                             uint32_t const a1, uint32_t const a2,
                                             uint32_t const a3, uint32_t const b0,
                                             uint32_t const b1) {
  if (!ACC) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
}

__device__ __forceinline__ float proj_mma_qscale(float x) {
  x = x > PROJ_MMA_QCLAMP ? PROJ_MMA_QCLAMP : x;
  x = x < -PROJ_MMA_QCLAMP ? -PROJ_MMA_QCLAMP : x;
  return x * PROJ_MMA_QPRE;
}

// q value pair (fp32) -> hi/lo f16x2 words (pre-scaled by QPRE, clamped).
__device__ __forceinline__ void proj_mma_qpair(float a, float b, uint32_t &hi,
                                               uint32_t &lo) {
  a = proj_mma_qscale(a);
  b = proj_mma_qscale(b);
  __half2 const h = __floats2half2_rn(a, b);
  float2 const hf = __half22float2(h);
  __half2 const l = __floats2half2_rn(a - hf.x, b - hf.y);
  hi = *reinterpret_cast<uint32_t const *>(&h);
  lo = *reinterpret_cast<uint32_t const *>(&l);
}

// q fragment for one k32 chunk: q0 = k 4*tig + 0..3, q1 = k 16+4*tig + 0..3 of
// this lane's token column gid.  B-fragment registers for the two f16 MMAs
// (first MMA: q bytes 0,1; second MMA: q bytes 2,3), hi and lo terms.
__device__ __forceinline__ void proj_mma_qfrag(
    float4 const q0, float4 const q1, uint32_t &bh_lo0, uint32_t &bh_lo1,
    uint32_t &bh_hi0, uint32_t &bh_hi1, uint32_t &bl_lo0, uint32_t &bl_lo1,
    uint32_t &bl_hi0, uint32_t &bl_hi1) {
  proj_mma_qpair(q0.x, q0.y, bh_lo0, bl_lo0); // k 4*tig + {0,1}  -> B reg0, 1st MMA
  proj_mma_qpair(q1.x, q1.y, bh_lo1, bl_lo1); // k 16+4*tig+{0,1} -> B reg1, 1st MMA
  proj_mma_qpair(q0.z, q0.w, bh_hi0, bl_hi0); // k 4*tig + {2,3}  -> B reg0, 2nd MMA
  proj_mma_qpair(q1.z, q1.w, bh_hi1, bl_hi1); // k 16+4*tig+{2,3} -> B reg1, 2nd MMA
}

// One 16-row weight tile x one k32 chunk: d = W8 * (q_hi + q_lo) over the 32 k
// (two f16 MMA pairs), then acc += d * ws.  C layout per lane:
// acc[0]=(r0,c0), acc[1]=(r0,c1), acc[2]=(r1,c0), acc[3]=(r1,c1) with
// r0 = jbase+gid, r1 = r0+8, c0 = 2*tig, c1 = 2*tig+1 (token columns).
__device__ __forceinline__ void proj_mma_tile(
    float (&acc)[4], uint4 const w, float const ws, uint32_t const bh_lo0,
    uint32_t const bh_lo1, uint32_t const bh_hi0, uint32_t const bh_hi1,
    uint32_t const bl_lo0, uint32_t const bl_lo1, uint32_t const bl_hi0,
    uint32_t const bl_hi1) {
  uint32_t alo[4], ahi[4];
  proj_mma_cvt_e4m3x4(w.x, alo[0], ahi[0]);
  proj_mma_cvt_e4m3x4(w.y, alo[1], ahi[1]);
  proj_mma_cvt_e4m3x4(w.z, alo[2], ahi[2]);
  proj_mma_cvt_e4m3x4(w.w, alo[3], ahi[3]);
  float dh[4], dl[4];
  proj_mma_f16<false>(dh, alo[0], alo[1], alo[2], alo[3], bh_lo0, bh_lo1);
  proj_mma_f16<true>(dh, ahi[0], ahi[1], ahi[2], ahi[3], bh_hi0, bh_hi1);
  proj_mma_f16<false>(dl, alo[0], alo[1], alo[2], alo[3], bl_lo0, bl_lo1);
  proj_mma_f16<true>(dl, ahi[0], ahi[1], ahi[2], ahi[3], bl_hi0, bl_hi1);
  acc[0] = __fmaf_rn(dh[0] + dl[0], ws, acc[0]);
  acc[1] = __fmaf_rn(dh[1] + dl[1], ws, acc[1]);
  acc[2] = __fmaf_rn(dh[2] + dl[2], ws, acc[2]);
  acc[3] = __fmaf_rn(dh[3] + dl[3], ws, acc[3]);
}

__device__ __forceinline__ void proj_mma_load(
    int const kk, uint8_t const *__restrict__ wb0, uint8_t const *__restrict__ wb1,
    float const *__restrict__ qrow, float const *__restrict__ sprow,
    int const gid, int const M, int const tig, uint4 &w0, uint4 &w1,
    float4 &q0, float4 &q1, float &ws) {
  size_t const off = (size_t)kk * 512u;
  w0 = proj_mma_ldw(wb0 + off);
  w1 = proj_mma_ldw(wb1 + off);
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 b = a;
  if (gid < M) {
    float const *const p = qrow + (size_t)kk * 32u + 4 * tig;
    a = *reinterpret_cast<float4 const *>(p);
    b = *reinterpret_cast<float4 const *>(p + 16);
  }
  q0 = a;
  q1 = b;
  ws = sprow[kk] * PROJ_MMA_QPOST;
}

template <int M>
__global__ void __launch_bounds__(32, 16) proj_mma_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ wm,
    const float *__restrict__ sp, float *__restrict__ partial,
    int R, int C, int S) {
  int const lane = (int)threadIdx.x & 31;
  int const gid = lane >> 2, tig = lane & 3;
  int const jg = (int)blockIdx.x;
  int const split = (int)blockIdx.y;
  int const K32 = C >> 5;
  int const nkt = K32 / S;                // even, >= 2 (checked by launcher)
  int const k32_0 = split * nkt;
  uint8_t const *const wb0 =
      wm + ((size_t)(2 * jg) * K32 + k32_0) * 512u + (size_t)lane * 16u;
  uint8_t const *const wb1 = wb0 + (size_t)K32 * 512u;
  float const *const qrow =
      (gid < M) ? (q + (size_t)gid * C + (size_t)k32_0 * 32u) : q;
  float const *const sprow = sp + (size_t)jg * K32 + k32_0;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 w0a, w1a, w0b, w1b;
  float4 q0a, q1a, q0b, q1b;
  float wsa, wsb;
  proj_mma_load(0, wb0, wb1, qrow, sprow, gid, M, tig, w0a, w1a, q0a, q1a, wsa);
  proj_mma_load(1, wb0, wb1, qrow, sprow, gid, M, tig, w0b, w1b, q0b, q1b, wsb);
#pragma unroll 1
  for (int kk = 0; kk < nkt; kk += 2) {
    {
      uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
      proj_mma_qfrag(q0a, q1a, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc0, w0a, wsa, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc1, w1a, wsa, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    }
    if (kk + 2 < nkt)
      proj_mma_load(kk + 2, wb0, wb1, qrow, sprow, gid, M, tig, w0a, w1a, q0a, q1a, wsa);
    {
      uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
      proj_mma_qfrag(q0b, q1b, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc0, w0b, wsb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc1, w1b, wsb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    }
    if (kk + 3 < nkt)
      proj_mma_load(kk + 3, wb0, wb1, qrow, sprow, gid, M, tig, w0b, w1b, q0b, q1b, wsb);
  }
  int const jbase = jg * 32;
  int const c0 = 2 * tig, c1 = c0 + 1;
  if (c0 < M) {
    float *const row = partial + ((size_t)split * M + c0) * R;
    row[jbase + gid] = acc0[0];
    row[jbase + gid + 8] = acc0[2];
    row[jbase + 16 + gid] = acc1[0];
    row[jbase + 24 + gid] = acc1[2];
  }
  if (c1 < M) {
    float *const row = partial + ((size_t)split * M + c1) * R;
    row[jbase + gid] = acc0[1];
    row[jbase + gid + 8] = acc0[3];
    row[jbase + 16 + gid] = acc1[1];
    row[jbase + 24 + gid] = acc1[3];
  }
}

// proj_launch_mma: q fp32 [>=M][C]; wm packed weight (layout above); sp
// [R/32][C/32] fp32; partial [>=S*M][R]; out [>=M][R].  Returns 0 on success,
// -2 bad shape, -4 ineligible split count.  nt is unused (API parity with the
// proj_launch family).
extern "C" int proj_launch_mma(const float *q, const uint8_t *wm, const float *sp,
                               float *partial, float *out, int M, int S, int R,
                               int C, int nt, void *stream) {
  (void)nt;
  if (M < 1 || M > 6) return -2;
  if (R <= 0 || (R & 31) != 0 || C <= 0 || (C & 31) != 0) return -2;
  int const K32 = C >> 5;
  if (S < 1 || (K32 % S) != 0) return -4;
  int const nkt = K32 / S;
  if (nkt < 2 || (nkt & 1) != 0) return -4;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid(R >> 5, S);
  switch (M) {
    case 1: proj_mma_kernel<1><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 2: proj_mma_kernel<2><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 3: proj_mma_kernel<3><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 4: proj_mma_kernel<4><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 5: proj_mma_kernel<5><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    default: proj_mma_kernel<6><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
  }
  int const total = M * R;
  proj_combine_kernel<<<(total + 255) / 256, 256, 0, st>>>(partial, out, M, S, R);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_POST_CHAIN_FUSE (default off): fused post-projection RMS epilogue.
// Replaces the torch square + mean kernels of `mx.square().mean(-1, keepdim=True)`
// AND the Triton `_pc_epilogue_kernel` with ONE CUDA kernel that reproduces
// both bit-exactly.
//
// (1) mean == ATen's CUDA reduce_kernel for the contiguous [n, 5120] fp32
//     last-dim mean (MeanOps<float,float,float,float>, vt0 = input_vec_size =
//     4, vectorize_input = true; the mangled symbol in libtorch_cuda.so is
//     ...MeanOpsI...Lj...Li4ELi4E...).  For n = 1..6 the derived and observed
//     launch config is: block_width W = 512 (n = 1), 256 (n = 2, 3), 128
//     (n = 4, 5, 6); input_mult[0] = 1, step_input = W; no block_y_reduce and
//     no global_reduce (split_across_warps is false for all n <= 6).  Per row:
//       - thread tx in [0, W): value_list[0..3] accumulate the 4 lanes of the
//         float4 at element 4*(tx + k*W), k ascending while tx + k*W < 1280
//         (the square is rounded to fp32 before the add: no FMA contraction);
//       - value = ((v0 + v1) + v2) + v3  (all __fadd_rn);
//       - shared-memory tree: for off = W/2 .. 32: sh[tx] += sh[tx + off];
//       - warp-0 __shfl_down_sync tree offsets 16, 8, 4, 2, 1 (__fadd_rn);
//       - project: mean = __fmul_rn(lane0_sum, factor),
//         factor = (float)n / (float)(n * 5120)  (= 0x394ccccd for n = 1..6).
// (2) epilogue, bit-identical to the Triton kernel's math:
//       inv = libdevice.rsqrt(mean + EPS) == __nv_rsqrtf == rsqrt.approx.f32
//             (libdevice.10.bc is byte-identical between Triton and CUDA;
//             normal inputs give the same bits for the ftz/non-ftz branch);
//       y   = ((v * inv) * w).to(tl.bfloat16)
//           == cvt.rn.bf16.f32(__fmul_rn(__fmul_rn(v, inv), w));
//     stores XF[t], KV_XF[t] (all t < T), KV_POS[t] = pos_dev[0] + min(t,n-1)
//     when kv_copy, and MX[t] for t < n; rows t >= n reuse row n-1 as the
//     Triton (T, HID/512) grid did.
// Grid: T blocks (block t = output row t).  blockDim = 512 threads: the mean
// tree uses the first W(n) threads (whole warps, mirroring ATen's
// block_width), the epilogue all 512 (2-3 float4 per thread).
// No synchronization change: launched on the same stream where the torch
// square + mean + Triton epilogue ran; no PDL attributes involved.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float post_rms_rsqrt_approx(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

template <int W>
__global__ void __launch_bounds__(512) post_rms_epilogue_kernel(
    const float *__restrict__ prod, const float *__restrict__ mn_w,
    const int *__restrict__ pos_dev, __nv_bfloat16 *__restrict__ mx,
    __nv_bfloat16 *__restrict__ xf, __nv_bfloat16 *__restrict__ kv_xf,
    int *__restrict__ kv_pos, int const n, int const T, float const eps,
    int const kv_copy) {
  constexpr int HID = 5120;
  constexpr int NV4 = HID / 4;  // 1280 float4 chunks
  constexpr int BLOCK = 512;
  int const tx = (int)threadIdx.x;
  int const t = (int)blockIdx.x;
  int const rs = t < n ? t : n - 1;
  __shared__ float sh[BLOCK];
  float val = 0.f;
  if (tx < W) {
    float const *const src = prod + (size_t)rs * HID;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
    for (int it = 0; it < (NV4 + W - 1) / W; ++it) {
      int const idx = tx + it * W;
      if (idx < NV4) {
        float4 const x = *reinterpret_cast<float4 const *>(src + 4 * idx);
        v0 = __fadd_rn(v0, __fmul_rn(x.x, x.x));
        v1 = __fadd_rn(v1, __fmul_rn(x.y, x.y));
        v2 = __fadd_rn(v2, __fmul_rn(x.z, x.z));
        v3 = __fadd_rn(v3, __fmul_rn(x.w, x.w));
      }
    }
    val = __fadd_rn(__fadd_rn(__fadd_rn(v0, v1), v2), v3);
    sh[tx] = val;
  }
#pragma unroll
  for (int off = W / 2; off >= 32; off >>= 1) {
    __syncthreads();
    if (tx < off) {
      float const other = sh[tx + off];
      val = __fadd_rn(val, other);
      sh[tx] = val;
    }
  }
  __syncthreads();
  if (tx < 32) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float const other = __shfl_down_sync(0xffffffffu, val, off);
      val = __fadd_rn(val, other);
    }
  }
  if (tx == 0) {
    float const factor = __fdiv_rn((float)n, (float)((long long)n * HID));
    float const mean = __fmul_rn(val, factor);
    sh[0] = post_rms_rsqrt_approx(__fadd_rn(mean, eps));
  }
  __syncthreads();
  float const inv = sh[0];
  float const *const prow = prod + (size_t)rs * HID;
  __nv_bfloat16 *const xf_row = xf + (size_t)t * HID;
  __nv_bfloat16 *const kv_row = kv_xf + (size_t)t * HID;
  __nv_bfloat16 *const mx_row = mx + (size_t)t * HID;
  bool const do_mx = t < n;
#pragma unroll
  for (int it = 0; it < (NV4 + BLOCK - 1) / BLOCK; ++it) {
    int const idx = tx + it * BLOCK;
    if (idx < NV4) {
      float4 const v = *reinterpret_cast<float4 const *>(prow + 4 * idx);
      float4 const w = *reinterpret_cast<float4 const *>(mn_w + 4 * idx);
      __nv_bfloat16 const y0 =
          __float2bfloat16_rn(__fmul_rn(__fmul_rn(v.x, inv), w.x));
      __nv_bfloat16 const y1 =
          __float2bfloat16_rn(__fmul_rn(__fmul_rn(v.y, inv), w.y));
      __nv_bfloat16 const y2 =
          __float2bfloat16_rn(__fmul_rn(__fmul_rn(v.z, inv), w.z));
      __nv_bfloat16 const y3 =
          __float2bfloat16_rn(__fmul_rn(__fmul_rn(v.w, inv), w.w));
      uint2 const pack = make_uint2(
          (uint32_t)__bfloat16_as_ushort(y0) |
              ((uint32_t)__bfloat16_as_ushort(y1) << 16),
          (uint32_t)__bfloat16_as_ushort(y2) |
              ((uint32_t)__bfloat16_as_ushort(y3) << 16));
      *reinterpret_cast<uint2 *>(xf_row + 4 * idx) = pack;
      if (kv_copy) *reinterpret_cast<uint2 *>(kv_row + 4 * idx) = pack;
      if (do_mx) *reinterpret_cast<uint2 *>(mx_row + 4 * idx) = pack;
    }
  }
  if (tx == 0 && kv_copy) {
    kv_pos[t] = pos_dev[0] + rs;
  }
}

extern "C" int post_rms_epilogue_launch(
    const float *prod, const float *mn_w, const int *pos_dev, void *mx,
    void *xf, void *kv_xf, int *kv_pos, int n, int T, int HID, float eps,
    int kv_copy, void *stream) {
  if (HID != 5120 || T < 1 || T > 1024 || n < 1 || n > 6) return -2;
  if ((uintptr_t)prod % 16u || (uintptr_t)mn_w % 16u) return -3;
  if ((uintptr_t)mx % 8u || (uintptr_t)xf % 8u || (uintptr_t)kv_xf % 8u) return -3;
  if ((uintptr_t)kv_pos % 4u || (uintptr_t)pos_dev % 4u) return -3;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid((unsigned int)T);
  __nv_bfloat16 *const mo = reinterpret_cast<__nv_bfloat16 *>(mx);
  __nv_bfloat16 *const xo = reinterpret_cast<__nv_bfloat16 *>(xf);
  __nv_bfloat16 *const ko = reinterpret_cast<__nv_bfloat16 *>(kv_xf);
  if (n == 1) {
    post_rms_epilogue_kernel<512><<<grid, 512, 0, st>>>(
        prod, mn_w, pos_dev, mo, xo, ko, kv_pos, n, T, eps, kv_copy);
  } else if (n <= 3) {
    post_rms_epilogue_kernel<256><<<grid, 512, 0, st>>>(
        prod, mn_w, pos_dev, mo, xo, ko, kv_pos, n, T, eps, kv_copy);
  } else {
    post_rms_epilogue_kernel<128><<<grid, 512, 0, st>>>(
        prod, mn_w, pos_dev, mo, xo, ko, kv_pos, n, T, eps, kv_copy);
  }
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD (default off): TP8 column shard of the post-verify MMA
// projection.  Each rank runs proj_mma_kernel<M> with R = R_local = 640 on its
// own packed weight slice ([j16_local][k32][lane][16 B]: byte-identical to the
// corresponding rows of the full [R_global/16] layout) into local partials
// [S*M][R_local].  proj_launch_mma_split launches the split kernel only (no
// combine).  proj_combine_push_launch combines the S partials in the exact
// ascending-s __fadd_rn order of proj_combine_kernel (per-element bits equal to
// the full-R proj_mma_kernel + proj_combine_kernel output for those columns)
// and pushes the combined [M][R_local] slice into every rank's symmetric
// [rows][R_global] buffer at col_off = rank*R_local via P2P-mapped pointers.
//
// Ordering: sync_mode == 1 uses an in-kernel release/acquire flag epoch:
// after all data stores every thread issues __threadfence_system() and the CTA
// syncs; thread 0 takes a monotone epoch (this rank's device counter bumped
// once per launch -- every rank runs the same launch sequence, including the
// startup precapture warm-ups), publishes it with st.release.sys to
// flags[my_rank] in its own and every peer buffer, spins with ld.acquire.sys
// on the local flags[0..world-1] until all equal the epoch, then
// fence.acq_rel.sys.  sync_mode == 0 only pushes; the caller orders ranks with
// the symmetric hdl.barrier (opt451 pattern).
__device__ __forceinline__ void proj_shard_st_release_u32(uint32_t *p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t proj_shard_ld_acquire_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__global__ void proj_combine_push_kernel(const float *__restrict__ partial,
                                         const long long *__restrict__ peer_ptrs,
                                         float *__restrict__ out_local,
                                         int *__restrict__ epoch_ctr,
                                         int M, int S, int R_local, int R_global,
                                         int col_off, int my_rank, int world,
                                         int rows, int sync_mode) {
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const dst_off = (size_t)i * R_global + col_off + j;
    *reinterpret_cast<float4 *>(out_local + dst_off) = acc;
    for (int r = 0; r < world; r++) {
      if (r == my_rank) continue;
      float *dp = reinterpret_cast<float *>(static_cast<uintptr_t>(peer_ptrs[r])) + dst_off;
      *reinterpret_cast<float4 *>(dp) = acc;
    }
  }
  __threadfence_system();
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    int const epoch = *epoch_ctr + 1;
    *epoch_ctr = epoch;
    size_t const flags_off = (size_t)rows * R_global * 4u;
    uint8_t *const local_bytes = reinterpret_cast<uint8_t *>(out_local);
    for (int r = 0; r < world; r++) {
      uint8_t *base = (r == my_rank) ? local_bytes
          : reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(peer_ptrs[r]));
      proj_shard_st_release_u32(
          reinterpret_cast<uint32_t *>(base + flags_off) + my_rank, (uint32_t)epoch);
    }
    uint32_t *const local_flags = reinterpret_cast<uint32_t *>(local_bytes + flags_off);
    for (int r = 0; r < world; r++) {
      while (proj_shard_ld_acquire_u32(local_flags + r) != (uint32_t)epoch) { }
    }
    asm volatile("fence.acq_rel.sys;" ::: "memory");
  }
}

extern "C" int proj_launch_mma_split(const float *q, const uint8_t *wm, const float *sp,
                                     float *partial, int M, int S, int R, int C,
                                     void *stream) {
  if (M < 1 || M > 6) return -2;
  if (R <= 0 || (R & 31) != 0 || C <= 0 || (C & 31) != 0) return -2;
  int const K32 = C >> 5;
  if (S < 1 || (K32 % S) != 0) return -4;
  int const nkt = K32 / S;
  if (nkt < 2 || (nkt & 1) != 0) return -4;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid(R >> 5, S);
  switch (M) {
    case 1: proj_mma_kernel<1><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 2: proj_mma_kernel<2><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 3: proj_mma_kernel<3><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 4: proj_mma_kernel<4><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    case 5: proj_mma_kernel<5><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
    default: proj_mma_kernel<6><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S); break;
  }
  return (int)cudaGetLastError();
}

extern "C" int proj_combine_push_launch(const float *partial,
                                        const long long *peer_ptrs,
                                        float *out_local, int *epoch_ctr,
                                        int M, int S, int R_local, int R_global,
                                        int col_off, int my_rank, int world,
                                        int rows, int sync_mode, int threads, void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_kernel<<<1, threads, 0, st>>>(partial, peer_ptrs, out_local, epoch_ctr,
                                                  M, S, R_local, R_global, col_off, my_rank,
                                                  world, rows, sync_mode);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD fast push (v2, default when DSV41_PROJ_MMA_SHARD_PUSH=multi):
// one CTA per destination rank d = blockIdx.x (grid = world = 8 CTAs), 256-512
// threads, all launched on the same stream.  CTA d combines this rank's local
// partials (same bit-exact ascending-s chain) and writes the [M][R_local] slice
// into destination d's buffer (out_local for d == my_rank, peer_ptrs[d]
// otherwise) at col_off = my_rank * R_local; so the 7 outbound P2P slices are
// written in parallel from 7 SMs instead of serially from one CTA, and each
// CTA's __threadfence_system() drains only its single destination's stores.
//
// Flags: CTA d publishes flags[my_rank] = epoch in destination d's flag area
// with st.release.sys (after its data stores + per-thread threadfence_system +
// __syncthreads).  Only destination d == my_rank's local CTA spins on the local
// flags[0..world-1] with ld.acquire.sys until all equal epoch, then
// fence.acq_rel.sys; its kernel completion orders the epilogue.  Epoch is
// derived without inter-CTA sync from one atomicAdd per CTA on the rank-local
// counter: slot = atomicAdd(epoch_ctr, 1); epoch = slot / world + 1.  Every
// launch has exactly world CTAs, so all get slots [k*world, k*world+world-1]
// and the same epoch k+1 (starts at 1 against the zeroed flags, works across
// CUDA graph replays and the precapture warm-up launches).
// sync_mode == 0 pushes only (no atomic/flags); caller orders via hdl.barrier.
__global__ void proj_combine_push_dest_kernel(const float *__restrict__ partial,
                                              const long long *__restrict__ peer_ptrs,
                                              float *__restrict__ out_local,
                                              int *__restrict__ epoch_ctr,
                                              int M, int S, int R_local, int R_global,
                                              int col_off, int my_rank, int world,
                                              int rows, int sync_mode) {
  int const dest = (int)blockIdx.x;
  uint8_t *const dest_bytes = (dest == my_rank)
      ? reinterpret_cast<uint8_t *>(out_local)
      : reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(peer_ptrs[dest]));
  float *const dest_f = reinterpret_cast<float *>(dest_bytes);
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  bool wrote = false;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const dst_off = (size_t)i * R_global + col_off + j;
    *reinterpret_cast<float4 *>(dest_f + dst_off) = acc;
    wrote = true;
  }
  if (wrote) __threadfence_system();
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    uint32_t const slot = atomicAdd(reinterpret_cast<unsigned int *>(epoch_ctr), 1u);
    uint32_t const epoch = slot / (uint32_t)world + 1u;
    uint8_t *const flags_bytes =
        dest_bytes + (size_t)rows * R_global * 4u;
    proj_shard_st_release_u32(
        reinterpret_cast<uint32_t *>(flags_bytes) + my_rank, epoch);
    if (dest == my_rank) {
      uint32_t *const local_flags = reinterpret_cast<uint32_t *>(flags_bytes);
      for (int r = 0; r < world; r++) {
        while (proj_shard_ld_acquire_u32(local_flags + r) != epoch) { }
      }
      asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
  }
}

extern "C" int proj_combine_push_dest_launch(const float *partial,
                                             const long long *peer_ptrs,
                                             float *out_local, int *epoch_ctr,
                                             int M, int S, int R_local, int R_global,
                                             int col_off, int my_rank, int world,
                                             int rows, int sync_mode, int threads,
                                             void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_dest_kernel<<<dim3((unsigned int)world), (unsigned int)threads, 0, st>>>(
      partial, peer_ptrs, out_local, epoch_ctr, M, S, R_local, R_global, col_off,
      my_rank, world, rows, sync_mode);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD split16 + deep-prefetch variant (env
// DSV41_PROJ_MMA_SHARD_SPLIT16=1, DSV41_PROJ_MMA_SHARD_PREFETCH=2|3|4).
// The cold-L2 e2e duration of proj_mma_kernel at R_local=640 is ~28 us
// (9.83 MB at only ~0.35 TB/s): the 20xS = 160/200 one-warp CTAs (1.2-1.5
// warps/SM) are HBM-latency bound, while the isolated microbench (13 us) had
// the 9.83 MB weight resident in L2.  This shard-only kernel halves the
// per-warp output width: each warp computes ONE 16-row weight tile
// (j16 = blockIdx.x, 40 x S = 320/400 warps = 2.4-3.0 warps/SM) instead of the
// two tiles sharing qfrag in proj_mma_kernel, and keeps P k32 chunks in flight
// (P = 2/3/4, original was 2; arrays are compile-time indexed so no local
// memory).  The baseline proj_mma_kernel / proj_launch_mma are untouched.
//
// Bit-exactness: for every (tile t, split, kk ascending, lane) the weight bytes
// (wm j16 = t), q float4s (token gid), block scale (sp row t>>1, same 32-row
// block), qfrag and proj_mma_tile call are identical to the original warp's
// tile 0 (t = 2*jg) or tile 1 (t = 2*jg+1); the outputs land at the same
// partial[row][jbase + gid / +8] positions with jbase = t*16.  The P-deep
// prefetch only reorders loads, never the ascending-k accumulation chain.
__device__ __forceinline__ void proj_mma16_load1(
    int const kk, uint8_t const *__restrict__ wb, float const *__restrict__ qrow,
    float const *__restrict__ sprow, int const gid, int const M, int const tig,
    uint4 &w, float4 &q0, float4 &q1, float &ws) {
  w = proj_mma_ldw(wb + (size_t)kk * 512u);
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 b = a;
  if (gid < M) {
    float const *const p = qrow + (size_t)kk * 32u + 4 * tig;
    a = *reinterpret_cast<float4 const *>(p);
    b = *reinterpret_cast<float4 const *>(p + 16);
  }
  q0 = a;
  q1 = b;
  ws = sprow[kk] * PROJ_MMA_QPOST;
}

template <int M, int P>
__global__ void __launch_bounds__(32, 16) proj_mma16_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ wm,
    const float *__restrict__ sp, float *__restrict__ partial,
    int R, int C, int S) {
  int const lane = (int)threadIdx.x & 31;
  int const gid = lane >> 2, tig = lane & 3;
  int const t = (int)blockIdx.x;
  int const split = (int)blockIdx.y;
  int const K32 = C >> 5;
  int const nkt = K32 / S;                // divisible by P (checked by launcher)
  int const k32_0 = split * nkt;
  uint8_t const *const wb = wm + ((size_t)t * K32 + k32_0) * 512u + (size_t)lane * 16u;
  float const *const qrow = (gid < M) ? (q + (size_t)gid * C + (size_t)k32_0 * 32u) : q;
  float const *const sprow = sp + (size_t)(t >> 1) * K32 + k32_0;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 w[P];
  float4 q0[P], q1[P];
  float ws[P];
#pragma unroll
  for (int u = 0; u < P; u++)
    proj_mma16_load1(u, wb, qrow, sprow, gid, M, tig, w[u], q0[u], q1[u], ws[u]);
#pragma unroll 1
  for (int kk = 0; kk < nkt; kk += P) {
#pragma unroll
    for (int u = 0; u < P; u++) {
      uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
      proj_mma_qfrag(q0[u], q1[u], bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc, w[u], ws[u], bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      int const kn = kk + u + P;
      if (kn < nkt)
        proj_mma16_load1(kn, wb, qrow, sprow, gid, M, tig, w[u], q0[u], q1[u], ws[u]);
    }
  }
  int const jbase = t * 16;
  int const c0 = 2 * tig, c1 = c0 + 1;
  if (c0 < M) {
    float *const row = partial + ((size_t)split * M + c0) * R;
    row[jbase + gid] = acc[0];
    row[jbase + gid + 8] = acc[2];
  }
  if (c1 < M) {
    float *const row = partial + ((size_t)split * M + c1) * R;
    row[jbase + gid] = acc[1];
    row[jbase + gid + 8] = acc[3];
  }
}

template <int M, int P>
static inline void proj_mma16_launch_one(dim3 const grid, cudaStream_t const st,
                                         const float *q, const uint8_t *wm,
                                         const float *sp, float *partial,
                                         int R, int C, int S) {
  proj_mma16_kernel<M, P><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S);
}

template <int P>
static inline void proj_mma16_launch_m(int const M, dim3 const grid, cudaStream_t const st,
                                       const float *q, const uint8_t *wm,
                                       const float *sp, float *partial,
                                       int R, int C, int S) {
  switch (M) {
    case 1: proj_mma16_launch_one<1, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 2: proj_mma16_launch_one<2, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 3: proj_mma16_launch_one<3, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 4: proj_mma16_launch_one<4, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 5: proj_mma16_launch_one<5, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    default: proj_mma16_launch_one<6, P>(grid, st, q, wm, sp, partial, R, C, S); break;
  }
}

extern "C" int proj_launch_mma16_split(const float *q, const uint8_t *wm,
                                       const float *sp, float *partial,
                                       int M, int S, int R, int C,
                                       int prefetch, void *stream) {
  if (M < 1 || M > 6) return -2;
  if (R <= 0 || (R & 15) != 0 || C <= 0 || (C & 31) != 0) return -2;
  int const K32 = C >> 5;
  if (S < 1 || (K32 % S) != 0) return -4;
  int const nkt = K32 / S;
  if (prefetch < 2 || prefetch > 4 || (nkt % prefetch) != 0 || nkt < prefetch) return -4;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid(R >> 4, S);
  if (prefetch == 2) proj_mma16_launch_m<2>(M, grid, st, q, wm, sp, partial, R, C, S);
  else if (prefetch == 3) proj_mma16_launch_m<3>(M, grid, st, q, wm, sp, partial, R, C, S);
  else proj_mma16_launch_m<4>(M, grid, st, q, wm, sp, partial, R, C, S);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD multicast push (env DSV41_PROJ_MMA_SHARD_PUSH=multicast,
// optional DSV41_PROJ_MMA_SHARD_MC_FENCE=gpu|sys, default gpu).
// The e2e trace shows v2's per-destination push costs ~10 us fixed + ~0.3 us
// per M on the critical (latest) rank, largely a system-scope fence / 7-peer
// unicast completion latency.  This variant uses the NVLS multicast address of
// ProjShard's symmetric allocation (handle.multicast_ptr, the same mechanism
// as the static kernel's push16_mc and ExchangePool): one
// multimem.st.weak.global.v4.f32 per float4 lands this rank's combined slice in
// EVERY rank's buffer (including local) at the same byte offset, so one CTA
// writes 15 KB once.  Flags are 16-byte slots at data_bytes + source_rank*16;
// thread 0 multicasts {epoch x4} and spins on its local flags[0..world-1]
// (word 0 of each slot) with ld.acquire before the final fence.
// Fence scope: MC_FENCE=gpu mirrors the accepted static kernel's multicast
// publication (multimem.st + fence.acq_rel.gpu / red.release.gpu counters);
// MC_FENCE=sys uses __threadfence_system()/ld.acquire.sys like v2 (conservative).
// Single CTA -> epochs come from the local counter (+1 per launch, aligned
// across ranks as in v2).  Bit-exact combine chain unchanged.
__device__ __forceinline__ void proj_shard_mc_st_f4(uint8_t const *mc, size_t off, float4 v) {
  asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(mc + off), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void proj_shard_fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t proj_shard_ld_acquire_gpu_u32(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__global__ void proj_combine_push_mc_kernel(const float *__restrict__ partial,
                                            const uint8_t *__restrict__ mc,
                                            float *__restrict__ out_local,
                                            int *__restrict__ epoch_ctr,
                                            int M, int S, int R_local, int R_global,
                                            int col_off, int my_rank, int world,
                                            int rows, int sync_mode, int fence_sys) {
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  bool wrote = false;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const byte_off = ((size_t)i * R_global + col_off + j) * 4u;
    proj_shard_mc_st_f4(mc, byte_off, acc);
    wrote = true;
  }
  if (fence_sys) {
    if (wrote) __threadfence_system();
  } else {
    if (wrote) proj_shard_fence_acq_rel_gpu();
  }
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    int const epoch = *epoch_ctr + 1;
    *epoch_ctr = epoch;
    size_t const flags_off = (size_t)rows * R_global * 4u;
    float const fe = __uint_as_float((uint32_t)epoch);
    uint8_t const *const mc_flag = mc + flags_off + (size_t)my_rank * 16u;
    uint32_t const *const local_flags = reinterpret_cast<uint32_t const *>(
        reinterpret_cast<uint8_t const *>(out_local) + flags_off);
    if (fence_sys) {
      __threadfence_system();
      asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(mc_flag), "f"(fe), "f"(fe), "f"(fe), "f"(fe) : "memory");
      for (int r = 0; r < world; r++) {
        while (proj_shard_ld_acquire_u32(local_flags + (size_t)r * 4u) != (uint32_t)epoch) { }
      }
      asm volatile("fence.acq_rel.sys;" ::: "memory");
    } else {
      proj_shard_fence_acq_rel_gpu();
      asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(mc_flag), "f"(fe), "f"(fe), "f"(fe), "f"(fe) : "memory");
      for (int r = 0; r < world; r++) {
        while (proj_shard_ld_acquire_gpu_u32(local_flags + (size_t)r * 4u) != (uint32_t)epoch) { }
      }
      proj_shard_fence_acq_rel_gpu();
    }
  }
}

extern "C" int proj_combine_push_mc_launch(const float *partial,
                                           const uint8_t *mc,
                                           float *out_local, int *epoch_ctr,
                                           int M, int S, int R_local, int R_global,
                                           int col_off, int my_rank, int world,
                                           int rows, int sync_mode, int threads,
                                           int fence_sys, void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  if (mc == nullptr) return -3;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_mc_kernel<<<1, (unsigned int)threads, 0, st>>>(
      partial, mc, out_local, epoch_ctr, M, S, R_local, R_global, col_off,
      my_rank, world, rows, sync_mode, fence_sys);
  return (int)cudaGetLastError();
}


// ---------------------------------------------------------------------------
// DSV41_PROJ_PUSH_FLAG_PAR (default off): parallel flag loads for the sharded
// push kernels.  Both accepted push kernels poll their local flags with
// `for (r = 0; r < world; r++) while (ld.acquire...flag[r] != epoch) {}` --
// one acquire load per destination, each followed by its own branch, so the
// world = 8 acquire round trips serialize on the single CTA that gates the
// kernel's completion on every rank (the latest rank's push is ~10-13 us for
// 15 KB/rank, mostly fences + these loads).  These variants keep the whole
// kernel body, the combine chain, the stores, the epoch/atomic scheme and the
// final fence identical, and change ONLY the spin to issue all `world`
// acquire loads back-to-back into registers before checking them: one
// memory round trip instead of `world`.  Every load keeps its original
// acquire scope (.sys for the unicast dest kernel; .gpu/.sys by fence_sys for
// the multicast kernel), so the release/acquire pairing is unchanged.
__global__ void proj_combine_push_dest_par_kernel(const float *__restrict__ partial,
                                                  const long long *__restrict__ peer_ptrs,
                                                  float *__restrict__ out_local,
                                                  int *__restrict__ epoch_ctr,
                                                  int M, int S, int R_local, int R_global,
                                                  int col_off, int my_rank, int world,
                                                  int rows, int sync_mode) {
  int const dest = (int)blockIdx.x;
  uint8_t *const dest_bytes = (dest == my_rank)
      ? reinterpret_cast<uint8_t *>(out_local)
      : reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(peer_ptrs[dest]));
  float *const dest_f = reinterpret_cast<float *>(dest_bytes);
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  bool wrote = false;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const dst_off = (size_t)i * R_global + col_off + j;
    *reinterpret_cast<float4 *>(dest_f + dst_off) = acc;
    wrote = true;
  }
  if (wrote) __threadfence_system();
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    uint32_t const slot = atomicAdd(reinterpret_cast<unsigned int *>(epoch_ctr), 1u);
    uint32_t const epoch = slot / (uint32_t)world + 1u;
    uint8_t *const flags_bytes = dest_bytes + (size_t)rows * R_global * 4u;
    proj_shard_st_release_u32(
        reinterpret_cast<uint32_t *>(flags_bytes) + my_rank, epoch);
    if (dest == my_rank) {
      uint32_t *const local_flags = reinterpret_cast<uint32_t *>(flags_bytes);
      uint32_t v[8];
      for (;;) {
        bool all = true;
#pragma unroll
        for (int r = 0; r < 8; r++) {
          if (r < world) {
            uint32_t x;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(x) : "l"(local_flags + r));
            v[r] = x;
          }
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
          if (r < world && v[r] != epoch) all = false;
        }
        if (all) break;
      }
      asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
  }
}

extern "C" int proj_combine_push_dest_par_launch(const float *partial,
                                                 const long long *peer_ptrs,
                                                 float *out_local, int *epoch_ctr,
                                                 int M, int S, int R_local, int R_global,
                                                 int col_off, int my_rank, int world,
                                                 int rows, int sync_mode, int threads,
                                                 void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_dest_par_kernel<<<dim3((unsigned int)world), (unsigned int)threads, 0, st>>>(
      partial, peer_ptrs, out_local, epoch_ctr, M, S, R_local, R_global, col_off,
      my_rank, world, rows, sync_mode);
  return (int)cudaGetLastError();
}

template <bool SYS>
__device__ __forceinline__ void proj_shard_mc_spin_flags(uint32_t const *local_flags,
                                                         int world, uint32_t epoch) {
  uint32_t v[8];
  for (;;) {
    bool all = true;
#pragma unroll
    for (int r = 0; r < 8; r++) {
      if (r < world) {
        uint32_t x;
        if (SYS) {
          asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                       : "=r"(x) : "l"(local_flags + (size_t)r * 4u));
        } else {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(x) : "l"(local_flags + (size_t)r * 4u));
        }
        v[r] = x;
      }
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
      if (r < world && v[r] != epoch) all = false;
    }
    if (all) break;
  }
}

__global__ void proj_combine_push_mc_par_kernel(const float *__restrict__ partial,
                                                const uint8_t *__restrict__ mc,
                                                float *__restrict__ out_local,
                                                int *__restrict__ epoch_ctr,
                                                int M, int S, int R_local, int R_global,
                                                int col_off, int my_rank, int world,
                                                int rows, int sync_mode, int fence_sys) {
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  bool wrote = false;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const byte_off = ((size_t)i * R_global + col_off + j) * 4u;
    proj_shard_mc_st_f4(mc, byte_off, acc);
    wrote = true;
  }
  if (fence_sys) {
    if (wrote) __threadfence_system();
  } else {
    if (wrote) proj_shard_fence_acq_rel_gpu();
  }
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    int const epoch = *epoch_ctr + 1;
    *epoch_ctr = epoch;
    size_t const flags_off = (size_t)rows * R_global * 4u;
    float const fe = __uint_as_float((uint32_t)epoch);
    uint8_t const *const mc_flag = mc + flags_off + (size_t)my_rank * 16u;
    uint32_t const *const local_flags = reinterpret_cast<uint32_t const *>(
        reinterpret_cast<uint8_t const *>(out_local) + flags_off);
    if (fence_sys) {
      __threadfence_system();
      asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(mc_flag), "f"(fe), "f"(fe), "f"(fe), "f"(fe) : "memory");
      proj_shard_mc_spin_flags<true>(local_flags, world, (uint32_t)epoch);
      asm volatile("fence.acq_rel.sys;" ::: "memory");
    } else {
      proj_shard_fence_acq_rel_gpu();
      asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(mc_flag), "f"(fe), "f"(fe), "f"(fe), "f"(fe) : "memory");
      proj_shard_mc_spin_flags<false>(local_flags, world, (uint32_t)epoch);
      proj_shard_fence_acq_rel_gpu();
    }
  }
}

extern "C" int proj_combine_push_mc_par_launch(const float *partial,
                                               const uint8_t *mc,
                                               float *out_local, int *epoch_ctr,
                                               int M, int S, int R_local, int R_global,
                                               int col_off, int my_rank, int world,
                                               int rows, int sync_mode, int threads,
                                               int fence_sys, void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  if (mc == nullptr) return -3;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_mc_par_kernel<<<1, (unsigned int)threads, 0, st>>>(
      partial, mc, out_local, epoch_ctr, M, S, R_local, R_global, col_off,
      my_rank, world, rows, sync_mode, fence_sys);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD_PF (default off; env 1 -> P=4 or explicit 2|3|4|6).
// Deeper software-pipelined shard MMA: same 32-row warp tile, grid (R/32, S),
// split assignment and ascending-kk accumulation chain as proj_mma_kernel, so
// the partials are bit-identical; only the load schedule changes.
//
// proj_mma_load computes ws = sprow[kk] * PROJ_MMA_QPOST immediately, so every
// refill consumes the scale load in the same block and ptxas waits on that
// load's scoreboard before the next chunk's loads can issue.  At R_local=640
// (160/200 one-warp CTAs, cold L2) the per-warp load pipeline is the limiter
// (28-30 us for 9.83 MB).  This kernel keeps P k32 chunks in a compile-time
// register ring of raw loads (two weight uint4s, two q float4s, the raw fp32
// block scale; the q load is unconditional from a clamped in-bounds row and
// masked to zero at consume, so the load block has no branch/select) and
// multiplies the scale by PROJ_MMA_QPOST at consume time.  QPOST=4 is an exact
// power of two, so the product bits are identical to the original
// proj_mma_load.  nkt must be divisible by P (48 and 60 for S=10/8 with P in
// {2,3,4,6}) so the hot loop and the P-chunk epilogue are branch-free.
__device__ __forceinline__ void proj_mma_pf_load_raw(
    int const kk, uint8_t const *__restrict__ wb0, uint8_t const *__restrict__ wb1,
    float const *__restrict__ qrow, float const *__restrict__ sprow, int const tig,
    uint4 &w0, uint4 &w1, float4 &q0, float4 &q1, float &spr) {
  size_t const off = (size_t)kk * 512u;
  w0 = proj_mma_ldw(wb0 + off);
  w1 = proj_mma_ldw(wb1 + off);
  float const *const p = qrow + (size_t)kk * 32u + 4 * tig;
  q0 = *reinterpret_cast<float4 const *>(p);
  q1 = *reinterpret_cast<float4 const *>(p + 16);
  spr = sprow[kk];
}

template <int M, int P>
__global__ void __launch_bounds__(32) proj_mma_split_pf_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ wm,
    const float *__restrict__ sp, float *__restrict__ partial,
    int R, int C, int S) {
  int const lane = (int)threadIdx.x & 31;
  int const gid = lane >> 2, tig = lane & 3;
  int const jg = (int)blockIdx.x;
  int const split = (int)blockIdx.y;
  int const K32 = C >> 5;
  int const nkt = K32 / S;                // divisible by P (checked by launcher)
  int const k32_0 = split * nkt;
  uint8_t const *const wb0 =
      wm + ((size_t)(2 * jg) * K32 + k32_0) * 512u + (size_t)lane * 16u;
  uint8_t const *const wb1 = wb0 + (size_t)K32 * 512u;
  int const qgid = (gid < M) ? gid : (M - 1);
  float const *const qrow = q + (size_t)qgid * C + (size_t)k32_0 * 32u;
  float const *const sprow = sp + (size_t)jg * K32 + k32_0;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 w0[P], w1[P];
  float4 q0[P], q1[P];
  float spr[P];
#pragma unroll
  for (int u = 0; u < P; ++u)
    proj_mma_pf_load_raw(u, wb0, wb1, qrow, sprow, tig, w0[u], w1[u], q0[u], q1[u], spr[u]);
  int kk = 0;
#pragma unroll 1
  for (; kk + P < nkt; kk += P) {
#pragma unroll
    for (int u = 0; u < P; ++u) {
      float4 const qa = (gid < M) ? q0[u] : make_float4(0.f, 0.f, 0.f, 0.f);
      float4 const qb = (gid < M) ? q1[u] : make_float4(0.f, 0.f, 0.f, 0.f);
      float const ws = spr[u] * PROJ_MMA_QPOST;
      uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
      proj_mma_qfrag(qa, qb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc0, w0[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc1, w1[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_pf_load_raw(kk + u + P, wb0, wb1, qrow, sprow, tig,
                           w0[u], w1[u], q0[u], q1[u], spr[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < P; ++u) {
    float4 const qa = (gid < M) ? q0[u] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 const qb = (gid < M) ? q1[u] : make_float4(0.f, 0.f, 0.f, 0.f);
    float const ws = spr[u] * PROJ_MMA_QPOST;
    uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
    proj_mma_qfrag(qa, qb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    proj_mma_tile(acc0, w0[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    proj_mma_tile(acc1, w1[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
  }
  int const jbase = jg * 32;
  int const c0 = 2 * tig, c1 = c0 + 1;
  if (c0 < M) {
    float *const row = partial + ((size_t)split * M + c0) * R;
    row[jbase + gid] = acc0[0];
    row[jbase + gid + 8] = acc0[2];
    row[jbase + 16 + gid] = acc1[0];
    row[jbase + 24 + gid] = acc1[2];
  }
  if (c1 < M) {
    float *const row = partial + ((size_t)split * M + c1) * R;
    row[jbase + gid] = acc0[1];
    row[jbase + gid + 8] = acc0[3];
    row[jbase + 16 + gid] = acc1[1];
    row[jbase + 24 + gid] = acc1[3];
  }
}

template <int M, int P>
static inline void proj_mma_split_pf_launch_one(dim3 const grid, cudaStream_t const st,
                                                const float *q, const uint8_t *wm,
                                                const float *sp, float *partial,
                                                int R, int C, int S) {
  proj_mma_split_pf_kernel<M, P><<<grid, 32, 0, st>>>(q, wm, sp, partial, R, C, S);
}

template <int P>
static inline void proj_mma_split_pf_launch_m(int const M, dim3 const grid, cudaStream_t const st,
                                              const float *q, const uint8_t *wm,
                                              const float *sp, float *partial,
                                              int R, int C, int S) {
  switch (M) {
    case 1: proj_mma_split_pf_launch_one<1, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 2: proj_mma_split_pf_launch_one<2, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 3: proj_mma_split_pf_launch_one<3, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 4: proj_mma_split_pf_launch_one<4, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    case 5: proj_mma_split_pf_launch_one<5, P>(grid, st, q, wm, sp, partial, R, C, S); break;
    default: proj_mma_split_pf_launch_one<6, P>(grid, st, q, wm, sp, partial, R, C, S); break;
  }
}

extern "C" int proj_launch_mma_split_pf(const float *q, const uint8_t *wm,
                                        const float *sp, float *partial,
                                        int M, int S, int R, int C,
                                        int prefetch, void *stream) {
  if (M < 1 || M > 6) return -2;
  if (R <= 0 || (R & 31) != 0 || C <= 0 || (C & 31) != 0) return -2;
  if (prefetch != 2 && prefetch != 3 && prefetch != 4 && prefetch != 6) return -4;
  int const K32 = C >> 5;
  if (S < 1 || (K32 % S) != 0) return -4;
  int const nkt = K32 / S;
  if (nkt < prefetch || (nkt % prefetch) != 0) return -4;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid(R >> 5, S);
  if (prefetch == 2) proj_mma_split_pf_launch_m<2>(M, grid, st, q, wm, sp, partial, R, C, S);
  else if (prefetch == 3) proj_mma_split_pf_launch_m<3>(M, grid, st, q, wm, sp, partial, R, C, S);
  else if (prefetch == 4) proj_mma_split_pf_launch_m<4>(M, grid, st, q, wm, sp, partial, R, C, S);
  else proj_mma_split_pf_launch_m<6>(M, grid, st, q, wm, sp, partial, R, C, S);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_PUSH_REL (default off; env 1 = flag-release, 2 = arrival counter):
// fence-free publication for the multicast push.  Same combine chain, same
// multimem data stores and same epoch source (epoch_ctr, bumped once per launch
// by thread 0; ranks execute identical launch sequences) as
// proj_combine_push_mc_kernel; only the publication/spin changes:
//   * no per-thread fence before __syncthreads and no thread-0 pre-fence: the
//     CTA barrier orders every thread's weak multimem stores before thread 0's
//     release operation (cumulative ordering; the static megakernel's
//     push16_mc + bar.sync + red.release.gpu uses the same pattern, see
//     moe_experts.cuh).  A fence.sc.gpu per thread stalled the store pipeline.
//   * mode 1: publish flags[my_rank] = epoch with one scalar
//     multimem.st.release.{gpu|sys}.global.b32 (instead of weak v4.f32 after a
//     fence) and spin on the local flags[0..world-1] (16-B slots, word 0) with
//     ld.acquire.{gpu|sys}; final fence kept as in the original kernel.
//   * mode 2: one 32-bit arrival counter at flags_off in every rank, incremented
//     by multimem.red.release.{gpu|sys}.global.add.u32 (applies +1 to all peers
//     including local); spin on the single local counter word until it equals
//     epoch * world.  One word/line and one acquire load per poll instead of
//     world serialized flag loads.
// Both modes stay graph-replay/precapture safe: monotone values at fixed
// addresses; sync_mode == 0 pushes only (caller orders with hdl.barrier).
__device__ __forceinline__ void proj_shard_mc_st_release_u32(
    uint8_t const *mc, size_t byte_off, uint32_t v, int fence_sys) {
  if (fence_sys)
    asm volatile("multimem.st.release.sys.global.b32 [%0], %1;"
                 :: "l"(mc + byte_off), "r"(v) : "memory");
  else
    asm volatile("multimem.st.release.gpu.global.b32 [%0], %1;"
                 :: "l"(mc + byte_off), "r"(v) : "memory");
}

__device__ __forceinline__ void proj_shard_mc_red_add_u32(
    uint8_t const *mc, size_t byte_off, uint32_t v, int fence_sys) {
  if (fence_sys)
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;"
                 :: "l"(mc + byte_off), "r"(v) : "memory");
  else
    asm volatile("multimem.red.release.gpu.global.add.u32 [%0], %1;"
                 :: "l"(mc + byte_off), "r"(v) : "memory");
}

__global__ void proj_combine_push_mc_rel_kernel(
    const float *__restrict__ partial, const uint8_t *__restrict__ mc,
    float *__restrict__ out_local, int *__restrict__ epoch_ctr,
    int M, int S, int R_local, int R_global, int col_off, int my_rank, int world,
    int rows, int sync_mode, int rel_mode, int fence_sys) {
  int const R4 = R_local >> 2;
  int const total4 = M * R4;
  for (int idx = (int)threadIdx.x; idx < total4; idx += (int)blockDim.x) {
    int const i = idx / R4;
    int const j = (idx - i * R4) << 2;
    float4 acc = *reinterpret_cast<float4 const *>(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = *reinterpret_cast<float4 const *>(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const byte_off = ((size_t)i * R_global + col_off + j) * 4u;
    proj_shard_mc_st_f4(mc, byte_off, acc);
  }
  __syncthreads();
  if (sync_mode != 0 && threadIdx.x == 0) {
    int const epoch = *epoch_ctr + 1;
    *epoch_ctr = epoch;
    size_t const flags_off = (size_t)rows * R_global * 4u;
    uint8_t const *const local_bytes = reinterpret_cast<uint8_t const *>(out_local);
    if (rel_mode == 2) {
      uint32_t const target = (uint32_t)epoch * (uint32_t)world;
      proj_shard_mc_red_add_u32(mc, flags_off, 1u, fence_sys);
      uint32_t const *const local_ctr =
          reinterpret_cast<uint32_t const *>(local_bytes + flags_off);
      if (fence_sys) {
        while (proj_shard_ld_acquire_u32(local_ctr) != target) { }
        asm volatile("fence.acq_rel.sys;" ::: "memory");
      } else {
        while (proj_shard_ld_acquire_gpu_u32(local_ctr) != target) { }
        proj_shard_fence_acq_rel_gpu();
      }
    } else {
      proj_shard_mc_st_release_u32(mc, flags_off + (size_t)my_rank * 16u,
                                   (uint32_t)epoch, fence_sys);
      uint32_t const *const local_flags =
          reinterpret_cast<uint32_t const *>(local_bytes + flags_off);
      if (fence_sys) {
        for (int r = 0; r < world; r++) {
          while (proj_shard_ld_acquire_u32(local_flags + (size_t)r * 4u) != (uint32_t)epoch) { }
        }
        asm volatile("fence.acq_rel.sys;" ::: "memory");
      } else {
        for (int r = 0; r < world; r++) {
          while (proj_shard_ld_acquire_gpu_u32(local_flags + (size_t)r * 4u) != (uint32_t)epoch) { }
        }
        proj_shard_fence_acq_rel_gpu();
      }
    }
  }
}

extern "C" int proj_combine_push_mc_rel_launch(const float *partial,
                                               const uint8_t *mc,
                                               float *out_local, int *epoch_ctr,
                                               int M, int S, int R_local, int R_global,
                                               int col_off, int my_rank, int world,
                                               int rows, int sync_mode, int threads,
                                               int rel_mode, int fence_sys, void *stream) {
  if (M < 1 || M > 6 || S < 1 || R_local <= 0 || (R_local & 3) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (threads < 32 || threads > 1024 || (threads & 31) != 0) return -2;
  if (rel_mode != 1 && rel_mode != 2) return -2;
  if (mc == nullptr) return -3;
  cudaStream_t const st = (cudaStream_t)stream;
  proj_combine_push_mc_rel_kernel<<<1, (unsigned int)threads, 0, st>>>(
      partial, mc, out_local, epoch_ctr, M, S, R_local, R_global, col_off,
      my_rank, world, rows, sync_mode, rel_mode, fence_sys);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// DSV41_PROJ_MMA_SHARD_FUSED (default off, env DSV41_PROJ_MMA_SHARD_FUSED=1
// with DSV41_PROJ_MMA_SHARD_FUSED_P=2|3|4|6, default 4): one-kernel shard
// proj + combine + NVLS multicast push + cross-rank arrival.
//
// The separate split kernel writes the [S*M][R_local] partials and exits, then
// proj_combine_push_mc_kernel (one CTA) combines them in ascending s, multicasts
// the [M][640] slice and waits on the peer flags.  On the latest rank that tail
// costs ~10-13 us (launch gap + combine + 15 KB multicast + fences/flags).
//
// Here the grid is still (R_local/32, S) one-warp CTAs and the partial MMA is
// the same P-deep pipeline as proj_mma_split_pf_kernel (bit-identical partials).
// After storing its [M][32] partial block a warp releases a per-jg arrival
// counter (ctr[jg], +1 per split warp; monotone across launches with different
// M/S because the last arrival is detected as old % S == S - 1, using the S of
// this launch).  The last warp for jg combines that jg's 32 columns in the
// exact ascending-s __fadd_rn chain of proj_combine_kernel and multicasts its
// M*8 float4 groups straight into every rank's out buffer at col_off+jg*32
// (same byte offsets as proj_combine_push_mc_kernel); each jg thus combines and
// pushes as soon as its S warps finish, overlapping the remaining proj warps
// and other jgs (and other ranks).  A warp whose jg completed then releases the
// rank-wide done counter (ctr[NG], NG = R_local/32; last detected as
// old % NG == NG - 1).  The finalizer takes the rank-local epoch
// (ctr[NG+1] + 1), publishes flags[my_rank] = epoch with
// multimem.st.release.{gpu|sys}.global.b32 (no per-thread fence; __syncwarp +
// release atomic, cumulative ordering as in the static megakernel's
// push16_mc + bar.sync + red.release.gpu), and spins on the local flags[0..world-1]
// with ld.acquire.{gpu|sys} until all equal epoch.  Kernel completion (the
// finalizer is the last CTA) orders the post-chain epilogue.
//
// Bit-exact: same proj_mma_qfrag/proj_mma_tile chain and ascending kk as
// proj_mma_kernel; same float4 ascending-s __fadd_rn combine as
// proj_combine_kernel; same multicast byte offsets.  Graph replay/precapture:
// ctr[] is a fixed monotone device buffer zeroed before the init barrier and
// not part of the precapture snapshot restore; the flag slots live in the
// symmetric buffer at data_bytes as before.  sync_mode == 0 skips the release/
// spin (caller orders with hdl.barrier); the per-jg combine/push still runs.
__device__ __forceinline__ uint32_t proj_shard_atom_add_acq_rel_gpu(uint32_t *p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ float4 proj_shard_ldg_cg_f4(float const *p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}

template <int M, int P>
__global__ void __launch_bounds__(32) proj_mma_split_push_kernel(
    const float *__restrict__ q, const uint8_t *__restrict__ wm,
    const float *__restrict__ sp, float *__restrict__ partial,
    uint32_t *__restrict__ ctr, uint8_t const *__restrict__ mc,
    float *__restrict__ out_local,
    int R_local, int R_global, int C, int S,
    int col_off, int my_rank, int world, int rows,
    int sync_mode, int fence_sys) {
  int const lane = (int)threadIdx.x & 31;
  int const gid = lane >> 2, tig = lane & 3;
  int const jg = (int)blockIdx.x;
  int const split = (int)blockIdx.y;
  int const K32 = C >> 5;
  int const nkt = K32 / S;                // divisible by P (checked by launcher)
  int const k32_0 = split * nkt;
  int const NG = R_local >> 5;
  // Counter layout (one 128-B cache line = 32 u32 per counter; see ProjShard.ctr):
  //   [0, NG)*32      jg arrival counters for S=8 launches
  //   [NG, 2*NG)*32   jg arrival counters for S=10 launches
  //   2*NG*32         rank done
  //   2*NG*32 + 32    rank epoch
  // Padding each jg counter to its own line keeps the 160/200 per-warp acq_rel
  // atomics off one shared cache line (L2 atomic RMWs serialize per line).
  int const ctr_jg = ((S == 10 ? NG : 0) + jg) * 32;
  uint8_t const *const wb0 =
      wm + ((size_t)(2 * jg) * K32 + k32_0) * 512u + (size_t)lane * 16u;
  uint8_t const *const wb1 = wb0 + (size_t)K32 * 512u;
  int const qgid = (gid < M) ? gid : (M - 1);
  float const *const qrow = q + (size_t)qgid * C + (size_t)k32_0 * 32u;
  float const *const sprow = sp + (size_t)jg * K32 + k32_0;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 w0[P], w1[P];
  float4 q0[P], q1[P];
  float spr[P];
#pragma unroll
  for (int u = 0; u < P; ++u)
    proj_mma_pf_load_raw(u, wb0, wb1, qrow, sprow, tig, w0[u], w1[u], q0[u], q1[u], spr[u]);
  int kk = 0;
#pragma unroll 1
  for (; kk + P < nkt; kk += P) {
#pragma unroll
    for (int u = 0; u < P; ++u) {
      float4 const qa = (gid < M) ? q0[u] : make_float4(0.f, 0.f, 0.f, 0.f);
      float4 const qb = (gid < M) ? q1[u] : make_float4(0.f, 0.f, 0.f, 0.f);
      float const ws = spr[u] * PROJ_MMA_QPOST;
      uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
      proj_mma_qfrag(qa, qb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc0, w0[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_tile(acc1, w1[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
      proj_mma_pf_load_raw(kk + u + P, wb0, wb1, qrow, sprow, tig,
                           w0[u], w1[u], q0[u], q1[u], spr[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < P; ++u) {
    float4 const qa = (gid < M) ? q0[u] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 const qb = (gid < M) ? q1[u] : make_float4(0.f, 0.f, 0.f, 0.f);
    float const ws = spr[u] * PROJ_MMA_QPOST;
    uint32_t bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1;
    proj_mma_qfrag(qa, qb, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    proj_mma_tile(acc0, w0[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
    proj_mma_tile(acc1, w1[u], ws, bhl0, bhl1, bhh0, bhh1, bll0, bll1, blh0, blh1);
  }
  int const jbase = jg * 32;
  int const c0 = 2 * tig, c1 = c0 + 1;
  if (c0 < M) {
    float *const row = partial + ((size_t)split * M + c0) * R_local;
    row[jbase + gid] = acc0[0];
    row[jbase + gid + 8] = acc0[2];
    row[jbase + 16 + gid] = acc1[0];
    row[jbase + 24 + gid] = acc1[2];
  }
  if (c1 < M) {
    float *const row = partial + ((size_t)split * M + c1) * R_local;
    row[jbase + gid] = acc0[1];
    row[jbase + gid + 8] = acc0[3];
    row[jbase + 16 + gid] = acc1[1];
    row[jbase + 24 + gid] = acc1[3];
  }
  // ---- per-jg arrival: release the partial stores, detect the last split ----
  // ctr layout: one 128-B line per counter; [0, NG)*32 jg counters for S=8,
  // [NG, 2*NG)*32 for S=10 (so each slice's base is always a multiple of its
  // own S even when blocks mix M/S), rank_done at 2*NG*32 and rank_epoch at
  // 2*NG*32+32.  NG = R_local/32 <= 60.
  __syncwarp();
  uint32_t last_jg = 0u;
  if (lane == 0) {
    uint32_t const old = proj_shard_atom_add_acq_rel_gpu(
        ctr + (size_t)ctr_jg, 1u);
    last_jg = ((old % (uint32_t)S) == (uint32_t)(S - 1)) ? 1u : 0u;
  }
  __syncwarp();
  last_jg = __shfl_sync(0xffffffffu, last_jg, 0);
  if (!last_jg) return;
  // ---- last split of this jg: combine 32 cols x M rows, multicast to all ----
  int const pairs = M * 8;                // M rows x 8 float4 column groups
  for (int idx = lane; idx < pairs; idx += 32) {
    int const i = idx >> 3;
    int const j = jg * 32 + ((idx & 7) << 2);
    float4 acc = proj_shard_ldg_cg_f4(partial + (size_t)i * R_local + j);
    for (int s = 1; s < S; s++) {
      float4 const p = proj_shard_ldg_cg_f4(
          partial + ((size_t)s * M + i) * R_local + j);
      acc.x = __fadd_rn(acc.x, p.x);
      acc.y = __fadd_rn(acc.y, p.y);
      acc.z = __fadd_rn(acc.z, p.z);
      acc.w = __fadd_rn(acc.w, p.w);
    }
    size_t const byte_off = ((size_t)i * R_global + col_off + j) * 4u;
    proj_shard_mc_st_f4(mc, byte_off, acc);
  }
  __syncwarp();
  if (lane != 0) return;
  uint32_t const done = proj_shard_atom_add_acq_rel_gpu(ctr + (size_t)(2 * NG * 32), 1u);
  if ((done % (uint32_t)NG) != (uint32_t)(NG - 1) || sync_mode == 0) return;
  // ---- rank finalizer: epoch release + cross-rank arrival spin ----
  uint32_t const epoch = ctr[(size_t)(2 * NG * 32 + 32)] + 1u;
  ctr[(size_t)(2 * NG * 32 + 32)] = epoch;
  size_t const flags_off = (size_t)rows * R_global * 4u;
  proj_shard_mc_st_release_u32(mc, flags_off + (size_t)my_rank * 16u, epoch, fence_sys);
  uint32_t const *const local_flags = reinterpret_cast<uint32_t const *>(
      reinterpret_cast<uint8_t const *>(out_local) + flags_off);
  if (fence_sys) {
    for (int r = 0; r < world; r++) {
      while (proj_shard_ld_acquire_u32(local_flags + (size_t)r * 4u) != epoch) { }
    }
    asm volatile("fence.acq_rel.sys;" ::: "memory");
  } else {
    for (int r = 0; r < world; r++) {
      while (proj_shard_ld_acquire_gpu_u32(local_flags + (size_t)r * 4u) != epoch) { }
    }
    proj_shard_fence_acq_rel_gpu();
  }
}

template <int M, int P>
static inline void proj_mma_split_push_launch_one(
    dim3 const grid, cudaStream_t const st,
    const float *q, const uint8_t *wm, const float *sp, float *partial,
    uint32_t *ctr, uint8_t const *mc, float *out_local,
    int R_local, int R_global, int C, int S, int col_off, int my_rank,
    int world, int rows, int sync_mode, int fence_sys) {
  proj_mma_split_push_kernel<M, P><<<grid, 32, 0, st>>>(
      q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S,
      col_off, my_rank, world, rows, sync_mode, fence_sys);
}

template <int P>
static inline void proj_mma_split_push_launch_m(
    int const M, dim3 const grid, cudaStream_t const st,
    const float *q, const uint8_t *wm, const float *sp, float *partial,
    uint32_t *ctr, uint8_t const *mc, float *out_local,
    int R_local, int R_global, int C, int S, int col_off, int my_rank,
    int world, int rows, int sync_mode, int fence_sys) {
  switch (M) {
    case 1: proj_mma_split_push_launch_one<1, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
    case 2: proj_mma_split_push_launch_one<2, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
    case 3: proj_mma_split_push_launch_one<3, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
    case 4: proj_mma_split_push_launch_one<4, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
    case 5: proj_mma_split_push_launch_one<5, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
    default: proj_mma_split_push_launch_one<6, P>(grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys); break;
  }
}

extern "C" int proj_mma_split_push_launch(
    const float *q, const uint8_t *wm, const float *sp, float *partial,
    uint32_t *ctr, const uint8_t *mc, float *out_local,
    int M, int S, int R_local, int R_global, int C,
    int col_off, int my_rank, int world, int rows,
    int sync_mode, int prefetch, int fence_sys, void *stream) {
  if (M < 1 || M > 6) return -2;
  if (R_local <= 0 || (R_local & 31) != 0 || C <= 0 || (C & 31) != 0) return -2;
  if (world < 1 || world > 8 || my_rank < 0 || my_rank >= world) return -2;
  if (col_off != my_rank * R_local || R_global != world * R_local) return -2;
  if (rows < M || rows <= 0) return -2;
  if (sync_mode != 0 && sync_mode != 1) return -2;
  if (prefetch != 2 && prefetch != 3 && prefetch != 4 && prefetch != 6) return -4;
  if (S != 8 && S != 10) return -4;
  int const K32 = C >> 5;
  if ((K32 % S) != 0) return -4;
  int const nkt = K32 / S;
  if (nkt < prefetch || (nkt % prefetch) != 0) return -4;
  if (mc == nullptr || ctr == nullptr) return -3;
  if ((R_local >> 5) < 1 || (R_local >> 5) > 60) return -2;
  cudaStream_t const st = (cudaStream_t)stream;
  dim3 const grid(R_local >> 5, S);
  if (prefetch == 2) proj_mma_split_push_launch_m<2>(M, grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys);
  else if (prefetch == 3) proj_mma_split_push_launch_m<3>(M, grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys);
  else if (prefetch == 4) proj_mma_split_push_launch_m<4>(M, grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys);
  else proj_mma_split_push_launch_m<6>(M, grid, st, q, wm, sp, partial, ctr, mc, out_local, R_local, R_global, C, S, col_off, my_rank, world, rows, sync_mode, fence_sys);
  return (int)cudaGetLastError();
}
