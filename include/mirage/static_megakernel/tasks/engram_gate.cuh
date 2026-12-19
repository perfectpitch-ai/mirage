// tasks/engram_gate.cuh -- DeepSeek-V4.1's Engram gate (inference/model.py
// Engram.forward after the wkv projection), task (i, t) of grid (HC, T, 1):
// copy i of token t's HC streams R' (a node's output, [T][HC H] bf16) and its
// row of kv, the wkv projection of its n-gram rows ((HC + 1) H bf16: one key of
// H per copy, then the shared value), gathered from the GPUs: an allreduce_send
// node's buffer [GPUS][T][W] bf16 in the exchange region, GPU r's columns
// [r W, r W + W) -> in fp32:
//   rstd = rsqrt(mean(h^2) + eps) rsqrt(mean(key_i^2) + eps)
//   dot  = sum(h w_i key_i) rstd H^-1/2      (w = q_weight k_weight, fp32)
//   gate = sigmoid(copysign(sqrt(max(|dot|, clamp)), dot))
//   R''  = bf16(h + gate value)
// The same formulas as the official code; its sums are torch's reductions,
// these the kernel's (a fixed order: per thread, then the warps, then the 8
// warps in order), so R'' matches to fp32 rounding, not bit for bit.
// Few instructions (11-20: the task runs once a launch on its SM, after the
// post, so its code comes cold, about 68 ns a 128-B line from HBM; a 28-KB
// version of one task a token took 15 us of instruction fetch), and a dry pass
// on its SM's first task while kv is on its way. Re-arm (REARM): a key vector
// has one reader, this task, after its use; the value has HC readers, so task
// (i, t) re-arms quarter i of token t's value in the other set of the exchange
// region (read by this node's previous launch, which has ended; written next
// by its next launch).
// -DHCP_FAST_END is an error with this task: the post's counter it waits on
// must be a release.
#pragma once
#include "../core.cuh"

#ifdef HCP_FAST_END
#error "engram_gate: waits on the post's counter (HCP_FAST_END makes it relaxed)"
#endif

namespace static_mk {

// SOFF: kv's offset in the exchange region; W: one GPU's columns of kv. Thread
// v takes 8-column vectors v, v + 256, .. of copy i (H / 8 of them). TEN
// (11-20, DSV41_ENGRAM=2: kv gathered by an earlier kernel into a graph tensor,
// one set, kvt its local copy [GPUS][T][W] bf16): the value re-armed by task
// (0, t) once the HC tasks of token t have read it (vcnt: the node's counter
// of token t, each task +1; the HC tasks run at the same time)
// NX (11-20, DSV41_EG_X=1, with TEN): task (0, t), once all HC tasks of token t
// have stored R'', also computes the next sublayer's input as the mHC post
// SGLang does after an Engram (deepseek_v4_mhc _combine -> hc_combine_norm):
// y = bf16(sum_k pre_k R''_k) (fp32 sum), x = bf16(y rsqrt(mean(y^2) +
// norm_eps) gamma) (the squares of the bf16 y) into xo [T][H]
#ifndef EG_TASK_INLINE
#ifdef EG_NOINLINE
#define EG_TASK_INLINE __noinline__
#else
#define EG_TASK_INLINE __forceinline__
#endif
#endif
template <size_t SOFF, int H, int HC, int W, bool TEN = false, bool NX = false>
__device__ EG_TASK_INLINE void
    engram_gate_task(G const &g,
                     __nv_bfloat16 const *__restrict__ R,
                     float const *__restrict__ wqk,
                     __nv_bfloat16 *__restrict__ out,
                     uint32_t const *post_cnt,
                     uint32_t post_need,
                     int i,
                     int t,
                     float eps,
                     float clamp,
                     bool warm,
                     unsigned char const *kvt = nullptr,
                     uint32_t *vcnt = nullptr,
                     float const *__restrict__ pre = nullptr,
                     __nv_bfloat16 const *__restrict__ gam = nullptr,
                     __nv_bfloat16 *__restrict__ xo = nullptr,
                     float norm_eps = 0.f, size_t ten_set = 0 STAGE_STAMP_PARAM) {
  constexpr int V = H / 8, NJ = (V + 255) / 256, VQ = V / HC;
  constexpr size_t S_RANK = (size_t)T * W * 2; // one GPU's part of kv
  static_assert(H % 8 == 0 && W % 8 == 0 && (HC + 1) * H == GPUS * W &&
                    V % HC == 0 && VQ <= 256,
                "engram_gate: kv's (HC + 1) H columns in GPUS parts of W, "
                "whole 8-column vectors, the value's quarters a thread each");
  __shared__ float red_eg[8][3]; // the warps' sums
  int const v = threadIdx.x, lane = v & 31, warp = v >> 5;
  size_t const set = TEN ? ten_set : rg_set();
  unsigned char const *base = TEN ? kvt : g.rv + SOFF;
  auto at = [&](size_t s, int c) { // kv column c (a multiple of 8) of token t
    int const r = c / W;
    return base + s + (size_t)t * W * 2 + (size_t)r * S_RANK +
           (size_t)(c - r * W) * 2;
  };
  __nv_bfloat16 const *Ri = R + ((size_t)t * HC + i) * H;
  float const *wi = wqk + (size_t)i * H;
#pragma unroll 1
  for (int pass = warm ? 1 : 0; pass < 2; pass++) { // pass 0: dry
    bool const real = pass == 1;
    if (v == 0 && real) {
      cnt_wait(post_cnt, post_need); // acquire: R' of every token is stored
      STAGE_STAMP_AT(0) // timing build: the post seen complete
    }
    __syncthreads();
    // Compact rolled passes: the gate runs once a launch on each of its 24 SMs after the post, so its
    // code is fetched cold and the instruction-cache fetch is what sets its latency (engram_gate.cuh
    // header note: 15 us for a 28-KB task); rolled j loops keep the same fp32 operations in the same
    // j-then-e order with far fewer instruction lines, reloading R' / val from L1 for the output pass.
    float ssh = 0.f, ssk = 0.f, d = 0.f;
#pragma unroll 1
    for (int j = 0; j < NJ; j++) {
      int const c8 = v + 256 * j;
      if (c8 < V) {
        uint4 kk = ld16_poll(at(set, i * H + 8 * c8));
        uint4 vv = ld16_poll(at(set, HC * H + 8 * c8));
        if (real) {
          while (!valid16(kk)) {
            kk = ld16_poll(at(set, i * H + 8 * c8));
          }
          while (!valid16(vv)) {
            vv = ld16_poll(at(set, HC * H + 8 * c8));
          }
        }
        uint4 const hh = *reinterpret_cast<uint4 const *>(Ri + 8 * c8);
        float4 const w0 = *reinterpret_cast<float4 const *>(wi + 8 * c8);
        float4 const w1 = *reinterpret_cast<float4 const *>(wi + 8 * c8 + 4);
        __nv_bfloat16 const *hb = reinterpret_cast<__nv_bfloat16 const *>(&hh);
        __nv_bfloat16 const *kb = reinterpret_cast<__nv_bfloat16 const *>(&kk);
        float const w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int e = 0; e < 8; e++) {
          float const hf = __bfloat162float(hb[e]), kf = __bfloat162float(kb[e]);
          ssh += hf * hf;
          ssk += kf * kf;
          d += hf * w[e] * kf; // (h w) key, as h * weight * key
        }
      }
    }
    if (v == 0 && real) {
      STAGE_STAMP_AT(1) // timing build: thread 0's kv landed
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ssh += __shfl_xor_sync(0xffffffffu, ssh, o);
      ssk += __shfl_xor_sync(0xffffffffu, ssk, o);
      d += __shfl_xor_sync(0xffffffffu, d, o);
    }
    if (lane == 0) {
      red_eg[warp][0] = ssh;
      red_eg[warp][1] = ssk;
      red_eg[warp][2] = d;
    }
    __syncthreads();
    ssh = ssk = d = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) { // the warps in order: every thread the same
      ssh += red_eg[q][0];
      ssk += red_eg[q][1];
      d += red_eg[q][2];
    }
    float const rstd =
        rsqrtf(ssh / (float)H + eps) * rsqrtf(ssk / (float)H + eps);
    float const dot = d * rstd * (float)(1.0 / sqrt((double)H));
    float const z = copysignf(sqrtf(fmaxf(fabsf(dot), clamp)), dot);
    float const gate = 1.f / (1.f + expf(-z));
#pragma unroll 1
    for (int j = 0; j < NJ; j++) {
      int const c8 = v + 256 * j;
      if (c8 < V) {
        uint4 const hh = *reinterpret_cast<uint4 const *>(Ri + 8 * c8);
        uint4 const vv = ld16_poll(at(set, HC * H + 8 * c8));
        __nv_bfloat16 const *hb = reinterpret_cast<__nv_bfloat16 const *>(&hh);
        __nv_bfloat16 const *vb = reinterpret_cast<__nv_bfloat16 const *>(&vv);
        float a[8];
#pragma unroll
        for (int e = 0; e < 8; e++) {
          a[e] = __bfloat162float(hb[e]) + gate * __bfloat162float(vb[e]);
        }
        uint4 const o = pack_bf16x8(make_float4(a[0], a[1], a[2], a[3]),
                                    make_float4(a[4], a[5], a[6], a[7]));
        if (real) {
          // one 16-B store (the compiler split this into four STG.E here)
          uint32_t const *ow = reinterpret_cast<uint32_t const *>(&o);
          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(
                           out + ((size_t)t * HC + i) * H + 8 * c8),
                       "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3])
                       : "memory");
          if constexpr (REARM) {
            rearm16(at(set, i * H + 8 * c8)); // key j: read (its one reader)
          }
        }
      }
    }
    __syncthreads(); // (every thread's value loads and R'' stores have landed)
    // (13.ar.36) ONE token-wide barrier, and one counter: the value's re-arm (TEN, serving build) and the R''
    // the NX block reads both need all HC tasks of token t done reading AND done storing, so they share it.
    constexpr bool NX_SYNC = NX || (TEN && REARM);
    if constexpr (NX_SYNC) {
      if (real) {
        if (v == 0) {
          cnt_add(vcnt, 1); // release: this task's kv reads and its R'' store
          if (i == 0) {
            cnt_wait(vcnt, HC); // acquire: all HC tasks of token t
          }
        }
        __syncthreads();
      }
    }
    if constexpr (TEN) { // the value: re-armed by task (0, t) after all HC
      if (REARM && real && i == 0) {
#pragma unroll 1
        for (int c8 = v; c8 < V; c8 += 256) {
          rearm16(at(set, HC * H + 8 * c8));
        }
      }
    } else if (REARM && real && v < VQ) { // quarter i of the value
      rearm16(at(set, HC * H + 8 * (VQ * i + v)));
    }
    if constexpr (NX) { // the next input (every HC task of token t stored R'')
      if (i == 0) {
        __shared__ float red_x[8];
        // (NX) the first pass's bf16-rounded y of this token (V 8-column
        // vectors, 10 KB at H = 5120): the second pass reads it back instead
        // of re-reading the four R'' streams and recomputing the sum.
        __shared__ uint4 eg_y[V];
        float p[HC];
        if constexpr (HC == 4) {
          float4 const pv =
              *reinterpret_cast<float4 const *>(pre + (size_t)t * HC);
          p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;
        } else {
#pragma unroll
          for (int k = 0; k < HC; k++) {
            p[k] = pre[(size_t)t * HC + k];
          }
        }
        float ss = 0.f;
#pragma unroll 1
        for (int j = 0; j < NJ; j++) {
          int const c8 = v + 256 * j;
          if (c8 < V) {
            float y[8];
#pragma unroll
            for (int e = 0; e < 8; e++) {
              y[e] = 0.f;
            }
#pragma unroll
            for (int k = 0; k < HC; k++) {
              uint4 const r = __ldcg(reinterpret_cast<uint4 const *>(
                  out + ((size_t)t * HC + k) * H + 8 * c8));
              __nv_bfloat16 const *rb =
                  reinterpret_cast<__nv_bfloat16 const *>(&r);
#pragma unroll
              for (int e = 0; e < 8; e++) {
                y[e] += p[k] * __bfloat162float(rb[e]);
              }
            }
            __nv_bfloat16 b[8];
            uint32_t w4[4];
#pragma unroll
            for (int e = 0; e < 8; e++) {
              b[e] = __float2bfloat16(y[e]);
            }
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++) {
              w4[k2] = (uint32_t)__bfloat16_as_ushort(b[2 * k2]) |
                       ((uint32_t)__bfloat16_as_ushort(b[2 * k2 + 1]) << 16);
            }
            eg_y[c8] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
#pragma unroll
            for (int e = 0; e < 8; e++) {
              float const r = __bfloat162float(b[e]);
              ss += r * r;
            }
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          ss += __shfl_xor_sync(0xffffffffu, ss, o);
        }
        if (lane == 0) {
          red_x[warp] = ss;
        }
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int q = 0; q < 8; q++) {
          tot += red_x[q];
        }
        float const rn = rsqrtf(tot / (float)H + norm_eps);
#pragma unroll 1
        for (int j = 0; j < NJ; j++) {
          int const c8 = v + 256 * j;
          if (c8 < V) {
            uint4 const yw = eg_y[c8];
            uint32_t const *yw32 = reinterpret_cast<uint32_t const *>(&yw);
            float y[8];
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++) {
              y[2 * k2] = __uint_as_float(yw32[k2] << 16);
              y[2 * k2 + 1] = __uint_as_float(yw32[k2] & 0xFFFF0000u);
            }
            uint4 const gm = __ldg(reinterpret_cast<uint4 const *>(gam + 8 * c8));
            __nv_bfloat16 const *gb =
                reinterpret_cast<__nv_bfloat16 const *>(&gm);
            uint4 ou;
            __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&ou);
#pragma unroll
            for (int e = 0; e < 8; e++) {
              ob[e] = __float2bfloat16(y[e] * rn * __bfloat162float(gb[e]));
            }
            if (real) {
              uint32_t const *ow = reinterpret_cast<uint32_t const *>(&ou);
              asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(
                               xo + (size_t)t * H + 8 * c8),
                           "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3])
                           : "memory");
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// engram_gate task (copy x, token y): SEND = the allreduce_send node that
// gathered kv (rows of W = its params[0]); POST = the node whose output R' is
// (its counter: all its tasks); PARAMS {H, HC, eps (fp32 bits), clamp (fp32
// bits)}; BUF_SLOTS {R' [T][HC H] bf16, w [HC][H] fp32, R'' [T][HC H] bf16}
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class SEND,
          class POST,
          class... IN>
__device__ __forceinline__ void run_engram_gate(Maps const &,
                                                G const &g,
                                                KernelLocals &L,
                                                StaticTask const &tk,
                                                bool warm = true) {
  constexpr bool TEN = param_or<PARAMS, 4, 0>() == 1; // kv: a graph tensor
  constexpr bool NX = param_or<PARAMS, 6, 0>() == 1;   // and the next input
  constexpr int H = PARAMS::v[0], HC = PARAMS::v[1],
                W = TEN ? param_or<PARAMS, 5, 8>() : SEND::v[0];
  static_assert(TEN || (SEND::buf >= 0 && exchange_bytes[SEND::buf] ==
                                              (size_t)GPUS * T * W * 2),
                "engram_gate: kv as sent, [GPUS][T][W] bf16 in the exchange "
                "region");
  static_assert(!TEN || SELF::counter >= 0,
                "engram_gate (kv a tensor): its counters, one a token");
  // (13.ar.36) the NX block needs the same token-wide counter with kv in the exchange region: `output`'s HC rows of
  // token t are written by that token's HC tasks, and task (0, t) reads all of them.
  static_assert(!NX || SELF::counter >= 0,
                "engram_gate NX: its counters, one a token");
  // (FINDINGS 12.59.5) POST::counter < 0: R' is a graph input (the hop's so, written by another kernel); the
  // launch that follows the hop on the same stream already sees it complete, so there is no counter to wait on.
  static_assert(POST::counter >= 0 || SELF::counter >= 0,
                "engram_gate: an external R' needs the tensor-kv mode (SELF::counter)");
  static_assert(SELF::x == HC && SELF::y == T,
                "engram_gate: grid (HC copies, T tokens)");
  // The TEN / NX buffers exist only in those builds (BUF_SLOTS is the plain
  // {R', w, R''} for them): picking one with ?: still instantiates slot_at for
  // the arm not taken, so a plain build would need slots it never declares.
  uint32_t *post_cnt = cnt_now(g);
  uint32_t post_need = 0u;   // (12.59.5) an external R' is complete by stream order: nothing to wait on
  if constexpr (POST::counter >= 0) {
    post_cnt = cnt_now(g) + POST::counter;
    post_need = (uint32_t)(POST::x * POST::y * POST::z);
  }
  // (FINDINGS 12.59.6) the 3-generation kv: this launch reads generation STEP_GEN % 3 (params 6/7 = flag, slot)
  size_t ten_set = 0;
  if constexpr (TEN) {
    if constexpr (param_or<PARAMS, 8, 0>() == 1) {
      int const *sp = buf_at<int const>(g, slot_at<BUF_SLOTS, PARAMS::v[9]>());
      ten_set = (size_t)((unsigned)(*sp) % 3u) * (size_t)(GPUS * T * W * 2);
    }
  }
  unsigned char const *kvt = nullptr;
  uint32_t *vcnt = nullptr;
  float const *pre = nullptr;
  __nv_bfloat16 const *gam = nullptr;
  __nv_bfloat16 *xo = nullptr;
  if constexpr (TEN) {
    kvt = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 3>());
  }
  // (13.ar.36) the token's counter is the same object whichever producer kv came from: the NX block needs it with
  // kv in the exchange region too, which is why it is not inside the TEN branch.
  if constexpr (NX || (TEN && REARM)) {
    vcnt = cnt_now(g) + SELF::counter + tk.y;
  }
  if constexpr (NX) {
    pre = buf_at<float const>(g, slot_at<BUF_SLOTS, 4>());
    gam = buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 5>());
    xo = buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 6>());
  }
  engram_gate_task<TEN ? 0 : exchange_offset[TEN ? 0 : SEND::buf], H, HC, W, TEN, NX>(
      g,
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<float const>(g, slot_at<BUF_SLOTS, 1>()),
      buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 2>()),
      post_cnt,
      post_need,
      tk.x,
      tk.y,
      __int_as_float(PARAMS::v[2]),
      __int_as_float(PARAMS::v[3]),
      warm,
      kvt,
      vcnt,
      pre,
      gam,
      xo,
      NX ? __int_as_float(param_or<PARAMS, 7, 0>()) : 0.f, ten_set STAGE_STAMP_ARG(L.stage_stamps));
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_engram_gate() {
  return 0;
}

} // namespace static_mk
