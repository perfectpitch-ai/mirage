// tasks/residual_add.cuh -- y = bf16(bf16(o + S) + prefix), task x of grid
// (NSLICE, 1, 1) = slice x of y ([T][H] bf16; H = the node's params[0]): S from
// sum_gpus's buffer, prefix (the residual) a graph input. o has one of two
// sources; its buffer distinguishes them:
//   sum_send: in the exchange region, from the GPU that owns the columns (K3)
//   sum_gpus: a second sum_gpus buffer ([T][H] bf16, this GPU), polled as S
//      (GLM-5.3: o = the routed sum, S = the shared expert's sum)
// A sublayer with one sum has no o (ONE). Then y = bf16(S + prefix). In the
// DSA attention layer, S is the attention output.
#pragma once
#include "../core.cuh"
#include "sum_send.cuh" // the layout of its input o

namespace static_mk {

// ---- head-refine26 (default off): DSV41_HEAD_FP8_REFINE=1 exact bf16 top-K refine of the e4m3 LM head ----
// Three task behaviours share the registered residual_add task type (a packed sentinel in params[0]; the Python layer
// StaticMegakernel.head_fp8_refine_nodes adds the nodes). Header-only: no C++ task-registration change.
//   mode 0 head_topk:  grid (T,1): poll this rank's slice of the allreduce_send head_sent exchange buffer, select the
//                      per-rank top-K approximate bf16 logits (value desc, global id asc), write {float val, int id}.
//   mode 1 head_cand:  grid (T,K): exact bf16 dot x[t] . head_w[id - rank N] (fp32, then bf16-rounded) for one
//                      candidate, multicast 16 B {exact, id, approx, 0} into the candidate exchange buffer's rank slot.
//   mode 2 head_ref:   grid (T,1): wait the gather's counter, poll every rank's candidates, pick the exact maximum
//                      (tie smaller id), write max(exact, nextafter(max_approx, +inf)) into logits[t][winner] so the
//                      existing argmax path emits the bf16-head greedy token; the id goes to the node's own buffer.
static constexpr unsigned HEAD_REFINE_MARK = 0xA0000000u;

__device__ __forceinline__ float head_refine_next(float v) {
  unsigned const b = __float_as_uint(v);
  if ((b & 0x80000000u) == 0u) {
    return __uint_as_float(b + 1u);          // positive finite: one fp32 ulp toward +inf
  }
  if (b == 0x80000000u) {
    return __uint_as_float(1u);              // -0.0 -> smallest positive denormal
  }
  return __uint_as_float(b - 1u);            // negative finite: one fp32 ulp toward +inf
}

template <class SELF, class PARAMS, class BUF_SLOTS, class SSUM, class O, size_t SEND_OFF, int HK, int HN>
__device__ __forceinline__ void head_refine_topk_task(G const &g, int t) {
  constexpr int HW = SSUM::v[0];
  static_assert(SSUM::counter < 0 && SSUM::buf >= 0 && exchange_bytes[SSUM::buf] == (size_t)GPUS * T * HW * 2,
                "head topk: sent from an allreduce_send node's exchange buffer");
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == 0, "head topk: its own output buffer");
  static_assert(HN > 0 && HN < (1 << 14) && HN % 8 == 0 && HN <= HW, "head topk: N whole 8-column vectors of W");
  constexpr int NV = HN / 8;
  constexpr int KV = (NV + 255) / 256;
  static_assert(KV >= 1 && KV <= 8, "head topk: at most 8 vectors a thread (N <= 16384)");
  unsigned char const *row = g.rv + SEND_OFF + rg_set() +
                             (size_t)g.rank * ((size_t)T * HW * 2) + (size_t)t * HW * 2;
  // Poll this thread's vectors into registers (constant-indexed after unrolling; no address-taking, no local
  // arrays). The per-pass selection below scans them via unrolled constant indices too.
  uint4 u[KV];
  uint32_t todo = 0;
#pragma unroll
  for (int j = 0; j < KV; j++) {
    int const v = threadIdx.x + 256 * j;
    if (v < NV) {
      todo |= 1u << j;
    }
  }
  while (todo) {
#pragma unroll
    for (int j = 0; j < KV; j++) {
      if (todo & (1u << j)) {
        int const v = threadIdx.x + 256 * j;
        u[j] = ld16_poll(row + (size_t)v * 16);
      }
    }
#pragma unroll
    for (int j = 0; j < KV; j++) {
      if ((todo & (1u << j)) && valid16(u[j])) {
        todo &= ~(1u << j);
      }
    }
    if (todo) {
      poll_pause(STATIC_POLL_NS);
    }
  }
  __shared__ float tk_v[8];
  __shared__ int tk_i[8];
  __shared__ float tk_pv;
  __shared__ int tk_pi;
  float *ob = buf_at<float>(g, SELF::buf);
  int *oi = reinterpret_cast<int *>(ob);
  float const ninf = -__int_as_float(0x7f800000);
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    tk_pv = __int_as_float(0x7f800000);
    tk_pi = -1;
  }
  __syncthreads();
  for (int k = 0; k < HK; k++) {
    float const pv = tk_pv;
    int const pi = tk_pi;
    float bv = ninf;
    int bi = 0x7fffffff;
#define HR_TOPK_CAND(VAL, IDX)                                                         \
    do {                                                                               \
      float const _v = (VAL);                                                          \
      int const _i = (IDX);                                                            \
      if ((_v < pv || (_v == pv && _i > pi)) && (_v > bv || (_v == bv && _i < bi))) {  \
        bv = _v;                                                                       \
        bi = _i;                                                                       \
      }                                                                                \
    } while (0)
#pragma unroll
    for (int j = 0; j < KV; j++) {
      int const v = threadIdx.x + 256 * j;
      if (v < NV) {
        uint4 const w = u[j];
        int const base = g.rank * HN + v * 8;
        HR_TOPK_CAND(__uint_as_float(w.x << 16), base + 0);
        HR_TOPK_CAND(__uint_as_float(w.x & 0xffff0000u), base + 1);
        HR_TOPK_CAND(__uint_as_float(w.y << 16), base + 2);
        HR_TOPK_CAND(__uint_as_float(w.y & 0xffff0000u), base + 3);
        HR_TOPK_CAND(__uint_as_float(w.z << 16), base + 4);
        HR_TOPK_CAND(__uint_as_float(w.z & 0xffff0000u), base + 5);
        HR_TOPK_CAND(__uint_as_float(w.w << 16), base + 6);
        HR_TOPK_CAND(__uint_as_float(w.w & 0xffff0000u), base + 7);
      }
    }
#undef HR_TOPK_CAND
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float const ov = __shfl_down_sync(0xffffffffu, bv, o);
      int const oidx = __shfl_down_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oidx < bi)) {
        bv = ov;
        bi = oidx;
      }
    }
    if (lane == 0) {
      tk_v[warp] = bv;
      tk_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = tk_v[0];
      int gi = tk_i[0];
#pragma unroll
      for (int w = 1; w < 8; w++) {
        if (tk_v[w] > gv || (tk_v[w] == gv && tk_i[w] < gi)) {
          gv = tk_v[w];
          gi = tk_i[w];
        }
      }
      tk_pv = gv;
      tk_pi = gi;
      ob[2 * (t * HK + k)] = gv;
      oi[2 * (t * HK + k) + 1] = gi;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    cnt_add(cnt_now(g) + SELF::counter, 1);
  }
  __syncthreads();
}

template <class SELF, class PARAMS, class BUF_SLOTS, class SSUM, class O, size_t SELF_OFF, int HK, int HN>
__device__ __forceinline__ void head_refine_dot_task(G const &g, int t, int k) {
  static_assert(SSUM::counter >= 0 && SSUM::buf >= 0 && exchange_bytes[SSUM::buf] == 0,
                "head refine: topk producer with its count and buffer");
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == (size_t)GPUS * T * HK * 16,
                "head refine: its candidate exchange buffer");
  static_assert(HN > 0 && HN < (1 << 14) && HN % 8 == 0, "head refine: N");
  constexpr int HID = 5120;   // head_demo.HID; head_fp8_refine_nodes asserts it
  __shared__ float hr_s[8];
  if (threadIdx.x == 0) {
    cnt_wait(cnt_now(g) + SSUM::counter, SSUM::x * SSUM::y * SSUM::z);
  }
  __syncthreads();
  float const *kv = reinterpret_cast<float const *>(buf_at<float>(g, SSUM::buf));
  int const idx = t * HK + k;
  float const approx = kv[2 * idx];
  int const id = reinterpret_cast<int const *>(kv)[2 * idx + 1];
  int const row = id - g.rank * HN;
  float exact = -__int_as_float(0x7f800000);
  if (row >= 0 && row < HN) {
    __nv_bfloat16 const *xr = buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()) + (size_t)t * HID;
    __nv_bfloat16 const *wr = buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 1>()) + (size_t)row * HID;
    float acc = 0.f;
    for (int c = threadIdx.x; c < HID / 8; c += 256) {
      uint4 const xv = *reinterpret_cast<uint4 const *>(xr + 8 * c);
      uint4 const wv = *reinterpret_cast<uint4 const *>(wr + 8 * c);
      // bf16 pairs in each u32 word (low half first): shift the 16-bit halves into fp32 directly (no
      // address-taking of a local, keeps xv/wv in registers).
      acc += __uint_as_float(xv.x << 16) * __uint_as_float(wv.x << 16);
      acc += __uint_as_float(xv.x & 0xffff0000u) * __uint_as_float(wv.x & 0xffff0000u);
      acc += __uint_as_float(xv.y << 16) * __uint_as_float(wv.y << 16);
      acc += __uint_as_float(xv.y & 0xffff0000u) * __uint_as_float(wv.y & 0xffff0000u);
      acc += __uint_as_float(xv.z << 16) * __uint_as_float(wv.z << 16);
      acc += __uint_as_float(xv.z & 0xffff0000u) * __uint_as_float(wv.z & 0xffff0000u);
      acc += __uint_as_float(xv.w << 16) * __uint_as_float(wv.w << 16);
      acc += __uint_as_float(xv.w & 0xffff0000u) * __uint_as_float(wv.w & 0xffff0000u);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, o);
    }
    if ((threadIdx.x & 31) == 0) {
      hr_s[threadIdx.x >> 5] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        s += hr_s[w];
      }
      exact = __bfloat162float(__float2bfloat16(s));
    }
  }
  if (threadIdx.x == 0) {
    uint4 const entry = make_uint4(__float_as_uint(exact), (unsigned)id, __float_as_uint(approx), 0u);
    push16(g, SELF_OFF + (((size_t)g.rank * T + t) * HK + k) * 16, entry);
  }
  __syncthreads();
}

template <class SELF, class PARAMS, class BUF_SLOTS, class SSUM, class O, size_t SLOT_OFF, int HK, int HN, int SLOT>
__device__ __forceinline__ void head_refine_reduce_task(G const &g, int t) {
  static_assert(SSUM::counter >= 0, "head reduce: the gather's counter");
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == 0, "head reduce: its own ids buffer");
  static_assert(SLOT >= 0 && SLOT < MAX_BUFS && exchange_bytes[SLOT] == (size_t)GPUS * T * HK * 16,
                "head reduce: the candidate exchange buffer slot");
  static_assert(HN > 0 && HN < (1 << 14) && HN % 8 == 0, "head reduce: N");
  __shared__ float hr_v[8], hr_a[8];
  __shared__ int hr_i[8];
  if (threadIdx.x == 0) {
    cnt_wait(cnt_now(g) + SSUM::counter, SSUM::x * SSUM::y * SSUM::z);
  }
  __syncthreads();
  constexpr int NE = GPUS * HK;
  unsigned char const *base = g.rv + SLOT_OFF + rg_set();
  float bv = -__int_as_float(0x7f800000);
  int bi = 0x7fffffff;
  float ma = -__int_as_float(0x7f800000);
  for (int e = threadIdx.x; e < NE; e += 256) {
    int const r = e / HK, k = e - r * HK;
    unsigned char const *p = base + (((size_t)r * T + t) * HK + k) * 16;
    uint4 u = ld16_poll(p);
    while (!valid16(u)) {
      poll_pause(STATIC_POLL_NS);
      u = ld16_poll(p);
    }
    float const ev = __uint_as_float(u.x);
    int const id = (int)u.y;
    float const av = __uint_as_float(u.z);
    if (ev > bv || (ev == bv && id < bi)) {
      bv = ev;
      bi = id;
    }
    if (av > ma) {
      ma = av;
    }
    rearm16(p);
  }
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float const ov = __shfl_down_sync(0xffffffffu, bv, o);
    int const oi = __shfl_down_sync(0xffffffffu, bi, o);
    float const oa = __shfl_down_sync(0xffffffffu, ma, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
    if (oa > ma) {
      ma = oa;
    }
  }
  if (lane == 0) {
    hr_v[warp] = bv;
    hr_i[warp] = bi;
    hr_a[warp] = ma;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gv = -__int_as_float(0x7f800000);
    int gi = 0x7fffffff;
    float gm = -__int_as_float(0x7f800000);
#pragma unroll
    for (int w = 0; w < 8; w++) {
      if (hr_v[w] > gv || (hr_v[w] == gv && hr_i[w] < gi)) {
        gv = hr_v[w];
        gi = hr_i[w];
      }
      if (hr_a[w] > gm) {
        gm = hr_a[w];
      }
    }
    float wv = gv;
    if (!(wv > gm)) {
      wv = head_refine_next(gm);
    }
    buf_at<float>(g, slot_at<BUF_SLOTS, 0>())[(size_t)t * GPUS * HN + (size_t)gi] = wv;
    buf_at<int>(g, SELF::buf)[t] = gi;
  }
  __syncthreads();
}

// residual_add task x of NSLICE (ssum: sum_gpus's buffer). OSUM false: o is
// at OOFF in the exchange region (sum_send). OSUM true: o is osum, a sum_gpus
// buffer. With ONE, there is no o, and osum, OOFF and OSUM are not used.
template <int NSLICE, size_t OOFF, int H, bool OSUM, bool ONE = false>
__device__ __forceinline__ void residual_add_task(G const &g,
                                                  __nv_bfloat16 *ssum,
                                                  __nv_bfloat16 *osum,
                                                  __nv_bfloat16 const *prefix,
                                                  __nv_bfloat16 *y,
                                                  int x) {
  constexpr size_t O_RANK = o_rank_bytes(H);
  int const nv = T * H / 8, lo = (int)((long long)nv * x / NSLICE),
            hi = (int)((long long)nv * (x + 1) / NSLICE);
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    int const t = i / (H / 8), c = (i - t * (H / 8)) * 8, r = c / (H / GPUS),
              cc = c - r * (H / GPUS);
    // prefix (a graph input) and S (landed long before o) are loaded before o
    // is polled (with o): the round trips overlap
    uint4 const pu =
        *reinterpret_cast<uint4 const *>(prefix + (size_t)t * H + c);
    unsigned char const *sp =
        reinterpret_cast<unsigned char const *>(ssum + (size_t)t * H + c);
    uint4 su = ld16_relaxed(sp);
    unsigned char const *op = nullptr;
    uint4 ou = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!ONE) {
      op = OSUM ? reinterpret_cast<unsigned char const *>(osum +
                                                          (size_t)t * H + c)
                : g.rv + OOFF + (size_t)r * O_RANK +
                      (size_t)t * (H / GPUS) * 2 + cc * 2 + rg_set();
      ou = poll16(op);
    }
    while (!valid16w(su)) {
      __nanosleep(64);
      su = ld16_relaxed(sp);
    }
    __nv_bfloat16 const *ob = reinterpret_cast<__nv_bfloat16 const *>(&ou),
                        *sb = reinterpret_cast<__nv_bfloat16 const *>(&su);
    __nv_bfloat16 const *pb = reinterpret_cast<__nv_bfloat16 const *>(&pu);
    uint4 yu;
    __nv_bfloat16 *yb = reinterpret_cast<__nv_bfloat16 *>(&yu);
    for (int k = 0; k < 8; k++) {
      float a = __bfloat162float(sb[k]);
      if constexpr (!ONE) {
        a = __bfloat162float(__float2bfloat16(__bfloat162float(ob[k]) + a));
      }
      yb[k] = __float2bfloat16(a + __bfloat162float(pb[k]));
    }
    *reinterpret_cast<uint4 *>(y + (size_t)t * H + c) = yu;
    if constexpr (REARM) { // the one reader of these 16 B of S (and of o);
                           // after y is written
      rearm16(sp);
      if constexpr (!ONE) {
        rearm16(op);
      }
    }
  }
  __syncthreads();
}

// residual_add task x: slice x of SELF::x of y; SSUM: the addend's node
// (sum_gpus), O: the input's node (sum_send, its output in the exchange
// region; or sum_gpus). With one sum, the node has no o. Then O is the
// producer of the residual, which is a graph input (O::x == 0), and IN is
// empty. PARAMS {H}; BUF_SLOTS {the residual, y (graph tensors, [T][H]
// bf16)}
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class SSUM,
          class O,
          class... IN>
__device__ __forceinline__ void run_residual_add(Maps const &,
                                                 G const &g,
                                                 KernelLocals &,
                                                 StaticTask const &tk) {
  constexpr unsigned HEADREF = (unsigned)param_or0<PARAMS, 0>();
  if constexpr ((HEADREF & 0xF0000000u) == HEAD_REFINE_MARK) {
    constexpr int HMODE = (int)((HEADREF >> 26) & 3u);
    constexpr int HSLOT = (int)((HEADREF >> 20) & 63u);
    constexpr int HK = (int)((HEADREF >> 14) & 63u);
    constexpr int HN = (int)(HEADREF & 0x3FFFu);
    static_assert(HMODE >= 0 && HMODE <= 2 && HK >= 1 && HN > 0, "head refine: mode/K/N");
    static_assert(!REARM, "head refine needs REARM off (the default serving build)");
    static_assert(sizeof...(IN) == 0, "head refine: the node has two inputs (producer SSUM, O)");
    if constexpr (HMODE == 0) {
      static_assert(SELF::x == T && SELF::y == 1 && SELF::z == 1, "head topk: grid (T,1,1)");
      static_assert(SELF::counter >= 0 && SELF::buf >= 0, "head topk: a counter and its output buffer");
      head_refine_topk_task<SELF, PARAMS, BUF_SLOTS, SSUM, O, exchange_offset[SSUM::buf], HK, HN>(g, tk.x);
    } else if constexpr (HMODE == 1) {
      static_assert(SELF::x == T && SELF::y == HK && SELF::z == 1, "head refine: grid (T,K,1)");
      head_refine_dot_task<SELF, PARAMS, BUF_SLOTS, SSUM, O, exchange_offset[SELF::buf], HK, HN>(g, tk.x, tk.y);
    } else {
      static_assert(SELF::x == T && SELF::y == 1 && SELF::z == 1, "head reduce: grid (T,1,1)");
      head_refine_reduce_task<SELF, PARAMS, BUF_SLOTS, SSUM, O, exchange_offset[HSLOT], HK, HN, HSLOT>(g, tk.x);
    }
  } else {
  constexpr int H = PARAMS::v[0];
  constexpr bool ONE = O::x == 0; // one sum: no o
  static_assert(ONE == (sizeof...(IN) == 0),
                "residual_add: one sum has 2 inputs, two sums have 3");
  constexpr bool OSUM = !ONE && exchange_bytes[O::buf] == 0; // o from sum_gpus
  static_assert(H % (8 * GPUS) == 0,
                "residual_add: whole 8-column vectors of every GPU's part");
  static_assert(
      SSUM::buf >= 0 &&
          (ONE || (O::buf >= 0 &&
                   (OSUM ? exchange_bytes[O::buf] == 0
                         : exchange_bytes[O::buf] ==
                               (size_t)GPUS * o_rank_bytes(H)))),
      "residual_add: S from sum_gpus's buffer, o from sum_send's "
      "(or from a second sum_gpus buffer), or no o");
#ifdef STATIC_RESET_IN_KERNEL
  if constexpr (PDL_TRIGGER == 2) {
    asm volatile("griddepcontrol.launch_dependents;" ::
                     : "memory"); // PDL: near the end (the last task)
  }
#endif
  residual_add_task<SELF::x, ONE ? 0 : exchange_offset[O::buf], H, OSUM, ONE>(
      g,
      buf_at<__nv_bfloat16>(g, SSUM::buf),
      ONE ? nullptr : buf_at<__nv_bfloat16>(g, O::buf),
      buf_at<__nv_bfloat16 const>(g, slot_at<BUF_SLOTS, 0>()),
      buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 1>()),
      tk.x);
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_residual_add() {
  return 0;
}

} // namespace static_mk
