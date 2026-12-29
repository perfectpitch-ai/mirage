// tasks/sparse_stage.cuh -- (attn-major stage split, DSV41_SA_STAGE_SPLIT=1)
// The sparse_attn prologue's K staging/dequant, hoisted into its own task so
// the compute task does not occupy 60 SMs during the whole projection front.
// Grid (T, NS, 1): task (t, s) stages token t's pair s into the sa_kstage
// buffer [T][NS][128][SA_QLD] bf16 (layout identical to sparse_attn's smem K):
//   s == 0: the window pair's OLD rows li in [0, W-1-t) (rows written by
//           earlier launches; the launch's own newest t+1 rows are staged by
//           the compute task after its kv_post wait, unchanged).
//   s >= 1: compressed pair c = s-1: list ids via compress_idx/compress_pages
//           and sa_unpack_k<128, V4> with the global destination (bit-exact
//           bf16 rows, same helper the in-task prologue used).
// After writing its rows the task releases the stage counter 1 + t*NS + s (and
// the node aggregate word 0); the compute task cnt_wait()s that word, copies
// the staged rows into its smem K and runs the unchanged QK/softmax/PV/tail.
#pragma once
#include "../core.cuh"
#include "sparse_attn.cuh"

namespace static_mk {

template <class SELF, class PARAMS, class BUF_SLOTS, class MAP_SLOTS, class... IN>
__device__ __forceinline__ void run_sparse_stage(Maps const &, G const &g,
                                                 KernelLocals &L,
                                                 StaticTask const &tk) {
  constexpr int T_ = PARAMS::v[0], W = PARAMS::v[1], NC = PARAMS::v[2],
                CAP = PARAMS::v[3];
  constexpr bool V4 = PARAMS::v[4] != 0;
  constexpr int NS = 1 + NC / 128;
  static_assert(T_ == SELF::x && NS == SELF::y && SELF::z == 1,
                "sparse_stage: grid (T, NS, 1)");
  static_assert(V4, "sparse_stage: first slice is the V4 window/compressed cache");
  int const t = tk.x, s = tk.y;
  char *const sm = L.sm;
  unsigned char const *cache = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 0>());
  int const *pos = buf_at<int const>(g, slot_at<BUF_SLOTS, 1>());
  int const *wrows = buf_at<int const>(g, slot_at<BUF_SLOTS, 2>());
  unsigned char const *ccache = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 3>());
  int const *cidx = buf_at<int const>(g, slot_at<BUF_SLOTS, 4>());
  int const *cpages = buf_at<int const>(g, slot_at<BUF_SLOTS, 5>());
  __nv_bfloat16 *const out = buf_at<__nv_bfloat16>(g, SELF::buf);
  __nv_bfloat16 *const gk = out + (size_t)(t * NS + s) * 128 * SA_QLD;
  int const tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (s > 0) {
    // compressed pair c = s - 1: same id mapping and dequant helper as the
    // in-task prologue, destination shifted to the staging buffer.
    int *const ids = reinterpret_cast<int *>(sm + SA_OFF_I);
    int const c = s - 1;
    for (int i = tid; i < 128; i += 256) {
      int const *a = cidx + (size_t)t * NC + 128 * c + i;
      int const id = *a;
      ids[i] = id >= 0 ? cpages[(size_t)t * (CAP / SA_CPAGE) + id / SA_CPAGE] * SA_CPAGE +
                              id % SA_CPAGE
                        : -1;
    }
    __syncthreads();
    sa_stage_k<128, true>(ccache, ids, 0, true, sm);
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    sa_unpack_k<128, true>(ccache, ids, 0, true, sm, gk);
  } else {
    // window pair: old rows li in [0, W-1-t) only. Rows [W-1-t, W-1) are
    // this launch's staged rows and row W-1 is the newest row: the compute
    // task stages them after its kv wait, exactly as before.
    int const p = pos[t];
    int const lo = p >= W - 1 ? 0 : W - 1 - p;
    int const *const wr = wrows + (size_t)t * W;
    int const old_end = W - 1 - t;
    for (int li = w; li < old_end; li += 8) {
      __nv_bfloat16 *const dst = gk + (size_t)li * SA_QLD + 16 * l;
      if (li >= lo) {
        sa_v4_load16(cache, wr[W - 1 - li], l, dst);
      } else {
        reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    cnt_add(g.cnt + SELF::counter, 1);
    cnt_add(g.cnt + SELF::counter + 1 + t * NS + s, 1);
  }
}

template <class SELF, class PARAMS, class BUF_SLOTS, class MAP_SLOTS, class... IN>
constexpr int smem_sparse_stage() {
  return SA_SMEM;
}

} // namespace static_mk
