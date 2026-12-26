// host.cuh -- the host code of the generated layer (static_schedule.py includes
// it in the layer's host part and calls the functions at the end of this file).
// It builds what the layers declared (static_megakernel.py host_slot_args), the
// same way for every task type:
//   "buf.<slot>" -> "<kind> <name> <bytes> <reset> <by reader>": G::buf[slot].
//     kind: out (a node's output: the graph tensor of that name if the caller
//       gave one, else allocated here), scratch (allocated here; 0 bytes:
//       none), tensor (the graph tensor of that name, read by pointer) or
//       exchange (in the exchange region at core.cuh exchange_offset[slot];
//       both sets).
//     reset: the byte value it is filled with before each launch (-1: none).
//     by reader 1: its one reader re-arms it in the kernel (REARM), so a
//       STATIC_RESET_IN_KERNEL host fills it only once.
//   "map.<slot>" -> "<kind> <source> <dims...>": Maps::m[slot].
//     source: t:<tensor name> (a graph tensor or a node's output buffer by its
//       tensor name) or b:<buffer slot>+<byte offset>.
//     kind and dims: bf16 <rows> <K> <box rows> | wblk <pieces> <box pieces> |
//       wblk8 <pieces> <box pieces> | wblk8p <pieces> <box pieces> |
//       wblk8t <pieces> <box pieces> <box rows> | mega_w2 <experts> <rows> <K> <box pieces> |
//       sf <chunks> <box chunks> |
//       act8 <K bytes> <rows> | act8kt <K bytes> <rows> <K tiles> |
//       w8kt <K bytes> <rows> <K tiles> [<valid rows> <valid K tiles>] |
//       w8kt64 <K bytes> <rows> <K tiles> [<valid rows> <valid K tiles>]
//       (w8kt boxes 128 weight rows, w8kt64 64 rows; the optional pair
//       narrows the TMA global dims: rows at/after
//       <valid rows> and K tiles at/after <valid K tiles> are OOB-zero-filled
//       while the strides stay the tensor's full K bytes)
// The node output buffers are allocated first, then the scratch buffers, then
// the counters and the time stamps. Keep this order: the buffers' addresses
// decide where they fall in L2, and a different order makes the layer slower.
#pragma once
#include "core.cuh"
// (13.ar.108) DSV41_SHARE_MODULES: how many layers may share one module, hence how many copies of the module's launch
// state it carries. The largest kind in the 40-layer graph is reuse r2 / r1 at 15 layers each.
#ifndef STATIC_SHARE_SLOTS
#define STATIC_SHARE_SLOTS 24
#endif
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <map>
#include <string>
#include <vector>

namespace static_host {
using namespace static_mk;

#define MKS_CU(x)                                                              \
  do {                                                                         \
    CUresult r_ = (x);                                                         \
    if (r_ != CUDA_SUCCESS) {                                                  \
      const char *s_;                                                          \
      cuGetErrorString(r_, &s_);                                               \
      fprintf(stderr, "static_host: %s @%d: %s\n", #x, __LINE__, s_);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define MKS_CK(x)                                                              \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr,                                                          \
              "static_host: %s @%d: %s\n",                                     \
              #x,                                                              \
              __LINE__,                                                        \
              cudaGetErrorString(e_));                                         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// A buffer filled with byte `value` (or the BF16 Lamport pattern 0x8000).
// by_reader: its reader
// re-arms it in the kernel, so a STATIC_RESET_IN_KERNEL host fills it only once
// (the other buffers: kernel_begin fills them at each launch's start)
struct BufReset {
  void *p;
  size_t bytes;
  int value;
  bool by_reader;
  size_t stride = 0; // STATIC_NO_START_BARRIER: the second set's offset
};

inline void fill_buf_reset(BufReset const &b, cudaStream_t stream = nullptr) {
  if (b.value == 0x8000) {
    MKS_CU(cuMemsetD16Async(reinterpret_cast<CUdeviceptr>(b.p), 0x8000,
                             b.bytes / sizeof(uint16_t), stream));
    if (!stream) MKS_CK(cudaStreamSynchronize(stream));
  } else if (stream) {
    MKS_CK(cudaMemsetAsync(b.p, b.value, b.bytes, stream));
  } else {
    MKS_CK(cudaMemset(b.p, b.value, b.bytes));
  }
}
// (rebuild 2026-12-10) the per-step reset as ONE kernel launch a module instead of ~10 memsets (13.ar.249: the host
// enqueue was 3.6-4.2 ms a step). Every entry is a byte fill (0xFF), a zero fill, or a 16-bit Lamport pattern
// (0x8000, whose 32-bit repetition is 0x80008000), so one word-strided fill covers all of them.
struct ResetEntry {
  void *p;
  unsigned long long n;
  unsigned w;
};
__global__ void static_reset_fill_kernel(ResetEntry const *e, int cnt) {
  // (rebuild 2026-12-10) one CTA an entry, strided by the grid: every thread used to loop over ALL entries, which
  // made the fill 200 us for 23 KB of buffers. With 148 CTAs the ~800 entries are 5-6 a CTA, each filled by a full
  // block.
  for (int i = blockIdx.x; i < cnt; i += gridDim.x) {
    unsigned char *b = reinterpret_cast<unsigned char *>(e[i].p);
    size_t const n = (size_t)e[i].n;
    size_t const n4 = n / 4;
    uint32_t const w = e[i].w;
    for (size_t k = threadIdx.x; k < n4; k += blockDim.x) {
      reinterpret_cast<uint32_t *>(b)[k] = w;
    }
    if (threadIdx.x == 0) {
      unsigned char const *wb = reinterpret_cast<unsigned char const *>(&w);
      for (size_t k = n4 * 4; k < n; ++k) b[k] = wb[k & 3];
    }
  }
}
struct GpuState {
  G g;       // the kernel's parameter g (by value)
#ifdef STATIC_NO_START_BARRIER
  G g1; // the kernel's second G (g1_of)
  // (13.ar.108) the launch state above is per layer, not per module: a shared module's g.gen_sm/g.arrive point into
  // these at the slot of the layer that is launching, so each layer's counter advances once a step as it did when the
  // layer had a module of its own.
  unsigned *gen_sm_all = nullptr;
#ifdef STATIC_RESET_IN_KERNEL
  unsigned *gen_ptr_all = nullptr, *arrive_all = nullptr;
#endif
#endif
  Maps maps; // the kernel's parameter maps (__grid_constant__)
  std::vector<BufReset>
      resets; // every buffer filled before each launch (static_host_reset)
  std::map<std::string, void *> bufs; // the node output buffers by tensor name
  std::vector<void *> owned;          // cudaMalloc'd here
  void *flush = nullptr; // serving mode: the buffer static_host_prelude reads
  size_t flush_bytes = 0;
  ResetEntry *resets_dev = nullptr; // (rebuild 2026-12-10) s.resets as one device array (the per-step reset kernel)
  int resets_dev_n = 0;
  std::map<std::string, std::string> args; // the slot args (static_host_rebind)
  std::map<std::string, void *> tensors;   // the graph tensors by name
};
// (DSV41_SHARE_MODULES v2) one module serves several layers, each with its own host context (G, Maps, buffers,
// resets, counters): g_gpu_slots[slot][gpu]. g_active_slot selects the context the host functions below act on.
#ifndef STATIC_HOST_SLOTS
#define STATIC_HOST_SLOTS 128
#endif
static std::vector<std::vector<GpuState>> g_gpu_slots;
static int g_active_slot = 0;
static void host_set_active_slot(int slot) {
  if (slot < 0 || slot >= STATIC_HOST_SLOTS) {
    fprintf(stderr, "static_host: host slot %d out of range (at most %d)\n", slot, STATIC_HOST_SLOTS);
    exit(1);
  }
  if ((int)g_gpu_slots.size() <= slot) g_gpu_slots.resize((size_t)slot + 1);
  g_active_slot = slot;
}
static std::vector<GpuState> &gpu_slot(int slot = -1) {
  int const sl = slot < 0 ? g_active_slot : slot;
  if (sl < 0 || sl >= (int)g_gpu_slots.size()) {
    fprintf(stderr, "static_host: no host slot %d\n", sl);
    exit(1);
  }
  return g_gpu_slots[(size_t)sl];
}
static GpuState &gpu_state(int r, int slot = -1) {
  std::vector<GpuState> &v = gpu_slot(slot);
  if (r < 0 || (size_t)r >= v.size()) {
    fprintf(stderr, "static_host: no GPU %d in host slot %d\n", r, slot < 0 ? g_active_slot : slot);
    exit(1);
  }
  return v[(size_t)r];
}
static bool static_host_has_live_slots() {
  for (size_t i = 0; i < g_gpu_slots.size(); i++)
    if (!g_gpu_slots[i].empty()) return true;
  return false;
}

// ---- tensor maps ----
// (DSV41_TMA_L2_PROMO=none|128|256, default the map's own hint): override
// every weight/activation map's L2 promotion hint for a cheap bit-exact A/B.
static CUtensorMapL2promotion l2_promo_sel(CUtensorMapL2promotion dflt) {
  const char *e = getenv("DSV41_TMA_L2_PROMO");
  if (!e || !*e) return dflt;
  const std::string v(e);
  if (v == "none" || v == "0") return CU_TENSOR_MAP_L2_PROMOTION_NONE;
  if (v == "128") return CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  if (v == "256") return CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  return dflt;
}
// bf16 [rows, K] -> dims {64, rows, K / 64}, box {64, box_rows, 2}, 128-B
// swizzle
static void map_bf16(
    CUtensorMap *m, void *base, uint64_t rows, uint32_t box_rows, uint64_t K) {
  cuuint64_t gd[3] = {64, rows, K / 64};
  cuuint64_t gs[2] = {K * 2, 128};
  cuuint32_t bd[3] = {64, box_rows, 2}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_BF16_TILEMAJOR) K64-chunk-major bf16 weights [K / 64][rows][64 elems]
// (tm_bf16_pack): each K64 chunk block is rows x 128 B contiguous. The box
// {64, box_rows, 2} and the kernel coordinates (0, row0, (k0 + s) * 2) are the
// same as map_bf16; only the strides differ (row stride 128 B, K64 chunk stride
// rows * 128 B, the full row count). valid_rows narrows the row dim for OOB
// zero fill (hc_fn_w: 48 of 128 rows); the chunk stride keeps the full rows.
static void map_bf16_tm(CUtensorMap *m, void *base, uint64_t rows, uint64_t K,
                        uint32_t box_rows, uint64_t valid_rows) {
  cuuint64_t gd[3] = {64, valid_rows ? valid_rows : rows, K / 64};
  cuuint64_t gs[2] = {128, rows * 128};
  cuuint32_t bd[3] = {64, box_rows, 2}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// Map packed weights, with bt pieces per tensor-map box.
// fp8 false: MXFP4 [piece][128 rows][64 bytes].
// fp8 true: e4m3 [piece][128 rows][128 bytes].
static void map_wblk(CUtensorMap *m,
                     void *base,
                     uint64_t ntiles,
                     uint32_t bt = 1,
                     bool fp8 = false) {
#if STATIC_HOPPER
  if (!fp8) {
    // MXFP4 [piece][128 rows][64 packed bytes]: Hopper has no 4-bit TMA type
    // (16U4_ALIGN16B): a plain UINT8 box of 64 bytes a row, no swizzle; a piece
    // is 8192 B in shared memory (runtime.cuh hop_mx_gemm reads the nibbles)
    cuuint64_t gd[3] = {64, 128, ntiles};
    cuuint64_t gs[2] = {64, 8192};
    cuuint32_t bd[3] = {64, 128, bt}, es[3] = {1, 1, 1};
    MKS_CU(cuTensorMapEncodeTiled(m,
                                  CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                  3,
                                  base,
                                  gd,
                                  gs,
                                  bd,
                                  es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_NONE,
                                  l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return;
  }
#endif
  cuuint64_t gd[3] = {128, 128, ntiles};
  cuuint64_t gs[2] = {fp8 ? 128u : 64u, fp8 ? 16384u : 8192u};
  cuuint32_t bd[3] = {128, 128, bt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                fp8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8
                                    : CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_DRAFT_MOE_E4M3) Hopper draft routed experts' pre-expanded e4m3 pieces
// [piece][128 rows][128 B] in hop_mx_gemm_e4m3_w13/_w2's fragment order: a
// raw 16 KB copy per piece (SWIZZLE_NONE, the kernel's own lane/row layout).
static void map_wblk8p(CUtensorMap *m, void *base, uint64_t ntiles, uint32_t bt = 1) {
  cuuint64_t gd[3] = {128, 128, ntiles};
  cuuint64_t gs[2] = {128, 16384};
  cuuint32_t bd[3] = {128, 128, bt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// The same e4m3 pieces with a shorter box (box_rows rows of 128 B = the compact
// valid prefix of a trimmed W13 item (64 rows -> 8 KB) or W2 atom (32 rows -> 4 KB)).
static void map_wblk8_t(CUtensorMap *m, void *base, uint64_t ntiles, uint32_t bt,
                        uint32_t box_rows) {
  cuuint64_t gd[3] = {128, 128, ntiles};
  cuuint64_t gs[2] = {128, 16384};
  cuuint32_t bd[3] = {128, box_rows, bt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// HOP_MOE_TRIM: the same packed pieces, a shorter box (box_rows rows of 64 B)
// that reads only the compact valid prefix of a trimmed piece.
static void map_wblk_t(CUtensorMap *m, void *base, uint64_t ntiles, uint32_t bt,
                       uint32_t box_rows) {
  cuuint64_t gd[3] = {64, 128, ntiles};
  cuuint64_t gs[2] = {64, 8192};
  cuuint32_t bd[3] = {64, box_rows, bt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// FlashInfer W2: [expert][shuffled output row][K/2]. The 4-D box
// lands each K128 piece as the same swizzled SMEM atom as map_wblk.
static void map_mega_w2(CUtensorMap *m,
                        void *base,
                        uint64_t experts,
                        uint64_t rows,
                        uint64_t k,
                        uint32_t chunks) {
  cuuint64_t gd[4] = {128, rows, k / 128, experts};
  cuuint64_t gs[3] = {k / 2, 64, rows * k / 2};
  cuuint32_t bd[4] = {128, 128, chunks, 1}, es[4] = {1, 1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
                                4, base, gd, gs, bd, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_WSCALE16) e4m3 weight scale chunks: w8_scale_chunks repeats one
// 16-B line 32 times per 512-B chunk; the first 16 B of each chunk are that
// line (blocks 0..3, j 0..3), read as a {16, 1, bc} box (bc chunks spaced
// 512 B in global, bc * 16 B contiguous in shared memory).
static void map_sf16(CUtensorMap *m, void *base, uint64_t nchunks, uint32_t bc = 1) {
  cuuint64_t gd[3] = {16, 1, nchunks};
  cuuint64_t gs[2] = {16, 512};
  cuuint32_t bd[3] = {16, 1, bc}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_XSF128) activation x_q scale chunks: same [nchunks][512] layout as
// map_sf, but only the first 128 B (lines 0..7: the TW = 8 token scale lines a
// T <= 8 Hopper GEMM reads) of each chunk are copied: box {128, 1, bc} = 128 B
// per chunk, contiguous in shared memory (128*2 = 256 B per stage).
static void map_sf128(CUtensorMap *m, void *base, uint64_t nchunks, uint32_t bc = 1) {
  cuuint64_t gd[3] = {128, 4, nchunks};
  cuuint64_t gs[2] = {128, 512};
  cuuint32_t bd[3] = {128, 1, bc}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_W13_SCALE_HALF) compact half scale chunks of 256 B: [nchunks][2 rows
// x 128 B]; box = bc chunks (each chunk 128 B x 2 = 256 B, stride 256 B).
static void
    map_sf_half(CUtensorMap *m, void *base, uint64_t nchunks, uint32_t bc = 1) {
  cuuint64_t gd[3] = {128, 2, nchunks};
  cuuint64_t gs[2] = {128, 256};
  cuuint32_t bd[3] = {128, 2, bc}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// scale chunks of 512 B; box = bc chunks
static void
    map_sf(CUtensorMap *m, void *base, uint64_t nchunks, uint32_t bc = 1) {
  cuuint64_t gd[3] = {128, 4, nchunks};
  cuuint64_t gs[2] = {128, 512};
  cuuint32_t bd[3] = {128, 4, bc}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_NONE,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// e4m3 [rows, Kb] as {128, rows, Kb / 128}; box {128, box_rows, nkt}: nkt K
// tiles of box_rows rows (act8kt: TW rows, the width of a step's GEMM; T < 8:
// the rows past the tensor's T are outside it and read as 0; w8kt: 128 rows of
// an e4m3 weight; w8kt64: 64 rows). valid_rows/valid_ktiles (0: the tensor's full dims) narrow
// the TMA global dims for OOB zero fill (the row stride stays Kb bytes).
static void map_act8_kt(CUtensorMap *m,
                        void *base,
                        uint64_t Kb,
                        uint64_t rows,
                        uint32_t nkt,
                        uint32_t box_rows = (uint32_t)TW,
                        uint64_t valid_rows = 0,
                        uint64_t valid_ktiles = 0) {
  cuuint64_t gd[3] = {128, valid_rows ? valid_rows : rows,
                      valid_ktiles ? valid_ktiles : Kb / 128};
  cuuint64_t gs[2] = {Kb, 128};
  cuuint32_t bd[3] = {128, box_rows, nkt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// (DSV41_W8_TILEMAJOR) K-tile-major e4m3 weights [K / 128][rows][128 B]
// (tm_fp8_pack): each 128-column tile block is rows x 128 B contiguous. Same
// box {128, box_rows, nkt} and kernel coordinates (0, row0, kt) as
// map_act8_kt; the strides are row 128 B and K tile rows * 128 B (the full row
// count). valid_rows/valid_ktiles narrow the global dims for OOB zero fill
// exactly as map_act8_kt (the K tile stride keeps the full rows).
static void map_act8_tm(CUtensorMap *m,
                        void *base,
                        uint64_t Kb,
                        uint64_t rows,
                        uint32_t nkt,
                        uint32_t box_rows = 128,
                        uint64_t valid_rows = 0,
                        uint64_t valid_ktiles = 0) {
  cuuint64_t gd[3] = {128, valid_rows ? valid_rows : rows,
                      valid_ktiles ? valid_ktiles : Kb / 128};
  cuuint64_t gs[2] = {128, rows * 128};
  cuuint32_t bd[3] = {128, box_rows, nkt}, es[3] = {1, 1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                3,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// e4m3 [rows, Kb]; box {128, TW} (TW rows: the tokens of a step, as above)
static void map_act8(CUtensorMap *m, void *base, uint64_t Kb, uint64_t rows) {
  cuuint64_t gd[2] = {Kb, rows};
  cuuint64_t gs[1] = {Kb};
  cuuint32_t bd[2] = {128, (cuuint32_t)TW}, es[2] = {1, 1};
  MKS_CU(cuTensorMapEncodeTiled(m,
                                CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                2,
                                base,
                                gd,
                                gs,
                                bd,
                                es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE,
                                CU_TENSOR_MAP_SWIZZLE_128B,
                                l2_promo_sel(CU_TENSOR_MAP_L2_PROMOTION_NONE),
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

// ---- exchange region: one allocation per GPU bound to one multicast object; a
// multimem.st through the multicast address mcVA
//      lands in every GPU's copy. recv[r] = GPU r's copy.
static void mc_alloc(size_t need, unsigned char *&mcVA, unsigned char *recv[]) {
  for (int r = 0; r < GPUS; r++) {
    MKS_CK(cudaSetDevice(r));
    MKS_CK(cudaFree(0));
  }
  CUmulticastObjectProp mp = {};
  mp.numDevices = GPUS;
  mp.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t mgran = 0;
  MKS_CU(cuMulticastGetGranularity(
      &mgran, &mp, CU_MULTICAST_GRANULARITY_RECOMMENDED));
  size_t const mcSize = (need + mgran - 1) / mgran * mgran;
  mp.size = mcSize;
  CUmemGenericAllocationHandle mcH;
  MKS_CU(cuMulticastCreate(&mcH, &mp));
  for (int r = 0; r < GPUS; r++) {
    CUdevice dev;
    MKS_CU(cuDeviceGet(&dev, r));
    MKS_CU(cuMulticastAddDevice(mcH, dev));
  }
  CUmemAccessDesc ad[GPUS];
  for (int r = 0; r < GPUS; r++) {
    ad[r].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ad[r].location.id = r;
    ad[r].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  }
  for (int r = 0; r < GPUS; r++) {
    CUmemAllocationProp ap = {};
    ap.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    ap.location.id = r;
    ap.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t agran = 0;
    MKS_CU(cuMemGetAllocationGranularity(
        &agran, &ap, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t const asz = (mcSize + agran - 1) / agran * agran;
    CUmemGenericAllocationHandle ph;
    MKS_CU(cuMemCreate(&ph, asz, &ap, 0));
    MKS_CU(cuMulticastBindMem(mcH, 0, ph, 0, mcSize, 0));
    CUdeviceptr va;
    MKS_CU(cuMemAddressReserve(&va, asz, 0, 0, 0));
    MKS_CU(cuMemMap(va, asz, 0, ph, 0));
    MKS_CU(cuMemSetAccess(va, asz, ad, GPUS));
    recv[r] = reinterpret_cast<unsigned char *>(va);
    MKS_CK(cudaSetDevice(r));
    MKS_CK(cudaMemset(recv[r], 0, mcSize));
  }
  CUdeviceptr va;
  MKS_CU(cuMemAddressReserve(&va, mcSize, 0, 0, 0));
  MKS_CU(cuMemMap(va, mcSize, 0, mcH, 0));
  MKS_CU(cuMemSetAccess(va, mcSize, ad, GPUS));
  mcVA = reinterpret_cast<unsigned char *>(va);
}

template <typename P>
static P *dmalloc(GpuState &s, size_t bytes) {
  void *p;
#ifdef STATIC_BUF_STAGGER // measurement only: the i-th buffer of a GPU starts
                          // (STATIC_BUF_BASE + i STATIC_BUF_STAGGER) mod 4096
                          // bytes into its allocation (multiples of 256), so
                          // that the buffers' addresses differ modulo 4 KiB
#ifndef STATIC_BUF_BASE
#define STATIC_BUF_BASE 0
#endif
  MKS_CK(cudaMalloc(&p, bytes + 4096));
  s.owned.push_back(p);
  size_t const off =
      ((size_t)(STATIC_BUF_BASE) + (s.owned.size() - 1) * (size_t)(STATIC_BUF_STAGGER)) % 4096;
  return static_cast<P *>(static_cast<void *>(static_cast<unsigned char *>(p) + off));
#else
  MKS_CK(cudaMalloc(&p, bytes));
  s.owned.push_back(p);
  return static_cast<P *>(p);
#endif
}

// the args "<prefix><slot>" (slot < n), split at spaces; a missing slot is an
// empty entry
static std::vector<std::vector<std::string>>
    slot_args(std::map<std::string, std::string> const &a,
              std::string const &prefix,
              int n) {
  std::vector<std::vector<std::string>> out(n);
  for (auto const &kv : a) {
    if (kv.first.compare(0, prefix.size(), prefix) != 0) {
      continue;
    }
    int const slot = std::stoi(kv.first.substr(prefix.size()));
    if (slot < 0 || slot >= n) {
      fprintf(stderr,
              "static_host: %s: slot out of range (at most %d)\n",
              kv.first.c_str(),
              n);
      exit(1);
    }
    size_t i = 0;
    while (i < kv.second.size()) {
      size_t const j = kv.second.find(' ', i);
      out[slot].push_back(kv.second.substr(
          i, j == std::string::npos ? std::string::npos : j - i));
      if (j == std::string::npos) {
        break;
      }
      i = j + 1;
    }
  }
  return out;
}

// ---- the buffers and maps of one GPU (init; a host that runs one GPU per
// process can call the same functions); g.rv must be set ---- the buffers
// (G::buf) from the slot args: node outputs, then scratch buffers (allocated,
// zero-filled, unless `given` has the tensor), graph tensors (from `given`; a
// host that sets them later may leave them out: nullptr), exchange buffers;
// their resets into s.resets
#ifdef STATIC_NO_START_BARRIER
// (13.ar.20) the stride from set 0 to set 1 of a two-set buffer: bytes itself unless DSV41_PAR_ALIGN asks for a
// congruence class (bytes rounded up to that many bytes). A power of two here makes the two halves identical modulo
// every power-of-two structure the hardware indexes by address, the L2 set a line belongs to included; that is the
// variable under test, so it is a runtime knob and not a rebuild.
static size_t par_stride(size_t bytes) {
  char const *const e = getenv("DSV41_PAR_ALIGN");
  static size_t const align = (size_t)atoll(e ? e : "0");
  return align ? (bytes + align - 1) / align * align : bytes;
}

// g with every two-set buffer and the counters at their second set, from the
// current g (a rebound buffer has one set)
static G const &g1_of(GpuState &s) {
  s.g1 = s.g;
  for (int i = 0; i < MAX_BUFS; i++) {
    if (s.g.par_bytes[i] != 0) {
      s.g1.buf[i] = (char *)s.g.buf[i] + s.g.par_bytes[i];
    }
  }
  s.g1.cnt = s.g.cnt + NCNT;
  return s.g1;
}
#endif

static void build_bufs(GpuState &s,
                       std::map<std::string, void *> const &given,
                       std::map<std::string, std::string> const &args) {
  auto const bufs = slot_args(args, "buf.", MAX_BUFS);
  for (int i = 0; i < MAX_BUFS; i++) {
    if (!bufs[i].empty() && bufs[i].size() != 5) {
      fprintf(stderr,
              "static_host: buf.%d: expected <kind> <name> <bytes> <reset> <by "
              "reader>\n",
              i);
      exit(1);
    }
  }
  for (char const *kind : {"out", "scratch", "tensor", "exchange"}) {
    for (int i = 0; i < MAX_BUFS; i++) {
      if (bufs[i].empty() || bufs[i][0] != kind) {
        continue;
      }
      std::string const &name = bufs[i][1];
      size_t const bytes = std::stoull(bufs[i][2]);
      int const reset = std::stoi(bufs[i][3]);
      bool const by_reader = bufs[i][4] == "1";
      auto it = given.find(name);
      void *p = (it != given.end() && it->second) ? it->second : nullptr;
      bool const dbg = getenv("DSV41_RESET_DEBUG") != nullptr;
      if (dbg && bufs[i][0] != "exchange") {
        fprintf(stderr, "[bb] buf.%d %s %s bytes %zu p %p%s\n", i, kind, name.c_str(), bytes, p,
                it == given.end() ? "  (NOT GIVEN)" : "");
      }
      if (bufs[i][0] == "exchange") {
        if (dbg) {
          fprintf(stderr, "[bb] buf.%d %s %s bytes %zu exchange offset %zu p %p\n", i, kind, name.c_str(), bytes,
                  (size_t)exchange_offset[i], p);
        }
        p = s.g.rv + exchange_offset[i];
        if (exchange_bytes[i] != bytes) {
          fprintf(stderr,
                  "static_host: buf.%d (%s): %zu bytes, the layout says %zu\n",
                  i,
                  name.c_str(),
                  bytes,
                  exchange_bytes[i]);
          exit(1);
        }
#ifdef STATIC_NO_START_BARRIER
        if (reset >= 0 && !by_reader) {
          fprintf(stderr,
                  "static_host: buf.%d (%s): an exchange buffer reset at each "
                  "launch; STATIC_NO_START_BARRIER needs its reader to re-arm "
                  "it\n",
                  i,
                  name.c_str());
          exit(1);
        }
#endif
        if (reset >= 0) {
          // (FINDINGS 12.59.13) every generation of the exchange region (core.cuh EXCHANGE_SETS), not two
          for (int set = 0; set < EXCHANGE_SETS; set++) {
            s.resets.push_back(BufReset{(unsigned char *)p + set * EXCHANGE_SET,
                                        bytes,
                                        reset,
                                        by_reader});
          }
        }
        s.g.buf[i] = p;
        s.bufs[name] = p;
        continue;
      }
      if (bufs[i][0] == "tensor") {
        s.g.buf[i] = p;
        continue;
      }
      if (bytes == 0) { // a scratch buffer this build's node does not read
        continue;
      }
#ifdef STATIC_NO_START_BARRIER
      if (reset >= 0 && !by_reader) { // two sets, both filled now (kernel_end
                                      // refills the one the next launch uses)
        if (p) {
          fprintf(stderr,
                  "static_host: buf.%d (%s): reset at each launch, so "
                  "STATIC_NO_START_BARRIER gives it two sets; it must be the "
                  "kernel's own buffer, not a given tensor\n",
                  i,
                  name.c_str());
          exit(1);
        }
        // (13.ar.20) DSV41_PAR_ALIGN: the gap between the two sets was exactly bytes, so set 1 began at a
        // different phase of every address-derivable structure the hardware keys on (the L2 set index among them)
        // and the two sets did not run at the same speed. Rounding the stride up makes the two halves congruent.
        size_t const pstride = par_stride(bytes);
        p = dmalloc<unsigned char>(s, pstride + bytes);
        MKS_CK(cudaMemset(p, reset, pstride + bytes));
        s.g.buf[i] = p;
        s.bufs[name] = p;
        s.g.par_bytes[i] = pstride;
        s.resets.push_back(BufReset{p, bytes, reset, false, pstride});
        continue;
      }
#endif
      if (!p) {
        p = dmalloc<unsigned char>(s, bytes);
        MKS_CK(cudaMemset(p, 0, bytes));
      }
      s.g.buf[i] = p;
      s.bufs[name] = p;
      if (reset >= 0) {
        s.resets.push_back(BufReset{p, bytes, reset, by_reader});
      }
    }
  }
}
// the kernel's own buffers: the counters, the time stamps
static void build_shell_buffers(GpuState &s) {
  G &g = s.g;
#ifdef STATIC_NO_START_BARRIER
  { // two sets (kernel_begin), the same congruent stride the buffers use
    size_t const cstride = par_stride(NCNT * 4);
    g.cnt = dmalloc<uint32_t>(s, cstride + NCNT * 4);
    MKS_CK(cudaMemset(g.cnt, 0, cstride + NCNT * 4));
    s.resets.push_back(BufReset{g.cnt, NCNT * 4, 0, false, cstride});
  }
#else
  g.cnt = dmalloc<uint32_t>(s, NCNT * 4);
  s.resets.push_back(BufReset{g.cnt, NCNT * 4, 0, false});
#endif
  g.stamps = dmalloc<long long>(s, NSM * NSTAMP * 8);
  MKS_CK(cudaMemset(g.stamps, 0, NSM * NSTAMP * 8));
  g.start_barrier = dmalloc<long long>(s, 8);
  MKS_CK(cudaMemset(g.start_barrier, 0, 8));
}
// tensor map Maps::m[i] from its declaration m; a t: source by name from
// `tensors`, else a node output buffer of s
static void build_map(Maps &maps,
                      GpuState const &s,
                      std::map<std::string, void *> const &tensors,
                      std::vector<std::string> const &m,
                      int i) {
  std::string const &src = m[1];
  unsigned char *p = nullptr;
  if (src.compare(0, 2, "t:") == 0) {
    auto it = tensors.find(src.substr(2));
    if (it != tensors.end()) {
      p = (unsigned char *)it->second;
    }
    if (!p) {
      auto b = s.bufs.find(src.substr(2));
      p = (b != s.bufs.end()) ? (unsigned char *)b->second : nullptr;
    }
  } else if (src.compare(0, 2, "b:") == 0) {
    size_t const plus = src.find('+');
    p = (unsigned char *)s.g.buf[std::stoi(src.substr(2, plus - 2))] +
        (plus == std::string::npos ? 0 : std::stoull(src.substr(plus + 1)));
  }
  if (!p) {
    fprintf(stderr, "static_host: map.%d: no tensor %s\n", i, src.c_str());
    exit(1);
  }
  auto u = [&](int k) { return std::stoull(m[k]); };
  std::string const &kind = m[0];
  if (kind == "bf16" && m.size() == 5) {
    map_bf16(&maps.m[i], p, u(2), (uint32_t)u(4), u(3));
  } else if (kind == "bf16tm" && m.size() == 6) {
    map_bf16_tm(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), u(5));
  } else if (kind == "wblk" && m.size() == 4) {
    map_wblk(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "wblkt" && m.size() == 5) {
    map_wblk_t(&maps.m[i], p, u(2), (uint32_t)u(3), (uint32_t)u(4));
  } else if (kind == "wblk8" && m.size() == 4) {
    map_wblk(&maps.m[i], p, u(2), (uint32_t)u(3), true);
  } else if (kind == "wblk8p" && m.size() == 4) {
    map_wblk8p(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "wblk8t" && m.size() == 5) {
    map_wblk8_t(&maps.m[i], p, u(2), (uint32_t)u(3), (uint32_t)u(4));
  } else if (kind == "mega_w2" && m.size() == 6) {
    map_mega_w2(&maps.m[i], p, u(2), u(3), u(4), (uint32_t)u(5));
  } else if (kind == "sf" && m.size() == 4) {
    map_sf(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "sf16" && m.size() == 4) {
    map_sf16(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "sfh" && m.size() == 4) {
    map_sf_half(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "sf128" && m.size() == 4) {
    map_sf128(&maps.m[i], p, u(2), (uint32_t)u(3));
  } else if (kind == "act8" && m.size() == 4) {
    map_act8(&maps.m[i], p, u(2), u(3));
  } else if (kind == "act8kt" && m.size() == 5) {
    map_act8_kt(&maps.m[i], p, u(2), u(3), (uint32_t)u(4));
  } else if (kind == "w8kt" && m.size() == 5) {
    map_act8_kt(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 128);
  } else if (kind == "w8kt" && m.size() == 7) {
    map_act8_kt(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 128, u(5), u(6));
  } else if (kind == "w8kt64" && m.size() == 5) {
    map_act8_kt(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 64);
  } else if (kind == "w8kt64" && m.size() == 7) {
    map_act8_kt(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 64, u(5), u(6));
  } else if (kind == "w8tm" && m.size() == 5) {
    map_act8_tm(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 128);
  } else if (kind == "w8tm" && m.size() == 7) {
    map_act8_tm(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 128, u(5), u(6));
  } else if (kind == "w8tm64" && m.size() == 5) {
    map_act8_tm(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 64);
  } else if (kind == "w8tm64" && m.size() == 7) {
    map_act8_tm(&maps.m[i], p, u(2), u(3), (uint32_t)u(4), 64, u(5), u(6));
  } else {
    fprintf(stderr,
            "static_host: map.%d: bad declaration (%s, %zu fields)\n",
            i,
            kind.c_str(),
            m.size());
    exit(1);
  }
}
// the tensor maps (Maps::m) from the slot args
static void build_maps(Maps &maps,
                       GpuState const &s,
                       std::map<std::string, void *> const &tensors,
                       std::map<std::string, std::string> const &args) {
  auto const ms = slot_args(args, "map.", MAX_MAPS);
  for (int i = 0; i < MAX_MAPS; i++) {
    if (!ms[i].empty()) {
      build_map(maps, s, tensors, ms[i], i);
    }
  }
}

#ifdef STATIC_RESET_IN_KERNEL
// serving mode (STATIC_RESET_IN_KERNEL: one launch is a whole run, as a CUDA
// graph replays it): kernel_begin reads the launch number at g.gen_ptr, counts
// the SMs done with their resets in g.arrive and fills the buffers of g.resets
// itself, so no host step runs between launches. Once here: those two words,
// the reset list (s.resets without the buffers their reader re-arms, REARM),
// and the re-armed buffers filled for the first launch
static void build_serving(GpuState &s) {
  G &g = s.g;
  if (getenv("DSV41_RESET_DEBUG")) {   // which buffers each side resets: serving (in-kernel) vs the host path
    int rb = 0;
    for (BufReset const &b : s.resets) {
      rb += b.by_reader ? 1 : 0;
      fprintf(stderr, "[rl] rank %d: p %p bytes %zu stride %zu v %u by_reader %d\n", (int)s.g.rank, (void *)b.p,
              b.bytes, b.stride, (unsigned)b.value, (int)b.by_reader);
    }
    fprintf(stderr, "[rl] rank %d: %zu resets, %d by_reader, %zu for the kernel\n", (int)s.g.rank, s.resets.size(),
            rb, s.resets.size() - rb);
  }
  g.gen_ptr = dmalloc<unsigned>(s, 4 * STATIC_SHARE_SLOTS);
  g.arrive = dmalloc<unsigned>(s, 4 * STATIC_SHARE_SLOTS);
  s.gen_ptr_all = g.gen_ptr;
  s.arrive_all = g.arrive;
  MKS_CK(cudaMemset(g.gen_ptr, 0, 4 * STATIC_SHARE_SLOTS));
  MKS_CK(cudaMemset(g.arrive, 0, 4 * STATIC_SHARE_SLOTS));
  ResetList &rl = g.resets;
  rl.cnt = 0;
  for (BufReset const &b : s.resets) {
    if (b.by_reader) {
      if (b.value == 0x8000) {
        fill_buf_reset(b);
        continue;
      }
      cudaError_t e = cudaMemset(b.p, b.value, b.bytes);
      if (e != cudaSuccess) {   // which one: the address, its bytes, and where the region's base is
        fprintf(stderr,
                "static_host: a re-armed buffer's reset (%p + %zu bytes) failed: %s "
                "(the exchange region starts at %p)\n",
                (void *)b.p, b.bytes, cudaGetErrorString(e), (void *)s.g.rv);
        exit(1);
      }
      continue;
    }
    if (rl.cnt == MAX_RESETS || b.bytes % 16 != 0 || (uintptr_t)b.p % 16 != 0) {
      fprintf(stderr,
              "static_host: reset %d (%zu bytes): at most %d resets, each "
              "whole 16-B words\n",
              rl.cnt,
              b.bytes,
              MAX_RESETS);
      exit(1);
    }
#ifdef STATIC_NO_START_BARRIER
    if (b.stride == 0) {
      fprintf(stderr,
              "static_host: reset %d (%zu bytes): STATIC_NO_START_BARRIER "
              "needs two sets of it\n",
              rl.cnt,
              b.bytes);
      exit(1);
    }
#endif
    rl.p[rl.cnt] = (unsigned char *)b.p;
    rl.n[rl.cnt] = b.bytes;
    rl.stride[rl.cnt] = b.stride;
    rl.v[rl.cnt] = (unsigned)b.value;
    rl.cnt++;
  }
#ifdef STATIC_L2_PREFETCH
  // the weights kernel_begin prefetches into L2: "pf.<i>" -> "t:<name> <bytes>"
  // (given graph tensors), and the two claim counters
  {
    PrefetchList &pl = g.pf;
    auto const pfs = slot_args(s.args, "pf.", MAX_PF);
    unsigned long long total = 0;
    pl.cnt = 0;
    for (int i = 0; i < MAX_PF; i++) {
      if (pfs[i].empty()) {
        continue;
      }
      auto const it = s.tensors.find(pfs[i][0].substr(2));
      if (pfs[i].size() != 2 || pfs[i][0].compare(0, 2, "t:") != 0 ||
          it == s.tensors.end() || std::stoull(pfs[i][1]) % 16 != 0) {
        fprintf(stderr,
                "static_host: pf.%d: expected t:<a given tensor> <bytes, a "
                "multiple of 16>\n",
                i);
        exit(1);
      }
      pl.p[pl.cnt] = (unsigned char const *)it->second;
      pl.n[pl.cnt] = std::stoull(pfs[i][1]);
      total += pl.n[pl.cnt];
      pl.cnt++;
    }
    pl.nb = (unsigned)((total + PF_BATCH - 1) / PF_BATCH);
    pl.ctr = dmalloc<unsigned long long>(s, 16);
    MKS_CK(cudaMemset(pl.ctr, 0, 16));
  }
#endif
#ifdef STATIC_NO_START_BARRIER
  g.gen_sm = dmalloc<unsigned>(s, NSM * 4 * STATIC_SHARE_SLOTS);
  s.gen_sm_all = g.gen_sm;
  MKS_CK(cudaMemset(g.gen_sm, 0, NSM * 4 * STATIC_SHARE_SLOTS));
  // a buffer with two sets is read by pointer only (buf_at): a tensor map over
  // it would read set 0 in every launch
  auto const ms = slot_args(s.args, "map.", MAX_MAPS);
  for (int i = 0; i < MAX_MAPS; i++) {
    if (ms[i].empty()) {
      continue;
    }
    std::string const &src = ms[i][1];
    int slot = -1;
    if (src.compare(0, 2, "b:") == 0) {
      slot = std::stoi(src.substr(2, src.find('+') - 2));
    } else if (src.compare(0, 2, "t:") == 0 &&
               !s.tensors.count(src.substr(2))) {
      auto const bufs = slot_args(s.args, "buf.", MAX_BUFS);
      for (int j = 0; j < MAX_BUFS; j++) {
        if (!bufs[j].empty() && bufs[j][1] == src.substr(2)) {
          slot = j;
        }
      }
    }
    if (slot >= 0 && g.par_bytes[slot] != 0) {
      fprintf(stderr,
              "static_host: map.%d over buf.%d, which has two sets "
              "(STATIC_NO_START_BARRIER): read it by pointer\n",
              i,
              slot);
      exit(1);
    }
  }
#endif
}

// a test harness in serving mode: n16 16-B words read at p, so L2 holds none of
// the layer's data (read, not written: no dirty lines); *sink is written only
// for a sum the zero-filled buffer never gives
__global__ void
    static_flush_kernel(uint4 const *p, size_t n16, unsigned *sink) {
  unsigned acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16;
       i += (size_t)gridDim.x * blockDim.x) {
    uint4 const v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9E3779B9u) {
    *sink = acc;
  }
}

// a test harness in serving mode: the GPUs line up on the GPU before a timed
// launch, as the layer before lines them up in a server. Round n: GPU rank
// writes n into its slot on every GPU and waits until its own slots all hold
// n. The slots: the start barrier's area of set 0 (EXCHANGE_HELLO, one 16-B
// slot per GPU; a serving-mode kernel has no start barrier)
struct AlignSlots {
  unsigned *p[GPUS];
};
__global__ void static_align_kernel(AlignSlots s, int rank, unsigned n) {
  int const q = threadIdx.x;
  if (q < GPUS) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(s.p[q] + rank),
                 "r"(n)
                 : "memory");
    unsigned v;
    do {
      asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                   : "=r"(v)
                   : "l"(s.p[rank] + q)
                   : "memory");
    } while (v < n);
  }
}
#endif

} // namespace static_host

// ---- what the generated layer calls ----
// once: peer access, the multicast exchange region (both sets, zero-filled),
// per GPU the layer state G, its buffers and its maps
static void static_host_init(StaticContext &ctx,
                             std::map<std::string, std::string> const &args) {
  using namespace static_host;
  if (ctx.num_gpus != GPUS) {
    fprintf(stderr,
            "static_host: %d GPUs, the layer is built for %d\n",
            ctx.num_gpus,
            GPUS);
    exit(1);
  }
  if (ctx.num_lists != NSM) {
    fprintf(
        stderr,
        "static_host: %d task lists per GPU, the bodies are built for %d SMs\n",
        ctx.num_lists,
        NSM);
    exit(1);
  }
  MKS_CU(cuInit(0));
  // peer access between every pair of GPUs
  if (GPUS > 1) {
    for (int r = 0; r < GPUS; r++) {
      MKS_CK(cudaSetDevice(r));
      for (int p = 0; p < GPUS; p++) {
        if (p != r) {
          int can = 0;
          MKS_CK(cudaDeviceCanAccessPeer(&can, r, p));
          if (!can) {
            fprintf(stderr, "static_host: no peer access %d->%d\n", r, p);
            exit(1);
          }
          cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
          if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            fprintf(stderr,
                    "static_host: peer enable %d->%d: %s\n",
                    r,
                    p,
                    cudaGetErrorString(e));
            exit(1);
          }
          cudaGetLastError();
        }
      }
    }
  }
  unsigned char *mcVA = nullptr, *recv[GPUS] = {};
  if (GPUS > 1) {
    mc_alloc(EXCHANGE_SETS * EXCHANGE_SET,
             mcVA,
             recv); // the exchange region's generations (core.cuh EXCHANGE_SET,
                    // EXCHANGE_SETS), zero-filled
  }
  host_set_active_slot(0);
  gpu_slot().assign(GPUS, GpuState());
  for (int r = 0; r < GPUS; r++) {
    StaticGpuView const &v = ctx.gpus[r];
    GpuState &s = gpu_state(r);
    MKS_CK(cudaSetDevice(v.gpu));
    G &g = s.g;
    g = G{};
    g.rank = r;
    if (GPUS > 1) {
      g.mc = mcVA;
      g.rv = recv[r];
    } else {
      g.rv = dmalloc<unsigned char>(s, EXCHANGE_SETS * EXCHANGE_SET);
      MKS_CK(cudaMemset(g.rv, 0, EXCHANGE_SETS * EXCHANGE_SET));
      g.mc = nullptr;
    }
#ifdef STATIC_AR_TWOSHOT
    for (int q = 0; q < GPUS; q++) { // every GPU's copy (one process: mapped
                                     // for every GPU, mc_alloc)
      g.peer[q] = GPUS > 1 ? recv[q] : g.rv;
    }
#endif
    s.args = args;
    s.tensors = v.tensors;
    build_bufs(s, v.tensors, args);
    build_shell_buffers(s);
    build_maps(s.maps, s, v.tensors, args);
#ifdef STATIC_RESET_IN_KERNEL
    build_serving(s);
#endif
  }
}

// one GPU of a layer built for GPUS, in a process of its own (a serving
// framework's TP rank, e.g. SGLang's): this GPU's state only (local index 0,
// g.rank = rank). The exchange region (every generation: EXCHANGE_SETS *
// EXCHANGE_SET bytes, zero-filled) is the caller's: mc its multicast address (a multimem store
// lands in every rank's copy), rv this GPU's copy, e.g. torch symmetric memory
// over the TP group (SGLang's custom all-reduce allocates its push buffers that
// way). No peer access: the kernel stores through mc and reads its own copy.
// peers (STATIC_AR_TWOSHOT, GPUS > 1): every rank's copy mapped in this
// process (torch symmetric memory's buffer_ptrs), peers[rank] = rv
static void
    static_host_init_rank(StaticContext &ctx,
                          std::map<std::string, std::string> const &args,
                          int rank,
                          unsigned char *mc,
                          unsigned char *rv,
                          std::vector<unsigned char *> const &peers = {}) {
  using namespace static_host;
  if (ctx.num_gpus != 1 || rank < 0 || rank >= GPUS || rv == nullptr ||
      (GPUS > 1 && mc == nullptr)) {
    fprintf(stderr,
            "static_host: init_rank: one GPU view (got %d), rank %d of %d, the "
            "exchange region (multicast %p, local %p)\n",
            ctx.num_gpus,
            rank,
            GPUS,
            (void *)mc,
            (void *)rv);
    exit(1);
  }
  if (ctx.num_lists != NSM) {
    fprintf(
        stderr,
        "static_host: %d task lists per GPU, the bodies are built for %d SMs\n",
        ctx.num_lists,
        NSM);
    exit(1);
  }
  MKS_CU(cuInit(0));
  gpu_slot().assign(1, GpuState());
  StaticGpuView const &v = ctx.gpus[0];
  GpuState &s = gpu_state(0);
  MKS_CK(cudaSetDevice(v.gpu));
  G &g = s.g;
  g = G{};
  g.rank = rank;
  g.mc = GPUS > 1 ? mc : nullptr;
  g.rv = rv;
#ifdef STATIC_AR_TWOSHOT
  if (GPUS > 1 && ((int)peers.size() != GPUS || peers[rank] != rv)) {
    fprintf(stderr,
            "static_host: init_rank: STATIC_AR_TWOSHOT stores into the "
            "owner's copy: every rank's exchange region (got %zu, rank %d's "
            "%p, local %p)\n",
            peers.size(),
            rank,
            peers.size() > (size_t)rank ? (void *)peers[rank] : nullptr,
            (void *)rv);
    exit(1);
  }
  for (int q = 0; q < GPUS; q++) {
    g.peer[q] = GPUS > 1 ? peers[q] : rv;
  }
#endif
  s.args = args;
  s.tensors = v.tensors;
  build_bufs(s, v.tensors, args);
  build_shell_buffers(s);
  build_maps(s.maps, s, v.tensors, args);
#ifdef STATIC_RESET_IN_KERNEL
  build_serving(s);
#endif
}

// point graph tensor `name` of GPU r at p for the launches from now on (a
// layer inside another framework's step reads that framework's buffers, whose
// address it learns at each call): the buffer slots that read it by pointer
// ("tensor") and the tensor maps over it. G and Maps are kernel arguments, so a
// launch (or a CUDA graph capturing it) takes the addresses of that moment.
// Returns false for a name nothing reads that way (a node's output keeps the
// address it was built with).
// read-only companion to static_host_rebind: the address the compiled kernel's buffer slot holds
// for `name` right now. A replay uses whatever the capture saw, so this is the only direct way to
// tell which tensor the device actually reads (returns ~0ull when nothing binds the name).
static unsigned long long static_host_get_binding(int r, std::string const &name) {
  using namespace static_host;
  GpuState &s = gpu_state(r);
  auto const bufs = slot_args(s.args, "buf.", MAX_BUFS);
  for (int i = 0; i < MAX_BUFS; i++) {
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
    if (!bufs[i].empty() && (bufs[i][0] == "tensor" ||
        bufs[i][1] == "swiglu_moe_experts.ready") && bufs[i][1] == name) {
#else
    if (!bufs[i].empty() && bufs[i][0] == "tensor" && bufs[i][1] == name) {
#endif
      return (unsigned long long)(uintptr_t)s.g.buf[i];
    }
  }
  return ~0ull;
}

static bool static_host_rebind(int r, std::string const &name, void *p) {
  using namespace static_host;
  GpuState &s = gpu_state(r);
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  // Reset exports and captured kernels keep this private allocation's address.
  if (name == "swiglu_moe_experts.ready") return false;
#endif
  bool found = false; STATIC_X_FLAG_REBIND(s.g, name, p) STATIC_STAMP_REBIND_(s.g, name, p) // H1, stamps (core.cuh)
#ifdef STATIC_RESET_IN_KERNEL
  // "@prime": re-arm the buffers the reader re-arms (by_reader: memset once at build and then only by their
  // readers), which a harness that wrote into them after the build (random_inputs: the KV caches) otherwise
  // leaves as data the first launch consumes as if a producer had published it. p is not used.
  if (name == "@prime") {
    for (BufReset const &b : s.resets) {
      if (b.by_reader) {
        fill_buf_reset(b);
      }
    }
    MKS_CK(cudaMemset(s.g.stamps, 0, NSM * NSTAMP * 8));
    return true;
  }
#endif
  auto const bufs = slot_args(s.args, "buf.", MAX_BUFS);
  for (int i = 0; i < MAX_BUFS; i++) {
    if (!bufs[i].empty() && bufs[i][1] == name &&
        (bufs[i][0] == "tensor" ||
         ((bufs[i][0] == "out" || bufs[i][0] == "scratch") && s.g.par_bytes[i] == 0))) {
      s.g.buf[i] = p;
      s.bufs[name] = p;
      found = true;
    }
  }
  s.tensors[name] = p;
#if defined(STATIC_RESET_IN_KERNEL) && defined(STATIC_L2_PREFETCH)
  auto const pfs = slot_args(s.args, "pf.", MAX_PF);
  for (int i = 0, k = 0; i < MAX_PF; i++) {
    if (pfs[i].empty()) {
      continue;
    }
    if (pfs[i][0] == "t:" + name) {
      s.g.pf.p[k] = (unsigned char const *)p;
      found = true;
    }
    k++;
  }
#endif
  auto const ms = slot_args(s.args, "map.", MAX_MAPS);
  for (int i = 0; i < MAX_MAPS; i++) {
    if (ms[i].empty()) continue;
    std::string const &src = ms[i][1];
    bool hit = (src == "t:" + name);
    if (!hit && src.compare(0, 2, "b:") == 0) {
      size_t const plus = src.find('+');
      int const sl = std::stoi(src.substr(2, plus - 2));
      hit = (sl >= 0 && sl < MAX_BUFS && !bufs[sl].empty() && bufs[sl][1] == name &&
             s.g.par_bytes[sl] == 0);
    }
    if (hit) {
      build_map(s.maps, s, s.tensors, ms[i], i);
      found = true;
    }
  }
  return found;
}

// before each launch, on the GPU's stream: every buffer of s.resets, the
// stamps; then the launch number g.gen. Serving mode: nothing (the kernel
// resets its buffers and keeps its launch number)
static void static_host_reset(int r,
                              cudaStream_t st,
                              unsigned long long launch_number) {
#ifndef STATIC_RESET_IN_KERNEL
  using namespace static_host;
  GpuState &s = gpu_state(r);
  G &g = s.g;
  for (BufReset const &b : s.resets) {
    fill_buf_reset(b, st);
  }
  MKS_CK(cudaMemsetAsync(g.stamps, 0, NSM * NSTAMP * 8, st));
  g.gen = (unsigned)(launch_number + 1);
#endif
}

// (rebuild 2026-12-10) THE SERVING BUILD'S PER-STEP RESET, driven by the harness (static_schedule.reset_state).
// The serving build's kernel_begin resets only a 2-3 entry list and never the 0xFF-prefilled slots (13.ar.242), so
// from the second launch every consumer's wait passed on the previous launch's data and a decode step recomputed
// the previous one (13.ar.234-245). The host-reset build repairs that by resetting every buffer before EVERY
// launch, which costs a host round trip per sublayer (80 a step, 13-14 ms). This queues the same reset -- every
// entry of s.resets, which includes the counters, the exchange generations and the by_reader slots -- once per
// step on the caller's stream, so the whole step's graph launches are ordered behind one reset.
// mode 0: every entry (what the host-reset build does per launch). mode 2: skip the exchange region -- its
// generations are the protocol's own; the node counters and the 0xFF-prefilled slots are what the decode step needs
// (measured in 13.ar.248, this is the cheaper subset).
static void static_host_collect_resets(int r, std::vector<static_host::ResetEntry> &e, int mode = 0) {
  using namespace static_host;
  std::vector<GpuState> &sl = gpu_slot();
  if (r < 0 || (size_t)r >= sl.size()) return;
  GpuState &s = sl[(size_t)r];
  unsigned char *rv0 = reinterpret_cast<unsigned char *>(s.g.rv);
  unsigned char *rv1 = rv0 + (size_t)static_mk::EXCHANGE_SETS * static_mk::EXCHANGE_SET;
  for (BufReset const &b : s.resets) {
    if (mode == 2) {
      unsigned char *p = reinterpret_cast<unsigned char *>(b.p);
      if (p >= rv0 && p < rv1) continue;   // an exchange generation: the protocol s business
    }
    ResetEntry x;
    x.p = b.p;
    x.n = b.bytes;
    x.w = b.value == 0x8000 ? 0x80008000u : (unsigned)b.value * 0x01010101u;
    e.push_back(x);
  }
}

static void static_host_reset_state(int r, cudaStream_t st, int mode = 0) {
  using namespace static_host;
  std::vector<GpuState> &sl = gpu_slot();
  if (r < 0 || (size_t)r >= sl.size()) return;
  GpuState &s = sl[(size_t)r];
  if (s.resets_dev == nullptr) {   // first call: s.resets is final (init has filled it once already)
    std::vector<ResetEntry> e;
    static_host_collect_resets(r, e, mode);
    void *tmp = nullptr;
    MKS_CK(cudaMalloc(&tmp, sizeof(ResetEntry) * e.size()));
    s.resets_dev = reinterpret_cast<ResetEntry *>(tmp);
    MKS_CK(cudaMemcpy(s.resets_dev, e.data(), sizeof(ResetEntry) * e.size(), cudaMemcpyHostToDevice));
    s.resets_dev_n = (int)e.size();
  }
  if (s.resets_dev_n > 0) {
    static_reset_fill_kernel<<<static_mk::NSM, 256, 0, st>>>(s.resets_dev, s.resets_dev_n);
  }
}

// (rebuild 2026-12-10) ONE LAUNCH FOR EVERY MODULE (13.ar.251): the harness collects each layer s list with
// static_host_collect_resets (export), concatenates them once at start-up, hands the blob to ONE module (share) and
// fires that module s kernel once a step. 80 host launches and their per-module enqueue become one.
static void static_host_reset_share(int r, void const *data, size_t bytes) {
  using namespace static_host;
  std::vector<GpuState> &sl = gpu_slot();
  if (r < 0 || (size_t)r >= sl.size()) return;
  GpuState &s = sl[(size_t)r];
  if (s.resets_dev != nullptr) {
    cudaFree(s.resets_dev);
    s.resets_dev = nullptr;
    s.resets_dev_n = 0;
  }
  if (bytes == 0) return;
  void *tmp = nullptr;
  MKS_CK(cudaMalloc(&tmp, bytes));
  s.resets_dev = reinterpret_cast<ResetEntry *>(tmp);
  MKS_CK(cudaMemcpy(s.resets_dev, data, bytes, cudaMemcpyHostToDevice));
  s.resets_dev_n = (int)(bytes / sizeof(ResetEntry));
}
// W2 ready scratch is single-epoch storage: every invocation and reset must
// stay on its original CUDA stream. An independently launched stream could
// overwrite rows while the preceding epoch's senders still read them.
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
static const char *static_host_ready_stream(int r, cudaStream_t stream) {
  // Capture builds a graph, it does not execute an epoch on this stream.
  // Driver checks the actual replay stream at its normal step/reset entry.
  cudaStreamCaptureStatus status;
  MKS_CK(cudaStreamIsCapturing(stream, &status));
  if (status != cudaStreamCaptureStatusNone) return nullptr;
  static std::map<int, cudaStream_t> streams;
  auto it = streams.find(r);
  if (it != streams.end() && it->second != stream)
    return "MoE ready-send forbids overlapping epochs on different streams";
  streams[r] = stream;
  return nullptr;
}
#endif

static void static_host_reset_fire(int r, cudaStream_t st) {
  using namespace static_host;
  std::vector<GpuState> &sl = gpu_slot();
  if (r < 0 || (size_t)r >= sl.size()) return;
  GpuState &s = sl[(size_t)r];
  if (s.resets_dev_n > 0) {
    static_reset_fill_kernel<<<static_mk::NSM, 256, 0, st>>>(s.resets_dev, s.resets_dev_n);
  }
}

#ifdef STATIC_RESET_IN_KERNEL
// serving mode, a test harness, before a timed launch on GPU r's stream (no
// host wait: the GPU runs the flush while the host queues the launch): read
// flush_bytes (> 0) to empty L2, then (several GPUs) line the GPUs up, round
// `round` (static_align_kernel)
static void static_host_prelude(int r,
                                cudaStream_t st,
                                size_t flush_bytes,
                                unsigned round) {
  using namespace static_host;
  GpuState &s = gpu_state(r);
  if (flush_bytes > 0) {
    if (s.flush_bytes < flush_bytes + 4) {
      if (s.flush) {
        MKS_CK(cudaFree(s.flush));
      }
      MKS_CK(cudaMalloc(&s.flush, flush_bytes + 4));
      MKS_CK(cudaMemset(s.flush, 0, flush_bytes + 4));
      s.flush_bytes = flush_bytes + 4;
    }
    static_flush_kernel<<<NSM * 4, 256, 0, st>>>(
        (uint4 const *)s.flush,
        flush_bytes / 16,
        (unsigned *)((unsigned char *)s.flush + flush_bytes));
    MKS_CK(cudaGetLastError());
  }
  if (GPUS > 1) {
    AlignSlots a{};
    for (int q = 0; q < GPUS; q++) {
      a.p[q] = (unsigned *)(gpu_state(q).g.rv + EXCHANGE_HELLO);
    }
    static_align_kernel<<<1, 32, 0, st>>>(a, r, round);
    MKS_CK(cudaGetLastError());
  }
}
#endif

// GPU r's instrumentation buffer `name`, for a test harness to read (p =
// nullptr: no such buffer): "counters" [NCNT] uint32 (the nodes' lines,
// NODE_COUNTER_LINES of 32), "stamps" [NSM][NSTAMP] globaltimer ns (config.cuh
// STAMP_*), "start_barrier" [1] globaltimer ns (the last SM past the start
// barrier)
static void static_host_buffer(int r,
                               std::string const &name,
                               void const *&p,
                               size_t &bytes) {
  using namespace static_host;
  G const &g = gpu_state(r).g;
  p = nullptr;
  bytes = 0;
  if (name == "counters") {
    p = g.cnt;
    bytes = NCNT * 4;
  } else if (name == "stamps") {
    p = g.stamps;
    bytes = NSM * NSTAMP * 8;
  } else if (name == "start_barrier") {
    p = g.start_barrier;
    bytes = 8;
  } else if (name.compare(0, 4, "buf:") == 0) {
    // Read-only diagnostics for runtime-owned out/scratch node buffers.
    // Use the live G slot, not a torch stand-in or a guessed allocation.
    auto const bufs = slot_args(gpu_state(r).args, "buf.", MAX_BUFS);
    std::string const wanted = name.substr(4);
    for (int i = 0; i < MAX_BUFS; ++i) {
      if (!bufs[i].empty() && bufs[i][1] == wanted &&
          (bufs[i][0] == "out" || bufs[i][0] == "scratch")) {
        p = g.buf[i];
        bytes = std::stoull(bufs[i][2]);
        return;
      }
    }
  }
}

static void static_host_finalize(StaticContext &ctx, int only_slot = -1) {
  using namespace static_host;
  for (size_t sl = 0; sl < g_gpu_slots.size(); sl++) {
    if (only_slot >= 0 && (int)sl != only_slot) continue;
    std::vector<GpuState> &v = g_gpu_slots[sl];
    for (size_t r = 0; r < v.size(); r++) {
      cudaSetDevice(ctx.gpus.size() > r ? ctx.gpus[r].gpu : ctx.gpus[0].gpu);
      for (void *p : v[r].owned) {
        cudaFree(p);
      }
      if (v[r].flush) {
        cudaFree(v[r].flush);
      }
    }
    v.clear();
  }
  if (only_slot < 0) g_gpu_slots.clear();
}
