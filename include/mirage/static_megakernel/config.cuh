// config.cuh -- what the kernel templates share: the kernel-wide sizes, which
// the generated layer (static_schedule.header_code) defines from the graph and
// the schedules before it includes core.cuh:
//   STATIC_TOKENS   tokens per step (StaticMegakernel.tokens: the graph's
//   tensors' first dimension); 8 or more: also the MMA N STATIC_GPUS     GPUs
//   the layer is divided over (StaticMegakernel.num_gpus) STATIC_SMS      task
//   lists per GPU = CTAs of the launch, one per SM (the schedules)
// and the ring's shared-memory layout. Every other size (the hidden, the
// experts, ...) is a node's: its params or its producers' (StaticNode,
// StaticParams), checked by its task type's file. Where each buffer is, and the
// cross-GPU exchange region's layout, come from the layers
// (static_megakernel.py) through the generated layer too.
#pragma once
#include <cstddef>
#include <cstdint>

#if !defined(STATIC_TOKENS) || !defined(STATIC_GPUS) || !defined(STATIC_SMS)
#error                                                                         \
    "config.cuh: the generated layer defines STATIC_TOKENS, STATIC_GPUS, STATIC_SMS"
#endif

// STATIC_HOPPER: the Hopper (sm_90a) MMA backend (no tcgen05/TMEM, no FP4 TMA
// or cvt instructions): mma.sync in the issuer warps, the accumulators in a
// shared-memory scratch area after the ring (runtime.cuh). 0 = the Blackwell
// tcgen05 kernel.
#ifndef STATIC_HOPPER
#define STATIC_HOPPER 0
#endif

namespace static_mk {

// ---- kernel-wide sizes (the generated layer's) ----
constexpr int T = STATIC_TOKENS; // tokens per step
// TW: the GEMM ring's width = the MMA N (the tensor core takes N in 8s): T,
// or 8 in a layer of fewer tokens (T = 1, 2, 4: a batch size's own layer).
// There the activation boxes are 8 rows (the rows past T read as 0: outside
// the tensor, host.cuh) and an accumulator has 8 columns, of which a task
// reads the first T.
constexpr int TW = T < 8 ? 8 : T;
#if defined(KV_PLANE_DRAFT) && KV_PLANE_DRAFT
// Draft-only window-cache plane layout (DSV41_DRAFT_KV_PLANE=1): logical row id r's 512 B data at
// r * 512 (512-B aligned) and its 16 B e8m0 scales in a separate plane starting at row 256 * 512.
// The [T][W][528] tensor's size is unchanged (T >= 5, W = 128: 405504 B at T = 6); row ids used
// by the draft are 0 .. W + T - 1 <= 133 (ring 0..127 + staging 128..132).
constexpr int KVP_PLANE_SF_OFF = 256 * 512;
constexpr int KVP_PLANE_SF_BYTES = 16;
#endif
constexpr int GPUS =
    STATIC_GPUS; // GPUs (an exchange buffer has one slot per GPU)
constexpr int NSM = STATIC_SMS; // CTAs of the launch, one per SM
// The GEMM ring (runtime.cuh) uses MMA N = TW: TW accumulator columns per
// (tick, issuer), ACC_STAGES ticks: columns TW a + ACC_STAGES TW iss, 2
// ACC_STAGES TW in all, and the pieces' second accumulator set
// (scale_promotion.cuh PROMO_COL1) at 512 - 2 ACC_STAGES TW. T = 32 keeps 3
// ticks (columns 0 .. 191 and 320 .. 511: 4 would be 256 and run into the
// scale chunks at 232 .. 263); T = 64 two, all 512 columns (its FP8 MMAs
// run unscaled: no scale chunk in TMEM, runtime.cuh mma_f8).
static_assert(T == 1 || T == 2 || T == 4 || T == 5 || T == 6 || T == 8 || T == 16 || T == 32 ||
                  T == 64,
              "the GEMM ring (runtime.cuh) is written for 8, 16, 32 or 64 "
              "tokens (MMA N = T, T accumulator columns per issuer) and for "
              "1, 2, 4 or 6 (N = 8)");
constexpr int ACC_STAGES = T <= 16   ? 4
                           : T == 32 ? 3
                                     : 2; // TMEM accumulator
                                          // ticks
static_assert(ACC_STAGES >= 2 &&
                  (T == 64 ? 4 * ACC_STAGES * TW <= 512
                           : 2 * ACC_STAGES * TW <= 512 - 264) &&
                  ACC_STAGES <= 4,
              "the accumulator ticks: both sets clear of the scale chunks "
              "(columns 232 .. 263; T = 64: none), at most 4 barriers each");
// tick -> its columns' index and its round (the barriers' parity: round & 1)
__host__ __device__ constexpr int acc_slot(int tick) {
  return (int)((unsigned)tick % (unsigned)ACC_STAGES);
}
__host__ __device__ constexpr int acc_round(int tick) {
  return (int)((unsigned)tick / (unsigned)ACC_STAGES);
}

// ---- pipeline depths ----
// stages of the weight ring (6 do not fit in shared memory next to
// moe_experts' shared tables; T = 32: 4, T = 64: 3, the activation's T x 256 B
// a stage)
#ifndef STATIC_RING_STAGES_T16
#define STATIC_RING_STAGES_T16 5
#endif
constexpr int SMAX = T <= 16   ? STATIC_RING_STAGES_T16
                     : T == 32 ? 4
                               : 3; // static_megakernel.ring_stages
constexpr int W2QD = 4; // entries in moe_experts' shared-memory copy (loader ->
                        // issuers / epilogue; runtime.cuh Rt)

// ---- the ring's shared memory (offsets from the 1024-aligned dynamic base); a
// task type that needs more declares its own after
//      RING_BYTES (its smem_<name>) ----
constexpr int W_STAGE = 32768, A_STAGE = TW * 256,
              SF_CHUNK = 512; // SF_CHUNK: one MX scale chunk (128 rows x 4 B)
#ifndef SWIGLU_MOE_XSF128
// (DSV41_MOE_XSF128) routed experts on Hopper, T <= 8: the x_q and h_q scale
// maps read only the first 128 B of each 512-B scale chunk (host.cuh
// map_sf128). The Hopper issuer's scale reads (hop_mx_gemm_v2: 16*(2*tig) and
// 16*(2*tig+1), tig 0..3) touch bytes 0..115 of a chunk only, and each chunk's
// 128-B line 0 holds the 8 token rows' 4 scale bytes (act_quant xq_scale_line /
// the W13 epilogue h_q scale store). The same bytes and the same arithmetic at
// a 128-B chunk stride in shared memory: bit-identical. Default off (0).
#define SWIGLU_MOE_XSF128 0
#endif
#if SWIGLU_MOE_XSF128 && !STATIC_HOPPER
#error "SWIGLU_MOE_XSF128 requires STATIC_HOPPER"
#endif
constexpr int HOP_MOE_SF_B = SWIGLU_MOE_XSF128 ? 128 : SF_CHUNK;
constexpr int FSTAGE = W_STAGE + A_STAGE; // one ring stage: a 32 KB weight tile
                                          // + the activation tile (TW x 256 B)
constexpr int OFF_W = 0;                  // SMAX ring stages
constexpr int OFF_WSF = SMAX * FSTAGE;    // SMAX x 2 weight scale chunks
constexpr int RING_BYTES = OFF_WSF + SMAX * 2 * SF_CHUNK;
// the launch's dynamic shared memory for a need of `need` bytes from the base:
// + 1024, the base is 1024-aligned at run time
__host__ __device__ constexpr int smem_launch_bytes(int need) {
  return ((need + 1023) / 1024) * 1024 + 1024;
}

#if STATIC_HOPPER
// the Hopper backend's accumulator scratch (runtime.cuh): 2 issuers x
// ACC_STAGES ticks x 128 rows x TW fp32, at a fixed offset shared by every
// ring task type: after the largest ring region (swiglu's: ring + its two
// scale-chunk arrays + the W13 acc_s tile). gemm_tile / gemm_fp8 / swiglu
// all place their dynamic shared memory at least HOP_ACC_END.
// (moe-sass 04b) Padded accumulator row strides: HOP_ACC_STRIDE (10 fp32 = 40 B,
// 8-B aligned) makes the issuer STS.64 / epilogue LDS.64 readers conflict-free;
// HOP_ACC_SSTRIDE (12 fp32 = 48 B, 16-B aligned) does the same for swiglu's
// 128 x TW W13 acc_s tile (now at the larger stride). gemm_fp8's XOR-swizzled
// accumulator (hop_store_acc8/hop_read_acc_row8) keeps its own 32-B row stride
// inside the enlarged region.
constexpr int HOP_ACC_STRIDE = TW + 2;
constexpr int HOP_ACC_SSTRIDE = 12;
constexpr int HOP_ACC_OFF =
    RING_BYTES + SMAX * 2 * HOP_MOE_SF_B + 128 * HOP_ACC_SSTRIDE * 4;
constexpr int HOP_ACC_BYTES = 2 * ACC_STAGES * 128 * HOP_ACC_STRIDE * 4;
constexpr int HOP_ACC_END = HOP_ACC_OFF + HOP_ACC_BYTES;
// swiglu's x_q scale chunks (SWIGLU_FRONT_HOIST / phase_switch): staged here
// instead of the ring's slot 0 (OFF_ZQ_SF == OFF_W == 0), KT_LAT * SF_CHUNK
constexpr int HOP_ZQ_OFF = HOP_ACC_END;
static_assert(T >= 1 && T <= 8 && TW == 8,
              "STATIC_HOPPER: the Hopper MMA backend is written for T <= 8 (TW = 8)");
static_assert(HOP_ACC_END <= 227 * 1024 - 1024,
              "STATIC_HOPPER: the ring and the accumulator scratch in shared "
              "memory (pick a smaller STATIC_RING_STAGES_T16)");
#endif

// ---- MMA instruction descriptors ----
// kind::f16: bf16 x bf16 -> fp32, M = m, N = TW
__host__ __device__ constexpr uint32_t idesc_bf16(uint32_t m) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((TW / 8u) << 17) |
         ((m / 16u) << 24);
}
constexpr uint32_t IDESC_MX = (0x08820280u & ~(0x3Fu << 17)) |
                              ((TW / 8u) << 17); // kind::mxf8f6f4: e2m1 x e4m3
                                                 // -> fp32, ue8m0 scales, M128
                                                 // N = TW (bits 17..22: N / 8)
// Select e4m3 weights: change the A type in bits 7..9 from 5 (e2m1) to 0.
constexpr uint32_t IDESC_MX_E4M3 = IDESC_MX & ~(7u << 7);
constexpr uint64_t EVICT_FIRST = 0x12F0000000000000ull,
                   EVICT_LAST = 0x14F0000000000000ull; // L2 cache hints

// ---- the generated layer's task table, its slots ----
constexpr int MAX_TASKS_PER_SM =
    64;                 // entries per SM (the list, then an end entry)
#ifndef STATIC_MAX_BUFS // the generated layer defines it when its graph needs
                        // more (StaticMegakernel.max_bufs)
#define STATIC_MAX_BUFS 24
#endif
constexpr int MAX_BUFS =
    STATIC_MAX_BUFS;         // buffer slots (G::buf): node outputs, scratch
                             // buffers, graph tensors read by pointer
// STATIC_MAX_MAPS: a graph that fuses several sublayers needs more map slots than one sublayer does (each sublayer's
// weights get their own maps); StaticMegakernel.max_maps defines it (as STATIC_MAX_BUFS)
#ifndef STATIC_MAX_MAPS
#define STATIC_MAX_MAPS 32
#endif
constexpr int MAX_MAPS = STATIC_MAX_MAPS; // tensor map slots (Maps::m)

// ---- counters (u32, zeroed before each launch). Counters in one 128-B line
// slow each other down, so each node has its own lines:
//      static_megakernel.py gives each node its lines, the node's first counter
//      is StaticNode::counter ----
#ifndef STATIC_NODE_COUNTER_LINES // the generated layer defines it when its
                                  // graph needs more
                                  // (StaticMegakernel.max_counter_lines)
#define STATIC_NODE_COUNTER_LINES 16
#endif
// (IS_SHARDS) indexer_score's arrival counter, split over S words: chunk c adds to word c % S and indexer_topk waits
// for all S. red.release.gpu is fire-and-forget but its ops reach L2 one at a time on the same address, so 125 chunks
// drained 11.65 us after the last one ended and 63 drained 3.65 (13.ar.84) -- a tail that scales with the chunk count.
// Power of 2. The words stay inside the node's one 128-B counter line for T * S <= 32, so no line is added.
#ifndef IS_SHARDS
#define IS_SHARDS 1
#endif
static_assert(IS_SHARDS >= 1 && (IS_SHARDS & (IS_SHARDS - 1)) == 0,
              "IS_SHARDS must be a power of 2 (indexer_score uses c & (S - 1))");
constexpr int NODE_COUNTER_LINES = STATIC_NODE_COUNTER_LINES;
constexpr int NCNT = 32 * NODE_COUNTER_LINES;

// ---- per-SM time stamps read by the host (host.cuh), g.stamps[sm * NSTAMP +
// i]: the kernel's start and end, and two a task type
//      may write (moe_experts: its queue's start and end) ----
constexpr int STAMP_START = 0, STAMP_TASK0 = 1, STAMP_TASK1 = 2, STAMP_END = 3,
              NSTAMP = 4;
// STATIC_RESET_IN_KERNEL (a build where one launch is a whole run, e.g. for a
// CUDA graph): the buffers other GPUs write into, and the 0xFF-polled ones with
// one reader, are reset by their reader for the next launch (REARM);
// kernel_begin resets this GPU's other buffers. Off: the host resets all before
// a launch
#ifdef STATIC_RESET_IN_KERNEL
// REARM (the reader re-arms its own 0xFF-polled slots for the next launch) assumes each such buffer has EXACTLY ONE
// reader in the launch. That is not enforceable: sparse_attn's split combine has every task read the other NS - 1
// shares' partials (and re-arm them), the q slots are read by all NS tasks, and mHC/hc and the exchange have several
// consumers as well. A re-arm that lands while another consumer is still reading turns its input into NaN (0xFF) --
// measured: STATIC_RESET_IN_KERNEL with REARM off keeps the same launch finite end to end, with it on attn L3 (the
// first Reuse layer) is NaN over all 8192 bytes of o_q. So the default is the semantics the host-reset build has
// been validated with: kernel_begin resets every such buffer before the start barrier, once per launch.
// STATIC_REARM opts the old protocol back in (single-reader graphs only).
#if defined(STATIC_REARM)
constexpr bool REARM = true;
#else
constexpr bool REARM = false;
#endif
#else
constexpr bool REARM = false;
#endif

#ifdef STATIC_RESET_IN_KERNEL
// STATIC_PDL_TRIGGER: when the kernel lets the next kernel launch (PDL,
// griddepcontrol.launch_dependents; a no-op without a programmatic launch): 0
// at its end (implicit), 1 at its start, 2 (default) when a CTA starts a
// residual_add task (CTAs without one: at their end)
#ifndef STATIC_PDL_TRIGGER
#define STATIC_PDL_TRIGGER 2
#endif
constexpr int PDL_TRIGGER = STATIC_PDL_TRIGGER;
static_assert(PDL_TRIGGER >= 0 && PDL_TRIGGER <= 2,
              "STATIC_PDL_TRIGGER: 0 (end), 1 (start), 2 (residual_add)");
#endif

} // namespace static_mk

// (DSV41_W13_SCALE_HALF) W13 split32 half-scale chunks: weights.py stores each
// 64-feature physical W13 item's 512-B scale chunk as its two 256-B 32-feature
// halves ([E][MT][2][KT][256]: 32 rows x {gate,up} 4-B words = 8 B a row), and
// runtime.cuh's loader/issuer read only the half a split item needs (TMA box
// 256 B instead of 512 B per atom). Default 0: the original 512-B chunks.
#ifndef W13_SCALE_HALF
#define W13_SCALE_HALF 0
#endif
