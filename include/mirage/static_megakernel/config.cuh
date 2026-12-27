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

namespace static_mk {

// ---- kernel-wide sizes (the generated layer's) ----
constexpr int T = STATIC_TOKENS; // tokens per step
// TW: the GEMM ring's width = the MMA N (the tensor core takes N in 8s): T,
// or 8 in a layer of fewer tokens (T = 1, 2, 4: a batch size's own layer).
// There the activation boxes are 8 rows (the rows past T read as 0: outside
// the tensor, host.cuh) and an accumulator has 8 columns, of which a task
// reads the first T.
constexpr int TW = T < 8 ? 8 : T;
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
// (J3, default off) compact the hc_mix_x exchange buffer to the 2 * NMIX = 48
// columns hc_coef reads (the other 80 of N = 128 are never read): the gemm_tile
// exchange epilogue multicasts only columns [0, 48) with a 48-float row stride,
// hc_coef's gather copies those 48 columns into the unchanged [MIXN]-stride
// local slots buffer (or the compact-48 local slots buffer with HC_MIX_LOCAL48),
// and static_megakernel.py sizes the exchange buffer to
// grid.y * T * 48 * 4. Mirrored by -DHC_MIX_COMPACT48=1 in DSV41_STATIC_FLAGS.
#ifndef HC_MIX_COMPACT48
#define HC_MIX_COMPACT48 1
#endif
// (LOCAL48, default off) extend J3's compact-48 to the local hc_mix slots buffer (the sharded gemm_tile
// node's output, [grid y][T][N] fp32, 0xFF-filled: 98,304 B at grid y = 32, T = 6, N = 128): the
// gemm_tile exchange epilogue stores only columns [0, 48) at a 48-float row stride, hc_coef's
// hc_mix_tp_gather copies the 48 exchange columns into it at stride 48, and hc_coef_task reads the
// rows at stride 48; static_megakernel.py sizes the local buffer to grid.y * T * 48 * 4 (36,864 B).
// Columns [48, 128) are never read after J3 (the reader covers 2 * NMIX = 48 columns), so the same
// values are computed and read; only the unread columns are not stored (bit-exact). Requires
// HC_MIX_COMPACT48. Mirrored by Python _flag_int("HC_MIX_LOCAL48", 0); enable with
// -DHC_MIX_LOCAL48=1 in DSV41_STATIC_FLAGS (DSV41_HC_MIX_LOCAL48=1 in e2e_decode.py).
#ifndef HC_MIX_LOCAL48
#define HC_MIX_LOCAL48 0
#endif
#if HC_MIX_LOCAL48 && !HC_MIX_COMPACT48
#error "HC_MIX_LOCAL48 (compact local hc_mix slots) requires HC_MIX_COMPACT48 (compact 48-column exchange)"
#endif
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

// (F3, default OFF) Targeted non-exchange reader re-arm: sum_store's one reader re-arms the 0xFF-polled
// producer slots of the T6 TP8 wo_b (P=2) and shared-down (P=1) GEMMs for the next launch, and the host
// reset export / in-kernel reset skip those buffers (static_megakernel.py marks them when this flag is
// set in DSV41_STATIC_FLAGS). hc_mix's local slots need no re-arm: hc_coef's TP8 gather overwrites the
// whole buffer before reading. Keep off unless the producer buffers are single-reader (the C++ gate also
// requires GPUS==8, T==6, SEND_ONLY, N==5120, RK 0/6, !EXTERNAL, !FP32_MAILBOX, !LAMPORT).
#ifndef F3_READER_REARM
#define F3_READER_REARM 1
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
