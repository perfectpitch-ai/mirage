// tasks/sparse_attn.cuh -- DeepSeek-V4.1's attention of a sliding-window layer
// (compress_ratio 0: the window only) in a decode step, through the act_quant
// of o before wo_a (model.py L781-787): task (t, g) of grid (T, H / 16), token
// t, heads [16 g, 16 g + 16). The official's sparse_attn (kernel.py
// sparse_attn_kernel, as tilelang compiles it: mma.sync m16n8k16, expf, no
// fast math) is redone step for step, so the same inputs give the same bits:
//   - the keys in the official's list order (get_window_topk_idxs): list
//     position i = slot (p % W + 1 + i) % W, the oldest first; slots > p (not
//     yet written, -1 in the list) give S = -inf and a K row of 0
//   - S = q K^T: bf16 x bf16 MMAs over the 512 columns in order, from 0; then
//     x fp32(512^-0.5)
//   - blocks of 64 list positions (2 for W = 128): per head the running max m
//     (from -1e30), P = expf(S - m), the block's sum of P in the official's
//     order (per lane 8 values, then the 2 key halves, then lanes ^ 2, ^ 1),
//     sum = sum x expf(m_prev - m) + the block's (fma), O = O x expf(m_prev -
//     m) + bf16(P) V (V = K, the MMAs over the block's 64 positions in order)
//   - O / (sum + expf(sink - m)) -> bf16 (o_attn), the inverse RoPE of the last
//     RD = 64 columns at p (torch's complex multiply by conj(freqs_cis)) ->
//     bf16 (o), act_quant's formula per 32 columns -> o_q
// K comes from the window cache [T][W][D + D / 32] (kv_post.cuh: e4m3 bytes,
// then e8m0 scales), dequantized to bf16 (exact, as the official's cache). A
// Reuse layer's compressed K: dequantized once per token by the node's tasks
// while q is on its way, into a bf16 buffer the pairs copy from (sa_bf16k).
// Split (grid z = NS = 1 + NC / 128, the compressed layers with fewer tasks
// per token than pairs: H < 64): task (t, g, s) the list's pair s alone, its K
// dequantized before q is needed. After S its 2 block maxima per head go to
// the others (stored into a buffer of 0xFF bytes before each launch, polled by
// the later pairs' tasks: no flag), and its softmax starts from the official's
// running max (that of the earlier pairs' blocks):
// its P, rescales and block sums are the official's bits. Its O (from 0) and
// block sums -> the partials, the group's tasks counted in counter 1 + t H /
// 16 + g; then each combines its 1 / NS of the group's columns, replaying the
// official's chain (sum: the same fma's, bit for bit; O = O sc0 sc1 + O_pair:
// the official adds P V into O in its MMAs, so O's last bits may differ) and
// runs the tail on them (the maxima first: with each pair's own max, the
// rescales would round differently from the official's)
// Warps: S, warp w list positions 16 w .. 16 w + 15; softmax, thread (head r,
// block b, key half, lane quarter) as the official's lanes; P V, warp w columns
// 64 w .. 64 w + 63 (warp 7 the RoPE columns). The output, the node's buffer
// laid out as act_quant's (o_q [T][H D], then the scale chunks; every byte
// written each launch); then the node's counter += 1 (wo_a waits for all
// T H / 16 tasks).
#pragma once
#include "../core.cuh"
#include "act_quant.cuh"
#include <cstddef>
#ifdef DSV41_WOA_LEGACY_O_ROUND
#include <cuda_fp8.h>
#endif

#ifdef DSV41_SA_FLASHMLA_FUSED
#include "cuda_kernels/sm100/decode/sparse/head64/kernel.cuh"
#endif

namespace static_mk {

// shared memory (dynamic, from the base: in the ring area, where no GEMM load
// is in flight between tasks)
constexpr int SA_HPT = 16;      // heads per task: the MMA's M
// the heads a task really has: H when TP8 leaves 8 (H < 16), else the tile's 16. The MMA's M stays 16 rows: the rows
// [SA_HL, 16) are loaded as 0 (q) and their outputs are dropped, which costs nothing at bs = 1 (0.3 TFLOP/s of a 16-row
// MMA is far below what the window's 128 keys need) and keeps every tile, stride and buffer this header's 16-row layouts.
// SA_HEAD_TASK: the heads one task covers, at most SA_HPT (16). Below the tile's 16 rows, the rows
// [SA_HL, 16) are loaded as 0 and their outputs are dropped - the header's own layout, which keeps every
// stride and buffer. A head's S, softmax and P V are independent of every other head's, so a smaller task
// covers the same bits for the heads it keeps; it only spreads one node over more CTAs. The node's grid y
// is H / SA_HL (static_megakernel.py) and its output, o_q and scale writes are already indexed by
// g * SA_HL + r, guarded by r < SA_HL.
#ifndef SA_HEAD_TASK
#define SA_HEAD_TASK 16
#endif
static_assert(SA_HEAD_TASK == 16 || SA_HEAD_TASK == 8 || SA_HEAD_TASK == 4 || SA_HEAD_TASK == 2 ||
                  SA_HEAD_TASK == 1,
              "sparse_attn: SA_HEAD_TASK a power of two, at most 16");
template <int H>
constexpr int SA_HL = H < (SA_HEAD_TASK < SA_HPT ? SA_HEAD_TASK : SA_HPT)
                          ? H
                          : (SA_HEAD_TASK < SA_HPT ? SA_HEAD_TASK : SA_HPT);
static_assert(SA_HL<16> == (SA_HEAD_TASK < 16 ? SA_HEAD_TASK : 16) &&
                  SA_HL<64> == (SA_HEAD_TASK < 16 ? SA_HEAD_TASK : 16),
              "sparse_attn: 16 or 64 heads: the tile's SA_HEAD_TASK rows");
static_assert(SA_HPT % SA_HEAD_TASK == 0, "sparse_attn: the tile's rows a multiple of the task's heads");
constexpr int SA_QLD = 512 + 8; // bf16 row stride of q and K (1040 B: an
                                // ldmatrix's 8 rows on distinct banks)
constexpr int SA_PLD = 128 + 8; // P's bf16 row stride
constexpr int SA_SLD = 128 + 4; // S's fp32 row stride
constexpr int SA_OFF_Q = 0, // q [16][512] bf16; after S, o_q's bytes [16][512]
    SA_OFF_K = SA_OFF_Q + SA_HPT * SA_QLD * 2, // K [128][512] bf16, by list
                                               // position
    SA_OFF_P = SA_OFF_K + 128 * SA_QLD * 2,    // P [16][128] bf16
    SA_OFF_S = SA_OFF_P + SA_HPT * SA_PLD * 2, // S [16][128] fp32
    SA_OFF_R = SA_OFF_S + SA_HPT * SA_SLD * 4, // per head: the pair's 2
                                               // rescales, the denominator
    SA_OFF_E = SA_OFF_R + SA_HPT * 4 * 4,      // o's scale bytes [16][16]
    SA_OFF_F = SA_OFF_E + SA_HPT * 16,         // freqs at p: [RD / 2] float2
    SA_OFF_O =
        SA_OFF_F + 32 * 8;       // O [16][SA_OSLD] fp32 for the tail (its own
                                 // place: the dry pass's tail must not touch K)
constexpr int SA_OSLD = 512 + 8; // O's row stride (8 banks a row: no conflicts)
#ifndef SA_HEAD_MAX_POLL
#define SA_HEAD_MAX_POLL 0
#endif
#ifndef SPARSE_GROUP_RELEASE
// (C16 ar726, default 0; env DSV41_SPARSE_GROUP_RELEASE=1 -> -DSPARSE_GROUP_RELEASE=1)
// SPARSE_GROUP_RELEASE: for the 60-task T=6 TP8 fp8 split sparse_attn (grid
// 6 x 2 x 5: tokens x head groups x splits, params H=8 D=512 W=128 RD=64
// NC=512 BF16O=0 SPLIT_MODE=0), each task (t, g, s) increments the completion
// counter word of its head group (done_cnt + tk.y, g = 0/1, 30 tasks each)
// instead of the single word.  wo_a (gemm_fp8_tile, SELF::y=2 K parts: y = head
// group = o_q columns [2048 y, 2048 y + 2048)) waits only word y's 30 tasks.
// Every other shape (the 12-task window-only swa layers, draft, other T/TP,
// bf16 output) keeps the single counter and falls back to DRAFT_TAIL-style
// unchanged single-word completion/waits (the same grid/params predicate in
// gemm_fp8_tile.cuh and static_megakernel.py sparse_attn_layer).  Only wait
// granularity changes: outputs, arithmetic and order are unchanged.
#define SPARSE_GROUP_RELEASE 0
#endif
// SA_TAIL_COMPACT (default on since 13.ar.619; -DSA_TAIL_COMPACT=0 restores the full PART_ROWS tail):
// the split tail stores/polls/merges only the live HL rows and live blocks (SA_TAIL_PR=HL, SA_TAIL_NB=HL*D/128)
// and quantizes only active quads; same arithmetic order, merge factors, quantization and output bytes.
#ifndef SA_TAIL_COMPACT
#define SA_TAIL_COMPACT 1
#endif
#ifndef SA_SLEEP_NS
// (13.ar.171) DIAGNOSTIC ONLY, never a default: a pure delay inside a window task, just before its tail stores O. This
// is the *additive* probe. 13.ar.169 measured that removing half the rounds changes the step by 0.0 us, which says the
// rounds are hidden -- but a shortening can also measure zero because the thing shortened sits behind something else,
// so it cannot tell "free" from "slack at the end of the node". Adding latency is monotone: if the step does not move
// for +N ns with N well above the node's slack, the node's end is off the 30 window layers' critical path, and
// every remaining shortening inside it -- the pass included -- is worth nothing. Values are nanoseconds.
// Measured, 40 layers, 12 steps: 0 -> 1988.6, +2000 -> 1986.4, +5000 -> 1988.7, +10000 -> 1998.9, 0 -> 1990.7.
// +5 us a task is +150 us of node time across the 30 window layers and 0.0 us of step; +10 us is +300 us of node
// time and +10 us of step, so the shadowing factor is 1/30. The node's end has more than 5 us of slack on every
// window layer, and 13.ar.171 records what that closes.
#define SA_SLEEP_NS 0
#endif
#ifndef SA_WROUND_HALF
// (13.ar.169) DIAGNOSTIC ONLY, never a default: stage only the first of a window task's two 32-row rounds, so the
// node's decline is the rounds stage's linear part. The output is wrong by construction (the pass reads rows the
// rounds did not write); this exists to answer one question -- is a window task's rounds stage a per-row chain (a
// wider K split would divide it) or a fixed cost (it would not) -- before paying for a 4-way window split.
// Measured: halving it moved the 40-layer step by 0.0 us, so the rounds are not the node's critical path.
#define SA_WROUND_HALF 0
#endif
#ifndef SA_V4_STAGE
// (13.ar.153) the default: 40 layers paired against the load-per-row path measures mean 2148.2 (2150.3/2146.4/2147.8)
// against 2182.0 (2181.8/2183.6/2180.6) with it off, 3 of 3 pairs, and the window prologue 14.46 -> 8.34 us.
// SA_V4_STAGE=0 restores the dependent global load a row.
#define SA_V4_STAGE 1
#endif
#ifndef SA_V4_USTAGE
#define SA_V4_USTAGE 1
#endif
#ifndef DSV41_SA_NEWROW_EARLY
// (sparse_attn tail, 2026-12-14) default off: the window split loads its own row (list position W - 1, wr[0], the row
// kv_post writes this launch) as soon as the kv wait behind the window rounds has passed -- before the task waits
// for q -- instead of after q is in shared memory. The same bytes from the same row, read after the same wait,
// dequantized by the same code into the same place: only the load's issue time moves, so that its round trip is
// behind the q poll and the q gather instead of in front of S. (Stamp run 13.ar.604-605, layer 10: thread 0 held q
// 15.74 us into the kernel, every thread held q and the row at 17.62; a compressed split's gather alone is 0.35.)
// The wait itself is kept only where the row was not loaded early: the six acquire loads of the re-wait are most of
// what the window split did there (stamp run with the load moved alone: 1.81 -> 1.41 us; with the re-wait gone too:
// 0.13 us, the window split's S done 1.5 us after the kv_post end instead of 3.0).
#define DSV41_SA_NEWROW_EARLY 0
#endif
#ifndef DSV41_SA_TAIL_WARM
#define DSV41_SA_TAIL_WARM 0
#endif
#if DSV41_SA_TAIL_WARM && defined(SA_TIME_NOMERGE) && SA_TIME_NOMERGE
#error "sparse_attn: DSV41_SA_TAIL_WARM replaces the tail that SA_TIME_NOMERGE skips; not together"
#endif
// (SPARSE32, DSV41_SA_SPARSE32, default off) sparse_attn's split tail polls each share partial's 8 floats
// (two adjacent 16-B relaxed loads: ldf4_poll(src), ldf4_poll(src + 4)) with one 32-B relaxed vector load
// (`ld.relaxed.gpu.global.v4.u64`, 32-B aligned): the same 8 floats, the same per-16-B validf4 halves
// (`validf4(a0) && validf4(a1)`) and the same merge arithmetic and order (bit-exact; the load of
// act_quant.cuh ACT_PARTS_LD32). The data-as-flag protocol is unchanged: the producer writes each 4-B word
// once (float4/float2 stores into the 0xFF-prefilled sparse_attn_part buffer; 0xFFFFFFFF is never a value)
// and each 16-B half is accepted only once none of its four words is 0xFFFFFFFF, so a 32-B load that races
// a producer still waits for both halves; it is issued with the sum polls in flight (no memory clobber),
// like the two 16-B ldf4_poll calls it replaces. The share partial buffer is the node's sparse_attn_part
// slot (cudaMalloc / torch allocation, >= 256-B aligned) and the polled offset is a multiple of 8 floats
// (src = po + 32 gq + 8 q4, s2 stride PART_ROWS * D; static_asserts below). Enable with
// -DDSV41_SA_SPARSE32=1 in DSV41_STATIC_FLAGS (DSV41_SA_SPARSE32=1 in e2e_decode.py).
#ifndef DSV41_SA_SPARSE32
#define DSV41_SA_SPARSE32 0
#endif
#if DSV41_SA_SPARSE32
__device__ __forceinline__ void sa_ld32_poll(float const *p, float4 &a, float4 &b) {
  unsigned long long r0, r1, r2, r3;
  asm volatile("ld.relaxed.gpu.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
               : "l"(p));
  a = make_float4(__uint_as_float((uint32_t)r0), __uint_as_float((uint32_t)(r0 >> 32)),
                  __uint_as_float((uint32_t)r1), __uint_as_float((uint32_t)(r1 >> 32)));
  b = make_float4(__uint_as_float((uint32_t)r2), __uint_as_float((uint32_t)(r2 >> 32)),
                  __uint_as_float((uint32_t)r3), __uint_as_float((uint32_t)(r3 >> 32)));
}
#endif
// (I1C_SA + DSV41_SA_TAIL_WARM) compatible: the staged combine is carried inside sa_tail_split;
// the dry/stand-in pass skips staging and leaves the K staging area untouched.
// (D3, DSV41_SA_TAIL_FAC_OVERLAP, default on; 0 restores the old tail) publish a split's block sums
// at softmax (before PV) instead of in the tail, and run the per-head fac/denominator chain on an
// otherwise idle warp concurrently with the share partials' poll. Same sums, same polled maxima, same
// fac chain and same merge arithmetic (bit-exact); only the store's issue time and the executing
// thread of the fac chain move. Falls back to the old combined path for !TC / HL > 8 / shapes where
// the compact merge threads (16 * max_nb) would reach warp 2. The dry/stand-in tail (real = false)
// publishes nothing and takes the same one-round loads + stand-in sv as before.
#ifndef DSV41_SA_TAIL_FAC_OVERLAP
#define DSV41_SA_TAIL_FAC_OVERLAP 1
#endif
#ifndef DSV41_SA_REINDEX_DIRECT
// (D2-reindex, default off; C1-REPLAY) enable D2's SA_PART_DIRECT for the reindex index variant
// (CNODE && !CCNODE) as well: the non-owned 128-column partial blocks go straight from the PV
// accumulators to the same fp32 partial locations the tail's os -> po copy wrote, so that copy loop and its
// barrier disappear (same values, same sum/merge order, bit-identical). ar711 excluded reindex because the
// extra live state in the O epilogue raised attn24 ptxas spill stores 76 -> 80 B; D3 (FAC_OVL) later lowered
// that same build to 72 B stores / 80 B loads / 136 B stack
// (/home/saboxu/runs/d3_tail_overlap_compile/d3_attn24.ptxas.log), so re-enabling D2 is expected to land back
// at <= 76 B stores; re-check the attn24 ptxas log before measuring.
#define DSV41_SA_REINDEX_DIRECT 0
#endif
#ifndef SA_PROLOGUE_FAST
#define SA_PROLOGUE_FAST 0
#endif
#ifndef SA_WINDOW_EARLY
// (native_window_early) default off: SA_WINDOW_EARLY=1 issues a window task's older rounds (every round but the last:
// K at list positions 0 .. 95, the cache rows of the positions 32 .. 127 before the token's) at the task's start, before
// the kv wait, and only the last round (list positions 96 .. 126: the rows the verify's other tokens stage this launch)
// after it. The same loads, bytes, dequantisation and stores; only their issue time moves. The older rounds hold only
// rows of earlier launches when a launch's tokens are at most 32 consecutive positions (a verify block's 6).
// (native_window_early guard) A launch whose rows write a row among those the early rounds load -- a padded row
// (its kv_post targets the table's padding location), or a row of another request's token in the same launch --
// keeps the original order: the window task checks the tables before its first round (sa_early_n, below).
#define SA_WINDOW_EARLY 0
#endif
#ifndef SA_DRAFT_WINDOW_EARLY
// (SA_DRAFT_WINDOW_EARLY, default on since 13.ar.649; 0 disables) allow SA_WINDOW_EARLY's early rounds for the DRAFT_TAIL==5
// window-only layers as well: their window rows are the drafter's own history rows and the guard
// (sa_early_n) keeps the old order for any row written in this launch. Verify layers unchanged;
// no other draft-tail change.
#define SA_DRAFT_WINDOW_EARLY 1
#endif
#ifndef SA_WIN_SPLIT_NI
// (ar718 WSPLIT_NI, default off; -DSA_WIN_SPLIT_NI=1 / DSV41_STATIC_SA_WIN_SPLIT_NI=1)
// The window split's last round is split into the rows that no task of this launch writes
// (list positions [0, W - T), staged in an out-of-line __noinline__ helper before the kv
// wait) and the T newest positions [W - T, W - 1) (staged after the kv wait). The same
// rows, bytes, sa_dequant16 and ks destinations as SA_WINDOW_EARLY's rounds; only the
// issue time of the safe rows moves. The runtime guard below keeps the original order
// when any safe row is a row this launch writes (padded/multi-request/draft launches).
// Requires SA_WINDOW_EARLY=1 and SA_WROUND_HALF=0; default off keeps the old source path
// byte-identical.
#define SA_WIN_SPLIT_NI 0
#endif
#if SA_WIN_SPLIT_NI && !SA_WINDOW_EARLY
#error "sparse_attn: SA_WIN_SPLIT_NI requires SA_WINDOW_EARLY=1"
#endif
#if SA_WIN_SPLIT_NI && SA_WROUND_HALF
#error "sparse_attn: SA_WIN_SPLIT_NI is not with SA_WROUND_HALF"
#endif
#if SA_WINDOW_EARLY && !defined(KVP_LOC_FROM_POS)
#define KVP_LOC_FROM_POS 1 // kv_post.cuh's own default, for a translation unit that includes this header first
#endif
constexpr int SA_WST_ROW = 576, // a V4 row: 448 B of fp8, then 128 B of bf16 RoPE
    SA_WST_N = 32;              // 8 warps x 4 rows a round
constexpr int SA_CPAGE = 128;    // rows of a compressed page table's entry
constexpr int SA_CROW = 288;     // a compressed cache row: 512 e2m1 (low nibble
                                 // first), then 32 e4m3 scales (one per 16)
// the staging area of a pair's 128 compressed rows (raw bytes, cp.async) in
// O's place (O is written only in the tail, after the last pair), then the
// compressed list's ids [512], the dry pass's dequant scratch (2 rows)
constexpr int SA_OFF_X = SA_OFF_O,
              SA_OFF_I = SA_OFF_O + (SA_HPT * SA_OSLD * 4 > 128 * SA_CROW
                                         ? SA_HPT * SA_OSLD * 4
                                         : 128 * SA_CROW),
              SA_OFF_Y = SA_OFF_I + 512 * 4,
              SA_OFF_B = SA_OFF_Y + 2 * 512 * 2, // 2 mbarriers: the halves of a
                                                 // pair's bf16 K (sa_bf16k)
    // (13.ar.153) SA_V4_STAGE: the window's rows staged into SMEM with cp.async instead of read one dependent global
    // load a row. A round's 4 rows a warp x 8 warps x a V4 row's 576 B, then each row's 8 scale bytes: 18 KB, which
    // the node's 199.5 KB has room for under its own 220 KB assertion. SA_V4_PIPE bought the same concurrency for
    // four rows of registers (36 of them); this holds none.
    SA_OFF_W = SA_OFF_B + 16,
    SA_OFF_WF = SA_OFF_W + (SA_V4_STAGE ? SA_WST_N * SA_WST_ROW : 0),   // the rows 8 scale bytes each
    // (13.ar.154) the compressed pair's 32-row rounds ping-pong their rows in SA_OFF_X (the !V4 staging area: a V4 row
    // is 576 B, so nothing else uses it, and it is dead once the tail writes O) and put their 8 scale bytes a row here.
    SA_OFF_UF = SA_OFF_WF + (SA_V4_STAGE ? SA_WST_N * 8 : 0),
    SA_SMEM = SA_OFF_UF + (SA_V4_STAGE ? 2 * SA_WST_N * 8 : 0);
static_assert(SA_SMEM % 16 == 0 && SA_SMEM <= 220 * 1024,
              "sparse_attn: its shared memory from the base: the ring area "
              "and past it (no GEMM runs beside it on its SM; a GEMM refills "
              "every slot it reads)");

__device__ __forceinline__ void sa_ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, "
               "[%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void sa_ldsm_x4_t(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, "
               "%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// c += a b: bf16 x bf16 -> fp32, m16n8k16 (the instruction tilelang's
// T.gemm uses here)
__device__ __forceinline__ void
    sa_mma(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, "
               "%2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 16 e4m3 values (v, in column order) times 2^(s - 127) (s: their e8m0 scale
// byte) as bf16 at dst: exact (an e4m3 value times a power of 2 has at most 4
// significant bits)
__device__ __forceinline__ void
    sa_dequant16(uint4 v, uint32_t s, __nv_bfloat16 *dst) {
  float const sc = __uint_as_float(s << 23);
  uint32_t const wd[4] = {v.x, v.y, v.z, v.w};
  uint32_t o[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    uint16_t const two = (uint16_t)(wd[k >> 1] >> (16 * (k & 1)));
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(two));
    float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&h));
    __nv_bfloat162 const b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    o[k] = *reinterpret_cast<uint32_t const *>(&b);
  }
  reinterpret_cast<uint4 *>(dst)[0] = make_uint4(o[0], o[1], o[2], o[3]);
  reinterpret_cast<uint4 *>(dst)[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

#ifdef DSV41_SA_V4_SWAPAB_TILE
// Eight 64-channel bands, each with 128 BF16 rows and a 128-B swizzle.
constexpr int SA_TILE_K = (SA_OFF_K + 1023) & ~1023;
constexpr int SA_TILE_Q = (SA_OFF_O + 1023) & ~1023;
static_assert(SA_TILE_K + 128 * 512 * 2 <= SA_OFF_P);
static_assert(SA_TILE_Q + 16 * 512 * 2 <= SA_OFF_I);

__device__ __forceinline__ uint32_t sa_v4_tile_offset(int rows, int row, int c) {
  return (c / 64 * rows + row) * 128 + (((c % 64 / 8) ^ (row & 7)) * 16);
}

__device__ __forceinline__ void sa_v4_load16(unsigned char const *, int, int,
                                            __nv_bfloat16 *);

__device__ __forceinline__ void sa_v4_swapab_tile(
    unsigned char const *cache, int const *rows, bool window,
    __nv_bfloat16 const *qs, float *ss, char *sm, uint32_t tb,
    float scale, int lo, int hi) {
  int const tid = threadIdx.x;
  char *const kbuf = sm + SA_TILE_K;
  char *const qbuf = sm + SA_TILE_Q;
  uint32_t const mb = su32(sm + SA_OFF_B);
  if (tid == 0) {
    mbar_init(mb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#ifndef SA_TIME_NOLOAD
// (13.ar.211+) SA_TIME_NOPV: skip swapab_pv MMA (diagnostic; dump non-exact)
#ifndef SA_TIME_NOPV
#define SA_TIME_NOPV 0
#endif
#ifndef SA_TIME_NOMERGE
#define SA_TIME_NOMERGE 0
#endif
#ifndef SA_TIME_NOQK
#define SA_TIME_NOQK 0
#endif
  for (int i = tid; i < 128 * 32; i += 256) {
    int const row = i / 32, c = (i % 32) * 16;
    int const id = row >= lo && row < hi ? rows[window ? 127 - row : row] : -1;
    alignas(16) __nv_bfloat16 v[16];
    sa_v4_load16(cache, id, c / 16, v);
    *reinterpret_cast<uint4 *>(kbuf + sa_v4_tile_offset(128, row, c)) =
        *reinterpret_cast<uint4 const *>(v);
    *reinterpret_cast<uint4 *>(kbuf + sa_v4_tile_offset(128, row, c + 8)) =
        *reinterpret_cast<uint4 const *>(v + 8);
  }
#endif
  for (int i = tid; i < 16 * 64; i += 256) {
    int const row = i / 64, c = (i % 64) * 8;
    *reinterpret_cast<uint4 *>(qbuf + sa_v4_tile_offset(16, row, c)) = row < 8
        ? *reinterpret_cast<uint4 const *>(qs + row * SA_QLD + c)
        : make_uint4(0, 0, 0, 0);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    constexpr uint32_t desc = (idesc_bf16(128) & ~(0x3fu << 17)) | (2u << 17);
#pragma unroll 8
    for (int band = 0; band < 8; ++band) {
      uint64_t const a = mkdesc(su32(kbuf) + band * 128 * 128);
      uint64_t const b = mkdesc(su32(qbuf) + band * 16 * 128);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t const accum = band != 0 || k != 0;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                     :: "r"(tb), "l"(a + 2 * k), "l"(b + 2 * k),
                        "r"(desc), "r"(accum) : "memory");
      }
    }
    tc_commit(mb);
    mbar_wait(mb, 0);
    fence_before();
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(mb) : "memory");
  }
  __syncthreads();
  if (tid < 128) {
    float v[16];
    fence_after();
    tmem_ld_cols<16>(tb + (uint32_t(tid & 96) << 16), v);
    bool const valid = tid >= lo && tid < hi && rows[window ? 127 - tid : tid] >= 0;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      ss[h * SA_SLD + tid] = valid && h < 8 ? v[h] * scale : __uint_as_float(0xff800000u);
    }
  }
}
#ifdef DSV41_SA_V4_SWAPAB_PV
// P is staged as [block][hi/lo][head][key], with each [16,64]
// operand K-major and 128-B swizzled. V reads the same KV tile as QK,
// with the A operand in MN-major orientation.
constexpr int SA_PV_PLANE = 16 * 128;
template <bool TILE_SOFTMAX>
__device__ __forceinline__ void sa_v4_swapab_pv(char *sm, uint32_t tb) {
  int const tid = threadIdx.x;
  uint32_t const mb = su32(sm + SA_OFF_B);
  if (tid == 0) {
    mbar_init(mb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    constexpr uint32_t desc = 0x8058490u; // M128, N16, BF16, A MN-major
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
#pragma unroll
      for (int residual = 0; residual < 2; ++residual) {
        uint64_t const pb = mkdesc(su32(sm + SA_TILE_Q) + (blk * 2 + residual) * SA_PV_PLANE);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          uint32_t const vb = su32(sm + SA_TILE_K) + d * (2 * 128 * 128) + blk * (64 * 128);
          // MN-major descriptor: leading dimension crosses the 64-channel bands.
          uint64_t const a = mkdesc(vb) | (denc(128 * 128) << 16);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t const accum = (TILE_SOFTMAX && blk != 0) || residual != 0 || k != 0;
            uint32_t const dest = tb + (TILE_SOFTMAX ? 0 : blk * 64) + d * 16;
            asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                         :: "r"(dest), "l"(a + 128 * k),
                            "l"(pb + 2 * k), "r"(desc), "r"(accum) : "memory");
          }
        }
      }
    }
    tc_commit(mb);
    mbar_wait(mb, 0);
    fence_before();
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(mb) : "memory");
  }
  __syncthreads();
}
#endif
#endif

#ifdef DSV41_SA_V4_SWAPAB_QK
// One Mega-oriented QK tile: KV [128,512] @ Q^t [512,8]. Stage each
// 64-channel band in 128-B swizzled shared memory, then unpack the [128,8]
// TMEM result into the existing softmax scratch. The caller applies key masks.
__device__ __forceinline__ void sa_v4_swapab_qk(
    __nv_bfloat16 const *ks, __nv_bfloat16 const *qs, float *ss,
    char *sm, uint32_t tb, float scale, int valid_lo, int valid_hi,
    int const *ids) {
  int const tid = threadIdx.x;
  char *const tile = sm + ((SA_OFF_O + 1023) & ~1023);
  static_assert(((SA_OFF_O + 1023) & ~1023) + (128 + 8) * 128 <= SA_OFF_I);
  constexpr int K_BYTES = 128 * 128;
  uint32_t const mb = su32(sm + SA_OFF_B);
  if (tid == 0) {
    mbar_init(mb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // N=8 instead of Mirage GEMM's configured token tile width TW.
  constexpr uint32_t desc = (idesc_bf16(128) & ~(0x3fu << 17)) | (1u << 17);
#pragma unroll 1
  for (int band = 0; band < 8; ++band) {
    // Fill both operands using vectors that correspond to one swizzle atom.
    for (int i = tid; i < (128 + 8) * 8; i += 256) {
      int const row = i / 8, chunk = i % 8;
      auto const *src = row < 128 ? ks + row * SA_QLD : qs + (row - 128) * SA_QLD;
      auto *dst = tile + row * 128 + (chunk ^ (row & 7)) * 16;
      bool const load = row >= 128 ||
          (row >= valid_lo && row < valid_hi && (!ids || ids[row] >= 0));
      *reinterpret_cast<uint4 *>(dst) = load
          ? *reinterpret_cast<uint4 const *>(src + band * 64 + chunk * 8)
          : make_uint4(0, 0, 0, 0);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      uint64_t const a = mkdesc(su32(tile)), b = mkdesc(su32(tile) + K_BYTES);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t const accum = band != 0 || k != 0;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                     :: "r"(tb), "l"(a + 2 * k), "l"(b + 2 * k),
                        "r"(desc), "r"(accum) : "memory");
      }
      tc_commit(mb);
      mbar_wait(mb, band & 1);
      if (band == 7) fence_before();
    }
    __syncthreads();
  }
  if (tid < 128) {
    float v[8];
    fence_after();
    tmem_ld8(tb + (uint32_t(tid & 96) << 16), v);
    bool const valid = tid >= valid_lo && tid < valid_hi && (!ids || ids[tid] >= 0);
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      ss[h * SA_SLD + tid] = valid && h < 8 ? v[h & 7] * scale : __uint_as_float(0xff800000u);
    }
  }
  if (tid == 0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(mb) : "memory");
  }
}
#endif

#ifndef SA_Q32
// (ar717 Q32, default off; -DSA_Q32=1 / DSV41_STATIC_SA_Q32=1) sa_q_parts
// thread remap: 8 contiguous columns in one head per thread, one 32-B relaxed
// load per K part (same bytes as two adjacent 16-B loads; same validf4 halves
// test) and one 16-B store (vs two 16-B loads + two 8-B stores). For HL*D ==
// 256*8 (all 4-head tasks at D=512); same part order, bf16 rounding, RoPE
// pairs and qs bytes; re-arms the same 16-B chunks.
#define SA_Q32 0
#endif
#if SA_Q32
__device__ __forceinline__ void sa_ld32_poll(float const *p, float4 &a,
                                             float4 &b) {
  unsigned long long r0, r1, r2, r3;
  asm volatile("ld.relaxed.gpu.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3)
               : "l"(p));
  a = make_float4(__uint_as_float((uint32_t)r0),
                  __uint_as_float((uint32_t)(r0 >> 32)),
                  __uint_as_float((uint32_t)r1),
                  __uint_as_float((uint32_t)(r1 >> 32)));
  b = make_float4(__uint_as_float((uint32_t)r2),
                  __uint_as_float((uint32_t)(r2 >> 32)),
                  __uint_as_float((uint32_t)r3),
                  __uint_as_float((uint32_t)(r3 >> 32)));
}
#endif

// q for this task's 16 heads, from wq_b's QP K
// parts in slots: polled (all loads in flight), added in part order -> bf16
// (wq_b's output) -> RoPE of each head's last RD columns at position p (re =
// fma(a, c, -bd), im = fma(b, c, ad)) -> bf16 -> qs. Thread: float4 i = tid +
// 256 k (k < 8) of the 16 x 512 values: head i / 128, columns 4 (i % 128) ..
// + 3. real = false (the dry pass): one round of loads, zeros stored. RA: this
// task re-arms what it read (REARM); false: the node's split tasks all read
// them, and each re-arms its share after the exchange (sa_split)
template <int H, int D, int RD, int QP, bool RA = true>
__device__ __forceinline__ void sa_q_parts(float const *part,
                                           float const *freqs,
                                           __nv_bfloat16 *qs,
                                           int t,
                                           int g,
                                           int p,
                                           bool real) {
  constexpr size_t N = (size_t)H * D;
  constexpr int HL = SA_HL<H>; // this task's heads (the tile has SA_HPT rows)
  float const *src = part + (size_t)t * N + (size_t)g * HL * D;
#if SA_Q32
  static_assert(D % 8 == 0 && RD % 8 == 0, "sparse_attn (Q32): 8-float aligned q rows/freqs");
#if defined(DSV41_SA_QPOLL_DEBUG)
  constexpr bool SA_Q32_OK = false; // the debug poll prints the old mapping
#else
  constexpr bool SA_Q32_OK = (HL * D == 256 * 8);
#endif
  if constexpr (SA_Q32_OK) {
    int const h_local = threadIdx.x >> 6; // 0..HL-1
    int const c8 = 8 * (threadIdx.x & 63); // 0..D-8
    float const *const my = src + (size_t)h_local * D + c8;
    float4 va[QP], vb[QP];
    bool ok[QP];
#pragma unroll
    for (int pp = 0; pp < QP; pp++) {
      ok[pp] = false;
    }
    bool all;
    do {
      all = true;
#pragma unroll
      for (int pp = 0; pp < QP; pp++) {
        if (!ok[pp]) {
          sa_ld32_poll(my + (size_t)pp * T * N, va[pp], vb[pp]);
        }
      }
#pragma unroll
      for (int pp = 0; pp < QP; pp++) {
        if (!ok[pp]) {
          ok[pp] = validf4(va[pp]) && validf4(vb[pp]);
        }
        all = all && ok[pp];
      }
      if (!all && real) {
        poll_pause(STATIC_POLL_NS);
      }
    } while (!all && real);
    float x[8] = {va[0].x, va[0].y, va[0].z, va[0].w,
                  vb[0].x, vb[0].y, vb[0].z, vb[0].w};
#pragma unroll
    for (int pp = 1; pp < QP; pp++) { // in part order
      x[0] += va[pp].x;
      x[1] += va[pp].y;
      x[2] += va[pp].z;
      x[3] += va[pp].w;
      x[4] += vb[pp].x;
      x[5] += vb[pp].y;
      x[6] += vb[pp].z;
      x[7] += vb[pp].w;
    }
#if SASS5_BF16_PACKROUND
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      s5_bf16r2(x[e], x[e + 1], x[e], x[e + 1]); // wq_b's output
    }
#else
#pragma unroll
    for (int e = 0; e < 8; e++) {
      x[e] = bf16r(x[e]); // wq_b's output
    }
#endif
    if (c8 >= D - RD) { // 4 RoPE pairs: (c8,c8+1) .. (c8+6,c8+7)
      float4 const *const fp = reinterpret_cast<float4 const *>(
          freqs + ((size_t)p * (RD / 2) + (c8 - (D - RD)) / 2) * 2);
      float4 const f0 = fp[0], f1 = fp[1];
      float const cr[4] = {f0.x, f0.z, f1.x, f1.z};
      float const ci[4] = {f0.y, f0.w, f1.y, f1.w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        float const a = x[2 * k], b = x[2 * k + 1];
        x[2 * k] = __fmaf_rn(a, cr[k], -__fmul_rn(b, ci[k]));
        x[2 * k + 1] = __fmaf_rn(b, cr[k], __fmul_rn(a, ci[k]));
      }
    }
    __nv_bfloat162 const h0 = __floats2bfloat162_rn(real ? x[0] : 0.f, real ? x[1] : 0.f),
                         h1 = __floats2bfloat162_rn(real ? x[2] : 0.f, real ? x[3] : 0.f),
                         h2 = __floats2bfloat162_rn(real ? x[4] : 0.f, real ? x[5] : 0.f),
                         h3 = __floats2bfloat162_rn(real ? x[6] : 0.f, real ? x[7] : 0.f);
    *reinterpret_cast<uint4 *>(qs + h_local * SA_QLD + c8) =
        make_uint4(*reinterpret_cast<uint32_t const *>(&h0),
                   *reinterpret_cast<uint32_t const *>(&h1),
                   *reinterpret_cast<uint32_t const *>(&h2),
                   *reinterpret_cast<uint32_t const *>(&h3));
    if constexpr (REARM && RA) { // the one reader of these parts (config.cuh)
      if (real) {
#pragma unroll
        for (int pp = 0; pp < QP; pp++) {
          rearm16(my + (size_t)pp * T * N);
          rearm16(my + (size_t)pp * T * N + 4);
        }
      }
    }
  } else {
#endif
  // (live-k trim) only the head rows this task owns: 2 k-rows per k slot
  constexpr int KQ = (HL + 1) / 2;
  float4 v[QP][KQ];
  bool ok[QP];
#pragma unroll
  for (int pp = 0; pp < QP; pp++) {
    ok[pp] = false;
  }
  bool all;
#ifdef DSV41_SA_QPOLL_DEBUG
  int spin = 0;
#endif
  do {
    all = true;
#pragma unroll
    for (int pp = 0; pp < QP; pp++) {
      if (!ok[pp]) {
#pragma unroll
        for (int k = 0; k < KQ; k++) {
          int const i = threadIdx.x + 256 * k; // (head i >> 7, columns 4 (i & 127))
          if ((i >> 7) < HL) {
            v[pp][k] = ldf4_poll(src + (size_t)pp * T * N + 4 * i);
          } else { // a tile row past this task's heads: not read (it is the next token's q), 0 here
            v[pp][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
      }
    }
#pragma unroll
    for (int pp = 0; pp < QP; pp++) {
      if (!ok[pp]) {
        bool o = true;
#pragma unroll
        for (int k = 0; k < KQ; k++) {
          o = o && validf4(v[pp][k]);
        }
        ok[pp] = o;
      }
      all = all && ok[pp];
    }
    if (!all && real) {
      poll_pause(STATIC_POLL_NS);
    }
#ifdef DSV41_SA_QPOLL_DEBUG
    // A bounded wait: a task that polls for ever says what it polled (the bytes there) and then leaves, so
    // the kernel ends and the printf reaches the host. Off unless DSV41_STATIC_FLAGS=-DDSV41_SA_QPOLL_DEBUG.
    if (++spin == 20000000) {
      if (threadIdx.x < 8) {            // the pollers that never saw q written: which columns, which bytes
        int bad = -1;
#pragma unroll
        for (int k = 0; k < KQ; k++) {
          if (bad < 0 && !validf4(v[0][k])) bad = k;
        }
        int const ii = threadIdx.x + 256 * (bad < 0 ? 0 : bad);
        uint32_t const *w4 = reinterpret_cast<uint32_t const *>(src + 4 * ii);
        printf("[sa_q] t %d g %d bad %d i %d: %08x %08x %08x %08x base %08x\n", t, g, bad, ii,
               w4[0], w4[1], w4[2], w4[3],
               (unsigned)((unsigned long long)(uintptr_t)part & 0xFFFFFFFFu));
      }
      break;
    }
#endif
  } while (!all && real);
#pragma unroll
  for (int k = 0; k < KQ; k++) {
    int const i = threadIdx.x + 256 * k, r = i >> 7, c = 4 * (i & 127);
    float x[4] = {v[0][k].x, v[0][k].y, v[0][k].z, v[0][k].w};
#pragma unroll
    for (int pp = 1; pp < QP; pp++) { // in part order
      x[0] += v[pp][k].x;
      x[1] += v[pp][k].y;
      x[2] += v[pp][k].z;
      x[3] += v[pp][k].w;
    }
#if SASS5_BF16_PACKROUND
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      s5_bf16r2(x[e], x[e + 1], x[e], x[e + 1]); // wq_b's output
    }
#else
#pragma unroll
    for (int e = 0; e < 4; e++) {
      x[e] = bf16r(x[e]); // wq_b's output
    }
#endif
    if (c >= D - RD) { // 2 RoPE pairs: (c, c + 1), (c + 2, c + 3)
      float4 const f = *reinterpret_cast<float4 const *>(
          freqs + ((size_t)p * (RD / 2) + (c - (D - RD)) / 2) * 2);
      float const a0 = x[0], b0 = x[1], a1 = x[2], b1 = x[3];
      x[0] = __fmaf_rn(a0, f.x, -__fmul_rn(b0, f.y));
      x[1] = __fmaf_rn(b0, f.x, __fmul_rn(a0, f.y));
      x[2] = __fmaf_rn(a1, f.z, -__fmul_rn(b1, f.w));
      x[3] = __fmaf_rn(b1, f.z, __fmul_rn(a1, f.w));
    }
    __nv_bfloat162 const h0 = __floats2bfloat162_rn(real ? x[0] : 0.f,
                                                    real ? x[1] : 0.f),
                         h1 = __floats2bfloat162_rn(real ? x[2] : 0.f,
                                                    real ? x[3] : 0.f);
    *reinterpret_cast<uint2 *>(qs + r * SA_QLD + c) =
        make_uint2(*reinterpret_cast<uint32_t const *>(&h0),
                   *reinterpret_cast<uint32_t const *>(&h1));
    if constexpr (REARM && RA) { // the one reader of these parts (config.cuh)
      if (real) {
#pragma unroll
        for (int pp = 0; pp < QP; pp++) {
          rearm16(src + (size_t)pp * T * N + 4 * (threadIdx.x + 256 * k));
        }
      }
    }
  }
#if SA_Q32
  }
#endif
}

// timing build: the task's 2 stage stamps at step boundaries SA_STAMP0 and
// SA_STAMP1 (thread 0, after the barrier ending the step): 0 K rows of earlier
// launches dequantized, 1 inputs ready (the waits), 2 the new row and q in
// shared memory, 3 S, 4 softmax, 5 O staged as o_q, 6 o_q stored, 7 the dry
// pass's end, 8 P V done (thread 0's warp), 9 the tail done (thread 0), 11 /
// 12 / 13 / 15 / 14 pair 1's S / softmax / P V / staging waited / next K
// dequantized, 10
// q from wq_b's parts done (thread 0, the real pass) (2..5, 8, 9: the real
// pass); split: 16 the partial and sums stored, 18 the group's sums and shares
// polled; a Full layer's compressed pair: 19 its list and new row
// counted, 20 its rows staged
#ifndef SA_STAMP0
#define SA_STAMP0 1
#endif
#ifndef SA_STAMP1
#define SA_STAMP1 5
#endif
// measurement only: SA_EXTRA_DRY more dry passes before the usual one (passes
// -SA_EXTRA_DRY .. 0); the dry pass's marks (30, 33, 34, 38, 7) are stamped in
// dry pass SA_DRY_PASS (0 = the last one)
#ifndef SA_EXTRA_DRY
#define SA_EXTRA_DRY 0
#endif
// (13.ar.46) measurement only: switch off the two L2 prefetches of the KV rows, to price what they are worth.
// SA_NO_PF_WIN is the window's W rows before the rounds wait on them, SA_NO_PF_CK the compressed rows in load_ids.
#ifndef SA_NO_PF_WIN
#define SA_NO_PF_WIN 0
#endif
#ifndef SA_NO_PF_CK
#define SA_NO_PF_CK 0
#endif
#ifndef SA_DRY_PASS
#define SA_DRY_PASS 0
#endif
// (13.ar.90) SA_V4_PIPE: the V4 reader's rows' loads batched, 4 in flight, instead of one row at a time.
// sa_v4_load16 is a dependent global load per row and the loops around it carried #pragma unroll 1, so a warp's 16
// rows cost 16 round trips: 10.35 us of a compressed pair's task (SA_MARK(47) -> SA_MARK(0)) against 1.86 for
// everything before it. Batching takes that to 7.31 us and takes sparse_attn off the critical path on 40/40 layers --
// where hc_post_combine then ends 2.1 us later, which is the whole of what it can buy. At the step it measured 20 us
// worse on p10 (2322.4/2326.5 against 2301.9/2303.8, paired 0 1 1 0) for 4 rows of registers, so it is off. It is the
// prerequisite for shortening hc_post_combine first: then this is a 3 us a layer saving already verified bit-exact.
#ifndef SA_V4_PIPE
#define SA_V4_PIPE 0
#endif
#define SA_DMARK(p)                                                            \
  if (pass == SA_DRY_PASS) {                                                   \
    SA_MARK(p)                                                                 \
  }
#define SA_MARK(p)                                                             \
  if (threadIdx.x == 0) {                                                      \
    if ((p) == SA_STAMP0) {                                                    \
      STAGE_STAMP_AT(0)                                                        \
    }                                                                          \
    if ((p) == SA_STAMP1) {                                                    \
      STAGE_STAMP_AT(1)                                                        \
    }                                                                          \
  SA_WS(p) \
  }
// (wait-split) every mark of this file, by number, into the task's wait-split slots (thread 0): 0..19 as
// themselves, the marks 21 / 22 / 23 (this pair's S / softmax / P V done, any split) as 24 / 25 / 26, 47 / 48
// (a compressed pair staged / dequantized) as 27 / 28, the dry pass's 30 / 31 / 32 as 29 / 30 / 31
#ifdef WS_ON
#define SA_WS_SLOT(p)                                                             \
  ((p) <= 19 ? (p) : (p) == 21 ? 24 : (p) == 22 ? 25 : (p) == 23 ? 26 : (p) == 47 ? 27 \
                                      : (p) == 48 ? 28 : (p) == 30 ? 29 : (p) == 31 ? 30 : (p) == 32 ? 31 : -1)
#define SA_WS(p) WS_PAT(stamp ? stamp + 2 : nullptr, SA_WS_SLOT(p), SA_WS_SLOT(p) >= 0)
#else
#define SA_WS(p)
#endif

#if DSV41_SA_TAIL_WARM
// (DSV41_SA_TAIL_WARM) the split path's tail as ONE copy of its code, outside the task's inlined body: the partial and
// sums stores, the poll of the group's sums and shares, the official's chain over the partials and the quantized merge of
// this task's share. The real pass calls it with its block sums. The prologue calls it once more, before the kv wait, with
// real = false on zero stand-ins: one round of the poll's loads (values never used), no store -- and the instructions,
// which the real pass would otherwise fetch cold once the group's partials are all in (a stamp run with the whole dry
// pass on, so that the real pass's tail is warm: poll 3.8 -> 1.8 us, merge + quant 2.75 -> 0.8 us; the whole dry pass
// itself costs 13 us on the chain, which is why it is off). The prologue's time there is otherwise a wait.
template <int D, int NS, int HL, bool BF16O, bool V4>
struct SaTailCtx {
  char *sm;
  float *part, *mlb;
  unsigned char *out;
  float const *sink;
  int t, g, s;
  unsigned long long *stamp;
};
#if DSV41_SA_TAIL_FAC_OVERLAP && SA_TAIL_COMPACT
// (D3) the fac-overlap tail's compile-time precondition: the compact merge uses 16 * nb threads
// (4-lane quads; nb <= (NB + NS - 1) / NS), so requiring 16 * max_nb <= 64 leaves warp 2 (threads
// 64..95) wholly free for the HL <= 8 per-head fac threads (lanes 0..HL-1). (If an 8-lane merge
// is ever composed with this, 32 * nb <= 128 for the same max_nb <= 4 bound: use warp 4.)
constexpr int sa_tail_fac_warp = 2;
template <int D, int NS, int HL, bool TC>
constexpr bool sa_tail_fac_ovl_v =
    TC && HL <= 8 && 16 * ((HL * D / 128 + NS - 1) / NS) <= 32 * sa_tail_fac_warp;
#else
template <int D, int NS, int HL, bool TC>
constexpr bool sa_tail_fac_ovl_v = false;
#endif
template <int H, int D, int NS, int HL, bool BF16O, bool V4
#if SA_TAIL_COMPACT
          , bool TC
#endif
          , bool DIRECT_PO = false
          , bool FAC_OVL = false
>
__device__ __noinline__ void sa_tail_split(SaTailCtx<D, NS, HL, BF16O, V4> &cx, bool real, float bs0, float bs1) {
  constexpr int G = H / HL;
#if SA_TAIL_COMPACT
  constexpr int NB = TC ? HL * D / 128 : SA_HPT * D / 128;
  constexpr int PART_ROWS = TC ? HL : SA_HPT;
#else
  constexpr int NB = SA_HPT * D / 128, PART_ROWS = SA_HPT;
#endif
  constexpr bool OVL = FAC_OVL;
#if DSV41_SA_SPARSE32
  static_assert(D % 8 == 0 && (PART_ROWS * D) % 8 == 0,
                "sparse_attn (DSV41_SA_SPARSE32): 32-B share partial polls need 8-float-aligned rows and strides");
#endif
#if SA_TAIL_COMPACT
  static_assert(!OVL || (TC && sa_tail_fac_ovl_v<D, NS, HL, TC>),
                "sparse_attn (D3): fac-overlap needs the compact tail and a free warp 2");
#else
  static_assert(!OVL, "sparse_attn (D3): fac-overlap needs SA_TAIL_COMPACT");
#endif
  constexpr size_t N = (size_t)H * D;
  constexpr int RD = 64; // the task's (static_asserted)
  int const tid = threadIdx.x;
  unsigned long long *const stamp = cx.stamp;
  char *const sm = cx.sm;
  float *const os = reinterpret_cast<float *>(sm + SA_OFF_O);
  float *const rs = reinterpret_cast<float *>(sm + SA_OFF_R);
  float2 const *const fs = reinterpret_cast<float2 const *>(sm + SA_OFF_F);
  unsigned char *const es = reinterpret_cast<unsigned char *>(sm + SA_OFF_E);
  float const snk = cx.sink[cx.g * HL + (tid >> 4 < HL ? tid >> 4 : HL - 1)];
  float *const pml = cx.mlb + (size_t)(cx.t * G + cx.g) * NS * SA_HPT * 4;
  constexpr bool LOCAL_SOFTMAX = false; // this is the default split tail (the task excludes the others)
    int const q4 = tid & 3;
    auto quant8 = [&](int r, int gi, float(&x)[8], float den, bool st) {
      int const c = 32 * gi + 8 * q4;
#if SASS5_BF16_PACKROUND
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        float r0, r1;
        s5_bf16r2(__fdiv_rn(x[e], den), __fdiv_rn(x[e + 1], den), r0, r1);
        x[e] = r0;
        x[e + 1] = r1;
      }
#else
#pragma unroll
      for (int e = 0; e < 8; e++) {
        x[e] = bf16r(__fdiv_rn(x[e], den));
      }
#endif
      if (c >= D - RD
#if defined(DSV41_WOA_INVERSE_ROPE) && !defined(DSV41_WOA_LEGACY_O_ROUND)
          && !(V4 && BF16O && H == 8)
#endif
      ) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          float2 const f = fs[(c + e - (D - RD)) / 2]; // (cos, sin)
          float const cr = f.x, ci = -f.y;             // conj(freqs_cis)
          float const a = x[e], b = x[e + 1];
#if SASS5_BF16_PACKROUND
          s5_bf16r2(__fmaf_rn(a, cr, -__fmul_rn(b, ci)),
                    __fmaf_rn(b, cr, __fmul_rn(a, ci)), x[e], x[e + 1]);
#else
          x[e] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
          x[e + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
#endif
        }
      }
      if constexpr (BF16O) {
#ifdef DSV41_WOA_LEGACY_O_ROUND
        if constexpr (V4 && H == 8) {
          // Reproduce the legacy activation rounding while retaining the BF16 slot ABI.
          float amax = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(x[e]));
#if SA_TAIL_COMPACT
          amax = fmaxf(amax, __shfl_xor_sync(TC ? (0xFu << (tid & 28)) : 0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(TC ? (0xFu << (tid & 28)) : 0xffffffffu, amax, 2));
#else
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
#endif
          int const ex = xq_exponent(amax);
          float const scale = __uint_as_float(uint32_t(127 + ex) << 23);
#pragma unroll
          for (int j = 0; j < 8; j += 4) {
            uint32_t const q = xq_pack4(x + j, ex);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              auto const h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q >> (8 * e)), __NV_E4M3);
              x[j + e] = __half2float(__half(h)) * scale;
            }
          }
        }
#endif
        // the bf16 output: o = O / denominator, the inverse RoPE, written as bf16 -- SGLang's wo_a takes o in bf16
        // (wo_a_fp8_gemm_enabled: a checkpoint whose scale layout is not 128 x 128 dequantizes wo_a to bf16 at load, so
        // no act_quant of o happens there). The values are the same as the quantized path's input, bit for bit.
#ifdef DSV41_SA_NANDBG
        if (real && st && tid < 4) {   // the store's own gate, said out loud: why o_q stays 0xFF is one of these
          // sink[0] is the layer's fingerprint that does not move with g or tid (attn_sink differs per layer); the
          // block id says which grid position this store came from, so a short count is attributable.
          int nqn = 0;
          for (int k = 0; k < 8; k++) {
            if (!(fabsf(__bfloat162float(qs[k])) <= 3.4e38f)) nqn++;
          }
          printf("[sa_out] s0 %.6g bx %d by %d bz %d tid %d row %d c %d x0 %.6g den %.6g nqn %d\n",
                 sink[0], (int)blockIdx.x, (int)blockIdx.y, (int)blockIdx.z, (int)tid, r, c, x[0], den, nqn);
        }
#endif
        if (real && st && r < HL) { // (a tile row past this task's heads: its bytes are not this token's)
          auto p2 = [](float a, float b) {
#if SASS6_PACKROUND_EXT
            // one cvt.rn.bf16x2.f32: low half = a, high half = b (same bits
            // as the two scalar cvt.rn.bf16.f32 + byte combine)
            return hc_f2_to_bf16x2(a, b);
#else
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(a)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
#endif
          };
          *reinterpret_cast<uint4 *>(cx.out + 2 * ((size_t)cx.t * N +
                                                (size_t)(cx.g * HL + r) * D + c)) =
              make_uint4(p2(x[0], x[1]), p2(x[2], x[3]), p2(x[4], x[5]),
                         p2(x[6], x[7]));
        }
        return;
      }
      float amax = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        amax = fmaxf(amax, fabsf(x[e]));
      }
#if SA_TAIL_COMPACT
      amax = fmaxf(amax, __shfl_xor_sync(TC ? (0xFu << (tid & 28)) : 0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(TC ? (0xFu << (tid & 28)) : 0xffffffffu, amax, 2));
#else
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
#endif
      int const ex = xq_exponent(amax);
      uint2 const qb = make_uint2(xq_pack4(x, ex), xq_pack4(x + 4, ex));
      if (real && st && r < HL) { // (a tile row past this task's heads: its bytes are not this token's)
        *reinterpret_cast<uint2 *>(cx.out + (size_t)cx.t * N +
                                   (size_t)(cx.g * HL + r) * D + c) = qb;
      }
      if (q4 == 0 && st) {
        es[r * 16 + gi] = (unsigned char)(ex + 127);
      }
    };
  {
      int const b0 = cx.s * NB / NS, b1 = (cx.s + 1) * NB / NS, nb = b1 - b0;
      size_t const grp = (size_t)(cx.t * G + cx.g) * NS;
      float *const po = cx.part + grp * (PART_ROWS * D);
      float *const fac = reinterpret_cast<float *>(sm + SA_OFF_Y); // [NS][16]
      // (D2) direct: the non-owned partial blocks were published from the PV accumulators before the
      // epilogue's os barrier; there is nothing to copy or wait for here. Otherwise the old os -> po
      // copy loop and its barrier.
      if constexpr (!DIRECT_PO) {
        if (real) {
          for (int i = tid; i < PART_ROWS * D / 4; i += 256) {
            int const r = i / (D / 4), c = 4 * (i % (D / 4)),
                      b = (r * D + c) / 128;
            if (b < b0 || b >= b1) {
              *reinterpret_cast<float4 *>(po + ((size_t)cx.s * PART_ROWS + r) * D + c) =
                  *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c);
            }
          }
        }
        __syncthreads();
      }
      if constexpr (!OVL) {
        if (real) {
          if ((tid & 15) == 0) {
#if defined(SA_XFENCE) && SA_XFENCE == 2 // measurement: the sums as one atomic exchange
            atomicExch(reinterpret_cast<unsigned long long *>(
                           pml + (cx.s * SA_HPT + (tid >> 4)) * 4 + 2),
                       (unsigned long long)__float_as_uint(bs0) |
                           ((unsigned long long)__float_as_uint(bs1) << 32));
#else
            *reinterpret_cast<float2 *>(pml + (cx.s * SA_HPT + (tid >> 4)) * 4 + 2) =
                make_float2(bs0, bs1);
#endif
#if defined(SA_XFENCE) && SA_XFENCE == 3 // measurement: the storing threads' fence
            __threadfence();
#endif
          }
#if defined(SA_XFENCE) && SA_XFENCE == 1 // measurement: every thread's fence
          __threadfence();
#endif
        }
      }
      if (real) {
        SA_MARK(16)
      }
      // one polling loop for the group's sums (thread 16 rh: head rh's) and
      // the share's partials (every quad: the share's 32-column groups 4 b0 ..
      // 4 b1 - 1; the quads past them the share's first group, nothing polled
      // or stored), their loads in flight together; then per head the
      // official's chain over the pairs (-> fac, the denominator).
      // (D3) OVL: the sums were published at softmax; warp 2 (threads 64..95,
      // beyond the <= 64 merge threads) polls them and runs the fac chain while
      // the merge threads poll only the partials (the same single loop body:
      // each thread group has the other predicate all true).
      int const qq = tid >> 2, act = qq < 4 * nb, gq = 4 * b0 + (act ? qq : 0),
                r = gq >> 4, gi = gq & 15, rh = tid >> 4;
      bool const sumt = (tid & 15) == 0;
#if SA_TAIL_COMPACT
      bool const sumt_live = sumt && (!TC || rh < HL);
#else
      bool const sumt_live = sumt;
#endif
      bool const facw = OVL && tid >= 32 * sa_tail_fac_warp &&
                        tid < 32 * (sa_tail_fac_warp + 1);
      bool const sum_head = OVL ? (facw && (tid & 31) < HL) : sumt_live;
      int const srh = OVL ? (tid & 31) : rh;
      (void)sumt_live;
      (void)facw;
#ifdef I1C_SA
      // (I1C_SA + DSV41_SA_TAIL_WARM) the other splits' values loaded one split at a time into the
      // shared K-area staging, the sums held in sv; the dry pass skips the polls and staging.
      static_assert(NS * 2 * 256 * 16 <= 128 * SA_QLD * 2,
                    "sparse_attn (I1C_SA): the staged shares fit K's area");
      float4 *const stg = reinterpret_cast<float4 *>(sm + SA_OFF_K) + tid;
      float4 sv[NS];
      {
        float const *const src = po + 32 * gq + 8 * q4;
        bool ok[NS], oks[NS];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          ok[s2] = !act || s2 == cx.s;
          oks[s2] = !sum_head;
          sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
        }
        bool all;
        do {
          if (real) {
#pragma unroll
            for (int s2 = 0; s2 < NS; s2++) {
              if (!oks[s2]) {
                sv[s2] = ldf4_poll(pml + (s2 * SA_HPT + srh) * 4);
              }
            }
            all = true;
#pragma unroll
            for (int s2 = 0; s2 < NS; s2++) {
              if (!ok[s2]) {
                float4 a0, a1;
#if DSV41_SA_SPARSE32
                sa_ld32_poll(src + (size_t)s2 * PART_ROWS * D, a0, a1);
#else
                a0 = ldf4_poll(src + (size_t)s2 * PART_ROWS * D);
                a1 = ldf4_poll(src + (size_t)s2 * PART_ROWS * D + 4);
#endif
                if (validf4(a0) && validf4(a1)) {
                  stg[(2 * s2) * 256] = a0;
                  stg[(2 * s2 + 1) * 256] = a1;
                  ok[s2] = true;
                }
              }
              if (!oks[s2]) {
                oks[s2] = validf4(sv[s2]);
              }
              all = all && ok[s2] && oks[s2];
            }
          } else {
            all = true;
          }
        } while (real && !all);
        if (!real) { // the dry pass's stand-ins (0 maxima, unit sums)
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
          }
        }
      }
#else
      float4 v[NS][2], sv[NS];
      {
        float const *const src = po + 32 * gq + 8 * q4; // + s2 16 D
        float const *const own = os + r * SA_OSLD + 32 * gi + 8 * q4;
        bool ok[NS], oks[NS];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          ok[s2] = !act || s2 == cx.s; // (the dry run loads once: its loop ends after the first round)
          oks[s2] = !sum_head;
          v[s2][0] = *reinterpret_cast<float4 const *>(own);
          v[s2][1] = *reinterpret_cast<float4 const *>(own + 4);
          sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
        }
        bool all;
        do {
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!oks[s2]) {
              sv[s2] = ldf4_poll(pml + (s2 * SA_HPT + srh) * 4);
            }
            if (!ok[s2]) {
#if DSV41_SA_SPARSE32
              sa_ld32_poll(src + (size_t)s2 * PART_ROWS * D, v[s2][0], v[s2][1]);
#else
              v[s2][0] = ldf4_poll(src + (size_t)s2 * PART_ROWS * D);
              v[s2][1] = ldf4_poll(src + (size_t)s2 * PART_ROWS * D + 4);
#endif
            }
          }
          all = true;
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!oks[s2]) {
              oks[s2] = validf4(sv[s2]);
            }
            if (!ok[s2]) {
              ok[s2] = validf4(v[s2][0]) && validf4(v[s2][1]);
            }
            all = all && ok[s2] && oks[s2];
          }
        } while (real && !all);
        if (!real) { // the dry pass's stand-ins (0 maxima, unit sums)
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
          }
        }
      }
#endif
      if (sum_head) {
        float const snk_f = OVL ? cx.sink[cx.g * HL + srh] : snk;
        float m = -1.0e30f, sum = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          if constexpr (LOCAL_SOFTMAX) {
            float const local1 = fmaxf(-1.0e30f, sv[s2].x);
            float const local2 = fmaxf(local1, sv[s2].y);
            float const next = fmaxf(m, local2);
            float const old_scale = expf(__fsub_rn(m, next));
            float const new_scale = expf(__fsub_rn(local2, next));
            float const local_sum = __fmaf_rn(sv[s2].z, expf(__fsub_rn(local1, local2)), sv[s2].w);
            sum = __fmaf_rn(sum, old_scale, __fmul_rn(local_sum, new_scale));
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + srh) * 2) =
                make_float2(old_scale, new_scale);
            m = next;
          } else {
            float const m1 = fmaxf(m, sv[s2].x), m2 = fmaxf(m1, sv[s2].y);
            float const sc0 = expf(__fsub_rn(m, m1)), sc1 = expf(__fsub_rn(m1, m2));
            sum = __fmaf_rn(__fmaf_rn(sum, sc0, sv[s2].z), sc1, sv[s2].w);
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + srh) * 2) =
                make_float2(sc0, sc1);
            m = m2;
          }
        }
        rs[4 * srh + 3] = __fadd_rn(sum, expf(__fsub_rn(snk_f, m)));
      }
      __syncthreads(); // fac, the denominators
      if (real) {
        SA_MARK(18)
      }
      // O = pair 0's, then O = O sc0 sc1 + pair s2's (pair 0's: the
      // official's bits)
      {
#if SA_TAIL_COMPACT
        if (!TC || act) {
#endif
#ifdef I1C_SA
        float x[8];
        float const *const own = os + r * SA_OSLD + 32 * gi + 8 * q4;
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          float2 const f =
              *reinterpret_cast<float2 const *>(fac + (s2 * SA_HPT + r) * 2);
          bool const staged = real && act && s2 != cx.s;
          float4 const v0 = staged ? stg[(2 * s2) * 256]
                                   : *reinterpret_cast<float4 const *>(own);
          float4 const v1 = staged ? stg[(2 * s2 + 1) * 256]
                                   : *reinterpret_cast<float4 const *>(own + 4);
          float const y[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
          for (int e = 0; e < 8; e++) {
            x[e] = s2 == 0
                       ? y[e]
                       : (LOCAL_SOFTMAX
                              ? __fadd_rn(__fmul_rn(x[e], f.x), __fmul_rn(y[e], f.y))
                              : __fadd_rn(__fmul_rn(__fmul_rn(x[e], f.x), f.y), y[e]));
          }
        }
        quant8(r, gi, x, rs[4 * r + 3], real && act);
#else
        float x[8];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          float2 const f =
              *reinterpret_cast<float2 const *>(fac + (s2 * SA_HPT + r) * 2);
          float const y[8] = {v[s2][0].x,
                              v[s2][0].y,
                              v[s2][0].z,
                              v[s2][0].w,
                              v[s2][1].x,
                              v[s2][1].y,
                              v[s2][1].z,
                              v[s2][1].w};
#pragma unroll
          for (int e = 0; e < 8; e++) {
            x[e] = s2 == 0
                       ? y[e]
                       : (LOCAL_SOFTMAX
                              ? __fadd_rn(__fmul_rn(x[e], f.x), __fmul_rn(y[e], f.y))
                              : __fadd_rn(__fmul_rn(__fmul_rn(x[e], f.x), f.y), y[e]));
          }
        }
        quant8(r, gi, x, rs[4 * r + 3], real && act);
#endif
#if SA_TAIL_COMPACT
        }
#endif
      }
  }
}
#endif
// a pair's 128 compressed rows (list positions 128 pr .. + 127 of ids), raw
// bytes into the staging area: its 2304 chunks of 16 B (row c / 18, bytes
// 16 (c % 18) ..) in order, thread chunks tid + 256 k (k < 9): a warp's
// cp.async 512 contiguous bytes of 2 or 3 rows. id -1:
// zeros (src-size 0: a row of 0, the official's, with no masking in the
// dequant). Dry pass (!real): row 0 for every row
template <int KEYS = 128>
__device__ __forceinline__ void sa_stage_rows(unsigned char const *ccache,
                                              int const *ids,
                                              int pr,
                                              bool real,
                                              char *sm) {
  uint32_t const x = su32(sm + SA_OFF_X);
#pragma unroll
  for (int k = 0; k < (KEYS * 18 + 255) / 256; k++) {
#if SASS5_SA_STAGE_NODIV
    int const c = threadIdx.x + 256 * k;
    // floor(c / 18) == (c * 0xe39) >> 16 exactly for 0 <= c < 32768: KEYS*18
    // <= 2304 here. The volatile asm keeps ptxas from hoisting the nine
    // divisions out of the task to the kernel prologue (where it computed them
    // for every task and spilled the results to local memory).
    static_assert((KEYS * 18 + 255) / 256 * 256 <= 32768,
                  "sa_stage_rows: /18 magic needs c < 32768");
    int row;
    asm volatile("{ .reg .u32 t; mul.lo.u32 t, %1, 3641; shr.u32 %0, t, 16; }"
                 : "=r"(row)
                 : "r"((uint32_t)c));
    int const o = 16 * (c - 18 * row);
#else
    int const c = threadIdx.x + 256 * k, row = c / 18, o = 16 * (c - 18 * row);
#endif
    if (c >= KEYS * 18) continue;
#ifdef SA_DRY_NOLOAD // the dry pass stages zeros (src-size 0): the same instructions, no global loads
    int const id = real ? ids[KEYS * pr + row] : -1;
#else
    int const id = real ? ids[KEYS * pr + row] : 0;
#endif
    unsigned char const *src = ccache + (size_t)(id >= 0 ? id : 0) * SA_CROW + o;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(x + 16 * c),
        "l"(src),
        "r"(id >= 0 ? 16 : 0)
        : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
// 4 bytes of e2m1 x2 (low nibble first) -> their 8 values x 2^-112 as 4 bf16
// x2 (exact): f16 x2 (the bytes as .b8 operands: no shifts and masks to
// pick them), then each half's bits >> 3 (f16's 5 exponent bits into bf16's
// 8: the value x 2^(15 - 127); 0 stays 0)
__device__ __forceinline__ void sa_e2m1x8_bf16(uint32_t d, uint32_t (&o)[4]) {
  uint32_t h[4];
  asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\ncvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\ncvt.rn.f16x2.e2m1x2 %3, b3;\n}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
      : "r"(d));
#pragma unroll
  for (int k = 0; k < 4; k++) {
    o[k] = ((h[k] >> 3) & 0x0FFF0FFFu) | (h[k] & 0x80008000u);
  }
}
// the staged pair's rows -> bf16 K rows in ks: warp w rows 16 w .. + 15, 4 at
// a time (their loads first: 2 warps a scheduler leave the loads' latency
// unhidden); lane l columns 8 l .. + 7 and 256 + 8 l .. + 7 (a warp's loads
// and stores contiguous: no bank conflicts). A value: e2m1 x 2^-112 (above) x
// its group's e4m3 scale x 2^112, one bf16 multiply, exact (at most 6
// significant bits). id -1: staged as zeros. Dry pass: into a scratch row. gk:
// into these rows of global memory instead (the bf16 K buffer, rows SA_QLD
// apart: sa_bf16k)
template <int KEYS = 128>
__device__ __forceinline__ void
    sa_dequant_rows(bool real, char *sm, __nv_bfloat16 *gk = nullptr) {
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  unsigned char const *const xs =
      reinterpret_cast<unsigned char const *>(sm + SA_OFF_X);
#pragma unroll 1
  for (int r0 = (KEYS / 8) * w; r0 < (KEYS / 8) * (w + 1); r0 += 4) {
    uint32_t d[4][2], sb[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      unsigned char const *const src = xs + (r0 + j) * SA_CROW;
      d[j][0] = *reinterpret_cast<uint32_t const *>(src + 4 * l);
      d[j][1] = *reinterpret_cast<uint32_t const *>(src + 128 + 4 * l);
      sb[j] = src[256 + (l >> 1)] | (uint32_t)src[272 + (l >> 1)] << 8;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t sh;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh) : "h"((uint16_t)sb[j]));
      float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&sh));
      __nv_bfloat162 const sc[2] = {__float2bfloat162_rn(f.x * 0x1p112f),
                                    __float2bfloat162_rn(f.y * 0x1p112f)};
      uint32_t ov[2][4];
#pragma unroll
      for (int c = 0; c < 2; c++) {
        sa_e2m1x8_bf16(d[j][c], ov[c]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          __nv_bfloat162 const b2 = __hmul2(
              *reinterpret_cast<__nv_bfloat162 const *>(&ov[c][k]), sc[c]);
          ov[c][k] = *reinterpret_cast<uint32_t const *>(&b2);
        }
      }
      __nv_bfloat16 *const dst =
          gk     ? gk + (r0 + j) * SA_QLD + 8 * l
          : real ? reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_K) +
                       (r0 + j) * SA_QLD + 8 * l
                 : reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_Y) + 8 * l;
      *reinterpret_cast<uint4 *>(dst) =
          make_uint4(ov[0][0], ov[0][1], ov[0][2], ov[0][3]);
      *reinterpret_cast<uint4 *>(dst + 256) =
          make_uint4(ov[1][0], ov[1][1], ov[1][2], ov[1][3]);
    }
  }
}

// V4 rows are split into two planes within each 128-token page.
__device__ __forceinline__ unsigned char const *sa_v4_data(
    unsigned char const *cache, int id) {
  return cache + (size_t)(id / 128) * (128 * 584) + (id % 128) * 576;
}

__device__ __forceinline__ void sa_v4_load16(
    unsigned char const *cache, int id, int l, __nv_bfloat16 *dst) {
  uint4 a = {}, b = {};
  if (id >= 0) {
    auto const *row = sa_v4_data(cache, id);
    if (l < 28) {
      auto const *sf = row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8;
      sa_dequant16(ld16_relaxed(row + 16 * l), sf[l / 4], dst);
      return;
    }
    auto const *rope = row + 448 + (l - 28) * 32;
    a = ld16_relaxed(rope);
    b = ld16_relaxed(rope + 16);
  }
  reinterpret_cast<uint4 *>(dst)[0] = a;
  reinterpret_cast<uint4 *>(dst)[1] = b;
}

// (13.ar.91) sa_v4_load16 split into its load (issue) and its conversion (place), so a group of rows' loads is in
// flight together instead of one round trip per row. issue leaves a = b = 0 for id < 0, which place then writes as
// the zeros sa_v4_load16 writes.
__device__ __forceinline__ void sa_v4_issue(unsigned char const *cache, int id,
                                            int l, uint4 &a, uint4 &b,
                                            uint32_t &sf) {
  a = make_uint4(0, 0, 0, 0);
  b = a;
  sf = 0;
  if (id >= 0) {
    auto const *row = sa_v4_data(cache, id);
    if (l < 28) {
      auto const *sfp = row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8;
      a = ld16_relaxed(row + 16 * l);
      sf = sfp[l / 4];
    } else {
      auto const *rope = row + 448 + (l - 28) * 32;
      a = ld16_relaxed(rope);
      b = ld16_relaxed(rope + 16);
    }
  }
}

__device__ __forceinline__ void sa_v4_place(uint4 a, uint4 b, uint32_t sf,
                                            int l, int id, __nv_bfloat16 *dst) {
  if (id >= 0 && l < 28) {
    sa_dequant16(a, (int)sf, dst);
    return;
  }
  reinterpret_cast<uint4 *>(dst)[0] = a;
  reinterpret_cast<uint4 *>(dst)[1] = b;
}

// SwapAB lane maps and merge arithmetic adapted from sgl-nvidia-mega's
// deepseek_v41/sm103/attention/src/core_lean.cu.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Licensed under the Apache License, Version 2.0:
// https://www.apache.org/licenses/LICENSE-2.0
// This material is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied.
// V4 native attention stage. Each rank produces one 64-key partial, then
// merges within its exact physical cluster. All ranks use the same sm base.
// The stage runs eight warps, the fused megakernel's CTA size; PV takes two passes to cover D (12.62.135).
// This dedicated stage's operands are Mirage's Q parts and its own cache pointers, not
// Mega's v41_new pool ABI; the in-FUSE V4 reader (sa_v4_load16 above) is the one that
// consumes the native 584-byte pages directly.
constexpr int SA_MEGA_MODE = 6;
// Eight warps: the tile the fused static megakernel launches (static_schedule's THREADS). The geometry below only
// needs the warps to divide the work; it does not need sixteen of them.
constexpr int SA_MEGA_THREADS = 256;
constexpr int SA_MEGA_KEYS = 64;
constexpr int SA_MEGA_HEADS = 8;
constexpr int SA_MEGA_DIM = 512;
constexpr int SA_MEGA_SCORE_LD = 68, SA_MEGA_PROB_LD = 72;
// Mega launch allocation on GB300/B300, including its sparse residency pad.
constexpr int SA_MEGA_WINDOW_SMEM = 90368;
constexpr int SA_MEGA_SPARSE_SMEM = 115728;

template <class PARAMS>
constexpr int sa_mega_smem() {
  return param_or0<PARAMS, 5>() > 0 ? SA_MEGA_SPARSE_SMEM : SA_MEGA_WINDOW_SMEM;
}

template <class PARAMS>
constexpr int SA_MEGA_MIN_BLOCKS = param_or0<PARAMS, 5>() > 0 ? 2 : 1;

struct alignas(16) SaMegaShared {
  __nv_bfloat16 q[SA_MEGA_HEADS][SA_QLD];
  union {
    __nv_bfloat16 k[SA_MEGA_KEYS][SA_QLD];
    float o[SA_MEGA_HEADS][SA_OSLD];
  } kv;
  float score[2 * SA_MEGA_HEADS][SA_MEGA_SCORE_LD];
  __nv_bfloat16 prob[SA_MEGA_HEADS][SA_MEGA_PROB_LD];
  float2 stats[SA_MEGA_HEADS];
  int ids[SA_MEGA_KEYS];
};
static_assert(alignof(SaMegaShared) == 16 && sizeof(SaMegaShared) == 80704);
static_assert(offsetof(SaMegaShared, stats) % 8 == 0 && SA_OSLD % 2 == 0);
static_assert(SA_MEGA_THREADS == 8 * 32 && SA_MEGA_KEYS == 2 * 32 &&
              SA_MEGA_HEADS * SA_MEGA_DIM % (4 * SA_MEGA_THREADS) == 0);

__device__ __forceinline__ void sa_mega_ldsm_x2(uint32_t addr, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ float2 sa_mega_dsm_pair(float2 const *local, int rank) {
  uint32_t remote;
  float2 v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote) : "r"(su32(local)), "r"(rank));
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];"
               : "=f"(v.x), "=f"(v.y) : "r"(remote) : "memory");
  return v;
}

__device__ __forceinline__ void sa_mega_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int QP, int SCALE_BITS, int NC, int CAP, bool CNODE, bool CCNODE>
__device__ __forceinline__ void sa_mega_stage(
    float const *q, unsigned char const *cache, int const *wrows,
    int const *pos, float const *freqs, float const *sink,
    unsigned char const *ccache, int const *cidx, int const *cpages,
    int const *wlen, int const *clen, __nv_bfloat16 *out,
    uint32_t const *kv_cnt, uint32_t const *ci_cnt, uint32_t const *cc_cnt,
    uint32_t *done_cnt, int t, int split, char *sm) {
  constexpr int SPLITS = NC > 0 ? 10 : 2;
  constexpr int D = SA_MEGA_DIM, H = SA_MEGA_HEADS, K = SA_MEGA_KEYS;
  constexpr int N = H * D;
  static_assert(NC >= 0 && NC <= 512 && (NC == 0 || (CAP > 0 && CAP % SA_CPAGE == 0)));
  static_assert(QP == 1 || QP == 2);
  uint32_t rank, width;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(width));
  if (gridDim.x != SPLITS || gridDim.y != T || gridDim.z != 1 ||
      blockDim.x != SA_MEGA_THREADS || blockDim.y != 1 || blockDim.z != 1 ||
      width != SPLITS || rank != uint32_t(split)) {
    if (threadIdx.x == 0) {
      printf("[trap sa_mega] rank %u width %u split %d grid (%u,%u,%u) block %u splits %d tokens %d\n",
             rank, width, split, gridDim.x, gridDim.y, gridDim.z, blockDim.x, SPLITS, (int)T);
    }
    asm volatile("trap;");
    return;
  }
  auto &s = *reinterpret_cast<SaMegaShared *>(sm);
  int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int const p = pos[t];
  auto const *rot = reinterpret_cast<float2 const *>(freqs) + (size_t)p * 32;

  // Q is Mirage's one/two FP32 producer parts. Round to BF16 before RoPE,
  // matching the query handoff expected by Mega's attention core.
  for (int i = tid; i < N / 4; i += SA_MEGA_THREADS) {
    float x[4] = {};
#pragma unroll
    for (int part = 0; part < QP; ++part) {
      float const *src = q + ((size_t)part * T + t) * N + 4 * i;
      float4 v;
      do { v = ldf4_poll(src); } while (!validf4(v));
      if (part == 0) {
        x[0] = v.x; x[1] = v.y; x[2] = v.z; x[3] = v.w;
      } else {
        x[0] += v.x; x[1] += v.y; x[2] += v.z; x[3] += v.w;
      }
    }
    int const h = 4 * i / D, c = 4 * i % D;
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] = bf16r(x[e]);
    if (c >= D - 64) {
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        float2 const f = rot[(c + e - (D - 64)) / 2];
        float const a = x[e], b = x[e + 1];
        x[e] = __fmaf_rn(a, f.x, -__fmul_rn(b, f.y));
        x[e + 1] = __fmaf_rn(b, f.x, __fmul_rn(a, f.y));
      }
    }
    auto *dst = reinterpret_cast<__nv_bfloat162 *>(&s.q[h][c]);
    dst[0] = __floats2bfloat162_rn(x[0], x[1]);
    dst[1] = __floats2bfloat162_rn(x[2], x[3]);
  }

  int const window = min(128, max(0, wlen[t]));
  int const begin = split * K;
  if (tid == 0) {
    if (begin < window) {
#ifdef SA_SHARED_RING
      // a verify's rows are consecutive positions of one ring: every row's kv_post must have written before any
      // row reads (the per-token counter only covers this row).
      for (int _tt = 0; _tt < T; ++_tt) cnt_wait(kv_cnt + _tt, 1);
#else
      cnt_wait(kv_cnt + t, 1);
#endif
    }
    if constexpr (NC > 0) {
      if (begin + K > window) {
        if constexpr (CNODE) cnt_wait(ci_cnt + t, 1);
        if constexpr (CCNODE) cnt_wait(cc_cnt + t, 1);
      }
    }
  }
  __syncthreads();
  // Mega orders keys as the compact window followed immediately by the
  // compressed list, including when a 64-key rank straddles that boundary.
  int const extra = NC > 0 ? min(NC, max(0, clen[t])) : 0;
  if (tid < K) {
    int const i = begin + tid;
    int id = -1;
    if (i < window) {
      id = wrows[(size_t)t * 128 + i];
    } else if constexpr (NC > 0) {
      if (i - window < extra) {
        int const j = cidx[(size_t)t * NC + i - window];
        if (j >= 0 && j < CAP) {
          int const page = cpages[(size_t)t * (CAP / SA_CPAGE) + j / SA_CPAGE];
          if (page >= 0) id = page * SA_CPAGE + j % SA_CPAGE;
        }
      }
    }
    s.ids[tid] = id;
  }
  __syncthreads();
  for (int i = tid; i < K * (D / 16); i += SA_MEGA_THREADS) {
    int const row = i / (D / 16), col16 = i % (D / 16);
    auto const *pool = begin + row < window ? cache : ccache;
    sa_v4_load16(pool, s.ids[row], col16, &s.kv.k[row][col16 * 16]);
  }
  __syncthreads();

  // SwapAB QK: four independent 16-channel accumulation chains for each
  // score, reduced as (chain0 + chain1) + (chain2 + chain3).
  int const matrix = lane >> 3, r = lane & 7, g = lane >> 2, l = lane & 3;
  if (warp < K / 8) {
    int const tile = warp >> 1, half = warp & 1;
    float part[2][4] = {};
#pragma unroll 2
    for (int c0 = 0; c0 < D; c0 += 64) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        int const col = c0 + 16 * (2 * half + c);
        uint32_t a[4], b[2];
        sa_ldsm_x4(su32(&s.kv.k[16 * tile + (matrix & 1) * 8 + r]
                              [col + (matrix >> 1) * 8]), a);
        sa_mega_ldsm_x2(su32(&s.q[r][col + (matrix & 1) * 8]), b);
        sa_mma(part[c], a, b[0], b[1]);
      }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s.score[half * H + 2 * l + (e & 1)][tile * 16 + g + (e >> 1) * 8] =
          __fadd_rn(part[0][e], part[1][e]);
    }
  }
  __syncthreads();
  float const neg_inf = __uint_as_float(0xff800000u);
  if (warp < H) {
    float score[2], top = neg_inf;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int const key = lane + 32 * e;
      score[e] = s.ids[key] >= 0
          ? __fmul_rn(__fadd_rn(s.score[warp][key], s.score[warp + H][key]),
                      __int_as_float(SCALE_BITS))
          : neg_inf;
      top = fmaxf(top, score[e]);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d));
    float const shift = top == neg_inf ? 0.f : top;
    float sum = 0.f;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float const probability = expf(__fsub_rn(score[e], shift));
      sum = __fadd_rn(sum, probability);
      s.prob[warp][lane + 32 * e] = __float2bfloat16_rn(probability);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
    if (lane == 0) s.stats[warp] = make_float2(top, sum);
  }
  __syncthreads();

  // SwapAB PV: one rounded BF16 probability plane. A warp owns 32 output columns a pass, and WARPS * 32 need not
  // cover D, so PASSES passes cover it. Every pass accumulates before K's allocation is overwritten: o shares the
  // union with k, so a write after the first pass would destroy the K the next pass reads. Each column keeps its
  // own accumulation chain (same k order, same m), so this is bit-identical to one pass over more warps.
  constexpr int PV_WARPS = SA_MEGA_THREADS / 32;
  constexpr int PV_PASSES = D / (32 * PV_WARPS);
  static_assert(D % (32 * PV_WARPS) == 0, "the PV output columns split evenly over the warps");
  float pv[PV_PASSES][2][4] = {};
#pragma unroll
  for (int ps = 0; ps < PV_PASSES; ++ps) {
    int const cbase = (ps * PV_WARPS + warp) * 32;
#pragma unroll
    for (int k = 0; k < K; k += 16) {
      uint32_t b[2];
      sa_mega_ldsm_x2(su32(&s.prob[r][k + (matrix & 1) * 8]), b);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t a[4];
        sa_ldsm_x4_t(su32(&s.kv.k[k + (matrix >> 1) * 8 + r]
                                 [cbase + 16 * m + (matrix & 1) * 8]), a);
        sa_mma(pv[ps][m], a, b[0], b[1]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int ps = 0; ps < PV_PASSES; ++ps) {
    int const cbase = (ps * PV_WARPS + warp) * 32;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        s.kv.o[2 * l + (e & 1)][cbase + 16 * m + g + (e >> 1) * 8] = pv[ps][m][e];
      }
    }
  }
  sa_mega_cluster_sync();

  auto merge_pair = [&](int head, int dim) {
    float2 const *own = reinterpret_cast<float2 const *>(&s.kv.o[head][dim]);
    float2 parts[SPLITS];
    float numerator0 = 0.f, numerator1 = 0.f, denominator = 0.f, top = neg_inf;
#pragma unroll
    for (int i = 0; i < SPLITS; ++i) parts[i] = sa_mega_dsm_pair(own, i);
    if constexpr (SPLITS == 10) {
      // Sparse: one output head per rank 0..7. Lane 0..9 owns each peer's
      // metadata and lane 10 computes the sink weight, as in Mega's staged merge.
      float2 const stat = lane < SPLITS ? sa_mega_dsm_pair(&s.stats[head], lane)
                                       : make_float2(neg_inf, 0.f);
      top = stat.x;
#pragma unroll
      for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d));
      if (top == neg_inf) top = sink[head]; // fully masked row: zero numerator, unit sink
      float const w = expf(__fsub_rn(lane < SPLITS ? stat.x : sink[head], top));
#pragma unroll
      for (int i = 0; i < SPLITS; ++i) {
        float const weight = __shfl_sync(0xffffffffu, w, i);
        denominator = __fmaf_rn(__shfl_sync(0xffffffffu, stat.y, i), weight, denominator);
        numerator0 = __fmaf_rn(parts[i].x, weight, numerator0);
        numerator1 = __fmaf_rn(parts[i].y, weight, numerator1);
      }
      denominator = __fadd_rn(denominator, __shfl_sync(0xffffffffu, w, SPLITS));
    } else {
      // Window: each thread owns one two-column pair in each of two rounds.
      float2 stats[SPLITS];
#pragma unroll
      for (int i = 0; i < SPLITS; ++i) {
        stats[i] = sa_mega_dsm_pair(&s.stats[head], i);
        top = fmaxf(top, stats[i].x);
      }
      if (top == neg_inf) top = sink[head];
#pragma unroll
      for (int i = 0; i < SPLITS; ++i) {
        float const weight = expf(__fsub_rn(stats[i].x, top));
        denominator = __fmaf_rn(stats[i].y, weight, denominator);
        numerator0 = __fmaf_rn(parts[i].x, weight, numerator0);
        numerator1 = __fmaf_rn(parts[i].y, weight, numerator1);
      }
      denominator = __fadd_rn(denominator, expf(__fsub_rn(sink[head], top)));
    }
    float const a = bf16r(__fdiv_rn(numerator0, denominator));
    float const b = bf16r(__fdiv_rn(numerator1, denominator));
    auto *dst = reinterpret_cast<__nv_bfloat162 *>(out + (size_t)t * N + head * D + dim);
    if (dim >= D - 64) {
      float2 const f = rot[(dim - (D - 64)) / 2];
      *dst = __floats2bfloat162_rn(__fmaf_rn(a, f.x, __fmul_rn(b, f.y)),
                                 __fmaf_rn(b, f.x, -__fmul_rn(a, f.y)));
    } else {
      *dst = __floats2bfloat162_rn(a, b);
    }
  };
  if constexpr (SPLITS == 10) {
    if (split < H && tid < D / 2) merge_pair(split, 2 * tid);
  } else {
#pragma unroll
    for (int i = 0; i < N / (2 * SPLITS * SA_MEGA_THREADS); ++i) {
      int const pair = (split + i * SPLITS) * SA_MEGA_THREADS + tid;
      merge_pair(pair / (D / 2), 2 * (pair % (D / 2)));
    }
  }
  // DSM lifetime: every rank, including the two sparse non-writers, reaches
  // the final phase before any rank can exit or reuse this shared allocation.
  sa_mega_cluster_sync();
  if constexpr (REARM) {
    if (split == 0) {
      for (int i = tid; i < QP * N / 4; i += SA_MEGA_THREADS) {
        int const part = i / (N / 4), v4 = i % (N / 4);
        rearm16(q + ((size_t)part * T + t) * N + 4 * v4);
      }
    }
  }
  __syncthreads();
  if (tid == 0) cnt_add(done_cnt, 1);
}


// Structural opt-in: FlashMLA's independent raw/free vs dequant/ready stages,
// implemented with warp-owned cp.async for native irregular 288-byte FP4 rows.
// No FlashMLA arithmetic is used: native e2m1 -> bf16 multiply, QK/PV MMA,
// expf, 64-key max/sum recursion, BF16 P, sink and quantization are unchanged.
// Upstream evidence: FlashMLA 98cea922, head64/kernel.cuh:507-535,622-655.
#ifndef SA_FP4_RAW_PIPE
#define SA_FP4_RAW_PIPE 0
#endif
#if SA_FP4_RAW_PIPE
constexpr int SA_FP4_PIPE_ROWS = 32;
constexpr int SA_FP4_PIPE_BYTES = SA_FP4_PIPE_ROWS * SA_CROW;
static_assert(2 * SA_FP4_PIPE_BYTES <= SA_OFF_I - SA_OFF_X,
              "FP4 raw stages must fit the existing dead O/raw region");

__device__ __forceinline__ void sa_fp4_raw_pipe(
    unsigned char const *cache, int const *ids, int pair, char *sm) {
  // Exactly 256 participants: each warp owns four disjoint raw rows per round
  // and alone converts those rows. No other warp reads its raw stage.
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  uint32_t const x = su32(sm + SA_OFF_X);
  auto issue = [&](int rd) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      int const c = l + 32 * k;
      if (c < 4 * 18) {
        int const rr = 4 * w + c / 18;
        int const id = ids[pair * 128 + rd * SA_FP4_PIPE_ROWS + rr];
        auto const *src = cache + (size_t)(id >= 0 ? id : 0) * SA_CROW + 16 * (c % 18);
        uint32_t const dst = x + (rd & 1) * SA_FP4_PIPE_BYTES + rr * SA_CROW + 16 * (c % 18);
        // A missing row is *all* zeros, including its scales, as sa_stage_rows.
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(id >= 0 ? 16 : 0) : "memory");
      }
    }
    // Every lane commits exactly one group, including lanes with fewer chunks.
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue(0);
#pragma unroll 1
  for (int rd = 0; rd < 4; ++rd) {
    if (rd + 1 < 4) {
      issue(rd + 1);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    // Per-thread completion + all 32 lanes publish raw chunks/scale bytes.
    __syncwarp(0xffffffffu);
    unsigned char const *const xs = reinterpret_cast<unsigned char const *>(
        sm + SA_OFF_X + (rd & 1) * SA_FP4_PIPE_BYTES);
    int const r0 = rd * SA_FP4_PIPE_ROWS + 4 * w;
    uint32_t d[4][2], sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto const *src = xs + (4 * w + j) * SA_CROW;
      d[j][0] = *reinterpret_cast<uint32_t const *>(src + 4 * l);
      d[j][1] = *reinterpret_cast<uint32_t const *>(src + 128 + 4 * l);
      sb[j] = src[256 + (l >> 1)] | (uint32_t)src[272 + (l >> 1)] << 8;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t sh;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh) : "h"((uint16_t)sb[j]));
      float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&sh));
      __nv_bfloat162 const sc[2] = {__float2bfloat162_rn(f.x * 0x1p112f),
                                  __float2bfloat162_rn(f.y * 0x1p112f)};
      uint32_t ov[2][4];
#pragma unroll
      for (int c = 0; c < 2; c++) {
        sa_e2m1x8_bf16(d[j][c], ov[c]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          __nv_bfloat162 const b2 = __hmul2(
              *reinterpret_cast<__nv_bfloat162 const *>(&ov[c][k]), sc[c]);
          ov[c][k] = *reinterpret_cast<uint32_t const *>(&b2);
        }
      }
      auto *dst = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_K) +
                  (r0 + j) * SA_QLD + 8 * l;
      *reinterpret_cast<uint4 *>(dst) = make_uint4(ov[0][0], ov[0][1], ov[0][2], ov[0][3]);
      *reinterpret_cast<uint4 *>(dst + 256) = make_uint4(ov[1][0], ov[1][1], ov[1][2], ov[1][3]);
    }
    // All raw reads completed before this warp issues rd+2 into the same slot.
    __syncwarp(0xffffffffu);
  }
  // All per-thread groups are drained; caller's existing Q/K CTA barrier
  // publishes the disjoint BF16 stores before cross-warp QK/PV reads.
}
#endif

template <int KEYS, bool V4>
__device__ __forceinline__ void sa_stage_k(unsigned char const *cache,
                                          int const *ids, int pair,
                                          bool real, char *sm) {
  if constexpr (!V4) sa_stage_rows<KEYS>(cache, ids, pair, real, sm);
}

template <int KEYS, bool V4>
__device__ __forceinline__ void sa_unpack_k(unsigned char const *cache,
                                           int const *ids, int pair, bool real,
                                           char *sm, __nv_bfloat16 *gk = nullptr) {
  if constexpr (!V4) {
    sa_dequant_rows<KEYS>(real, sm, gk);
  } else {
    int const l = threadIdx.x & 31, w = threadIdx.x >> 5;
    auto *ks = gk ? gk : reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_K);
    if (!real) return; // keep the dry pass's existing stand-in K in ks
    if (SA_V4_PIPE) {
      // (13.ar.91) 16 rows a warp (r = w, then + 8), 4 of their loads in flight: 4 round trips instead of 16
      constexpr int RPW = KEYS / 8, G = 4;
#pragma unroll 1
      for (int base = 0; base < RPW; base += G) {
        uint4 a[G], b[G];
        uint32_t sf[G];
        int id[G];
#pragma unroll
        for (int g = 0; g < G; g++) {
          int const r = w + 8 * (base + g);
          id[g] = ids[pair * KEYS + r];
          sa_v4_issue(cache, id[g], l, a[g], b[g], sf[g]);
        }
#pragma unroll
        for (int g = 0; g < G; g++) {
          int const r = w + 8 * (base + g);
          sa_v4_place(a[g], b[g], sf[g], l, id[g], ks + r * SA_QLD + 16 * l);
        }
      }
    } else if (SA_V4_USTAGE && KEYS % SA_WST_N == 0) {
      // (13.ar.154) the pair's rows 32 a round into two ping-pong buffers of SA_OFF_X, cp.async: one round trip exposed
      // instead of KEYS / 8. The round's 4 rows a warp are the rows it converts, so the id it reads is the row it writes.
      char *const ub = sm + SA_OFF_X;
      char *const uf = sm + SA_OFF_UF;
      uint32_t const ub0 = su32(ub), uf0 = su32(uf);
      constexpr int R = KEYS / SA_WST_N;
      auto u_issue = [&](int const rd) {
        uint32_t const bb = ub0 + (uint32_t)((rd & 1) * (SA_WST_N * SA_WST_ROW));
        uint32_t const fb = uf0 + (uint32_t)((rd & 1) * (SA_WST_N * 8));
        char *const buf = ub + (rd & 1) * (SA_WST_N * SA_WST_ROW);
        char *const sc = uf + (rd & 1) * (SA_WST_N * 8);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int const r = rd * SA_WST_N + 4 * w + i;
          int const id = ids[pair * KEYS + r];
          char *const rowb = buf + (4 * w + i) * SA_WST_ROW;
          uint32_t const d = bb + (uint32_t)((4 * w + i) * SA_WST_ROW);
          if (id >= 0) {
            auto const *row = sa_v4_data(cache, id);
            if (l < 28) {
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 16 * l),
                           "l"(row + 16 * l)
                           : "memory");
              if (l == 0) {
                auto const *sfp = row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 8;" ::"r"(
                                 fb + (uint32_t)((4 * w + i) * 8)),
                             "l"(sfp)
                             : "memory");
              }
            } else {
              auto const *rope = row + 448 + (l - 28) * 32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                               d + 448 + (l - 28) * 32),
                           "l"(rope)
                           : "memory");
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                               d + 448 + (l - 28) * 32 + 16),
                           "l"(rope + 16)
                           : "memory");
            }
          } else { // id -1: sa_v4_load16 writes a row of zeros
            if (l < 28) {
              *reinterpret_cast<uint4 *>(rowb + 16 * l) = make_uint4(0, 0, 0, 0);
              if (l == 0) *reinterpret_cast<uint64_t *>(sc + (4 * w + i) * 8) = 0;
            } else {
              *reinterpret_cast<uint4 *>(rowb + 448 + (l - 28) * 32) = make_uint4(0, 0, 0, 0);
              *reinterpret_cast<uint4 *>(rowb + 448 + (l - 28) * 32 + 16) = make_uint4(0, 0, 0, 0);
            }
          }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      };
      u_issue(0);
#pragma unroll 1
      for (int rd = 0; rd < R; rd++) {
        if (rd + 1 < R) {
          u_issue(rd + 1);
          asm volatile("cp.async.wait_group 1;" ::: "memory"); // this round landed, the next is in flight
        } else {
          asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncwarp(); // every lane's copies and zeros, and the scale byte lane 0 staged
        char *const buf = ub + (rd & 1) * (SA_WST_N * SA_WST_ROW);
        char *const sc = uf + (rd & 1) * (SA_WST_N * 8);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int const r = rd * SA_WST_N + 4 * w + i;
          char const *const st = buf + (4 * w + i) * SA_WST_ROW;
          __nv_bfloat16 *const dst = ks + r * SA_QLD + 16 * l;
          if (l < 28) {
            sa_dequant16(*reinterpret_cast<uint4 const *>(st + 16 * l),
                         (uint32_t)(unsigned char)*(sc + (4 * w + i) * 8 + l / 4), dst);
          } else {
            reinterpret_cast<uint4 *>(dst)[0] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32);
            reinterpret_cast<uint4 *>(dst)[1] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32 + 16);
          }
        }
        __syncwarp(); // this buffer is free for the round after next
      }
    } else {
#pragma unroll 1
    for (int r = w; r < KEYS; r += 8) {
      sa_v4_load16(cache, ids[pair * KEYS + r], l, ks + r * SA_QLD + 16 * l);
    }
    }
  }
}

#if SA_WIN_SPLIT_NI
// (ar718 WSPLIT_NI) Out-of-line copy of the window round staging for the list positions
// [li_lo, li_hi) only. The body is the same as sa_window_round below (same V4 / SA_PROLOGUE_FAST
// bridges, cp.async staging, sa_dequant16 per row and ks + li*SA_QLD destination; unselected
// rows are skipped and no zero is written for them here). Kept __noinline__ so the sparse task's
// register allocation is not changed by the extra row-range predicates (the reason the inlined
// 13.ar.622 SA_WIN_LAST_EARLY raised attn10 stack/spills and lost B-only).
template <int W, int D, int RD, bool V4, bool DRAFT>
__device__ __noinline__ void sa_window_rows(char *sm, unsigned char const *cache,
                                            int const *wr, int lo, __nv_bfloat16 *ks,
                                            int li_lo, int li_hi) {
  static_assert(W == 128 && D == 512 && RD == 64,
                "sa_window_rows: the window shape of sparse_attn");
  constexpr int ROW = D + D / 32; // a cache row's bytes
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll 1
  for (int h = 0; h < W / 32; ++h) {
    if (h * 32 >= li_hi || (h + 1) * 32 <= li_lo) {
      continue; // this chunk has no selected list position
    }
    uint4 v[4];
    uint32_t s[4];
    uint4 pa[4], pb[4];
    uint32_t ps[4];
    int pid[4];
    (void)v; (void)s; (void)pa; (void)pb; (void)ps; (void)pid;
#if SA_V4_STAGE
#if SA_PROLOGUE_FAST
    static_assert(SA_V4_STAGE && SA_WST_ROW >= D + D / 32,
                  "SA_PROLOGUE_FAST: the window staging area");
    if constexpr (!V4) {
      char *const wst = sm + SA_OFF_W;
      uint32_t const wb = su32(wst);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int const li = w + 8 * (4 * h + i);
        if (li >= li_lo && li < li_hi && li < W - 1 && li >= lo &&
            (!DRAFT || wr[W - 1 - li] >= 0)) {
          int const id = wr[W - 1 - li];
          auto const *row = cache + (size_t)id * ROW;
          uint32_t const d = wb + (uint32_t)((w * 4 + i) * SA_WST_ROW);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 16 * l),
                       "l"(row + 16 * l)
                       : "memory");
          if (l == 0) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;" ::"r"(d + D),
                         "l"(row + D)
                         : "memory");
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
    }
#endif
    if constexpr (V4) {
      char *const wst = sm + SA_OFF_W;
      char *const wsf = sm + SA_OFF_WF;
      uint32_t const wb = su32(wst), fb = su32(wsf);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int const li = w + 8 * (4 * h + i);
        if (li >= li_lo && li < li_hi && li < W - 1 && li >= lo) {
          int const id = wr[W - 1 - li];
          auto const *row = sa_v4_data(cache, id);
          uint32_t const d = wb + (uint32_t)((w * 4 + i) * SA_WST_ROW);
          if (l < 28) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 16 * l),
                         "l"(row + 16 * l)
                         : "memory");
            if (l == 0) {
              auto const *sf = row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8;
              asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 8;" ::"r"(
                               fb + (uint32_t)((w * 4 + i) * 8)),
                           "l"(sf)
                           : "memory");
            }
          } else {
            auto const *rope = row + 448 + (l - 28) * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                             d + 448 + (l - 28) * 32),
                         "l"(rope)
                         : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                             d + 448 + (l - 28) * 32 + 16),
                         "l"(rope + 16)
                         : "memory");
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
    }
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int const li = w + 8 * (4 * h + i);
      pid[i] = -1;
      if (li >= li_lo && li < li_hi && li < W - 1 && li >= lo &&
          (!DRAFT || wr[W - 1 - li] >= 0)) {
        if constexpr (!V4) {
#if SA_PROLOGUE_FAST
          // staged above into SA_OFF_W
#else
          unsigned char const *row = cache + (size_t)wr[W - 1 - li] * ROW;
          v[i] = *reinterpret_cast<uint4 const *>(row + 16 * l);
          s[i] = row[D + l / 2];
#endif
        } else if (SA_V4_PIPE) {
          pid[i] = wr[W - 1 - li];
          sa_v4_issue(cache, pid[i], l, pa[i], pb[i], ps[i]);
        }
      }
    }
    if constexpr (V4) {
      if (!SA_V4_PIPE) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int const li = w + 8 * (4 * h + i);
          if (li >= li_lo && li < li_hi && li < W - 1 && li >= lo) {
            pid[i] = wr[W - 1 - li];
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int const li = w + 8 * (4 * h + i);
      if (li < li_lo || li >= li_hi) {
        continue;
      }
      __nv_bfloat16 *dst = ks + li * SA_QLD + 16 * l;
      if (li < W - 1 && li >= lo && (!DRAFT || wr[W - 1 - li] >= 0)) {
        if constexpr (V4) {
#if SA_V4_STAGE
          char const *const st = sm + SA_OFF_W + (w * 4 + i) * SA_WST_ROW;
          if (l < 28) {
            sa_dequant16(*reinterpret_cast<uint4 const *>(st + 16 * l),
                         (uint32_t)(unsigned char)
                             *(sm + SA_OFF_WF + (w * 4 + i) * 8 + l / 4),
                         dst);
          } else {
            reinterpret_cast<uint4 *>(dst)[0] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32);
            reinterpret_cast<uint4 *>(dst)[1] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32 + 16);
          }
#else
          if (SA_V4_PIPE) sa_v4_place(pa[i], pb[i], ps[i], l, pid[i], dst);
          else sa_v4_load16(cache, pid[i], l, dst);
#endif
#if SA_PROLOGUE_FAST
        } else {
          char const *const st = sm + SA_OFF_W + (w * 4 + i) * SA_WST_ROW;
          uint4 const vv = *reinterpret_cast<uint4 const *>(st + 16 * l);
          uint32_t const ss = (uint32_t)(unsigned char)st[D + (l >> 1)];
          sa_dequant16(vv, ss, dst);
        }
#else
        } else sa_dequant16(v[i], s[i], dst);
#endif
      } else if (li < W - 1) {
        reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
      }
    }
  }
}
#endif

// whether the compressed K is dequantized once per token into the bf16 buffer:
// a Reuse layer (no node writes the list or the rows this launch) with a task
// per pair or more (H / 16 >= NC / 128: one pair each in the prologue);
// static_megakernel.py sparse_attn_layer: the same test gives the node the
// buffer, the pairs' counters and concurrent_along_axis 1. (With fewer tasks,
// 2 or 4 pairs in a task's prologue would outlast its wait for q.)
template <int NC, bool CNODE, bool CCNODE, int H>
__host__ __device__ constexpr bool sa_bf16k() {
  return NC > 0 && !CNODE && !CCNODE && H / SA_HL<H> >= NC / 128;
}

// Draft-only tail: the same 528-byte e4m3 + e8m0 window rows, NOT the
// compressed (288-byte FP4) cache. Recycle ks only after pair 0's PV barrier.
// rows[0..TAIL) are in attention order, -1 padded; the rest of the 128-key
// pair is zero-filled and its scores masked by the pair loop below.
template <int TAIL>
__device__ __forceinline__ void sa_draft_tail_rows(
    unsigned char const *cache, int const *rows, char *sm) {
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  auto *ks = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_K);
#pragma unroll 1
  for (int li = w; li < 16; li += 8) {
    int const id = li < TAIL ? rows[li] : -1;
    auto *dst = ks + li * SA_QLD + 16 * l;
    if (id >= 0) {
      auto const *row = cache + (size_t)id * (512 + 512 / 32);
      uint4 const v = ld16_relaxed(row + 16 * l);
      uint4 const sv = ld16_relaxed(row + 512);
      int const b = l / 2;
      uint32_t const sw = b < 4 ? sv.x : b < 8 ? sv.y : b < 12 ? sv.z : sv.w;
      sa_dequant16(v, (sw >> (8 * (b & 3))) & 0xFFu, dst);
    } else {
      reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
    }
  }
}

// sa_bf16k: half hf of compressed pair c of token t's list (kbf rows 128 c +
// 64 hf .., HALF bytes) -> K rows 64 hf .. of ks, one bulk copy completing on
// mbarrier hf (thread 0, after a barrier ending every warp's reads of those
// rows). Half 0 first waits for the pair's flag (the task that dequantized it)
// and orders the flag's acquire before the async proxy's reads
template <int NC, int NP, int HALF>
__device__ __forceinline__ void sa_copy_half(__nv_bfloat16 const *kbf,
                                             uint32_t const *done_cnt,
                                             int t,
                                             int c,
                                             int hf,
                                             char *sm) {
  uint32_t const mb = su32(sm + SA_OFF_B) + 8 * hf;
  if (hf == 0) {
    cnt_wait(done_cnt + 1 + NP * t + c, 1);
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  mbar_expect(mb, HALF);
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
      "bytes [%0], [%1], %2, [%3];" ::"r"(su32(sm + SA_OFF_K) + hf * HALF),
      "l"(kbf + ((size_t)t * NC + 128 * c + 64 * hf) * SA_QLD),
      "r"(HALF),
      "r"(mb)
      : "memory");
}

// q: wq_b's QP K parts in slots (fp32 [QP][T][H D], 0xFF before the launch:
// polled), made into the task's bf16 q here (sa_q_parts)
// measurement only (-DSA_NOINLINE): the task's body as a function of its own (its
// registers are then not shared with the rest of the kernel's one function)
#ifdef SA_NOINLINE
#define SA_TASK_INLINE __noinline__
#else
#define SA_TASK_INLINE __forceinline__
#endif
template <int H,
          int D,
          int W,
          int RD,
          int QP,
          int SCALE_BITS,
          int NC,
          int CAP,
          bool CNODE,
          bool CCNODE,
          int NS,
          bool BF16O,
          bool WINDOW_CLUSTER = false,
          bool LOCAL_SOFTMAX = false,
          bool COMPRESSED64 = false,
          bool COMPACT_PARTIALS = false,
          bool STAGE_READY = false,
          bool V4 = false,
          bool RAW_SHARE_READY = false,
#if SPARSE_GROUP_RELEASE
          int DRAFT_TAIL = 0,
          bool GROUP_RELEASE = false>
#else
          int DRAFT_TAIL = 0>
#endif
__device__ SA_TASK_INLINE void sparse_attn_task(float const *q,
                                                 unsigned char const *cache,
                                                 int const *wrows,
                                                 int const *pos,
                                                 float const *freqs,
                                                 float const *sink,
                                                 unsigned char const *ccache,
                                                 int const *cidx,
                                                 int const *cpages,
                                                 __nv_bfloat16 *kbf,
                                                 float *part,
                                                 float *mlb,
                                                 unsigned char *out,
                                                 uint32_t const *kv_cnt,
                                                 uint32_t const *ci_cnt,
                                                 uint32_t const *cc_cnt,
                                                 uint32_t *done_cnt,
                                                 int t,
                                                 int g,
                                                 int s,
                                                 char *sm,
                                                 uint32_t tb,
                                                 bool warm STAGE_STAMP_PARAM) {
  static_assert(
      NC % 128 == 0 && NC <= 512 && (NC == 0 || (CAP > 0 && CAP % SA_CPAGE == 0)),
      "sparse_attn: compressed top-k in whole pairs of 64-key blocks, "
      "at most 512 (the ids' smem)");
  static_assert(D == 512 && W == 128 && RD == 64 && H % SA_HL<H> == 0,
                "sparse_attn: heads of 512 columns (8 warps of 64 in P V, the "
                "RoPE columns warp 7's), a window of 128 (8 warps of 16 in S, "
                "2 blocks of 64); H = 8 (TP8) is one task of 8 heads in the "
                "MMA tile's first rows");
  constexpr int ROW = D + D / 32; // a cache row's bytes
  constexpr int N = H * D;        // o's width
  // a Reuse layer with a task per pair (sa_bf16k above): its compressed K
  // dequantized once per token, into kbf
  constexpr bool BF16K = sa_bf16k<NC, CNODE, CCNODE, H>();
  static_assert(DRAFT_TAIL == 0 ||
                    (DRAFT_TAIL == 5 && NS == 1 && NC == 0 && BF16O && !V4 && !BF16K &&
                     !CNODE && !CCNODE && !WINDOW_CLUSTER && !LOCAL_SOFTMAX &&
                     !COMPRESSED64 && !COMPACT_PARTIALS && !STAGE_READY && !RAW_SHARE_READY &&
                     !SA_WROUND_HALF),
                "draft tail requires single-CTA, window-only e4m3 KV and BF16 output");
#ifndef DSV41_DRAFT_FULL_CONTEXT
  static_assert(DRAFT_TAIL == 0, "draft tail requires its draft-only build define");
#endif
  // The tail overwrites the history K scratch: never run a destructive dry pass.
  if constexpr (DRAFT_TAIL > 0) warm = true;
#ifdef DSV41_SA_V4_SWAPAB_TILE
  constexpr bool V4_TILE = V4 && SA_HL<H> == 8 && !BF16K;
#else
  constexpr bool V4_TILE = false;
#endif
  if constexpr (V4_TILE) warm = true; // the real tile has no dry-pass staging
  constexpr int NP = NC / 128;          // compressed pairs
  constexpr int HALF = 64 * SA_QLD * 2; // a pair's 64 rows of K: bytes
  // split: task (t, g, s) pair s of the list; the combine's share, s's 128-
  // column blocks [b0, b1) of the group's 64
  constexpr bool SPLIT = NS > 1;
  constexpr bool WINDOW64 = NC == 0 && NS == 2;
#if defined(DSV41_SA_V4_TILE_SOFTMAX) && defined(DSV41_SA_V4_SWAPAB_PV)
  constexpr bool TILE_SOFTMAX = V4_TILE && ((!SPLIT && NC == 0) || WINDOW_CLUSTER || LOCAL_SOFTMAX);
#else
  constexpr bool TILE_SOFTMAX = false;
#endif
  constexpr int HL = SA_HL<H>, G = H / HL, NBL = HL * D / 128;
  constexpr int NB = (WINDOW64 || COMPRESSED64 || COMPACT_PARTIALS) ? NBL : SA_HPT * D / 128;
  constexpr int PART_ROWS = COMPACT_PARTIALS ? HL : SA_HPT;
#if DSV41_SA_SPARSE32
  static_assert(D % 8 == 0 && (PART_ROWS * D) % 8 == 0,
                "sparse_attn (DSV41_SA_SPARSE32): 32-B share partial polls need 8-float-aligned rows and strides");
#endif
  static_assert(!WINDOW_CLUSTER || WINDOW64, "cluster merge requires two window splits");
  constexpr int CK = COMPRESSED64 ? 64 : 128;
#if SA_FP4_RAW_PIPE
  // Initial qualification scope only. Other shapes/modes take original code.
  // No requirement on sequence position: -1 rows and page remaps are native.
  constexpr bool FP4_RAW_PIPE = T == 6 && H == 8 && HL == 4 && NC == 512 &&
      NS == 5 && CK == 128 && !V4 && !BF16K && !BF16O && DRAFT_TAIL == 0 &&
      !WINDOW_CLUSTER && !LOCAL_SOFTMAX && !COMPRESSED64 &&
      !COMPACT_PARTIALS && !STAGE_READY && !RAW_SHARE_READY;
#endif
  static_assert(!COMPRESSED64 || (LOCAL_SOFTMAX && SPLIT && NC > 0));
  static_assert(!SPLIT || WINDOW64 || (NC > 0 && NS == 1 + NC / CK && !BF16K),
                "sparse_attn: split, a task per pair of a compressed layer");
  static_assert(NS * SA_HPT * 2 * 4 <= 2 * 512 * 2,
                "sparse_attn: the combine's weights in the dequant scratch");
#if SA_TAIL_COMPACT
  constexpr bool SA_TAIL_COMPACT_ON = SPLIT && !WINDOW_CLUSTER && !LOCAL_SOFTMAX && !V4_TILE && !BF16K &&
                                      DRAFT_TAIL == 0 && !COMPACT_PARTIALS;
  constexpr int SA_TAIL_PR = SA_TAIL_COMPACT_ON ? HL : PART_ROWS;
  constexpr int SA_TAIL_NB = SA_TAIL_COMPACT_ON ? HL * D / 128 : NB;
  constexpr bool SA_TAIL_COMPACT_ROWS =
      SA_TAIL_COMPACT_ON || (!SPLIT && !WINDOW_CLUSTER && !LOCAL_SOFTMAX && !V4_TILE && !BF16K &&
                             DRAFT_TAIL == 0 && !COMPACT_PARTIALS);
#endif
  // (D2) publish a split's non-owned 128-column partial blocks straight from the PV accumulators in the
  // O epilogue (the same fp32 values the tail's os -> po copy stored), so the tail's copy loop and its
  // barrier disappear; owned blocks still go to os and the os barrier stays for the merge. Only the
  // DSV41_SA_TAIL_WARM default split tail is routed this way; the other split modes keep their copy.
  // The reindex index variant (CNODE && !CCNODE) keeps its copy unless DSV41_SA_REINDEX_DIRECT=1: the extra
  // global address in the epilogue tips ptxas's allocation there (attn24 spill stores 76 -> 80 B at ar711;
  // D3 FAC_OVL alone is 72 B, so the flag is expected at <= 76 B and must be ptxas-checked before measuring),
  // while reuse, full/I1C_SA, engram and SWA kernels are unchanged.
#if DSV41_SA_TAIL_WARM
  constexpr bool SA_PART_DIRECT =
      SPLIT && !WINDOW_CLUSTER && !LOCAL_SOFTMAX && !COMPRESSED64 && !COMPACT_PARTIALS &&
      !TILE_SOFTMAX && !V4_TILE && !BF16K && DRAFT_TAIL == 0 && (!(CNODE && !CCNODE) || DSV41_SA_REINDEX_DIRECT)
#if defined(SA_TIME_NOMERGE) && SA_TIME_NOMERGE
      && false
#endif
      ;
#if SA_TAIL_COMPACT
  constexpr int SA_PART_PR = SA_TAIL_COMPACT_ON ? HL : SA_HPT;
  constexpr int SA_PART_NB = SA_TAIL_COMPACT_ON ? HL * D / 128 : SA_HPT * D / 128;
#else
  constexpr int SA_PART_PR = SA_HPT;
  constexpr int SA_PART_NB = SA_HPT * D / 128;
#endif
  static_assert(!SA_PART_DIRECT || (D % 128 == 0 && SA_PART_NB == SA_PART_PR * (D / 128)),
                "sparse_attn (D2): partial rows and 128-column blocks");
#else
  constexpr bool SA_PART_DIRECT = false;
  constexpr int SA_PART_PR = SA_HPT, SA_PART_NB = SA_HPT * D / 128;
#endif
  uint32_t peer = 0;
  if constexpr (WINDOW_CLUSTER) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(peer));
    peer ^= 1u;
  }
  auto cluster_sync = [] {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
                 "barrier.cluster.wait.acquire.aligned;" ::: "memory");
  };
  auto peer_float = [peer](float const *local) {
    uint32_t remote;
    float value;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(remote) : "r"(su32(local)), "r"(peer));
    asm volatile("ld.shared::cluster.f32 %0, [%1];"
                 : "=f"(value) : "r"(remote) : "memory");
    return value;
  };
  float *const cl_ml = reinterpret_cast<float *>(sm + SA_OFF_Y);
  float const NEG_INF = __uint_as_float(0xff800000u);
  int const tid = threadIdx.x, w = tid >> 5, l = tid & 31, qd = l & 3,
            gr = l >> 2;
  __nv_bfloat16 *const qs = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_Q);
  __nv_bfloat16 *const ks = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_K);
  __nv_bfloat16 *const ps = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_P);
#if DSV41_SA_PV_COMPENSATE
  // P's low half, in S's bytes: by the time P is written the pair's logits are
  // in registers, and S is only rewritten by the next pair's QK, past a
  // __syncthreads (decode_attention_sm100_gluon's COMPENSATE pass, same place).
  __nv_bfloat16 *const pl = reinterpret_cast<__nv_bfloat16 *>(sm + SA_OFF_S);
#endif
  float *const ss = reinterpret_cast<float *>(sm + SA_OFF_S);
  float *const rs = reinterpret_cast<float *>(sm + SA_OFF_R);
  unsigned char *const es = reinterpret_cast<unsigned char *>(sm + SA_OFF_E);
  float *const os = reinterpret_cast<float *>(sm + SA_OFF_O);
  float2 *const fs = reinterpret_cast<float2 *>(sm + SA_OFF_F);
  int *const ids = reinterpret_cast<int *>(sm + SA_OFF_I);
  int const p = pos[t];
  // token t's window: wr[j] the cache row of position p - j, j < W (the
  // framework's list, newest first): list position i is wr[W - 1 - i]
  // Draft mode repurposes cidx/cpages as draft_rows[T,5] and history_len[T].
  // window_rows stays [T,128], newest history first, distinct from the tail.
  int const lo = DRAFT_TAIL > 0 ? W - max(0, min(W, cpages[t]))
                                : (p >= W - 1 ? 0 : W - 1 - p);
  int const *dr = nullptr;
  if constexpr (DRAFT_TAIL > 0) dr = cidx + (size_t)t * DRAFT_TAIL;
  int const *const wr = wrows + (size_t)t * W;
  bool const win = !SPLIT || WINDOW64 || s == 0;
  int const key0 = WINDOW64 ? s * 64 : 0;
  int const key1 = WINDOW64 ? key0 + 64 : W;
  bool const newest = win && key1 == W;
  // split: the group's block maxima and sums [NS][16][4] (max of block 0, of
  // block 1, their sums; mlb [T][H / 16][NS][16][4], 0xFF before each launch)
  float *const pml =
      SPLIT ? mlb + (size_t)(t * G + g) * NS * SA_HPT * 4 : nullptr;
  // the token's window (W rows, 66 KB) into L2 first: the 4 rounds below then
  // wait for L2, not HBM (L2 is emptied before each launch; the loop's
  // rounds wait one after another)
  if (!SA_NO_PF_WIN) {
  for (int i = tid; win && i < W * 5; i += 256) {
    int const j = i % W; // line i / W of the row wr[j]
    if (j < W - lo && W - 1 - j >= key0 && W - 1 - j < key1 &&
        (DRAFT_TAIL == 0 || wr[j] >= 0)) {
      auto const *row = V4 ? sa_v4_data(cache, wr[j]) : cache + (size_t)wr[j] * ROW;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 128 * (i / W)));
    }
  }
  }
  // what waits for nothing: the RoPE pairs at p (thread i < RD / 2: pair i,
  // into fs after the barrier), the head's sink (softmax thread: head tid /
  // 16)
  float2 fq;
  if (tid < RD / 2) {
    fq = reinterpret_cast<float2 const *>(freqs)[(size_t)p * (RD / 2) + tid];
  }
  // the head's sink (softmax thread tid / 16); a tile row past this task's heads reads head HL - 1's (its output is
  // dropped, and an in-range read keeps the load in the tensor)
  float const snk = sink[g * SA_HL<H> + (tid >> 4 < SA_HL<H> ? tid >> 4 : SA_HL<H> - 1)];
  __syncthreads(); // the ring area: the previous task on this SM is done with
                   // it
  if (tid < RD / 2) {
    fs[tid] = fq;
  }
  // the compressed list and its rows into L2 (each 3 lines of 128 B): graph
  // inputs (a Reuse layer) here, ready now; the list an indexer_topk's output
  // (CNODE) or the cache ckv_post's (CCNODE): after the inputs' wait of the
  // real pass. A split task: its pair's 128 (list positions i0 .. i0 + 127)
  int const i0 = SPLIT ? CK * (s - 1) : 0, i1 = SPLIT ? CK * s : NC;
  // pf: prefetch the selected cache rows into L2. True in the prologue (a Reuse layer: the rows are
  // warmed while q is on its way; a window task's rounds hide it). False when the caller stages the
  // pair immediately after (the full/reindex layers' pass loop): there the prefetch only duplicates
  // the cp.async row loads and asks L2 for full 128-B lines over 32-B-aligned 288-B rows (+33%).
  auto load_ids = [&](bool relaxed, bool pf = true) {
    for (int i = i0 + tid; i < i1; i += 256) {
      int const *a = cidx + (size_t)t * NC + i;
      int id;
      if (relaxed) {
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
                     : "=r"(id)
                     : "l"(a)
                     : "memory");
      } else {
        id = *a;
      }
      // the cache row of compressed position id; ids holds rows from here on
      int const r =
          id >= 0 ? cpages[(size_t)t * (CAP / SA_CPAGE) + id / SA_CPAGE] *
                            SA_CPAGE +
                        id % SA_CPAGE
                  : -1;
      ids[i] = r;
      if (pf && !SA_NO_PF_CK && r >= 0) {
        auto const *row = V4 ? sa_v4_data(ccache, r) : ccache + (size_t)r * SA_CROW;
#pragma unroll
        for (int k = 0; k < (V4 ? 5 : 3); k++) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(row + 128 * k));
        }
      }
    }
  };
  if constexpr (NC > 0 && !CNODE && !CCNODE) {
    if (!SPLIT || s > 0) {
      load_ids(false);
    }
  }
  if constexpr (BF16K) { // sa_bf16k below: the first pair's rows on their way
                         // during the window's rounds
    if (tid == 0) {
      mbar_init(su32(sm + SA_OFF_B), 1);
      mbar_init(su32(sm + SA_OFF_B) + 8, 1);
    }
    __syncthreads(); // ids
    if (g < NP) {
      sa_stage_k<128, V4>(ccache, ids, g, true, sm);
    }
  }
  // split, a Reuse layer's compressed pair: its K now, while q is on its way
  // (a Full layer's: once its list and rows are written, in the real pass)
  if constexpr (SPLIT && NC > 0) {
    if constexpr (!CNODE && !CCNODE) {
      if (s > 0) {
        __syncthreads(); // ids
#if SA_FP4_RAW_PIPE
        if constexpr (FP4_RAW_PIPE) {
          sa_fp4_raw_pipe(ccache, ids, s - 1, sm);
        } else {
#endif
        sa_stage_k<CK, V4>(ccache, ids, s - 1, true, sm);
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
#if SA_FP4_RAW_PIPE
        }
#endif
#ifdef STATIC_TIMING_BUILD
        // (measurement, 13.ar.90) start -> 47 is the pair's stage and its wait, 47 -> SA_MARK(0) the dequant
        SA_MARK(47)
#endif
#if SA_FP4_RAW_PIPE
        if constexpr (!FP4_RAW_PIPE)
#endif
        if constexpr (!V4_TILE) sa_unpack_k<CK, V4>(ccache, ids, s - 1, true, sm);
#ifdef STATIC_TIMING_BUILD
        __syncthreads();
        SA_MARK(48)
#endif
      }
    }
  }
#if SA_WINDOW_EARLY
  // (native_window_early) the rounds before the kv wait: all but the last one (the draft's tail keeps the old order:
  // its ring is the drafter's own). One copy of a round's code: the loop runs the early rounds, waits at the top of
  // the first round after them, and a task without rounds (not a window task) takes the wait alone.
  constexpr int SA_EARLY_R =
      (DRAFT_TAIL == 0 || (SA_DRAFT_WINDOW_EARLY && DRAFT_TAIL == 5))
          ? (SA_WROUND_HALF ? 0 : (key1 - key0) / 32 - 1)
          : 0;
  static_assert(T <= 32, "sparse_attn: SA_WINDOW_EARLY, a launch's rows are its first 32 list positions at most");
#else
  constexpr int SA_EARLY_R = 0;
#endif
#if DSV41_SA_TAIL_WARM
  constexpr bool SA_TAIL_WARM_OK = SPLIT && !WINDOW_CLUSTER && !LOCAL_SOFTMAX && !V4_TILE && !BF16K &&
                                 DRAFT_TAIL == 0 && !COMPACT_PARTIALS;
#if DSV41_SA_TAIL_FAC_OVERLAP && SA_TAIL_COMPACT
  // (D3) active only for the default warm split tail with the compact share, HL <= 8 and the
  // compact merge's <= 64 threads (see sa_tail_fac_ovl_v).
  constexpr bool SA_FAC_OVL =
      SA_TAIL_WARM_OK && !TILE_SOFTMAX && !COMPRESSED64 && SA_TAIL_COMPACT_ON &&
      sa_tail_fac_ovl_v<D, NS, HL, SA_TAIL_COMPACT_ON>;
#else
  constexpr bool SA_FAC_OVL = false;
#endif
  auto sa_dry_tail = [&] {
    if constexpr (SA_TAIL_WARM_OK) {
      if (warm) { // a cold task runs the whole dry pass anyway
        // (recovery fix) sa_unpack_k reads raw X in the split prologue, and
        // raw X aliases this helper's O. Publish every warp's completed unpack
        // reads before any warp overwrites O with the dry-tail stand-in.
        __syncthreads();
        int const q4 = tid & 3,
#if SA_TAIL_COMPACT
                  b0 = s * SA_TAIL_NB / NS, nb = (s + 1) * SA_TAIL_NB / NS - b0,
#else
                  b0 = s * NB / NS, nb = (s + 1) * NB / NS - b0,
#endif
                  qq = tid >> 2, act = qq < 4 * nb;
        int const gq = 4 * b0 + (act ? qq : 0), r = gq >> 4, gi = gq & 15;
        float *const os = reinterpret_cast<float *>(sm + SA_OFF_O);
        // the stand-in: this thread's pair of the share as 0 (an inactive thread's pair is the share's first, which the
        // active thread 0 zeroes); the denominator and the factors are the dry chain's own
        *reinterpret_cast<float4 *>(os + r * SA_OSLD + 32 * gi + 8 * q4) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4 *>(os + r * SA_OSLD + 32 * gi + 8 * q4 + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        SaTailCtx<D, NS, HL, BF16O, V4> cx{sm, part, mlb, out, sink, t, g, s,
#ifdef STATIC_TIMING_BUILD
                                         nullptr}; // no stamps from the dry run
#else
                                         nullptr};
#endif
        sa_tail_split<H, D, NS, HL, BF16O, V4
#if SA_TAIL_COMPACT
                       , SA_TAIL_COMPACT_ON
#endif
                       , SA_PART_DIRECT
                       , SA_FAC_OVL
                       >(cx, false, 0.f, 0.f);
      }
    }
  };
#else
  constexpr bool SA_FAC_OVL = false;
#endif
// K at list positions 0 .. W - 2 (earlier launches' rows): warp w positions
// w, w + 8, ..; lane l columns 16 l .. 16 l + 15 (scale byte l / 2); 0 for
// the unwritten slots. 4 rounds of 4 rows (a round's loads in flight
// together) on one copy of the code (unroll 1): this code runs once, cold,
// and its instruction fetch is most of its time
  auto sa_window_round = [&](int h) {
    uint4 v[4];
    uint32_t s[4];
    // (13.ar.91) SA_V4_PIPE: this round's 4 rows' loads issued before any of them is converted. As one row at a time
    // (sa_v4_load16 in the store loop below) a round is 4 dependent round trips: measured 3.6 us of the window's
    // 14.59, and 4 rows in flight make it one.
    uint4 pa[4], pb[4];
    uint32_t ps[4];
    int pid[4];
    (void)pa; (void)pb; (void)ps; (void)pid;
#if SA_V4_STAGE
#if SA_PROLOGUE_FAST
    // (SA_PROLOGUE_FAST) the non-V4 (e4m3) window rows staged the same way: cp.async of each row's 512 B (a lane's
    // 16 B) and its 16 scale bytes (lane 0) into SA_OFF_W, four rows in flight at once; the dequant reads them from
    // shared memory. Same bytes, same scale, same sa_dequant16 per row: the same values
    static_assert(SA_V4_STAGE && SA_WST_ROW >= D + D / 32, "SA_PROLOGUE_FAST: the window staging area");
    if constexpr (!V4) {
      char *const wst = sm + SA_OFF_W;
      uint32_t const wb = su32(wst);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int const li = w + 8 * (4 * h + i);
        if (li < W - 1 && li >= lo && (DRAFT_TAIL == 0 || wr[W - 1 - li] >= 0)) {
          int const id = wr[W - 1 - li];
          auto const *row = cache + (size_t)id * ROW;
          uint32_t const d = wb + (uint32_t)((w * 4 + i) * SA_WST_ROW);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 16 * l),
                       "l"(row + 16 * l)
                       : "memory");
          if (l == 0) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;" ::"r"(d + D),
                         "l"(row + D)
                         : "memory");
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
    }
#endif
    // (13.ar.153) the round's rows into SMEM first, all four copies in flight: cp.async writes the destination, so no
    // row is held in a register while the next one loads. A rope lane's 32 B are two copies; a row's 8 scale bytes
    // are one more, issued by its lane 0, which the __syncwarp after the wait publishes to the row's other lanes.
    if constexpr (V4) {
      char *const wst = sm + SA_OFF_W;
      char *const wsf = sm + SA_OFF_WF;
      uint32_t const wb = su32(wst), fb = su32(wsf);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        int const li = w + 8 * (4 * h + i);
        if (li < W - 1 && li >= lo) {
          int const id = wr[W - 1 - li];
          auto const *row = sa_v4_data(cache, id);
          uint32_t const d = wb + (uint32_t)((w * 4 + i) * SA_WST_ROW);
          if (l < 28) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 16 * l),
                         "l"(row + 16 * l)
                         : "memory");
            if (l == 0) {
              auto const *sf = row - (id % 128) * 576 + 128 * 576 + (id % 128) * 8;
              asm volatile("cp.async.ca.shared.global [%0], [%1], 8, 8;" ::"r"(
                               fb + (uint32_t)((w * 4 + i) * 8)),
                           "l"(sf)
                           : "memory");
            }
          } else {
            auto const *rope = row + 448 + (l - 28) * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                             d + 448 + (l - 28) * 32),
                         "l"(rope)
                         : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(
                             d + 448 + (l - 28) * 32 + 16),
                         "l"(rope + 16)
                         : "memory");
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
    }
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int const li = w + 8 * (4 * h + i);
      pid[i] = -1;
      if (li < W - 1 && li >= lo &&
          (DRAFT_TAIL == 0 || wr[W - 1 - li] >= 0)) {
        if constexpr (!V4) {
#if SA_PROLOGUE_FAST
          // staged above into SA_OFF_W
#else
          unsigned char const *row = cache + (size_t)wr[W - 1 - li] * ROW;
          v[i] = *reinterpret_cast<uint4 const *>(row + 16 * l);
          s[i] = row[D + l / 2];
#endif
        } else if (SA_V4_PIPE) {
          pid[i] = wr[W - 1 - li];
          sa_v4_issue(cache, pid[i], l, pa[i], pb[i], ps[i]);
        }
      }
    }
    if constexpr (V4) {
      if (!SA_V4_PIPE) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int const li = w + 8 * (4 * h + i);
          if (li < W - 1 && li >= lo) pid[i] = wr[W - 1 - li];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int const li = w + 8 * (4 * h + i);
      __nv_bfloat16 *dst = ks + li * SA_QLD + 16 * l;
      if (li < W - 1 && li >= lo &&
          (DRAFT_TAIL == 0 || wr[W - 1 - li] >= 0)) {
        if constexpr (V4) {
#if SA_V4_STAGE
          // (13.ar.153) out of the staged row: a shared-memory read instead of the dependent global load.
          char const *const st = sm + SA_OFF_W + (w * 4 + i) * SA_WST_ROW;
          if (l < 28) {
            sa_dequant16(*reinterpret_cast<uint4 const *>(st + 16 * l),
                         (uint32_t)(unsigned char)
                             *(sm + SA_OFF_WF + (w * 4 + i) * 8 + l / 4),
                         dst);
          } else {
            reinterpret_cast<uint4 *>(dst)[0] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32);
            reinterpret_cast<uint4 *>(dst)[1] =
                *reinterpret_cast<uint4 const *>(st + 448 + (l - 28) * 32 + 16);
          }
#else
          if (SA_V4_PIPE) sa_v4_place(pa[i], pb[i], ps[i], l, pid[i], dst);
          else sa_v4_load16(cache, pid[i], l, dst);
#endif
#if SA_PROLOGUE_FAST
        } else {
          char const *const st = sm + SA_OFF_W + (w * 4 + i) * SA_WST_ROW;
          uint4 const vv = *reinterpret_cast<uint4 const *>(st + 16 * l);
          uint32_t const ss = (uint32_t)(unsigned char)st[D + (l >> 1)];
          sa_dequant16(vv, ss, dst);
        }
#else
        } else sa_dequant16(v[i], s[i], dst);
#endif
      } else if (li < W - 1) {
        reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
#if SA_WINDOW_EARLY
  // SA_WINDOW_EARLY: the wait no longer precedes every window row -- the early rounds above it read older rows only
  // (native_window_early guard) ... only when none of the rows they load is written in this launch. The early rounds
  // (h < SA_EARLY_R, of any split) load, for every row t' of the launch, the cache rows wr[t'][j] with j in
  // [W - 32 SA_EARLY_R, W - 1] (list positions below 32 SA_EARLY_R; lo only removes some). This launch's kv_post
  // tasks write one row each: with KVP_LOC_FROM_POS the row tt W + p[tt] % W, otherwise the table's window_loc[tt],
  // which this task has no pointer to -- there the row of position p[tt], which is wr[tt][0] wherever the table keeps
  // its contract (wr[0] is the token's own row, as the comment at the table's read says; a padded row of the serving
  // fill has 0 for both). Any such row among the loaded ones: sa_early_n = 0, the original order (the wait, then
  // every round). The tables are the same for every task, so the choice is the same for all of a launch.
  int sa_early_n = 0;
#if SA_WIN_SPLIT_NI
  // (ar718 WSPLIT_NI) safe rows are list positions [0, W - T) (cache rows wr[t][T .. W-1]);
  // the T newest positions [W - T, W) are the rows a T-token launch can write. Scan every
  // token's safe rows against every token's written row (and the position-derived row with
  // KVP_LOC_FROM_POS); any match keeps the original wait-then-all-rows order.
  if constexpr (DRAFT_TAIL == 0 || (DRAFT_TAIL == 5 && SA_DRAFT_WINDOW_EARLY)) {
    if (win && !V4_TILE) {
      static_assert(T < W, "sparse_attn (SA_WIN_SPLIT_NI): T < W");
      constexpr int SA_SJ = W - T;
      int sa_bad = 0;
      int own[T];
#pragma unroll
      for (int tt = 0; tt < T; ++tt) own[tt] = wrows[(size_t)tt * W];
#if SASS5_SA_EARLY_GUARD
      {
        // incremental e / SA_SJ and e % SA_SJ (e = tid + 256 k): one initial
        // division per thread, then a fixed step (256 = q*EJ + r, one subtract)
        int ej = tid / SA_SJ, eo = tid - ej * SA_SJ;
        for (int e = tid; e < T * SA_SJ; e += 256) {
          int const r = wrows[(size_t)ej * W + T + eo];
          for (int tt = 0; tt < T; ++tt) {
#if KVP_LOC_FROM_POS
            sa_bad |= (r == own[tt]) | (r == tt * W + pos[tt] % W);
#else
            sa_bad |= (r == own[tt]);
#endif
          }
          ej += 256 / SA_SJ;
          eo += 256 % SA_SJ;
          if (eo >= SA_SJ) {
            eo -= SA_SJ;
            ++ej;
          }
        }
      }
#else
      for (int e = tid; e < T * SA_SJ; e += 256) {
        int const r = wrows[(size_t)(e / SA_SJ) * W + T + (e % SA_SJ)];
        for (int tt = 0; tt < T; ++tt) {
#if KVP_LOC_FROM_POS
          sa_bad |= (r == own[tt]) | (r == tt * W + pos[tt] % W);
#else
          sa_bad |= (r == own[tt]);
#endif
        }
      }
#endif
      sa_early_n = __syncthreads_and(sa_bad == 0) ? 1 : 0;
    }
  }
#else
  if constexpr (SA_EARLY_R > 0) {
    if (win && !V4_TILE) {
      constexpr int SA_EJ = 32 * SA_EARLY_R; // a row's list positions the early rounds load
      int sa_bad = 0;
      int own[T];
#pragma unroll
      for (int tt = 0; tt < T; ++tt) own[tt] = wrows[(size_t)tt * W];
#if SASS5_SA_EARLY_GUARD
      {
        int ej = tid / SA_EJ, eo = tid - ej * SA_EJ;
        for (int e = tid; e < T * SA_EJ; e += 256) {
          int const r = wrows[(size_t)ej * W + (W - SA_EJ) + eo];
          for (int tt = 0; tt < T; ++tt) {
#if KVP_LOC_FROM_POS
            sa_bad |= (r == own[tt]) | (r == tt * W + pos[tt] % W);
#else
            sa_bad |= (r == own[tt]);
#endif
          }
          ej += 256 / SA_EJ;
          eo += 256 % SA_EJ;
          if (eo >= SA_EJ) {
            eo -= SA_EJ;
            ++ej;
          }
        }
      }
#else
      for (int e = tid; e < T * SA_EJ; e += 256) {
        int const r = wrows[(size_t)(e / SA_EJ) * W + (W - SA_EJ) + e % SA_EJ];
        for (int tt = 0; tt < T; ++tt) {
#if KVP_LOC_FROM_POS
          sa_bad |= (r == own[tt]) | (r == tt * W + pos[tt] % W);
#else
          sa_bad |= (r == own[tt]);
#endif
        }
      }
#endif
      sa_early_n = __syncthreads_and(sa_bad == 0) ? SA_EARLY_R : 0;
    }
  }
#endif
  auto sa_kv_wait = [&] {
#ifdef SA_SHARED_RING
  // (draft, DRAFT_TAIL > 0) the draft's window rows wr[0..W-1] are history rows of earlier launches (the shared ring);
  // this launch's kv_post tasks write the tail rows W..W+4 only (draft_rows), read by pair 1. So the draft skips this
  // wait before the window rounds and takes it right before sa_draft_tail_rows: the window loads and the q poll overlap
  // the kv_post tasks. Same bytes, same order of every real load (bit-identical).
  if constexpr (DRAFT_TAIL == 0) {
  // (fix 2026-12-10, 13.ar.278) A VERIFY'S STAGED ROWS MAKE wr[1..] THIS LAUNCH'S TOO. The loop below loads
  // wr[1 .. W-2] as "earlier launches' rows" -- correct for a decode step, whose only same-launch row is wr[0]
  // -- and the kv wait lives further down, right before wr[0]'s own load. A verify block stages several rows in
  // one launch, so row t reads peers' staged KV through wr[1..]: without this wait those loads race the peer's
  // kv_post (measured: with both rows' KV bytes verified correct, row 1 exact and row 2 off by 0.398 relRMS in
  // L0's attention). Wait for every row's kv_post HERE, before any window row is loaded.
#if SA_PROLOGUE_FAST
  // (SA_PROLOGUE_FAST) the T token counters polled in parallel: lane _tt < T waits for token _tt's; the same
  // counter, target and acquire load per word; the block barrier below orders the data as before
  static_assert(T <= 32, "SA_PROLOGUE_FAST: one lane a token");
  if (tid < T) {
    if (win) cnt_wait(kv_cnt + tid, 1);          // (batch17) window reads kv_post rows
    else if constexpr (NC > 0 && CCNODE) cnt_wait(cc_cnt + tid, 1); // compressed reads ckv_post rows
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 22, tid == 0); // (prologue probe) kv counters all seen
#endif
  }
#else
  if (tid == 0) {
    if (win) {
      for (int _tt = 0; _tt < T; ++_tt) cnt_wait(kv_cnt + _tt, 1);
    } else if constexpr (NC > 0 && CCNODE) {
      // (batch17) compressed pair reads ckv_post rows only
      for (int _tt = 0; _tt < T; ++_tt) cnt_wait(cc_cnt + _tt, 1);
    }
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 22, true); // (prologue probe) kv counters all seen by thread 0
#endif
  }
#endif
  __syncthreads();
#endif
  }
  };
#if SA_WIN_SPLIT_NI
  constexpr int SA_WS_SAFE = W - T; // the guard asserted T < W
  if constexpr (!V4_TILE) {
    if (win) {
      if (sa_early_n) { // safe rows before the kv wait, the T newest positions after it
        sa_window_rows<W, D, RD, V4, (DRAFT_TAIL > 0)>(sm, cache, wr, lo, ks, 0, SA_WS_SAFE);
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 17, threadIdx.x == 0);
#endif
#if DSV41_SA_TAIL_WARM
        sa_dry_tail();
#endif
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 20, threadIdx.x == 0);
#endif
        sa_kv_wait();
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 21, threadIdx.x == 0);
#endif
        sa_window_rows<W, D, RD, V4, (DRAFT_TAIL > 0)>(sm, cache, wr, lo, ks, SA_WS_SAFE, W - 1);
      } else { // guard match (padded/multi-request/draft): the original wait then all rows
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 17, threadIdx.x == 0);
#endif
#if DSV41_SA_TAIL_WARM
        sa_dry_tail();
#endif
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 20, threadIdx.x == 0);
#endif
        sa_kv_wait();
#ifdef WS_ON
        WS_PAT(stamp ? stamp + 2 : nullptr, 21, threadIdx.x == 0);
#endif
        sa_window_rows<W, D, RD, V4, (DRAFT_TAIL > 0)>(sm, cache, wr, lo, ks, 0, W - 1);
      }
    }
  }
  if (V4_TILE || !win) {
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 17, threadIdx.x == 0);
#endif
#if DSV41_SA_TAIL_WARM
    sa_dry_tail();
#endif
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 20, threadIdx.x == 0);
#endif
    sa_kv_wait();
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 21, threadIdx.x == 0);
#endif
  }
#ifdef WS_ON
  WS_PAT(stamp ? stamp + 2 : nullptr, 23, threadIdx.x == 0);
#endif
#else
#pragma unroll 1
  for (int h = key0 / 32; !V4_TILE && win &&
       h < key0 / 32 + (SA_WROUND_HALF ? 1 : (key1 - key0) / 32); h++) {
    if (h == key0 / 32 + sa_early_n) { // sa_early_n rounds before the wait (0: the original order)
#ifdef WS_ON
      WS_PAT(stamp ? stamp + 2 : nullptr, 17, threadIdx.x == 0); // (prologue probe) before the tail stand-in
#endif
#if DSV41_SA_TAIL_WARM
      sa_dry_tail();
#endif
#ifdef WS_ON
      WS_PAT(stamp ? stamp + 2 : nullptr, 20, threadIdx.x == 0); // (prologue probe) tail stand-in done
#endif
      sa_kv_wait();
#ifdef WS_ON
      WS_PAT(stamp ? stamp + 2 : nullptr, 21, threadIdx.x == 0); // (prologue probe) kv wait passed
#endif
    }
    sa_window_round(h);
  }
  if (V4_TILE || !win) {
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 17, threadIdx.x == 0); // (prologue probe) before the tail stand-in
#endif
#if DSV41_SA_TAIL_WARM
    sa_dry_tail();
#endif
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 20, threadIdx.x == 0); // (prologue probe) tail stand-in done
#endif
    sa_kv_wait();
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 21, threadIdx.x == 0); // (prologue probe) kv wait passed
#endif
  }
#ifdef WS_ON
  WS_PAT(stamp ? stamp + 2 : nullptr, 23, threadIdx.x == 0); // (prologue probe) window rounds done
#endif
#endif
#else
#if DSV41_SA_TAIL_WARM
  sa_dry_tail(); // (no early rounds in this build): at the task's entry, before its rounds and its waits
#endif
#ifdef SA_SHARED_RING
  // (fix 2026-12-10, 13.ar.278) A VERIFY'S STAGED ROWS MAKE wr[1..] THIS LAUNCH'S TOO. The loop below loads
  // wr[1 .. W-2] as "earlier launches' rows" -- correct for a decode step, whose only same-launch row is wr[0]
  // -- and the kv wait lives further down, right before wr[0]'s own load. A verify block stages several rows in
  // one launch, so row t reads peers' staged KV through wr[1..]: without this wait those loads race the peer's
  // kv_post (measured: with both rows' KV bytes verified correct, row 1 exact and row 2 off by 0.398 relRMS in
  // L0's attention). Wait for every row's kv_post HERE, before any window row is loaded.
#if SA_PROLOGUE_FAST
  // (SA_PROLOGUE_FAST) the T token counters polled in parallel: lane _tt < T waits for token _tt's; the same
  // counter, target and acquire load per word; the block barrier below orders the data as before
  static_assert(T <= 32, "SA_PROLOGUE_FAST: one lane a token");
  if (tid < T) {
    if (win) cnt_wait(kv_cnt + tid, 1);          // (batch17) window reads kv_post rows
    else if constexpr (NC > 0 && CCNODE) cnt_wait(cc_cnt + tid, 1); // compressed reads ckv_post rows
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 22, tid == 0); // (prologue probe) kv counters all seen
#endif
  }
#else
  if (tid == 0) {
    if (win) {
      for (int _tt = 0; _tt < T; ++_tt) cnt_wait(kv_cnt + _tt, 1);
    } else if constexpr (NC > 0 && CCNODE) {
      // (batch17) compressed pair reads ckv_post rows only
      for (int _tt = 0; _tt < T; ++_tt) cnt_wait(cc_cnt + _tt, 1);
    }
#ifdef WS_ON
    WS_PAT(stamp ? stamp + 2 : nullptr, 22, true); // (prologue probe) kv counters all seen by thread 0
#endif
  }
#endif
  __syncthreads();
#endif
#pragma unroll 1
  for (int h = key0 / 32 + SA_EARLY_R; !V4_TILE && win &&
       h < key0 / 32 + (SA_WROUND_HALF ? 1 : (key1 - key0) / 32); h++) {
    sa_window_round(h);
  }
#endif
#if DSV41_SA_NEWROW_EARLY
  // (DSV41_SA_NEWROW_EARLY) the newest row now, for a warm task: the kv wait has passed (above, for a window task:
  // inside the rounds when the ring is shared), so the row is this launch's; its round trip is then behind the q
  // poll and the q gather. The block is the real pass's own (the same loads, the same dequant, the same place in
  // ks). A cold task keeps the original order: its dry pass writes the zero stand-in into this row before the
  // pass loop, so the real pass loads the row itself (below).
  auto sa_newest_row = [&] {
    if (!V4_TILE && newest && w == 0) {
      if (DRAFT_TAIL > 0 && (lo == W || wr[0] < 0)) {
        auto *dst = ks + (W - 1) * SA_QLD + 16 * l;
        reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
      } else if constexpr (V4) {
        sa_v4_load16(cache, wr[0], l, ks + (W - 1) * SA_QLD + 16 * l);
      } else {
        unsigned char const *row = cache + (size_t)wr[0] * ROW;
        uint4 const v = ld16_relaxed(row + 16 * l);
        uint4 const sv = ld16_relaxed(row + D);
        int const b = l / 2; // the scale byte
        uint32_t const sw = b < 4 ? sv.x : b < 8 ? sv.y : b < 12 ? sv.z : sv.w;
        sa_dequant16(
            v, (sw >> (8 * (b & 3))) & 0xFFu, ks + (W - 1) * SA_QLD + 16 * l);
      }
    }
  };
  if (warm && DRAFT_TAIL == 0) { // (the draft's own tail keeps its order)
#ifndef SA_SHARED_RING
    // the per-token protocol (no shared ring): the real pass's own wait, moved ahead of the load
    if (newest && !V4_TILE) {
      if (tid == 0) {
        cnt_wait(kv_cnt + t, 1);
      }
      __syncthreads();
    }
#endif
    sa_newest_row();
  }
#endif
  // sa_bf16k: the compressed rows dequantized once per token, while q is on
  // its way: task (t, g) the pairs c = g, g + H / 16,
  // .. of token t's list (H 64: one each) -> kbf [T][NC][SA_QLD] bf16 (rows
  // laid out as in ks: a pair's half one bulk copy), then the pair's flag (the
  // node's counter 1 + NP t + c) += 1. The node's other tasks of token t run at
  // the same time (concurrent_along_axis 1): the pair loop's copies wait for
  // the flags
  if constexpr (BF16K) {
#pragma unroll 1
    for (int c = g; c < NP; c += H / SA_HL<H>) {
      if (c != g) { // (pair g's: staged before the window's rounds)
        sa_stage_k<128, V4>(ccache, ids, c, true, sm);
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
      __syncthreads();
      sa_unpack_k<128, V4>(ccache, ids, c, true, sm, kbf + ((size_t)t * NC + 128 * c) * SA_QLD);
      // the stores before the readers' bulk copies (the async proxy)
      asm volatile("fence.proxy.async.global;" ::: "memory");
      __syncthreads(); // every thread's stores; the staging area free again
      if (tid == 0) {
        cnt_add(done_cnt + 1 + NP * t + c, 1);
      }
    }
  }
  // the dry pass's stand-ins: q and the new K row 0 (S = 0 or -inf, P = 1 or
  // 0: every value finite, so the dry pass takes the real pass's code paths,
  // not expf's or the division's slow paths)
  if (!warm) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int const i = tid + 256 * k, r = i >> 6, c = (i & 63) * 8;
      *reinterpret_cast<uint4 *>(qs + r * SA_QLD + c) = make_uint4(0, 0, 0, 0);
    }
    if (newest && tid < D / 8) {
      *reinterpret_cast<uint4 *>(ks + (W - 1) * SA_QLD + 8 * tid) =
          make_uint4(0, 0, 0, 0);
    }
    if constexpr (SPLIT && (CNODE || CCNODE)) { // K not here yet: zeros
      for (int i = tid; !win && i < 128 * (D / 8); i += 256) {
        *reinterpret_cast<uint4 *>(ks + (i >> 6) * SA_QLD + (i & 63) * 8) =
            make_uint4(0, 0, 0, 0);
      }
    }
  }
#ifdef STATIC_TIMING_BUILD
  __syncthreads();
  SA_MARK(0)
#endif
  // pass 0 (only when the code is cold: !warm, this node's first task on the
  // SM) is the dry pass: S, softmax, P V and the tail on the stand-ins above,
  // no global loads or stores. One
  // copy of the code for both passes (unroll 1): pass 0 loads the
  // instructions pass 1 runs while the inputs are on their way
#pragma unroll 1
  for (int pass = warm ? 1 : -SA_EXTRA_DRY; pass < 2; pass++) {
    bool const real = pass == 1;
    // q from wq_b's parts, before the kv wait (a Full layer's compressed
    // pair: before its list's wait too; q usually comes before the top-k)
    sa_q_parts<H, D, RD, QP, !SPLIT>(q, freqs, qs, t, g, p, real);
    if (real) {
      SA_MARK(10)
    } else {
      SA_DMARK(30) // (measurement: the dry pass, after its q loads; 33 its S,
                  // 34 its softmax, 38 its P V)
    }
    // split, a Full layer's compressed pair: its K, once its list and rows
    // are written
    if constexpr (SPLIT && (CNODE || CCNODE)) {
      if (!win) {
        if (real) {
          if (tid == 0) {
            if constexpr (CNODE) {
              cnt_wait(ci_cnt + t, 1); // indexer_topk wrote token t's list
            }
          }
          __syncthreads();
          SA_MARK(19)
          load_ids(CNODE, false);
        }
        __syncthreads(); // ids
#if SA_FP4_RAW_PIPE
        if constexpr (FP4_RAW_PIPE) {
          if (real) sa_fp4_raw_pipe(ccache, ids, s - 1, sm);
        } else {
#endif
        sa_stage_k<CK, V4>(ccache, ids, s - 1, real, sm);
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
#if SA_FP4_RAW_PIPE
        }
#endif
        if (real) {
          SA_MARK(20)
          SA_MARK(47)
        }
#if SA_FP4_RAW_PIPE
        if constexpr (!FP4_RAW_PIPE)
#endif
        if constexpr (!V4_TILE) sa_unpack_k<CK, V4>(ccache, ids, s - 1, real, sm);
      }
    }
    if (real) {
      if (tid == 0) {
#if DSV41_SA_NEWROW_EARLY
        // (DSV41_SA_NEWROW_EARLY) a warm task's newest row was loaded after the kv wait that precedes it (the rounds' one,
        // or its own when no ring is shared): the wait below would only re-read the counters, one acquire a round trip
        // draft: the window's newest row wr[0] is a history row too (the tail wait covers the draft rows below)
        bool const sa_rewait = (!warm || V4_TILE) && DRAFT_TAIL == 0;
#else
        constexpr bool sa_rewait = true;
#endif
        if (newest && sa_rewait) {
#ifdef SA_SHARED_RING
          for (int _tt = 0; _tt < T; ++_tt) cnt_wait(kv_cnt + _tt, 1);  // every row of the verify
#else
          cnt_wait(kv_cnt + t, 1); // kv_post wrote row p % W
#endif
        }
        if constexpr (NC > 0 && CNODE && !SPLIT) {
          cnt_wait(ci_cnt + t, 1); // indexer_topk wrote token t's list
        }
        if constexpr (NC > 0 && CCNODE && !SPLIT) {
          cnt_wait(cc_cnt + t, 1); // ckv_post wrote token t's new row
        }
      }
      __syncthreads();
      SA_MARK(1)
      if constexpr (NC > 0 && (CNODE || CCNODE) && !SPLIT) { // before the
                                                             // barrier ahead
                                                             // of pair 0
        load_ids(CNODE, false);
      }
      // K at list position W - 1: wr[0], this launch's row (warp 0;
      // relaxed loads: the row shares 128-B lines with rows read above, maybe
      // in L1)
#if DSV41_SA_NEWROW_EARLY
      if (!warm || DRAFT_TAIL > 0) { // (DSV41_SA_NEWROW_EARLY) a warm task loaded it above, before the q poll
        sa_newest_row();
      }
#else
      if (!V4_TILE && newest && w == 0) {
        if (DRAFT_TAIL > 0 && (lo == W || wr[0] < 0)) {
          auto *dst = ks + (W - 1) * SA_QLD + 16 * l;
          reinterpret_cast<uint4 *>(dst)[0] = make_uint4(0, 0, 0, 0);
          reinterpret_cast<uint4 *>(dst)[1] = make_uint4(0, 0, 0, 0);
        } else if constexpr (V4) {
          sa_v4_load16(cache, wr[0], l, ks + (W - 1) * SA_QLD + 16 * l);
        } else {
          unsigned char const *row = cache + (size_t)wr[0] * ROW;
          uint4 const v = ld16_relaxed(row + 16 * l);
          uint4 const sv = ld16_relaxed(row + D);
          int const b = l / 2; // the scale byte
          uint32_t const sw = b < 4 ? sv.x : b < 8 ? sv.y : b < 12 ? sv.z : sv.w;
          sa_dequant16(
              v, (sw >> (8 * (b & 3))) & 0xFFu, ks + (W - 1) * SA_QLD + 16 * l);
        }
      }
#endif
    }
#if DSV41_SA_NEWROW_EARLY
    // (barrier trim) warm verify tasks write nothing between the first barrier and pair 0
    if (!((!(NC > 0 && !SPLIT)) && warm && DRAFT_TAIL == 0)) __syncthreads();
#else
    __syncthreads();
#endif
    if (real) {
      SA_MARK(2)
    } else {
      SA_DMARK(31) // (measurement: the dry pass, its stand-in row and q in shared memory)
    }
    // the list in pairs of 64-position blocks (the official's blocks, in
    // order): pair 0 the window (K in ks since the prologue), pair c > 0 the
    // compressed rows of list positions 128 (c - 1) .. + 127 (ids), K
    // dequantized into ks after the previous pair's P V (sa_bf16k: copied from
    // kbf, half 0 during block 1's P V, half 1 after it). Per head the running
    // max mr (from -1e30) and sum sr carry from pair to pair, O in acc
    float acc[8][4] = {};
    float mr = -1.0e30f, sr = 0.f; // the softmax thread's head's
    float bs0 = 0.f, bs1 = 0.f;    // (split: the pair's block sums)
    // (split: pair s alone, its K in ks since the prologue or the pass start)
    int const first = SPLIT && !WINDOW64 ? s : 0;
    int const npair = SPLIT ? first + 1 : 1 + (DRAFT_TAIL > 0 ? 1 :
                                               (real ? NC / 128 : (NC > 0 ? 1 : 0)));
#pragma unroll 1
    for (int pr = first; pr < npair; pr++) {
      if constexpr (!BF16K && DRAFT_TAIL == 0) {
        if (pr + 1 < npair) { // the next pair's rows: raw bytes into the
                              // staging area (cp.async: no registers held)
          sa_stage_k<128, V4>(ccache, ids, pr, real, sm);
        }
      }
      if (!real && pr == 0) {
        SA_DMARK(35) // (measurement: the dry pass, the next pair's rows issued)
      }
      // S = q K^T x scale, warp w pair positions 16 w .. 16 w + 15 (2 n8
      // tiles); -inf where the list holds nothing (an unwritten window slot,
      // a compressed id -1)
#ifdef DSV41_SA_V4_SWAPAB_TILE
      if constexpr (V4_TILE) {
        sa_v4_swapab_tile(pr == 0 ? cache : ccache,
                          pr == 0 ? wr : ids + CK * (pr - 1), pr == 0,
                          qs, ss, sm, tb, __int_as_float(SCALE_BITS),
                          pr == 0 ? max(lo, key0) : 0, pr == 0 ? key1 : CK);
      } else
#elif defined(DSV41_SA_V4_SWAPAB_QK)
      if constexpr (V4 && HL == 8 && !BF16K) {
        if (real) {
          sa_v4_swapab_qk(ks, qs, ss, sm, tb, __int_as_float(SCALE_BITS),
                          pr == 0 ? max(lo, key0) : 0, pr == 0 ? key1 : CK,
                          pr == 0 ? nullptr : ids + CK * (pr - 1));
        }
      }
      if (!(V4 && HL == 8 && !BF16K && real))
#endif
#if !SA_TIME_NOQK
      {
        // keys per warp: 32 (warps 0..3, q's fragments read 4 times, not 8)
        // without an indexer list or a compressed row written this launch;
        // 16 (all 8 warps) with them (that layer's kernel spills with 32)
        constexpr int KW = (CNODE || CCNODE) ? 16 : 32;
        constexpr int NT = KW / 8; // the warp's n8 tiles
        bool const sw = KW * w < 128;
        bool const compact = COMPRESSED64 && !win;
        bool const owns = (!WINDOW64 || (KW * w >= key0 && KW * w < key1)) &&
                          (!compact || KW * w < CK);
        float acc_s[NT][4] = {};
        if constexpr (BF16K) { // warp w's rows: half KW w / 64 of the copy
          if (real && pr > 0 && sw) {
            mbar_wait(su32(sm + SA_OFF_B) + 8 * (KW * w / 64), (pr - 1) & 1);
          }
        }
        bool const draft_p1 = DRAFT_TAIL > 0 && pr > 0;
        if (sw && owns && (pr > 0 || KW * w + KW - 1 >= lo) &&
            (!draft_p1 || w == 0)) {
          uint32_t const qa = su32(qs) + ((l & 15) * SA_QLD + (l >> 4) * 8) * 2;
          uint32_t const kb =
              su32(ks) + ((KW * w + (l >> 4) * 8 + (l & 7)) * SA_QLD +
                          ((l >> 3) & 1) * 8) *
                             2;
#pragma unroll 8
          for (int k = 0; k < D / 16; k++) {
            uint32_t a[4];
            sa_ldsm_x4(qa + k * 32, a);
            if constexpr (DRAFT_TAIL > 0) {
              if (draft_p1) { // pair 1: keys 0..4 live, only the first n8 tile
                uint32_t b[4];
                sa_ldsm_x4(kb + k * 32, b);
                sa_mma(acc_s[0], a, b[0], b[1]);
                continue;
              }
            }
#pragma unroll
            for (int tp = 0; tp < NT / 2; tp++) {
              uint32_t b[4];
              sa_ldsm_x4(kb + (tp * 16 * SA_QLD + k * 16) * 2, b);
              sa_mma(acc_s[2 * tp], a, b[0], b[1]);
              sa_mma(acc_s[2 * tp + 1], a, b[2], b[3]);
            }
          }
        }
        if (!real && pr == 0) {
          SA_DMARK(32) // (measurement: the dry pass, thread 0's warp's S tiles done)
        }
        float const scale = __int_as_float(SCALE_BITS);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          if (!sw) {
            break;
          }
          int const li = KW * w + 8 * j + 2 * qd;
          bool v0 = owns && li >= lo, v1 = owns && li + 1 >= lo;
          if constexpr (DRAFT_TAIL > 0) {
            if (pr == 0) {
              v0 = v0 && wr[W - 1 - li] >= 0;
              v1 = v1 && wr[W - 2 - li] >= 0;
            } else {
              v0 = owns && li < DRAFT_TAIL && dr[li] >= 0;
              v1 = owns && li + 1 < DRAFT_TAIL && dr[li + 1] >= 0;
            }
          } else if (pr > 0) {
            v0 = owns && ids[CK * (pr - 1) + li] >= 0;
            v1 = owns && ids[CK * (pr - 1) + li + 1] >= 0;
          }
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            float2 v;
            v.x = v0 ? __fmul_rn(acc_s[j][2 * hh], scale) : NEG_INF;
            v.y = v1 ? __fmul_rn(acc_s[j][2 * hh + 1], scale) : NEG_INF;
            *reinterpret_cast<float2 *>(ss + (gr + 8 * hh) * SA_SLD + li) = v;
          }
        }
      }
#endif
      __syncthreads();
#ifdef WS_ON
      if (real) {
        SA_MARK(21) // wait-split: this pair's S = q K^T done (any split)
      }
#endif
      if (real && pr == 0) {
        SA_MARK(3)
      }
      if (!real && pr == 0) {
        SA_DMARK(33)
      }
      if (real && pr == 1) {
        SA_MARK(11)
      }
      // softmax: thread (head r, block b, key half wh, lane quarter qd) takes
      // the block's positions 32 wh + 2 qd + 8 k + e (k < 4, e < 2), as the
      // official's lane: its 8 values in order e = 0 then 1, k = 0..3. m1, m2:
      // the running max after the pair's blocks 0, 1; the rescales
      // sc0 = exp(mr - m1) (O and the sum before block 0), sc1 = exp(m1 - m2)
      {
        int const r = tid >> 4, b = (tid >> 3) & 1, wh = (tid >> 2) & 1;
        int const base = 64 * b + 32 * wh + 2 * qd;
        int const sa_s = s; // this split's index (the outer s; the sum accumulator below shadows s)
        float x[8];
#pragma unroll
        for (int k = 0; k < 4; k++) {
          float2 const v =
              *reinterpret_cast<float2 const *>(ss + r * SA_SLD + base + 8 * k);
          x[k] = v.x;
          x[4 + k] = v.y;
        }
        float mx = x[0];
#pragma unroll
        for (int i = 1; i < 8; i++) {
          mx = fmaxf(mx, x[i]);
        }
        for (int d = 1; d < 8; d <<= 1) { // the block's 8 threads of head r
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        }
        float mo = __shfl_xor_sync(0xffffffffu, mx, 8); // the other block
        if constexpr (TILE_SOFTMAX) {
          mx = fmaxf(mx, mo);
          mo = mx;
        }
        if constexpr (WINDOW_CLUSTER) {
          if (real && !TILE_SOFTMAX) {
            if ((tid & 15) == 0) {
              cl_ml[4 * r] = mx;
              cl_ml[4 * r + 1] = mo;
            }
            __syncthreads();
            cluster_sync();
            if constexpr (!TILE_SOFTMAX) {
              if (s == 1) mr = fmaxf(mr, peer_float(cl_ml + 4 * r));
            }
          }
        } else if constexpr (LOCAL_SOFTMAX) {
          if (real && (tid & 15) == 0) {
            *reinterpret_cast<float2 *>(pml + (s * SA_HPT + r) * 4) = make_float2(mx, mo);
          }
        } else if constexpr (SPLIT) { // the running max before this pair: the earlier
                               // pairs' block maxima (tasks (t, g, 0 .. s - 1))
          if (real) {
            if ((tid & 15) == 0) { // (b = 0: mx block 0's, mo block 1's)
              *reinterpret_cast<float2 *>(pml + (s * SA_HPT + r) * 4) =
                  make_float2(mx, mo);
            }
            // the earlier pairs' maxima of head r, polled (all loads of a
            // round in flight) until written (a max is never 0xFFFFFFFF)
            // Each warp owns two heads. For the optional path, lane 0 of
            // each 16-lane group does the original ordered maxima fold.
            // All lanes still use the same normalization and P/V arithmetic.
            if (!SA_HEAD_MAX_POLL || (tid & 15) == 0) {
              float2 v[NS - 1];
              bool ok[NS - 1];
#pragma unroll
              for (int c = 0; c < NS - 1; c++) {
                ok[c] = c >= s;
              }
              bool all;
              do {
                all = true;
#pragma unroll
                for (int c = 0; c < NS - 1; c++) {
                  if (!ok[c]) {
                    asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];"
                                 : "=f"(v[c].x), "=f"(v[c].y)
                                 : "l"(pml + (c * SA_HPT + r) * 4));
                  }
                }
#pragma unroll
                for (int c = 0; c < NS - 1; c++) {
                  if (!ok[c]) {
                    ok[c] = validf(v[c].x) && validf(v[c].y);
                  }
                  all = all && ok[c];
                }
              } while (!all);
#pragma unroll
              for (int c = 0; c < NS - 1; c++) {
                if (c < s) {
                  mr = fmaxf(mr, fmaxf(v[c].x, v[c].y));
                }
              }
            }
            if constexpr (SA_HEAD_MAX_POLL) {
              mr = __shfl_sync(0xffffffffu, mr, 0, 16);
            }
          }
        }
        float const m1 = fmaxf(mr, b ? mo : mx), m2 = fmaxf(m1, b ? mx : mo);
        float const mb = b ? m2 : m1;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          x[i] = expf(__fsub_rn(x[i], mb));
          s = __fadd_rn(s, x[i]);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
          auto const hi = __floats2bfloat162_rn(x[k], x[4 + k]);
#ifdef DSV41_SA_V4_SWAPAB_PV
          if constexpr (V4_TILE) {
            int const c = (base & 63) + 8 * k;
            auto *slot = sm + SA_TILE_Q + 2 * b * SA_PV_PLANE +
                         sa_v4_tile_offset(16, r, c) + (c & 7) * 2;
            auto const f = __bfloat1622float2(hi);
            *reinterpret_cast<__nv_bfloat162 *>(slot) = hi;
            *reinterpret_cast<__nv_bfloat162 *>(slot + SA_PV_PLANE) =
                __floats2bfloat162_rn(x[k] - f.x, x[4 + k] - f.y);
          } else
#endif
          {
            *reinterpret_cast<__nv_bfloat162 *>(ps + r * SA_PLD + base + 8 * k) = hi;
#if DSV41_SA_PV_COMPENSATE
            // P is carried at ~16 bits through the PV product, as the reference
            // does: p_lo = (prob - float(p_hi)) rounded to bf16 as well
            auto const f = __bfloat1622float2(hi);
            *reinterpret_cast<__nv_bfloat162 *>(pl + r * SA_PLD + base + 8 * k) =
                __floats2bfloat162_rn(x[k] - f.x, x[4 + k] - f.y);
#endif
          }
        }
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4)); // 2 key halves
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2)); // lane quarters
        s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
        float const so = __shfl_xor_sync(0xffffffffu, s, 8);
        float const sum0 = b ? so : s, sum1 = b ? s : so;
        bs0 = sum0;
        bs1 = sum1;
        if constexpr (SA_FAC_OVL) {
          // (D3) publish this pair's block sums now, ~PV before the tail needs them: the same
          // thread (tid & 15) == 0 of each live head that stored them in the tail, the same
          // values (sum0/sum1 -> bs0/bs1), the same pml slot (already 0xFF-filled, data-as-flag).
          if (real && (tid & 15) == 0 && r < HL) {
            *reinterpret_cast<float2 *>(pml + (sa_s * SA_HPT + r) * 4 + 2) =
                make_float2(sum0, sum1);
          }
        }
        float const sc0 = expf(__fsub_rn(mr, m1)),
                    sc1 = expf(__fsub_rn(m1, m2));
        sr = __fmaf_rn(__fmaf_rn(sr, sc0, sum0), sc1, sum1);
        mr = m2;
        if ((tid & 15) == 0) {
          rs[4 * r] = sc0;
          rs[4 * r + 1] = sc1;
          rs[4 * r + 2] = __fadd_rn(sr, expf(__fsub_rn(snk, mr))); // the last
                                                                   // pair's
        }
#ifdef DSV41_SA_NANDBG
        // Diagnosis only: say why the sum blew up. mr still -1e30 after the pairs = every block was skipped
        // (window li < lo, compressed id -1); sum0 0 with mr finite = the exp() underflowed. S0/S7 are the raw
        // logits of this thread's first 8 positions (a NaN there says q or K is NaN, not the softmax).
        if (real && (tid & 15) == 0 && !(sr < 1e30f)) {
          float const *const sv = ss + r * SA_SLD + base;
          printf("[sa_nan] t %d g %d r %d p %d lo %d NC %d npair %d split %d: mr %.9g sr %.9g sum0 %.9g "
                 "sum1 %.9g m1 %.9g m2 %.9g snk %.9g S0 %.9g S7 %.9g\n",
                 t, g, r, p, lo, NC, npair, SPLIT ? 1 : 0, mr, sr, sum0, sum1, m1, m2, snk, sv[0], sv[7]);
        }
#endif
      }
      __syncthreads();
#ifdef WS_ON
      if (real) {
        SA_MARK(22) // wait-split: this pair's softmax done (any split)
      }
#endif
      if (real && pr == 0) {
        SA_MARK(4)
      }
      if (!real && pr == 0) {
        SA_DMARK(34)
      }
      if (real && pr == 1) {
        SA_MARK(12)
      }
      // O = O x sc0 + P_0 V_0, O = O x sc1 + P_1 V_1: warp w columns 64 w ..
      // 64 w + 63 (8 n8 tiles), each block's 4 k-steps in order; in the window
      // pair a k-step of only unwritten positions (P and V 0) adds nothing
#ifdef DSV41_SA_V4_SWAPAB_PV
      if constexpr (V4_TILE) {
#if !SA_TIME_NOPV

        sa_v4_swapab_pv<TILE_SOFTMAX>(sm, tb);
        if constexpr (TILE_SOFTMAX) {
          if (tid < 128) {
            fence_after();
#pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
              float v[8];
              tmem_ld8(tb + tile * 16 + (uint32_t(tid & 96) << 16), v);
#pragma unroll
              for (int h = 0; h < 8; ++h) {
                os[h * SA_OSLD + tile * 128 + tid] = v[h];
                os[(h + 8) * SA_OSLD + tile * 128 + tid] = 0.f;
              }
            }
          }
        } else {
        // V is finished: recycle its shared tile to exchange the TMEM rows
        // for the running accumulator's existing warp layout.
        auto *pv = reinterpret_cast<float *>(sm + SA_TILE_K);
        if (tid < 128) {
          fence_after();
#pragma unroll
          for (int tile = 0; tile < 8; ++tile) {
            float v[8];
            tmem_ld8(tb + tile * 16 + (uint32_t(tid & 96) << 16), v);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
              pv[(tile / 4 * 8 + h) * 512 + (tile % 4) * 128 + tid] = v[h];
            }
          }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int const c = 64 * w + 8 * j + 2 * qd;
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float v = __fmaf_rn(acc[j][e], rs[4 * gr], pv[gr * 512 + c + e]);
            acc[j][e] = __fmaf_rn(v, rs[4 * gr + 1], pv[(8 + gr) * 512 + c + e]);
          }
        }
        __syncthreads();
        }
#endif
      } else
#endif
      {
        uint32_t const pa = su32(ps) + ((l & 15) * SA_PLD + (l >> 4) * 8) * 2;
#if DSV41_SA_PV_COMPENSATE
        uint32_t const pal = su32(pl) + ((l & 15) * SA_PLD + (l >> 4) * 8) * 2;
#endif
        uint32_t const vb =
            su32(ks) +
            ((((l >> 3) & 1) * 8 + (l & 7)) * SA_QLD + 64 * w + (l >> 4) * 8) *
                2;
#pragma unroll
        for (int blk = 0; blk < 2; blk++) {
          if constexpr (DRAFT_TAIL > 0) {
            if (pr > 0 && blk == 1) continue;
          }
          if constexpr (BF16K) { // rows 0 .. 63 read: the next pair's half 0
            if (blk == 1 && real && pr + 1 < npair) {
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              __syncthreads();
              if (tid == 0) {
                sa_copy_half<NC, NP, HALF>(kbf, done_cnt, t, pr, 0, sm);
              }
            }
          }
          float const a1 = rs[4 * gr + blk], a2 = rs[4 * (gr + 8) + blk];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            acc[j][0] = __fmul_rn(acc[j][0], a1);
            acc[j][1] = __fmul_rn(acc[j][1], a1);
            acc[j][2] = __fmul_rn(acc[j][2], a2);
            acc[j][3] = __fmul_rn(acc[j][3], a2);
          }
#pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            int const k = 4 * blk + kk;
            if constexpr (DRAFT_TAIL > 0) {
              if (pr > 0 && kk != 0) continue;
            }
            if ((WINDOW64 && blk != s) || (COMPRESSED64 && !win && blk != 0) ||
                (pr == 0 && 16 * k + 15 < lo)) {
              continue;
            }
            uint32_t a[4];
            sa_ldsm_x4(pa + k * 32, a);
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
              uint32_t b[4];
#ifdef DSV41_SA_V4_SWAPAB_TILE
              if constexpr (V4_TILE) {
                int const row = k * 16 + (((l >> 3) & 1) * 8 + (l & 7));
                int const c = 64 * w + 16 * jj + (l >> 4) * 8;
                sa_ldsm_x4_t(su32(sm + SA_TILE_K) + sa_v4_tile_offset(128, row, c), b);
              } else
#endif
              {
                sa_ldsm_x4_t(vb + (k * 16 * SA_QLD + 16 * jj) * 2, b);
              }
              sa_mma(acc[2 * jj], a, b[0], b[1]);
              sa_mma(acc[2 * jj + 1], a, b[2], b[3]);
            }
#if DSV41_SA_PV_COMPENSATE
            // P's residual through the same V tiles into the same fp32 accumulator: the reference's second
            // (COMPENSATE) PV pass. The A operand's four registers are reused, not held beside `a`.
            sa_ldsm_x4(pal + k * 32, a);
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
              uint32_t b[4];
#ifdef DSV41_SA_V4_SWAPAB_TILE
              if constexpr (V4_TILE) {
                int const row = k * 16 + (((l >> 3) & 1) * 8 + (l & 7));
                int const c = 64 * w + 16 * jj + (l >> 4) * 8;
                sa_ldsm_x4_t(su32(sm + SA_TILE_K) + sa_v4_tile_offset(128, row, c), b);
              } else
#endif
              {
                sa_ldsm_x4_t(vb + (k * 16 * SA_QLD + 16 * jj) * 2, b);
              }
              sa_mma(acc[2 * jj], a, b[0], b[1]);
              sa_mma(acc[2 * jj + 1], a, b[2], b[3]);
            }
#endif
          }
        }
      }
#ifdef WS_ON
      if (real) {
        SA_MARK(23) // wait-split: this pair's P V done (thread 0's warp, any split)
      }
#endif
      if (real && pr == 1) {
        SA_MARK(13)
      }
      if (pr + 1 < npair) {    // the next pair's K: after every warp's P V
        if constexpr (DRAFT_TAIL > 0) {
#ifdef SA_SHARED_RING
          // the draft tail rows W..W+4 are this launch's kv_post output: the deferred kv wait (see sa_kv_wait)
          static_assert(T <= 32, "sparse_attn draft tail wait: one lane a token");
          if (tid < T) {
            cnt_wait(kv_cnt + tid, 1);
          }
#endif
          __syncthreads(); // kv_post rows ready + all pair-0 PV readers have finished with history K
          sa_draft_tail_rows<DRAFT_TAIL>(cache, dr, sm);
          __syncthreads(); // padded tail K ready for the ordinary QK/softmax/PV
        } else if constexpr (BF16K) { // half 1 (the dry pass: ks keeps the window's)
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncthreads();
          if (real && pr == 1) {
            SA_MARK(15)
          }
          if (real && tid == 0) {
            sa_copy_half<NC, NP, HALF>(kbf, done_cnt, t, pr, 1, sm);
          }
        } else {
          asm volatile("cp.async.wait_all;" ::: "memory");
          __syncthreads();
          if (real && pr == 1) {
            SA_MARK(15)
          }
          if constexpr (!V4_TILE) sa_unpack_k<128, V4>(ccache, ids, pr, real, sm);
          __syncthreads();
        }
      }
      if (real && pr == 1) {
        SA_MARK(14)
      }
    }
    if (real) {
      SA_MARK(8)
    } else {
      SA_DMARK(38)
    }
    // O -> fp32 rows os [16][SA_OSLD]; tile-local PV writes these from TMEM.
    // (D2) SA_PART_DIRECT: a split's non-owned 128-column blocks go straight to its partial po from
    // the accumulators (the same values and locations the tail's os -> po copy wrote), in 8-byte
    // float2 stores like the os writes; the split's own share blocks still go to os.
    if constexpr (!TILE_SOFTMAX) {
      int const pb0 = SA_PART_DIRECT ? s * SA_PART_NB / NS : 0,
                pb1 = SA_PART_DIRECT ? (s + 1) * SA_PART_NB / NS : 0;
      float *const ppo =
          SA_PART_DIRECT ? part + (size_t)((t * G + g) * NS + s) * (SA_PART_PR * D) : nullptr;
      auto sa_o_lo = [&](int r) {
        if constexpr (SA_PART_DIRECT) {
          int const b = 4 * r + (w >> 1);
          if (b < pb0 || b >= pb1) {
            if (real) {
              float *const dst = ppo + (size_t)r * D + 64 * w + 2 * qd;
#pragma unroll
              for (int j = 0; j < 8; j++) {
                *reinterpret_cast<float2 *>(dst + 8 * j) =
                    make_float2(acc[j][0], acc[j][1]);
              }
            }
            return;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int const c = 64 * w + 8 * j + 2 * qd;
          *reinterpret_cast<float2 *>(os + r * SA_OSLD + c) =
              make_float2(acc[j][0], acc[j][1]);
        }
      };
      auto sa_o_hi = [&](int r) {
        if constexpr (SA_PART_DIRECT) {
          int const b = 4 * r + (w >> 1);
          if (b < pb0 || b >= pb1) {
            if (real) {
              float *const dst = ppo + (size_t)r * D + 64 * w + 2 * qd;
#pragma unroll
              for (int j = 0; j < 8; j++) {
                *reinterpret_cast<float2 *>(dst + 8 * j) =
                    make_float2(acc[j][2], acc[j][3]);
              }
            }
            return;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int const c = 64 * w + 8 * j + 2 * qd;
          *reinterpret_cast<float2 *>(os + r * SA_OSLD + c) =
              make_float2(acc[j][2], acc[j][3]);
        }
      };
#if SA_TAIL_COMPACT
    if constexpr (SA_TAIL_COMPACT_ROWS) {
      if (gr < HL) {
        sa_o_lo(gr);
      }
      if constexpr (HL > 8) {
        if (gr + 8 < HL) {
          sa_o_hi(gr + 8);
        }
      }
    } else
#endif
    {
      if constexpr (SA_PART_DIRECT) {
        sa_o_lo(gr);
        sa_o_hi(gr + 8);
      } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int const c = 64 * w + 8 * j + 2 * qd;
          *reinterpret_cast<float2 *>(os + gr * SA_OSLD + c) =
              make_float2(acc[j][0], acc[j][1]);
          *reinterpret_cast<float2 *>(os + (gr + 8) * SA_OSLD + c) =
              make_float2(acc[j][2], acc[j][3]);
        }
      }
    }
    }
    __syncthreads();
#if SA_SLEEP_NS > 0
    // every thread: uniform, so no barrier is needed here. NOT gated on !SPLIT: SPLIT is NS > 1, and every
    // instantiation in this model has NS 2 (a window layer) or 10 (a compressed one), so a !SPLIT gate compiles the
    // delay out of all of them -- which is what the first version of this probe did, and why 13.ar.171 is retracted.
    __nanosleep(SA_SLEEP_NS);
#endif
    // the tail: the 256 32-column groups (16 heads x 16) over the 64 thread
    // quads, 4 rounds; quad thread q4 columns 8 q4 .. 8 q4 + 7 of the group (a
    // half-warp 128 contiguous floats: no bank conflicts). o = O / denominator
    // -> bf16; the last RD columns: the inverse RoPE (torch's complex multiply
    // by conj(freqs_cis)) -> bf16; act_quant's formula per group (its amax over
    // the quad) -> o_q's bytes, the scale byte (st: stored; every lane runs it,
    // the quad's shuffles). A loop, not unrolled copies: this code runs cold
    // once per SM (its instruction fetch is its cost)
    int const q4 = tid & 3;
    auto quant8 = [&](int r, int gi, float(&x)[8], float den, bool st) {
      int const c = 32 * gi + 8 * q4;
#if SASS5_BF16_PACKROUND
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        float r0, r1;
        s5_bf16r2(__fdiv_rn(x[e], den), __fdiv_rn(x[e + 1], den), r0, r1);
        x[e] = r0;
        x[e + 1] = r1;
      }
#else
#pragma unroll
      for (int e = 0; e < 8; e++) {
        x[e] = bf16r(__fdiv_rn(x[e], den));
      }
#endif
      if (c >= D - RD
#if defined(DSV41_WOA_INVERSE_ROPE) && !defined(DSV41_WOA_LEGACY_O_ROUND)
          && !(V4 && BF16O && H == 8)
#endif
      ) {
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          float2 const f = fs[(c + e - (D - RD)) / 2]; // (cos, sin)
          float const cr = f.x, ci = -f.y;             // conj(freqs_cis)
          float const a = x[e], b = x[e + 1];
#if SASS5_BF16_PACKROUND
          s5_bf16r2(__fmaf_rn(a, cr, -__fmul_rn(b, ci)),
                    __fmaf_rn(b, cr, __fmul_rn(a, ci)), x[e], x[e + 1]);
#else
          x[e] = bf16r(__fmaf_rn(a, cr, -__fmul_rn(b, ci)));
          x[e + 1] = bf16r(__fmaf_rn(b, cr, __fmul_rn(a, ci)));
#endif
        }
      }
      if constexpr (BF16O) {
#ifdef DSV41_WOA_LEGACY_O_ROUND
        if constexpr (V4 && H == 8) {
          // Reproduce the legacy activation rounding while retaining the BF16 slot ABI.
          float amax = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(x[e]));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          int const ex = xq_exponent(amax);
          float const scale = __uint_as_float(uint32_t(127 + ex) << 23);
#pragma unroll
          for (int j = 0; j < 8; j += 4) {
            uint32_t const q = xq_pack4(x + j, ex);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              auto const h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q >> (8 * e)), __NV_E4M3);
              x[j + e] = __half2float(__half(h)) * scale;
            }
          }
        }
#endif
        // the bf16 output: o = O / denominator, the inverse RoPE, written as bf16 -- SGLang's wo_a takes o in bf16
        // (wo_a_fp8_gemm_enabled: a checkpoint whose scale layout is not 128 x 128 dequantizes wo_a to bf16 at load, so
        // no act_quant of o happens there). The values are the same as the quantized path's input, bit for bit.
#ifdef DSV41_SA_NANDBG
        if (real && st && tid < 4) {   // the store's own gate, said out loud: why o_q stays 0xFF is one of these
          // sink[0] is the layer's fingerprint that does not move with g or tid (attn_sink differs per layer); the
          // block id says which grid position this store came from, so a short count is attributable.
          int nqn = 0;
          for (int k = 0; k < 8; k++) {
            if (!(fabsf(__bfloat162float(qs[k])) <= 3.4e38f)) nqn++;
          }
          printf("[sa_out] s0 %.6g bx %d by %d bz %d tid %d row %d c %d x0 %.6g den %.6g nqn %d\n",
                 sink[0], (int)blockIdx.x, (int)blockIdx.y, (int)blockIdx.z, (int)tid, r, c, x[0], den, nqn);
        }
#endif
        if (real && st && r < HL) { // (a tile row past this task's heads: its bytes are not this token's)
          auto p2 = [](float a, float b) {
#if SASS6_PACKROUND_EXT
            // one cvt.rn.bf16x2.f32: low half = a, high half = b (same bits
            // as the two scalar cvt.rn.bf16.f32 + byte combine)
            return hc_f2_to_bf16x2(a, b);
#else
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(a)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
#endif
          };
          *reinterpret_cast<uint4 *>(out + 2 * ((size_t)t * N +
                                                (size_t)(g * HL + r) * D + c)) =
              make_uint4(p2(x[0], x[1]), p2(x[2], x[3]), p2(x[4], x[5]),
                         p2(x[6], x[7]));
        }
        return;
      }
      float amax = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        amax = fmaxf(amax, fabsf(x[e]));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      int const ex = xq_exponent(amax);
      uint2 const qb = make_uint2(xq_pack4(x, ex), xq_pack4(x + 4, ex));
      if (real && st && r < HL) { // (a tile row past this task's heads: its bytes are not this token's)
        *reinterpret_cast<uint2 *>(out + (size_t)t * N +
                                   (size_t)(g * HL + r) * D + c) = qb;
      }
      if (q4 == 0 && st) {
        es[r * 16 + gi] = (unsigned char)(ex + 127);
      }
    };
    int lb0 = 0, lnb = NB; // the 128-column blocks whose scales this task
                           // writes
    if constexpr (!SPLIT) {
#if SA_TAIL_COMPACT
      if constexpr (SA_TAIL_COMPACT_ROWS) {
        constexpr int NG = HL * 16; // HL * D / 32 groups of 8 columns
        for (int gq = (tid >> 2); gq < NG; gq += 64) {
          int const r = gq >> 4, gi = gq & 15;
          int const c = 32 * gi + 8 * q4;
          float4 const v0 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c);
          float4 const v1 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c + 4);
          float x[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
          quant8(r, gi, x, rs[4 * r + 2], true);
        }
        lnb = NBL;
      } else
#endif
#pragma unroll 1
      for (int it = 0; it < 4; it++) {
        int const gq = (tid >> 2) + 64 * it, r = gq >> 4, gi = gq & 15;
        int const c = 32 * gi + 8 * q4;
        float4 const v0 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD +
                                                            c),
                     v1 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD +
                                                            c + 4);
        float x[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        quant8(r, gi, x, rs[4 * r + 2], true);
      }
    } else if constexpr (WINDOW_CLUSTER) {
      int const b0 = s * NB / NS, nb = NB / NS;
      lb0 = b0;
      lnb = nb;
      if (real) {
        if ((tid & 15) == 0) {
          int const h = tid >> 4;
          if constexpr (TILE_SOFTMAX) cl_ml[4 * h + s] = mr;
          cl_ml[4 * h + 2] = bs0;
          cl_ml[4 * h + 3] = bs1;
        }
        __syncthreads();
        cluster_sync();
        if ((tid & 15) == 0) {
          float const *const ml = cl_ml + 4 * (tid >> 4);
          float const m0 = -1.0e30f;
          float const m1 = fmaxf(m0, s == 0 ? ml[0] : peer_float(ml));
          float const m2 = fmaxf(m1, s == 1 ? ml[1] : peer_float(ml + 1));
          float const sum0 = s == 0 ? ml[2] : peer_float(ml + 2);
          float const sum1 = s == 1 ? ml[3] : peer_float(ml + 3);
          float const raw1 = s == 1 ? ml[1] : peer_float(ml + 1);
          float const scale = expf(__fsub_rn(m1, m2));
          float const scale1 = TILE_SOFTMAX ? expf(__fsub_rn(fmaxf(m0, raw1), m2)) : 1.f;
          int const rh = tid >> 4;
          rs[4 * rh] = scale;
          rs[4 * rh + 1] = __fadd_rn(__fmaf_rn(sum0, scale, sum1 * scale1), expf(__fsub_rn(snk, m2)));
          rs[4 * rh + 2] = scale1;
        }
        __syncthreads();
      }
      for (int i = tid >> 2; i < 4 * nb; i += 64) {
        int const gq = 4 * b0 + i, r = gq >> 4, gi = gq & 15;
        float const *const own = os + r * SA_OSLD + 32 * gi + 8 * q4;
        float x[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float const local = own[e];
          float const remote = real ? peer_float(own + e) : 0.f;
          float const scale = real ? rs[4 * r] : 1.f;
          float const scale1 = real ? rs[4 * r + 2] : 1.f;
          x[e] = s == 0 ? __fadd_rn(__fmul_rn(local, scale), __fmul_rn(remote, scale1))
                        : __fadd_rn(__fmul_rn(remote, scale), __fmul_rn(local, scale1));
        }
        quant8(r, gi, x, real ? rs[4 * r + 1] : 1.f, true);
      }
      // Keep both CTAs' partials alive until the peer has read all columns.
      if (real) {
        __syncthreads();
        cluster_sync();
      }
    } else {
#if SA_TIME_NOMERGE
      // (13.ar.216) diagnostic: skip NS partial exchange; emit this split's local O only.
      if (real) { SA_MARK(16) }
#pragma unroll 1
      for (int it = 0; it < 4; it++) {
        int const gq = (tid >> 2) + 64 * it, r = gq >> 4, gi = gq & 15;
        int const c = 32 * gi + 8 * q4;
        float4 const v0 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c),
                     v1 = *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c + 4);
        float x[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        quant8(r, gi, x, rs[4 * r + 2], true);
      }
      lb0 = 0;
      lnb = NB;
#else
      // split: this task's partial (O from os; the block sums of each head:
      // its softmax threads') -> the group's partials po [NS][16][D] but its
      // own share's blocks (they stay in os), then (after the barrier: issued
      // after the partial's) the sums into pml [NS][16][4] (2, 3): plain
      // stores into 0xFF, the readers poll them (data-as-flag: no count, no
      // bulk copies). Then the group's sums (16 threads) and the NS
      // partials' shares of blocks [b0, b1) polled in one loop, into
      // registers (each value checked, re-loaded if not there yet; the
      // share's one reader: REARM, it re-arms them after the node's count,
      // below). The tail on
      // the combined share (the dry pass: O's values from os, maxima 0, sums
      // 1)
#if DSV41_SA_TAIL_WARM
      {
        SaTailCtx<D, NS, HL, BF16O, V4> cx{sm,     part, mlb, out, sink, t, g, s,
#ifdef STATIC_TIMING_BUILD
                                        stamp};
#else
                                        nullptr};
#endif
        sa_tail_split<H, D, NS, HL, BF16O, V4
#if SA_TAIL_COMPACT
                       , SA_TAIL_COMPACT_ON
#endif
                       , SA_PART_DIRECT
                       , SA_FAC_OVL
                       >(cx, real, bs0, bs1);
      }
#if SA_TAIL_COMPACT
      lb0 = s * SA_TAIL_NB / NS;
      lnb = (s + 1) * SA_TAIL_NB / NS - lb0;
#else
      lb0 = s * NB / NS;
      lnb = (s + 1) * NB / NS - lb0;
#endif
#else
      int const b0 = s * NB / NS, b1 = (s + 1) * NB / NS, nb = b1 - b0;
      size_t const grp = (size_t)(t * G + g) * NS;
      float *const po = part + grp * (PART_ROWS * D);
      float *const fac = reinterpret_cast<float *>(sm + SA_OFF_Y); // [NS][16]
      if (real) {
        for (int i = tid; i < PART_ROWS * D / 4; i += 256) {
          int const r = i / (D / 4), c = 4 * (i % (D / 4)),
                    b = (r * D + c) / 128;
          if (b < b0 || b >= b1) {
            *reinterpret_cast<float4 *>(po + ((size_t)s * PART_ROWS + r) * D + c) =
                *reinterpret_cast<float4 const *>(os + r * SA_OSLD + c);
          }
        }
      }
      __syncthreads();
      if (real) {
        if ((tid & 15) == 0) {
#if defined(SA_XFENCE) && SA_XFENCE == 2 // measurement: the sums as one atomic exchange
          atomicExch(reinterpret_cast<unsigned long long *>(
                         pml + (s * SA_HPT + (tid >> 4)) * 4 + 2),
                     (unsigned long long)__float_as_uint(bs0) |
                         ((unsigned long long)__float_as_uint(bs1) << 32));
#else
          *reinterpret_cast<float2 *>(pml + (s * SA_HPT + (tid >> 4)) * 4 + 2) =
              make_float2(bs0, bs1);
#endif
#if defined(SA_XFENCE) && SA_XFENCE == 3 // measurement: the storing threads' fence
          __threadfence();
#endif
        }
#if defined(SA_XFENCE) && SA_XFENCE == 1 // measurement: every thread's fence
        __threadfence();
#endif
      }
      if (real) {
        SA_MARK(16)
      }
      // one polling loop for the group's sums (thread 16 rh: head rh's) and
      // the share's partials (every quad: the share's 32-column groups 4 b0 ..
      // 4 b1 - 1; the quads past them the share's first group, nothing polled
      // or stored), their loads in flight together; then per head the
      // official's chain over the pairs (-> fac, the denominator)
      int const qq = tid >> 2, act = qq < 4 * nb, gq = 4 * b0 + (act ? qq : 0),
                r = gq >> 4, gi = gq & 15, rh = tid >> 4;
      bool const sumt = (tid & 15) == 0;
#ifdef I1C_SA
      // I1c (11-19): the other splits' values loaded one split at a time and
      // stored into shared memory once valid, in K's area (free in the real
      // pass's tail: every copy waited for; the dry pass's tail never touches
      // it), [NS][2][256] float4, a warp's stores contiguous: 8 floats in
      // registers at a time, where the default path holds 2 NS float4 across
      // the factors and the barrier (spilled in the index layers' kernels).
      // The cost: a round's NS - 1 loads one after the other (NS - 1 round
      // trips when all are there; the default path's loads are in flight
      // together). The same values, the same arithmetic
      static_assert(NS * 2 * 256 * 16 <= 128 * SA_QLD * 2,
                    "sparse_attn (I1C_SA): the staged shares fit K's area");
      float4 *const stg = reinterpret_cast<float4 *>(sm + SA_OFF_K) + tid;
      float4 sv[NS];
      {
        float const *const src = po + 32 * gq + 8 * q4; // + s2 16 D
        bool ok[NS], oks[NS];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          ok[s2] = !real || !act || s2 == s;
          oks[s2] = !real || !sumt;
          sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
        }
        bool all;
        do {
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!oks[s2]) {
              sv[s2] = ldf4_poll(pml + (s2 * SA_HPT + rh) * 4);
            }
          }
          all = true;
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!ok[s2]) {
              float4 a0, a1;
#if DSV41_SA_SPARSE32
              sa_ld32_poll(src + (size_t)s2 * PART_ROWS * D, a0, a1);
#else
              a0 = ldf4_poll(src + (size_t)s2 * PART_ROWS * D);
              a1 = ldf4_poll(src + (size_t)s2 * PART_ROWS * D + 4);
#endif
              if (validf4(a0) && validf4(a1)) {
                stg[(2 * s2) * 256] = a0;
                stg[(2 * s2 + 1) * 256] = a1;
                ok[s2] = true;
              }
            }
            if (!oks[s2]) {
              oks[s2] = validf4(sv[s2]);
            }
            all = all && ok[s2] && oks[s2];
          }
        } while (!all);
      }
      if (sumt) {
        float m = -1.0e30f, sum = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          if constexpr (LOCAL_SOFTMAX) {
            float const local1 = fmaxf(-1.0e30f, sv[s2].x);
            float const local2 = fmaxf(local1, sv[s2].y);
            float const next = fmaxf(m, local2);
            float const old_scale = expf(__fsub_rn(m, next));
            float const new_scale = expf(__fsub_rn(local2, next));
            float const local_sum = __fmaf_rn(sv[s2].z, expf(__fsub_rn(local1, local2)), sv[s2].w);
            sum = __fmaf_rn(sum, old_scale, __fmul_rn(local_sum, new_scale));
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + rh) * 2) =
                make_float2(old_scale, new_scale);
            m = next;
          } else {
            float const m1 = fmaxf(m, sv[s2].x), m2 = fmaxf(m1, sv[s2].y);
            float const sc0 = expf(__fsub_rn(m, m1)), sc1 = expf(__fsub_rn(m1, m2));
            sum = __fmaf_rn(__fmaf_rn(sum, sc0, sv[s2].z), sc1, sv[s2].w);
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + rh) * 2) =
                make_float2(sc0, sc1);
            m = m2;
          }
        }
        rs[4 * rh + 3] = __fadd_rn(sum, expf(__fsub_rn(snk, m)));
      }
      __syncthreads(); // fac, the denominators
      if (real) {
        SA_MARK(18)
      }
      // O = pair 0's, then O = O sc0 sc1 + pair s2's (pair 0's: the
      // official's bits)
      {
        float x[8];
        float const *const own = os + r * SA_OSLD + 32 * gi + 8 * q4;
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          float2 const f =
              *reinterpret_cast<float2 const *>(fac + (s2 * SA_HPT + r) * 2);
          bool const staged = real && act && s2 != s;
          float4 const v0 = staged ? stg[(2 * s2) * 256]
                                   : *reinterpret_cast<float4 const *>(own),
                       v1 = staged ? stg[(2 * s2 + 1) * 256]
                                   : *reinterpret_cast<float4 const *>(own + 4);
          float const y[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
          for (int e = 0; e < 8; e++) {
            x[e] = s2 == 0
                       ? y[e]
                       : (LOCAL_SOFTMAX
                              ? __fadd_rn(__fmul_rn(x[e], f.x), __fmul_rn(y[e], f.y))
                              : __fadd_rn(__fmul_rn(__fmul_rn(x[e], f.x), f.y), y[e]));
          }
        }
        quant8(r, gi, x, rs[4 * r + 3], act);
      }
#else
      float4 v[NS][2], sv[NS];
      {
        float const *const src = po + 32 * gq + 8 * q4; // + s2 16 D
        float const *const own = os + r * SA_OSLD + 32 * gi + 8 * q4;
        bool ok[NS], oks[NS];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          ok[s2] = !real || !act || s2 == s;
          oks[s2] = !real || !sumt;
          v[s2][0] = *reinterpret_cast<float4 const *>(own);
          v[s2][1] = *reinterpret_cast<float4 const *>(own + 4);
          sv[s2] = make_float4(0.f, 0.f, 1.f, 1.f);
        }
        bool all;
        do {
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!oks[s2]) {
              sv[s2] = ldf4_poll(pml + (s2 * SA_HPT + rh) * 4);
            }
            if (!ok[s2]) {
#if DSV41_SA_SPARSE32
              sa_ld32_poll(src + (size_t)s2 * PART_ROWS * D, v[s2][0], v[s2][1]);
#else
              v[s2][0] = ldf4_poll(src + (size_t)s2 * PART_ROWS * D);
              v[s2][1] = ldf4_poll(src + (size_t)s2 * PART_ROWS * D + 4);
#endif
            }
          }
          all = true;
#pragma unroll
          for (int s2 = 0; s2 < NS; s2++) {
            if (!oks[s2]) {
              oks[s2] = validf4(sv[s2]);
            }
            if (!ok[s2]) {
              ok[s2] = validf4(v[s2][0]) && validf4(v[s2][1]);
            }
            all = all && ok[s2] && oks[s2];
          }
        } while (!all);
      }
      if (sumt) {
        float m = -1.0e30f, sum = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          if constexpr (LOCAL_SOFTMAX) {
            float const local1 = fmaxf(-1.0e30f, sv[s2].x);
            float const local2 = fmaxf(local1, sv[s2].y);
            float const next = fmaxf(m, local2);
            float const old_scale = expf(__fsub_rn(m, next));
            float const new_scale = expf(__fsub_rn(local2, next));
            float const local_sum = __fmaf_rn(sv[s2].z, expf(__fsub_rn(local1, local2)), sv[s2].w);
            sum = __fmaf_rn(sum, old_scale, __fmul_rn(local_sum, new_scale));
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + rh) * 2) =
                make_float2(old_scale, new_scale);
            m = next;
          } else {
            float const m1 = fmaxf(m, sv[s2].x), m2 = fmaxf(m1, sv[s2].y);
            float const sc0 = expf(__fsub_rn(m, m1)), sc1 = expf(__fsub_rn(m1, m2));
            sum = __fmaf_rn(__fmaf_rn(sum, sc0, sv[s2].z), sc1, sv[s2].w);
            *reinterpret_cast<float2 *>(fac + (s2 * SA_HPT + rh) * 2) =
                make_float2(sc0, sc1);
            m = m2;
          }
        }
        rs[4 * rh + 3] = __fadd_rn(sum, expf(__fsub_rn(snk, m)));
      }
      __syncthreads(); // fac, the denominators
      if (real) {
        SA_MARK(18)
      }
      // O = pair 0's, then O = O sc0 sc1 + pair s2's (pair 0's: the
      // official's bits)
      {
        float x[8];
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          float2 const f =
              *reinterpret_cast<float2 const *>(fac + (s2 * SA_HPT + r) * 2);
          float const y[8] = {v[s2][0].x,
                              v[s2][0].y,
                              v[s2][0].z,
                              v[s2][0].w,
                              v[s2][1].x,
                              v[s2][1].y,
                              v[s2][1].z,
                              v[s2][1].w};
#pragma unroll
          for (int e = 0; e < 8; e++) {
            x[e] = s2 == 0
                       ? y[e]
                       : (LOCAL_SOFTMAX
                              ? __fadd_rn(__fmul_rn(x[e], f.x), __fmul_rn(y[e], f.y))
                              : __fadd_rn(__fmul_rn(__fmul_rn(x[e], f.x), f.y), y[e]));
          }
        }
        quant8(r, gi, x, rs[4 * r + 3], act);
      }
#endif
      lb0 = b0;
      lnb = nb;
#endif
#endif
    }
    if (real) {
      SA_MARK(9)
    }
    __syncthreads();
    if (real) {
      SA_MARK(5)
      // the scale chunks of heads [HL g, HL g + HL) (a tile row past them: its line is not this token's)
      if constexpr (!BF16O) {
        if ((tid >> 2) < lnb) {
          int const lc = lb0 + (tid >> 2); // head lc / 4, its 128-column block
                                           // lc % 4
          if (lc < NBL) {
            uint32_t const s4 = *reinterpret_cast<uint32_t const *>(
                es + (lc >> 2) * 16 + (lc & 3) * 4);
            for (int j = tid & 3; j < XQ_LINES; j += 4)
              xq_scale_line(out, N, g * (HL * D / 128) + lc, t, j, s4);
          }
        }
      }
    } else {
      SA_DMARK(7)
    }
  }
  if constexpr (BF16K) { // every copy waited for (the last pair's S)
    if (tid == 0) {
      asm volatile(
          "mbarrier.inval.shared::cta.b64 [%0];" ::"r"(su32(sm + SA_OFF_B))
          : "memory");
      asm volatile(
          "mbarrier.inval.shared::cta.b64 [%0];" ::"r"(su32(sm + SA_OFF_B) + 8)
          : "memory");
    }
  }
  // the ring area's next TMA writes come after these generic stores
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  SA_MARK(6)
  if (tid == 0) {
    if constexpr (STAGE_READY || RAW_SHARE_READY) cnt_add(done_cnt + 1 + s, 1);
#if SPARSE_GROUP_RELEASE
    if constexpr (GROUP_RELEASE) {
      static_assert(!(STAGE_READY || RAW_SHARE_READY),
                    "SPARSE_GROUP_RELEASE: the split share counters are off");
      cnt_add(done_cnt + g, 1); // release: the CTA's stores before (the barrier)
    } else
#endif
    cnt_add(done_cnt, 1); // release: the CTA's stores before (the barrier)
  }
  if constexpr (SPLIT && REARM) {
    // split: the share's re-arms after the count (its release waits for the
    // CTA's stores before it, not these; the next writers are the next
    // launch's): the other partials' share values this task polled, and q's
    // parts of its share (every split read them before its maxima)
    int const b0 = s * NB / NS, nb = (s + 1) * NB / NS - b0, qq = tid >> 2;
#if SA_TAIL_COMPACT
    if constexpr (SA_TAIL_COMPACT_ON) {
      int const pb0 = s * SA_TAIL_NB / NS, pnb = (s + 1) * SA_TAIL_NB / NS - pb0;
      if (!WINDOW_CLUSTER && qq < 4 * pnb) {
        float *const src = part + (size_t)(t * G + g) * NS * (SA_TAIL_PR * D) +
                           32 * (4 * pb0 + qq) + 8 * (tid & 3);
#pragma unroll
        for (int s2 = 0; s2 < NS; s2++) {
          if (s2 != s) {
            rearm16(src + (size_t)s2 * SA_TAIL_PR * D);
            rearm16(src + (size_t)s2 * SA_TAIL_PR * D + 4);
          }
        }
      }
    } else
#endif
    if (!WINDOW_CLUSTER && qq < 4 * nb) {
      float *const src = part + (size_t)(t * G + g) * NS * (PART_ROWS * D) +
                         32 * (4 * b0 + qq) + 8 * (tid & 3);
#pragma unroll
      for (int s2 = 0; s2 < NS; s2++) {
        if (s2 != s) {
          rearm16(src + (size_t)s2 * PART_ROWS * D);
          rearm16(src + (size_t)s2 * PART_ROWS * D + 4);
        }
      }
    }
    float const *src = q + (size_t)t * N + (size_t)g * SA_HPT * D + 128 * b0;
    for (int i = tid; i < QP * nb * 32; i += 256) {
      int const pp = i / (nb * 32), v4 = i - pp * (nb * 32);
      rearm16(src + (size_t)pp * T * N + 4 * v4);
    }
  }
}

// sparse_attn task (t, g) of grid (T, H / 16); Q: wq_b's node (a gemm_fp8_tile
// in slots, 1 or 2 K parts: sa_q_parts), KV: kv_post's
// (the window cache, a graph tensor; params {D, W, RD, eps}; a counter per
// token). PARAMS {H, D, W, RD, softmax scale (fp32 bits)}; BUF_SLOTS {the
// window cache
// (rows of D + D / 32 uint8), positions ([T] int32), freqs ([rows][RD /
// 2][2] fp32), attn_sink ([H] fp32), the window's rows ([T][W] int32: cache
// rows of positions p, p - 1, ..)}, graph tensors; warm: this node ran on
// this SM before (no dry pass)
// Draft-only PARAMS[10] = 5 (8/9 zero), NC = 0, NS = 1: BUF_SLOTS[5/6]
// instead hold draft_rows [T,5] and draft_history_len [T] int32.
// the counter of compress_idx's producer (the 5th input after the window
// cache: positions, freqs, attn_sink, the compressed cache, compress_idx): an
// indexer_topk's; -1 for a graph input or without compressed KV. The same for
// the compressed cache's (the 4th: ckv_post's). With compressed KV BUF_SLOTS
// 5, 6, 7: the compressed cache (rows of SA_CROW), compress_idx [T][NC]
// (compressed positions, -1 none), its page table [T][CAP / SA_CPAGE] int32:
// position j is at row pages[t][j / SA_CPAGE] * SA_CPAGE + j % SA_CPAGE. Both
// graph inputs (a Reuse layer): BUF_SLOTS' 9th the bf16 K buffer [T][NC][SA_QLD] (a scratch buffer),
// and the node's counters 1 + NP t + c the pairs' flags (sa_bf16k). Grid (T, H
// / 16, NS), NS = 1 + NC / 128 (split): BUF_SLOTS' 9th the partials' O [T][H /
// 16][NS][16][D] fp32, 10th their block maxima and sums [T][H / 16][NS][16][4]
// fp32 (0xFF before each launch: the maxima polled), scratch buffers; the
// node's counters 1 + t H / 16 + g the groups' counts
template <int I, class X0, class... XS>
struct sa_nth {
  using type = typename sa_nth<I - 1, XS...>::type;
};
template <class X0, class... XS>
struct sa_nth<0, X0, XS...> {
  using type = X0;
};
template <int I, class... REST>
__host__ __device__ constexpr int sa_rest_counter() {
  if constexpr (sizeof...(REST) >= 5) {
    return sa_nth<I, REST...>::type::counter;
  } else {
    return -1;
  }
}

// Dedicated CUDA graph stage, called after the producer segment completes.
// No persistent task loop, TMEM allocation, or in-kernel scratch reset.
template <class SELF, class PARAMS, class BUF_SLOTS, class Q, class KV, class... REST>
__global__ __launch_bounds__(SA_MEGA_THREADS, SA_MEGA_MIN_BLOCKS<PARAMS>)
void sparse_attn_mega_kernel(const __grid_constant__ G g) {
    constexpr int H = PARAMS::v[0], D = PARAMS::v[1], W = PARAMS::v[2], RD = PARAMS::v[3];
    constexpr int NC = param_or0<PARAMS, 5>(), CAP = param_or0<PARAMS, 6>();
    constexpr int NS = NC > 0 ? 10 : 2;
    static_assert(H == 8 && SA_HL<H> == 8 && D == 512 && W == 128 && RD == 64 &&
                      SELF::x == T && SELF::y == 1 && SELF::z == NS &&
                      param_or0<PARAMS, 7>() != 0 && param_or0<PARAMS, 8>() == SA_MEGA_MODE &&
                      param_or0<KV, 4>() != 0 && param_or0<PARAMS, 9>() == 0,
                  "Mega DSM attention requires exact rank count, V4 pools and rotated BF16 output");
    static_assert(Q::v[0] == COMBINE_SLOTS && Q::v[2] == H * D && Q::buf >= 0 &&
                      Q::y >= 1 && Q::y <= 2 && SELF::buf >= 0 &&
                      exchange_bytes[SELF::buf] == 0 && SELF::counter >= 0 &&
                      KV::buf < 0 && KV::counter >= 0 && KV::v[0] == D && KV::v[1] == W &&
                      KV::x == T && KV::y == 1 && KV::z == 1,
                  "Mega DSM attention requires local wq_b parts, KV and completion counters");
    constexpr int ci = sa_rest_counter<4, REST...>(), cc = sa_rest_counter<3, REST...>();
    unsigned char const *ccache = nullptr;
    int const *cidx = nullptr, *cpages = nullptr, *clen = nullptr;
    // Mode 6 uses slots 8/9 for token lengths; the reducer has no global
    // partials, stats, sentinels or share-ready counters.
    static_assert(slot_at<BUF_SLOTS, 8>() >= 0, "Mega DSM attention needs window lengths");
    if constexpr (NC > 0) {
      static_assert(slot_at<BUF_SLOTS, 5>() >= 0 && slot_at<BUF_SLOTS, 6>() >= 0 &&
                        slot_at<BUF_SLOTS, 7>() >= 0 && slot_at<BUF_SLOTS, 9>() >= 0,
                    "Mega DSM sparse attention needs compressed pool, ids, pages and lengths");
      ccache = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 5>());
      cidx = buf_at<int const>(g, slot_at<BUF_SLOTS, 6>());
      cpages = buf_at<int const>(g, slot_at<BUF_SLOTS, 7>());
      clen = buf_at<int const>(g, slot_at<BUF_SLOTS, 9>());
    }
    extern __shared__ __align__(16) char sm[];
    sa_mega_stage<Q::y, PARAMS::v[4], NC, CAP, (ci >= 0), (cc >= 0)>(
        buf_at<float const>(g, Q::buf),
        buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 4>()),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 2>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 3>()),
        ccache, cidx, cpages, buf_at<int const>(g, slot_at<BUF_SLOTS, 8>()), clen,
        buf_at<__nv_bfloat16>(g, SELF::buf), g.cnt + KV::counter,
        ci >= 0 ? g.cnt + ci : nullptr, cc >= 0 ? g.cnt + cc : nullptr,
        g.cnt + SELF::counter, blockIdx.y, blockIdx.x, sm);
}

#ifdef DSV41_SA_FLASHMLA_FUSED
namespace flash_head64 = ::sm100::decode::sparse::head64;
using FlashNativeTile = flash_head64::KernelTemplate<flash_head64::Config{
    ModelType::MIRAGE_NATIVE, ModelType::MIRAGE_NATIVE, true, true, true}>;
struct FlashNativeTileArgs {
  int const *extra_pages;
  uint32_t const *index_ready;
  uint32_t const *cache_ready;
#ifdef STATIC_TIMING_BUILD
  unsigned long long *stamps;
#endif

  template <int I> __device__ __forceinline__ void mark() const {
#ifdef STATIC_TIMING_BUILD
    if (stamps && (threadIdx.x & 31) == 0) stamps[I] = gtime();
#endif
  }

  // Warp 7 publishes coordinates only after the writing CTAs are visible.
  __device__ __forceinline__ void wait_kv() const {
    if ((threadIdx.x & 31) == 0) {
      if (index_ready) cnt_wait(index_ready, 1);
      if (cache_ready) cnt_wait(cache_ready, 1);
    }
    mark<0>();
    __syncwarp();
  }
};

template <int NC, int CAP, int QP, int SCALE, int IDX_CNT, int CACHE_CNT, bool SHARE_READY>
__device__ __noinline__ void sa_flashmla_fused(
    float const *q, unsigned char const *cache, int const *wr,
    int const *pos, float const *freqs, float const *sink,
    unsigned char const *ccache, int const *cidx, int const *pages,
    float *partial, float *lse, __nv_bfloat16 *out,
    uint32_t const *kv_cnt, uint32_t *counters, uint32_t *done,
    int split, char *sm, uint32_t tb STAGE_STAMP_PARAM) {
  constexpr int H = 8, D = 512, W = 128, RD = 64, NS = (W + NC) / 64;
  using Plan = FlashNativeTile::SharedMemoryPlan;
  static_assert(!REARM, "FlashMLA splits share Q; use launch-side reset");
  auto &plan = *reinterpret_cast<Plan *>(sm);
  // Q staging aliases the raw KV tile, which is filled only after Q moves to TMEM.
  auto *qs = reinterpret_cast<__nv_bfloat16 *>(plan.u.kv.raw_quant[0].data());
  int const p = *pos;
  sa_q_parts<H, D, RD, QP, false>(q, freqs, qs, 0, 0, p, true);
  if (threadIdx.x == 0 && tb != 0) asm volatile("trap;");
  uint32_t const *index_ready = nullptr;
  uint32_t const *cache_ready = nullptr;
  if (split < W / 64) {
    cache_ready = kv_cnt;
  } else {
    if constexpr (IDX_CNT >= 0) index_ready = counters + IDX_CNT;
    if constexpr (CACHE_CNT >= 0) cache_ready = counters + CACHE_CNT;
  }
  __syncthreads();  // Q staging is produced by all 256 threads.
  SparseAttnDecodeParams args{};
  args.b = args.s_q = args.h_kv = 1;
  args.h_q = H;
  args.d_qk = args.d_v = D;
  args.sm_scale_div_log2 = __uint_as_float(SCALE) * 1.4426950408889634f;
  args.q = reinterpret_cast<bf16 *>(qs);
  args.stride_q_h_q = SA_QLD;
  args.kv = reinterpret_cast<bf16 *>(const_cast<unsigned char *>(cache));
  args.indices = const_cast<int *>(wr);
  args.num_blocks = 1;
  args.page_block_size = W;
  args.stride_kv_block = W * 584;
  args.topk = W;
  args.extra_kv = reinterpret_cast<bf16 *>(const_cast<unsigned char *>(ccache));
  args.extra_indices = const_cast<int *>(cidx);
  args.extra_page_block_size = W;
  args.stride_extra_kv_block = W * 584;  // Byte stride: each physical page holds 128 native rows.
  args.extra_num_blocks = CAP / W;
  args.extra_topk = NC;
  args.o_accum = partial;
  args.lse_accum = lse;
  args.stride_o_accum_split = H * D;
  args.stride_o_accum_h_q = D;
  args.stride_lse_accum_split = H;
  FlashNativeTile::flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc<
      FlashNativeTileArgs, false, true, true>(
          args, {pages, index_ready, cache_ready STAGE_STAMP_ARG(stamp)},
          0, split, plan);
  if (threadIdx.x == 0) cnt_add(done + 1 + (SHARE_READY ? NS : 0), 1);
  // Every split CTA reduces its disjoint set of 32-column output groups.
  cnt_wait(done + 1 + (SHARE_READY ? NS : 0), NS);
  auto const *fs = reinterpret_cast<float2 const *>(freqs + p * RD);
  constexpr int BLOCKS = H * D / 128;
  int const first = split * BLOCKS / NS * 16;
  int const end = (split + 1) * BLOCKS / NS * 16;
  for (int v = first + threadIdx.x; v < end; v += 256) {
    int const h = v / (D / 8), c = (v % (D / 8)) * 8;
    float const bias = sink[h] * 1.4426950408889634f;
    float m = bias;
#pragma unroll
    for (int i = 0; i < NS; ++i) m = fmaxf(m, lse[i * H + h]);
    float sum = isfinite(bias) ? exp2f(bias - m) : 0.f;
    float x[8] = {};
#pragma unroll
    for (int i = 0; i < NS; ++i) {
      float const l = lse[i * H + h];
      if (!isfinite(l)) continue;
      float const w = exp2f(l - m);
      sum += w;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = fmaf(w, partial[i * H * D + 8 * v + e], x[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = bf16r(sum == 0.f ? 0.f : x[e] / sum);
    if (c >= D - RD
#if defined(DSV41_WOA_INVERSE_ROPE) && !defined(DSV41_WOA_LEGACY_O_ROUND)
        && !SHARE_READY
#endif
    ) {
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        float2 const f = fs[(c + e - (D - RD)) / 2];
        float const a = x[e], b = x[e + 1];
        x[e] = bf16r(__fmaf_rn(a, f.x, __fmul_rn(b, f.y)));
        x[e + 1] = bf16r(__fmaf_rn(b, f.x, -__fmul_rn(a, f.y)));
      }
    }
#ifdef DSV41_WOA_LEGACY_O_ROUND
    float amax = 0.f;
    for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(x[e]));
    unsigned const mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    int const ex = xq_exponent(amax);
    float const scale = __uint_as_float(uint32_t(127 + ex) << 23);
    for (int j = 0; j < 8; j += 4) {
      uint32_t const q4 = xq_pack4(x + j, ex);
      for (int e = 0; e < 4; ++e) {
        auto const b = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q4 >> (8 * e)), __NV_E4M3);
        x[j + e] = __half2float(__half(b)) * scale;
      }
    }
#endif
    uint4 data;
    auto *pairs = reinterpret_cast<__nv_bfloat162 *>(&data);
#pragma unroll
    for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(x[2*i], x[2*i+1]);
    *reinterpret_cast<uint4 *>(out + v * 8) = data;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if constexpr (SHARE_READY) cnt_add(done + 1 + split, 1);
    cnt_add(done, 1);
  }
}
#endif

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class Q,
          class KV,
          class... REST>
__device__ __forceinline__ void run_sparse_attn(Maps const &,
                                                G const &g,
                                                KernelLocals &L,
                                                StaticTask const &tk,
                                                bool warm = true) { // (default: SA_DRY=0, a measurement build without the dry pass)
  constexpr int H = PARAMS::v[0], D = PARAMS::v[1], W = PARAMS::v[2],
                RD = PARAMS::v[3], NC = param_or0<PARAMS, 5>(),
                CAP = param_or0<PARAMS, 6>();
  // BF16O (params 7): o written as bf16 instead of e4m3 + scale chunks -- SGLang's wo_a is a bf16 linear when the
  // checkpoint's wo_a scales are not 128 x 128 blocks (wo_a_fp8_gemm_enabled dequantizes it at load)
  constexpr bool BF16O = param_or0<PARAMS, 7>() != 0;
  constexpr int NS = SELF::z, SPLIT_MODE = param_or0<PARAMS, 8>();
  constexpr bool COMPRESSED64 = SPLIT_MODE == 3 || SPLIT_MODE == 7;
  constexpr bool COMPACT_PARTIALS = SPLIT_MODE == 4;
  constexpr int DRAFT_TAIL = param_or0<PARAMS, 10>();
  static_assert(DRAFT_TAIL == 0 ||
                    (DRAFT_TAIL == 5 && NS == 1 && NC == 0 && BF16O &&
                     SPLIT_MODE == 0 && param_or0<PARAMS, 9>() == 0 &&
                     param_or0<KV, 4>() == 0),
                "draft tail cannot use split, raw-output or V4 attention");
  static_assert(SPLIT_MODE != SA_MEGA_MODE, "dispatch Mega DSM in its dedicated stage");
#if SPARSE_GROUP_RELEASE
  constexpr bool SA_GROUP_RELEASE =
      SELF::x == 6 && SELF::y == 2 && SELF::z == 5 &&
      H == 8 && D == 512 && W == 128 && RD == 64 && NC == 512 && !BF16O &&
      DRAFT_TAIL == 0 && SPLIT_MODE == 0 && param_or0<PARAMS, 9>() == 0;
#endif
  static_assert(SELF::x == T && SELF::y * SA_HL<H> == H &&
                    (NS == 1 || (NC == 0 && NS == 2 && T == 1 && H == 8 && SELF::y == 1) ||
                     (NC > 0 && NS == (SPLIT_MODE == 7 ? 2 : 1) + NC / (COMPRESSED64 ? 64 : 128))),
                "sparse_attn: invalid split grid");
  unsigned char const *ccache = nullptr;
  int const *cidx = nullptr, *cpages = nullptr;
  __nv_bfloat16 *kbf = nullptr;
  float *part = nullptr, *mlb = nullptr;
  if constexpr (NC > 0) {
    ccache = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 5>());
    cidx = buf_at<int const>(g, slot_at<BUF_SLOTS, 6>());
    cpages = buf_at<int const>(g, slot_at<BUF_SLOTS, 7>());
    if constexpr (sa_bf16k<NC,
                           (sa_rest_counter<4, REST...>() >= 0),
                           (sa_rest_counter<3, REST...>() >= 0),
                           H>()) {
      kbf = buf_at<__nv_bfloat16>(g, slot_at<BUF_SLOTS, 8>());
    }
  }
  if constexpr (DRAFT_TAIL > 0) {
    static_assert(slot_at<BUF_SLOTS, 5>() >= 0 && slot_at<BUF_SLOTS, 6>() >= 0,
                  "draft tail requires rows and history lengths");
    cidx = buf_at<int const>(g, slot_at<BUF_SLOTS, 5>());
    cpages = buf_at<int const>(g, slot_at<BUF_SLOTS, 6>());
  }
  if constexpr (NS > 1) {
    part = buf_at<float>(g, slot_at<BUF_SLOTS, 8>());
    mlb = buf_at<float>(g, slot_at<BUF_SLOTS, 9>());
  }
  static_assert(SELF::buf >= 0 && exchange_bytes[SELF::buf] == 0 &&
                    SELF::counter >= 0,
                "sparse_attn: its output in this GPU's memory, a counter of "
                "its tasks");
  // q: wq_b's K parts in slots (a gemm_fp8_tile's params {COMBINE_SLOTS, K,
  // H D, ..})
  static_assert(Q::v[0] == COMBINE_SLOTS && Q::v[2] == H * D && Q::buf >= 0 &&
                    Q::y >= 1 && Q::y <= 2,
                "sparse_attn: q is wq_b's K parts in slots (at most 2)");
  static_assert(KV::buf < 0 && KV::counter >= 0 && KV::v[0] == D &&
                    KV::v[1] == W && KV::x == T && KV::y == 1 && KV::z == 1,
                "sparse_attn: the window cache is kv_post's, one task (and "
                "counter) per token");
#if defined(STATIC_SPARSE_ATTN_NOP) && STATIC_SPARSE_ATTN_NOP
  // B30 ceiling: skip attn MMA but zero o_q so wo_a's bf16 0xFF-poll exits
  // (B27c left reset fill → 5.51 ms spin). Correctness off.
  {
    unsigned char *out = buf_at<unsigned char>(g, SELF::buf);
    // BF16O: [T][H*D] bf16; else e4m3 payload + scale bytes (act_quant layout).
    int const nbytes = BF16O ? (T * H * D * (int)sizeof(__nv_bfloat16))
                             : (T * H * D + ((H * D) / 32) * T);
    for (int i = (int)threadIdx.x; i < nbytes; i += (int)blockDim.x) {
      out[i] = 0;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#if SPARSE_GROUP_RELEASE
    cnt_add(g.cnt + SELF::counter + ((SA_GROUP_RELEASE && tk.y == 1) ? 1 : 0), 1);
#else
    cnt_add(g.cnt + SELF::counter, 1);
#endif
  }
  return;
#endif
#ifdef DSV41_SA_FLASHMLA_FUSED
  if constexpr (SPLIT_MODE == 7) {
    static_assert(H == 8 && D == 512 && W == 128 && BF16O);
    sa_flashmla_fused<NC, CAP, Q::y, PARAMS::v[4],
        sa_rest_counter<4, REST...>(), sa_rest_counter<3, REST...>(),
        param_or0<PARAMS, 9>() == 1>(
        buf_at<float const>(g, Q::buf),
        buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 4>()),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 2>()),
        buf_at<float const>(g, slot_at<BUF_SLOTS, 3>()),
        ccache, cidx, cpages, part, mlb, buf_at<__nv_bfloat16>(g, SELF::buf),
        g.cnt + KV::counter, g.cnt, g.cnt + SELF::counter, tk.z, L.sm, L.tb
            STAGE_STAMP_ARG(L.stage_stamps));
    L.ring_relaid = true;
  } else
#endif
  sparse_attn_task<H,
                   D,
                   W,
                   RD,
                   Q::y,
                   PARAMS::v[4],
                   NC,
                   CAP,
                   (sa_rest_counter<4, REST...>() >= 0),
                   (sa_rest_counter<3, REST...>() >= 0),
                   NS,
                   BF16O,
                   (SPLIT_MODE == 1),
                   (SPLIT_MODE == 2 || COMPRESSED64),
                   COMPRESSED64,
                   COMPACT_PARTIALS,
                   (SPLIT_MODE == 5),
                   (param_or0<KV, 4>() != 0),
                   (param_or0<PARAMS, 9>() == 1),
#if SPARSE_GROUP_RELEASE
                   DRAFT_TAIL,
                   SA_GROUP_RELEASE>(buf_at<float const>(g, Q::buf),
#else
                   DRAFT_TAIL>(buf_at<float const>(g, Q::buf),
#endif
                       buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 0>()),
                       buf_at<int const>(g, slot_at<BUF_SLOTS, 4>()),
                       buf_at<int const>(g, slot_at<BUF_SLOTS, 1>()),
                       buf_at<float const>(g, slot_at<BUF_SLOTS, 2>()),
                       buf_at<float const>(g, slot_at<BUF_SLOTS, 3>()),
                       ccache,
                       cidx,
                       cpages,
                       kbf,
                       part,
                       mlb,
                       buf_at<unsigned char>(g, SELF::buf),
                       g.cnt + KV::counter,
                       g.cnt + (sa_rest_counter<4, REST...>() >= 0
                                    ? sa_rest_counter<4, REST...>()
                                    : 0),
                       g.cnt + (sa_rest_counter<3, REST...>() >= 0
                                    ? sa_rest_counter<3, REST...>()
                                    : 0),
                       g.cnt + SELF::counter,
                       tk.x,
                       tk.y,
                       tk.z,
                       L.sm,
                       L.tb,
                       warm STAGE_STAMP_ARG(L.stage_stamps));
}

// dynamic shared memory: q, K, P, S and the rest, inside the ring area
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_sparse_attn() {
#ifdef DSV41_SA_FLASHMLA_FUSED
  if constexpr (param_or0<PARAMS, 8>() == 7) return sizeof(FlashNativeTile::SharedMemoryPlan);
#endif
  return SA_SMEM;
}

} // namespace static_mk
