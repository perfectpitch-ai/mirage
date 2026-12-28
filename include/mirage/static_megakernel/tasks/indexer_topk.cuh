// tasks/indexer_topk.cuh -- DeepSeek-V4.1's indexer top-k (model.py L585-597,
// Indexer.forward, and select_candidate_blocks L600-626): task t = token t,
// grid (T, 1, 1). Of token t's n = (p + 1) / R scores (indexer_score's, bf16),
// the K = min(KTOP, n) largest, in position order -> compress_idx[t][0 .. K)
// (positions, without the window's offset: sparse_attn's compress_idx), -1
// after. The official's topk(sorted=False) then sort: the same set where
// scores do not tie at the K-th; among scores equal to the K-th, this takes the
// lowest positions (torch's choice is unspecified). CSRC (L20, the candidate
// source): also the candidate blocks from the same scores: block b's score =
// the max over positions 8 b .. 8 b + 7 (< n), the block holding position n -
// 1 forced to +inf, the min(TOPB, blocks) largest kept (ties: the lowest
// blocks) -> a byte per block [T][CAP / 8] (1 = kept), read by the Reindex
// layers' indexer_score (later launches: computed after the release). The
// release, after compress_idx: the node's counter t += 1.
// The selection: bf16 scores as 16-bit keys ordered as the values (sign bit
// flipped, negatives inverted), a radix select of 2 passes of 8 bits (shared
// histograms), then a position-ordered compaction (each thread a run of
// positions, a block scan of its counts). warm = false (this node's first task
// on the SM): first a dry pass, the select and the compaction on stand-in
// keys, no global loads or stores, while the scores are on their way; one copy
// of the code for both passes.
#pragma once
#include "../core.cuh"

namespace static_mk {

#ifndef IT_CTAS
#define IT_CTAS 1
#endif
static_assert(IT_CTAS >= 1 && IT_CTAS <= 16, "indexer_topk: IT_CTAS in 1..16");
// IT_CLUSTER: the CTAS CTAs are one hardware cluster. The attention launch is 120 CTAs at cluster 8,
// so 2..8 CTAs of this task are always co-resident in one cluster, and the histogram can stay in
// shared memory with barrier.cluster as the rendezvous.
#ifndef IT_CLUSTER
#define IT_CLUSTER 0
#endif
static_assert(IT_CLUSTER == 0 || (IT_CTAS >= 2 && IT_CTAS <= 8),
              "indexer_topk: IT_CLUSTER needs IT_CTAS in 2..8");
__host__ __device__ constexpr int it_cta_scratch_ints(int ktop, int ctas) {
  return 258 + 3 * ctas + ktop + 4;
}
__host__ __device__ constexpr size_t it_cta_scratch_bytes(int tokens, int ktop,
                                                          int ctas) {
  // host.cuh ResetList fills with uint4: pad to a multiple of 16 B
  size_t n = (size_t)tokens * it_cta_scratch_ints(ktop, ctas) * 4;
  return (n + 15) / 16 * 16;
}

// timing build: the task's 2 stage stamps at step boundaries IT_STAMP0 and
// IT_STAMP1 (thread 0, after the barrier ending the step): 1 the scores ready
// (the wait), 2 the keys in shared memory, 3 the select's first pass, 4 its
// second, 7 the compaction's counts and their sums, 5 the compaction (the
// list in shared memory)
#ifndef IT_STAMP0
#define IT_STAMP0 1
#endif
#ifndef IT_STAMP1
#define IT_STAMP1 5
#endif
#define IT_MARK(p)                                                             \
  if (threadIdx.x == 0) {                                                      \
    if ((p) == IT_STAMP0) {                                                    \
      STAGE_STAMP_AT(0)                                                        \
    }                                                                          \
    if ((p) == IT_STAMP1) {                                                    \
      STAGE_STAMP_AT(1)                                                        \
    }                                                                          \
  }

// (13.ar.193) DIAGNOSTIC ONLY, never a default: build the CSRC block out entirely (the clear, the bkeys fill, the
// select and the mask write) to settle whether L20's post-release tail is that block at all. 13.ar.100 removed the
// block's parts one at a time and the tail never moved, so this removes all of it and nothing else.
#ifndef IT_CSRC_NOP
#define IT_CSRC_NOP 0
#endif
// (13.ar.195) DIAGNOSTIC ONLY. Splits the CSRC block so its cost can be attributed: bit 0 skips the clear, bit 1
// takes the degenerate path (kb == nb: no select, no compact), bit 2 skips the mask write. Arms other than 0 leave
// the mask wrong for the Reindex layers downstream, so only the L20 span is a valid reading from them -- that span is
// set by this block alone.
#ifndef IT_CSRC_SKIP
#define IT_CSRC_SKIP 0
#endif
// (13.ar.196) DIAGNOSTIC ONLY. With IT_CSRC_NOP on, adds a copy of the whole candidate-block body behind a guard the
// compiler cannot fold (n < 0 never holds at runtime: n = min((p + 1) / R, CAP) >= 0). Emitted code, never executed:
// if the span returns to its CSRC value the cost is the block's code bytes, not its arithmetic.
#ifndef IT_CSRC_CODEBLOAT
#define IT_CSRC_CODEBLOAT 0
#endif
// (13.ar.198) PRE: write the candidate mask before release and compile the post-release block out. At pos 31906,
// n=31907, nb=3989 > TOPB=2048, so the mask is the top-TOPB blocks (not every non-NINF). A keys-max!=NINF PRE is
// not bit-exact here; exact select+compact-before-release is 7769/7769 but washes the span. Default 0.
#ifndef IT_CSRC_PRE
#define IT_CSRC_PRE 0
#endif

// (13.ar.99/198) IT_CSRC_FAST: only when kb>=nb (TOPB>=nb) the select is degenerate. At pos 31906 nb=3989>TOPB, so
// FAST is a no-op (falls through to select); Extra=-DIT_CSRC_FAST=1 is 7769/7769 with L20 p100 unchanged.
#ifndef IT_CSRC_FAST
#define IT_CSRC_FAST 0
#endif

#ifndef IT_CSRC_NOINLINE
#define IT_CSRC_NOINLINE 0
#endif
// (13.ar.199) Grid (T, 2, 1) on CSRC layers: y=0 runs indexer_topk without the post-release CSRC body
// (NOP shape on SM-first), y=1 waits on the same scores and writes the top-TOPB candidate mask alone on a
// second SM. hand_plan's topk_first already gives each compress_idx CTA its own SM when cap > 2048.
#ifndef IT_CSRC_SPLIT
#define IT_CSRC_SPLIT 1
#endif
// IT_TOPK_GRID_Y is per-instantiation: 2 only when SPLIT and this node is CSRC (see run_indexer_topk).

// (13.ar.96) IT_DRY_N: with the warm-up pass kept, bound it. Its only job is to execute every loop body
// once, so IT_DRY_N runs it on the first IT_DRY_N keys, never below k so the select is still a valid k-th
// largest. Measured at 2048: 9.2 us on the node for 0.7 us of the 4.46 it could recover, so keeping it is
// not the default; 0 = all n, which is the pre-13.ar.96 behaviour.
#ifndef IT_DRY_N
#define IT_DRY_N 0
#endif

// (13.ar.96) IT_NO_DRY skips this task's warm-up pass. The pass exists to put the code in the instruction
// cache before the real pass, and it has to walk all n stand-in keys to do it: 26.46 us at n = 15953, and
// what it buys is 4.46 us off the real pass (22.05 warm against 26.51 cold). It only pays if several real
// tasks follow it on the same SM (the `warm` argument is per SM), and at T = 1 with one CTA there is exactly
// one -- so at B = 1 the default is to skip it. Bounded instead of skipped is worse still: IT_DRY_N = 2048
// costs 9.2 us on the node and saves 0.7 of the 4.46.
#ifndef IT_NO_DRY
#define IT_NO_DRY (T == 1)
#endif
// (indexer top-k, 2026-12-15) IT_TOPK_FAST (default off), on top of the committed task: (1) the task runs its dry pass
// whenever its token's scores are not complete yet (whether or not the runtime marks the task warm: the runtime skips
// the dry pass at T > 1), so the code the real pass runs is fetched during the ~34 us the task waits for the scores;
// (2) the fill loads the scores 16 B at a time with all of a thread's loads in flight; (3) the selection's two passes
// read the keys 16 B at a time. The keys, the histograms, the threshold key and its above-count, and the position-ordered
// compaction are the same as the default path's, bit for bit.
#ifndef IT_TOPK_FAST
#define IT_TOPK_FAST 0
#endif
#ifndef IT_SPIN_PRE_NS
#define IT_SPIN_PRE_NS 0
#endif
#ifndef IT_SPIN_POST_NS
#define IT_SPIN_POST_NS 0
#endif
__device__ __forceinline__ void it_spin_ns(unsigned long long ns) {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}
constexpr int IT_KEY_PINF = 0xFFFF; // above every bf16 key (a forced block)
// shared memory: keys [CAP] and block keys [CAP / 8] (16-bit), then (16-B
// aligned) the histogram (256 + 2 ints), the scan's 16 ints and the list
// (KTOP ints)
// (13.ar.94) IT_MASK: the compaction in one vectorized pass plus a bitmask. The two scalar passes
// (count, then emit) read all n keys two bytes at a time. One pass over uint4 (8 keys a load) can set
// a bit per key >= tk instead, and the emission then walks only the set bits -- about k + the ties at
// the threshold, not n. The selection is unchanged: threads own ascending position runs, so set bits
// in ascending order are position order, which is what the output already is.
#ifndef IT_MASK
#define IT_MASK 0
#endif
#ifndef IT_WARP_COMPACT
#define IT_WARP_COMPACT 0
#endif
// (13.ar.99) IT_FILL_VEC: the key fill loads 16 B per load and stores its 8 keys as one uint4.
// ld16_relaxed carries a "memory" clobber, so the 16 fills of a thread go one L2 round trip at a time
// (472 cycles each); ld16_poll is the same instruction without the clobber and they pipeline. The 8
// half-word stores become one 16-B store. Off by default.
#ifndef IT_FILL_VEC
#define IT_FILL_VEC 0
#endif
// (13.ar.99) IT_SEL_VEC: the radix passes read the keys 16 B at a time (8 keys a load) instead of two
// bytes. Same atomics, an eighth of the load instructions. Off by default.
#ifndef IT_SEL_VEC
#define IT_SEL_VEC 0
#endif

// (H100 topk prep) IT_FILL_PIPE (default 1): split the vector fill into dry stand-ins and
// the real 4-load pipeline (4 uint4 loads in flight before any use) and convert a 32-bit
// word with it_key2; bit-exact keys.
#ifndef IT_FILL_PIPE
#define IT_FILL_PIPE 1
#endif

// one 32-bit word per 32 positions, per thread: a thread owns whole words, so no atomics
__host__ __device__ constexpr int it_mask_words(int cap) {
  return 256 * (((cap + 255) / 256 + 31) / 32);
}

__host__ __device__ constexpr int it_hist_off(int cap) {
  return ((cap + cap / 8) * 2 + 15) / 16 * 16;
}
__host__ __device__ constexpr int it_smem(int cap, int ktop) {
  return it_hist_off(cap) + (260 + 16 + ktop) * 4 + it_mask_words(cap) * 4;
}
__device__ __forceinline__ uint32_t it_key(uint32_t b) { // bf16 bits -> key
  return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
}
constexpr uint32_t IT_KEY_NINF = 0x007Fu; // it_key(-inf = 0xFF80)

// exclusive prefix sums over the CTA's 256 threads of (a, b); red: 16 ints
// of shared memory. Every thread calls it (barriers)
__device__ __forceinline__ void
    it_scan2(int a, int b, int &pa, int &pb, int *red) {
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  int ia = a, ib = b;
  for (int d = 1; d < 32; d <<= 1) {
    int const xa = __shfl_up_sync(0xffffffffu, ia, d),
              xb = __shfl_up_sync(0xffffffffu, ib, d);
    if (l >= d) {
      ia += xa;
      ib += xb;
    }
  }
  if (l == 31) {
    red[w] = ia;
    red[8 + w] = ib;
  }
  __syncthreads();
  int oa = 0, ob = 0;
  for (int i = 0; i < w; i++) {
    oa += red[i];
    ob += red[8 + i];
  }
  pa = oa + ia - a;
  pb = ob + ib - b;
  __syncthreads();
}

// (13.ar.582) IT_REG (default 0): indexer_topk_task keeps a token's keys in registers between its steps instead of
// reading them back from shared memory for each one. Thread t owns the run of positions [t * PER, min(n, (t + 1) *
// PER)), PER = CAP / 256 rounded up to a multiple of 8, so its 16-B loads of the scores are aligned and the run's keys
// (PER / 2 uint32, two a word) stay in registers. The steps become: the fill, which also counts the high bytes (the
// first radix pass, so its shared-memory pass over the keys is gone); the low-byte histogram of the prefix's keys
// (registers, one atomic each, as before); the compaction's counts (registers); the emission (registers). The
// arithmetic that decides the list is it_select's own: the same 256-bin histograms (sums of the same counts), the
// same warp scan from the top bin, so the same threshold key tk and the same count above it. The compaction lists
// the positions with a key above tk, then the first (by position) of those equal to it: the thread's run replaces
// the old run of (n + 255) / 256 positions, which only changes who counts a position, not the position order of the
// output or which tied positions are taken. The passes over the scores: the fill from global memory (2 n bytes,
// once), then three over registers; before: the fill, then four over the keys in shared memory (2 n bytes each).
// Only the one-CTA task; a build whose post-release candidate body reads the keys from shared memory
// (CSRC without IT_CSRC_SPLIT) keeps that path.
#ifndef IT_REG
#define IT_REG 0
#endif

#ifndef IT_C3FILL
// (ar717 C3FILL, default off; -DIT_C3FILL=1 / DSV41_STATIC_IT_C3FILL=1) the
// C3 candidate-pruned reindex top-k's real key fill batches four candidate
// blocks' ld16_poll loads in flight per iteration (the dense IT_FILL_PIPE
// pattern; the unbatched loop runs 8 sequential L2 round trips per thread),
// and the candidate mask scan loads one 16-B vector per thread instead of
// strided byte loops. Same blocks, bpos order, keys, threshold, tie rule,
// partial last block and dense fallback: bit-exact.
#define IT_C3FILL 0
#endif
#ifndef DSV41_IT_KEY2_PRMT
// (r23-sass-micro23, default off) it_key2 from a PRMT sign-extension + one LOP3:
// prmt(w, w, 0xBB99) sign-extends byte 1 to bytes 0/1 and byte 3 to bytes 2/3
// (0xFFFF in a half whose bf16 sign bit is set, 0x0000 otherwise); then
// w ^ (neg | 0x80008000) is the same ordered key as the shift/mask/multiply form
// (bit-exact: exhaustively checked over all 65536 low halves + 200k random
// 32-bit words). Saves 2 of the 4 instructions per word (32 of the 32-key fill
// body). Device-only: exact same fallback on the host.
#define DSV41_IT_KEY2_PRMT 1
#endif

// two bf16 (a 32-bit word) as two keys: the sign bit set -> the key is the inverted bits (0 in bit 15), else
// the bits with bit 15 set. it_key on each half, without a branch: the mask per half is 0x8000 + s * 0x7FFF
__host__ __device__ __forceinline__ uint32_t it_key2(uint32_t w) {
#if DSV41_IT_KEY2_PRMT && defined(__CUDA_ARCH__)
  uint32_t neg;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(w), "r"(w), "r"(0xBB99u));
  return w ^ (neg | 0x80008000u);
#else
  uint32_t const s = (w >> 15) & 0x00010001u;
  return w ^ (0x80008000u | (s * 0x7FFFu));
#endif
}

// (IT_REG) the step after each histogram: it_select's warp-0 scan of the 256 bins from the top, the bin
// holding rank `need` into hist[256] and the count above it into hist[257]. Every thread calls it (barrier)
__device__ __forceinline__ void it_pick(int *hist, int need) {
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (w == 0) { // lane l: bins 255 - 8 l .. 248 - 8 l, from the top
    int cnt[8], s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      cnt[j] = hist[255 - 8 * l - j];
      s += cnt[j];
    }
    int incl = s;
    for (int d = 1; d < 32; d <<= 1) {
      int const x = __shfl_up_sync(0xffffffffu, incl, d);
      if (l >= d) {
        incl += x;
      }
    }
    int above = incl - s;
    if (above < need && need <= incl) { // one lane
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (above + cnt[j] >= need) {
          hist[256] = 255 - 8 * l - j;
          hist[257] = above;
          break;
        }
        above += cnt[j];
      }
    }
  }
  __syncthreads();
}

// (IT_REG) one pass of the selection on nn keys (the dry pass: stand-ins; the real one: the scores of token t,
// sb) for the kd-th largest: the histogram of the high bytes is counted while the keys arrive. hist: 258
// ints, red: 16, sel: KTOP ints (written only when `real`). Every thread calls it (barriers).
template <int CAP>
__device__ __forceinline__ void it_reg_pass(unsigned char const *sb, bool real, int nn, int kd,
                                            int *hist, int *red, int *sel STAGE_STAMP_PARAM) {
  constexpr int PER = ((CAP / 256) + 7) / 8 * 8; // a thread's positions (a multiple of 8)
  constexpr int NR = PER / 8;                    // its uint4 of keys
  static_assert(CAP % 256 == 0 && 256 * PER >= CAP, "indexer_topk: the runs cover the row");
  int const tid = threadIdx.x, lo = tid * PER, hi = min(nn, lo + PER);
  uint32_t k[NR * 4]; // keys 8 q .. 8 q + 7 in k[4 q .. 4 q + 3], two a word
  if (tid < 256) {
    hist[tid] = 0;
  }
  // the loads together, before any of their uses: issued in order, none waits for the one before it
#pragma unroll
  for (int q = 0; q < NR; q++) {
    int const base = lo + 8 * q;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (base < hi) { // only inside [0, nn): the row may end before the last run does
      v = real ? ld16_relaxed(sb + 2 * base)
               : make_uint4(base * 0x9E3779B9u, base * 0x85EBCA6Bu, base * 0xC2B2AE35u,
                            base * 0x27D4EB2Fu);
    }
    k[4 * q] = it_key2(v.x);
    k[4 * q + 1] = it_key2(v.y);
    k[4 * q + 2] = it_key2(v.z);
    k[4 * q + 3] = it_key2(v.w);
  }
  __syncthreads(); // the keys in every thread's registers, the histogram clear
  IT_MARK(2)
  // the first radix pass: the high byte of every key (the fill's counts; the same sum as it_select's)
  if (kd > 0) {
#pragma unroll
    for (int q = 0; q < NR; q++) {
      int const base = lo + 8 * q;
      if (base < hi) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (base + j < hi) {
            uint32_t const key = (k[4 * q + (j >> 1)] >> (16 * (j & 1))) & 0xFFFFu;
            atomicAdd(&hist[key >> 8], 1);
          }
        }
      }
    }
  }
  __syncthreads();
  if (kd > 0) {
    it_pick(hist, kd); // the high byte of the kd-th key
    uint32_t const prefix = (uint32_t)hist[256];
    int const gt = hist[257];
    int const need = kd - gt;
    IT_MARK(3)
    __syncthreads(); // hist[256], hist[257] read before the clear
    if (tid < 256) {
      hist[tid] = 0;
    }
    __syncthreads();
    // the second radix pass: the low byte of the keys with that high byte
#pragma unroll
    for (int q = 0; q < NR; q++) {
      int const base = lo + 8 * q;
      if (base < hi) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (base + j < hi) {
            uint32_t const key = (k[4 * q + (j >> 1)] >> (16 * (j & 1))) & 0xFFFFu;
            if ((key >> 8) == prefix) {
              atomicAdd(&hist[key & 0xFFu], 1);
            }
          }
        }
      }
    }
    __syncthreads();
    it_pick(hist, need);
    uint32_t const tk = (prefix << 8) | (uint32_t)hist[256];
    int const eq = need - hist[257]; // kd - (the keys above tk)
    IT_MARK(4)
    __syncthreads();
    // the compaction's counts over the thread's run
    int ngt = 0, neq = 0;
#pragma unroll
    for (int q = 0; q < NR; q++) {
      int const base = lo + 8 * q;
      if (base < hi) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (base + j < hi) {
            uint32_t const key = (k[4 * q + (j >> 1)] >> (16 * (j & 1))) & 0xFFFFu;
            ngt += key > tk;
            neq += key == tk;
          }
        }
      }
    }
    int pg, pe;
    it_scan2(ngt, neq, pg, pe, red);
    IT_MARK(7)
    // the emission: the keys above tk, then the first `eq` (by position) of those equal to it
    int o = pg + min(pe, eq), es = pe;
#pragma unroll
    for (int q = 0; q < NR; q++) {
      int const base = lo + 8 * q;
      if (base < hi) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int const i = base + j;
          if (i < hi) {
            uint32_t const key = (k[4 * q + (j >> 1)] >> (16 * (j & 1))) & 0xFFFFu;
            if (key > tk || (key == tk && es++ < eq)) {
              if (real) {
                sel[o] = i;
              }
              o++;
            }
          }
        }
      }
    }
  }
}

// PRIVATE COMPILE-ONLY PROTOTYPE. No allocation: borrow the CTA's existing
// 512-column allocation. The audited T6 hand plans put topk first and alone
// on its CTA. Other schedules/task predecessors require a separate audit.
#ifndef IT_TMEM
#define IT_TMEM 0
#endif
#ifndef IT_TMEM_TOPK_ONLY_QUEUES
#define IT_TMEM_TOPK_ONLY_QUEUES 0
#endif
static_assert(!IT_TMEM || IT_TMEM_TOPK_ONLY_QUEUES,
              "IT_TMEM needs host-checked topk-only queues");

__device__ __forceinline__ void it_tm_st4(uint32_t addr, uint4 v) {
  // addr is warp-uniform; lane l writes row 32*(warp%4)+l.
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  // Bound live source fragments and establish completion, not merely issue.
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ uint4 it_tm_ld4(uint32_t addr) {
  uint4 v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  // Explicit register operands prevent the compiler moving uses above wait.
  asm volatile("tcgen05.wait::ld.sync.aligned;"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) :: "memory");
  return v;
}

// No long-lived key array: at most one x4 fragment (8 keys) is resident.
// Each outer q loop is rolled; only the fixed 8-key fragment is unrolled.
template <int CAP>
__device__ __forceinline__ void it_tmem_pass(unsigned char const *sb, bool real,
    int nn, int kd, int *hist, int *red, int *sel, uint32_t tb STAGE_STAMP_PARAM) {
  constexpr int PER = ((CAP / 256) + 7) / 8 * 8;
  constexpr int NR = PER / 8;
  constexpr int WORDS = PER / 2;
  constexpr int BANK = WORDS <= 32 ? 32 : 64;
  static_assert(CAP % 256 == 0 && WORDS <= 64,
                "private TMEM prototype covers CAP<=32768 in aligned runs");
  int const tid = threadIdx.x, warp = tid >> 5;
  int const lo = tid * PER, hi = min(nn, lo + PER);
  // NVIDIA PTX 9.7.18.8.1 (warp access restriction), Figure 186 (32x32b).
  // All lanes use the SAME base address; the instruction supplies lane offset.
  uint32_t const ta = tb + (uint32_t((warp & 3) * 32) << 16)
                          + uint32_t((warp >> 2) * BANK);
  hist[tid] = 0;
  __syncthreads(); // 256 participants: hist clear before any histogram adds.
#pragma unroll 1
  for (int q = 0; q < NR; ++q) {
    int const base = lo + 8 * q;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (base < hi) {
      v = real ? ld16_relaxed(sb + 2 * base)
               : make_uint4(base * 0x9E3779B9u, base * 0x85EBCA6Bu,
                            base * 0xC2B2AE35u, base * 0x27D4EB2Fu);
    }
    v = make_uint4(it_key2(v.x), it_key2(v.y), it_key2(v.z), it_key2(v.w));
    it_tm_st4(ta + 4 * q, v); // unconditional warp collective, including tail.
    uint32_t const words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (kd > 0 && base + j < hi) {
        uint32_t const key = (words[j >> 1] >> (16 * (j & 1))) & 0xffffu;
        atomicAdd(&hist[key >> 8], 1);
      }
    }
  }
  // Every writer completed its stores. Publish TMEM accesses across threads
  // using the canonical wait/fence-before/barrier/fence-after handoff.
  fence_before();
  __syncthreads(); // 256 arrivals; all st/wait::st and high histogram complete.
  fence_after();
  IT_MARK(2)
  if (kd > 0) { // CTA-uniform; no tcgen05 collective behind lane-varying guard.
    it_pick(hist, kd);
    uint32_t const prefix = hist[256];
    int const need = kd - hist[257];
    IT_MARK(3)
    __syncthreads(); // 256: every thread snapshots old histogram metadata.
    hist[tid] = 0;
    __syncthreads(); // 256: clear before low histogram additions.
#pragma unroll 1
    for (int q = 0; q < NR; ++q) {
      uint4 const v = it_tm_ld4(ta + 4 * q);
      uint32_t const words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (lo + 8 * q + j < hi) {
          uint32_t const key = (words[j >> 1] >> (16 * (j & 1))) & 0xffffu;
          if ((key >> 8) == prefix) atomicAdd(&hist[key & 0xffu], 1);
        }
      }
    }
    __syncthreads(); // 256: all low histogram integer adds complete.
    it_pick(hist, need);
    uint32_t const tk = (prefix << 8) | uint32_t(hist[256]);
    int const eq = need - hist[257];
    IT_MARK(4)
    __syncthreads(); // 256: all threshold/tie-budget snapshots complete.
    int ngt = 0, neq = 0;
#pragma unroll 1
    for (int q = 0; q < NR; ++q) {
      uint4 const v = it_tm_ld4(ta + 4 * q);
      uint32_t const words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (lo + 8 * q + j < hi) {
          uint32_t const key = (words[j >> 1] >> (16 * (j & 1))) & 0xffffu;
          ngt += key > tk;
          neq += key == tk;
        }
      }
    }
    int pg, pe;
    it_scan2(ngt, neq, pg, pe, red); // unchanged 256-thread positional prefix.
    IT_MARK(7)
    int o = pg + min(pe, eq), es = pe;
#pragma unroll 1
    for (int q = 0; q < NR; ++q) {
      uint4 const v = it_tm_ld4(ta + 4 * q);
      uint32_t const words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int const i = lo + 8 * q + j;
        if (i < hi) {
          uint32_t const key = (words[j >> 1] >> (16 * (j & 1))) & 0xffffu;
          if (key > tk || (key == tk && es++ < eq)) {
            if (real) sel[o] = i;
            ++o;
          }
        }
      }
    }
  }
  // Every ld helper waited. Carry completion to next dry/real pass and
  // to task return/kernel_end's deallocation, including another warp.
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  fence_before();
  __syncthreads(); // 256: all key consumers complete before region reuse/free.
  fence_after();
}

// (H100 topk prep) IT_SEL_PRED (default 1): the second radix pass uses one predicated
// shared-memory reduction atomic per key instead of a branch around atomicAdd; same
// increments, same histogram bits.
#ifndef IT_SEL_PRED
#define IT_SEL_PRED 1
#endif
// predicated shared +1 at hist[key & 0xFF] when key >> 8 == prefix (hbase = su32(hist)).
// The address is formed unconditionally and the increment is predicated in PTX.
__device__ __forceinline__ void it_hist_add_low(uint32_t hbase, uint32_t key,
                                                uint32_t prefix) {
  // (vopt-attn2) branchless: a non-matching key increments the dummy bin 256
  // (hist[256] is overwritten by the bin-selection lane before it is read); an
  // unconditional red.shared.add keeps ptxas from branching (BSSY/BRA/BSYNC)
  // around the warp-aggregated ATOMS.POPC.INC.32.
  uint32_t const idx = (key >> 8) == prefix ? (key & 0xFFu) : 256u;
  uint32_t const addr = hbase + (idx << 2);
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(addr) : "memory");
}

// (DSV41_IT_SEL_SLIM, default off) the second radix pass over 8 keys a load:
// the same increments as two it_hist_add_low calls per 32-bit key pair, with the
// high-byte compare done on the masked half-word (no shift-out of the high
// byte) and the low-byte histogram address formed directly as
// hbase + (byte & 0xFF) * 4 (one IMAD, no separate shift + mask + add) and the
// high key's low byte extracted by PRMT (no shift).  A non-matching key still
// increments the dummy bin 256 unconditionally, so ptxas keeps the
// warp-aggregated ATOMS.POPC.INC.32; hist[256] is overwritten before it is
// read.  Bit-exact: the same histogram increments per key.
#ifndef DSV41_IT_SEL_SLIM
#define DSV41_IT_SEL_SLIM 1
#endif
#if DSV41_IT_SEL_SLIM
__device__ __forceinline__ void it_hist_add_low_pair(uint32_t w, uint32_t pfx8,
                                                     uint32_t pfx24, uint32_t hbase,
                                                     uint32_t dummy) {
  // low key of the word: high byte = (w >> 8) & 0xFF, low byte = w & 0xFF
  uint32_t a0, a1;
  asm("mad.lo.u32 %0, %1, 4, %2;" : "=r"(a0) : "r"(w & 0xFFu), "r"(hbase));
  // high key of the word: low byte = byte 2 of w, extracted to byte 0 (upper
  // bytes select a zero source: selector 0x4442)
  uint32_t const zreg = 0u;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a1) : "r"(w), "r"(zreg), "r"(0x4442u));
  asm("mad.lo.u32 %0, %1, 4, %2;" : "=r"(a1) : "r"(a1), "r"(hbase));
  bool const p0 = (w & 0x0000FF00u) == pfx8;
  bool const p1 = (w & 0xFF000000u) == pfx24;
  uint32_t const d0 = p0 ? a0 : dummy;
  uint32_t const d1 = p1 ? a1 : dummy;
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(d0) : "memory");
  asm volatile("red.shared.add.u32 [%0], 1;" ::"r"(d1) : "memory");
}
#if (DSV41_IT_SEL_SLIM >= 2) || SASS7_IT_SEL_PRED
// optional arm (not enabled by =1): the non-matching increment is predicated
// instead of redirected to the dummy bin (one less select per key); validate
// that ptxas keeps ATOMS.POPC.INC.32 under the predicate before adopting.
__device__ __forceinline__ void it_hist_add_low_pair_pred(uint32_t w, uint32_t pfx8,
                                                          uint32_t pfx24, uint32_t hbase) {
  asm volatile(
      "{\n\t"
      ".reg .pred p0, p1;\n\t"
      ".reg .u32 t0, t1, u0, u1;\n\t"
      "and.b32 t0, %0, 0x0000ff00;\n\t"
      "setp.eq.u32 p0, t0, %1;\n\t"
      "and.b32 u0, %0, 0x000000ff;\n\t"
      "mad.lo.u32 u0, u0, 4, %3;\n\t"
      "@p0 red.shared.add.u32 [u0], 1;\n\t"
      "and.b32 t1, %0, 0xff000000;\n\t"
      "setp.eq.u32 p1, t1, %2;\n\t"
      "prmt.b32 u1, %0, %4, 0x4442;\n\t"
      "mad.lo.u32 u1, u1, 4, %3;\n\t"
      "@p1 red.shared.add.u32 [u1], 1;\n\t"
      "}" ::"r"(w),
      "r"(pfx8), "r"(pfx24), "r"(hbase)
      : "memory");
}
#endif
#endif

// the k-th largest (1 <= k <= n) of the n keys in shared memory: tk the
// threshold key, gt the keys above it (k - gt of the keys equal to tk make k).
// hist: 256 + 2 ints of shared memory. Every thread calls it (barriers)
__device__ __forceinline__ void it_select(uint16_t const *keys,
                                          int n,
                                          int k,
                                          int *hist,
                                          uint32_t &tk,
                                          int &gt STAGE_STAMP_PARAM) {
  int const tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  uint32_t prefix = 0;
  int need = k;
  gt = 0;
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    hist[tid] = 0; // 256 threads, 256 bins
    __syncthreads();
    uint32_t const hbase = su32(hist);
    (void)hbase;
    // (vopt-attn2) hoist the pass branch outside the scan loops so ptxas
    // specializes pass 0 and pass 1 (with the pass test inside the key loop the
    // two bodies interleave and every key branches on pass).
    if (IT_SEL_VEC || IT_TOPK_FAST) { // 8 keys a load; the tail is the same scalar loop
      uint4 const *const src = reinterpret_cast<uint4 const *>(keys);
      int const nw = n >> 3;
      if (pass == 0) {
#pragma unroll 1
        for (int wi = tid; wi < nw; wi += 256) {
          uint4 const v = src[wi];
          uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t const key = (wv[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
            atomicAdd(&hist[key >> 8], 1);
          }
        }
        for (int i = 8 * nw + tid; i < n; i += 256) {
          atomicAdd(&hist[keys[i] >> 8], 1);
        }
      } else {
#if DSV41_IT_SEL_SLIM
        uint32_t const pfx8 = prefix << 8, pfx24 = prefix << 24;
        uint32_t const dummy = hbase + 256u * 4u;
#pragma unroll 1
        for (int wi = tid; wi < nw; wi += 256) {
          uint4 const v = src[wi];
#if (DSV41_IT_SEL_SLIM >= 2) || SASS7_IT_SEL_PRED
          it_hist_add_low_pair_pred(v.x, pfx8, pfx24, hbase);
          it_hist_add_low_pair_pred(v.y, pfx8, pfx24, hbase);
          it_hist_add_low_pair_pred(v.z, pfx8, pfx24, hbase);
          it_hist_add_low_pair_pred(v.w, pfx8, pfx24, hbase);
#else
          it_hist_add_low_pair(v.x, pfx8, pfx24, hbase, dummy);
          it_hist_add_low_pair(v.y, pfx8, pfx24, hbase, dummy);
          it_hist_add_low_pair(v.z, pfx8, pfx24, hbase, dummy);
          it_hist_add_low_pair(v.w, pfx8, pfx24, hbase, dummy);
#endif
        }
#else
#pragma unroll 1
        for (int wi = tid; wi < nw; wi += 256) {
          uint4 const v = src[wi];
          uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t const key = (wv[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
#if IT_SEL_PRED
            it_hist_add_low(hbase, key, prefix);
#else
            if ((key >> 8) == prefix) {
              atomicAdd(&hist[key & 0xFFu], 1);
            }
#endif
          }
        }
#endif
        for (int i = 8 * nw + tid; i < n; i += 256) {
          uint32_t const key = keys[i];
#if IT_SEL_PRED
          it_hist_add_low(hbase, key, prefix);
#else
          if ((key >> 8) == prefix) {
            atomicAdd(&hist[key & 0xFFu], 1);
          }
#endif
        }
      }
    } else {
      if (pass == 0) {
        for (int i = tid; i < n; i += 256) {
          atomicAdd(&hist[keys[i] >> 8], 1);
        }
      } else {
        for (int i = tid; i < n; i += 256) {
          uint32_t const key = keys[i];
#if IT_SEL_PRED
          it_hist_add_low(hbase, key, prefix);
#else
          if ((key >> 8) == prefix) {
            atomicAdd(&hist[key & 0xFFu], 1);
          }
#endif
        }
      }
    }
    __syncthreads();
    if (w == 0) { // lane l: bins 255 - 8 l .. 248 - 8 l, from the top
      int cnt[8], s = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        cnt[j] = hist[255 - 8 * l - j];
        s += cnt[j];
      }
      int incl = s;
      for (int d = 1; d < 32; d <<= 1) {
        int const x = __shfl_up_sync(0xffffffffu, incl, d);
        if (l >= d) {
          incl += x;
        }
      }
      int above = incl - s;
      if (above < need && need <= incl) { // one lane
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (above + cnt[j] >= need) {
            hist[256] = 255 - 8 * l - j;
            hist[257] = above;
            break;
          }
          above += cnt[j];
        }
      }
    }
    __syncthreads();
    uint32_t const bin = hist[256];
    int const a = hist[257];
#if !SASS7_IT_SELECT_BAR
    __syncthreads();
#endif
    gt += a;
    need -= a;
    prefix = pass == 0 ? bin : (prefix << 8) | bin;
    if (pass == 0) {
      IT_MARK(3)
    }
  }
  tk = prefix;
}

// position-ordered compaction of the selection: the keys above tk, and the
// first `eq` (by position) of those equal to tk. Thread: a run of positions;
// emit(i, j): position i is the j-th selected. Every thread calls it.
// (H100 topk prep) IT_MASK_REG (default 1): the default compaction keeps a thread's
// selected-bit mask in registers instead of a shared mask or a second key scan.
#ifndef IT_MASK_REG
#define IT_MASK_REG 1
#endif

template <int CAP = 32768, class EMIT>
__device__ __forceinline__ void it_compact(uint16_t const *keys,
                                           int n,
                                           uint32_t tk,
                                           int eq,
                                           int *red,
                                           uint32_t *mask,
                                           EMIT emit STAGE_STAMP_PARAM) {
  if (IT_MASK && mask) {
    // per is a multiple of 32, so a thread's run is whole words: it clears, sets and reads its own
    int const per = ((n + 255) / 256 + 31) & ~31,
              lo = min(n, (int)threadIdx.x * per), hi = min(n, lo + per),
              nw = per >> 5;
    uint32_t *const my = mask + (size_t)threadIdx.x * nw;
    int ngt = 0, neq = 0;
    uint4 const *const src = reinterpret_cast<uint4 const *>(keys);
    int const w0 = (int)(threadIdx.x % (unsigned)nw),
              q0 = (int)(threadIdx.x >> 2) & 3; // the rotation: lanes, banks
#pragma unroll 1
    for (int ww = 0; ww < nw; ww++) {
      int const w = (nw & (nw - 1)) ? (ww + w0) % nw : (ww + w0) & (nw - 1);
      int const base = lo + (w << 5); // 32 positions: 4 uint4
      int const qn = min(4, (hi - base + 7) >> 3);
      uint32_t m = 0;
#pragma unroll
      for (int qq = 0; qq < 4; qq++) {
        int const q = (qq + q0) & 3;
        if (q < qn) {
          uint4 const v = src[(base >> 3) + q];
          uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            int const i = base + (q << 3) + j;
            if (i < hi) {
              uint32_t const key = (wv[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
              bool const g = key > tk;
              ngt += g;
              neq += key == tk;
              m |= (uint32_t)(g | (key == tk)) << ((q << 3) + j);
            }
          }
        }
      }
      my[w] = m;
    }
    int pg, pe;
    it_scan2(ngt, neq, pg, pe, red);
    IT_MARK(7)
    int o = pg + min(pe, eq), es = pe;
#pragma unroll 1
    for (int w = 0; w < nw; w++) {
      uint32_t m = my[w];
      int const base = lo + (w << 5);
      while (m) {
        int const b = __ffs(m) - 1;
        m &= m - 1;
        int const i = base + b;
        if (keys[i] > tk) { // only >= tk is set, so the other case is the tie
          emit(i, o++);
        } else {
          if (es < eq) {
            emit(i, o++);
          }
          es++;
        }
      }
    }
    return;
  }
#if IT_WARP_COMPACT
  // Warps own consecutive, nonoverlapping position ranges. Read consecutive
  // keys per warp, count via ballots, then use the same global tie budget.
  int const w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int const per_warp = (n + 255) / 256 * 32;
  int const begin = w * per_warp, end = min(n, begin + per_warp);
  int gt = 0, same = 0;
  for (int base = begin; base < end; base += 32) {
    int i = base + lane;
    uint32_t k = i < end ? keys[i] : 0;
    gt += __popc(__ballot_sync(0xffffffffu, i < end && k > tk));
    same += __popc(__ballot_sync(0xffffffffu, i < end && k == tk));
  }
  if (lane == 0) { red[w] = gt; red[8+w] = same; }
  __syncthreads();
  gt = 0; same = 0;
  for (int j = 0; j < w; ++j) { gt += red[j]; same += red[8+j]; }
  __syncthreads();
  IT_MARK(7)
  unsigned const lower = (1u << lane) - 1u;
  for (int base = begin; base < end; base += 32) {
    int i = base + lane;
    uint32_t k = i < end ? keys[i] : 0;
    unsigned g = __ballot_sync(0xffffffffu, i < end && k > tk);
    unsigned e = __ballot_sync(0xffffffffu, i < end && k == tk);
    int const ties = same + __popc(e & lower);
    int const out = gt + __popc(g & lower) + min(eq, ties);
    unsigned const bit = 1u << lane;
    if ((g & bit) || ((e & bit) && ties < eq)) emit(i, out);
    gt += __popc(g);
    same += __popc(e);
  }
  return;
#endif
#if !IT_MASK_REG
  int const per = (n + 255) / 256, lo = min(n, (int)threadIdx.x * per),
            hi = min(n, lo + per);
#endif
#if IT_MASK_REG
  // Bit (i - lo) is set for key >= tk, in a compile-time local array (registers,
  // static word index: no local memory, shared mask or rotation).
  // (vopt-attn2) thread ranges are aligned to 8 keys (16 B), so the count pass
  // loads 8 keys per LDS.128; ngt = popcount(mask) - neq drops the third compare
  // per key. Emit/position order is unchanged (contiguous ranges in thread order).
  constexpr int PER_MAX = (CAP + 255) / 256;
  constexpr int NW = (((PER_MAX + 7) & ~7) + 31) / 32;
  int const per = (((n + 255) / 256) + 7) & ~7;
  int const lo = min(n, (int)threadIdx.x * per), hi = min(n, lo + per);
  uint32_t m[NW];
  int neq = 0;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    uint32_t bits = 0;
    int const base = lo + (w << 5);
#pragma unroll
    for (int q = 0; q < 4; q++) {
      int const i0 = base + (q << 3);
      if (i0 + 8 <= hi) {
        uint4 const v = reinterpret_cast<uint4 const *>(keys)[i0 >> 3];
        uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
#if SASS7_IT_MASK_OR
        uint32_t eqb = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) {
          uint32_t const key = (wv[k >> 1] >> (16 * (k & 1))) & 0xFFFFu;
          uint32_t const bm = 1u << ((q << 3) + k);
          asm("{ .reg .pred pg, pe; setp.ge.u32 pg, %2, %3; setp.eq.u32 pe, %2, %3;"
              " @pg or.b32 %0, %0, %4; @pe or.b32 %1, %1, %4; }"
              : "+r"(bits), "+r"(eqb)
              : "r"(key), "r"(tk), "r"(bm));
        }
        neq += __popc(eqb);
#else
#pragma unroll
        for (int k = 0; k < 8; k++) {
          uint32_t const key = (wv[k >> 1] >> (16 * (k & 1))) & 0xFFFFu;
          if (key >= tk) bits |= 1u << ((q << 3) + k);
          if (key == tk) neq++;
        }
#endif
      } else if (i0 < hi) { // partial last chunk (only the last active thread)
        for (int k = 0; i0 + k < hi; k++) {
          uint32_t const key = keys[i0 + k];
          if (key >= tk) bits |= 1u << ((q << 3) + k);
          if (key == tk) neq++;
        }
      }
    }
    m[w] = bits;
  }
  int ngt = 0;
#pragma unroll
  for (int w = 0; w < NW; w++) ngt += __popc(m[w]);
  ngt -= neq;
  int pg, pe;
  it_scan2(ngt, neq, pg, pe, red);
  IT_MARK(7)
  int o = pg + min(pe, eq), es = pe;
#pragma unroll
  for (int w = 0; w < NW; w++) {
    uint32_t bits = m[w];
    int const base = lo + (w << 5);
    while (bits) {
      int const b = __ffs(bits) - 1;
      bits &= bits - 1;
      int const i = base + b;
#if SASS5_TOPK_EMIT_MERGE
      // one emit site (one shared-store address computation): gt keys always
      // emit, tie keys emit while es < eq; es advances only on ties, after the
      // emit decision read the old es (same positions, same order)
      bool const gt = keys[i] > tk; // only >= tk is set: the other is the tie
      bool const take = gt || es < eq;
      if (!gt) {
        es++;
      }
      if (take) {
        emit(i, o++);
      }
#else
      if (keys[i] > tk) { // only >= tk is set: the other case is the tie
        emit(i, o++);
      } else {
        if (es < eq) {
          emit(i, o++);
        }
        es++;
      }
#endif
    }
  }
#else
  int ngt = 0, neq = 0;
  for (int i = lo; i < hi; i++) {
    uint32_t const key = keys[i];
    ngt += key > tk;
    neq += key == tk;
  }
  int pg, pe;
  it_scan2(ngt, neq, pg, pe, red);
  IT_MARK(7)
  int o = pg + min(pe, eq), es = pe;
  for (int i = lo; i < hi; i++) {
    uint32_t const key = keys[i];
    if (key > tk || (key == tk && es++ < eq)) {
      emit(i, o++);
    }
  }
#endif
}

// (13.ar.198) Post-release candidate mask body. NOINLINE moves its register frame out of indexer_topk_task so the
// CSRC=true specialisation does not keep select/compact live across the release.
// HAVE_BKEYS: bkeys were computed directly from the score row (indexer_csrc_task), so the keys -> bkeys pass is skipped.
template <int CAP, int TOPB, bool HAVE_BKEYS = false>
__device__ __forceinline__ static void it_csrc_write_mask(uint16_t *keys, uint16_t *bkeys, int *hist, int *red,
                                         unsigned char *cand, int n, int t) {
  int const tid = threadIdx.x;
  int const nb = (n + 7) / 8, kb = min(TOPB, nb);
  if (!(IT_CSRC_SKIP & 8)) {
    if constexpr (!HAVE_BKEYS) {
      for (int b = tid; b < nb; b += 256) {
        uint32_t m = 0;
        for (int i = 8 * b; i < min(8 * b + 8, n); i++) {
          m = max(m, (uint32_t)keys[i]);
        }
        bkeys[b] = (uint16_t)(b == (n - 1) / 8 ? IT_KEY_PINF : m);
      }
    }
  }
  if (!(IT_CSRC_SKIP & 32)) {
    __syncthreads();
  }
  unsigned char *const cb = cand + (size_t)t * (CAP / 8);
  if (!(IT_CSRC_SKIP & 1)) {
    for (int b = tid; b < CAP / 8; b += 256) {
      cb[b] = 0;
    }
  }
  if (!(IT_CSRC_SKIP & 64)) {
    __syncthreads();
  }
  if (kb >= nb && (IT_CSRC_FAST || (IT_CSRC_SKIP & 2))) {
    if (!(IT_CSRC_SKIP & 4)) {
      for (int b = tid; b < nb; b += 256) {
        uint32_t m = 0;
        for (int i = 8 * b; i < min(8 * b + 8, n); i++) {
          m = max(m, (uint32_t)keys[i]);
        }
        cb[b] = b == (n - 1) / 8 || m != IT_KEY_NINF;
      }
    }
  } else if (kb > 0) {
    uint32_t tk;
    int gt;
    it_select(bkeys, nb, kb, hist, tk, gt);
    it_compact<CAP>(bkeys, nb, tk, kb - gt, red, nullptr, [&](int b, int) {
      cb[b] = bkeys[b] != IT_KEY_NINF;
    });
  }
  if (!(IT_CSRC_SKIP & 16)) {
    __syncthreads();
  }
}
#if IT_CSRC_NOINLINE
template <int CAP, int TOPB>
__device__ __noinline__ void it_csrc_write_mask_ni(uint16_t *keys, uint16_t *bkeys, int *hist, int *red,
                                                  unsigned char *cand, int n, int t) {
  it_csrc_write_mask<CAP, TOPB>(keys, bkeys, hist, red, cand, n, t);
}
#endif

// (C3) cold exact fallback: the compact candidate keys' threshold reached -inf
// (or a key below it), so the dense tie rule over all n positions applies.
// Refill the dense keys and run the dense select/compact; noinline keeps its
// inlined select/compact out of the hot task's register frame.
template <int CAP, int KTOP, int R>
__device__ __noinline__ void it_dense_fallback(__nv_bfloat16 const *scores,
                                               int t, int n, uint16_t *keys,
                                               int *hist, int *red,
                                               uint32_t *imask, int *sel) {
  unsigned char const *sb =
      reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
  for (int i = 8 * threadIdx.x; i < n; i += 8 * 256) {
    uint4 const v = ld16_poll(sb + 2 * i);
    uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
    *reinterpret_cast<uint4 *>(keys + i) =
        make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
  }
  __syncthreads();
  int const k = min(KTOP, n);
  uint32_t tk;
  int gt;
  it_select(keys, n, k, hist, tk, gt STAGE_STAMP_ARG(nullptr));
  it_compact<CAP>(keys, n, tk, k - gt, red, imask, [&](int i, int j) {
    sel[j] = i;
  } STAGE_STAMP_ARG(nullptr));
}

template <int CAP, int KTOP, int R, bool CSRC, int TOPB, bool CAND = false>
__device__ __forceinline__ void indexer_topk_task(__nv_bfloat16 const *scores,
                                                  int const *pos,
                                                  int *idx,
                                                  unsigned char *cand,
                                                  unsigned char const *candin,
                                                  uint32_t const *s_cnt,
                                                  uint32_t s_target,
                                                  uint32_t *done_cnt,
                                                  int t,
                                                  char *sm,
                                                  uint32_t tb,
                                                  bool warm STAGE_STAMP_PARAM) {
  static_assert(CAP % 8 == 0 && KTOP <= CAP, "indexer_topk: whole blocks of 8");
  int const tid = threadIdx.x, p = pos[t], n = min((p + 1) / R, CAP),
            k = min(KTOP, n);
  uint16_t *const keys = reinterpret_cast<uint16_t *>(sm);
  uint16_t *const bkeys = keys + CAP; // CAP / 8 blocks
  int *const hist = reinterpret_cast<int *>(sm + it_hist_off(CAP)); // 258
  int *const red = hist + 260;                                      // 16
  int *const sel = red + 16;                                        // KTOP
  uint32_t *const imask =
      reinterpret_cast<uint32_t *>(sel + KTOP); // it_mask_words(CAP)
  __syncthreads(); // the shared memory may be the ring's of a GEMM before
  int *const out = idx + (size_t)t * KTOP;
  __shared__ int it_cand_n_s;
  // (C3) candidate-pruned reindex top-k: the candidate mask (buf slot 2, the
  // same [T][CAP / 8] byte mask indexer_score used) selects the blocks of 8
  // positions whose scores are not -inf. Compact their block ids in ascending
  // order into bpos (the unused bkeys area: CAP / 8 uint16 entries; the mask
  // has at most min(nb, TOPB) blocks); the keys array then holds only those
  // blocks' positions in ascending original position order, so it_select and
  // it_compact see the same keys and positional tie order as the dense path
  // (the emitted index maps back through bpos). A threshold at or below -inf
  // (or a candidate count under k) falls back to the dense path.
  uint16_t *const bpos = bkeys;
  int nb_cand = 0, n_cand = 0;
  bool use_cand = false;
  if constexpr (CAND) {
    static_assert(!CSRC, "indexer_topk: CAND and CSRC are exclusive");
    int const nb = (n + 7) / 8;
    if (nb > TOPB) { // short context: the mask keeps every block, stay dense
      unsigned char const *const cb = candin + (size_t)t * (CAP / 8);
      if constexpr (IT_C3FILL) {
        static_assert(CAP % 128 == 0, "indexer_topk (IT_C3FILL): whole 16-byte mask chunks");
        constexpr int CB16 = (CAP / 8) / 16; // the mask's 16-B chunks per token row
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tid < CB16) {
          v = *reinterpret_cast<uint4 const *>(cb + 16 * tid);
        }
        uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
        int cnt = 0;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          int const b = 16 * tid + j;
          if (b < nb && ((wv[j >> 2] >> (8 * (j & 3))) & 0xFFu) != 0u) {
            cnt++;
          }
        }
        int off, unused;
        it_scan2(cnt, 0, off, unused, red);
        int q = off;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          int const b = 16 * tid + j;
          if (b < nb && ((wv[j >> 2] >> (8 * (j & 3))) & 0xFFu) != 0u) {
            bpos[q++] = (uint16_t)b;
          }
        }
        __syncthreads(); // bpos emitted; the red warp totals are stable
        int tot = 0;
        for (int i = 0; i < 8; i++) {
          tot += red[i];
        }
        nb_cand = tot;
      } else {
        int const per = (nb + 255) / 256;
        int const lo = min(nb, tid * per), hi = min(nb, lo + per);
        int cnt = 0;
        for (int b = lo; b < hi; b++) {
          cnt += cb[b] != 0;
        }
        int off, unused;
        it_scan2(cnt, 0, off, unused, red);
        for (int b = lo, q = off; b < hi; b++) {
          if (cb[b] != 0) {
            bpos[q++] = (uint16_t)b;
          }
        }
        if (tid == 255) {
          it_cand_n_s = off + cnt;
        }
        __syncthreads();
        nb_cand = it_cand_n_s;
      }
      if (nb_cand > 0) {
        n_cand = nb_cand * 8;
        // only the last block can hold positions >= n; ascending order puts
        // it last, so the invalid tail is the end of the compact key array.
        if (bpos[nb_cand - 1] == nb - 1) {
          n_cand = (nb_cand - 1) * 8 + (n - 8 * (nb - 1));
        }
      }
      use_cand = n_cand >= k;
    }
  }
#pragma unroll 1
#if IT_TOPK_FAST
  __shared__ bool it_ready_s; // the token's scores complete: the real pass starts now, a dry pass would only delay it
  if (tid == 0) {
    bool ready = true;
#pragma unroll 1
    for (int sh = 0; sh < IS_SHARDS; ++sh) {
      uint32_t const tgt = s_target > (uint32_t)sh ? (s_target - sh + IS_SHARDS - 1) / IS_SHARDS : 0u;
      ready = ready && cnt_ld(s_cnt + t * IS_SHARDS + sh) >= tgt;
    }
    it_ready_s = ready;
  }
  __syncthreads();
  bool const it_dry = !it_ready_s; // the task's code is cold on its SM (at T = 6 one task of the node an SM)
  for (int pass = it_dry ? 0 : 1; pass < 2; pass++) {
#else
  for (int pass = (warm || IT_NO_DRY) ? 1 : 0; pass < 2; pass++) {
#endif
    bool const real = pass == 1;
    // the dry pass has stand-ins, so it only needs to reach every loop body once; the real pass uses n
    int const nsel = (CAND && use_cand) ? n_cand : n;
    int const nd = (!real && IT_DRY_N && nsel > IT_DRY_N) ? IT_DRY_N : nsel;
    int const kd = real ? k : min(k, nd);
    if (real) {
      if (tid == 0) {
        cnt_wait_shards<IS_SHARDS>(s_cnt + t * IS_SHARDS, s_target); // indexer_score's chunk tasks of token t
      }
      __syncthreads();
      IT_MARK(1)
    }
    // (13.ar.582) IT_REG: the keys in registers (it_reg_pass); otherwise the keys in shared memory and a
    // pass over them for each step. A post-release candidate body reads the keys from shared memory
    // (it_csrc_write_mask: CSRC without the split, the NOP or the PRE forms), so those keep the keys there.
    if constexpr (IT_TMEM && CAP % 256 == 0 && CAP <= 32768 && !CSRC && !CAND) {
      unsigned char const *sb = reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
      it_tmem_pass<CAP>(sb, real, nd, kd, hist, red, sel, tb STAGE_STAMP_ARG(real ? stamp : nullptr));
    } else if constexpr (IT_REG && !CAND && !(CSRC && !IT_CSRC_SPLIT && !IT_CSRC_NOP && !IT_CSRC_PRE)) {
      unsigned char const *sb = reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
      it_reg_pass<CAP>(sb, real, nd, kd, hist, red, sel STAGE_STAMP_ARG(real ? stamp : nullptr));
    } else {
    if constexpr (CAND) {
      if (use_cand) {
        // the compact key array: each candidate block's 8 bf16 scores are one
        // aligned 16-B load, converted with it_key2 exactly as the dense fill.
        unsigned char const *sb =
            reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
        if (real) {
          if constexpr (IT_C3FILL) {
            // four blocks' 16-B loads issued before any use (the IT_FILL_PIPE
            // pattern); each key store is the same it_key2 of the same 8 bf16.
            auto const put8 = [&](int bi, uint4 const &v) {
              uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
              *reinterpret_cast<uint4 *>(keys + 8 * bi) =
                  make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
            };
            int bi = tid;
            for (; bi + 3 * 256 < nb_cand; bi += 4 * 256) {
              uint4 const v0 = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi]));
              uint4 const v1 = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi + 256]));
              uint4 const v2 = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi + 512]));
              uint4 const v3 = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi + 768]));
              put8(bi, v0);
              put8(bi + 256, v1);
              put8(bi + 512, v2);
              put8(bi + 768, v3);
            }
            for (; bi < nb_cand; bi += 256) {
              uint4 const v = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi]));
              put8(bi, v);
            }
          } else {
            for (int bi = tid; bi < nb_cand; bi += 256) {
              uint4 const v = ld16_poll(sb + 2 * (size_t)(8 * bpos[bi]));
              uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
              *reinterpret_cast<uint4 *>(keys + 8 * bi) =
                  make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
            }
          }
        } else {
          for (int bi = tid; bi < nb_cand && 8 * bi < nd; bi += 256) {
            int const i0 = 8 * bi;
            uint4 const v = make_uint4(i0 * 0x9E3779B9u, (i0 + 2) * 0x85EBCA6Bu,
                                       (i0 + 4) * 0xC2B2AE35u, (i0 + 6) * 0x27D4EB2Fu);
            uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
            *reinterpret_cast<uint4 *>(keys + i0) =
                make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
          }
        }
        __syncthreads();
      }
    }
    if (!CAND || !use_cand) {
    { // the scores as keys (relaxed: written this launch by other SMs); the
      // dry pass: stand-ins, a key per position
      unsigned char const *sb =
          reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
      if (IT_FILL_VEC || IT_TOPK_FAST) { // 16 B a load, no clobber (the loads pipeline), one 16-B store
#if IT_FILL_PIPE
        if (real) {
          // four 16-B loads issued before any of their uses; it_key2 converts both bf16 of a word.
          // (vopt-attn2) advance the pointers each group and use one branchless
          // full-group loop (no per-load bounds test); the tail handles the last
          // 0..3 loads. Same positions, order and keys.
          constexpr int QSTEP = 8 * 256;  // positions per 16-B load
          constexpr int FSTEP = 4 * QSTEP;
          int i0 = 8 * tid;
          uint16_t *qk = keys + i0;
          unsigned char const *p = sb + 2 * (size_t)i0;
#pragma unroll 1
          for (; i0 + 3 * QSTEP < nd; i0 += FSTEP, p += 2 * FSTEP, qk += FSTEP) {
            uint4 v[4];
#pragma unroll
            for (int q = 0; q < 4; q++) {
              v[q] = ld16_poll(p + q * (2 * QSTEP));
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
              uint32_t const wv[4] = {v[q].x, v[q].y, v[q].z, v[q].w};
              *reinterpret_cast<uint4 *>(qk + q * QSTEP) =
                  make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
            }
          }
#pragma unroll 1
          for (; i0 < nd; i0 += QSTEP, p += 2 * QSTEP, qk += QSTEP) {
            uint4 const v = ld16_poll(p);
            uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
            *reinterpret_cast<uint4 *>(qk) =
                make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
          }
        } else {
#pragma unroll 4
          for (int i = 8 * tid; i < nd; i += 8 * 256) {
            uint4 const v = make_uint4(i * 0x9E3779B9u, i * 0x85EBCA6Bu,
                                       i * 0xC2B2AE35u, i * 0x27D4EB2Fu);
            uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
            *reinterpret_cast<uint4 *>(keys + i) =
                make_uint4(it_key2(wv[0]), it_key2(wv[1]), it_key2(wv[2]), it_key2(wv[3]));
          }
        }
#else
#pragma unroll 4
        for (int i = 8 * tid; i < nd; i += 8 * 256) {
          uint4 const v = real ? ld16_poll(sb + 2 * i)
                               : make_uint4(i * 0x9E3779B9u,
                                            i * 0x85EBCA6Bu,
                                            i * 0xC2B2AE35u,
                                            i * 0x27D4EB2Fu);
          uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
          uint32_t p[4];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            p[j] = it_key(wv[j] & 0xFFFFu) | (it_key(wv[j] >> 16) << 16);
          }
          *reinterpret_cast<uint4 *>(keys + i) =
              make_uint4(p[0], p[1], p[2], p[3]);
        }
#endif
      } else {
        for (int i = 8 * tid; i < nd; i += 8 * 256) {
          uint4 const v = real ? ld16_relaxed(sb + 2 * i)
                               : make_uint4(i * 0x9E3779B9u,
                                            i * 0x85EBCA6Bu,
                                            i * 0xC2B2AE35u,
                                            i * 0x27D4EB2Fu);
          uint32_t const wv[4] = {v.x, v.y, v.z, v.w};
          uint32_t const kw[4] = {it_key2(wv[0]), it_key2(wv[1]),
                                  it_key2(wv[2]), it_key2(wv[3])};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            keys[i + j] = (uint16_t)(kw[j / 2] >> (16 * (j & 1)));
          }
        }
      }
    }
    __syncthreads();
    }
    if (real) {
      IT_MARK(2)
    }
    if (kd > 0) {
      uint32_t tk;
      int gt;
      it_select(
          keys, nd, kd, hist, tk, gt STAGE_STAMP_ARG(real ? stamp : nullptr));
      if (real) {
        IT_MARK(4)
      }
      if constexpr (CAND) {
        if (real && use_cand && tk <= IT_KEY_NINF) {
          it_dense_fallback<CAP, KTOP, R>(scores, t, n, keys, hist, red, imask, sel);
        } else {
          it_compact<CAP>(keys, nd, tk, kd - gt, red, imask, [&](int i, int j) {
            if (real) {
              sel[j] = use_cand ? (int)bpos[i >> 3] * 8 + (i & 7) : i;
            }
          } STAGE_STAMP_ARG(real ? stamp : nullptr));
        }
      } else {
        it_compact<CAP>(keys, nd, tk, kd - gt, red, imask, [&](int i, int j) {
          if (real) {
            sel[j] = i;
          }
        } STAGE_STAMP_ARG(real ? stamp : nullptr));
      }
    }
    }
    __syncthreads(); // the keys free for the real pass's
  }
#ifdef STATIC_TIMING_BUILD
  IT_MARK(5)
#endif
  for (int j = tid; j < KTOP; j += 256) { // the list, coalesced; -1 after
    out[j] = j < k ? sel[j] : -1;
  }
  if (IT_SPIN_PRE_NS) { // probe: the release (and the exit) later
    it_spin_ns(IT_SPIN_PRE_NS);
  }
  if constexpr (CSRC && IT_CSRC_PRE) {
    // (13.ar.198) BEFORE the release: the FAST predicate (13.ar.198 gated bit-exact post-release) plus CAP/8 clear.
    // Post-release CSRC compiled out -- that is the specialisation cut. Exact select+compact-before-release was also
    // 7769/7769 but left L20 p100 at 46.3 (no win); this is the span-shaped form.
    int const nb = (n + 7) / 8;
    unsigned char *const cb = cand + (size_t)t * (CAP / 8);
    for (int b = tid; b < CAP / 8; b += 256) {
      cb[b] = 0;
    }
    __syncthreads();
    for (int b = tid; b < nb; b += 256) {
      uint32_t m = 0;
      for (int i = 8 * b; i < min(8 * b + 8, n); i++) {
        m = max(m, (uint32_t)keys[i]);
      }
      cb[b] = b == (n - 1) / 8 || m != IT_KEY_NINF;
    }
  }
  __syncthreads();
  if (tid == 0) {
    cnt_add(done_cnt + t, 1); // release: the CTA's stores before (the barrier)
  }
#if IT_CSRC_CODEBLOAT
  if (n < 0) { // unreachable at runtime (n >= 0); the same body, so the same code bytes
    int const nb2 = (n + 7) / 8, kb2 = min(TOPB, nb2);
    for (int b = tid; b < nb2; b += 256) {
      uint32_t m = 0;
      for (int i = 8 * b; i < min(8 * b + 8, n); i++) {
        m = max(m, (uint32_t)keys[i]);
      }
      bkeys[b] = (uint16_t)(b == (n - 1) / 8 ? IT_KEY_PINF : m);
    }
    __syncthreads();
    unsigned char *const cb2 = cand + (size_t)t * (CAP / 8);
    for (int b = tid; b < CAP / 8; b += 256) {
      cb2[b] = 0;
    }
    __syncthreads();
    if (kb2 > 0) {
      uint32_t tk;
      int gt;
      it_select(bkeys, nb2, kb2, hist, tk, gt);
      it_compact<CAP>(bkeys, nb2, tk, kb2 - gt, red, nullptr, [&](int b, int) {
        cb2[b] = bkeys[b] != IT_KEY_NINF;
      });
    }
    __syncthreads();
  }
#endif
  if constexpr (CSRC && !IT_CSRC_NOP && !IT_CSRC_PRE && !IT_CSRC_SPLIT) { // after the release: only later launches read them
#if IT_CSRC_NOINLINE
    it_csrc_write_mask_ni<CAP, TOPB>(keys, bkeys, hist, red, cand, n, t);
#else
    it_csrc_write_mask<CAP, TOPB>(keys, bkeys, hist, red, cand, n, t);
#endif
  }
  if (IT_SPIN_POST_NS) { // probe: the CTA's exit only (the release is done)
    it_spin_ns(IT_SPIN_POST_NS);
  }
}

// indexer_topk task t = token t, grid (T, 1, 1); SC: indexer_score's node (its
// buffer scores [T][CAP] bf16, a counter per token of its SC::y chunk tasks).
// PARAMS {CAP, KTOP, R, CSRC, TOPB[, CAND]}; BUF_SLOTS {positions ([T] int32),
// compress_idx ([T][KTOP] int32: the node's output, a graph tensor), with CSRC
// the candidate blocks ([T][CAP / 8] uint8, a graph tensor) or with CAND the
// same mask as an input}; the node's counters: one per token

// IT_CTAS > 1: split positions across CTAs; global hist in scratch; CTA 0 releases.
template <int CAP, int KTOP, int R, bool CSRC, int TOPB, int CTAS>
__device__ __forceinline__ void
    indexer_topk_task_n(__nv_bfloat16 const *scores, int const *pos, int *idx,
                        unsigned char *cand, int *scratch_tok,
                        uint32_t const *s_cnt, uint32_t s_target, uint32_t *done_cnt,
                        int t, int c, char *sm, bool warm STAGE_STAMP_PARAM) {
  int const tid = threadIdx.x;
  int const p = pos[t], n = min((p + 1) / R, CAP), k = min(KTOP, n);
  int const chunk = (n + CTAS - 1) / CTAS;
  int const lo = min(n, c * chunk), hi = min(n, lo + chunk), nloc = hi - lo;
  int *const hist = scratch_tok;
  int *const cta_gt = hist + 258;
  int *const cta_eq = cta_gt + CTAS;
  int *const cta_pg = cta_eq + CTAS;
  int *const sel = cta_pg + CTAS;
  int *const meta = sel + KTOP; // [0]=tk, [1]=gt_or_need, [2]=arrive, [3]=phase
  uint16_t *const keys = reinterpret_cast<uint16_t *>(sm);
  int *const red = reinterpret_cast<int *>(keys + ((chunk + 15) / 16 * 16));

  // Sense-reversing barrier. A waiter samples the phase BEFORE it registers its arrival, so the
  // releaser's flip can never be missed. With the read after the atomicAdd, a CTA reaching the
  // barrier late reads the phase the releaser has already incremented and then waits for a flip
  // that never comes -- the final barrier has no successor -- which is the IT_CTAS>1 hang of
  // 13.am.13. Sampling first makes the waiter's ticket and its observed phase consistent, so every
  // waiter either sees the flip it sampled before or is already past it.
  auto barrier = [&]() {
    __syncthreads();
    if (tid == 0) {
      int const ph = ((volatile int *)meta)[3];
      __threadfence_block();
      int const ticket = atomicAdd(&meta[2], 1);
      if (ticket == CTAS - 1) {
        meta[2] = 0;
        __threadfence();
        atomicAdd(&meta[3], 1);
      } else {
        while (((volatile int *)meta)[3] == ph) {
        }
      }
    }
    __syncthreads();
  };

  (void)warm;  // no dry pass here: this task always does the real work and releases
  if (c == 0 && tid == 0) {
    cnt_wait_shards<IS_SHARDS>(s_cnt + t * IS_SHARDS, s_target);
  }
  // scratch reset already zeros meta; do not clear meta here — races first barrier tickets
  if (c == 0 && tid < 258) {
    hist[tid] = 0;
  }
  if (tid == 0) {
    cta_gt[c] = cta_eq[c] = cta_pg[c] = 0;
  }
  barrier();

  unsigned char const *sb =
      reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
  for (int i = tid; i < nloc; i += 256) {
    int const g = lo + i;
    uint16_t raw = *reinterpret_cast<uint16_t const *>(sb + 2 * g);
    uint16_t const key = (uint16_t)it_key(raw);
    keys[i] = key;
    if (k > 0) {
      atomicAdd(&hist[key >> 8], 1);
    }
  }
  barrier();

  if (k == 0) {
    if (c == 0) {
      int *const out = idx + (size_t)t * KTOP;
      for (int j = tid; j < KTOP; j += 256) {
        out[j] = -1;
      }
      __syncthreads();
      if (tid == 0) {
        cnt_add(done_cnt + t, 1);
      }
    }
    barrier(); // CTAS>1: CTA0 wrote/released; every CTA must leave together
    return;
  }

  if (c == 0) {
    int need = k;
    int const w = tid >> 5, l = tid & 31;
    if (w == 0) {
      int cnt[8], s = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        cnt[j] = hist[255 - 8 * l - j];
        s += cnt[j];
      }
      int incl = s;
      for (int d = 1; d < 32; d <<= 1) {
        int const x = __shfl_up_sync(0xffffffffu, incl, d);
        if (l >= d) {
          incl += x;
        }
      }
      int above = incl - s;
      if (above < need && need <= incl) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (above + cnt[j] >= need) {
            hist[256] = 255 - 8 * l - j;
            hist[257] = above;
            break;
          }
          above += cnt[j];
        }
      }
    }
    __syncthreads();
    uint32_t prefix = hist[256];
    int gt = hist[257];
    need -= gt;
    if (tid == 0) {
      meta[0] = (int)prefix;
      meta[1] = need;
    }
    if (tid < 256) {
      hist[tid] = 0;
    }
    __syncthreads();
  }
  barrier();

  {
    uint32_t const hi = (uint32_t)meta[0];
    for (int i = tid; i < nloc; i += 256) {
      uint32_t const key = keys[i];
      if ((key >> 8) == hi) {
        atomicAdd(&hist[key & 0xFFu], 1);
      }
    }
  }
  barrier();

  if (c == 0) {
    int need = meta[1];
    uint32_t prefix = (uint32_t)meta[0];
    int gt0 = k - meta[1];
    int const w = tid >> 5, l = tid & 31;
    if (w == 0) {
      int cnt[8], s = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        cnt[j] = hist[255 - 8 * l - j];
        s += cnt[j];
      }
      int incl = s;
      for (int d = 1; d < 32; d <<= 1) {
        int const x = __shfl_up_sync(0xffffffffu, incl, d);
        if (l >= d) {
          incl += x;
        }
      }
      int above = incl - s;
      if (above < need && need <= incl) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          if (above + cnt[j] >= need) {
            hist[256] = 255 - 8 * l - j;
            hist[257] = above;
            break;
          }
          above += cnt[j];
        }
      }
    }
    __syncthreads();
    prefix = (prefix << 8) | (uint32_t)hist[256];
    int gt = gt0 + hist[257];
    if (tid == 0) {
      meta[0] = (int)prefix;
      meta[1] = gt;
    }
    __syncthreads();
  }
  barrier();

  uint32_t const tk = (uint32_t)meta[0];
  int const gt = meta[1];
  int const eq = k - gt;

  {
    int ngt = 0, neq = 0;
    for (int i = tid; i < nloc; i += 256) {
      uint32_t const key = keys[i];
      ngt += key > tk;
      neq += key == tk;
    }
    for (int d = 16; d > 0; d >>= 1) {
      ngt += __shfl_down_sync(0xffffffffu, ngt, d);
      neq += __shfl_down_sync(0xffffffffu, neq, d);
    }
    if ((tid & 31) == 0) {
      red[tid >> 5] = ngt;
      red[8 + (tid >> 5)] = neq;
    }
    __syncthreads();
    if (tid == 0) {
      int sa = 0, sb = 0;
      for (int w = 0; w < 8; w++) {
        sa += red[w];
        sb += red[8 + w];
      }
      cta_gt[c] = sa;
      cta_eq[c] = sb;
    }
  }
  barrier();

  if (c == 0 && tid == 0) {
    int run = 0;
    for (int i = 0; i < CTAS; i++) {
      cta_pg[i] = run;
      run += cta_gt[i];
    }
    int eq_base = run;
    run = 0;
    for (int i = 0; i < CTAS; i++) {
      hist[i] = eq_base + run;
      run += cta_eq[i];
    }
  }
  barrier();

  int const gt_total = cta_pg[CTAS - 1] + cta_gt[CTAS - 1];
  int const my_gt_off = cta_pg[c];
  int const my_eq_prefix = hist[c] - gt_total;
  {
    int const per = (nloc + 255) / 256;
    int const tlo = min(nloc, (int)tid * per), thi = min(nloc, tlo + per);
    int lngt = 0, lneq = 0;
    for (int i = tlo; i < thi; i++) {
      uint32_t const key = keys[i];
      lngt += key > tk;
      lneq += key == tk;
    }
    int pg, pe;
    it_scan2(lngt, lneq, pg, pe, red);
    int o_gt = my_gt_off + pg;
    int es = pe;
    for (int i = tlo; i < thi; i++) {
      uint32_t const key = keys[i];
      int const gpos = lo + i;
      if (key > tk) {
        sel[o_gt++] = gpos;
      } else if (key == tk) {
        int const rank = my_eq_prefix + es;
        es++;
        if (rank < eq) {
          sel[gt_total + rank] = gpos;
        }
      }
    }
  }
  barrier();

  if (c == 0) {
    int *const out = idx + (size_t)t * KTOP;
    for (int j = tid; j < KTOP; j += 256) {
      out[j] = j < k ? sel[j] : -1;
    }
    __syncthreads();
    if (tid == 0) {
      cnt_add(done_cnt + t, 1);
    }
    if constexpr (CSRC) {
        int const nb = (n + 7) / 8, kb = min(TOPB, nb);
        uint16_t *const bkeys = keys;
        int *const lhist = red;
        for (int b = tid; b < nb; b += 256) {
          uint32_t m = 0;
          for (int i = 8 * b; i < min(8 * b + 8, n); i++) {
            uint16_t raw = *reinterpret_cast<uint16_t const *>(sb + 2 * i);
            m = max(m, it_key(raw));
          }
        bkeys[b] = (uint16_t)(b == (n - 1) / 8 ? IT_KEY_PINF : m);
        }
        __syncthreads();
        unsigned char *const cb = cand + (size_t)t * (CAP / 8);
        for (int b = tid; b < CAP / 8; b += 256) {
          cb[b] = 0;
        }
        __syncthreads();
        if (kb > 0) {
          for (int i = tid; i < 258; i += 256) {
            lhist[i] = 0;
          }
          __syncthreads();
          uint32_t tk2;
          int gt2;
          it_select(bkeys, nb, kb, lhist, tk2, gt2);
          it_compact<CAP>(bkeys, nb, tk2, kb - gt2, lhist + 260, nullptr, [&](int b, int) {
            cb[b] = bkeys[b] != IT_KEY_NINF;
          });
        }
        __syncthreads();
    }
  }
  barrier(); // CTAS>1: CTA0 finished store/release; peers must not exit early
}



// Cluster helpers for indexer_topk. The attention launch runs 120 CTAs at cluster 8, so 2..8 CTAs
// of a task are always co-resident in one cluster. Inside a cluster barrier.cluster.arrive/wait is a
// single instruction and mapa.shared::cluster addresses a peer CTA shared memory directly, so the
// histogram stays in smem and every atomic is a smem atomic -- none of the global scratch or the
// global ticket/phase rendezvous that makes the IT_CTAS>1 path lose to single CTA (13.am.12).
__device__ __forceinline__ void it_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\t"
               "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t it_cluster_addr(void const *local, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote)
               : "r"(su32(local)), "r"(rank));
  return remote;
}

__device__ __forceinline__ int it_cluster_ld(int const *local, uint32_t rank) {
  int v;
  uint32_t const a = it_cluster_addr(local, rank);
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

// Reduce the 256-bin histogram across the cluster into CTA 0 copy. Every CTA calls it, only CTA 0
// keeps the result; the peer bins are read through the cluster window so there is no global traffic.
__device__ __forceinline__ void it_cluster_reduce_hist(int *hist, int c) {
  if (c != 0) {
    return;
  }
  if (threadIdx.x < 256) {
    int v = hist[threadIdx.x];
    for (int j = 1; j < 8; j++) {
      v += it_cluster_ld(hist + threadIdx.x, j);
    }
    hist[threadIdx.x] = v;
  }
  __syncthreads();
}

// The 2-pass 256-bin select on CTA 0 reduced histogram: locate the bucket holding rank need.
// hist[256] receives the bucket, hist[257] the count above it. The warp scan is it_select own, so the
// arithmetic is identical to the single-CTA path.
__device__ __forceinline__ void it_cluster_pick(int *hist, int need) {
  int const w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (w == 0) {
    int cnt[8], s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      cnt[j] = hist[255 - 8 * l - j];
      s += cnt[j];
    }
    int incl = s;
    for (int d = 1; d < 32; d <<= 1) {
      int const x = __shfl_up_sync(0xffffffffu, incl, d);
      if (l >= d) {
        incl += x;
      }
    }
    int above = incl - s;
    if (above < need && need <= incl) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (above + cnt[j] >= need) {
          hist[256] = 255 - 8 * l - j;
          hist[257] = above;
          break;
        }
        above += cnt[j];
      }
    }
  }
  __syncthreads();
}

// indexer_topk over CTAS CTAs of one cluster. Splitting the positions across CTAs gives CTAS-way
// read parallelism on the score row, and the cluster hardware barrier plus the DSMEM window replace
// the global scratch and the global ticket/phase rendezvous of indexer_topk_task_n.
//
// Per CTA smem: keys [CHUNK] uint16, hist [258] int, red [16] int, sel [KTOP] int, mail [2*CTAS]
// int (its own gt and eq counts, read by peers), meta [3] int ([0]=tk, [1]=gt, [2]=gt_total).
template <int CAP, int KTOP, int R, bool CSRC, int TOPB, int CTAS>
__device__ __forceinline__ void
    indexer_topk_task_c(__nv_bfloat16 const *scores, int const *pos, int *idx,
                        unsigned char *cand, uint32_t const *s_cnt, uint32_t s_target,
                        uint32_t *done_cnt, int t, int c, char *sm,
                        bool warm STAGE_STAMP_PARAM) {
  static_assert(CTAS >= 2 && CTAS <= 8, "indexer_topk cluster variant: CTAS in 2..8");
  static_assert(!CSRC, "indexer_topk cluster variant: CSRC layers stay on the 1-CTA path");
  constexpr int CHUNK = (CAP + CTAS - 1) / CTAS;
  constexpr int KB = (CHUNK + 15) / 16 * 16;
  int const tid = threadIdx.x;
  int const p = pos[t], n = min((p + 1) / R, CAP), k = min(KTOP, n);
  int const lo = min(n, c * CHUNK), hi = min(n, lo + CHUNK), nloc = hi - lo;

  uint16_t *const keys = reinterpret_cast<uint16_t *>(sm);
  int *const hist = reinterpret_cast<int *>(keys + KB);
  int *const red = hist + 260;
  int *const sel = red + 16;
  int *const mail = sel + KTOP;
  int *const meta = mail + 2 * CTAS;
  (void)cand;
  (void)warm;

  __syncthreads(); // the shared memory may be the ring of a GEMM before
  if (c == 0 && tid == 0) {
    cnt_wait_shards<IS_SHARDS>(s_cnt + t * IS_SHARDS, s_target);
  }
  if (tid < 258) {
    hist[tid] = 0;
  }
  it_cluster_sync();

  unsigned char const *sb =
      reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
  for (int i = tid; i < nloc; i += 256) {
    uint16_t raw = *reinterpret_cast<uint16_t const *>(sb + 2 * (lo + i));
    uint16_t const key = (uint16_t)it_key(raw);
    keys[i] = key;
    if (k > 0) {
      atomicAdd(&hist[key >> 8], 1);
    }
  }
  it_cluster_sync();

  if (k == 0) {
    if (c == 0) {
      int *const out = idx + (size_t)t * KTOP;
      for (int j = tid; j < KTOP; j += 256) {
        out[j] = -1;
      }
      __syncthreads();
      if (tid == 0) {
        cnt_add(done_cnt + t, 1);
      }
    }
    it_cluster_sync();
    return;
  }

  // Round 0 selects the high byte, round 1 the low byte; CTA 0 reduces and picks each time and
  // publishes tk/gt through its own meta, which every CTA reads after the cluster barrier.
  for (int round = 0; round < 2; round++) {
    it_cluster_reduce_hist(hist, c);
    if (c == 0) {
      int const need = round == 0 ? k : meta[1];
      uint32_t const prefix = round == 0 ? 0u : (uint32_t)meta[0];
      int const gt0 = round == 0 ? 0 : k - meta[1];
      it_cluster_pick(hist, need);
      if (tid == 0) {
        meta[0] = (int)((prefix << 8) | (uint32_t)hist[256]);
        meta[1] = gt0 + hist[257];
      }
      if (tid < 256) {
        hist[tid] = 0;
      }
      __syncthreads();
    }
    it_cluster_sync();

    if (round == 0) {
      uint32_t const hi = (uint32_t)meta[0];
      for (int i = tid; i < nloc; i += 256) {
        uint32_t const key = keys[i];
        if ((key >> 8) == hi) {
          atomicAdd(&hist[key & 0xFFu], 1);
        }
      }
      it_cluster_sync();
    }
  }

  uint32_t const tk = (uint32_t)meta[0];
  int const gt = meta[1];
  int const eq = k - gt;

  {
    int ngt = 0, neq = 0;
    for (int i = tid; i < nloc; i += 256) {
      uint32_t const key = keys[i];
      ngt += key > tk;
      neq += key == tk;
    }
    for (int d = 16; d > 0; d >>= 1) {
      ngt += __shfl_down_sync(0xffffffffu, ngt, d);
      neq += __shfl_down_sync(0xffffffffu, neq, d);
    }
    if ((tid & 31) == 0) {
      red[tid >> 5] = ngt;
      red[8 + (tid >> 5)] = neq;
    }
    __syncthreads();
    if (tid == 0) {
      int sa = 0, sb = 0;
      for (int w = 0; w < 8; w++) {
        sa += red[w];
        sb += red[8 + w];
      }
      mail[c] = sa;
      mail[CTAS + c] = sb;
    }
  }
  it_cluster_sync();

  // Every CTA derives its own output offsets by prefix-summing the peer published counts through
  // the cluster window; CTA 0 only has to publish gt_total.
  if (c == 0 && tid == 0) {
    int run = 0;
    for (int i = 0; i < CTAS; i++) {
      run += it_cluster_ld(mail + i, i);
    }
    meta[2] = run;
  }
  it_cluster_sync();

  int const gt_total = meta[2];
  int my_gt_off = 0, my_eq_off = gt_total;
  for (int i = 0; i < c; i++) {
    my_gt_off += it_cluster_ld(mail + i, i);
    my_eq_off += it_cluster_ld(mail + CTAS + i, i);
  }

  {
    int const per = (nloc + 255) / 256;
    int const tlo = min(nloc, (int)tid * per), thi = min(nloc, tlo + per);
    int lngt = 0, lneq = 0;
    for (int i = tlo; i < thi; i++) {
      uint32_t const key = keys[i];
      lngt += key > tk;
      lneq += key == tk;
    }
    int pg, pe;
    it_scan2(lngt, lneq, pg, pe, red);
    int o_gt = my_gt_off + pg;
    int es = my_eq_off + pe;
    for (int i = tlo; i < thi; i++) {
      uint32_t const key = keys[i];
      int const gpos = lo + i;
      if (key > tk) {
        sel[o_gt++] = gpos;
      } else if (key == tk) {
        int const rank = es;
        es++;
        if (rank < eq) {
          sel[gt_total + rank] = gpos;
        }
      }
    }
  }
  it_cluster_sync();

  if (c == 0) {
    int *const out = idx + (size_t)t * KTOP;
    for (int j = tid; j < KTOP; j += 256) {
      out[j] = j < k ? sel[j] : -1;
    }
    __syncthreads();
    if (tid == 0) {
      cnt_add(done_cnt + t, 1);
    }
  }
  it_cluster_sync(); // CTA0 stored and released; peers must not exit early
}

// (13.ar.199) CSRC-only CTA: wait for indexer_score, build block keys from scores, write the top-TOPB mask.
// No compress_idx, no done_cnt. Lives on its own SM under hand_plan topk_first.
template <int CAP, int R, int TOPB>
__device__ __forceinline__ void indexer_csrc_task(__nv_bfloat16 const *scores,
                                                  int const *pos,
                                                  unsigned char *cand,
                                                  uint32_t const *s_cnt,
                                                  uint32_t s_target,
                                                  int t,
                                                  char *sm) {
  static_assert(CAP % 8 == 0, "indexer_csrc: whole blocks of 8");
  int const tid = threadIdx.x, p = pos[t], n = min((p + 1) / R, CAP);
  uint16_t *const keys = reinterpret_cast<uint16_t *>(sm);
  uint16_t *const bkeys = keys + CAP;
  int *const hist = reinterpret_cast<int *>(sm + it_hist_off(CAP));
  int *const red = hist + 260;
  __syncthreads();
  if (tid == 0) {
    cnt_wait_shards<IS_SHARDS>(s_cnt + t * IS_SHARDS, s_target);
  }
  __syncthreads();
  unsigned char const *sb =
      reinterpret_cast<unsigned char const *>(scores + (size_t)t * CAP);
  // Block keys straight from the score row: block b < (n - 1) / 8 has all 8
  // positions valid and is one 16-B load (8 bf16 scores); the block holding
  // position n - 1 is forced to IT_KEY_PINF below, as in it_csrc_write_mask.
  // Bit-exact block maxima (same it_key values, same max); no CAP-key fill or
  // keys -> bkeys pass.
  int const nb = (n + 7) / 8, nread = (n > 0) ? (n - 1) >> 3 : 0;
  auto mx8 = [](uint4 const &v) -> uint16_t {
    uint32_t const w[4] = {it_key2(v.x), it_key2(v.y), it_key2(v.z), it_key2(v.w)};
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      m = max(m, w[j] & 0xFFFFu);
      m = max(m, w[j] >> 16);
    }
    return (uint16_t)m;
  };
  int b = tid;
  for (; b + 3 * 256 < nread; b += 4 * 256) {
    uint4 v[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      v[q] = ld16_poll(sb + 2 * (size_t)(8 * (b + q * 256)));
    }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      bkeys[b + q * 256] = mx8(v[q]);
    }
  }
  for (; b < nread; b += 256) {
    bkeys[b] = mx8(ld16_poll(sb + 2 * (size_t)(8 * b)));
  }
  if (tid == 0 && nb > 0) {
    bkeys[(n - 1) >> 3] = IT_KEY_PINF;
  }
  __syncthreads();
  it_csrc_write_mask<CAP, TOPB, true>(keys, bkeys, hist, red, cand, n, t);
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class SC,
          class... REST>
__device__ __forceinline__ void run_indexer_topk(Maps const &,
                                                 G const &g,
                                                 KernelLocals &L,
                                                 StaticTask const &tk,
                                                 bool warm) {
  constexpr int CAP = PARAMS::v[0], KTOP = PARAMS::v[1], R = PARAMS::v[2],
                TOPB = PARAMS::v[4];
  constexpr bool CSRC = PARAMS::v[3] != 0;
  constexpr bool CAND = param_or<PARAMS, 5, 0>() != 0;
  constexpr int IT_TOPK_GRID_Y = (IT_CSRC_SPLIT && CSRC) ? 2 : IT_CTAS;
  static_assert(SELF::x == T && SELF::y == IT_TOPK_GRID_Y && SELF::z == 1,
                "indexer_topk: grid (T, IT_TOPK_GRID_Y, 1)");
  static_assert(!(IT_CSRC_SPLIT && IT_CTAS != 1),
                "IT_CSRC_SPLIT is the 2-CTA role split, not IT_CTAS position split");
  static_assert(SELF::buf < 0 && SELF::counter >= 0,
                "indexer_topk: its output a graph tensor (compress_idx), a "
                "counter per token");
  static_assert(SC::buf >= 0 && SC::counter >= 0 && SC::x == T &&
                    SC::v[2] == CAP,
                "indexer_topk: the scores are indexer_score's (a counter per "
                "token)");
  unsigned char *cand = nullptr;
  if constexpr (CSRC) {
    cand = buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 2>());
  }
  unsigned char const *candin = nullptr;
  if constexpr (CAND) {
    static_assert(!CSRC, "indexer_topk: CAND and CSRC are exclusive");
    static_assert(IT_CTAS == 1 && !IT_CLUSTER,
                  "indexer_topk: CAND needs the single-CTA task");
    candin = buf_at<unsigned char const>(g, slot_at<BUF_SLOTS, 2>());
  }
  if constexpr (IT_CSRC_SPLIT && CSRC) {
    if (tk.y == 0) {
      // topk only: instantiate CSRC=false so select/compact match the non-CSRC
      // NOP shape (13.ar.199 claim). Mask CTA (y=1) owns the candidate path.
      indexer_topk_task<CAP, KTOP, R, /*CSRC=*/false, TOPB, false>(
          buf_at<__nv_bfloat16 const>(g, SC::buf),
          buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
          buf_at<int>(g, slot_at<BUF_SLOTS, 1>()),
          /*cand=*/nullptr,
          /*candin=*/nullptr,
          g.cnt + SC::counter,
          SC::y,
          g.cnt + SELF::counter,
          tk.x,
          L.sm,
          L.tb,
          warm STAGE_STAMP_ARG(L.stage_stamps));
    } else {
      indexer_csrc_task<CAP, R, TOPB>(
          buf_at<__nv_bfloat16 const>(g, SC::buf),
          buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
          cand,
          g.cnt + SC::counter,
          SC::y,
          tk.x,
          L.sm);
    }
  } else if constexpr (IT_CTAS == 1) {
    indexer_topk_task<CAP, KTOP, R, CSRC, TOPB, CAND>(
        buf_at<__nv_bfloat16 const>(g, SC::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<int>(g, slot_at<BUF_SLOTS, 1>()),
        cand,
        candin,
        g.cnt + SC::counter,
        SC::y,
        g.cnt + SELF::counter,
        tk.x,
        L.sm,
        L.tb,
        warm STAGE_STAMP_ARG(L.stage_stamps));
  } else if constexpr (IT_CLUSTER) {
    indexer_topk_task_c<CAP, KTOP, R, CSRC, TOPB, IT_CTAS>(
        buf_at<__nv_bfloat16 const>(g, SC::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<int>(g, slot_at<BUF_SLOTS, 1>()),
        cand, g.cnt + SC::counter, SC::y, g.cnt + SELF::counter,
        tk.x, tk.y, L.sm, warm STAGE_STAMP_ARG(L.stage_stamps));
  } else {
    static_assert(sizeof(BUF_SLOTS::v) / sizeof(int) > (CSRC ? 3 : 2) + 1,
                  "indexer_topk: scratch slot when IT_CTAS > 1");
    constexpr int SCR = CSRC ? 3 : 2;
    int *scratch = buf_at<int>(g, slot_at<BUF_SLOTS, SCR>());
    int *scratch_tok =
        scratch + (size_t)tk.x * it_cta_scratch_ints(KTOP, IT_CTAS);
    indexer_topk_task_n<CAP, KTOP, R, CSRC, TOPB, IT_CTAS>(
        buf_at<__nv_bfloat16 const>(g, SC::buf),
        buf_at<int const>(g, slot_at<BUF_SLOTS, 0>()),
        buf_at<int>(g, slot_at<BUF_SLOTS, 1>()),
        cand, scratch_tok, g.cnt + SC::counter, SC::y, g.cnt + SELF::counter,
        tk.x, tk.y, L.sm, warm STAGE_STAMP_ARG(L.stage_stamps));
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_indexer_topk() {
  if constexpr (IT_CSRC_SPLIT || IT_CTAS == 1) {
    return it_smem(PARAMS::v[0], PARAMS::v[1]);
  } else if constexpr (IT_CLUSTER) {
    int const chunk = (PARAMS::v[0] + IT_CTAS - 1) / IT_CTAS;
    return ((chunk + 15) / 16 * 16) * 2 +
           (260 + 16 + PARAMS::v[1] + 2 * IT_CTAS + 3) * 4;
  } else {
    int const chunk = (PARAMS::v[0] + IT_CTAS - 1) / IT_CTAS;
    return ((chunk + 15) / 16 * 16) * 2 + (260 + 16) * 4;
  }
}

} // namespace static_mk
