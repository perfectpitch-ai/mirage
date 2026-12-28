// tasks/swiglu_moe_experts.cuh -- the routed experts of DeepSeek-V4.1-Flash
// (inference/model.py Expert.forward, MoE.forward's loop), after routing:
//   weights  MXFP4: e2m1 with an e8m0 scale per 32 (the checkpoint's, unchanged)
//   x (x_q)  e4m3 with an e8m0 scale per 32: act_quant's output (a node buffer)
//   h (h_q)  the same format, act_quant's formula (amax floor 1e-4)
//   act      gate and up rounded to bf16 (fp4_gemm's output), up clamped to
//            [-L, L] and gate to <= L, h = bf16(silu(gate) * up); the routing
//            weight multiplies the expert's W2 output (SGLang's and vLLM's
//            order: their trtllm-gen MoE applies it in the finalize after W2;
//            the official model.py applies it to h, before the bf16 rounding
//            and act_quant for W2). DSV41_MOE_MEGA_SWIGLU=1 uses the Mega
//            GEMM1's FP32-to-MXFP8 epilogue in place of the BF16 path.
// This task uses Mirage's expert queue and weight/activation ring. Batches
// through eight rows use the Mega expert-major route record and ordered
// GEMM1 accumulation; wider batches use the generic ExpertSlots path.
// The W13 packing option changes weight and scale row order inside each piece.
// The following contracts hold in both paths:
//   1. x_q is act_quant's node buffer, waited on through its counter (K3: z_q
//      in the exchange region, two sets).
//   2. W13 epilogue (an item = expert slot, 64 features: 64 gate rows + 64 up
//      rows of the expert x x_q, K = LAT): h as above -> h_q and its scale
//      chunk, then CHQ[slot] += 1.
//   3. W2 runs through the same ring as W13 (K3: a ring of whole W2 tiles over
//      the W13 ring's area, which does not fit K = 640: a 5-K-tile stage is 92
//      KB). A W2 tile (slot, 128-row output tile) is a ring job of (KT2 + 1) /
//      2 stages; each stage carries up to 2 weight pieces and their scale
//      chunks, the slot's h_q K tiles and their scale chunks (OFF_HSF); its
//      issuer copies the h_q scales to TMEM 272 + 4 (2 st + at).
//   4. W2 epilogue: row (t, k) of R = weight(t, expert) x the result, plain
//      store (as moe_experts.cuh).
// The intermediate on this GPU is I (the node's params[0]; TP4: 576 = 9 W13
// items); W2's K is I padded to IRP = whole K tiles of 128 (640): h_q's columns
// [I, IRP) are never written (zeroed scratch) and W2's weight columns there are
// zero. The queue contains all W13 items followed by W2 entries, in expert
// order. Small-batch W2 claims end at expert boundaries. R's row (t, k): the
// pairs are sorted by expert id (topk_route), so k counts the token's experts
// in ascending id. TMEM columns: 0..63 accumulators, 72 + 4 kt x_q's KT_LAT
// scale chunks (phase switch), 232 + 4 (2 st + at) the weight scales of ring
// stage st, piece at, 272 + 4 (2 st + at) a W2 stage's h_q scales. T > 8
// (11-21): the accumulators take 2 ACC_STAGES T columns (T = 16: 0..127, 32:
// 0..191), x_q's scale chunks move past the h_q scales (TM_ZQ); the epilogues
// drain T columns.
#pragma once
#ifndef SWIGLU_CTA_CAP
// (13.ar.180) DIAGNOSTIC ONLY, never a default: cap the number of CTAs that serve the plan. The expert node's CTAs
// differ 6.3x in `mma` on identical one-tile W2 jobs (13.ar.179), which is either bandwidth contention or weight
// residency. The two predict opposite things as the grid narrows: under contention each remaining CTA gets FASTER and
// the spread closes; under residency the fast ones stay fast and the slow ones stay slow. Every CTA still runs a
// contiguous block of the plan order, so the work assignment is unchanged -- only how many CTAs share it.
// 0 = no cap (every CTA serves its block, the shipped behaviour).
#define SWIGLU_CTA_CAP 0
#endif

#ifndef SWIGLU_SKIP_LO
// (13.ar.183) DIAGNOSTIC ONLY, never a default: serve no plan entries on CTAs [SWIGLU_SKIP_LO, SWIGLU_SKIP_HI).
#define SWIGLU_SKIP_LO 0
#endif
#ifndef SWIGLU_SKIP_HI
#define SWIGLU_SKIP_HI 0
#endif

#ifndef SWIGLU_SKIP_UNSERVED_FRONT
// (M3, default OFF) With SWIGLU_CTA_CAP > 0: a CTA whose rank is past the cap serves no plan entry; return from the
// task after counting it done, without polling the pairs or laying the ring, so a queued Engram-gate task on the same
// SM starts its dry pass at the PDL release instead of after an expert task. The served CTAs keep every entry, tile,
// order and arithmetic: bit-identical.
#define SWIGLU_SKIP_UNSERVED_FRONT 0
#endif
#if SWIGLU_SKIP_UNSERVED_FRONT && !(SWIGLU_CTA_CAP > 0)
#error "SWIGLU_SKIP_UNSERVED_FRONT=1 needs SWIGLU_CTA_CAP > 0"
#endif

// (13.ar.186) the marks phase_switch hands back to the phase print. Defined here rather than beside the other
// timing macros because the call site reads it, and a macro defined below its use is an error in this ebuild.
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
#define SWIGLU_SWITCH_MARKS swk
#else
#define SWIGLU_SWITCH_MARKS nullptr
#endif

// (13.ar.188) DIAGNOSTIC ONLY, never a default: bracket a W13 entry's stage issue and print it on the phase line.
#ifndef W13_PROBE
#define W13_PROBE 0
#endif
#if W13_PROBE
#define W13_PROBE_ARG , w13mk
#else
#define W13_PROBE_ARG , nullptr
#endif

#ifndef SWIGLU_DEBUG_ENTRIES
// (13.ar.176) DIAGNOSTIC ONLY, never a default: print, once per MoE launch, the expert node's per-CTA entry block
// (idx_lo, idx_hi, and how many of them are W13 vs W2 entries). The additive probe (13.ar.175) priced this node's
// completion tail at 0.98-0.99 of the step, and STATIC_SWIGLU_PHASE shows the slow SMs spending 15.2-15.4 us in mma
// against a 6.7 us p50 -- so the imbalance is work, not waiting. This locates it.
#define SWIGLU_DEBUG_ENTRIES 0
#endif

#ifndef SWIGLU_EXPERT_TWO_RANGE
// (native_expert_tail) default OFF. 0: one contiguous block of the plan's entry order per CTA, all W13 entries first
// and then the W2 entries (the shipped behaviour). 1: every CTA has two ranges, served in this order -- (a) its W13
// entries exactly as with 0 (the same [idx_lo, idx_hi) cut of the plan order, stopped at n13), then (b) a cut of the
// plan's W2 entries [n13, nentries) evenly over all serving CTAs. With 0 the W2 entries fall on the CTAs whose block
// reaches past n13, which then run 1-3 W2 jobs after their W13 work while the other CTAs idle. The set of entries and
// each entry's work are unchanged; only which CTA serves a W2 entry changes. A W2 entry waits (per slot counter) only
// on W13 entries, and every W13 entry keeps its home CTA, which serves it before any W2 entry: no new wait cycle.
// Same tiles, same arithmetic: a routed row racc[t][kk][ot*128 + row] has exactly one writing entry.
#define SWIGLU_EXPERT_TWO_RANGE 0
#endif

#ifndef SWIGLU_STAGE1_SPREAD
// (stage1_spread) default OFF; needs SWIGLU_EXPERT_TWO_RANGE = 1 (the second range a CTA falls back to). 1: the
// first-stage (W13) items are no longer a CTA's contiguous block of the plan order. Each serving CTA takes them one at
// a time from a ticket (an atomic +1 on the node's counter word W2NEXT, zeroed by the launch's resets like every
// counter): item i goes to the CTA whose claim returns i. A CTA that starts on time therefore holds one item while
// the late CTAs arrive, and a late CTA gets at most what is left, before any CTA holds a third; with 0 a CTA serves
// every item of its block back to back (two in the analysed plan, 150 items on 148 CTAs) and the last items sit on
// the SMs that started last. The claim of the next item is
// taken in the middle of the current one (the existing take() position), so an item's issue is not delayed by it.
// When a claim returns n13 or more, every first-stage item is claimed, each by a CTA that serves it before any
// second-stage entry of its own, and this CTA moves to its second-stage range exactly as with TWO_RANGE: a W2
// entry waits (per slot counter) only on W13 items, so no new wait cycle. Exactly n13 + ncta_s claims happen in a
// launch; the one that returns the last value stores 0, so the word ends the launch at 0 as it did before.
// Same items, same tiles, same arithmetic, one writer a routed row and an h_q group: bit-identical.
#define SWIGLU_STAGE1_SPREAD 0
#endif
#if SWIGLU_STAGE1_SPREAD && !SWIGLU_EXPERT_TWO_RANGE
#error "SWIGLU_STAGE1_SPREAD=1 needs SWIGLU_EXPERT_TWO_RANGE=1 (the second-stage range a CTA falls back to)"
#endif

#ifndef SWIGLU_STAGE1_LATE_CLAIM
// (stage1_late_claim) default ON since 13.ar.632; only with SWIGLU_STAGE1_SPREAD. 1: a CTA
// claims its next first-stage item after all of the current item's W13 stages
// have been issued, instead of after the first W13_TAKE_AT stages: the early
// CTAs no longer reserve the extra first-stage items before the late-starting
// CTAs arrive. Same entries, same arithmetic, only which CTA serves them.
#define SWIGLU_STAGE1_LATE_CLAIM 1
#endif

#ifndef SWIGLU_STAGE2_TICKET
// (stage2_ticket) default OFF; needs SWIGLU_EXPERT_TWO_RANGE = 1. 1: the second-stage (W2) entries are no longer a CTA's
// static cut of the plan's W2 order [n13, nentries) by CTA rank. Each serving CTA takes them one at a time from a second
// ticket when it is ready to serve one -- after its last first-stage item, or right away when it had none -- in the
// plan's order: entry n13 + i goes to the CTA whose claim returns i. The ticket is an atomic +1 on the node's counter
// word W2NEXT + 1 (this node uses CNT, W2NEXT and CHQ.. only), zeroed by the launch's resets like every counter.
// Exactly n_w2 + ncta_s claims happen in a launch (n_w2 entries, then one failing claim a serving CTA); the one that
// returns the last value stores 0, so the word ends the launch at 0.
// The set of entries and each entry's work are unchanged; only which CTA serves a W2 entry, and when, changes. A W2
// entry waits (per slot counter) only on W13 items. A CTA claims a W2 entry only once it will never get a W13 item
// again (every W13 item is by then claimed), and each W13 item is served by its claimer before any W2 entry of its
// own; a W13 item waits for nothing another CTA holds. So no CTA waits, inside a W2 entry, for an item held by a CTA
// that is itself waiting: no new wait cycle. Same tiles, same arithmetic, one writer a routed row: bit-identical.
#define SWIGLU_STAGE2_TICKET 0
#endif
#if SWIGLU_STAGE2_TICKET && !SWIGLU_EXPERT_TWO_RANGE
#error "SWIGLU_STAGE2_TICKET=1 needs SWIGLU_EXPERT_TWO_RANGE=1 (the W2 entries are a range of their own only with it)"
#endif

#ifndef SWIGLU_SINGLE_TICKET
// One ticket word (W2NEXT) dispenses both first-stage W13 entries and
// second-stage W2 entries in plan order [0, nentries). Default off; requires
// SWIGLU_STAGE1_SPREAD=1 and SWIGLU_STAGE2_TICKET=1. Same entries/work.
#define SWIGLU_SINGLE_TICKET 1
#endif
#if SWIGLU_SINGLE_TICKET && !(SWIGLU_STAGE1_SPREAD && SWIGLU_STAGE2_TICKET)
#error "SWIGLU_SINGLE_TICKET=1 needs SWIGLU_STAGE1_SPREAD=1 and SWIGLU_STAGE2_TICKET=1"
#endif

#ifndef SWIGLU_W_L2_PREFETCH
// (expert L2 prefetch) default OFF. 1: the epilogue warps (2..5), when a queue entry reaches them, ask L2 to fetch the
// weight boxes (and their scale chunks) of the entry's stages that the loaders do not arm at once: a first-stage item's
// stages from SMAX on, a second-stage entry's stages from its second tile on. An expert's weights are read once a
// layer, so without this every ring stage pays the HBM latency inside the ring's round trip: the same six-stage ring
// takes 0.35 us a stage here against 0.07-0.15 us in the dense GEMM nodes, whose weights stay in L2 (the wait-split
// stamps of 14 December 2026). The prefetch moves bytes into L2 and writes nothing the kernel reads differently: the
// tensor maps and the coordinates are those of the loaders' own TMA calls (load_job, load_w2_job), and the loads,
// their order, the MMAs, the tiles and the arithmetic are untouched, so the result is bit-identical whether a
// prefetch completes before or after the load it mirrors.
#define SWIGLU_W_L2_PREFETCH 0
#endif

#ifndef SWIGLU_W2_SCALE_ONCE
// (second-stage scales once) default OFF; the plain two-issuer second stage only (TW = 8, no packed W2, no
// GEMM2 pipe). The second stage of one entry is n tiles of the same expert: every stage loads the same three
// input-scale chunks of the expert's rows (h_q's scales, K tile 2 s + at) into the ring stage's own shared-memory
// chunk, and the issuer copies each chunk again into a tensor-memory slot indexed by the ring stage, because that
// slot is overwritten when the ring stage is reused. That is 2 scale copies per tile per issuer on the owning
// side, 24 an entry, all with the same content. 1: on the entry's first tile each issuer copies the chunks it
// sees on its way through the stages (owned or not) ONCE into its own per-entry slots (columns 384 + 32 iss ..
// + 4 KT2, free between the per-stage input scales that end at 328 and 512), and the MMAs of every tile read
// them there. The copies are the same instruction on the same bytes, every MMA keeps its accumulator, its K
// order, its weight-scale slot and its scale values: bit-identical.
// Race argument. (1) A per-entry slot is written and read only by its own issuer's elected lane, through the
// tensor-core path, which executes a thread's tcgen05 copies and MMAs in issue order (the existing code already
// relies on that order: each scale copy is followed at once by the MMAs that read it, and `first` chains the
// accumulations). So a copy for the next entry cannot run before this issuer's MMAs of the last entry have
// read the slot, and a tile's MMAs cannot run before the first tile's copies. (2) The source chunk lies in the
// ring stage's shared memory. On an owned stage the copy is issued before the MMAs and before the
// tcgen05.commit that releases the stage, so it has run when the stage is released. On a stage the issuer does
// not own it used only to arrive on `empty`; it now issues its copy and executes tcgen05.wait::st (all 32 lanes)
// before that arrival, so the loader cannot refill the stage under the copy. (3) The chunk is complete when
// copied: the issuer has waited on the stage's `full` barrier, which counts the bytes of that very transfer.
// The lane election is loop-invariant (uniform branches keep the warp together) and is taken once a tile.
#define SWIGLU_W2_SCALE_ONCE 0
#endif


#ifndef SWIGLU_W2_CHQ_PREFETCH
// (w2_chq_prefetch, default ON since 13.ar.663; 0 disables): legacy W2 loaders issue weight-only
// TMA for the loader's later ring stages before the CHQ dependency wait, if the ring stage is
// already empty (nonblocking try_wait), then issue activations after the wait. Same stages,
// bytes, barriers and arithmetic order; only the issue timing of the later stages changes.
#define SWIGLU_W2_CHQ_PREFETCH 1
#endif

#ifndef SWIGLU_W2_TAIL_SPLIT
// (w2_tail_split) default ON since 13.ar.648 (0 disables); legacy W2 queue with STATIC_SWIGLU_COARSE > 2 only (COARSE=5, OT2=40).
// Keep COARSE-tile claims for the first (n_live - SWIGLU_W2_TAIL_SLOTS) slots, and cut each of the last
// SWIGLU_W2_TAIL_SLOTS slots into SWIGLU_W2_TAIL_TILES-tile claims (1 or 2). The tiles, their per-slot order,
// the coordinates, arithmetic and MMA order are unchanged: only the claim partition/order mapping changes.
// The tail entries are the last claims of the second ticket, so late/second claims are small. Bit-identical.
#define SWIGLU_W2_TAIL_SPLIT 1
#endif
#ifndef SWIGLU_W2_TAIL_SLOTS
#define SWIGLU_W2_TAIL_SLOTS 4
#endif
#ifndef SWIGLU_W2_TAIL_TILES
#define SWIGLU_W2_TAIL_TILES 1
#endif
#if SWIGLU_W2_TAIL_SPLIT && (!defined(STATIC_SWIGLU_COARSE) || STATIC_SWIGLU_COARSE <= 2)
#error "SWIGLU_W2_TAIL_SPLIT needs STATIC_SWIGLU_COARSE > 2"
#endif

#ifndef SWIGLU_W2_PAIR
// (w2_pair, default ON with SWIGLU_W2_TAIL_SPLIT): pair two output tiles of a
// W2 claim of even tile count (the bulk claims; single-tile tails keep the
// unpaired path) into KT2 full ring stages. Stage s carries K tile s of both
// tiles (weight pieces at +0 / +16384, their scale chunks at +0 / +512) and
// ONE shared activation K tile and h_q scale chunk (both tiles are the same
// expert slot). The stage -> issuer map is the unpaired one (K tiles 2q and
// 2q+1 -> issuer q&1), each tile keeps its own accumulator tick and K order,
// and drain_acc still adds issuer0 + issuer1: bit-identical.
#define SWIGLU_W2_PAIR 1
#endif
#if SWIGLU_W2_PAIR && SWIGLU_W2_TAIL_SPLIT
#define SWIGLU_W2_PAIR_ON 1
#else
#define SWIGLU_W2_PAIR_ON 0
#endif

#ifndef SWIGLU_W2_PAIR_BOX2
// (w2_pair_box2, default OFF) 1: load a paired W2 stage's two weight pieces
// and their two scale chunks with ONE 4-D tensor map each (the w2pair /
// w2pairsf maps the builder appends at node map slots 15 and 16) instead of
// four single-piece/single-chunk TMAs. The maps' box {128,128,1,2} /
// {128,4,1,2} selects tiles ot and ot+1 at K tile s from the existing
// [E][OT2][KT2] piece order and lands them exactly where the four TMAs did
// (dst+0 / dst+16384 for the two 16 KB expanded weights, sf_dst+0 /
// sf_dst+SF_CHUNK for the two scale chunks). The expect bytes, ring slots,
// barriers, MMA and arithmetic are unchanged: bit-identical. Per pair stage
// TMA issues drop 6 -> 4 (weight/scale 4 -> 2, with 16 KB weight boxes like
// W13's); per 4-tile bulk claim 36 -> 24. Needs SWIGLU_W2_PAIR_ON; the Python builder
// adds the maps and raises the layer's map ceiling when -DSWIGLU_W2_PAIR_BOX2=1
// is in the build flags (e.g. DSV41_MOE_STATIC_FLAGS).
#define SWIGLU_W2_PAIR_BOX2 0
#endif
#if SWIGLU_W2_PAIR_BOX2 && !SWIGLU_W2_PAIR_ON
#error "SWIGLU_W2_PAIR_BOX2=1 needs SWIGLU_W2_PAIR_ON (SWIGLU_W2_PAIR and SWIGLU_W2_TAIL_SPLIT)"
#endif

#ifndef SWIGLU_W13_EPI4W
// (w13_epi4w, default ON): use all four epilogue warps for the W13 SwiGLU + quant8
// epilogue. With the standard W13 row mapping, physical row r (< 64) and r + 64 hold the
// gate and up halves of the same 32-feature group (feature mt * 64 + r; the two warps
// share their lane), so the two warps split the live tokens by parity: tt = half,
// half + 2, ... Every (feature, token) runs the same FP sequence and the same 5-step
// __shfl_xor_sync amax reduction over the same 32 feature lanes; only which warp runs
// it, and the (padded) acc_s addresses, change: bit-identical. 0 (or the packed W13
// row layout) keeps the gate-warps-only epilogue.
#define SWIGLU_W13_EPI4W 1
#endif

#ifndef SWIGLU_W13_PAD_SKIP
// (E4, default OFF): W13 item mt = MT13 - 1's pad-feature epilogue skip. At TP8 the
// routed intermediate I = 288 is padded to IP = MT13 * 64 = 320; the last item's
// feature rows 32..63 (features 288..319) have zero weights and 2^0 scales
// (weights.py's local_inter padding), so their gate/up accumulator outputs are exact
// zeros and the full epilogue would write h_q 0 bytes with xq_exponent(0)'s scale.
// Skip swiglu_h/quant/shuffle on those two gate/up warps and write the same zero h_q
// bytes and zero-safe (finite) scale bytes directly; W2's weight columns there are 0.
// The layer builder passes PARAMS[3] = pad_features = 32 (moe demo / static_megakernel
// swiglu_moe_experts_layer, pad_features); gated to that one-warp pad shape and the
// standard (non-Mega-packed, non-Mega-route) row mapping.
#define SWIGLU_W13_PAD_SKIP 1
#endif

#ifndef SWIGLU_W13_MT4_TMA1
// (w13_mt4_tma1, default OFF; builder env DSV41_SWIGLU_W13_MT4_TMA1=1 adds
// -DSWIGLU_W13_MT4_TMA1=1 and the w13mt4 map) 1: the last W13 item
// (mt = MT13 - 1, the 32 real features of TP8's padded 64-feature item) loads
// its two consecutive 128-row pieces per stage with ONE 3-D 16U4_ALIGN16B TMA
// from a single-box view of the existing w13 tensor instead of wmap2's two
// 8 KB pieces. In the existing [piece][gate 64 rows | up 64 rows] layout each
// 4096-B half starts with the real 32 rows, so gd={128,32,2*pieces},
// gs={64,4096}, box={128,64,4} reads 4 halves (gate, up of pieces p and p+1)
// and zero-fills the OOB rows 32..63 of each half (OOB_FILL_NONE). The SMEM
// image, the expected bytes (16,384 weight tx), the TMA issue count (still one
// weight TMA) and the scale/activation loads are the baseline's; the 8192 B of
// HBM pad rows per mt4 stage are not read. Gated to pad_features = 32 and the
// standard (non-Mega) layout.
#define SWIGLU_W13_MT4_TMA1 0
#endif

#ifndef SWIGLU_W2_TAIL_TMA1
// (w2_tail_tma1, default OFF; builder env DSV41_SWIGLU_W2_TAIL_TMA1=1 adds
// -DSWIGLU_W2_TAIL_TMA1=1 and the two w2tail UINT8 maps) 1: the W2 residual K
// tile (kt = KT2 - 1: for TP8 I=288,IRP=384 the 32 real K features of kt=2) is
// read from a derived UINT8 tensor [E][OT2][128 rows][32 B] (the 16 real bytes
// of each row expanded to two 16-B chunks: 8 B payload + 8 B zero gap) instead
// of the 8-KB 16U4 piece. The UINT8 maps have gd={32,128,E*OT2},
// gs={32,4096}, box={128,128,1} (single) / {128,128,2} (tile pair), swizzle
// 128 B, OOB_FILL_NONE: bytes 32..127 of each 128-B SMEM row are zero-filled,
// reproducing the 16U4_ALIGN16B SMEM image, tile offsets (+0/+16384), swizzle
// phase and 32 KB per pair / 16 KB per single. The scale maps are unchanged.
// The box's logical tx bytes are 16,384 per tile (128 B x 128 rows, including
// OOB zeros), so the stage expect is specialized: pair residual stage
// 18,944 -> 35,328 B, single tail stage 1 10,240 -> 18,432 B; the TMA issue
// count, ring, SMEM writes, MMA and arithmetic are unchanged. Gated to the
// standard TP8 32-feature pad shape (PAD=32, I=320, KT2=3).
#define SWIGLU_W2_TAIL_TMA1 0
#endif

#ifndef MOE_SLEEP_NS
// (13.ar.175) DIAGNOSTIC ONLY, never a default: a pure delay at the end of every expert task, before its SM counts
// its rows. 13.ar.173 measured that sum_store ends every MoE launch after waiting on this node's counter, and the task
// dump shows this node's 148 tasks ending between 12.4 (p50) and 20.5 us (max) -- a 5.4-7.8 us tail. This says what
// that tail is worth to the step; a large value is the validation that the probe compiled (13.ar.173's method note).
#define MOE_SLEEP_NS 0
#endif

// SWIGLU_SWITCH_POLL_EARLY: poll the routing pairs concurrently with the phase switch's x_q scale-chunk TMA
// (they are independent round trips; see phase_switch). 1 = overlap, 0 = the original serial order.
#ifndef SWIGLU_SWITCH_POLL_EARLY
#define SWIGLU_SWITCH_POLL_EARLY 0
#endif

// SWIGLU_FRONT_HOIST: run the front matter that does not depend on x_q (ring reinit, the routing-pair poll,
// the route record) inside the CTA's x_q wait, and issue the x_q-scale TMA one barrier earlier so the
// record build hides it. The additive probe showed the slow SMs spending wait_xq 6.0 then switch 2.4 then
// table 1.0-2.0 us strictly in sequence; the front is x_q-independent, so it can live in the wait.
// 0 = the original serial front (bit-identical path).
#ifndef SWIGLU_FRONT_HOIST
#define SWIGLU_FRONT_HOIST 2 // 13.ar.220: the front inside the x_q wait, -32.1 us
#endif

// SWIGLU_FRONT_WARP (native_expert_front2) default OFF. 1: after the routing pairs are read, the expert node's
// front costs the loaders no barrier and no wait beyond the one that publishes the record. Warp 2 polls every
// pair itself (at most 64: one or two a lane) and builds the whole routing record with warp shuffles and shared
// atomics, where build_table had six CTA barriers; warp 1 waits for the x_q scale chunks and copies them to tensor
// memory under that poll, before the publishing barrier, instead of after it (the first-stage weight loads do
// not read them, but the loaders' first weight tile lands on the ring bytes the chunks are staged in, so the copy
// has to be finished first); after the barrier every warp goes straight to its queue. The record is the same one
// (the same slots, counts, starts, entries and weights), the entries, tiles and arithmetic are the same:
// bit-identical. 0, and any node that is not the legacy small-batch one (the Mega record, balanced EP, more than
// 64 pairs), keeps the front below unchanged.
#ifndef SWIGLU_FRONT_WARP
#define SWIGLU_FRONT_WARP 0
#endif
#ifndef SWIGLU_FENCE_TRIM
// Default off. With SWIGLU_FRONT_WARP=1: publish()'s w2q stores are ordered
// by the following mbarrier.arrive/try_wait release/acquire instead of an
// extra async-proxy fence; the closing global fence is needed only by the
// two TMA loader threads (warp0 lane0 and warp7 lane0).
#define SWIGLU_FENCE_TRIM 1
#endif
#ifndef SWIGLU_FRONT_NAMED
// (E3, default OFF) With SWIGLU_FRONT_WARP=1: drop the front's closing CTA __syncthreads() on the FRONT_WARP path.
// Warps 0 (x_q wait, ring re-init, TMA, queue publisher/loader), 1 (x_q scale copy into tensor memory, already
// awaited on misc0+16 before it arrives), 2 (record builder) and 7 (second loader, whose proxy fence must follow the
// front's acquire) meet on a 128-thread named barrier (id 4, unused by every static task). The qfull/qfull7 mbarrier
// release/acquire publishes the record, the ring re-init and the x_q scales to the issuers and the epilogue warps,
// and the two loader threads' fences stay ordered. Same front state, entries and arithmetic: bit-identical.
#define SWIGLU_FRONT_NAMED 0
#endif
#if SWIGLU_FRONT_NAMED && !SWIGLU_FRONT_WARP
#error "SWIGLU_FRONT_NAMED=1 needs SWIGLU_FRONT_WARP=1"
#endif
#include "../core.cuh"
#include "moe_ready.cuh"
#include "act_quant.cuh"   // x_q's layout, xq_exponent, bf16r
#include "moe_experts.cuh" // ExpertSlots, QueueEntry, table_poll, build_table

namespace static_mk {
#if SASS9_RT_HOIST_MOE
#define S9MOE_FULL0 s9_moe_full0
#define S9MOE_EMPTY0 s9_moe_empty0
#define S9MOE_AFULL0 s9_moe_afull0
#define S9MOE_AEMPTY0 s9_moe_aempty0
#define S9MOE_MISC0 s9_moe_misc0
#else
#define S9MOE_FULL0 rt.full0
#define S9MOE_EMPTY0 rt.empty0
#define S9MOE_AFULL0 rt.acc_full0
#define S9MOE_AEMPTY0 rt.acc_empty0
#define S9MOE_MISC0 rt.misc0
#endif
namespace swiglu_moe {

// DSV41_MOE_MEGA_SWIGLU=1 selects the routed GEMM1 epilogue arithmetic
// of Mega's sm103/moe/src/gemm1.cu. The h_q / HSF layouts and queue
// protocol remain the Mirage ones. The legacy BF16 path is the default.
#if defined(DSV41_MOE_MEGA_SWIGLU) && DSV41_MOE_MEGA_SWIGLU
__device__ __forceinline__ float mega_swiglu(float gate, float up, float limit) {
  if (up > limit) up = limit;
  if (up < -limit) up = -limit;
  if (gate > limit) gate = limit;
  if (gate < -0x1.fffffep127f) gate = -0x1.fffffep127f;
  float const arg = -__fmul_rn(gate, __uint_as_float(0x3fb8aa3bu)); // log2(e)
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
  float const den = __fadd_rn(1.f, e);
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(den));
  return __fmul_rn(__fmaf_rn(up, 1.f, 0.f), __fmul_rn(gate, r));
}

__device__ __forceinline__ uint32_t mega_swiglu_scale(float amax) {
  // No floor for a nonzero group. An all-zero group gets a scale of 1.
  uint32_t const bits = __float_as_uint(__fmul_rn(
      amax == 0.f ? 448.f : amax, __uint_as_float(0x3b124925u)));
  uint32_t const ex = (bits >> 23) & 255u, mantissa = bits & 0x7fffffu;
  if (ex == 0) return mantissa > 0x400000u;
  if (ex >= 254u) return ex;
  return ex + (mantissa != 0);
}
#endif

// what the bodies below use of the layer state (run_swiglu_moe_experts fills it
// from the node's slots): ExpertSlots' (its ZQ / ZQ_KT / ZQ_SF are x_q's maps,
// HQ_KT h_q's 2-K-tile map, HQ_SF its 1-chunk scale map; IR = IRP), plus HQ_A8
// (h_q, one K tile) and HQ_SF2 (its scales, 2 chunks), I, the limit L (fp32
// bits), MT13 = I / 64 W13 items per expert
template <int HQ_,
          int HSF_,
          int CNT_,
          int W13_,
          int W13X2_,
          int W13SF_,
          int W13SFX2_,
          int W2_,
          int W2X2_,
          int W2SF_,
          int W2SFX2_,
          int ZQ_,
          int ZQ_KT_,
          int ZQ_SF_,
          int HQ_KT_,
          int HQ_SF_,
          int HQ_A8_,
          int HQ_SF2_,
          int NE_,
          int K_,
          int LAT_,
          int I_,
          int LIMIT_BITS_,
          bool MEGA_W2_PACK_,
          int PAD_,
          int W2P_ = -1,
#if SWIGLU_W13_MT4_TMA1
          int W2PSF_ = -1,
          int W13T4_ = -1>
#else
          int W2PSF_ = -1>
#endif
struct Slots : ExpertSlots<HQ_,
                           HSF_,
                           CNT_,
                           W13_,
                           W13X2_,
                           W13SF_,
                           W13SFX2_,
                           W2_,
                           W2X2_,
                           W2SF_,
                           W2SFX2_,
                           ZQ_,
                           ZQ_KT_,
                           ZQ_SF_,
                           HQ_KT_,
                           HQ_SF_,
                           0,
                           NE_,
                           K_,
                           LAT_,
                           (I_ + 127) / 128 * 128> {
  static constexpr int HQ_A8 = HQ_A8_, HQ_SF2 = HQ_SF2_, I = I_,
                       IRP = (I_ + 127) / 128 * 128, LIMIT_BITS = LIMIT_BITS_,
                       PAD = PAD_;               // (E4) zero pad features in the last W13 item (0: none)
  static constexpr int W2P = W2P_, W2PSF = W2PSF_; // (SWIGLU_W2_PAIR_BOX2) pair maps (-1: absent)
  static constexpr int MT13 = I_ / 64;         // W13 items per expert
  // Mega's small-batch record: one eight-row tile per selected expert.
  // The tables keep Mirage's slot -> start/count and entry -> (t,k,weight) ABI.
#if defined(DSV41_MEGA_PARITY_WIP) && DSV41_MEGA_PARITY_WIP
  static constexpr bool MEGA_ROUTE = T <= 8 && NE_ <= 384 && NE_ % 32 == 0 && T * K_ <= 256;
#else
  static constexpr bool MEGA_ROUTE = false;
#endif
#if defined(DSV41_MOE_MEGA_W13_PACK) && DSV41_MOE_MEGA_W13_PACK
  static constexpr bool MEGA_W13_PACK = true;
#else
  static constexpr bool MEGA_W13_PACK = false;
#endif
  static constexpr bool MEGA_W2_PACK = MEGA_W2_PACK_;
#if defined(DSV41_MOE_MEGA_GEMM2_PIPE) && DSV41_MOE_MEGA_GEMM2_PIPE
  static constexpr bool MEGA_GEMM2_PIPE = true;
  static_assert(MEGA_W2_PACK, "Mega GEMM2 pipe requires the packed W2 layout");
#else
  static constexpr bool MEGA_GEMM2_PIPE = false;
#endif
#if SWIGLU_W13_MT4_TMA1
  // (w13_mt4_tma1) standard TP8-style 32-feature pad item only: its 32 real
  // rows sit at the start of each 4096-B half of every piece in the existing
  // w13 tensor; Mega-packed layouts reorder rows and do not use the view.
  static constexpr int W13T4 = W13T4_; // (SWIGLU_W13_MT4_TMA1) mt4 single-box view map (-1: absent)
  static constexpr bool MT4_TMA1 =
      PAD_ == 32 && !MEGA_W13_PACK && !MEGA_W2_PACK && !MEGA_ROUTE &&
      !MEGA_GEMM2_PIPE;
  static_assert(!MT4_TMA1 || (W13T4_ >= 0 && LAT_ % 256 == 0),
                "swiglu_moe_experts: SWIGLU_W13_MT4_TMA1 needs the w13mt4 map "
                "(pad_features 32, standard layout) and an even KT_LAT (L % 256 == 0)");
#endif
  static_assert(!MEGA_W2_PACK || (TW == 8 && T <= 8),
                "FlashInfer W2 requires an M128 x N8 MMA tile");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1030
  static_assert(!MEGA_W2_PACK, "FlashInfer W2 is staged for SM103");
#endif
#if SWIGLU_W2_PAIR_BOX2
  static_assert(MEGA_W2_PACK || MEGA_ROUTE || MEGA_GEMM2_PIPE ||
                    (W2P_ >= 0 && W2PSF_ >= 0),
                "swiglu_moe_experts: SWIGLU_W2_PAIR_BOX2 needs the w2pair/w2pairsf maps (node map slots 15, 16)");
  static_assert(MEGA_W2_PACK || MEGA_ROUTE || MEGA_GEMM2_PIPE || (LAT_ / 128) % 2 == 0,
                "swiglu_moe_experts: SWIGLU_W2_PAIR_BOX2 pairs consecutive W2 output tiles (even OT2)");
#endif
  static constexpr int ROUTE_TILE = 8;
  static constexpr int ROUTE_ENTRIES = T * K_ * ROUTE_TILE;
  using Legacy = ExpertSlots<HQ_, HSF_, CNT_, W13_, W13X2_, W13SF_, W13SFX2_,
                             W2_, W2X2_, W2SF_, W2SFX2_, ZQ_, ZQ_KT_, ZQ_SF_,
                             HQ_KT_, HQ_SF_, 0, NE_, K_, LAT_, (I_ + 127) / 128 * 128>;
  static __device__ __forceinline__ int *tok() {
    if constexpr (MEGA_ROUTE) {
      __shared__ int a[ROUTE_ENTRIES];
      return a;
    } else {
      return Legacy::tok();
    }
  }
  static __device__ __forceinline__ float *wt() {
    if constexpr (MEGA_ROUTE) {
      __shared__ float a[ROUTE_ENTRIES];
      return a;
    } else {
      return Legacy::wt();
    }
  }
  static __device__ __forceinline__ unsigned char *kk() {
    if constexpr (MEGA_ROUTE) {
      __shared__ unsigned char a[ROUTE_ENTRIES];
      return a;
    } else {
      return Legacy::kk();
    }
  }
  static __device__ __forceinline__ unsigned int *present() {
    __shared__ unsigned int a[NE_ / 32];
    return a;
  }
  static __device__ __forceinline__ unsigned int *route_rows() {
    return reinterpret_cast<unsigned int *>(Legacy::cnt_e());
  }
  static constexpr int NST2 = (IRP / 128 + 1) / 2; // ring stages of a W2 tile
  static_assert(I_ % 64 == 0 && NST2 >= 2,
                "swiglu_moe_experts: whole 64-feature W13 items; a W2 tile of "
                "at least 2 stages (both issuers get one)");
};

#if SWIGLU_W2_TAIL_TMA1
// (SWIGLU_W2_TAIL_TMA1) wrapper adding the derived W2 residual map slots
// (box1 single / box2 pair) to a Slots type without changing Slots' own
// parameters (so the flag-off preprocessed source is unchanged). The
// shape gate matches the builder map append: standard TP8 pad shape only
// (PAD=32, I=320, KT2=3, residual K tile kt=2 with 32 real features).
template <class Base, int W2T_, int W2T2_>
struct W2TailSlots : Base {
  static constexpr int W2TAIL = W2T_, W2TAIL2 = W2T2_;
  static constexpr bool W2TAIL_ON =
      Base::PAD == 32 && Base::I == 320 && Base::KT2 == 3 &&
      !Base::MEGA_W2_PACK && !Base::MEGA_ROUTE && !Base::MEGA_GEMM2_PIPE;
  static_assert(!W2TAIL_ON || (W2T_ >= 0 && W2T2_ >= 0),
                "swiglu_moe_experts: SWIGLU_W2_TAIL_TMA1 needs the w2tail maps "
                "(pad_features 32 standard layout)");
};
#endif

// ---- shared memory after the ring (offsets from the dynamic base) ----
// TMEM columns: a W2 stage's h_q scales from TM_HQ (272; T = 64: past the
// weight scales at TM_W13_SF = 256), x_q's first scale chunk at TM_ZQ (T = 8:
// 72, between the accumulators and the weight scales; T > 8: past the h_q
// scales)
// Each ring stage owns two four-column scale slots. The historical fixed
// HQ=272 only clears weight scales when SMAX<=5 (232+8*5=272).
// The shipped six-stage ring needs HQ>=280; otherwise W2 stage0 activation
// scales alias W13/W2 stage5 weight scales and corrupt a live MMA tile.
constexpr int TM_HQ = (TW == 64 || TM_W13_SF + 8 * SMAX > 272)
                         ? TM_W13_SF + 8 * SMAX : 272;
constexpr int TM_ZQ = TW == 8 ? 72 : TM_HQ + 8 * SMAX;
static_assert(TM_W13_SF + 8 * SMAX <= TM_HQ,
              "routed weight and intermediate activation scales must not overlap in TMEM");

template <class RES>
struct Smem {
  static constexpr int OFF_ZQ_SF = OFF_W,          // x_q's scale chunks, staged
                                                    // once at the phase switch
      OFF_HSF = RING_BYTES,                        // SMAX x 2 h_q scale chunks
      OFF_ACC = OFF_HSF + SMAX * 2 * SF_CHUNK;     // a W13 item's accumulator
  // (w13_epi4w) TW + 1 floats per row: an odd stride spreads a warp's 32 lane
  // rows over all 32 banks (an 8-float stride was an 8-way conflict on both the
  // drain_acc stores and the epilogue reads). Same values, only SMEM addresses.
  static constexpr int ACC_STRIDE = TW + 1;
  static constexpr int BYTES = OFF_ACC + 128 * ACC_STRIDE * 4;
  static_assert(ACC_STRIDE >= TW, "the accumulator keeps all TW columns");
  static_assert(RES::KT_LAT * SF_CHUNK <= OFF_WSF,
                "the x_q scale chunks in the ring area");
  static_assert(TW == 8 ? 72 + 4 * RES::KT_LAT <= TM_W13_SF && TM_HQ + 4 * 2 * SMAX <= 512
                        : 2 * ACC_STAGES * TW <= TM_W13_SF &&
                             TM_W13_SF + 4 * 2 * SMAX <= TM_HQ &&
                             TM_ZQ + 4 * RES::KT_LAT <= 512,
                "swiglu_moe_experts: the TMEM columns of the scales");
};

// Consume the packed topk_route word and build the two masks from Mega's
// sm103/moe/src/route.cuh. Each token selects distinct expert IDs.
template <class RES>
__device__ __forceinline__ void poll_route_pair(const unsigned long long *pairs,
                                                 int pair) {
  if constexpr (RES::MEGA_ROUTE) {
    unsigned long long v;
    do {
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                   : "=l"(v) : "l"(pairs + pair) : "memory");
    } while (v == ~0ull);
    int const expert = (int)(v >> 32);
    if (expert < 0 || expert >= RES::NE) {
      // A pair is only published once; any other word here is a value no
      // writer of this launch produced.
      if (blockIdx.x % 20 == 0) {
        printf("[poll] blk %u thr %u pair %d v %016llx expert %d\n",
               blockIdx.x, threadIdx.x, pair, v, expert);
      }
      RES::sel()[pair] = 0;
      RES::wsel()[pair] = 1.f;
      return;
    }
    RES::sel()[pair] = expert;
    RES::wsel()[pair] = __uint_as_float((uint32_t)v);
    atomicOr(RES::present() + (expert >> 5), 1u << (expert & 31));
    atomicOr(RES::route_rows() + expert, 1u << (pair / RES::K));
  } else {
    table_poll<RES>(pairs, pair);
  }
}

// CTA-local projection of Mega's record. One entry per expert/tile and one
// row per (expert, token), in ascending token order. Padding has no consumers;
// the row limit is start + count. The original k is the inverse scatter key.
template <class RES, int THR_BASE = -1, bool SYNC = true>
__device__ __forceinline__ void build_route_record(int group) {
  int const thr = THR_BASE < 0 ? (int)threadIdx.x : (int)threadIdx.x - THR_BASE;
  if (thr < RES::NPAIR) {
    int const raw = RES::sel()[thr];
    int const expert = raw < 0 || raw >= RES::NE ? 0 : raw, token = thr / RES::K;
    if (raw != expert && blockIdx.x < 3) {
      printf("[brr2] blk %u sel %p wsel %p present %p\n", blockIdx.x,
             (void *)RES::sel(), (void *)RES::wsel(), (void *)RES::present());
      printf("[brr] blk %u thr %u raw %d group %d nraw %d %d %d %d %d %d\n", blockIdx.x,
             thr, raw, group, RES::sel()[0], RES::sel()[1], RES::sel()[2], RES::sel()[3],
             RES::sel()[4], RES::sel()[5]);
    }
    int ordinal = 0, count = 0;
#pragma unroll
    for (int w = 0; w < RES::NE / 32; ++w) {
      unsigned int const mask = RES::present()[w];
      int const n = __popc(mask);
      count += n;
      if (w < (expert >> 5)) ordinal += n;
      if (w == (expert >> 5))
        ordinal += __popc(mask & ((1u << (expert & 31)) - 1u));
    }
    if (thr == 0) {
      s_ints[1] = group < 0 ? count : (count + 1 - group) / 2;
    }
    if (group < 0 || (ordinal & 1) == group) {
      int const slot = group < 0 ? ordinal : ordinal / 2;
      unsigned int const rows = RES::route_rows()[expert];
      int const rank = __popc(rows & ((1u << token) - 1u));
      int const base = slot * RES::ROUTE_TILE, row = base + rank;
      if (rank == 0) {
        RES::eid()[slot] = expert;
        RES::start()[slot] = base;
        RES::ntok()[slot] = __popc(rows);
      }
      RES::tok()[row] = token;
      RES::wt()[row] = RES::wsel()[thr];
      RES::kk()[row] = thr % RES::K;
    }
  }
  if constexpr (SYNC) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

#if SWIGLU_W2_TAIL_TMA1
// (SWIGLU_W2_TAIL_TMA1) stage-specialized bytes for the W2 residual K tile
// (kt = KT2 - 1). With the derived UINT8 map the weight box {128,128,1/2}
// counts 16,384 logical tx bytes per tile (128 B x 128 rows, OOB zeros
// included) instead of 8,192 per 16U4 piece; scale and activation bytes are
// unchanged. Shape gate: standard TP8 pad shape (KT2=3, residual stage s=1 of
// the single-tile loader is na=1; pair stage s=KT2-1=2 holds both tiles).
template <class RES>
__device__ __forceinline__ int w2_tail_expect_single(int na, int s) {
  constexpr int H_BYTES = TW * 128 + SF_CHUNK;
  if constexpr (RES::W2TAIL_ON) {
    if (na == 1 && 2 * s == RES::KT2 - 1) {
      return 16384 + SF_CHUNK + H_BYTES;
    }
  }
  return na * ((8192 + SF_CHUNK) + H_BYTES);
}
template <class RES>
__device__ __forceinline__ int w2_tail_expect_pair(int s) {
  constexpr int H_BYTES = TW * 128 + SF_CHUNK;
  if constexpr (RES::W2TAIL_ON) {
    if (s == RES::KT2 - 1) {
      return 2 * 16384 + 2 * SF_CHUNK + H_BYTES;
    }
  }
  return 2 * (8192 + SF_CHUNK) + H_BYTES;
}
// single-tile loader weight TMA: residual stage -> the w2tail box1 map at the
// derived tile index ex*OT2+ot; otherwise the baseline W2/W2X2 box.
template <class RES>
__device__ __forceinline__ void w2_tail_weight_tma(Maps const &maps,
                                                   CUtensorMap const *wmap,
                                                   uint32_t full,
                                                   uint32_t dst,
                                                   int ex,
                                                   int ot,
                                                   int p0,
                                                   int s,
                                                   int na) {
  if constexpr (RES::W2TAIL_ON) {
    if (na == 1 && 2 * s == RES::KT2 - 1) {
      tma3(&maps.m[RES::W2TAIL], full, dst, 0, 0,
           ex * RES::OT2 + ot, EVICT_FIRST);
      return;
    }
  }
  tma3(wmap, full, dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
}
#endif

// Legacy W2 loaders split by stage parity. The Mega pipe instead assigns
// every stage's weights/scales to warp 0 and activations/scales to warp 7.
// Both pipe producers turn over the same ring slots and each contributes
// its own transaction bytes and arrival to the stage's full barrier.
// chk caches the activation producer's last completed W13 slot.
template <class RES, int LOADER, bool WARP_LOAD = false>
__device__ __forceinline__ void load_w2_job(Maps const &maps,
                                            G const &g,
                                            uint32_t base,
                                            int &gq,
                                            int slot,
                                            int ex,
                                            int ot,
                                            int &chk WS_PARAM) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_full0 = rt.full0, s9_moe_empty0 = rt.empty0;
#endif

  constexpr int KT2 = RES::KT2, NST = RES::NST2;
  constexpr bool PIPE = RES::MEGA_GEMM2_PIPE;
  constexpr bool WEIGHTS = !PIPE || LOADER == 0;
  constexpr bool ACTS = !PIPE || LOADER == 1;
  int st = gq % SMAX;
  uint32_t ph = ((gq / SMAX) - 1) & 1;
  int const p0 = ex * (RES::OT2 * KT2) + ot * KT2;
  bool one = true;
  if constexpr (WARP_LOAD) {
    one = issuer_lane<true>();
  }
#if SWIGLU_W2_CHQ_PREFETCH
  if constexpr (!PIPE && !RES::MEGA_W2_PACK) {
    int const gq0 = gq;
    unsigned pf_mask = 0;
    constexpr int W_BYTES = 8192 + SF_CHUNK;
    constexpr int H_BYTES = TW * 128 + SF_CHUNK;
    // Phase 1: arm each handled stage and issue its weight/scale TMA. The first handled stage
    // keeps the original blocking empty wait; later handled stages prefetch only when their ring
    // stage is already empty (nonblocking try_wait), so a full ring never stalls this phase.
    for (int s = 0; s < NST; s++) {
      if ((s & 1) != LOADER) continue;
      int const q = gq0 + s;
      int const sts = q % SMAX;
      int const phs = ((q / SMAX) - 1) & 1;
      if (s != LOADER) {
        if (q >= SMAX) {
          uint32_t ok;
          asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}"
                       : "=r"(ok) : "r"(S9MOE_EMPTY0 + 8 * sts), "r"(phs) : "memory");
          if (!ok) continue;
        }
      } else if (q >= SMAX) {
#ifdef WS_ON
        unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
        mbar_wait(S9MOE_EMPTY0 + 8 * sts, phs);
#ifdef WS_ON
        WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
      }
      int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2;
      uint32_t const full = S9MOE_FULL0 + 8 * sts, dst = base + sts * FSTAGE;
      if (one) {
#if SWIGLU_W2_TAIL_TMA1
        mbar_expect(full, w2_tail_expect_single<RES>(na, s));
#else
        mbar_expect(full, na * (W_BYTES + H_BYTES));
#endif
        uint32_t const sf_dst = base + OFF_WSF + sts * 2 * SF_CHUNK;
        auto const *wmap = &maps.m[na == 2 ? RES::W2X2 : RES::W2];
#if SWIGLU_W2_TAIL_TMA1
        w2_tail_weight_tma<RES>(maps, wmap, full, dst, ex, ot, p0, s, na);
#else
        tma3(wmap, full, dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
#endif
        tma3(&maps.m[na == 2 ? RES::W2SFX2 : RES::W2SF],
             full, sf_dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
      }
      pf_mask |= 1u << s;
    }
    if (slot != chk) {
#ifdef WS_ON
      unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
      cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
#ifdef WS_ON
      WS_SET(0, true, __ws[0] + gtime() - ws_t_)
#endif
      asm volatile("fence.proxy.async.global;" ::: "memory");
      chk = slot;
    }
    // Phase 2: activation TMAs after the dependency wait. Any later stage skipped in phase 1
    // does its original empty wait, barrier arm and weight issue here, then its activation.
    for (int s = 0; s < NST; s++) {
      if ((s & 1) != LOADER) continue;
      int const q = gq0 + s;
      int const sts = q % SMAX;
      int const phs = ((q / SMAX) - 1) & 1;
      int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2;
      uint32_t const full = S9MOE_FULL0 + 8 * sts, dst = base + sts * FSTAGE;
      if (!((pf_mask >> s) & 1u)) {
        if (q >= SMAX) {
#ifdef WS_ON
          unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
          mbar_wait(S9MOE_EMPTY0 + 8 * sts, phs);
#ifdef WS_ON
          WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
        }
        if (one) {
#if SWIGLU_W2_TAIL_TMA1
          mbar_expect(full, w2_tail_expect_single<RES>(na, s));
#else
          mbar_expect(full, na * (W_BYTES + H_BYTES));
#endif
          uint32_t const sf_dst = base + OFF_WSF + sts * 2 * SF_CHUNK;
          auto const *wmap = &maps.m[na == 2 ? RES::W2X2 : RES::W2];
#if SWIGLU_W2_TAIL_TMA1
          w2_tail_weight_tma<RES>(maps, wmap, full, dst, ex, ot, p0, s, na);
#else
          tma3(wmap, full, dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
#endif
          tma3(&maps.m[na == 2 ? RES::W2SFX2 : RES::W2SF],
               full, sf_dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
        }
      }
      uint32_t const hsf_dst = base + Smem<RES>::OFF_HSF + sts * 2 * SF_CHUNK;
      if (one) {
        if (na == 2) {
          tma3(&maps.m[RES::HQ_KT], full, dst + W_STAGE,
               0, slot * TW, 2 * s, EVICT_LAST);
        } else {
          tma2(&maps.m[RES::HQ_A8], full, dst + W_STAGE,
               2 * s * 128, slot * TW, EVICT_LAST);
        }
        tma3(&maps.m[na == 2 ? RES::HQ_SF2 : RES::HQ_SF],
             full, hsf_dst, 0, 0, slot * KT2 + 2 * s, EVICT_LAST);
      }
    }
    gq = gq0 + NST;
    if constexpr (WARP_LOAD) {
      __syncwarp();
    }
    return;
  }
#endif
  for (int s = 0; s < NST; s++, gq++) {
    if (PIPE || (s & 1) == LOADER) {
      if (gq >= SMAX) {
#ifdef WS_ON
        unsigned long long const ws_t_ = __ws ? gtime() : 0; // wait-split: a free ring stage
#endif
        mbar_wait(S9MOE_EMPTY0 + 8 * st, ph);
#ifdef WS_ON
        WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
      }
      int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2;
      uint32_t const full = S9MOE_FULL0 + 8 * st, dst = base + st * FSTAGE;
      constexpr int W_BYTES = 8192 + SF_CHUNK;
      constexpr int H_BYTES = TW * 128 + SF_CHUNK;
      // The paired arrivals also prevent completion if either producer is
      // delayed, even when the other's TMA transactions have all landed.
      if (one) {
#if SWIGLU_W2_TAIL_TMA1
        if constexpr (RES::W2TAIL_ON) {
          mbar_expect(full, w2_tail_expect_single<RES>(na, s));
        } else {
          mbar_expect(full, na * ((WEIGHTS ? W_BYTES : 0) + (ACTS ? H_BYTES : 0)));
        }
#else
        mbar_expect(full, na * ((WEIGHTS ? W_BYTES : 0) + (ACTS ? H_BYTES : 0)));
#endif
      }
      if constexpr (WEIGHTS) {
        uint32_t const sf_dst = base + OFF_WSF + st * 2 * SF_CHUNK;
        auto const *wmap = &maps.m[na == 2 ? RES::W2X2 : RES::W2];
        if (one) {
          if constexpr (RES::MEGA_W2_PACK) {
            tma4(wmap, full, dst, 0, ot * 128, 2 * s, ex, EVICT_FIRST);
          } else {
#if SWIGLU_W2_TAIL_TMA1
            w2_tail_weight_tma<RES>(maps, wmap, full, dst, ex, ot, p0, s, na);
#else
            tma3(wmap, full, dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
#endif
          }
          // W2 scales keep the flat piece coordinate with either weight layout.
          tma3(&maps.m[na == 2 ? RES::W2SFX2 : RES::W2SF],
               full, sf_dst, 0, 0, p0 + 2 * s, EVICT_FIRST);
        }
      }
      if constexpr (ACTS) {
        if (slot != chk) {
#ifdef WS_ON
          unsigned long long const ws_t_ = __ws ? gtime() : 0; // wait-split: the slot's rows (h_q) counted
#endif
          cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
#ifdef WS_ON
          WS_SET(0, true, __ws[0] + gtime() - ws_t_)
#endif
          asm volatile("fence.proxy.async.global;" ::: "memory");
          chk = slot;
        }
        uint32_t const hsf_dst = base + Smem<RES>::OFF_HSF + st * 2 * SF_CHUNK;
        if (one) {
          if (na == 2) {
            tma3(&maps.m[RES::HQ_KT], full, dst + W_STAGE,
                 0, slot * TW, 2 * s, EVICT_LAST);
          } else {
            tma2(&maps.m[RES::HQ_A8], full, dst + W_STAGE,
                 2 * s * 128, slot * TW, EVICT_LAST);
          }
          tma3(&maps.m[na == 2 ? RES::HQ_SF2 : RES::HQ_SF],
               full, hsf_dst, 0, 0, slot * KT2 + 2 * s, EVICT_LAST);
        }
      }
    }
    if (++st == SMAX) {
      st = 0;
      ph ^= 1u;
    }
  }
  if constexpr (WARP_LOAD) {
    __syncwarp();
  }
}

// (SWIGLU_W2_PAIR_BOX2) the paired stage's weight and scale TMAs: with the
// macro on, the w2pair / w2pairsf 4-D maps load both tiles' K tile s piece and
// scale chunk with one TMA each into dst+0/dst+16384 and sf_dst+0/+SF_CHUNK;
// off, the original four single-piece/single-chunk TMAs (same bytes, same
// full-barrier expect coverage).
template <class RES>
__device__ __forceinline__ void tma_w2_pair_weights(Maps const &maps,
                                                    uint32_t full,
                                                    uint32_t dst,
                                                    uint32_t sf_dst,
                                                    int ex,
                                                    int ot,
                                                    int s) {
#if SWIGLU_W2_PAIR_BOX2
  if constexpr (!RES::MEGA_W2_PACK && !RES::MEGA_ROUTE &&
                !RES::MEGA_GEMM2_PIPE) {
    int const tile0 = ex * RES::OT2 + ot;
#if SWIGLU_W2_TAIL_TMA1
    if constexpr (RES::W2TAIL_ON) {
      if (s == RES::KT2 - 1) { // W2 residual: derived UINT8 pair box
        tma3(&maps.m[RES::W2TAIL2], full, dst, 0, 0, tile0, EVICT_FIRST);
        tma4(&maps.m[RES::W2PSF], full, sf_dst, 0, 0, s, tile0, EVICT_FIRST);
        return;
      }
    }
#endif
    tma4(&maps.m[RES::W2P], full, dst, 0, 0, s, tile0, EVICT_FIRST);
    tma4(&maps.m[RES::W2PSF], full, sf_dst, 0, 0, s, tile0, EVICT_FIRST);
  } else
#endif
  {
    int const p0 = ex * (RES::OT2 * RES::KT2) + ot * RES::KT2;
#if SWIGLU_W2_TAIL_TMA1
    if constexpr (RES::W2TAIL_ON) {
      if (s == RES::KT2 - 1) { // W2 residual: derived UINT8 pair box
        tma3(&maps.m[RES::W2TAIL2], full, dst, 0, 0,
             ex * RES::OT2 + ot, EVICT_FIRST);
        tma3(&maps.m[RES::W2SF], full, sf_dst, 0, 0, p0 + s, EVICT_FIRST);
        tma3(&maps.m[RES::W2SF], full, sf_dst + SF_CHUNK, 0, 0,
             p0 + RES::KT2 + s, EVICT_FIRST);
        return;
      }
    }
#endif
    tma3(&maps.m[RES::W2], full, dst, 0, 0, p0 + s, EVICT_FIRST);
    tma3(&maps.m[RES::W2], full, dst + 16384, 0, 0, p0 + RES::KT2 + s, EVICT_FIRST);
    tma3(&maps.m[RES::W2SF], full, sf_dst, 0, 0, p0 + s, EVICT_FIRST);
    tma3(&maps.m[RES::W2SF], full, sf_dst + SF_CHUNK, 0, 0, p0 + RES::KT2 + s, EVICT_FIRST);
  }
}

// (w2_pair) Loader for a pair of W2 output tiles (ot, ot + 1) of one expert
// slot over KT2 full ring stages: stage s holds K tile s of both tiles. The two
// weight pieces and their scale chunks are the single-piece maps W2 / W2SF at
// the tiles' own piece indices (pA + s and pA + KT2 + s in the [E][OT2][KT2]
// order) -- or, with SWIGLU_W2_PAIR_BOX2, the two w2pair / w2pairsf 4-D boxes;
// the activation K tile and its h_q scale chunk are loaded once and
// shared by both atoms of the stage. Loader parity keeps the stage split
// ((s & 1) == LOADER); the CHQ prefetch two-phase issue is the unpaired one.
template <class RES, int LOADER, bool WARP_LOAD = false>
__device__ __forceinline__ void load_w2_pair_job(Maps const &maps,
                                                 G const &g,
                                                 uint32_t base,
                                                 int &gq,
                                                 int slot,
                                                 int ex,
                                                 int ot,
                                                 int &chk WS_PARAM) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_full0 = rt.full0, s9_moe_empty0 = rt.empty0;
#endif

  constexpr int KT2 = RES::KT2;
  constexpr int W_BYTES = 8192 + SF_CHUNK, // one tile's weight piece + scale chunk (tx bytes)
                H_BYTES = TW * 128 + SF_CHUNK, // one shared activation K tile + h_q scale chunk
                M_BYTES = 2 * W_BYTES + H_BYTES;
  bool one = true;
  if constexpr (WARP_LOAD) {
    one = issuer_lane<true>();
  }
#if SWIGLU_W2_CHQ_PREFETCH
  {
    int const gq0 = gq;
    unsigned pf_mask = 0;
    // Phase 1: arm each handled stage and issue both tiles' weight/scale TMAs.
    for (int s = 0; s < KT2; s++) {
      if ((s & 1) != LOADER) continue;
      int const q = gq0 + s;
      int const sts = q % SMAX;
      int const phs = ((q / SMAX) - 1) & 1;
      if (s != LOADER) {
        if (q >= SMAX) {
          uint32_t ok;
          asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}"
                       : "=r"(ok) : "r"(S9MOE_EMPTY0 + 8 * sts), "r"(phs) : "memory");
          if (!ok) continue;
        }
      } else if (q >= SMAX) {
#ifdef WS_ON
        unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
        mbar_wait(S9MOE_EMPTY0 + 8 * sts, phs);
#ifdef WS_ON
        WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
      }
      uint32_t const full = S9MOE_FULL0 + 8 * sts, dst = base + sts * FSTAGE;
      if (one) {
#if SWIGLU_W2_TAIL_TMA1
        mbar_expect(full, w2_tail_expect_pair<RES>(s));
#else
        mbar_expect(full, M_BYTES);
#endif
        uint32_t const sf_dst = base + OFF_WSF + sts * 2 * SF_CHUNK;
        tma_w2_pair_weights<RES>(maps, full, dst, sf_dst, ex, ot, s);
      }
      pf_mask |= 1u << s;
    }
    if (slot != chk) {
#ifdef WS_ON
      unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
      cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
#ifdef WS_ON
      WS_SET(0, true, __ws[0] + gtime() - ws_t_)
#endif
      asm volatile("fence.proxy.async.global;" ::: "memory");
      chk = slot;
    }
    // Phase 2: shared activation + h_q scale TMAs after the dependency wait;
    // a stage skipped in phase 1 does its blocking empty wait and weight issue
    // here first.
    for (int s = 0; s < KT2; s++) {
      if ((s & 1) != LOADER) continue;
      int const q = gq0 + s;
      int const sts = q % SMAX;
      int const phs = ((q / SMAX) - 1) & 1;
      uint32_t const full = S9MOE_FULL0 + 8 * sts, dst = base + sts * FSTAGE;
      if (!((pf_mask >> s) & 1u)) {
        if (q >= SMAX) {
#ifdef WS_ON
          unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
          mbar_wait(S9MOE_EMPTY0 + 8 * sts, phs);
#ifdef WS_ON
          WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
        }
        if (one) {
#if SWIGLU_W2_TAIL_TMA1
          mbar_expect(full, w2_tail_expect_pair<RES>(s));
#else
          mbar_expect(full, M_BYTES);
#endif
          uint32_t const sf_dst = base + OFF_WSF + sts * 2 * SF_CHUNK;
          tma_w2_pair_weights<RES>(maps, full, dst, sf_dst, ex, ot, s);
        }
      }
      uint32_t const hsf_dst = base + Smem<RES>::OFF_HSF + sts * 2 * SF_CHUNK;
      if (one) {
        tma2(&maps.m[RES::HQ_A8], full, dst + W_STAGE, s * 128, slot * TW, EVICT_LAST);
        tma3(&maps.m[RES::HQ_SF], full, hsf_dst, 0, 0, slot * KT2 + s, EVICT_LAST);
      }
    }
    gq = gq0 + KT2;
    if constexpr (WARP_LOAD) {
      __syncwarp();
    }
    return;
  }
#else
  for (int s = 0; s < KT2; s++, gq++) {
    if ((s & 1) != LOADER) continue;
    int const st = gq % SMAX;
    if (gq >= SMAX) {
#ifdef WS_ON
      unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
      mbar_wait(S9MOE_EMPTY0 + 8 * st, ((gq / SMAX) - 1) & 1);
#ifdef WS_ON
      WS_SET(1, true, __ws[1] + gtime() - ws_t_)
#endif
    }
    uint32_t const full = S9MOE_FULL0 + 8 * st, dst = base + st * FSTAGE;
    if (one) {
#if SWIGLU_W2_TAIL_TMA1
      mbar_expect(full, w2_tail_expect_pair<RES>(s));
#else
      mbar_expect(full, M_BYTES);
#endif
      uint32_t const sf_dst = base + OFF_WSF + st * 2 * SF_CHUNK;
      tma_w2_pair_weights<RES>(maps, full, dst, sf_dst, ex, ot, s);
    }
    if (slot != chk) {
#ifdef WS_ON
      unsigned long long const ws_t_ = __ws ? gtime() : 0;
#endif
      cnt_wait(g.cnt + RES::CHQ + slot, RES::MT13);
#ifdef WS_ON
      WS_SET(0, true, __ws[0] + gtime() - ws_t_)
#endif
      asm volatile("fence.proxy.async.global;" ::: "memory");
      chk = slot;
    }
    uint32_t const hsf_dst = base + Smem<RES>::OFF_HSF + st * 2 * SF_CHUNK;
    if (one) {
      tma2(&maps.m[RES::HQ_A8], full, dst + W_STAGE, s * 128, slot * TW, EVICT_LAST);
      tma3(&maps.m[RES::HQ_SF], full, hsf_dst, 0, 0, slot * KT2 + s, EVICT_LAST);
    }
  }
#endif
  if constexpr (WARP_LOAD) {
    __syncwarp();
  }
}

// Legacy W2 splits even/odd stages across the two accumulators. FlashInfer
// W2 follows Mega's K order in one accumulator; issuer 1 only acknowledges
// each full stage and the completed tile, preserving the ring's arrive counts.
// In both paths, copy h_q scales to TMEM alongside W2 scales.
template <class RES>
__device__ __forceinline__ void
    issue_w2_job(uint32_t base, uint32_t tb, int iss, int &g, int a
#if SWIGLU_W2_SCALE_ONCE
                ,
                bool first_tile
#endif
                WS_PARAM) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_full0 = rt.full0, s9_moe_empty0 = rt.empty0;
  uint32_t const s9_moe_afull0 = rt.acc_full0;
#endif

  constexpr int KT2 = RES::KT2, NST = RES::NST2;
#if SWIGLU_W2_SCALE_ONCE
  static_assert(TW == 8 && !RES::MEGA_W2_PACK && !RES::MEGA_GEMM2_PIPE,
                "swiglu_moe_experts: SWIGLU_W2_SCALE_ONCE is written for the plain two-issuer second stage");
  uint32_t const TM_HQE = 384u + 32u * (uint32_t)iss; // this issuer's per-entry input-scale slots
  static_assert(384u + 32u + 4 * KT2 <= 512u && TM_HQ + 4 * 2 * SMAX <= 384u,
                "swiglu_moe_experts: the per-entry input scales lie past the per-stage ones, inside tensor memory");
#endif
  uint32_t const acc =
      tb + TW * a + (RES::MEGA_W2_PACK ? 0 : ACC_STAGES * TW * iss);
  bool first = true;
#if SWIGLU_W2_SCALE_ONCE
  bool const one_tile = issuer_lane<true>(); // (second-stage scales once) the elected lane, once a tile
#endif
  for (int s = 0; s < NST; s++, g++) {
    bool const mine = RES::MEGA_W2_PACK ? iss == 0 : (s & 1) == iss;
    int const st = g % SMAX;
#ifdef WS_ON
    unsigned long long const ws_tf_ = __ws ? gtime() : 0; // wait-split: a second-stage ring stage landing
#endif
    mbar_wait(S9MOE_FULL0 + 8 * st, (g / SMAX) & 1);
#ifdef WS_ON
    WS_SET(10, true, __ws[10] + gtime() - ws_tf_) // wait-split: issuer 0's sum of waits for a stage to land
#endif
    fence_after();
#if SWIGLU_W2_SCALE_ONCE
    bool const one = one_tile;
    int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2;
    if (first_tile) { // (second-stage scales once) this stage's input-scale chunks -> the per-entry slots
      for (int at = 0; at < na; at++) {
        if (one) {
          cp_sf(tb + TM_HQE + 4 * (2 * s + at),
                base + Smem<RES>::OFF_HSF + (st * 2 + at) * SF_CHUNK);
        }
      }
    }
#else
    bool const one = issuer_lane<true>();
#endif
    if (!mine) {
#if SWIGLU_W2_SCALE_ONCE
      if (first_tile) {
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // the copies have left the stage's shared memory
      }
#endif
      if (one) {
        mbar_arrive(S9MOE_EMPTY0 + 8 * st);
      }
      continue;
    }
#if !SWIGLU_W2_SCALE_ONCE
    int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2;
#endif
    for (int at = 0; at < na; at++) {
      uint32_t const sfa = tb + TM_W13_SF + 4 * (st * 2 + at),
#if SWIGLU_W2_SCALE_ONCE
                     sfb = tb + TM_HQE + 4 * (2 * s + at); // (second-stage scales once) the per-entry slot
#else
                     sfb = tb + TM_HQ + 4 * (st * 2 + at);
#endif
      if (one) {
        cp_sf(sfa, base + OFF_WSF + (st * 2 + at) * SF_CHUNK);
#if !SWIGLU_W2_SCALE_ONCE
        cp_sf(sfb, base + Smem<RES>::OFF_HSF + (st * 2 + at) * SF_CHUNK);
#endif
      }
      // SM103 GEMM2's A is MXFP4 W2; B is the MXFP8 intermediate.
      // The TMA atom has a 16 KiB expanded A stride and, for N8, a 1 KiB B
      // stride. The four successive K32 ops use descriptor offsets 0,2,4,6.
      uint64_t const dw = mkdesc(base + st * FSTAGE + at * 16384);
      uint64_t const db =
          mkdesc(base + st * FSTAGE + W_STAGE + at * (TW * 128));
      if (one) {
        mma_mx(acc, dw, db, idesc_mx(0), first ? 0u : 1u, sfa, sfb);
        mma_mx(acc, dw + 2, db + 2, idesc_mx(1), 1u, sfa, sfb);
        mma_mx(acc, dw + 4, db + 4, idesc_mx(2), 1u, sfa, sfb);
        mma_mx(acc, dw + 6, db + 6, idesc_mx(3), 1u, sfa, sfb);
      }
      first = false;
    }
    if (one) {
      tc_commit(S9MOE_EMPTY0 + 8 * st);
    }
  }
  if (issuer_lane<true>()) {
    if (RES::MEGA_W2_PACK && iss != 0) mbar_arrive(S9MOE_AFULL0 + 8 * a);
    else tc_commit(S9MOE_AFULL0 + 8 * a);
  }
}

// (w2_pair) Issuer for a paired W2 job: KT2 stages, stage s = K tile s of both
// output tiles (atom 0 = tile A, atom 1 = tile B); both atoms share the stage's
// activation K tile (db at +W_STAGE) and its h_q scale chunk. Stage ownership
// is the unpaired one (K tiles 2q, 2q+1 -> issuer q&1); the two tiles accumulate
// into their own ticks aA and aB and each tile's K order, per-atom K32 order and
// scale ids are unchanged. Both issuers commit acc_full for both ticks.
template <class RES>
__device__ __forceinline__ void issue_w2_pair_job(uint32_t base, uint32_t tb,
                                                  int iss, int &g, int aA, int aB
#if SWIGLU_W2_SCALE_ONCE
                                                  ,
                                                  bool first_pair
#endif
                                                  WS_PARAM) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_full0 = rt.full0, s9_moe_empty0 = rt.empty0;
  uint32_t const s9_moe_afull0 = rt.acc_full0;
#endif

  constexpr int KT2 = RES::KT2;
#if SWIGLU_W2_SCALE_ONCE
  static_assert(TW == 8 && !RES::MEGA_W2_PACK && !RES::MEGA_GEMM2_PIPE,
                "swiglu_moe_experts: SWIGLU_W2_SCALE_ONCE is written for the plain two-issuer second stage");
  uint32_t const TM_HQE = 384u + 32u * (uint32_t)iss; // this issuer's per-entry input-scale slots
  static_assert(384u + 32u + 4 * KT2 <= 512u && TM_HQ + 4 * 2 * SMAX <= 384u,
                "swiglu_moe_experts: the per-entry input scales lie past the per-stage ones, inside tensor memory");
#endif
  uint32_t const accA = tb + TW * aA + ACC_STAGES * TW * iss,
                 accB = tb + TW * aB + ACC_STAGES * TW * iss;
  bool first[2] = {true, true}; // first K32 MMA of this issuer for tile A / tile B
#if SWIGLU_W2_SCALE_ONCE
  bool const one_tile = issuer_lane<true>();
#endif
  for (int s = 0; s < KT2; s++, g++) {
    bool const mine = ((s >> 1) & 1) == iss; // as unpaired: stage s/2 belongs to issuer (s/2)&1
    int const st = g % SMAX;
#ifdef WS_ON
    unsigned long long const ws_tf_ = __ws ? gtime() : 0;
#endif
    mbar_wait(S9MOE_FULL0 + 8 * st, (g / SMAX) & 1);
#ifdef WS_ON
    WS_SET(10, true, __ws[10] + gtime() - ws_tf_)
#endif
    fence_after();
#if SWIGLU_W2_SCALE_ONCE
    bool const one = one_tile;
    if (first_pair) { // one shared input-scale chunk per stage (K tile s)
      if (one) {
        cp_sf(tb + TM_HQE + 4 * s,
              base + Smem<RES>::OFF_HSF + (st * 2) * SF_CHUNK);
      }
    }
#else
    bool const one = issuer_lane<true>();
#endif
    if (!mine) {
#if SWIGLU_W2_SCALE_ONCE
      if (first_pair) {
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // the copy has left the stage's shared memory
      }
#endif
      if (one) {
        mbar_arrive(S9MOE_EMPTY0 + 8 * st);
      }
      continue;
    }
    uint32_t const sfb =
#if SWIGLU_W2_SCALE_ONCE
        tb + TM_HQE + 4 * s;
#else
        tb + TM_HQ + 4 * (st * 2);
#endif
#if !SWIGLU_W2_SCALE_ONCE
    if (one) {
      cp_sf(sfb, base + Smem<RES>::OFF_HSF + (st * 2) * SF_CHUNK);
    }
#endif
    uint64_t const db = mkdesc(base + st * FSTAGE + W_STAGE);
#pragma unroll
    for (int at = 0; at < 2; at++) { // at 0: tile A, at 1: tile B
      uint32_t const sfa = tb + TM_W13_SF + 4 * (st * 2 + at);
      if (one) {
        cp_sf(sfa, base + OFF_WSF + (st * 2 + at) * SF_CHUNK);
      }
      uint64_t const dw = mkdesc(base + st * FSTAGE + at * 16384);
      uint32_t const acc = at == 0 ? accA : accB;
      if (one) {
        mma_mx(acc, dw, db, idesc_mx(0), first[at] ? 0u : 1u, sfa, sfb);
        mma_mx(acc, dw + 2, db + 2, idesc_mx(1), 1u, sfa, sfb);
        mma_mx(acc, dw + 4, db + 4, idesc_mx(2), 1u, sfa, sfb);
        mma_mx(acc, dw + 6, db + 6, idesc_mx(3), 1u, sfa, sfb);
      }
      first[at] = false;
    }
    if (one) {
      tc_commit(S9MOE_EMPTY0 + 8 * st);
    }
  }
  if (issuer_lane<true>()) {
    tc_commit(S9MOE_AFULL0 + 8 * aA);
    tc_commit(S9MOE_AFULL0 + 8 * aB);
  }
}

// Mega GEMM1 uses a single ordered accumulator (gemm1.cu's MMA warp).
// Mirage's paired loaders still fill the shared ring; warp 6 witnesses each
// full phase, so the existing two-arrival stage-reuse handshake is retained.
template <class RES>
__device__ __forceinline__ void issue_w13_ordered(
    uint32_t base, uint32_t tb, int iss, int &g, int a STAGE_STAMP_PARAM) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_full0 = rt.full0, s9_moe_empty0 = rt.empty0;
  uint32_t const s9_moe_afull0 = rt.acc_full0;
#endif

  uint32_t const acc = tb + TW * a;
  for (int s = 0; s < (RES::KT_LAT + 1) / 2; ++s, ++g) {
    int const st = g % SMAX;
    mbar_wait(S9MOE_FULL0 + 8 * st, (g / SMAX) & 1);
    fence_after();
    STAGE_STAMP(s == 0)
    if (issuer_lane<true>()) {
      if (iss != 0) {
        mbar_arrive(S9MOE_EMPTY0 + 8 * st);
      } else {
        int const na = min(2, RES::KT_LAT - 2 * s);
        for (int at = 0; at < na; ++at) {
          uint32_t const sfa = tb + TM_W13_SF + 4 * (st * 2 + at),
                         sfb = tb + TM_ZQ + 4 * (2 * s + at);
          cp_sf(sfa, base + OFF_WSF + (st * 2 + at) * SF_CHUNK);
          uint64_t const dw = mkdesc(base + st * FSTAGE + at * 16384),
                         db = mkdesc(base + st * FSTAGE + W_STAGE + at * (TW * 128));
          mma_mx(acc, dw, db, idesc_mx(0), (s | at) != 0, sfa, sfb);
          mma_mx(acc, dw + 2, db + 2, idesc_mx(1), 1u, sfa, sfb);
          mma_mx(acc, dw + 4, db + 4, idesc_mx(2), 1u, sfa, sfb);
          mma_mx(acc, dw + 6, db + 6, idesc_mx(3), 1u, sfa, sfb);
        }
        tc_commit(S9MOE_EMPTY0 + 8 * st);
      }
    }
  }
  if (issuer_lane<true>()) {
    if (iss == 0) tc_commit(S9MOE_AFULL0 + 8 * a);
    else mbar_arrive(S9MOE_AFULL0 + 8 * a);
  }
}

__device__ __forceinline__ int drain_ordered(uint32_t tb, int a,
                                              int parity, float *v) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_afull0 = rt.acc_full0, s9_moe_aempty0 = rt.acc_empty0;
#endif

  int const group = (threadIdx.x >> 5) & 3;
  mbar_wait(S9MOE_AFULL0 + 8 * a, parity);
  fence_after();
  tmem_ld_cols_nw<TW>(tb + TW * a + ((uint32_t)(group * 32) << 16), v);
  tmem_keep_cols<TW>(v);
  fence_before();
  mbar_arrive(S9MOE_AEMPTY0 + 8 * a);
  return group * 32 + (threadIdx.x & 31);
}

// The 32x32b TMEM drain returns physical M rows; invert FlashInfer's
// 32-row shuffle (epilogue tile M=128) before a logical output store.
__device__ __forceinline__ int w2_logical_row(int physical) {
  return (physical & ~31) + ((physical & 7) << 2) + ((physical & 31) >> 3);
}

// W13 adds the [up,gate] interleave within each 128-row tile.
__device__ __forceinline__ int w13_logical_row(int physical) {
  int const interleaved = w2_logical_row(physical);
  return (interleaved >> 1) + ((interleaved & 1) ? 0 : 64);
}

#if SWIGLU_FRONT_WARP
// (native_expert_front2, SWIGLU_FRONT_WARP) the polling of every pair and the building of the whole routing
// record by ONE warp, without a CTA barrier: what table_poll + build_table leave behind (the slots = the experts
// with tokens in ascending id in eid(), their entry counts and starts, each pair's token, weight and k inside its
// slot's entry range, s_ints[1] = the number of slots), for NPAIR <= 64. Lane l polls pair l and, when NPAIR > 32,
// pair l + 32 as well (both loads in flight in every round). cnt_e() must be zeroed (the task's zeroing); the
// caller's barrier publishes the record to the CTA. The order of a slot's entries is arbitrary here as it is in
// build_table (its shared atomics): every entry writes a row of its own.
template <class RES>
__device__ __forceinline__ void poll_record_warp(unsigned long long const *pairs) {
  constexpr int NPAIR = RES::NPAIR, K = RES::K, PP = (NPAIR + 31) / 32, NW = RES::NE / 32;
  static_assert(NPAIR <= 64 && NW <= 32,
                "swiglu_moe_experts: poll_record_warp takes at most 64 pairs and 1024 experts");
  int const lane = threadIdx.x & 31;
  int *const cntE_s = RES::cnt_e(), *const eid_s = RES::eid(), *const ntok_s = RES::ntok(),
         *const tok_s = RES::tok(), *const start_s = RES::start(), *const fill_s = RES::fill();
  float *const w_s = RES::wt();
  unsigned char *const kk_s = RES::kk();
  // 0. the pairs: this lane's expert ids and weights, in registers
  int ex[PP];
  float w[PP];
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    ex[j] = 0;
    w[j] = 0.f;
  }
  bool ok = false;
  while (!ok) {
    ok = true;
#pragma unroll
    for (int j = 0; j < PP; ++j) {
      int const i = lane + 32 * j;
      if (i < NPAIR) {
        unsigned long long v;
        asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(pairs + i)
                     : "memory");
        if (v == ~0ull) {
          ok = false;
        } else { // a pair is published once: a later round reads the same value
          ex[j] = (int)(v >> 32);
          w[j] = __uint_as_float((uint32_t)v);
        }
      }
    }
  }
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  // Main top-k must contain distinct expert IDs per token: duplicate routes
  // would alias h_q token rows (and invalidate the unique-writer contract).
#pragma unroll
  for (int q = 0; q < PP; ++q) {
    int const mine = lane + 32 * q;
    int const prev_stripe = __shfl_sync(~0u, ex[q > 0 ? q - 1 : 0], 31);
    int const prev_lane = __shfl_up_sync(~0u, ex[q], 1);
    int const prev_id = lane == 0 ? prev_stripe : prev_lane;
    // topk_route's ABI is strictly ascending expert IDs within each token.
    if (mine < NPAIR && mine % K != 0 && ex[q] <= prev_id)
      asm volatile("trap;");
  }
#endif
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    if (lane + 32 * j < NPAIR) {
      cntE_s[ex[j]] = 1; // the expert has a token
    }
  }
  __syncwarp();
  // 1. the slots: the flags of word i as a ballot mi (bit e: expert 32 i + e has a token; the same in every
  //    lane), of which lane i keeps its own word's mask mw and the number bc of the slots in the words before
  //    it (a warp scan); one lane a word then lists its experts, ascending, in their slots. Scalars only:
  //    an array indexed at run time would go to local memory
  unsigned int mw = 0u;
#pragma unroll
  for (int i = 0; i < NW; ++i) {
    unsigned int const mi = __ballot_sync(0xffffffffu, cntE_s[lane + 32 * i] > 0);
    if (i == lane) {
      mw = mi;
    }
  }
  int incw = __popc(mw);
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int const u = __shfl_up_sync(0xffffffffu, incw, o);
    if (lane >= o) {
      incw += u;
    }
  }
  int const bc = incw - __popc(mw); // the slots in the words before this lane's
  int const n_live = __shfl_sync(0xffffffffu, incw, NW - 1);
  if (lane == 0) {
    s_ints[1] = n_live;
  }
  if (lane < NW) {
    unsigned int mm = mw;
    while (mm) {
      int const b = __ffs(mm) - 1;
      mm &= mm - 1u;
      eid_s[bc + __popc(mw & ((1u << b) - 1u))] = 32 * lane + b;
    }
  }
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    if (lane + 32 * j < n_live) {
      ntok_s[lane + 32 * j] = 0;
    }
  }
  // 2. each pair's slot: the number of the experts below it, from its word's lane
  //    (the shuffles are the whole warp's: every lane executes them, also where it holds no such pair)
  int slot[PP];
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    int const wdn = ex[j] >> 5; // 0 where the lane holds no j-th pair
    int const sbc = __shfl_sync(0xffffffffu, bc, wdn);
    unsigned int const smw = __shfl_sync(0xffffffffu, mw, wdn);
    slot[j] = lane + 32 * j < NPAIR
                 ? sbc + __popc(smw & ((1u << (ex[j] & 31)) - 1u))
                 : -1;
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    if (slot[j] >= 0) {
      atomicAdd(&ntok_s[slot[j]], 1);
    }
  }
  __syncwarp();
  // 3. The slot counts are in consecutive 32-slot stripes. Scan each stripe separately,
  // then carry its total to the next stripe; scanning the sum of the lane's two stripes
  // would interleave slots 0 and 32 instead of preserving ascending slot order.
  int nt[PP];
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    nt[j] = lane + 32 * j < n_live ? ntok_s[lane + 32 * j] : 0;
  }
  int carry = 0;
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    int inc = nt[j];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int const u = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += u;
    }
    if (lane + 32 * j < n_live) {
      start_s[lane + 32 * j] = carry + inc - nt[j];
      fill_s[lane + 32 * j] = 0;
    }
    carry += __shfl_sync(0xffffffffu, inc, 31);
  }
  __syncwarp();
  // 4. each pair into its slot's entry range (a shared atomic places it, as build_table's does)
#pragma unroll
  for (int j = 0; j < PP; ++j) {
    if (slot[j] >= 0) {
      int const i = lane + 32 * j, pos = start_s[slot[j]] + atomicAdd(&fill_s[slot[j]], 1);
      tok_s[pos] = i / K;
      w_s[pos] = w[j];
      kk_s[pos] = (unsigned char)(i % K);
    }
  }
  __syncwarp();
}
#endif // SWIGLU_FRONT_WARP

#if SWIGLU_W_L2_PREFETCH
// (expert L2 prefetch) one weight box of a tensor map into L2: no destination, no barrier, no completion
__device__ __forceinline__ void tma_prefetch3(void const *d, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global [%0, {%1, %2, %3}];"
               :: "l"((uint64_t)d), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// the weights and scale chunks of a W13 item's stages s >= SMAX (the loaders arm the first SMAX stages of an item at
// once): load_job's maps and coordinates for a kind 1 job (runtime.cuh). One stage a thread.
template <class RES>
__device__ __forceinline__ void prefetch_w13_weights(Maps const &maps, int ex, int mt) {
  constexpr int KT_LAT = RES::KT_LAT;
  int const tile0 = ex * (RES::MT13 * KT_LAT) + mt * KT_LAT;
  for (int s = threadIdx.x - 64; s < (KT_LAT + 1) / 2; s += 128) {
    if (s < SMAX) {
      continue;
    }
    int const na = min(2, KT_LAT - 2 * s);
#if SWIGLU_W13_MT4_TMA1
    if constexpr (RES::MT4_TMA1) {
      if (mt == RES::MT13 - 1) {
        tma_prefetch3(&maps.m[RES::W13T4], 0, 0, 2 * tile0 + 4 * s);
        tma_prefetch3(&maps.m[na == 2 ? RES::W13SFX2 : RES::W13SF], 0, 0, tile0 + 2 * s);
        continue;
      }
    }
#endif
    tma_prefetch3(&maps.m[na == 2 ? RES::W13X2 : RES::W13], 0, 0, tile0 + 2 * s);
    tma_prefetch3(&maps.m[na == 2 ? RES::W13SFX2 : RES::W13SF], 0, 0, tile0 + 2 * s);
  }
}

// the weights and scale chunks of a W2 entry's stages from its second tile on (the two loaders arm the first tile's
// stages at once, before the entry waits for its rows): load_w2_job's maps and coordinates. One stage a thread.
template <class RES>
__device__ __forceinline__ void prefetch_w2_weights(Maps const &maps, int ex, int ot0, int nt) {
  constexpr int KT2 = RES::KT2, NST = RES::NST2;
  for (int g = threadIdx.x - 64; g < nt * NST; g += 128) {
    int const i = g / NST, s = g % NST;
    if (i == 0) {
      continue;
    }
    int const na = (KT2 - 2 * s < 2) ? KT2 - 2 * s : 2, ot = ot0 + i;
    int const p0 = ex * (RES::OT2 * KT2) + ot * KT2;
#if SWIGLU_W2_TAIL_TMA1
    if constexpr (RES::W2TAIL_ON) {
      if (na == 1 && 2 * s == KT2 - 1) {
        tma_prefetch3(&maps.m[RES::W2TAIL], 0, 0, ex * RES::OT2 + ot);
      } else {
        tma_prefetch3(&maps.m[na == 2 ? RES::W2X2 : RES::W2], 0, 0, p0 + 2 * s);
      }
    } else
#endif
    if constexpr (RES::MEGA_W2_PACK) {
      asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global [%0, {%1, %2, %3, %4}];"
                   :: "l"((uint64_t)&maps.m[na == 2 ? RES::W2X2 : RES::W2]), "r"(0), "r"(ot * 128),
                      "r"(2 * s), "r"(ex) : "memory");
    } else {
      tma_prefetch3(&maps.m[na == 2 ? RES::W2X2 : RES::W2], 0, 0, p0 + 2 * s);
    }
    tma_prefetch3(&maps.m[na == 2 ? RES::W2SFX2 : RES::W2SF], 0, 0, p0 + 2 * s);
  }
}
#endif // SWIGLU_W_L2_PREFETCH

// all 8 warps of the SM, until the queue is empty (moe_experts.cuh
// run_expert_dynamic's roles: warp 0 lane 0 takes the entries and arms the
// even stages, warp 7 the odd ones, warps 1 and 6 issue, warps 2..5 drain).
// gl / gi0 / gi1: ring stage counters of the loaders / issuers; wt:
// accumulator tiles so far
template <class RES
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
          , int READY_SLOT
#endif
          >
__device__ __forceinline__ void run_dynamic(G const &g,
                                            Maps const &maps,
                                            float *racc,
                                            uint32_t base,
                                            uint32_t tb,
                                            int &gl,
                                            int &gi0,
                                            int &gi1,
                                            int &wt STAGE_STAMP_PARAM,
                                            int *out_lo = nullptr,
                                            int *out_hi = nullptr,
                                            int *out_f = nullptr,
                                            unsigned long long *w13mk = nullptr WS_PARAM) {
  constexpr int KT_LAT = RES::KT_LAT, MT13 = RES::MT13, OT2 = RES::OT2,
                K = RES::K, LAT = RES::LAT, IRP = RES::IRP, KT2 = RES::KT2;
  // (w2_pair) bulk W2 claims of an even tile count pair consecutive output
  // tiles per KT2 full ring stages; single-tile claims keep the unpaired path.
  constexpr bool W2_PAIR = SWIGLU_W2_PAIR_ON != 0 && !RES::MEGA_ROUTE &&
                           !RES::MEGA_W2_PACK && !RES::MEGA_GEMM2_PIPE;
  int *const eid_s = RES::eid(), *const ntok_s = RES::ntok(),
             *const tok_s = RES::tok(), *const start_s = RES::start();
  float *const w_s = RES::wt();
  unsigned char *const kk_s = RES::kk();
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // the queue (moe_experts.cuh): W13 items, then W2 tiles n2 = slots x OT2 in
  // 2-tile entries, the last t1 = min(the tiles after the first ~4/5 of the
  // slots, NSM) in 1-tile entries
  int const n_live = s_ints[1], n13 = n_live * MT13, n2 = n_live * OT2;
#if SWIGLU_W2_TAIL_SPLIT
  static_assert(!RES::MEGA_ROUTE, "SWIGLU_W2_TAIL_SPLIT: legacy route only");
  constexpr int TT = SWIGLU_W2_TAIL_TILES;
  constexpr int TSL = SWIGLU_W2_TAIL_SLOTS;
  constexpr int CB = STATIC_SWIGLU_COARSE;
  static_assert(TT >= 1 && TT <= 2 && (OT2 % TT) == 0, "SWIGLU_W2_TAIL_TILES must divide OT2 and be 1 or 2");
  static_assert((OT2 % CB) == 0, "SWIGLU_W2_TAIL_SPLIT needs COARSE dividing OT2");
  int const tail_slots = n_live < TSL ? n_live : TSL;
  int const bulk_slots = n_live - tail_slots;
  int const tail_per_slot = OT2 / TT;
  int const bulk_entries = bulk_slots * (OT2 / CB);
  int const tail_entries = tail_slots * tail_per_slot;
  int const nfull = n2, n2e = bulk_entries + tail_entries, off1 = n2, t1 = 0;
#elif defined(STATIC_SWIGLU_FINE) && STATIC_SWIGLU_FINE
  // (DSV41) Every W2 entry carries ONE output tile: the tail's scheduling
  // quantum drops from 2 tiles (~2 x 19 us) to 1 (~19 us). The set of tiles
  // and their per-slot order are unchanged, so the result is bit-identical;
  // only how the queue cuts the claim decides which SM takes which tile.
  int const n4 = 0, t1 = n2, off1 = 0, n2e = 0;
#elif defined(STATIC_SWIGLU_COARSE) && STATIC_SWIGLU_COARSE > 2
  // (DSV41) Fewer, fatter claims: B42 showed 2-tile entries beat 1-tile by
  // 40 us, so one claim's barrier round trip is expensive. Same tiles, same
  // per-slot order -> bit-identical; only the queue's granularity changes.
  constexpr int CB = STATIC_SWIGLU_COARSE;
  int const nfull = (n2 / CB) * CB, n2e = nfull / CB, off1 = nfull,
            t1 = n2 - nfull;
#else
  int const n4 = ((n2 * 4 / 5) / OT2) * OT2,
            t1 = (n2 - n4 < NSM) ? n2 - n4 : NSM, off1 = n2 - t1,
            n2e = (off1 + 1) / 2;
#endif
  int const nentries = n13 + n2e + t1;
#if defined(STATIC_SWIGLU_DEBUG) && STATIC_SWIGLU_DEBUG
  if (threadIdx.x == 0 && blockIdx.x == 0)
    printf("[swiglu] sm=%d LAT=%d OT2=%d MT13=%d IRP=%d n_live=%d n13=%d n2=%d "
           "nentries=%d\n", (int)blockIdx.x, LAT, OT2, MT13, IRP, n_live, n13,
           n2, nentries);
#endif
  // (blockIdx dispatch, as Mega's n_tile = blockIdx.y) this CTA's share of the plan's entry order: the contiguous
  // block [k * E / N, (k + 1) * E / N). Disjoint and complete over the grid, the same in every launch, and read off the
  // CTA's own index -- nothing is claimed, so two runs of the layer dispatch identically and no CTA can take another's
  // tile. The h_q handshake between W13 and W2 does not depend on who runs which tile, so the result is unchanged.
#if SWIGLU_CTA_CAP > 0
  // (13.ar.180) the CTAs past the cap serve nothing -- the same blocks, redistributed over fewer servers
  int const ncta = (int)gridDim.x < SWIGLU_CTA_CAP ? (int)gridDim.x : SWIGLU_CTA_CAP;
#else
  int const ncta = (int)gridDim.x;
#endif
  // (13.ar.180) a CTA past SWIGLU_CTA_CAP gets an empty block (idx_lo == idx_hi == nentries), which the issuer's take()
  // already turns into QE_END, so it publishes one END entry and returns without serving anything
  // (13.ar.183) DIAGNOSTIC-ONLY arm, default off: 13.ar.181/182 measured a stair-step in this task's `mma` by SM block
  // that is invariant to the weights' base address (SM 96-111 p50 13792 against SM 128-143 p50 2208, with pads of
  // 0/32/64 MiB all unchanged), so the slow blocks are the SMs rather than the bytes they read. If that holds, giving
  // the slow blocks NO entries should lower the node's tail while every entry keeps its exact work: the plan order is
  // unchanged, only which SM serves which entry changes. Ranks are compacted over the serving CTAs, so the partition
  // stays the contiguous split it was, and SWIGLU_CTA_CAP applies on top of it.
  int const nskip = SWIGLU_SKIP_HI > SWIGLU_SKIP_LO ? SWIGLU_SKIP_HI - SWIGLU_SKIP_LO : 0;
  int const skip = (nskip > 0 && blockIdx.x >= SWIGLU_SKIP_LO && blockIdx.x < SWIGLU_SKIP_HI) ? 1 : 0;
  int const rank = (int)blockIdx.x
                   - (blockIdx.x <= SWIGLU_SKIP_LO ? 0
                                                   : (blockIdx.x < SWIGLU_SKIP_HI ? (int)(blockIdx.x - SWIGLU_SKIP_LO) : nskip));
  int const nsrv = (int)gridDim.x - nskip;
  int const ncta_s = nsrv < SWIGLU_CTA_CAP || SWIGLU_CTA_CAP == 0 ? nsrv : SWIGLU_CTA_CAP;
  int const served = !skip && rank < ncta_s;
  int const idx_lo = served ? (int)((long long)rank * nentries / ncta_s) : nentries;
  int const idx_hi = served ? (int)((long long)(rank + 1) * nentries / ncta_s) : nentries;
#if SWIGLU_EXPERT_TWO_RANGE
  // (native_expert_tail) the second range: the plan's W2 entries [n13, nentries), n_w2 of them, cut evenly over the
  // ncta_s serving CTAs in the plan's order. The bounds rank * n_w2 / ncta_s are non-decreasing in rank and the last
  // is n_w2, so the ranges are disjoint and cover every W2 entry exactly once, whatever n_w2 is against the grid.
  int const n_w2 = nentries - n13;
  int const idx2_lo = served ? n13 + (int)((long long)rank * n_w2 / ncta_s) : nentries;
  int const idx2_hi = served ? n13 + (int)((long long)(rank + 1) * n_w2 / ncta_s) : nentries;
#endif

  // (13.ar.185) hand the block and its first entry's family back to the task, which prints them next to the phases.
#if SWIGLU_STAGE2_TICKET
  // (stage2_ticket) both stages are claimed, or served in the first stage's static block, at run time; the block handed
  // back is the plan's second-stage span, which every serving CTA draws from
  if (threadIdx.x == 0) {
    if (out_lo) *out_lo = served ? n13 : nentries;
    if (out_hi) *out_hi = nentries;
    if (out_f) *out_f = served && n13 < nentries ? 1 : -1;
  }
#elif SWIGLU_STAGE1_SPREAD
  // (stage1_spread) this CTA's first-stage items are claimed at run time (take, below), so the block handed back is
  // its second-stage range; a first-stage item the CTA claims is served before it
  if (threadIdx.x == 0) {
    if (out_lo) *out_lo = idx2_lo;
    if (out_hi) *out_hi = idx2_hi;
    if (out_f) *out_f = idx2_lo >= idx2_hi ? -1 : 1;
  }
#else
  if (threadIdx.x == 0) {
    if (out_lo) *out_lo = idx_lo;
    if (out_hi) *out_hi = idx_hi;
    if (out_f) *out_f = idx_lo >= idx_hi ? -1 : (idx_lo < n13 ? 0 : (idx_lo < n13 + n2e ? 1 : 2));
  }
#endif
#if SWIGLU_DEBUG_ENTRIES
  if (threadIdx.x == 0) {
#if SWIGLU_STAGE1_SPREAD
    int w13 = -1, w2 = 0; // the first-stage items are claimed at run time: not countable here
#else
    int w13 = 0, w2 = 0;
    for (int i = idx_lo; i < idx_hi; i++) {
      if (i < n13) w13++; else if (i < nentries) w2++;
    }
#endif
#if SWIGLU_EXPERT_TWO_RANGE
    for (int i = idx2_lo; i < idx2_hi; i++) { // the second range holds W2 entries only
      if (i >= n13 && i < nentries) w2++;
    }
#endif
    printf("[swigluent] sm=%d cta=%d entries %d..%d n=%d w13=%d w2=%d (n13=%d n2e=%d t1=%d nentries=%d)\n",
           (int)(blockIdx.x % NSM), (int)blockIdx.x, idx_lo, idx_hi, idx_hi - idx_lo,
           w13, w2, n13, n2e, t1, nentries);
  }
#endif
  float *acc_s = reinterpret_cast<float *>(rt_sm() + Smem<RES>::OFF_ACC);
  constexpr int ACC_STRIDE = Smem<RES>::ACC_STRIDE;
  auto entry_of = [&](int idx, QueueEntry &e) {
    if (idx < n13) {
      e.kind = QE_W13;
      e.a = idx / MT13;
      e.b = idx % MT13;
      return;
    }
#if SWIGLU_W2_TAIL_SPLIT
    if (idx < n13 + bulk_entries) {
      int const i0 = CB * (idx - n13);
      e.kind = QE_W2;
      e.a = i0;
      e.b = CB;
      return;
    }
    if (idx < nentries) {
      int const j = idx - (n13 + bulk_entries);
      int const qi = j / tail_per_slot;
      int const ti = j - qi * tail_per_slot;
      e.kind = QE_W2;
      e.a = (bulk_slots + qi) * OT2 + ti * TT;
      e.b = TT;
      return;
    }
    e.kind = QE_END;
    e.a = e.b = 0;
    return;
#endif
    if constexpr (RES::MEGA_ROUTE) {
      // Mega's raster is output tiles within an expert tile. Keep every
      // Mirage multi-tile claim inside that expert, including partial tails.
#if defined(STATIC_SWIGLU_FINE) && STATIC_SWIGLU_FINE
      constexpr int claim = 1;
#elif defined(STATIC_SWIGLU_COARSE) && STATIC_SWIGLU_COARSE > 2
      constexpr int claim = STATIC_SWIGLU_COARSE;
#else
      constexpr int claim = 2;
#endif
      constexpr int claims_per_slot = (OT2 + claim - 1) / claim;
      int const work = idx - n13, slot = work / claims_per_slot;
      int const output_tile = (work % claims_per_slot) * claim;
      e = slot < n_live
              ? QueueEntry{QE_W2, slot * OT2 + output_tile, min(claim, OT2 - output_tile)}
              : QueueEntry{QE_END, 0, 0};
      return;
    }
    if (idx < n13 + n2e) {
#if defined(STATIC_SWIGLU_COARSE) && STATIC_SWIGLU_COARSE > 2
      constexpr int CB = STATIC_SWIGLU_COARSE;
      int const i0 = CB * (idx - n13);
      e.kind = QE_W2;
      e.a = i0;
      e.b = (off1 - i0 < CB) ? off1 - i0 : CB;
#else
      int const i0 = 2 * (idx - n13);
      e.kind = QE_W2;
      e.a = i0;
      e.b = (off1 - i0 < 2) ? off1 - i0 : 2;
#endif
    } else if (idx < nentries) {
      e.kind = QE_W2;
      e.a = off1 + (idx - n13 - n2e);
      e.b = 1;
    } else {
      e.kind = QE_END;
      e.a = e.b = 0;
    }
  };
  auto w13_job = [&](QueueEntry const &e, TileJob &j) {
    int const ex = eid_s[e.a];
    j = TileJob{};
    j.kind = 1;
    j.natoms = KT_LAT;
    j.nst = (KT_LAT + 1) / 2;
    j.k0 = 0;
    j.wmap = &maps.m[RES::W13];
    j.sfmap = &maps.m[RES::W13SF];
    j.wmap2 = &maps.m[RES::W13X2];
    j.sfmap2 = &maps.m[RES::W13SFX2];
    j.amap = &maps.m[RES::ZQ];
    j.amap2 = &maps.m[RES::ZQ_KT];
    j.tile0 = j.chunk0 = ex * (MT13 * KT_LAT) + e.b * KT_LAT;
#if SWIGLU_W13_MT4_TMA1
    if constexpr (RES::MT4_TMA1) {
      if (e.b == MT13 - 1) { // 32-feature pad item: single-box 4-half view
        j.wmap2 = &maps.m[RES::W13T4];
        j.tail4 = 1;
      }
    }
#endif
  };
  if (warp == 0) {
#if LOADER_ELECT
    bool const one_w0 = issuer_lane<true>();
    int qn = 0, chk = -1; // chk: the slot checked last (load_w2_job)
    bool maps_pf = false;
    auto take_atomic = [&](uint32_t *c, int reset_at) -> int {
      __syncwarp();
      int i = 0;
      if (lane == 0) {
        i = (int)atom_inc_lane0(c);
        if (i == reset_at) {
          atomicExch(c, 0u);
        }
      }
      return __shfl_sync(0xffffffffu, i, 0);
    };
#else
    if (lane == 0) {
      int qn = 0, chk = -1; // chk: the slot checked last (load_w2_job)
      bool maps_pf = false;
#endif
      auto publish = [&](QueueEntry const &e, int qn_) {
        int const qpos = qn_ % W2QD;
        if (qn_ >= W2QD) {
          mbar_wait(rt.qempty0 + 8 * qpos, ((qn_ / W2QD) - 1) & 1);
        }
        if (e.kind == QE_W2 && !maps_pf) { // the W2 maps -> descriptor cache
#if LOADER_ELECT
          if (one_w0) {
#endif
          prefetch_tmap(&maps.m[RES::W2X2]);
          prefetch_tmap(&maps.m[RES::W2]);
#if SWIGLU_W2_PAIR_BOX2
          if constexpr (RES::W2P >= 0) prefetch_tmap(&maps.m[RES::W2P]);
          if constexpr (RES::W2PSF >= 0) prefetch_tmap(&maps.m[RES::W2PSF]);
#endif
#if SWIGLU_W2_TAIL_TMA1
          if constexpr (RES::W2TAIL_ON) {
            prefetch_tmap(&maps.m[RES::W2TAIL]);
            prefetch_tmap(&maps.m[RES::W2TAIL2]);
          }
#endif
#if HOP_MOE_TRIM
          prefetch_tmap(&maps.m[RES::W2T]);
#endif
          prefetch_tmap(&maps.m[RES::W2SFX2]);
          prefetch_tmap(&maps.m[RES::W2SF]);
          prefetch_tmap(&maps.m[RES::HQ_KT]);
          prefetch_tmap(&maps.m[RES::HQ_SF2]);
          prefetch_tmap(&maps.m[RES::HQ_SF]);
          prefetch_tmap(&maps.m[RES::HQ_A8]);
#if LOADER_ELECT
          }
#endif
          maps_pf = true;
        }
#if LOADER_ELECT
        if (one_w0) {
#endif
        w2q[qpos][0] = e.kind;
        w2q[qpos][1] = e.a;
        w2q[qpos][2] = e.b;
#if !SWIGLU_FENCE_TRIM
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        mbar_arrive(rt.qfull0 + 8 * qpos);
#if LOADER_ELECT
        }
#endif
        if (qn_ >= W2QD) {
          mbar_wait(rt.qempty7_0 + 8 * qpos, ((qn_ / W2QD) - 1) & 1);
        }
#if LOADER_ELECT
        if (one_w0) {
#endif
        w2q7[qpos][0] = e.kind;
        w2q7[qpos][1] = e.a;
        w2q7[qpos][2] = e.b;
        mbar_arrive(rt.qfull7_0 + 8 * qpos);
#if LOADER_ELECT
        }
#endif
      };
#if SWIGLU_STAGE2_TICKET && !SWIGLU_SINGLE_TICKET
      // (stage2_ticket) the next second-stage entry of the plan's order [n13, nentries), one claim a CTA ready to serve
      // one; none left (or a CTA that serves nothing): QE_END. The claim is this thread's (warp 0 lane 0), a relaxed
      // atomic on the node's W2NEXT + 1 word. A launch makes n_w2 + ncta_s claims; the last one returns n_w2 + ncta_s - 1
      // after every other claim of the launch, and puts the word back to 0 (the next launch's resets zero it as well).
      uint32_t *const w2tick = g.cnt + RES::W2NEXT + 1;
      bool w2_open = served;
      auto w2_take = [&](QueueEntry &o) {
        if (w2_open) {
#if LOADER_ELECT
          int const i = take_atomic(w2tick, n_w2 + ncta_s - 1);
#else
          int const i = (int)atom_inc_lane0(w2tick);
          if (i == n_w2 + ncta_s - 1) {
            atomicExch(w2tick, 0u);
          }
#endif
          if (i < n_w2) {
            entry_of(n13 + i, o);
            return;
          }
          w2_open = false;
        }
        o.kind = QE_END; // no second-stage entry left: this CTA's issuer loop stops here
        o.a = o.b = 0;
      };
#endif
#if SWIGLU_STAGE1_SPREAD
#if SWIGLU_SINGLE_TICKET
      // One ticket for the whole plan order [0, nentries): the W13 entries
      // precede the W2 entries, and each CTA serves its claims in order.
      bool open = served;
      auto take = [&](QueueEntry &o) {
        if (open) {
#if LOADER_ELECT
          int const i = take_atomic(g.cnt + RES::W2NEXT, nentries + ncta_s - 1);
#else
          int const i = (int)atom_inc_lane0(g.cnt + RES::W2NEXT);
          if (i == nentries + ncta_s - 1) {
            atomicExch(g.cnt + RES::W2NEXT, 0u);
          }
#endif
          if (i < nentries) {
            entry_of(i, o);
            return;
          }
          open = false;
        }
        o.kind = QE_END;
        o.a = o.b = 0;
      };
#else
      // (stage1_spread) a first-stage item while a claim still returns one, otherwise this CTA's second-stage range
      // [idx2_lo, idx2_hi). The claim is warp 0 lane 0's (this thread), a relaxed atomic on the node's W2NEXT word.
      int idx2 = idx2_lo;
      bool w13_open = served; // a CTA past the cap (or skipped) serves nothing and makes no claim
      auto take = [&](QueueEntry &o) {
        if (w13_open) {
#if LOADER_ELECT
          int const i = take_atomic(g.cnt + RES::W2NEXT, n13 + ncta_s - 1);
          if (i < n13) {
            entry_of(i, o);
            return;
          }
          // every first-stage item is claimed: the claims of a launch are n13 + ncta_s (one failing claim a serving
          // CTA), so the last one is this and no other claim follows it. Put the word back to 0 for the next launch
          // (its resets zero it as well).
          w13_open = false;
#else
          int const i = (int)atom_inc_lane0(g.cnt + RES::W2NEXT);
          if (i < n13) {
            entry_of(i, o);
            return;
          }
          // every first-stage item is claimed: the claims of a launch are n13 + ncta_s (one failing claim a serving
          // CTA), so the last one is this and no other claim follows it. Put the word back to 0 for the next launch
          // (its resets zero it as well).
          w13_open = false;
          if (i == n13 + ncta_s - 1) {
            atomicExch(g.cnt + RES::W2NEXT, 0u);
          }
#endif
        }
#if SWIGLU_STAGE2_TICKET
        w2_take(o); // (stage2_ticket) this CTA will get no first-stage item again: its second-stage entries come from the ticket
#else
        if (idx2 < idx2_hi) {
          entry_of(idx2, o);
          idx2++;
        } else {
          o.kind = QE_END;   // no second-stage entry left: this CTA's issuer loop stops here
          o.a = o.b = 0;
        }
#endif
      };
#endif
#elif SWIGLU_EXPERT_TWO_RANGE
#if SWIGLU_STAGE2_TICKET
      int idx = idx_lo; // this CTA's W13 entries [idx_lo, idx_hi) up to n13, then second-stage entries from the ticket
#else
      int idx = idx_lo, idx2 = idx2_lo;   // this CTA's W13 entries [idx_lo, idx_hi), then its W2 range [idx2_lo, idx2_hi)
#endif
      auto take = [&](QueueEntry &o) {
        // (native_expert_tail) a W13 entry while this CTA has one (range (a), the plan's order inside it), otherwise
        // the next W2 entry of range (b). The W13 range is exhausted before the first W2 entry is taken, so this CTA
        // is never blocked in a W2 slot wait while another CTA waits on a W13 entry of its own.
        if (idx < idx_hi && idx < n13) {
          entry_of(idx, o);
          idx++;
#if SWIGLU_STAGE2_TICKET
        } else {
          w2_take(o); // (stage2_ticket) range (b) is the shared ticket instead of this CTA's static cut
        }
#else
        } else if (idx2 < idx2_hi) {
          entry_of(idx2, o);
          idx2++;
        } else {
          o.kind = QE_END;   // both ranges are served: this CTA's issuer loop stops here
          o.a = o.b = 0;
        }
#endif
      };
#else
      int idx = idx_lo;   // this CTA's entries [idx_lo, idx_hi), in the plan's order
      auto take = [&](QueueEntry &o) {
        if (idx < idx_hi) {
          entry_of(idx, o);
          idx++;
        } else {
          o.kind = QE_END;   // the block is served: this CTA's issuer loop stops here
          o.a = o.b = 0;
        }
      };
#endif // SWIGLU_EXPERT_TWO_RANGE
      QueueEntry e;
      take(e);
      publish(e, qn);
      while (e.kind != QE_END) {
        QueueEntry en;
        if (e.kind == QE_W2) {
          int const slot = e.a / OT2, ex = eid_s[slot], ot0 = e.a - slot * OT2;
#ifdef WS_ON
          WS_AT(18, __ws[18] == 0) // wait-split: the first second-stage entry reached
#endif
          int const step = W2_PAIR && e.b >= 2 && (e.b & 1) == 0 ? 2 : 1;
          for (int i = 0; i < e.b; i += step) {
#ifdef WS_ON
            unsigned long long const ws_t_ = __ws ? gtime() : 0; // wait-split: a second-stage load (both waits + its issues)
#endif
            if constexpr (W2_PAIR) {
              if (step == 2) {
#if LOADER_ELECT
                load_w2_pair_job<RES, 0, true>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#else
                load_w2_pair_job<RES, 0>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#endif
              } else {
#if LOADER_ELECT
                load_w2_job<RES, 0, true>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#else
                load_w2_job<RES, 0>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#endif
              }
            } else {
#if LOADER_ELECT
              load_w2_job<RES, 0, true>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#else
              load_w2_job<RES, 0>(maps, g, base, gl, slot, ex, ot0 + i, chk WS_ARG(__ws + 24));
#endif
            }
#ifdef WS_ON
            WS_SET(26, true, __ws[26] + gtime() - ws_t_)
#endif
          }
          WS_AT(13, true) // wait-split: thread 0 issued the last load of a second-stage entry (absolute)
          take(en);
          publish(en, qn + 1);
        } else {
          TileJob j;
          w13_job(e, j);

          // (13.ar.188) W13_PROBE: how long the loader takes to issue every stage of this entry. This thread is warp 0
          // lane 0, the same thread the phase print reads, so the marks share one clock. A large value means the loader
          // was back-pressured by a full ring, i.e. the entry is gated by its own MMA; a small value means it issued
          // freely and the entry's time is its loads landing.
#ifdef WS_ON
          unsigned long long const ws_t_ = __ws ? gtime() : 0; // wait-split: a first-stage load (its issues, any back-pressure)
#endif
#if LOADER_ELECT
          if (lane == 0 && w13mk && !w13mk[2]) w13mk[0] = gtime();
#if SWIGLU_STAGE1_LATE_CLAIM && SWIGLU_STAGE1_SPREAD
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE, true>(j, base, gl, 0, 0);
          take(en);
#else
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE, true>(j, base, gl, 0, 0, W13_TAKE_AT);
          take(en);
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE, true>(j, base, gl, 0, W13_TAKE_AT);
#endif
          if (lane == 0 && w13mk && !w13mk[2]) w13mk[1] = gtime();
#else
          if (w13mk && !w13mk[2]) w13mk[0] = gtime();
#if SWIGLU_STAGE1_LATE_CLAIM && SWIGLU_STAGE1_SPREAD
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE>(j, base, gl, 0, 0);
          take(en);
#else
                    load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE>(j, base, gl, 0, 0, W13_TAKE_AT);
          take(en);
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE>(j, base, gl, 0, W13_TAKE_AT);
#endif
          if (w13mk && !w13mk[2]) w13mk[1] = gtime();
#endif
#ifdef WS_ON
          WS_SET(19, true, __ws[19] + gtime() - ws_t_)
#endif
          publish(en, qn + 1);
        }
        e = en;
        qn++;
      }
#if !LOADER_ELECT
    }
#endif
  } else if (warp == 1 || warp == 6) { // the issuers
    int const iss = warp_same<true>((warp == 1) ? 0 : 1);
    int &gi = (warp == 1) ? gi0 : gi1;
    gi = warp_same<true>(gi);
    uint32_t const tbu = (uint32_t)warp_same<true>((int)tb),
                   baseu = (uint32_t)warp_same<true>((int)base);
    int wtt0 = warp_same<true>(wt);
    for (int qn = 0;; qn++) {
      int const qpos = qn % W2QD;
#ifdef WS_ON
      unsigned long long const ws_tq_ = iss == 0 ? gtime() : 0; // wait-split: issuer 0's queue wait
#endif
      mbar_wait(rt.qfull0 + 8 * qpos, (qn / W2QD) & 1);
#ifdef WS_ON
      WS_SET(27, iss == 0, __ws[27] + gtime() - ws_tq_)
#endif
      QueueEntry const e{warp_same<true>(w2q[qpos][0]),
                         warp_same<true>(w2q[qpos][1]),
                         warp_same<true>(w2q[qpos][2])};
      if (e.kind == QE_END) {
        break;
      }
      if constexpr (W2_PAIR) {
        if (e.kind == QE_W2 && e.b >= 2 && (e.b & 1) == 0) {
          // (w2_pair) KT2 full stages per tile pair, two accumulator ticks.
          for (int i = 0; i < e.b; i += 2) {
            int const wttA = wtt0 + i, wttB = wtt0 + i + 1;
            int const aA = ACC_STAGES == 4 ? (wttA & 3) : acc_slot(wttA),
                      aB = ACC_STAGES == 4 ? (wttB & 3) : acc_slot(wttB);
#ifdef WS_ON
            unsigned long long const ws_t0_ = iss == 0 ? gtime() : 0; // wait-split: issuer 0 only
#endif
            if (wttA >= ACC_STAGES) {
              mbar_wait(rt.acc_empty0 + 8 * aA,
                        ((ACC_STAGES == 4 ? (wttA >> 2) : acc_round(wttA)) - 1) & 1);
            }
            if (wttB >= ACC_STAGES) {
              mbar_wait(rt.acc_empty0 + 8 * aB,
                        ((ACC_STAGES == 4 ? (wttB >> 2) : acc_round(wttB)) - 1) & 1);
            }
#ifdef WS_ON
            WS_SET(28, iss == 0, __ws[28] + gtime() - ws_t0_) // wait-split: the accumulator slot's previous tile drained
            unsigned long long const ws_t1_ = iss == 0 ? gtime() : 0;
            unsigned long long const ws_t10_ = iss == 0 ? __ws[10] : 0; // wait-split: the landing waits before this issue call
#endif
            issue_w2_pair_job<RES>(baseu, tbu, iss, gi, aA, aB
#if SWIGLU_W2_SCALE_ONCE
                                   ,
                                   i == 0 // (second-stage scales once) the entry's first pair
#endif
                                   WS_ARG(iss == 0 ? __ws : nullptr));
#ifdef WS_ON
            WS_SET(11, iss == 0, __ws[11] + gtime() - ws_t1_) // wait-split: issuer 0's second-stage issue calls (waits + MMAs)
            WS_AT(12, true) // wait-split: issuer 0's last second-stage issue call ended (absolute)
            if (iss == 0) { // wait-split: this pair's own work (the call without its waits for a stage to land): the entry's
              unsigned long long const ws_own_ = gtime() - ws_t1_ - (__ws[10] - ws_t10_); // first pair in slot 16, the others summed in 17
              __ws[i == 0 ? 16 : 17] += ws_own_;
            }
            WS_SET(29, iss == 0, __ws[29] + gtime() - ws_t1_) // wait-split: the issue call (its stage waits + the MMAs)
#endif
          }
          wtt0 += e.b;
          continue;
        }
      }
      int const ntile = (e.kind == QE_W2) ? e.b : 1;
      for (int i = 0; i < ntile; i++) {
        int const wtt = wtt0 + i,
                  a = ACC_STAGES == 4 ? (wtt & 3) : acc_slot(wtt);
#ifdef WS_ON
        unsigned long long const ws_t0_ = iss == 0 ? gtime() : 0; // wait-split: issuer 0 only
#endif
        if (wtt >= ACC_STAGES) {
          mbar_wait(rt.acc_empty0 + 8 * a,
                    ((ACC_STAGES == 4 ? (wtt >> 2) : acc_round(wtt)) - 1) & 1);
        }
#ifdef WS_ON
        WS_SET(28, iss == 0, __ws[28] + gtime() - ws_t0_) // wait-split: the accumulator slot's previous tile drained
        unsigned long long const ws_t1_ = iss == 0 ? gtime() : 0;
        unsigned long long const ws_t10_ = iss == 0 ? __ws[10] : 0; // wait-split: the landing waits before this issue call
#endif
        if (e.kind == QE_W2) {
          issue_w2_job<RES>(baseu, tbu, iss, gi, a
#if SWIGLU_W2_SCALE_ONCE
                            ,
                            i == 0 // (second-stage scales once) the entry's first tile
#endif
                            WS_ARG(iss == 0 ? __ws : nullptr));
#ifdef WS_ON
          WS_SET(11, iss == 0, __ws[11] + gtime() - ws_t1_) // wait-split: issuer 0's second-stage issue calls (waits + MMAs)
          WS_AT(12, true) // wait-split: issuer 0's last second-stage issue call ended (absolute)
          if (iss == 0) { // wait-split: this tile's own work (the call without its waits for a stage to land): the entry's
            unsigned long long const ws_own_ = gtime() - ws_t1_ - (__ws[10] - ws_t10_); // first tile in slot 16, the others summed in 17
            __ws[i == 0 ? 16 : 17] += ws_own_;
          }
#endif
        } else if constexpr (RES::MEGA_ROUTE) {
          issue_w13_ordered<RES>(baseu, tbu, iss, gi, a
                                 STAGE_STAMP_ARG((iss == 0 && qn == 0) ? stamp
                                                                      : nullptr));
        } else {
          TileJob j;
          w13_job(e, j);
          issue_job_warp(j,
                         baseu,
                         tbu,
                         iss,
                         gi,
                         a,
                         tbu + TM_ZQ STAGE_STAMP_ARG((iss == 0 && qn == 0) ? stamp
                                                                        : nullptr));
        }
#ifdef WS_ON
        WS_SET(29, iss == 0, __ws[29] + gtime() - ws_t1_) // wait-split: the issue call (its stage waits + the MMAs)
#endif
      }
      wtt0 += ntile;
    }
  } else if (warp == 7) { // second loader: the odd stages
    int chk7 = -1;
    for (int qn = 0;; qn++) {
      int const qpos = qn % W2QD;
      mbar_wait(rt.qfull7_0 + 8 * qpos, (qn / W2QD) & 1);
      QueueEntry const e{w2q7[qpos][0], w2q7[qpos][1], w2q7[qpos][2]};
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(rt.qempty7_0 + 8 * qpos);
      }
      if (e.kind == QE_END) {
        break;
      }
      if (e.kind == QE_W2) {
        int const slot = e.a / OT2, ex = eid_s[slot], ot0 = e.a - slot * OT2;
        int const step = W2_PAIR && e.b >= 2 && (e.b & 1) == 0 ? 2 : 1;
        for (int i = 0; i < e.b; i += step) {
#if LOADER_ELECT
          if constexpr (W2_PAIR) {
            if (step == 2) {
              load_w2_pair_job<RES, 1, true>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
            } else {
              load_w2_job<RES, 1, true>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
            }
          } else {
            load_w2_job<RES, 1, true>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
          }
#else
          if (lane == 0) {
            if constexpr (W2_PAIR) {
              if (step == 2) {
                load_w2_pair_job<RES, 1>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
              } else {
                load_w2_job<RES, 1>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
              }
            } else {
              load_w2_job<RES, 1>(maps, g, base, gl, slot, ex, ot0 + i, chk7 WS_ARG(__ws + 8));
            }
          } else {
            gl += step == 2 ? RES::KT2 : RES::NST2;
          }
#endif
        }
        __syncwarp();
      } else {
        TileJob j;
        w13_job(e, j);
#if LOADER_ELECT
        load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE, true>(j, base, gl, 1);
#else
        if (lane == 0) {
          load_job<128, 8192, true, RES::MEGA_GEMM2_PIPE>(j, base, gl, 1);
        } else {
          gl += j.nst;
        }
#endif
      }
    }
  } else if (warp >= 2 && warp <= 5) { // the epilogue, 128 threads
    float const lim = __int_as_float(RES::LIMIT_BITS);
    int wtt0 = wt;
    for (int qn = 0;; qn++) {
      int const qpos = qn % W2QD;
#ifdef WS_ON
      unsigned long long const ws_tq_ = threadIdx.x == 64 ? gtime() : 0; // wait-split: the epilogue's queue wait
#endif
      mbar_wait(rt.qfull0 + 8 * qpos, (qn / W2QD) & 1);
#ifdef WS_ON
      WS_SET(22, threadIdx.x == 64, __ws[22] + gtime() - ws_tq_)
#endif
      QueueEntry const e{w2q[qpos][0], w2q[qpos][1], w2q[qpos][2]};
      if (e.kind == QE_END) {
#ifdef WS_ON
        WS_AT(23, threadIdx.x == 64) // wait-split: the epilogue's last entry done
#endif
        break;
      }
      if (e.kind == QE_W2) { // R[(t, k)][128 ot + row] = weight x result
#if SWIGLU_W_L2_PREFETCH
        { // (expert L2 prefetch) the entry's later tiles' weights, while its first tile waits for the rows
          int const slot_ = e.a / OT2;
          prefetch_w2_weights<RES>(maps, eid_s[slot_], e.a - slot_ * OT2, e.b);
        }
#endif
        for (int item = 0; item < e.b; item++) {
          int const wtt = wtt0 + item,
                    a = ACC_STAGES == 4 ? (wtt & 3) : acc_slot(wtt),
                    par = (ACC_STAGES == 4 ? (wtt >> 2) : acc_round(wtt)) & 1,
                    w = e.a + item, slot = w / OT2, ot = w - slot * OT2,
                    nt = ntok_s[slot];
          float v[TW];
          int row;
#ifdef WS_ON
          unsigned long long const ws_td_ = threadIdx.x == 64 ? gtime() : 0; // wait-split: the accumulator wait + its read
#endif
          if constexpr (RES::MEGA_W2_PACK) {
            row = w2_logical_row(drain_ordered(tb, a, par, v));
          } else {
            row = drain_acc(tb, a, par, v);
          }
#ifdef WS_ON
          WS_SET(21, threadIdx.x == 64, __ws[21] + gtime() - ws_td_)
#endif
#ifdef WS_ON
          unsigned long long const ws_te_ = threadIdx.x == 64 ? gtime() : 0; // wait-split: the accumulator read, the stores begin
#endif
          for (int i = 0; i < nt; i++) {
            int const e_ = start_s[slot] + i; // the slot's i-th routing entry
            int const t = tok_s[e_];
            float vt = v[0]; // v[t] by an unrolled select (no local memory)
#pragma unroll
            for (int k = 1; k < T; k++) {
              vt = (t == k) ? v[k] : vt;
            }
#if defined(DSV41_MOE_MEGA_FINALIZE) && DSV41_MOE_MEGA_FINALIZE
            // Mega's deferred finalize consumes BF16 GEMM2 rows.
            vt = bf16r(vt);
#endif
            racc[((size_t)t * K + kk_s[e_]) * LAT + ot * 128 + row] =
                w_s[e_] * vt;
          }
#ifdef WS_ON
          WS_SET(14, threadIdx.x == 64, __ws[14] + gtime() - ws_te_) // wait-split: the second-stage tile's stores
          WS_PAT(__ws, 15, threadIdx.x == 64) // wait-split: thread 64's last second-stage tile stored
#endif
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
          // Uniform across all 128 epilogue threads, never under token/lane
          // predicates. ID 3 is not used by any concurrent producer/issuer.
          asm volatile("bar.sync 3, 128;" ::: "memory");
          if (threadIdx.x == 64) {
            uint32_t const epoch = moe_ready_epoch(g.gen_sm + blockIdx.x);
            for (int i = 0; i < nt; ++i) {
              int const e_ = start_s[slot] + i;
              auto *flag = buf_at<uint32_t>(g, READY_SLOT) +
                  ((size_t)tok_s[e_] * K + kk_s[e_]) * OT2 + ot;
              // Every flag has exactly one writer/launch. A direct replay
              // without the registered zero fill must fail, never overwrite
              // old-ready into a seemingly valid current-epoch publication.
              if (moe_ready_acquire(flag) != 0u) asm volatile("trap;");
              moe_ready_publish(flag, epoch);
            }
          }
#endif
        }
        wtt0 += e.b;
      } else { // W13: rows 0..63 gate, 64..127 up of features [64 m, 64 m + 64)
#if SWIGLU_W_L2_PREFETCH
        prefetch_w13_weights<RES>(maps, eid_s[e.a], e.b); // (expert L2 prefetch)
#endif
        int const slot = e.a, mt = e.b,
                  a = ACC_STAGES == 4 ? (wtt0 & 3) : acc_slot(wtt0),
                  par = (ACC_STAGES == 4 ? (wtt0 >> 2) : acc_round(wtt0)) & 1;
#if SWIGLU_W13_PAD_SKIP
        // (E4) the TP8 pad shape (PARAMS[3] = 32 from core-layer padding): the last
        // item's feature rows 32..63 are the two pad warps (gate and up half) of
        // the standard layout.
        constexpr bool W13_PAD_SKIP_ON =
            (RES::PAD == 32) && !RES::MEGA_W13_PACK && !RES::MEGA_ROUTE;
#else
        constexpr bool W13_PAD_SKIP_ON = false;
#endif
        float v[TW];
#ifdef WS_ON
        unsigned long long const ws_td_ = threadIdx.x == 64 ? gtime() : 0; // wait-split: the accumulator wait + its read
#endif
        int const physical_row = RES::MEGA_ROUTE ? drain_ordered(tb, a, par, v)
                                                 : drain_acc(tb, a, par, v);
#ifdef WS_ON
        WS_SET(20, threadIdx.x == 64, __ws[20] + gtime() - ws_td_)
#endif
        int const store_row = RES::MEGA_W13_PACK ? w13_logical_row(physical_row)
                                                 : physical_row;
        // (batch20) only the T live token columns are read by quant8; the rest is MMA pad
        if constexpr (T == 1) {
          acc_s[store_row * ACC_STRIDE] = v[0];
        } else {
#pragma unroll
          for (int t = 0; t < T; t++) {
            acc_s[store_row * ACC_STRIDE + t] = v[t];
          }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        // Quantization keeps contiguous feature groups across warp lanes.
        auto swiglu_h = [&](int row, int tt) -> float {
#if defined(DSV41_MOE_MEGA_SWIGLU) && DSV41_MOE_MEGA_SWIGLU
          return mega_swiglu(acc_s[row * ACC_STRIDE + tt],
                             acc_s[(64 + row) * ACC_STRIDE + tt], lim);
#else
#if SASS6_PACKROUND_EXT
          float fg, fu;
          s6_bf16r2(acc_s[row * ACC_STRIDE + tt],
                    acc_s[(64 + row) * ACC_STRIDE + tt], fg, fu);
          float const gt = fminf(fg, lim);
          float const up = fminf(fmaxf(fu, -lim), lim);
#else
          float const gt = fminf(bf16r(acc_s[row * ACC_STRIDE + tt]), lim);
          float const up =
              fminf(fmaxf(bf16r(acc_s[(64 + row) * ACC_STRIDE + tt]), -lim), lim);
#endif
          return bf16r(gt / (1.0f + expf(-gt)) * up);
#endif
        };
        auto quant_store = [&](int f, int kt2, int kb, int tt, float h, float am) {
#if defined(DSV41_MOE_MEGA_SWIGLU) && DSV41_MOE_MEGA_SWIGLU
          uint32_t const sf = mega_swiglu_scale(am);
          float const inv =
              __uint_as_float(sf == 254u ? 0x00400000u : (254u - sf) << 23);
          float const scaled = __fmul_rn(h, inv);
#else
          int const ex = xq_exponent(am);
          uint32_t const sf = (uint32_t)(ex + 127);
          float const scaled = h * __uint_as_float((uint32_t)(127 - ex) << 23);
#endif
          buf_at<uint8_t>(g, RES::HQ)[((size_t)slot * TW + tt) * IRP + f] =
              cvt_e4m3_nv(scaled);
          if (lane == 0) { // row tt of the chunk: byte 16 (tt % 32) + 4 (tt
                           // / 32) + kb
            buf_at<uint8_t>(
                g, RES::HSF)[((size_t)slot * KT2 + kt2) * SF_CHUNK +
                             (tt % 32) * 16 + 4 * (tt / 32) + kb] = (uint8_t)sf;
          }
        };
        if constexpr (!(SWIGLU_W13_EPI4W && !RES::MEGA_W13_PACK)) {
          // gate rows only (packed W13 row layout, or SWIGLU_W13_EPI4W = 0)
          int const row = physical_row;
          if (row < 64) { // a warp's 32 lanes: one 32-feature group of h
            int const f = mt * 64 + row, kt2 = f >> 7, kb = (f >> 5) & 3;
            bool const pad_warp = W13_PAD_SKIP_ON && mt == RES::MT13 - 1 && row >= 32;
            if (pad_warp) { // (E4) zero pad features: same zero h_q bytes + zero-safe scale
              uint32_t const sf0 = (uint32_t)(xq_exponent(0.f) + 127);
#pragma unroll 1
              for (int tt = 0; tt < T; tt++) {
                buf_at<uint8_t>(g, RES::HQ)[((size_t)slot * TW + tt) * IRP + f] = 0;
                if (lane == 0) {
                  buf_at<uint8_t>(
                      g, RES::HSF)[((size_t)slot * KT2 + kt2) * SF_CHUNK +
                                   (tt % 32) * 16 + 4 * (tt / 32) + kb] = (uint8_t)sf0;
                }
              }
            } else {
            // 8 tokens at a time (the registers of 8; T = 8: once, t0 = 0)
            auto quant8 = [&](int t0) {
              // (batch20) skip the T..7 padding token columns entirely
              constexpr int QN = (TW == 8 && T < 8) ? T : 8;
              float h[QN], am[QN];
#pragma unroll
              for (int t = 0; t < QN; t++) {
                h[t] = swiglu_h(row, t0 + t);
                am[t] = fabsf(h[t]);
              }
#pragma unroll
              for (int d = 16; d > 0; d >>= 1)
#pragma unroll
                for (int t = 0; t < QN; t++) {
                  am[t] = fmaxf(am[t], __shfl_xor_sync(0xffffffffu, am[t], d));
                }
#pragma unroll
              for (int t = 0; t < QN; t++) {
                int const tt = t0 + t;
                if (tt >= T) { // T < 8: the group's pad rows (nothing to write)
                  continue;
                }
                quant_store(f, kt2, kb, tt, h[t], am[t]);
              }
            };
            if constexpr (TW == 8) {
              quant8(0);
            } else {
#pragma unroll 1
              for (int t0 = 0; t0 < T; t0 += 8) {
                quant8(t0);
              }
            }
            }
          }
        } else {
          // (w13_epi4w) all four epilogue warps: row r (< 64) and r + 64 are the
          // gate and up halves of feature mt * 64 + r; the warp with row >= 64
          // shares its lanes' features with its partner and takes the odd tokens
          // (token parity). Every (feature, token) still runs the single-token
          // swiglu_h, the same five shuffle steps and quant_store.
          int const row = physical_row & 63, half = physical_row >> 6;
          int const f = mt * 64 + row, kt2 = f >> 7, kb = (f >> 5) & 3;
          bool const pad_warp = W13_PAD_SKIP_ON && mt == RES::MT13 - 1 && row >= 32;
          if (pad_warp) { // (E4) zero pad features: same zero h_q bytes + zero-safe scales
            uint32_t const sf0 = (uint32_t)(xq_exponent(0.f) + 127);
            if constexpr (TW == 8) {
              constexpr int QN = (T + 1) / 2;
#pragma unroll
              for (int i = 0; i < QN; i++) {
                int const tt = half + 2 * i;
                if (tt >= T) continue;
                buf_at<uint8_t>(g, RES::HQ)[((size_t)slot * TW + tt) * IRP + f] = 0;
                if (lane == 0) {
                  buf_at<uint8_t>(
                      g, RES::HSF)[((size_t)slot * KT2 + kt2) * SF_CHUNK +
                                   (tt % 32) * 16 + 4 * (tt / 32) + kb] = (uint8_t)sf0;
                }
              }
            } else {
              constexpr int QN = 8;
#pragma unroll 1
              for (int i0 = 0; i0 < T / 2; i0 += QN) {
#pragma unroll
                for (int i = 0; i < QN; i++) {
                  int const tt = half + 2 * (i0 + i);
                  if (tt >= T) continue;
                  buf_at<uint8_t>(g, RES::HQ)[((size_t)slot * TW + tt) * IRP + f] = 0;
                  if (lane == 0) {
                    buf_at<uint8_t>(
                        g, RES::HSF)[((size_t)slot * KT2 + kt2) * SF_CHUNK +
                                     (tt % 32) * 16 + 4 * (tt / 32) + kb] =
                        (uint8_t)sf0;
                  }
                }
              }
            }
          } else if constexpr (TW == 8) {
            constexpr int QN = (T + 1) / 2; // T <= 8: at most 4 tokens per warp
            float h[QN], am[QN];
#pragma unroll
            for (int i = 0; i < QN; i++) {
              int const tt = half + 2 * i;
              if (tt < T) {
                h[i] = swiglu_h(row, tt);
                am[i] = fabsf(h[i]);
              } else { // T odd, half 1: past the last token (nothing to write)
                h[i] = 0.f;
                am[i] = 0.f;
              }
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1)
#pragma unroll
              for (int i = 0; i < QN; i++) {
                am[i] = fmaxf(am[i], __shfl_xor_sync(0xffffffffu, am[i], d));
              }
#pragma unroll
            for (int i = 0; i < QN; i++) {
              int const tt = half + 2 * i;
              if (tt >= T) continue;
              quant_store(f, kt2, kb, tt, h[i], am[i]);
            }
          } else {
            // T = 16, 32, 64: T / 2 even tokens per warp, 8 per chunk
            constexpr int QN = 8;
#pragma unroll 1
            for (int i0 = 0; i0 < T / 2; i0 += QN) {
              float h[QN], am[QN];
#pragma unroll
              for (int i = 0; i < QN; i++) {
                int const tt = half + 2 * (i0 + i);
                if (tt < T) {
                  h[i] = swiglu_h(row, tt);
                  am[i] = fabsf(h[i]);
                } else {
                  h[i] = 0.f;
                  am[i] = 0.f;
                }
              }
#pragma unroll
              for (int d = 16; d > 0; d >>= 1)
#pragma unroll
                for (int i = 0; i < QN; i++) {
                  am[i] = fmaxf(am[i], __shfl_xor_sync(0xffffffffu, am[i], d));
                }
#pragma unroll
              for (int i = 0; i < QN; i++) {
                int const tt = half + 2 * (i0 + i);
                if (tt >= T) continue;
                quant_store(f, kt2, kb, tt, h[i], am[i]);
              }
            }
          }
        }
        // the bar.sync orders every thread's h_q / scale stores before thread
        // 64's red.release.gpu (as moe_experts.cuh)
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (threadIdx.x == 64) {
          cnt_add(g.cnt + RES::CHQ + slot, 1); // the W2 loaders acquire MT13
        }
        wtt0++;
      }
      mbar_arrive(rt.qempty0 + 8 * qpos); // 128 arrivals: entry retired
    }
  }
}

// the switch into the expert phase: fresh ring barriers and stage counters;
// x_q's KT_LAT scale chunks -> TMEM columns TM_ZQ.. (warp 1); the NPAIR routing
// pairs -> shared memory (warps 2..5, table_poll)
template <class RES>
__device__ __forceinline__ void phase_switch(unsigned long long const *pairs,
                                             Maps const &maps,
                                             uint32_t base,
                                             uint32_t tb,
                                             int &gl,
                                             int &gi0,
                                             int &gi1,
                                             unsigned long long *mk = nullptr) {
#if SASS9_RT_HOIST_MOE
  uint32_t const s9_moe_misc0 = rt.misc0;
#endif

  constexpr int KT_LAT = RES::KT_LAT, OFF_ZQ_SF = Smem<RES>::OFF_ZQ_SF;
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // The phase before may still have ring work in flight, and ring_reinit
  // invalidates these barriers: every thread reaches this point first.
  __syncthreads();
  if (threadIdx.x == 0) {
    ring_reinit(false, RES::MEGA_GEMM2_PIPE ? 2 : 1);
  }
  gl = gi0 = gi1 = 0;
  __syncthreads();
  if (threadIdx.x == 0 && mk) mk[0] = gtime();   // ring re-initialised
  if (threadIdx.x == 0) {
    mbar_expect(S9MOE_MISC0, KT_LAT * SF_CHUNK);
    tma3(&maps.m[RES::ZQ_SF], S9MOE_MISC0, base + OFF_ZQ_SF, 0, 0, 0, EVICT_LAST);
  }
#if SWIGLU_SWITCH_POLL_EARLY
  // (B60) The routing pairs and x_q's scale chunks are two independent global round trips, and the poll used to
  // wait behind the TMA's completion. Warps 2..5 do not touch the scale chunks, so they poll while it is in
  // flight; the poll's results are consumed after this function's closing barrier, so the order is immaterial.
  // Bit-exact: it moves a wait, it does not change a value.
  if (warp >= 2 && warp <= 5) {
    for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
      poll_route_pair<RES>(pairs, i);
    }
  }
#endif
  mbar_wait(S9MOE_MISC0, 0);
  if (threadIdx.x == 0 && mk) mk[1] = gtime();   // x_q scale chunks landed
  fence_after();
  if (warp == 1 && lane == 0) {
#if FRONT_CP_SF_DESC
    // (ar724 FRONT_CP_SF_DESC) one descriptor, +32 low gdesc per 512-B chunk.
    uint64_t desc = mkdesc_sf(base + OFF_ZQ_SF);
    for (int kt = 0; kt < KT_LAT; kt++) {
      cp_sf_desc(tb + TM_ZQ + 4 * kt, desc);
      desc += 32ull;
    }
#else
    for (int kt = 0; kt < KT_LAT; kt++) {
      cp_sf(tb + TM_ZQ + 4 * kt, base + OFF_ZQ_SF + kt * SF_CHUNK);
    }
#endif
    tc_commit(S9MOE_MISC0 + 16);
  }
#if !SWIGLU_SWITCH_POLL_EARLY
  if (warp >= 2 && warp <= 5) { // one pair per epilogue thread (more: in turn)
    for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
      poll_route_pair<RES>(pairs, i);
    }
  }
#endif
  if (threadIdx.x == 0 && mk) mk[2] = gtime();   // route pairs + TMEM scales done
  mbar_wait(S9MOE_MISC0 + 16, 0);
  fence_after();
  __syncthreads();
  if (threadIdx.x == 0 && mk) mk[3] = gtime();   // closing barrier
}

} // namespace swiglu_moe

// the node's Slots: its buffer slots (h_q, its scales), its map slots (w13,
// w13 x2, w13 scales, x2, w2, w2 x2, w2 scales, x2, x_q, x_q x2 K tiles, x_q's
// scale chunks, h_q x2 K tiles, h_q's scales, h_q one K tile, h_q's scales x2),
// its counter, the sizes: NE and K from topk_route's params (PAIRS), LAT from
// act_quant's (XQ), I, clamp bits, and optional W2 layout in its own params
#if SWIGLU_W2_TAIL_TMA1
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class XQ,
          class PAIRS>
using SwigluSlotsBase = swiglu_moe::Slots<slot_at<BUF_SLOTS, 0>(),
                                        slot_at<BUF_SLOTS, 1>(),
                                        SELF::counter,
                                        slot_at<MAP_SLOTS, 0>(),
                                        slot_at<MAP_SLOTS, 1>(),
                                        slot_at<MAP_SLOTS, 2>(),
                                        slot_at<MAP_SLOTS, 3>(),
                                        slot_at<MAP_SLOTS, 4>(),
                                        slot_at<MAP_SLOTS, 5>(),
                                        slot_at<MAP_SLOTS, 6>(),
                                        slot_at<MAP_SLOTS, 7>(),
                                        slot_at<MAP_SLOTS, 8>(),
                                        slot_at<MAP_SLOTS, 9>(),
                                        slot_at<MAP_SLOTS, 10>(),
                                        slot_at<MAP_SLOTS, 11>(),
                                        slot_at<MAP_SLOTS, 12>(),
                                        slot_at<MAP_SLOTS, 13>(),
                                        slot_at<MAP_SLOTS, 14>(),
                                        PAIRS::v[0],
                                        PAIRS::v[1],
                                        XQ::v[0],
                                        PARAMS::v[0],
                                        PARAMS::v[1],
                                        param_or0<PARAMS, 2>() != 0,
                                        param_or0<PARAMS, 3>(),
                                        // (SWIGLU_W2_PAIR_BOX2) the pair maps, appended by the builder at slots 15, 16
#if SWIGLU_W13_MT4_TMA1
                                        slot_or<MAP_SLOTS, 15, -1>(),
                                        slot_or<MAP_SLOTS, 16, -1>(),
                                        // (SWIGLU_W13_MT4_TMA1) the w13mt4 map, appended after the pair maps
#if SWIGLU_W2_PAIR_BOX2
                                        slot_or<MAP_SLOTS, 17, -1>()
#else
                                        slot_or<MAP_SLOTS, 15, -1>()
#endif
                                        >;
#else
                                        slot_or<MAP_SLOTS, 15, -1>(),
                                        slot_or<MAP_SLOTS, 16, -1>()>;
#endif

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class XQ,
          class PAIRS>
using SwigluSlotsOf = swiglu_moe::W2TailSlots<
    SwigluSlotsBase<SELF, PARAMS, BUF_SLOTS, MAP_SLOTS, XQ, PAIRS>,
#if SWIGLU_W2_PAIR_BOX2
#if SWIGLU_W13_MT4_TMA1
    slot_or<MAP_SLOTS, 18, -1>(),
    slot_or<MAP_SLOTS, 19, -1>()
#else
    slot_or<MAP_SLOTS, 17, -1>(),
    slot_or<MAP_SLOTS, 18, -1>()
#endif
#else
#if SWIGLU_W13_MT4_TMA1
    slot_or<MAP_SLOTS, 16, -1>(),
    slot_or<MAP_SLOTS, 17, -1>()
#else
    slot_or<MAP_SLOTS, 15, -1>(),
    slot_or<MAP_SLOTS, 16, -1>()
#endif
#endif
    >;
#else
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class XQ,
          class PAIRS>
using SwigluSlotsOf = swiglu_moe::Slots<slot_at<BUF_SLOTS, 0>(),
                                        slot_at<BUF_SLOTS, 1>(),
                                        SELF::counter,
                                        slot_at<MAP_SLOTS, 0>(),
                                        slot_at<MAP_SLOTS, 1>(),
                                        slot_at<MAP_SLOTS, 2>(),
                                        slot_at<MAP_SLOTS, 3>(),
                                        slot_at<MAP_SLOTS, 4>(),
                                        slot_at<MAP_SLOTS, 5>(),
                                        slot_at<MAP_SLOTS, 6>(),
                                        slot_at<MAP_SLOTS, 7>(),
                                        slot_at<MAP_SLOTS, 8>(),
                                        slot_at<MAP_SLOTS, 9>(),
                                        slot_at<MAP_SLOTS, 10>(),
                                        slot_at<MAP_SLOTS, 11>(),
                                        slot_at<MAP_SLOTS, 12>(),
                                        slot_at<MAP_SLOTS, 13>(),
                                        slot_at<MAP_SLOTS, 14>(),
                                        PAIRS::v[0],
                                        PAIRS::v[1],
                                        XQ::v[0],
                                        PARAMS::v[0],
                                        PARAMS::v[1],
                                        param_or0<PARAMS, 2>() != 0,
                                        param_or0<PARAMS, 3>(),
                                        // (SWIGLU_W2_PAIR_BOX2) the pair maps, appended by the builder at slots 15, 16
#if SWIGLU_W13_MT4_TMA1
                                        slot_or<MAP_SLOTS, 15, -1>(),
                                        slot_or<MAP_SLOTS, 16, -1>(),
                                        // (SWIGLU_W13_MT4_TMA1) the w13mt4 map, appended after the pair maps
#if SWIGLU_W2_PAIR_BOX2
                                        slot_or<MAP_SLOTS, 17, -1>()
#else
                                        slot_or<MAP_SLOTS, 15, -1>()
#endif
                                        >;
#else
                                        slot_or<MAP_SLOTS, 15, -1>(),
                                        slot_or<MAP_SLOTS, 16, -1>()>;
#endif

#endif
// swiglu_moe_experts task (one per SM, task x on SM x): wait for x_q (its
// node's counter: all of act_quant's tasks), phase switch, routing table, then
// the queue -> the routed rows [T][K][LAT] in the node's output buffer; its
// counter counts the SMs done. PARAMS {I, clamp as fp32 bits[, W2 layout]}
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class XQ,
          class PAIRS,
          class... REST>
__device__ __forceinline__ void run_swiglu_moe_experts(Maps const &maps,
                                                       G const &g,
                                                       KernelLocals &L,
                                                       StaticTask const &tk) {
  static_assert(SELF::buf >= 0 && SELF::counter >= 0 && PAIRS::buf >= 0 &&
                    param_or0<PAIRS, 6>() == 1,
                "swiglu_moe_experts: its output rows, its counter, the pairs "
                "of topk_route's DeepSeek-V4 gate");
  // (DSV41_STATIC_QUANT_IN_COMBINE) an act_quant node with NO counter: no tasks in this kernel, x_q written
  // by the previous kernel's hc_post_combine; visible after the CTA's griddepcontrol.wait: no wait here
  static_assert(XQ::buf >= 0 && exchange_bytes[XQ::buf] == 0 &&
                    XQ::counter >= 0 || (XQ::buf >= 0 && XQ::counter < 0),
                "swiglu_moe_experts: x_q, act_quant's node buffer");
  using RES = SwigluSlotsOf<SELF, PARAMS, BUF_SLOTS, MAP_SLOTS, XQ, PAIRS>;
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
  static_assert(T == 6 && RES::K == 6 && RES::NE == 384 && RES::LAT == 5120 &&
                !RES::MEGA_ROUTE && slot_or<BUF_SLOTS, 2, -1>() >= 0,
                "MoE ready-send supports only main T6 top6 legacy routing with registered scratch");
#endif
  int const sm_id = L.sm_id;
#if SWIGLU_SKIP_UNSERVED_FRONT
  {
    // (M3) mirror run_dynamic's served predicate; an unserved CTA only publishes its counter so the
    // next task on this SM (the Engram gate) starts at the PDL release instead of after an expert task.
    int const cap = SWIGLU_CTA_CAP;
    int const nskip = SWIGLU_SKIP_HI > SWIGLU_SKIP_LO ? SWIGLU_SKIP_HI - SWIGLU_SKIP_LO : 0;
    int const bx = (int)blockIdx.x;
    int const skip = (nskip > 0 && bx >= SWIGLU_SKIP_LO && bx < SWIGLU_SKIP_HI) ? 1 : 0;
    int const rank = bx - (bx <= SWIGLU_SKIP_LO ? 0 : (bx < SWIGLU_SKIP_HI ? (bx - SWIGLU_SKIP_LO) : nskip));
    int const nsrv = (int)gridDim.x - nskip;
    int const ncta_s = nsrv < cap || cap == 0 ? nsrv : cap;
    if (skip || rank >= ncta_s) {
      __syncthreads(); // every warp is done with the placed tiles
      if (threadIdx.x == 0) {
        g.stamps[sm_id * NSTAMP + STAMP_TASK0] = gtime();
        g.stamps[sm_id * NSTAMP + STAMP_TASK1] = gtime();
        cnt_add(g.cnt + SELF::counter, 1);
      }
      return;
    }
  }
#endif
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
  unsigned long long ph[6] = {0, 0, 0, 0, 0, 0};
  if (threadIdx.x == 0) ph[0] = gtime(); // entry
#endif
  // (13.ar.185) filled by run_dynamic: this CTA's entry block and its first entry's family, for the phase print below.
  int out_lo = -1, out_hi = -1, out_f = -1;
  unsigned long long swk[4] = {0, 0, 0, 0}; // (13.ar.185) phase_switch's four interior marks
  unsigned long long w13mk[3] = {0, 0, 0}; // (13.ar.188) W13_PROBE: this CTA's W13 entry issue bracket
#if SWIGLU_FRONT_HOIST
  unsigned long long hmk[3] = {0, 0, 0}; // FRONT_HOIST marks: record built, scales landed, close
#endif
#if !(defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE)
  (void)out_lo; (void)out_hi; (void)out_f;
#endif
  __syncthreads(); // every warp is done with the placed tiles
  for (int i = threadIdx.x; i < RES::NE; i += 256) {
    RES::cnt_e()[i] = 0;
  }
  if constexpr (RES::MEGA_ROUTE) {
    if (threadIdx.x < RES::NE / 32) RES::present()[threadIdx.x] = 0u;
  }
#if !SWIGLU_FRONT_HOIST
  if (threadIdx.x == 0) { // x_q: all act_quant tasks (acquire)
    if constexpr (XQ::counter >= 0) {
      cnt_wait(g.cnt + XQ::counter, XQ::x * XQ::y * XQ::z);
#ifdef WS_ON
      WS_PAT(L.stage_stamps + 2, 0, true) // wait-split: x_q counted
      #endif
    }
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
    ph[1] = gtime(); // x_q ready
#endif
    // Descriptor cache: W13 + W2 maps before phase_switch / first TMA (was only
    // on the first W2 queue entry, after W13 work had already started).
    prefetch_tmap(&maps.m[RES::W13]);
    prefetch_tmap(&maps.m[RES::W13X2]);
#if HOP_MOE_TRIM
    prefetch_tmap(&maps.m[RES::W13T]);
    prefetch_tmap(&maps.m[RES::W13TX2]);
#endif
#if SWIGLU_W13_MT4_TMA1
    if constexpr (RES::MT4_TMA1) prefetch_tmap(&maps.m[RES::W13T4]);
#endif
    prefetch_tmap(&maps.m[RES::W13SF]);
    prefetch_tmap(&maps.m[RES::W13SFX2]);
    prefetch_tmap(&maps.m[RES::ZQ]);
    prefetch_tmap(&maps.m[RES::ZQ_KT]);
    prefetch_tmap(&maps.m[RES::ZQ_SF]);
    prefetch_tmap(&maps.m[RES::W2]);
    prefetch_tmap(&maps.m[RES::W2X2]);
#if SWIGLU_W2_PAIR_BOX2
    if constexpr (RES::W2P >= 0) prefetch_tmap(&maps.m[RES::W2P]);
    if constexpr (RES::W2PSF >= 0) prefetch_tmap(&maps.m[RES::W2PSF]);
#endif
#if SWIGLU_W2_TAIL_TMA1
    if constexpr (RES::W2TAIL_ON) {
      prefetch_tmap(&maps.m[RES::W2TAIL]);
      prefetch_tmap(&maps.m[RES::W2TAIL2]);
    }
#endif
#if HOP_MOE_TRIM
    prefetch_tmap(&maps.m[RES::W2T]);
#endif
    prefetch_tmap(&maps.m[RES::W2SF]);
    prefetch_tmap(&maps.m[RES::W2SFX2]);
    prefetch_tmap(&maps.m[RES::HQ_KT]);
    prefetch_tmap(&maps.m[RES::HQ_SF2]);
    prefetch_tmap(&maps.m[RES::HQ_SF]);
    prefetch_tmap(&maps.m[RES::HQ_A8]);
  }
  __syncthreads();
  asm volatile("fence.proxy.async.global;" ::: "memory"); // TMA reads x_q
#endif // !SWIGLU_FRONT_HOIST (the hoisted front below does wait + prefetch itself)
#if defined(STATIC_SWIGLU_NOP) && STATIC_SWIGLU_NOP
#if SWIGLU_FRONT_HOIST
#error "STATIC_SWIGLU_NOP + SWIGLU_FRONT_HOIST: the hoisted path skips the x_q wait this ceiling is measured against"
#endif
  // B27 ceiling: skip expert MMA; still count the SM done so consumers unblock.
  if (threadIdx.x == 0) {
    g.stamps[sm_id * NSTAMP + STAMP_TASK0] = gtime();
    g.stamps[sm_id * NSTAMP + STAMP_TASK1] = gtime();
    cnt_add(g.cnt + SELF::counter, 1);
  }
  return;
#endif
  if (threadIdx.x == 0) {
    g.stamps[sm_id * NSTAMP + STAMP_TASK0] = gtime();
  }
#if !SWIGLU_FRONT_HOIST
  // Always: this establishes the ring, the stage counters (gl / gi0 / gi1) and
  // loads the routing pairs and x_q's scales. It is a CTA-wide step (it
  // contains a barrier), so a per-thread "already re-laid" flag must not guard
  // it: a warp that skipped it kept the previous ring user's stage counter, and
  // the two loaders then armed one ring slot for different stages.
  swiglu_moe::phase_switch<RES>(
      buf_at<unsigned long long const>(g, PAIRS::buf), maps, L.base, L.tb, L.gl, L.gi0, L.gi1,
      SWIGLU_SWITCH_MARKS);
  L.ring_relaid = true;
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
  if (threadIdx.x == 0) ph[2] = gtime(); // phase switch done
#endif
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
  // (measurement only, 11-18) this task's 2 stage stamps: the phase switch done
  // (the routing pairs in shared memory) and the table built, instead of the
  // GEMM pipeline's first load issued / first stage landed
  if (threadIdx.x == 0 && L.stage_stamps) {
    L.stage_stamps[0] = gtime();
  }
#endif
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
  static_assert(GPUS == 8 && RES::NPAIR == 6 && RES::K == 6 && RES::I == 576,
                "balanced EP expects B=1, TP8 world, TP4 expert weights and top-6 routing");
  // Deal ascending expert IDs to alternating groups; retain the router's k.
  int const group = g.rank / 4;
  __shared__ int pair_of_id_rank[RES::K];
  if constexpr (RES::MEGA_ROUTE) {
    swiglu_moe::build_route_record<RES>(group);
    if (threadIdx.x < RES::K) {
      int const k = threadIdx.x;
      int ordinal = 0;
#pragma unroll
      for (int j = 0; j < RES::K; ++j) ordinal += RES::sel()[j] < RES::sel()[k];
      pair_of_id_rank[ordinal] = k;
    }
    __syncthreads();
  } else {
    if (threadIdx.x < 3) {
      int const slot = threadIdx.x, k = 2 * slot + group;
      RES::eid()[slot] = RES::sel()[k];
      RES::ntok()[slot] = 1;
      RES::start()[slot] = slot;
      RES::tok()[slot] = 0;
      RES::wt()[slot] = RES::wsel()[k];
      RES::kk()[slot] = k;
    }
    if (threadIdx.x == 0) s_ints[1] = 3;
  }
  // Publish zeros for the three remote rows on every replay, including
  // the MOE_ROWS_POLL variant. Each CTA owns a disjoint range of columns.
  auto *const rows = reinterpret_cast<float4 *>(buf_at<float>(g, SELF::buf));
  constexpr int VEC = RES::LAT / 4;
  // This task's slice of the rows, from its own position inside the launch: the plan can put more CTAs on this node
  // than the GPU has SMs (the dedicated stage, DSV41_MOE_SLOT), and then the stride is the launch's, not NSM. With the
  // in-kernel plan the two are equal (one task per SM, tk.x = blockIdx.x < NSM), so the bytes written are unchanged.
  for (int i = tk.x * blockDim.x + threadIdx.x; i < 3 * VEC; i += (int)gridDim.x * blockDim.x) {
    int const ordinal = 2 * (i / VEC) + (group ^ 1);
    int const k = RES::MEGA_ROUTE ? pair_of_id_rank[ordinal] : ordinal;
    rows[k * VEC + i % VEC] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();
#else
  if constexpr (RES::MEGA_ROUTE) {
    swiglu_moe::build_route_record<RES>(-1);
  } else {
    build_table<RES>();
  }
#endif
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
  if (threadIdx.x == 0) ph[3] = gtime(); // table built
#endif
#else // SWIGLU_FRONT_HOIST
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
  static_assert(GPUS == 8 && RES::NPAIR == 6 && RES::K == 6 && RES::I == 576,
                "balanced EP expects B=1, TP8 world, TP4 expert weights and top-6 routing");
#endif
#if SWIGLU_FRONT_WARP
  // (native_expert_front2) the warp-built front is for the legacy small-batch node only: the Mega record and the
  // balanced-EP table keep the front below
  constexpr bool FRONT_WARP = !RES::MEGA_ROUTE && RES::NPAIR <= 64 &&
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
                              false;
#else
                              true;
#endif
#endif
  // (front hoist) thread 0 waits for x_q, then issues the x_q-scale TMA so it is in flight while warps
  // 2..5 still poll their route pairs; the record is built under that TMA, leaving only the scale copy and
  // the closing barrier after it. The barrier before the reinit is the one the zeroing above needs: warps
  // 2..5 OR into present[]/route_rows[] and must not overtake the zeros.
  {
    constexpr int KT_LAT = RES::KT_LAT, OFF_ZQ_SF = swiglu_moe::Smem<RES>::OFF_ZQ_SF;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
    int const group = g.rank / 4; // Deal ascending expert IDs to alternating groups
    __shared__ int pair_of_id_rank[RES::K];
#else
    int const group = -1; // the whole plan
#endif
    __syncthreads();
    if (threadIdx.x == 0) ring_reinit(false, RES::MEGA_GEMM2_PIPE ? 2 : 1);
    L.gl = L.gi0 = L.gi1 = 0;
    if (threadIdx.x == 0) {
#if FRONT_PREFETCH_EARLY
      // (ar724 FRONT_PREFETCH_EARLY) the tensor-map prefetches are pure hints
      // (immutable descriptors): issue the same list before the x_q wait so
      // the descriptor fetches overlap the producer wait; the acquire, proxy
      // fence, expect and ZQ_SF TMA keep their original order.
      prefetch_tmap(&maps.m[RES::W13]);
      prefetch_tmap(&maps.m[RES::W13X2]);
#if HOP_MOE_TRIM
      prefetch_tmap(&maps.m[RES::W13T]);
      prefetch_tmap(&maps.m[RES::W13TX2]);
#endif
#if SWIGLU_W13_MT4_TMA1
      if constexpr (RES::MT4_TMA1) prefetch_tmap(&maps.m[RES::W13T4]);
#endif
      prefetch_tmap(&maps.m[RES::W13SF]);
      prefetch_tmap(&maps.m[RES::W13SFX2]);
      prefetch_tmap(&maps.m[RES::ZQ]);
      prefetch_tmap(&maps.m[RES::ZQ_KT]);
      prefetch_tmap(&maps.m[RES::ZQ_SF]);
      prefetch_tmap(&maps.m[RES::W2]);
      prefetch_tmap(&maps.m[RES::W2X2]);
#if SWIGLU_W2_PAIR_BOX2
      if constexpr (RES::W2P >= 0) prefetch_tmap(&maps.m[RES::W2P]);
      if constexpr (RES::W2PSF >= 0) prefetch_tmap(&maps.m[RES::W2PSF]);
#endif
#if SWIGLU_W2_TAIL_TMA1
      if constexpr (RES::W2TAIL_ON) {
        prefetch_tmap(&maps.m[RES::W2TAIL]);
        prefetch_tmap(&maps.m[RES::W2TAIL2]);
      }
#endif
#if HOP_MOE_TRIM
      prefetch_tmap(&maps.m[RES::W2T]);
#endif
      prefetch_tmap(&maps.m[RES::W2SF]);
      prefetch_tmap(&maps.m[RES::W2SFX2]);
      prefetch_tmap(&maps.m[RES::HQ_KT]);
      prefetch_tmap(&maps.m[RES::HQ_SF2]);
      prefetch_tmap(&maps.m[RES::HQ_SF]);
      prefetch_tmap(&maps.m[RES::HQ_A8]);
#endif
      if constexpr (XQ::counter >= 0) {
        cnt_wait(g.cnt + XQ::counter, XQ::x * XQ::y * XQ::z);
#ifdef WS_ON
        WS_PAT(L.stage_stamps + 2, 0, true) // wait-split: x_q counted
        #endif
      }
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
      ph[1] = gtime(); // x_q ready
#endif
#if !FRONT_PREFETCH_EARLY
      prefetch_tmap(&maps.m[RES::W13]);
      prefetch_tmap(&maps.m[RES::W13X2]);
#if HOP_MOE_TRIM
      prefetch_tmap(&maps.m[RES::W13T]);
      prefetch_tmap(&maps.m[RES::W13TX2]);
#endif
#if SWIGLU_W13_MT4_TMA1
      if constexpr (RES::MT4_TMA1) prefetch_tmap(&maps.m[RES::W13T4]);
#endif
      prefetch_tmap(&maps.m[RES::W13SF]);
      prefetch_tmap(&maps.m[RES::W13SFX2]);
      prefetch_tmap(&maps.m[RES::ZQ]);
      prefetch_tmap(&maps.m[RES::ZQ_KT]);
      prefetch_tmap(&maps.m[RES::ZQ_SF]);
      prefetch_tmap(&maps.m[RES::W2]);
      prefetch_tmap(&maps.m[RES::W2X2]);
#if SWIGLU_W2_PAIR_BOX2
      if constexpr (RES::W2P >= 0) prefetch_tmap(&maps.m[RES::W2P]);
      if constexpr (RES::W2PSF >= 0) prefetch_tmap(&maps.m[RES::W2PSF]);
#endif
#if SWIGLU_W2_TAIL_TMA1
      if constexpr (RES::W2TAIL_ON) {
        prefetch_tmap(&maps.m[RES::W2TAIL]);
        prefetch_tmap(&maps.m[RES::W2TAIL2]);
      }
#endif
#if HOP_MOE_TRIM
      prefetch_tmap(&maps.m[RES::W2T]);
#endif
      prefetch_tmap(&maps.m[RES::W2SF]);
      prefetch_tmap(&maps.m[RES::W2SFX2]);
      prefetch_tmap(&maps.m[RES::HQ_KT]);
      prefetch_tmap(&maps.m[RES::HQ_SF2]);
      prefetch_tmap(&maps.m[RES::HQ_SF]);
      prefetch_tmap(&maps.m[RES::HQ_A8]);
#endif
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_expect(rt.misc0, KT_LAT * SF_CHUNK);
      tma3(&maps.m[RES::ZQ_SF], rt.misc0, L.base + OFF_ZQ_SF, 0, 0, 0, EVICT_LAST);
#if SWIGLU_FRONT_WARP
    } else if constexpr (FRONT_WARP) {
      // (native_expert_front2) warp 2 polls every pair and builds the whole record (no CTA barrier); warp 1
      // copies the x_q scale chunks to tensor memory under that poll and both issuers wait for that copy, so
      // the barrier below publishes everything and no warp waits after it
      if (warp == 2) {
        swiglu_moe::poll_record_warp<RES>(buf_at<unsigned long long const>(g, PAIRS::buf));
#ifdef WS_ON
        WS_PAT(L.stage_stamps + 2, 31, lane == 0) // wait-split: every routing pair read
#endif
      } else if (warp == 1 || warp == 6) { // both issuers, as before the closing barrier
#if FRONT_CPSF_ELECT
        // (ar722 FRONT_CPSF_ELECT) warp-wide elect issue: same 40 cp_sf, order,
        // TMEM columns and misc0+16 commit, without the per-op ELECT loops.
        if (warp == 1) {
          uint32_t const tbu = (uint32_t)warp_same<true>((int)L.tb);
          uint32_t const baseu = (uint32_t)warp_same<true>((int)L.base);
          mbar_wait(rt.misc0, 0);
          fence_after();
          bool const one = issuer_lane<true>();
          if (one) {
#if FRONT_CP_SF_DESC
            // (ar724 FRONT_CP_SF_DESC) same 40 chunks/columns/order with one
            // descriptor: low gdesc field += 512 B >> 4 = 32 each chunk.
            uint64_t desc = mkdesc_sf(baseu + OFF_ZQ_SF);
            for (int kt = 0; kt < KT_LAT; kt++) {
              cp_sf_desc(tbu + swiglu_moe::TM_ZQ + 4 * kt, desc);
              desc += 32ull;
            }
#else
            for (int kt = 0; kt < KT_LAT; kt++) {
              cp_sf(tbu + swiglu_moe::TM_ZQ + 4 * kt, baseu + OFF_ZQ_SF + kt * SF_CHUNK);
            }
#endif
            tc_commit(rt.misc0 + 16);
          }
        }
        mbar_wait(rt.misc0 + 16, 0);
        fence_after();
#else
        if (warp == 1) {
          mbar_wait(rt.misc0, 0);
          fence_after();
          if (lane == 0) {
            for (int kt = 0; kt < KT_LAT; kt++) {
              cp_sf(L.tb + swiglu_moe::TM_ZQ + 4 * kt, L.base + OFF_ZQ_SF + kt * SF_CHUNK);
            }
            tc_commit(rt.misc0 + 16);
          }
        }
        mbar_wait(rt.misc0 + 16, 0);
        fence_after();
#endif
      }
    } else if (warp >= 2 && warp <= 5) { // one pair per epilogue thread, polled during the wait
#else
    } else if (warp >= 2 && warp <= 5) { // one pair per epilogue thread, polled during the wait
#endif
      unsigned long long const *pairs = buf_at<unsigned long long const>(g, PAIRS::buf);
      for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
        swiglu_moe::poll_route_pair<RES>(pairs, i);
      }
#if SWIGLU_FRONT_HOIST >= 2
      // NPAIR <= 32 puts every pair and the record's six threads in warp 2, so the
      // record is built here, inside the wait, under a warp barrier instead of the
      // CTA's; the CTA barrier below publishes it.
      if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
        __syncwarp();
        swiglu_moe::build_route_record<RES, 64, false>(group);
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
        if (lane < RES::K) { // the same six lanes; their sel() is already visible
          int const k = lane;
          int ordinal = 0;
#pragma unroll
          for (int j = 0; j < RES::K; ++j) ordinal += RES::sel()[j] < RES::sel()[k];
          pair_of_id_rank[ordinal] = k;
        }
        __syncwarp();
#endif
      }
#endif
    }
#if SWIGLU_FRONT_NAMED
    if constexpr (FRONT_WARP) {
      // (E3) warps 0 (x_q wait/ring re-init/TMA/queue), 1 (x_q scale copy to TMEM), 2 (record builder) and 7 (second
      // loader, whose proxy fence below must follow the front's acquire) meet on a 128-thread named barrier; id 4
      // is unused by every static task type. The issuers and epilogue warps take the front state from qfull/qfull7
      // (release/acquire) or misc0+16, so no CTA-wide barrier is needed.
      if (warp < 3 || warp == 7) {
        asm volatile("bar.sync 4, 128;" ::: "memory");
      }
    } else {
      __syncthreads();
    }
#else
    __syncthreads();
#endif
#if SWIGLU_FENCE_TRIM && SWIGLU_FRONT_WARP
    if constexpr (FRONT_WARP) {
      if (threadIdx.x == 224) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
    } else {
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#else
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
#if SWIGLU_FRONT_WARP
    // (native_expert_front2) the barrier above is the whole front: it publishes the ring, the record and the x_q
    // scales in tensor memory, and no warp waits for anything more before its queue
    if constexpr (FRONT_WARP) {
      if (threadIdx.x == 0) {
#ifdef WS_ON
        WS_PAT(L.stage_stamps + 2, 2, true) // wait-split: the routing record built
#endif
        hmk[0] = gtime(); // record built, scale chunks in tensor memory (both before the barrier)
        hmk[1] = hmk[0];
        hmk[2] = hmk[0]; // close: the barrier above
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
        ph[2] = hmk[2];
        ph[3] = hmk[2];
        swk[0] = hmk[0];
        swk[1] = hmk[0];
        swk[2] = hmk[0];
        swk[3] = hmk[0];
#endif
      }
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
      if (threadIdx.x == 0 && L.stage_stamps) L.stage_stamps[0] = hmk[0];
#endif
      L.ring_relaid = true;
    } else {
#endif
#if SWIGLU_FRONT_HOIST >= 2
    if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
      if (threadIdx.x == 0) hmk[0] = gtime(); // record built inside the wait
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
      if (threadIdx.x == 0 && L.stage_stamps) L.stage_stamps[0] = hmk[0];
#endif
    } else
#endif
    {
      if constexpr (RES::MEGA_ROUTE) {
        swiglu_moe::build_route_record<RES>(group);
      } else {
        build_table<RES>();
      }
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
      if constexpr (RES::MEGA_ROUTE) {
        if (threadIdx.x < RES::K) {
          int const k = threadIdx.x;
          int ordinal = 0;
#pragma unroll
          for (int j = 0; j < RES::K; ++j) ordinal += RES::sel()[j] < RES::sel()[k];
          pair_of_id_rank[ordinal] = k;
        }
        __syncthreads();
      }
#endif
      if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
    if (threadIdx.x == 0 && L.stage_stamps) L.stage_stamps[0] = hmk[0];
#endif
    }
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
    // Publish zeros for the three remote rows on every replay, as the serial
    // path does: after the record, by every thread, with its own barrier.
    auto *const rows = reinterpret_cast<float4 *>(buf_at<float>(g, SELF::buf));
    constexpr int VEC = RES::LAT / 4;
    for (int i = tk.x * blockDim.x + threadIdx.x; i < 3 * VEC;
         i += (int)gridDim.x * blockDim.x) {
      int const ordinal = 2 * (i / VEC) + (group ^ 1);
      int const k = RES::MEGA_ROUTE ? pair_of_id_rank[ordinal] : ordinal;
      rows[k * VEC + i % VEC] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#endif
    mbar_wait(rt.misc0, 0);
    if (threadIdx.x == 0) {
#ifdef WS_ON
      WS_PAT(L.stage_stamps + 2, 3, true) // wait-split: x_q's scale chunks landed
#endif
      hmk[1] = gtime(); // x_q scale chunks landed
    }
    fence_after();
    if (warp == 1 && lane == 0) {
#if FRONT_CP_SF_DESC
      uint64_t desc = mkdesc_sf(L.base + OFF_ZQ_SF);
      for (int kt = 0; kt < KT_LAT; kt++) {
        cp_sf_desc(L.tb + swiglu_moe::TM_ZQ + 4 * kt, desc);
        desc += 32ull;
      }
#else
      for (int kt = 0; kt < KT_LAT; kt++) {
        cp_sf(L.tb + swiglu_moe::TM_ZQ + 4 * kt, L.base + OFF_ZQ_SF + kt * SF_CHUNK);
      }
#endif
      tc_commit(rt.misc0 + 16);
    }
    mbar_wait(rt.misc0 + 16, 0);
    fence_after();
    __syncthreads();
    L.ring_relaid = true;
    if (threadIdx.x == 0) {
#ifdef WS_ON
      WS_PAT(L.stage_stamps + 2, 4, true) // wait-split: the front's closing barrier (the queue opens)
#endif
      hmk[2] = gtime(); // closing barrier
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
      ph[2] = hmk[2]; // the switch tail: record + scale TMA + closing barrier
      ph[3] = hmk[2];
      swk[0] = hmk[0]; // record built
      swk[1] = hmk[1]; // scale TMA landed
      swk[2] = hmk[2]; // close
      swk[3] = hmk[2];
#endif
    }
#if SWIGLU_FRONT_WARP
    }
#endif
  }
#endif // SWIGLU_FRONT_HOIST
#if defined(STATIC_TIMING_BUILD) && defined(MOE_FRONT_STAMPS)
  if (threadIdx.x == 0 && L.stage_stamps) {
    L.stage_stamps[1] = gtime();
  }
#define MOE_RD_STAMPS nullptr
#else
#define MOE_RD_STAMPS L.stage_stamps
#endif
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
#define MOE_OUT_ARGS , &out_lo, &out_hi, &out_f
#else
#define MOE_OUT_ARGS , nullptr, nullptr, nullptr
#endif
#if SWIGLU_FRONT_WARP
  // (native_expert_front2) with the warp-built front nothing is left to join: this barrier would only couple the
  // loaders to the slower warps again
  if constexpr (!FRONT_WARP) {
    if (threadIdx.x == 0) {
    }
    __syncthreads();
  }
#else
  if (threadIdx.x == 0) {
  }
  __syncthreads();
#endif
  swiglu_moe::run_dynamic<RES
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
                         , slot_at<BUF_SLOTS, 2>()
#endif
                         >(g,
                               maps,
                               buf_at<float>(g, SELF::buf),
                               L.base,
                               L.tb,
                               L.gl,
                               L.gi0,
                               L.gi1,
                               L.wt STAGE_STAMP_ARG(MOE_RD_STAMPS)
                                   MOE_OUT_ARGS
                                       W13_PROBE_ARG WS_ARG(L.stage_stamps + 2));
#undef MOE_RD_STAMPS
#undef MOE_OUT_ARGS
  if (threadIdx.x == 0) {
    g.stamps[sm_id * NSTAMP + STAMP_TASK1] = gtime();
#ifdef WS_ON
    WS_PAT(L.stage_stamps + 2, 5, true) // wait-split: run_dynamic returned for thread 0 (its entries served)
#endif
#if defined(STATIC_SWIGLU_PHASE) && STATIC_SWIGLU_PHASE
    ph[4] = gtime(); // MMA + epilogue done
    // (B66) STATIC_SWIGLU_PHASE=2: every SM prints, so the per-SM split is available and the work-only
    // lower bound (sum(run_dynamic)/NSM) can be told apart from the busy figure that also counts wait_xq.
    // The print happens after ph[] is taken, so the measured values are unaffected.
    if (STATIC_SWIGLU_PHASE >= 2 || sm_id < 8)
      // (13.ar.185) the entry block and its family come out on the SAME line as the phases, through the two out-params
      // run_dynamic fills: joining a phase dump against a separate entry run cannot work, because the slow CTA is
      // mobile between runs (13.ar.183), and a printf inside the measured region perturbs it badly (426 us for a 24 us
      // node). This printf runs after ph[] is taken, so the numbers above are untouched.
      printf("[swigluph] sm=%d e=%d..%d f=%d wait_xq=%llu switch=%llu table=%llu mma=%llu "
             "total=%llu d=%llu,%llu,%llu,%llu w13=%llu,%llu (ns)\n", sm_id, out_lo, out_hi, out_f,
             ph[1] - ph[0], ph[2] - ph[1], ph[3] - ph[2], ph[4] - ph[3], ph[4] - ph[0],
             swk[0] - ph[1], swk[1] - swk[0], swk[2] - swk[1], swk[3] - swk[2],
             w13mk[2] ? 0ull : (w13mk[1] > w13mk[0] ? w13mk[1] - w13mk[0] : 0ull),
             w13mk[2] ? 0ull : (ph[4] > w13mk[1] ? ph[4] - w13mk[1] : 0ull));
#endif
  }
  __syncthreads();
#if MOE_SLEEP_NS > 0
  __nanosleep(MOE_SLEEP_NS);   // every thread: uniform, so no barrier is needed here
#endif
#ifdef WS_ON
  WS_PAT(L.stage_stamps + 2, 6, threadIdx.x == 0) // wait-split: every warp done with its entries
#endif
  if (threadIdx.x == 0) {
    cnt_add(g.cnt + SELF::counter, 1); // this SM's routed rows are written
#ifdef WS_ON
    WS_PAT(L.stage_stamps + 2, 7, true) // wait-split: this SM's count issued
#endif
  }
}

// (DSV41_MOE_SLOT) The expert node as a kernel of its own. The plan declares this node's grid as the entry upper bound
// -- min(E, T K) experts x (MT13 + OT2) entries, a number from the routing's shape rather than from the GPU's SM count --
// and every CTA runs the entries of its own contiguous block of the plan order (run_swiglu_moe_experts' [idx_lo,
// idx_hi)), read off blockIdx alone. Nothing is claimed, so the dispatch is identical in every launch.
//
// Mega splits the same work into gemm1 and gemm2 kernels and reads its route table with blockIdx (gemm1.cu:
// n_tile = blockIdx.y). Here the kernel boundary plays the part Mega's split plays: the layer is cut at this node, so
// the kernel before it has finished every W13 it owns before this one reads h_q, and the kernel after it starts only once
// this one has written every routed row. The in-kernel per-slot h_q counters only order W13 ahead of W2 inside this
// launch; the plan order puts every W13 entry before every W2 entry, and this kernel's block order follows the plan, so
// a W2 CTA is dispatched no earlier than the W13 CTAs it waits on -- the condition that keeps the wait finite when the
// grid is wider than the GPU.
//
// Requires the serving build (-DSTATIC_RESET_IN_KERNEL: the kernel before this one ran the resets and advanced the
// generation) and stream ordering (PDL off), as the layer's other staged kernels do.
template <class NODE, class PARAMS, class BUF_SLOTS, class MAP_SLOTS, class... INPUTS>
__global__ void __launch_bounds__(256, 1) moe_stage_kernel(const __grid_constant__ Maps maps, G g) {
  KernelLocals L;
  kernel_resume(g, L, (int)blockIdx.x % NSM);   // sm_id: the CTA prologue's index (the stamps' is diagnostic)
  StaticTask tk{};
  tk.node = 0;
  tk.x = (int)blockIdx.x;
  run_swiglu_moe_experts<NODE, PARAMS, BUF_SLOTS, MAP_SLOTS, INPUTS...>(maps, g, L, tk);
  kernel_end(g, L);
}

// dynamic shared memory: the ring, then Smem's
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class XQ,
          class PAIRS,
          class... REST>
constexpr int smem_swiglu_moe_experts() {
  return swiglu_moe::Smem<
      SwigluSlotsOf<SELF, PARAMS, BUF_SLOTS, MAP_SLOTS, XQ, PAIRS>>::BYTES;
}

// (DSV41_MOE_SLOT) the dedicated stage's dynamic shared memory: the same ring, sized from the same arguments
template <class SELF, class PARAMS, class BUF_SLOTS, class MAP_SLOTS, class XQ, class PAIRS, class... REST>
constexpr int smem_moe_stage() {
  return smem_launch_bytes(smem_swiglu_moe_experts<SELF, PARAMS, BUF_SLOTS, MAP_SLOTS, XQ, PAIRS, REST...>());
}

} // namespace static_mk
