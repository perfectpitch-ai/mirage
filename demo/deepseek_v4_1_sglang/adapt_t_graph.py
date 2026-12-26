"""Device-side adaptive verify (patch 03 + patch 04; used with DSV41_ADAPT_VERIFY=1, runtime rows with
DSV41_ADAPT_RUNTIME_ROWS=1).

Patch 03 appended a 1-thread Triton decision kernel after `_AdaptScorer.run()`'s ~15 small torch ops in
the captured draft tail graph.  Patch 04 fuses the whole confidence-head scorer and that decision into
ONE Triton kernel, `_adapt_fused_kernel`, launched by `launch_fused_scorer` from `_AdaptScorer.run()`.
It reproduces the reference arithmetic (patch 01's torch ops / checkpoint forward_head):

    x[k,hid] = bf16( ((h_pre[k,0]*so[k,0,hid] + h_pre[k,1]*so[k,1,hid])
                       + h_pre[k,2]*so[k,2,hid]) + h_pre[k,3]*so[k,3,hid] )   # fp32, bf16 round, to fp32
    emb[k,:] = markov_head.embed[ids[k]]                                      # fp32; ids=[anchor,d0,d1,d2,d3]
    conf[k]  = dot(cat(x[k], emb[k]), confidence_head.proj.weight)            # fp32
    score    = conf[3] (MODE 0) | min(conf[0..3]) (MODE 1) | mean(conf[0..3]) (MODE 2)

Rows k=0..3 are always computed (every score mode reads conf[0..3] only).  POLICY>=4 (tmix4/tmix4s)
also computes row k=4 inside the same kernel (no extra launch): x[4] from h_pre[4] and so5[4],
emb[4] from markov_head.embed[dt[3]] (the draft token d3 at row 4's input), conf[4], and the per-row
hidden/embedding dot split hd[k]=dot(x[k],wconf[:HID]), ed[k]=dot(emb[k],wconf[HID:]) plus
xnorm[k]=||x[k]|| for k=0..3.  so5 is the bf16 view [5, HC, HID] of the draft stage-2 streams_out,
h_pre is [5, HC] fp32, markov embed is [vocab, 256] fp32, wconf is [HID + 256] fp32.

With DECIDE=1 the same launch performs patch 03's threshold/force decision over the score:
  * rows_dev[0] = T        -- live rows read by every target MoE topk_route (RT_ROWS; idle rows COPY0)
  * cap_dev[0]  = T - 1    -- max accepted draft for the postn device state kernel (patch 02)
  * t_host      = T        -- mapped-pinned host int32 (written through the device pointer in THOST_PTR)
Legacy (POLICY=0): T = (finite(score) & score <= THR) ? T_LOW : T_HIGH, overridden by FORCE.
New default-off policies (DSV41_ADAPT_POLICY=t4|t2t4 in e2e_decode.py; need runtime rows and
conf_mean03; calibrated on the 80-block opt320/opt437 trace so every lowered-T block is lossless,
i.e. correct_drafts <= T-1; NaN/guard miss keeps T_HIGH):
  * POLICY=1 (t4):   T=4 iff mean03 <= T4_THR and conf[1] <= T4_C1_MAX, else T_HIGH.
  * POLICY=2 (t2t4): T=2 iff mean03 <= T2_THR and conf[1] <= T2_C1_MAX;
                     else T=4 iff mean03 <= T4_THR and conf[1] <= T4_C1_MAX;
                     else T_HIGH.  T=2 uses rows_dev=2/cap_dev=1: target rows 0..1 are the
                     only live MoE rows (topk_route RT_ROWS=2 COPY0), so row 0 predicts d0 and
                     row 1 predicts the bonus token after d0; emitted ids stay golden iff the
                     block's true correct_drafts <= 1 (T=4 lossless iff <= 3).
  * POLICY=3 (tmix): lossless precedence policy over T in {1,2,3,4,5,6}, calibrated on the clean
                     80-block T=6 confidence dump (conf_opt320, accept_k): every lowered-T rule is
                     lossless on that trace (correct_drafts <= T-1) and has a >= 0.08 confidence
                     margin to the nearest violating block. Rules in precedence order (first match):
                       T1 c0<=-0.25
                       T2 (mean03<=0.85 & c1<=0.85 & c3>=-1.0) | (c1<=-0.50)
                       T3 mean03<=0.85 & c1<=1.30 & c2<=-0.60 & c0<=0.0
                       T4 c0<=0.20 & mean03<=0.85 & c1<=1.50
                       T5 mean03<=0.90 & c1<=1.50
                       T2 c3<=-0.642
                       T5 c3<=-0.373
                       T2 1.5*c1+c3<=0.477
                       T5 2*c2+c3<=-0.953
                       T1 2*c0-0.5*c1<=0.797 & c1>=1.30
                     else T_HIGH.  Encoded as reverse-order tl.where so earlier rules win.
  * POLICY=4 (tmix4) / POLICY=5 (tmix4s): tmix rules above, then row4/cheap-feature pair rules that
                     fire ONLY on blocks tmix leaves at T_HIGH (so every existing tmix T choice is
                     bit-exact).  Requires dt to have >= 4 entries (dt[3] = d3 is row 4's embed id).
                     Features (all computed in this kernel, no extra launch): c0..c4; hd0..hd4 =
                     hidden dot split; ed0..ed3 = embedding dot split (ed_mean4 = mean ed0..ed3);
                     xn0..xn3 = ||x[k]||.  Calibrated on conf_opt320 (clean T=6 80-block dump);
                     zero violations on clean and shifted (conf80) traces; see SPEC.md for margins.
                     Rules in precedence order (T1 -> T5, gated on t == T_HIGH):
                       T1  hd3<=-0.401 & xn1<=10.3
                       T2  c0<=2.47 & c4-c3<=-1.63
                       T2  logsig5<=-0.907 & hd4>=0.44
                       T3  xn3<=8.26 & ed_mean4>=1.37
                       T3  c0>=2.47 & xn0<=13.7
                       T4  c2>=5.65 & c4<=0.603
                       T4  c2<=2.65 & c4-c3>=0.767
                       T4  hd3<=1.26 & xn2>=15.4                     (POLICY=4 only)
                       T4  min4<=0.0556 & hd0>=7.97
                       T5  c2>=4.09 & hd4<=0.44
                       T5  mean4<=3.69 & max5>=8.43
                       T5  c2<=1.43 & logsig5>=-1.30                 (POLICY=4 only)
                     where logsig5 = sum_{k=0..4} log(sigmoid(c_k)).  POLICY=5 drops the two
                     lowest-margin pairs (T4 hd3/xn2 and T5 c2/logsig5); non-finite features -> T=6.
  * POLICY=6 (tmix5): tmix rules + tmix4s' 10 row4 pair rules (T4c/T5c omitted) + six extra
                     lossless rules that may also lower a block tmix/tmix4s already placed at
                     T in {3,4,5} (they take t = min(t, T_new)).  New features computed in the
                     same launch: edot_mean4 = mean(ed0..ed3) (already present for tmix4), embed
                     row norms en0v=||emb[anchor]||, en1v=||emb[d0]||, en4v=||emb[d3]||, and
                     dup5 = at least two of the five drafts d0..d4 (DT[0..4]) are equal.
                     Calibrated on the clean conf_opt320 trace plus the shifted b9/b10 labels;
                     zero violations.  Thresholds are midpoints between the selected block(s) and
                     the nearest violating block satisfying the other literals (SPEC.md):
                       T5  xn0v>=27.065 & ed3<=0.1565
                       T4  hd3<=1.8385 & en0v>=8.4724 & en1v>=10.0169
                       T4  c2<=1.6198 & ed4>=0.5122 & (c3-c2)<=-0.8241
                       T3  dup5 & ed2<=1.2152
                       T3  ed4>=2.1844 & ed_mean4<=0.4790
                       T2  en4v<=6.1508 & ls5<=-2.5654
                     Non-finite new features -> no extra rule fires (T stays tmix4s).

FORCE in {1,2,3,4,5,6} (2 only with POLICY=2; any T with POLICY in {3,4,5,6}) overrides the policy for A/B.
With WRITE_SCORE_HOST=1 the score itself is stored to the mapped-pinned host float32 scalar through
SCORE_HOST_PTR (an int64 tensor holding the device pointer), so the captured tail graph needs no D2H
copy node either: one kernel launch per block, no host sync, no allocations at launch.

`t_host` is read by the host after the existing verify synchronize: no host wait for the draft tail,
no D2H copy node, no extra sync.  The kernel is launched while the tail graph is captured (and once
eagerly during its warm-up), so there is no host kernel launch per block either.

`DeviceDecision` stays for compatibility: in fused mode (`fused=True`, the patch-04 runtime path) the
decision is already inside `_AdaptScorer.run()`'s fused kernel and `DeviceDecision.launch()` is a
no-op; with `fused=False` it still launches the standalone 1-thread `_adapt_decide_kernel` (patch 03).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _adapt_fused_kernel(H_PRE, SO5, MW1, WCONF, ANCHOR, DT,
                        SCORE_DEV, SCORE_HOST_PTR, ROWS_PTR, CAP_PTR, THOST_PTR,
                        HID: tl.constexpr, HC: tl.constexpr, EMB: tl.constexpr,
                        BLOCK: tl.constexpr, MODE: tl.constexpr,
                        DECIDE: tl.constexpr, WRITE_SCORE_HOST: tl.constexpr,
                        THR: tl.constexpr, FORCE: tl.constexpr,
                        T_HIGH: tl.constexpr, T_LOW: tl.constexpr,
                        POLICY: tl.constexpr, T2_THR: tl.constexpr, T2_C1_MAX: tl.constexpr,
                        T4_THR: tl.constexpr, T4_C1_MAX: tl.constexpr):
    # rows 0..3 (anchor, d0, d1, d2); every score mode reads conf[0..3] only
    offs = tl.arange(0, BLOCK)
    eoffs = tl.arange(0, EMB)
    # h_pre[k, j] fp32, k=0..3, j=0..3 (HC == 4)
    h00 = tl.load(H_PRE + (0 * HC + 0))
    h01 = tl.load(H_PRE + (0 * HC + 1))
    h02 = tl.load(H_PRE + (0 * HC + 2))
    h03 = tl.load(H_PRE + (0 * HC + 3))
    h10 = tl.load(H_PRE + (1 * HC + 0))
    h11 = tl.load(H_PRE + (1 * HC + 1))
    h12 = tl.load(H_PRE + (1 * HC + 2))
    h13 = tl.load(H_PRE + (1 * HC + 3))
    h20 = tl.load(H_PRE + (2 * HC + 0))
    h21 = tl.load(H_PRE + (2 * HC + 1))
    h22 = tl.load(H_PRE + (2 * HC + 2))
    h23 = tl.load(H_PRE + (2 * HC + 3))
    h30 = tl.load(H_PRE + (3 * HC + 0))
    h31 = tl.load(H_PRE + (3 * HC + 1))
    h32 = tl.load(H_PRE + (3 * HC + 2))
    h33 = tl.load(H_PRE + (3 * HC + 3))
    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK], dtype=tl.float32)
    if POLICY == 4 or POLICY == 5 or POLICY == 6:
        # (tmix4) row 4 (input d3, predicts draft d4) + xnorm accumulators for rows 0..3
        h40 = tl.load(H_PRE + (4 * HC + 0))
        h41 = tl.load(H_PRE + (4 * HC + 1))
        h42 = tl.load(H_PRE + (4 * HC + 2))
        h43 = tl.load(H_PRE + (4 * HC + 3))
        acc4 = tl.zeros([BLOCK], dtype=tl.float32)
        xn0 = tl.zeros([BLOCK], dtype=tl.float32)
        xn1 = tl.zeros([BLOCK], dtype=tl.float32)
        xn2 = tl.zeros([BLOCK], dtype=tl.float32)
        xn3 = tl.zeros([BLOCK], dtype=tl.float32)
    # hidden-state dot: x = bf16(sum_j h_pre*streams_out), read at fp32, dot wconf[0:HID]
    for k0 in tl.static_range(0, HID, BLOCK):
        idx = k0 + offs
        w = tl.load(WCONF + idx)
        b = (0 * HC) * HID
        p0 = tl.load(SO5 + b + 0 * HID + idx).to(tl.float32)
        p1 = tl.load(SO5 + b + 1 * HID + idx).to(tl.float32)
        p2 = tl.load(SO5 + b + 2 * HID + idx).to(tl.float32)
        p3 = tl.load(SO5 + b + 3 * HID + idx).to(tl.float32)
        # left-assoc sum, same order as the reference torch.add chain
        s = ((h00 * p0 + h01 * p1) + h02 * p2) + h03 * p3
        if POLICY == 4 or POLICY == 5 or POLICY == 6:
            x0f = s.to(tl.bfloat16).to(tl.float32)
            acc0 += x0f * w
            xn0 += x0f * x0f
        else:
            acc0 += s.to(tl.bfloat16).to(tl.float32) * w
        b = (1 * HC) * HID
        p0 = tl.load(SO5 + b + 0 * HID + idx).to(tl.float32)
        p1 = tl.load(SO5 + b + 1 * HID + idx).to(tl.float32)
        p2 = tl.load(SO5 + b + 2 * HID + idx).to(tl.float32)
        p3 = tl.load(SO5 + b + 3 * HID + idx).to(tl.float32)
        s = ((h10 * p0 + h11 * p1) + h12 * p2) + h13 * p3
        if POLICY == 4 or POLICY == 5 or POLICY == 6:
            x1f = s.to(tl.bfloat16).to(tl.float32)
            acc1 += x1f * w
            xn1 += x1f * x1f
        else:
            acc1 += s.to(tl.bfloat16).to(tl.float32) * w
        b = (2 * HC) * HID
        p0 = tl.load(SO5 + b + 0 * HID + idx).to(tl.float32)
        p1 = tl.load(SO5 + b + 1 * HID + idx).to(tl.float32)
        p2 = tl.load(SO5 + b + 2 * HID + idx).to(tl.float32)
        p3 = tl.load(SO5 + b + 3 * HID + idx).to(tl.float32)
        s = ((h20 * p0 + h21 * p1) + h22 * p2) + h23 * p3
        if POLICY == 4 or POLICY == 5 or POLICY == 6:
            x2f = s.to(tl.bfloat16).to(tl.float32)
            acc2 += x2f * w
            xn2 += x2f * x2f
        else:
            acc2 += s.to(tl.bfloat16).to(tl.float32) * w
        b = (3 * HC) * HID
        p0 = tl.load(SO5 + b + 0 * HID + idx).to(tl.float32)
        p1 = tl.load(SO5 + b + 1 * HID + idx).to(tl.float32)
        p2 = tl.load(SO5 + b + 2 * HID + idx).to(tl.float32)
        p3 = tl.load(SO5 + b + 3 * HID + idx).to(tl.float32)
        s = ((h30 * p0 + h31 * p1) + h32 * p2) + h33 * p3
        if POLICY == 4 or POLICY == 5 or POLICY == 6:
            x3f = s.to(tl.bfloat16).to(tl.float32)
            acc3 += x3f * w
            xn3 += x3f * x3f
            # row 4 hidden state (input d3, predicts draft d4)
            b = (4 * HC) * HID
            q0 = tl.load(SO5 + b + 0 * HID + idx).to(tl.float32)
            q1 = tl.load(SO5 + b + 1 * HID + idx).to(tl.float32)
            q2 = tl.load(SO5 + b + 2 * HID + idx).to(tl.float32)
            q3 = tl.load(SO5 + b + 3 * HID + idx).to(tl.float32)
            s4 = ((h40 * q0 + h41 * q1) + h42 * q2) + h43 * q3
            acc4 += s4.to(tl.bfloat16).to(tl.float32) * w
        else:
            acc3 += s.to(tl.bfloat16).to(tl.float32) * w
    # markov embeddings: ids = [anchor, dt[0], dt[1], dt[2]] for rows 0..3
    id0 = tl.load(ANCHOR)
    id1 = tl.load(DT + 0)
    id2 = tl.load(DT + 1)
    id3 = tl.load(DT + 2)
    we = tl.load(WCONF + HID + eoffs)
    e0 = tl.load(MW1 + id0 * EMB + eoffs)
    e1 = tl.load(MW1 + id1 * EMB + eoffs)
    e2 = tl.load(MW1 + id2 * EMB + eoffs)
    e3 = tl.load(MW1 + id3 * EMB + eoffs)
    if POLICY == 4 or POLICY == 5 or POLICY == 6:
        # (tmix4) row 4 uses embed[dt[3]] = embed[d3]; keep hd/ed splits and xnorm features
        id4 = tl.load(DT + 3)
        e4 = tl.load(MW1 + id4 * EMB + eoffs)
        if POLICY == 6:
            # (tmix5) d4 id (DT[4]) for the duplicate-draft feature + embed row norms
            id5 = tl.load(DT + 4)
            dup5 = ((id2 == id1) | (id3 == id1) | (id3 == id2)
                    | (id4 == id1) | (id4 == id2) | (id4 == id3)
                    | (id5 == id1) | (id5 == id2) | (id5 == id3) | (id5 == id4))
            en0v = tl.sqrt(tl.sum(e0 * e0, axis=0))
            en1v = tl.sqrt(tl.sum(e1 * e1, axis=0))
            en4v = tl.sqrt(tl.sum(e4 * e4, axis=0))
        hd0 = tl.sum(acc0, axis=0)
        hd1 = tl.sum(acc1, axis=0)
        hd2 = tl.sum(acc2, axis=0)
        hd3 = tl.sum(acc3, axis=0)
        hd4 = tl.sum(acc4, axis=0)
        ed0 = tl.sum(e0 * we, axis=0)
        ed1 = tl.sum(e1 * we, axis=0)
        ed2 = tl.sum(e2 * we, axis=0)
        ed3 = tl.sum(e3 * we, axis=0)
        ed4 = tl.sum(e4 * we, axis=0)
        c0 = hd0 + ed0
        c1 = hd1 + ed1
        c2 = hd2 + ed2
        c3 = hd3 + ed3
        c4 = hd4 + ed4
        xn0v = tl.sqrt(tl.sum(xn0, axis=0))
        xn1v = tl.sqrt(tl.sum(xn1, axis=0))
        xn2v = tl.sqrt(tl.sum(xn2, axis=0))
        xn3v = tl.sqrt(tl.sum(xn3, axis=0))
    else:
        c0 = tl.sum(acc0, axis=0) + tl.sum(e0 * we, axis=0)
        c1 = tl.sum(acc1, axis=0) + tl.sum(e1 * we, axis=0)
        c2 = tl.sum(acc2, axis=0) + tl.sum(e2 * we, axis=0)
        c3 = tl.sum(acc3, axis=0) + tl.sum(e3 * we, axis=0)
    if MODE == 0:
        s = c3
    elif MODE == 1:
        # reference torch.minimum chain propagates NaN; PTX min may not, so restore it explicitly
        nan_any = (c0 != c0) | (c1 != c1) | (c2 != c2) | (c3 != c3)
        s = tl.minimum(tl.minimum(tl.minimum(c0, c1), c2), c3)
        s = tl.where(nan_any, float("nan"), s)
    else:
        s = ((c0 + c1) + c2) + c3
        s = s * 0.25
    tl.store(SCORE_DEV, s)
    if WRITE_SCORE_HOST == 1:
        shp = tl.load(SCORE_HOST_PTR).to(tl.pointer_type(tl.float32))
        tl.store(shp, s)
    if DECIDE == 1:
        finite = (s == s) & (s > -3.0e38) & (s < 3.0e38)
        if POLICY == 0:
            t = tl.where(finite & (s <= THR), T_LOW, T_HIGH)
        elif POLICY == 3 or POLICY == 4 or POLICY == 5 or POLICY == 6:
            # (tmix) lossless precedence policy labelled by T (see the module docstring); apply the
            # rules in reverse precedence with tl.where so the earlier rule wins.  Thresholds were
            # calibrated on the clean 80-block T=6 confidence dump (conf_opt320); every lowered-T
            # block has correct_drafts <= T-1 and a >= 0.08 confidence margin to any violation block.
            s_mean = (((c0 + c1) + c2) + c3) * 0.25
            finite_m = (s_mean == s_mean) & (s_mean > -3.0e38) & (s_mean < 3.0e38)
            ok10 = finite_m & ((2.0 * c0 - 0.5 * c1) <= 0.797) & (c1 >= 1.30)
            ok9 = finite_m & ((2.0 * c2 + c3) <= -0.953)
            ok8 = finite_m & ((1.5 * c1 + c3) <= 0.477)
            ok7 = finite_m & (c3 <= -0.373)
            ok6 = finite_m & (c3 <= -0.642)
            ok5 = finite_m & (s_mean <= 0.90) & (c1 <= 1.50)
            ok4x = finite_m & (c0 <= 0.20) & (s_mean <= 0.85) & (c1 <= 1.50)
            ok3 = finite_m & (s_mean <= 0.85) & (c1 <= 1.30) & (c2 <= -0.60) & (c0 <= 0.0)
            ok2 = finite_m & (((s_mean <= 0.85) & (c1 <= 0.85) & (c3 >= -1.0)) | (c1 <= -0.50))
            ok1 = finite_m & (c0 <= -0.25)
            t = tl.where(finite_m, T_HIGH, T_HIGH)
            t = tl.where(ok10, 1, t)
            t = tl.where(ok9, 5, t)
            t = tl.where(ok8, 2, t)
            t = tl.where(ok7, 5, t)
            t = tl.where(ok6, 2, t)
            t = tl.where(ok5, 5, t)
            t = tl.where(ok4x, 4, t)
            t = tl.where(ok3, 3, t)
            t = tl.where(ok2, 2, t)
            t = tl.where(ok1, 1, t)
            if POLICY == 4 or POLICY == 5 or POLICY == 6:
                # (tmix4/tmix4s) row4 / cheap-feature pair rules.  Fire only when tmix left T_HIGH,
                # so every tmix-selected T is bit-exact.  Features (all from this kernel's rows):
                # c0..c4, hd0..hd4/ed0..ed4 dot splits, xn0..xn3 hidden norms, logsig5.
                ls5 = ((-tl.log(1.0 + tl.exp(-c0))) + (-tl.log(1.0 + tl.exp(-c1)))
                       + (-tl.log(1.0 + tl.exp(-c2))) + (-tl.log(1.0 + tl.exp(-c3)))
                       + (-tl.log(1.0 + tl.exp(-c4))))
                c43 = c4 - c3
                mean4 = s_mean
                min4 = tl.minimum(tl.minimum(c0, c1), tl.minimum(c2, c3))
                max5 = tl.maximum(tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3)), c4)
                ed_mean4 = ((ed0 + ed1) + ed2 + ed3) * 0.25
                fin4 = ((c0 > -3.0e38) & (c0 < 3.0e38) & (c1 > -3.0e38) & (c1 < 3.0e38)
                        & (c2 > -3.0e38) & (c2 < 3.0e38) & (c3 > -3.0e38) & (c3 < 3.0e38)
                        & (c4 > -3.0e38) & (c4 < 3.0e38)
                        & (hd0 > -3.0e38) & (hd0 < 3.0e38) & (hd3 > -3.0e38) & (hd3 < 3.0e38)
                        & (hd4 > -3.0e38) & (hd4 < 3.0e38)
                        & (ed0 > -3.0e38) & (ed0 < 3.0e38) & (ed1 > -3.0e38) & (ed1 < 3.0e38)
                        & (ed2 > -3.0e38) & (ed2 < 3.0e38) & (ed3 > -3.0e38) & (ed3 < 3.0e38)
                        & (xn0v > -3.0e38) & (xn0v < 3.0e38) & (xn1v > -3.0e38) & (xn1v < 3.0e38)
                        & (xn2v > -3.0e38) & (xn2v < 3.0e38) & (xn3v > -3.0e38) & (xn3v < 3.0e38))
                t = tl.where(fin4 & (t == T_HIGH) & (hd3 <= -0.401) & (xn1v <= 10.3), 1, t)
                t = tl.where(fin4 & (t == T_HIGH) & (c0 <= 2.47) & (c43 <= -1.63), 2, t)
                t = tl.where(fin4 & (t == T_HIGH) & (ls5 <= -0.907) & (hd4 >= 0.44), 2, t)
                t = tl.where(fin4 & (t == T_HIGH) & (xn3v <= 8.26) & (ed_mean4 >= 1.37), 3, t)
                t = tl.where(fin4 & (t == T_HIGH) & (c0 >= 2.47) & (xn0v <= 13.7), 3, t)
                t = tl.where(fin4 & (t == T_HIGH) & (c2 >= 5.65) & (c4 <= 0.603), 4, t)
                t = tl.where(fin4 & (t == T_HIGH) & (c2 <= 2.65) & (c43 >= 0.767), 4, t)
                if POLICY == 4:
                    t = tl.where(fin4 & (t == T_HIGH) & (hd3 <= 1.26) & (xn2v >= 15.4), 4, t)
                t = tl.where(fin4 & (t == T_HIGH) & (min4 <= 0.0556) & (hd0 >= 7.97), 4, t)
                t = tl.where(fin4 & (t == T_HIGH) & (c2 >= 4.09) & (hd4 <= 0.44), 5, t)
                t = tl.where(fin4 & (t == T_HIGH) & (mean4 <= 3.69) & (max5 >= 8.43), 5, t)
                if POLICY == 4:
                    t = tl.where(fin4 & (t == T_HIGH) & (c2 <= 1.43) & (ls5 >= -1.3), 5, t)
            if POLICY == 6:
                # (tmix5) extra lossless rules (calibrated on clean + shifted 80-block traces, see
                # SPEC.md).  Unlike the tmix4 rules these may lower a block already below T_HIGH,
                # so apply them as t = min(t, T_new) gated on t > T_new.
                fin6 = (fin4 & (ed4 > -3.0e38) & (ed4 < 3.0e38) & (ls5 > -3.0e38) & (ls5 < 3.0e38)
                        & (en0v > -3.0e38) & (en0v < 3.0e38) & (en1v > -3.0e38) & (en1v < 3.0e38)
                        & (en4v > -3.0e38) & (en4v < 3.0e38))
                c32 = c3 - c2
                ok5x = fin6 & (xn0v >= 27.065) & (ed3 <= 0.1565)
                ok4x1 = fin6 & (hd3 <= 1.8385) & (en0v >= 8.4724) & (en1v >= 10.0169)
                ok4x2 = fin6 & (c2 <= 1.6198) & (ed4 >= 0.5122) & (c32 <= -0.8241)
                ok3x1 = fin6 & dup5 & (ed2 <= 1.2152)
                ok3x2 = fin6 & (ed4 >= 2.1844) & (ed_mean4 <= 0.4790)
                ok2x = fin6 & (en4v <= 6.1508) & (ls5 <= -2.5654)
                t = tl.where(ok5x & (t > 5), 5, t)
                t = tl.where(ok4x1 & (t > 4), 4, t)
                t = tl.where(ok4x2 & (t > 4), 4, t)
                t = tl.where(ok3x1 & (t > 3), 3, t)
                t = tl.where(ok3x2 & (t > 3), 3, t)
                t = tl.where(ok2x & (t > 2), 2, t)
        else:
            # new calibrated multi-level policy: score is always conf_mean03 (lexicographic
            # left-associated sum, same arithmetic as MODE 2), guard is conf row 1 (c1).
            s_mean = (((c0 + c1) + c2) + c3) * 0.25
            finite_m = (s_mean == s_mean) & (s_mean > -3.0e38) & (s_mean < 3.0e38)
            ok4 = finite_m & (s_mean <= T4_THR) & (c1 <= T4_C1_MAX)
            if POLICY == 2:
                ok2 = finite_m & (s_mean <= T2_THR) & (c1 <= T2_C1_MAX)
                t = tl.where(ok2, 2, tl.where(ok4, T_LOW, T_HIGH))
            else:
                t = tl.where(ok4, T_LOW, T_HIGH)
        if FORCE > 0:
            t = t * 0 + FORCE
        t = t.to(tl.int32)
        tl.store(ROWS_PTR, t)
        tl.store(CAP_PTR, t - 1)
        hp = tl.load(THOST_PTR).to(tl.pointer_type(tl.int32))
        tl.store(hp, t)


def launch_fused_scorer(h_pre, so5, mw1, wconf, anchor, dt,
                        score_dev, score_host_ptr_t, rows_dev, cap_dev, t_host_ptr_t,
                        *, hid, hc, emb, mode, decide, write_score_host,
                        thresh, force, t_high, t_low, block=1024, num_warps=8,
                        policy=0, t2_thr=0.85, t2_c1_max=0.80,
                        t4_thr=0.90, t4_c1_max=1.20):
    """Launch the fused scorer (+ optional decision) as one 1-CTA Triton kernel.

    policy=0 keeps the legacy single-threshold decision bit-identically; policy=1 is the T=4/T=6
    selector, policy=2 is the T=2/T=4/T=6 selector (both use mean03 + conf[1] guards), policy=3
    is the lossless tmix precedence policy over T in {1..6}, policy=4 (tmix4) adds the row4 /
    cheap-feature pair rules on top of tmix, and policy=5 (tmix4s) is the high-margin subset
    (see the module docstring).  policy=6 (tmix5) adds six extra lossless rules on top of tmix4s
    and also reads dt[4] for the duplicate-draft feature.  policy>=4 reads dt[3] (row 4's markov
    embed id) and so5/h_pre row 4, so `dt` must have at least 4 entries (n_draft == 5)."""
    if int(hid) % int(block) != 0:
        raise ValueError("fused scorer needs HID divisible by BLOCK, got %r / %r" % (hid, block))
    _adapt_fused_kernel[(1,)](
        h_pre, so5, mw1, wconf, anchor, dt,
        score_dev, score_host_ptr_t, rows_dev, cap_dev, t_host_ptr_t,
        HID=int(hid), HC=int(hc), EMB=int(emb),
        BLOCK=int(block), MODE=int(mode),
        DECIDE=int(decide), WRITE_SCORE_HOST=int(write_score_host),
        THR=float(thresh), FORCE=int(force),
        T_HIGH=int(t_high), T_LOW=int(t_low),
        POLICY=int(policy),
        T2_THR=float(t2_thr), T2_C1_MAX=float(t2_c1_max),
        T4_THR=float(t4_thr), T4_C1_MAX=float(t4_c1_max),
        num_warps=int(num_warps))


@triton.jit
def _adapt_decide_kernel(SCORE_PTR, ROWS_PTR, CAP_PTR, THOST_PTR,
                         THR: tl.constexpr, FORCE: tl.constexpr,
                         T_HIGH: tl.constexpr, T_LOW: tl.constexpr):
    s = tl.load(SCORE_PTR)
    finite = (s == s) & (s > -3.0e38) & (s < 3.0e38)
    t = tl.where(finite & (s <= THR), T_LOW, T_HIGH)
    if FORCE == T_LOW:
        t = t * 0 + T_LOW
    elif FORCE == T_HIGH:
        t = t * 0 + T_HIGH
    t = t.to(tl.int32)
    tl.store(ROWS_PTR, t)
    tl.store(CAP_PTR, t - 1)
    hp = tl.load(THOST_PTR).to(tl.pointer_type(tl.int32))
    tl.store(hp, t)


class DeviceDecision:
    """Triton decision kernel over the scorer's device score (standalone patch-03 path; fused=True is a
    no-op because patch 04's `_AdaptScorer.run()` fused kernel already wrote rows_dev/cap_dev/t_host)."""

    def __init__(self, score_dev, rows_dev, cap_dev, t_host_ptr_t, thresh, force,
                 t_high=6, t_low=4, fused=False):
        self.score_dev = score_dev
        self.rows_dev = rows_dev
        self.cap_dev = cap_dev
        self.t_host_ptr_t = t_host_ptr_t
        self.thr = float(thresh)
        self.force = int(force)
        self.t_high = int(t_high)
        self.t_low = int(t_low)
        self.fused = bool(fused)

    def launch(self):
        if self.fused:
            return
        _adapt_decide_kernel[(1,)](
            self.score_dev, self.rows_dev, self.cap_dev, self.t_host_ptr_t,
            THR=float(self.thr), FORCE=int(self.force),
            T_HIGH=self.t_high, T_LOW=self.t_low, num_warps=1)

    def warm(self):
        """Compile/launch once outside graph capture (restores rows_dev to T afterwards)."""
        if self.fused:
            return
        self.launch()
        self.rows_dev.fill_(self.t_high)
        self.cap_dev.fill_(self.t_high - 1)
