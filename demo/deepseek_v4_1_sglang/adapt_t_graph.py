"""Device-side adaptive verify scorer + decision (opt-in, default OFF: DSV41_ADAPT_SCORE=1).

Port of the H100 adaptive-T stack's fused scorer/decision kernel (adapt_t_graph.py:
`_adapt_fused_kernel`, `launch_fused_scorer`) to the B300 DS41 spec chain.  The scorer runs
inside the captured draft tail graph right after the pre-verify work, reads only tensors the
draft stages / Markov pre-verify already produced (plus the checkpoint's tiny
`mtp.2.confidence_head.proj.weight [1,5376]` bf16 tensor widened to fp32), and writes:

  * SCORE_DEV[0]  -- float32 scalar confidence of the block (mode: conf3 / conf_min03 / conf_mean03)
  * T_ACTIVE[0]   -- int32 decision T in {1..6}, read by the (separate) runtime-rows wiring
  * CONF_DEV[0..4]-- float32 per-row confidence head outputs (diagnostic / threshold calibration;
                     rows 0..3 always, row 4 for policy >= 4)

Reference arithmetic (checkpoint forward_head, same as H100; validated on H100 against the
reference torch ops):
    x[k,hid]   = bf16( ((h_pre[k,0]*so[k,0,hid] + h_pre[k,1]*so[k,1,hid])
                        + h_pre[k,2]*so[k,2,hid]) + h_pre[k,3]*so[k,3,hid] )   # fp32, bf16 round
    emb[k,:]   = markov_head.embed[ids[k]]                                  # fp32; ids = [anchor,d0,d1,d2(,d3)]
    conf[k]    = dot(cat(x[k], emb[k]), confidence_head.proj)               # fp32 raw logit (no sigmoid)
    score      = conf[3] (MODE 0) | min(conf[0..3]) (MODE 1) | mean(conf[0..3]) (MODE 2)

On B300 `h_pre` is the draft stage-2 MoE post's mHC pre coefficients [T_draft, HC=4] fp32 and
`so5` is the bf16 view [T_draft, HC, HID] of that module's `streams_out`; `markov_head.embed`
is `_MW1` [V, 256] fp32 and `anchor`/`dt` are `PreVerify.anchor`/`PreVerify.dt` (int64, both
already produced by the draft head / Markov pre-verify).  NOTE: the reference confidence head
consumes the mHC collapse x above, NOT the final-normed head input `moe.x_out` (the H100 port
validated this arithmetic bit-for-bit against the reference torch chain).

Rows k=0..3 are always computed (every score mode reads conf[0..3] only).  POLICY >= 4
(tmix4/tmix4s/tmix5) also computes row k=4 inside the same kernel (x[4] from h_pre[4] and
so5[4], emb[4] from markov_head.embed[dt[3]] (the draft token d3 at row 4's input), conf[4],
and the per-row hidden/embedding dot split hd[k]=dot(x[k],wconf[:HID]),
ed[k]=dot(emb[k],wconf[HID:]) plus xnorm[k]=||x[k]|| for k=0..3).

Decision policies (exact H100 port; same constants; see DSV41_ADAPT_POLICY):
  * POLICY=0 legacy: T = (finite(score) & score <= THR) ? T_LOW : T_HIGH
    (H100 default for conf_mean03: THR=0.74, T_LOW=4, T_HIGH=6).
  * POLICY=1 t4:   T=4 iff mean03 <= T4_THR and conf[1] <= T4_C1_MAX, else T_HIGH.
  * POLICY=2 t2t4: T=2 iff mean03 <= T2_THR and conf[1] <= T2_C1_MAX;
                   else T=4 iff mean03 <= T4_THR and conf[1] <= T4_C1_MAX; else T_HIGH.
  * POLICY=3 tmix: lossless precedence policy over T in {1..6}.
  * POLICY=4 tmix4 / POLICY=5 tmix4s: tmix + row4/cheap-feature pair rules (tmix4s drops two).
  * POLICY=6 tmix5: tmix4s + six extra lossless rules (needs dt[4] for dup5 + embed norms).
FORCE in {0..6} overrides the policy for A/B (0 = policy decision).
All rules are H100-fixture-calibrated: B300 thresholds need recalibration on a B300 fixture.
NaN / non-finite guards keep T_HIGH (golden-safe).

The kernel is launched once per block inside the captured draft tail graph (and once during
the graph's eager warm-up, so Triton compiles before capture); no host sync, no D2H copy, no
extra forward work.  One CTA reads ~5*4*HID bf16 (200 KB, written by the draft stages moments
before and expected L2-hot) + 21 KB wconf + 5 KB markov embed rows; H100 measured the identical
kernel at ~10.9 us (later hidden in pvf).  This module is independent of the runtime-row
selection wiring: it only writes SCORE_DEV / T_ACTIVE / CONF_DEV.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _adapt_fused_kernel(H_PRE, SO5, MW1, WCONF, ANCHOR, DT,
                        SCORE_DEV, T_ACTIVE, CONF_DEV,
                        HID: tl.constexpr, HC: tl.constexpr, EMB: tl.constexpr,
                        BLOCK: tl.constexpr, MODE: tl.constexpr,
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
    if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
        if POLICY == 7:
            xn4 = tl.zeros([BLOCK], dtype=tl.float32)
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
        if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
        if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
        if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
        if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
            x4f = s4.to(tl.bfloat16).to(tl.float32)
            acc4 += x4f * w
            if POLICY == 7:
                xn4 += x4f * x4f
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
    if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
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
        if POLICY == 7:
            # (b300) embed-row norms used by the calibrated lossless rule chain
            en0v = tl.sqrt(tl.sum(e0 * e0, axis=0))
            en1v = tl.sqrt(tl.sum(e1 * e1, axis=0))
            en2v = tl.sqrt(tl.sum(e2 * e2, axis=0))
            en3v = tl.sqrt(tl.sum(e3 * e3, axis=0))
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
        if POLICY == 7:
            xn4v = tl.sqrt(tl.sum(xn4, axis=0))
    else:
        c0 = tl.sum(acc0, axis=0) + tl.sum(e0 * we, axis=0)
        c1 = tl.sum(acc1, axis=0) + tl.sum(e1 * we, axis=0)
        c2 = tl.sum(acc2, axis=0) + tl.sum(e2 * we, axis=0)
        c3 = tl.sum(acc3, axis=0) + tl.sum(e3 * we, axis=0)
    # per-row confidences for calibration / diagnostics (row 4 only exists for policy >= 4)
    tl.store(CONF_DEV + 0, c0)
    tl.store(CONF_DEV + 1, c1)
    tl.store(CONF_DEV + 2, c2)
    tl.store(CONF_DEV + 3, c3)
    if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
        tl.store(CONF_DEV + 4, c4)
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
    # decision (always on: writes T_ACTIVE int32 [1] on device)
    finite = (s == s) & (s > -3.0e38) & (s < 3.0e38)
    if POLICY == 0:
        t = tl.where(finite & (s <= THR), T_LOW, T_HIGH)
    elif POLICY == 7:
        # (b300 tree policy) lossless decision-tree rule set calibrated on the B300
        # 130-block fixture (226 verify rows saved, zero accepted loss).
        min5 = tl.minimum(tl.minimum(tl.minimum(c0, c1), tl.minimum(c2, c3)), c4)
        max5 = tl.maximum(tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3)), c4)
        c43 = c4 - c3
        ls5 = ((-tl.log(1.0 + tl.exp(-c0))) + (-tl.log(1.0 + tl.exp(-c1)))
               + (-tl.log(1.0 + tl.exp(-c2))) + (-tl.log(1.0 + tl.exp(-c3)))
               + (-tl.log(1.0 + tl.exp(-c4))))
        t = tl.where(finite, T_HIGH, T_HIGH)
        # leaf 0: T1, n=6
        t = tl.where(finite & (min5 <= 0.093385) & (s <= -0.263013), 1, t)
        # leaf 1: T3, n=1
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 <= -0.010585) & (min5 <= -1.043249), 3, t)
        # leaf 2: T2, n=8
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 <= -0.010585) & (min5 > -1.043249), 2, t)
        # leaf 3: T5, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 > -0.010585) & (xn2v > 7.822700) & (c4 <= -0.671061), 5, t)
        # leaf 4: T3, n=1
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 > -0.010585) & (xn2v > 7.822700) & (c4 > -0.671061) & (xn4v <= 8.982203) & (hd1 <= -0.496184), 3, t)
        # leaf 5: T1, n=1
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 > -0.010585) & (xn2v > 7.822700) & (c4 > -0.671061) & (xn4v <= 8.982203) & (hd1 > -0.496184), 1, t)
        # leaf 6: T2, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 <= 0.328945) & (c3 > -0.010585) & (xn2v > 7.822700) & (c4 > -0.671061) & (xn4v > 8.982203), 2, t)
        # leaf 7: T2, n=4
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v <= 7.457041) & (ed3 <= 0.444266), 2, t)
        # leaf 8: T5, n=1
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v <= 7.457041) & (ed3 > 0.444266) & (ed3 <= 0.514332), 5, t)
        # leaf 9: T1, n=3
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v <= 7.457041) & (ed3 > 0.444266) & (ed3 > 0.514332), 1, t)
        # leaf 10: T1, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 <= 0.501786) & (c1 <= 1.866286) & (hd2 <= -0.302881) & (hd3 <= -1.132937), 1, t)
        # leaf 11: T3, n=3
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 <= 0.501786) & (c1 <= 1.866286) & (hd2 <= -0.302881) & (hd3 > -1.132937) & (hd1 <= 0.480231) & (ed4 <= 1.735207), 3, t)
        # leaf 12: T4, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 <= 0.501786) & (c1 <= 1.866286) & (hd2 <= -0.302881) & (hd3 > -1.132937) & (hd1 > 0.480231), 4, t)
        # leaf 13: T3, n=6
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 <= 0.501786) & (c1 > 1.866286), 3, t)
        # leaf 14: T4, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 > 0.501786) & (c2 <= 3.340987) & (hd3 <= -1.086848), 4, t)
        # leaf 15: T4, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 > 0.501786) & (c2 <= 3.340987) & (hd3 > -1.086848) & (hd4 <= -0.926738) & (ed2 <= 0.862592), 4, t)
        # leaf 16: T1, n=3
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 > 0.501786) & (c2 <= 3.340987) & (hd3 > -1.086848) & (hd4 <= -0.926738) & (ed2 > 0.862592), 1, t)
        # leaf 17: T1, n=2
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 > 0.501786) & (c2 <= 3.340987) & (hd3 > -1.086848) & (hd4 > -0.926738) & (xn0v <= 14.009337), 1, t)
        # leaf 18: T5, n=3
        t = tl.where(finite & (min5 <= 0.093385) & (s > -0.263013) & (c1 > 0.328945) & (en1v > 7.457041) & (c2 > 0.501786) & (c2 > 3.340987) & (c0 <= 5.388911), 5, t)
        # leaf 19: T2, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v <= 16.273837) & (hd3 <= -0.521334) & (c1 <= 1.483219), 2, t)
        # leaf 20: T4, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v <= 16.273837) & (hd3 <= -0.521334) & (c1 > 1.483219), 4, t)
        # leaf 21: T5, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v <= 16.273837) & (hd3 > -0.521334) & (min5 <= 1.040361) & (xn3v <= 6.805328), 5, t)
        # leaf 22: T5, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v <= 16.273837) & (hd3 > -0.521334) & (min5 > 1.040361) & (en3v <= 8.058972), 5, t)
        # leaf 23: T2, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v <= 16.273837) & (hd3 > -0.521334) & (min5 > 1.040361) & (en3v > 8.058972), 2, t)
        # leaf 24: T3, n=3
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v > 16.273837) & (en3v <= 11.281210) & (en2v <= 7.400767), 3, t)
        # leaf 25: T5, n=2
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v > 16.273837) & (en3v <= 11.281210) & (en2v > 7.400767) & (c43 <= -1.365559), 5, t)
        # leaf 26: T4, n=3
        t = tl.where(finite & (min5 > 0.093385) & (min5 <= 1.071576) & (xn1v > 16.273837) & (en3v <= 11.281210) & (en2v > 7.400767) & (c43 > -1.365559), 4, t)
        # leaf 27: T1, n=1
        t = tl.where(finite & (min5 > 0.093385) & (min5 > 1.071576) & (xn3v <= 9.238286), 1, t)
    elif POLICY == 3 or POLICY == 4 or POLICY == 5 or POLICY == 6:
        # (tmix) lossless precedence policy labelled by T; apply the rules in reverse
        # precedence with tl.where so the earlier rule wins.  Thresholds were calibrated
        # on the H100 clean 80-block T=6 confidence dump; B300 needs recalibration.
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
        if POLICY == 4 or POLICY == 5 or POLICY == 6 or POLICY == 7:
            # (tmix4/tmix4s) row4 / cheap-feature pair rules.  Fire only when tmix left
            # T_HIGH, so every tmix-selected T is bit-exact.  Features: c0..c4,
            # hd0..hd4/ed0..ed4 dot splits, xn0..xn3 hidden norms, logsig5.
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
            # (tmix5) extra lossless rules (calibrated on H100 clean + shifted 80-block
            # traces).  Unlike the tmix4 rules these may lower a block already below
            # T_HIGH, so apply them as t = min(t, T_new) gated on t > T_new.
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
    tl.store(T_ACTIVE, t)


MODES = {"conf3": 0, "conf_min03": 1, "conf_mean03": 2}
POLICIES = {"legacy": 0, "t4": 1, "t2t4": 2, "tmix": 3, "tmix4": 4, "tmix4s": 5, "tmix5": 6,
            "b300": 7}


def launch_fused_scorer(h_pre, so5, mw1, wconf, anchor, dt,
                        score_dev, t_active, conf_dev,
                        *, hid, hc, emb, mode, thresh, force,
                        t_high, t_low, policy=0,
                        t2_thr=0.85, t2_c1_max=0.80,
                        t4_thr=0.90, t4_c1_max=1.20,
                        block=1024, num_warps=8):
    """Launch the fused scorer (+ decision) as one 1-CTA Triton kernel.

    Writes SCORE_DEV[0] (fp32), T_ACTIVE[0] (int32), CONF_DEV[0..4] (fp32).
    `mode` is the integer mode id (MODES), `policy` the integer policy id (POLICIES).
    """
    if int(hid) % int(block) != 0:
        raise ValueError("fused scorer needs HID divisible by BLOCK, got %r / %r" % (hid, block))
    if int(emb) & (int(emb) - 1) != 0:
        raise ValueError("fused scorer needs EMB a power of two (tl.arange), got %r" % (int(emb),))
    _adapt_fused_kernel[(1,)](
        h_pre, so5, mw1, wconf, anchor, dt,
        score_dev, t_active, conf_dev,
        HID=int(hid), HC=int(hc), EMB=int(emb),
        BLOCK=int(block), MODE=int(mode),
        THR=float(thresh), FORCE=int(force),
        T_HIGH=int(t_high), T_LOW=int(t_low),
        POLICY=int(policy),
        T2_THR=float(t2_thr), T2_C1_MAX=float(t2_c1_max),
        T4_THR=float(t4_thr), T4_C1_MAX=float(t4_c1_max),
        num_warps=int(num_warps))


class AdaptScorer:
    """Validated, graph-capturable wrapper around the fused scorer/decision kernel.

    Required tensors (all on one device; produced by the B300 spec chain):
      h_pre        [>=5, HC=4] fp32 contiguous (DRAFT_MOE[-1].w["h_pre"], draft stage-2 mHC pre mix)
      streams_out  bf16 contiguous, >= 5*HC*HID elements (DRAFT_MOE[-1].w["streams_out"])
      mw1          [V, 256] fp32 contiguous (mtp.2.markov_head.embed.weight widened to fp32)
      wconf        [HID+256] fp32 contiguous (mtp.2.confidence_head.proj.weight widened to fp32)
      anchor       [1] int64 contiguous (PreVerify.anchor)
      dt           [>=5] int64 contiguous (PreVerify.dt: the 5 Markov proposals d0..d4)
    Outputs (attributes):
      score_dev    [1] fp32 device scalar confidence
      t_active     [1] int32 device decision T in {1..6}  (the T_active buffer; optional external
                   t_active= buffer, e.g. the runtime-rows rows_dev tensor read by topk_route RT_ROWS,
                   is written in place instead of allocating one)
      conf_dev     [5] fp32 device per-row confidence values (rows 0..3, row 4 for policy>=4)
    """

    def __init__(self, h_pre, streams_out, mw1, wconf, anchor, dt, *,
                 hid, hc, emb=256, mode="conf_mean03", policy="legacy",
                 thresh=0.74, force=0, t_high=6, t_low=4,
                 t2_thr=0.85, t2_c1_max=0.80, t4_thr=0.90, t4_c1_max=1.20,
                 block=1024, num_warps=8, num_draft=5, dev=None, t_active=None):
        num_draft = int(num_draft)
        if num_draft != 5:
            raise ValueError("adapt scorer expects n_draft == 5, got %r" % (num_draft,))
        if int(hc) != 4:
            raise ValueError("adapt fused scorer expects HC == 4, got %r" % (int(hc),))
        hid, hc, emb = int(hid), int(hc), int(emb)
        if hid <= 0 or hid % int(block) != 0:
            raise ValueError("adapt fused scorer expects HID divisible by BLOCK=%d, got %r" % (int(block), hid))
        if emb != 256:
            raise ValueError("adapt scorer expects markov embed width 256, got %r" % (emb,))
        if mode not in MODES:
            raise ValueError("adapt score mode %r not in %s" % (mode, sorted(MODES)))
        if policy not in POLICIES:
            raise ValueError("adapt policy %r not in %s" % (policy, sorted(POLICIES)))
        force = int(force)
        if not 0 <= force <= 6:
            raise ValueError("adapt force T %r not in 0..6" % (force,))
        t_high, t_low = int(t_high), int(t_low)
        if not (1 <= t_high <= 6 and 1 <= t_low <= 6):
            raise ValueError("adapt T_HIGH/T_LOW %r/%r not in 1..6" % (t_high, t_low))
        thresh = float(thresh)
        t2_thr, t2_c1_max = float(t2_thr), float(t2_c1_max)
        t4_thr, t4_c1_max = float(t4_thr), float(t4_c1_max)

        if not (isinstance(anchor, torch.Tensor) and anchor.dtype == torch.int64 and anchor.is_contiguous()
                and tuple(anchor.shape) == (1,)):
            raise ValueError("adapt scorer: bad anchor (want contiguous int64 [1])")
        if not (isinstance(dt, torch.Tensor) and dt.dtype == torch.int64 and dt.is_contiguous()
                and dt.numel() >= num_draft):
            raise ValueError("adapt scorer: bad dt (want contiguous int64 >=%d, got %r %r)"
                             % (num_draft, getattr(dt, "dtype", type(dt)), getattr(dt, "shape", None)))
        if not (isinstance(h_pre, torch.Tensor) and h_pre.dtype == torch.float32
                and h_pre.is_contiguous() and h_pre.ndim == 2
                and h_pre.shape[0] >= num_draft and int(h_pre.shape[1]) == hc):
            raise ValueError("adapt scorer: bad h_pre (want contiguous fp32 [>=%d, %d])" % (num_draft, hc))
        if not (isinstance(streams_out, torch.Tensor) and streams_out.dtype == torch.bfloat16
                and streams_out.is_contiguous() and streams_out.numel() >= num_draft * hc * hid):
            raise ValueError("adapt scorer: bad streams_out (want contiguous bf16 >=%d elements)"
                             % (num_draft * hc * hid))
        if not (isinstance(mw1, torch.Tensor) and mw1.dtype == torch.float32 and mw1.is_contiguous()
                and mw1.ndim == 2 and int(mw1.shape[1]) == emb):
            raise ValueError("adapt scorer: bad mw1 (want contiguous fp32 [V, %d])" % (emb,))
        if not (isinstance(wconf, torch.Tensor) and wconf.dtype == torch.float32 and wconf.is_contiguous()):
            raise ValueError("adapt scorer: bad wconf (want contiguous fp32 [%d])" % (hid + emb,))
        if tuple(wconf.shape) == (1, hid + emb):
            wconf = wconf.reshape(-1)
        if tuple(wconf.shape) != (hid + emb,):
            raise ValueError("adapt scorer: bad wconf shape %s (want [%d] or [1, %d])"
                             % (tuple(wconf.shape), hid + emb, hid + emb))
        dev0 = anchor.device
        for _t in (dt, h_pre, streams_out, mw1, wconf):
            if _t.device != dev0:
                raise ValueError("adapt scorer: tensors on different devices (%s vs %s)" % (_t.device, dev0))
        if dev is not None and torch.device(dev) != dev0:
            raise ValueError("adapt scorer: dev %s != tensor device %s" % (dev, dev0))

        self.num_draft, self.hid, self.hc, self.emb = num_draft, hid, hc, emb
        self.mode, self.mode_id = mode, MODES[mode]
        self.policy, self.policy_id = policy, POLICIES[policy]
        self.thresh, self.force = thresh, force
        self.t_high, self.t_low = t_high, t_low
        self.t2_thr, self.t2_c1_max = t2_thr, t2_c1_max
        self.t4_thr, self.t4_c1_max = t4_thr, t4_c1_max
        self.block, self.num_warps = int(block), int(num_warps)
        self.h_pre = h_pre[:num_draft]
        self.so5 = streams_out.view(-1)[:num_draft * hc * hid].view(num_draft, hc, hid)
        self.mw1 = mw1
        self.wconf = wconf
        self.anchor = anchor
        self.dt = dt[:num_draft]
        self.score_dev = torch.zeros((1,), dtype=torch.float32, device=dev0)
        if t_active is not None:
            if not (isinstance(t_active, torch.Tensor) and t_active.dtype == torch.int32
                    and t_active.is_contiguous() and tuple(t_active.shape) == (1,)):
                raise ValueError("adapt scorer: bad t_active (want contiguous int32 [1])")
            if t_active.device != dev0:
                raise ValueError("adapt scorer: t_active device %s != tensor device %s"
                                 % (t_active.device, dev0))
            self.t_active = t_active
            self._owns_t_active = False
        else:
            self.t_active = torch.full((1,), t_high, dtype=torch.int32, device=dev0)
            self._owns_t_active = True
        self.conf_dev = torch.zeros((num_draft,), dtype=torch.float32, device=dev0)
        self.launches = 0

    def launch(self):
        launch_fused_scorer(
            self.h_pre, self.so5, self.mw1, self.wconf, self.anchor, self.dt,
            self.score_dev, self.t_active, self.conf_dev,
            hid=self.hid, hc=self.hc, emb=self.emb,
            mode=self.mode_id, thresh=self.thresh, force=self.force,
            t_high=self.t_high, t_low=self.t_low, policy=self.policy_id,
            t2_thr=self.t2_thr, t2_c1_max=self.t2_c1_max,
            t4_thr=self.t4_thr, t4_c1_max=self.t4_c1_max,
            block=self.block, num_warps=self.num_warps)
        self.launches += 1
