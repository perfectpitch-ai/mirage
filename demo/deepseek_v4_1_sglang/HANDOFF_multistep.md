# Multi-step decode on the static megakernel: what is wrong, and where

## The symptom

`e2e_decode`'s generation loop (`DSV41_E2E_GEN`) reproduces the fixture exactly at step 0 and is wrong from step 1 on.
With the golden trajectory forced (201, 361, 38783, ...), layer 0's streams are 0.0247 (step 0), 0.4495 (step 1),
0.5281 (step 2) against the fixture's per-step dumps; the ring rows hold the previous step's token.

## What was measured (all reproducible with the committed probes)

* The KV ring row written at step i holds `K(token i-1) @ position i` -- the position advances, the token does not.
  Verified per row against the reference layer-0 attention recomputed from the checkpoint with `/tmp/oracle`
  (the official `inference/model.py`, real weights, tilelang kernels stood in with torch): `cos(row 88, K(201)@27992)
  = 1.0000`, `row 89 = K(201)@27993`, `row 90 = K(361)@27994`, `row 91 = K(38783)@27995`.
* The mHC post of step i mixes the **previous step's** attention output and coefficients with **this step's** residual:
  `streams = ct_post(step i-1) * attn(step i-1) + ct_comb(step i-1).T @ in(step i)` matches the kernel to
  **corr 0.99978 / relRMS 0.0209**; the correct combination is 0.4496 away, a stale residual is 0.7587-0.8277 away.
* The `hc_coef` node buffer **is correct at the end of the launch** (dumped: pre/post/comb match the current step's
  fixture coefficients to 4-5 digits), so the producer computes the right thing and the **consumer reads before it**.
* The inputs are not the problem: `x_q` matches the quantization of the step's token **byte for byte** (100 pct of
  5120 bytes, every step); zeroing `x` before step 1 moves the output by 0.95; the fixture's per-step `L00_in` is
  bit-identical to the embedding-table row of the token the fixture consumed.

## What is ruled out

graph vs eager (bit-identical), PDL (`GPDL=0 EPDL=0` unchanged -- PDL stays on; it was only a diagnostic),
`-DSTATIC_REARM`, the exchange-set count, 2 and 3 replays per step, the serving plan (`GSLOTS=1 NKV=1`: step 0
improves to 0.0039 and the step is 10 pct faster, the multi-step lag is identical), a host reset-list fix for
`by_reader` buffers (fresh build cache), the XFLAG flag protocol (breaks step 0), PRELOAD (fixes the ring, breaks q).

## Where it must be fixed

Inside one launch, the consumers of same-launch node outputs -- `hc_post_combine` (node 51 in the generated
`layer.cu`, reading node 39's `sum_store` mailbox and node 47's `hc_coef`) and `kv_post` (node 23, reading node 19's
GEMM) -- see the previous launch's values. The waits are `cnt_wait(coef_cnt, coef_need)` (acquire) against
`cnt_add` (release) on `g.cnt`, and `cnt_now(g)` returns `g.cnt` with no generation offset; `g.cnt` is in the host's
reset list. So the open questions for the kernel owner are exactly:

1. Does `kernel_begin`'s reset loop actually run for the generated layer (is `g.resets.cnt` non-zero, and does the
   launch generation ever make it skip)? `-DDSV41_RESET_DEBUG` prints `resets %d ... n0 %llu v0 %u` at launch.
2. Are the cross-GPU mailbox reads gated on the peer's generation (`EXCHANGE_HELLO >= gen`)? A local counter wait
   does not order a peer's stores; if the hello gate is missing on this path, every GPU reads the peers' previous
   generation -- which is consistent with a fully stale `sent`.

A host-side 0xFF refill of `wkv_part` before each replay (`DSV41_E2E_FFILL=wkv_part`) already makes the ring
bit-correct, because a poll sentinel can be forced to wait; a counter wait cannot be forced from the harness.

## Useful anchors

* `/tmp/oracle`: `oracle.py` (layer-0 attention vs the fixture), `kvchk.py` (which token/position a ring row holds),
  `xqchk.py` (which token `x_q` holds), `mixvar.py`/`qstale2.py` (the post arithmetic), `coefchk.py` (the
  coefficient buffer).
* `e2e_decode`: `DSV41_E2E_{PRELOAD,FFILL,XFILL,BUFD,INP_PROBE,ZERO_X_STEP1,EXTRA_REPLAYS}`.
* `run_e2e40.sh`: `MIRAGE_STATIC_BUILD_CACHE` override (the build cache does not hash the kernel headers).
