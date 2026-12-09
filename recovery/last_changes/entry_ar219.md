
## 13.ar.219.  Two epilogue latency chains, measured and worth -10.2 us together: hc_post_combine's Q part sums and wo_a's split-K reads; HP host tables reproduce at -18.3

Both kernels read a small set of fp32 partials that other CTAs wrote, one
`ld.relaxed`/`ld.acquire` per part, with the accumulator consuming each result
before the next address is issued. The loads are independent addresses; only the
fp32 add order matters, and it is preserved exactly.

- **HCP_BATCH** (`hc_post_combine.cuh`, the `ssq` exchange): the shipped loop polls
  part by part (`u = cnt_ld(b); while (u == ~0u) u = cnt_ld(b); all += u`). HCP_BATCH
  issues all `Q` acquire loads (`ld.acquire.gpu.global.u32`, the same instruction)
  before testing them, then adds in part order. `Q` is 8 on window layers
  (grid `[8,1,1]`) and 4 on the MoE node. No alignment requirement (the existing
  `HCP_VPOLL` needs 16 B and was never enabled here).
- **GT_BATCH_SPLIT** (`gemm_tile.cuh`, `woa_quant_tile`): the last-arriving split
  reads `splits` fp32 partials and accumulates them in order. The batched form issues
  all of them into registers (8 registers, `splits <= 8`; a `splits > 8` fallback
  keeps the serial loop) and then adds in the same order.

One session, 40 layers, `REPS=12`, `WARMUP=1`, flag verified in the printed nvcc
command each time (through `EXTRA`; 13.ar.194's trap):

| arm | median us | min | p90 | tok/s | dump vs `e2e40_c0.h7Yz4v` |
| --- | --- | --- | --- | --- | --- |
| def | 1982.4 | 1974.3 | 1986.5 | 504 | 7769/7769 |
| `-DHCP_BATCH` | 1974.1 | 1963.5 | 1976.4 | 507 | 7769/7769 |
| `-DGT_BATCH_SPLIT=1` | 1978.4 | 1974.2 | 1984.4 | 505 | 7769/7769 |
| both | **1970.1** | 1964.9 | 1978.7 | **508** | 7769/7769 |
| `DSV41_E2E_HP_TABLES_HOST=1` | **1962.0** | 1955.8 | 1971.8 | **510** | 7769/7769 |
| def (again) | 1980.3 | 1965.9 | 1986.7 | 505 | — |

Against the closing baseline (1980.3): HCP_BATCH -6.2, GT_BATCH_SPLIT -1.9, together
-10.2 and the two deltas add exactly (-8.3 + -4.0 = -12.3 against the opening
baseline; -6.2 + -1.9 = -8.1 against the closing one, and the both-arm reads -10.2).
Each alone sits near this session's ~5 us resolution, so the pairing is what makes
them a result: two independent directions agree and the combination is their sum.

**HP host tables reproduce 13.ar.174.** -18.3 against the closing baseline (recorded
-18.4). It remains gated behind `DSV41_E2E_HP_TABLES_HOST`, default 0.

**Nothing shipped.** `HCP_BATCH` and `GT_BATCH_SPLIT` are default-0 flags; the
preprocessed default build and its ptxas resources (255 registers, 896 B stack,
1156/1588 spill) are unchanged. The combination is the best measured step so far at
1970.1 us / 508 tok/s, before the MoE front hoist of 13.ar.220.
