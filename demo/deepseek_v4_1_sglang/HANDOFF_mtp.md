# MTP / DSpark: the reference semantics, and why this needs T > 1 first

## The weights are already here

The checkpoint `models/DeepSeek-V4.1-Flash-1017` (476 GB, already on the box) carries all three DSpark stages:
`mtp.0` 801 tensors, `mtp.1` 798, `mtp.2` 802. The pieces that matter:
`mtp.0.main_proj` [5120, 15360] fp8 + `mtp.0.main_norm`; per stage an `attn.*` (the DSV4.1 projections, 13 tensors),
`ffn.*` (a 128-expert MoE), the mHC set; `mtp.2.norm`, `mtp.2.markov_head.embed`/`.head` [129280, 256] bf16 (rank 256),
`mtp.2.confidence_head.proj` [1, 5376] bf16. **No download is needed.**

## What the reference does (inference/model.py)

* `forward`: the target model records `h.mean(hc)` at the **attention input** of layers 37, 38, 39 (`main_hiddens`).
* `forward_spec(main_hidden, input_ids, start_pos)`:
  * stage 0 `forward_embed`: `main_x = norm(main_proj(concat(main_hiddens)))`; the draft ids are
    `[input_ids, noise, noise, noise, noise]` (block_size 5, `dspark_noise_token_id = 128799`), embedded and
    expanded to the 4 mHC copies.
  * each stage: `Block.forward(..., main_x)` with `DSparkAttention`: `q` from the draft block, `kv` = the window ring
    of `main_x`'s last-token kv (written at `start_pos % 128`) **concatenated with the block's own 5 kv rows**; the
    top-k list is `get_dspark_topk_idxs` = `[0 .. min(128, start_pos+1)) ++ [128 .. 128+5)` (the whole window, then the
    block's own rows); rope positions are `start_pos+1 .. start_pos+5`.
  * stage 2 `forward_head`: `norm`, the vocab head, then for i in 0..4: `logits[i] += markov_head(output_ids[i])`
    (embed -> head over 129280 with rank 256), sample, `output_ids[i+1]`; then
    `confidence = confidence_head(cat[x, markov_embeds])` (fp32).
* Verify: the target model runs **one forward over the block+1 tokens**; the accepted prefix is the usual greedy
  match / confidence rule. So a step verifies 5 drafts at once.

## The blocker, and it is architectural

The static chain's serving path is **T = 1 only**: `e2e_decode.py:209` raises
`"Mega native KV requires B=1 and TP8"` when `STATIC_TOKENS != 1` and the native KV is on, and the decode-chain guard
(`13.ar.109`) requires `STATIC_TOKENS == 1` as well. Both the draft block (5 rows) and the verify forward (6 rows)
need T > 1. A T = 8 build exists in this file (SGLang's row layout), but not on the native-KV serving path.

So MTP here is: **(A) a T = k verify path on the static chain** (the big piece: KV writes/reads for k rows, the
window tables, the mHC and the MoE for k tokens, plus the accept logic), **(B) the DSpark pieces** (main_proj/norm,
the DSparkAttention variant, markov + confidence heads), **(C) the spec/accept loop in the harness**.

The order that pays off: A is the gate -- without it there is no verify and no speedup. B is independent of A's shape
except for the row count. C follows.

## Suggested milestones

1. **T = 2 smoke**: build the 40-layer chain with `STATIC_TOKENS=2` on the native KV path, decode two tokens
   (the same token twice) and check the chain's row-1 output against row-0 of a T = 1 run (they must agree when the
   second row is a padding/duplicate). This measures how much of the chain is T=1-hard-coded.
2. **T = 6 verify**: the target forward over the draft block, producing 6 rows of logits.
3. **DSpark stage 0-2** on the same T: main_proj/norm, the attention variant, markov + confidence.
4. **Spec loop + acceptance**, validated against the golden trajectory: with the golden tokens, the draft must
   reproduce the reference's `output_ids` for the step.

## Owner plan and the arithmetic of 2500 tok/s at B = 1

### The budget

2500 tok/s at B = 1 is **0.40 ms a token**. DSpark's block is 5, so one step is draft (5) + one verify forward over
6 rows, and with full acceptance that step may cost at most **6 x 0.40 = 2.4 ms**. Today's step, for ONE token, is
**4.02 ms device** (6.44 ms TPOT with the host loop), of which ~2 ms is the dependency chain and ~2 ms the kernels'
own work (the same kernels reach 1.95 ms when nothing waits, 13.ar.260). So the target needs, together:

1. **T = 6** (the draft block and the verify forward) -- today the chain is T = 1 by construction (13.ar.264/265);
2. **the per-step cost at T = 6 close to today's T = 1 cost** (the weights are read once for six rows, so this is
   plausible for the GEMMs);
3. **the ~2 ms of dependency serialization removed** (the serving build's in-kernel reset/parity, 13.ar.148/242 --
   the thing this session deferred to keep correctness).

### Stages, with the number each one buys (estimated from today's measurements)

| stage | work | expected |
|---|---|---|
| A. T > 1 plan | `hand_plan` places a token's tasks on distinct SMs at T = 8 without a cycle (the `T > 8` branch's rule, re-derived for T = 8; the solver is single-GPU only) | T = 8 builds at all |
| B. T = 6 verify | the target forward over the draft block: KV rows, window tables, mHC and MoE for 6 rows | ~4.5-6 ms a step |
| C. DSpark stages | `main_proj`/`main_norm`, the `DSparkAttention` variant (window + block kv, `get_dspark_topk_idxs`), `markov_head` (2 x [129280, 256]), `confidence_head` | draft ~0.5-0.8 ms |
| D. spec + accept | the Python loop: draft 5, verify 6, accept the greedy prefix | **~750-1000 tok/s** at k = 4-5 |
| E. critical path | serving-mode reset/parity (13.ar.148) + per-sublayer spans at T = 6 | **~2500 tok/s** at k = 5 |

Nothing in B-F changes the numbers of the single-token path, which stays at 4.02 ms / 155 tok/s and remains the
correctness gate.

### Where the work stands

* weights: in the checkpoint (`mtp.0/1/2`), verified;
* semantics: `HANDOFF_mtp.md` -- main_proj over the layers 37-39 attention inputs, the draft block's construction,
  `DSparkAttention` (window ring of `main_x`'s kv + the block's own 5 rows, rope at start_pos+1..+5), the markov
  bias and the confidence head, and the reference's one-forward verify;
* T = 1 guards: lifted behind `DSV41_E2E_T_ALLOW` (13.ar.264), the 584-byte page index is per token by construction;
* blocked at: A (the plan), then B/C/D can start.
