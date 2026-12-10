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
