"""(13.ar.306) THE OFFICIAL DSPARK DRAFT REFERENCE RUN -- for the numerical comparison our kernel draft needs.

Uses the checkpoint's OWN inference code (inference/model.py: DSparkBlock / DSparkAttention /
DSparkMarkovHead / DSparkConfidenceHead -- imports verified on the board with
LD_LIBRARY_PATH=$UV/z3/lib). Loads the mtp.* weights and runs the draft on the harness's exact inputs:

    main_hidden  [n][15360]  the last 3 target layers' x_out concatenated, per position (the harness's
                             _H3 / gen_xo37..39 dumps)
    input_ids    [n]         the anchor tokens (the emitted trajectory)

Outputs the official base logits / markov drafts for the same block, to diff against the harness kernel's
_draft_forward's logits ([draft] block ... markov drafts log line).

Run:  LD_LIBRARY_PATH=/opt/dlami/nvme/saboxu/.uv-cache/archive-v0/oibE3YIh29V4AE4r/z3/lib \
      /opt/dlami/nvme/saboxu/venvs/sglang/bin/python draft_ref.py
"""
import dataclasses
import json
import sys

import torch
from safetensors import safe_open

CK = "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
sys.path.insert(0, CK + "/inference")
import os as _os2
torch.set_default_dtype(torch.bfloat16)   # the official s kernels assert bf16 outputs
_AQ_DBG = _os2.environ.get("DSV41_REF_REAL", "0") != "0"
import model  # noqa: E402  (the official inference code)

# (13.ar.307) the tilelang JIT cannot compile on this board (gcc 15 vs CUDA 13); swap the kernel.py functions the
# draft path uses for pure-torch equivalents (kernel_torch.py).
import kernel_torch as _kt  # noqa: E402


def _hc_split(mixes, hc_scale, hc_base, hc, sinkhorn_iters, eps, **kw):
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:].reshape(*m.shape[:-1], hc, hc) * hc_scale[2] + hc_base[2 * hc:].view(hc, hc))
    comb = torch.softmax(comb, dim=-1) + eps
    for _ in range(sinkhorn_iters):
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
    return pre, post, comb


if _AQ_DBG:
    print("[ref] using the checkpoint s REAL kernels (gcc-14 installed)")
    _aq = model.act_quant
    def _aq_wrap(x, *a, **k):
        print("[aq-dbg]", tuple(x.shape), x.dtype, a[:2], flush=True)
        return _aq(x, *a, **k)
    model.act_quant = _aq_wrap
else:
    model.act_quant = _kt.act_quant
    model.fp4_act_quant = _kt.fp4_act_quant
    model.fp8_gemm = _kt.fp8_gemm
    model.fp4_gemm = _kt.fp4_gemm
    model.sparse_attn = _kt.sparse_attn
    model.hc_split_sinkhorn = _hc_split

_orig_einsum = torch.einsum


def _einsum(eq, *ops):
    # (13.ar.307c) the model s fp8 weight einsums (wo_a) against bf16 activations: dequant to float
    ops2 = [o.float() if o.dtype in (torch.float8_e4m3fn, torch.bfloat16) else o for o in ops]
    return _orig_einsum(eq, *ops2)


if not _AQ_DBG:
    torch.einsum = _einsum


def _topk_cuda(window_size, bsz, block_size, start_pos):
    matrix = torch.cat([
        torch.arange(min(window_size, start_pos + 1), device=device),
        window_size + torch.arange(block_size, device=device)])
    return matrix.int().view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


model.get_dspark_topk_idxs = _topk_cuda

device = torch.device("cuda:0")
cfg = json.load(open(CK + "/config.json"))["text_config"]
idx = json.load(open(CK + "/model.safetensors.index.json"))["weight_map"]
MAP = {
    "dim": "hidden_size", "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
    "head_dim": "head_dim", "rope_head_dim": "qk_rope_head_dim", "q_lora_rank": "q_lora_rank",
    "o_lora_rank": "o_lora_rank", "moe_inter_dim": "moe_intermediate_size",
    "n_routed_experts": "n_routed_experts", "n_shared_experts": "n_shared_experts",
    "n_activated_experts": "num_experts_per_tok", "route_scale": "routed_scaling_factor",
    "norm_eps": "rms_norm_eps", "vocab_size": "vocab_size", "hc_mult": "hc_mult",
    "hc_sinkhorn_iters": "hc_sinkhorn_iters", "hc_eps": "hc_eps", "window_size": "window_size",
    "dspark_block_size": "dspark_block_size", "dspark_noise_token_id": "dspark_noise_token_id",
    "dspark_target_layer_ids": "dspark_target_layer_ids", "n_mtp_layers": "num_nextn_predict_layers",
    "index_n_heads": "index_n_heads", "index_head_dim": "index_head_dim", "index_topk": "index_topk",
    "compress_ratios": "compress_ratios", "candidate_source_layer": "candidate_source_layer",
}
kw = {}
for field_name, cfg_key in MAP.items():
    if cfg_key in cfg:
        kw[field_name] = cfg[cfg_key]
valid = {f.name for f in dataclasses.fields(model.ModelArgs)}
kw = {k: v for k, v in kw.items() if k in valid}
args = model.ModelArgs(**kw)
args.compress_ratios = tuple(list(args.compress_ratios) + [0] * args.n_mtp_layers)
args.n_routed_experts = 128   # the dspark stages run 128 experts (the checkpoint s mtp gates are [128, dim])
# (13.ar.333) THE DRAFT S ROUTING: the checkpoint s config key is dspark_num_experts_per_tok = 3, which this
# model.py names dspark_n_activated_experts (left at 0 = fall back to the main 6: wrong for the draft).
args.dspark_n_routed_experts = 128
args.dspark_n_activated_experts = int(cfg.get("dspark_num_experts_per_tok", 3))
args.max_seq_len = 32768      # the rope/window tables must cover the decode position (the default 4096 is too small)
print("[ref] mapped: dim=%d n_heads=%d n_layers=%d cr=%d" % (args.dim, args.n_heads, args.n_layers, len(args.compress_ratios)))
print("[ref] args: dim=%d n_heads=%d head_dim=%d n_mtp=%d noise=%d block=%s" % (
    args.dim, args.n_heads, args.head_dim, args.n_mtp_layers,
    getattr(args, "dspark_noise_token_id", -1), getattr(args, "dspark_block_size", -1)))


def _t(name):
    with safe_open(CK + "/" + idx[name], "pt") as h:
        return h.get_tensor(name)


def load_stage(stage_id):
    blk = model.DSparkBlock(args.n_layers + stage_id, args).to(device)
    pre = "mtp.%d." % stage_id
    sd = {}
    params = dict(blk.named_parameters())
    for name in idx:
        if name.startswith(pre):
            key = name[len(pre):]
            v = _t(name).to(device)
            p = params.get(key)
            if p is not None and p.dtype != v.dtype:
                if p.dtype == getattr(torch, "float4_e2m1fn_x2", None):
                    v = v.view(p.dtype)   # the checkpoint stores the fp4 weights byte-packed
                else:
                    v = v.to(p.dtype)
            sd[key] = v
    miss, unexp = blk.load_state_dict(sd, strict=False)
    shown = [m for m in miss if "glm" not in m.lower()]
    if shown:
        print("[ref] stage%d missing %s" % (stage_id, shown[:8]))
    blk.eval()
    return blk


stages = [load_stage(s) for s in range(3)]

# the shared embed/head (the main model's)
embed_w = _t("embed.weight").to(device)
head_w = _t("head.weight").to(device)
# (13.ar.307d) attach the shared modules the official forward_embed/forward_head assert on
_emb = model.ParallelEmbedding(args.vocab_size, args.dim).to(device)
with torch.no_grad():
    _emb.weight.copy_(_t("embed.weight"))
_hd = model.ParallelHead(args.vocab_size, args.dim).to(device)
with torch.no_grad():
    _hd.weight.copy_(_t("head.weight").float())
for _st_ in stages:
    _st_.head = _hd
    _st_.embed = _emb
print("[ref] loaded 3 stages + shared embed/head (attached)")


@torch.no_grad()
def draft(main_hidden, anchor_ids, start_pos=27992):
    """main_hidden [bs][n][15360]; anchor_ids [bs][1]; start_pos = the anchor's position (the rope/window)."""
    bs, n = anchor_ids.shape[0], anchor_ids.shape[1]
    x = None
    main_x = None
    for _si, st in enumerate(stages):
        if getattr(st, "main_proj", None) is not None:
            print("[ref-dbg] main_hidden nan=%d absmean %.5f" % (int(torch.isnan(main_hidden).sum()), float(torch.nan_to_num(main_hidden).abs().mean())))
            print("[ref-dbg] mp.weight dtype %s scale dtype %s" % (st.main_proj.weight.dtype, st.main_proj.scale.dtype))
            mx = st.main_norm(st.main_proj(main_hidden))
            ids = torch.full((bs, args.dspark_block_size), args.dspark_noise_token_id, dtype=torch.long, device=device)
            ids[:, 0] = anchor_ids.reshape(bs, -1)[:, 0]
            x = torch.nn.functional.embedding(ids, embed_w)
            print("[ref-dbg] embed nan=%d absmean %.5f ids %s" % (int(torch.isnan(x).sum()), float(torch.nan_to_num(x).abs().mean()), ids.tolist()))
            print("[ref-dbg] main_x nan=%d absmean %.5f" % (int(torch.isnan(mx).sum()), float(torch.nan_to_num(mx).abs().mean())))
            x = x.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            main_x = mx
        pre = model.make_identity_pre_mix(x, args.hc_mult)
        if x is not None:
            print("[ref-dbg] stage in absmean %.5f" % float(torch.nan_to_num(x).abs().mean()))
        x, pre = st.forward(x, start_pos, pre, main_x)  # the official block forward (no VL bias for text)
        print("[ref-dbg] stage out absmean %.5f nan=%d" % (float(torch.nan_to_num(x).abs().mean()), int(torch.isnan(x).sum())))
        if int(start_pos) == 27992:
            # (13.ar.334) the per-stage fork-point dumps: the stage s output streams and its ffn_pre
            import numpy as _np3
            _np3.save("/tmp/ref_st%d_x.npy" % _si, x.float().cpu().numpy())
            _np3.save("/tmp/ref_st%d_pre.npy" % _si, pre.float().cpu().numpy())
    # (13.ar.307d) the OFFICIAL head path: hc collapse + norm + the shared head + the markov walk per slot
    print("[ref-dbg] x (streams) absmean %.5f" % float(x.abs().mean()))
    import numpy as _np2
    _np2.save("/tmp/ref_hid_%d.npy" % int(start_pos), stages[-1].hc_pre(x, pre).float().cpu().numpy())
    # (13.ar.333) the head's exact input: norm(hc_pre(x, pre)) -- what the harness's stage-2 MoE x_out holds
    _np2.save("/tmp/ref_hx_%d.npy" % int(start_pos),
              stages[-1].norm(stages[-1].hc_pre(x, pre)).float().cpu().numpy())
    out_ids, logits, conf = stages[-1].forward_head(x, pre, anchor_ids[:, :1])
    import numpy as _np2
    _np2.save("/tmp/ref_outlogits_%d.npy" % int(start_pos), logits.float().cpu().numpy())
    print("[ref-dbg] logits absmax %.3f the row0 top5:" % float(logits.abs().max()))
    print(torch.topk(logits[0, 0].float(), 5))
    return out_ids


if __name__ == "__main__":
    # (13.ar.333) THE OFFICIAL INPUT (model.py Transformer.forward):
    #     main_hiddens.append(h.mean(dim=2))     # at the TOP of each target layer's iteration
    # = the residual STREAMS' mean over hc at the INPUT of layers 37/38/39 (= the MoE streams_out of
    # layers 36/37/38), NOT layer 37-39's x_out. Read from the verify replay e2e40_vt37, whose rows
    # 0..5 are the golden trajectory at positions 27992..27997 and whose dump/ has every layer s
    # streams_out as the post-reduction bf16 [T, HC*HID].
    import glob
    import os
    import numpy as np
    R = sorted(glob.glob("/opt/dlami/nvme/saboxu/runs/e2e40_vt37.*"))[-1]
    HC, HID = args.hc_mult, args.dim

    def _streams(layer):
        raw = np.fromfile(os.path.join(R, "dump", "moe%02d_streams_out.bin" % layer), dtype="<u2")
        t = torch.from_numpy(raw).view(torch.bfloat16).to(device).view(-1, HC, HID)
        return t.float().mean(dim=1).to(torch.bfloat16)       # [rows, HID] = model.py h.mean(dim=2)

    h3 = torch.cat([_streams(36), _streams(37), _streams(38)], dim=-1).unsqueeze(0)
    print("[ref] main_hidden (streams mean 36/37/38) %s absmean %.2f"
          % (tuple(h3.shape), float(h3.float().abs().mean())))
    # the golden tokens at positions 27992..27998 (27998: the row-5 argmax of the vt37 replay)
    gold = [201, 361, 38783, 33251, 1698, 7709, 81118]
    for r in range(6):
        # (13.ar.333) THE OFFICIAL TOKEN ALIGNMENT: draft_input_ids[0] is the token at the FIRST DRAFT ROW's
        # position start_pos+1 (the model s MTP convention: the row at p carries x_p and predicts x_p; SGLang
        # passes bonus_tokens here), while main_hidden is the target s hidden at start_pos.
        ids = torch.tensor([[gold[r + 1]]], dtype=torch.long, device=device)
        out = draft(h3[:, r:r + 1], ids, 27992 + r)
        print("[ref] start%d (anchor %d):" % (27992 + r, gold[r + 1]), out.tolist())
        if r == 0:
            L = torch.from_numpy(np.load("/tmp/ref_outlogits_27992.npy")[0, 0]).to(device)
            print("[ref] start27992 row0 top5:", torch.topk(L, 5).indices.tolist(), out.tolist())
