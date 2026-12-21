"""DeepSeek-V4.1-Flash: one MoE layer's tensors for demo.py, read from the checkpoint.

The checkpoint (a local snapshot of deepseek-ai/DeepSeek-V4.1-Flash: inference/config.json, the safetensors index and shards)
keeps the official names (layers.<l>.ffn.*). layer_tensors returns one layer's tensors for GPU `rank` of MoE TP `tp` under
the graph's names (demo.build_graph):
  gate_weight   layers.<l>.ffn.gate.weight, bf16 [384, 5120] (the router; the same on every GPU)
  gate_bias     layers.<l>.ffn.gate.bias, fp32 [384] (it picks the experts; text tokens use bias, not bias_vl)
  sgu_weight    the shared expert's w1 and w3 rows [I r, I (r + 1)) (I = 2304 / tp), stacked: e4m3 bytes [2 I, 5120]
  sgu_scales    their 32 x 32 block scales as gemm_fp8_tile's scale chunks (w8_scale_chunks)
  sd_weight     w2's columns [I r, I (r + 1)), then zero columns up to KO = shared_down_k(I): e4m3 bytes [5120, KO]
  sd_scales     their scale chunks (the padding's scales 2^0)
Every slice boundary is a multiple of 32, so the checkpoint's block scales are copied unchanged.

routed_tensors returns the routed experts (layers.<l>.ffn.experts.<e>.w1 | w2 | w3, MXFP4: e2m1 pairs with an e8m0 scale per 32)
for the given ranks, as tasks/swiglu_moe_experts.cuh reads them: 128 x 128 pieces (8 KB, [128 rows][64 B], the checkpoint's
bytes) with a 512-B scale chunk each (the scale of row r and K columns 32 j .. + 31 at byte 16 (r % 32) + 4 (r // 32) + j):
  w13         [384, 2 I, 2560]: per expert I / 64 items of the rows [I r + 64 m, + 64) of w1 then the same rows of w3, each in 40 K
              pieces
  w13_scales  [384, 2 I, 160]: their chunks in the same order
  w2          [384, 5120, IRP / 2]: per expert 40 output tiles of 128 rows, each in IRP / 128 K pieces of w2's columns [I r,
              I (r + 1)), then zero columns up to IRP = I padded to whole 128 (TP4: 576 -> 640)
  w2_scales   [384, 5120, IRP / 32] (the padding's scales 2^0)
With mega_w2_pack, W2 instead holds FlashInfer's shuffled [expert, output row, K/2] bytes. Its scales
use the same 32-row shuffle, then the 128x4 block-scale interleave in [expert, output tile, K tile] order.
"""
import json
import os

import torch
from safetensors import safe_open
from mirage.mpk.static_megakernel import w8_scale_chunks, tm_fp8_pack, tm_bf16_pack

INTER = 2304   # moe_inter_dim


def download_layer(checkpoint: str, layer: int, cache_dir: str = None, revision: str = None) -> str:
    """Return a local snapshot path with the layer's MoE tensors.

    A local directory is returned as it is. A Hugging Face repo id (deepseek-ai/DeepSeek-V4.1-Flash): resolve the revision
    (default: main) to one commit, then download inference/config.json, the index and the shards that hold layer `layer`'s
    MoE tensors only (the whole repo is about 510 GB)."""
    if os.path.isdir(checkpoint):
        return checkpoint
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    sha = HfApi().model_info(checkpoint, revision=revision).sha
    print(f"{checkpoint}: revision {revision or 'main'} = commit {sha}")
    index = hf_hub_download(checkpoint, "model.safetensors.index.json", revision=sha, cache_dir=cache_dir)
    with open(index) as f:
        where = json.load(f)["weight_map"]
    shards = sorted({f for name, f in where.items() if name.startswith(f"layers.{layer}.ffn.")})
    if not shards:
        raise ValueError(f"{checkpoint}: no MoE tensors of layer {layer}")
    return snapshot_download(checkpoint, allow_patterns=["inference/config.json", "model.safetensors.index.json"] + shards,
                             revision=sha, cache_dir=cache_dir)


def checkpoint_reader(snapshot: str):
    """Return read(name) -> CPU tensor. It opens each shard once (the index's weight_map)."""
    index = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))["weight_map"]
    files = {}

    def read(name: str) -> torch.Tensor:
        f = index[name]
        if f not in files:
            files[f] = safe_open(os.path.join(snapshot, f), "pt")
        return files[f].get_tensor(name)
    return read


def model_config(snapshot: str) -> dict:
    """inference/config.json: the official code's ModelArgs (experts, top-k, score function, route scale)."""
    return json.load(open(os.path.join(snapshot, "inference", "config.json")))


def piece_chunks(s: torch.Tensor) -> torch.Tensor:
    """Per-row e8m0 scales of pieces [..., 128 rows, 4] (bytes) -> their 512-B scale chunks [..., 512]."""
    return s.reshape(*s.shape[:-2], 4, 32, 4).transpose(-3, -2).reshape(*s.shape[:-2], 512)


def _pack_enabled(flags, define: str) -> bool:
    for flag in reversed(flags):
        name, eq, value = flag.partition("=")
        if name == "-D" + define:
            return not eq or int(value, 0) != 0
    return False


def mega_w13_pack_enabled(flags) -> bool:
    """Read the same -D option used by the CUDA epilogue."""
    return _pack_enabled(flags, "DSV41_MOE_MEGA_W13_PACK")


def mega_w2_pack_enabled(flags) -> bool:
    """Read the W2 layout opt-in shared by the checkpoint loader and graph builder."""
    return _pack_enabled(flags, "DSV41_MOE_MEGA_W2_PACK")


def mega_finalize_enabled(flags) -> bool:
    """Read the epilogue's BF16 GEMM2 rounding option for the demo reference."""
    return _pack_enabled(flags, "DSV41_MOE_MEGA_FINALIZE")


def mega_w2_logical_rows(device="cpu") -> torch.Tensor:
    """FlashInfer tile-M=128 shuffle: physical -> logical rows in one output tile."""
    physical = torch.arange(128, device=device)
    return (physical // 32) * 32 + (physical % 8) * 4 + (physical % 32) // 8


def mega_w13_logical_rows(device="cpu") -> torch.Tensor:
    """Physical -> logical [gate, up] rows for Mega's 128-row GEMM1 tile."""
    interleaved = mega_w2_logical_rows(device)
    return interleaved // 2 + (1 - interleaved % 2) * 64


def hop_wtrim_piece13(p: torch.Tensor) -> torch.Tensor:
    """HOP_MOE_TRIM W13 piece layout: hop_wpack_piece order with the m tiles
    permuted to [gate0, up0, gate1, up1, gate2, up2, gate3, up3] so the last
    item's 64 valid rows (gate/up features 0..31 of the item) are its first
    4 KB (TMA box of 64 rows instead of 128). Same bytes, bijection."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)   # m, half_row, gid, kk, half_pair, tig, byte
    q = q.permute(*range(nd), nd + 0, nd + 3, nd + 1, nd + 2, nd + 5, nd + 4, nd + 6)
    q = q.index_select(nd, torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=q.device))
    return q.reshape(p.shape)


def hop_wtrim_piece2(p: torch.Tensor) -> torch.Tensor:
    """HOP_MOE_TRIM W2 piece layout: K32-chunk-major [kk][m][half_row][lane]
    so the last K128 atom's one valid K32 chunk is its first 2 KB (TMA box of
    32 rows). Same bytes, bijection."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)   # m, half_row, gid, kk, half_pair, tig, byte
    q = q.permute(*range(nd), nd + 3, nd + 0, nd + 1, nd + 2, nd + 5, nd + 4, nd + 6)
    return q.reshape(p.shape)


def hop_wpack64_piece(p: torch.Tensor) -> torch.Tensor:
    """HOP_MOE_WPACK64 layout: hop_wpack_piece with the two row halves of a
    lane adjacent, so hop_mx_gemm reads both with one 64-bit shared load.
    Byte order [m=8][kk=4][lane=32][half_row=2][half_pair=2][byte=2] (W13/W2
    non-trim) or [kk=4][m=8][lane=32][half_row=2][half_pair=2][byte=2] (W2
    trim). A bijection: same bytes and values, only the load width changes."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)   # m, half_row, gid, kk, half_pair, tig, byte
    q = q.permute(*range(nd), nd + 0, nd + 3, nd + 2, nd + 5, nd + 1, nd + 4, nd + 6)
    return q.reshape(*lead, 128, 64)


def hop_wtrim64_piece13(p: torch.Tensor) -> torch.Tensor:
    """HOP_MOE_WPACK64 variant of hop_wtrim_piece13: same m-tile order so the
    last W13 item's valid 32 gate+32 up rows remain the first 4 KB."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)
    q = q.permute(*range(nd), nd + 0, nd + 3, nd + 2, nd + 5, nd + 1, nd + 4, nd + 6)
    q = q.index_select(nd, torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=q.device))
    return q.reshape(p.shape)


def hop_wtrim64_piece2(p: torch.Tensor) -> torch.Tensor:
    """HOP_MOE_WPACK64 variant of hop_wtrim_piece2: K32-chunk-major with the
    lane's two row halves adjacent; the last atom's valid chunk stays the
    first 2 KB [kk=0][m][lane][half_row][4 B]."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)
    q = q.permute(*range(nd), nd + 3, nd + 0, nd + 2, nd + 5, nd + 1, nd + 4, nd + 6)
    return q.reshape(p.shape)


def hop_wpack_piece(p: torch.Tensor) -> torch.Tensor:
    """Permute [..., 128 rows, 64 B] e2m1 pieces into the Hopper hop_mx_gemm
    fragment order (HOP_MOE_WPACK): for each (m-tile, K 32 chunk, row half)
    the 32 lanes' words are contiguous, one 32-bit word = 8 nibbles (low 16
    bits: a[0]/a[1], high 16: a[2]/a[3]). A bijection of the bytes: same
    8 KB/piece, same values, no arithmetic change."""
    lead = p.shape[:-2]
    nd = len(lead)
    q = p.reshape(*lead, 8, 2, 8, 4, 2, 4, 2)   # m, half_row, gid, kk, half_pair, tig, byte
    q = q.permute(*range(nd), nd + 0, nd + 3, nd + 1, nd + 2, nd + 5, nd + 4, nd + 6)
    return q.reshape(*lead, 128, 64)             # m, kk, half_row, lane=(gid,tig), half_pair, byte


def routed_tensors(read, layer: int, tp: int, ranks, device="cuda", experts: int = 384, dim: int = 5120,
                   *, mega_w13_pack: bool = False, mega_w2_pack: bool = False, name_prefix: str = None,
                   hop_wpack: bool = False, hop_trim: bool = False, hop_wpack64: bool = False) -> list:
    """The routed experts of layer `layer` for each rank in `ranks` of MoE TP `tp` (the module comment): a dict per rank, on
    `device` (or on device[i] for rank i: a list). With `mega_w13_pack`, apply Mega's up/gate interleave and 32-row shuffle
    to W13 values and scales inside each Mirage piece. `mega_w2_pack` uses the FlashInfer W2 layout described above."""
    if hop_wpack64:
        hop_wpack = True   # LDS.64 is a sub-layout of the packed fragment order
    if hop_trim:
        hop_wpack = True   # trim builds share the fragment layout with compact piece prefixes
    if hop_wpack and (mega_w13_pack or mega_w2_pack):
        raise ValueError("hop_wpack is the Hopper fragment layout; it cannot be combined with Mega's pack layouts")
    I = INTER // tp
    IP = -(-I // 64) * 64                   # the W13 items' rows (TP8's 288 -> 320; local_inter)
    IRP, MT, KT = -(-I // 128) * 128, IP // 64, dim // 128
    devs = list(device) if isinstance(device, (list, tuple)) else [device] * len(ranks)
    w13_rows = [mega_w13_logical_rows(d) for d in devs] if mega_w13_pack else [None] * len(ranks)
    w2_rows = [mega_w2_logical_rows(d) for d in devs] if mega_w2_pack else [None] * len(ranks)
    # (13.ar.182) DIAGNOSTIC ONLY, never a default: pad the allocator by PAD bytes before the four weight tensors, so
    # their base addresses move to a different memory partition. 13.ar.181 measured a stair-step in `mma` by SM block
    # (SM 96-111 p50 13824 against SM 128-143 p50 2240) that is neither contention nor residency; if it follows the
    # ADDRESS, this moves the slow block, and if it stays at 96-111 it is the SMs. Freed nowhere on purpose -- the
    # tensors are read-only for the run's duration, so the pad must outlive them.
    _pad_bytes = int(__import__("os").environ.get("DSV41_MOE_W13_PAD", "0"))
    _pad = [torch.empty(_pad_bytes, dtype=torch.uint8, device=d) for d in devs] if _pad_bytes else None
    out = [{"w13": torch.empty(experts, 2 * IP, dim // 2, dtype=torch.uint8, device=d),
            "w13_scales": torch.empty(experts, 2 * IP, dim // 32, dtype=torch.uint8, device=d),
            "w2": torch.empty(experts, dim, IRP // 2, dtype=torch.uint8, device=d),
            "w2_scales": torch.empty(experts, dim, IRP // 32, dtype=torch.uint8, device=d)} for d in devs]
    for e in range(experts):
        x = lambda n: read(f"{(name_prefix or ('layers.' + str(layer)))}.ffn.experts.{e}.{n}").contiguous().view(torch.uint8)
        c1, c3, c2 = x("w1.weight"), x("w3.weight"), x("w2.weight")    # [INTER, dim / 2], [INTER, dim / 2], [dim, INTER / 2]
        d1, d3, d2 = x("w1.scale"), x("w3.scale"), x("w2.scale")       # [INTER, dim / 32], [INTER, dim / 32], [dim, INTER / 32]
        for o, r, dv, row_map, w2_row_map in zip(out, ranks, devs, w13_rows, w2_rows):
            w1, w3, w2, s1, s3, s2 = (v.to(dv) for v in (c1, c3, c2, d1, d3, d2))
            rows = slice(I * r, I * (r + 1))
            # this rank's I rows, then IP - I zero rows (their scales 2^0): the items are 64 rows
            def q64(a, fill):
                return pad_rows(a[rows], IP, fill)
            def item(a, b, n, fill):
                ab = torch.cat([q64(a, fill).view(MT, 64, n), q64(b, fill).view(MT, 64, n)], 1)
                return ab if row_map is None else ab.index_select(1, row_map)
            p13 = item(w1, w3, dim // 2, 0).view(MT, 128, KT, 64).transpose(1, 2)
            p13p = (hop_wtrim64_piece13(p13) if hop_wpack64 else hop_wtrim_piece13(p13)) if hop_trim \
                else (hop_wpack64_piece(p13) if hop_wpack64 else (hop_wpack_piece(p13) if hop_wpack else p13))
            o["w13"][e].view(MT, KT, 128, 64).copy_(p13p)
            o["w13_scales"][e].view(MT, KT, 512).copy_(
                piece_chunks(item(s1, s3, dim // 32, 127).view(MT, 128, KT, 4).transpose(1, 2)))
            w2p = pad_rows(w2[:, I * r // 2:I * (r + 1) // 2], IRP // 2, 0, dim=1)
            s2p = pad_rows(s2[:, I * r // 32:I * (r + 1) // 32], IRP // 32, 127, dim=1)
            if w2_row_map is not None:
                w2p = w2p.reshape(KT, 128, IRP // 2).index_select(1, w2_row_map)
                s2p = s2p.reshape(KT, 128, IRP // 32).index_select(1, w2_row_map)
                o["w2"][e].copy_(w2p.view(dim, IRP // 2))
            else:
                p2 = w2p.reshape(KT, 128, IRP // 128, 64).transpose(1, 2)
                p2p = (hop_wtrim64_piece2(p2) if hop_wpack64 else hop_wtrim_piece2(p2)) if hop_trim \
                    else (hop_wpack64_piece(p2) if hop_wpack64 else (hop_wpack_piece(p2) if hop_wpack else p2))
                o["w2"][e].view(KT, IRP // 128, 128, 64).copy_(p2p)
            o["w2_scales"][e].view(KT, IRP // 128, 512).copy_(
                piece_chunks(s2p.reshape(KT, 128, IRP // 128, 4).transpose(1, 2)))
    return out


def unpack_pieces(w: torch.Tensor, chunks: torch.Tensor) -> torch.Tensor:
    """Packed pieces back to values: bytes [..., 128, 64] (e2m1 pairs, low nibble first) and their 512-B chunks [..., 512] ->
    fp64 [..., 128, 128] (a check of the packing: the demo's references)."""
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64, device=w.device)
    v = torch.stack([lut[(w & 15).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    s = chunks.view(*chunks.shape[:-1], 32, 4, 4).transpose(-3, -2).reshape(*chunks.shape[:-1], 128, 4).double() - 127
    return v * torch.exp2(s).repeat_interleave(32, -1)


def shared_down_k(inter: int) -> int:
    """Shared down's K on a GPU: its I columns padded to whole 256-column stages, at least 2 (gemm_fp8_tile; TP4: 576 -> 768)."""
    return max(512, -(-inter // 256) * 256)


def local_inter(tp: int) -> tuple:
    """(I, IP) of a GPU's shared and routed expert: I = 2304 / tp columns, IP = I padded to the tasks' 64-row items. TP8's
    I = 288 is not a multiple of 64 (swiglu_moe_experts' I % 64, gemm_fp8_tile's 128 weight rows a task: 2 I % 128), so it is
    padded to 320: the rows past I are zero and their scales 2^0 (e8m0 127), which makes the extra gate | up outputs 0 and
    silu(0) * 0 = 0 exact -- an fp32 accumulator adds it as a no-op, so the sum is the unpadded one's bits."""
    I = INTER // tp
    return I, -(-I // 64) * 64


def pad_rows(x: torch.Tensor, n: int, fill: int, dim: int = 0) -> torch.Tensor:
    """`x` with `n` - x.shape[dim] more entries (int8 bytes) of `fill` at the end of axis `dim` (0 for a weight's rows, 1 for
    w2's K columns). n <= the current size: x itself (never a shrink)."""
    if n <= x.shape[dim]:
        return x
    shape = list(x.shape)
    shape[dim] = n - shape[dim]
    return torch.cat([x, torch.full(shape, fill, dtype=x.dtype, device=x.device)], dim)


def layer_tensors(read, layer: int, tp: int = 4, rank: int = 0, device="cuda", name_prefix: str = None) -> dict:
    """Layer `layer`'s MoE tensors for GPU `rank` of MoE TP `tp` on `device`, by graph tensor name (the module comment). tp is
    1, 2, 4 or 8 (I a multiple of 64 after local_inter's padding: whole 128-row blocks of gate | up)."""
    assert tp in (1, 2, 4, 8) and 0 <= rank < tp
    p, (I, IP) = (name_prefix or f"layers.{layer}") + ".ffn.", local_inter(tp)
    KO, r = shared_down_k(IP), slice(I * rank, I * (rank + 1))
    r32 = slice(r.start // 32, r.stop // 32)
    w = {"gate_weight": read(p + "gate.weight"), "gate_bias": read(p + "gate.bias")}
    assert w["gate_weight"].dtype == torch.bfloat16 and w["gate_bias"].dtype == torch.float32
    e = lambda name: read(p + "shared_experts." + name)
    b = lambda t: t.contiguous().view(torch.uint8)   # e4m3 / e8m0 as bytes
    w["sgu_weight"] = torch.cat([pad_rows(b(e("w1.weight")[r]), IP, 0), pad_rows(b(e("w3.weight")[r]), IP, 0)])
    w["sgu_scales"] = w8_scale_chunks(torch.cat([pad_rows(b(e("w1.scale")[r32]), IP // 32, 127),
                                                 pad_rows(b(e("w3.scale")[r32]), IP // 32, 127)]))
    w2, s2 = b(e("w2.weight")[:, r]), b(e("w2.scale")[:, r32])
    # (as before: w2's columns, then zero columns up to KO; the scales one byte per 32 columns)
    w["sd_weight"] = torch.cat([pad_rows(w2, IP, 0, 1), torch.zeros(w2.shape[0], KO - IP, dtype=torch.uint8)], 1)
    w["sd_scales"] = w8_scale_chunks(torch.cat([pad_rows(s2, IP // 32, 127, 1),
                                                torch.full((s2.shape[0], KO // 32 - IP // 32), 127, dtype=torch.uint8)], 1))
    # (DSV41_W8_TILEMAJOR / DSV41_BF16_TILEMAJOR) tile/chunk-major weight layouts (the TMA maps w8tm/bf16tm)
    if os.environ.get("DSV41_W8_TILEMAJOR", "0") == "1":
        for k in ("sgu_weight", "sd_weight"):
            if w[k].shape[0] % 128 == 0 and w[k].shape[1] % 128 == 0:
                w[k] = tm_fp8_pack(w[k])
    if os.environ.get("DSV41_BF16_TILEMAJOR", "0") == "1":
        gw = w["gate_weight"]
        if gw.shape[0] % 128 == 0 and gw.shape[1] % 128 == 0:
            w["gate_weight"] = tm_bf16_pack(gw)
    return {k: v.contiguous().to(device) for k, v in w.items()}
