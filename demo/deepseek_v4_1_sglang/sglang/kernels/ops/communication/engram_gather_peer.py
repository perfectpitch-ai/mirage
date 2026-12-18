"""Minimal engram_gather_peer for the H100 port: the same fp8 x e8m0 -> bf16 gather over the peer shard
mappings (w_bias / s_bias / starts) as preverify_fused's own CUDA kernel."""
import torch
from sglang.srt.layers.engram import _peer_gather


def engram_gather_peer(ids, out, w_bias, s_bias, starts, dim, fp8_block_size=32, mxfp4=False):
    assert not mxfp4 and fp8_block_size == 32
    ids_c = ids.contiguous()
    n = ids_c.numel()
    # out: [rows, cols, dim] or flat [rows*cols, dim]
    flat = out.view(-1, dim)
    assert flat.shape[0] == n and flat.is_contiguous() and flat.dtype == torch.bfloat16
    import triton
    _peer_gather[(n,)](ids_c.view(-1), flat, w_bias, s_bias, starts, n, starts.numel(), dim, 32,
                       triton.next_power_of_2(dim))
    return out
