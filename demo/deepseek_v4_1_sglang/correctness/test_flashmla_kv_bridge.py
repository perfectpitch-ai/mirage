#!/usr/bin/env python3
"""Single-SM103 correctness gate for FlashMLA OQ; no weights or TP required.

Run on a free GPU: python correctness/test_flashmla_kv_bridge.py
"""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flashmla_attn_core import FlashMlaWoA


@torch.inference_mode()
def check(t):
    dev = torch.device('cuda')
    torch.manual_seed(127 + t)
    # Two physically disjoint compressed pools; alternate query page tables.
    cache = torch.randint(0, 256, (1024, 288), dtype=torch.uint8, device=dev)
    cache[:, 256:] = (torch.rand(1024, 32, device=dev) * 0.125).to(torch.float8_e4m3fn).view(torch.uint8)
    win_data = (torch.randn(128, 512, device=dev) * 16).to(torch.float8_e4m3fn).view(torch.uint8)
    win_scale = torch.randint(119, 123, (128, 16), dtype=torch.uint8, device=dev)
    window = torch.cat((win_data, win_scale), dim=1).view(128, 1, 1, 528)
    wi = torch.arange(128, dtype=torch.int32, device=dev).repeat(t, 1)
    wi[1, -1] = -1
    ci = torch.arange(512, dtype=torch.int32, device=dev).repeat(t, 1)
    ci[:, -1] = -1
    pt = torch.arange(4, dtype=torch.int32, device=dev).repeat(t, 1)
    pt[1::2] += 4
    pos = torch.arange(t, dtype=torch.int32, device=dev)
    q = torch.randn(t, 8, 512, dtype=torch.bfloat16, device=dev)
    sink = torch.randn(8, dtype=torch.float32, device=dev)
    out = torch.empty(t, 4096, dtype=torch.bfloat16, device=dev)

    with patch.dict(os.environ, {'DSV41_FLASHMLA_EXACT_COMPRESSED': '1',
                                 'DSV41_FLASHMLA_FUSED_KV': '1'}):
        core = FlashMlaWoA(dev, max_pos=t + 1)
    phases = torch.randn(t + 1, 32, device=dev)
    core.freqs[:, 0::2].copy_(phases.cos())
    core.freqs[:, 1::2].copy_(phases.sin())
    core.bind_compressed(cache, ci, pt)
    parts = torch.stack((q.float(), q.roll(3, dims=-1).float() * 0.5, q.roll(7, dims=-1).float() * 0.25))
    core.bind_prep(parts.reshape(3, t, -1), sink)
    core.bind_oq(out)
    core.bind_rows(wi, pos)

    def equal(ref, value):
        assert torch.isfinite(value).all().item()
        torch.testing.assert_close(value, ref, rtol=0, atol=0)

    core._fused_kv = False
    core._call_rows(window)
    eager_ref = out.clone()
    query_ref = core.q_rows.clone()
    core._fused_kv = True
    core._fused_rope = True
    core._call_rows(window)
    equal(eager_ref, out)
    equal(query_ref, core.q_rows)
    # Assert the intermediate contract too, not only attention's final reduction.
    keys = core._kv_bf16.view(-1, 512)
    win = win_data.view(torch.float8_e4m3fn).float().view(128, 16, 32)
    win = (win * torch.exp2(win_scale.float() - 127)[..., None]).reshape(128, 512).bfloat16()
    for r in (0, 1, 2):
        expected_window = win[wi[r].clamp_min(0).long()].masked_fill(wi[r, :, None] < 0, 0)
        equal(expected_window, keys[r * 128:(r + 1) * 128])
    assert core._kv_indices[1, 0, 127].item() == -1
    assert (core._kv_indices[:, 0, -1] == -1).all().item()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        core._call_rows(window)
    graph.replay()
    equal(eager_ref, out)
    pt[2].add_(4)
    pos[2].add_(1)
    graph.replay()
    remapped = out.clone()
    others = [r for r in range(t) if r != 2]
    equal(eager_ref[others], remapped[others])
    assert not torch.equal(eager_ref[2], remapped[2])
    core._fused_kv = False
    core._call_rows(window)
    equal(remapped, out)
    core._fused_rope = False
    core._call_rows(window)
    equal(remapped, out)
    print(f'T={t}: {out.numel()}/{out.numel()} outputs bit-exact; eager/graph, invalid keys and isolated row-2 remap PASS', flush=True)


if __name__ == '__main__':
    assert torch.cuda.get_device_capability() == (10, 3), 'Run this regression on SM103'
    for tokens in (6, 8):
        check(tokens)
