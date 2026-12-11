"""History-correct Engram inputs for independent harness verification.

Hashing reuses the stock SGLang CPU EngramHasher. Checkpoint rows are gathered
on CPU via safetensors slices; the enormous embedding table is never copied to
GPU. prefix_ids precedes current_ids (it must include the actual prompt exactly
once). No persistent hash state is guessed or mutated by rejected candidates.
"""
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
import json

import torch
from safetensors import safe_open


class SpecEngramInputs:
    def __init__(self, checkpoint, tokenizer, device='cpu', cache_rows=4096):
        from sglang.srt.layers.engram import EngramHasher, EngramLayout
        self.checkpoint = Path(checkpoint)
        config = json.loads((self.checkpoint / 'config.json').read_text())
        config = config.get('text_config', config)
        self.config = SimpleNamespace(**config)
        self.layout = EngramLayout.from_config(self.config)
        if self.layout is None:
            raise ValueError('Checkpoint contains no Engram layers')
        self.hasher = EngramHasher(
            self.layout, tokenizer, int(config['engram_pad_token_id']),
            int(config['engram_compressed_vocab_size']))
        self.device = torch.device(device)
        self.max_cache_rows = int(cache_rows)
        self.cache = OrderedDict()
        self.weight_map = json.loads((self.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
        self.handles = {}
        self.tables = {}
        for layer in self.layout.layer_ids:
            prefix = f'layers.{layer}.engram.embed'
            for suffix in ('weight', 'scale'):
                key = f'{prefix}.{suffix}'
                shard = self.weight_map[key]
                if shard not in self.handles:
                    self.handles[shard] = safe_open(str(self.checkpoint / shard), framework='pt', device='cpu')
                self.tables[(layer, suffix)] = self.handles[shard].get_slice(key)

    def hashes_for(self, prefix_ids, current_ids):
        prefix_ids = [int(t) for t in prefix_ids]
        current_ids = [int(t) for t in current_ids]
        n = self.layout.max_ngram_size
        full = prefix_ids + current_ids
        tokens = torch.zeros((len(current_ids), n), dtype=torch.int64)
        blocked = torch.ones_like(tokens, dtype=torch.bool)
        for row in range(len(current_ids)):
            pos = len(prefix_ids) + row
            for offset in range(n):
                if pos >= offset:
                    tokens[row, offset] = full[pos - offset]
                    blocked[row, offset] = False
        result, _ = self.hasher.hash_windows(tokens, blocked)
        return result

    def _row(self, layer, index):
        key = (int(layer), int(index))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        # FP8/E8M0 CPU indexing is byte-based. Decode MXFP8, round to BF16.
        weight = self.tables[(layer, 'weight')][index:index + 1].contiguous()
        scale = self.tables[(layer, 'scale')][index:index + 1].contiguous()
        values = weight.view(torch.float8_e4m3fn).float()
        factors = scale.view(torch.float8_e8m0fnu).float()
        dim = self.layout.head_dim
        assert values.numel() == dim and factors.numel() == dim // 32
        value = (values.reshape(dim // 32, 32) * factors.reshape(dim // 32, 1)).reshape(dim).bfloat16()
        self.cache[key] = value
        self.cache.move_to_end(key)
        while len(self.cache) > self.max_cache_rows:
            self.cache.popitem(last=False)
        return value

    def rows_for(self, prefix_ids, current_ids):
        hashes = self.hashes_for(prefix_ids, current_ids)
        out = {}
        for layer_index, layer in enumerate(self.layout.layer_ids):
            rows = []
            for token_row in range(hashes.shape[0]):
                rows.append(torch.cat([self._row(layer, int(index))
                                       for index in hashes[token_row, layer_index].tolist()]))
            width = (self.layout.max_ngram_size - 1) * self.layout.n_heads * self.layout.head_dim
            data = torch.stack(rows) if rows else torch.empty((0, width), dtype=torch.bfloat16)
            out[int(layer) - 1] = data.to(self.device)
        return out

    def assert_fixture(self, prefix_ids, current_id, fixtures):
        got = self.rows_for(prefix_ids, [current_id])
        report = {}
        for host, path in fixtures.items():
            import numpy as np
            reference = torch.from_numpy(np.fromfile(path, dtype=np.float32)).bfloat16().reshape(-1)
            actual = got[int(host)][0].cpu().reshape(-1)
            if actual.shape != reference.shape:
                raise AssertionError(f'Engram host {host} shape {actual.shape} != fixture {reference.shape}')
            diff = actual.float() - reference.float()
            report[int(host)] = {'equal': torch.equal(actual, reference),
                                 'max_abs': float(diff.abs().max()),
                                 'rel_rms': float(diff.norm() / reference.float().norm().clamp_min(1e-30))}
        if not all(row['equal'] for row in report.values()):
            raise AssertionError(f'Engram fixture mismatch: {report}')
        return report
