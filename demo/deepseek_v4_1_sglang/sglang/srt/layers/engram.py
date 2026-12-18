"""Minimal Engram hashing for the H100 port (the SGLang package is not installed on this host):
the same algorithm as the checkpoint's inference/engram.py (EngramLayout / NgramHashState), in the
EngramLayout.from_config / EngramHasher.hash_windows shape e2e_decode's spec Engram helper imports."""
from dataclasses import dataclass

import numpy as np
import torch


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer):
    from tokenizers import Regex, normalizers

    sentinel = ""
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = tokenizer.backend_tokenizer
    key_to_new = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(layer_ids, max_ngram_size, tokenizer_vocab_size):
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple
    num_embeddings: tuple
    primes: tuple
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, args):
        layer_ids = tuple(int(v) for v in getattr(args, "engram_layer_ids", ()))
        if not layer_ids:
            return None
        max_ngram_size = int(args.engram_max_ngram_size)
        n_heads = int(args.engram_n_heads)
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], int(args.engram_vocab_size) - 1
                for _ in range(n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(max_ngram_size=max_ngram_size, layer_ids=layer_ids,
                   num_embeddings=tuple(int(v) for v in args.engram_num_embeddings),
                   primes=tuple(primes), n_heads=n_heads, head_dim=int(args.engram_head_dim))


class EngramHasher:
    """hash_windows(tokens [R, max_ngram] int64 raw token ids (offset 0 = current), blocked [R, max_ngram] bool)
    -> (hashes [R, n_layers, n_heads * (max_ngram - 1)] table row indices, None)."""

    def __init__(self, layout, tokenizer, pad_token_id, compressed_vocab_size):
        self.layout = layout
        self.max_ngram_size = layout.max_ngram_size
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        assert vocab_size == compressed_vocab_size, (vocab_size, compressed_vocab_size)
        self.pad_id = token_map[pad_token_id]
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        self.offsets = torch.tensor(np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat]), dtype=torch.int64)
        self.primes = torch.tensor(layout.primes, dtype=torch.int64)      # [L, n-1, heads]
        self.multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)  # [L, n]
        self.token_map = torch.tensor(token_map, dtype=torch.int64)
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        self.offsets = self.offsets.to(self.device)
        self.primes = self.primes.to(self.device)
        self.multipliers = self.multipliers.to(self.device)
        self.token_map = self.token_map.to(self.device)
        return self

    @torch.inference_mode()
    def hash_windows(self, tokens, blocked):
        tokens = tokens.to(self.device)
        blocked = blocked.to(self.device)
        n = self.layout.max_ngram_size
        comp = self.token_map[tokens]
        comp = torch.where(blocked, torch.full_like(comp, self.pad_id), comp)
        # [R, n, L]
        products = comp.unsqueeze(-1) * self.multipliers.t().unsqueeze(0)
        rolling = products[:, 0, :]
        hashes = []
        for i in range(1, n):
            rolling = torch.bitwise_xor(rolling, products[:, i, :])
            hashes.append((rolling.unsqueeze(-1) % self.primes[:, i - 1, :]))
        result = torch.cat(hashes, dim=-1) + self.offsets.unsqueeze(0)
        return result, None


# ---- peer-sharded Engram embedding (SGLang's PEER_READ) ----
import torch.distributed as _dist


def _symm_alloc(nbytes, dev):
    from torch._C._distributed_c10d import _SymmetricMemory
    grp = _dist.group.WORLD
    buf = _SymmetricMemory.empty_strided_p2p((nbytes,), [1], torch.uint8, dev, grp.group_name)
    handle = _SymmetricMemory.rendezvous(buf)
    return buf, handle


class _PeerShards:
    """One Engram layer's sharded table (this rank's contiguous row range [start, start+count)) in symmetric
    memory: w_bias/s_bias [P] and starts [P] in the engram_gather_peer layout; lookup(ids) gathers bf16 rows."""

    def __init__(self, count, dim, adapter):
        import torch.distributed as dist
        self.count = int(count)
        self.dim = int(dim)
        self.mxfp4 = False
        self.ready = False
        self.adapter = adapter
        self.device = torch.device("cuda", dist.get_rank())
        # symmetric memory needs one buffer size on every rank: the shards differ by at most a row
        t = torch.tensor([self.count], dtype=torch.int64)
        parts = [torch.empty_like(t) for _ in range(adapter.world_size)]
        dist.all_gather(parts, t, group=getattr(adapter, "cpu_group", None))
        self.max_count = int(max(int(x) for x in parts))
        self.w_buf, self.w_handle = _symm_alloc(self.max_count * self.dim, self.device)
        self.s_buf, self.s_handle = _symm_alloc(self.max_count * (self.dim // 32), self.device)
        self.w_view = self.w_buf[:self.count * self.dim].view(self.count, self.dim)
        self.s_view = self.s_buf[:self.count * (self.dim // 32)].view(self.count, self.dim // 32)
        self.w_bias = None
        self.s_bias = None
        self.starts = None
        self.start = None

    def views(self):
        return self.w_view, self.s_view

    def connect(self, start, name):
        import torch.distributed as dist
        self.start = int(start)
        p = dist.get_world_size()
        t = torch.tensor([self.start], dtype=torch.int64, device=self.device)
        parts = [torch.empty_like(t) for _ in range(p)]
        dist.all_gather(parts, t)
        starts = torch.cat(parts).contiguous()
        w_ptrs = [int(v) for v in self.w_handle.buffer_ptrs]
        s_ptrs = [int(v) for v in self.s_handle.buffer_ptrs]
        wb = torch.tensor([w_ptrs[j] - int(starts[j]) * self.dim for j in range(p)],
                          dtype=torch.int64, device=self.device)
        sb = torch.tensor([s_ptrs[j] - int(starts[j]) * (self.dim // 32) for j in range(p)],
                          dtype=torch.int64, device=self.device)
        self.starts, self.w_bias, self.s_bias = starts.to(self.device), wb, sb
        self.ready = True

    def lookup(self, ids):
        ids = ids.contiguous()
        out = torch.empty((ids.numel(), self.dim), dtype=torch.bfloat16, device=self.device)
        import triton
        _peer_gather[(ids.numel(),)](ids.view(-1), out, self.w_bias, self.s_bias, self.starts,
                                     ids.numel(), self.starts.numel(), self.dim, 32,
                                     triton.next_power_of_2(self.dim))
        return out


from .engram_peer_kernel import _peer_gather
