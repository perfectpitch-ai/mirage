#!/usr/bin/env python3
"""flashmla_attn_core.py — TP8 FlashMLA + fused_wo_a (+ optional mxfp8 wo_b), one CUDA graph.

MXFP8 out is FlashInfer 128x4 swizzle — NOT mirage oa_q/zq_bytes (FINDINGS 12.62.95).
Graph may include q-prep from live wq_b_part and mxfp8_ll into partial (FINDINGS 12.62.98).
"""
from __future__ import annotations

import os

import torch
import flash_mla
from flash_mla.flash_mla_interface import FlashMLASchedMeta

D = 512
RD = 64
H_PAD = 64
H_LOCAL = 8
GROUP_K = H_LOCAL * D
WLEN = 128


class FlashMlaWoA:
    def __init__(self, device: torch.device, max_pos: int = 65536, mega_swapab: bool = False):
        self.device = device
        self._swapab = None
        self._oq_pdl = os.environ.get("DSV41_SA_FLASHMLA_PDL", "0") == "1"
        if mega_swapab:
            from sgl_nvidia_mega.deepseek_v41.sm103.attention.swapab import swapab_attention
            self._swapab = swapab_attention
        self.meta = FlashMLASchedMeta()
        self.scale = D ** -0.5
        self.q = torch.zeros(1, 1, H_PAD, D, dtype=torch.bfloat16, device=device)
        self.sink = torch.zeros(H_PAD, dtype=torch.float32, device=device)
        self.x = torch.empty(1, 1, GROUP_K, dtype=torch.bfloat16, device=device)
        self.freqs = torch.zeros(max_pos, 64, dtype=torch.float32, device=device)
        self.positions = torch.zeros(1, dtype=torch.int32, device=device)
        self.weight = torch.empty(1, 1024, GROUP_K, dtype=torch.bfloat16, device=device)
        self.indices = torch.zeros(1, 1, WLEN, dtype=torch.int32, device=device)
        self.topk_length = torch.zeros(1, dtype=torch.int32, device=device)
        self.topk_length.fill_(WLEN)
        self.extra_indices = None
        self.extra_topk = None
        self._graph = None
        self._codes = None
        self._scales = None
        self._out = None
        self._WA = None
        self._mx = None
        self._kc = None
        self._ek = None
        self._wq_b = None
        self._sink_src = None
        self._w_q = None
        self._w_s = None
        self._q_acc = torch.empty(H_LOCAL * D, dtype=torch.float32, device=device)
        self._q_rope = torch.empty(H_LOCAL, D, dtype=torch.float32, device=device)
        self._re = torch.empty(H_LOCAL, RD // 2, dtype=torch.float32, device=device)
        self._im = torch.empty(H_LOCAL, RD // 2, dtype=torch.float32, device=device)
        self._fr = torch.empty(RD, dtype=torch.float32, device=device)
        self._include_prep = False
        self._include_wob = False
        self._wob_in_graph = False
        self._include_oq = False
        self._oq = None
        self._tactic = None
        self._einsum_rope = None
        self._compressed = None
        self._exact_compressed = os.environ.get("DSV41_FLASHMLA_EXACT_COMPRESSED", "0") == "1"
        self._fused_kv = self._exact_compressed and os.environ.get("DSV41_FLASHMLA_FUSED_KV", "0") == "1"
        self._fused_rope = os.environ.get("DSV41_FLASHMLA_FUSED_ROPE", "0") == "1"
        self._native_order = os.environ.get("DSV41_FLASHMLA_NATIVE_ORDER", "0") == "1"
        if self._native_order and not self._fused_rope:
            raise ValueError("DSV41_FLASHMLA_NATIVE_ORDER requires DSV41_FLASHMLA_FUSED_ROPE=1")
        self._native_core = os.environ.get("DSV41_FLASHMLA_NATIVE_CORE", "0") == "1"
        if self._native_core and not (self._native_order and self._fused_kv):
            raise ValueError("native core requires native order and exact fused KV")
        self._rows = 1            # (13.ar.495) tokens a call; > 1 after bind_rows
        self._win = self._pos = None

    def enable_stock_einsum(self):
        from sglang.kernels.ops.attention.dsv4 import fused_rope_inplace
        self._einsum_rope = fused_rope_inplace
        self._freqs_complex = torch.view_as_complex(self.freqs.view(-1, RD // 2, 2))

    def _wa(self):
        if self._WA is None:
            from sgl_nvidia_mega.deepseek_v41.sm103.attention import wo_a as WA
            self._WA = WA
        return self._WA

    def _mxfp8(self):
        if self._mx is None:
            import sys
            sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
            from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
            self._mx = mxfp8_ll
        return self._mx

    def set_weights(self, wo_a_weight: torch.Tensor, freqs: torch.Tensor):
        w = wo_a_weight.unsqueeze(0) if wo_a_weight.dim() == 2 else wo_a_weight
        assert tuple(w.shape) == (1, 1024, GROUP_K), w.shape
        self.weight.copy_(w)
        fr = freqs.float().reshape(freqs.shape[0], -1)
        assert fr.shape[-1] == 64, fr.shape
        n = min(fr.shape[0], self.freqs.shape[0])
        self.freqs[:n].copy_(fr[:n])

    def bind_prep(self, wq_b_part: torch.Tensor, sink8: torch.Tensor):
        """Live attn buffers read inside the CUDA graph."""
        self._wq_b = wq_b_part
        self._sink_src = sink8
        self._include_prep = True

    def bind_oq(self, o_q: torch.Tensor):
        """Mirage bf16 o_q [T, H_LOCAL*D] written by FlashMLA (no fused_wo_a / mxfp8)."""
        # (13.ar.494) [T, H_LOCAL*D]: a T == 1 row was the only shape checked before
        assert o_q.shape[-1] == H_LOCAL * D, o_q.shape
        self._oq = o_q.view(-1, H_LOCAL * D)
        self._include_oq = True

    def bind_wob(self, w_q: torch.Tensor, w_s: torch.Tensor, out_bf16: torch.Tensor, in_graph: bool = False):
        """mxfp8_ll weights + bf16 partial; optionally inside the CUDA graph."""
        self._w_q, self._w_s, self._out = w_q, w_s, out_bf16
        self._include_wob = True
        self._wob_in_graph = bool(in_graph)
        # Pin tactic outside capture — select_tactic under graph capture invalidates it.
        mx = self._mxfp8()
        n, k = w_q.shape
        major, minor = torch.cuda.get_device_capability(w_q.device)
        self._tactic = mx.select_tactic(major * 10 + minor, n, k, mx.row_bucket(out_bf16.shape[0]))
        try:
            mx.precompile(w_q, [int(out_bf16.shape[0])])
        except Exception:
            pass

    def set_indices(self, window_rows, compress_idx=None):
        wr = window_rows.view(-1, window_rows.shape[-1])[0]
        if wr.dtype != torch.int32:
            wr = wr.to(torch.int32)
        n = min(WLEN, wr.numel())
        # Skip host copy when the shared window table did not change (e2e reps @ fixed pos).
        if getattr(self, '_idx_ptr', None) == wr.data_ptr() and getattr(self, '_idx_n', None) == n:
            return
        self.indices.zero_()
        self.indices[0, 0, :n].copy_(wr[:n])
        self.topk_length.fill_(n)
        self._idx_ptr, self._idx_n = wr.data_ptr(), n

    def bind_compressed(self, cache, indices, pages):
        # Keep live references: the preceding static kernel can update both the
        # compressed row and the selected indices during each graph replay.
        if cache.shape[-1] == 584:
            assert self._swapab is not None
            # The fixed-position harness owns a compact pool whose page table is
            # identity. Keep the live top-k tensor, including its -1 padding.
            page_ids = pages.view(-1)
            assert torch.equal(page_ids, torch.arange(page_ids.numel(), device=pages.device, dtype=pages.dtype))
            self._compressed = (cache.view(-1, 128, 1, 584), None, None)
            self.extra_indices = indices.view(1, 1, -1)
            self.extra_topk = torch.full((1,), indices.numel(), device=self.device, dtype=torch.int32)
            return
        self._compressed = (cache.view(-1, 288), indices.view(-1), pages.view(-1))
        n = indices.numel()
        assert n % 128 == 0, n
        self._extra_slots = torch.arange(n, device=self.device, dtype=torch.int32).view(1, 1, n)
        self.extra_indices = torch.empty_like(self._extra_slots)
        self.extra_topk = torch.full((1,), n, device=self.device, dtype=torch.int32)
        self._fp4_values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                                         0., -.5, -1., -1.5, -2., -3., -4., -6.], device=self.device)

    def _compressed_physical_rows(self):
        """Resolve the selected IDs through each query row's live page table."""
        _, selected, pages = self._compressed
        logical = selected.view(self._rows, -1).clamp_min(0).long()
        page = pages.view(self._rows, -1).gather(1, logical // 128)
        return (page.long() * 128 + logical % 128).flatten()

    def _decode_compressed(self):
        cache, selected, _ = self._compressed
        # Gather selected FP4 rows and convert only these to FlashMLA's FP8 KV.
        # This bridge is included in timed replay; it is not Mega's native pager.
        row = self._compressed_physical_rows()
        raw = torch.where(selected[:, None] >= 0, cache[row], 0)
        packed = raw[:, :256]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 32, 16).long()
        scale = raw[:, 256:].contiguous().view(torch.float8_e4m3fn).float()
        kv = (self._fp4_values[codes] * scale[..., None]).reshape(-1, 16, 32)
        self.extra_indices.copy_(torch.where(selected.view_as(self.extra_indices) >= 0, self._extra_slots, -1))
        return kv

    def _pack_compressed(self):
        kv = self._decode_compressed()
        if self._swapab is not None:
            return self._pack_mega_kv(kv.reshape(-1, D))
        exp = torch.ceil(torch.log2(kv.abs().amax(-1).clamp_min(1e-4) / 448.0))
        data = (kv * torch.exp2(-exp)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        return torch.cat((data.view(torch.uint8).reshape(-1, 512), (exp + 127).to(torch.uint8)),
                         dim=-1).view(-1, 128, 1, 528)

    @staticmethod
    def _pack_mega_kv(kv):
        # Mega V4 pages store all data rows first, then all scale rows.
        nope = kv[:, :448].reshape(-1, 7, 64)
        exp = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / 448.0))
        fp8 = (nope * torch.exp2(-exp)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        rope = kv[:, 448:].to(torch.bfloat16).contiguous().view(torch.uint8)
        data = torch.cat((fp8.view(torch.uint8).reshape(-1, 448), rope), dim=-1)
        scales = torch.nn.functional.pad((exp + 127).to(torch.uint8), (0, 1))
        return torch.cat((data.reshape(-1, 128 * 576), scales.reshape(-1, 128 * 8)), dim=-1).view(-1, 128, 1, 584)

    def _mega_window(self, cache):
        # Mirage's 528-byte SWA rows are packed per token, not per page.
        raw = cache.view(-1, 528)
        codes = raw[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        scales = torch.exp2(raw[:, 512:].float() - 127)
        kv = (codes.reshape(-1, 16, 32) * scales[..., None]).reshape(-1, D)
        if kv.shape[0] % 128:
            kv = torch.nn.functional.pad(kv, (0, 0, 0, -kv.shape[0] % 128))
        return self._pack_mega_kv(kv)

    def _prep_q(self):
        """In-place wq_b sum + RoPE + pad into self.q/self.sink. No new allocations.
        self._fr must already hold freqs[position] (baked when position is set; constant in e2e)."""
        parts = self._wq_b.view(torch.float32).view(-1, H_LOCAL * D)
        self._q_acc.copy_(parts[0])
        for p in range(1, parts.shape[0]):
            self._q_acc.add_(parts[p])
        self._q_rope.copy_(self._q_acc.view(H_LOCAL, D))
        c = self._fr[0::2]
        s = self._fr[1::2]
        a = self._q_rope[:, -RD::2]
        b = self._q_rope[:, -RD + 1::2]
        torch.mul(a, c, out=self._re)
        self._re.addcmul_(b, s, value=-1)
        torch.mul(b, c, out=self._im)
        self._im.addcmul_(a, s, value=1)
        a.copy_(self._re)
        b.copy_(self._im)
        self.q.zero_()
        self.q[0, 0, :H_LOCAL].copy_(self._q_rope)
        self.sink.zero_()
        # sink_src is already fp32 [H] or [H_LOCAL]
        self.sink[:H_LOCAL].copy_(self._sink_src.reshape(-1)[:H_LOCAL])

    def bind_rows(self, window_rows, positions):
        """T > 1: the rows' tables as LIVE device tensors.

        window_rows [T, W] int32 are rows of the flattened window cache (the layer refills them
        every block); positions [T] int32 are the rows' absolute RoPE positions. Both are read
        inside the graph, so nothing is baked and nothing is copied from the host.
        """
        T, W = window_rows.shape[0], window_rows.shape[-1]
        assert W == WLEN and window_rows.dtype == torch.int32, (window_rows.shape, window_rows.dtype)
        assert positions.dtype == torch.int32 and positions.numel() == T
        self._rows, self._win, self._pos = T, window_rows, positions.reshape(T)
        # BATCH_ROWS: one batch entry a token -- the decode kernel's native shape
        self.q_rows = torch.zeros(T, 1, H_PAD, D, dtype=torch.bfloat16, device=self.device)
        self.indices = torch.zeros(T, 1, WLEN, dtype=torch.int32, device=self.device)
        if self._exact_compressed:
            self._window_slots = torch.arange(T * WLEN, device=self.device, dtype=torch.int32).view(T, WLEN)
        self.topk_length = torch.full((T,), WLEN, dtype=torch.int32, device=self.device)
        self._q_acc_rows = torch.empty(T, H_LOCAL * D, dtype=torch.float32, device=self.device)
        self._re_rows = torch.empty(T, H_LOCAL, RD // 2, dtype=torch.float32, device=self.device)
        if self._compressed is not None:
            selected = self._compressed[1]
            n = selected.numel() // T
            assert n * T == selected.numel() and n % 128 == 0, (selected.numel(), T)
            self._extra_slots = torch.arange(n * T, device=self.device, dtype=torch.int32).view(T, 1, n)
            self.extra_indices = torch.empty_like(self._extra_slots)
            self.extra_topk = torch.full((T,), n, dtype=torch.int32, device=self.device)
            if self._fused_kv:
                from flashmla_kv_unpack import prepare
                self._kv_prepare = prepare
                self._kv_bf16 = torch.empty((T * (W + n), 1, D), dtype=torch.bfloat16, device=self.device)
                self._kv_indices = torch.empty((T, 1, W + n), dtype=torch.int32, device=self.device)

        if self._native_core:
            from flashmla_native_oq import NativeAttention
            self._native = NativeAttention(T, n if self._compressed is not None else 0, self.device)

    def _prep_q_rows(self):
        """Per row: sum wq_b's K parts, then the query RoPE at that row's position.

        The same operations in the same order as the single-row `_prep_q` (fp32, K parts added
        one at a time, the products and sums exactly as there), with a row dimension.
        """
        T = self._rows
        parts = self._wq_b.view(torch.float32).view(-1, H_LOCAL * D)
        P = parts.shape[0] // T
        assert P * T == parts.shape[0] and P >= 1, (parts.shape[0], T)
        acc = self._q_acc_rows
        parts = parts.view(P, T, -1)
        acc.copy_(parts[0])
        for p in range(1, P):
            acc.add_(parts[p])
        q = acc.view(T, H_LOCAL, D)
        fr = self.freqs.index_select(0, self._pos.long())          # [T, 64]
        c = fr[:, 0::2][:, None, :]                                # [T, 1, RD/2]
        s_ = fr[:, 1::2][:, None, :]
        a = q[:, :, -RD::2]
        b = q[:, :, -RD + 1::2]
        re = self._re_rows
        torch.mul(a, c, out=re)
        re.addcmul_(b, s_, value=-1)                               # a*c - b*s, a and b still original
        torch.mul(b, c, out=b)
        b.addcmul_(a, s_, value=1)                                 # b*c + a*s, a still original
        a.copy_(re)
        self.q_rows.zero_()
        self.q_rows[:, 0, :H_LOCAL].copy_(q)
        self.sink.zero_()
        self.sink[:H_LOCAL].copy_(self._sink_src.reshape(-1)[:H_LOCAL])

    def _attend_exact_compressed(self, k_cache):
        if self._fused_kv:
            cache, selected, pages = self._compressed
            self._kv_prepare(k_cache, (selected, cache), pages, self.indices[:, 0],
                             self._fp4_values, self._kv_bf16, self._kv_indices)
            out, _, _ = flash_mla.flash_mla_sparse_fwd(
                self.q_rows[:, 0], self._kv_bf16, self._kv_indices, self.scale,
                attn_sink=self.sink)
            return out.unsqueeze(1)
        # Read the same live window rows and compressed IDs as the FP8 decode path.
        # BF16 exactly represents the decoded FP4 * E4M3 and E4M3 * E8M0
        # values in the supported exponent range. No new cache format is stored.
        pages = k_cache.view(-1, 528)
        ids = self.indices[:, 0]
        win = pages[ids.clamp_min(0).long()]
        codes = win[..., :D].contiguous().view(torch.float8_e4m3fn).float().view(-1, D // 32, 32)
        scale = torch.exp2(win[..., D:].float().reshape(-1, D // 32) - 127)
        window = (codes * scale[..., None]).reshape(-1, D)
        comp = self._decode_compressed().reshape(-1, D)
        kv = torch.cat((window, comp)).bfloat16().view(-1, 1, D)
        local = self._window_slots.masked_fill(ids < 0, -1)
        extra = self.extra_indices[:, 0]
        extra = torch.where(extra >= 0, extra + window.shape[0], extra)
        indices = torch.cat((local, extra), dim=-1).unsqueeze(1)
        out, _, _ = flash_mla.flash_mla_sparse_fwd(
            self.q_rows[:, 0], kv, indices, self.scale, attn_sink=self.sink)
        return out.unsqueeze(1)

    def _call_rows(self, k_cache):
        assert self._include_oq and self._swapab is None, \
            "rows path: FlashMLA -> o_q on the window-cache KV"
        if self._fused_rope:
            from flashmla_kv_unpack import prepare_query
            prepare_query(self._wq_b.view(torch.float32), self._pos, self.freqs, self.q_rows,
                          native=self._native_order)
            self.sink[:H_LOCAL].copy_(self._sink_src.reshape(-1)[:H_LOCAL])
        else:
            self._prep_q_rows()
        # The incoming table is newest first; native sparse_attn reads it in reverse.
        self.indices[:, 0].copy_(self._win.flip(-1) if self._native_order else self._win)
        if self._native_core:
            o = self._native.run(self.q_rows, self.sink, k_cache, self.indices[:, 0],
                                 self._compressed, getattr(self, "_fp4_values", None), self.scale)
        elif self._exact_compressed and self._compressed is not None:
            o = self._attend_exact_compressed(k_cache)
        else:
            kw = dict(
                q=self.q_rows, k_cache=k_cache, block_table=None, cache_seqlens=None, head_dim_v=D,
                tile_scheduler_metadata=self.meta, softmax_scale=self.scale, causal=False,
                is_fp8_kvcache=True, indices=self.indices, attn_sink=self.sink,
                topk_length=self.topk_length, use_legacy=False)
            if self._compressed is not None:
                kw["extra_k_cache"] = self._pack_compressed()
                kw["extra_indices_in_kvcache"] = self.extra_indices
                kw["extra_topk_length"] = self.extra_topk
            o, _lse = flash_mla.flash_mla_with_kvcache(**kw)
        live = o[:self._rows, 0, :H_LOCAL].reshape(self._rows, H_LOCAL, D)
        import os as _os
        if _os.environ.get("DSV41_OQ_DUMP"):
            self._o_raw = live.clone()
        if self._fused_rope:
            from flashmla_kv_unpack import store_output
            store_output(o, self._pos, self.freqs, self._oq, native=self._native_order)
            return None, None
        # the inverse RoPE on each head's channels 448..511, at the row's own position: the
        # inverse of the query's rotation, as the megakernel's wo_a epilogue does it, on bf16 via fp32
        fr = self.freqs.index_select(0, self._pos.long()).float()
        c = fr[:, 0::2][:, None, :]
        s_ = fr[:, 1::2][:, None, :]
        x = live[..., -RD::2].float()
        y = live[..., -RD + 1::2].float()
        torch.mul(y, c, out=y)
        y.addcmul_(x, s_, value=-1)                    # y*cos - x*sin, x still original
        x = x * c + (live[..., -RD + 1::2].float() * s_)
        live[..., -RD::2] = x.to(live.dtype)
        live[..., -RD + 1::2] = y.to(live.dtype)
        self._oq.copy_(live.reshape(self._rows, H_LOCAL * D))
        return None, None

    def _call(self, k_cache, extra_k_cache=None):
        if self._rows > 1:
            return self._call_rows(k_cache)
        if self._include_prep:
            self._prep_q()
        WA = self._wa()
        kw = dict(
            q=self.q, k_cache=k_cache, block_table=None, cache_seqlens=None, head_dim_v=D,
            tile_scheduler_metadata=self.meta, softmax_scale=self.scale, causal=False,
            is_fp8_kvcache=True, indices=self.indices, attn_sink=self.sink,
            topk_length=self.topk_length, use_legacy=False)
        if self._compressed is not None:
            extra_k_cache = self._compressed[0] if self._compressed[1] is None else self._pack_compressed()
        if extra_k_cache is not None and self.extra_indices is not None:
            kw["extra_k_cache"] = extra_k_cache
            kw["extra_indices_in_kvcache"] = self.extra_indices
            kw["extra_topk_length"] = self.extra_topk
        direct_oq = self._oq_pdl and self._include_oq and self._swapab is not None
        if self._swapab is None:
            o, _lse = flash_mla.flash_mla_with_kvcache(**kw)
            live = o[0, 0, :H_LOCAL]
        else:
            live = self._swapab(
                self.q[:, 0, :H_LOCAL],
                k_cache.view(-1, 128, 1, 584) if k_cache.shape[-1] == 584 else self._mega_window(k_cache),
                self.indices.view(1, -1), self.topk_length, self.sink[:H_LOCAL],
                extra_kv=extra_k_cache,
                extra_indices=self.extra_indices.view(1, -1) if extra_k_cache is not None else None,
                extra_lengths=self.extra_topk if extra_k_cache is not None else None,
                narrow_combine=True, cluster_merge=True,
                **({"pdl": True, "combine_entry_trigger": True,
                    "out": self._oq.view(1, H_LOCAL, D)} if direct_oq else {}),
            ).view(H_LOCAL, D)
        if self._einsum_rope is not None:
            out = live.view(1, H_LOCAL, D)
            self._einsum_rope(out[..., -RD:], None, self._freqs_complex,
                              positions=self.positions, inverse=True)
            y = torch.einsum("tgd,grd->tgr", out.view(1, 1, GROUP_K), self.weight).view(1, -1)
            mx = self._mxfp8()
            codes, scales = mx.quantize(y)
            a_q = codes.view(torch.uint8) if codes.dtype == torch.float8_e4m3fn else codes
            mx.linear(a_q, scales, self._w_q, self._w_s, out=self._out, tactic=self._tactic)
            return codes, scales
        if self._include_oq:
            if not direct_oq:
                self._oq.copy_(live.view(1, GROUP_K))
            return None, None
        x = live.view(1, 1, GROUP_K)
        if self._swapab is None:
            self.x.copy_(x)
            x = self.x
        codes, scales = WA.fused_rope_wo_a(
            x, self.weight, self.freqs, self.positions, early_trigger=False)
        if self._include_wob and self._wob_in_graph:
            mx = self._mxfp8()
            a_q = codes.view(torch.uint8) if codes.dtype == torch.float8_e4m3fn else codes
            mx.linear(a_q, scales, self._w_q, self._w_s, out=self._out, tactic=self._tactic)
        return codes, scales

    def capture(self, k_cache, position: int = 0, extra_k_cache=None):
        self._kc, self._ek = k_cache, extra_k_cache
        self.positions.fill_(int(position))
        # bake freqs row outside the graph (position constant in e2e harness)
        self._fr.copy_(self.freqs[int(position)])
        # warmup (may allocate once — outside capture)
        for _ in range(3):
            codes, scales = self._call(k_cache, extra_k_cache)
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            for _ in range(3):
                codes, scales = self._call(k_cache, extra_k_cache)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g):
                codes, scales = self._call(k_cache, extra_k_cache)
        torch.cuda.current_stream().wait_stream(s)
        self._graph, self._codes, self._scales = g, codes, scales
        return g

    def replay(self):
        assert self._graph is not None
        self._graph.replay()
        if self._include_wob and not self._wob_in_graph:
            mx = self._mxfp8()
            a_q = self._codes.view(torch.uint8) if self._codes.dtype == torch.float8_e4m3fn else self._codes
            mx.linear(a_q, self._scales, self._w_q, self._w_s, out=self._out, tactic=self._tactic)
        return self._codes, self._scales

    def run(self):
        """Replay child graph, or inline kernels when the current stream is capturing a parent graph.

        Nested cuGraphLaunch during capture raises CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED; the step
        CUDA graph must record FlashMLA+prep(+wob) as ordinary nodes instead.
        """
        if self._graph is not None and not torch.cuda.is_current_stream_capturing():
            return self.replay()
        assert self._kc is not None, "FlashMlaWoA.run: capture()/bind k_cache first"
        codes, scales = self._call(self._kc, self._ek)
        self._codes, self._scales = codes, scales
        return codes, scales


# back-compat helpers used by older e2e paths
def _rope_last64(q_heads, freqs, pos):
    x = q_heads.float()
    fr = freqs[pos].float().reshape(-1)
    c, s = fr[0::2], fr[1::2]
    a, b = x[:, -RD::2], x[:, -RD + 1::2]
    out = x.clone()
    out[:, -RD::2] = a * c - b * s
    out[:, -RD + 1::2] = b * c + a * s
    return out.bfloat16()
