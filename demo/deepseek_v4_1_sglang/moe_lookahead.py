"""Speculative MoE expert L2 prefetch (13.ar.213).

Predict layer L experts as top-6(sqrtsoftplus(gate_L @ u_{L-1})+bias). At MoE L
kernel_begin, PrefetchList pulls those experts w13 (and optionally w2) into L2
while the router still runs. Hit keeps warm lines, miss refetches via the
normal TMA path. Arithmetic unchanged (cache hint only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_PRED = None
_INSTALLED = False
# experts list must NOT live in w: demo.build does gpu_tensors=[{**w}] before compile_static.
_LA_EXPERTS = {}  # id(w) -> list[int]


def pred_for_layer(layer: int):
    global _PRED
    if os.environ.get("DSV41_MOE_LOOKAHEAD", "0") == "0":
        return None
    if _PRED is None:
        path = os.environ.get(
            "DSV41_MOE_LOOKAHEAD_PRED",
            str(Path(__file__).resolve().parent / "lookahead_pred_e2e40.json"),
        )
        _PRED = json.load(open(path))["pred"]
    return list(_PRED.get(str(layer), []))


def stash_views(w: dict, layer: int) -> None:
    experts = pred_for_layer(layer)
    if not experts or "w13" not in w:
        return
    experts = experts[:6]
    _LA_EXPERTS[id(w)] = experts
    for i, e in enumerate(experts):
        w[f"_la_w13_{i}"] = w["w13"][e]
    for i, e in enumerate(experts[:2]):
        w[f"_la_w2_{i}"] = w["w2"][e]


def attach_and_prefetch(mpk, w: dict) -> tuple:
    experts = _LA_EXPERTS.pop(id(w), None)
    if not experts:
        return 0, []
    cached = {}

    def a(k):
        if k in cached:
            return cached[k]
        cached[k] = mpk.attach_input(torch_tensor=w[k], name=k)
        return cached[k]

    pref = []
    total = 0
    for i in range(len(experts)):
        key = f"_la_w13_{i}"
        if key not in w or len(pref) >= 8:
            break
        dt = a(key)
        nbytes = int(w[key].numel()) // 16 * 16
        if nbytes <= 0:
            continue
        pref.append((dt, nbytes))
        total += nbytes
    for i in range(2):
        if len(pref) >= 8:
            break
        key = f"_la_w2_{i}"
        if key not in w:
            break
        dt = a(key)
        nbytes = int(w[key].numel()) // 16 * 16
        if nbytes <= 0:
            continue
        pref.append((dt, nbytes))
        total += nbytes
    mpk._prefetch = pref
    return total, experts


def install_compile_hook() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("DSV41_MOE_LOOKAHEAD", "0") == "0":
        return
    _INSTALLED = True
    from mirage.mpk import static_megakernel as _smk

    orig = _smk.StaticMegakernel.compile_static

    def compile_static(self, *a, **k):
        w = getattr(self, "_la_w", None)
        if w is not None and id(w) in _LA_EXPERTS:
            n, experts = attach_and_prefetch(self, w)
            if n and not getattr(install_compile_hook, "_reported", False):
                install_compile_hook._reported = True
                import sys
                print(
                    f"[la] MoE lookahead L2 prefetch: {n / 2**20:.1f} MB "
                    f"({len(self._prefetch)} ranges, experts {experts})",
                    file=sys.stderr,
                    flush=True,
                )
        return orig(self, *a, **k)

    _smk.StaticMegakernel.compile_static = compile_static
