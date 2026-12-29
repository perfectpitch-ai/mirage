"""The DeepSeek-V4.1-Flash static layers that dsv41_static_hook.py puts into SGLang (no SGLang import here): one TP rank's
attention (demo/deepseek_v4_1_csa2) and MoE (demo/deepseek_v4_1_moe), T = 8 rows. Without an exchange pool each is built for one
GPU: y is this rank's partial sum and SGLang's own all-reduce stays outside. With one (ExchangePool, torch symmetric memory over
the TP group) each is this rank of a layer on tp GPUs: the all-reduce is in the kernel (sum_store) and y is the sum; every rank's
layers must be built before any rank's first launch. SGLang's mHC stays outside. Serving build (-DSTATIC_RESET_IN_KERNEL),
launch_stream on the caller's stream.

  weights  this rank's shard from the checkpoint (the demos' layer_tensors); the MoE's expert bank is its own copy
  caches   bind_pools: the graph tensors rebound to SGLang's own pools (SGLANG_DSV4_KV_LAYOUT=v41_new: the kernels' row bytes):
           the window pool of the layer, the compressed KV and index K pools of its source layer, the compressor's ring.
           tables(): this step's locations out of SGLang's metadata. So SGLang's prefill fills what the kernels read, and a
           step with another row count runs SGLang's layer on the same state. Without bind_pools (the fallback for an SGLang on
           another layout) the layer keeps its own caches: replay() launches it over the prompt on SGLang's prefill x, the rows
           of every step must be those of the prompt, and every step after the prefill must run here
  sources  a Reuse or Reindex layer reads its source layers' tensors (Source): the same memory
"""
import hashlib
import json
import os
import sys
import threading
import time

import torch

ROOT = os.environ.get("DSV41_STATIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.append(os.path.join(ROOT, "demo"))   # the demos as packages: both have a demo.py and a weights.py

from deepseek_v4_1_csa2 import weights as attn_weights    # noqa: E402
from deepseek_v4_1_moe import weights as moe_weights      # noqa: E402


def _load_copy(path: str, name: str, tokens: int):
    """(11-21) the module at path as sys.modules[name], executed with STATIC_TOKENS = tokens: the demos' and this module's T is
    a module constant, so a process with layers of several T (DSV41_STATIC_T) has one copy of each per T > 8"""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    old = os.environ.get("STATIC_TOKENS")
    os.environ["STATIC_TOKENS"] = str(tokens)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    finally:
        if old is None:
            os.environ.pop("STATIC_TOKENS", None)
        else:
            os.environ["STATIC_TOKENS"] = old
    return mod


TOKENS = int(os.environ.get("STATIC_TOKENS", "8"))   # this module's T (a copy of it: layer_module)
if TOKENS == 8:
    from deepseek_v4_1_csa2 import demo as attn_demo      # noqa: E402
    from deepseek_v4_1_moe import demo as moe_demo        # noqa: E402
else:   # (the package's own demo modules are T = 8's)
    attn_demo = _load_copy(os.path.join(ROOT, "demo", "deepseek_v4_1_csa2", "demo.py"), f"deepseek_v4_1_csa2.demo_t{TOKENS}",
                           TOKENS)
    moe_demo = _load_copy(os.path.join(ROOT, "demo", "deepseek_v4_1_moe", "demo.py"), f"deepseek_v4_1_moe.demo_t{TOKENS}",
                          TOKENS)

T, HID = attn_demo.T, attn_demo.HID
assert T == TOKENS


def layer_module(tokens: int):
    """(11-21, DSV41_STATIC_T) this module's classes for layers of T = tokens: this module, or its copy of that T (its own demo
    modules; the weights module shared)"""
    if tokens == T:
        return sys.modules[__name__]
    return _load_copy(os.path.abspath(__file__), f"dsv41_static_layer_t{tokens}", tokens)
_readers = {}
# DSV41_STATIC_TIMING=1 (measurement, 2026-11-17): the timing build (every task stamps its start and end; dsv41_static_prof
# then samples per node). Not a serving number: the stamps cost a little in every task.
TIMING = os.environ.get("DSV41_STATIC_TIMING", "0") != "0"
# DSV41_DRAFT_TIMING=1: build only the draft stages (name_prefix mtp.*) with the timing hooks (Harness.task_times),
# leaving the target layers on the normal build/cache. For per-node draft attribution (e2e_decode draft_stamps dump).
def _timing_profile(name_prefix):
    return TIMING or (os.environ.get("DSV41_DRAFT_TIMING", "0") == "1" and str(name_prefix or "").startswith("mtp."))
I1C_VARIANTS = tuple(os.environ.get("DSV41_I1C_VARIANTS", "full_r2,full_r1,reindex").split(","))   # (DSV41_I1C)
# (11-20; v2 round 20) DSV41_SHARE_MODULES=1: same-kind layers share one kernel module, each with its own host context.
# Each layer is otherwise a module of its own (compile_static loads its own copy of the .so even from the build cache), so in
# situ every kernel's code comes from HBM. With it, the first layer of a kind builds and loads its module as before; a later
# layer whose generated layer.cu, flags, device and rank are the same does not build or load anything and instead adds a
# host slot to that module (host.cuh g_gpu_slots[slot]: its own G, Maps, out/scratch buffers, resets, counters, gen state,
# exchange region and argument bindings, built from this layer's own tensors exactly as a module of its own does). The
# compiled kernel code and the static task table are shared (identical layer.cu / rank), so the code stays in L2 between the
# layers of the kind. No buffer is aliased and no rebinding between layers is needed: the layers' launches pass their own
# slot's G and Maps by value (eager launch_stream and CUDA-graph capture both bake that slot's arguments). Per-slot reset
# export/state/fire preserve the per-layer reset plan exactly. Not with the timing build or the in-situ samples (each reads
# its module's stamps).
SHARE = os.environ.get("DSV41_SHARE_MODULES", "0") != "0"
_SHARED = {}   # md5 of layer.cu, the flags, device, rank and GPU count -> {"sk": first StaticKernel, "n": next slot}
_SHARE_LOCK = threading.Lock()
PROF_SHARE = SHARE and bool(os.environ.get("DSV41_STATIC_PROF"))


def _head_demo():
    """head_demo.py beside this file, whatever sys.path the process has (a bench script elsewhere, the forced boot); T > 8: its
    copy of this T"""
    here = os.path.dirname(os.path.abspath(__file__))
    if T != 8:
        return _load_copy(os.path.join(here, "head_demo.py"), f"head_demo_t{T}", T)
    if here not in sys.path:
        sys.path.insert(0, here)
    import head_demo
    return head_demo


class _ShareHit(Exception):
    def __init__(self, entry):
        super().__init__("module shared")
        self.entry = entry


def backed(v: torch.Tensor, rows: int) -> bool:
    """(DSV41_STATIC_ROWS) v (contiguous) is the first rows of a buffer of at least `rows` rows of its row stride (GLM's
    dsa_static_layer._backed): a kernel bound to it may read past v's rows."""
    rowb = v[0].numel() * v.element_size() if v.dim() > 1 else v.element_size()
    return v.is_contiguous() and v.untyped_storage().nbytes() - v.storage_offset() * v.element_size() >= rows * rowb


def _install_l2_prefetch(mb: float) -> None:
    """STATIC_L2_PREFETCH for the DSV41 layers: the layer's first GEMMs' weights, pulled into L2 by the CTAs that are
    already waiting at the start.

    Why it is worth trying here: every launch's prologue sits at the TP start barrier for ~18 us (the 1453 us of
    inter-kernel gaps in FINDINGS 12.45.5) while the layer's first GEMMs have not started reading their weights yet.
    Those CTAs have idle bandwidth and nothing else to do. The demo's glm53 layers have had this since it was written;
    the DSV41 layers never called it, so it has never been measured on this model.

    stop_at names the DSV41 cores (moe_demo's expert node, csa2 demo's attention core): past them the GEMMs run long
    after the start, and their weights in flight then would only take bandwidth from the first ones.

    It changes no arithmetic -- it is a cache hint plus a pointer list, so it is bit-neutral by construction -- but a
    build flag changes, so every layer recompiles once.

    DSV41_STATIC_PREFETCH_MB (default 0 = off, the measured default is whatever this says; see FINDINGS 12.46).
    """
    from mirage.mpk import static_megakernel as _smk
    _PF["mb"] = mb
    if _PF["done"] or mb <= 0:
        return
    _PF["done"] = True
    orig = _smk.StaticMegakernel.compile_static

    def compile_static(self, *a, **k):
        try:
            # (13.ar.53) DSV41_STATIC_PREFETCH_ALL: cover the whole layer, not only the GEMMs before the core.
            # At B=1 an attention layer is 50.5 MB of weights against M=8 of arithmetic, and B300's L2 is 126.5 MB,
            # so the entire layer fits in L2. prefetching only up to sparse_attn (the original stop_at) stages ~7.5 MB
            # and leaves the 43 MB behind the core -- the part that is actually read slowly -- go straight to HBM.
            # The reason the original cut it there is that in-flight prefetch takes bandwidth from the previous
            # kernel's tail; at B=1 that tail is idle, which is what this trades on.
            _late = os.environ.get("DSV41_STATIC_PREFETCH_LATE", "") not in ("", "0")
            # (moe-sched) DSV41_MOE_PREFETCH_FRONT=1: for a MoE layer, prefetch the gemm_tile weights (router
            # gate_weight first, then hc_mix's hc_fn_w -- trimmed to its valid rows by l2_prefetch_weights) in
            # the PDL prologue window. The shared expert (sgu/sd gemm_fp8_tile) tasks already load all their
            # weight stages into the ring before pdl_wait_task, so they are not listed here (no double read).
            _moe_front = os.environ.get("DSV41_MOE_PREFETCH_FRONT", "0") == "1"
            if _moe_front:
                from mirage.mpk.compiler import graph_nodes as _gn
                _is_moe = any(n.name == "swiglu_moe_experts" for n in _gn(self))
            else:
                _is_moe = False
            if _is_moe:
                n = self.l2_prefetch_weights(_PF["mb"], stop_at=(), kinds=("gemm_tile",))
            elif _late:
                # (attn-persist) prefetch the weights AFTER the core: wo_a/wo_b/hc_fn_w of an
                # attention layer (or the shared/post GEMMs behind the experts), which the
                # first SMs cannot prefill through their own loader. They land in L2 while
                # the previous kernel's tail drains (NBAR + pdl prefetch) or while the core
                # (sparse_attn / swiglu_moe_experts) runs.
                n = self.l2_prefetch_weights(_PF["mb"], stop_at=(), after=("sparse_attn", "swiglu_moe_experts"))
            else:
                _stop = () if os.environ.get("DSV41_STATIC_PREFETCH_ALL") else ("sparse_attn", "swiglu_moe_experts")
                n = self.l2_prefetch_weights(_PF["mb"], stop_at=_stop)
        except Exception:      # (a graph with neither core: nothing to stop at)
            n = 0
        _PF["bytes"] += n
        # (13.ar.29) report it: the list is what STATIC_L2_PREFETCH compiles into the layer, and without this line a run
        # that prefetched nothing and a run that prefetched and gained nothing look the same in the log.
        if n and not _PF.get("reported"):
            _PF["reported"] = True
            import sys as _sys
            print(f"[pf] L2 prefetch on: {n / 2 ** 20:.1f} MB listed for the first layer "
                  f"({len(getattr(self, '_prefetch', []))} ranges)", file=_sys.stderr, flush=True)
        return orig(self, *a, **k)

    _smk.StaticMegakernel.compile_static = compile_static


_PF = {"mb": 0.0, "done": False, "bytes": 0}


# (13.ar.108) which kinds may share a module. Attention sharing is bit-exact and MoE sharing is not (8 layers: the
# first shared MoE layer's outputs differ while the first shared attention layer's do not), so the two are separable
# while the MoE side is being fixed.
SHARE_KINDS = os.environ.get("DSV41_SHARE_KINDS", "attn,moe").split(",")
_KIND_SEQ = [0]

# ---- (struct-fusion) spill-free task outlining / shared gemm_tile / I1 spill flags -------------------------------
# All opt-in (default off); bit-exact codegen-only flags except -DI1_BF16/-DI1B_FQ which only change where the same
# values are loaded (prefetch/reload after the wait; bf16-packed across the rms_norm barrier).
#   DSV41_TASK_OUTLINE=1     every task body (attention + MoE, and the fused layers that inherit both flag lists) as a
#                            __noinline__ function: each task gets its own register frame, so the layer_kernel/switch
#                            keeps no live ranges and no poll loop inherits a neighbour's pressure (the FUSE spills).
#   DSV41_GT_SHARED=1        gemm_tile_task __noinline__ (TileJob by value): one copy per ROWS (64/128) shared by all
#                            gemm_tile nodes instead of one inlined copy per node (4x on full/reindex layers).
#   DSV41_I1_SPILLS=1        -DI1_BF16 -DI1B_FQ: fq/gamma/x reloaded after the poll wait instead of held across it
#                            (kills the local fq[4]/gamma/x[] spills in q_norm/kv_post/ckv_post/index_k_post/indexer_q).
_OUTLINE_DEFS = (
    "-DSA_NOINLINE", "-DHC_RUN_NOINLINE", "-DQN_NOINLINE", "-DKVP_NOINLINE",
    "-DGT_RUN_NOINLINE", "-DGF8_RUN_NOINLINE",
    "-DAQ_RUN_NOINLINE", "-DSU_NOINLINE", "-DCT_NOINLINE", "-DCKV_NOINLINE",
    "-DIKP_NOINLINE", "-DIQ_NOINLINE", "-DIS_NOINLINE", "-DIT_NOINLINE",
    "-DTR_NOINLINE", "-DEG_NOINLINE", "-DHCM_NOINLINE", "-DSW_RUN_NOINLINE",
)


def _struct_fusion_flags() -> list:
    out = []
    ol = os.environ.get("DSV41_TASK_OUTLINE", "").strip()
    if ol and ol != "0":
        out += list(_OUTLINE_DEFS)
    if os.environ.get("DSV41_GT_SHARED", "0") == "1":
        out.append("-DGT_TASK_NOINLINE")
    if os.environ.get("DSV41_I1_SPILLS", "0") == "1":
        out += ["-DI1_BF16", "-DI1B_FQ"]
    return out


def _kind(build) -> str:
    tag = f"{getattr(build, '__module__', '')}.{getattr(build, '__qualname__', '')}".lower()
    return "moe" if "moe" in tag else "attn"


def _build_shared(build, *args, **kw):
    if not SHARE:
        return (*build(*args, **kw), None)
    if TIMING:
        raise RuntimeError("DSV41_SHARE_MODULES: not with DSV41_STATIC_TIMING (each reads its module's task stamps)")
    from mirage.mpk import static_megakernel, static_schedule
    orig = static_megakernel.StaticMegakernel.compile_static
    key = []

    def compile_static(self, schedule_paths, gpu_tensors=None, out_dir=None, extra_flags=None, profile=False, device=0,
                       rank=None, exchange=None, defer=False):
        schedules = []
        for path in schedule_paths:
            with open(path) as f:
                schedules.append(json.load(f))
        h = hashlib.md5(static_schedule.generate_code(self, schedules, profile).encode())
        h.update(repr((list(extra_flags or []), int(device), rank, len(schedule_paths))).encode())
        shareable = (_kind(build) in SHARE_KINDS and rank is not None and not defer and not profile
                     and gpu_tensors is not None and exchange is not None
                     and os.environ.get("STATIC_MAPS_PTR", "0") == "0")
        if not shareable:   # no match possible: this layer builds and loads a module of its own
            _KIND_SEQ[0] += 1
            h.update(f":{_kind(build)}:{_KIND_SEQ[0]}".encode())
        keyd = h.hexdigest()
        if shareable:
            with _SHARE_LOCK:
                ent = _SHARED.get(keyd)
                slot = None
                if ent is not None:
                    slot = ent["n"]
                    if slot >= 128:
                        raise RuntimeError("DSV41_SHARE_MODULES: more than 128 layers of one kind")
                    ent["n"] = slot + 1
                    sk0 = ent["sk"]
            if slot is not None:   # this layer's own host context in the shared module (no build, no load, no aliasing)
                return sk0.with_slot(slot, gpu_tensors, int(device), int(rank), exchange)
        sk = orig(self, schedule_paths, gpu_tensors, out_dir, extra_flags=extra_flags, profile=profile, device=device,
                  rank=rank, exchange=exchange, defer=defer)
        if shareable:
            with _SHARE_LOCK:
                _SHARED.setdefault(keyd, {"sk": sk, "n": 1})
        key.append(keyd)
        return sk

    static_megakernel.StaticMegakernel.compile_static = compile_static
    try:
        sk, bufs, info = build(*args, **kw)
    finally:
        static_megakernel.StaticMegakernel.compile_static = orig
    return sk, bufs, info, None


def _fresh_buffer(nbytes: int, reset: int, dev):
    """A new buffer holding the declaration's reset pattern: one byte repeated, or the 16-bit Lamport mailbox
    sentinel 0x8000 (little-endian bytes 00 80; host.cuh fill_buf_reset, cuMemsetD16Async)."""
    if reset == 0x8000:
        buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        buf[0::2] = 0x00
        buf[1::2] = 0x80
        return buf
    if reset > 0:
        return torch.full((nbytes,), reset, dtype=torch.uint8, device=dev)
    return torch.zeros(nbytes, dtype=torch.uint8, device=dev)



def _exchange_region(nbytes: int, dev, group):
    """nbytes of torch symmetric memory over the process group, zero-filled (as SGLang's custom_all_reduce_v2 allocates its
    push buffers): (the tensor, its rendezvous handle, the multicast address)."""
    from torch._C._distributed_c10d import _SymmetricMemory
    buf = _SymmetricMemory.empty_strided_p2p((nbytes,), [1], torch.uint8, dev, group.group_name)
    handle = _SymmetricMemory.rendezvous(buf)
    mc = int(handle.multicast_ptr)
    if mc == 0:
        raise RuntimeError("the TP group's symmetric memory has no multicast address (NVLS)")
    buf.zero_()
    return buf, handle, mc


class ExchangePool:
    """The layers' exchange regions in one allocation over the process group (demo/glm53_flash/sglang_moe/moe_static_layer.py):
    `slots` regions of the first one's size, taken in the same order on every rank. It must stay referenced while the layers run."""

    def __init__(self, group, dev, slots: int, slot_bytes: int = 0):
        self.group, self.dev, self.slots, self.taken, self.buf = group, dev, slots, 0, None
        self.slot_bytes = slot_bytes   # (13.ar.293b) a fixed slot size: the first take's size can be too small
                                      # for a later one (the draft head's 4 MB logits exchange)

    def take(self, nbytes: int) -> tuple:
        """(the multicast address, this GPU's address) of the next region of nbytes."""
        if self.buf is None:
            self.slot = self.slot_bytes or -(-nbytes // 65536) * 65536
            self.buf, self.handle, self.mc = _exchange_region(self.slot * self.slots, self.dev, self.group)
        if os.environ.get("DSV41_E2E_POOLDBG"):
            import sys as _sys
            print("[pool] take %d nbytes=%d slot=%d slots=%d" % (self.taken, nbytes, getattr(self, "slot", -1), self.slots),
                  file=_sys.stderr, flush=True)
        assert nbytes <= self.slot and self.taken < self.slots, "ExchangePool: more or larger regions than its slots"
        off = self.taken * self.slot
        self.taken += 1
        # the local copy's view of this layer's region (the hop prototype reads the sum_store exchange through it;
        # the layer.cu's "exchange" tensors are placeholders, not this allocation)
        self.last_view = self.buf[off:off + nbytes]
        return self.mc + off, self.buf.data_ptr() + off


def reader(ckpt: str):
    return _readers.setdefault(ckpt, attn_weights.checkpoint_reader(ckpt))


def _routed_weights(read, layer, tp, rank, dev, name_prefix=None, experts=384, balanced_ep=None):
    flags = os.environ.get("DSV41_STATIC_FLAGS", "").split()
    # (13.ar.333) the DSpark draft MoE is NOT the balanced-EP kernel (that path is top-6-specific: its expert
    # dealing and static_assert assume K = 6, I = 576): balanced_ep=False gives it the plain TP8 shard layout.
    if ("-DDSV41_MOE_BALANCED_EP=1" in flags) if balanced_ep is None else balanced_ep:
        if tp != 8 or (T != 1 and not (os.environ.get("DSV41_E2E_T_ALLOW", "0") != "0")):
            raise ValueError("balanced MoE EP requires world TP8 and B=1")
        # Both EP groups store all experts, with identical TP4 shard layouts.
        # The selected experts are dealt between groups in the CUDA task.
        tp, rank = 4, rank % 4
    _li = moe_weights.local_inter(tp)
    _trim_row_pad = _li[0] < _li[1]   # TP8 (288 < 320): the last W13 item is padded
    _htrim = _trim_row_pad and os.environ.get("DSV41_HOP_MOE_TRIM", "0") == "1"
    _ctrim = os.environ.get("DSV41_STATIC_MOE_TRIM", "0") == "1"
    _w64 = os.environ.get("DSV41_HOP_MOE_WPACK64", "0") == "1"
    # (DSV41_DRAFT_MOE_E4M3) the three DSpark draft stages' routed experts only
    # (mtp.0 .. mtp.2, plain TP8, E=128, topk=3): pre-expand the MXFP4 nibbles to
    # exact e4m3 bytes (weights.py e4m3=True; 16 KB pieces in the fragment order
    # of hop_mx_gemm_e4m3_w13/_w2, 8 KB / 4 KB compact trim prefixes). The
    # target layers L0..L39 keep the packed MXFP4 path. Bit-identical values and
    # arithmetic; the target kernel is untouched.
    _e4m3 = (os.environ.get("DSV41_DRAFT_MOE_E4M3", "0") == "1"
             and str(name_prefix or "").startswith("mtp.") and tp == 8)
    return moe_weights.routed_tensors(
        read, layer, tp, [rank], dev,
        mega_w13_pack=moe_weights.mega_w13_pack_enabled(flags),
        mega_w2_pack=moe_weights.mega_w2_pack_enabled(flags),
        name_prefix=name_prefix, experts=experts,
        hop_wpack=os.environ.get("DSV41_HOP_WPACK", "0") == "1" or _htrim or _ctrim or _w64,
        hop_trim=_htrim,
        hop_wpack64=_w64,
        e4m3=_e4m3,
        hop_scale_half=_htrim and os.environ.get("DSV41_W13_SCALE_HALF", "0") == "1",
    )[0]


class PrefetchedWeights:
    """One layer's MoE weight tensors, read off the checkpoint before the layer is built.

    StaticMoE's __init__ spends 1.8 s of its 2.0 s in moe_weights.layer_tensors + routed_tensors -- the read, not
    the build (0.2 s). Passing this as weights_from= reuses the tensors, so the read can run on another thread
    while the previous layer is being built. Same tensors, same values: only the order of the reads changes."""

    def __init__(self, layer: int, ckpt: str, tp: int, rank: int, dev):
        read = reader(ckpt)
        w = moe_weights.layer_tensors(read, layer, tp, rank, dev)
        w.update(_routed_weights(read, layer, tp, rank, dev))
        self.layer, self.w, self.weight_keys = layer, w, list(w)


HC = 4   # mHC streams


def mhc_tensors(read, layer: int, kind: str, gamma_name: str, dev, stats: bool = False, shared: dict = None,
                name_prefix: str = None) -> dict:
    """The tensors of StaticMegakernel.dsv41_mhc_nodes for one sublayer (kind "attn" or "ffn"): the streams in and out, the mixes'
    weight (fn as bf16 hi | lo rows, padded to 128 rows), base and scale, pre, and with gamma_name the next sublayer's input.
    shared (a layer of another T, DSV41_STATIC_T): its weights (hc_fn_w, hc_small, gamma_next) instead of reading them."""
    z = lambda *shape, dt=torch.bfloat16: torch.zeros(*shape, dtype=dt, device=dev)
    if shared is not None:
        fn_w, small = shared["hc_fn_w"], shared["hc_small"]
    else:
        p = (name_prefix + ".") if name_prefix else f"layers.{layer}."
        fn, base, scale = (read(p + f"hc_{kind}_{n}").float() for n in ("fn", "base", "scale"))
        hi = fn.bfloat16()
        # DSV41_HC_FN64=1: the gemm_tile's 64-row box (MMA M = 64): only rows 0..47 (hi 24, lo 24) are read.
        # Saves 16 of the 80 zero rows per sublayer (5.24 -> 2.62 MB) and halves the hc_mix task's weight bytes.
        fn_rows = 64 if os.environ.get("DSV41_HC_FN64", "0") == "1" else 128
        assert 2 * fn.shape[0] <= fn_rows, f"hc fn {tuple(fn.shape)} does not fit {fn_rows} rows"
        fn_w = torch.cat([hi, (fn - hi.float()).bfloat16(),
                          torch.zeros(fn_rows - 2 * fn.shape[0], fn.shape[1], dtype=torch.bfloat16)])
        # (DSV41_BF16_TILEMAJOR) K64-chunk-major layout for the bf16tm gemm_tile weight map (hc_mix)
        if os.environ.get("DSV41_BF16_TILEMAJOR", "0") == "1" and fn_w.shape[0] % 128 == 0 and fn_w.shape[1] % 128 == 0:
            from mirage.mpk.static_megakernel import tm_bf16_pack
            fn_w = tm_bf16_pack(fn_w)
        fn_w = fn_w.to(dev).contiguous()
        small = torch.cat([base, scale]).to(dev).contiguous()
    w = dict(streams=z(T, HC * HID), streams_out=z(T, HC * HID), hc_fn_w=fn_w, hc_small=small,
             h_pre=z(T, HC, dt=torch.float32), x_out=z(T, HID))
    if gamma_name is not None:
        w["gamma_next"] = shared["gamma_next"] if shared is not None else read(gamma_name).bfloat16().to(dev).contiguous()
    if stats:   # only the coefficients: post and comb for SGLang's own post
        w.update(h_post=z(T, HC, dt=torch.float32), h_comb=z(T, HC * HC, dt=torch.float32))
    return w


class MhcMixin:
    """A static layer whose kernel also runs mHC: the streams it reads, and the state SGLang's next sublayer takes. Also the
    layer's bindings (every rebind goes through _rb; DSV41_SHARE_MODULES: _own before a launch)."""

    def _rb(self, name: str, ptr: int):
        """sk.rebind, remembered as this layer's binding; with a shared module only while this layer holds it (else _own).

        Memoized: a step re-binds the same addresses every launch (x, R, positions, the Engram rows), and a rebind is a
        host call per (name, tensor) inside host.cuh's maps. Skipping an unchanged one is exactly equivalent -- the
        binding is a slot's address, not a state machine -- and it is host time directly off the critical path: 40
        launches a step at ~18 us of Python each is what the GPU waits for (FINDINGS 12.53.3's 12 us p50 gap)."""
        if self.binds.get(name) == ptr:
            return
        self.binds[name] = ptr
        self.sk.rebind(name, ptr)

    def _init_binds(self, w: dict, first: dict):
        """(DSV41_SHARE_MODULES v2) this slot was initialised with this layer's own tensors, out buffers, maps and
        exchange region, so every binding the module reads is already this layer's; only remember the addresses so _rb
        skips unchanged rebinds. first is unused (no buffers are aliased between layers)."""
        for bg in (self.bufs or []):
            if isinstance(bg, dict):
                for name, t in bg.items():
                    if torch.is_tensor(t):
                        self.binds[name] = t.data_ptr()
        for name, t in w.items():
            if name not in self.binds and torch.is_tensor(t):
                self.binds[name] = t.data_ptr()
        if PROF_SHARE:   # this layer's own stamps and start-barrier word, bound like a graph tensor
            from mirage.mpk.static_harness import Harness
            lay = Harness(self.sk).layout
            dev = next(v.device for v in w.values() if torch.is_tensor(v))
            self.prof_stamps = torch.zeros(lay["num_sms"] * lay["num_stamps"], dtype=torch.int64, device=dev)
            self.prof_sb = torch.zeros(8, dtype=torch.int64, device=dev)
            for name, buf in (("@stamps", self.prof_stamps), ("@start_barrier", self.prof_sb)):
                self._rb(name, buf.data_ptr())
        if os.environ.get("DSV41_SHARE_LOG"):
            print(f"[dsv41_static] {type(self).__name__} L{self.layer}: slot {getattr(self.sk, 'slot', 0)} "
                  f"({len(self.binds)} tensors bound)", flush=True)

    def _own(self):
        """(DSV41_SHARE_MODULES v2) nothing to do: a layer's launch reads its own slot's G/Maps."""
        return

    def bind_streams(self, R: torch.Tensor):
        """The streams of this step's n <= T rows (n < T, DSV41_STATIC_ROWS: read in place when R is the first rows of a
        buffer of T rows (the kernel reads its idle rows too: a static layer's output), else copied into the layer's own)."""
        n = R.shape[0]
        assert R.is_contiguous() and R.dtype == torch.bfloat16 and R.shape[1:] == (HC, HID) and 0 < n <= T, \
            f"streams {R.shape} {R.dtype}"
        if n == T or backed(R, T):
            ptr = R.data_ptr()
        else:
            own = self.w["streams"]
            own.view(T, HC, HID)[:n].copy_(R)
            ptr = own.data_ptr()
        if self.binds.get("streams") != ptr:
            self._rb("streams", ptr)

    def triplet(self):
        """(pre [T, HC], post [T, HC], comb [T, HC, HC]) fp32 of this launch, what deepseek_v4_mhc's stats kernels return."""
        w, n = self.w, getattr(self, "rows", T)
        return w["h_pre"][:n], w["h_post"][:n], w["h_comb"].view(T, HC, HC)[:n]

    def hc_state(self, next, mhc):
        """deepseek_v4_mhc.HcState of the sublayer's end: R' (with the next layer's Engram in the kernel: R''), pre and, when the
        kernel made it and the next sublayer takes it, its input."""
        w, n = self.w, getattr(self, "rows", T)   # (n < T, DSV41_STATIC_ROWS: this step's live rows)
        return mhc.HcState(w["streams_eg" if "streams_eg" in w else "streams_out"].view(T, HC, HID)[:n], w["h_pre"][:n],
                           mhc.HcNormed(w["x_out"][:n]) if ("gamma_next" in w and next is not None) or "eg_gamma" in w
                           else None)
        # (eg_gamma, DSV41_EG_X: the Engram layer's attention input from R'', whatever next is: SGLang's post before an
        # Engram layer passes next=None, as it computes no input there)


# H1 stage A (DSV41_X_FLAG=1, docs/h1_design.md; serving builds with -DSTATIC_NO_START_BARRIER, mHC in the kernels): every
# kernel is built with -DSTATIC_X_FLAG; an attention layer's post stores its launch number into its own 32 words after x
# (G::xflag_out), and a MoE layer whose x is that attention's x_out polls them instead of waiting for the attention's grid
# (G::xflag_in). DSV41_X_FLAG_BIND=0: the same builds, the flags left unbound (the classic path: the same-binary arm).
# DSV41_X_FLAG=1: the MoE's whole front waits for the flag (pure H1); 2: only x's readers do (+ the front's weights early)
XFLAG = os.environ.get("DSV41_X_FLAG", "0") != "0"
XFLAG_PREFILL = os.environ.get("DSV41_X_FLAG", "0") == "2"
# stage B (DSV41_X_FLAG_ATTN=1, with DSV41_X_FLAG): also the attention after a MoE layer: the MoE's post (when it computes the
# next attention's input) stores its words, the attention whose x is that x_out polls them
XFLAG_ATTN = XFLAG and os.environ.get("DSV41_X_FLAG_ATTN", "0") != "0"
# DSV41_X_FLAG_ATTN_BIND=0: stage B's builds (the attention's modes in its kernel), the attention left unbound (it waits
# for the MoE's grid as before): stage A alone in the binary of stage A + B, for a same-binary arm
XFLAG_ATTN_BIND = os.environ.get("DSV41_X_FLAG_ATTN_BIND", "1") != "0"
# (DSV41_STATIC_QUANT_IN_COMBINE=1, default off) x_q from the post. Every layer kernel opens with an act_quant of its
# input x (the kernel before's hc_post_combine wrote x) and closes with a hc_post_combine that writes the next kernel's
# x. Under the switch the post also quantizes the x it writes -- act_quant's formula on the same bf16 values, into
# the NEXT kernel's x_q buffer -- and that kernel's opening act_quant has no task: its first GEMMs read x_q after the
# CTA's griddepcontrol.wait (the kernel before ended) instead of waiting for the act_quant tasks. The kernels build with
# -DHCP_WRITE_XQ (tasks/hc_post_combine.cuh); each pair is wired by _xq_prepare / _xq_link below: a kernel built with
# x written by its post offers its x_q ("xq_out", a stand-in tensor of its own); the next kernel of the other kind
# built after it (the chain's order: attention L, MoE L, attention L + 1, ...) takes the offer: it drops its act_quant
# and the offerer's "xq_out" is rebound to its x_q node buffer. A kernel with no offer keeps its act_quant (the first
# layer, a layer after an Engram host that derives x on the host, the draft stages (name_prefix), the head layer's MoE).
# Not with DSV41_X_FLAG (the x_q readers would have to be x readers) or the fused layer (built from these graphs).
QIC = os.environ.get("DSV41_STATIC_QUANT_IN_COMBINE", "0") == "1"
HCE = os.environ.get("DSV41_STATIC_HC_EPI_EARLY", "0") == "1"   # the combine's early epilogue (13.ar.578)
_XQ_PENDING = []   # [(layer, kind)] whose post writes the next kernel's x_q and that no kernel has taken yet


def _xq_bytes():
    from mirage.mpk.static_megakernel import zq_bytes
    return zq_bytes(T, HID)


def _xq_prepare(w: dict, kind: str, xq_next: bool, name_prefix, dev):
    """Before a kernel's build. xq_next: its post writes the next kernel's x, and that kernel (if it is built to take
    x_q from the post) gets x_q from here too -> w["xq_out"]. Returns the layer whose x_out this kernel reads as x when
    that layer's post writes x_q as well (then w["xq_ghost"]: this kernel's act_quant of x has no task), else None."""
    if not QIC:
        return None
    _is_draft = str(name_prefix or "").startswith("mtp.")
    if _is_draft:
        # (DSV41_DRAFT_QIC=1) the DSpark draft chain's posts offer x_q too: attn N -> moe N -> attn N+1 (the stages are
        # built in that order). Gated so a draft build order/flag change is a separate experiment from the target QIC.
        if os.environ.get("DSV41_DRAFT_QIC", "0") != "1":
            return None
    elif name_prefix is not None:
        return None
    xq_from = _XQ_PENDING.pop() if _XQ_PENDING else None
    if xq_from is not None:
        _ok = False
        if xq_from[1] != kind and "xq_out" in xq_from[0].w \
                and bool(getattr(xq_from[0], "draft", False)) == _is_draft:
            if not _is_draft:
                _ok = True
            else:
                try:
                    _cs = int(str(name_prefix).split(".")[1])
                except (IndexError, ValueError):
                    _cs = -99
                _ps = int(getattr(xq_from[0], "draft_stage", -99))
                _ok = (kind == "moe" and _cs == _ps) or (kind == "attn" and _cs == _ps + 1)
        if not _ok:
            _XQ_PENDING.append(xq_from)   # not this kernel's producer (a chain built in another order): the act_quant stays
            xq_from = None
    if xq_next:
        w["xq_out"] = torch.zeros(_xq_bytes(), dtype=torch.uint8, device=dev)   # re-bound to the next kernel's x_q by _xq_link
    if xq_from is not None:
        w["xq_ghost"] = True
    return xq_from[0] if xq_from is not None else None


def _xq_link(layer, kind: str, xq_from, w: dict):
    """After the build (w: the kernel's tensors, layer.w is set after this): this kernel's post's x_q goes to the next
    kernel (it takes the offer); with xq_from, that layer's post writes this kernel's x_q: its "xq_out" tensor slot is
    bound to this kernel's x_q node buffer."""
    if xq_from is not None:
        xq_from._rb("xq_out", layer.bufs[0]["x_q"].data_ptr())
        assert xq_from.binds.get("xq_out") == layer.bufs[0]["x_q"].data_ptr(), "xq_out: no tensor slot of that name"
    if QIC and "xq_out" in w:
        _XQ_PENDING.append((layer, kind))
XFLAG_BIND = os.environ.get("DSV41_X_FLAG_BIND", "1") != "0"
# stage C (DSV41_XFLAG_XLAYER=1): the same flag protocol between two FUSED layers. A fused layer's intra-layer
# attention->MoE x stays a graph edge inside the one kernel (see the assert in StaticFusedLayer.__init__), but its
# *input* x is the previous fused layer's x_out, which today waits for that layer's whole grid. In a captured graph
# that wait is the implicit node edge, so PDL never applies and each layer exposes its predecessor's collective
# tail (FINDINGS 12.62.76: hc_post_combine's all-reduce landing is 10-17 us and is the layer's LAST task). With the
# flag the layer starts and runs every task that does not read x, and waits only where it does. Bit-exact: the same
# tasks in the same order, only the point of the wait moves.
XLAYER = os.environ.get("DSV41_XFLAG_XLAYER", "0") != "0"
_XFLAG = {}   # an attention layer's x_out address -> its 32 flag words' address


def _bind_xflag_out(layer):
    """H1: this attention layer's post words (zeroed, owned by the layer) and its x_out's entry in _XFLAG."""
    w = layer.w
    w["xflag"] = torch.zeros(max(32, 4 * T), dtype=torch.int32, device=w["x_out"].device)
    if XFLAG_BIND:
        layer._rb("@xflag_out", w["xflag"].data_ptr())
        _XFLAG[w["x_out"].data_ptr()] = w["xflag"].data_ptr()


def _bind_xflag_in(layer):
    """H1: a MoE layer reading an attention layer's x_out in place polls that layer's words; else the classic wait (0)."""
    p = _XFLAG.get(layer.binds.get("x"), 0)
    if layer.binds.get("@xflag_in") != p:
        layer._rb("@xflag_in", p)
        if os.environ.get("DSV41_X_FLAG_LOG"):   # (a check: which layers poll a flag)
            print(f"[dsv41_static] H1: {type(layer).__name__} L{layer.layer}: "
                  f"{'polls the flag of the kernel before' if p else 'no flag (the wait for the grid)'}", flush=True)


def _xflag_out_fused(layer):
    """H1/C: this fused layer's 32 flag words, and its x_out -> words entry for the layer after it. Idempotent,
    and safe before the (possibly deferred) module exists: the tensor and the registry entry are made once, the
    kernel binding happens as soon as the schedule is loaded."""
    if getattr(layer, "xflag", None) is None:
        layer.xflag = torch.zeros(32, dtype=torch.int32, device=layer.w["a.x_out"].device)
        _XFLAG[layer.w["a.x_out"].data_ptr()] = layer.xflag.data_ptr()
    if getattr(layer, "sk", None) is not None and layer.binds.get("@xflag_out") != layer.xflag.data_ptr():
        layer._rb("@xflag_out", layer.xflag.data_ptr())


def _bind_xflag_in_fused(layer):
    """H1/C: a fused layer reading the previous fused layer's x_out in place polls that layer's words; else the
    classic wait for the grid (0). The fused layer binds its input as "a.x", not "x"."""
    p = _XFLAG.get(layer.binds.get("a.x"), 0)
    if layer.binds.get("@xflag_in") != p:
        layer._rb("@xflag_in", p)
        if os.environ.get("DSV41_X_FLAG_LOG"):
            print(f"[dsv41_static] H1C: StaticFusedLayer L{layer.layer}: "
                  f"{'polls the flag of the layer before' if p else 'no flag (the wait for the grid)'}", flush=True)


def _bind_x(layer, x: torch.Tensor):
    """Graph tensor x reads SGLang's x when it is contiguous bf16 [T, H] (a CUDA graph captures the address), else a copy.
    A step of n < T rows (DSV41_STATIC_ROWS): x read in place when it is the first rows of a buffer of T rows (a static layer's
    output: the kernel reads its idle rows too), else copied into the first rows of the layer's own."""
    n = x.shape[0]
    ok = x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1:] == (HID,) and (n == T or (0 < n < T and backed(x, T)))
    ptr = x.data_ptr() if ok else layer.w["x"].data_ptr()
    if layer.binds.get("x") != ptr:
        layer._rb("x", ptr)
    if not ok:
        layer.w["x"][:n].copy_(x)


class Sources:
    """The state one layer's readers share, by the checkpoint's source lists (model.py L1172): compress_cache and index_k from
    the last kv_source_layers entry, compress_idx from the last index_source_layers entry, candidates from
    candidate_source_layer."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.kv, self.index, self.cand = None, None, None

    def shared(self, layer: int, variant: str) -> dict:
        out = {}
        if variant in ("reuse", "reindex"):
            if self.kv is None:
                raise RuntimeError(f"layer {layer}: its KV source layer is not static (replace the group together)")
            out["compress_cache"] = self.kv["compress_cache"]
            if "compress_cache_data" in self.kv:
                out["compress_cache_data"] = self.kv["compress_cache_data"]
        if variant == "reuse":
            if self.index is None:
                raise RuntimeError(f"layer {layer}: its top-k source layer is not static")
            out["compress_idx"] = self.index["compress_idx"]
        if variant == "reindex":
            out["index_k"] = self.kv["index_k"]
            if self.cand is None:
                raise RuntimeError(f"layer {layer}: the candidate source layer is not static")
            out["candidates"] = self.cand["candidates"]
        return out

    def note(self, layer: int, w: dict):
        if layer in self.cfg["kv_source_layers"]:
            self.kv = w
        if layer in self.cfg["index_source_layers"]:
            self.index = w
        if layer == self.cfg["candidate_source_layer"]:
            self.cand = w


class StepTables:
    """One step's locations, one set for all the attention layers (their graph tensors are these): the first layer of a step fills
    them (tables), so no copy kernel sits between two static layers."""

    def __init__(self, dev, caps: dict):
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device=dev)
        self.t = {"positions": z(T), "window_rows": z(T, attn_demo.W), "window_loc": z(T), "req_slots": z(T, dt=torch.int64)}
        self.pages = {r: z(T, cap // 128) for r, cap in caps.items()}   # by compress ratio, entries of 128 rows
        self.compress_lengths = {r: z(T) for r in caps} if attn_demo.mega_dsm_enabled() else {}
        if attn_demo.mega_dsm_enabled():
            self.t["window_lengths"] = z(T)

    def _fill_lengths(self, core, n):
        if "window_lengths" not in self.t:
            return
        wlen = self.t["window_lengths"]
        wlen[:n].copy_(core.swa_topk_lengths.reshape(-1)[:n])
        wlen[n:].zero_()
        for ratio, length in self.compress_lengths.items():
            length[:n].copy_(((self.t["positions"][:n] + 1) // ratio).clamp(0, attn_demo.NC))
            length[n:].zero_()

    def fill(self, core, positions, req_pool_indices, n: int = T):
        """SGLang's metadata core (DSV4AttnMetadata) of this step of n <= T rows (n < T, DSV41_STATIC_ROWS: rows n .. T - 1
        as SGLang pads a CUDA graph's rows: position 0, request slot 0, KV slot 0, the window's rows 0 then -1, the page
        table's row 0s). DSV41_FILL_FUSED=1 (11-20 night): in one kernel (fill_tables.py), else as torch ops."""
        if os.environ.get("DSV41_FILL_FUSED", "0") != "0":
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import fill_tables
            fill_tables.fill(self, core, positions, req_pool_indices, T, n)
            self._fill_lengths(core, n)
            if os.environ.get("DSV41_FILL_CHECK", "0") != "0" and not torch.cuda.is_current_stream_capturing():
                got = {k: v.clone() for k, v in self.t.items()}
                gp = {r: p.clone() for r, p in self.pages.items()}
                self._fill_torch(core, positions, req_pool_indices, n)
                ok = all(torch.equal(got[k], self.t[k]) for k in got) and all(torch.equal(gp[r], self.pages[r]) for r in gp)
                print(f"[dsv41_static] DSV41_FILL_CHECK: the fused fill equals the torch fill: {ok}", flush=True)
                assert ok, "DSV41_FILL_FUSED: the fused fill differs"
            return
        self._fill_torch(core, positions, req_pool_indices, n)

    def _fill_torch(self, core, positions, req_pool_indices, n: int = T):
        t = self.t
        t["positions"][:n].copy_(positions.view(-1)[:n])
        t["window_rows"][:n].copy_(core.swa_page_indices[:n])
        t["window_loc"][:n].copy_(core.swa_out_cache_loc[:n])
        t["req_slots"][:n].copy_(req_pool_indices[:n])
        pt = core.page_table[:n].to(torch.int32)
        if n < T:   # SGLang's padding rows
            t["positions"][n:].zero_()
            t["window_rows"][n:].fill_(-1)
            t["window_rows"][n:, 0] = 0
            t["window_loc"][n:].zero_()
            t["req_slots"][n:].zero_()
            pt = torch.cat([pt, pt.new_zeros(T - n, pt.shape[1])])
        for r, pages in self.pages.items():
            # SGLang's pages: 256 / r rows; ratio 1 expands to entries of 128 (expand_index_page_table)
            e = (pt[:, :, None] * 2 + torch.arange(2, device=pt.device, dtype=torch.int32)).flatten(1) if r == 1 else pt
            m = min(e.shape[1], pages.shape[1])
            pages[:, :m].copy_(e[:, :m])
        self._fill_lengths(core, n)


def _launch(layer) -> None:
    """One sublayer's launch, for every class (StaticAttn, StaticMoE, StaticHead).

    DEPRECATED PATH (FINDINGS_correctness.md 12.59, 2026-11-29): the TP start barrier described here is abolished for
    the hop chain -- the cross-rank reduction is the 3-generation Lamport mailbox (AllReduceMHC), which is
    data-driven, replay-safe and PDL-compatible. The barrier assumed the host's launch spacing, which a graph replay
    does not provide (measured: third replay onward drifts; 40 layers 3.09x band). The text below is kept because it
    still describes the diagnostic/fallback builds.

    A serving build (-DSTATIC_RESET_IN_KERNEL) queues the launch on the caller's stream; the kernels keep the ranks
    together through core.cuh's TP start barrier. A host-reset build (DSV41_STATIC_SERVING=0) has no launch_stream at
    all: it memsets its buffers from the host before each launch and then waits, which is the "mailbox mode + a host barrier
    per sublayer" configuration FINDINGS 8.1 records as the finite baseline -- e2e_decode's _sync() then supplies the
    barrier. Which one is in use is read from the build (layout()["serving"]), never from the environment, so a flag
    and an env var that disagree cannot dispatch the wrong way.

    The stream is cached (set_launch_stream, once a step): torch.cuda.current_stream() builds a Stream object per call
    -- 80 calls a step, each through _get_device_index / is_available -- and the cudaStream_t it wraps is the same
    number for a whole step (a caller that changes streams inside a step must call it again).
    """
    sk = layer.sk
    if not hasattr(layer, "_serving"):
        layer._serving = bool(sk.layout().get("serving"))
    if layer._serving:
        sk.launch_stream(_STREAM[0] if _STREAM[0] else torch.cuda.current_stream().cuda_stream, layer.pdl)
        return
    sk.launch()
    sk.wait()


_STREAM = [0]


def set_launch_stream() -> None:
    """The stream this step's launches go on (cached for _launch: see its docstring). Call once per step, before any
    layer runs, and again after anything that changes the current stream."""
    _STREAM[0] = torch.cuda.current_stream().cuda_stream


def _wsf16_flag(flags: list) -> None:
    """(DSV41_WSCALE16 / DSV41_XSF128) the scale TMA maps (sf16 / sf128) and the matching kernel readers
    (gemm_fp8_tile.cuh)."""
    if os.environ.get("DSV41_WSCALE16", "0") == "1" and "-DDSV41_WSCALE16=1" not in flags:
        flags.append("-DDSV41_WSCALE16=1")
    if os.environ.get("DSV41_XSF128", "0") == "1" and T <= 8 and "-DFP8_XSF128=1" not in flags:
        flags.append("-DFP8_XSF128=1")


def _fp8_dualacc_flag(flags: list) -> None:
    """(DSV41_FP8_DUAL_ACC128) attention gemm_fp8_tile 128-row tasks: four 32-row
    issuer quarters, both stage-parity accumulators per warp (gemm_fp8_tile.cuh).
    Attention builds only (the MoE shared-expert gemm_fp8 nodes keep the default)."""
    if os.environ.get("DSV41_FP8_DUAL_ACC128", "0") == "1" and "-DDSV41_FP8_DUAL_ACC128=1" not in flags:
        flags.append("-DDSV41_FP8_DUAL_ACC128=1")


def tpb_flag(flags: list, tp: int, pdl: bool, what: str) -> None:
    """Legacy TP-barrier hook kept for call-site compatibility.

    DSV41 now runs TP synchronization through mailbox generation/counters only.
    This helper intentionally does nothing so all builds stay in PDL+mailbox mode.
    """
    return

_install_l2_prefetch(float(os.environ.get("DSV41_STATIC_PREFETCH_MB", "0") or 0))


class StaticAttn(MhcMixin):
    def __init__(self, layer: int, ckpt: str, rank: int, tp: int, dev, out_root: str, max_pos: int, sources: Sources, pdl: bool,
                 exchange_pool: ExchangePool = None, tables: StepTables = None, mhc: bool = False, stats: bool = False,
                 engram_kv: tuple = None, weights_from=None, step_gen: torch.Tensor = None,
                 name_prefix: str = None, cfg_override: dict = None, rows_tensor: torch.Tensor = None):
        """(13.ar.290) name_prefix/cfg_override: the DSpark draft layers ("mtp.0".."mtp.2") -- the same swa layer with
        the checkpoint's mtp.N tensor names and a draft cfg whose compress_ratios are all 0."""
        """engram_kv (11-20, DSV41_ENGRAM=2): (kv view, multicast address[, Engram layer, default the next[, rows]]) of
        engram_kv_buffer: this kernel also computes that layer's Engram kv into it (moe_demo.engram_kv_nodes), for the gate in
        the MoE kernel before that layer. rows (DSV41_EG_ROWS=1): {emb: engram_emb_buffer's view, emb_mc: its multicast
        address, and engram_rows_tables' tensors}: the n-gram rows looked up in this kernel too (run's ids each step).
        weights_from (11-21, DSV41_STATIC_T): the same layer of another T (StaticAttn of T = 8): its weight tensors, not read
        again (this layer's own: its inputs, outputs and state of T rows)."""
        cfg = cfg_override or sources.cfg
        self.T = T
        self.layer, self.pdl, self.steps, self.filled, self.pool, self.binds = layer, pdl, 0, 0, False, {}
        self.draft = bool(name_prefix and name_prefix.startswith("mtp."))
        try:
            self.draft_stage = int(str(name_prefix).split(".")[1]) if self.draft else -1
        except (IndexError, ValueError):
            self.draft_stage = -1
        self.variant = attn_weights.variant_of(cfg, layer)
        self.draft_full_context = bool(name_prefix and name_prefix.startswith("mtp.") and
                                       os.environ.get("DSV41_DRAFT_FULL_CONTEXT", "0") == "1")
        ratio = cfg["compress_ratios"][layer]
        self.ratio = ratio
        csrc = layer == cfg["candidate_source_layer"]
        rows = (max_pos + 2 + 255) // 256 * 256
        cap = max(((max_pos + 1) // max(ratio, 1) + 255) // 256 * 256, attn_demo.NC)
        sw = weights_from.w if weights_from is not None else None
        lt = {k: sw[k] for k in weights_from.weight_keys} if sw is not None else \
            attn_weights.layer_tensors(reader(ckpt), cfg, layer, tp, rank, rows, dev, name_prefix=name_prefix)
        self.weight_keys = list(lt)
        w = {**lt, **attn_demo.state_tensors(self.variant, ratio, csrc, cap, dev), **sources.shared(layer, self.variant)}
        if self.draft_full_context:
            if self.variant != "swa":
                raise ValueError("draft full context requires an MTP window-only layer")
            # The caller fills/rebinds these and window_rows before launching; positions
            # remains the query's absolute RoPE position, NOT the history length.
            w.update(draft_rows=torch.full((T, 5), -1, dtype=torch.int32, device=dev),
                     draft_history_len=torch.zeros(T, dtype=torch.int32, device=dev))
        self.engram = engram_kv is not None
        if self.engram:
            w.update(engram_kv_tensors(reader(ckpt), engram_kv[2] if len(engram_kv) > 2 else layer + 1, tp, rank, dev,
                                       engram_kv[0], sw))
            eg_rows = engram_kv[3] if len(engram_kv) > 3 else None
            if eg_rows is not None:   # the lookup's tensors (eg_ids, eg_emb_mc: stand-ins, rebound below and in run)
                w.update(eg_emb=eg_rows["emb"], eg_emb_mc=torch.zeros_like(eg_rows["emb"]),
                         eg_ids=torch.zeros(T, 24, dtype=torch.int64, device=dev),
                         **{k: eg_rows[k] for k in ("eg_tw", "eg_ts", "eg_starts")})
        if tables is not None:
            shared = {k: v for k, v in tables.t.items() if k in w}
            w.update(shared)
            if "compress_pages" in w:
                w["compress_pages"] = tables.pages[ratio]
            if "compress_lengths" in w:
                w["compress_lengths"] = tables.compress_lengths[ratio]
        if mhc or stats:
            w.update(mhc_tensors(reader(ckpt), layer, "attn",
                                 (name_prefix + ".ffn_norm.weight") if (mhc and name_prefix) else
                                 (f"layers.{layer}.ffn_norm.weight" if mhc else None), dev, stats, sw,
                                 name_prefix=name_prefix))
            os.environ["HC_DRY"] = os.environ.get("HC_DRY_ATTN", "0")
        if step_gen is not None:   # (FINDINGS 12.59.6) the Engram kv's generation: this kernel writes it (allreduce_send
            w["step_gen"] = step_gen   # TO_T) into generation step_gen % 3, the one the gate's reader polls
        if rows_tensor is not None:   # (SA idle-row exit) [1] int32 live-row scalar read by sparse_attn (RT_ROWS)
            w["valid_rows"] = rows_tensor
        out = os.path.join(out_root, f"rank{rank}", f"attn{layer}" + (f"_t{T}" if T != 8 else ""))   # (each T its own: its .so)
        flags = [f"-DSTATIC_PDL_TRIGGER={int(pdl)}"] + os.environ.get("DSV41_STATIC_FLAGS", "").split()
        flags += _struct_fusion_flags()
        _wsf16_flag(flags)
        _fp8_dualacc_flag(flags)
        # DSV41_STATIC_SERVING=0: the host reset path (static_launch memsets every buffer before each launch, and the
        # kernel always runs its TP start barrier). The serving build resets only 3 buffers per launch and leaves the
        # 7 by_reader ones to their readers, so whatever the harness wrote into them is consumed once.
        if os.environ.get("DSV41_STATIC_SERVING", "1") != "0":
            flags.insert(0, "-DSTATIC_RESET_IN_KERNEL")
            tpb_flag(flags, tp, pdl, "the attention build")
        if PROF_SHARE:
            flags.append("-DSTATIC_STAMP_REBIND")
        if XFLAG:
            assert mhc and "-DSTATIC_NO_START_BARRIER" in flags, "DSV41_X_FLAG: mHC in the kernels, a serving build"
            flags.append("-DSTATIC_X_FLAG")
            # (13.ar.598) DSV41_X_FLAG_FAST: skip griddepcontrol.wait in x_grid_wait, rely on x_flag_poll only
            if os.environ.get("DSV41_X_FLAG_FAST", "0") != "0":
                flags.append("-DSTATIC_X_FLAG_FAST=1")
        if QIC:   # (DSV41_STATIC_QUANT_IN_COMBINE) this kernel's post may write the next kernel's x_q
            assert not XFLAG, "DSV41_STATIC_QUANT_IN_COMBINE: not with DSV41_X_FLAG"
            flags.append("-DHCP_WRITE_XQ=1")
        if HCE:   # (DSV41_STATIC_HC_EPI_EARLY) the combine forms the part of its output that needs no other
            # GPU's sum before its wait for the sums (tasks/hc_post_combine.cuh HCP_EPI_EARLY; the same
            # multiply and add operations in the same order, only earlier)
            flags.append("-DHCP_EPI_EARLY=1")
        if os.environ.get("DSV41_HC_SSQ_PRE_GATHER", "0") not in ("", "0"):
            # (DSV41_HC_SSQ_PRE_GATHER) hc_coef: the residual sum of squares runs before the
            # TP-sharded hc_mix exchange gather (tasks/hc_coef.cuh HC_SSQ_PRE_GATHER: the same
            # operations in the same order, only earlier, hidden in the gather's peer wait)
            flags.append("-DHC_SSQ_PRE_GATHER=1")
        if self.draft_full_context:
            flags.append("-DDSV41_DRAFT_FULL_CONTEXT=1")
            # DSV41_DRAFT_KV_PLANE=1: draft-only 512+16 plane window-cache layout (config.cuh KVP_PLANE_*;
            # kv_post.cuh / sparse_attn.cuh): 512-B aligned data plane, scales at row 256*512. Bit-exact values.
            if os.environ.get("DSV41_DRAFT_KV_PLANE", "0") == "1":
                flags.append("-DKV_PLANE_DRAFT=1")
        # the index layers' scores by tcgen05 MMAs (tasks/indexer_score.cuh IS_TCGEN05, from mirage-opt: the same y bits, 1.4 to
        # 4.6 us less a layer); DSV41_STATIC_IS_TCGEN05=1 turns it on here (default off: this tree's measured builds)
        # The exact warp compaction changes only the native indexer's select/candidate output scans.
        if os.environ.get("DSV41_STATIC_IT_WARP_COMPACT", "0") == "1" and self.variant not in ("swa", "reuse"):
            flags.append("-DIT_WARP_COMPACT=1")
        # (13.ar.582) DSV41_STATIC_IT_REG=1: the indexer top-k keeps a token's keys in registers between its steps
        # (tasks/indexer_topk.cuh IT_REG): the fill counts the first histogram, the other steps read no key from
        # shared memory. The same threshold and the same list; default off.
        if os.environ.get("DSV41_STATIC_IT_REG", "0") == "1" and self.variant not in ("swa", "reuse"):
            flags.append("-DIT_REG=1")
        if os.environ.get("DSV41_STATIC_IT_TMEM", "0") == "1" and self.variant not in ("swa", "reuse"):
            if os.environ.get("DSV41_STATIC_IT_REG", "0") == "1" or os.environ.get("DSV41_DSM", "0") != "0":
                raise ValueError("IT_TMEM requires hand_plan and must be tested separately from IT_REG")
            # hand_plan rejects any topk CTA sharing its queue with another task.
            flags.extend(["-DIT_TMEM=1", "-DIT_TMEM_TOPK_ONLY_QUEUES=1"])
        if os.environ.get("DSV41_STATIC_IS_TCGEN05", "0") != "0" and self.variant not in ("swa", "reuse"):
            flags.append("-DIS_TCGEN05")
        # (native_window_early) DSV41_STATIC_SA_WINDOW_EARLY=1: the attention kernels' window task issues its older window rounds
        # (all but the last: rows of earlier launches) at its start, before the kv wait, and only the last round after it
        # (tasks/sparse_attn.cuh SA_WINDOW_EARLY). Default off: without the flag the kernel's code is the same (SASS compared).
        if os.environ.get("DSV41_STATIC_SA_WINDOW_EARLY", "0") != "0":
            flags.append("-DSA_WINDOW_EARLY=1")
        # I1c (11-19; default off): DSV41_I1C=1 builds the index layers' attention kernels (DSV41_I1C_VARIANTS) with
        # -DI1C_HCP: the post's R and gamma prefetched into L1 instead of held in registers across the all-reduce wait
        # (tasks/hc_post_combine.cuh; the same values). DSV41_I1C=2 adds -DI1C_SA for full_r2 and full_r1: sparse_attn's
        # split combine staged in shared memory one split at a time (fewer spills; its polled loads one after the other).
        # Spill stores / loads in B, TP4 full_r2 timing build 668 / 1136 -> HCP 640 / 1092, both 368 / 604; reindex 20 / 24 ->
        # HCP 4 / 4 (SA would make it 44 / 48); a reuse layer's kernel has none (SA would add 24): not there
        i1c = os.environ.get("DSV41_I1C", "0")
        if i1c != "0" and self.variant in I1C_VARIANTS:
            flags.append("-DI1C_HCP")
            if i1c == "2" and self.variant in ("full_r2", "full_r1"):
                flags.append("-DI1C_SA")
        # the node buffers are torch tensors the kernel writes to: they must stay referenced as long as the layer runs
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool) if exchange_pool is not None else {}
        # C16 (11-18; default off): DSV41_SA_DRY_IDX=1 turns sparse_attn's dry pass on for the index layers (full_r2,
        # full_r1, reindex), whatever SA_DRY says. Their inputs (the indexer's top-k) come late, so the dry pass runs before
        # them and the real pass runs warm. TP4 shards on 2 GPUs with the mHC nodes (local/sa_mhc.sh), the layer's span
        # without -> with: full_r2 69.3 -> 64.8, full_r1 68.6 -> 67.6, reindex 64.6 -> 61.0 us. A reuse layer's inputs come
        # early and there the dry pass sits on the path (40.7 -> 44.2); swa gains nothing (39.0 -> 39.2): the arms' SA_DRY=0
        # stays for those
        sa_dry = os.environ.get("SA_DRY")
        if os.environ.get("DSV41_SA_DRY_IDX", "0") != "0" and self.variant in ("full_r2", "full_r1", "reindex"):
            os.environ["SA_DRY"] = "1"
        # (draft-attn-deep) DSV41_DRAFT_SA_HEAD_TASK=<1|2|4|8|16>: override SA_HEAD_TASK for the draft
        # (`mtp.*`) attention stages only. static_megakernel.sparse_attn_layer reads the flag from
        # DSV41_STATIC_FLAGS for the node's grid (HL), so the environment is swapped for the build and
        # restored after it; the target layers keep the run's SA_HEAD_TASK (4). HT=8 gives 5 sparse
        # tasks of 8 heads instead of 10 of 4 (same per-task 16-row MMA tile, half the window copies;
        # 5 SMs freed). The exactness is per head (every head arithmetic is independent).
        _dsa_ht = (os.environ.get("DSV41_DRAFT_SA_HEAD_TASK") or "").strip()
        if _dsa_ht and self.draft_full_context:
            if _dsa_ht not in ("1", "2", "4", "8", "16"):
                raise ValueError("DSV41_DRAFT_SA_HEAD_TASK must be one of 1, 2, 4, 8, 16")
            flags = [f for f in flags if not f.startswith("-DSA_HEAD_TASK=")] + [f"-DSA_HEAD_TASK={_dsa_ht}"]
        _sf_old = None
        if _dsa_ht and self.draft_full_context:
            _sf_old = os.environ.get("DSV41_STATIC_FLAGS")
            _sf_new = [t for t in (_sf_old or "").split() if not t.startswith("-DSA_HEAD_TASK=")] + [f"-DSA_HEAD_TASK={_dsa_ht}"]
            os.environ["DSV41_STATIC_FLAGS"] = " ".join(_sf_new)
        # (draft operator opt) draft-only build overrides, restored after _build_shared so the
        # target (non-mtp) kernels keep their grids and K-part numerics:
        #   DSV41_DRAFT_WOA_16X2=1     GRID_OVERRIDE wo_a_part=16,2 (64-row gemm_tile tasks; bit-exact
        #                              N-split; candidate grid {0:(64,1,2)} + 64-row map already exist)
        #   DSV41_DRAFT_WKV_PARTS=5    WKV_PARTS=5 for the draft attn stages (and, via copied stage
        #                              grids, the writers): golden-gated (kv_post adds 5 parts vs 2)
        _go_old = os.environ.get("GRID_OVERRIDE")
        _wp_old = os.environ.get("WKV_PARTS")
        # DSV41_DRAFT_ATTN0_PDL_FRONT=1 (default off; used with DSV41_PV_WRITER_IN_TAIL, which it implies):
        # draft attention 0's tasks that do not read the writer's window_cache history rows skip the deferred
        # PDL wait, so they run on the SMs the writer leaves free while it streams; sparse_attn (the only
        # reader of the writer's rows) keeps the wait.  The matching -DSTATIC_SKIP_TASK_PDL_WAIT removes the
        # pdl_wait_task() inside the prefill-safe GEMM bodies, and DSV41_STATIC_PLAN_DRAFT_FRONT packs the
        # front chain onto the first 54 blockIdx lists (the CTAs the PDL edge launches first).
        # Placement/codegen only: same tasks, same arithmetic, same values.
        _at0_front = (self.draft and self.draft_stage == 0 and self.draft_full_context
                      and os.environ.get("DSV41_DRAFT_ATTN0_PDL_FRONT", "0") == "1")
        _pdlk_old = _pfront_old = None
        if _at0_front:
            flags.append("-DSTATIC_SKIP_TASK_PDL_WAIT")
            _pdlk_old = os.environ.get("DSV41_PDL_WAIT_ONLY_KINDS")
            os.environ["DSV41_PDL_WAIT_ONLY_KINDS"] = "sparse_attn"
            _pfront_old = os.environ.get("DSV41_STATIC_PLAN_DRAFT_FRONT")
            os.environ["DSV41_STATIC_PLAN_DRAFT_FRONT"] = "1"
        if self.draft_full_context:
            if os.environ.get("DSV41_DRAFT_WOA_16X2", "0") == "1":
                _go = (_go_old + ";" if _go_old else "") + "wo_a_part=16,2"
                os.environ["GRID_OVERRIDE"] = _go
            _dwp = os.environ.get("DSV41_DRAFT_WKV_PARTS", "").strip()
            if _dwp and _dwp != "0":
                os.environ["WKV_PARTS"] = _dwp
        # (DSV41_STATIC_QUANT_IN_COMBINE) this attention's post writes the MoE's x (mHC): it offers x_q; its own act_quant of
        # x goes when the MoE before offered x_q
        _xq_from = _xq_prepare(w, "attn", xq_next=bool(mhc), name_prefix=name_prefix, dev=dev)
        # (port-swa-fusion P4) mark draft (mtp.*) attention builds so demo.build_graph's
        # DSV41_SWA_WOA_FUSE gate can never touch a draft swa stage, whatever its T.
        _draft_build_old = os.environ.get("DSV41_ATTN_DRAFT_BUILD")
        if self.draft:
            os.environ["DSV41_ATTN_DRAFT_BUILD"] = "1"
        try:
            xk = dict(x_flag=True, x_flag_prefill=XFLAG_PREFILL) if XFLAG_ATTN else {}   # (stage B: the attention reads)
            self.sk, self.bufs, self.info, self.shared = _build_shared(attn_demo.build, [w], self.variant, ratio, csrc, 64 // tp,
                                                                       out, extra_flags=flags, device=dev.index,
                                                                       profile=_timing_profile(name_prefix),
                                                                       **rk, **xk)
        finally:
            if _pdlk_old is not None or _at0_front:
                if _pdlk_old is None:
                    os.environ.pop("DSV41_PDL_WAIT_ONLY_KINDS", None)
                else:
                    os.environ["DSV41_PDL_WAIT_ONLY_KINDS"] = _pdlk_old
                if _pfront_old is None:
                    os.environ.pop("DSV41_STATIC_PLAN_DRAFT_FRONT", None)
                else:
                    os.environ["DSV41_STATIC_PLAN_DRAFT_FRONT"] = _pfront_old
            if _draft_build_old is None:
                os.environ.pop("DSV41_ATTN_DRAFT_BUILD", None)
            else:
                os.environ["DSV41_ATTN_DRAFT_BUILD"] = _draft_build_old
            if _sf_old is not None or (_dsa_ht and self.draft_full_context):
                if _sf_old is None:
                    os.environ.pop("DSV41_STATIC_FLAGS", None)
                else:
                    os.environ["DSV41_STATIC_FLAGS"] = _sf_old
            if sa_dry is None:
                os.environ.pop("SA_DRY", None)
            else:
                os.environ["SA_DRY"] = sa_dry
            if self.draft_full_context:
                if _go_old is None:
                    os.environ.pop("GRID_OVERRIDE", None)
                else:
                    os.environ["GRID_OVERRIDE"] = _go_old
                if _wp_old is None:
                    os.environ.pop("WKV_PARTS", None)
                else:
                    os.environ["WKV_PARTS"] = _wp_old
        self.w = w
        _xq_link(self, "attn", _xq_from, w)
        self.exchange_view = getattr(exchange_pool, "last_view", None)   # (DSV41_E2E_HOP: the sum_store exchange)
        self.out, self.flags, self.csrc = out, flags, csrc   # (StaticFusedLayer builds its graph from these)
        if SHARE:
            self._init_binds(w, self.shared)
        if self.engram:   # the gathered kv's multicast address (the stand-in's slot)
            self._rb("eg_kv_mc", engram_kv[1])
            if "eg_tw" in w:
                self._rb("eg_emb_mc", engram_kv[3]["emb_mc"])
        sources.note(layer, w)
        if XFLAG:
            _bind_xflag_out(self)

    def _launch(self):
        self._own()
        _launch(self)


    def bind_pools(self, pool):
        """The caches are SGLang's: its pools' rows have the kernels' bytes and stride (the module comment)."""
        L, v = self.layer, self.variant
        if attn_demo.mega_dsm_enabled():
            raise ValueError("DSV41_SA_MEGA_DSM requires Mirage V4 584-byte pages; use the native KV state path")
        assert pool.kv_layout.value == "v41_new", f"{pool.kv_layout}: run SGLang with SGLANG_DSV4_KV_LAYOUT=v41_new"
        self._rb("window_cache", pool.get_swa_raw_buffer(L).data_ptr())
        if v != "swa":
            assert pool.get_extra_key_layout(L).value == "v41_fp4_new" and pool.get_extra_key_bytes_per_token(L) == 288
            self._rb("compress_cache", pool.get_extra_key_buffer(L).data_ptr())
        if v in ("full_r2", "full_r1", "reindex"):
            assert pool.get_index_k_page_size(self.ratio) == 128 and not pool.low_ratio_index_k_is_split(L)
            self._rb("index_k", pool.get_index_k_with_scale_buffer(L).data_ptr())
        if "cmp_state" in self.w:
            state = pool.get_attention_compress_states(L)
            assert state.ring_size == self.ratio == 2 and state.kv_score_buffer.kv_score.shape[1] == 1024
            self._rb("cmp_state", state.kv_score_buffer.kv_score.data_ptr())
        self.pool = True

    def replay(self, x: torch.Tensor, positions: torch.Tensor):
        """The caches from a prefill of T prompts of the same length: x [T L, H], positions [T L], one launch per position."""
        L = x.shape[0] // T
        xs, ps = x.view(T, L, -1), positions.view(T, L)
        for i in range(L):
            self.w["x"].copy_(xs[:, i])
            self.w["positions"].copy_(ps[:, i])
            attn_demo.window_tables(self.w)
            attn_demo.compress_lengths(self.w, self.ratio)
            self._launch()
        self.filled += L

    def run(self, x: torch.Tensor, positions: torch.Tensor, R: torch.Tensor = None, emb: torch.Tensor = None,
            ids: torch.Tensor = None) -> torch.Tensor:
        """One decode step of T rows: this rank's y [T, H] bf16 (the layer's own buffer), or with the exchange the sum. With the
        pools bound the step's tables are filled (StepTables) and x is read where SGLang left it: no copy kernel."""
        self.rows = x.shape[0]   # (n < T, DSV41_STATIC_ROWS: the hook pads the step's tables, x and R are read or copied)
        if self.pool:
            _bind_x(self, x)
            if XFLAG_ATTN and XFLAG_ATTN_BIND:
                _bind_xflag_in(self)
        else:
            assert self.rows == T, "a step of fewer rows: the pools bound (DSV41_STATIC_POOL=1)"
            # Rebind x rather than copy it: x is the previous sublayer's x_out, a T-row bf16 [T, HID] layer buffer, which
            # _bind_x reads in place (the same path the serving hook's pool takes). The copy it replaces was a 10 KB
            # device-to-device memcpy per attention layer -- 40 per step -- purely to move the same bytes between two
            # buffers the kernel could have read directly. StaticMoE.run has always rebound this way.
            _bind_x(self, x)
            if not getattr(self, "tables_shared", False):
                # tables_shared: this step's positions and window tables are ONE set for every attention layer, filled
                # once by the caller and rebound into each layer (window_tables is a pure function of positions, so a
                # per-layer call writes the same 132 values 40 times: measured 105 us of host time each).
                self.w["positions"].copy_(positions.view(-1))
                attn_demo.window_tables(self.w)
                attn_demo.compress_lengths(self.w, self.ratio)
        if R is not None:
            self.bind_streams(R)
        if emb is not None:   # (DSV41_ENGRAM=2) the next layer's n-gram rows, [T, 6144] bf16 (SGLang's gather)
            assert emb.is_contiguous() and emb.dtype == torch.bfloat16 and tuple(emb.shape) == tuple(self.w["eg_emb"].shape)
            self.eg_emb_ref = emb
            if self.binds.get("eg_emb") != emb.data_ptr():
                self._rb("eg_emb", emb.data_ptr())
        if ids is not None:   # (DSV41_EG_ROWS=1) the Engram layer's hash ids [T, 24] int64, rows moe_demo.EG_ROWS_STRIDE apart
            from deepseek_v4_1_moe import demo as moe_demo
            assert ids.dtype == torch.int64 and tuple(ids.shape) == (T, 24) and ids.stride() == (moe_demo.EG_ROWS_STRIDE, 1)
            self.eg_ids_ref = ids
            if self.binds.get("eg_ids") != ids.data_ptr():
                self._rb("eg_ids", ids.data_ptr())
        self._launch()
        self.steps += 1
        return self.w["y"][:self.rows]


def engram_kv_buffer(tp: int, dev, group):
    """(11-20, DSV41_ENGRAM=2) one Engram layer's gathered kv: torch symmetric memory over the TP group, [tp T, W] bf16 (GPU
    r's W = 25600 / tp columns at rows [r T, r T + T)), 0xFF-filled (the gate polls it and re-arms it): (its local view, its
    rendezvous handle and buffer (keep them referenced), its multicast address). Collective: every rank in the same order."""
    W = (HC + 1) * HID // tp
    n = tp * T * W * 2
    # (FINDINGS 12.59.6) three generations, like the mailbox: a reader re-arms only the generation it read, so a late
    # reader on another rank cannot wipe a fresh write. The returned view is generation 0; the kernels index
    # STEP_GEN % 3 * GPUS*T*W*2 bytes past this base (the allocation, not the view, is three sets long).
    buf, handle, mc = _exchange_region(3 * n, dev, group)
    buf.fill_(0xFF)
    return buf.view(torch.bfloat16)[: tp * T * W].view(tp * T, W), (buf, handle), mc


def engram_emb_buffer(tp: int, dev, group):
    """(11-20, DSV41_EG_ROWS=1) one Engram layer's n-gram rows looked up in the kernel: torch symmetric memory over the TP
    group, [T, 6144] bf16, 0xFF-filled (engram_rows writes it on every GPU, the act_quant polls and re-arms it): (its local
    view, its keep-alive, its multicast address). Collective: every rank in the same order."""
    n = T * 6144 * 2
    buf, handle, mc = _exchange_region(n, dev, group)
    buf.fill_(0xFF)
    return buf.view(torch.bfloat16).view(T, 6144), (buf, handle), mc


def engram_rows_tables(module, tp: int, dev, group) -> dict:
    """(DSV41_EG_ROWS=1) SGLang's table of an Engram layer as engram_rows reads it. SGLang's PEER_READ layout (its default on
    one NVLink domain): its own mappings of every rank's shard (w_bias, s_bias, starts [P]: engram_gather_peer's), peer=True:
    every rank reads every row in place. The plain sharded layout: this rank's fp8 rows and e8m0 scales (its
    EngramEmbedding's parameters) and every rank's first row (all-gathered over the TP group: collective)."""
    import torch.distributed as dist
    e = module.embed
    if e.peer is not None:
        assert e.peer.ready and e.peer.w_bias.dtype == torch.int64 and e.peer.starts.numel() == e.peer.w_bias.numel()
        return {"eg_tw": e.peer.w_bias, "eg_ts": e.peer.s_bias, "eg_starts": e.peer.starts, "peer": True}
    assert e.host_table is None and not getattr(e, "_shared", False), \
        "DSV41_EG_ROWS: the Engram table in device memory (PEER_READ or sharded)"
    assert e.weight.dim() == 2 and e.scale.dim() == 2 and e.weight.shape[1] == e.dim and e.scale.shape[1] * 32 == e.dim
    lohi = torch.tensor([e.row_start, e.row_start + e.rows], dtype=torch.int64, device=dev)
    parts = [torch.zeros_like(lohi) for _ in range(tp)]
    dist.all_gather(parts, lohi, group=group)
    parts = [p.tolist() for p in parts]
    assert all(parts[r][1] == parts[r + 1][0] for r in range(tp - 1)), f"Engram table shards {parts}"
    starts = [p[0] for p in parts] + [parts[-1][1]]
    return {"eg_tw": e.weight.data.view(torch.uint8), "eg_ts": e.scale.data.view(torch.uint8),
            "eg_starts": torch.tensor(starts, dtype=torch.int64, device=dev), "peer": False}


def engram_kv_tensors(read, layer: int, tp: int, rank: int, dev, kv: torch.Tensor, shared: dict = None) -> dict:
    """(DSV41_ENGRAM=2) moe_demo.engram_kv_nodes' tensors in the attention kernel before layer `layer`'s Engram: the wkv
    shard (as engram_tensors), the n-gram rows' buffer, kv (engram_kv_buffer's view) and eg_kv_mc (a stand-in of kv's shape:
    the layer rebinds it to kv's multicast address)."""
    w = {k: v for k, v in engram_tensors(read, layer, tp, rank, dev, shared).items() if k in ("eg_wkv", "eg_wkv_scales", "eg_emb")}
    w.update(eg_kv=kv, eg_kv_mc=torch.zeros_like(kv))
    return w


def engram_tensors(read, layer: int, tp: int, rank: int, dev, shared: dict = None) -> dict:
    """(11-20) The tensors of moe_demo.engram_nodes for the Engram of layer `layer` (inference/model.py Engram), GPU rank of tp:
    the wkv weight's rows [r W, r W + W) of 25600 (W = 25600 / tp; e4m3 bytes, its 32 x 32 block scales as gemm_fp8_tile's
    chunks), q_weight x k_weight in fp32 ([HC, dim], as the official multiplies them), the gathered n-gram rows' buffer
    (eg_emb, bound to SGLang's gather output each step) and R'' (streams_eg)."""
    if shared is not None:   # (a layer of another T: its weights; shared["eg_qk"] only in a MoE layer's)
        z = lambda n: torch.zeros(T, n, dtype=torch.bfloat16, device=dev)
        w = {k: shared[k] for k in ("eg_wkv", "eg_wkv_scales", "eg_qk") if k in shared}
        return {**w, "eg_emb": z(6144), "streams_eg": z(HC * HID)}
    from mirage.mpk.static_megakernel import w8_scale_chunks
    p = f"layers.{layer}.engram."
    wkv, sc = read(p + "wkv.weight"), read(p + "wkv.scale")
    n = wkv.shape[0] // tp
    assert wkv.shape[0] == (HC + 1) * HID and n % 128 == 0, f"Engram wkv {tuple(wkv.shape)}"
    rows = slice(rank * n, rank * n + n)
    w = {"eg_wkv": wkv[rows].contiguous().view(torch.uint8),
         "eg_wkv_scales": w8_scale_chunks(sc[rank * n // 32:(rank * n + n) // 32].contiguous()),
         "eg_qk": read(p + "q_weight").float() * read(p + "k_weight").float(),
         "eg_emb": torch.zeros(T, wkv.shape[1], dtype=torch.bfloat16),
         "streams_eg": torch.zeros(T, HC * HID, dtype=torch.bfloat16)}
    # (DSV41_W8_TILEMAJOR) K-tile-major layout for the w8tm gemm_fp8_tile weight map
    if os.environ.get("DSV41_W8_TILEMAJOR", "0") == "1" and w["eg_wkv"].shape[0] % 128 == 0 and w["eg_wkv"].shape[1] % 128 == 0:
        from mirage.mpk.static_megakernel import tm_fp8_pack
        w["eg_wkv"] = tm_fp8_pack(w["eg_wkv"])
    return {k: v.to(dev).contiguous() for k, v in w.items()}




class StaticAttnTail(MhcMixin):
    """External o_q (FlashMLA) -> wo_a -> wo_b -> AR+mHC. Pair with SA_FLASHMLA_OQ attn_pre."""

    def __init__(self, layer: int, sa_w: dict, rank: int, tp: int, dev, out_root: str, pdl: bool,
                 exchange_pool: ExchangePool = None, heads: int = 8):
        from deepseek_v4_1_csa2 import demo as attn_demo
        self.T = T
        self.layer, self.pdl, self.steps, self.pool, self.binds = layer, pdl, 0, False, {}
        NQ = heads * 512
        w = {
            "o_q": sa_w.get("o_q", torch.zeros(T, NQ, dtype=torch.bfloat16, device=dev)),
            "wo_a_weight": sa_w["wo_a_weight"],
            "wo_a_scales": sa_w.get("wo_a_scales"),   # (13.ar.501) the fp8 wo_a's scale chunks
            "wo_b_weight": sa_w["wo_b_weight"],
            "wo_b_scales": sa_w["wo_b_scales"],
            "streams": sa_w["streams"],
            "hc_fn_w": sa_w["hc_fn_w"],
            "hc_small": sa_w["hc_small"],
            "h_pre": sa_w["h_pre"],
            "streams_out": sa_w["streams_out"],
            "x": sa_w.get("x", torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)),
        }
        sa_w["o_q"] = w["o_q"]
        if "x_out" in sa_w:
            w["x_out"] = sa_w["x_out"]
        if "gamma_next" in sa_w:
            w["gamma_next"] = sa_w["gamma_next"]
        out = os.path.join(out_root, f"rank{rank}", f"attn_tail{layer}" + (f"_t{T}" if T != 8 else ""))
        flags = [f"-DSTATIC_PDL_TRIGGER={int(pdl)}"] + os.environ.get("DSV41_STATIC_FLAGS", "").split()
        _wsf16_flag(flags)
        _fp8_dualacc_flag(flags)
        if os.environ.get("DSV41_STATIC_SERVING", "1") != "0":
            flags.insert(0, "-DSTATIC_RESET_IN_KERNEL")
            tpb_flag(flags, tp, pdl, "the attn_tail build")
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool) if exchange_pool is not None else {}
        def _build_tail(ws, out, **kw):
            return attn_demo.build_attn_tail(ws, heads, out, **kw)
        self.sk, self.bufs, self.info, self.shared = _build_shared(
            _build_tail, [w], out, extra_flags=flags, device=dev.index, profile=TIMING, **rk)
        self.w = w
        self.out, self.flags = out, flags
        self.exchange_view = getattr(exchange_pool, "last_view", None)

    def _launch(self):
        self._own()
        _launch(self)

    def run(self, R: torch.Tensor = None) -> None:
        if R is not None:
            self.bind_streams(R)
        self._launch()
        self.steps += 1


class StaticAttnPost(MhcMixin):
    """B24: megakernel that only does sum_store(EXTERNAL) + mHC post.
    Caller fills w["wo_b_part"] (fp32 [T,HID]) via mxfp8_ll before run()."""

    def __init__(self, layer: int, sa_w: dict, rank: int, tp: int, dev, out_root: str, pdl: bool,
                 exchange_pool: ExchangePool = None):
        from deepseek_v4_1_csa2 import demo as attn_demo
        self.T = T
        self.layer, self.pdl, self.steps, self.pool, self.binds = layer, pdl, 0, False, {}
        w = {
            "streams": sa_w["streams"],
            "hc_fn_w": sa_w["hc_fn_w"],
            "hc_small": sa_w["hc_small"],
            "h_pre": sa_w["h_pre"],
            "streams_out": sa_w["streams_out"],
            "wo_b_part": torch.zeros(T, HID, dtype=torch.float32, device=dev),
            "x": sa_w.get("x", torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)),
        }
        if "x_out" in sa_w:
            w["x_out"] = sa_w["x_out"]
        if "gamma_next" in sa_w:
            w["gamma_next"] = sa_w["gamma_next"]
        out = os.path.join(out_root, f"rank{rank}", f"attn_post{layer}" + (f"_t{T}" if T != 8 else ""))
        flags = [f"-DSTATIC_PDL_TRIGGER={int(pdl)}"] + os.environ.get("DSV41_STATIC_FLAGS", "").split()
        _wsf16_flag(flags)
        if os.environ.get("DSV41_STATIC_SERVING", "1") != "0":
            flags.insert(0, "-DSTATIC_RESET_IN_KERNEL")
            tpb_flag(flags, tp, pdl, "the attn_post build")
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool) if exchange_pool is not None else {}
        self.sk, self.bufs, self.info, self.shared = _build_shared(
            attn_demo.build_attn_post, [w], out, extra_flags=flags, device=dev.index, profile=TIMING, **rk)
        self.w = w
        self.out, self.flags = out, flags
        self.exchange_view = getattr(exchange_pool, "last_view", None)

    def _launch(self):
        self._own()
        _launch(self)

    def run(self, R: torch.Tensor = None) -> None:
        if R is not None:
            self.bind_streams(R)
        self._launch()
        self.steps += 1


# ---- (impl13-headsplit) DSV41_L39_HEAD_KERNEL=1: the L39 LM head as its own static kernel ----------------------------
# The head leaves the L39 MoE kernel and becomes a second static megakernel launched right after it on the same stream
# (a programmatic / PDL edge in the captured verify graph). The MoE kernel then carries no head nodes, so it is the same
# layer.cu as the other plain MoE layers (module-shared under DSV41_SHARE_MODULES) and ends ~75 us earlier; the head
# kernel is an FP8 GEMM-only graph (no swiglu static shared memory) whose ring depth can go from 4 to 5:
# HOP_ACC_END = 227,584 B (with the SWIGLU_MOE_XSF128 128-B ring scale-slot layout) -> 229,376 B dynamic + ~1 KB
# static <= 232,448 B. The head reads the MoE post's x_out buffer in place (head_demo.build_graph w["x"]) and writes the
# same logits tensor (moe[-1].w["logits"]). Default off.
_L39_HEAD_KERNEL = os.environ.get("DSV41_L39_HEAD_KERNEL", "0") == "1"
_HEAD_SPLIT_KEYS = ("head_w", "logits", "head_ids", "head_w_q", "head_w_scales", "head_refine_k")


class _ExtraKernel:
    """One static kernel launched after a layer's own (the split L39 head): the same launch path as a static layer."""

    def __init__(self, sk, w, info, pdl, bufs, flags):
        self.sk, self.w, self.info, self.pdl, self.bufs = sk, w, info, pdl, bufs
        self.flags, self.binds = list(flags), {}
        self._serving = bool(sk.layout().get("serving"))

    def launch(self):
        _launch(self)


def _head_split_flags(moe_flags, ring):
    """The MoE build's flags for the standalone head kernel: the same serving / FP8 / PDL flags, the requested ring
    depth, and -DSWIGLU_MOE_XSF128=1 whenever ring >= 5 (config.cuh HOP_MOE_SF_B = 128 -> HOP_ACC_END = 227,584 B at
    SMAX = 5, so 229,376 B dynamic + the ~1 KB static shared memory fits the SM's 227 KB; swiglu_moe_experts is not in
    this kernel's task headers, only the config.cuh ring layout constant is used).

    (impl13-headsplit fix) -DFP8_ISSUER_FREE=1 requires an EVEN ring depth. gemm_fp8_tile.cuh's free issuers own ring
    stages by job-local parity (s & 1) while the slot is CTA-lifetime g % SMAX: only with even SMAX is every slot owned
    by one issuer parity for a whole job (gemm_fp8_tile.cuh:174-182). At SMAX = 5 a slot's owner parity alternates
    every round; the pair that skipped the previous round never waited that `full` phase, so its
    `mbar_wait(full, (g / SMAX) & 1)` can pass on the phase before it (or block on the wrong one), its two `empty`
    arrivals desync the loader's `mbar_expect`, and the CTA deadlocks -- the round-58 ISSUER_FREE mbarrier parity root
    cause, here inside a single job. Drop the free-issuer flag from the odd-ring head build and force it off; the
    non-free branch keeps the same (s & 1) stage -> accumulator mapping (both issuer pairs wait every stage in order),
    so the head GEMM remains bit-identical to the SMAX = 4 free-issuer kernel of the combined L39."""
    out, free = [], []
    for f in moe_flags:
        if f.startswith("-DSTATIC_RING_STAGES_T16="):
            continue
        if f in ("-DGEMM_RELAID_PREFILL", "-DGEMM_ACT_PROXY_FENCE"):
            continue
        if f.startswith("-DDSV41_MOE_READY_SEND="):   # MoE-only host path (static_host_ready_stream)
            continue
        if f.startswith("-DFP8_ISSUER_FREE"):          # odd ring: unsafe (above); even ring: keep the MoE arm
            free.append(f)
            continue
        out.append(f)
    out.append(f"-DSTATIC_RING_STAGES_T16={ring}")
    if ring >= 5 and "-DSWIGLU_MOE_XSF128=1" not in out:
        out.append("-DSWIGLU_MOE_XSF128=1")
    if ring & 1:
        out.append("-DFP8_ISSUER_FREE=0")
    else:
        out += free
    return out


class StaticMoE(MhcMixin):
    def __init__(self, layer: int, ckpt: str, rank: int, tp: int, dev, out_root: str, pdl: bool,
                 exchange_pool: ExchangePool = None, mhc: bool = False, norm_next: bool = False, stats: bool = False,
                 engram: bool = False, gamma_name: str = None, engram_kv: torch.Tensor = None, head: bool = False,
                 weights_from=None, step_gen: torch.Tensor = None, prefetched=None, name_prefix: str = None,
                 experts: int = 384, topk: int = None, balanced_ep: bool = None, rows_tensor=None):
        """(13.ar.293) name_prefix: the DSpark draft stages' ffn tensors live under "mtp.<stage>.ffn.*"."""
        """engram (11-20, DSV41_ENGRAM=1, with mHC and no next input): the next layer's Engram in this kernel after the post
        (moe_demo.engram_nodes); SGLang then takes R'' (hc_state) and skips its own (dsv41_static_hook). weights_from (11-21,
        DSV41_STATIC_T): the same layer of another T (StaticMoE of T = 8): its weight tensors (the expert bank too), not read
        again."""
        self.layer, self.pdl, self.steps, self.binds, self.T = layer, pdl, 0, {}, T
        self.draft = bool(name_prefix and name_prefix.startswith("mtp."))
        try:
            self.draft_stage = int(str(name_prefix).split(".")[1]) if self.draft else -1
        except (IndexError, ValueError):
            self.draft_stage = -1
        import time as _t
        _T0 = _t.perf_counter()
        read = reader(ckpt)
        sw = weights_from.w if weights_from is not None else None
        if prefetched is not None:               # (PrefetchedWeights) the same tensors, read on another thread
            w = dict(prefetched.w)
        elif sw is not None:
            w = {k: sw[k] for k in weights_from.weight_keys}
        else:
            w = moe_weights.layer_tensors(read, layer, tp, rank, dev, name_prefix=name_prefix)
            w.update(_routed_weights(read, layer, tp, rank, dev, name_prefix=name_prefix, experts=experts,
                                     balanced_ep=balanced_ep))
        if topk is not None:   # (13.ar.333) the draft stages: top 3 of 128 (dspark_num_experts_per_tok)
            w["topk"] = int(topk)
        self.weight_keys = list(w)
        w["x"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)
        w["y"] = torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)
        if mhc or stats:
            gn = gamma_name or f"layers.{layer + 1}.attn_norm.weight"   # (the last layer with the head: norm.weight)
            if name_prefix and gamma_name is None:   # (13.ar.293) the draft chain: the next stage's attn_norm
                _s2 = int(name_prefix.split(".")[1]) + 1
                gn = f"mtp.{_s2}.attn_norm.weight"
            w.update(mhc_tensors(read, layer, "ffn", gn if norm_next and mhc else None, dev, stats, sw,
                                 name_prefix=name_prefix))
            os.environ["HC_DRY"] = os.environ.get("HC_DRY_MOE", "1")
        self.engram = engram
        if engram:
            assert mhc and not norm_next and not stats, "the Engram nodes: mHC's post in the kernel, no next input"
            eg = engram_tensors(read, layer + 1, tp, rank, dev, sw)
            if engram_kv is not None:   # (DSV41_ENGRAM=2) kv from the attention kernel before: the gate only
                eg = {"eg_qk": eg["eg_qk"], "streams_eg": eg["streams_eg"], "eg_kv": engram_kv}
                # (11-20) and the Engram layer's attention input from R''; (13.ar.35) DSV41_EG_NX_INK is the same
                # in-kernel NX block, only with the host skipping its derivation rather than the gate being standalone.
                if os.environ.get("DSV41_EG_X", "0") != "0" or os.environ.get("DSV41_EG_NX_INK", "0") != "0":
                    eg["eg_gamma"] = read(f"layers.{layer + 1}.attn_norm.weight").bfloat16().to(dev).contiguous()
            w.update(eg)
        self.head = head
        # (impl13-headsplit) target head only: the draft stages' mtp.2 head (name_prefix) stays in its MoE kernel
        head_split = bool(head and _L39_HEAD_KERNEL and name_prefix is None)
        head_hw = None
        _refine_ids_hd = False
        if head_split:
            _why = None
            if int(T) != 6 or int(tp) != 8:
                _why = "T=6 TP8 only"
            elif not (mhc and norm_next):
                _why = "needs mHC + norm_next"
            elif XFLAG:
                _why = "not with DSV41_X_FLAG"
            elif (os.environ.get("DSV41_ADAPT_VERIFY", "0") not in ("", "0")
                  and os.environ.get("DSV41_ADAPT_RUNTIME_ROWS", "0") != "1"):
                _why = "needs DSV41_ADAPT_RUNTIME_ROWS=1 with DSV41_ADAPT_VERIFY (single T=6 verify graph)"
            elif os.environ.get("DSV41_MOE_SLOT", "0") not in ("", "0"):
                _why = "not with DSV41_MOE_SLOT"
            elif os.environ.get("DSV41_MOE_MEGA_SHARED_FOLD", "0") not in ("", "0"):
                _why = "not with DSV41_MOE_MEGA_SHARED_FOLD"
            elif os.environ.get("DSV41_STATIC_QUANT_IN_COMBINE", "0") not in ("", "0"):
                _why = "not with DSV41_STATIC_QUANT_IN_COMBINE"
            elif os.environ.get("DSV41_E2E_FUSE", "1") != "0":
                # e2e_decode's FUSE defaults ON: the split head needs the two-kernel chain (e2e exports DSV41_E2E_FUSE=0)
                _why = "not with DSV41_E2E_FUSE (needs DSV41_E2E_FUSE=0)"
            elif os.environ.get("DSV41_MEGA_GRAPH_SLOTS", "0") not in ("", "0"):
                _why = "not with DSV41_MEGA_GRAPH_SLOTS"
            elif os.environ.get("DSV41_MEGA_FUSE_CHAIN", "0") not in ("", "0"):
                _why = "not with DSV41_MEGA_FUSE_CHAIN"
            for _env, _nm in (("DSV41_NO_MOE_POST", "DSV41_NO_MOE_POST"), ("DSV41_E2E_HOP", "DSV41_E2E_HOP"),
                              ("DSV41_MEGA_PROJECTION_SLOTS", "DSV41_MEGA_PROJECTION_SLOTS"),
                              ("DSV41_MEGA_HOP_B_SPLIT", "DSV41_MEGA_HOP_B_SPLIT"),
                              ("DSV41_STATIC_MOE_READY_SEND", "DSV41_STATIC_MOE_READY_SEND")):
                if _why is None and os.environ.get(_env, "0") not in ("", "0"):
                    _why = "not with %s" % _nm
            if _why is None and exchange_pool is None:
                _why = "needs the layer's ExchangePool"
            if _why is not None:
                raise ValueError("DSV41_L39_HEAD_KERNEL: %s" % _why)
        if head:   # (11-20, DSV41_HEAD=2) the LM head in this kernel (moe_demo.head_nodes), after the post's next input
            head_demo = _head_demo()
            assert mhc and norm_next, "the head in the MoE kernel: mHC's post computes its input (norm.weight)"
            # DSV41_DRAFT_HEAD_FP8=1: the draft stages' (mtp.*) LM head in mxfp8 (head_w_q + act_quant + gemm_fp8_tile);
            # the target head (name_prefix None) keeps the module's DSV41_HEAD_FP8 (0 = bf16, bit-exact).
            _dfp8 = (os.environ.get("DSV41_DRAFT_HEAD_FP8", "0") == "1"
                     if (name_prefix or "").startswith("mtp.") else None)
            # (head-refine26) DSV41_HEAD_FP8_REFINE=1: the TARGET head's exact top-K bf16 refine (not the draft stages)
            _fref = (os.environ.get("DSV41_HEAD_FP8_REFINE", "0") not in ("", "0")
                     if not (name_prefix or "").startswith("mtp.") else False)
            # (head-refine argmax) DSV41_HEAD_ARGMAX=1 on the target head: with HEAD_FP8_REFINE=1 the refine reduce
            # node already writes each token's exact winner id (head_refine_ids); e2e_decode's verify tail only copies
            # those T ids instead of running _qv_argmax_part/_reduce.  Without refine the gather_f32 fused argmax
            # (head_ids in w) remains the path.  Draft heads (name_prefix mtp.*) never allocate head_ids.
            _target_hd = name_prefix is None
            _harg_env = os.environ.get("DSV41_HEAD_ARGMAX", "0") not in ("", "0")
            _refine_hd = bool(_target_hd and _harg_env and _fref and os.environ.get("DSV41_HEAD_FP8", "0") not in ("", "0"))
            hw = head_demo.head_tensors(read, tp, rank, dev, sw, fp8=_dfp8, refine=_fref,
                                        argmax=bool(_target_hd and _harg_env and not _refine_hd))
            _refine_ids_hd = _refine_hd
            self._refine_ids_hd = bool(_refine_hd)
            if head_split:
                if "head_w_q" not in hw or "head_w_scales" not in hw:
                    raise ValueError("DSV41_L39_HEAD_KERNEL requires the mxfp8 head (DSV41_HEAD_FP8=1)")
                head_hw = hw     # kept out of w: moe_demo.build_graph only adds the head nodes when "head_w" is in w
            else:
                w.update({k: hw[k] for k in ("head_w", "logits", "head_ids", "head_w_q", "head_w_scales", "head_refine_k")
                          if k in hw})
        if rows_tensor is not None:   # (patch 03) [1] int32 live-row scalar read by topk_route (runtime COPY0)
            w["valid_rows"] = rows_tensor
        if step_gen is not None:   # (FINDINGS 12.59.6) the Engram kv's generation for the gate in this kernel
            w["step_gen"] = step_gen
        # (13.ar.213) speculative expert L2 prefetch for this layer from u_{L-1} prediction
        try:
            from moe_lookahead import stash_views, install_compile_hook
            stash_views(w, layer)
            install_compile_hook()
        except Exception:
            if os.environ.get("DSV41_MOE_LOOKAHEAD", "0") != "0":
                raise
        out = os.path.join(out_root, f"rank{rank}", f"moe{layer}" + (f"_t{T}" if T != 8 else ""))
        flags = [f"-DSTATIC_PDL_TRIGGER={int(pdl)}"] + os.environ.get("DSV41_STATIC_FLAGS", "").split() + os.environ.get("DSV41_MOE_STATIC_FLAGS", "").split()
        flags += _struct_fusion_flags()
        _wsf16_flag(flags)
        # (round20-vfy-moe-shared20) bit-exact router micro-optimizations (tasks/topk_route.cuh): stage-1
        # warp max by two redux.sync.max.u32 words, and the 2-experts-per-thread score mapping. Default off.
        if os.environ.get("DSV41_TR_STAGE1_REDUX", "0") not in ("", "0"):
            flags.append("-DTR_STAGE1_REDUX=1")
        if os.environ.get("DSV41_TR_SCORE2", "0") not in ("", "0"):
            flags.append("-DTR_SCORE2=1")
        if balanced_ep is False:   # (13.ar.333) the draft stages: the plain TP8 MoE, no top-6 EP kernel
            flags = [f for f in flags if f.split("=", 1)[0] != "-DDSV41_MOE_BALANCED_EP"]
        # (native_expert_tail) DSV41_STATIC_EXPERT_TWO_RANGE=1: the expert node's W2 entries cut evenly over every CTA
        # (tasks/swiglu_moe_experts.cuh SWIGLU_EXPERT_TWO_RANGE, default off). This build only: the MoE kernels read
        # the header, the attention builds do not get the flag.
        if os.environ.get("DSV41_STATIC_EXPERT_TWO_RANGE", "0") != "0":
            flags.append("-DSWIGLU_EXPERT_TWO_RANGE=1")
        # (stage1_spread) DSV41_STATIC_EXPERT_STAGE1_SPREAD=1: the expert node's first-stage (W13) items are taken one at a
        # time from a ticket (tasks/swiglu_moe_experts.cuh SWIGLU_STAGE1_SPREAD, default off), so every CTA that starts on
        # time serves one before any serves a second; it needs the two ranges above, so that flag is added with it.
        # MoE build only. Same items, tiles and arithmetic: only which CTA serves a first-stage item changes.
        if os.environ.get("DSV41_STATIC_EXPERT_STAGE1_SPREAD", "0") != "0":
            flags.append("-DSWIGLU_EXPERT_TWO_RANGE=1")
            flags.append("-DSWIGLU_STAGE1_SPREAD=1")
        # (stage2_ticket) DSV41_STATIC_EXPERT_STAGE2_TICKET=1: the expert node's second-stage (W2) entries are taken one at a
        # time from a second shared ticket by each CTA when it is ready to serve one, instead of a static cut by CTA rank
        # (tasks/swiglu_moe_experts.cuh SWIGLU_STAGE2_TICKET, default off); it needs the two ranges, so that flag is added
        # with it. MoE build only. Same entries, tiles and arithmetic: only which CTA serves a second-stage entry, and when.
        if os.environ.get("DSV41_STATIC_EXPERT_STAGE2_TICKET", "0") != "0":
            flags.append("-DSWIGLU_EXPERT_TWO_RANGE=1")
            flags.append("-DSWIGLU_STAGE2_TICKET=1")
        # (native_expert_front2) DSV41_STATIC_EXPERT_FRONT_WARP=1: the expert node's front after the routing pairs --
        # the routing record built by one warp without a CTA barrier, the x_q scales copied under the pair poll, no
        # wait after the publishing barrier (tasks/swiglu_moe_experts.cuh SWIGLU_FRONT_WARP, default off). MoE build
        # only. Same record, entries, tiles and arithmetic: bit-identical.
        if os.environ.get("DSV41_STATIC_EXPERT_FRONT_WARP", "0") != "0":
            flags.append("-DSWIGLU_FRONT_WARP=1")
        # (expert L2 prefetch) DSV41_STATIC_EXPERT_L2_PREFETCH=1: the expert node's epilogue warps prefetch into L2 the
        # weight boxes of each queue entry's later stages (tasks/swiglu_moe_experts.cuh SWIGLU_W_L2_PREFETCH, default
        # off), so a ring stage's load does not wait for HBM inside the ring's round trip. MoE build only. The loads,
        # MMAs, tiles and arithmetic are unchanged: bit-identical.
        if os.environ.get("DSV41_STATIC_EXPERT_L2_PREFETCH", "0") != "0":
            flags.append("-DSWIGLU_W_L2_PREFETCH=1")
        # (Hopper MXFP4 fragment layout) DSV41_HOP_WPACK=1: weights.py packs the routed-expert
        # pieces in hop_mx_gemm's lane-fragment order and the Hopper issuer reads them with two
        # conflict-free 32-bit loads a row (runtime.cuh HOP_MOE_WPACK). Bit-identical values and
        # arithmetic; same 8 KB pieces.
        if os.environ.get("DSV41_HOP_WPACK", "0") == "1":
            flags.append("-DHOP_MOE_WPACK=1")
        # (LDS.64 WPACK) DSV41_HOP_MOE_WPACK64=1: weights.py packs each lane's
        # two row-half words adjacent (hop_wpack64_piece); hop_mx_gemm reads
        # them with one ld.shared.v2.u32 instead of two LDS.32. Same bytes and
        # arithmetic, bit-exact; requires HOP_MOE_WPACK.
        if os.environ.get("DSV41_HOP_MOE_WPACK64", "0") == "1":
            if "-DHOP_MOE_WPACK=1" not in flags:
                flags.append("-DHOP_MOE_WPACK=1")
            flags.append("-DHOP_MOE_WPACK64=1")
        # (DSV41_STATIC_MOE_TRIM=1) zero-padding trim of the routed experts: the
        # true local intermediate (TP8: 288) against IP=320 / IRP=384; the W13
        # last item's zero rows and the W2 last atom's 3/4 zero K32 chunks are
        # skipped in the issuers (runtime.cuh hop_mx_gemm_trim,
        # tasks/swiglu_moe_experts.cuh DSV41_SWIGLU_I_TRUE). Compute-only:
        # weights layout and TMA boxes unchanged. Bit-identical.
        _htrim = (os.environ.get("DSV41_HOP_MOE_TRIM", "0") == "1"
                  and moe_weights.local_inter(tp)[0] < moe_weights.local_inter(tp)[1])
        if os.environ.get("DSV41_STATIC_MOE_TRIM", "0") == "1" or _htrim:
            if "-DHOP_MOE_WPACK=1" not in flags:
                flags.append("-DHOP_MOE_WPACK=1")
            flags.append(f"-DDSV41_SWIGLU_I_TRUE={moe_weights.local_inter(tp)[0]}")
        # (DSV41_HOP_MOE_TRIM=1) the same zero-pad trim with compact weight
        # layouts (weights.py hop_wtrim_piece13/2), shorter TMA boxes for the
        # last W13 item (4 KB/piece) and W2 atom (2 KB/piece), and the
        # hop_mx_gemm_v2 reader: 14.4% fewer routed HBM bytes and 15.6% fewer
        # MMA instructions per layer. Bit-identical. Implies HOP_MOE_WPACK.
        if _htrim:
            if "-DHOP_MOE_TRIM=1" not in flags:
                flags.append("-DHOP_MOE_TRIM=1")
        # (DSV41_MOE_XSF128) Hopper T <= 8: the routed experts' x_q and h_q scale maps
        # (static_megakernel.py swiglu_moe_experts_layer) read only the first 128 B of each
        # 512-B scale chunk (host.cuh map_sf128); the Hopper issuer reads bytes 0..115 only
        # (hop_mx_gemm_v2). Same scale bytes, arithmetic and outputs: bit-identical.
        if os.environ.get("DSV41_MOE_XSF128", "0") == "1" and T <= 8:
            if "-DSWIGLU_MOE_XSF128=1" not in flags:
                flags.append("-DSWIGLU_MOE_XSF128=1")
        # (second-stage scales once) DSV41_STATIC_EXPERT_W2_SCALE_ONCE=0 turns it off; on by default in this driver since
        # 14 December 2026 (B-only 783.09 against 779.81 tok/s, outputs bit-identical). The expert node's second-stage
        # issuers copy an entry's input scales to tensor memory once per entry instead of once per stage, and take their
        # lane election once a tile (tasks/swiglu_moe_experts.cuh SWIGLU_W2_SCALE_ONCE, default 0 in the header). MoE
        # build only. Same copies on the same bytes, same MMAs, accumulators and K order: bit-identical.
        if os.environ.get("DSV41_STATIC_EXPERT_W2_SCALE_ONCE", "1") != "0":
            flags.append("-DSWIGLU_W2_SCALE_ONCE=1")
        if os.environ.get("DSV41_STATIC_MOE_READY_SEND", "0") == "1":
            # Draft kernels are separate builds and intentionally keep the old
            # path; explicit ready-send flags on their shapes are rejected.
            if T == 6 and int(w["gate_weight"].shape[0]) == 384:
                flags.append("-DDSV41_MOE_READY_SEND=1")
        # (moe-sched) fine W2 tail claims (tasks/swiglu_moe_experts.cuh SWIGLU_COARSE_TAIL_TILES): the last N
        # W2 tiles are claimed one tile at a time; bit-identical, 0/absent = shipped coarse entries.
        if os.environ.get("DSV41_SWIGLU_COARSE_TAIL_TILES", "0") not in ("", "0"):
            flags.append(f"-DSWIGLU_COARSE_TAIL_TILES={int(os.environ['DSV41_SWIGLU_COARSE_TAIL_TILES'])}")
        # (w13_split32) 32-feature W13 claim granularity (tasks/swiglu_moe_experts.cuh SWIGLU_W13_SPLIT32 and
        # runtime.cuh): DSV41_SWIGLU_W13_SPLIT32=1 enables the adaptive split (2 forces it on when the layout
        # allows); DSV41_SWIGLU_W13_SPLIT32_STATIC=1 assigns the split W13 items statically by CTA rank instead
        # of the W13 ticket. Same features, tiles and arithmetic: bit-identical.
        _w13s = os.environ.get("DSV41_SWIGLU_W13_SPLIT32", "0")
        if _w13s not in ("", "0"):
            flags.append(f"-DSWIGLU_W13_SPLIT32={int(_w13s)}")
        _w13st = os.environ.get("DSV41_SWIGLU_W13_SPLIT32_STATIC", "0")
        if _w13st not in ("", "0"):
            flags.append(f"-DSWIGLU_W13_SPLIT32_STATIC={int(_w13st)}")
        # (DSV41_W13_SCALE_HALF=1) the W13 scale chunks are packed as two 256-B halves per 64-feature item
        # (weights.py hop_scale_half) and the Hopper W13 loader/issuer read only the half a split32 item needs:
        # scale TMA bytes halve (1024 -> 512 B a stage; 92,160 B a live expert a layer, ~129 MB a block at u=35).
        # Bit-exact byte permutation (same scale values, same scale addresses in the MMA).
        if os.environ.get("DSV41_W13_SCALE_HALF", "0") == "1":
            _w13sp = next((f.split("=", 1)[1] for f in reversed(flags)
                           if f.startswith("-DSWIGLU_W13_SPLIT32=")),
                          os.environ.get("DSV41_SWIGLU_W13_SPLIT32", "0"))
            # compile_command() appends -DSTATIC_HOPPER=1 only for a major-9 GPU, after this `flags` list
            # is built: test the device's capability as compile_command does (or honor an explicit flag in
            # DSV41_STATIC_FLAGS / DSV41_MOE_STATIC_FLAGS). Also require the two scheduling flags the
            # kernel's `split32 = 2` predicate needs (swiglu_moe_experts.cuh SWIGLU_STAGE1_SPREAD and
            # SWIGLU_STAGE2_TICKET), without which run_dynamic keeps split=false and the half-scale layout
            # would not match the issuer's scale reads (the kernel #error checks them as well).
            def _on(flag, env=None):
                for f in flags:
                    if f == "-D" + flag:
                        return True
                    if f.startswith("-D" + flag + "="):
                        v = f.split("=", 1)[1]
                        return v not in ("0", "") and v.lower() not in ("false", "off")
                return bool(env and os.environ.get(env, "0") not in ("", "0"))
            _hopper = _on("STATIC_HOPPER") or torch.cuda.get_device_capability(0)[0] == 9
            _spread = _on("SWIGLU_STAGE1_SPREAD", "DSV41_STATIC_EXPERT_STAGE1_SPREAD")
            _ticket = _on("SWIGLU_STAGE2_TICKET", "DSV41_STATIC_EXPERT_STAGE2_TICKET")
            if _w13sp not in ("2",) or not _htrim or not _hopper or not _spread or not _ticket:
                raise ValueError("DSV41_W13_SCALE_HALF requires a Hopper GPU (STATIC_HOPPER=1), DSV41_HOP_MOE_TRIM=1, "
                                 "DSV41_SWIGLU_W13_SPLIT32=2 (the forced split32 trimmed layout), "
                                 "DSV41_STATIC_EXPERT_STAGE1_SPREAD=1 and DSV41_STATIC_EXPERT_STAGE2_TICKET=1")
            flags.append("-DW13_SCALE_HALF=1")
        # DSV41_STATIC_SERVING=0: the host reset path (static_launch memsets every buffer before each launch, and the
        # kernel always runs its TP start barrier). The serving build resets only 3 buffers per launch and leaves the
        # 7 by_reader ones to their readers, so whatever the harness wrote into them is consumed once.
        if os.environ.get("DSV41_STATIC_SERVING", "1") != "0":
            flags.insert(0, "-DSTATIC_RESET_IN_KERNEL")
            tpb_flag(flags, tp, pdl, "the MoE build")
        # (13.ar.36) DSV41_EG_NX_INK used to add -DSTATIC_REARM here, because the NX block sat inside the serving
        # build's value re-arm and shared its counter. The counter is now its own (engram_gate.cuh: NX_SYNC), so the
        # kernel keeps the validated default reset -- REARM is documented as unsafe for buffers with several readers
        # (config.cuh), and the MoE's mHC/hc and exchange have several.
        if engram or (head and not head_split):   # the gate / the head's GEMM waits on the post's counter: a release (tasks/engram_gate.cuh)
            fast = any(f == "-DHCP_FAST_END" or f.startswith("-DHCP_FAST_END=") for f in flags)
            flags = [f for f in flags if not (f == "-DHCP_FAST_END" or f.startswith("-DHCP_FAST_END="))]
            if fast and os.environ.get("DSV41_FAST_REARM", "0") != "0":   # (11-20) its early re-arm only
                flags.append("-DHCP_FAST_REARM")
        if head and not head_split:   # its GEMM tasks behind the experts prefill their weights before the wait; the post's x (generic stores)
            # before the GEMM's TMA reads (tasks/gemm_tile.cuh)
            flags += ["-DGEMM_RELAID_PREFILL", "-DGEMM_ACT_PROXY_FENCE"]
        if QIC:   # (DSV41_STATIC_QUANT_IN_COMBINE) this kernel's post may write the next kernel's x_q
            assert not XFLAG, "DSV41_STATIC_QUANT_IN_COMBINE: not with DSV41_X_FLAG"
            flags.append("-DHCP_WRITE_XQ=1")
        if HCE:   # (DSV41_STATIC_HC_EPI_EARLY) the combine forms the part of its output that needs no other
            # GPU's sum before its wait for the sums (tasks/hc_post_combine.cuh HCP_EPI_EARLY; the same
            # multiply and add operations in the same order, only earlier)
            flags.append("-DHCP_EPI_EARLY=1")
        if os.environ.get("DSV41_HC_SSQ_PRE_GATHER", "0") not in ("", "0"):
            # (DSV41_HC_SSQ_PRE_GATHER) hc_coef: the residual sum of squares runs before the
            # TP-sharded hc_mix exchange gather (tasks/hc_coef.cuh HC_SSQ_PRE_GATHER: the same
            # operations in the same order, only earlier, hidden in the gather's peer wait)
            flags.append("-DHC_SSQ_PRE_GATHER=1")
        if PROF_SHARE:
            flags.append("-DSTATIC_STAMP_REBIND")
        if XFLAG:
            assert mhc and "-DSTATIC_NO_START_BARRIER" in flags, "DSV41_X_FLAG: mHC in the kernels, a serving build"
            flags.append("-DSTATIC_X_FLAG")
        _T1 = _t.perf_counter()
        rk = dict(num_gpus=tp, rank=rank, exchange_pool=exchange_pool) if exchange_pool is not None else {}
        # (13.ar.491) ring_stages() reads this from the environment at codegen time; the C++ side
        # takes it from the -D in DSV41_MOE_STATIC_FLAGS. Scope both to this build.
        _moe_ring_old = os.environ.get("STATIC_RING_STAGES_T16")
        _moe_extra = os.environ.get("DSV41_MOE_STATIC_FLAGS", "")
        _moe_mb_old = os.environ.get("DSV41_STATIC_MIN_BLOCKS")
        if os.environ.get("DSV41_MOE_MIN_BLOCKS"):
            os.environ["DSV41_STATIC_MIN_BLOCKS"] = os.environ["DSV41_MOE_MIN_BLOCKS"]
        if "-DSTATIC_RING_STAGES_T16=" in _moe_extra:
            os.environ["STATIC_RING_STAGES_T16"] = _moe_extra.split("-DSTATIC_RING_STAGES_T16=")[1].split()[0]
        # (DSV41_STATIC_QUANT_IN_COMBINE) the attention's post wrote this MoE's x: its act_quant of x goes when that
        # attention offered x_q; with norm_next this MoE's post writes the next attention's x and offers x_q (not the
        # head layer's: the LM head reads x, never x_q)
        _xq_from = _xq_prepare(w, "moe", xq_next=bool(mhc and norm_next and not head), name_prefix=name_prefix, dev=dev)
        self.sk, self.bufs, self.info, self.shared = _build_shared(moe_demo.build, [w], out, extra_flags=flags, device=dev.index,
                                                                   profile=_timing_profile(name_prefix),
                                                                   x_flag=XFLAG, x_flag_prefill=XFLAG_PREFILL,
                                                                   runtime_rows=(rows_tensor is not None),
                                                                   **rk)   # (bufs: as StaticAttn)
        if _refine_ids_hd and not head_split:
            if os.environ.get("DSV41_ADAPT_RUNTIME_ROWS", "0") not in ("", "0"):
                raise ValueError("DSV41_HEAD_ARGMAX refine ids: needs DSV41_L39_HEAD_KERNEL=1 with "
                                 "DSV41_ADAPT_RUNTIME_ROWS=1 (shared head kernel)")
            _rb = (self.bufs[0] or {}).get("head_refine_ids") if self.bufs else None
            if _rb is None or _rb.numel() != int(T) * 4:
                raise ValueError("DSV41_HEAD_ARGMAX refine ids: no head_refine_ids buffer")
            w["head_ids"] = _rb.view(torch.int32).reshape(-1)
        _xq_link(self, "moe", _xq_from, w)
        if _moe_mb_old is None:
            os.environ.pop("DSV41_STATIC_MIN_BLOCKS", None)
        else:
            os.environ["DSV41_STATIC_MIN_BLOCKS"] = _moe_mb_old
        if _moe_ring_old is None:
            os.environ.pop("STATIC_RING_STAGES_T16", None)
        else:
            os.environ["STATIC_RING_STAGES_T16"] = _moe_ring_old
        _T2 = _t.perf_counter()
        if os.environ.get("MIRAGE_BUILD_TIMING") == "1":
            print(f"[moe-ph] L{layer}: weights {_T1 - _T0:5.2f}s  shared-build {_T2 - _T1:5.2f}s", flush=True)
        self.w, self.out, self.flags, self.dev_index = w, out, flags, dev.index   # (rows_variant builds with these)
        self.build_kw, self.variants = dict(num_gpus=tp, rank=rank), {}
        if SHARE:
            self._init_binds(w, self.shared)
        if XFLAG_ATTN and "gamma_next" in w:   # stage B: this post computes the next attention's input
            _bind_xflag_out(self)
        self.head_kernel = None
        if head_split:
            assert "x_out" in w and torch.is_tensor(w["x_out"]), "DSV41_L39_HEAD_KERNEL: the post's x_out tensor"
            if "-DSTATIC_RESET_IN_KERNEL" not in flags:
                raise ValueError("DSV41_L39_HEAD_KERNEL: needs the serving build (-DSTATIC_RESET_IN_KERNEL, DSV41_STATIC_SERVING=1)")
            if "-DSTATIC_NO_START_BARRIER" not in flags:
                # the head module's own launch counter (gen_sm) and the reset-active exchange-set rotation
                # (e2e_decode._reset_active_begin_verify reads read_gen()) are the NBAR build's
                raise ValueError("DSV41_L39_HEAD_KERNEL: needs the no-start-barrier serving build (-DSTATIC_NO_START_BARRIER)")
            if any(f.startswith("-DDSV41_MOE_READY_SEND=") for f in flags):
                raise ValueError("DSV41_L39_HEAD_KERNEL: not with the MoE ready-send path (-DDSV41_MOE_READY_SEND=1)")
            ring = int(os.environ.get("DSV41_L39_HEAD_RING") or "5")
            if ring not in (4, 5):
                raise ValueError("DSV41_L39_HEAD_RING: 4 or 5 (5 is the gemm-only head kernel's SMAX)")
            hflags = _head_split_flags(flags, ring)
            if (ring & 1) and any(f.startswith("-DFP8_ISSUER_FREE") and f != "-DFP8_ISSUER_FREE=0" for f in hflags):
                raise ValueError("DSV41_L39_HEAD_KERNEL: -DFP8_ISSUER_FREE=1 is incompatible with the odd ring depth %d" % ring)
            out_h = os.path.join(out_root, f"rank{rank}", f"moe{layer}_head" + (f"_t{T}" if T != 8 else ""))
            os.makedirs(out_h, exist_ok=True)
            hr_w = dict(head_hw)
            hr_w["x"] = w["x_out"]     # the head reads the MoE post's x_out where the post wrote it (same tensor object)
            plan = os.environ.get("DSV41_L39_HEAD_PLAN") or "head_first"
            _poll = int(os.environ.get("DSV41_MOE_POLL_NS", os.environ.get("DSV41_POLL_NS", "0")))
            old_ring = os.environ.get("STATIC_RING_STAGES_T16")
            os.environ["STATIC_RING_STAGES_T16"] = str(ring)
            try:
                _plan_used = plan
                try:
                    hsk, hbufs, hinfo = head_demo.build(
                        [hr_w], out_h, extra_flags=hflags, profile=_timing_profile(name_prefix), device=dev.index,
                        num_gpus=tp, rank=rank, exchange_pool=exchange_pool, max_bufs=64,
                        kernel_name="l39_head_kernel", moe_demo=moe_demo, poll_ns=_poll, plan=plan)
                except ValueError as _e:
                    if plan == "rr" or ("head_first" not in str(_e) and "deadlock" not in str(_e)):
                        raise
                    print(f"[l39-head] plan {plan} rejected ({_e}); falling back to the round-robin head plan", flush=True)
                    _plan_used = "rr"
                    hsk, hbufs, hinfo = head_demo.build(
                        [hr_w], out_h, extra_flags=hflags, profile=_timing_profile(name_prefix), device=dev.index,
                        num_gpus=tp, rank=rank, exchange_pool=exchange_pool, max_bufs=64,
                        kernel_name="l39_head_kernel", moe_demo=moe_demo, poll_ns=_poll, plan="rr")
            finally:
                if old_ring is None:
                    os.environ.pop("STATIC_RING_STAGES_T16", None)
                else:
                    os.environ["STATIC_RING_STAGES_T16"] = old_ring
            self.head_ids_mapped = False
            if _refine_ids_hd:
                _rb = (hbufs[0] or {}).get("head_refine_ids") if hbufs else None
                if _rb is None or _rb.numel() != int(T) * 4:
                    raise ValueError("DSV41_HEAD_ARGMAX refine ids: no head_refine_ids buffer")
                _hid_t = _rb.view(torch.int32).reshape(-1)   # the refine reduce's exact greedy ids (device)
                # DSV41_HEAD_ARGMAX_MAPPED (default 1, needs DSV41_DIRECT_ARGMAX=1 and not DSV41_POSTN_DEV):
                # rebind the head kernel's head_refine_ids out buffer (reset -1, single allocation, par_bytes 0)
                # to a mapped-pinned host allocation, so the refine reduce's store lands straight in host memory
                # and the verify tail needs neither _qv_argmax_part/_reduce nor a D2H copy memcpy node.  Same
                # store, same value, same ordering (the host reads it after the verify stream synchronize).
                if (os.environ.get("DSV41_HEAD_ARGMAX_MAPPED", "1") == "1"
                        and os.environ.get("DSV41_DIRECT_ARGMAX", "0") == "1"
                        and os.environ.get("DSV41_POSTN_DEV", "0") != "1"):
                    try:
                        from target_commit_gpu import alloc_mapped_pinned
                        _hh, _hh_dev = alloc_mapped_pinned(T, torch.int32)
                        if _hh is not None and _hh_dev:
                            _hh.zero_()
                            hsk.rebind("head_refine_ids", int(_hh_dev))
                            _hid_t = _hh
                            self.head_ids_mapped = True
                    except Exception as _e:
                        if rank == 0:
                            print("[head-argmax] mapped-pinned ids unavailable (%r); using the D2H copy" % (_e,),
                                  flush=True)
                head_hw = dict(head_hw)
                head_hw["head_ids"] = _hid_t
            self.head_kernel = _ExtraKernel(hsk, hr_w, hinfo, pdl, hbufs, hflags)
            if rank == 0:
                print(f"[l39-head] L{layer}: standalone head kernel {out_h}/build/layer.cu "
                      f"ring={ring} plan={_plan_used} issuer_free={int(any(f == '-DFP8_ISSUER_FREE=1' for f in hflags))} "
                      f"exchange_pool_slot={exchange_pool.taken - 1}/{exchange_pool.slots}", flush=True)
            w.update({k: head_hw[k] for k in _HEAD_SPLIT_KEYS if k in head_hw})   # the harness reads w["logits"] / w["head_w"]

    def run(self, x: torch.Tensor, R: torch.Tensor = None, emb: torch.Tensor = None) -> torch.Tensor:
        """One decode step of n <= T rows (n < T, DSV41_STATIC_ROWS: a build of n live rows, rows_variant, or this one with
        its idle rows routed): this rank's part of y [n, H] bf16 (the layer's own buffer), or with the exchange the sum."""
        self.rows = x.shape[0]
        _bind_x(self, x)
        if XFLAG:
            _bind_xflag_in(self)
        if R is not None:
            self.bind_streams(R)
        if emb is not None:   # (Engram) this step's n-gram rows of the next layer, [T, 6144] bf16 (SGLang's gather)
            assert emb.is_contiguous() and emb.dtype == torch.bfloat16 and tuple(emb.shape) == tuple(self.w["eg_emb"].shape)
            self.eg_emb_ref = emb   # (kept alive until the next step's)
            if self.binds.get("eg_emb") != emb.data_ptr():
                self._rb("eg_emb", emb.data_ptr())
        self._own()
        _launch(self)
        _hk = getattr(self, "head_kernel", None)
        if _hk is not None:     # (impl13-headsplit) the split L39 head kernel, on this stream right after the MoE
            _hk.launch()
        self.steps += 1
        return self.w["y"][:self.rows]

    def rows_variant(self, rows: int, exchange_pool: ExchangePool = None):
        """(11-21, DSV41_STATIC_ROWS) this layer's decode build of `rows` < T live rows: the same tensors (w: weights and
        inputs shared, one of the two runs a step), its idle rows not routed (moe_demo.build_graph valid_rows: their pairs row
        0's experts at weight 0, so no expert outside the live rows' is streamed); its own kernel, node buffers and exchange
        region."""
        v = object.__new__(StaticMoE)
        v.__dict__.update({k: val for k, val in self.__dict__.items() if k not in ("sk", "bufs", "info", "shared", "binds",
                                                                                  "variants", "steps")})
        v.steps, v.binds, v.live_rows = 0, {}, rows
        if getattr(self, "_refine_ids_hd", False) and getattr(self, "head_kernel", None) is None:
            raise ValueError("DSV41_HEAD_ARGMAX refine ids: rows variants need DSV41_L39_HEAD_KERNEL=1 (shared head kernel)")
        rk = dict(num_gpus=self.build_kw["num_gpus"], rank=self.build_kw["rank"], exchange_pool=exchange_pool) \
            if exchange_pool is not None else {}
        vw = {k: val for k, val in self.w.items()
              if k != "xq_ghost" and not (getattr(self, "head_kernel", None) is not None and k in _HEAD_SPLIT_KEYS)}
        # (impl13-headsplit) a variant MoE must not rebuild the head nodes (head_w etc. on self.w are for the harness);
        # its run() launches the parent's shared head_kernel after the variant kernel.
        v.sk, v.bufs, v.info, v.shared = _build_shared(moe_demo.build, [vw], self.out + f"_r{rows}",
                                                       extra_flags=self.flags, device=self.dev_index, profile=TIMING,
                                                       x_flag=XFLAG, x_flag_prefill=XFLAG_PREFILL, valid_rows=rows, **rk)
        if SHARE:
            v._init_binds(self.w, v.shared)
        return v


_FUSED_MK = {}


def fused_megakernel(*args, **kw):
    """A StaticMegakernel whose buffer/map/counter ceilings have a FLOOR while the two sublayers' graphs are being built
    (FINDINGS 12.50).

    dsv41_mhc_nodes sets max_bufs to 64 and then to the slots in use when it returns; called once per sublayer, that
    lowers the ceiling under the first sublayer's slots before the second one allocates. The floor holds the ceiling
    up until both graphs are in, then it is dropped so the #defines carry the exact counts (each extra slot costs
    every launch).

    Built here, not at module import: the demos' own modules are chosen by T (see layer_module), and a base class would
    have to be one of them."""
    if "cls" not in _FUSED_MK:
        from mirage.mpk.static_megakernel import StaticMegakernel

        class FusedMK(StaticMegakernel):
            def _floor(self, key: str, minimum: int) -> None:
                self.__dict__["_floor_" + key] = minimum

            def _get(self, key: str, dflt: int) -> int:
                return max(self.__dict__.get("_limit_" + key, 0) or 0,
                           self.__dict__.get("_floor_" + key, 0) or 0) or dflt

            def _set(self, key: str, v: int) -> None:
                self.__dict__["_limit_" + key] = v

            max_bufs = property(lambda s: s._get("bufs", 24), lambda s, v: s._set("bufs", v))
            max_maps = property(lambda s: s._get("maps", 32), lambda s, v: s._set("maps", v))
            max_counter_lines = property(lambda s: s._get("counter_lines", 16), lambda s, v: s._set("counter_lines", v))

        _FUSED_MK["cls"] = FusedMK
    return _FUSED_MK["cls"](*args, **kw)


class _Scoped:
    """Prefix every graph tensor the sublayer being built declares, so the two sublayers' names stay distinct (the same
    names would otherwise collide in one kernel's tensor map). record: name -> DTensor for every attach_input, so a tensor
    a node writes through a buffer slot (hc_post_combine's x_out, the next sublayer's input) can be looked up."""

    def __init__(self, mpk, tag: str, record: dict = None):
        self.mpk, self.tag, self.record = mpk, tag, record

    def __enter__(self):
        mpk = self.mpk
        self.old = (mpk.attach_input, mpk.new_tensor, mpk._new_buf)
        old_attach, old_new, old_buf = self.old

        def attach(*args, **kw):
            kw["name"] = self.tag + kw["name"]
            t = old_attach(*args, **kw)
            if self.record is not None:
                self.record[kw["name"]] = t
            return t

        def new(*args, **kw):
            kw["name"] = self.tag + kw["name"]
            return old_new(*args, **kw)

        def new_buf(entry):
            # A SCRATCH buffer's name comes from a literal in a layer method (_scratch), not from a tensor, so without
            # this the two sublayers' scratch collide: build_bufs resolves a buf.N by NAME, so "hc_ssq" of the
            # attention's post and of the MoE's post became ONE 16-byte buffer, and each post's poll of the other's
            # sums of squares found it already valid (measured at L1: the MoE's norm used the attention's ssq, x_out
            # 1 ulp off on 3 of 4 parts, and L2's indexer diverged behind it). FINDINGS 12.52.
            if entry.get("kind") == "scratch" and "name" in entry and not entry["name"].startswith(self.tag):
                entry = dict(entry, name=self.tag + entry["name"])
            return old_buf(entry)

        mpk.attach_input, mpk.new_tensor, mpk._new_buf = attach, new, new_buf
        return self

    def __exit__(self, *exc):
        self.mpk.attach_input, self.mpk.new_tensor, self.mpk._new_buf = self.old
        return False



# DSV41_FUSE_HT: attribute the fused layer's HOST time (per launch, microseconds a step). The GPU waits for this: a step
# is 40 launches and the measured prev-end -> start-barrier gap is 12 us (p50). Diagnosis only.
HT_ON = os.environ.get("DSV41_FUSE_HT", "0") != "0"
HT = {k: 0.0 for k in ("x", "pos", "R", "emb", "launch")}

# DSV41_FUSE_BALANCE: rebalance the fused layer's per-SM lists (see StaticFusedLayer's plan). Costs are this file's
# measured means unless DSV41_FUSE_COSTS points at a --task-times JSON (then that run's own per-node means).
BALANCE = os.environ.get("DSV41_FUSE_BALANCE", "0") != "0"
# DSV41_FUSE_MOVE: optional comma-separated node-name whitelist for cross-SM moves. Profile (tt.json): the critical
# SMs 40-43 stack MoE/attn gemm_fp8 with the only 4 hc_post_combine and 4 engram_gate CTAs; moving those off the
# stack cuts the layer max without reshuffling gemm tiles (full balance estimated -31us load but +62us wall on 20L).
# Set to "none" for hoist-only (no cross-SM moves). Unset = all movable names (legacy).
_MOVE_RAW = os.environ.get("DSV41_FUSE_MOVE")
MOVE = None if _MOVE_RAW is None else tuple(x for x in _MOVE_RAW.split(",") if x and x != "none")
# DSV41_FUSE_MOVE entries may pin the node's grid: "gemm_fp8_tile@5,5" is the shared expert's gate|up tile, while a
# bare "gemm_fp8_tile" (or "gemm_fp8_tile@10,4" for the attn wq_a one) is a different node. The critical stack of
# FINDINGS 12.62.33 holds several gemm_fp8_tile nodes side by side, so a name alone cannot say which one to lift off.
# DSV41_FUSE_HOIST: within an SM's own list, pull these nodes to the earliest index their dependencies allow (a
# comma-separated node list). The fused schedule concatenates the attention's and the MoE's lists, so the MoE's first
# task -- and the 4 hc_post_combine CTAs that unblock it -- can sit behind unrelated attention work even though none of
# their producers is on that SM. Measured headroom (FINDINGS 12.53.2): swiglu_moe_experts has 4-5 positions of slack on
# 141-146 of the 148 SMs, hc_post_combine 5-6. Same tasks, same SM, same edges: only when a polled task starts changes.
HOIST = tuple(x for x in os.environ.get("DSV41_FUSE_HOIST", "").split(",") if x)
# DSV41_FUSE_SPREAD: after the max-lowering pass, force-move these names off heavy SMs onto the lightest
# legal SM even when the global max load does not drop. SM-aware costs (12.62.6) made every layer report
# 0 moves (3.80 ms); the 3.72 ms win came from hc/engram moves that a pure max-drop criterion skipped.
SPREAD = tuple(x for x in os.environ.get("DSV41_FUSE_SPREAD", "").split(",") if x)
# DSV41_FUSE_LEXBAL: rank SMs by their whole sorted load vector (lexicographic) instead of only their maximum.
# The greedy "accept a move only if it lowers the global maximum" cannot act once the max SM's load is dominated
# by a pinned task - swiglu_moe_experts is one CTA per SM (one_task_per_sm), so no legal move can ever lower that
# SM and the search stops at 0 moves even when a 39 us movable GEMM sits beside it (FINDINGS 12.62.71/73/74: B53
# and B54, both 0 moves). Lexicographic accepts a move that fixes the second-heaviest SM first, so the pass makes
# progress one overload at a time; the moves are the same set and the deadlock checker still arbitrates, so the
# arithmetic is untouched.
LEXBAL = os.environ.get("DSV41_FUSE_LEXBAL", "0") != "0"
LEXK = 16   # how many of the heaviest SMs the lexicographic key compares
# DSV41_FUSE_GRID: force a node's grid, "name=g0,g1" (comma separated). A slim GEMM whose K is split into
# too few parts leaves most of the 148 SMs empty (hc_mix: [1,32,1] -> 32 CTAs, ~69 us each, and after the
# swiglu/wo_b NOP projections that node is 73% of the remaining critical path). Same arithmetic, more CTAs.
# entry: "name=new" or "name@cur=new" (new = g0:g1:g2). The @cur form targets one grid variant only, so a
# node name shared by several shapes (gemm_tile: [8,2,1] / [1,32,1] / [3,8,1] in one layer) is not touched
# wholesale. DSV41_FUSE_GRID="gemm_tile@1:32:1=2:32:1" widens hc_mix (K 20480, N 128) from 32 to 64 CTAs:
# ROWS 128 -> 64 per task, the K splits (and so hc_coef's fp32 summation order) unchanged.
FGRID = []   # [(name, cur grid or None, new grid)]
for _ent in (x for x in os.environ.get("DSV41_FUSE_GRID", "").split(",") if x):
    _lhs, _, _dims = _ent.partition("=")
    if not _dims:
        continue
    _nm, _, _cur = _lhs.partition("@")
    FGRID.append((_nm,
                  tuple(int(v) for v in _cur.split(":")) if _cur else None,
                  tuple(int(v) for v in _dims.split(":"))))


def _fgrid_apply(nodes, merged, log_prefix=""):
    """(DSV41_FUSE_GRID) override the scheduled grid of the nodes named in FGRID.

    The node list is the layer's own (name + graph_idx); the merged dict maps graph_idx -> grid. Tasks are
    re-enumerated from the grid by the caller's normal path, so the arithmetic is unchanged -- only how many
    CTAs cover a slim GEMM's K. Returns how many nodes changed."""
    changed = 0
    for n in nodes:
        want = None
        for _nm, _cur, _new in FGRID:
            if n.name != _nm:
                continue
            if _cur is not None and tuple(merged.get(n.graph_idx, _cur)) != _cur:
                continue
            want = _new
            break
        if want is None:
            continue
        # a regrid must keep every task's own arithmetic legal: for a gemm_tile (params {mode, K, N, polled})
        # only the row split may move, so the new x must divide N into 64- or 128-row tasks and the K parts
        # must be unchanged (split = y). Anything else is a different computation, not a wider launch.
        _pa = getattr(n, "params", None) or []
        if n.name == "gemm_tile" and len(_pa) >= 3:
            _K, _N = int(_pa[1]), int(_pa[2])
            _old = tuple(merged.get(n.graph_idx, ()))
            if _old and len(_old) >= 2:
                if want[1] != _old[1] or _N % want[0] or _N // want[0] not in (64, 128) \
                        or _K % (128 * _old[1]):
                    if os.environ.get("DSV41_FUSE_LOG"):
                        print(f"[fuse] {log_prefix}grid {n.name}#{n.graph_idx}: skipped "
                              f"({_old} -> {want}, K {_K} N {_N} not a row-split only)", flush=True)
                    continue
        if tuple(merged.get(n.graph_idx, ())) != want:
            merged[n.graph_idx] = want
            changed += 1
            if os.environ.get("DSV41_FUSE_LOG"):
                print(f"[fuse] {log_prefix}grid {n.name}#{n.graph_idx}: "
                      f"{tuple(getattr(n, 'grid', ()))} -> {want}", flush=True)
    return changed
_COSTS = None
# The profile run's per-node mean task spans (us, TP8, this model at 32K). A GEMM tile's cost also depends on the
# node's K/N (its grid), which the name does not carry, so these are a starting point, not a model: the ranking of the
# SMs by load is what the pass needs, and it is dominated by the big tiles and the experts.
NODE_COST = {"gemm_fp8_tile": 26.0, "swiglu_moe_experts": 37.7, "gemm_tile": 19.0, "indexer_score": 7.6,
             "sparse_attn": 70.7, "sum_store": 2.5, "hc_post_combine": 20.5, "indexer_topk": 58.9, "hc_coef": 10.3,
             "act_quant": 4.2, "topk_route": 11.7, "q_norm": 7.0, "indexer_q": 5.3, "kv_post": 4.5}


def _load_costs() -> dict:
    """Per-task cost estimates (us), keyed (layer, node, pos), from a --task-times dump: the measured entry time of that
    very task (its start to the next entry's start, i.e. what the SM spends on it). A GEMM tile's cost depends on its
    K/N, which only the task's own measurement carries; the layer is part of the key because a node/pos pair repeats
    across layers and a 40-layer dump otherwise collapses to the last one's values."""
    global _COSTS
    if _COSTS is not None:
        return _COSTS
    _COSTS = {}
    p = os.environ.get("DSV41_FUSE_COSTS")
    if p:
        for layer, lay in json.load(open(p)).items():
            for row in lay["rows"]:
                sm = row["sm"]
                for t in row["tasks"]:
                    # Key by SM too: name+pos collides across gemm_fp8 nodes, and the same pos on different
                    # SMs has different busy. Without SM, max-on-collision made the wrong SMs look heaviest
                    # so MOVE left hc/engram on the real critical SMs 40-43 (fused0 still stacked after B2).
                    v = t.get("busy", t["end"] - t["start"]) / 1e3
                    k_sm = (layer, t["node"], tuple(t["pos"]), sm)
                    _COSTS[k_sm] = v
                    k = (layer, t["node"], tuple(t["pos"]))
                    if k not in _COSTS or v > _COSTS[k]:
                        _COSTS[k] = v
    return _COSTS


def _cost(costs: dict, layer: str, name: str, pos, sm: int = None) -> float:
    if sm is not None:
        v = costs.get((layer, name, tuple(pos), sm))
        if v is not None:
            return v
    return costs.get((layer, name, tuple(pos)), NODE_COST.get(name, 5.0))


def _balance(per_sm: list, tasks: list, nodes: list, groups: list, num_sms: int, layer_key: str) -> list:
    """Even out the per-SM load of a fused layer by moving tasks between SMs.

    Everything is keyed by (graph_idx, pos) -- the plan's own naming. Load is the sum of the tasks' measured entry
    times (a --task-times dump's per-task busy, else a per-node mean). A move is an insertion at an index of the
    target's list: a cheap transitive-closure pass proposes the insertion range that keeps a task after all its
    producers and before all its consumers, and static_schedule.check_deadlock_free -- the compiler's own arbiter, run
    on all eight GPUs -- confirms every candidate. Pinned tasks (one_task_per_sm) and the schedule entries that are not
    this GPU's tasks never move. The search tries the heaviest SMs' heaviest movable tasks against the lightest targets
    and accepts a move only if it lowers the global maximum load, the quantity a layer's span tracks (FINDINGS 12.53.1:
    the fused layer's excess over the two kernels' sum is per-SM co-scheduling, not arithmetic).
    """
    from mirage.mpk import compiler, static_schedule as _ss
    costs = _load_costs()
    name = {n.graph_idx: n.name for n in nodes}
    grid = {n.graph_idx: tuple(int(x) for x in n.grid) for n in nodes}

    def _sel_ok(k, allow) -> bool:
        """(DSV41_FUSE_MOVE) a whitelist entry names a task type, optionally pinned to its grid ("name@g0,g1")."""
        if allow is None:
            return True
        nm, g = name[k[0]], grid.get(k[0], ())
        for ent in allow:
            base, _, dims = ent.partition("@")
            if nm != base:
                continue
            if not dims:
                return True
            want = tuple(int(x) for x in dims.split(",") if x)
            if tuple(g[:len(want)]) == want:
                return True
        return False
    # HOIST-only path (BALANCE=0, HOIST set): skip cross-SM moves, still run the in-SM hoist below.
    move_allow = MOVE if BALANCE else ()
    pinned = {n.graph_idx for n in nodes if n.info["one_task_per_sm"] or compiler.wo_a_cluster_requested(n)
              or n.info.get("cluster_rank_axes")}
    # EVERY GPU's task graph: the plan's lists are shared by the ranks, but a rows_split_over_gpus node's deps are not
    # (GPU 0 waits for its own part, GPU 5 for another), so a move legal on GPU 0's graph can be a circle on GPU 5's --
    # measured on L3: accepted by GPU 0's check, 424 of 579 tasks in a circle by the compiler's per-GPU one.
    graphs = []
    for g in range(len(tasks)):
        ft = tasks[g]
        tid = {(t.node, tuple(t.pos)): t.id for t in ft}
        graphs.append((tid, [{"deps": [tid[(ft[d].node, tuple(ft[d].pos))] for d in t.deps]} for t in ft],
                       compiler.concurrent_groups(ft, nodes)))
    tid = graphs[0][0]
    lists = [[(e[0], tuple(e[1])) for e in q] for q in per_sm]
    unknown = {k for q in lists for k in q if k not in tid}   # not this GPU's tasks: kept in place, no cost model
    if unknown and os.environ.get("DSV41_FUSE_LOG"):
        # (diagnostic only; must never change the plan -- the caller's try/except would fall back to the plain lists)
        try:
            import collections as _c
            _u = sorted(unknown)
            _per = _c.Counter(name[k[0]] for k in _u)
            _g = {n.graph_idx: tuple(n.grid) for n in nodes}
            _inv = {}
            for _i, _nm in name.items():
                _inv.setdefault(_nm, _i)
            _have = _c.Counter(k[0] for k in tid)
            print(f"[fuse] balance: {len(unknown)} entries are not this GPU's tasks: "
                  + " | ".join(f"{nm} x{_per[nm]} grid={_g.get(_inv.get(nm))} have={_have.get(_inv.get(nm))}"
                               for nm in _per)
                  + f" | unknown pos {[list(k[1]) for k in _u[:8]]}"
                  + f" | have pos {[list(k[1]) for k in tid if k[0] == _inv.get(list(_per)[0])][:8]}", flush=True)
        except Exception as _e:   # a diagnostic must not cost the attempt
            print(f"[fuse] balance: (diagnostic failed: {_e!r})", flush=True)

    def ok(ls):
        # compile_plan's own path, per GPU: lists_of_gpu maps the shared plan to that GPU's task ids (and raises on a
        # task that GPU does not have), then check_deadlock_free is the check write_schedule runs on the result. The
        # filtered variant this replaces (only the entries in this GPU's graph) accepted moves compile_plan then
        # rejected with a cross-GPU circle -- measured on the A' hoist: 92 accepted here, 0 built.
        for g in range(len(tasks)):
            try:
                q_g = compiler.lists_of_gpu(tasks[g], nodes, [list(q) for q in ls], num_sms, g)
            except (ValueError, KeyError):
                return False
            try:
                _ss.check_deadlock_free(graphs[g][1], q_g, graphs[g][2])
            except ValueError:
                return False
        return True

    base_ok = ok(lists)
    if not base_ok and os.environ.get("DSV41_FUSE_LOG"):
        ks = list(unknown)[:4]
        where = [sum(1 for k in ks if k in tid_g) for tid_g, _, _ in graphs]
        print(f"[fuse] balance: the per-GPU check rejects the plain plan; unknown sample {ks} present per GPU {where}; "
              f"within-SM moves use the dependency bounds only", flush=True)

    # The cheap prefilter: transitive producers / consumers on the first GPU's graph (ids; the real checker still runs
    # on every GPU). The closure only proposes an insertion range, it never decides: the plan lists are shared by the
    # ranks, and a rows_split_over_gpus node's deps differ per rank.
    first = graphs[0][1]
    preds = []
    for t in first:
        seen, stack = set(), list(t["deps"])
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            stack.extend(first[j]["deps"])
        preds.append(seen)
    succs = [set() for _ in preds]
    for i, ps in enumerate(preds):
        for j in ps:
            succs[j].add(i)

    def legal_range(k, target):
        """Insertion indices of k in target that keep k after every producer and before every consumer. Entries that
        are not in this GPU's graph carry no edge and constrain nothing."""
        pk, sk = preds[tid[k]], succs[tid[k]]
        lo, hi = 0, len(target)
        for i, x in enumerate(target):
            j = tid.get(x)
            if j in pk:
                lo = max(lo, i + 1)
            if j in sk:
                hi = min(hi, i)
        return lo, hi

    # Per-(task, current SM) cost: a tile's busy depends on which SM it ran on in the profile.
    # DSV41_FUSE_COST_SM=0: name+pos only (B2 / 3.72 path). SM-aware made MOVE idle (12.62.6).
    _use_sm = os.environ.get("DSV41_FUSE_COST_SM", "1") != "0"
    def c_at(k, sm):
        return _cost(costs, layer_key, name[k[0]], k[1], sm if _use_sm else None)
    load = [sum(c_at(k, sm) for k in q) for sm, q in enumerate(lists)]
    before = max(load)
    moved = rejected = 0
    for _ in range(400):
        mx = max(load)
        order_hi = sorted(range(num_sms), key=lambda i: -load[i])
        order_lo = sorted(range(num_sms), key=lambda i: load[i])
        best = None
        cur_key = tuple(sorted(load, reverse=True)[:LEXK]) if LEXBAL else None
        hi_n = 10 if LEXBAL else 3
        lo_n = 16 if LEXBAL else 8
        for hi in order_hi[:hi_n]:
            if LEXBAL:
                if load[hi] <= 0.5:
                    break
            elif load[hi] < mx - 0.5:
                break
            movable = sorted((k for k in lists[hi]
                              if k not in unknown and k[0] not in pinned and c_at(k, hi) > 0
                              and _sel_ok(k, move_allow)),
                             key=lambda k: -c_at(k, hi))
            for k in movable[:8]:
                w = c_at(k, hi)
                if not LEXBAL and load[hi] - w >= mx - 0.5:   # the source would still be the maximum
                    continue
                for lo in order_lo[:lo_n]:
                    if lo == hi:
                        continue
                    a, b = legal_range(k, lists[lo])
                    if a > b:
                        continue
                    # FINDINGS 12.61.2: probe every legal index (not just {a,mid,b}); keep searching
                    # other (k, lo) so we pick the move that actually lowers the global max. Prefer
                    # the earliest legal index on a tie — earlier start helps polled cross-SM deps.
                    for at in range(a, b + 1):
                        if LEXBAL:   # the whole sorted load vector, so a move that fixes the 2nd SM counts
                            _nl = list(load)
                            _nl[hi] -= w
                            _nl[lo] += w
                            score = tuple(sorted(_nl, reverse=True)[:LEXK])
                        else:
                            score = max(load[hi] - w, load[lo] + w,
                                        max(load[j] for j in range(num_sms) if j not in (hi, lo)))
                        # Skip checker when this placement cannot beat the incumbent.
                        if best is not None and (score > best[0] or (score == best[0] and at >= best[1])):
                            continue
                        trial = list(lists)
                        trial[lo] = lists[lo][:at] + [k] + lists[lo][at:]
                        trial[hi] = [x for x in lists[hi] if x != k]
                        if not ok(trial):
                            rejected += 1
                            continue
                        best = (score, at, hi, lo, w, trial)
        # unpack: best is (newmax, at, hi, lo, w, trial) when set this round
        if best is None or (best[0] >= cur_key if LEXBAL else best[0] >= mx - 0.5):
            break
        _score, _at, hi, lo, w, lists = best
        load[hi] -= w
        load[lo] += w
        moved += 1
    if SPREAD and BALANCE:
        # Force-spread: move SPREAD tasks from currently heaviest SMs to lightest legal targets. Accept any
        # legal move that lowers the source SM's load without raising the destination above the old source
        # load (pair-local), so hc/engram leave SM40-43 even when some other SM holds the global max.
        spread_moved = 0
        for _ in range(200):
            progressed = False
            order_hi = sorted(range(num_sms), key=lambda i: -load[i])
            order_lo = sorted(range(num_sms), key=lambda i: load[i])
            for hi in order_hi:
                cands = [k for k in lists[hi]
                         if k not in unknown and k[0] not in pinned and _sel_ok(k, SPREAD)]
                cands.sort(key=lambda k: -c_at(k, hi))
                for k in cands:
                    w = c_at(k, hi)
                    if w <= 0:
                        continue
                    for lo in order_lo:
                        if lo == hi:
                            continue
                        if load[lo] + w > load[hi] - 0.5:
                            continue
                        a, b = legal_range(k, lists[lo])
                        if a > b:
                            continue
                        for at in range(a, b + 1):
                            trial = list(lists)
                            trial[lo] = lists[lo][:at] + [k] + lists[lo][at:]
                            trial[hi] = [x for x in lists[hi] if x != k]
                            if not ok(trial):
                                rejected += 1
                                continue
                            lists = trial
                            load[hi] -= w
                            load[lo] += w
                            spread_moved += 1
                            progressed = True
                            break
                        if progressed:
                            break
                    if progressed:
                        break
                if progressed:
                    break
            if not progressed:
                break
        if os.environ.get("DSV41_FUSE_LOG"):
            print(f"[fuse] spread: {spread_moved} moves ({','.join(SPREAD)}); "
                  f"load {max(load):.1f} max / {sum(load) / num_sms:.1f} mean", flush=True)

    if HOIST:
        # (DSV41_FUSE_HOIST) within an SM's own list, pull the named nodes to the earliest index their dependencies
        # allow. No task changes SM and no edge changes: the same tasks run in a different order, so the arithmetic is
        # untouched; what changes is when a task that polls a cross-SM producer starts polling. The measured headroom
        # (FINDINGS 12.53.2): swiglu_moe_experts 4-5 positions on 141-146 of 148 SMs, hc_post_combine 5-6.
        hoisted = 0
        for sm in range(num_sms):
            for want in HOIST:
                changed = True
                while changed:
                    changed = False
                    q = lists[sm]
                    for idx, k in enumerate(q):
                        if k in unknown or name[k[0]] != want:
                            continue
                        rest = [x for x in q if x != k]
                        pk, sk = preds[tid[k]], succs[tid[k]]
                        lo, hi = 0, len(rest)
                        for i, x in enumerate(rest):
                            j = tid.get(x)
                            if j in pk:
                                lo = max(lo, i + 1)
                            if j in sk:
                                hi = min(hi, i)
                        if lo > hi or lo >= idx:
                            continue
                        cand = rest[:lo] + [k] + rest[lo:]
                        if base_ok:                       # the compiler's per-GPU checker, when it accepts the base
                            trial = list(lists)
                            trial[sm] = cand
                            if not ok(trial):
                                continue
                        lists[sm] = cand
                        hoisted += 1
                        changed = True
                        break
        if os.environ.get("DSV41_FUSE_LOG"):
            print(f"[fuse] hoist: {hoisted} within-SM moves ({','.join(HOIST)})", flush=True)
    if os.environ.get("DSV41_FUSE_LOG"):
        print(f"[fuse] balance: {moved} moves ({rejected} placements rejected by the checker), load {max(load):.1f} max / "
              f"{sum(load) / num_sms:.1f} mean (was {before:.1f} max); base_ok={base_ok}", flush=True)
    return [[(k[0], list(k[1])) for k in q] for q in lists]


class StaticFusedLayer:
    """One layer's attention and its MoE in ONE static megakernel (FINDINGS 12.50): 40 launches a step instead of 80.

    Built from the two layers the chain already built. Their `w` dicts are this kernel's tensors -- the fused kernel
    reads and writes the same buffers, so its output is comparable to the two kernels' with no copy, and the KV caches
    the harness fills are the ones it reads -- and their own verified schedules are the plan: a synthesized plan does
    not compile, because each task's grid is coupled to its split (act_quant's NC = K / grid.y) and the task checks
    that itself.

    The mHC post is one per layer, not one per sublayer: the attention's post writes x_out, and the MoE's act_quant
    reads that tensor with a real dependency edge (PRODUCER_ALIAS + build_graph's bind=, not an attach_input stub).
    Every value is bit-identical to the two kernels' (FINDINGS 12.50, 5 consecutive launches on four layer variants).
    """

    def __init__(self, sa: StaticAttn, sm: StaticMoE, exchange_pool: ExchangePool, tp: int, rank: int, dev,
                 out_root: str = None, defer: bool = False):
        import copy
        import re
        from mirage.mpk import compiler
        from mirage.mpk.static_schedule import generate_code
        self.layer, self.pdl, self.steps, self.binds, self.absent = sa.layer, sa.pdl, 0, {}, set()
        self.sa, self.sm, self.T = sa, sm, T
        assert not XFLAG, "DSV41_X_FLAG: the fused layer's MoE reads the attention's x through a graph edge, not a flag"
        sms = torch.cuda.get_device_properties(dev).multi_processor_count - int(os.environ.get("STATIC_FREE_SMS_ATTN", 0))
        mpk = fused_megakernel(num_gpus=tp, num_sms=sms)
        # (DSV41_HOP_MOE_TRIM) the MoE weights were packed in the compact trim layout; the fused graph's
        # swiglu node needs the same trim flag and the extra trim maps (standalone moe_demo.build sets them
        # from extra_flags; the fused path calls build_graph directly with a fresh StaticMegakernel).
        _li = moe_weights.local_inter(tp)
        if os.environ.get("DSV41_HOP_MOE_TRIM", "0") == "1" and _li[0] < _li[1]:
            mpk.hop_trim, mpk.hop_i_true = True, _li[0]
            if os.environ.get("DSV41_W13_SCALE_HALF", "0") == "1":
                mpk.w13_scale_half = True
        mpk._floor("bufs", 96)            # the two sublayers' slots together (config.cuh's 24 is one sublayer's)
        mpk._floor("maps", 96)            # (config.cuh's 32 is one sublayer's)
        mpk._floor("counter_lines", 48)   # (config.cuh's 16 is one sublayer's)
        mpk.moe_rows_poll = "-DMOE_ROWS_POLL" in sm.flags
        w2_pack = moe_weights.mega_w2_pack_enabled(sm.flags)
        captured = {}
        # the attention's graph, with the flags its own build chose (IS_TCGEN05, I1C_*, SA_DRY): the fused layer must run
        # the same arithmetic, and a flag that changes a task body changes the bits
        sa_dry = os.environ.get("SA_DRY")
        if os.environ.get("DSV41_SA_DRY_IDX", "0") != "0" and sa.variant in ("full_r2", "full_r1", "reindex"):
            os.environ["SA_DRY"] = "1"
        os.environ["HC_DRY"] = os.environ.get("HC_DRY_ATTN", "0")
        try:
            with _Scoped(mpk, "a.", captured):
                attn_demo.build_graph(mpk, sa.w, sa.variant, sa.ratio, sa.csrc, 64 // tp)
        finally:
            if sa_dry is None:
                os.environ.pop("SA_DRY", None)
            else:
                os.environ["SA_DRY"] = sa_dry
        # The attention's post writes x_out and streams_out through buffer slots, so nothing in its own graph depends on
        # them (the next layer's KERNEL reads them). The MoE reads BOTH: its x is the post's x_out, and its residual is
        # the attention's streams_out -- the same two tensors the two-kernel chain passes (e2e's _sublayer: R = aR
        # before mi.run). Both must be the graph's tensors, not stubs: producer_of then finds the post node and the MoE's
        # front waits for it. (An alias only for x_out leaves the MoE reading the caller's stale residual: measured, L0's
        # post came out 71% different while the attention's was identical.)
        x_out, a_streams = captured["a.x_out"], captured["a.streams_out"]
        compiler.PRODUCER_ALIAS[x_out.guid] = a_streams.guid
        # the MoE's graph, its x and residual bound to those tensors
        os.environ["HC_DRY"] = os.environ.get("HC_DRY_MOE", "1")
        mpk.max_bufs = 96                 # (dsv41_mhc_nodes lowered it to the slots in use: the second sublayer needs it back)
        with _Scoped(mpk, "m.", captured):
            moe_demo.build_graph(mpk, sm.w, bind=lambda k, t: x_out if k == "x" else (a_streams if k == "streams" else None),
                                 mega_w2_pack=w2_pack)
        # PRODUCER_ALIAS stays until this layer is compiled: the compiler resolves each node's producers then
        # (compiler.gpu_tasks), so clearing it here leaves the MoE's act_quant reading x_out with no producer -- no
        # counter wait, and it takes whatever the previous launch left (measured: that task's dependency list came out
        # empty). moe_demo.build clears it after compile_static, for the same reason.
        for k in ("bufs", "maps", "counter_lines"):
            mpk.__dict__.pop("_floor_" + k, None)
        mpk.max_bufs, mpk.max_maps = len(mpk._bufs), len(mpk._maps)
        mpk.max_counter_lines = mpk._counter_lines   # (a fused graph's 34th counter would write past config.cuh's 16)
        # (DSV41_E2E_DUMP_NODES) the two sublayers' graph tensors by name ("a.o_q", "a.wo_a_part", ...): the only
        # handles that carry the buffers' real dtypes. The module's `bufs` dict reuses slots, so a slot read after
        # the launch holds whatever the last writer left there.
        self.captured = dict(captured)
        nodes = compiler.graph_nodes(mpk)
        # ---- the plan: the two sublayers' OWN verified schedules, concatenated per SM -----------------------------
        merged, per_sm = {}, [[] for _ in range(sms)]
        for tag, out in (("a.", sa.out), ("m.", sm.out)):
            d = json.load(open(os.path.join(out, "schedules", "schedule_gpu0.json")))
            sub = sorted((int(k), v["name"]) for k, v in d["nodes"].items())
            fused = [n.graph_idx for n in nodes if compiler.tname(mpk, n.outputs[0]).startswith(tag)]
            assert [nm for _, nm in sub] == [n.name for n in nodes if n.graph_idx in fused], \
                f"{tag}: the fused graph's nodes are not the built layer's (order differs)"
            nid = dict(zip([i for i, _ in sub], fused))
            for i, nm in sub:
                merged[nid[i]] = tuple(d["nodes"][str(i)]["grid"])
            for sm_, q in enumerate(d["worker_task_queues"]):
                per_sm[sm_] += [(nid[d["all_tasks"][t]["node"]], tuple(d["all_tasks"][t]["pos"])) for t in q]
        plan = {"grids": merged, "lists": [copy.deepcopy(per_sm) for _ in range(tp)]}
        plain_lists = copy.deepcopy(plan["lists"])   # (the fallback: what the two sublayers' own schedules say)
        if (BALANCE or HOIST) and sm.head:
            if os.environ.get("DSV41_FUSE_LOG"):
                print(f"[fuse] L{self.layer}: balance/hoist skipped (head layer)", flush=True)
        if (BALANCE or HOIST) and not sm.head:
            # (DSV41_FUSE_BALANCE) the two sublayers' schedules concatenated per SM are balanced WITHIN a sublayer but
            # not against each other: the SM with the most attention work may also get the most MoE work. Move movable
            # (not one-task-per-SM) tasks off the heaviest SMs onto the lightest, at the earliest index that respects
            # their deps (see _balance). Costs: measured per task, from DSV41_FUSE_COSTS (a --task-times dump), else a
            # per-node default. compile_plan validates the result (every task once, pinned tasks on their SM,
            # concurrent groups apart, no cycle) and a rejection falls back to the two sublayers' own lists.
            # Head layer (L39): balance moves hang at runtime (bisect: layers<=20 OK, layers=40 HUNG at fused L39).
            try:
                # apply_grids RETURNS the nodes as they are after regrid: the fused build's own default grids are
                # different (e.g. a 10x4 sublayer tile is 10x1 in the fresh fused graph), so checking the plan against
                # the pre-regrid node list made 236 of 681 entries unresolvable and every move came back "cyclic".
                if FGRID:
                    nodes0 = compiler.graph_nodes(mpk)
                    _fgrid_apply(nodes0, merged, f"L{self.layer} ")
                nodes = compiler.apply_grids(mpk, {int(k): v for k, v in merged.items()}, validate=False)
                # FINDINGS 12.61: after regrid, get_task_info can still report the fused build's
                # default grid (e.g. 10x1) while the plan/schedule carries the sublayer grid
                # (10x4). gpu_tasks then misses y>0 positions -> 236 "unknown" entries and
                # check_deadlock_free rejects even the plain plan. Force Node.grid from the plan.
                from mirage.mpk.compiler import Node as _Node
                nodes = [
                    _Node(n.graph_idx, n.name, n.params, tuple(merged.get(n.graph_idx, n.grid)),
                          n.inputs, n.outputs, n.info)
                    for n in nodes
                ]
                if os.environ.get("DSV41_FUSE_LOG"):
                    _mismatch = [(n.graph_idx, n.name, merged.get(n.graph_idx), n.grid)
                                 for n in compiler.graph_nodes(mpk)
                                 if n.graph_idx in merged and tuple(merged[n.graph_idx]) != tuple(n.grid)]
                    if _mismatch:
                        print(f"[fuse] L{self.layer}: regrid/get_task_info lagged on "
                              f"{len(_mismatch)} nodes (e.g. {_mismatch[:3]}); forced plan grids",
                              flush=True)
                _ft = []
                for _g in range(tp):
                    _t = compiler.gpu_tasks(mpk, nodes, _g, tp)
                    compiler.add_dependencies(_t)
                    _ft.append(_t)
                per_sm = _balance(per_sm, _ft, nodes,
                                  compiler.concurrent_groups(_ft[0], nodes, proposed_clusters=True), sms,
                                  f"fused{self.layer}")
            except Exception as e:                       # noqa: BLE001 (a bad plan must not kill the demon)
                import traceback
                if FGRID:   # (DSV41_FUSE_GRID) the sublayers' own lists describe the OLD grids: no safe fallback
                    raise
                print(f"[fuse] L{self.layer}: balance rejected ({e!r}); the two sublayers' own lists", flush=True)
                if os.environ.get("DSV41_FUSE_LOG"):
                    traceback.print_exc()
            else:
                plan["lists"] = [copy.deepcopy(per_sm) for _ in range(tp)]
        # each rank its own directory: 8 nvcc runs in one directory clobber each other
        self.out = os.path.join(out_root or os.path.dirname(os.path.dirname(sa.out)), f"rank{rank}", f"fused{self.layer}")
        os.makedirs(self.out, exist_ok=True)
        try:
            paths, self.info = compiler.compile_plan(mpk, plan, os.path.join(self.out, "schedules"),
                                                     validate_grids=False)
        except ValueError as e:                        # (DSV41_FUSE_BALANCE) a plan the compiler refuses: its own lists
            if plan["lists"] == plain_lists or FGRID:  # (grid override: the plain lists are for the old grids)
                raise
            print(f"[fuse] L{self.layer}: the compiler refused the balanced plan ({e}); the two sublayers' own lists",
                  flush=True)
            plan["lists"] = plain_lists
            paths, self.info = compiler.compile_plan(mpk, plan, os.path.join(self.out, "schedules"),
                                                     validate_grids=False)
        # The fused graph's cluster contract comes from whichever node asks for the widest cluster: wo_a's split-K
        # epilogue (8), native wo_b's 2x4 rank map (8), or hc_post_combine's data ranks (8). When all three are off
        # the contract is the 2-CTA wo_b/window/hcp pair, and a 2-CTA launch can hold every SM on the device.
        _eights = (os.environ.get("DSV41_WOA_CLUSTER", "1") != "0"
                   or os.environ.get("DSV41_WOB_CLUSTER", "1") not in ("0", "")
                   or os.environ.get("DSV41_ATTN_HCP_CLUSTER", "1") != "0")
        # With the three reductions off nothing asks for a cluster at all: the 2-CTA window group is already on its
        # global-memory path under MEGA_FUSE_CHAIN (2-CTA barriers cannot share an 8-CTA launch contract), so the
        # plan settles at width 1, a plain launch. The invariant is only that no 8-CTA cluster is launched.
        _ok = self.info["cluster_size"] == 8 if _eights else self.info["cluster_size"] != 8
        if (attn_demo.mega_dsm_enabled() or os.environ.get("DSV41_MEGA_FUSE_CHAIN", "0") == "1") and not _ok:
            raise RuntimeError(f"Mega FUSE layer {self.layer} selected cluster width "
                               f"{self.info['cluster_size']}, the plan needs "
                               f"{'8' if _eights else 'no 8-CTA cluster'} "
                               f"(wo_a/wo_b/hcp clusters {'on' if _eights else 'off'})")
        # ---- the buffers, from the kernel's OWN declaration --------------------------------------------------------
        # The generated layer.cu names every buffer of every GPU ("buf.N", "<kind> <name> <bytes> <reset> <by_reader>").
        # A fused graph gets two buffer slots under one tensor name more readily than one sublayer does (a GEMM's
        # K-parts slot and its [T, N] view), so a name-keyed dict built from the nodes can hand the kernel a buffer of
        # the wrong size -- and its init memsets that size into it. The declaration is what the kernel will do.
        os.makedirs(os.path.join(self.out, "build"), exist_ok=True)
        cu = os.path.join(self.out, "build", "layer.cu")
        schedules = []
        for path in paths:
            with open(path) as f:
                schedules.append(json.load(f))
        with open(cu, "w") as f:
            f.write(generate_code(mpk, schedules, False))
        decl, kinds = {}, {}
        fill = {}                     # the declaration's reset BYTE: what the harness memsets into a new buffer
        owned = set()                 # (STATIC_NO_START_BARRIER) the buffers static_host allocates two sets of itself
        for m in re.finditer(r'"buf\.\d+", "(out|tensor|exchange|scratch) ([^" ]+) (\d+) (-?\d+) (-?\d+)',
                             open(cu).read()):
            nm, nbytes, reset, by_reader = m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
            kinds[nm] = m.group(1)
            decl[nm] = max(decl.get(nm, 0), nbytes)
            fill[nm] = max(reset, -1)     # (0xFF where a polled sentinel is expected)
            if m.group(1) not in ("tensor", "exchange") and reset >= 0 and by_reader == 0 and nbytes:
                owned.add(nm)
        # THE HOST OWNS THESE BUFFERS UNDER STATIC_NO_START_BARRIER (host.cuh build_bufs): a non-tensor buffer that
        # resets at each launch and is not re-armed by its reader gets two sets inside the .so, and passing a tensor
        # for it is a load-time exit (13.ar.109: fzdbg3 died at buf.36 m.pairs, the first `out` one in kind order).
        # The standalone MoE already keeps them out of its gpu_tensors (demo.py build, `nb`); the fused layer must too.
        _nbar = (XLAYER or any("-DSTATIC_NO_START_BARRIER" in f
                               for f in os.environ.get("DSV41_STATIC_FLAGS", "").split())
                 or any("-DSTATIC_NO_START_BARRIER" in f for f in sa.flags + sm.flags))
        host_owned = owned if _nbar else set()
        self.host_owned = host_owned
        self.w = {**{f"a.{k}": v for k, v in sa.w.items()}, **{f"m.{k}": v for k, v in sm.w.items()}}
        self.xflag = None
        if XLAYER:
            _xflag_out_fused(self)      # (the words and the x_out entry; the kernel binding below, once sk exists)
        # The two layers' own NODE buffers too, by their own names: the fused kernel must write where the harness reads.
        # e2e's Engram re-derivation (eg_next_x) reads the MoE's hc_coef through sm.bufs -- a node output, not a w
        # tensor -- so a fresh buffer of the fused kernel's own would leave the host reading the two-kernel kernel's
        # stale value (measured: L0's x_out identical, L1 on 15% different). Same tensor, same bytes: the two chains
        # then write the same memory.
        named = {**{f"a.{k}": v for k, v in (sa.bufs[0] or {}).items()},
                 **{f"m.{k}": v for k, v in (sm.bufs[0] or {}).items()}}
        for nm, t in named.items():
            if nm not in self.w and torch.is_tensor(t):
                self.w[nm] = t
        nb = lambda t: t.numel() * t.element_size()
        fresh = {}
        for nm, nbytes in decl.items():
            if kinds[nm] == "tensor":     # read by pointer: must be the graph's tensor (the kernel ignores the size)
                assert nm in self.w, f"fused L{self.layer}: graph tensor {nm} is not one of the two layers'"
                continue
            if nm in host_owned:          # the host allocates its own two sets; a given tensor is a load-time error
                continue
            if nm in self.w and nb(self.w[nm]) == nbytes:
                continue                  # a node's output that the two layers read: the same buffer, same bytes
            # THE FILL BYTE IS PART OF THE KERNEL'S CONTRACT: a polled scratch (hc_ssq, the GEMM K-parts rings) is
            # "not written yet" only while its bytes are 0xFF, and a reader that finds 0x00 accepts it at once. A
            # zeroed fresh buffer therefore feeds a PARTIAL sum of squares (measured at L1: the MoE's post normalised
            # with a 1-ulp-different rsqrt, parts 1..3 of 4, x_out 88% equal, and L2 diverged behind it). The
            # declaration's own reset byte is what the two-kernel fills use -- use it here too.
            fresh[nm] = _fresh_buffer(nbytes, fill.get(nm, 0), dev)
        missing = sorted(set(decl) - set(self.w) - set(fresh) - host_owned)
        assert not missing, f"fused L{self.layer}: buffers the declaration names but nothing provides: {missing}"
        self.bufs = [fresh]
        self.fresh_names = sorted(fresh)
        if os.environ.get("DSV41_FUSE_LOG"):
            print(f"[fuse] L{self.layer}: {len(decl)} buffers; FRESH (not the two layers'): {sorted(fresh)}", flush=True)
        # ---- compile and load ------------------------------------------------------------------------------------
        flags = ["-DSTATIC_RESET_IN_KERNEL"] + os.environ.get("DSV41_STATIC_FLAGS", "").split()
        _wsf16_flag(flags)
        tpb_flag(flags, tp, self.pdl, f"the fused L{self.layer} build")
        # PDL: the sublayer flags carry STATIC_PDL_TRIGGER=1, which the loop below drops; without this
        # define config.cuh defaults to PDL_TRIGGER=2 (fires only in a residual_add task, absent here),
        # so the fused kernel would never call griddepcontrol.launch_dependents (no early launch).
        flags.append(f"-DSTATIC_PDL_TRIGGER={int(self.pdl)}")
        for extra in sa.flags + sm.flags:      # the sublayers' own graph-selecting flags, once each
            if extra not in flags and not extra.startswith("-DSTATIC_PDL_TRIGGER"):
                flags.append(extra)
        # the MoE's mHC reads its residual from the attention's post in this same kernel: hc_coef's sum of squares must
        # run after the mixes' poll (tasks/hc_coef.cuh HC_RES_LATE), and the GEMM in front of it needs the fence the
        # head's build uses (its TMA reads of the post's generic stores)
        flags += ["-DHC_RES_LATE", "-DGEMM_ACT_PROXY_FENCE"]
        # (fused Hopper) the attention post's counter is consumed in-kernel by the MoE's gemm_tile/act_quant/
        # hc_coef/hc_post_combine: HCP_FAST_END publishes it relaxed (plus early re-arm, invalid in FUSE) and
        # #errors in the fused TU when engram_gate is present. Strip it for every fused layer.
        flags = [f for f in flags if not (f == "-DHCP_FAST_END" or f.startswith("-DHCP_FAST_END=")
                                          or f == "-DHCP_FAST_REARM" or f.startswith("-DHCP_FAST_REARM="))]
        if XLAYER:
            # C: no start wait (each CTA polls the previous layer's x flag before the first task that reads x) and
            # no HCP_FAST_END/HCP_FAST_REARM (they #error with STATIC_X_FLAG: the fast end re-arms the ring that
            # the flag protocol needs intact). Losing the fast re-arm is the price of the flag.
            flags = [f for f in flags if f not in ("-DHCP_FAST_END", "-DHCP_FAST_REARM")
                     and not f.startswith(("-DHCP_FAST_END=", "-DHCP_FAST_REARM="))]
            flags += ["-DSTATIC_X_FLAG", "-DSTATIC_NO_START_BARRIER"]
        self.flags = flags
        # Cluster placement and balance can reorder queues after the fused plan is assembled.
        schedule = schedules[rank]
        tasks = schedule["all_tasks"]
        self.per_sm = [[(tasks[t]["node"], tuple(tasks[t]["pos"])) for t in queue]
                       for queue in schedule["worker_task_queues"]]
        self.node_names = {n.graph_idx: n.name for n in nodes}
        _ex = exchange_pool.take(mpk.exchange_region_bytes())
        self.exchange_view = exchange_pool.last_view
        _given = {k: v for k, v in {**self.w, **fresh}.items() if k not in host_owned}
        _d = mpk.compile_static(paths, gpu_tensors=[_given], out_dir=os.path.join(self.out, "build"),
                                extra_flags=flags, device=dev.index, rank=rank,
                                exchange=_ex, profile=TIMING, defer=defer)
        compiler.PRODUCER_ALIAS.pop(x_out.guid, None)   # (compiled: the alias was for the compiler's dependency pass)
        if defer:
            # the nvcc is queued: load it (and arm @prime) when the chain's caller says so -- the load touches
            # CUDA and this layer's exchange slot, so it stays on the caller's thread.
            def _finalize(_handle=_d, _dev=dev):
                from mirage.mpk.static_schedule import finish_static
                self.sk = finish_static(_handle)
                torch.cuda.synchronize(_dev)
                try:
                    self.sk.rebind("@prime", 0)
                    self.primed = True
                except KeyError:
                    self.primed = False
                self._seed_binds()
                self.enabled = True
            self.sk, self._finalize = None, _finalize
            self.primed, self.enabled = False, False
            return
        self.sk = _d
        torch.cuda.synchronize(dev)
        try:
            self.sk.rebind("@prime", 0)        # (the same one-shot re-arm the layers get: before the caches are filled)
            self.primed = True
        except KeyError:
            self.primed = False
        self._seed_binds()
        if XLAYER:
            _xflag_out_fused(self)
        self.enabled = True

    # ---- the launch, the same shape as StaticAttn.run / StaticMoE.run ---------------------------------------------

    def _seed_binds(self) -> None:
        """Propagate the sublayers' static bindings (eg_kv_mc multicast address, eg_emb_mc, pool caches, ...) into
        the fresh fused module; run() rebinds the per-step tensors (x, positions, streams, eg_emb, eg_ids)."""
        for pre, lay in (("a.", self.sa), ("m.", self.sm)):
            for nm, ptr in getattr(lay, "binds", {}).items():
                if not nm.startswith("@"):
                    self._rb(pre + nm, ptr)

    def _rb(self, name: str, ptr: int) -> None:
        """Rebind one of the fused kernel's graph tensors (the sublayer's name, prefixed). A name this graph does not
        read is remembered, not retried (the demo reads a tensor conditionally: e.g. eg_emb only with rows)."""
        if name in self.absent or self.binds.get(name) == ptr:
            return
        try:
            self.sk.rebind(name, ptr)
        except KeyError:
            self.absent.add(name)
            return
        self.binds[name] = ptr

    def run(self, x: torch.Tensor, positions: torch.Tensor = None, R: torch.Tensor = None, emb: torch.Tensor = None,
            ids: torch.Tensor = None) -> torch.Tensor:
        """One decode step of this layer in one launch: the attention, then its MoE (which also runs the Engram node or
        the head when the layer has one). Returns the next sublayer's x [T, HID] bf16."""
        sa, sm = self.sa, self.sm
        _ht = time.perf_counter if HT_ON else None
        _t0 = _ht() if _ht else 0.0
        self.rows = n = x.shape[0]
        ok = x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1:] == (HID,) and \
            (n == T or (0 < n < T and backed(x, T)))
        if not ok:
            sa.w["x"][:n].copy_(x)
        self._rb("a.x", x.data_ptr() if ok else sa.w["x"].data_ptr())
        if XLAYER:
            _xflag_out_fused(self)      # (a deferred build: sk may only now exist)
            _bind_xflag_in_fused(self)  # (after "a.x": the lookup is by the pointer x is bound to)
        if _ht:
            _t1 = _ht(); HT["x"] += _t1 - _t0; _t0 = _t1
        if positions is not None and not getattr(sa, "tables_shared", False):
            # (DSV41_E2E_SHARE_TABLES) one table set for every layer, filled once in step(): the kernel was built and
            # rebound on that tensor, so there is nothing to copy here -- StaticAttn.run's own branch
            sa.w["positions"].copy_(positions.view(-1))
            attn_demo.window_tables(sa.w)
            attn_demo.compress_lengths(sa.w, sa.ratio)
        if sa.w.get("positions") is not None:
            self._rb("a.positions", sa.w["positions"].data_ptr())
        if _ht:
            _t1 = _ht(); HT["pos"] += _t1 - _t0; _t0 = _t1
        if R is not None:
            assert R.is_contiguous() and R.dtype == torch.bfloat16 and R.shape[1:] == (HC, HID) and 0 < R.shape[0] <= T
            ptr = R.data_ptr() if (R.shape[0] == T or backed(R, T)) else None
            if ptr is None:
                sa.w["streams"].view(T, HC, HID)[:R.shape[0]].copy_(R)
                ptr = sa.w["streams"].data_ptr()
            # the ATTENTION's residual only: the MoE's is the attention's own streams_out, a graph edge (see __init__),
            # so there is no "m.streams" to rebind
            self._rb("a.streams", ptr)
        if _ht:
            _t1 = _ht(); HT["R"] += _t1 - _t0; _t0 = _t1
        if emb is not None:                # (Engram) the next layer's n-gram rows, the MoE's gather wrote them
            self.eg_emb_ref = emb
            self._rb("m.eg_emb", emb.data_ptr())
            self._rb("a.eg_emb", emb.data_ptr())
        if ids is not None:                # (DSV41_EG_ROWS=1) the Engram layer's hash ids
            self.eg_ids_ref = ids
            self._rb("a.eg_ids", ids.data_ptr())
            self._rb("m.eg_ids", ids.data_ptr())
        if _ht:
            _t1 = _ht(); HT["emb"] += _t1 - _t0; _t0 = _t1
        _launch(self)
        self.steps += 1
        if _ht:
            _t1 = _ht(); HT["launch"] += _t1 - _t0
        return sm.w["x_out"][:n] if "x_out" in sm.w else sm.w["y"][:n]

    def out_streams(self) -> torch.Tensor:
        """The residual the next sublayer reads (R'' when this layer hosts the Engram, R' otherwise)."""
        w = self.sm.w
        return w["streams_eg"] if "streams_eg" in w else w["streams_out"]


class StaticFusedPostMoE:
    """B25: StaticAttnPost (EXTERNAL wo_b + AR + mHC) fused with MoE into one megakernel.
    Host fills p.wo_b_part (mxfp8_ll) before run(); one launch does AR/post + MoE."""

    def __init__(self, post: "StaticAttnPost", sm: "StaticMoE", exchange_pool: ExchangePool, tp: int, rank: int, dev,
                 out_root: str = None, defer: bool = False):
        import copy
        import re
        from mirage.mpk import compiler
        from mirage.mpk.static_schedule import generate_code
        self.layer, self.pdl, self.steps, self.binds, self.absent = post.layer, post.pdl, 0, {}, set()
        self.post, self.sm, self.T = post, sm, T
        sms = torch.cuda.get_device_properties(dev).multi_processor_count - int(os.environ.get("STATIC_FREE_SMS_ATTN", 0))
        mpk = fused_megakernel(num_gpus=tp, num_sms=sms)
        mpk._floor("bufs", 96)
        mpk._floor("maps", 96)
        mpk._floor("counter_lines", 48)
        mpk.moe_rows_poll = "-DMOE_ROWS_POLL" in sm.flags
        # (DSV41_HOP_MOE_TRIM / DSV41_W13_SCALE_HALF) the MoE weights were packed in the compact trim / half-scale
        # layout; the fused graph's swiglu node needs the same flags (as StaticFusedLayer sets them).
        _li = moe_weights.local_inter(tp)
        if os.environ.get("DSV41_HOP_MOE_TRIM", "0") == "1" and _li[0] < _li[1]:
            mpk.hop_trim, mpk.hop_i_true = True, _li[0]
            if os.environ.get("DSV41_W13_SCALE_HALF", "0") == "1":
                mpk.w13_scale_half = True
        w2_pack = moe_weights.mega_w2_pack_enabled(sm.flags)
        captured = {}
        os.environ["HC_DRY"] = os.environ.get("HC_DRY_ATTN", "0")
        with _Scoped(mpk, "p.", captured):
            attn_demo.build_attn_post_graph(mpk, post.w)
        x_out, p_streams = captured["p.x_out"], captured["p.streams_out"]
        self.captured = dict(captured)
        compiler.PRODUCER_ALIAS[x_out.guid] = p_streams.guid
        os.environ["HC_DRY"] = os.environ.get("HC_DRY_MOE", "1")
        mpk.max_bufs = 96
        with _Scoped(mpk, "m.", captured):
            moe_demo.build_graph(mpk, sm.w, bind=lambda k, t: x_out if k == "x" else (p_streams if k == "streams" else None),
                                 mega_w2_pack=w2_pack)
        for k in ("bufs", "maps", "counter_lines"):
            mpk.__dict__.pop("_floor_" + k, None)
        mpk.max_bufs, mpk.max_maps = len(mpk._bufs), len(mpk._maps)
        mpk.max_counter_lines = mpk._counter_lines
        nodes = compiler.graph_nodes(mpk)
        merged, per_sm = {}, [[] for _ in range(sms)]
        for tag, out in (("p.", post.out), ("m.", sm.out)):
            d = json.load(open(os.path.join(out, "schedules", "schedule_gpu0.json")))
            sub = sorted((int(k), v["name"]) for k, v in d["nodes"].items())
            fused = [n.graph_idx for n in nodes if compiler.tname(mpk, n.outputs[0]).startswith(tag)]
            assert [nm for _, nm in sub] == [n.name for n in nodes if n.graph_idx in fused], \
                f"{tag}: fused graph nodes != built layer"
            nid = dict(zip([i for i, _ in sub], fused))
            for i, nm in sub:
                merged[nid[i]] = tuple(d["nodes"][str(i)]["grid"])
            for sm_, q in enumerate(d["worker_task_queues"]):
                per_sm[sm_] += [(nid[d["all_tasks"][t]["node"]], tuple(d["all_tasks"][t]["pos"])) for t in q]
        plan = {"grids": merged, "lists": [copy.deepcopy(per_sm) for _ in range(tp)]}
        self.out = os.path.join(out_root or os.path.dirname(os.path.dirname(post.out)), f"rank{rank}", f"postmoe{self.layer}")
        os.makedirs(self.out, exist_ok=True)
        paths, self.info = compiler.compile_plan(mpk, plan, os.path.join(self.out, "schedules"), validate_grids=False)
        os.makedirs(os.path.join(self.out, "build"), exist_ok=True)
        cu = os.path.join(self.out, "build", "layer.cu")
        with open(cu, "w") as f:
            f.write(generate_code(mpk, [json.load(open(pp)) for pp in paths], False))
        decl, kinds, fill = {}, {}, {}
        owned = set()                 # (STATIC_NO_START_BARRIER) see StaticFusedLayer: the host's own two-set buffers
        for m in re.finditer(r'"buf\.\d+", "(out|tensor|exchange|scratch) ([^" ]+) (\d+) (-?\d+) (-?\d+)',
                             open(cu).read()):
            nm, nbytes, reset, by_reader = m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))
            kinds[nm] = m.group(1)
            decl[nm] = max(decl.get(nm, 0), nbytes)
            fill[nm] = max(reset, -1)
            if m.group(1) not in ("tensor", "exchange") and reset >= 0 and by_reader == 0 and nbytes:
                owned.add(nm)
        _nbar = (XLAYER or any("-DSTATIC_NO_START_BARRIER" in f
                               for f in os.environ.get("DSV41_STATIC_FLAGS", "").split())
                 or any("-DSTATIC_NO_START_BARRIER" in f for f in post.flags + sm.flags))
        host_owned = owned if _nbar else set()
        self.host_owned = host_owned
        self.w = {**{f"p.{k}": v for k, v in post.w.items()}, **{f"m.{k}": v for k, v in sm.w.items()}}
        named = {**{f"p.{k}": v for k, v in (post.bufs[0] or {}).items()},
                 **{f"m.{k}": v for k, v in (sm.bufs[0] or {}).items()}}
        for nm, ten in named.items():
            if nm not in self.w and torch.is_tensor(ten):
                self.w[nm] = ten
        nb = lambda ten: ten.numel() * ten.element_size()
        fresh = {}
        for nm, nbytes in decl.items():
            if kinds[nm] == "tensor":
                assert nm in self.w, f"postmoe L{self.layer}: missing graph tensor {nm}"
                continue
            if nm in host_owned:          # the host allocates its own two sets; a given tensor is a load-time error
                continue
            if nm in self.w and nb(self.w[nm]) == nbytes:
                continue
            fresh[nm] = _fresh_buffer(nbytes, fill.get(nm, 0), dev)
        missing = sorted(set(decl) - set(self.w) - set(fresh) - host_owned)
        assert not missing, f"postmoe L{self.layer}: missing buffers {missing}"
        self.bufs = [fresh]
        flags = ["-DSTATIC_RESET_IN_KERNEL", "-DHC_RES_LATE", "-DGEMM_ACT_PROXY_FENCE"] + os.environ.get("DSV41_STATIC_FLAGS", "").split()
        _wsf16_flag(flags)
        tpb_flag(flags, tp, self.pdl, f"the postmoe L{self.layer} build")
        for extra in post.flags + sm.flags:
            if extra not in flags and not extra.startswith("-DSTATIC_PDL_TRIGGER"):
                flags.append(extra)
        self.flags = flags
        _ex = exchange_pool.take(mpk.exchange_region_bytes())
        self.exchange_view = exchange_pool.last_view
        _given = {k: v for k, v in {**self.w, **fresh}.items() if k not in host_owned}
        _d = mpk.compile_static(paths, gpu_tensors=[_given], out_dir=os.path.join(self.out, "build"),
                                extra_flags=flags, device=dev.index, rank=rank,
                                exchange=_ex, profile=TIMING, defer=defer)
        compiler.PRODUCER_ALIAS.pop(x_out.guid, None)   # (compiled: the alias was for the compiler's dependency pass)
        if defer:
            # the nvcc is queued: load it (and arm @prime) when the chain's caller says so -- the load touches
            # CUDA and this layer's exchange slot, so it stays on the caller's thread.
            def _finalize(_handle=_d, _dev=dev):
                from mirage.mpk.static_schedule import finish_static
                self.sk = finish_static(_handle)
                torch.cuda.synchronize(_dev)
                try:
                    self.sk.rebind("@prime", 0)
                    self.primed = True
                except KeyError:
                    self.primed = False
                self.enabled = True
            self.sk, self._finalize = None, _finalize
            self.primed, self.enabled = False, False
            return
        self.sk = _d
        torch.cuda.synchronize(dev)
        try:
            self.sk.rebind("@prime", 0)
        except KeyError:
            pass
        self.enabled = True

    def _rb(self, name: str, ptr: int) -> None:
        if name in self.absent or self.binds.get(name) == ptr:
            return
        try:
            self.sk.rebind(name, ptr)
        except KeyError:
            self.absent.add(name)
            return
        self.binds[name] = ptr

    def run(self, R: torch.Tensor = None, emb: torch.Tensor = None) -> torch.Tensor:
        """wo_b_part already filled in self.w['p.wo_b_part']; bind residual R and launch."""
        if R is not None:
            assert R.is_contiguous() and R.dtype == torch.bfloat16 and R.shape[1:] == (HC, HID)
            ptr = R.data_ptr() if (R.shape[0] == T or backed(R, T)) else None
            if ptr is None:
                self.post.w["streams"].view(T, HC, HID)[:R.shape[0]].copy_(R)
                ptr = self.post.w["streams"].data_ptr()
            self._rb("p.streams", ptr)
        if emb is not None:
            self._rb("m.eg_emb", emb.data_ptr())
        _launch(self)
        self.steps += 1
        return self.sm.w["x_out"] if "x_out" in self.sm.w else self.sm.w["y"]

    def out_streams(self) -> torch.Tensor:
        w = self.sm.w
        return w["streams_eg"] if "streams_eg" in w else w["streams_out"]



class StaticHead:
    """(11-20, DSV41_HEAD=1) the LM head of a decode step as one static kernel (head_demo.py): x (the last MoE kernel's next
    input: the final norm of the streams' collapse) -> this GPU's vocab rows of head.weight (bf16 GEMM) -> every GPU's row
    gathered -> the logits [T, 129280] fp32 (SGLang's next_token_logits_buffer when it has one)."""

    def __init__(self, ckpt: str, rank: int, tp: int, dev, out_root: str, pdl: bool, exchange_pool: ExchangePool):
        assert T == 8, "DSV41_HEAD=1 (its own kernel): T = 8 only"
        head_demo = _head_demo()
        self.pdl, self.steps, self.binds = pdl, 0, {}
        self.w = head_demo.head_tensors(reader(ckpt), tp, rank, dev)
        flags = ["-DSTATIC_RESET_IN_KERNEL", f"-DSTATIC_PDL_TRIGGER={int(pdl)}"] + \
            [f for f in os.environ.get("DSV41_STATIC_FLAGS", "").split() if f.startswith("-DSTATIC_")]
        _wsf16_flag(flags)
        # Head path note: consumes the last MoE output and keeps the same ordering bound as other serving
        # builds (tpb_flag's docstring has the reasoning and the PDL refusal).
        tpb_flag(flags, tp, pdl, "the head build")
        if PROF_SHARE:
            flags.append("-DSTATIC_STAMP_REBIND")
        out = os.path.join(out_root, f"rank{rank}", "head")
        self.sk, self.bufs, self.info = head_demo.build([self.w], out, extra_flags=flags, device=dev.index, num_gpus=tp,
                                                        rank=rank, exchange_pool=exchange_pool)
        for name in ("x", "logits", "head_w"):
            self.sk.rebind(name, self.w[name].data_ptr())
            self.binds[name] = self.w[name].data_ptr()

    def _bind(self, name: str, t: torch.Tensor):
        if self.binds.get(name) != t.data_ptr():
            self.sk.rebind(name, t.data_ptr())
            self.binds[name] = t.data_ptr()

    def run(self, x: torch.Tensor, logits: torch.Tensor = None) -> torch.Tensor:
        """x [T, 5120] bf16 (read where it is); logits: [T, vocab] fp32 to write (else the head's own buffer)."""
        assert x.is_contiguous() and x.dtype == torch.bfloat16 and tuple(x.shape) == tuple(self.w["x"].shape)
        out = self.w["logits"] if logits is None else logits
        assert out.is_contiguous() and out.dtype == torch.float32 and tuple(out.shape) == tuple(self.w["logits"].shape)
        self._bind("x", x)
        self._bind("logits", out)
        _launch(self)
        self.steps += 1
        return out
