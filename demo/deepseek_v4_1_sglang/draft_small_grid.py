"""DSV41_SPEC_DRAFT_SMALL_GRID=1 (default off): the DSpark draft runs on five rows, but its six stage kernels are
built for the module T of the target verify (six rows): 12 of an attention stage 320 tasks and 8 of an MoE
stage 341 are the sixth row. With the switch e2e_decode builds the six stages from the five-row copy of
dsv41_static_layer (layer_module(5); their own build directories, *_t5). Per output the arithmetic is that of
the six-row kernels -- the per-row nodes are a task a token, the weight-tile GEMMs accumulate along K per
column, the cross-rank sums land in GPU order -- so the five draft rows come out bit-identical.

This module: the prefix-KV writers (draft_kv_writer.DraftKvWriter) stay SIX-row. A block commits up to six
accepted rows (five drafts and the bonus token) and the writers project them in one launch, so they cannot be
built from the five-row stage as they are by default. KvWriterStage is the six-row stand-in a writer is built
from instead: the stage weights, window cache and build flags (the values the six-row stage had), its own
six-row x / positions / window_loc tensors (what _draft_prefix_kv and PostVerify fill in place of the stage),
and the stage plan with the x_q node grid widened back to six rows (act_quant: grid (T, column slices); the
other grids it copies do not depend on T).
"""
import torch


def tasks_of(stage) -> int:
    """The stage kernel number of tasks: its schedule all_tasks list (None when the plan does not carry it)."""
    for holder in (stage.info, stage.info.get("plan") or {}):
        if isinstance(holder, dict) and holder.get("all_tasks"):
            return len(holder["all_tasks"])
    return None


class KvWriterStage:
    def __init__(self, stage, rows: int):
        w = {k: stage.w[k] for k in ("wkv_weight", "wkv_scales", "kv_norm_weight", "freqs_cis", "window_cache")}
        dev = w["window_cache"].device
        w["x"] = torch.zeros(rows, stage.w["x"].shape[1], dtype=torch.bfloat16, device=dev)
        w["positions"] = torch.zeros(rows, dtype=torch.int32, device=dev)
        w["window_loc"] = torch.zeros(rows, dtype=torch.int32, device=dev)
        if "window_rows" in stage.w:   # not read by the writers; PostVerify fills it on every object it is given
            w["window_rows"] = torch.zeros(rows, stage.w["window_rows"].shape[1], dtype=torch.int32, device=dev)
        # DSV41_SPEC_DRAFT_SMALL_GRID device-chain fix: PostVerifyTables (target_commit_gpu._pv_tables_kernel) requires
        # draft_rows [rows,5] and draft_history_len [rows] int32 on every object it is given and fills them (-1 / 0);
        # the prefix-KV writers do not read them.
        w["draft_rows"] = torch.zeros(rows, 5, dtype=torch.int32, device=dev)
        w["draft_history_len"] = torch.zeros(rows, dtype=torch.int32, device=dev)
        self.w = w
        self.T = int(rows)
        # the stage plan with every per-row node grid (x = the stage T: act_quant (T, column slices), kv_post (T, 1, 1),
        # ...) at `rows`; the weight-tile grids it copies do not depend on T
        plan = stage.info["plan"]
        t_stage = int(stage.T)
        grids = {}
        for k, v in plan["grids"].items():
            g = tuple(v)
            grids[k] = (int(rows),) + g[1:] if g and g[0] == t_stage else g
        self.info = dict(stage.info, plan=dict(plan, grids=grids))
        self.flags = list(stage.flags)


def compare_with_six(draft5, moe5, draft6, moe6, x5, R5, P, W, T, dev, reset, log, hist_len, mw1=None, mw2=None, anchor=None):
    """Diagnostic (DSV41_SPEC_DRAFT_SMALL_GRID_REF=1): the six-row stages eagerly on the first block draft graph inputs,
    against what the five-row stages produced for that block. The six-row stages get the five-row ring (the writers fill it),
    the draft graph x / R in their first five rows and the noise embedding row again in the sixth; the tables DraftHead
    writes, at six rows. Logs, per stage, whether rows 0..4 of the attention x_out / streams_out / staged KV, the MoE x_out /
    streams_out and the logits are bit-equal, with the largest absolute difference per row."""
    import torch
    out = {}
    n5 = x5.shape[0]
    x6 = x5.new_zeros((T,) + tuple(x5.shape[1:]))
    x6[:n5].copy_(x5)
    x6[n5:].copy_(x5[1:2].expand(T - n5, *x5.shape[1:]))
    R6 = R5.new_zeros((T,) + tuple(R5.shape[1:]))
    R6[:n5].copy_(R5)
    R6[n5:].copy_(R5[1:2].expand(T - n5, *R5.shape[1:]))
    pos6 = torch.arange(int(P) + 1, int(P) + 1 + T, dtype=torch.int32, device=dev)
    one_history = ((int(P) - torch.arange(W, device=dev)) % W).to(torch.int32)
    drows = torch.arange(W, W + 5, dtype=torch.int32, device=dev).expand(T, -1)
    rowb = draft5[0].w["window_cache"].shape[-1]
    # the ring the five-row stage read (the writers filled it): which rows hold bytes, and the stage inputs sizes
    for st, a5 in enumerate(draft5):
        ring = a5.w["window_cache"].view(-1, rowb)[:W]
        nz = (ring != 0).any(dim=1).nonzero().flatten().tolist()
        log("[small-grid-ref] stage %d ring: %d of %d rows nonzero, rows %s%s; x rows absmean %s, R absmean %.4g" % (
            st, len(nz), W, nz[:8], " ..." if len(nz) > 8 else "",
            ["%.4g" % float(v) for v in x5.float().abs().mean(dim=1).tolist()], float(R5.float().abs().mean())))

    def cmp(st, name, t5, t6):
        v5 = t5.reshape(t5.shape[0], -1).float()
        v6 = t6.reshape(t6.shape[0], -1)[:v5.shape[0]].float()
        eq = [bool(torch.equal(v5[i], v6[i])) for i in range(v5.shape[0])]
        out[(st, name)] = eq
        log("[small-grid-ref] stage %d %s: rows 0..4 equal %s, max abs diff %s" % (
            st, name, eq, ["%.3g" % float((v5[i] - v6[i]).abs().max()) for i in range(v5.shape[0])]))

    for st in range(3):
        a6, a5 = draft6[st], draft5[st]
        a6.w["positions"].copy_(pos6)
        a6.w["window_loc"].copy_(torch.arange(W, W + T, dtype=torch.int32, device=dev))
        a6.w["window_rows"][:T].copy_(one_history.view(1, W))
        a6.w["draft_rows"].copy_(drows)
        a6.w["draft_history_len"].fill_(hist_len)
        a6.w["window_cache"].view(-1, rowb)[:W].copy_(a5.w["window_cache"].view(-1, rowb)[:W])
        a6.tables_shared = True
        reset(a6)
        a6.run(x6, pos6, R6)
        torch.cuda.synchronize(dev)
        kv5 = a5.w["window_cache"].view(-1, rowb)
        kv6 = a6.w["window_cache"].view(-1, rowb)
        cmp(st, "attn.x_out", a5.w["x_out"], a6.w["x_out"])
        cmp(st, "attn.streams_out", a5.w["streams_out"], a6.w["streams_out"])
        cmp(st, "attn.KV(staged rows W..W+4)", kv5[W:W + 5], kv6[W:W + 5])
        m6, m5 = moe6[st], moe5[st]
        reset(m6)
        m6.run(a6.w["x_out"], a6.w["streams_out"].view(a6.T, 4, 5120))
        torch.cuda.synchronize(dev)
        cmp(st, "moe.x_out", m5.w["x_out"], m6.w["x_out"])
        cmp(st, "moe.streams_out", m5.w["streams_out"], m6.w["streams_out"])
        if "logits" in m5.w and mw1 is not None:
            cmp(st, "moe.logits", m5.w["logits"], m6.w["logits"])
            for tag, lg in (("five-row", m5.w["logits"]), ("six-row", m6.w["logits"])):
                prev = torch.tensor([int(anchor)], dtype=torch.long, device=dev)
                dt = []
                for j in range(lg.shape[0]):
                    v = torch.argmax(lg[j].float() + torch.mv(mw2, mw1.index_select(0, prev).squeeze(0)))
                    dt.append(int(v))
                    prev = v[None]
                log("[small-grid-ref] stage %d %s logits would propose %s for this block" % (st, tag, dt))
    return out
