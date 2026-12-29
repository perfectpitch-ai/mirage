"""Verify-layer schedule placement rebalancer (from agents/verify-scheduling/patch/rebalance_schedule.py).
Bit-exact; placement only. Uses compiler.concurrent_groups for SM-distinct constraints."""
import collections

BW_US = 19.2e3
PRELOAD_CAP = 4 * 32768
LAT = {"act_quant": 2.5, "q_norm": 3.0, "kv_post": 3.0, "sum_store": 2.5,
       "hc_coef": 4.0, "hc_post_combine": 12.88, "topk_route": 8.0,
       "indexer_topk": 40.43, "indexer_score": 20.0, "compressor": 3.0,
       "ckv_post": 3.0, "index_k_post": 2.0, "indexer_q": 2.5,
       "sparse_attn": 18.46, "allreduce_send": 2.0, "gather_f32": 2.0,
       "engram_gate": 8.0, "gemm_tile": 2.0, "gemm_fp8_tile": 2.5,
       "swiglu_moe_experts": 166.8, "dry_fixed": 6.89}


def _task_bytes(node):
    nm, grid, p = node["name"], node["grid"], node["params"]
    x, y, z = grid
    if nm == "gemm_fp8_tile":
        return p[2] * p[1] / float(x * y) * 1.03
    if nm == "gemm_tile":
        return p[2] * p[1] / float(x * y) * 2.03
    return 0.0


def _cost_prepost(node):
    nm = node["name"]
    b = _task_bytes(node)
    c = LAT.get(nm, 5.0) + b / BW_US
    if nm == "indexer_score":
        c = LAT["indexer_score"] * (node["params"][2] / float(node["grid"][1])) / 1024.0
    elif nm == "indexer_topk":
        y = node["grid"][1]
        c = LAT["indexer_topk"] * (node["params"][0] / 14336.0) * (1.0 if y == 1 else 0.65)
    if nm == "gemm_fp8_tile" and b > 0:
        pre = min(b, PRELOAD_CAP) / BW_US
        return pre, c - pre
    return 0.0, c


def _simulate_finish(tasks, lists, pre, post, partial=()):
    N = len(tasks)
    keep = set(range(N)) - set(partial)
    preds = [set(tasks[i]["deps"]) for i in range(N)]
    for q in lists:
        for k in range(1, len(q)):
            preds[q[k]].add(q[k - 1])
    indeg = {i: len(preds[i]) for i in keep}
    succ = collections.defaultdict(list)
    for i in keep:
        for p in preds[i]:
            succ[p].append(i)
    dq = collections.deque([i for i in keep if indeg[i] == 0])
    order = []
    while dq:
        i = dq.popleft()
        order.append(i)
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                dq.append(s)
    if len(order) != len(keep):
        raise ValueError("base lists have a cycle")
    sm_prev = {}
    for q in lists:
        for k in range(1, len(q)):
            sm_prev[q[k]] = q[k - 1]
    fin = [0.0] * N
    for i in order:
        reach = fin[sm_prev[i]] if i in sm_prev else 0.0
        ready = max([fin[p] for p in tasks[i]["deps"]], default=0.0)
        fin[i] = max(reach + pre[i], ready) + post[i]
    return fin


def _check_deadlock_free(tasks, queues, groups=()):
    n = len(tasks)
    rep = list(range(n))
    for g in groups:
        for t in g:
            rep[t] = g[0]
    seen = [0] * n
    for q in queues:
        for t in q:
            seen[t] += 1
    assert all(c == 1 for c in seen), "task not in exactly one SM list"
    edges = [(d, t) for t in range(n) for d in tasks[t]["deps"]]
    edges += [(q[i - 1], q[i]) for q in queues for i in range(1, len(q))]
    edges = {(rep[a], rep[b]) for a, b in edges if rep[a] != rep[b]}
    succ = collections.defaultdict(list)
    wait = {rep[i]: 0 for i in range(n)}
    for a, b in edges:
        succ[a].append(b)
        wait[b] += 1
    ready = [v for v in range(n) if rep[v] == v and wait[v] == 0]
    done = 0
    while ready:
        v = ready.pop()
        done += 1
        for s in succ[v]:
            wait[s] -= 1
            if wait[s] == 0:
                ready.append(s)
    nv = len({rep[i] for i in range(n)})
    if done != nv:
        raise ValueError("schedule deadlocks")


def rebalance_after(tasks, nodes, lists, num_sms, groups):
    if any(getattr(n, "name", "") == "swiglu_moe_experts" for n in nodes):
        return lists
    if not any(getattr(n, "name", "") == "sparse_attn" for n in nodes):
        return lists
    d = {
        "all_tasks": [{"node": t.node, "pos": list(t.pos), "deps": list(t.deps)} for t in tasks],
        "nodes": {str(n.graph_idx): {"name": n.name, "grid": list(n.grid), "params": list(n.params)}
                  for n in nodes},
        "worker_task_queues": [list(q) for q in lists],
    }
    tasks_d = d["all_tasks"]
    nodes_d = {int(k): v for k, v in d["nodes"].items()}
    pre = []
    post = []
    for t in tasks_d:
        a, b = _cost_prepost(nodes_d[t["node"]])
        pre.append(a)
        post.append(b)
    sa = next(k for k, v in nodes_d.items() if v["name"] == "sparse_attn")
    keep_names = ("hc_mix", "hc_coef")
    node_of = {i: t["node"] for i, t in enumerate(tasks_d)}
    desc, changed = {sa}, True
    while changed:
        changed = False
        for i, t in enumerate(tasks_d):
            if t["node"] in desc or nodes_d[t["node"]]["name"] in keep_names:
                continue
            if any(node_of[p] in desc for p in t["deps"]):
                desc.add(t["node"])
                changed = True
    after_nodes = desc - {sa}
    after = [i for i, t in enumerate(tasks_d) if t["node"] in after_nodes]
    aset = set(after)
    base = [[i for i in q if i not in aset] for q in lists]
    fin = _simulate_finish(tasks_d, base, pre, post, partial=aset)
    smwork = [fin[q[-1]] if q else 0.0 for q in base]
    out = [list(q) for q in base]
    task_groups = [[] for _ in tasks_d]
    for gi, g in enumerate(groups):
        for i in g:
            if 0 <= i < len(task_groups):
                task_groups[i].append(gi)
    group_used = [set() for _ in groups]
    for i in sorted(after, key=lambda i: (tasks_d[i]["node"], tuple(tasks_d[i]["pos"]))):
        t = tasks_d[i]
        ready = max([fin[p] for p in t["deps"]], default=0.0)
        best = None
        for sm in range(len(out)):
            if any(sm in group_used[gi] for gi in task_groups[i]):
                continue
            est = max(smwork[sm] + pre[i], ready) + post[i]
            if best is None or est < best[0] - 1e-9 or (abs(est - best[0]) < 1e-9 and smwork[sm] < best[2]):
                best = (est, sm, smwork[sm])
        if best is None:
            return lists
        est, sm, reach = best
        for gi in task_groups[i]:
            group_used[gi].add(sm)
        out[sm].append(i)
        fin[i] = est
        smwork[sm] = est
    _check_deadlock_free(tasks_d, out, groups)
    return out


# ---------------------------------------------------------------------------
# (vfy-attn-index17) Targeted scheduling passes for the indexer attention
# layers.  Placement/order only: the same tasks, the same SM sets, the same
# arithmetic and counters; every pass is env-gated default-off in compiler.py
# and falls back to the original lists if the compiler's deadlock check would
# fail.  Both passes are motivated by the opt159/opt140 schedules where the
# indexer_score chunks of a token wait behind unrelated prelude GEMMs on their
# SM (main wq_b), and where the compressor-weight GEMM (cmp_part) / weights_proj
# GEMM sit behind wq_a/AQ on the SMs the round-robin fills while the SMs that
# own the sparse_attn tasks spin idle from t=0 until their score task's inputs
# are ready.

def _task_deadlock_free(tasks, lists, groups):
    """Kahn cycle check over Task objects (deps) + SM list order, concurrent groups collapsed."""
    n = len(tasks)
    rep = list(range(n))
    for g in groups:
        for t in g:
            rep[t] = g[0]
    edges = set()
    for t in tasks:
        for d in t.deps:
            a, b = rep[d], rep[t.id]
            if a != b:
                edges.add((a, b))
    for q in lists:
        for k in range(1, len(q)):
            a, b = rep[q[k - 1]], rep[q[k]]
            if a != b:
                edges.add((a, b))
    succ = collections.defaultdict(list)
    indeg = collections.Counter()
    verts = set(rep)
    for a, b in edges:
        succ[a].append(b)
        indeg[b] += 1
    dq = collections.deque([v for v in verts if indeg[v] == 0])
    done = 0
    while dq:
        v = dq.popleft()
        done += 1
        for s in succ[v]:
            indeg[s] -= 1
            if indeg[s] == 0:
                dq.append(s)
    return done == len(verts)


def _prelude_nodes(nodes):
    """Indexer-layer prelude GEMM nodes by name/params (attention graph shapes at T=6 TP8):
    cmp_part: gemm_tile {0, 5120, 1024 or 512, 0}; weights_proj: gemm_tile {0, 5120, 128, 0};
    main attention wq_b: gemm_fp8_tile {0, 1280, 4096, 1, 1} (weights_after slot set)."""
    cmp_nodes, wp_nodes, qb_nodes = set(), set(), set()
    for n in nodes:
        p = [int(x) for x in (n.params or [])]
        if n.name == "gemm_tile" and len(p) >= 4 and p[0] == 0 and p[1] == 5120 and p[3] == 0:
            if p[2] in (512, 1024):
                cmp_nodes.add(n.graph_idx)
            elif p[2] == 128:
                wp_nodes.add(n.graph_idx)
        elif (n.name == "gemm_fp8_tile" and len(p) >= 5 and p[0] == 0 and p[1] == 1280
              and p[2] == 4096 and p[4] == 1):
            qb_nodes.add(n.graph_idx)
    return cmp_nodes, wp_nodes, qb_nodes


def extract_prelude(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_PRELUDE_EXTRACT=1) Move delayed cmp_part GEMM tiles and every
    weights_proj tile to the head of the SMs that hold sparse_attn tasks (sparse-only SMs
    first).  The score task keeps its place behind the moved task: its k/q wait is later
    than any moved tile's duration, so the cp.async staging stays hidden and the busy
    non-sparse SMs are relieved of unrelated serialized prelude work."""
    by_idx = {n.graph_idx: n for n in nodes}
    if not any(n.name == "indexer_score" for n in nodes):
        return lists
    cmp_nodes, wp_nodes, _ = _prelude_nodes(nodes)
    if not cmp_nodes and not wp_nodes:
        return lists

    def nm_of(i):
        return by_idx[tasks[i].node].name

    sparse_sms = [sm for sm, q in enumerate(lists)
                  if any(nm_of(t) == "sparse_attn" for t in q)]
    if not sparse_sms:
        return lists
    score_sms = {sm for sm, q in enumerate(lists)
                 if any(nm_of(t) == "indexer_score" for t in q)}
    targets = ([sm for sm in sparse_sms if sm not in score_sms]
               + [sm for sm in sparse_sms if sm in score_sms])
    moved = []
    for sm, q in enumerate(lists):
        for j, t in enumerate(q):
            nd = tasks[t].node
            if nd in cmp_nodes:
                # keep a cmp tile that only waits the 0.5 us act_quant; move the ones
                # serialized behind wq_a / other prelude GEMMs
                if j > 0 and nm_of(q[j - 1]) != "act_quant":
                    moved.append(t)
            elif nd in wp_nodes:
                moved.append(t)
    moved = sorted(set(moved))
    moved = moved[:len(targets)]
    if not moved:
        return lists
    mset = set(moved)
    out = [[t for t in q if t not in mset] for q in lists]
    for idx, t in enumerate(moved):
        out[targets[idx]].insert(0, t)
    if not _task_deadlock_free(tasks, out, groups):
        print(f"[plan] prelude extract skipped (deadlock check) for {len(moved)} tasks", flush=True)
        return lists
    return out


def score_before_wqb(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_SCORE_BEFORE_WQB=1) On every SM list that holds an indexer_score
    task and a later-priority main wq_b gemm tile before it, move that tile just after the
    score task (q_b is not an ancestor of indexer_score: score uses iq_part/indexer_q, not
    wq_b_part).  Same tasks, same SM, same arithmetic; the q_b output is still consumed by
    sparse_attn which starts only after the top-k, well after q_b completes."""
    by_idx = {n.graph_idx: n for n in nodes}
    if not any(n.name == "indexer_score" for n in nodes):
        return lists
    _, _, qb_nodes = _prelude_nodes(nodes)
    if not qb_nodes:
        return lists
    score_ids = {t.id for t in tasks if by_idx[t.node].name == "indexer_score"}
    qb_ids = {t.id for t in tasks if t.node in qb_nodes}
    if not score_ids or not qb_ids:
        return lists
    anc_cache = {}

    def ancestors(i):
        r = anc_cache.get(i)
        if r is None:
            r = set()
            st = [i]
            while st:
                x = st.pop()
                for d in tasks[x].deps:
                    if d not in r:
                        r.add(d)
                        st.append(d)
            anc_cache[i] = r
        return r

    out = []
    moved_n = 0
    for q in lists:
        q = list(q)
        changed = True
        while changed:
            changed = False
            for s in [t for t in q if t in score_ids]:
                p = q.index(s)
                a = ancestors(s)
                mv = [t for t in q[:p] if t in qb_ids and t not in a]
                if mv:
                    ms = set(mv)
                    q = [t for t in q if t not in ms]
                    p2 = q.index(s)
                    q[p2 + 1:p2 + 1] = mv
                    moved_n += len(mv)
                    changed = True
                    break
        out.append(q)
    if not moved_n:
        return lists
    if not _task_deadlock_free(tasks, out, groups):
        print(f"[plan] score_before_wqb skipped (deadlock check) for {moved_n} tasks", flush=True)
        return lists
    return out


# ---------------------------------------------------------------------------
# (attn-bw-algo25) Indexer-chain straggler hoist, env DSV41_STATIC_PLAN_INDEXER_HOIST=1.
#
# Generalizes r23-indexer-topk23's iq_before_index_k_post (DSV41_STATIC_PLAN_IQ_BEFORE_IKP,
# which swaps only (index_k_post, indexer_q) on the r2 layers).  On the full layers
# (full_r2 L2/L8/L14, full_r1 L20) a few indexer_q tasks sit in an SM list behind an
# unrelated node whose inputs arrive later than theirs -- index_k_post on SMs 99/100 of
# the r2 layers, ckv_post on SMs 74..78 of L20.  A token's indexer_score waits for all 8
# of its indexer_q splits and indexer_topk waits for all 19 score chunks of its token,
# so one such late task delays that token's topk and all 10 of its sparse_attn tasks;
# wo_a waits for every token, so the layer's tail moves with it.  The indexer task is
# not dependent on the node in front of it; the dependency counter it waits on is already
# satisfied.
#
# Pass: bubble an indexer_q / indexer_score / indexer_topk task one place earlier in
# its SM list when neither it nor the task it crosses is an ancestor of the other in
# the dependency graph, the move does not increase the modelled makespan, and it
# truly starts the moved task earlier.  The model is the fitted cost in _hoist_cost
# under the passes' own _simulate_finish.  Placement/order only: same tasks, same SM
# sets, same arithmetic, same counters; every accepted move is checked with
# _task_deadlock_free and the pass returns the original lists if any check fails.
HOIST_NAMES = ("indexer_q", "indexer_score", "indexer_topk")
# Node costs (us) for the hoist pass's acceptance model: the vrf-sched schedule
# model fitted to the H100 build and recalibrated to the opt263 measured spans
# (reuse 51.7 us, full_r2 ~87, full_r1 96.8, reindex 90.0) with indexer_q at its
# current split cost (2.5 us).  Not shared with the other passes' LAT below.
_HOIST_LAT = {
    "act_quant": 0.0794, "q_norm": 0.8845, "kv_post": 1.2895, "sum_store": 2.7727,
    "hc_coef": 2.5117, "hc_post_combine": 7.9505, "topk_route": 8.0,
    "indexer_topk": 18.341, "indexer_score": 7.5356, "compressor": 12.793,
    "ckv_post": 5.681, "index_k_post": 1.879, "indexer_q": 2.5,
    "sparse_attn": 14.643, "allreduce_send": 0.5894, "gather_f32": 2.0,
    "engram_gate": 8.0, "gemm_tile": 5.1479, "gemm_fp8_tile": 4.1354,
    "swiglu_moe_experts": 166.8, "dry_fixed": 6.89,
}
_HOIST_BW = 3.7501426929293333e-05
_HOIST_CAPB = 4 * 32768


def _hoist_cost(node):
    nm, grid, p = node["name"], node["grid"], node["params"]
    x, y, z = grid
    b = 0.0
    if nm == "gemm_fp8_tile":
        b = p[2] * p[1] / float(x * y) * 1.03
    elif nm == "gemm_tile":
        b = p[2] * p[1] / float(x * y) * 2.03
    if b > 0:
        pre = min(b, _HOIST_CAPB) * _HOIST_BW
        return pre, _HOIST_LAT[nm] + b * _HOIST_BW - pre
    if nm == "indexer_score":
        return 0.0, _HOIST_LAT["indexer_score"] * (p[2] / float(y)) / 1024.0
    if nm == "indexer_topk":
        csrc = p[3] if len(p) > 3 else 0
        if csrc:
            return 0.0, 20.0
        return 0.0, 22.0 if p[0] >= 20000 else 11.0
    if nm == "sparse_attn":
        return 0.0, _HOIST_LAT["sparse_attn"]
    return 0.0, _HOIST_LAT.get(nm, 5.0)


def indexer_hoist(tasks, nodes, lists, num_sms, groups):
    by_idx = {n.graph_idx: n for n in nodes}
    if not any(getattr(n, "name", "") == "indexer_score" for n in nodes):
        return lists
    if len(tasks) > 1500:   # MoE and other large layers are not indexer layers
        return lists
    d_tasks = [{"node": t.node, "pos": list(t.pos), "deps": list(t.deps)} for t in tasks]
    nodes_d = {n.graph_idx: {"name": n.name, "grid": list(n.grid), "params": list(n.params)} for n in nodes}
    names = [nodes_d[t["node"]]["name"] for t in d_tasks]
    hoist = {i for i, nm in enumerate(names) if nm in HOIST_NAMES}
    if not hoist:
        return lists
    pre, post = [], []
    for t in d_tasks:
        a, b = _hoist_cost(nodes_d[t["node"]])
        pre.append(a)
        post.append(b)
    out = [list(q) for q in lists]

    anc = {}

    def anc_of(i):
        r = anc.get(i)
        if r is None:
            r = set()
            st = list(d_tasks[i]["deps"])
            while st:
                x = st.pop()
                if x not in r:
                    r.add(x)
                    st.extend(d_tasks[x]["deps"])
            anc[i] = r
        return r

    for i in range(len(d_tasks)):
        anc_of(i)
    desc = {i: set() for i in range(len(d_tasks))}
    for i, a in anc.items():
        for x in a:
            desc[x].add(i)
    try:
        fin = _simulate_finish(d_tasks, out, pre, post)
    except ValueError:
        return lists
    makespan = max(fin) if fin else 0.0
    moved = 0
    for _round in range(8):
        any_m = False
        for q in out:
            for t in [x for x in list(q) if x in hoist]:
                while True:
                    idx = q.index(t)
                    if idx == 0:
                        break
                    u = q[idx - 1]
                    if u in anc[t] or t in anc[u] or u in desc[t] or t in desc[u]:
                        break
                    q[idx - 1], q[idx] = t, u
                    try:
                        nfin = _simulate_finish(d_tasks, out, pre, post)
                        nmk = max(nfin) if nfin else 0.0
                        nstart = nfin[t] - post[t]
                        ostart = fin[t] - post[t]
                        ok = (nmk <= makespan + 1e-6 and nstart < ostart - 0.05
                              and _task_deadlock_free(tasks, out, groups))
                    except ValueError:
                        ok = False
                    if ok:
                        fin, makespan = nfin, nmk
                        moved += 1
                        any_m = True
                    else:
                        q[idx - 1], q[idx] = u, t
                        break
        if not any_m:
            break
    if not moved:
        return lists
    print(f"[plan] indexer_hoist: {moved} adjacent moves", flush=True)
    return out


# ---------------------------------------------------------------------------
# (indexer-latency-next) Full-layer indexer prelude hoist, env
# DSV41_STATIC_PLAN_PRELUDE_HOIST=1.
#
# On the four full indexer layers (full_r2 L2/L8/L14, full_r1 L20) the
# indexer_score chunks are gated by the serial prelude
#     cmp_part GEMM (64/32 tasks) -> compressor (6) -> wk (1) ->
#     ckv_post (6) / index_k_post (6)
# where compressor sits at slot 1 behind wq_a (ends ~11 us, so the compressor
# starts 11.1 and the chain runs to 24.8 us on L2; timing444) and index_k_post
# sits at slot 1/2 behind wq_a or indexer_q; ckv_post sits behind indexer_q
# (slot 3, ends ~22 us) on L20.  The score chunks queued behind those tasks
# (SM74..86 / 89..100, slots 2-4) start ~25 us and finish 33-42 us, so the
# token's top-k, sparse_attn and the whole after-chain follow serially.
#
# Pass (placement/order only; same tasks, same SM sets, same arithmetic and
# counters): move compressor / ckv_post / index_k_post to slot 1 of SM lists
# whose slot 0 is a prefilling cmp_part gemm_tile (safe PDL prefill) and whose
# slot 1 is
#   - sparse_attn (first choice: sparse only waits top-k / wq_b at ~42 us, so
#     a prelude task in front of it is free), then
#   - indexer_score, but only for compressor / ckv_post, whose modelled end
#     (~12-20 us) leaves the score task in front of it enough time to stage
#     before its q-ready (~21.8 us).  index_k_post (waits wk, ends ~21 us)
#     only ever takes a sparse-behind slot.
# Slot 0 (the PDL dispatch order and the prefill set) and every wq_b position
# are untouched.  Deadlock-checked with _task_deadlock_free; returns the
# original lists if the check fails.
PRELUDE_HOIST_NAMES = ("index_k_post", "ckv_post", "compressor")
PRELUDE_HOIST_SCORE_SAFE = ("compressor", "ckv_post")


def prelude_hoist(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_PRELUDE_HOIST=1) See the block comment above."""
    by_idx = {n.graph_idx: n for n in nodes}
    if not any(getattr(n, "name", "") == "indexer_score" for n in nodes):
        return lists
    if len(tasks) > 1500:   # MoE and other large layers are not indexer layers
        return lists
    cmp_nodes, _, _ = _prelude_nodes(nodes)
    order = {nm: i for i, nm in enumerate(PRELUDE_HOIST_NAMES)}
    late = [t.id for t in tasks if by_idx[t.node].name in order]
    if not cmp_nodes or not late:
        return lists

    def nm(i):
        return by_idx[tasks[i].node].name

    late_set = set(late)
    sparse_t, score_t = [], []
    for sm, q in enumerate(lists):
        if len(q) < 2 or tasks[q[0]].node not in cmp_nodes:
            continue
        if q[0] in late_set:
            continue
        n1 = nm(q[1])
        if n1 == "sparse_attn" and q[1] not in late_set:
            sparse_t.append(sm)
        elif n1 == "indexer_score" and q[1] not in late_set:
            score_t.append(sm)
    moved = []
    si = 0
    for t in sorted(late, key=lambda i: (order[nm(i)], tuple(tasks[i].pos), i)):
        if si < len(sparse_t):
            moved.append((t, sparse_t[si]))
            si += 1
        elif nm(t) in PRELUDE_HOIST_SCORE_SAFE and score_t:
            moved.append((t, score_t.pop(0)))
    if not moved:
        return lists
    mset = {t for t, _ in moved}
    out = [[t for t in q if t not in mset] for q in lists]
    for t, sm in moved:
        out[sm].insert(1, t)
    if not _task_deadlock_free(tasks, out, groups):
        print(f"[plan] prelude hoist skipped (deadlock check) for {len(moved)} tasks", flush=True)
        return lists
    n_sp = sum(1 for _, sm in moved if sm in set(sparse_t))
    print(f"[plan] prelude hoist: {len(moved)} tasks ({n_sp} behind sparse_attn, "
          f"{len(moved) - n_sp} behind indexer_score)", flush=True)
    return out


# ---------------------------------------------------------------------------
# (moe-schedule-next) Shared-down (`sd`) stack on the shared-expert chain SMs,
# env DSV41_STATIC_PLAN_MOE_SD_STACK=1.
#
# On every verify MoE layer (the 38 standard layers and engram L0/L13; same
# placement before pdl_order_schedules) the 40 `sd` tasks (gemm_fp8_tile grid
# (40,1,1) params [0,512,5120,1], the shared expert down projection) sit at
# slot 0 of SM lists 91..130 immediately in front of their swiglu task:
#     [sd, swiglu]
# `sd` waits for all 6 `hs_q` tasks, which wait for all 25 `sgu` tasks and end
# ~10.5-11.6 us (timing444 L3/L2/L24/L0/L13), so those 40 swiglu tasks start
# ~13.5-15.2 us while the 25 `sgu` SMs start ~6.4 us and the 6 `hs_q` SMs
# ~10.9 us.  The routed expert stage (132 swiglu tasks, one per SM) is
# ticket/HBM bound, so the measured late-vs-early swiglu end difference is
# ~0 (-1.16..+0.20 us across the five timing444 layers); this pass moves every
# sd task off its slot-0 SM onto an SM already delayed by the shared-expert
# chain (`sgu` or `hs_q` list), inserting it just before that list's swiglu
# task (ordered by pos):
#     [sd, swiglu]          -> [swiglu]                  (40 freed SMs)
#     [sgu, swiglu(,eng)]   -> [sgu, sd, swiglu(,eng)]   (25 SMs)
#     [hs_q, swiglu, sum]   -> [hs_q, sd, swiglu, sum]   (6 SMs)
# 40 sd tasks over 31 target lists: round-robin over sorted sgu SM indices then
# sorted hs_q SM indices (9 sgu lists receive a second sd).
#
# Placement/order only: same tasks, same SM sets, same arithmetic/counters.
# Invariants preserved:
#   * PDL dispatch order: every transformed list keeps its first-node class
#     (`sgu`/`sd` gemm_fp8_tile = _pdl_first_rank 0, swiglu = 0, `hs_q`
#     act_quant len(params)!=1 = 1), and swiglu tasks stay in their own SM list,
#     so static_schedule.pdl_order_schedules produces the exact same list
#     permutation and swiglu pos[0]=new_sm updates as without the pass;
#   * one_task_per_sm: each swiglu task x remains in SM x's list with pos[0]=x;
#   * concurrent groups stay on distinct SMs; exact task multiset; max list
#     length stays <= 5 (the 5-task lists are untouched);
#   * _task_deadlock_free passes; on any structural guard failure (other planner
#     flags / shapes changed) the pass prints a skip line and returns the
#     original lists; non-MoE layers (no swiglu_moe_experts) are a silent no-op.
#
# Caveat (why the experiment): the moved sd tasks leave slot 0, so their
# gemm_fp8_tile PDL weight prefill (pdl_prewait_safe) no longer runs during the
# previous attention kernel's tail; the A/B tests whether the freed swiglu
# capacity outweighs that prefill loss (honest model range -27..+15 us/block,
# see NOTES.md section 3).
# ---------------------------------------------------------------------------
MOE_SD_STACK_ENV = "DSV41_STATIC_PLAN_MOE_SD_STACK"


def moe_sd_stack(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_MOE_SD_STACK=1) See the block comment above."""
    sw_nodes = [n for n in nodes if getattr(n, "name", "") == "swiglu_moe_experts"]
    if not sw_nodes:
        return lists          # attention / draft / head layer: silent no-op

    def grid(n):
        try:
            return tuple(int(x) for x in (n.grid or []))
        except (TypeError, ValueError):
            return ()

    def par(n, k=8):
        try:
            return [int(x) for x in (n.params or [])[:k]]
        except (TypeError, ValueError):
            return []

    def pick(name, g, pfx, plen=None):
        out = [n for n in nodes if getattr(n, "name", "") == name and grid(n) == g]
        out = [n for n in out if (plen is None or len(getattr(n, "params", None) or []) == plen)
               and par(n, len(pfx)) == pfx]
        return out

    sgu_nodes = pick("gemm_fp8_tile", (5, 5, 1), [0, 5120, 640, 1])
    sd_nodes = pick("gemm_fp8_tile", (40, 1, 1), [0, 512, 5120, 1])
    hsq_nodes = pick("act_quant", (6, 1, 1), [512, 320], plen=3)
    if (len(sw_nodes) != 1 or len(sgu_nodes) != 1 or len(sd_nodes) != 1
            or len(hsq_nodes) != 1 or grid(sw_nodes[0]) != (num_sms, 1, 1)):
        print("[plan] moe sd stack skipped (unexpected MoE graph shape)", flush=True)
        return lists
    sw_n, sgu_n, sd_n, hsq_n = sw_nodes[0], sgu_nodes[0], sd_nodes[0], hsq_nodes[0]

    def tids_of(n):
        return [t.id for t in tasks if t.node == n.graph_idx]

    sd_t, sgu_t, hsq_t, sw_t = (tids_of(sd_n), tids_of(sgu_n), tids_of(hsq_n), tids_of(sw_n))
    if len(sd_t) != 40 or len(sgu_t) != 25 or len(hsq_t) != 6 or len(sw_t) != num_sms:
        print("[plan] moe sd stack skipped (unexpected task counts)", flush=True)
        return lists

    sm_of, slot_of = {}, {}
    for sm, q in enumerate(lists):
        for k, t in enumerate(q):
            if t in sm_of:
                print("[plan] moe sd stack skipped (task listed twice)", flush=True)
                return lists
            sm_of[t] = sm
            slot_of[t] = k
    if len(sm_of) != len(tasks):
        print("[plan] moe sd stack skipped (task missing from lists)", flush=True)
        return lists
    sw_set = set(sw_t)
    for t in sw_t:
        sm = sm_of[t]
        if tasks[t].pos[0] != sm or sum(1 for x in lists[sm] if x in sw_set) != 1:
            print("[plan] moe sd stack skipped (swiglu one_task_per_sm layout)", flush=True)
            return lists

    def first_sms(tids, node):
        sms = []
        for t in tids:
            sm = sm_of[t]
            if slot_of[t] != 0 or tasks[lists[sm][0]].node != node.graph_idx:
                return None
            sms.append(sm)
        return sms if len(set(sms)) == len(tids) else None

    sd_sms, sgu_sms, hsq_sms = first_sms(sd_t, sd_n), first_sms(sgu_t, sgu_n), first_sms(hsq_t, hsq_n)
    if sd_sms is None or sgu_sms is None or hsq_sms is None:
        print("[plan] moe sd stack skipped (expected slot-0 sgu/sd/hs_q lists)", flush=True)
        return lists
    sd_set = set(sd_t)
    for t in sd_t:
        q = lists[sm_of[t]]
        if len(q) != 2 or q[0] != t or tasks[q[1]].node != sw_n.graph_idx:
            print("[plan] moe sd stack skipped (sd list is not [sd, swiglu])", flush=True)
            return lists
    targets = sorted(sgu_sms) + sorted(hsq_sms)
    if len(set(targets)) != 31 or (set(targets) & set(sd_sms)):
        print("[plan] moe sd stack skipped (unexpected target SM sets)", flush=True)
        return lists
    for sm in targets:
        q = lists[sm]
        if sum(1 for x in q if x in sw_set) != 1 or any(x in sd_set for x in q):
            print("[plan] moe sd stack skipped (target list layout)", flush=True)
            return lists

    # keep every runtime concurrent group on distinct SMs
    grp_of = collections.defaultdict(set)
    for gi, g in enumerate(groups):
        for t in g:
            grp_of[t].add(gi)
    used_groups = {}
    for sm, q in enumerate(lists):
        s = set()
        for t in q:
            s |= grp_of.get(t, set())
        used_groups[sm] = s
    assign = collections.defaultdict(list)
    for k, t in enumerate(sorted(sd_t, key=lambda i: (tuple(tasks[i].pos), i))):
        sm = targets[k % len(targets)]
        gt = grp_of.get(t, set())
        if gt & used_groups[sm]:
            print("[plan] moe sd stack skipped (concurrent group would share an SM)", flush=True)
            return lists
        used_groups[sm] |= gt
        assign[sm].append(t)

    out = [[t for t in q if t not in sd_set] for q in lists]
    for sm, ts in assign.items():
        q = out[sm]
        idx = next(i for i, t in enumerate(q) if t in sw_set)
        q[idx:idx] = sorted(ts, key=lambda i: (tuple(tasks[i].pos), i))

    cnt = collections.Counter(t for q in out for t in q)
    if any(cnt[i] != 1 for i in range(len(tasks))):
        print("[plan] moe sd stack skipped (task multiset changed)", flush=True)
        return lists
    out_sm = {}
    for sm, q in enumerate(out):
        for t in q:
            if t in out_sm:
                print("[plan] moe sd stack skipped (task listed twice after move)", flush=True)
                return lists
            out_sm[t] = sm
            if t in sw_set and tasks[t].pos[0] != sm:
                print("[plan] moe sd stack skipped (swiglu SM invariant)", flush=True)
                return lists
    for g in groups:
        gs = [t for t in g if t in out_sm]
        if len({out_sm[t] for t in gs}) != len(gs):
            print("[plan] moe sd stack skipped (concurrent group would share an SM)", flush=True)
            return lists
    if not _task_deadlock_free(tasks, out, groups):
        print("[plan] moe sd stack skipped (deadlock check)", flush=True)
        return lists
    print(f"[plan] moe sd stack: {len(sd_t)} sd tasks -> {len(targets)} sgu/hs_q lists "
          f"({len(sd_t) - len(targets)} doubled)", flush=True)
    return out

# ---------------------------------------------------------------------------
# (draft-schedule-next) Draft MoE T=5 shared-down (`sd`) stack, env
# DSV41_STATIC_PLAN_DRAFT_STACK=1.
#
# The six-stage DSpark draft chain builds its MoE stages (moe0/moe1/moe2) from
# the T=5 module copy.  Their graph is a verify MoE layer with T=5 row grids
# (act_quant x_q / act_hs grids (5,1,1)), E=128 top-3 routing, and the draft
# head nodes appended to moe2.  Layout before pdl_order_schedules:
#   sgu   25 gemm_fp8_tile (5,5,1)  [0,5120,640,1]   slot0, list [sgu, swiglu, ...]
#   sd    40 gemm_fp8_tile (40,1,1) [0,512,5120,1]   slot0, list [sd, swiglu, ...]
#   hs_q   5 act_quant (5,1,1) [512,320,eps]         slot0, list [act_hs, swiglu, sum_store, ...]
#   swiglu_moe_experts 132 tasks, one per SM (one_task_per_sm, pos[0] = plan SM)
# (sd lists: 36 [sd, swiglu] + 4 [sd, swiglu, hc_post] in moe0/moe1; moe2 has
#  the head_gemm/head_send/head_gather tasks after the swiglu/post entries.)
#
# sd waits all 5 hs_q tasks, which wait all 25 sgu tasks and end ~9.8 us; the 40
# sd tasks finish ~12.3 us and gate their swiglu, while the 25 sgu SMs start
# ~5.8 us, the 5 hs_q SMs ~9.8 us and the topk/act_x/router lists at the route
# gate ~3.8 us.  The 132-CTA ticket-based swiglu stage is near HBM roofline, so
# this pass stacks every sd task off its slot-0 SM onto an SM already delayed
# by the shared-expert chain (sgu or hs_q list), inserting it just before that
# list's swiglu task (ordered by pos):
#   [sd, swiglu, ...]          -> [swiglu, ...]                        (40 freed SMs)
#   [sgu, swiglu, ...]         -> [sgu, sd, swiglu, ...]               (25 SMs)
#   [hs_q, swiglu, sum, ...]   -> [hs_q, sd, swiglu, sum, ...]         (5 SMs)
# 40 sd tasks over 30 target lists (25 sgu + 5 hs_q): round-robin over sorted
# sgu plan SM indices then sorted hs_q plan SM indices (10 sgu lists get a
# second sd).
#
# Placement/order only: same tasks, same SM sets, same arithmetic/counters,
# same kernel bytes.  Guards preserve:
#   * PDL dispatch order: the first-node rank class of every SM list is
#     unchanged (sd/sgu/swiglu rank 0 -> swiglu/sgu rank 0; hs_q act_quant
#     len(params)!=1 rank 1), so pdl_order_schedules produces the identical
#     list permutation and swiglu pos[0]=new_sm updates;
#   * one_task_per_sm: every swiglu task stays in its own plan SM list with
#     pos[0] == sm;
#   * concurrent groups stay on distinct SMs; exact task multiset; max list
#     length stays far below MAX_TASKS_PER_SM (<= 8);
#   * _task_deadlock_free passes; any structural guard failure prints a skip
#     line and returns the original lists.  Attention/head layers (no
#     swiglu_moe_experts) and verify T=6 MoE layers (hs_q grid (6,1,1), count
#     6, handled by moe_sd_stack) are silent no-ops.
#
# Caveat (the same trade moe_sd_stack tested on verify layers, opt747-749
# +3.14 tok/s / 40 layers): the moved sd tasks leave slot 0, so their
# gemm_fp8_tile PDL weight prefill (pdl_prewait_safe) no longer runs during the
# previous draft stage's tail; the 10 doubled sgu lists also pay a second sd
# serial time.  Honest model range for the three draft MoE stages:
# -0.7..-1.1 us per stage in the capacity model, of which the verify layer
# realization (~30 %) suggests ~-0.2..-0.4 us per stage (~-0.6..-1.2 us/block).
# ---------------------------------------------------------------------------
DRAFT_STACK_ENV = "DSV41_STATIC_PLAN_DRAFT_STACK"


def draft_moe_sd_stack(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_DRAFT_STACK=1) Draft T=5 MoE sd-stack pass; see above."""
    sw_nodes = [n for n in nodes if getattr(n, "name", "") == "swiglu_moe_experts"]
    if not sw_nodes:
        return lists          # attention / head layer: silent no-op

    def grid(n):
        try:
            return tuple(int(x) for x in (n.grid or []))
        except (TypeError, ValueError):
            return ()

    def par(n, k=8):
        try:
            return [int(x) for x in (n.params or [])[:k]]
        except (TypeError, ValueError):
            return []

    def pick(name, g, pfx, plen=None):
        out = [n for n in nodes if getattr(n, "name", "") == name and grid(n) == g]
        out = [n for n in out if (plen is None or len(getattr(n, "params", None) or []) == plen)
               and par(n, len(pfx)) == pfx]
        return out

    sgu_nodes = pick("gemm_fp8_tile", (5, 5, 1), [0, 5120, 640, 1])
    sd_nodes = pick("gemm_fp8_tile", (40, 1, 1), [0, 512, 5120, 1])
    hsq_nodes = pick("act_quant", (5, 1, 1), [512, 320], plen=3)
    if len(sgu_nodes) != 1 or len(sd_nodes) != 1 or len(hsq_nodes) != 1:
        # verify T=6 MoE (hs_q grid (6,1,1), count 6) or another MoE shape:
        # not this pass (moe_sd_stack handles the verify shape); silent no-op.
        return lists
    if len(sw_nodes) != 1 or grid(sw_nodes[0]) != (num_sms, 1, 1):
        print("[plan] draft moe sd stack skipped (unexpected MoE graph shape)", flush=True)
        return lists
    sw_n, sgu_n, sd_n, hsq_n = sw_nodes[0], sgu_nodes[0], sd_nodes[0], hsq_nodes[0]

    def tids_of(n):
        return [t.id for t in tasks if t.node == n.graph_idx]

    sd_t, sgu_t, hsq_t, sw_t = (tids_of(sd_n), tids_of(sgu_n), tids_of(hsq_n), tids_of(sw_n))
    if len(sd_t) != 40 or len(sgu_t) != 25 or len(hsq_t) != 5 or len(sw_t) != num_sms:
        print("[plan] draft moe sd stack skipped (unexpected task counts)", flush=True)
        return lists

    sm_of, slot_of = {}, {}
    for sm, q in enumerate(lists):
        for k, t in enumerate(q):
            if t in sm_of:
                print("[plan] draft moe sd stack skipped (task listed twice)", flush=True)
                return lists
            sm_of[t] = sm
            slot_of[t] = k
    if len(sm_of) != len(tasks):
        print("[plan] draft moe sd stack skipped (task missing from lists)", flush=True)
        return lists
    sw_set = set(sw_t)
    for t in sw_t:
        sm = sm_of[t]
        if tasks[t].pos[0] != sm or sum(1 for x in lists[sm] if x in sw_set) != 1:
            print("[plan] draft moe sd stack skipped (swiglu one_task_per_sm layout)", flush=True)
            return lists

    def first_sms(tids, node):
        sms = []
        for t in tids:
            sm = sm_of[t]
            if slot_of[t] != 0 or tasks[lists[sm][0]].node != node.graph_idx:
                return None
            sms.append(sm)
        return sms if len(set(sms)) == len(tids) else None

    sd_sms, sgu_sms, hsq_sms = first_sms(sd_t, sd_n), first_sms(sgu_t, sgu_n), first_sms(hsq_t, hsq_n)
    if sd_sms is None or sgu_sms is None or hsq_sms is None:
        print("[plan] draft moe sd stack skipped (expected slot-0 sgu/sd/hs_q lists)", flush=True)
        return lists
    sd_set = set(sd_t)
    for t in sd_t:
        q = lists[sm_of[t]]
        if len(q) < 2 or q[0] != t or tasks[q[1]].node != sw_n.graph_idx:
            print("[plan] draft moe sd stack skipped (sd list is not [sd, swiglu, ...])", flush=True)
            return lists
    targets = sorted(sgu_sms) + sorted(hsq_sms)
    if len(set(targets)) != 30 or (set(targets) & set(sd_sms)):
        print("[plan] draft moe sd stack skipped (unexpected target SM sets)", flush=True)
        return lists
    for sm in targets:
        q = lists[sm]
        if (len(q) < 2 or sum(1 for x in q if x in sw_set) != 1
                or any(x in sd_set for x in q) or tasks[q[1]].node != sw_n.graph_idx):
            print("[plan] draft moe sd stack skipped (target list layout)", flush=True)
            return lists

    # keep every runtime concurrent group on distinct SMs
    grp_of = collections.defaultdict(set)
    for gi, g in enumerate(groups):
        for t in g:
            grp_of[t].add(gi)
    used_groups = {}
    for sm, q in enumerate(lists):
        s = set()
        for t in q:
            s |= grp_of.get(t, set())
        used_groups[sm] = s
    assign = collections.defaultdict(list)
    for k, t in enumerate(sorted(sd_t, key=lambda i: (tuple(tasks[i].pos), i))):
        sm = targets[k % len(targets)]
        gt = grp_of.get(t, set())
        if gt & used_groups[sm]:
            print("[plan] draft moe sd stack skipped (concurrent group would share an SM)", flush=True)
            return lists
        used_groups[sm] |= gt
        assign[sm].append(t)

    out = [[t for t in q if t not in sd_set] for q in lists]
    for sm, ts in assign.items():
        q = out[sm]
        idx = next(i for i, t in enumerate(q) if t in sw_set)
        q[idx:idx] = sorted(ts, key=lambda i: (tuple(tasks[i].pos), i))

    cnt = collections.Counter(t for q in out for t in q)
    if any(cnt[i] != 1 for i in range(len(tasks))):
        print("[plan] draft moe sd stack skipped (task multiset changed)", flush=True)
        return lists
    out_sm = {}
    for sm, q in enumerate(out):
        for t in q:
            if t in out_sm:
                print("[plan] draft moe sd stack skipped (task listed twice after move)", flush=True)
                return lists
            out_sm[t] = sm
            if t in sw_set and tasks[t].pos[0] != sm:
                print("[plan] draft moe sd stack skipped (swiglu SM invariant)", flush=True)
                return lists
    for g in groups:
        gs = [t for t in g if t in out_sm]
        if len({out_sm[t] for t in gs}) != len(gs):
            print("[plan] draft moe sd stack skipped (concurrent group would share an SM)", flush=True)
            return lists

    # PDL dispatch order depends only on the first node of each SM list; keep
    # every list's first-node rank class identical so pdl_order_schedules
    # produces the exact same permutation (and swiglu pos[0] updates).
    by_idx = {n.graph_idx: n for n in nodes}

    def first_rank_class(tid):
        n = by_idx[tasks[tid].node]
        nm = getattr(n, "name", "")
        p = par(n, 8)
        g = grid(n)
        if nm == "q_norm":
            return 1
        if nm == "act_quant" and len(getattr(n, "params", None) or []) != 1:
            return 1
        if nm == "gemm_tile" and len(p) == 4 and p[0] == 0 and p[3] == 0 and g[:1] == (1,) and p[1] == 20480:
            return 1
        return 0

    before = [first_rank_class(q[0]) if q else 9 for q in lists]
    after = [first_rank_class(q[0]) if q else 9 for q in out]
    if before != after:
        print("[plan] draft moe sd stack skipped (PDL first-task order would change)", flush=True)
        return lists
    if not _task_deadlock_free(tasks, out, groups):
        print("[plan] draft moe sd stack skipped (deadlock check)", flush=True)
        return lists
    print(f"[plan] draft moe sd stack: {len(sd_t)} sd tasks -> {len(targets)} sgu/act_hs lists "
          f"({len(sd_t) - len(targets)} doubled)", flush=True)
    return out


# ---------------------------------------------------------------------------
# (indexer-latency-next, round 7) L0 engram conservative hoist + L13
# allreduce_send relocation, env DSV41_STATIC_PLAN_L0_HOIST=1.
#
# L0 (engram+swa, 17 nodes / 454 tasks; exact opt754 schedule):
#   timing444 must be aligned with pdl_order_schedules for L0: the six
#   rank-1 q_norm-first lists move from pre indices 80..85 to post blockIdx
#   126..131.  The 8 GPU schedules have slightly different hc_mix/hc_post
#   embeddings (GPU0-2: hc_mix on 4 [wq_a,eg_q,hc_mix,sum_store]; GPU3:
#   2 wq_a + 2 wkv; GPU4-6: 4 wkv; GPU7: 2 wkv + 2 q_norm; GPU7 hc_coef
#   lists are 3-entry [q_norm/kv_post,eg_q,hc_coef] without trailing
#   hc_post).  The pass matches all of these structurally.  After
#   alignment the critical tail is:
#     hc_mix (4 tasks, graph inputs, no deps) sits at slot 2 on
#       [wq_a/wkv/q_norm, eg_q, hc_mix, sum_store] (SM 50..53 on GPU0),
#       starts after eg_q and ends 37.3-37.6;
#     hc_coef (6 tasks) waits all hc_mix (its only input), sits at slot 2
#       behind eg_q on [q_norm/kv_post, eg_q, hc_coef(, hc_post)], and runs
#       32.4-33.9 -> 48.0-48.4 (own ~10.4-10.8 us after hc_mix ready);
#     hc_post_combine waits all 6 hc_coef and its sum_store deps and ends
#       54.7-54.9 (max task end of the layer).
#   Also 12 wo_a tasks on [wq_a, eg_q, wo_a, sum_store] (SM 36..47) are
#   serialization-delayed 7.0-9.2 us behind eg_q (wo_a dep sparse ready
#   24.4, prev eg_q end 31.4-33.6, wo_a end 35.4-37.6 vs 31.8-33.2 on the
#   other 20); their max gates actq1024 (ends 38.6-38.8) -> wo_b (also
#   behind allreduce_send up to 34.9) -> sum_store (42.1-42.9) -> hc_post.
#
#   Conservative moves (no task on the sparse/wq_b64/kv_post readiness
#   chain is displaced):
#   (a) Move the 12 delayed wo_a tasks from [wq_a,eg_q,wo_a,sum_store] to
#       slot 1 of the 12 [sparse_attn, wo_b, hc_post_combine] lists:
#         [sparse, wo_b, hc_post] -> [sparse, wo_a, wo_b, hc_post]
#       (sources become [wq_a,eg_q,sum_store]).  sparse_attn itself keeps
#       its slot/SM; wo_a depends all 12 sparse tasks (dep ready 24.4),
#       runs after sparse (~24.4 + 7.4-8.8 -> 31.8-33.2); wo_b waits
#       actq1024 (new ~34-35) which is later than local wo_a, so wo_b is
#       unchanged/earlier; hc_post waits sum_store/hc_coef.
#   (b) Move the 4 hc_mix tasks from [wq_a,eg_q,hc_mix,sum_store] to slot 1
#       of four of the (a) source lists (SM 36..39), after wq_a and before
#       eg_q:
#         [wq_a, eg_q, sum_store] -> [wq_a, hc_mix, eg_q, sum_store]
#       wq_a ends ~11.6; hc_mix (no deps) runs ~11.6 -> ~15.8; eg_q waits
#       actq6144 (ready 22.7-22.9), so eg_q start/end is unchanged (15.8 <
#       22.8); hc_mix ready ~15.8-16.2 instead of ~37.6.
#   (c) Move the 6 eg_q tasks that sit at slot 1 on the hc_coef lists
#       [q_norm/kv_post, eg_q, hc_coef, hc_post] to slot 1 of six
#       [wq_b64, allreduce_send, wo_b] lists (SM 93..98):
#         [wq_b64, allreduce_send, wo_b]
#              -> [wq_b64, eg_q, allreduce_send, wo_b]
#       (sources become [q_norm/kv_post, hc_coef, hc_post]).  eg_q is
#       inserted AFTER wq_b64 (not into the sparse/wq_b64/kv_post chain;
#       wq_b64 keeps slot 0 and its PDL prefetch); eg_q waits actq6144
#       (22.8) and ends ~33.1-34.2 (same as the other eg_q tasks), so the
#       max eg_q and allreduce_send (which waits all 75 eg_q; end 32.4-
#       34.9) are unchanged; pushed allreduce_send/wo_b do not delay wo_b
#       because wo_b waits actq1024 and local prev allreduce <=34.9.
#       This frees hc_coef to start after q_norm/kv_post (15.0-15.4),
#       wait hc_mix (ready ~15.8-16.2), and finish at ~26.2-27.0 instead
#       of 48.0-48.4.
#   Result (conservative model): hc_coef max ~27; wo_a max ~33; actq1024
#   ~34.5-35; wo_b ~37.8; sum_store max ~39.0-39.2; hc_post = max(sum,
#   hc_coef) + ~6.4 = ~45.4-45.6 vs baseline 54.7-54.9 -> ~-9.4 us on L0
#   (range -8.5..-9.5 us, single layer).  We do NOT move hc_mix ahead of
#   wq_b64 on the sparse chain (rejected aggressive variant).
#
# L13 (engram+reuse, 16 nodes / 496 tasks; identity PDL alignment):
#   25 allreduce_send tasks sit at slot 2 on
#     [eg_q, sparse_attn, allreduce_send, sum_store] (19),
#     [actq6144, sparse_attn, allreduce_send, wo_b] (5),
#     [actq6144, sparse_attn, allreduce_send, sum_store] (1).
#   They wait all 75 eg_q (dep ready 26.7) but are serialized behind the
#   local sparse_attn (ends 28.8-30.5), ending 30.7-32.4.  Move all 25 to
#   slot before wo_b on 25 of the lists whose last task is wo_b and whose
#   predecessor before wo_b is an early eg_q/hc_mix/wq_b64/actq/kv_post
#   (shapes [wq_a,wq_b64,eg_q,wo_b] 7, [wq_a,wq_b64,hc_mix,wo_b] 4,
#   [wkv,wq_b64,wo_b] 9, [actq,kv_post,eg_q,wo_b] 6,
#   [actq,wq_b64,eg_q,wo_b] 4, [actq,q_norm,eg_q,wo_b] 2,
#   [q_norm,wq_b64,eg_q,wo_b] 2; 34 available):
#     [..., wo_b] -> [..., allreduce_send, wo_b]
#   allreduce_send now waits all eg_q (26.7) and runs ~1.4-1.9 us ->
#   ends ~28.1-28.6 (vs 30.7-32.4).  It is NOT on L13's exposed tail
#   (hc_post 50.4, sum 43.7, wo_b 42.7, hc_coef 35.5); its output feeds the
#   next MoE engram gate, so the modeled gain is cross-layer overlap only
#   (0..-3.8 us on one layer).  Sources lose allreduce_send; sparse_attn,
#   wq_b64 and kv_post slots/SMs are unchanged; target wo_b is pushed one
#   slot but waits all wo_a (ready 37.2) > new allreduce end (~28.6), so
#   wo_b/sum_store are unchanged.  No sparse/wq_b64/kv_post displacement.
#
# Placement/order only: same tasks/arithmetic/counters, no kernel edits.
# Guards: exact node/task/pattern counts; source/target list shapes;
# moved task counts and node identity; new target SMs distinct and not
# already holding a task of that node; first-node name and PDL rank of
# every list unchanged (so pdl_order_schedules produces the identical
# permutation/blockIdx assignment, including L0's non-identity order);
# concurrent groups remain on distinct SMs; exact task multiset; max list
# length stays <= 5 (L0) / 5 (L13); _task_deadlock_free passes.  All
# other layers are silent no-ops.
# ---------------------------------------------------------------------------
L0_HOIST_ENV = "DSV41_STATIC_PLAN_L0_HOIST"


def engram_hoist(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_L0_HOIST=1) See the block comment above."""
    def grid(n):
        try:
            return tuple(int(x) for x in (n.grid or []))
        except (TypeError, ValueError):
            return ()

    def par(n, k=12):
        try:
            return [int(x) for x in (n.params or [])[:k]]
        except (TypeError, ValueError):
            return []

    by_idx = {n.graph_idx: n for n in nodes}

    def find(name, g=None, pfx=None, plen=None):
        out = []
        for n in nodes:
            if getattr(n, "name", "") != name:
                continue
            if g is not None and grid(n) != g:
                continue
            if plen is not None and len(getattr(n, "params", None) or []) != plen:
                continue
            if pfx is not None and par(n, len(pfx)) != pfx:
                continue
            out.append(n)
        return out

    def tids_of(n):
        return [t.id for t in tasks if t.node == n.graph_idx]

    def skip(msg):
        print(f"[plan] engram hoist skipped ({msg})", flush=True)
        return lists

    # ---------------- L0 engram+swa ----------------
    if len(nodes) == 17 and len(tasks) == 454:
        req = {
            "wq_a": find("gemm_fp8_tile", (10, 4, 1), [0, 5120, 1280, 1], 4),
            "wq_b64": find("gemm_fp8_tile", (64, 1, 1), [0, 1280, 4096, 1, 1], 5),
            "wkv": find("gemm_fp8_tile", (8, 2, 1), [0, 5120, 512, 1], 4),
            "wo_a": find("gemm_fp8_tile", (16, 2, 1), [0, 4096, 1024, 1], 4),
            "wo_b": find("gemm_fp8_tile", (40, 2, 1), [0, 1024, 5120, 1], 4),
            "eg_q": find("gemm_fp8_tile", (25, 3, 1), [0, 6144, 3200, 1], 4),
            "q_norm": find("q_norm", (6, 1, 1)),
            "kv_post": find("kv_post", (6, 1, 1)),
            "sparse": find("sparse_attn", (6, 2, 1)),
            "hc_mix": [n for n in find("gemm_tile", (1, 32, 1), None, 10)
                       if par(n, 2) == [0, 20480]],
            "sum_store": find("sum_store", (40, 1, 1)),
            "hc_coef": find("hc_coef", (6, 1, 1)),
            "hc_post": find("hc_post_combine", (4, 6, 1)),
            "allreduce": find("allreduce_send", (25, 1, 1)),
            "actq": find("act_quant", (6, 2, 1), [5120], 1),
            "actq1024": find("act_quant", (6, 1, 1), [1024], 1),
            "actq6144": find("act_quant", (6, 1, 1), [6144], 1),
        }
        if any(len(v) != 1 for v in req.values()):
            return skip("unexpected L0 graph nodes")
        N = {k: v[0].graph_idx for k, v in req.items()}
        if N["actq"] == N["actq1024"] or N["actq"] == N["actq6144"]:
            return skip("act_quant node identity")

        def sig(q):
            return [tasks[t].node for t in q]

        wo_src, sparse_tgt, mix_src, qn_coef, kv_coef, ar_tgt = [], [], [], [], [], []
        for sm, q in enumerate(lists):
            s = sig(q)
            if len(q) == 4 and s == [N["wq_a"], N["eg_q"], N["wo_a"], N["sum_store"]]:
                wo_src.append(sm)
            elif len(q) == 3 and s == [N["sparse"], N["wo_b"], N["hc_post"]]:
                sparse_tgt.append(sm)
            elif (len(q) == 4 and s[1] == N["eg_q"] and s[2] == N["hc_mix"]
                  and s[3] == N["sum_store"]
                  and s[0] in (N["wq_a"], N["wkv"], N["q_norm"], N["kv_post"])):
                mix_src.append(sm)
            elif (len(q) in (3, 4) and s[0] == N["q_norm"] and s[1] == N["eg_q"]
                  and s[2] == N["hc_coef"]
                  and (len(q) == 3 or s[3] == N["hc_post"])):
                qn_coef.append(sm)
            elif (len(q) in (3, 4) and s[0] == N["kv_post"] and s[1] == N["eg_q"]
                  and s[2] == N["hc_coef"]
                  and (len(q) == 3 or s[3] == N["hc_post"])):
                kv_coef.append(sm)
            elif len(q) == 3 and s == [N["wq_b64"], N["allreduce"], N["wo_b"]]:
                ar_tgt.append(sm)
        if (len(wo_src) != 12 or len(sparse_tgt) != 12 or len(mix_src) != 4
                or len(qn_coef) != 4 or len(kv_coef) != 2 or len(ar_tgt) < 6):
            return skip("unexpected L0 list patterns")
        egq_src = qn_coef + kv_coef

        wo_moved = [lists[sm][2] for sm in wo_src]
        mix_moved = [lists[sm][2] for sm in mix_src]
        egq_moved = [lists[sm][1] for sm in egq_src]
        if (len(set(wo_moved)) != 12 or len(set(mix_moved)) != 4
                or len(set(egq_moved)) != 6):
            return skip("L0 moved task duplicates")
        if any(tasks[t].node != N["wo_a"] for t in wo_moved) \
                or any(tasks[t].node != N["hc_mix"] for t in mix_moved) \
                or any(tasks[t].node != N["eg_q"] for t in egq_moved):
            return skip("L0 moved task node mismatch")
        if len(set(sparse_tgt)) != 12 or len(set(wo_src)) != 12:
            return skip("L0 target duplicates")
        mix_targets = sorted(wo_src)[:4]
        ar_targets = sorted(ar_tgt)[:6]
        if set(mix_targets) & set(sparse_tgt) or set(ar_targets) & set(sparse_tgt):
            return skip("L0 target overlap")
        # mix_targets are four of the wo_a source lists (their wo_a is being
        # moved out); they must not hold any other moved task.  ar_targets
        # must not hold any moved task at all.
        mix_set, egq_set = set(mix_moved), set(egq_moved)
        if any(t in mix_set or t in egq_set for sm in mix_targets for t in lists[sm]):
            return skip("L0 mix target already holds a moved task")
        if any(t in set(wo_moved + mix_moved + egq_moved) for sm in ar_targets for t in lists[sm]):
            return skip("L0 allreduce target already holds a moved task")

        # moved tasks -> distinct targets; no unrelated task is moved
        out = [[t for t in q if t not in set(wo_moved + mix_moved + egq_moved)]
               for q in lists]
        wo_assign = sorted(wo_moved, key=lambda i: (tuple(tasks[i].pos), i))
        for t, sm in zip(wo_assign, sorted(sparse_tgt)):
            out[sm][1:1] = [t]                      # after sparse, before wo_b
        mix_assign = sorted(mix_moved, key=lambda i: (tuple(tasks[i].pos), i))
        for t, sm in zip(mix_assign, mix_targets):
            out[sm][1:1] = [t]                      # after wq_a, before eg_q
        egq_assign = sorted(egq_moved, key=lambda i: (tuple(tasks[i].pos), i))
        for t, sm in zip(egq_assign, ar_targets):
            out[sm][1:1] = [t]                      # after wq_b64, before allreduce

        # first-node class must be unchanged on every list (L0 PDL order is
        # non-identity, so this is essential)
        fb = [by_idx[tasks[q[0]].node].name if q else None for q in lists]
        fa = [by_idx[tasks[q[0]].node].name if q else None for q in out]
        if fb != fa:
            return skip("L0 PDL first-node class changed")

    # ---------------- L13 engram+reuse ----------------
    elif len(nodes) == 16 and len(tasks) == 496:
        req = {
            "wq_a": find("gemm_fp8_tile", (10, 4, 1), [0, 5120, 1280, 1], 4),
            "wq_b64": find("gemm_fp8_tile", (64, 1, 1), [0, 1280, 4096, 1, 1], 5),
            "wkv": find("gemm_fp8_tile", (8, 2, 1), [0, 5120, 512, 1], 4),
            "wo_a": find("gemm_fp8_tile", (16, 2, 1), [0, 4096, 1024, 1], 4),
            "wo_b": find("gemm_fp8_tile", (40, 2, 1), [0, 1024, 5120, 1, 0, 1], 6),
            "eg_q": find("gemm_fp8_tile", (25, 3, 1), [0, 6144, 3200, 1], 4),
            "q_norm": find("q_norm", (6, 1, 1)),
            "kv_post": find("kv_post", (6, 1, 1)),
            "sparse": find("sparse_attn", (6, 2, 5)),
            "hc_mix": [n for n in find("gemm_tile", (1, 32, 1), None, 10)
                       if par(n, 2) == [0, 20480]],
            "sum_store": find("sum_store", (40, 1, 1)),
            "hc_coef": find("hc_coef", (6, 1, 1)),
            "hc_post": find("hc_post_combine", (4, 6, 1)),
            "allreduce": find("allreduce_send", (25, 1, 1)),
            "actq": find("act_quant", (6, 2, 1), [5120], 1),
            "actq6144": find("act_quant", (6, 1, 1), [6144], 1),
        }
        if any(len(v) != 1 for v in req.values()):
            return skip("unexpected L13 graph nodes")
        N = {k: v[0].graph_idx for k, v in req.items()}

        def sig(q):
            return [tasks[t].node for t in q]

        ar_src = []
        ar_moved = []
        targets = []
        allowed_tgt = [
            [N["wq_a"], N["wq_b64"], N["eg_q"], N["wo_b"]],
            [N["wq_a"], N["wq_b64"], N["hc_mix"], N["wo_b"]],
            [N["wkv"], N["wq_b64"], N["hc_mix"], N["wo_b"]],
            [N["wkv"], N["wq_b64"], N["wo_b"]],
            [N["wq_a"], N["wq_b64"], N["wo_b"]],
            [N["actq"], N["kv_post"], N["eg_q"], N["wo_b"]],
            [N["actq"], N["wq_b64"], N["eg_q"], N["wo_b"]],
            [N["actq"], N["q_norm"], N["eg_q"], N["wo_b"]],
            [N["q_norm"], N["wq_b64"], N["eg_q"], N["wo_b"]],
        ]
        cnt_src = collections.Counter()
        for sm, q in enumerate(lists):
            s = sig(q)
            if len(q) == 4 and s[2] == N["allreduce"]:
                if s[0] == N["eg_q"] and s[1] == N["sparse"] and s[3] == N["sum_store"]:
                    cnt_src["egq_sparse_sum"] += 1
                elif s[0] == N["actq6144"] and s[1] == N["sparse"] and s[3] == N["wo_b"]:
                    cnt_src["actq_sparse_wob"] += 1
                elif s[0] == N["actq6144"] and s[1] == N["sparse"] and s[3] == N["sum_store"]:
                    cnt_src["actq_sparse_sum"] += 1
                else:
                    return skip("L13 unexpected allreduce source list")
                ar_src.append(sm)
                ar_moved.append(q[2])
            elif s in allowed_tgt and N["allreduce"] not in s:
                targets.append(sm)
        if (cnt_src != collections.Counter({"egq_sparse_sum": 19,
                                            "actq_sparse_wob": 5,
                                            "actq_sparse_sum": 1})
                or len(ar_src) != 25 or len(targets) < 25):
            return skip("L13 unexpected allreduce/target patterns")
        if len(set(ar_moved)) != 25 or any(tasks[t].node != N["allreduce"] for t in ar_moved):
            return skip("L13 allreduce task mismatch")
        targets = sorted(targets)[:25]
        if len(set(targets)) != 25:
            return skip("L13 target duplicates")
        moved_set = set(ar_moved)
        if any(t in moved_set for sm in targets for t in lists[sm]):
            return skip("L13 target already has allreduce")

        out = [[t for t in q if t not in moved_set] for q in lists]
        ar_assign = sorted(ar_moved, key=lambda i: (tuple(tasks[i].pos), i))
        for t, sm in zip(ar_assign, targets):
            out[sm][len(out[sm]) - 1:len(out[sm]) - 1] = [t]  # before trailing wo_b
        fb = [by_idx[tasks[q[0]].node].name if q else None for q in lists]
        fa = [by_idx[tasks[q[0]].node].name if q else None for q in out]
        if fb != fa:
            return skip("L13 PDL first-node class changed")

    else:
        return lists          # other attention / MoE / draft / head: silent no-op

    # ---------------- shared invariants ----------------
    # concurrent groups: no shared SM after the moves
    grp_of = collections.defaultdict(set)
    for gi, g in enumerate(groups):
        for t in g:
            grp_of[t].add(gi)
    for g in groups:
        gs = [t for t in g]
        # derive SM after move
        sm_map = {}
        for sm, q in enumerate(out):
            for t in q:
                sm_map[t] = sm
        if len({sm_map.get(t, -1) for t in gs}) != len(gs) or any(t not in sm_map for t in gs):
            return skip("concurrent group would share an SM")

    cnt = collections.Counter(t for q in out for t in q)
    if any(cnt[i] != 1 for i in range(len(tasks))):
        return skip("task multiset changed")
    sm_of = {}
    for sm, q in enumerate(out):
        for t in q:
            if t in sm_of:
                return skip("task listed twice after move")
            sm_of[t] = sm
    # one_task_per_sm guard: no moved task has pos[0] == target SM
    moved_all = set(wo_moved + mix_moved + egq_moved) if len(nodes) == 17 else moved_set
    for t in moved_all:
        if tasks[t].pos[0] == sm_of[t]:
            return skip("one_task_per_sm position altered")
    maxlen = max(len(q) for q in out)
    if maxlen > 5:
        return skip("max list length")
    if not _task_deadlock_free(tasks, out, groups):
        return skip("deadlock check")
    if len(nodes) == 17:
        print(f"[plan] engram hoist: L0 {len(wo_moved)} wo_a -> sparse lists, "
              f"{len(mix_moved)} hc_mix -> wq_a->eg_q slot1, "
              f"{len(egq_moved)} eg_q -> allreduce lists slot1", flush=True)
    else:
        print(f"[plan] engram hoist: L13 {len(ar_moved)} allreduce_send -> before wo_b",
              flush=True)
    return out


# ---------------------------------------------------------------------------
# (DSV41_DRAFT_ATTN0_PDL_FRONT) Draft attention T=5 front-chain packing for the prefix-KV writer overlap.
# With DSV41_PV_WRITER_IN_TAIL=1 (implied by DSV41_DRAFT_ATTN0_PDL_FRONT=1) the fused prefix-KV writer runs
# at the front of the draft tail graph on 78 SMs, leaving 54 SMs for draft attention 0's CTAs.  Only
# sparse_attn reads the writer's window_cache history rows (kv_post writes the disjoint staging rows
# W..W+T); every other task of attention 0 may run while the writer streams.  This pass packs
# act_quant -> wq_a/q_norm -> wq_b and act_quant -> wkv -> kv_post onto SM lists 0..53 (the first 54 CTAs
# the PDL edge launches on the SMs the writer leaves free), places 10 of the 64 wq_b tasks as the first task
# of lists 54..63 (so after pdl_order they are blockIdx 54..63, the next CTAs dispatched as the writer's 12
# act_quant CTAs free SMs early; at worst they start when the writer drains) and moves the 10 sparse_attn
# tasks onto 10 later clean (no hc_mix/hc_coef) lists.  The hc_mix/hc_coef output is only needed by hc_post,
# far behind the sparse chain, so delaying those lists behind the 10 wq_b tasks keeps ample slack.
# Placement only: same tasks, same deps, same arithmetic; falls back to the original lists unless the
# shape, list-length, concurrent-group or deadlock checks pass.

def draft_attn_front_pack(tasks, nodes, lists, num_sms, groups):
    """(DSV41_STATIC_PLAN_DRAFT_FRONT=1) Pack the draft T=5 attention front chain on SM lists 0..53."""
    if num_sms != 132:
        return lists
    nfront = 54

    def _p(n):
        return [int(x) for x in (n.params or [])]

    def _one(pred):
        ids = [n.graph_idx for n in nodes if pred(n)]
        return ids[0] if len(ids) == 1 else None

    act = _one(lambda n: n.name == "act_quant" and list(n.grid)[1:] == [2, 1] and _p(n)[:1] == [5120])
    qn = _one(lambda n: n.name == "q_norm")
    sp = _one(lambda n: n.name == "sparse_attn")
    wqa = _one(lambda n: n.name == "gemm_fp8_tile" and _p(n)[:3] == [0, 5120, 1280])
    wqb = _one(lambda n: n.name == "gemm_fp8_tile" and _p(n)[:3] == [0, 1280, 4096])
    wkv = _one(lambda n: n.name == "gemm_fp8_tile" and _p(n)[:3] == [0, 5120, 512])
    kvp = _one(lambda n: n.name == "kv_post")
    need = (act, qn, sp, wqa, wqb, wkv, kvp)
    if any(x is None for x in need):
        return lists
    ids = {nd: sorted(t.id for t in tasks if t.node == nd) for nd in need}
    # the draft T=5 swa attention graph's task counts (rows64 wq_a/wq_b/wkv); otherwise leave alone
    if (len(ids[act]), len(ids[qn]), len(ids[sp]), len(ids[wqa]),
            len(ids[wqb]), len(ids[wkv]), len(ids[kvp])) != (10, 5, 10, 80, 64, 16, 5):
        return lists
    fset = set(ids[act] + ids[wqa] + ids[wkv] + ids[qn] + ids[wqb] + ids[kvp])
    sp_set = set(ids[sp])
    rem = [[t for t in q if t not in fset and t not in sp_set] for q in lists]
    pref = [[] for _ in range(nfront)]
    for i, t in enumerate(ids[act]):                      # act_quant 10 -> lists 0..9 first
        pref[i].append(t)
    it = iter(ids[wqa])                                   # wq_a 80: 26 lists x2 (10..35), 28 x1
    for sm in range(10, 36):
        pref[sm].append(next(it))
        pref[sm].append(next(it))
    for sm in list(range(0, 10)) + list(range(36, 54)):
        pref[sm].append(next(it))
    for k, sm in enumerate(range(36, 52)):                # wkv 16 after one wq_a (36..51)
        pref[sm].append(ids[wkv][k])
    for k, sm in enumerate((52, 53, 0, 1, 2)):            # q_norm 5 after one wq_a / act+q
        pref[sm].append(ids[qn][k])
    for k, sm in enumerate(range(36, 41)):                # kv_post 5 after wkv
        pref[sm].append(ids[kvp][k])
    it = iter(ids[wqb])
    for sm in range(nfront):                              # wq_b 54: one per early list
        pref[sm].append(next(it))

    def _hc(n):
        p = _p(n)
        return (n.name in ("hc_coef", "hc_mix")
                or (n.name == "gemm_tile" and len(p) >= 3 and p[0] == 0 and p[1] == 20480 and p[2] == 128))

    hc = {n.graph_idx for n in nodes if _hc(n)}
    extra_sm = list(range(nfront, nfront + 10))           # wq_b 10: first task of lists 54..63
    cand = [sm for sm in range(nfront + 10, num_sms)
            if not any(tasks[t].node in hc for t in rem[sm])]
    if len(cand) < 10:
        return lists
    sp_sm = cand[:10]                                     # sparse_attn 10 on the first 10 clean lists
    extra = {sm: next(it) for sm in extra_sm}
    if next(it, None) is not None:
        return lists
    out = []
    for sm in range(num_sms):
        if sm < nfront:
            q = list(pref[sm]) + rem[sm]
        elif sm in extra:
            q = [extra[sm]] + rem[sm]
        else:
            q = list(rem[sm])
        out.append(q)
    for k, sm in enumerate(sp_sm):
        out[sm] = [ids[sp][k]] + out[sm]
    flat = [t for q in out for t in q]
    if len(flat) != len(tasks) or len(set(flat)) != len(tasks):
        return lists
    if max(len(q) for q in out) > 16:
        return lists
    if groups:
        sm_of = {t: sm for sm, q in enumerate(out) for t in q}
        for g in groups:
            if len({sm_of[t] for t in g}) != len(g):
                print("[plan] draft_attn_front_pack skipped (concurrent group on one SM)", flush=True)
                return lists
    if not _task_deadlock_free(tasks, out, groups):
        print("[plan] draft_attn_front_pack skipped (deadlock check)", flush=True)
        return lists
    print(f"[plan] draft_attn_front_pack: {len(fset)} front tasks -> SM 0..{nfront - 1}, "
          f"10 wq_b -> SM {extra_sm}, sparse_attn -> SM {sp_sm}", flush=True)
    return out
