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
