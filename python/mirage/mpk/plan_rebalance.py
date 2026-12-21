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
