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
