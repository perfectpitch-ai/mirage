#!/usr/bin/env python3
"""Does the MoE node's mma span track entry count (work) or stall (starvation)?

ph188-style [swigluph] lines carry e=lo..hi (this CTA's entry block) and f=family
(-1 empty, 0 W13, 1 W2-pair, 2 W2-single). If mma rises with the block size, the
tail is work; if CTAs with the same size differ several-fold, it is starvation.
"""
import re
import sys
from collections import defaultdict

rows = []
for line in open(sys.argv[1], errors="replace"):
    if "[swigluph]" not in line:
        continue
    if "e=" not in line or "wait_xq=" not in line:
        continue
    m = dict(re.findall(r"(\w+)=([\d,]+)", line))
    m2 = re.search(r"e=(\d+)\.\.(\d+)", line)
    if not m2:
        continue
    try:
        r = {k: int(m[k]) for k in ("wait_xq", "switch", "table", "mma", "total", "f", "sm")}
    except (KeyError, ValueError):
        continue
    lo, hi = int(m2.group(1)), int(m2.group(2))
    if max(r.values()) > 400_000:
        continue
    rows.append(dict(r, lo=lo, hi=hi, n=max(0, hi - lo + 1)))

print(f"{len(rows)} clean rows")
by = defaultdict(list)
for r in rows:
    by[(r["f"], r["n"])].append(r["mma"])
print("family, n_entries -> CTAs  mma p10/p50/p90/max")
for k in sorted(by):
    xs = sorted(by[k])
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + .5))]
    print(f"  f={k[0]:2d} n={k[1]:3d} -> {len(xs):4d}  {q(.1):6d} {q(.5):6d} {q(.9):6d} {xs[-1]:6d}")

# same-size spread: how much of the tail is stall rather than extra entries?
print("\nsame-n bucket spread (p90/p10 of mma, n>=8 CTAs):")
for k in sorted(by):
    xs = sorted(by[k])
    if len(xs) < 8:
        continue
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + .5))]
    print(f"  f={k[0]:2d} n={k[1]:3d}: p10={q(.1):6d} p90={q(.9):6d} ratio={q(.9)/max(1,q(.1)):.1f}")

tot = sorted((r["total"] for r in rows))
print(f"\ntotal: p50={tot[len(tot)//2]} max={tot[-1]}")
sl = sorted(rows, key=lambda r: -r["total"])[:12]
print("slowest 12: " + " ".join(f"(f{f['f']},n{n},{r['mma']})" for r in sl for f in [r] for n in [r['n']]))
