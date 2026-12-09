#!/usr/bin/env python3
"""Parse [swigluph] lines (device printf) and print robust per-field stats.

Usage: phparse.py FILE... [--hoist]
Filters to complete, sane rows (printf lines from different CTAs interleave, so
about half the lines are corrupt; they fail a full-key/value check).

Fields (ns): wait_xq switch table mma total, d=d0,d1,d2,d3, w13=a,b, w2=a,b,c
  --hoist reinterprets the marks for SWIGLU_FRONT_HOIST builds:
      wait_xq = zero+barrier+reinit+wait, table = record (built under the TMA),
      d0 = record, d1 = scale TMA wait, d2 = close, switch = record+zq+close
"""
import re
import sys

KEYS = ["sm", "wait_xq", "switch", "table", "mma", "total"]
NUM = r"(\d+)"
FIELDS = ["wait_xq", "switch", "table", "mma", "total"]


def pct(xs, q):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def parse(path, hoist):
    rows, bad = [], 0
    for line in open(path, errors="replace"):
        if "[swigluph]" not in line:
            continue
        if not all(k + "=" in line for k in KEYS):
            bad += 1
            continue
        g = dict(re.findall(r"(\w+)=([\d,]+)", line))
        try:
            r = {k: int(g[k]) for k in FIELDS}
            r["d"] = [int(v) for v in g["d"].split(",")] if "d" in g else [0, 0, 0, 0]
        except (KeyError, ValueError):
            bad += 1
            continue
        if len(r["d"]) != 4:
            bad += 1
            continue
        r["w13"] = [int(v) for v in g["w13"].split(",")] if "w13" in g else [0, 0]
        r["w2"] = [int(v) for v in g["w2"].split(",")] if "w2" in g else [0, 0, 0]
        # clock-domain garbage shows up as absurd values on a few rows
        if max(r[f] for f in FIELDS) > 200_000 or any(v > 200_000 for v in r["d"]):
            bad += 1
            continue
        rows.append(r)
    return rows, bad


def stat(name, xs):
    return f"{name:9s} p10={pct(xs,.10):6d} p50={pct(xs,.50):6d} p90={pct(xs,.90):6d} max={max(xs):6d}"


def main():
    hoist = "--hoist" in sys.argv
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    for path in files:
        rows, bad = parse(path, hoist)
        print(f"== {path}: {len(rows)} clean, {bad} dropped")
        if not rows:
            continue
        for f in FIELDS:
            print("  " + stat(f, [r[f] for r in rows]))
        # the slowest CTA is what prices the step tail
        tail = sorted(rows, key=lambda r: -r["total"])[: max(1, len(rows) // 20)]
        print(f"  -- slowest {len(tail)} CTAs (by total):")
        for f in FIELDS:
            print("  " + stat(f, [r[f] for r in tail]))
        for i, lbl in enumerate(["d0", "d1", "d2", "d3"]):
            print("  " + stat(lbl, [r["d"][i] for r in rows]))
        w13a = [r["w13"][0] for r in rows if r["w13"]]
        if any(w13a):
            print("  " + stat("w13a", w13a))
            v = [r["w13"][1] for r in rows if len(r["w13"]) > 1]
            if v:
                print("  " + stat("w13b", v))
        for i, lbl in enumerate(["w2a", "w2b", "w2c"]):
            vals = [r["w2"][i] for r in rows if r["w2"] and len(r["w2"]) > i]
            if vals:
                print("  " + stat(lbl, vals))
        if hoist:
            print("  (hoist: table=d0 record, d1 scale TMA wait, d2 close; w13/w2 unused)")


if __name__ == "__main__":
    main()
