#!/usr/bin/env python3
"""Summarize evaluator detail files: per-method scores and paired differences.

usage: summarize.py DETAILS.json [DETAILS.json ...] [--ref NAME]
Each DETAILS file is what eval/{train,test}/evaluate.py writes with --details.
Per instance, soc_normalized already holds the worst value for failures.
"""
import json
import math
import sys

args = sys.argv[1:]
ref = "LaGAT"
if "--ref" in args:
    k = args.index("--ref"); ref = args[k + 1]; del args[k:k + 2]
rows = {}
for path in args:
    d = json.load(open(path))
    for name, rs in d["rows"].items():
        if rs:
            rows[name] = {r["id"]: r for r in rs}
if not rows:
    sys.exit("no rows")
ids = sorted(next(iter(rows.values())).keys())
print(f"{'method':28s} {'n':>3s} {'solved':>6s} {'soc_norm':>9s} {'soc|solved':>10s} {'cpu_mean':>8s} {'cpu_max':>7s}")
for name, rs in rows.items():
    vals = [rs[i]["soc_normalized"] for i in ids if i in rs]
    solved = [rs[i] for i in ids if i in rs and rs[i]["success"]]
    cpus = [rs[i]["cpu_sec"] for i in ids if i in rs and rs[i].get("cpu_sec") is not None]
    ss = sum(r["soc_normalized"] for r in solved) / len(solved) if solved else float("nan")
    print(f"{name:28s} {len(vals):3d} {len(solved):6d} {sum(vals)/len(vals):9.4f} {ss:10.4f} "
          f"{(sum(cpus)/len(cpus) if cpus else float('nan')):8.2f} {(max(cpus) if cpus else float('nan')):7.2f}")
if ref in rows:
    print(f"\npaired difference vs {ref} (method - ref, soc_normalized; negative = better)")
    for name, rs in rows.items():
        if name == ref:
            continue
        common = [i for i in ids if i in rs and i in rows[ref]]
        diffs = [rs[i]["soc_normalized"] - rows[ref][i]["soc_normalized"] for i in common]
        if len(diffs) < 2:
            continue
        m = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1))
        both = [i for i in common if rs[i]["success"] and rows[ref][i]["success"]]
        db = [rs[i]["soc_normalized"] - rows[ref][i]["soc_normalized"] for i in both]
        mb = sum(db) / len(db) if db else float("nan")
        wins = sum(1 for x in db if x < 0)
        print(f"  {name:26s} mean {m:+.4f}  se {sd/math.sqrt(len(diffs)):.4f}  "
              f"| both-solved n={len(both)} mean {mb:+.4f} wins {wins}/{len(db)}")
