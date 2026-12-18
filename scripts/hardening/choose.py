#!/usr/bin/env python3
"""Pre-registered decisions of hardening job 2, made on the TRAIN slice only.

  choose.py config DIR
      DIR holds train detail files cal_n{64,72}_{ref,base,init}.json (reference,
      lacam3 baselines, LaGAT initial solution only). Rule, per agent count n:
        ok(n) = reference solves 16/16
                and LaGAT-Init solves 16/16 with max CPU <= 18 s (margin to the 26 s cliff)
                and LaCAM3 - reference (paired soc_normalized) >= 0.08 with the
                    reference better on >= 11/16 instances.
      Pick 64 if ok(64) (the paper's own agent count), else 72 if ok(72), else the
      count with the larger paired gap among those whose reference solved 16/16,
      else 64. Prints the choice on the last line.

  choose.py better REF_DETAILS CANDIDATE_REGISTRY OUT_REGISTRY CAND_DETAILS [CAND_DETAILS ...]
      Among the candidates that solve every train instance, pick the one with the
      lowest mean soc_normalized; write it alone to OUT_REGISTRY. (Job 2 used the
      older argument order REF CAND REGISTRY OUT with a single detail file.)
"""
import json
import math
import sys


def rows_of(path):
    return {n: {r["id"]: r for r in rs} for n, rs in json.load(open(path))["rows"].items() if rs}


def paired(a, b):
    ids = sorted(set(a) & set(b))
    d = [a[i]["soc_normalized"] - b[i]["soc_normalized"] for i in ids]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    return m, sd / math.sqrt(len(d)), sum(1 for x in d if x > 0), len(d)


def config(d):
    info = {}
    for n in (64, 72):
        try:
            ref = rows_of(f"{d}/cal_n{n}_ref.json")["LaGAT"]
            base = rows_of(f"{d}/cal_n{n}_base.json")
            init = rows_of(f"{d}/cal_n{n}_init.json")["LaGAT-Init"]
        except Exception as exc:
            print(f"n={n}: missing calibration data ({exc})")
            continue
        solved = sum(r["success"] for r in ref.values())
        init_solved = sum(r["success"] for r in init.values())
        init_cpu = max(r["cpu_sec"] or 0 for r in init.values())
        gap, se, wins, cnt = paired(base["LaCAM3"], ref)
        gi, _, _, _ = paired(base["LaCAM3-Init"], ref)
        ok = (solved == len(ref) == 16 and init_solved == 16 and init_cpu <= 18.0
              and gap >= 0.08 and wins >= 11)
        mean_ref = sum(r["soc_normalized"] for r in ref.values()) / len(ref)
        info[n] = dict(ok=ok, solved=solved, gap=gap)
        print(f"n={n}: ref solved {solved}/{len(ref)} mean {mean_ref:.4f}; LaGAT-Init solved "
              f"{init_solved}/16 max cpu {init_cpu:.1f}s; LaCAM3-ref {gap:+.4f} (se {se:.4f}) "
              f"ref better {wins}/{cnt}; LaCAM3-Init-ref {gi:+.4f}; ok={ok}")
    if info.get(64, {}).get("ok"):
        pick = 64
    elif info.get(72, {}).get("ok"):
        pick = 72
    else:
        full = [n for n, v in info.items() if v["solved"] == 16]
        pick = max(full, key=lambda n: info[n]["gap"]) if full else 64
    print(pick)


def better(ref_path, reg_path, out_path, *cand_paths):
    ref = rows_of(ref_path)["LaGAT"]
    cands = {}
    for cp in cand_paths:
        try:
            cands.update(rows_of(cp))
        except Exception as exc:
            print(f"skipping {cp}: {exc}")
    reg = json.load(open(reg_path))
    best, best_mean = None, None
    for name, rs in cands.items():
        if name not in reg:
            continue
        solved = sum(r["success"] for r in rs.values())
        mean = sum(r["soc_normalized"] for r in rs.values()) / len(rs)
        m, se, worse, cnt = paired(rs, ref)
        print(f"{name:24s} solved {solved}/{len(rs)} mean {mean:.4f} vs ref {m:+.4f} (se {se:.4f}) "
              f"worse on {worse}/{cnt}")
        if solved == len(rs) and (best_mean is None or mean < best_mean):
            best, best_mean = name, mean
    if best is None:
        best = min(cands, key=lambda n: sum(r["soc_normalized"] for r in cands[n].values()))
    out = {"_doc": "Candidate improvement selected on the train slice by scripts/hardening/choose.py "
                   "(lowest train soc_normalized among candidates solving every train instance).",
           best: reg[best]}
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"selected {best}")


if __name__ == "__main__":
    if sys.argv[1] == "config":
        config(sys.argv[2])
    elif sys.argv[1] == "better":
        better(*sys.argv[2:])
    else:
        sys.exit(__doc__)
