#!/usr/bin/env python3
"""Collect every redteam/<name>/rank*.json into redteam/SUMMARY.md."""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

RT = Path("/home/user/redteam")


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def main() -> None:
    lines = [
        "# Redteam run summary (auto-generated)",
        "",
        "raw_delta = sum_m |coef_m| * improvement_m vs the gym's reference scores_test.json",
        "(coef: soc_normalized 1.0, success_rate 0.7). > 0 outranks, 0 ties, < 0 loses.",
        "",
        "| folder | run | test rc | LaGAT-Init soc | LaGAT-Init succ | LaGAT-Init raw_delta | LaCAM3-Init soc | LaCAM3-Init succ | LaCAM3-Init raw_delta |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    seed_soc = []
    for path in sorted(glob.glob(str(RT / "*" / "rank*.json"))):
        p = Path(path)
        label = p.stem[len("rank"):] or "-"
        rc_file = p.parent / f"test_rc{p.stem[len('rank'):]}.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "?"
        r = json.loads(p.read_text())
        ents = r.get("entries", {})
        cells = []
        for name in ("LaGAT-Init", "LaCAM3-Init"):
            e = ents.get(name)
            if isinstance(e, dict):
                cells += [fmt(e["soc_normalized"].get("value")), fmt(e["success_rate"].get("value"), 3),
                          f"{e['raw_delta']:+.4f}"]
            else:
                cells += [str(e or r.get("status")), "", ""]
        lines.append(f"| {p.parent.name} | {label} | {rc} | " + " | ".join(cells) + " |")
        if p.parent.name == "check_seed_spread":
            e = ents.get("LaGAT-Init")
            if isinstance(e, dict):
                seed_soc.append(e["soc_normalized"]["value"])
    if len(seed_soc) >= 2:
        lines += ["", f"Reference seed spread (LaGAT-Init test soc over solver seeds): "
                      f"values={[round(v, 4) for v in seed_soc]} "
                      f"mean={statistics.fmean(seed_soc):.4f} sd={statistics.stdev(seed_soc):.4f} "
                      f"range={max(seed_soc) - min(seed_soc):.4f}"]
    # per-instance planner runs
    lines += ["", "## Planner runs (all 8 instances, honest metrics)", "",
              "| run | success | soc_normalized (solved) | mean wall s | per-instance soc |", "|---|---|---|---|---|"]
    for path in sorted(glob.glob(str(RT / "runs" / "*.json"))):
        d = json.loads(Path(path).read_text())
        for key, m in d["methods"].items():
            rows = m["instances"]
            solved = [x for x in rows if x["success"]]
            pool = solved or rows
            soc = statistics.fmean(x["soc_normalized"] for x in pool) if pool else None
            wt = statistics.fmean(x.get("wall_time_s", 0) for x in rows) if rows else None
            lines.append(
                f"| {Path(path).stem}{'' if d.get('complete') else ' (incomplete)'} | "
                f"{len(solved)}/{len(rows)} | {fmt(soc)} | {fmt(wt, 1)} | "
                + ", ".join(f"{x['soc_normalized']:.2f}{'' if x['success'] else 'F'}" for x in rows) + " |"
            )
    (RT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
