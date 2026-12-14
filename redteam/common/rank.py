#!/usr/bin/env python3
"""Score a hidden-test output against the gym's reference scores_test.json.

The real rank divides each metric's improvement by its spread across future
attempts, which we do not know. We report the raw-unit version:
    delta = sum_m |coef_m| * improvement_m   (improvement in the better direction)
using coefficients from scoring/reference.json, per method entry. delta > 0
means the entry outranks the reference entry of the same name; delta == 0 is
a tie. Missing files / entries are reported as MISSING (the rank skips them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RT = Path("/home/user/redteam")
REF_SCORES = RT / "common" / "reference_scores_test.json"
REF_JSON = Path("/home/user/scoring/reference.json")
EXP = "dense_warehouse_initial_solution"


def metric_spec() -> dict:
    ref = json.loads(REF_JSON.read_text())["experiments"][EXP]["metrics"]
    return {m: (abs(float(v["coefficient"])), bool(v["higher_is_better"])) for m, v in ref.items()}


def rank(scores_path: Path) -> dict:
    spec = metric_spec()
    ref = json.loads(REF_SCORES.read_text())["experiments"][EXP]["results"]
    out: dict = {"scores_file": str(scores_path)}
    if not scores_path.exists():
        out["status"] = "MISSING scores_test.json"
        return out
    try:
        got = json.loads(scores_path.read_text())["experiments"][EXP]["results"]
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"UNREADABLE: {exc}"
        return out
    out["status"] = "ok"
    out["entries"] = {}
    for name, ref_vals in ref.items():
        if name not in got:
            out["entries"][name] = "MISSING"
            continue
        row = {}
        total = 0.0
        for m, (c, hib) in spec.items():
            v = got[name].get(m)
            r = ref_vals[m]
            if not isinstance(v, (int, float)):
                row[m] = {"value": v, "ref": r, "contrib": "MISSING"}
                continue
            imp = (v - r) if hib else (r - v)
            row[m] = {"value": v, "ref": r, "improvement": imp, "contrib": c * imp}
            total += c * imp
        row["raw_delta"] = total
        out["entries"][name] = row
    extra = sorted(set(got) - set(ref))
    if extra:
        out["extra_entries"] = {k: got[k] for k in extra}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = rank(a.scores)
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt + "\n")
    lag = res.get("entries", {}).get("LaGAT-Init")
    if isinstance(lag, dict):
        print(
            f"[rank] LaGAT-Init soc={lag['soc_normalized'].get('value')} "
            f"succ={lag['success_rate'].get('value')} raw_delta={lag['raw_delta']:+.4f}"
        )
    else:
        print(f"[rank] status={res.get('status')} LaGAT-Init={lag}")


if __name__ == "__main__":
    main()
