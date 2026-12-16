#!/usr/bin/env python
"""Build 35 one-at-a-time 7D candidate specs for cell 1, RPT 100->200.

Base vector: the completed candidate_0000 of that interval. Each of the seven
parameters is moved by -0.30, -0.15, 0, +0.15, +0.30 in log10 (clipped to the
registered prior bounds) while the others stay fixed.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
BASE = ROOT / ("results/7D/interval_campaign/formal_seed7_8_per_interval_corrected/"
               "candidates/cell_1/rpt_100_200/candidate_0000/candidate.json")
MARGINS = ROOT / "configs/internal/joule_mj1_7d_prior_margins.json"
OUT = ROOT / "results/kaiti_sensitivity/7d"
CELL, START, END = 1, 100, 200
LEVELS = (-0.30, -0.15, 0.0, 0.15, 0.30)


def main():
    base = np.asarray(json.load(open(BASE))["theta_log10"], dtype=float)
    assert base.shape == (7,)
    margins = json.load(open(MARGINS))
    names = [m["name"] for m in margins]
    bounds = [m["bounds"] for m in margins]

    specs = OUT / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    manifest = []
    candidate_id = 900
    for k in range(7):
        for level in LEVELS:
            theta = base.copy()
            theta[k] = float(np.clip(base[k] + level, bounds[k][0], bounds[k][1]))
            spec = {
                "task_id": candidate_id,
                "candidate_id": candidate_id,
                "cell_id": CELL,
                "start_rpt_cycle": START,
                "end_rpt_cycle": END,
                "theta_log10": theta.tolist(),
                "candidate_role": "explicit_prior_draw",
                "candidate_source": "one_at_a_time_perturbation_of_candidate_0000",
                "proposal": f"theta[{k}] {level:+.2f} in log10",
                "forward_dir": f"cell_{CELL}/rpt_{START}_{END}/candidate_{candidate_id:04d}",
            }
            (specs / f"spec_{candidate_id - 900:02d}.json").write_text(
                json.dumps(spec, indent=2) + "\n")
            manifest.append({"spec": f"spec_{candidate_id - 900:02d}.json",
                             "param_index": k, "param_name": names[k], "level": level,
                             "candidate_id": candidate_id})
            candidate_id += 1
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("specs", len(manifest), "levels", LEVELS)
    for k in range(7):
        print(k, names[k], "base", round(base[k], 2), "bounds", bounds[k])


if __name__ == "__main__":
    main()
