#!/usr/bin/env python
"""11D one-at-a-time sensitivity around one record's posterior mean.

Each array task handles one of the 11 parameters and evaluates five levels
(mean, +-1 sd, +-2 sd, clipped to the registered prior box). For every level the
DFN forward is solved and the Q-V RMSE against the measured 0.1C record is
recorded. Outputs go to results/kaiti_sensitivity/11d/out/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
sys.path.insert(0, str(ROOT / "src"))

from calibration.sbi_0p1c_simulation import run_dfn, qv_pair_metrics  # noqa: E402

CELL = 45
RPT = 100
LEVELS = (-2, -1, 0, 1, 2)


def load_config():
    prior = json.load(open(ROOT / "configs/sbi_0p1c_prior.json"))
    sim = json.load(open(ROOT / "configs/sbi_0p1c_simulation.json"))
    config = dict(prior)
    config["solver"] = sim["solver"]
    config["output_period_s"] = sim["output_period_s"]
    return config


def record_index():
    import csv

    rows = list(csv.DictReader(open(ROOT / "results/11D/closed_loop/metrics.csv")))
    matches = [k for k, r in enumerate(rows)
               if r["label"] == "posterior_mean" and int(r["cell_id"]) == CELL
               and int(r["nominal_checkpoint_cycles"]) == RPT]
    if len(matches) != 1:
        raise RuntimeError(f"expected one posterior_mean row for cell {CELL} RPT {RPT}")
    return rows, int(rows[matches[0]]["index"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", type=int, required=True)
    args = ap.parse_args()

    config = load_config()
    pilot = {"solver": config["solver"], "output_period_s": config["output_period_s"]}
    params = config["prior"]["parameters"]
    name = params[args.param]["name"]
    low, high = float(params[args.param]["low"]), float(params[args.param]["high"])

    posterior = np.load(ROOT / "results/11D/closed_loop/posterior_summary.npz")
    rows, metrics_row = record_index()
    positions = np.flatnonzero(np.asarray(posterior["index"], dtype=int) == metrics_row)
    if positions.size != 1:
        raise RuntimeError(f"posterior_summary has no unique row for metrics row {metrics_row}")
    row = int(positions[0])
    base = posterior["posterior_mean"][row].astype(float)
    sd = posterior["posterior_std"][row].astype(float)
    measured = np.load(ROOT / "results/11D/closed_loop/simulated_qv.npz",
                       allow_pickle=True)[f"{CELL}_{RPT}_measured"]

    out = ROOT / "results/kaiti_sensitivity/11d/out" / f"param_{args.param:02d}"
    out.mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        coords = base.copy()
        coords[args.param] = float(np.clip(base[args.param] + level * sd[args.param], low, high))
        record = {
            "param_index": args.param, "param_name": name, "level": level,
            "coordinate": float(coords[args.param]), "baseline": float(base[args.param]),
            "sd": float(sd[args.param]), "cell_id": CELL, "rpt": RPT,
            "posterior_row": int(row), "metrics_row": str(metrics_row),
        }
        try:
            result = run_dfn(coords, config, pilot)
            metrics = qv_pair_metrics(measured, result["observation"], config)
            record.update({"status": "completed", **metrics})
        except Exception as error:  # forward failures are part of the result
            record.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        path = out / f"level_{level:+d}.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({k: record[k] for k in ("param_index", "level", "status")}, ensure_ascii=False),
              flush=True)


if __name__ == "__main__":
    main()
