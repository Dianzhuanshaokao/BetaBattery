#!/usr/bin/env python3
"""Plot causal mechanical-LAM damage drivers extracted from Issue #39 continuous runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_weibull_trajectory import extract_mechanical_lam_history  # noqa: E402

PALETTE = {"u0_uniform_k0": "#257de0", "t1_twin_r1": "#f47230", "t2_twin_r4": "#00b894", "t3_twin_lambda3": "#f2a600", "u3_uniform_lambda3": "#ee7fac"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weibull-json", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        print("refusing to overwrite", output)
        return 3
    entries = [json.loads(Path(p).expanduser().resolve().read_text(encoding="utf-8")) for p in args.weibull_json]
    fig, axes = plt.subplots(1, len(entries), figsize=(5.0 * len(entries), 4.2), sharey=False)
    if len(entries) == 1:
        axes = [axes]
    for ax, payload in zip(axes, entries):
        run_dir = Path(payload["run_dir"])
        checkpoint = json.loads(Path(payload["checkpoint"]).read_text(encoding="utf-8"))
        initial = float(checkpoint["mechanical_lam_increment_mol"])
        start = int(payload["start_cycle"])
        for arm in ("u0_uniform_k0", "t1_twin_r1", "t3_twin_lambda3", "u3_uniform_lambda3"):
            state_dir = run_dir / "states" / arm
            if not state_dir.is_dir():
                continue
            history, _ = extract_mechanical_lam_history(
                state_dir, cell_id=int(payload["cell_id"]), initial_lam_mol=initial,
                start_cycle=start, reference_scale=1.0,
            )
            cycles, damage = history.cumulative_damage()
            label = arm
            lw = 2.2 if arm in ("t3_twin_lambda3", "u3_uniform_lambda3") else 1.3
            ls = "--" if arm == "u3_uniform_lambda3" else ("--" if arm == "t1_twin_r1" else "-")
            ax.plot(cycles, damage, lw=lw, ls=ls, color=PALETTE[arm], label=label)
        ax.set_title(f"{payload['lineage_tier']} | cell {payload['cell_id']} | {payload['protocol_history']}", fontsize=9)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Cumulative mechanical LAM driver D (mol)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.legend(fontsize=7, frameon=False)
        comp = payload.get("arm_comparisons", {}).get("t3_vs_u3", {})
        if comp:
            ax.text(0.03, 0.97, f"T3/U3 total D ratio = {comp['total_damage_ratio']:.8f}", transform=ax.transAxes, va="top", fontsize=7)
    fig.suptitle("Issue #39 causal mechanical-LAM driver histories (RPT100-conditioned; cycles101-339)", fontsize=10)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
    print(json.dumps({"status": "completed", "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
