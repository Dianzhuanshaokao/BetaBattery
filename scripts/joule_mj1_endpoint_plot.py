"""Render the endpoint validation evidence already saved under results/MSCC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _decode_qv(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return values[:, 0] * 3.5, values[:, 1] * 1.7 + 2.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    summary_path = run_dir / "validation_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = _load_json(summary_path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    cycles, capacity, charge_time = [], [], []
    for path in sorted(run_dir.glob("m_cycle_*.json")):
        try:
            record = _load_json(path)
            steps = record["forward"]["step_results"]
            cycles.append(int(record["cycle_number"]))
            capacity.append(abs(sum(float(s["discharge_capacity_change_ah"]) for s in steps if s.get("direction") == "discharge")))
            charge_time.append(sum(float(s["end_time_s"]) - float(s["start_time_s"]) for s in steps if s.get("direction") == "charge") / 3600.0)
        except Exception:
            continue
    if cycles:
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(cycles, capacity, color="tab:blue")
        ax1.set_xlabel("cycle")
        ax1.set_ylabel("discharge capacity [Ah]", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(cycles, charge_time, color="tab:orange")
        ax2.set_ylabel("charge time [h]", color="tab:orange")
        ax1.set_title("100→200 interval: per-cycle discharge capacity and charge time")
        fig.tight_layout()
        fig.savefig(plot_dir / "interval_cycle_capacity_time.png", dpi=150)
        plt.close(fig)

    qv_path = run_dir / "rpt200_batch_18_trajectory.npz"
    observed_path = data_root / "LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy"
    if qv_path.is_file() and observed_path.is_file():
        with np.load(qv_path, allow_pickle=False) as archive:
            q = np.concatenate([archive[f"rpt200_batch_18_step_{i}_discharge_capacity_ah"] for i in (0, 1)])
            v = np.concatenate([archive[f"rpt200_batch_18_step_{i}_terminal_voltage_v"] for i in (0, 1)])
        q = q - q[0]
        observed = np.load(observed_path, allow_pickle=False)
        obs_q, obs_v = _decode_qv(observed)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(obs_q, obs_v, label="observed RPT200 (encoded)")
        ax.plot(q, v, label="interval model RPT200 0.1C")
        ax.set_xlabel("discharge capacity [Ah]")
        ax.set_ylabel("terminal voltage [V]")
        ax.legend(fontsize=8)
        ax.set_title("RPT200 0.1C Q–V (interval stage; not endpoint correction)")
        fig.tight_layout()
        fig.savefig(plot_dir / "rpt200_interval_qv.png", dpi=150)
        plt.close(fig)

    cycle = summary.get("continuation", {}).get("mscc_cycle")
    if cycle:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        offset = 0.0
        for trace in cycle.get("trajectory", []):
            step = trace.get("step_result") or {}
            t = step.get("time_s")
            if t is None:
                continue
            t = np.asarray(t, dtype=float) + offset
            offset = float(t[-1]) if t.size else offset
            v = step.get("terminal_voltage_v")
            i = step.get("current_a")
            label = trace.get("phase")
            if v is not None:
                axes[0].plot(t, v, label=label)
            if i is not None:
                axes[1].plot(t, i, label=label)
        axes[0].set_ylabel("terminal voltage [V]")
        axes[1].set_ylabel("current [A]")
        axes[1].set_xlabel("model time [s]")
        if axes[0].lines:
            axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plot_dir / "mscc_cycle_voltage_current.png", dpi=150)
        plt.close(fig)
    print(json.dumps({"status": "plots_written", "plot_dir": str(plot_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
