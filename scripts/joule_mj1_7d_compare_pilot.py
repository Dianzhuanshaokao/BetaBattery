"""Describe RPT100 full-discharge Q–V agreement for one completed 7D pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from calibration.sbi_0p1c_observation import encode_qv, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _simulated_rpt100_qv(archive) -> tuple[np.ndarray, np.ndarray]:
    capacity = []
    voltage = []
    for step in range(2):
        q_key = f"rpt100_step_{step}_discharge_capacity_ah"
        v_key = f"rpt100_step_{step}_terminal_voltage_v"
        q = np.asarray(archive[q_key], dtype=np.float64).reshape(-1)
        v = np.asarray(archive[v_key], dtype=np.float64).reshape(-1)
        if q.shape != v.shape or q.size < 2 or not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError(f"RPT100 step {step} has incomplete finite Q–V values")
        if step == 1 and capacity and np.isclose(q[0], capacity[-1][-1], rtol=0, atol=1e-10):
            q, v = q[1:], v[1:]
        capacity.append(q)
        voltage.append(v)
    q = np.concatenate(capacity)
    v = np.concatenate(voltage)
    q -= q[0]
    if not np.isclose(q[0], 0.0, rtol=0, atol=1e-12) or np.any(np.diff(q) <= 0):
        raise ValueError("completed RPT100 simulated discharge capacity is not strictly increasing")
    return q, v


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/sbi_0p1c_physical_prior.json")
    args = parser.parse_args()
    pilot_dir = args.pilot_dir.resolve()
    report_path = pilot_dir / "rpt100_qv_comparison.json"
    if report_path.exists():
        raise FileExistsError(f"comparison already exists: {report_path}")
    summary = json.loads((pilot_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("rpt100", {}).get("status") != "completed":
        raise ValueError("RPT100 was not completed; no Q–V comparison is allowed")
    trajectories = pilot_dir / "trajectories.npz"
    if _sha256(trajectories) != summary.get("trajectories_sha256"):
        raise ValueError("pilot trajectories differ from the published summary")
    obs_root = args.data_root / "LG_MJ1/observations/cell_1/rpt_100"
    obs_path = obs_root / "observation_qv.npy"
    obs_report = json.loads((obs_root / "report.json").read_text(encoding="utf-8"))
    if (
        obs_report.get("cell_id") != 1
        or obs_report.get("nominal_checkpoint_cycles") != 100
        or obs_report.get("source_member") != "D/D_1.csv"
        or _sha256(obs_path) != obs_report.get("observation_sha256")
    ):
        raise ValueError("RPT100 source observation lineage is invalid")
    measured = np.load(obs_path, allow_pickle=False)
    if measured.shape != (100, 2) or measured.dtype != np.float32:
        raise ValueError("registered measured Q–V shape or dtype changed")
    with np.load(trajectories, allow_pickle=False) as archive:
        q, v = _simulated_rpt100_qv(archive)
    encoded = encode_qv(q, v, load_config(args.config))
    voltage_residual_v = (encoded[:, 1].astype(float) - measured[:, 1].astype(float)) * 1.7
    report = {
        "status": "descriptive_qv_comparison_only",
        "cell_id": 1,
        "rpt_cycle": 100,
        "pilot_summary_sha256": _sha256(pilot_dir / "summary.json"),
        "simulated_qv_points": int(q.size),
        "simulated_discharge_capacity_ah": float(q[-1]),
        "measured_discharge_capacity_ah": float(measured[-1, 0] * 3.5),
        "capacity_difference_ah": float(q[-1] - measured[-1, 0] * 3.5),
        "voltage_rms_v": float(np.sqrt(np.mean(voltage_residual_v**2))),
        "voltage_max_abs_v": float(np.max(np.abs(voltage_residual_v))),
        "source_member": "D/D_1.csv",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "assumed_100_cycle_mechanistic_state": True,
    }
    temporary = pilot_dir / ".rpt100_qv_comparison.pending"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, report_path)
    print(json.dumps({"report": str(report_path), "voltage_rms_v": report["voltage_rms_v"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
