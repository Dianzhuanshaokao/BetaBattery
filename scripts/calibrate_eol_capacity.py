#!/usr/bin/env python3
"""Calibrate one frozen effective electrode width for Gate 2B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from degradation.capacity_calibration import calibrate_effective_width
from degradation.eol_backend import PyBaMMCycleBackend, SolverProfile
from degradation.eol_inventory import EOLTrajectorySpec
from lifecycle.contracts import LifecycleAction, LifecycleState


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "route_a_gate2b_eol_6000.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "transition_data"
        / "gate2b_eol_6000"
        / "capacity_calibration.json",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    calibration = config["capacity_calibration"]
    evaluations: list[dict[str, float]] = []

    def capacity_at_width(width_m: float) -> float:
        candidate_config = dict(config)
        candidate_config["effective_electrode_width_m"] = float(width_m)
        temperature_k = float(calibration["reference_temperature_k"])
        action = LifecycleAction.from_array(calibration["reference_action"])
        spec = EOLTrajectorySpec(
            matrix_index=-1,
            trajectory_id=-1,
            simulation_attempt_id="capacity-calibration",
            stratum_index=-1,
            local_index=-1,
            ambient_temperature_k=temperature_k,
            protocol_family=str(calibration["reference_protocol_family"]),
            action=action,
            sampler="capacity_calibration",
        )
        result = PyBaMMCycleBackend(candidate_config).run_cycle(
            spec,
            LifecycleState(100.0, 0.03, temperature_k, 0.0),
            solver_profile=SolverProfile.IDAKLU_DEFAULT,
        )
        capacity = float(result.discharge_capacity_ah)
        evaluations.append({"effective_electrode_width_m": float(width_m), "capacity_ah": capacity})
        print(json.dumps(evaluations[-1], sort_keys=True), flush=True)
        return capacity

    result = calibrate_effective_width(
        capacity_fn=capacity_at_width,
        target_ah=float(config["nominal_capacity_ah"]),
        bounds_m=tuple(float(value) for value in calibration["effective_width_bounds_m"]),
        relative_tolerance=float(calibration["relative_tolerance"]),
        max_iterations=int(calibration["max_iterations"]),
    )
    artifact = {
        "schema_version": "route-a-gate2b-capacity-calibration-v1",
        "input_config": str(config_path),
        "input_config_sha256": _sha256(config_path),
        "solver_profile": SolverProfile.IDAKLU_DEFAULT.value,
        "reference_temperature_k": float(calibration["reference_temperature_k"]),
        "reference_protocol_family": str(calibration["reference_protocol_family"]),
        "reference_action": [float(value) for value in calibration["reference_action"]],
        "result": result.to_dict(),
        "evaluations": evaluations,
    }
    _atomic_write_json(args.output.resolve(), artifact)
    print(json.dumps({"output": str(args.output.resolve()), **result.to_dict()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
