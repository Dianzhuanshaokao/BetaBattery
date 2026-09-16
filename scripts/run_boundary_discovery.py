#!/usr/bin/env python3
"""Run the deterministic Route A Gate 2A PyBaMM boundary matrix."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from degradation.boundary_discovery import (  # noqa: E402
    build_boundary_cases,
    build_low_ambient_boundary_cases,
    summarize_boundary_arrays,
)
from degradation.data_factory import (  # noqa: E402
    SingleChargeOutcome,
    TransitionDatasetFactory,
    simulate_single_charge_transition,
)
from degradation.transition_audit import audit_transition_arrays  # noqa: E402


def _run_case(case: Any, capacity_ah: float, ambient_temperature_k: float) -> dict[str, Any]:
    """Run one case and return a serializable success/failure record."""

    try:
        outcome = simulate_single_charge_transition(
            state=case.state,
            action=case.action,
            use_mock=False,
            nominal_capacity_ah=capacity_ah,
            v_upper=4.2,
            v_lower=2.7,
            soc_intervals=(0.2, 0.2, 0.2, 0.2),
            i_cut_fixed_a=0.15,
            ambient_temperature_k=ambient_temperature_k,
        )
        return {"case": case, "outcome": outcome, "error": None}
    except Exception as exc:  # noqa: BLE001 - failure is recorded in the manifest
        return {
            "case": case,
            "outcome": None,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


def _case_record(case: Any, outcome: SingleChargeOutcome | None, error: dict[str, str] | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "case_id": case.case_id,
        "regime": case.regime,
        "state": case.state.to_dict(),
        "action": case.action.to_dict(),
        "status": "success" if outcome is not None else "failed",
    }
    if outcome is None:
        record["error"] = error or {"type": "UnknownError", "message": "unknown case failure"}
        return record
    record.update(
        {
            "diagnostics": {key: float(value) for key, value in outcome.diagnostics.items()},
            "risks": {
                "life_damage": float(outcome.risks.life_damage),
                "plating_risk": float(outcome.risks.plating_risk),
                "thermal_risk": float(outcome.risks.thermal_risk),
            },
            "constraints": {
                "time_violation": float(outcome.constraints.time_violation),
                "temperature_violation": float(outcome.constraints.temperature_violation),
                "voltage_violation": float(outcome.constraints.voltage_violation),
                "plating_violation": float(outcome.constraints.plating_violation),
            },
            "privileged_obs": {
                key: float(value) for key, value in (outcome.priv_obs or {}).items()
            },
        }
    )
    return record


def _resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Route A Gate 2A P2D boundary matrix")
    parser.add_argument(
        "--output",
        default="results/transition_data/route_a_gate2a_boundary.npz",
        help="Output NPZ containing successful transition arrays",
    )
    parser.add_argument(
        "--manifest",
        default="results/transition_data/route_a_gate2a_boundary_manifest.json",
        help="JSON manifest with per-case results and gate decision",
    )
    parser.add_argument("--jobs", type=int, default=1, help="Parallel PyBaMM workers")
    parser.add_argument("--capacity-ah", type=float, default=0.74, help="Nominal cell capacity in Ah")
    parser.add_argument(
        "--case-set",
        choices=("gate2a", "low-ambient"),
        default="gate2a",
        help="Deterministic case matrix to execute",
    )
    parser.add_argument(
        "--ambient-temperature-k",
        type=float,
        default=None,
        help="Ambient temperature passed to PyBaMM; defaults to 298.15 K or 283.15 K for low-ambient",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    output_path = _resolve_project_path(args.output)
    manifest_path = _resolve_project_path(args.manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if args.case_set == "low-ambient":
        ambient_temperature_k = 283.15 if args.ambient_temperature_k is None else args.ambient_temperature_k
        cases = build_low_ambient_boundary_cases(ambient_temperature_k)
        case_set_label = "route_a_gate2a_low_ambient"
    else:
        ambient_temperature_k = 298.15 if args.ambient_temperature_k is None else args.ambient_temperature_k
        cases = build_boundary_cases()
        case_set_label = "route_a_gate2a"
    if not np.isfinite(ambient_temperature_k) or ambient_temperature_k <= 0.0:
        parser.error("--ambient-temperature-k must be finite and greater than 0 K")
    started = time.time()
    print(
        f"Running {len(cases)} deterministic {case_set_label} PyBaMM cases "
        f"at ambient {ambient_temperature_k:.2f} K with {args.jobs} worker(s)"
    )
    if args.jobs > 1:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=args.jobs, verbose=10)(
            delayed(_run_case)(case, args.capacity_ah, ambient_temperature_k) for case in cases
        )
    else:
        results = [_run_case(case, args.capacity_ah, ambient_temperature_k) for case in cases]

    successful = [item["outcome"] for item in results if item["outcome"] is not None]
    failed = [item for item in results if item["outcome"] is None]
    factory = TransitionDatasetFactory(nominal_capacity_ah=args.capacity_ah, use_mock=False)
    arrays: dict[str, np.ndarray] | None = None
    audit: dict[str, Any] | None = None
    boundary_summary: dict[str, Any] | None = None
    audit_error: str | None = None
    if successful:
        arrays = factory.dataset_to_arrays(successful)
        factory.save_dataset(successful, output_path)
        try:
            audit = audit_transition_arrays(arrays)
            boundary_summary = summarize_boundary_arrays(
                arrays["diagnostics"], arrays["risks"], arrays["priv_obs"]
            )
        except Exception as exc:  # noqa: BLE001 - captured for fail-closed manifest
            audit_error = f"{type(exc).__name__}: {exc}"
    else:
        np.savez_compressed(
            output_path,
            states=np.empty((0, 10), dtype=np.float32),
            actions=np.empty((0, 4), dtype=np.float32),
            next_states=np.empty((0, 10), dtype=np.float32),
            diagnostics=np.empty((0, 3), dtype=np.float32),
            risks=np.empty((0, 3), dtype=np.float32),
            priv_obs=np.empty((0, 6), dtype=np.float32),
        )

    success_rate = len(successful) / len(cases)
    manifest: dict[str, Any] = {
        "schema_version": "route-a-gate2a-v1",
        "gate": "Route A Gate 2A low-ambient extension" if args.case_set == "low-ambient" else "Route A Gate 2A",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": {
            "action_dim": 4,
            "action_low": [0.5, 0.5, 0.5, 0.4],
            "action_high": [3.0, 2.5, 2.0, 1.5],
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
            "v_upper_v": 4.2,
            "i_cut_fixed_a": 0.15,
            "ambient_temperature_k": ambient_temperature_k,
            "temperature_limit_k": 318.15,
            "tau_ref_h": 1.15,
            "tau_tolerance_h": 0.08,
        },
        "case_matrix": {
            "regimes": list(dict.fromkeys(case.regime for case in cases)),
            "case_set": args.case_set,
            "ambient_temperature_k": ambient_temperature_k,
            "cases_expected": len(cases),
            "cases_succeeded": len(successful),
            "cases_failed": len(failed),
            "solver_success_rate": success_rate,
            "elapsed_seconds": time.time() - started,
        },
        "audit": audit,
        "boundary_summary": boundary_summary,
        "audit_error": audit_error,
        "safety_excitation_pass": bool(
            boundary_summary is not None and boundary_summary["safety_excitation_pass"]
        ),
        "formal_training_release": False,
        "failures": [_case_record(item["case"], None, item["error"]) for item in failed],
        "cases": [
            _case_record(item["case"], item["outcome"], item["error"])
            for item in results
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(f"Saved successful transitions to {output_path}")
    print(f"Saved Gate 2A manifest to {manifest_path}")
    print(f"Solver success rate: {success_rate:.1%} ({len(successful)}/{len(cases)})")
    if audit_error:
        print(f"FAIL: transition audit failed: {audit_error}")
        return 1
    if success_rate < 0.90:
        print("FAIL: solver success rate is below the 90% Gate 2A threshold")
        return 1
    if boundary_summary is None or not boundary_summary["safety_excitation_pass"]:
        print(
            "STOP: structural data generation passed, but both signs of plating "
            "overpotential and a non-zero plating-risk label were not observed"
        )
        return 2
    print("PASS: Gate 2A boundary excitation and structural audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
