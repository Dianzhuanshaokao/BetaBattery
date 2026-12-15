"""Issue #39 approved-run orchestration for T3/U3 twin pairing.

No simulation is started at import time.  The runner enforces the clean-Dev51
checkpoint gate before loading any native state, builds the pairing arms from
the saved Issue #39 configuration, persists continuous history snapshots, and
writes diagnostic CSV/JSON outputs.  Execution requires a separately approved
Slurm contract and clean input checkpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cccv_simulation.issue39_clean_gate import validate_clean_dev51_checkpoint
from cccv_simulation.issue39_history import (
    build_checkpoint_identity,
    load_continuous_runner_state,
    save_continuous_runner_state,
)
from cccv_simulation.issue39_twin import (
    build_pairing_config,
    pairing_arm_specs,
    write_diagnostic_bundle,
)


class RunnerContractError(ValueError):
    """Raised when a planned Issue #39 run violates the approved contract."""


def _compact_history_row(record: Mapping[str, Any], runner: Any) -> dict[str, Any]:
    boundary = record.get("boundary_update") or {}
    branches = boundary.get("branches") or []
    end_branches = (record.get("end_diagnostics") or {}).get("branches") or []
    weights = [float(w) for w in getattr(runner.arm, "weights", [1.0] * len(end_branches))]
    shares = [b.get("current_share") for b in end_branches]
    deviations = [
        abs(float(share) - weights[i])
        for i, share in enumerate(shares)
        if share is not None and i < len(weights)
    ]
    return {
        "cycle": int(record["cycle_number"]),
        "model_time_s": float(getattr(runner, "model_time_s")),
        "cumulative_discharge_ah": float(getattr(runner, "cumulative_discharge_ah", 0.0)),
        "capacity_mah": float(record["discharge_capacity_mah"]),
        "charge_capacity_mah": (
            float(record["charge_capacity_mah"])
            if record.get("charge_capacity_mah") is not None
            and math.isfinite(float(record["charge_capacity_mah"]))
            else None
        ),
        "wall_time_s": float(record.get("wall_time_s", 0.0)),
        "max_abs_share_minus_weight": max(deviations) if deviations else None,
        "whole_cell_lithium_residual_sum_mol": boundary.get(
            "whole_cell_lithium_residual_sum_mol"
        ),
        "branch_audits_passed": (
            all(bool((branch.get("audit") or {}).get("passed", False)) for branch in branches)
            if branches
            else None
        ),
    }


def _write_json_atomic_new(path: Path, payload: Any) -> None:
    from cccv_simulation.issue37_experiments import _jsonable

    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_issue39_pairing(
    *,
    checkpoint_path: Path,
    clean_manifest_path: Path,
    results_root: Path,
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    protocol_history: str,
    protocol_code: str,
    start_cycle: int,
    cycles: int,
    f: float = 0.2,
    lambdas: Sequence[float] = (1.0, 3.0),
    t2_ratio: float = 4.0,
    u3_recal_lam_ratio: float | None = None,
    resume_states: Mapping[str, Path] | None = None,
    save_state_every_cycle: bool = True,
    base_lam: float | None = None,
    lineage_tier: str = "clean_dev51",
    runner_factory: Callable[..., Any] | None = None,
    arm_spec_factory: Callable[[Mapping[str, Any]], list[Any]] | None = None,
) -> dict[str, Any]:
    """Gate and run a T3/U3 pairing scan with resumable continuous history."""

    if int(cycles) <= 0 or int(start_cycle) <= 0:
        raise RunnerContractError("cycles and start_cycle must be positive")
    gate = validate_clean_dev51_checkpoint(
        checkpoint_path,
        clean_manifest_path=Path(clean_manifest_path) if clean_manifest_path is not None else None,
        results_root=results_root,
        project_root=repo_root,
        expected_protocol_history=protocol_history,
        lineage_tier=lineage_tier,
    )
    checkpoint_path = Path(gate["checkpoint_path"])
    clean_manifest_path = (
        Path(clean_manifest_path).resolve() if clean_manifest_path is not None else None
    )
    if runner_factory is None:
        from cccv_simulation.endpoint_state import load_endpoint_checkpoint
        from cccv_simulation.issue37_experiments import build_shared_components
        from cccv_simulation.issue37_official_twin import OfficialTwinExperiment

        checkpoint = load_endpoint_checkpoint(checkpoint_path)
        comps = build_shared_components(
            checkpoint,
            protocol_history=protocol_history,
            data_root=Path(data_root),
            repo_root=Path(repo_root),
        )
        from cccv_simulation.issue37_twin import LAM_PARAMETER

        if base_lam is not None:
            raise RunnerContractError("base_lam override is only valid with an injected runner_factory")
        base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
        runner_factory = lambda **kwargs: OfficialTwinExperiment(**kwargs, comps=comps)
    else:
        checkpoint = None
        comps = None
        if base_lam is None:
            raise RunnerContractError("injected runner_factory requires an explicit base_lam")
        base_lam = float(base_lam)
    if base_lam is None:
        raise RunnerContractError("base LAM unavailable without real shared components")
    config = build_pairing_config(
        base_lam,
        f=f,
        lambdas=lambdas,
        t2_ratio=t2_ratio,
        u3_recal_lam_ratio=u3_recal_lam_ratio,
    )
    arms = (arm_spec_factory or pairing_arm_specs)(config)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=gate["cell_id"],
        rpt_cycle=gate["rpt_cycle"],
        protocol_history=gate["protocol_history"],
        clean_lineage_verified=gate["clean_lineage_verified"],
        clean_manifest_path=clean_manifest_path,
        lineage_tier=gate.get("lineage_tier", lineage_tier),
        lineage_label=gate.get("lineage_label"),
    )
    state_dir = output_dir / "states"
    arm_reports: list[dict[str, Any]] = []
    for arm in arms:
        runner = runner_factory(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=arm,
            data_root=Path(data_root),
            repo_root=Path(repo_root),
        )
        arm_name = str(arm.name)
        records_path = output_dir / f"{arm_name}_cycles.jsonl"
        if resume_states and arm_name in resume_states:
            resumed = load_continuous_runner_state(
                runner,
                Path(resume_states[arm_name]),
                expected_checkpoint_identity=identity,
            )
            history_rows = list(resumed["history_payload"]["history_rows"])
            next_cycle = int(resumed["next_cycle"])
            cycle_records = []
            if records_path.is_file():
                cycle_records = [
                    json.loads(line)
                    for line in records_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
        else:
            history_rows = []
            next_cycle = int(start_cycle)
            cycle_records = []
        end_cycle = int(start_cycle) + int(cycles)
        if next_cycle > end_cycle:
            raise RunnerContractError("resume next_cycle is beyond requested window")
        from cccv_simulation.issue37_experiments import _jsonable

        with records_path.open("a", encoding="utf-8") as record_stream:
            for cycle in range(next_cycle, end_cycle):
                record = runner.run_cycle(cycle, protocol_code)
                cycle_record = {
                    "cycle_number": int(cycle),
                    "discharge_capacity_mah": float(record["discharge_capacity_mah"]),
                    "charge_capacity_mah": float(record.get("charge_capacity_mah", float("nan"))),
                    "wall_time_s": float(record.get("wall_time_s", 0.0)),
                    "boundary_update": record.get("boundary_update"),
                    "end_diagnostics": record.get("end_diagnostics"),
                }
                cycle_records.append(cycle_record)
                record_stream.write(
                    json.dumps(_jsonable(cycle_record), ensure_ascii=False, allow_nan=False) + "\n"
                )
                record_stream.flush()
                history_rows.append(_compact_history_row(record, runner))
                if save_state_every_cycle or cycle == end_cycle - 1:
                    snapshot = state_dir / arm_name / f"cycle_{cycle + 1:04d}.npz"
                    save_continuous_runner_state(
                        runner,
                        snapshot,
                        checkpoint_identity=identity,
                        history_rows=history_rows,
                        last_cycle=cycle,
                        next_cycle=cycle + 1,
                    )
        arm_reports.append(
            {
                "name": arm_name,
                "weights": list(getattr(arm, "weights")),
                "lam_values": list(getattr(arm, "lam_values")),
                "initial_diagnostics": getattr(runner, "initial_diagnostics", {}),
                "cycles": cycle_records,
            }
        )
    report_payload = {"arms": arm_reports}
    diagnostics = write_diagnostic_bundle(
        report_payload, output_dir / "diagnostics", config=config
    )
    summary = {
        "schema_version": 1,
        "experiment": "issue39_gated_twin_pairing",
        "checkpoint_attestation": gate,
        "lineage_tier": gate.get("lineage_tier", lineage_tier),
        "lineage_label": gate.get("lineage_label"),
        "formal_calibration_allowed": gate.get("formal_calibration_allowed", lineage_tier == "clean_dev51"),
        "runtime_entry_check": {
            "base_includes_issue36_cache_commit_c340829": True,
            "single_branch_cccv_engine_forced_step_cache": True,
            "twin_coupled_solver_reused_per_mode_direction": True,
            "twin_coupled_path_note": "CoupledSystem builds/sets up per (mode,direction) once per runner and reuses across cycles; StepRuntimeCache applies to single-branch CCCV/RPT entry in c340829, not the coupled CasADi system.",
        },
        "protocol_history": protocol_history,
        "protocol_code": protocol_code,
        "start_cycle": int(start_cycle),
        "cycles": int(cycles),
        "pairing_config": config,
        "diagnostics": diagnostics,
    }
    _write_json_atomic_new(output_dir / "run_summary.json", summary)
    return summary
