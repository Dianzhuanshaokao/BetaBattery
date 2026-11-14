#!/usr/bin/env python
"""Run the cell 1 RPT200 endpoint correction with a multi-cycle MSCC schedule.

This CLI is the thin wrapper around ``joule_mj1_endpoint_continuation``. It
loads the saved RPT200 full-charge checkpoint, assembles the existing explicit
endpoint correction target with the fixed 11D/7D interval candidate, runs the
RPT200 tail and the 0.5C preparation once, and executes the caller-supplied
per-cycle action schedule. It never retries or replaces a failed candidate.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import importlib.util
import json
import os
from pathlib import Path
import traceback
from typing import Any

from project_paths import PROJECT_ROOT, data_root, results_root

from degradation.joule_mj1_endpoint_continuation import (
    SUMMARY_FILENAME,
    load_action_schedule,
    run_endpoint_continuation,
    write_json_atomic,
)
from degradation.joule_mj1_spatial_average import corrected_spatial_averages


PURPOSE = "cell1_rpt200_endpoint_long_run"
SCHEMA_VERSION = 1


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/joule_mj1_endpoint_long_run.json",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.getenv("BETABATTERY_DATA_DIR", root / "data")),
        help="read-only project data root",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="new run directory; existing paths are refused",
    )
    return parser


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object: {path}")
    return dict(value)


def load_config(path: str | Path) -> dict[str, Any]:
    """Validate the long-run config's identity, paths and explicit schedule."""
    config = _load_json(path)
    if config.get("purpose") != PURPOSE:
        raise ValueError(f"unexpected endpoint long-run purpose: {config.get('purpose')!r}")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("endpoint long-run config schema_version must be 1")

    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ValueError("config must define a checkpoint mapping")
    relative = checkpoint.get("results_relative_path")
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("checkpoint.results_relative_path must be relative to results root")
    if checkpoint.get("cell_id") != 1 or checkpoint.get("rpt_cycle") != 200:
        raise ValueError("endpoint long-run is cell 1 / RPT200 only")

    assembly = config.get("assembly")
    if not isinstance(assembly, Mapping):
        raise ValueError("config must define an assembly mapping")
    for key in ("simulation_config", "candidate_spec"):
        value = assembly.get(key)
        if not isinstance(value, str) or not value or Path(value).is_absolute():
            raise ValueError(f"assembly.{key} must be a project-relative path")
    index = assembly.get("interval_index_results_relative_path")
    if not isinstance(index, str) or not index or Path(index).is_absolute():
        raise ValueError(
            "assembly.interval_index_results_relative_path must be relative to results root"
        )

    load_action_schedule(config)

    validation = config.get("validation")
    if not isinstance(validation, Mapping):
        raise ValueError("config must define a validation mapping")
    if validation.get("fixed_attempts_no_retry_or_replacement") is not True:
        raise ValueError("the long run must fix attempts and forbid retry/replacement")
    for key in (
        "parameter_truth_available",
        "scientific_verdict_enabled",
        "training",
        "surrogate",
        "rul",
        "long_run_physical_validation",
    ):
        if validation.get(key) is not False:
            raise ValueError(f"validation.{key} must be false")
    return config


def create_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite existing run output: {output}") from exc
    return output


def _default_output_dir(results_dir: Path) -> Path:
    run_name = os.getenv("SLURM_JOB_ID", "cell_1_rpt200_endpoint_long_run")
    return results_dir / "MSCC" / run_name


def _sibling_validation():
    path = Path(__file__).resolve().parent / "joule_mj1_endpoint_validation.py"
    spec = importlib.util.spec_from_file_location("joule_mj1_endpoint_validation", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling endpoint validation module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assembly_config(
    config: Mapping[str, Any], project_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    effective = _load_json(project_root / config["assembly"]["simulation_config"])
    spec = _load_json(project_root / config["assembly"]["candidate_spec"])
    checkpoint = config["checkpoint"]
    if spec.get("cell_id") != checkpoint["cell_id"]:
        raise ValueError("candidate spec cell_id differs from the checkpoint cell")
    if spec.get("end_rpt_cycle") != checkpoint["rpt_cycle"]:
        raise ValueError("candidate spec end_rpt_cycle differs from the checkpoint RPT")
    if int(spec["start_rpt_cycle"]) >= int(spec["end_rpt_cycle"]):
        raise ValueError("candidate spec must describe a positive preceding interval")
    theta = spec.get("theta_log10")
    if not isinstance(theta, list) or len(theta) != 7:
        raise ValueError("candidate spec must carry seven explicit log10 values")
    pilot = dict(effective["interval_pilot"])
    pilot.update(
        {
            "candidate_id": int(spec["candidate_id"]),
            "cell_id": int(spec["cell_id"]),
            "start_rpt_cycle": int(spec["start_rpt_cycle"]),
            "end_rpt_cycle": int(spec["end_rpt_cycle"]),
            "seven_d_log10": [float(value) for value in theta],
            "candidate_role": spec["candidate_role"],
            "protocol_history": spec["protocol_history"],
            "protocol_code": spec["protocol_code"],
        }
    )
    effective["interval_pilot"] = pilot
    return effective, spec


def _build_assemble(
    *,
    config: Mapping[str, Any],
    spec: Mapping[str, Any],
    effective: Mapping[str, Any],
    hidden: Mapping[str, Any],
    data_dir: Path,
    interval_index_path: Path,
):
    from calibration.joule_mj1_endpoint_sbi import (
        EndpointRPTCondition,
        build_endpoint_state_mapping_request,
    )
    from degradation.joule_mj1_endpoint_continuation import prepare_endpoint_targets
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    validation = _sibling_validation()
    seven_d = tuple(float(value) for value in spec["theta_log10"])
    interval_candidate = validation._interval_candidate(effective, hidden, seven_d)
    _, prior_config = validation._prior_names_and_config()
    observation = validation._observed_qv(data_dir)
    interval_entry = validation._interval_entry(
        _load_json(interval_index_path),
        int(spec["cell_id"]),
        int(spec["start_rpt_cycle"]),
        int(spec["end_rpt_cycle"]),
    )
    coordinates = tuple(
        float(value) for value in interval_entry["initial_11d"]["sampling_coordinates"]
    )
    solver_config = hidden["solver_config"]
    domain = hidden["domain"]

    def assemble(checkpoint, context):
        condition = EndpointRPTCondition(
            observation_qv=observation, native_context=context
        )
        request = build_endpoint_state_mapping_request(
            condition, coordinates, prior_config=prior_config
        )

        def forward_factory(parameter_values, seven_d_values):
            with corrected_spatial_averages():
                return JouleMj1WettedDomainForward(
                    full_parameter_values=parameter_values,
                    log10_7d_parameters=seven_d_values,
                    solver=hidden["solver_factory"](),
                    handoff=checkpoint.pending_handoff,
                    amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
                    volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
                    max_step_duration=solver_config["max_step_duration"],
                    var_pts=solver_config["var_pts"],
                    positive_current_candidate=True,
                    material_volume_porosity_candidate=True,
                    negative_jtot_atol_a_m2=1e-10,
                    negative_jtot_atol_allow_cv=True,
                )

        rpt_run_kwargs = {
            "boundary": checkpoint.boundary,
            "handoff": checkpoint.pending_handoff,
            "mechanical_lam_increment_mol": checkpoint.mechanical_lam_increment_mol,
            "solver_factory": hidden["solver_factory"],
            "max_step_duration": solver_config["max_step_duration"],
            "var_pts": solver_config["var_pts"],
            "amount_tolerance_mol": float(domain["amount_tolerance_mol"]),
            "volume_tolerance_m3": float(domain["volume_tolerance_m3"]),
            "ec_partial_molar_volume_m3_mol": float(
                domain["ec_partial_molar_volume_m3_mol"]
            ),
            "positive_current_candidate": True,
            "material_volume_porosity_candidate": True,
            "negative_jtot_atol_a_m2": 1e-10,
            "method_contract": hidden["method_contract"],
            "observed": None,
        }
        engine_kwargs = {
            "solver_factory": hidden["solver_factory"],
            "var_pts": solver_config["var_pts"],
            "amount_tolerance_mol": float(domain["amount_tolerance_mol"]),
            "volume_tolerance_m3": float(domain["volume_tolerance_m3"]),
            "ec_partial_molar_volume_m3_mol": float(
                domain["ec_partial_molar_volume_m3_mol"]
            ),
            "max_step_duration": solver_config["max_step_duration"],
            "seven_d_source": {
                "role": spec["candidate_role"],
                "source": config["assembly"]["candidate_spec"],
            },
        }
        return prepare_endpoint_targets(
            request=request,
            source_parameter_values=interval_candidate.parameter_values,
            seven_d_log10_values=seven_d,
            seven_d_role=spec["candidate_role"],
            sei_reference_thickness_m=float(
                interval_candidate.parameter_values["Initial SEI thickness [m]"]
            ),
            accessible_fraction=float(checkpoint.boundary.accessible_fraction),
            reference=hidden["reference"],
            rpt_run_kwargs=rpt_run_kwargs,
            engine_kwargs=engine_kwargs,
            forward_factory=forward_factory,
        )

    return assemble


def _input_record(
    config: Mapping[str, Any],
    *,
    checkpoint_path: Path,
    spec: Mapping[str, Any],
    hidden: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "checkpoint_path": str(checkpoint_path),
        "candidate_spec": dict(spec),
        "seven_d_log10_values": [float(value) for value in spec["theta_log10"]],
        "eleven_d_physical_values": [
            float(value) for value in hidden["draw"].physical_values
        ],
        "reference_id": hidden["reference"].get("reference_id"),
        "solver": hidden["solver_config"],
        "action_schedule": config["action_schedule"],
        "parameter_truth_available": False,
        "long_run_physical_validation": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = args.config if args.config.is_absolute() else Path.cwd() / args.config
    config = load_config(config_path)
    project_root = PROJECT_ROOT
    data_dir = args.data_root.expanduser().resolve()
    results_dir = args.results_root.expanduser().resolve()
    output_dir = create_output_dir(args.output_dir or _default_output_dir(results_dir))
    checkpoint_path = results_dir / config["checkpoint"]["results_relative_path"]
    schedule = load_action_schedule(config)
    write_json_atomic(output_dir / "config.json", config)

    try:
        effective, spec = _assembly_config(config, project_root)
        validation = _sibling_validation()
        hidden = validation._hidden_inputs(
            effective, data_dir=data_dir, results_dir=results_dir
        )
        interval_index_path = (
            results_dir / config["assembly"]["interval_index_results_relative_path"]
        )
        assemble = _build_assemble(
            config=config,
            spec=spec,
            effective=effective,
            hidden=hidden,
            data_dir=data_dir,
            interval_index_path=interval_index_path,
        )
        write_json_atomic(
            output_dir / "inputs.json",
            _input_record(
                config,
                checkpoint_path=checkpoint_path,
                spec=spec,
                hidden=hidden,
            ),
        )
        summary = run_endpoint_continuation(
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            action_schedule=schedule,
            assemble=assemble,
        )
    except Exception as exc:
        summary = {
            "status": "execution_error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "parameter_truth_available": False,
            "scientific_verdict_enabled": False,
            "long_run_physical_validation": False,
        }
        write_json_atomic(output_dir / SUMMARY_FILENAME, summary)
        return 1

    return 0 if summary.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
