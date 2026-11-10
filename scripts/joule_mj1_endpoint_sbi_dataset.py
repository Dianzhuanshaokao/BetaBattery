"""Build a small endpoint-conditioned 11D SBI dataset from the saved RPT200 checkpoint.

This CLI is the executable bridge between the dataset factory, the real 0.1C
runner, and the saved corrected endpoint checkpoint. It does not train a
posterior and does not choose a candidate posterior: the caller supplies a
small deterministic neighbourhood around the RPT100 posterior mean for a
code-path smoke dataset. A formal endpoint SBI dataset needs an explicit
sampling/budget decision.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np

from project_paths import PROJECT_ROOT


def _load_validation_module():
    path = PROJECT_ROOT / "scripts/joule_mj1_endpoint_validation.py"
    spec = importlib.util.spec_from_file_location("endpoint_validation_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object: {path}")
    return dict(value)


def _publish(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(pending, path)


def _generate_candidates(prior_config, mean_coordinates, count):
    from calibration.joule_mj1_endpoint_sbi_dataset import build_endpoint_sbi_candidate

    parameters = prior_config["prior"]["parameters"]
    if len(parameters) != 11:
        raise ValueError("registered prior must define eleven parameters")
    coords = np.asarray(mean_coordinates, dtype=float)
    if coords.shape != (11,):
        raise ValueError("mean coordinates must have length eleven")
    candidates = []
    candidate_id = 0

    def add(values):
        nonlocal candidate_id
        try:
            candidate = build_endpoint_sbi_candidate(
                candidate_id, tuple(float(v) for v in values), prior_config=prior_config
            )
        except ValueError:
            return False
        candidates.append(candidate)
        candidate_id += 1
        return True

    add(coords)
    for axis, parameter in enumerate(parameters):
        low, high = float(parameter["low"]), float(parameter["high"])
        delta = 0.003 * (high - low)
        for sign in (1.0, -1.0):
            if len(candidates) >= count:
                return tuple(candidates)
            values = coords.copy()
            values[axis] += sign * delta
            if low <= values[axis] <= high:
                add(values)
    return tuple(candidates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "results/MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json",
    )
    parser.add_argument("--candidate-spec", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_endpoint_interval_candidate.json")
    parser.add_argument(
        "--interval-index",
        type=Path,
        default=PROJECT_ROOT
        / "results/7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from calibration.joule_mj1_endpoint_sbi import (
        EndpointRPTCondition,
        build_endpoint_state_mapping_request,
    )
    from calibration.joule_mj1_endpoint_sbi_dataset import (
        build_endpoint_sbi_dataset,
        save_endpoint_sbi_dataset,
    )
    from calibration.joule_mj1_endpoint_sbi_runner import run_endpoint_rpt200_0p1c_batch
    from degradation.joule_mj1_7d_fixed_parameters import (
        build_endpoint_fixed_parameter_candidate,
    )
    from degradation.joule_mj1_endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    output_dir = args.output_dir.expanduser().resolve()
    data_dir = args.data_root.expanduser().resolve()
    results_dir = args.results_root.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing endpoint SBI dataset output: {output_dir}")

    config = _load_json(args.config)
    spec = _load_json(args.candidate_spec)
    validation = _load_validation_module()
    effective_config = dict(config)
    pilot = dict(effective_config["interval_pilot"])
    pilot.update({
        "candidate_id": int(spec["candidate_id"]),
        "cell_id": int(spec["cell_id"]),
        "start_rpt_cycle": int(spec["start_rpt_cycle"]),
        "end_rpt_cycle": int(spec["end_rpt_cycle"]),
        "seven_d_log10": list(spec["theta_log10"]),
        "candidate_role": spec["candidate_role"],
        "protocol_history": spec["protocol_history"],
        "protocol_code": spec["protocol_code"],
    })
    effective_config["interval_pilot"] = pilot
    hidden = validation._hidden_inputs(effective_config, data_dir=data_dir, results_dir=results_dir)
    checkpoint = load_endpoint_checkpoint(args.checkpoint.expanduser().resolve())
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    observed = validation._observed_qv(data_dir)
    condition = EndpointRPTCondition(observation_qv=observed, native_context=context)
    prior_config = _load_json(PROJECT_ROOT / "configs/sbi_0p1c_prior.json")
    base_candidate = validation._interval_candidate(
        effective_config, hidden, tuple(float(v) for v in spec["theta_log10"])
    )
    interval_entry = validation._interval_entry(
        _load_json(args.interval_index.expanduser().resolve()),
        int(spec["cell_id"]),
        int(spec["start_rpt_cycle"]),
        int(spec["end_rpt_cycle"]),
    )
    mean_coordinates = tuple(
        float(value) for value in interval_entry["initial_11d"]["sampling_coordinates"]
    )
    candidates = _generate_candidates(prior_config, mean_coordinates, args.candidate_count)
    if len(candidates) < 2:
        raise ValueError("candidate generation produced fewer than two in-domain candidates")
    if args.dry_run:
        print(json.dumps({
            "status": "dry_run",
            "candidate_count": len(candidates),
            "candidate_ids": [c.candidate_id for c in candidates],
            "checkpoint": str(args.checkpoint),
            "output_dir": str(output_dir),
        }, indent=2, default=str))
        return 0
    seven_d = tuple(float(value) for value in spec["theta_log10"])
    solver_config = hidden["solver_config"]
    domain = hidden["domain"]
    source_lsei = float(base_candidate.parameter_values["Initial SEI thickness [m]"])

    def forward_factory(candidate):
        endpoint_candidate = build_endpoint_fixed_parameter_candidate(
            source_parameter_values=base_candidate.parameter_values,
            sampling_parameter_names=tuple(candidate.physical_parameters_by_name),
            physical_parameters_by_name=dict(candidate.physical_parameters_by_name),
            seven_d_log10_values=seven_d,
            seven_d_role="interval_posterior_mean",
            sei_reference_thickness_m=source_lsei,
        )
        return JouleMj1WettedDomainForward(
            full_parameter_values=endpoint_candidate.parameter_values,
            log10_7d_parameters=seven_d,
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

    def runner(request):
        return run_endpoint_rpt200_0p1c_batch(
            request,
            reference=hidden["reference"],
            solver_factory=hidden["solver_factory"],
            amount_tolerance_mol=float(domain["amount_tolerance_mol"]),
            volume_tolerance_m3=float(domain["volume_tolerance_m3"]),
            ec_partial_molar_volume_m3_mol=float(domain["ec_partial_molar_volume_m3_mol"]),
            max_step_duration=solver_config["max_step_duration"],
            var_pts=solver_config["var_pts"],
            mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10,
        )

    dataset = build_endpoint_sbi_dataset(
        condition,
        candidates,
        prior_config=prior_config,
        forward_factory=forward_factory,
        runner=runner,
        accessible_fraction=float(checkpoint.boundary.accessible_fraction),
        seven_d_role="interval_posterior_mean",
        rpt_cycle=200,
        validation_fraction=0.1,
        split_seed=0,
    )
    save_endpoint_sbi_dataset(dataset, output_dir)
    summary = {
        "status": "completed",
        "candidate_count_requested": args.candidate_count,
        "candidate_count_generated": len(candidates),
        "success_count": dataset.success_count,
        "train_count": dataset.train_count,
        "validation_count": dataset.validation_count,
        "attempts": list(dataset.attempts),
        "metadata": dict(dataset.metadata),
        "candidate_spec": spec,
        "checkpoint": str(args.checkpoint),
    }
    _publish(output_dir / "smoke_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "success_count", "train_count", "validation_count")}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise
