"""One independently approved RPT100 nominal tail, then at most one M101."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np

from degradation.joule_mj1_7d_forward import (
    PARAMETER_VALUES_STATE_KIND, RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
    RPT100_EFFECTIVE_STATE_SEMANTICS,
)
from degradation.joule_mj1_ageing_observation import (
    load_cell_1_7d_candidate_observations, load_cell_1_rpt_reference_voltages,
)
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_rpt import run_cell_1_nominal_rpt, load_nominal_rpt_method_contract
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import _publish, _save_accepted_response_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "method_contract": "configs/joule_mj1_rpt_protocol.json",
    "prior_config": "configs/mj1_li2025_7d_informative_prior.json",
}


def _validate_contract(config):
    if config.get("execution_approved") is not True:
        raise ValueError("nominal RPT pilot execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("nominal RPT pilot budget is consumed")
    expected = {
        "purpose": "cell_1_nominal_rpt100_tail_and_m101_pilot",
        "maximum_rpt_protocol_attempts": 1, "maximum_rpt_batch_attempts": 20,
        "maximum_rpt_step_attempts": 74, "maximum_m_cycle_attempts": 1,
        "first_m_cycle": 101, "solver_max_step_decrease_count": 5,
        "retry_failed_batches": False, "stop_on_first_failure": True,
        "posterior_training_authorized": False, "source_matched": False,
        "dryout_boundary_update": "after_each_accepted_rpt_batch_with_unchanged_gates",
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"},
        **INPUTS,
    }
    for key, value in expected.items():
        actual = config.get(key)
        if (actual is not value if isinstance(value, bool)
                else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"nominal RPT pilot contract differs: {key}")


def _load_inputs(config):
    payloads = {}
    for key, relative in INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != config.get(f"{key}_sha256"):
            raise ValueError(f"nominal RPT pilot input SHA differs: {key}")
        payloads[key] = json.loads(path.read_text(encoding="utf-8"))
    method = load_nominal_rpt_method_contract(PROJECT_ROOT / INPUTS["method_contract"])
    return payloads["base_pilot_config"], payloads["accessible_domain_contract"], method


def _require_compute_job():
    if (not os.getenv("SLURM_JOB_ID", "").isdigit()
            or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute"
            or os.getenv("SLURM_CPUS_PER_TASK") != "4"):
        raise ValueError("nominal RPT pilot requires a CPUcompute Slurm job with4 CPUs")


def _write_runtime_manifest(output, config_path, reference, bundle):
    paths = set(PROJECT_ROOT.glob("src/degradation/joule_mj1*.py"))
    paths.update(PROJECT_ROOT.glob("src/degradation/li2025*.py"))
    paths.update(PROJECT_ROOT.glob("src/calibration/sbi_0p1c_*.py"))
    paths.update(PROJECT_ROOT.glob("configs/cell_specs/*.py"))
    paths.update(PROJECT_ROOT / p for p in (
        "scripts/joule_mj1_7d_rpt_pilot.py", "scripts/joule_mj1_7d_pilot.py",
        "scripts/joule_mj1_7d_response.py", *INPUTS.values()))
    _publish(output / "source_manifest.json", {
        "stage": "before_first_numerical_attempt", "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "config_sha256": _sha256(config_path), "reference_source": reference["source"],
        "posterior_sha256": bundle["posterior_sha256"], "observation_sha256": bundle["observation_sha256"],
        "runtime_sources_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): _sha256(p) for p in sorted(paths)},
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_rpt_pilot.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _validate_contract(config)
    base, domain, method = _load_inputs(config)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(path.name != "README.md" for path in output.iterdir()):
        raise FileExistsError("nominal RPT pilot output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    # Reserve the destination atomically; a failed/partial job cannot be retried here.
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text("# 名义RPT独立验证\n\n保留逐批事件、原生状态、轨迹、来源与失败证据；本目录不自动重用。\n", encoding="utf-8")
    summary = {"purpose": config["purpose"], "status": "initializing", "rpt_protocol_attempts": 0,
               "m_cycle_attempts": 0, "parameter_truth_available": False, "verdict_emitted": False,
               "source_matched": False, "attempts": [{"case": "base", "cycles": []}],
               "solver_progress": None}
    attempt = summary["attempts"][0]
    arrays = {}
    path = output / "summary.json"
    _publish(path, summary)
    try:
        import pybamm
        with corrected_spatial_averages():
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            observed = load_cell_1_7d_candidate_observations(data_root=args.data_root)
            _write_runtime_manifest(output, args.config, reference, bundle)
            seed = domain["accessible_domain_seed"]
            boundary = AccessibleDomainBoundary(seed["accessible_fraction"], seed["dry_pore_volume_m3"],
                DryoutBoundary.from_seed(base["reservoir_state"]["values"]),
                SolidLithiumInventory(**seed["dry_solid_increment_mol"]))
            tolerances = {k: domain[k] for k in ("amount_tolerance_mol", "volume_tolerance_m3", "ec_partial_molar_volume_m3_mol")}
            def solver_factory():
                return pybamm.CasadiSolver(mode="safe", rtol=base["solver"]["rtol"],
                    atol=base["solver"]["atol"], max_step_decrease_count=5)
            def save(record, solved):
                name = f"rpt100_batch_{record['batch']['batch_index']}"
                _save_accepted_response_state(solved, record, output, name)
                record["forward"] = _record(solved, name, arrays)
                np.savez_compressed(output / "trajectories.npz", **arrays)
            def progress(payload):
                attempt["rpt_protocol"] = payload
                attempt["cycles"] = list(payload["batches"])
                event = payload.get("solver_progress")
                summary["solver_progress"] = {**event, "stage": "rpt_protocol"} if event else None
                _publish(path, summary)
            summary["status"] = "rpt_running"
            summary["rpt_protocol_attempts"] = 1
            _publish(path, summary)
            rpt = run_cell_1_nominal_rpt(
                rpt_cycle=100, reference=reference, starting_solution=None,
                starting_state_provenance={"cell_id": 1, "rpt_cycle": 100,
                    "completed_event": RPT100_EFFECTIVE_FULL_CHARGE_EVENT,
                    "state_kind": PARAMETER_VALUES_STATE_KIND, "state_semantics": RPT100_EFFECTIVE_STATE_SEMANTICS,
                    "complete_7d_initial_conditions": True, "source": "SHA-bound fixed RPT100 candidate"},
                boundary=boundary, handoff=None, mechanical_lam_increment_mol=0,
                full_parameter_values=candidate.parameter_values, log10_7d_parameters=base["seven_d_log10"],
                solver_factory=solver_factory, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, anchor_at_0p1c_discharge=True, method_contract=method,
                observed=observed, on_accepted_batch=save, publish_progress=progress, **tolerances)
            if rpt["status"] != "completed":
                summary["status"] = "stopped_at_rpt_failure"
                _publish(path, summary)
                return 1
            def m_progress(event):
                summary["solver_progress"] = {**event, "stage": "m_cycle", "nominal_cycle_number": 101}
                _publish(path, summary)
            runner = JouleMj1WettedDomainForward(full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=base["seven_d_log10"], solver=solver_factory(),
                handoff=rpt["final_handoff"], max_step_duration=template.max_step_duration, var_pts=template.var_pts,
                amount_tolerance_mol=domain["amount_tolerance_mol"], volume_tolerance_m3=domain["volume_tolerance_m3"],
                progress_callback=m_progress)
            summary.update(status="m101_running", m_cycle_attempts=1, solver_progress=None)
            _publish(path, summary)
            coupled = runner.run_coupled_m_cycle(cycle_number=101,
                starting_solution=rpt["continuation_solution"],
                starting_state_provenance=rpt["continuation_state_provenance"],
                boundary=rpt["final_boundary"], mechanical_lam_increment_mol=rpt["mechanical_lam_increment_mol"],
                ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(solved, "m101", arrays)
            attempt["cycles"].append(record)
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(solved, record, output, "m101")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "completed" if record["accepted_for_continuation"] else "stopped_at_m101_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish(path, summary)
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
