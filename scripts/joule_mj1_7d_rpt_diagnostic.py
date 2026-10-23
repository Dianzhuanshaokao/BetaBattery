"""Observe one RPT batch from a verified accepted checkpoint, without repairs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import traceback

import numpy as np

from degradation.joule_mj1_checkpoint import load_coupled_checkpoint
from degradation.joule_mj1_ageing_observation import load_cell_1_rpt_reference_voltages
from degradation.joule_mj1_protocol import nominal_rpt_batch_plan
from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from degradation.joule_mj1_time_diagnostic import capture_solution_time_failure
from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward
from scripts.joule_mj1_7d_pilot import _candidate, _record, _sha256
from scripts.joule_mj1_7d_response import _publish, _save_accepted_response_state
from scripts.joule_mj1_7d_rpt_pilot import _require_compute_job, _write_runtime_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_pilot"
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "method_contract": "configs/joule_mj1_rpt_protocol.json",
    "prior_config": "configs/mj1_li2025_7d_informative_prior.json",
    "source_summary": f"{SOURCE_RUN}/summary.json",
    "source_manifest": f"{SOURCE_RUN}/source_manifest.json",
    "source_state": f"{SOURCE_RUN}/rpt100_batch_0_state.pkl",
}
CONTEXT_PURPOSE = "cell_1_nominal_rpt_batch_failure_context"
CONTEXT_INPUTS = {
    "previous_diagnostic_summary": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/summary.json",
    "previous_diagnostic_time_failure": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_diagnostic/time_ordering_failure.json",
}


def _validate_contract(config):
    if config.get("execution_approved") is not True:
        raise ValueError("RPT diagnostic execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("RPT diagnostic budget is consumed")
    purpose = config.get("purpose")
    if purpose not in ("cell_1_nominal_rpt_batch_time_diagnostic", CONTEXT_PURPOSE):
        raise ValueError("RPT diagnostic purpose is not registered")
    expected = {**INPUTS, "purpose": purpose,
        "source_run": SOURCE_RUN, "source_case_name": "base", "source_completed_cycle": 100,
        "source_batch_index": 0, "rpt_cycle": 100, "diagnostic_batch_index": 1,
        "maximum_rpt_protocol_attempts": 0, "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4, "maximum_m_cycle_attempts": 0,
        "solver_max_step_decrease_count": 5, "retry_failed_batches": False,
        "stop_on_first_failure": True, "posterior_training_authorized": False,
        "source_matched": False, "time_vector_repair_authorized": False,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "diagnostic_instrumentation": "observe_step_callbacks_and_original_solution_time_validation_only",
        "numpy_rng_policy": "record_global_state_without_resetting",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"}}
    if purpose == CONTEXT_PURPOSE:
        expected.update(CONTEXT_INPUTS, capture_failure_call_context=True,
            diagnostic_instrumentation="observe_original_time_error_and_registered_call_context_only")
    for key, value in expected.items():
        actual = config.get(key)
        if (actual is not value if isinstance(value, bool) else (isinstance(actual, bool) or actual != value)):
            raise ValueError(f"RPT diagnostic contract differs: {key}")


def _load_inputs(config):
    loaded = {}
    inputs = {**INPUTS, **CONTEXT_INPUTS} if config.get("purpose") == CONTEXT_PURPOSE else INPUTS
    for key, relative in inputs.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != config.get(f"{key}_sha256"):
            raise ValueError(f"RPT diagnostic input SHA differs: {key}")
        if key != "source_state":
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    if loaded["source_summary"].get("status") != "stopped_at_rpt_failure":
        raise ValueError("RPT diagnostic requires the specified terminal source")
    if config.get("purpose") == CONTEXT_PURPOSE:
        if loaded["previous_diagnostic_summary"].get("status") != "stopped_at_rpt_batch_failure":
            raise ValueError("failure-context diagnostic requires the specified terminal diagnostic")
    load_nominal_rpt_method_contract(PROJECT_ROOT / INPUTS["method_contract"])
    return loaded["base_pilot_config"], loaded["accessible_domain_contract"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_rpt_diagnostic.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _validate_contract(config)
    base, domain = _load_inputs(config)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "README.md" for p in output.iterdir()):
        raise FileExistsError("RPT diagnostic output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text("# RPT单批诊断\n\n保留步骤观察、时间顺序异常、原生状态及来源；不修复或覆盖时间。\n", encoding="utf-8")
    summary = {"purpose": config["purpose"], "status": "initializing", "rpt_batch_attempts": 0,
        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0, "solver_progress": None,
        "time_validation_failure": None, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "full_rpt_protocol_complete": False, "attempts": [{"case": "base", "cycles": []}]}
    path = output / "summary.json"
    _publish(path, summary)
    arrays = {}
    try:
        import pybamm
        with corrected_spatial_averages():
            checkpoint_keys = ("source_run", "source_summary", "source_manifest", "source_state",
                "source_summary_sha256", "source_manifest_sha256", "source_state_sha256")
            checkpoint = load_coupled_checkpoint(project_root=PROJECT_ROOT,
                **{k: config[k] for k in checkpoint_keys}, case_name=config["source_case_name"],
                completed_cycle=100, batch_index=0, amount_tolerance_mol=domain["amount_tolerance_mol"])
            candidate, template, bundle = _candidate(base, args.data_root, args.results_root)
            reference = load_cell_1_rpt_reference_voltages(data_root=args.data_root)
            batch = nominal_rpt_batch_plan(100, reference, anchor_at_0p1c_discharge=True)["batches"][1]
            if batch["kind"] != "pulse_point" or batch["mode_c_rate"] != .5 or len(batch["steps"]) != 4:
                raise ValueError("diagnostic batch differs from the fixed four-step scope")
            def progress(event):
                summary["solver_progress"] = {**event, "rpt_cycle": 100, "batch_index": 1}
                _publish(path, summary)
            def time_failure(event):
                summary["time_validation_failure"] = event
                event_path = output / "time_ordering_failure.json"
                if event_path.exists():
                    raise FileExistsError("time diagnostic evidence already exists")
                _publish(event_path, event)
                _publish(path, summary)
            runner = JouleMj1WettedDomainForward(full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=base["seven_d_log10"],
                solver=pybamm.CasadiSolver(mode="safe", rtol=base["solver"]["rtol"],
                    atol=base["solver"]["atol"], max_step_decrease_count=5),
                handoff=checkpoint.handoff, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, amount_tolerance_mol=domain["amount_tolerance_mol"],
                volume_tolerance_m3=domain["volume_tolerance_m3"], progress_callback=progress)
            _write_runtime_manifest(output, args.config, reference, bundle)
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            rng = np.random.get_state()
            manifest.update(source_checkpoint=checkpoint.source_metadata,
                numpy_rng_state_before_batch={"algorithm": rng[0], "keys": rng[1].tolist(),
                    "position": int(rng[2]), "has_gauss": int(rng[3]), "cached_gaussian": float(rng[4])},
                numpy_rng_reset=False,
                installed_solution_sha256=_sha256(Path(pybamm.__file__).parent / "solvers/solution.py"))
            if config["purpose"] == CONTEXT_PURPOSE:
                manifest["previous_diagnostic_evidence_sha256"] = {
                    relative: _sha256(PROJECT_ROOT / relative) for relative in CONTEXT_INPUTS.values()
                }
            manifest["runtime_sources_sha256"]["scripts/joule_mj1_7d_rpt_diagnostic.py"] = _sha256(Path(__file__))
            _publish(manifest_path, manifest)
            summary.update(status="rpt_batch_running", rpt_batch_attempts=1)
            summary["attempts"][0]["cycles"].append({"batch": batch, "status": "running"})
            _publish(path, summary)
            with capture_solution_time_failure(time_failure):
                coupled = runner.run_coupled_rpt_batch(batch=batch, starting_solution=checkpoint.native_state,
                    starting_state_provenance=checkpoint.provenance, boundary=checkpoint.boundary,
                    mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                    ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(solved, "rpt100_batch_1", arrays)
            summary["attempts"][0]["cycles"][0] = record
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(solved, record, output, "rpt100_batch_1")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "diagnostic_batch_accepted" if record["accepted_for_continuation"] else "stopped_at_rpt_batch_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish(path, summary)
    return 0 if summary["status"] == "diagnostic_batch_accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
