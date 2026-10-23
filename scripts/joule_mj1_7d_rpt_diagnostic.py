"""Observe one RPT batch from a verified accepted checkpoint, without repairs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import metadata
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
IDAKLU_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_comparison"
IDAKLU_CONTEXT_PURPOSE = "cell_1_nominal_rpt_batch_idaklu_failure_context"
IDAKLU_PURPOSES = (IDAKLU_PURPOSE, IDAKLU_CONTEXT_PURPOSE)
IDAKLU_INPUTS = {
    "terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/terminal_audit.json",
    "runtime_diagnostic": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_failure_context/runtime_diagnostic.json",
}
IDAKLU_CONTEXT_INPUTS = {
    "previous_idaklu_terminal_audit": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/terminal_audit.json",
    "previous_idaklu_summary": "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_solver_comparison/summary.json",
}
IDAKLU_VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
IDAKLU_METHOD_DIFFERENCES = [
    "IDA adaptive stepping differs from Casadi safe global-window halving and postprocessed event localization.",
    "calc_ic=true computes consistent initial state/derivative; the physical state mapping is retained but numerical initialization differs.",
    "Native IDA event root return differs from Casadi event localization.",
    "With period=None, adaptive output sampling follows different t_eval/t_interp branches and returned samples may differ.",
    "The Casadi max_step_decrease_count=5 is a reference-only setting with no IDAKLU equivalent.",
]


def _validate_contract(config):
    purpose = config.get("purpose")
    if purpose in IDAKLU_PURPOSES:
        _validate_idaklu_contract(config)
        return
    if config.get("execution_approved") is not True:
        raise ValueError("RPT diagnostic execution_approved must be true")
    if config.get("budget_consumed") is not False:
        raise ValueError("RPT diagnostic budget is consumed")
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
    _validate_fixed_fields(config, expected, "RPT diagnostic")


def _strict_json_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (actual.keys() == expected.keys()
                and all(_strict_json_equal(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_json_equal(a, e) for a, e in zip(actual, expected, strict=True))
    return actual == expected


def _validate_fixed_fields(config, expected, label):
    for key, value in expected.items():
        if not _strict_json_equal(config.get(key), value):
            raise ValueError(f"{label} contract differs: {key}")


def _validate_idaklu_contract(config):
    if "solver_max_step_decrease_count" in config:
        raise ValueError("Casadi max_step_decrease_count cannot be passed to IDAKLU")
    if config.get("scientific_method_approved") is not True:
        raise ValueError("IDAKLU scientific_method_approved must be true")
    approved = config.get("execution_approved")
    if type(approved) is not bool:
        raise ValueError("IDAKLU execution_approved must be a boolean")
    if config.get("budget_consumed") is not False:
        raise ValueError("IDAKLU comparison budget is consumed")
    authorization = config.get("execution_authorization")
    if (approved and (not isinstance(authorization, dict)
            or type(authorization.get("source")) is not str or not authorization["source"].strip()
            or type(authorization.get("scope")) is not str or not authorization["scope"].strip())):
        raise ValueError("IDAKLU execution requires a separate human execution_authorization")
    if not approved and authorization is not None:
        raise ValueError("unapproved IDAKLU config cannot contain execution_authorization")
    expected = {
        **INPUTS,
        **IDAKLU_INPUTS,
        "purpose": config["purpose"],
        "source_run": SOURCE_RUN,
        "source_case_name": "base",
        "source_completed_cycle": 100,
        "source_batch_index": 0,
        "rpt_cycle": 100,
        "diagnostic_batch_index": 1,
        "maximum_rpt_protocol_attempts": 0,
        "maximum_rpt_batch_attempts": 1,
        "maximum_rpt_step_attempts": 4,
        "maximum_m_cycle_attempts": 0,
        "reference_casadi_max_step_decrease_count": 5,
        "retry_failed_batches": False,
        "stop_on_first_failure": True,
        "posterior_training_authorized": False,
        "source_matched": False,
        "spatial_average_backend": "upstream_5813_backport_for_26.4.3",
        "diagnostic_instrumentation": "one_registered_batch_with_idaklu_and_original_acceptance_gates",
        "time_failure_observer": "generic_solution_time_guard_active;casadi_safe_frame_not_applicable_for_idaklu",
        "time_vector_repair_authorized": False,
        "numpy_rng_policy": "record_global_state_without_resetting",
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4, "job_time_limit": "24:00:00"},
        "scientific_method_approval": {
            "source": "explicit human approval in the current session",
            "scope": "IDAKLU method and code development only;no new numerical execution or training",
        },
        "method_differences": IDAKLU_METHOD_DIFFERENCES,
        "authorization_required": (
            "Method approval covers the IDAKLU comparison implementation only. "
            "A separate explicit human execution authorization is required before any numeric call."
        ),
    }
    if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
        expected.update(IDAKLU_CONTEXT_INPUTS, capture_idaklu_failure_context=True,
            diagnostic_instrumentation="observe_original_idaklu_solver_error_raw_state_only")
    _validate_fixed_fields(config, expected, "IDAKLU comparison")
    input_paths = _idaklu_input_paths(config)
    allowed = (set(expected) | {f"{key}_sha256" for key in input_paths}
        | {"execution_approved", "execution_authorization", "budget_consumed",
           "scientific_method_approved", "effective_solver"})
    if set(config) != allowed:
        raise ValueError("IDAKLU comparison contract contains missing or unregistered fields")
    solver_contract = config.get("effective_solver")
    if (not isinstance(solver_contract, dict)
            or solver_contract.keys() != {"kind", "effective_options", "versions"}
            or solver_contract.get("kind") != "IDAKLUSolver"
            or not _strict_json_equal(solver_contract.get("versions"), IDAKLU_VERSIONS)
            or not isinstance(solver_contract.get("effective_options"), dict)):
        raise ValueError("IDAKLU effective_solver must freeze kind, versions, and JSON options")
    try:
        json.dumps(solver_contract["effective_options"], allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("IDAKLU effective options must be strict JSON") from exc
    for key in input_paths:
        digest = config.get(f"{key}_sha256")
        if (type(digest) is not str or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError(f"IDAKLU comparison input SHA is invalid: {key}")


def _idaklu_input_paths(config):
    paths = {**INPUTS, **IDAKLU_INPUTS}
    if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
        paths.update(IDAKLU_CONTEXT_INPUTS)
    return paths


def _runtime_versions():
    return {
        "pybamm": metadata.version("pybamm"),
        "pybammsolvers": metadata.version("pybammsolvers"),
    }


def _validate_runtime_versions(versions):
    if not _strict_json_equal(versions, IDAKLU_VERSIONS):
        raise ValueError(f"IDAKLU runtime versions differ from the registered contract: {versions}")


def _make_solver(pybamm, config, base, versions=None):
    if config["purpose"] not in IDAKLU_PURPOSES:
        return pybamm.CasadiSolver(mode="safe", rtol=base["solver"]["rtol"],
            atol=base["solver"]["atol"], max_step_decrease_count=5), None
    if versions is None:
        raise ValueError("IDAKLU comparison requires a prevalidated runtime version record")
    _validate_runtime_versions(versions)
    reference_solver = base.get("solver")
    if (not isinstance(reference_solver, dict)
            or reference_solver.get("kind") != "CasadiSolver"
            or reference_solver.get("mode") != "safe"):
        raise ValueError("IDAKLU comparison requires the SHA-bound Casadi safe base solver")
    solver_contract = config["effective_solver"]
    solver = pybamm.IDAKLUSolver(rtol=reference_solver["rtol"], atol=reference_solver["atol"])
    if type(solver).__name__ != "IDAKLUSolver":
        raise TypeError("IDAKLU constructor returned an unexpected solver class")
    effective_options = json.loads(json.dumps(solver.options, allow_nan=False))
    if not _strict_json_equal(effective_options, solver_contract["effective_options"]):
        raise ValueError("installed IDAKLU effective options differ from the frozen JSON contract")
    if (type(solver.rtol) not in (float, int) or solver.rtol != reference_solver["rtol"]
            or type(solver.atol) not in (float, int) or solver.atol != reference_solver["atol"]):
        raise ValueError("IDAKLU constructor changed the SHA-bound base tolerances")
    root_method_class = type(solver.root_method).__name__
    casadi_reference = dict(reference_solver)
    casadi_reference["max_step_decrease_count_reference_only"] = config[
        "reference_casadi_max_step_decrease_count"]
    provenance = {
        "kind": "IDAKLUSolver",
        "rtol": float(solver.rtol),
        "atol": float(solver.atol),
        "effective_options": effective_options,
        "root_method_class": root_method_class,
        "root_tol": float(solver.root_tol),
        "versions": versions,
        "reference_casadi_solver": casadi_reference,
        "method_differences": IDAKLU_METHOD_DIFFERENCES,
        "casadi_max_step_decrease_count_applied": False,
    }
    return solver, provenance


def _load_inputs(config):
    loaded = {}
    if config.get("purpose") in IDAKLU_PURPOSES:
        inputs = _idaklu_input_paths(config)
    else:
        inputs = {**INPUTS, **CONTEXT_INPUTS} if config.get("purpose") == CONTEXT_PURPOSE else INPUTS
    for key, relative in inputs.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != config.get(f"{key}_sha256"):
            raise ValueError(f"RPT diagnostic input SHA differs: {key}")
        if key != "source_state":
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    if loaded["source_summary"].get("status") != "stopped_at_rpt_failure":
        raise ValueError("RPT diagnostic requires the specified terminal source")
    if config.get("purpose") in IDAKLU_PURPOSES:
        audit = loaded["terminal_audit"]
        runtime = loaded["runtime_diagnostic"]
        counts = audit.get("counts", {})
        if (audit.get("termination_kind") != "operator_stop"
                or audit.get("budget_closed") is not True
                or audit.get("unused_steps_reusable") is not False
                or audit.get("slurm", {}).get("job_id") != "39147"
                or not audit.get("slurm", {}).get("state", "").startswith("CANCELLED")
                or audit.get("raw_summary_status") != "rpt_batch_running"
                or audit.get("raw_summary_retained_unmodified") is not True
                or counts.get("rpt_batch_attempts") != 1
                or counts.get("full_rpt_protocol_attempts") != 0
                or counts.get("m_cycle_attempts") != 0
                or counts.get("accepted_batches") != 0
                or counts.get("retry_or_replacement_attempts") != 0):
            raise ValueError("IDAKLU comparison requires the closed 39147 terminal audit")
        audit_runtime_sha = audit.get("artifacts", {}).get("runtime_diagnostic.json", {}).get("sha256")
        if audit_runtime_sha != config.get("runtime_diagnostic_sha256"):
            raise ValueError("39147 terminal audit does not bind the configured runtime diagnostic")
        runtime_counts = runtime.get("numeric_attempts_at_observation", {})
        if (runtime.get("job_id") != "39147"
                or runtime_counts.get("rpt_batches") != 1
                or runtime_counts.get("full_rpt_protocols") != 0
                or runtime_counts.get("m_cycles") != 0
                or runtime_counts.get("accepted_batch_or_native_state") is not False):
            raise ValueError("IDAKLU comparison runtime diagnostic differs from the bound job snapshot")
        if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
            previous = loaded["previous_idaklu_terminal_audit"]
            summary = loaded["previous_idaklu_summary"]
            if (previous.get("slurm", {}).get("job_id") != "39149"
                    or previous.get("slurm", {}).get("state") != "FAILED"
                    or previous.get("budget_closed") is not True
                    or previous.get("termination_kind") != "solver_error"
                    or previous.get("counts", {}).get("accepted_batches") != 0
                    or "IDA_CONV_FAIL" not in previous.get("failure", {}).get("message", "")
                    or summary.get("status") != "stopped_at_rpt_batch_failure"
                    or summary.get("rpt_batch_attempts") != 1
                    or summary.get("rpt_step_attempts") != 2
                    or summary.get("rpt_protocol_attempts") != 0
                    or summary.get("m_cycle_attempts") != 0
                    or previous.get("artifacts", {}).get("summary.json", {}).get("sha256")
                        != config["previous_idaklu_summary_sha256"]):
                raise ValueError("IDAKLU failure context requires the closed 39149 failure evidence")
    elif config.get("purpose") == CONTEXT_PURPOSE:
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
    is_idaklu = config["purpose"] in IDAKLU_PURPOSES
    if is_idaklu and config["execution_approved"] is not True:
        raise ValueError("IDAKLU comparison execution_approved requires separate human authorization")
    runtime_versions = None
    if is_idaklu:
        runtime_versions = _runtime_versions()
        _validate_runtime_versions(runtime_versions)
    base, domain = _load_inputs(config)
    solver = None
    solver_provenance = None
    if is_idaklu:
        import pybamm
        if pybamm.__version__ != runtime_versions["pybamm"]:
            raise ValueError("imported PyBaMM version differs from the verified package version")
        solver, solver_provenance = _make_solver(pybamm, config, base, runtime_versions)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "README.md" for p in output.iterdir()):
        raise FileExistsError("RPT diagnostic output already contains run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x", encoding="utf-8") as handle:
        json.dump({"slurm_job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)},
            handle, allow_nan=False)
    if not (output / "README.md").exists():
        (output / "README.md").write_text("# RPT单批诊断\n\n保留步骤观察、时间顺序异常、原生状态及来源；不修复或覆盖时间。\n", encoding="utf-8")
    summary = {"purpose": config["purpose"], "status": "initializing", "rpt_batch_attempts": 0,
        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0, "solver_progress": None,
        "time_validation_failure": None, "source_matched": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "full_rpt_protocol_complete": False, "attempts": [{"case": "base", "cycles": []}]}
    if is_idaklu:
        summary.update(effective_solver=solver_provenance,
            time_failure_observer={"status": "active_generic_solution_time_guard",
                "casadi_safe_frame": "not_applicable_for_idaklu"},
            budget_limits={"maximum_rpt_batch_attempts": 1, "maximum_rpt_step_attempts": 4,
                "maximum_rpt_protocol_attempts": 0, "maximum_m_cycle_attempts": 0},
            rpt_step_attempts=0)
    path = output / "summary.json"
    def publish(target, payload):
        if is_idaklu:
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
        _publish(target, payload)
    def update_idaklu_manifest_counters():
        manifest_path = output / "source_manifest.json"
        if not is_idaklu or not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["actual_budget_counters"] = {
            "rpt_batch_attempts": summary["rpt_batch_attempts"],
            "rpt_step_attempts": summary["rpt_step_attempts"],
            "rpt_protocol_attempts": summary["rpt_protocol_attempts"],
            "m_cycle_attempts": summary["m_cycle_attempts"],
        }
        manifest["execution_status"] = summary["status"]
        publish(manifest_path, manifest)
    publish(path, summary)
    arrays = {}
    try:
        if not is_idaklu:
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
                if is_idaklu and event.get("event") == "solver_step_started":
                    summary["rpt_step_attempts"] += 1
                    if summary["rpt_step_attempts"] > 4:
                        raise RuntimeError("IDAKLU comparison exceeded the four-step batch limit")
                    update_idaklu_manifest_counters()
                publish(path, summary)
            def time_failure(event):
                summary["time_validation_failure"] = event
                event_path = output / "time_ordering_failure.json"
                if event_path.exists():
                    raise FileExistsError("time diagnostic evidence already exists")
                publish(event_path, event)
                publish(path, summary)
            diagnostic_options = ({"capture_idaklu_failure_context": True}
                if config["purpose"] == IDAKLU_CONTEXT_PURPOSE else {})
            runner = JouleMj1WettedDomainForward(full_parameter_values=candidate.parameter_values,
                log10_7d_parameters=base["seven_d_log10"],
                solver=solver if is_idaklu else pybamm.CasadiSolver(mode="safe",
                    rtol=base["solver"]["rtol"], atol=base["solver"]["atol"],
                    max_step_decrease_count=5),
                handoff=checkpoint.handoff, max_step_duration=template.max_step_duration,
                var_pts=template.var_pts, amount_tolerance_mol=domain["amount_tolerance_mol"],
                volume_tolerance_m3=domain["volume_tolerance_m3"], progress_callback=progress,
                **diagnostic_options)
            _write_runtime_manifest(output, args.config, reference, bundle)
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            rng = np.random.get_state()
            manifest.update(source_checkpoint=checkpoint.source_metadata,
                numpy_rng_state_before_batch={"algorithm": rng[0], "keys": rng[1].tolist(),
                    "position": int(rng[2]), "has_gauss": int(rng[3]), "cached_gaussian": float(rng[4])},
                numpy_rng_reset=False,
                installed_solution_sha256=_sha256(Path(pybamm.__file__).parent / "solvers/solution.py"))
            if is_idaklu:
                manifest.update(effective_solver=solver_provenance,
                    input_sha256={key: config[f"{key}_sha256"] for key in _idaklu_input_paths(config)},
                    method_differences=IDAKLU_METHOD_DIFFERENCES,
                    reference_casadi_solver=solver_provenance["reference_casadi_solver"],
                    budget_counters_before_first_call={"rpt_batch_attempts": 0, "rpt_step_attempts": 0,
                        "rpt_protocol_attempts": 0, "m_cycle_attempts": 0},
                    budget_limits={"maximum_rpt_batch_attempts": 1, "maximum_rpt_step_attempts": 4,
                        "maximum_rpt_protocol_attempts": 0, "maximum_m_cycle_attempts": 0})
            if config["purpose"] == CONTEXT_PURPOSE:
                manifest["previous_diagnostic_evidence_sha256"] = {
                    relative: _sha256(PROJECT_ROOT / relative) for relative in CONTEXT_INPUTS.values()
                }
            manifest["runtime_sources_sha256"]["scripts/joule_mj1_7d_rpt_diagnostic.py"] = _sha256(Path(__file__))
            if is_idaklu:
                json.dumps(manifest, ensure_ascii=False, allow_nan=False)
            publish(manifest_path, manifest)
            summary.update(status="rpt_batch_running", rpt_batch_attempts=1)
            summary["attempts"][0]["cycles"].append({"batch": batch, "status": "running"})
            update_idaklu_manifest_counters()
            publish(path, summary)
            with capture_solution_time_failure(time_failure):
                coupled = runner.run_coupled_rpt_batch(batch=batch, starting_solution=checkpoint.native_state,
                    starting_state_provenance=checkpoint.provenance, boundary=checkpoint.boundary,
                    mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
                    ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"])
            solved = coupled.pop("forward")
            record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
            record["forward"] = _record(solved, "rpt100_batch_1", arrays)
            summary["attempts"][0]["cycles"][0] = record
            if config["purpose"] == IDAKLU_CONTEXT_PURPOSE:
                error_event = record["forward"].get("solver_error_event") or {}
                failure_context = error_event.get("idaklu_failure_context")
                if failure_context is not None:
                    try:
                        publish(output / "idaklu_failure_context.json", failure_context)
                    except Exception as exc:
                        summary["failure_context_publication_error"] = {
                            "exception_type": type(exc).__name__, "message": str(exc),
                            "traceback": traceback.format_exc()}
            if record["accepted_for_continuation"]:
                _save_accepted_response_state(solved, record, output, "rpt100_batch_1")
            np.savez_compressed(output / "trajectories.npz", **arrays)
            summary["status"] = "diagnostic_batch_accepted" if record["accepted_for_continuation"] else "stopped_at_rpt_batch_failure"
    except Exception as exc:
        summary.update(status="execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    if is_idaklu and (output / "source_manifest.json").exists():
        try:
            manifest_path = output / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["actual_budget_counters"] = {
                "rpt_batch_attempts": summary["rpt_batch_attempts"],
                "rpt_step_attempts": summary.get("rpt_step_attempts", 0),
                "rpt_protocol_attempts": summary["rpt_protocol_attempts"],
                "m_cycle_attempts": summary["m_cycle_attempts"],
            }
            manifest["final_scientific_status"] = summary["status"]
            manifest["execution_status"] = summary["status"]
            publish(manifest_path, manifest)
        except Exception as exc:
            summary.update(status="execution_error",
                failure_message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc())
    publish(path, summary)
    return 0 if summary["status"] == "diagnostic_batch_accepted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
