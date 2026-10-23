"""Audit a saved native REST state without integration or an IC solve."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import traceback

from degradation.joule_mj1_failure_equations import audit_native_return_state
from degradation.joule_mj1_spatial_average import corrected_spatial_averages
from scripts.joule_mj1_7d_pilot import _candidate, _sha256
from scripts.joule_mj1_7d_response import _publish
from scripts.joule_mj1_7d_rpt_diagnostic import _strict_json_equal
from scripts.joule_mj1_7d_rpt_pilot import _require_compute_job


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = "results/degradation_priors/cell_1_wetted_domain/nominal_rpt_idaklu_failure_context"
INPUTS = {
    "base_pilot_config": "configs/joule_mj1_7d_plating_scale_0p00001.json",
    "accessible_domain_contract": "configs/joule_mj1_7d_wetted_domain_pilot.json",
    "source_summary": f"{SOURCE}/summary.json",
    "source_manifest": f"{SOURCE}/source_manifest.json",
    "failure_context": f"{SOURCE}/idaklu_failure_context.json",
    "terminal_audit": f"{SOURCE}/terminal_audit.json",
    "run_submission": f"{SOURCE}_submission.json",
}
VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}


def _validate_contract(c):
    if c.get("budget_consumed") is not False:
        raise ValueError("saved-state audit budget is consumed")
    if type(c.get("execution_approved")) is not bool:
        raise ValueError("execution_approved must be boolean")
    auth = c.get("execution_authorization")
    if c["execution_approved"]:
        if not isinstance(auth, dict) or any(
            type(auth.get(k)) is not str or not auth[k].strip() for k in ("source", "scope")
        ):
            raise ValueError("independent human execution_authorization is required")
    elif auth is not None:
        raise ValueError("unapproved audit cannot carry execution_authorization")
    expected = {
        **INPUTS, "purpose": "cell_1_saved_native_rest_equation_audit", "source_job_id": "39150",
        "reconstruction_attempts": 1, "state_audit_attempts": 1, "ode_solves": 0,
        "algebraic_solves": 0, "consistent_initialisation_solves": 0,
        "rpt_batch_attempts": 0, "m_cycle_attempts": 0,
        "retry_allowed": False, "posterior_training_authorized": False,
        "state_repair_authorized": False,
        "resource_scope": {"partition": "CPUcompute", "cpus_per_task": 4,
                           "job_time_limit": "01:00:00"},
    }
    for k, v in expected.items():
        if not _strict_json_equal(c.get(k), v):
            raise ValueError(f"saved-state audit scope differs: {k}")
    allowed = set(expected) | {k + "_sha256" for k in INPUTS} | {
        "execution_approved", "execution_authorization", "budget_consumed", "variable_names"}
    if set(c) != allowed:
        raise ValueError("unregistered saved-state audit fields")
    names = c.get("variable_names")
    if (not isinstance(names, list) or not 0 < len(names) <= 32
            or any(type(x) is not str or not x.strip() for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("variable_names must be at most32 unique nonempty strings")
    for k in INPUTS:
        h = c.get(k + "_sha256")
        if type(h) is not str or len(h) != 64 or any(x not in "0123456789abcdef" for x in h):
            raise ValueError(f"invalid input SHA: {k}")


def _load_inputs(c):
    data = {}
    for k, relative in INPUTS.items():
        path = PROJECT_ROOT / relative
        if _sha256(path) != c[k + "_sha256"]:
            raise ValueError(f"saved-state input SHA differs: {k}")
        data[k] = json.loads(path.read_text())
    terminal, s, m = data["terminal_audit"], data["source_summary"], data["source_manifest"]
    if (terminal.get("budget_closed") is not True
            or terminal.get("slurm", {}).get("job_id") != "39150"
            or terminal.get("slurm", {}).get("state") != "FAILED"
            or s.get("status") != "stopped_at_rpt_batch_failure"
            or m.get("slurm_job_id") != "39150"):
        raise ValueError("requires closed39150 failure evidence")
    record = s["attempts"][0]["cycles"][0]
    if (record.get("accepted_for_continuation") is not False
            or record["batch"]["batch_index"] != 1
            or len(record["batch"]["steps"]) != 4
            or record["forward"]["failure_step_diagnostic"]["failed_step_index"] != 1
            or record["forward"]["solver_error_event"]["idaklu_failure_context"] != data["failure_context"]):
        raise ValueError("saved context does not match the registered failed REST step")
    for relative, digest in m["runtime_sources_sha256"].items():
        if _sha256(PROJECT_ROOT / relative) != digest:
            raise ValueError(f"physical runtime source drift: {relative}")
    for relative, digest in data["run_submission"]["input_artifact_sha256"].items():
        if _sha256(PROJECT_ROOT / relative) != digest:
            raise ValueError(f"original physical input drift: {relative}")
    submission = data["run_submission"]
    for package, version in submission["package_versions"].items():
        if metadata.version(package) != version:
            raise ValueError(f"original package version drift: {package}")
    installed = metadata.distribution("pybamm")
    for relative, digest in submission["installed_pybamm_file_sha256"].items():
        if _sha256(installed.locate_file(Path("pybamm") / relative)) != digest:
            raise ValueError(f"original installed source drift: {relative}")
    binary = submission["installed_pybammsolvers_binary"]
    native = metadata.distribution("pybammsolvers").locate_file(
        Path("pybammsolvers") / binary["filename"])
    if _sha256(native) != binary["sha256"]:
        raise ValueError("original native solver binary drift")
    return data


def _reconstruct(data, data_root, results_root):
    import pybamm
    from degradation.joule_mj1_wetted_domain import ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_forward import (
        JouleMj1WettedDomainForward, WettedDomainHandoff,
    )
    effective = data["source_manifest"]["effective_solver"]
    solver = pybamm.IDAKLUSolver(rtol=effective["rtol"], atol=effective["atol"])
    if not _strict_json_equal(solver.options, effective["effective_options"]):
        raise ValueError("original IDAKLU defaults changed")
    candidate, template, bundle = _candidate(data["base_pilot_config"], data_root, results_root)
    for key in ("posterior_sha256", "observation_sha256"):
        if bundle[key] != data["source_manifest"][key]:
            raise ValueError(f"candidate lineage differs: {key}")
    record = data["source_summary"]["attempts"][0]["cycles"][0]
    handoff = dict(record["handoff"])
    handoff["target_solid_lithium"] = SolidLithiumInventory(**handoff["target_solid_lithium"])
    handoff = WettedDomainHandoff(**handoff)
    domain = data["accessible_domain_contract"]
    runner = JouleMj1WettedDomainForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=data["base_pilot_config"]["seven_d_log10"], solver=solver,
        handoff=handoff, amount_tolerance_mol=domain["amount_tolerance_mol"],
        volume_tolerance_m3=domain["volume_tolerance_m3"],
        max_step_duration=template.max_step_duration, var_pts=template.var_pts,
    )
    # Rebuild the original four-step experiment, including its controller inputs.
    # No source IC replay or native checkpoint is needed to evaluate an explicit y.
    simulation = runner._simulation("saved_native_equations", record["batch"]["steps"])
    domain_inputs = {ACCESSIBLE_DOMAIN_INPUT: handoff.target_fraction}
    simulation.build_for_experiment(inputs=domain_inputs)
    step = simulation.experiment.steps[1]
    unified = simulation._experiment_uses_unified_model
    index = simulation._experiment_step_indices[1] if unified else None
    start_time = record["forward"]["step_results"][0]["end_time_s"]
    inputs = simulation._build_experiment_step_inputs(
        domain_inputs, step, start_time, index, include_temperature=unified)
    model = simulation._get_built_experiment_model(step)
    return model, inputs, {
        "original_batch_steps_reconstructed": 4, "selected_step_number": 2,
        "experiment_uses_unified_model": unified, "step_start_time_s": start_time,
        "source_initial_conditions_replayed": False, "native_checkpoint_loaded": False,
        "integrator_called": False, "consistent_initialisation_solved": False,
        "inputs": inputs, "var_pts": template.var_pts,
    }


def _publish_strict(path, payload):
    json.dumps(payload, allow_nan=False)
    _publish(path, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_failure_equations.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--results-root", type=Path)
    args = parser.parse_args(argv)
    c = json.loads(args.config.read_text())
    _validate_contract(c)
    if c["execution_approved"] is not True:
        raise ValueError("saved-state audit execution_approved requires an independent budget")
    versions = {p: metadata.version(p) for p in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"saved-state audit runtime version drift: {versions}")
    data = _load_inputs(c)
    _require_compute_job()
    output = args.output_dir.resolve()
    if output.exists() and any(p.name != "README.md" for p in output.iterdir()):
        raise FileExistsError("saved-state audit output already contains artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "execution_claim.json").open("x") as handle:
        json.dump({"job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config)}, handle)
    if not (output / "README.md").exists():
        (output / "README.md").write_text(
            "# Saved native state equation audit\n\n"
            "One rebuilt experiment and one saved state; no integration, IC solve, restart or verdict.\n"
            "Retain summary, source manifest and equations; do not overwrite completed output.\n")
    _publish_strict(output / "source_manifest.json", {
        "job_id": os.environ["SLURM_JOB_ID"], "config_sha256": _sha256(args.config),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "input_sha256": {k: c[k + "_sha256"] for k in INPUTS}, "versions": versions,
        "physical_runtime_source_sha256": data["source_manifest"]["runtime_sources_sha256"],
        "audit_source_sha256": {p: _sha256(PROJECT_ROOT / p) for p in (
            "scripts/joule_mj1_7d_failure_equations.py", "src/degradation/joule_mj1_failure_equations.py",
            "slurm/joule_mj1_7d_failure_equations.sbatch")},
    })
    summary = {"status": "initializing", "reconstruction_attempts": 0,
        "state_audit_attempts": 0, "ode_solves": 0, "algebraic_solves": 0,
        "consistent_initialisation_solves": 0, "parameter_truth_available": False,
        "verdict_emitted": False, "source_matched": False}
    _publish_strict(output / "summary.json", summary)
    try:
        with corrected_spatial_averages():
            summary["reconstruction_attempts"] = 1
            _publish_strict(output / "summary.json", summary)
            model, inputs, provenance = _reconstruct(data, args.data_root, args.results_root)
            summary["state_audit_attempts"] = 1
            summary["reconstruction"] = provenance
            _publish_strict(output / "summary.json", summary)
            report = audit_native_return_state(model=model, failure_context=data["failure_context"],
                inputs=inputs, variable_names=c["variable_names"])
            report.update(source_job_id="39150", source_matched=False,
                          failure_context_sha256=c["failure_context_sha256"])
        _publish_strict(output / "equations.json", report)
        summary["status"] = "audit_completed"
    except Exception as exc:
        summary.update(status="audit_failed", failure_message=f"{type(exc).__name__}: {exc}",
                       failure_traceback=traceback.format_exc())
    _publish_strict(output / "summary.json", summary)
    return 0 if summary["status"] == "audit_completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
