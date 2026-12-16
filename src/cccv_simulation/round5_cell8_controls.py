"""Issue #33 round-five cell-8 development physical controls.

This module implements the two pre-registered development-only controls on cell 8:
1. Contrast 1: Phase-aligned 11D start-anchor projection sensitivity at RPT400
   full-charge phase (isolated 0.1C probes, frozen 7D, no clipping).
2. Contrast 2: Equal-time, anode-stoichiometry-matched RPT400 sham control
   followed by the identical D401 ageing cycle.

It never reads the preregistered six cells (9, 13, 69, 80, 77, 21) or test48,
never modifies registered priors or M1-M3 contracts, and refuses to overwrite
existing scientific outputs.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import QUALITY_FLAGS


CELL8_ID = 8
RPT400_CYCLE = 400
D401_CYCLE = 401
SHAM_NEG_STO_ATOL = 1e-5
SHAM_TIME_ATOL_S = 1e-3
SHAM_TRIM_C_RATE = 0.02
SHAM_TARGET_NEG_STO = 0.040751813942339433
SHAM_TARGET_ELAPSED_S = 161081.856596848
NOMINAL_CAPACITY_AH = 3.5


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_commit_sha(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(repo_root).resolve(),
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _load_stripping_compensation_provenance(results_root: Path) -> dict[str, Any]:
    """Load the registered cell-8 RPT400 sham's observed reversible stripping."""
    source_path = (
        Path(results_root).expanduser().resolve()
        / "CCCV/issue33_digital_twin/round5/contrast2_rpt400_matched_sham/contrast2_result.json"
    )
    source = _read_json(source_path)
    if source.get("cell_id") != CELL8_ID:
        raise ValueError("stripping compensation source must describe cell_id 8")
    if source.get("status") != "indeterminate":
        raise ValueError("stripping compensation source must have status=indeterminate")
    if source.get("slurm_job_id") != "62324":
        raise ValueError("stripping compensation source must have slurm_job_id=62324")
    loss_increments = (source.get("sham_conditioning") or {}).get("loss_increments_mol") or {}
    observed_loss = loss_increments.get("plating_lithium_loss_mol")
    if isinstance(observed_loss, bool):
        raise ValueError("observed plating lithium loss must be a finite negative number")
    try:
        observed_loss = float(observed_loss)
    except (TypeError, ValueError) as exc:
        raise ValueError("observed plating lithium loss must be a finite negative number") from exc
    if not math.isfinite(observed_loss) or observed_loss >= 0.0:
        raise ValueError("observed plating lithium loss must be finite and negative")

    import pybamm

    stripping_compensation_li_mol = -observed_loss
    faraday = float(pybamm.constants.F.value)
    return {
        "source_contrast2_result": str(source_path),
        "source_slurm_job_id": "62324",
        "observed_plating_lithium_loss_mol": observed_loss,
        "stripping_compensation_li_mol": stripping_compensation_li_mol,
        "stripping_compensation_charge_c": stripping_compensation_li_mol * faraday,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write JSON without overwriting an existing file."""
    path = Path(path).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, pending_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    pending = Path(pending_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
        pending.unlink()
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        return path
    except Exception:
        try:
            pending.unlink()
        except FileNotFoundError:
            pass
        raise


def write_text_exclusive(path: Path, content: str) -> Path:
    """Atomically write text without overwriting an existing file."""
    path = Path(path).expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, pending_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    pending = Path(pending_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
        pending.unlink()
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        return path
    except Exception:
        try:
            pending.unlink()
        except FileNotFoundError:
            pass
        raise


def _require_outputs_absent(paths: Sequence[Path], *, label: str) -> None:
    existing = [str(Path(path)) for path in paths if Path(path).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite {label}: {existing}")


def _load_smoke_helper(results_root: Path):
    helper_path = (Path(__file__).resolve().parents[2] / "results_scripts/CCCV/issue33_digital_twin/track_b_physical_smoke/run_physical_smoke.py").resolve()
    if not helper_path.is_file():
        raise FileNotFoundError(f"cell_8 candidate builder is missing: {helper_path}")
    spec = importlib.util.spec_from_file_location("_issue33_cell8_physical_smoke_r5", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load cell_8 candidate builder: {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, helper_path


def _extract_solution_inventories(solution: Any, boundary: Any, handoff: Any = None) -> dict[str, Any]:
    from cccv_simulation.wetted_domain_forward import extract_wetted_solid_lithium

    last_scalar = lambda name: float(np.asarray(solution[name].entries, dtype=np.float64).reshape(-1)[-1])
    solid = asdict(extract_wetted_solid_lithium(solution, lithium_per_sei_mole=2.0))
    solid["electrolyte_lithium_mol"] = last_scalar("Total lithium in electrolyte [mol]")
    solid["total_lithium_mol"] = last_scalar("Total lithium [mol]")
    solid["total_lithium_lost_to_side_reactions_mol"] = last_scalar(
        "Total lithium lost to side reactions [mol]"
    )
    solid["average_negative_particle_stoichiometry"] = last_scalar(
        "Average negative particle stoichiometry"
    )
    solid["average_positive_particle_stoichiometry"] = last_scalar(
        "Average positive particle stoichiometry"
    )
    solid["terminal_voltage_v"] = last_scalar("Terminal voltage [V]")
    result: dict[str, Any] = {"solution": solid}
    if boundary is not None:
        result["boundary"] = {
            "accessible_fraction": float(boundary.accessible_fraction),
            "dry_pore_volume_m3": float(boundary.dry_pore_volume_m3),
            "local": asdict(boundary.local),
            "dry_solid_increment": asdict(boundary.dry_solid_increment),
        }
    if handoff is not None:
        result["handoff"] = {
            "source_fraction": float(handoff.source_fraction),
            "target_fraction": float(handoff.target_fraction),
            "source_liquid_lithium_mol": float(handoff.source_liquid_lithium_mol),
            "target_liquid_lithium_mol": float(handoff.target_liquid_lithium_mol),
            "target_pore_volume_m3": float(handoff.target_pore_volume_m3),
            "target_solid_lithium": asdict(handoff.target_solid_lithium),
        }
    return result


def _make_engine_forward(engine: Any, *, handoff: Any | None = None, parameter_values: Any | None = None):
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    return JouleMj1WettedDomainForward(
        full_parameter_values=parameter_values if parameter_values is not None else engine.parameter_values,
        log10_7d_parameters=engine.log10_7d_parameters,
        handoff=handoff if handoff is not None else engine._pending_handoff,
        solver=engine.solver_factory(),
        amount_tolerance_mol=engine.amount_tolerance_mol,
        volume_tolerance_m3=engine.volume_tolerance_m3,
        max_step_duration=engine.max_step_duration,
        var_pts=engine.var_pts,
        progress_callback=getattr(engine, "progress_callback", None),
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        negative_jtot_atol_a_m2=1e-10,
        negative_jtot_atol_allow_cv=True,
        equation_diagnostic=engine.equation_diagnostic,
    )


def load_cell8_pre_rpt400_context(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
) -> dict[str, Any]:
    """Load the saved R4 pre-RPT400 state and cell-8 model configuration."""
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from data_processing.mj1_raw_qv import load_rpt_reference_voltages

    repo_root = Path(repo_root).resolve()
    data_root = Path(data_root).expanduser().resolve()
    results_root = Path(results_root).expanduser().resolve()
    r4_dir = results_root / "CCCV/issue33_digital_twin/round4/physical_accuracy"
    pre_path = r4_dir / "pre_rpt400_state/endpoint_checkpoint.json"
    post_path = r4_dir / "rpt_treatment_rpt400/endpoint_checkpoint.json"
    rpt400_path = r4_dir / "rpt400.json"
    records_path = r4_dir / "physical_records.jsonl"
    registration_path = r4_dir / "resource_registration.json"

    with corrected_spatial_averages():
        helper, helper_path = _load_smoke_helper(results_root)
        base_engine, seed_path = helper.build_cell8_engine(data_root, results_root)
    pre_ckpt = load_endpoint_checkpoint(pre_path)
    post_ckpt = load_endpoint_checkpoint(post_path)
    rpt400_json = _read_json(rpt400_path)
    registration = _read_json(registration_path)

    rpt_summary = rpt400_json.get("rpt") or {}
    rpt_provenance = rpt_summary.get("continuation_state_provenance") or {}
    if (
        len(rpt_summary.get("batches") or []) != 38
        or rpt_summary.get("accepted_batch_count") != 38
        or rpt_provenance.get("expected_batch_count") != 38
        or rpt_summary.get("completed_step_count") != 144
        or rpt_provenance.get("expected_step_count") != 144
        or rpt_summary.get("full_rpt_protocol_complete") is not True
    ):
        raise ValueError("saved RPT400 treatment must be the accepted 38-batch/144-step protocol")

    prov = dict(pre_ckpt.provenance)
    if (
        pre_ckpt.metadata.get("cell_id") != CELL8_ID
        or pre_ckpt.metadata.get("rpt_cycle") != RPT400_CYCLE
        or prov.get("completed_event") != "rpt400_not_started_after_d400"
        or prov.get("full_rpt_protocol_complete") is not False
    ):
        raise ValueError("pre_rpt400_state is not the expected D400 cutoff snapshot")
    if tuple(float(v) for v in pre_ckpt.seven_d_log10_values) != tuple(
        float(v) for v in base_engine.log10_7d_parameters
    ):
        raise ValueError("pre_rpt400_state 7D differs from the registered frozen cell-8 candidate")

    records = _read_jsonl(records_path)
    prefix_301_400 = [r for r in records if 301 <= int(r.get("cycle_number", -1)) <= 400]
    if len(prefix_301_400) != 100 or [int(r["cycle_number"]) for r in prefix_301_400] != list(range(301, 401)):
        raise ValueError("round4 physical_records.jsonl lacks complete prefix cycles 301-400")
    q400_row = next(r for r in prefix_301_400 if int(r["cycle_number"]) == 400)
    if q400_row.get("status") != "completed" or q400_row.get("accepted_for_continuation") is not True:
        raise ValueError("shared Q400 must come from the accepted D400 cycle record")
    d401_rows = [r for r in records if int(r.get("cycle_number", -1)) == D401_CYCLE]
    if len(d401_rows) != 1:
        raise ValueError("round4 physical_records.jsonl lacks a unique RPT-arm D401 record")
    rpt_d401 = d401_rows[0]
    if (
        rpt_d401.get("protocol_code") != "D"
        or rpt_d401.get("status") != "completed"
        or rpt_d401.get("accepted_for_continuation") is not True
    ):
        raise ValueError("RPT-arm Q401 must be the accepted D401 cycle record")

    action_history = ["M"] * 200 + [str(r["protocol_code"]) for r in prefix_301_400]
    if action_history[200:] != ["H"] * 50 + ["D"] * 50:
        raise ValueError("unexpected R4 prefix action history; expected H301-350 + D351-400")

    reference = load_rpt_reference_voltages(
        CELL8_ID, base_engine.protocol_history, data_root=data_root
    )
    return {
        "repo_root": repo_root,
        "data_root": data_root,
        "results_root": results_root,
        "r4_dir": r4_dir,
        "helper_path": helper_path,
        "seed_path": seed_path,
        "base_engine": base_engine,
        "pre_path": pre_path,
        "post_path": post_path,
        "pre_ckpt": pre_ckpt,
        "post_ckpt": post_ckpt,
        "rpt400_path": rpt400_path,
        "rpt400_json": rpt400_json,
        "registration_path": registration_path,
        "registration": registration,
        "reference": reference,
        "action_history": action_history,
        "q400_1c_ah": float(q400_row["accepted_1c_net_discharge_ah"]),
        "rpt_d401": rpt_d401,
        "rpt_arm_q401_1c_ah": float(rpt_d401["accepted_1c_net_discharge_ah"]),
    }


def _adopt_checkpoint_on_engine(
    base_engine: Any,
    ckpt: Any,
    *,
    action_history: Sequence[str],
    provenance_updates: Mapping[str, Any] | None = None,
) -> Any:
    engine = base_engine.fork_counterfactual(protocol_code="D")
    engine.boundary = deepcopy(ckpt.boundary)
    engine._pending_handoff = deepcopy(ckpt.pending_handoff)
    engine.mechanical_lam_increment_mol = float(ckpt.mechanical_lam_increment_mol)
    engine._model_time_s = float(ckpt.model_time_s)
    engine._state = ckpt.native_solution
    engine.sei_reference_thickness_m = float(ckpt.sei_reference_thickness_m)
    provenance = dict(ckpt.provenance)
    if provenance_updates:
        provenance.update(provenance_updates)
    engine._state_provenance = provenance
    engine._counterfactual_action_history = list(action_history)
    engine.checkpoint_path = None
    return engine


def _registered_fixed_11d_coordinates(context: Mapping[str, Any]) -> np.ndarray:
    coordinates = np.asarray(
        context["registration"]["fixed_model"]["eleven_d_sampling_coordinates"],
        dtype=np.float64,
    )
    if coordinates.shape != (11,) or not np.isfinite(coordinates).all():
        raise ValueError("registered fixed 11D coordinates must contain eleven finite values")
    return coordinates


def _fixed_11d_phase_audit(context: Mapping[str, Any]) -> dict[str, Any]:
    pre_event = context["pre_ckpt"].provenance.get("completed_event")
    post_event = context["post_ckpt"].provenance.get("completed_event")
    return {
        "status": "registered_fixed_11d_coordinates",
        "source_path": str(context["registration_path"]),
        "source_key": "fixed_model.eleven_d_sampling_coordinates",
        "coordinates": _registered_fixed_11d_coordinates(context).tolist(),
        "pre_rpt400_state_event": pre_event,
        "common_fork_phase": pre_event,
        "treatment_checkpoint_event": post_event,
        "conditional_inference_performed": False,
    }


def _projection_clipping_performed(corrected: Any, request: Any) -> bool:
    """Derive whether returned projection arrays differ from the registered raw transform."""
    checks = []
    for projection, suffix in zip(corrected.mapping, ("n", "p"), strict=True):
        target_eps = float(request.physical_parameters_by_name[f"eps_s_{suffix}"])
        expected_eps = projection.eps_s_before * (
            target_eps / projection.eps_s_native_volume_mean
        )
        expected_c = projection.c_s_before_mol_m3 + projection.c_offset_mol_m3
        checks.extend(
            (
                np.array_equal(projection.eps_s_after, expected_eps),
                np.array_equal(projection.c_s_after_mol_m3, expected_c),
            )
        )
    return not all(checks)


def _projection_rejection_diagnostics(
    *,
    rejection_reason: str,
    out_of_bounds_rejected_without_clipping: bool,
) -> dict[str, Any]:
    return {
        "anchored_projection_accepted": False,
        "rejection_reason": rejection_reason,
        "clipping_performed": False if out_of_bounds_rejected_without_clipping else None,
        "out_of_bounds_rejected_without_clipping": out_of_bounds_rejected_without_clipping,
    }


def _contrast1_status(
    *,
    anchored_projection_accepted: bool,
    unanchored: Mapping[str, Any],
    anchored: Mapping[str, Any],
) -> str:
    probes_completed = all(
        (arm.get("probe") or {}).get("status") == "completed"
        and (arm.get("probe") or {}).get("main_state_isolated") is True
        for arm in (unanchored, anchored)
    )
    return "completed" if anchored_projection_accepted and probes_completed else "indeterminate"


def _normalize_coupled_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Convert top-level dataclass fields while preserving the native forward result."""
    normalized = dict(record)
    for key, value in record.items():
        if key == "forward":
            continue
        if hasattr(value, "__dataclass_fields__"):
            normalized[key] = asdict(value)
    return normalized


def _check_batch_conservation(record: Mapping[str, Any], engine: Any, *, label: str) -> None:
    if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
        forward = record.get("forward")
        forward = forward if isinstance(forward, Mapping) else {}

        def diagnostic(key: str) -> Any:
            value = record.get(key)
            if value is None:
                value = forward.get(key)
            return value

        failure_message = diagnostic("failure_message")
        solver_error_event = json.dumps(
            _jsonable(diagnostic("solver_error_event")),
            ensure_ascii=False,
            sort_keys=True,
        )
        failure_step_diagnostic = json.dumps(
            _jsonable(diagnostic("failure_step_diagnostic")),
            ensure_ascii=False,
            sort_keys=True,
        )
        failure_traceback = diagnostic("failure_traceback")
        raise RuntimeError(
            f"{label} failed:\n"
            f"status={record.get('status')}\n"
            f"accepted_for_continuation={record.get('accepted_for_continuation')}\n"
            f"forward_status={forward.get('status')}\n"
            f"failure_message={failure_message}\n"
            f"solver_error_event={solver_error_event}\n"
            f"failure_step_diagnostic={failure_step_diagnostic}\n"
            f"failure_traceback={failure_traceback}"
        )
    li_res = float(record["whole_cell_lithium_balance_residual_mol"])
    pore_res = float(record["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"])
    if not math.isfinite(li_res) or abs(li_res) > engine.amount_tolerance_mol:
        raise RuntimeError(f"{label} exceeded lithium balance tolerance: {li_res}")
    if not math.isfinite(pore_res) or abs(pore_res) > engine.volume_tolerance_m3:
        raise RuntimeError(f"{label} exceeded pore volume tolerance: {pore_res}")
    if (record.get("dryout_observables") or {}).get("physical_state_valid") is False:
        raise RuntimeError(f"{label} reported invalid physical state")


def _run_isolated_0p1c_qv_probe(
    *,
    engine: Any,
    obs_qv: np.ndarray,
    arm_label: str,
) -> dict[str, Any]:
    """Run one isolated four-step 0.1C charge/discharge probe from the arm state."""
    from cccv_simulation.endpoint_initial_state import compute_0p1c_qv_summary
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff, rpt_mode_list
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    mode = next(item for item in rpt_mode_list() if float(item["charge_c_rate"]) == 0.1)
    specs = [dict(step) for group in ("full_charge_steps", "full_discharge_steps") for step in mode[group]]
    for step in specs:
        step["termination_kind"] = "event"
    expected_phases = [
        "RPT_charge_CC",
        "RPT_charge_CV",
        "RPT_discharge_CC",
        "RPT_discharge_CV",
    ]
    if len(specs) != 4 or [step.get("phase") for step in specs] != expected_phases:
        raise RuntimeError("registered 0.1C probe must contain exactly four CC/CV steps")

    snapshot_before = engine._snapshot()
    inventories_before = _extract_solution_inventories(
        engine.state, engine.boundary, engine._pending_handoff
    )
    started = time.perf_counter()
    try:
        forward = _make_engine_forward(engine)
        provenance = dict(engine.state_provenance)
        coupled = _normalize_coupled_record(_run_coupled_boundary_cycle(
            forward,
            cycle_number=RPT400_CYCLE,
            rpt_cycle=RPT400_CYCLE,
            boundary=deepcopy(engine.boundary),
            mechanical_lam_increment_mol=float(engine.mechanical_lam_increment_mol),
            ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
            forward_call=lambda: forward._run(
                key=f"r5_contrast1_{arm_label}_d400_qv_probe",
                phase="capacity_probe",
                cycle_number=RPT400_CYCLE,
                protocol_code="D",
                specs=specs,
                starting_solution=engine.state,
                starting_state_provenance=provenance,
                completion_provenance={
                    **provenance,
                    "cell_id": CELL8_ID,
                    "completed_cycle": RPT400_CYCLE,
                    "rpt_cycle": RPT400_CYCLE,
                    "completed_event": f"r5_contrast1_{arm_label}_d400_qv_probe_complete",
                    "state_kind": "pybamm_solution",
                    "is_counterfactual": True,
                    "full_rpt_protocol_complete": False,
                    "source": "r5_d400_isolated_0p1c_four_step_probe",
                },
            ),
        ))
        _check_batch_conservation(coupled, engine, label=f"{arm_label}_d400_qv_probe")
        step_results = coupled["forward"]["step_results"]
        if len(step_results) != 4 or [step.get("phase") for step in step_results] != expected_phases:
            raise RuntimeError(f"{arm_label} probe did not execute exactly four registered steps")
        if any(step.get("event_completed") is not True for step in step_results):
            raise RuntimeError(f"{arm_label} probe did not reach all four cutoff events")
        qv_summary = compute_0p1c_qv_summary(step_results[2:], observation_qv=obs_qv)
        if qv_summary.get("status") != "completed":
            raise RuntimeError(f"{arm_label} probe Q-V summary failed: {qv_summary}")
        final_solution = coupled["forward"]["continuation_solution"].last_state
        final_boundary, final_handoff = rebuild_boundary_and_handoff(coupled)
        inventories_after = _extract_solution_inventories(
            final_solution, final_boundary, final_handoff
        )
        snapshot_after = engine._snapshot()
        state_isolated = (
            snapshot_after.state is snapshot_before.state
            and snapshot_after.boundary is snapshot_before.boundary
            and snapshot_after.handoff is snapshot_before.handoff
            and snapshot_after.model_time_s == snapshot_before.model_time_s
            and snapshot_after.mechanical_lam_increment_mol
            == snapshot_before.mechanical_lam_increment_mol
            and dict(snapshot_after.provenance) == dict(snapshot_before.provenance)
        )
        boundary_update = coupled["boundary_update"]
        pore_residual = float(
            boundary_update["diagnostics"]["physical_pore_volume_conservation_residual_m3"]
        )
        li_residual = float(coupled["whole_cell_lithium_balance_residual_mol"])
        li_deltas = {
            name: float(inventories_after["solution"][name] - inventories_before["solution"][name])
            for name in inventories_before["solution"]
            if name.endswith("_mol") and name in inventories_after["solution"]
        }
        probe_status = "completed" if state_isolated else "failed"
        return {
            "arm": arm_label,
            "status": probe_status,
            **({} if state_isolated else {
                "failure_reason": "RuntimeError: isolated probe changed the main engine state",
            }),
            "probe": {
                "status": probe_status,
                "protocol": "registered_0p1c_four_step_charge_discharge",
                "step_count": len(step_results),
                "wall_time_s": time.perf_counter() - started,
                "capacity_ah": float(qv_summary["model_capacity_ah"]) if state_isolated else None,
                "raw_net_ah": float(qv_summary["model_capacity_ah"]) if state_isolated else None,
                "encoded_qv_rmse_vs_cell8_rpt400": qv_summary["encoded_qv_rmse"],
                "qv_summary": qv_summary,
                "cutoff_events": [
                    {
                        "phase": step.get("phase"),
                        "expected_termination": step.get("expected_termination"),
                        "actual_termination": step.get("actual_termination"),
                        "event_completed": step.get("event_completed"),
                    }
                    for step in step_results
                ],
                "inventories_before": inventories_before,
                "inventories_after": inventories_after,
                "lithium_pool_deltas_mol": li_deltas,
                "whole_cell_lithium_balance_residual_mol": li_residual,
                "physical_pore_volume_conservation_residual_m3": pore_residual,
                "boundary_update_diagnostics": boundary_update["diagnostics"],
                "handoff_before": inventories_before.get("handoff"),
                "handoff_after": inventories_after.get("handoff"),
                "main_state_isolated": state_isolated,
            },
        }
    except Exception as exc:
        return {
            "arm": arm_label,
            "status": "failed",
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "probe": {
                "status": "failed",
                "step_count": len(specs),
                "wall_time_s": time.perf_counter() - started,
            },
        }


def preflight_contrast1(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate phase alignment and 11D source without calling any DFN solver."""
    output_dir = Path(output_dir).expanduser().resolve()
    _require_outputs_absent([output_dir / "preflight.json"], label="preflight output")
    ctx = load_cell8_pre_rpt400_context(
        repo_root=repo_root, data_root=data_root, results_root=results_root
    )
    fixed_11d_audit = _fixed_11d_phase_audit(ctx)
    payload = {
        "created_at_utc": _utc_now(),
        "status": "passed",
        "simulation_executed": False,
        "cell_id": CELL8_ID,
        "pre_checkpoint": str(ctx["pre_path"]),
        "pre_completed_event": ctx["pre_ckpt"].provenance.get("completed_event"),
        "frozen_7d_log10": list(ctx["pre_ckpt"].seven_d_log10_values),
        "phase_and_fixed_11d": fixed_11d_audit,
        "plan": {
            "shared_fork_phase": ctx["pre_ckpt"].provenance.get("completed_event"),
            "common_input_checkpoint": str(ctx["pre_path"]),
            "rpt_batches_replayed": 0,
            "unanchored_arm": "Use pre_rpt400_state unchanged",
            "anchored_arm": "Project the same D400 state using fixed registered 11D coordinates and its frozen 7D",
            "probe_steps": [
                "0.1C CC charge to 4.2 V",
                "4.2 V CV charge to 0.05C",
                "0.1C CC discharge to 2.5 V",
                "2.5 V CV discharge to 0.05C",
            ],
            "probe_step_count_per_arm": 4,
            "probe_per_arm_count": 1,
            "probe_isolation": "Each arm forks directly from the shared saved D400 endpoint; probes never rejoin",
        },
        **QUALITY_FLAGS,
    }
    write_json_exclusive(output_dir / "preflight.json", payload)
    return payload


def run_contrast1(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run the frozen D400-phase anchor probe on one CPUcompute core."""
    output_dir = Path(output_dir).expanduser().resolve()
    result_path = output_dir / "contrast1_result.json"
    _require_outputs_absent([result_path], label="Contrast 1 result")

    from cccv_simulation.endpoint_initial_state import (
        build_endpoint_corrected_state,
        rebuild_endpoint_candidate_target_state,
    )
    from cccv_simulation.endpoint_state import (
        EndpointCheckpoint,
        EndpointStateProjectionInfeasible,
        NativeEndpointContext,
    )
    from cccv_simulation.endpoint_target import DEFAULT_PRIOR_CONFIG, load_observation_qv
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.wetted_domain_forward import evaluate_wetted_initial_state, wetted_audit_runtime_kwargs
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import (
        EndpointRPTCondition,
        build_endpoint_state_mapping_request,
    )
    from identification_7d.fixed_parameters import build_endpoint_fixed_parameter_candidate

    started_total = time.perf_counter()
    ctx = load_cell8_pre_rpt400_context(
        repo_root=repo_root, data_root=data_root, results_root=results_root
    )
    fixed_11d_audit = _fixed_11d_phase_audit(ctx)
    coords_11d = _registered_fixed_11d_coordinates(ctx)
    base_engine = ctx["base_engine"]
    pre_ckpt = ctx["pre_ckpt"]
    pre_provenance = dict(pre_ckpt.provenance)
    source_phase = str(pre_provenance.get("completed_event", ""))
    if source_phase != "rpt400_not_started_after_d400":
        raise ValueError(f"Contrast 1 requires the D400 cutoff phase, got {source_phase!r}")

    obs_qv = load_observation_qv(ctx["data_root"], cell_id=CELL8_ID, rpt_cycle=RPT400_CYCLE)
    obs_report = _read_json(ctx["repo_root"] / "data/LG_MJ1/observations/cell_8/rpt_400/report.json")
    obs_0p1c_ah = float(obs_report["endpoint_capacity_ah"])
    action_history = list(ctx["action_history"])

    unanchored_engine = _adopt_checkpoint_on_engine(
        base_engine,
        pre_ckpt,
        action_history=action_history,
    )
    unanchored_result = _run_isolated_0p1c_qv_probe(
        engine=unanchored_engine,
        obs_qv=obs_qv,
        arm_label="unanchored",
    )

    corrected = None
    mapping_request = None
    target_candidate = None
    target_forward_init = None
    candidate_boundary = None
    identity_handoff = None
    candidate_projection_delta = None
    accepted_handoff_record = None
    projection_error = None
    prior_cfg = load_prior_config(ctx["repo_root"] / DEFAULT_PRIOR_CONFIG)
    native_ctx = NativeEndpointContext(
        cell_id=CELL8_ID,
        rpt_cycle=RPT400_CYCLE,
        source_phase=source_phase,
        source_status=str(pre_provenance.get("state_kind", "pybamm_solution")),
        source_member=str(obs_report["source_member"]),
        source_state_provenance=pre_provenance,
        native_solution=pre_ckpt.native_solution,
        boundary=pre_ckpt.boundary,
        pending_handoff=pre_ckpt.pending_handoff,
        mechanical_lam_increment_mol=float(pre_ckpt.mechanical_lam_increment_mol),
        model_time_s=float(pre_ckpt.model_time_s),
        seven_d_log10_values=tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
        sei_reference_thickness_m=float(pre_ckpt.sei_reference_thickness_m),
        soc_zero_anchor_discharge_capacity_ah=None,
        source_input_metadata={},
    )
    condition = EndpointRPTCondition(observation_qv=obs_qv, native_context=native_ctx)
    mapping_request = build_endpoint_state_mapping_request(
        condition, coords_11d, prior_config=prior_cfg
    )
    target_candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_engine.candidate.parameter_values,
        sampling_parameter_names=tuple(mapping_request.sampling_parameter_names),
        physical_parameters_by_name=dict(mapping_request.physical_parameters_by_name),
        seven_d_log10_values=tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
        seven_d_role="native_checkpoint_preserved",
        sei_reference_thickness_m=float(pre_ckpt.sei_reference_thickness_m),
    )
    with corrected_spatial_averages():
        target_forward_init = _make_engine_forward(
            base_engine,
            handoff=pre_ckpt.pending_handoff,
            parameter_values=target_candidate.parameter_values,
        )
        try:
            corrected = build_endpoint_corrected_state(
                mapping_request,
                forward=target_forward_init,
                accessible_fraction=float(pre_ckpt.boundary.accessible_fraction),
                seven_d_role="native_checkpoint_preserved",
            )
        except EndpointStateProjectionInfeasible as exc:
            projection_error = exc

    if projection_error is None:
        with corrected_spatial_averages():
            audit_target = evaluate_wetted_initial_state(
                target_forward_init.model,
                target_candidate.parameter_values,
                target_forward_init.solver,
                target_forward_init.var_pts,
                fraction=float(pre_ckpt.boundary.accessible_fraction),
                **wetted_audit_runtime_kwargs(
                    target_forward_init,
                    model=target_forward_init.model,
                    solver=target_forward_init.solver,
                    var_pts=target_forward_init.var_pts,
                ),
            )
            try:
                (
                    identity_handoff,
                    candidate_boundary,
                    candidate_projection_delta,
                    accepted_handoff_record,
                ) = rebuild_endpoint_candidate_target_state(
                    pre_ckpt.boundary,
                    pre_ckpt.pending_handoff,
                    accessible_fraction=float(pre_ckpt.boundary.accessible_fraction),
                    audit=audit_target,
                )
            except ValueError as exc:
                candidate_domain_errors = (
                    "candidate electrolyte lithium must be finite and positive",
                    "candidate accessible pore volume must be finite and positive",
                )
                if not any(message in str(exc) for message in candidate_domain_errors):
                    raise
                projection_error = exc

    if projection_error is None:
        anchored_engine = _adopt_checkpoint_on_engine(
            base_engine,
            EndpointCheckpoint(
                metadata={"cell_id": CELL8_ID, "rpt_cycle": RPT400_CYCLE},
                provenance=dict(corrected.provenance),
                native_solution=corrected.solution,
                boundary=candidate_boundary,
                pending_handoff=identity_handoff,
                mechanical_lam_increment_mol=float(pre_ckpt.mechanical_lam_increment_mol),
                model_time_s=float(pre_ckpt.model_time_s),
                seven_d_log10_values=tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
                sei_reference_thickness_m=float(pre_ckpt.sei_reference_thickness_m),
            ),
            action_history=action_history,
            provenance_updates=corrected.provenance,
        )
        anchored_engine.candidate = target_candidate
        anchored_engine.parameter_values = target_candidate.parameter_values
        anchored_engine._state_provenance["counterfactual_action_history"] = action_history

    if projection_error is None:
        clipping_performed = _projection_clipping_performed(corrected, mapping_request)
        projection_audit = {
            "anchored_projection_accepted": True,
            "rejection_reason": None,
            "clipping_performed": clipping_performed,
            "out_of_bounds_rejected_without_clipping": False,
            "mapping_name": corrected.provenance.get("mapping_name"),
            "source_phase": source_phase,
            "sampling_coordinates_source": fixed_11d_audit["source_path"],
            "sampling_coordinates_11d": coords_11d.tolist(),
            "inventories_before": corrected.inventories_before,
            "inventories_after_handoff_before_projection": corrected.provenance.get(
                "inventories_after_handoff_before_projection"
            ),
            "inventories_after_projection": corrected.inventories_after,
            "source_to_handoff_delta": corrected.provenance.get("source_to_handoff_delta"),
            "candidate_projection_delta": corrected.provenance.get("candidate_projection_delta"),
            "candidate_projection_delta_rebound": candidate_projection_delta,
            "delta_particle_lithium_mol": corrected.delta_particle_lithium_mol,
            "accepted_handoff": accepted_handoff_record,
        }
        anchored_result = _run_isolated_0p1c_qv_probe(
            engine=anchored_engine,
            obs_qv=obs_qv,
            arm_label="anchored",
        )
    else:
        is_bounds_rejection = isinstance(projection_error, EndpointStateProjectionInfeasible)
        rejection_reason = f"{type(projection_error).__name__}: {projection_error}"
        if corrected is None:
            projection_audit = _projection_rejection_diagnostics(
                rejection_reason=rejection_reason,
                out_of_bounds_rejected_without_clipping=is_bounds_rejection,
            )
        else:
            projection_audit = {
                "anchored_projection_accepted": False,
                "rejection_reason": rejection_reason,
                "clipping_performed": (
                    _projection_clipping_performed(corrected, mapping_request)
                    if mapping_request is not None
                    else None
                ),
                "out_of_bounds_rejected_without_clipping": False,
            }
        projection_audit.update(
            source_phase=source_phase,
            sampling_coordinates_source=fixed_11d_audit["source_path"],
            sampling_coordinates_11d=coords_11d.tolist(),
        )
        anchored_result = {
            "arm": "anchored",
            "status": "skipped_projection_rejected",
            "failure_reason": rejection_reason,
            "probe": None,
        }

    un_capacity = (unanchored_result.get("probe") or {}).get("capacity_ah")
    anchored_capacity = (anchored_result.get("probe") or {}).get("capacity_ah")
    un_error_mAh = None if un_capacity is None else 1000.0 * (float(un_capacity) - obs_0p1c_ah)
    an_error_mAh = None if anchored_capacity is None else 1000.0 * (float(anchored_capacity) - obs_0p1c_ah)
    un_abs_error_mAh = None if un_error_mAh is None else abs(un_error_mAh)
    an_abs_error_mAh = None if an_error_mAh is None else abs(an_error_mAh)
    anchored_improves = (
        None
        if an_abs_error_mAh is None or un_abs_error_mAh is None
        else an_abs_error_mAh < un_abs_error_mAh
    )
    anchored_below_5 = None if an_abs_error_mAh is None else an_abs_error_mAh < 5.0
    status = _contrast1_status(
        anchored_projection_accepted=projection_audit["anchored_projection_accepted"],
        unanchored=unanchored_result,
        anchored=anchored_result,
    )
    shared_state_inventories = _extract_solution_inventories(
        pre_ckpt.native_solution, pre_ckpt.boundary, pre_ckpt.pending_handoff
    )
    payload = {
        "created_at_utc": _utc_now(),
        "status": status,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_node": os.environ.get("SLURM_NODELIST"),
        "git_commit_sha": _git_commit_sha(ctx["repo_root"]),
        "cell_id": CELL8_ID,
        "rpt_cycle": RPT400_CYCLE,
        "source_checkpoint": str(ctx["pre_path"]),
        "source_phase": source_phase,
        "frozen_7d_log10": list(pre_ckpt.seven_d_log10_values),
        "fixed_11d_coordinates_source": fixed_11d_audit["source_path"],
        "fixed_11d_sampling_coordinates": coords_11d.tolist(),
        "shared_input_state": {
            "checkpoint": str(ctx["pre_path"]),
            "phase": source_phase,
            "model_time_s": float(pre_ckpt.model_time_s),
            "frozen_7d_log10": list(pre_ckpt.seven_d_log10_values),
            "inventories": shared_state_inventories,
        },
        "anchored_projection_accepted": projection_audit["anchored_projection_accepted"],
        "projection_rejection_reason": projection_audit.get("rejection_reason"),
        "projection_audit": projection_audit,
        "observed_cell8_rpt400_0p1c_ah": obs_0p1c_ah,
        "arms": {"unanchored": unanchored_result, "anchored": anchored_result},
        "comparison": {
            "observed_cell8_rpt400_0p1c_ah": obs_0p1c_ah,
            "unanchored_0p1c_signed_error_mAh": un_error_mAh,
            "unanchored_0p1c_abs_error_mAh": un_abs_error_mAh,
            "anchored_0p1c_signed_error_mAh": an_error_mAh,
            "anchored_0p1c_abs_error_mAh": an_abs_error_mAh,
            "anchored_minus_unanchored_0p1c_mAh": (
                None
                if un_capacity is None or anchored_capacity is None
                else 1000.0 * (float(anchored_capacity) - float(un_capacity))
            ),
            "anchored_improves_absolute_error": anchored_improves,
            "anchored_abs_error_below_5_mAh": anchored_below_5,
            "anchored_improves_and_below_5_mAh": (
                None if anchored_improves is None or anchored_below_5 is None
                else anchored_improves and anchored_below_5
            ),
            "scientific_conclusion_scope": "fixed_registered_11d_d400_projection_sensitivity_only",
        },
        "total_wall_time_s": time.perf_counter() - started_total,
        **QUALITY_FLAGS,
    }
    write_json_exclusive(result_path, payload)
    return payload

def compute_sham_conditioning_plan(
    *,
    pre_ckpt: Any,
    post_ckpt: Any,
    target_elapsed_s: float,
    trim_c_rate: float = SHAM_TRIM_C_RATE,
    stripping_compensation_li_mol: float = 0.0,
) -> dict[str, Any]:
    """Compute pre-solve fixed sham rest and low-rate CC trim durations."""
    import pybamm

    if not math.isfinite(target_elapsed_s) or target_elapsed_s <= 0:
        raise ValueError("target_elapsed_s must be finite and positive")
    if not math.isclose(
        float(target_elapsed_s), SHAM_TARGET_ELAPSED_S, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("RPT400 elapsed-time target differs from the frozen registered value")
    if not math.isfinite(trim_c_rate) or trim_c_rate <= 0:
        raise ValueError("trim_c_rate must be finite and positive")
    if not math.isfinite(stripping_compensation_li_mol) or stripping_compensation_li_mol < 0:
        raise ValueError("stripping_compensation_li_mol must be finite and non-negative")

    pre_sol = pre_ckpt.native_solution
    post_sol = post_ckpt.native_solution
    pre_neg = float(np.asarray(pre_sol["Average negative particle stoichiometry"].entries).reshape(-1)[-1])
    post_neg = float(np.asarray(post_sol["Average negative particle stoichiometry"].entries).reshape(-1)[-1])
    pre_pos = float(np.asarray(pre_sol["Average positive particle stoichiometry"].entries).reshape(-1)[-1])
    post_pos = float(np.asarray(post_sol["Average positive particle stoichiometry"].entries).reshape(-1)[-1])
    li_n_pre = float(
        np.asarray(pre_sol["Total lithium in primary phase in negative electrode [mol]"].entries).reshape(-1)[-1]
    )
    n_n_max = li_n_pre / pre_neg
    if not math.isclose(post_neg, SHAM_TARGET_NEG_STO, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("RPT400 treatment endpoint differs from the frozen negative-stoichiometry target")
    delta_theta = SHAM_TARGET_NEG_STO - pre_neg
    if delta_theta <= 0:
        raise ValueError("pre-RPT400 neg stoichiometry must be below post-RPT400 target for charge trim")
    delta_li_mol = n_n_max * delta_theta
    if stripping_compensation_li_mol >= delta_li_mol and stripping_compensation_li_mol > 0:
        raise ValueError("stripping compensation must be smaller than the gross lithium trim")
    net_trim_delta_li_mol = delta_li_mol - stripping_compensation_li_mol
    faraday = float(pybamm.constants.F.value)
    charge_coulombs = net_trim_delta_li_mol * faraday
    stripping_compensation_charge_c = stripping_compensation_li_mol * faraday
    trim_current_a = float(trim_c_rate) * NOMINAL_CAPACITY_AH
    trim_duration_s = charge_coulombs / trim_current_a
    rest_duration_s = float(target_elapsed_s) - trim_duration_s
    if rest_duration_s <= 0:
        raise ValueError("sham rest duration must remain positive")
    return {
        "pre_neg_sto": pre_neg,
        "target_neg_sto": SHAM_TARGET_NEG_STO,
        "pre_pos_sto": pre_pos,
        "target_pos_sto": post_pos,
        "n_n_max_pre_mol": n_n_max,
        "delta_neg_sto": delta_theta,
        "faraday_c_per_mol": faraday,
        "stripping_compensation_li_mol": float(stripping_compensation_li_mol),
        "stripping_compensation_charge_c": stripping_compensation_charge_c,
        "gross_delta_li_mol": delta_li_mol,
        "net_trim_delta_li_mol": net_trim_delta_li_mol,
        "expected_trim_delta_li_mol": net_trim_delta_li_mol,
        "expected_trim_charge_c": charge_coulombs,
        "expected_trim_charge_mah": charge_coulombs / 3.6,
        "trim_c_rate": float(trim_c_rate),
        "trim_current_a": trim_current_a,
        "trim_duration_s": trim_duration_s,
        "rest_duration_s": rest_duration_s,
        "target_elapsed_model_time_s": float(target_elapsed_s),
        "neg_sto_atol": SHAM_NEG_STO_ATOL,
        "time_atol_s": SHAM_TIME_ATOL_S,
    }


def sham_step_specs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build the two-step [0A rest, low-rate CC trim] experiment specification."""
    return [
        {
            "phase": "sham_rpt400_rest_0a",
            "control": "REST",
            "direction": "rest",
            "termination_kind": "duration",
            "duration_s": float(plan["rest_duration_s"]),
        },
        {
            "phase": "sham_rpt400_soc_trim_cc",
            "control": "CC",
            "direction": "charge",
            "c_rate": float(plan["trim_c_rate"]),
            "nominal_current_a": float(plan["trim_current_a"]),
            "termination_kind": "duration",
            "duration_s": float(plan["trim_duration_s"]),
        },
    ]


def _build_sham_d401_forward_class(
    *, expected_solution: Any, expected_model_time_s: float
):
    from cccv_simulation.rpt_protocol import cycle_step_list
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    class ShamMatchedD401Forward(JouleMj1WettedDomainForward):
        def run_m_cycle(
            self,
            *,
            cycle_number,
            starting_solution,
            starting_state_provenance,
            cell_id,
            protocol_code,
            history_code,
            allow_counterfactual_transition=False,
            continuous_action=None,
        ):
            prov = starting_state_provenance
            if (
                (cell_id, cycle_number, protocol_code, history_code) != (CELL8_ID, D401_CYCLE, "D", "DMMHD")
                or allow_counterfactual_transition is not True
                or continuous_action is not None
                or starting_solution is not expected_solution
                or prov.get("completed_cycle") != RPT400_CYCLE
                or prov.get("completed_event") != "sham_rpt400_matched_rest_and_trim_complete"
                or prov.get("full_rpt_protocol_complete") is not False
                or prov.get("no_rpt_sham_control") is not True
            ):
                raise ValueError(
                    "sham D401 forward requires the verified equal-time/anode-stoichiometry sham endpoint"
                )
            self._require_solution(starting_solution, "sham conditioned native solution")
            return self._run(
                key="r5_sham_matched_d401",
                phase="ageing_cycle",
                cycle_number=D401_CYCLE,
                protocol_code="D",
                specs=cycle_step_list("D"),
                starting_solution=starting_solution,
                starting_state_provenance=prov,
                completion_provenance={
                    "cell_id": CELL8_ID,
                    "completed_cycle": D401_CYCLE,
                    "completed_event": "m_cycle_complete",
                    "protocol_code": "D",
                    "state_kind": "pybamm_solution",
                    "is_counterfactual": True,
                    "source": "r5_diagnostic_matched_sham_d401",
                    "no_rpt_sham_control": True,
                    "full_rpt_protocol_complete": False,
                    "production_continuation_eligible": False,
                    "sham_source_model_time_s": expected_model_time_s,
                },
            )

    return ShamMatchedD401Forward


def _run_sham_probe_and_d401_if_matched(
    *,
    matching_passed: bool,
    sham_engine: Any,
    sham_forward_cls: Any,
) -> dict[str, Any]:
    """Only a matched sham may run its isolated probe and D401 continuation."""
    if not matching_passed:
        return {
            "status": "indeterminate",
            "d401_executed": False,
            "sham_probe": None,
            "d401_record": None,
            "d401_wall_time_s": None,
        }

    from cccv_simulation.spatial_average import corrected_spatial_averages

    with corrected_spatial_averages():
        sham_probe = sham_engine.probe_capacity(cycle_index=RPT400_CYCLE)
        sham_engine.forward_factory = sham_forward_cls
        t_d401 = time.perf_counter()
        d401_record = sham_engine.run_cycle(D401_CYCLE, explicit_protocol_code="D")
        d401_wall_time_s = time.perf_counter() - t_d401
    return {
        "status": "completed_matched",
        "d401_executed": True,
        "sham_probe": sham_probe,
        "d401_record": d401_record,
        "d401_wall_time_s": d401_wall_time_s,
    }


def _isolated_sham_probe_comparison(
    *, sham_probe: Mapping[str, Any] | None, rpt_capacity_ah: float
) -> dict[str, Any]:
    """Expose sham probe capacity only when both the engine and branch stayed isolated."""
    probe = sham_probe if isinstance(sham_probe, Mapping) else {}
    valid = (
        probe.get("status") == "completed"
        and probe.get("main_state_isolated") is True
        and probe.get("branch_state_isolated") is True
        and probe.get("capacity_ah") is not None
    )
    sham_capacity_ah = float(probe["capacity_ah"]) if valid else None
    return {
        "sham_conditioned_ah": sham_capacity_ah,
        "sham_probe_status": (
            probe.get("status") if probe else "skipped_matching_gate_failed"
        ),
        "main_state_isolated": probe.get("main_state_isolated"),
        "branch_state_isolated": probe.get("branch_state_isolated"),
        "rpt_minus_sham_0p1c_mAh": (
            None
            if sham_capacity_ah is None
            else 1000.0 * (float(rpt_capacity_ah) - sham_capacity_ah)
        ),
    }


def preflight_contrast2(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute fixed pre-solve targets and verify sham D401 wiring without solving."""
    output_dir = Path(output_dir).expanduser().resolve()
    _require_outputs_absent([output_dir / "preflight.json"], label="preflight output")
    ctx = load_cell8_pre_rpt400_context(
        repo_root=repo_root, data_root=data_root, results_root=results_root
    )
    target_elapsed = float(ctx["rpt400_json"]["model_time_delta_s"])
    plan = compute_sham_conditioning_plan(
        pre_ckpt=ctx["pre_ckpt"],
        post_ckpt=ctx["post_ckpt"],
        target_elapsed_s=target_elapsed,
    )
    specs = sham_step_specs(plan)
    payload = {
        "created_at_utc": _utc_now(),
        "status": "passed",
        "simulation_executed": False,
        "cell_id": CELL8_ID,
        "reused_artifacts": {
            "pre_rpt400_state": str(ctx["pre_path"]),
            "rpt400_treatment_state": str(ctx["post_path"]),
            "rpt400_report": str(ctx["rpt400_path"]),
            "rpt400_treatment_completed_batches": ctx["rpt400_json"]["rpt"]["accepted_batch_count"],
            "rpt400_treatment_completed_steps": ctx["rpt400_json"]["rpt"]["completed_step_count"],
            "shared_q400_1c_ah": ctx["q400_1c_ah"],
            "shared_q400_record_accepted": True,
            "reused_rpt_arm_q401_1c_ah": ctx["rpt_arm_q401_1c_ah"],
            "reused_rpt_arm_q401_record_accepted": True,
        },
        "fixed_7d_log10": list(ctx["pre_ckpt"].seven_d_log10_values),
        "pre_solve_fixed_plan": plan,
        "sham_step_specs": specs,
        "cannot_derive_from_single_cycle": ["raw_Q1_Q10", "wave_frozen_E10"],
        **QUALITY_FLAGS,
    }
    write_json_exclusive(output_dir / "preflight.json", payload)
    return payload


def preflight_contrast2_matched(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Preflight the stripping-compensated equal-time cell-8 sham without solving."""
    round5_root = Path(results_root).expanduser().resolve() / "CCCV/issue33_digital_twin/round5"
    output_dir = Path(output_dir or round5_root / "round2_cell8_sham").expanduser().resolve()
    _require_outputs_absent([output_dir / "preflight.json"], label="preflight output")
    stripping_provenance = _load_stripping_compensation_provenance(results_root)
    ctx = load_cell8_pre_rpt400_context(
        repo_root=repo_root, data_root=data_root, results_root=results_root
    )
    target_elapsed = float(ctx["rpt400_json"]["model_time_delta_s"])
    plan = compute_sham_conditioning_plan(
        pre_ckpt=ctx["pre_ckpt"],
        post_ckpt=ctx["post_ckpt"],
        target_elapsed_s=target_elapsed,
        stripping_compensation_li_mol=float(
            stripping_provenance["stripping_compensation_li_mol"]
        ),
    )
    payload = {
        "created_at_utc": _utc_now(),
        "status": "passed",
        "simulation_executed": False,
        "cell_id": CELL8_ID,
        "reused_artifacts": {
            "pre_rpt400_state": str(ctx["pre_path"]),
            "rpt400_treatment_state": str(ctx["post_path"]),
            "rpt400_report": str(ctx["rpt400_path"]),
            "rpt400_treatment_completed_batches": ctx["rpt400_json"]["rpt"]["accepted_batch_count"],
            "rpt400_treatment_completed_steps": ctx["rpt400_json"]["rpt"]["completed_step_count"],
            "shared_q400_1c_ah": ctx["q400_1c_ah"],
            "shared_q400_record_accepted": True,
            "reused_rpt_arm_q401_1c_ah": ctx["rpt_arm_q401_1c_ah"],
            "reused_rpt_arm_q401_record_accepted": True,
        },
        "fixed_7d_log10": list(ctx["pre_ckpt"].seven_d_log10_values),
        "pre_solve_fixed_plan": plan,
        "sham_step_specs": sham_step_specs(plan),
        **stripping_provenance,
        "cannot_derive_from_single_cycle": ["raw_Q1_Q10", "wave_frozen_E10"],
        **QUALITY_FLAGS,
    }
    write_json_exclusive(output_dir / "preflight.json", payload)
    return payload


def _run_contrast2(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
    matched_control: bool,
) -> dict[str, Any]:
    """Execute the equal-time & anode-stoichiometry sham + D401 control."""
    output_dir = Path(output_dir).expanduser().resolve()
    result_path = output_dir / (
        "contrast2_matched_result.json" if matched_control else "contrast2_result.json"
    )
    sham_ckpt_dir = output_dir / "sham_conditioned_state"
    d401_ckpt_dir = output_dir / "sham_d401_state"
    _require_outputs_absent(
        [result_path, sham_ckpt_dir, d401_ckpt_dir],
        label="Contrast 2 matched outputs" if matched_control else "Contrast 2 outputs",
    )
    stripping_provenance = (
        _load_stripping_compensation_provenance(results_root) if matched_control else None
    )

    from cccv_simulation.endpoint_state import EndpointCheckpoint, save_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    started_total = time.perf_counter()
    ctx = load_cell8_pre_rpt400_context(
        repo_root=repo_root, data_root=data_root, results_root=results_root
    )
    base_engine = ctx["base_engine"]
    pre_ckpt = ctx["pre_ckpt"]
    post_ckpt = ctx["post_ckpt"]
    target_elapsed = float(ctx["rpt400_json"]["model_time_delta_s"])
    plan = compute_sham_conditioning_plan(
        pre_ckpt=pre_ckpt,
        post_ckpt=post_ckpt,
        target_elapsed_s=target_elapsed,
        stripping_compensation_li_mol=(
            0.0
            if stripping_provenance is None
            else float(stripping_provenance["stripping_compensation_li_mol"])
        ),
    )
    specs = sham_step_specs(plan)

    sham_prov = dict(pre_ckpt.provenance)
    sham_prov.update(
        no_rpt_sham_control=True,
        material_volume_porosity_candidate=True,
        positive_current_candidate=True,
        counterfactual_action_history=list(ctx["action_history"]),
    )

    with corrected_spatial_averages():
        sham_runner = _make_engine_forward(base_engine, handoff=pre_ckpt.pending_handoff)
        t0 = time.perf_counter()
        sham_coupled = _normalize_coupled_record(_run_coupled_boundary_cycle(
            sham_runner,
            cycle_number=RPT400_CYCLE,
            boundary=pre_ckpt.boundary,
            mechanical_lam_increment_mol=float(pre_ckpt.mechanical_lam_increment_mol),
            ec_partial_molar_volume_m3_mol=base_engine.ec_partial_molar_volume_m3_mol,
            forward_call=lambda: sham_runner._run(
                key="r5_sham_matched_conditioning",
                phase="sham_conditioning",
                cycle_number=RPT400_CYCLE,
                protocol_code="D",
                specs=specs,
                starting_solution=pre_ckpt.native_solution,
                starting_state_provenance=sham_prov,
                completion_provenance={
                    "cell_id": CELL8_ID,
                    "completed_cycle": RPT400_CYCLE,
                    "rpt_cycle": RPT400_CYCLE,
                    "completed_event": "sham_rpt400_matched_rest_and_trim_complete",
                    "protocol_code": "D",
                    "state_kind": "pybamm_solution",
                    "is_counterfactual": True,
                    "full_rpt_protocol_complete": False,
                    "next_m_cycle": None,
                    "no_rpt_sham_control": True,
                    "material_volume_porosity_candidate": True,
                    "positive_current_candidate": True,
                    "production_continuation_eligible": False,
                },
            ),
        ))
        sham_wall_s = time.perf_counter() - t0

    _check_batch_conservation(sham_coupled, base_engine, label="sham_conditioning")
    sham_forward = sham_coupled["forward"]
    sham_steps = sham_forward["step_results"]
    if any(step.get("event_completed") is not True for step in sham_steps):
        raise RuntimeError("sham conditioning duration step did not complete its target duration/current")

    sham_sol = sham_forward["continuation_solution"].last_state
    sham_boundary, sham_handoff = rebuild_boundary_and_handoff(sham_coupled)
    sham_lam = float(sham_coupled["mechanical_lam_increment_mol"])
    actual_elapsed_s = sum(float(s["end_time_s"]) - float(s["start_time_s"]) for s in sham_steps)
    sham_model_time_s = float(pre_ckpt.model_time_s) + actual_elapsed_s

    pre_inv = _extract_solution_inventories(pre_ckpt.native_solution, pre_ckpt.boundary, pre_ckpt.pending_handoff)
    sham_inv = _extract_solution_inventories(sham_sol, sham_boundary, sham_handoff)
    post_rpt_inv = _extract_solution_inventories(
        post_ckpt.native_solution, post_ckpt.boundary, post_ckpt.pending_handoff
    )

    time_residual_s = actual_elapsed_s - float(plan["target_elapsed_model_time_s"])
    neg_sto_actual = float(sham_inv["solution"]["average_negative_particle_stoichiometry"])
    pos_sto_actual = float(sham_inv["solution"]["average_positive_particle_stoichiometry"])
    neg_sto_residual = neg_sto_actual - float(plan["target_neg_sto"])
    pos_sto_deviation = pos_sto_actual - float(plan["target_pos_sto"])
    time_matched = abs(time_residual_s) <= SHAM_TIME_ATOL_S
    neg_sto_matched = abs(neg_sto_residual) <= SHAM_NEG_STO_ATOL
    matching_passed = bool(time_matched and neg_sto_matched)

    sham_end_prov = dict(sham_forward["continuation_state_provenance"])
    sham_end_prov["counterfactual_action_history"] = list(ctx["action_history"])
    if not matched_control or matching_passed:
        save_endpoint_checkpoint(
            sham_ckpt_dir,
            {
                "cell_id": CELL8_ID,
                "rpt_cycle": RPT400_CYCLE,
                "batch": {"kind": "sham_matched_conditioning", "cell_id": CELL8_ID, "cycle": RPT400_CYCLE},
                "provenance": sham_end_prov,
                "solution": sham_sol,
                "boundary": sham_boundary,
                "handoff": sham_handoff,
                "mechanical_lam_increment_mol": sham_lam,
                "model_time_s": sham_model_time_s,
                "seven_d_log10_values": tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
                "sei_reference_thickness_m": float(pre_ckpt.sei_reference_thickness_m),
            },
        )

    shared_q400_ah = float(ctx["q400_1c_ah"])
    rpt_q401_ah = float(ctx["rpt_arm_q401_1c_ah"])
    j_rpt_mah = 1000.0 * (rpt_q401_ah - shared_q400_ah)
    sham_probe = None
    d401_record = None
    d401_wall_s = None
    sham_q401_ah = None
    j_sham_mah = None
    sham_engine = None
    sham_forward_cls = None
    if matching_passed:
        sham_engine = _adopt_checkpoint_on_engine(
            base_engine,
            EndpointCheckpoint(
                metadata={"cell_id": CELL8_ID, "rpt_cycle": RPT400_CYCLE},
                provenance=sham_end_prov,
                native_solution=sham_sol,
                boundary=sham_boundary,
                pending_handoff=sham_handoff,
                mechanical_lam_increment_mol=sham_lam,
                model_time_s=sham_model_time_s,
                seven_d_log10_values=tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
                sei_reference_thickness_m=float(pre_ckpt.sei_reference_thickness_m),
            ),
            action_history=ctx["action_history"],
            provenance_updates=sham_end_prov,
        )
        sham_forward_cls = _build_sham_d401_forward_class(
            expected_solution=sham_sol, expected_model_time_s=sham_model_time_s
        )
    continuation = _run_sham_probe_and_d401_if_matched(
        matching_passed=matching_passed,
        sham_engine=sham_engine,
        sham_forward_cls=sham_forward_cls,
    )
    sham_probe = continuation["sham_probe"]
    raw_d401_record = continuation["d401_record"]
    d401_record = (
        _normalize_coupled_record(raw_d401_record)
        if isinstance(raw_d401_record, Mapping)
        else raw_d401_record
    )
    d401_wall_s = continuation["d401_wall_time_s"]
    if continuation["d401_executed"]:
        _check_batch_conservation(d401_record, sham_engine, label="sham_d401")
        d401_steps = [
            step for step in (d401_record.get("forward") or {}).get("step_results", [])
            if step.get("direction") == "discharge"
        ]
        if [s.get("phase") for s in d401_steps] != ["discharge_CC", "discharge_CV"] or any(
            s.get("event_completed") is not True for s in d401_steps
        ):
            raise RuntimeError("sham D401 failed to complete 1C CC-CV discharge")
        sham_q401_ah = float(math.fsum(float(s["discharge_capacity_change_ah"]) for s in d401_steps))
        j_sham_mah = 1000.0 * (sham_q401_ah - shared_q400_ah)

        d401_prov = dict(sham_engine.state_provenance)
        d401_prov.update(
            no_rpt_sham_control=True,
            full_rpt_protocol_complete=False,
            next_m_cycle=None,
            production_continuation_eligible=False,
        )
        save_endpoint_checkpoint(
            d401_ckpt_dir,
            {
                "cell_id": CELL8_ID,
                "rpt_cycle": D401_CYCLE,
                "batch": {"kind": "sham_matched_d401", "cell_id": CELL8_ID, "cycle": D401_CYCLE},
                "provenance": d401_prov,
                "solution": sham_engine.state,
                "boundary": sham_engine.boundary,
                "handoff": sham_engine._pending_handoff,
                "mechanical_lam_increment_mol": sham_engine.mechanical_lam_increment_mol,
                "model_time_s": sham_engine.model_time_s,
                "seven_d_log10_values": tuple(float(v) for v in pre_ckpt.seven_d_log10_values),
                "sei_reference_thickness_m": float(pre_ckpt.sei_reference_thickness_m),
            },
        )

    paired_probes = _read_json(ctx["r4_dir"] / "no_rpt_control_coupled/paired_0p1c_probes.json")
    old_score = _read_json(ctx["r4_dir"] / "no_rpt_control_coupled/control_score.json")
    sham_probe_comparison = _isolated_sham_probe_comparison(
        sham_probe=sham_probe,
        rpt_capacity_ah=float(paired_probes["post_rpt400"]["capacity_ah"]),
    )
    trim_step = sham_steps[1]
    rest_step = sham_steps[0]
    dry_sham = sham_coupled["dryout_observables"]["loss_increments_mol"]

    status = continuation["status"]
    payload = {
        "created_at_utc": _utc_now(),
        "status": status,
        "d401_executed": continuation["d401_executed"],
        "git_commit_sha": _git_commit_sha(ctx["repo_root"]),
        "matching_gate": {
            "passed": matching_passed,
            "time_matched": time_matched,
            "neg_sto_matched": neg_sto_matched,
            "time_atol_s": SHAM_TIME_ATOL_S,
            "neg_sto_atol": SHAM_NEG_STO_ATOL,
            "actual_elapsed_s": actual_elapsed_s,
            "target_elapsed_s": float(plan["target_elapsed_model_time_s"]),
            "time_residual_s": time_residual_s,
            "actual_neg_sto": neg_sto_actual,
            "target_neg_sto": float(plan["target_neg_sto"]),
            "neg_sto_residual": neg_sto_residual,
            "actual_pos_sto": pos_sto_actual,
            "target_pos_sto": float(plan["target_pos_sto"]),
            "pos_sto_deviation": pos_sto_deviation,
        },
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_node": os.environ.get("SLURM_NODELIST"),
        "cell_id": CELL8_ID,
        "source_checkpoint": str(ctx["pre_path"]),
        "reused_rpt400_checkpoint": str(ctx["post_path"]),
        "reused_rpt400_treatment": {
            "accepted_batches": ctx["rpt400_json"]["rpt"]["accepted_batch_count"],
            "completed_steps": ctx["rpt400_json"]["rpt"]["completed_step_count"],
            "full_rpt_protocol_complete": ctx["rpt400_json"]["rpt"]["full_rpt_protocol_complete"],
            "shared_q400_record_accepted": True,
            "reused_d401_record_accepted": True,
        },
        "frozen_7d_log10": list(pre_ckpt.seven_d_log10_values),
        "pre_solve_fixed_plan": plan,
        "sham_conditioning": {
            "wall_time_s": sham_wall_s,
            "rest_duration_s": float(rest_step["actual_duration_s"]),
            "trim_duration_s": float(trim_step["actual_duration_s"]),
            "trim_throughput_capacity_change_ah": float(trim_step["throughput_capacity_change_ah"]),
            "trim_coulomb_flux_c": float(trim_step["throughput_capacity_change_ah"]) * 3600.0,
            "trim_discharge_capacity_change_ah": float(trim_step["discharge_capacity_change_ah"]),
            "loss_increments_mol": {k: float(v) for k, v in dry_sham.items()},
            "lithium_balance_residual_mol": float(sham_coupled["whole_cell_lithium_balance_residual_mol"]),
            "pore_volume_residual_m3": float(
                sham_coupled["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]
            ),
            "pre_inventories": pre_inv,
            "sham_end_inventories": sham_inv,
            "rpt400_end_inventories": post_rpt_inv,
        },
        "isolated_0p1c_probes": {
            "shared_pre_rpt400_ah": float(paired_probes["shared_pre_rpt400"]["capacity_ah"]),
            "reused_post_rpt400_ah": float(paired_probes["post_rpt400"]["capacity_ah"]),
            **sham_probe_comparison,
            "sham_probe_wall_time_s": None if sham_probe is None else sham_probe.get("wall_time_s"),
        },
        "d401_comparison": {
            "status": "completed" if matching_passed else "skipped_matching_gate_failed",
            "d401_executed": continuation["d401_executed"],
            "wall_time_s": d401_wall_s,
            "shared_q400_1c_ah": shared_q400_ah,
            "reused_rpt_arm_q401_1c_ah": rpt_q401_ah,
            "sham_arm_q401_1c_ah": sham_q401_ah,
            "reused_rpt_arm_J_mAh": j_rpt_mah,
            "sham_arm_J_mAh": j_sham_mah,
            "rpt_minus_sham_J_mAh": None if j_sham_mah is None else j_rpt_mah - j_sham_mah,
            "old_62218_unmatched_no_rpt_J_mAh": float(old_score["no_rpt_arm_J_mAh"]),
            "sham_d401_lithium_residual_mol": (
                None if d401_record is None else float(d401_record["whole_cell_lithium_balance_residual_mol"])
            ),
            "sham_d401_pore_volume_residual_m3": float(
                d401_record["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]
            ) if d401_record is not None else None,
            "reused_rpt_d401_closure": old_score.get("rpt_arm_closure"),
            "cannot_derive_from_single_cycle": ["raw_Q1_Q10", "wave_frozen_E10"],
            "single_cycle_note": (
                "This counterfactual contrast runs only one cycle (D401) from RPT400; "
                "raw Q1-Q10 and frozen Wave E10 require cycles 1-10 and 1-100 and are unavailable."
            ),
        },
        "total_wall_time_s": time.perf_counter() - started_total,
        **QUALITY_FLAGS,
    }
    if stripping_provenance is not None:
        payload.update(stripping_provenance)
    write_json_exclusive(result_path, payload)
    return payload


def run_contrast2(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute legacy Contrast 2 without stripping compensation."""
    return _run_contrast2(
        repo_root=repo_root,
        data_root=data_root,
        results_root=results_root,
        output_dir=output_dir,
        matched_control=False,
    )


def run_contrast2_matched(
    *,
    repo_root: Path,
    data_root: Path,
    results_root: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the stripping-compensated sham and isolated D401 when it matches."""
    round5_root = Path(results_root).expanduser().resolve() / "CCCV/issue33_digital_twin/round5"
    return _run_contrast2(
        repo_root=repo_root,
        data_root=data_root,
        results_root=results_root,
        output_dir=Path(output_dir or round5_root / "round2_cell8_sham"),
        matched_control=True,
    )


def _report_value(value: Any, *, unit: str = "") -> str:
    if value is None:
        return "未记录"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float, np.number)):
        return f"{float(value):.15g}{unit}"
    return str(value)


def render_round2_controls_report(
    contrast1: Mapping[str, Any],
    contrast2: Mapping[str, Any],
) -> str:
    """Render the two cell-8 control result JSON objects as a compact Markdown report."""
    if not isinstance(contrast1, Mapping) or not isinstance(contrast2, Mapping):
        raise TypeError("round-two report inputs must be JSON-object mappings")
    c1_arms = contrast1.get("arms") if isinstance(contrast1.get("arms"), Mapping) else {}
    c1_effective = sum(
        1
        for arm in c1_arms.values()
        if isinstance(arm, Mapping)
        and isinstance(arm.get("probe"), Mapping)
        and arm["probe"].get("status") == "completed"
        and arm["probe"].get("main_state_isolated") is True
    )
    c2_d401_executed = contrast2.get("d401_executed") is True
    c2_gate = contrast2.get("matching_gate") or {}
    c2_sham = contrast2.get("sham_conditioning") or {}
    c2_comparison = contrast2.get("d401_comparison") or {}
    c2_probes = contrast2.get("isolated_0p1c_probes") or {}
    lines = [
        "# Issue #33 R5 round-two cell-8 controls",
        "",
        f"Generated at: {_utc_now()}",
        "",
        "## Run provenance",
        "",
        f"- Contrast 1 status / commit / Slurm job: `{contrast1.get('status', 'missing')}` / `{contrast1.get('git_commit_sha', 'not recorded')}` / `{contrast1.get('slurm_job_id', 'not recorded')}`",
        f"- Contrast 2 status / commit / Slurm job: `{contrast2.get('status', 'missing')}` / `{contrast2.get('git_commit_sha', 'not recorded')}` / `{contrast2.get('slurm_job_id', 'not recorded')}`",
        f"- Contrast 1 input checkpoint: `{contrast1.get('source_checkpoint', 'not recorded')}`",
        f"- Contrast 2 input checkpoint: `{contrast2.get('source_checkpoint', 'not recorded')}`",
        "- Denominators: Contrast 1 probes completed/expected `"
        f"{c1_effective}/2` (failed or skipped `{2 - c1_effective}/2`); "
        f"Contrast 2 sham D401 executed/expected `{int(c2_d401_executed)}/1`.",
        "",
        "## Contrast 1 — D400-phase fixed-coordinate anchor",
        "",
        f"- Status: `{contrast1.get('status', 'missing')}`; anchored projection accepted: `{contrast1.get('anchored_projection_accepted', 'not recorded')}`.",
        f"- Rejection reason: `{contrast1.get('projection_rejection_reason') or 'none'}`.",
        f"- Shared phase: `{contrast1.get('source_phase', 'not recorded')}`; fixed 11D source: `{contrast1.get('fixed_11d_coordinates_source', 'not recorded')}`.",
    ]
    for arm_name in ("unanchored", "anchored"):
        arm = c1_arms.get(arm_name) or {}
        probe = arm.get("probe") or {}
        probe_is_valid = (
            isinstance(probe, Mapping)
            and probe.get("status") == "completed"
            and probe.get("main_state_isolated") is True
        )
        comparison = contrast1.get("comparison") or {}
        signed_key = f"{arm_name}_0p1c_signed_error_mAh"
        abs_key = f"{arm_name}_0p1c_abs_error_mAh"
        cutoff_events = probe.get("cutoff_events") or []
        cutoff_text = ", ".join(
            f"{item.get('phase')}={item.get('event_completed')}"
            for item in cutoff_events
            if isinstance(item, Mapping)
        ) or "not recorded"
        ledger = probe.get("inventory_ledger") or probe
        if probe_is_valid:
            probe_status = "completed"
        elif not isinstance(probe, Mapping) or not probe:
            probe_status = arm.get("status", "not run")
        elif probe.get("status") == "failed" or probe.get("main_state_isolated") is False:
            probe_status = "failed"
        else:
            probe_status = "indeterminate"
        lines.extend(
            [
                f"- {arm_name}: status `{probe_status}`, capacity `{_report_value(probe.get('capacity_ah') if probe_is_valid else None, unit=' Ah')}`, signed/absolute error `{_report_value(comparison.get(signed_key) if probe_is_valid else None, unit=' mAh')}` / `{_report_value(comparison.get(abs_key) if probe_is_valid else None, unit=' mAh')}`, Q–V RMSE `{_report_value(probe.get('encoded_qv_rmse_vs_cell8_rpt400') if probe_is_valid else None)}`, cutoffs `{cutoff_text}`.",
                f"  Lithium/pore closure residuals: `{_report_value(ledger.get('whole_cell_lithium_balance_residual_mol'), unit=' mol')}` / `{_report_value(ledger.get('physical_pore_volume_conservation_residual_m3'), unit=' m3')}`.",
            ]
        )
    comparison = contrast1.get("comparison") or {}
    lines.extend(
        [
            f"- Anchored absolute error improved: `{_report_value(comparison.get('anchored_improves_absolute_error'))}`; anchored error `<5 mAh`: `{_report_value(comparison.get('anchored_abs_error_below_5_mAh'))}`.",
            f"- Projection diagnostics: clipping `{_report_value((contrast1.get('projection_audit') or {}).get('clipping_performed'))}`; out-of-bounds rejected without clipping `{_report_value((contrast1.get('projection_audit') or {}).get('out_of_bounds_rejected_without_clipping'))}`.",
            "",
            "## Contrast 2 — equal-time, anode-stoichiometry-matched sham",
            "",
            f"- Status / D401 executed: `{contrast2.get('status', 'missing')}` / `{_report_value(c2_d401_executed)}`; reused treatment: `{(contrast2.get('reused_rpt400_treatment') or {}).get('accepted_batches', 'not recorded')} batches / {(contrast2.get('reused_rpt400_treatment') or {}).get('completed_steps', 'not recorded')} steps`.",
            f"- Elapsed-time target / residual: `{_report_value(c2_gate.get('target_elapsed_s'), unit=' s')}` / `{_report_value(c2_gate.get('time_residual_s'), unit=' s')}` (atol `{_report_value(c2_gate.get('time_atol_s'), unit=' s')}`).",
            f"- Negative stoichiometry target / residual: `{_report_value(c2_gate.get('target_neg_sto'))}` / `{_report_value(c2_gate.get('neg_sto_residual'))}` (atol `{_report_value(c2_gate.get('neg_sto_atol'))}`).",
            f"- Trim duration / signed charge flux: `{_report_value(c2_sham.get('trim_duration_s'), unit=' s')}` / `{_report_value(c2_sham.get('trim_coulomb_flux_c'), unit=' C')}`; side-reaction loss increments: `{json.dumps(c2_sham.get('loss_increments_mol'), ensure_ascii=False, sort_keys=True)}`.",
            f"- Sham-conditioning lithium/pore residuals: `{_report_value(c2_sham.get('lithium_balance_residual_mol'), unit=' mol')}` / `{_report_value(c2_sham.get('pore_volume_residual_m3'), unit=' m3')}`.",
            f"- Sham 0.1C probe status / main-state isolated / branch-state isolated: `{_report_value(c2_probes.get('sham_probe_status'))}` / `{_report_value(c2_probes.get('main_state_isolated'))}` / `{_report_value(c2_probes.get('branch_state_isolated'))}`; capacity / RPT-minus-sham: `{_report_value(c2_probes.get('sham_conditioned_ah'), unit=' Ah')}` / `{_report_value(c2_probes.get('rpt_minus_sham_0p1c_mAh'), unit=' mAh')}`.",
            f"- Shared Q400 / reused RPT Q401 / sham Q401: `{_report_value(c2_comparison.get('shared_q400_1c_ah'), unit=' Ah')}` / `{_report_value(c2_comparison.get('reused_rpt_arm_q401_1c_ah'), unit=' Ah')}` / `{_report_value(c2_comparison.get('sham_arm_q401_1c_ah'), unit=' Ah')}`.",
            f"- Reused RPT J / sham J / RPT-minus-sham J: `{_report_value(c2_comparison.get('reused_rpt_arm_J_mAh'), unit=' mAh')}` / `{_report_value(c2_comparison.get('sham_arm_J_mAh'), unit=' mAh')}` / `{_report_value(c2_comparison.get('rpt_minus_sham_J_mAh'), unit=' mAh')}`.",
            f"- D401 lithium/pore residuals: `{_report_value(c2_comparison.get('sham_d401_lithium_residual_mol'), unit=' mol')}` / `{_report_value(c2_comparison.get('sham_d401_pore_volume_residual_m3'), unit=' m3')}`.",
            "",
            "## Implementation note",
            "",
            "`ageing_forward.py` duration steps now format REST and C-rate durations with `:.17g`, preserving full IEEE-754 float64 round-trip precision, including 160836.0345929644 s and 161081.856596848 s.",
            "",
        ]
    )
    return "\n".join(lines)


def publish_round2_controls_report(
    *,
    results_root: Path,
    output_path: Path | None = None,
) -> Path:
    """Render and exclusively publish the two persisted round-two control results."""
    results_root = Path(results_root).expanduser().resolve()
    round5_root = results_root / "CCCV/issue33_digital_twin/round5"
    contrast1_path = round5_root / "contrast1_11d_start_anchor/contrast1_result.json"
    contrast2_path = round5_root / "contrast2_rpt400_matched_sham/contrast2_result.json"
    contrast1 = _read_json(contrast1_path)
    contrast2 = _read_json(contrast2_path)
    report = render_round2_controls_report(contrast1, contrast2)
    destination = (
        round5_root / "round5_round2_controls_report.md"
        if output_path is None
        else Path(output_path).expanduser().resolve()
    )
    return write_text_exclusive(destination, report)
