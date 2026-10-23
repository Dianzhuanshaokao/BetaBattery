"""Load one explicitly named, accepted coupled MJ1 continuation checkpoint.

This module reads only the caller-selected source artifacts. It neither searches
for a newer run nor constructs a model or advances a cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any

import numpy as np

from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_7d_forward import (
    M_CYCLE_RANGE,
    PROTOCOL_CODE,
    RPT_DISCHARGE_CYCLES,
)
from degradation.joule_mj1_state_transfer import cache_physical_state
from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
from degradation.joule_mj1_wetted_domain_forward import WettedDomainHandoff


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_M_PHASES = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
_RPT_PHASES = ("RPT_discharge_CC", "RPT_discharge_CV")
_STATE_SERIALIZATION = "cloudpickle_trusted_local_pybamm_last_state"
_STATE_POSITION = "completed_dfn_cycle_before_accepted_boundary_remap"


@dataclass(frozen=True)
class CoupledCheckpoint:
    """A verified native state and the accepted boundary needed to continue it."""

    native_state: Any
    boundary: AccessibleDomainBoundary
    handoff: WettedDomainHandoff
    mechanical_lam_increment_mol: float
    provenance: dict[str, Any]
    source_metadata: dict[str, Any]
    attempt: dict[str, Any]
    record: dict[str, Any]
    state_handoff_cache: dict[str, Any]
    native_state_position: str


def rebuild_boundary_and_handoff(
    record: dict[str, Any],
) -> tuple[AccessibleDomainBoundary, WettedDomainHandoff]:
    """Rebuild the already accepted next boundary without applying a remap."""
    transition = record["boundary_update"]
    if transition.get("accepted") is not True:
        raise ValueError("checkpoint boundary update is not accepted")
    state = transition["state"]
    boundary = AccessibleDomainBoundary(
        state["accessible_fraction"],
        state["dry_pore_volume_m3"],
        DryoutBoundary(**state["local"]),
        SolidLithiumInventory(**state["dry_solid_increment"]),
    )
    handoff = WettedDomainHandoff(
        transition["diagnostics"]["old_accessible_fraction"],
        boundary.accessible_fraction,
        transition["source_dfn_end_liquid_lithium_mol"],
        transition["target_mixed_liquid_lithium_mol"],
        boundary.local.pore_volume_m3,
        SolidLithiumInventory(**transition["solid_transfer"]["wetted"]),
    )
    return boundary, handoff


def load_coupled_checkpoint(
    *,
    project_root: str | Path,
    source_run: str,
    source_summary: str,
    source_manifest: str,
    source_state: str,
    source_summary_sha256: str,
    source_manifest_sha256: str,
    source_state_sha256: str,
    case_name: str,
    completed_cycle: int,
    amount_tolerance_mol: float,
    batch_index: int | None = None,
) -> CoupledCheckpoint:
    """Load a specific SHA-bound accepted M-cycle or RPT batch checkpoint.

    All paths are explicit, project-relative paths. The selected record and
    artifact hashes are fully checked before native cloudpickle deserialization.
    Repeated RPT cycle numbers require an explicit batch_index. A loaded RPT
    batch remains a technical state and cannot by itself release the next M.
    """
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project_root must be a directory")
    run_path = _resolve_path(root, source_run, label="source_run")
    if not run_path.is_dir():
        raise ValueError("source_run must be a directory")
    summary_path = _resolve_path(root, source_summary, label="source_summary")
    manifest_path = _resolve_path(root, source_manifest, label="source_manifest")
    state_path = _resolve_path(root, source_state, label="source_state")
    for path in (summary_path, manifest_path, state_path):
        if not path.is_relative_to(run_path):
            raise ValueError("source summary, manifest, and state must stay inside source_run")

    _check_sha_value(source_summary_sha256, "source_summary_sha256")
    _check_sha_value(source_manifest_sha256, "source_manifest_sha256")
    _check_sha_value(source_state_sha256, "source_state_sha256")
    tolerance = _finite_real(amount_tolerance_mol, "amount_tolerance_mol")
    if tolerance <= 0:
        raise ValueError("amount_tolerance_mol must be positive")
    if not isinstance(case_name, str) or not case_name:
        raise ValueError("case_name must be explicit")
    if isinstance(completed_cycle, bool) or not isinstance(completed_cycle, int) or completed_cycle < 1:
        raise ValueError("completed_cycle must be an explicit positive integer")
    if batch_index is not None and (isinstance(batch_index, bool)
            or not isinstance(batch_index, int) or batch_index < 0):
        raise ValueError("batch_index must be an explicit nonnegative integer")

    summary_bytes = _read_verified(summary_path, source_summary_sha256, "source summary")
    manifest_bytes = _read_verified(manifest_path, source_manifest_sha256, "source manifest")
    state_bytes = _read_verified(state_path, source_state_sha256, "source state")
    summary = _json_object(summary_bytes, "source summary")
    manifest = _json_object(manifest_bytes, "source manifest")

    attempt, record = _select_record(summary, case_name, completed_cycle, batch_index=batch_index)
    forward, rpt_checkpoint_scope = _validate_record(
        record, completed_cycle, tolerance, source_state_sha256,
    )
    continuation = record["continuation_state"]
    record_state_path = _record_state_path(run_path, continuation.get("path"))
    if record_state_path != state_path:
        raise ValueError("explicit source_state path differs from the selected record")
    boundary, handoff = rebuild_boundary_and_handoff(record)
    mechanical_lam = _finite_real(
        record.get("mechanical_lam_increment_mol"), "mechanical_lam_increment_mol",
    )
    if mechanical_lam < 0:
        raise ValueError("mechanical_lam_increment_mol must be nonnegative")

    # cloudpickle is imported only after paths, artifact hashes and the selected
    # scientific acceptance record have all passed validation.
    import cloudpickle

    native_state = cloudpickle.loads(state_bytes)
    y_before = _finite_native_y(native_state, "before physical-state cache")
    state_cache = cache_physical_state(native_state)
    y_after = _finite_native_y(native_state, "after physical-state cache")
    if y_before.shape != y_after.shape or not np.array_equal(y_before, y_after):
        raise ValueError("physical-state cache changed the native checkpoint y vector")

    provenance = dict(forward["continuation_state_provenance"])
    source_metadata = {
        "source_run": _relative(root, run_path),
        "source_summary": _relative(root, summary_path),
        "source_manifest": _relative(root, manifest_path),
        "source_state": _relative(root, state_path),
        "source_summary_sha256": source_summary_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "source_state_sha256": source_state_sha256,
        "source_git_head": manifest.get("git_head"),
        "source_slurm_job_id": manifest.get("slurm_job_id"),
        "source_summary_status": summary.get("status"),
        "source_case": case_name,
        "source_cycle": completed_cycle,
        "source_manifest_role": "source_run_manifest",
        "source_state_position": continuation["state_position"],
        "source_protocol_code": forward["protocol_code"],
    }
    if rpt_checkpoint_scope is not None:
        source_metadata.update({
            "full_rpt_protocol_complete": False,
            "rpt_checkpoint_scope": rpt_checkpoint_scope,
            "source_batch_index": record.get("batch", {}).get("batch_index"),
        })
    return CoupledCheckpoint(
        native_state=native_state,
        boundary=boundary,
        handoff=handoff,
        mechanical_lam_increment_mol=mechanical_lam,
        provenance=provenance,
        source_metadata=source_metadata,
        attempt=attempt,
        record=record,
        state_handoff_cache=state_cache,
        native_state_position="saved_native_before_boundary_remap",
    )


def _resolve_path(root: Path, relative: str, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"{label} must be an explicit project-relative path")
    try:
        path = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} does not resolve to an existing path") from exc
    if not path.is_relative_to(root):
        raise ValueError(f"{label} must stay inside the project")
    return path


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _check_sha_value(value: str, name: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _read_verified(path: Path, expected: str, label: str) -> bytes:
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} SHA differs")
    return payload


def _json_object(payload: bytes, label: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _select_record(
    summary: dict[str, Any], case_name: str, completed_cycle: int,
    *, batch_index: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempts = summary.get("attempts")
    if not isinstance(attempts, list):
        raise ValueError("source summary attempts are missing")
    matches = [entry for entry in attempts if isinstance(entry, dict) and entry.get("case") == case_name]
    if len(matches) != 1:
        raise ValueError("source summary must contain exactly one explicitly named case")
    attempt = matches[0]
    if "cycles" in attempt:
        records = attempt["cycles"]
        if not isinstance(records, list):
            raise ValueError("source case cycles must be a list")
        selected = [record for record in records if isinstance(record, dict) and record.get("cycle_number") == completed_cycle]
    elif "cycle" in attempt:
        record = attempt["cycle"]
        selected = [record] if isinstance(record, dict) and record.get("cycle_number") == completed_cycle else []
    else:
        raise ValueError("source case has no explicit cycle record")
    if batch_index is not None:
        selected = [record for record in selected
                    if isinstance(record.get("batch"), dict)
                    and record["batch"].get("batch_index") == batch_index]
    if len(selected) != 1:
        raise ValueError("source case must contain exactly one selected completed cycle")
    return attempt, selected[0]


def _validate_record(
    record: dict[str, Any], completed_cycle: int, amount_tolerance_mol: float,
    state_sha256: str,
) -> tuple[dict[str, Any], str | None]:
    if record.get("cycle_number") != completed_cycle:
        raise ValueError("selected record cycle identity differs")
    if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
        raise ValueError("selected cycle is not completed and accepted for continuation")
    if record.get("dryout_observables", {}).get("physical_state_valid") is not True:
        raise ValueError("selected cycle physical-state validation did not pass")
    transition = record.get("boundary_update")
    if not isinstance(transition, dict) or transition.get("accepted") is not True:
        raise ValueError("selected cycle accepted boundary update is missing")
    if not isinstance(transition.get("state"), dict):
        raise ValueError("selected cycle next boundary state is missing")
    if not isinstance(transition.get("solid_transfer", {}).get("wetted"), dict):
        raise ValueError("selected cycle wetted solid transfer is missing")

    residual = _finite_real(
        record.get("whole_cell_lithium_balance_residual_mol"),
        "whole_cell_lithium_balance_residual_mol",
    )
    if abs(residual) > amount_tolerance_mol:
        raise ValueError("selected cycle whole-cell lithium residual exceeds tolerance")

    forward = record.get("forward")
    if not isinstance(forward, dict) or forward.get("status") != "completed" or forward.get("cycle_number") != completed_cycle:
        raise ValueError("selected forward cycle is not completed")
    protocol = forward.get("protocol_code")
    rpt_checkpoint_scope = None
    if protocol == "M":
        if not M_CYCLE_RANGE[0] <= completed_cycle <= M_CYCLE_RANGE[1]:
            raise ValueError("selected M cycle is outside the registered cycle range")
        phases = _M_PHASES
        expected_count = 6
        expected_event = "m_cycle_complete"
        step_results = forward.get("step_results")
        if (
            forward.get("completed_event_count") != expected_count
            or forward.get("all_named_events_completed") is not True
            or not isinstance(step_results, list)
            or len(step_results) != expected_count
            or any(not isinstance(step, dict) for step in step_results)
            or [step["phase"] for step in step_results] != list(phases)
            or any(step.get("event_completed") is not True for step in step_results)
        ):
            raise ValueError("selected cycle named event evidence is incomplete")
        provenance = forward.get("continuation_state_provenance")
        if (
            not isinstance(provenance, dict)
            or provenance.get("cell_id") != 1
            or provenance.get("completed_cycle") != completed_cycle
            or provenance.get("completed_event") != expected_event
            or provenance.get("protocol_code") != protocol
            or provenance.get("state_kind") != "pybamm_solution"
            or not isinstance(provenance.get("source"), str)
            or not provenance["source"].strip()
        ):
            raise ValueError("selected cycle continuation provenance differs")
    elif protocol == PROTOCOL_CODE:
        if completed_cycle not in RPT_DISCHARGE_CYCLES:
            raise ValueError("selected RPT cycle is outside the registered discharge cycles")
        phase = forward.get("phase")
        if phase == "rpt_protocol_batch":
            rpt_checkpoint_scope = _validate_rpt_batch_record(
                record, forward, completed_cycle,
            )
        elif phase == "rpt_discharge_conditioning":
            rpt_checkpoint_scope = _validate_legacy_rpt_record(
                record, forward, completed_cycle,
            )
        else:
            raise ValueError("RPT checkpoint phase is neither a protocol batch nor legacy single-mode state")
    else:
        raise ValueError("selected cycle protocol does not identify a complete M or registered RPT state")

    continuation = record.get("continuation_state")
    if (
        not isinstance(continuation, dict)
        or continuation.get("sha256") != state_sha256
        or continuation.get("round_trip_verified") is not True
        or continuation.get("serialization") != _STATE_SERIALIZATION
        or continuation.get("state_position") != _STATE_POSITION
    ):
        raise ValueError("selected continuation checkpoint SHA, round-trip or position differs")
    cache = record.get("state_handoff_cache")
    if not isinstance(cache, dict) or cache.get("scientific_state_modified") is not False:
        raise ValueError("selected native-state cache does not preserve scientific state")
    return forward, rpt_checkpoint_scope


def _validate_rpt_batch_record(
    record: dict[str, Any], forward: dict[str, Any], completed_cycle: int,
) -> str:
    if (
        forward.get("scope") != "single_rpt_batch"
        or forward.get("full_rpt_protocol_complete") is not False
        or record.get("scope", "single_rpt_batch") != "single_rpt_batch"
        or record.get("full_rpt_protocol_complete", False) is not False
    ):
        raise ValueError("RPT batch full_rpt_protocol_complete must remain false and scope single_rpt_batch")
    batch = record.get("batch")
    forward_batch = forward.get("batch")
    if forward_batch is not None and forward_batch != batch:
        raise ValueError("coupled record and parent forward batch steps or metadata differ")
    if not isinstance(batch, dict):
        raise ValueError("coupled RPT record is missing its batch metadata")
    batch_index = batch.get("batch_index")
    mode = batch.get("mode_c_rate")
    kind = batch.get("kind")
    reference_id = batch.get("reference_id")
    steps = batch.get("steps")
    if (
        isinstance(batch_index, bool)
        or not isinstance(batch_index, int)
        or batch_index < 0
        or isinstance(mode, bool)
        or not isinstance(mode, Real)
        or not math.isfinite(float(mode))
        or float(mode) <= 0
        or not isinstance(kind, str)
        or not kind.strip()
        or not isinstance(reference_id, str)
        or not reference_id.strip()
        or not isinstance(steps, list)
        or len(steps) not in (2, 4)
        or any(
            not isinstance(step, dict)
            or not isinstance(step.get("phase"), str)
            or not step["phase"].strip()
            for step in steps
        )
        or len({step["phase"] for step in steps}) != len(steps)
    ):
        raise ValueError("RPT batch metadata identity or step list is invalid")
    step_results = forward.get("step_results")
    phases = [step["phase"] for step in steps]
    if (
        forward.get("completed_event_count") != len(steps)
        or forward.get("all_named_events_completed") is not True
        or not isinstance(step_results, list)
        or len(step_results) != len(steps)
        or any(not isinstance(step, dict) for step in step_results)
        or [step.get("phase") for step in step_results] != phases
        or any(step.get("event_completed") is not True for step in step_results)
    ):
        raise ValueError("RPT batch steps differ from parent forward event evidence")
    provenance = forward.get("continuation_state_provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("cell_id") != 1
        or provenance.get("rpt_cycle") != completed_cycle
        or provenance.get("completed_event") != f"rpt{completed_cycle}_batch_complete"
        or provenance.get("protocol_code") != PROTOCOL_CODE
        or provenance.get("state_kind") != "pybamm_solution"
        or not isinstance(provenance.get("source"), str)
        or not provenance["source"].strip()
        or provenance.get("batch_index") != batch_index
        or provenance.get("mode_c_rate") != float(mode)
        or provenance.get("kind") != kind
        or provenance.get("reference_id") != reference_id
        or provenance.get("source_matched") is not False
        or "next_m_cycle" not in provenance
        or provenance.get("next_m_cycle") is not None
    ):
        raise ValueError("RPT batch continuation provenance or next_m_cycle differs")
    return "protocol_batch"


def _validate_legacy_rpt_record(
    record: dict[str, Any], forward: dict[str, Any], completed_cycle: int,
) -> str:
    step_results = forward.get("step_results")
    if (
        forward.get("completed_event_count") != 2
        or forward.get("all_named_events_completed") is not True
        or not isinstance(step_results, list)
        or len(step_results) != 2
        or any(not isinstance(step, dict) for step in step_results)
        or [step.get("phase") for step in step_results] != list(_RPT_PHASES)
        or any(step.get("event_completed") is not True for step in step_results)
    ):
        raise ValueError("legacy RPT single-mode named event evidence is incomplete")
    provenance = forward.get("continuation_state_provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("cell_id") != 1
        or provenance.get("completed_cycle") != completed_cycle
        or provenance.get("completed_event") != f"rpt{completed_cycle}_full_discharge_complete"
        or provenance.get("protocol_code") != PROTOCOL_CODE
        or provenance.get("state_kind") != "pybamm_solution"
        or not isinstance(provenance.get("source"), str)
        or not provenance["source"].strip()
        or "next_m_cycle" not in provenance
        or provenance.get("next_m_cycle") is not None
    ):
        raise ValueError("legacy RPT provenance is invalid or releases a next_m_cycle continuation")
    if record.get("full_rpt_protocol_complete", False) is not False:
        raise ValueError("legacy RPT discharge record cannot claim full_rpt_protocol_complete")
    return "single_mode_technical_state"


def _record_state_path(source_run: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("selected continuation state path must be relative to source_run")
    try:
        path = (source_run / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("selected continuation state path does not exist") from exc
    if not path.is_relative_to(source_run):
        raise ValueError("selected continuation state path must stay inside source_run")
    return path


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real value")
    return float(value)


def _finite_native_y(native_state: Any, stage: str) -> np.ndarray:
    try:
        values = np.asarray(native_state.all_ys[-1], dtype=np.float64)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"native checkpoint has no final y vector {stage}") from exc
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"native checkpoint y vector is not finite {stage}")
    return values.copy()
