"""Load one explicitly named, accepted coupled MJ1 continuation checkpoint.

This module reads only the caller-selected source artifacts. It neither searches
for a newer run nor constructs a model or advances a cycle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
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
from degradation.joule_mj1_protocol import (
    nominal_rpt_batch_plan,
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
_DIRECT_RPT_BATCH_CYCLES = {
    "accepted_rpt100_batch": 100,
    "accepted_rpt200_batch": 200,
    "accepted_rpt500_batch": 500,
}
_RPT100_TAIL_BATCH_COUNT = 20
_RPT100_TAIL_STEP_COUNT = 74
_RPT100_TAIL_VOLUME_TOLERANCE_M3 = 1e-11
_RPT100_TAIL_REFERENCE_ID = "cell_1_fresh_first_logged_voltage"
_MATERIAL_POROSITY_RPT100_TAIL_PURPOSE = "cell_1_material_porosity_rpt100_tail"
_MATERIAL_POROSITY_RPT100_TAIL_MODE = "material_porosity_tail"
_MATERIAL_POROSITY_RPT100_CASE = "material_volume_porosity_candidate"
_MATERIAL_POROSITY_RPT100_SOURCE_JOB_ID = "39945"
_MATERIAL_POROSITY_RPT100_EXECUTION_SCOPE = {
    "maximum_rpt_protocol_attempts": 1,
    "maximum_rpt_batch_attempts": 20,
    "maximum_rpt_step_attempts": 74,
    "maximum_m_cycle_attempts": 0,
    "resource_scope": {
        "partition": "CPUcompute", "node": "c9", "cpus_per_task": 4,
        "time_limit": "24:00:00", "requeue": False,
    },
}
_MATERIAL_POROSITY_RUNTIME_SOURCES = (
    "src/degradation/joule_mj1_porosity.py",
    "src/degradation/joule_mj1_wetted_domain.py",
    "src/degradation/joule_mj1_wetted_domain_forward.py",
    "src/degradation/joule_mj1_rpt.py",
    "src/degradation/joule_mj1_checkpoint.py",
    "scripts/joule_mj1_7d_rpt_pilot.py",
)
_RPT100_TAIL_COMPONENT_ATOL = {
    "negative_jtot_atol_a_m2": 1e-10,
    "base_atol": 1e-12,
    "target": "five negative-electrode jtot states resolved by each discrete model y_slices",
    "unchanged_count_rule": "actual_state_count_minus_five",
    "cv_current_atol": 1e-12,
    "error_control_changed": True,
    "atol_error_weight_effect": "per-model atol enters IDAS error weights and may affect NLS/IC and LTE decisions",
    "root_and_calc_ic_options_changed": False,
    "numerical_path_equivalence_claimed": False,
    "precision_equivalence_claimed": False,
}
_M101_SOURCE_JOB_ID = "39681"
_M101_SOURCE_RPT_JOB_ID = "39640"
_MATERIAL_POROSITY_M101_SOURCE_RPT_JOB_ID = "39945"
_M101_VOLUME_TOLERANCE_M3 = 1e-11
_RPT200_BATCH_COUNT = 38
_RPT200_STEP_COUNT = 144
_RPT200_M_CYCLE_COUNT = 99
_RPT200_SOURCE_JOB_ID = "40113"
_RPT200_SOURCE_M101_JOB_ID = "40090"
_RPT200_VOLUME_TOLERANCE_M3 = 1e-11
_RPT200_REFERENCE_ID = "cell_1_fresh_first_logged_voltage"
# SHA recorded in data/LG_MJ1/manifests/joule_mj1_cell_1_dcir.json for the
# first-row Fresh voltage proxy used to build the accepted RPT200 plan.
_MATERIAL_POROSITY_RPT200_CASE = "material_volume_porosity_candidate"
_MATERIAL_POROSITY_RPT200_PURPOSE = "cell_1_m101_to_rpt200_bounded_stage"
_MATERIAL_POROSITY_RPT200_MODE = "to_rpt200"
_M101_COMPONENT_ATOL = {
    "negative_jtot_atol_a_m2": 1e-10,
    "base_atol": 1e-12,
    "cv_current_atol": 1e-12,
    "allow_cv": True,
    "error_control_changed": True,
    "root_and_calc_ic_options_changed": False,
}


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
    source_summary_sha256: str | None = None,
    source_manifest_sha256: str | None = None,
    source_state_sha256: str | None = None,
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
    direct_batch_wrapper = summary.get("kind") in _DIRECT_RPT_BATCH_CYCLES
    record_state_path = _record_state_path(
        run_path,
        continuation.get("path"),
        record_parent=summary_path.parent if direct_batch_wrapper else None,
    )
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
    if summary.get("kind") in {"accepted_rpt100_batch", "accepted_rpt500_batch"}:
        # This producer wrapper has no manifest job_id. Preserve that absence so
        # the outer diagnostic can bind the real run/candidate identity separately.
        source_metadata.update({
            "source_manifest_job_id_present": "job_id" in manifest,
            "source_manifest_job_id": manifest.get("job_id"),
        })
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


def validate_completed_rpt_tail(
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    amount_tolerance_mol: float,
    source_state_path: str,
    source_state_sha256: str | None = None,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_posterior_sha256: str | None = None,
    expected_observation_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> dict[str, Any]:
    """Validate the aggregate RPT100 tail that may supply an M101 start.

    This is a JSON-only gate. ``source_state_path`` is relative to
    ``source_run``; the native state is neither read nor deserialized here.
    The material-porosity path is explicit and only accepts the registered
    39945 aggregate; batch-level provenance is preserved without augmentation.
    Expected source hashes and solver provenance must come from the caller's
    independently SHA-bound execution contract.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if (material_volume_porosity_candidate
            and expected_source_job_id != _MATERIAL_POROSITY_RPT100_SOURCE_JOB_ID):
        raise ValueError("material-porosity full-tail source must be job 39945")
    if not isinstance(summary, Mapping) or not isinstance(manifest, Mapping):
        raise ValueError("RPT100 tail summary and manifest must be JSON objects")
    tolerance = _finite_real(amount_tolerance_mol, "amount_tolerance_mol")
    if tolerance <= 0:
        raise ValueError("amount_tolerance_mol must be positive")
    _check_sha_value(source_state_sha256, "source_state_sha256")
    for value, name in (
        (expected_execution_config_sha256, "expected_execution_config_sha256"),
        (expected_posterior_sha256, "expected_posterior_sha256"),
        (expected_observation_sha256, "expected_observation_sha256"),
        (expected_solver_recipe_sha256, "expected_solver_recipe_sha256"),
    ):
        _check_sha_value(value, name)
    if not isinstance(expected_source_job_id, str) or not expected_source_job_id.strip():
        raise ValueError("expected_source_job_id must be explicit")
    if not isinstance(source_state_path, str) or not source_state_path:
        raise ValueError("source_state_path must be relative to source_run")
    state_path = Path(source_state_path)
    if state_path.is_absolute() or any(part in ("", ".", "..") for part in state_path.parts):
        raise ValueError("source_state_path must stay inside source_run")

    _validate_rpt100_tail_source_manifest(
        manifest,
        expected_source_job_id=expected_source_job_id,
        expected_execution_config_sha256=expected_execution_config_sha256,
        expected_posterior_sha256=expected_posterior_sha256,
        expected_observation_sha256=expected_observation_sha256,
        expected_solver_recipe_sha256=expected_solver_recipe_sha256,
        expected_solver_provenance=expected_solver_provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )
    required_summary = {
        "purpose": (_MATERIAL_POROSITY_RPT100_TAIL_PURPOSE
                    if material_volume_porosity_candidate
                    else "cell_1_positive_current_rpt100_tail"),
        "mode": (_MATERIAL_POROSITY_RPT100_TAIL_MODE
                 if material_volume_porosity_candidate else "positive_current_tail"),
        "status": "completed_rpt100_tail",
        "rpt_protocol_attempts": 1,
        "accepted_rpt_batches": _RPT100_TAIL_BATCH_COUNT,
        "completed_rpt_steps": _RPT100_TAIL_STEP_COUNT,
        "m_cycle_attempts": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt_protocol_complete": True,
        "full_144_step_replay_complete": False,
        "completion_scope": "conditioned_rpt100_tail",
        "rpt100_tail_complete": True,
        "eligible_next_m": True,
        "m_execution_authorized": False,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
    }
    if material_volume_porosity_candidate:
        required_summary["material_volume_porosity_candidate"] = True
    if any(summary.get(key) != value for key, value in required_summary.items()):
        raise ValueError("summary does not identify the completed, zero-M RPT100 tail")
    if material_volume_porosity_candidate:
        _validate_material_porosity_tail_audit(summary, manifest)

    attempts = summary.get("attempts")
    if (
        not isinstance(attempts, list)
        or len(attempts) != 1
        or not isinstance(attempts[0], Mapping)
        or attempts[0].get("case") != (
            _MATERIAL_POROSITY_RPT100_CASE if material_volume_porosity_candidate
            else "positive_current_candidate")
    ):
        raise ValueError("RPT100 tail case differs from the explicit candidate identity")
    attempt = attempts[0]
    protocol = attempt.get("rpt_protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("aggregate RPT100 protocol record is missing")
    required_protocol = {
        "cell_id": 1,
        "rpt_cycle": 100,
        "reference_id": _RPT100_TAIL_REFERENCE_ID,
        "status": "completed",
        "source_matched": False,
        "full_rpt_protocol_complete": True,
        "controller_stop_event_verified": False,
        "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "anchor_at_0p1c_discharge": True,
        "accepted_batch_count": _RPT100_TAIL_BATCH_COUNT,
        "completed_step_count": _RPT100_TAIL_STEP_COUNT,
    }
    if any(protocol.get(key) != value for key, value in required_protocol.items()):
        raise ValueError("aggregate RPT100 protocol completion fields differ")
    if (material_volume_porosity_candidate
            and protocol.get("material_volume_porosity_candidate") is not True):
        raise ValueError("material-porosity aggregate RPT100 protocol flag is missing")
    provenance = protocol.get("continuation_state_provenance")
    _validate_rpt100_tail_provenance(
        provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )

    cycles = attempt.get("cycles")
    batches = protocol.get("batches")
    if (
        not isinstance(cycles, list)
        or len(cycles) != _RPT100_TAIL_BATCH_COUNT
        or not isinstance(batches, list)
        or len(batches) != _RPT100_TAIL_BATCH_COUNT
    ):
        raise ValueError("full RPT100 tail must contain exactly 20 ordered batches")
    if cycles != batches:
        raise ValueError("summary cycle records differ from aggregate RPT batch records")

    expected_batches = _rpt100_tail_batch_shapes()
    state_paths: set[str] = set()
    flattened_audits: list[dict[str, Any]] = []
    completed_steps = 0
    previous_provenance: dict[str, Any] | None = None
    previous_handoff: WettedDomainHandoff | None = None
    for index, (record, expected) in enumerate(zip(cycles, expected_batches)):
        if not isinstance(record, Mapping):
            raise ValueError("RPT100 batch record must be a JSON object")
        _validate_rpt100_tail_batch_shape(record, index, expected)
        state = record.get("continuation_state")
        if not isinstance(state, Mapping):
            raise ValueError("RPT100 batch continuation state metadata is missing")
        state_sha = state.get("sha256")
        _check_sha_value(state_sha, f"batch_{index}_state_sha256")
        relative_state_path = state.get("path")
        if (
            not isinstance(relative_state_path, str)
            or not relative_state_path
            or Path(relative_state_path).is_absolute()
            or any(part in ("", ".", "..") for part in Path(relative_state_path).parts)
            or relative_state_path in state_paths
        ):
            raise ValueError("RPT100 batch state paths must be unique and source-run-relative")
        state_paths.add(relative_state_path)

        forward = record.get("forward")
        if not isinstance(forward, Mapping):
            raise ValueError("RPT100 batch forward record is missing")
        starting_provenance = forward.get("starting_state_provenance")
        if index == 0:
            _validate_rpt100_tail_anchor_provenance(
                starting_provenance,
                material_volume_porosity_candidate=material_volume_porosity_candidate,
            )
        elif starting_provenance != previous_provenance:
            raise ValueError("RPT100 batch starting provenance does not continue the preceding batch")
        if index > 0 and record.get("handoff") != asdict(previous_handoff):
            raise ValueError("RPT100 batch handoff differs from the preceding accepted boundary")

        _validate_record(dict(record), 100, tolerance, state_sha)
        transition = record["boundary_update"]
        external_batch = transition.get("external_batch")
        volume_tolerance = _finite_real(
            external_batch.get("volume_tolerance_m3") if isinstance(external_batch, Mapping) else None,
            "boundary_update.external_batch.volume_tolerance_m3",
        )
        volume_residual = _finite_real(
            transition.get("diagnostics", {}).get("solid_displacement_pore_residual_m3"),
            "boundary_update.diagnostics.solid_displacement_pore_residual_m3",
        )
        if volume_tolerance != _RPT100_TAIL_VOLUME_TOLERANCE_M3:
            raise ValueError("accepted RPT100 boundary does not retain the registered volume tolerance")
        if abs(volume_residual) > volume_tolerance:
            raise ValueError("accepted RPT100 solid-displacement volume residual exceeds its gate")
        # Rebuilding the typed boundary is a JSON-only structural/physical gate;
        # it does not remap the saved state or instantiate a DFN.
        _, previous_handoff = rebuild_boundary_and_handoff(dict(record))
        previous_provenance = dict(forward["continuation_state_provenance"])
        completed_steps += len(expected[3])

        record_audit = record.get("negative_jtot_atol_audit")
        if not isinstance(record_audit, list) or len(record_audit) != len(expected[3]):
            raise ValueError("RPT100 batch jtot-atol audit does not cover every named step")
        flattened_audits.extend(record_audit)

    final_record = cycles[-1]
    final_state = final_record["continuation_state"]
    if (
        final_record["batch"]["batch_index"] != 19
        or final_state.get("path") != source_state_path
        or final_state.get("sha256") != source_state_sha256
    ):
        raise ValueError("explicit source_state path or SHA differs from accepted batch 19")
    if completed_steps != _RPT100_TAIL_STEP_COUNT:
        raise ValueError("full RPT100 tail does not contain exactly 74 named steps")

    audits = protocol.get("negative_jtot_atol_audit")
    summary_audits = summary.get("negative_jtot_atol_audit")
    if (
        not isinstance(audits, list)
        or len(audits) != _RPT100_TAIL_STEP_COUNT
        or audits != flattened_audits
        or summary_audits != audits
    ):
        raise ValueError("full RPT100 tail does not contain a matching 74-step jtot-atol audit")
    _validate_rpt100_tail_atol_audit(audits, expected_batches)

    validated = {
        "attempt": attempt,
        "record": final_record,
        "provenance": dict(provenance),
    }
    if material_volume_porosity_candidate:
        validated["material_volume_porosity_candidate"] = True
    return validated


def load_completed_rpt_checkpoint(
    *,
    project_root: str | Path,
    source_run: str,
    source_summary: str,
    source_manifest: str,
    source_state: str,
    source_summary_sha256: str | None = None,
    source_manifest_sha256: str | None = None,
    source_state_sha256: str | None = None,
    amount_tolerance_mol: float,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_posterior_sha256: str | None = None,
    expected_observation_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> CoupledCheckpoint:
    """Load the accepted RPT100 batch-19 checkpoint after full-tail validation.

    Only the aggregate provenance is returned as the checkpoint provenance.
    The selected batch record and its technical single-batch provenance remain
    unchanged. The native state is left before boundary remapping for the M
    runner to map once. Candidate identity is returned in source metadata when
    the explicit material-porosity mode is selected.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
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
    summary = _json_object(
        _read_verified(summary_path, source_summary_sha256, "source summary"),
        "source summary",
    )
    manifest = _json_object(
        _read_verified(manifest_path, source_manifest_sha256, "source manifest"),
        "source manifest",
    )
    verified = validate_completed_rpt_tail(
        summary,
        manifest,
        amount_tolerance_mol=amount_tolerance_mol,
        source_state_path=state_path.relative_to(run_path).as_posix(),
        source_state_sha256=source_state_sha256,
        expected_source_job_id=expected_source_job_id,
        expected_execution_config_sha256=expected_execution_config_sha256,
        expected_posterior_sha256=expected_posterior_sha256,
        expected_observation_sha256=expected_observation_sha256,
        expected_solver_recipe_sha256=expected_solver_recipe_sha256,
        expected_solver_provenance=expected_solver_provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )

    checkpoint = load_coupled_checkpoint(
        project_root=project_root,
        source_run=source_run,
        source_summary=source_summary,
        source_manifest=source_manifest,
        source_state=source_state,
        source_summary_sha256=source_summary_sha256,
        source_manifest_sha256=source_manifest_sha256,
        source_state_sha256=source_state_sha256,
        case_name=(
            _MATERIAL_POROSITY_RPT100_CASE if material_volume_porosity_candidate
            else "positive_current_candidate"
        ),
        completed_cycle=100,
        amount_tolerance_mol=amount_tolerance_mol,
        batch_index=19,
    )
    if checkpoint.record != verified["record"]:
        raise ValueError("loaded technical checkpoint differs from validated RPT100 batch 19")
    final_audits = verified["attempt"]["rpt_protocol"]["negative_jtot_atol_audit"]
    expected_y_rows = final_audits[-1]["state_count"]
    native_y = _finite_native_y(checkpoint.native_state, "after full-tail loading")
    if native_y.shape[0] != expected_y_rows:
        raise ValueError("decoded batch 19 state row count differs from its final CV audit")
    source_metadata = dict(checkpoint.source_metadata)
    source_metadata.update({
        "full_rpt_protocol_complete": True,
        "rpt_checkpoint_scope": "conditioned_rpt100_tail",
        "source_batch_index": 19,
        "eligible_next_m": True,
        "m_execution_authorized": False,
    })
    if material_volume_porosity_candidate:
        source_metadata["material_volume_porosity_candidate"] = True
    return replace(
        checkpoint,
        provenance=dict(verified["provenance"]),
        source_metadata=source_metadata,
        attempt=verified["attempt"],
        record=verified["record"],
    )


def _validate_completed_rpt200_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_to_rpt200_contract_sha256: str | None = None,
    expected_m101_contract_sha256: str | None = None,
    expected_closed_m101_contract_sha256: str | None = None,
    expected_source_tail_contract_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
) -> None:
    """Check the frozen 40113 run identity without opening its native state."""
    required = {
        "purpose": _MATERIAL_POROSITY_RPT200_PURPOSE,
        "slurm_job_id": expected_source_job_id,
        "config_sha256": expected_execution_config_sha256,
        "to_rpt200_contract_sha256": expected_to_rpt200_contract_sha256,
        "source_m101_contract_sha256": expected_m101_contract_sha256,
        "source_material_m101_contract_sha256": expected_m101_contract_sha256,
        "source_closed_m101_contract_sha256": expected_closed_m101_contract_sha256,
        "source_tail_contract_sha256": expected_source_tail_contract_sha256,
        "solver_recipe_sha256": expected_solver_recipe_sha256,
        "source_solver_recipe_sha256": expected_solver_recipe_sha256,
        "source_case": _MATERIAL_POROSITY_RPT200_CASE,
        "reference_id": _RPT200_REFERENCE_ID,
        "material_volume_porosity_candidate": True,
        "source_validation": "json_only_material_m101_gate_passed",
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("RPT200 manifest does not identify the registered 40113 source")

    source_run = _m101_relative_path(manifest.get("source_run"), "RPT200 source M101 run")
    metadata = manifest.get("source_checkpoint_metadata")
    artifacts = manifest.get("source_artifacts")
    m101_state = artifacts.get("source_state") if isinstance(artifacts, Mapping) else None
    if (
        source_run.parts[-2:] != ("positive_current_tail", _RPT200_SOURCE_M101_JOB_ID)
        or not isinstance(metadata, Mapping)
        or metadata.get("source_run") != source_run.as_posix()
        or metadata.get("source_slurm_job_id") != _RPT200_SOURCE_M101_JOB_ID
        or metadata.get("source_case") != "M101"
        or metadata.get("source_cycle") != 101
        or metadata.get("source_protocol_code") != "M"
        or metadata.get("source_state_position") != _STATE_POSITION
        or metadata.get("material_volume_porosity_candidate") is not True
        or not isinstance(m101_state, Mapping)
        or m101_state.get("path") != metadata.get("source_state")
        or m101_state.get("sha256") != metadata.get("source_state_sha256")
    ):
        raise ValueError("RPT200 manifest M101 source checkpoint identity differs")
    _check_sha_value(metadata.get("source_state_sha256"), "source M101 state SHA")
    for artifact_name, metadata_path_key, metadata_sha_key in (
        ("source_summary", "source_summary", "source_summary_sha256"),
        ("source_manifest", "source_manifest", "source_manifest_sha256"),
    ):
        artifact = artifacts.get(artifact_name) if isinstance(artifacts, Mapping) else None
        if (
            not isinstance(artifact, Mapping)
            or artifact.get("path") != metadata.get(metadata_path_key)
            or artifact.get("sha256") != metadata.get(metadata_sha_key)
        ):
            raise ValueError(f"RPT200 manifest M101 {artifact_name} identity differs")
    for artifact_name in ("source_summary", "source_manifest", "source_state", "source_run_audit", "source_terminal_audit"):
        artifact = artifacts.get(artifact_name) if isinstance(artifacts, Mapping) else None
        if not isinstance(artifact, Mapping):
            raise ValueError(f"RPT200 manifest is missing M101 {artifact_name}")
        artifact_path = _m101_relative_path(artifact.get("path"), f"M101 {artifact_name} path")
        if not artifact_path.is_relative_to(source_run):
            raise ValueError(f"M101 {artifact_name} is outside its source run")
        _check_sha_value(artifact.get("sha256"), f"M101 {artifact_name} SHA")
    if metadata.get("source_state") != m101_state.get("path"):
        raise ValueError("RPT200 manifest M101 state path differs")

    if not isinstance(expected_solver_provenance, Mapping):
        raise ValueError("expected RPT200 solver provenance must be a JSON object")
    expected_versions = expected_solver_provenance.get("versions")
    component_atol = manifest.get("component_atol")
    if (
        not isinstance(expected_versions, Mapping)
        or expected_solver_provenance.get("kind") != "IDAKLUSolver"
        or expected_solver_provenance.get("rtol") != 1e-7
        or expected_solver_provenance.get("atol") != 1e-12
        or expected_versions != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
        or manifest.get("expected_solver_provenance") != expected_solver_provenance
        or manifest.get("solver_runtime_versions") != expected_versions
        or manifest.get("source_solver_recipe_source") not in {"configs/joule_mj1_7d_rpt_derivative_context.json","configs/internal/joule_mj1_7d_rpt_derivative_context.json"}
        or not isinstance(component_atol, Mapping)
        or component_atol.get("negative_jtot_atol_a_m2") != 1e-10
        or component_atol.get("base_atol") != 1e-12
        or component_atol.get("cv_current_atol") != 1e-12
        or component_atol.get("error_control_changed") is not True
        or component_atol.get("root_and_calc_ic_options_changed") is not False
        or component_atol.get("numerical_path_equivalence_claimed") is not False
        or component_atol.get("precision_equivalence_claimed") is not False
    ):
        raise ValueError("RPT200 manifest solver or component-atol provenance differs")

    expected_scope = {
        "first_m_cycle": 102,
        "last_m_cycle": 200,
        "maximum_m_cycle_attempts": _RPT200_M_CYCLE_COUNT,
        "rpt_cycle": 200,
        "maximum_rpt_protocol_attempts": 1,
        "maximum_rpt_batch_attempts": _RPT200_BATCH_COUNT,
        "maximum_rpt_step_attempts": _RPT200_STEP_COUNT,
        "maximum_m201_attempts": 0,
        "m201_execution_authorized": False,
        "m201_attempts": 0,
        "training": 0,
        "production_solver_switched": False,
    }
    scope = manifest.get("scope")
    if not isinstance(scope, Mapping) or any(scope.get(k) != v for k, v in expected_scope.items()):
        raise ValueError("RPT200 manifest execution scope differs")


def _validate_completed_rpt200_provenance(provenance: Any) -> None:
    if not isinstance(provenance, Mapping):
        raise ValueError("aggregate RPT200 continuation provenance is missing")
    expected = {
        "cell_id": 1,
        "completed_cycle": 200,
        "rpt_cycle": 200,
        "completed_event": "rpt200_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 201,
        "state_kind": "pybamm_solution",
        "protocol_code": PROTOCOL_CODE,
        "reference_id": _RPT200_REFERENCE_ID,
        "source_matched": False,
        "expected_step_count": _RPT200_STEP_COUNT,
        "completed_step_count": _RPT200_STEP_COUNT,
        "expected_batch_count": _RPT200_BATCH_COUNT,
        "completed_batch_count": _RPT200_BATCH_COUNT,
        "conditioned_prefix_not_simulated": False,
        "scope": "full_nominal_rpt",
        "source": "joule_mj1_rpt.run_cell_1_nominal_rpt",
        "material_volume_porosity_candidate": True,
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("aggregate provenance does not qualify a complete material RPT200")


def _rpt200_provenance_identity(provenance: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        provenance.get(key)
        for key in (
            "cell_id", "completed_cycle", "rpt_cycle", "protocol_code", "state_kind",
            "reference_id", "source_matched", "material_volume_porosity_candidate",
        )
    )


def _rpt200_batch_plan(reference: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Regenerate the plan from the caller's independently loaded RPT reference."""
    if not isinstance(reference, Mapping):
        raise ValueError("RPT200 plan requires an explicit Fresh reference")
    return nominal_rpt_batch_plan(200, reference, anchor_at_0p1c_discharge=False)["batches"]


def _validate_rpt200_batch_shape(
    record: Mapping[str, Any], batch_index: int, expected: Mapping[str, Any],
) -> None:
    batch = record.get("batch")
    if (
        record.get("cycle_number") != 200
        or record.get("rpt_cycle") != 200
        or record.get("scope") != "single_rpt_batch"
        or record.get("full_rpt_protocol_complete") is not False
        or not isinstance(batch, Mapping)
        or dict(batch) != dict(expected)
    ):
        raise ValueError(f"RPT200 batch {batch_index} does not match the registered nominal plan")


def _validate_rpt200_boundary_gates(record: Mapping[str, Any], amount_tolerance_mol: float) -> None:
    transition = record.get("boundary_update")
    external_batch = transition.get("external_batch") if isinstance(transition, Mapping) else None
    external_update = transition.get("external_update") if isinstance(transition, Mapping) else None
    if (
        not isinstance(transition, Mapping)
        or transition.get("accepted") is not True
        or transition.get("rejection_reasons") != []
        or not isinstance(external_batch, Mapping)
        or external_batch.get("amount_tolerance_mol") != amount_tolerance_mol
        or external_batch.get("volume_tolerance_m3") != _RPT200_VOLUME_TOLERANCE_M3
        or external_batch.get("source_test_v_policy") != "record_only"
        or not isinstance(external_update, Mapping)
        or external_update.get("accepted") is not True
        or external_update.get("rejection_reasons") != []
    ):
        raise ValueError("RPT200 physical boundary or registered external update was rejected")
    diagnostics = external_update.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise ValueError("RPT200 external boundary diagnostics are missing")
    amount_fields = (
        "reaction_lithium_balance_residual_mol",
        "post_reservoir_lithium_candidate_residual_mol",
        "reaction_ec_balance_residual_mol",
        "post_reservoir_ec_candidate_residual_mol",
    )
    volume_fields = (
        "solid_displacement_pore_residual_m3",
        "post_reservoir_volume_candidate_residual_m3",
    )
    if any(abs(_finite_real(diagnostics.get(key), key)) > amount_tolerance_mol for key in amount_fields):
        raise ValueError("RPT200 lithium or EC boundary residual exceeds the amount tolerance")
    if any(
        abs(_finite_real(diagnostics.get(key), key)) > _RPT200_VOLUME_TOLERANCE_M3
        for key in volume_fields
    ):
        raise ValueError("RPT200 boundary volume residual exceeds the volume tolerance")
    transition_diagnostics = transition.get("diagnostics")
    if (
        not isinstance(transition_diagnostics, Mapping)
        or abs(_finite_real(
            transition_diagnostics.get("physical_pore_volume_conservation_residual_m3"),
            "physical_pore_volume_conservation_residual_m3",
        )) > _RPT200_VOLUME_TOLERANCE_M3
    ):
        raise ValueError("RPT200 physical pore-volume conservation gate failed")

    dryout = record.get("dryout_observables")
    if (
        not isinstance(dryout, Mapping)
        or dryout.get("physical_state_valid") is not True
        or dryout.get("physical_state_rejection_reasons") != []
        or dryout.get("nonnegative_tolerance_mol_m3") != 1e-12
    ):
        raise ValueError("RPT200 nonnegative physical-state gate is missing or rejected")
    for key in ("minimum_concentration_mol_m3", "minimum_local_concentration_mol_m3"):
        values = dryout.get(key)
        if not isinstance(values, Mapping) or not values:
            raise ValueError(f"RPT200 {key} is missing")
        if any(_finite_real(value, f"{key}.{name}") < -1e-12 for name, value in values.items()):
            raise ValueError(f"RPT200 {key} violates the registered nonnegative tolerance")


def _validate_rpt200_atol_audit(audits: Any, phases: list[str], run_key: str) -> None:
    if not isinstance(audits, list) or len(audits) != len(phases):
        raise ValueError("RPT200 component-atol audit must cover every named step")
    for index, (audit, phase) in enumerate(zip(audits, phases)):
        if not isinstance(audit, Mapping):
            raise ValueError("RPT200 component-atol audit row must be an object")
        cv = phase.endswith("_cv_01")
        state_count = 181 if cv else 180
        expected = {
            "run_key": run_key,
            "step_index": index,
            "phase": phase,
            "state_count": state_count,
            "rhs_count": 152,
            "alg_count": state_count - 152,
            "state_indices": [152, 153, 154, 155, 156],
            "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
            "variable_aliases": [{"class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0}],
            "scale": 1.0,
            "reference": 0.0,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [180] if cv else [],
            "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[180, 181]]}] if cv else []),
            "negative_jtot_atol_allow_cv": True,
            "initial_source": "solver.atol",
            "base_atol": 1e-12,
            "negative_jtot_atol_a_m2": 1e-10,
            "unchanged_count": state_count - 5,
            "cv_current_atol_values": [1e-12] if cv else [],
            "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
        }
        if any(audit.get(key) != value for key, value in expected.items()):
            raise ValueError("RPT200 component-atol mapping or CV state layout differs")


def validate_completed_rpt200_checkpoint(
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    rpt_reference: Mapping[str, Any],
    amount_tolerance_mol: float,
    source_state_path: str,
    source_state_sha256: str | None = None,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_to_rpt200_contract_sha256: str | None = None,
    expected_m101_contract_sha256: str | None = None,
    expected_closed_m101_contract_sha256: str | None = None,
    expected_source_tail_contract_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> dict[str, Any]:
    """Validate the complete 40113 M102--M200 plus RPT200 JSON source chain.

    This pure metadata gate requires the explicit material-porosity candidate
    identity. It validates every M cycle, every RPT batch and registered step,
    the original lithium/volume/nonnegative gates, component-atol maps, source
    contracts, and the final accepted batch/state identity. It does not read or
    deserialize a checkpoint state.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if not material_volume_porosity_candidate:
        raise ValueError("40113 RPT200 checkpoint requires explicit material-porosity candidate mode")
    if not isinstance(summary, Mapping) or not isinstance(manifest, Mapping):
        raise ValueError("RPT200 summary and manifest must be JSON objects")
    tolerance = _finite_real(amount_tolerance_mol, "amount_tolerance_mol")
    if tolerance != 2e-9:
        raise ValueError("RPT200 checkpoint must preserve the registered 2e-9 mol tolerance")
    _check_sha_value(source_state_sha256, "source_state_sha256")
    for value, label in (
        (expected_execution_config_sha256, "expected_execution_config_sha256"),
        (expected_to_rpt200_contract_sha256, "expected_to_rpt200_contract_sha256"),
        (expected_m101_contract_sha256, "expected_m101_contract_sha256"),
        (expected_closed_m101_contract_sha256, "expected_closed_m101_contract_sha256"),
        (expected_source_tail_contract_sha256, "expected_source_tail_contract_sha256"),
        (expected_solver_recipe_sha256, "expected_solver_recipe_sha256"),
    ):
        _check_sha_value(value, label)
    if not isinstance(expected_source_job_id, str) or expected_source_job_id != _RPT200_SOURCE_JOB_ID:
        raise ValueError("RPT200 source job must be 40113")
    state_path = _m101_relative_path(source_state_path, "RPT200 final source_state_path")

    _validate_completed_rpt200_manifest(
        manifest,
        expected_source_job_id=expected_source_job_id,
        expected_execution_config_sha256=expected_execution_config_sha256,
        expected_to_rpt200_contract_sha256=expected_to_rpt200_contract_sha256,
        expected_m101_contract_sha256=expected_m101_contract_sha256,
        expected_closed_m101_contract_sha256=expected_closed_m101_contract_sha256,
        expected_source_tail_contract_sha256=expected_source_tail_contract_sha256,
        expected_solver_recipe_sha256=expected_solver_recipe_sha256,
        expected_solver_provenance=expected_solver_provenance,
    )

    required_summary = {
        "purpose": _MATERIAL_POROSITY_RPT200_PURPOSE,
        "mode": _MATERIAL_POROSITY_RPT200_MODE,
        "status": "completed_to_rpt200",
        "source_m101_contract_sha256": expected_m101_contract_sha256,
        "source_tail_contract_sha256": expected_source_tail_contract_sha256,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "conditioned_prefix_not_simulated": True,
        "full_rpt100_replay_complete": False,
        "rpt200_full_protocol_complete": True,
        "rpt_protocol_attempts": 1,
        "rpt_batch_attempts": _RPT200_BATCH_COUNT,
        "completed_rpt_step_count": _RPT200_STEP_COUNT,
        "m_cycle_attempts": _RPT200_M_CYCLE_COUNT,
        "accepted_m_cycle_count": _RPT200_M_CYCLE_COUNT,
        "accepted_rpt_batch_count": _RPT200_BATCH_COUNT,
        "m102_first_cycle": 102,
        "m200_last_cycle": 200,
        "m201_attempts": 0,
        "m201_execution_authorized": False,
        "training": 0,
        "full_144_step_measured_replay_complete": False,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "material_volume_porosity_candidate": True,
        "source_case": _MATERIAL_POROSITY_RPT200_CASE,
        "source_material_m101_contract_sha256": expected_m101_contract_sha256,
        "source_closed_m101_contract_sha256": expected_closed_m101_contract_sha256,
    }
    if any(summary.get(key) != value for key, value in required_summary.items()):
        raise ValueError("summary does not identify the accepted material M102--M200/RPT200 scope")
    if (summary.get("source_execution_config_sha256")
            != manifest.get("source_execution_config_sha256")):
        raise ValueError("summary and manifest source M101 execution config hashes differ")
    if summary.get("solver_provenance") != expected_solver_provenance:
        raise ValueError("RPT200 summary solver provenance differs from the registered recipe")
    if summary.get("source_state_sha256") != manifest.get("source_checkpoint_metadata", {}).get(
            "source_state_sha256"):
        raise ValueError("summary and manifest M101 source state SHA differs")
    _check_sha_value(summary.get("source_state_sha256"), "source M101 state SHA")

    trajectory = summary.get("trajectory_result")
    if not isinstance(trajectory, Mapping):
        raise ValueError("RPT200 complete trajectory result is missing")
    expected_trajectory = {
        "status": "completed",
        "purpose": "cell_1_m102_to_m200_then_rpt200",
        "cell_id": 1,
        "protocol_code": PROTOCOL_CODE,
        "first_m_cycle": 102,
        "last_m_cycle": 200,
        "rpt_cycle": 200,
        "planned_m_cycle_count": _RPT200_M_CYCLE_COUNT,
        "planned_rpt_batch_count": _RPT200_BATCH_COUNT,
        "planned_rpt_step_count": _RPT200_STEP_COUNT,
        "attempted_m_cycle_count": _RPT200_M_CYCLE_COUNT,
        "accepted_m_cycle_count": _RPT200_M_CYCLE_COUNT,
        "attempted_rpt_batch_count": _RPT200_BATCH_COUNT,
        "accepted_rpt_batch_count": _RPT200_BATCH_COUNT,
        "completed_rpt_step_count": _RPT200_STEP_COUNT,
        "completed_through_cycle": 200,
        "parameter_truth_available": False,
        "source_matched": False,
        "verdict_emitted": False,
        "full_rpt_protocol_complete": True,
        "full_cell_1_trajectory_complete": False,
        "model_time_semantics": "nominal_model_time_not_measured_source_time",
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "positive_current_candidate": True,
        "production_solver_switched": False,
        "material_volume_porosity_candidate": True,
    }
    if any(trajectory.get(key) != value for key, value in expected_trajectory.items()):
        raise ValueError("trajectory result does not qualify the complete M102--M200/RPT200 chain")
    start_provenance = manifest.get("source_m101_provenance")
    if (not isinstance(start_provenance, Mapping)
            or trajectory.get("starting_state_provenance") != start_provenance
            or manifest.get("source_validation_provenance") != start_provenance
            or start_provenance.get("completed_cycle") != 101
            or start_provenance.get("protocol_code") != "M"
            or start_provenance.get("material_volume_porosity_candidate") is not True):
        raise ValueError("trajectory M101 starting provenance differs from the accepted source")
    aggregate_provenance = trajectory.get("continuation_state_provenance")
    _validate_completed_rpt200_provenance(aggregate_provenance)
    if (trajectory.get("solver_provenance") is not None
            and trajectory.get("solver_provenance") != manifest.get("solver_provenance")):
        raise ValueError("trajectory and manifest solver provenance differ")

    steps = trajectory.get("steps")
    artifacts = summary.get("accepted_artifacts")
    if not isinstance(steps, list) or len(steps) != _RPT200_M_CYCLE_COUNT + 1:
        raise ValueError("complete trajectory must contain 99 M cycles and one aggregate RPT200 record")
    if not isinstance(artifacts, list) or len(artifacts) != _RPT200_M_CYCLE_COUNT + _RPT200_BATCH_COUNT:
        raise ValueError("accepted artifact manifest must contain 99 M cycles and 38 RPT200 batches")
    if len({x.get("name") for x in artifacts if isinstance(x, Mapping)}) != len(artifacts):
        raise ValueError("accepted artifact names must be unique")

    state_paths: set[str] = set()
    expected_artifacts: list[dict[str, Any]] = []
    previous_record: Mapping[str, Any] | None = None
    previous_provenance: Mapping[str, Any] = start_provenance
    total_m_steps = 0
    total_m_atols = 0
    for step, cycle in zip(steps[:_RPT200_M_CYCLE_COUNT], range(102, 201)):
        if (not isinstance(step, Mapping) or step.get("kind") != "m_cycle"
                or step.get("cycle_number") != cycle or step.get("status") != "completed"
                or step.get("accepted_for_continuation") is not True):
            raise ValueError("M102--M200 records must be 99 ordered, accepted cycles")
        record = step.get("record")
        if not isinstance(record, Mapping):
            raise ValueError("accepted M-cycle JSON record is missing")
        state = record.get("continuation_state")
        state_sha = state.get("sha256") if isinstance(state, Mapping) else None
        _check_sha_value(state_sha, f"M{cycle} state SHA")
        state_rel = _m101_relative_path(state.get("path") if isinstance(state, Mapping) else None,
                                        f"M{cycle} state path").as_posix()
        if state_rel in state_paths:
            raise ValueError("accepted continuation state paths must be unique")
        state_paths.add(state_rel)
        forward, _ = _validate_record(dict(record), cycle, tolerance, state_sha)
        if (forward.get("material_volume_porosity_candidate") is not True
                or record.get("material_volume_porosity_candidate") is not True
                or forward.get("starting_state_provenance") != previous_provenance
                or forward.get("starting_state_provenance", {}).get(
                    "material_volume_porosity_candidate") is not True
                or forward.get("continuation_state_provenance", {}).get(
                    "material_volume_porosity_candidate") is not True):
            raise ValueError("M-cycle material identity or state provenance chain differs")
        if previous_record is not None:
            _, previous_handoff = rebuild_boundary_and_handoff(dict(previous_record))
            if record.get("handoff") != asdict(previous_handoff):
                raise ValueError("M-cycle handoff differs from the preceding accepted boundary")
        _validate_rpt200_boundary_gates(record, tolerance)
        rebuild_boundary_and_handoff(dict(record))
        _validate_m101_component_atol_audits(record.get("negative_jtot_atol_audit"))
        total_m_steps += len(forward["step_results"])
        total_m_atols += len(record["negative_jtot_atol_audit"])
        previous_provenance = forward["continuation_state_provenance"]
        previous_record = record
        expected_artifacts.append({
            "kind": "accepted_m_cycle", "name": f"m_cycle_{cycle}",
            "record": f"m_cycle_{cycle}.json", "state": state_rel,
            "trajectory": f"m_cycle_{cycle}_trajectory.npz",
        })
    if total_m_steps != 594 or total_m_atols != 594:
        raise ValueError("M102--M200 must contain exactly 594 named events and 594 component-atol maps")

    rpt_step = steps[-1]
    if (not isinstance(rpt_step, Mapping) or rpt_step.get("kind") != "rpt"
            or rpt_step.get("rpt_cycle") != 200 or rpt_step.get("status") != "completed"
            or rpt_step.get("accepted_for_continuation") is not True
            or rpt_step.get("anchor_at_0p1c_discharge") is not False):
        raise ValueError("RPT200 aggregate trajectory record is missing or starts at the wrong anchor")
    rpt = rpt_step.get("record")
    batches = rpt.get("batches") if isinstance(rpt, Mapping) else None
    accepted_batches = rpt_step.get("accepted_batches")
    if (not isinstance(rpt, Mapping) or not isinstance(batches, list)
            or len(batches) != _RPT200_BATCH_COUNT or accepted_batches != batches):
        raise ValueError("RPT200 aggregate must contain 38 matching ordered accepted batches")
    aggregate_fields = {
        "cell_id": 1, "rpt_cycle": 200, "reference_id": _RPT200_REFERENCE_ID,
        "status": "completed", "source_matched": False,
        "full_rpt_protocol_complete": True,
        "controller_stop_event_verified": False,
        "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "anchor_at_0p1c_discharge": False,
        "material_volume_porosity_candidate": True,
        "accepted_batch_count": _RPT200_BATCH_COUNT,
        "completed_step_count": _RPT200_STEP_COUNT,
        "negative_jtot_atol_a_m2": 1e-10, "base_atol": 1e-12,
    }
    if any(rpt.get(key) != value for key, value in aggregate_fields.items()):
        raise ValueError("RPT200 aggregate protocol status or candidate identity differs")
    if rpt.get("continuation_state_provenance") != aggregate_provenance:
        raise ValueError("RPT200 aggregate protocol and trajectory provenance differ")
    if rpt.get("starting_state_provenance") is not None:
        raise ValueError("unexpected aggregate starting-state provenance would hide batch handoff")
    batch_plan = _rpt200_batch_plan(rpt_reference)
    flattened_audits: list[Mapping[str, Any]] = []
    total_rpt_steps = 0
    for batch_index, (record, plan_entry) in enumerate(zip(batches, batch_plan)):
        if not isinstance(record, Mapping):
            raise ValueError("RPT200 batch record must be a JSON object")
        _validate_rpt200_batch_shape(record, batch_index, plan_entry)
        state = record.get("continuation_state")
        state_sha = state.get("sha256") if isinstance(state, Mapping) else None
        _check_sha_value(state_sha, f"RPT200 batch {batch_index} state SHA")
        state_rel = _m101_relative_path(
            state.get("path") if isinstance(state, Mapping) else None,
            f"RPT200 batch {batch_index} state path",
        ).as_posix()
        if state_rel in state_paths:
            raise ValueError("M/RPT200 accepted state paths must be unique")
        state_paths.add(state_rel)
        forward, _ = _validate_record(dict(record), 200, tolerance, state_sha)
        if (record.get("material_volume_porosity_candidate") is not True
                or forward.get("material_volume_porosity_candidate") is not True
                or forward.get("starting_state_provenance") != previous_provenance
                or forward.get("starting_state_provenance", {}).get(
                    "material_volume_porosity_candidate") is not True
                or forward.get("continuation_state_provenance", {}).get(
                    "material_volume_porosity_candidate") is not True):
            raise ValueError("RPT200 batch material identity or state provenance chain differs")
        if previous_record is not None:
            _, previous_handoff = rebuild_boundary_and_handoff(dict(previous_record))
            if record.get("handoff") != asdict(previous_handoff):
                raise ValueError("RPT200 batch handoff differs from the preceding accepted boundary")
        _validate_rpt200_boundary_gates(record, tolerance)
        rebuild_boundary_and_handoff(dict(record))
        maps = record.get("negative_jtot_atol_audit")
        phases = [step["phase"] for step in record["batch"]["steps"]]
        _validate_rpt200_atol_audit(maps, phases, f"rpt200_batch_{batch_index}")
        flattened_audits.extend(maps)
        total_rpt_steps += len(forward["step_results"])
        previous_provenance = forward["continuation_state_provenance"]
        previous_record = record
        expected_artifacts.append({
            "kind": "accepted_rpt200_batch", "name": f"rpt200_batch_{batch_index:02d}",
            "record": f"rpt200_batch_{batch_index:02d}.json", "state": state_rel,
            "trajectory": f"rpt200_batch_{batch_index:02d}_trajectory.npz",
        })
    if total_rpt_steps != _RPT200_STEP_COUNT:
        raise ValueError("RPT200 batch plan must contain exactly 144 named steps")
    if (rpt.get("negative_jtot_atol_audit") != flattened_audits
            or summary.get("negative_jtot_atol_audit") != flattened_audits
            or len(flattened_audits) != _RPT200_STEP_COUNT):
        raise ValueError("RPT200 aggregate must retain the matching 144-step component-atol audit")
    if artifacts != expected_artifacts:
        raise ValueError("accepted artifact index differs from the ordered M/RPT200 record chain")

    final_record = batches[-1]
    final_state = final_record.get("continuation_state")
    final_artifact = artifacts[-1]
    if (final_record.get("batch", {}).get("batch_index") != 37
            or not isinstance(final_state, Mapping)
            or final_state.get("path") != source_state_path
            or final_state.get("sha256") != source_state_sha256
            or final_artifact.get("name") != "rpt200_batch_37"
            or final_artifact.get("record") != "rpt200_batch_37.json"
            or final_artifact.get("state") != source_state_path):
        raise ValueError("explicit source state does not match the completed RPT200 batch 37")
    if _rpt200_provenance_identity(final_record["forward"]["continuation_state_provenance"]) != _rpt200_provenance_identity(aggregate_provenance):
        raise ValueError("final batch state/protocol identity differs from aggregate RPT200 provenance")
    source_metadata = {
        "source_job_id": expected_source_job_id,
        "source_summary_status": summary.get("status"),
        "source_case": _MATERIAL_POROSITY_RPT200_CASE,
        "source_cycle": 200,
        "source_batch_index": 37,
        "full_rpt_protocol_complete": True,
        "rpt_checkpoint_scope": "full_nominal_rpt",
        "accepted_batch_count": _RPT200_BATCH_COUNT,
        "completed_step_count": _RPT200_STEP_COUNT,
        "conditioned_prefix_not_simulated": False,
        "source_matched": False,
        "material_volume_porosity_candidate": True,
        "source_state_path": source_state_path,
        "source_state_sha256": source_state_sha256,
        "source_state_position": final_state.get("state_position"),
        "source_protocol_code": PROTOCOL_CODE,
    }
    return {
        "attempt": dict(rpt_step),
        "record": dict(rpt),
        "final_batch_record": dict(final_record),
        "final_batch_artifact": dict(final_artifact),
        "provenance": dict(aggregate_provenance),
        "source_metadata": source_metadata,
        "material_volume_porosity_candidate": True,
    }


def load_completed_rpt200_checkpoint(
    *,
    project_root: str | Path,
    source_run: str,
    source_summary: str,
    source_manifest: str,
    source_state: str,
    source_final_batch_artifact: str,
    source_summary_sha256: str | None = None,
    source_manifest_sha256: str | None = None,
    source_state_sha256: str | None = None,
    source_final_batch_artifact_sha256: str | None = None,
    amount_tolerance_mol: float,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_to_rpt200_contract_sha256: str | None = None,
    expected_m101_contract_sha256: str | None = None,
    expected_closed_m101_contract_sha256: str | None = None,
    expected_source_tail_contract_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    rpt_reference: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> CoupledCheckpoint:
    """Load batch 37 only after validating the complete 40113 M/RPT200 chain.

    The full run summary and final accepted-batch artifact are both explicit
    SHA-bound inputs. The final artifact is cross-checked against its embedded
    JSON summary record before the existing generic checkpoint loader decodes
    the state once. The returned provenance is aggregate RPT200 provenance;
    the original batch-37 record and single-batch provenance are preserved.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if not material_volume_porosity_candidate:
        raise ValueError("40113 RPT200 checkpoint requires explicit material-porosity candidate mode")
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project_root must be a directory")
    run_path = _resolve_path(root, source_run, label="source_run")
    summary_path = _resolve_path(root, source_summary, label="source_summary")
    manifest_path = _resolve_path(root, source_manifest, label="source_manifest")
    state_path = _resolve_path(root, source_state, label="source_state")
    artifact_path = _resolve_path(root, source_final_batch_artifact, label="source_final_batch_artifact")
    for path in (summary_path, manifest_path, state_path, artifact_path):
        if not path.is_relative_to(run_path):
            raise ValueError("RPT200 summary, manifest, batch artifact, and state must stay inside source_run")
    for value, label in (
        (source_summary_sha256, "source_summary_sha256"),
        (source_manifest_sha256, "source_manifest_sha256"),
        (source_state_sha256, "source_state_sha256"),
        (source_final_batch_artifact_sha256, "source_final_batch_artifact_sha256"),
    ):
        _check_sha_value(value, label)
    summary = _json_object(_read_verified(summary_path, source_summary_sha256, "source summary"), "source summary")
    manifest = _json_object(_read_verified(manifest_path, source_manifest_sha256, "source manifest"), "source manifest")
    validated = validate_completed_rpt200_checkpoint(
        summary,
        manifest,
        rpt_reference=rpt_reference,
        amount_tolerance_mol=amount_tolerance_mol,
        source_state_path=state_path.relative_to(run_path).as_posix(),
        source_state_sha256=source_state_sha256,
        expected_source_job_id=expected_source_job_id,
        expected_execution_config_sha256=expected_execution_config_sha256,
        expected_to_rpt200_contract_sha256=expected_to_rpt200_contract_sha256,
        expected_m101_contract_sha256=expected_m101_contract_sha256,
        expected_closed_m101_contract_sha256=expected_closed_m101_contract_sha256,
        expected_source_tail_contract_sha256=expected_source_tail_contract_sha256,
        expected_solver_recipe_sha256=expected_solver_recipe_sha256,
        expected_solver_provenance=expected_solver_provenance,
        material_volume_porosity_candidate=True,
    )
    final_artifact = validated["final_batch_artifact"]
    if artifact_path.relative_to(run_path).as_posix() != final_artifact["record"]:
        raise ValueError("explicit final batch artifact path differs from the accepted artifact index")
    wrapper = _json_object(
        _read_verified(artifact_path, source_final_batch_artifact_sha256, "final RPT200 batch artifact"),
        "final RPT200 batch artifact",
    )
    final_record = validated["final_batch_record"]
    if (
        wrapper.get("kind") != "accepted_rpt200_batch"
        or wrapper.get("name") != final_artifact.get("name")
        or wrapper.get("record") != final_record
        or wrapper.get("continuation_state") != final_record.get("continuation_state")
        or wrapper.get("continuation_state", {}).get("path") != final_artifact.get("state")
        or wrapper.get("trajectory", {}).get("path") != final_artifact.get("trajectory")
    ):
        raise ValueError("final batch artifact JSON differs from the embedded accepted batch record")

    checkpoint = load_coupled_checkpoint(
        project_root=project_root,
        source_run=source_run,
        source_summary=source_final_batch_artifact,
        source_manifest=source_manifest,
        source_state=source_state,
        source_summary_sha256=source_final_batch_artifact_sha256,
        source_manifest_sha256=source_manifest_sha256,
        source_state_sha256=source_state_sha256,
        case_name="rpt200_batch_37",
        completed_cycle=200,
        amount_tolerance_mol=amount_tolerance_mol,
        batch_index=37,
    )
    if checkpoint.record != final_record:
        raise ValueError("decoded batch-37 checkpoint differs from the validated aggregate endpoint")
    expected_rows = final_record["negative_jtot_atol_audit"][-1]["state_count"]
    native_y = _finite_native_y(checkpoint.native_state, "after complete RPT200 loading")
    if native_y.shape[0] != expected_rows:
        raise ValueError("decoded RPT200 batch 37 row count differs from its final CV audit")
    aggregate_mechanical_lam = _finite_real(
        validated["record"].get("mechanical_lam_increment_mol"),
        "aggregate RPT200 mechanical_lam_increment_mol",
    )
    if aggregate_mechanical_lam < 0:
        raise ValueError("aggregate RPT200 mechanical_lam_increment_mol must be nonnegative")
    source_metadata = dict(checkpoint.source_metadata)
    source_metadata.update(validated["source_metadata"])
    source_metadata.update({
        "source_run": _relative(root, run_path),
        "source_summary": _relative(root, summary_path),
        "source_manifest": _relative(root, manifest_path),
        "source_state": _relative(root, state_path),
        "source_final_batch_artifact": _relative(root, artifact_path),
        "source_summary_sha256": source_summary_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "source_state_sha256": source_state_sha256,
        "source_final_batch_artifact_sha256": source_final_batch_artifact_sha256,
        "source_git_head": manifest.get("git_head"),
        "source_slurm_job_id": manifest.get("slurm_job_id"),
        "source_manifest_role": "source_run_manifest",
    })
    return replace(
        checkpoint,
        mechanical_lam_increment_mol=aggregate_mechanical_lam,
        provenance=dict(validated["provenance"]),
        source_metadata=source_metadata,
    )


def validate_accepted_m101_checkpoint(
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    amount_tolerance_mol: float,
    source_state_path: str,
    source_state_sha256: str | None = None,
    expected_execution_config_sha256: str | None = None,
    expected_m101_contract_sha256: str | None = None,
    expected_source_tail_contract_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> dict[str, Any]:
    """Validate the accepted M101 handoff using JSON metadata only.

    The default path remains pinned to historical 39681/39640 evidence. The
    explicit material mode requires a candidate-marked M101 output from the
    39945 full-tail source.
    """
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if not isinstance(summary, Mapping) or not isinstance(manifest, Mapping):
        raise ValueError("M101 summary and manifest must be JSON objects")
    if (not material_volume_porosity_candidate
            and (summary.get("material_volume_porosity_candidate") is True
                 or manifest.get("material_volume_porosity_candidate") is True
                 or (isinstance(summary.get("source_full_tail_provenance"), Mapping)
                     and summary["source_full_tail_provenance"].get(
                         "material_volume_porosity_candidate") is True))):
        raise ValueError("material-porosity M101 source requires explicit candidate mode")
    tolerance = _finite_real(amount_tolerance_mol, "amount_tolerance_mol")
    if tolerance <= 0:
        raise ValueError("amount_tolerance_mol must be positive")
    _check_sha_value(source_state_sha256, "source_state_sha256")
    for value, name in (
        (expected_execution_config_sha256, "expected_execution_config_sha256"),
        (expected_m101_contract_sha256, "expected_m101_contract_sha256"),
        (expected_source_tail_contract_sha256, "expected_source_tail_contract_sha256"),
        (expected_solver_recipe_sha256, "expected_solver_recipe_sha256"),
    ):
        _check_sha_value(value, name)
    state_path = _m101_relative_path(source_state_path, "source_state_path")

    expected_manifest = {
        "purpose": "cell_1_post_rpt100_m101_continuation",
        "config_sha256": expected_execution_config_sha256,
        "m101_contract_sha256": expected_m101_contract_sha256,
        "source_tail_contract_sha256": expected_source_tail_contract_sha256,
    }
    if material_volume_porosity_candidate:
        run_job_id = manifest.get("slurm_job_id")
        if (not isinstance(run_job_id, str) or not run_job_id.isdigit()
                or manifest.get("material_volume_porosity_candidate") is not True):
            raise ValueError("material-porosity M101 manifest identity is missing")
        expected_manifest["source_job_id"] = _MATERIAL_POROSITY_M101_SOURCE_RPT_JOB_ID
    else:
        expected_manifest["slurm_job_id"] = _M101_SOURCE_JOB_ID
    if any(manifest.get(key) != value for key, value in expected_manifest.items()):
        raise ValueError("M101 source manifest identity or contract hashes differ")
    if manifest.get("solver_recipe_sha256") != expected_solver_recipe_sha256:
        raise ValueError("M101 solver recipe SHA differs")

    expected_summary = {
        "purpose": "cell_1_post_rpt100_m101_continuation",
        "mode": "post_rpt_m101",
        "status": "completed_m101_technical_cycle",
        "rpt_protocol_attempts": 0,
        "rpt_batch_attempts": 0,
        "m_cycle_attempts": 1,
        "m101_step_attempts": 6,
        "m101_completed_named_steps": 6,
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "source_tail_contract_sha256": expected_source_tail_contract_sha256,
        "conditioned_prefix_not_simulated": True,
        "full_144_step_replay_complete": False,
        "full_rpt_protocol_complete": True,
        "rpt_replayed": False,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_job_id": (_MATERIAL_POROSITY_M101_SOURCE_RPT_JOB_ID
                          if material_volume_porosity_candidate
                          else _M101_SOURCE_RPT_JOB_ID),
        "source_batch_index": 19,
        "m102_attempts": 0,
        "m102_execution_authorized": False,
        "production_solver_switched": False,
        "error_control_changed": True,
        "root_and_calc_ic_options_changed": False,
        "m101_complete": True,
    }
    if material_volume_porosity_candidate:
        expected_summary["material_volume_porosity_candidate"] = True
    if any(summary.get(key) != value for key, value in expected_summary.items()):
        raise ValueError("M101 summary scope or acceptance fields differ")
    _check_sha_value(summary.get("source_execution_config_sha256"), "source RPT config SHA")
    if summary.get("source_execution_config_sha256") != manifest.get("source_execution_config_sha256"):
        raise ValueError("M101 summary and manifest source RPT config hashes differ")

    _validate_m101_source_rpt(
        summary, manifest,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )
    _validate_m101_solver(manifest, summary, expected_solver_recipe_sha256, expected_solver_provenance)
    _validate_m101_component_atol(manifest)
    scope = manifest.get("scope")
    if not isinstance(scope, Mapping) or any(scope.get(k) != v for k, v in {
        "rpt_protocol_attempts": 0, "rpt_batch_attempts": 0,
        "m_cycle_attempts": 1, "m101_named_step_limit": 6,
        "m102_execution_authorized": False,
    }.items()):
        raise ValueError("M101 manifest scope differs from the single-cycle run")

    attempt, record = _select_record(summary, "M101", 101)
    if attempt.get("case") != "M101" or len(attempt.get("cycles", [])) != 1:
        raise ValueError("M101 summary must contain exactly its one accepted cycle")
    forward = record.get("forward")
    if (
        not isinstance(forward, Mapping)
        or forward.get("phase") != "ageing_cycle"
        or forward.get("model_form") != "fully_wetted_accessible_domain_with_external_dry_pools"
        or forward.get("starting_state_provenance") != summary.get("source_full_tail_provenance")
    ):
        raise ValueError("M101 candidate or RPT100 starting provenance differs")
    provenance = forward.get("continuation_state_provenance")
    if material_volume_porosity_candidate:
        runtime_sources = manifest.get("runtime_sources_sha256")
        if not isinstance(runtime_sources, Mapping):
            raise ValueError("material-porosity M101 runtime source hashes are missing")
        for relative in _MATERIAL_POROSITY_RUNTIME_SOURCES:
            _check_sha_value(
                runtime_sources.get(relative),
                f"material-porosity M101 runtime SHA for {relative}",
            )
        if (forward.get("material_volume_porosity_candidate") is not True
                or not isinstance(provenance, Mapping)
                or provenance.get("material_volume_porosity_candidate") is not True
                or summary.get("continuation_state_provenance") != provenance):
            raise ValueError(
                "material-porosity M101 forward model candidate identity or output provenance "
                "is missing or inconsistent"
            )
    forward, _ = _validate_record(dict(record), 101, tolerance, source_state_sha256)
    if record.get("continuation_state", {}).get("path") != state_path.as_posix():
        raise ValueError("explicit M101 source_state path differs from the accepted record")
    if any(
        not isinstance(step.get("expected_termination"), str)
        or not step["expected_termination"].startswith("event:")
        or step.get("actual_termination") != step.get("expected_termination")
        for step in forward["step_results"]
    ):
        raise ValueError("M101 named event termination evidence differs")
    _validate_m101_boundary_gates(record, tolerance)
    audits = record.get("negative_jtot_atol_audit")
    if summary.get("negative_jtot_atol_audit") != audits:
        raise ValueError("M101 summary and record component-atol audits differ")
    _validate_m101_component_atol_audits(audits)
    validated = {
        "attempt": attempt,
        "record": record,
        "provenance": dict(forward["continuation_state_provenance"]),
    }
    if material_volume_porosity_candidate:
        validated["material_volume_porosity_candidate"] = True
    return validated


def load_accepted_m101_checkpoint(
    *,
    project_root: str | Path,
    source_run: str,
    source_summary: str,
    source_manifest: str,
    source_state: str,
    source_summary_sha256: str | None = None,
    source_manifest_sha256: str | None = None,
    source_state_sha256: str | None = None,
    amount_tolerance_mol: float,
    expected_execution_config_sha256: str | None = None,
    expected_m101_contract_sha256: str | None = None,
    expected_source_tail_contract_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> CoupledCheckpoint:
    """Load accepted M101 through the existing checkpoint decoder."""
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    root = Path(project_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("project_root must be a directory")
    run_path = _resolve_path(root, source_run, label="source_run")
    paths = [
        _resolve_path(root, value, label=label)
        for value, label in ((source_summary, "source_summary"),
                             (source_manifest, "source_manifest"), (source_state, "source_state"))
    ]
    summary_path, manifest_path, state_path = paths
    for value, name in ((source_summary_sha256, "source_summary_sha256"),
                        (source_manifest_sha256, "source_manifest_sha256"),
                        (source_state_sha256, "source_state_sha256")):
        _check_sha_value(value, name)
    if not run_path.is_dir() or any(not path.is_relative_to(run_path) for path in paths):
        raise ValueError("M101 summary, manifest, and state must stay inside source_run")
    summary = _json_object(_read_verified(summary_path, source_summary_sha256, "M101 summary"), "M101 summary")
    manifest = _json_object(_read_verified(manifest_path, source_manifest_sha256, "M101 manifest"), "M101 manifest")
    verified = validate_accepted_m101_checkpoint(
        summary, manifest,
        amount_tolerance_mol=amount_tolerance_mol,
        source_state_path=state_path.relative_to(run_path).as_posix(),
        source_state_sha256=source_state_sha256,
        expected_execution_config_sha256=expected_execution_config_sha256,
        expected_m101_contract_sha256=expected_m101_contract_sha256,
        expected_source_tail_contract_sha256=expected_source_tail_contract_sha256,
        expected_solver_recipe_sha256=expected_solver_recipe_sha256,
        expected_solver_provenance=expected_solver_provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )
    checkpoint = load_coupled_checkpoint(
        project_root=project_root, source_run=source_run,
        source_summary=source_summary, source_manifest=source_manifest, source_state=source_state,
        source_summary_sha256=source_summary_sha256, source_manifest_sha256=source_manifest_sha256,
        source_state_sha256=source_state_sha256, case_name="M101", completed_cycle=101,
        amount_tolerance_mol=amount_tolerance_mol,
    )
    if checkpoint.record != verified["record"] or checkpoint.provenance != verified["provenance"]:
        raise ValueError("decoded M101 checkpoint differs from its validated record")
    if _finite_native_y(checkpoint.native_state, "after M101 loading").shape[0] != 181:
        raise ValueError("decoded M101 state row count differs from its 181-row audit")
    if material_volume_porosity_candidate:
        source_metadata = dict(checkpoint.source_metadata)
        source_metadata["material_volume_porosity_candidate"] = True
        checkpoint = replace(checkpoint, source_metadata=source_metadata)
    return checkpoint


def _m101_relative_path(value: Any, name: str) -> Path:
    path = Path(value) if isinstance(value, str) else Path()
    if not isinstance(value, str) or not value or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must stay inside source_run")
    return path


def _validate_m101_source_rpt(
    summary: Mapping[str, Any], manifest: Mapping[str, Any], *,
    material_volume_porosity_candidate: bool = False,
) -> None:
    run = _m101_relative_path(manifest.get("source_run"), "source RPT source_run")
    metadata = manifest.get("source_checkpoint_metadata")
    artifact = manifest.get("source_artifacts", {}).get("source_state") if isinstance(manifest.get("source_artifacts"), Mapping) else None
    provenance = manifest.get("source_full_tail_provenance")
    expected_source_job_id = (
        _MATERIAL_POROSITY_M101_SOURCE_RPT_JOB_ID
        if material_volume_porosity_candidate else _M101_SOURCE_RPT_JOB_ID
    )
    expected_source_case = (
        _MATERIAL_POROSITY_RPT100_CASE if material_volume_porosity_candidate
        else "positive_current_candidate"
    )
    if (
        run.name != expected_source_job_id or "positive_current_tail" not in run.parts
        or manifest.get("source_job_id") != expected_source_job_id
        or summary.get("source_job_id") != expected_source_job_id
        or summary.get("source_batch_index") != 19
        or summary.get("source_full_tail_provenance") != provenance
        or summary.get("source_final_batch_provenance") != manifest.get("source_final_batch_provenance")
        or not isinstance(metadata, Mapping) or not isinstance(artifact, Mapping)
    ):
        if material_volume_porosity_candidate:
            raise ValueError("M101 source is not the material-porosity RPT100 batch-19 run")
        raise ValueError("M101 source is not the accepted RPT39640 batch-19 run")
    _validate_rpt100_tail_provenance(
        provenance,
        material_volume_porosity_candidate=material_volume_porosity_candidate,
    )
    source_state = _m101_relative_path(artifact.get("path"), "source RPT state path")
    _check_sha_value(artifact.get("sha256"), "source RPT state SHA")
    if (
        not source_state.is_relative_to(run) or source_state.name != "rpt100_batch_19_state.pkl"
        or metadata.get("source_run") != run.as_posix()
        or metadata.get("source_state") != source_state.as_posix()
        or metadata.get("source_state_sha256") != artifact.get("sha256")
        or metadata.get("source_slurm_job_id") != expected_source_job_id
        or metadata.get("source_case") != expected_source_case
        or metadata.get("source_cycle") != 100 or metadata.get("source_batch_index") != 19
        or metadata.get("eligible_next_m") is not True
    ):
        raise ValueError("M101 source RPT state path or SHA differs")
    if material_volume_porosity_candidate:
        if (manifest.get("material_volume_porosity_candidate") is not True
                or metadata.get("material_volume_porosity_candidate") is not True):
            raise ValueError("material-porosity M101 source checkpoint identity is missing")
    elif (manifest.get("material_volume_porosity_candidate") is True
          or metadata.get("material_volume_porosity_candidate") is True):
        raise ValueError("material-porosity M101 source requires explicit candidate mode")
    if manifest.get("source_execution_config_sha256") != summary.get("source_execution_config_sha256"):
        raise ValueError("M101 source RPT execution config hashes differ")
    _check_sha_value(manifest.get("source_execution_config_sha256"), "source RPT config SHA")


def _validate_m101_solver(
    manifest: Mapping[str, Any], summary: Mapping[str, Any], recipe_sha: str,
    expected: Mapping[str, Any],
) -> None:
    options = expected.get("effective_options") if isinstance(expected, Mapping) else None
    actual_manifest, actual_summary = manifest.get("solver_provenance"), summary.get("solver_provenance")
    if (
        not isinstance(options, Mapping) or len(options) != 36 or options.get("calc_ic") is not True
        or expected.get("kind") != "IDAKLUSolver" or expected.get("rtol") != 1e-7
        or expected.get("atol") != 1e-12
        or expected.get("versions") != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
        or actual_manifest != expected or actual_summary != expected
        or manifest.get("solver_runtime_versions") != expected.get("versions")
        or manifest.get("solver_recipe_sha256") != recipe_sha
    ):
        raise ValueError("M101 solver provenance differs from the public IDAKLU36 recipe")


def _validate_m101_component_atol(manifest: Mapping[str, Any]) -> None:
    actual = manifest.get("m101_component_atol")
    if not isinstance(actual, Mapping) or any(actual.get(k) != v for k, v in _M101_COMPONENT_ATOL.items()):
        raise ValueError("M101 component-atol contract differs")


def _validate_m101_boundary_gates(record: Mapping[str, Any], amount_tol: float) -> None:
    transition = record.get("boundary_update")
    batch = transition.get("external_batch") if isinstance(transition, Mapping) else None
    update = transition.get("external_update") if isinstance(transition, Mapping) else None
    if (
        not isinstance(batch, Mapping) or batch.get("amount_tolerance_mol") != amount_tol
        or batch.get("volume_tolerance_m3") != _M101_VOLUME_TOLERANCE_M3
        or not isinstance(update, Mapping) or update.get("accepted") is not True
        or update.get("rejection_reasons") != []
    ):
        raise ValueError("M101 physical boundary gates are missing or rejected")
    diagnostics = update.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise ValueError("M101 physical boundary diagnostics are missing")
    for key in ("reaction_lithium_balance_residual_mol", "post_reservoir_lithium_candidate_residual_mol"):
        if abs(_finite_real(diagnostics.get(key), key)) > amount_tol:
            raise ValueError("M101 lithium boundary residual exceeds tolerance")
    for key in ("solid_displacement_pore_residual_m3", "post_reservoir_volume_candidate_residual_m3"):
        if abs(_finite_real(diagnostics.get(key), key)) > _M101_VOLUME_TOLERANCE_M3:
            raise ValueError("M101 volume gate residual exceeds tolerance")
    dryout = record.get("dryout_observables")
    if not isinstance(dryout, Mapping) or dryout.get("physical_state_valid") is not True:
        raise ValueError("M101 physical-state gate did not pass")


def _validate_m101_component_atol_audits(audits: Any) -> None:
    if not isinstance(audits, list) or len(audits) != 6:
        raise ValueError("M101 component-atol audit must cover six steps")
    cv_phases = {"CV1", "CV2", "discharge_CV"}
    for index, (audit, phase) in enumerate(zip(audits, _M_PHASES)):
        if not isinstance(audit, Mapping):
            raise ValueError("M101 component-atol audit row must be an object")
        cv = phase in cv_phases
        count = 181 if cv else 180
        expected = {
            "run_key": "m_cycle", "step_index": index, "phase": phase,
            "state_count": count, "rhs_count": 152, "alg_count": count - 152,
            "state_indices": [152, 153, 154, 155, 156], "scale": 1.0, "reference": 0.0,
            "base_atol": 1e-12, "negative_jtot_atol_a_m2": 1e-10,
            "unchanged_count": count - 5, "negative_jtot_atol_allow_cv": True,
            "initial_source": "solver.atol", "applied_before_solver_setup": True,
            "model_atol_values_at_state_indices": [1e-10] * 5,
            "cv_current_variable_name": "Current variable [A]",
            "cv_current_state_indices": [180] if cv else [],
            "cv_current_variable_aliases": ([{"class": "Variable", "ranges": [[180, 181]]}] if cv else []),
            "cv_current_atol_values": [1e-12] if cv else [],
            "variable_name": "Total negative electrode interfacial current density variable [A.m-2]",
            "variable_aliases": [{"class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0}],
        }
        if any(audit.get(k) != v for k, v in expected.items()):
            raise ValueError("M101 six-step component-atol mapping audit differs")


def _validate_rpt100_tail_source_manifest(
    manifest: Mapping[str, Any],
    *,
    expected_source_job_id: str,
    expected_execution_config_sha256: str | None = None,
    expected_posterior_sha256: str | None = None,
    expected_observation_sha256: str | None = None,
    expected_solver_recipe_sha256: str | None = None,
    expected_solver_provenance: Mapping[str, Any],
    material_volume_porosity_candidate: bool = False,
) -> None:
    source_job_id = manifest.get("slurm_job_id")
    expected_purpose = (
        _MATERIAL_POROSITY_RPT100_TAIL_PURPOSE
        if material_volume_porosity_candidate
        else "cell_1_positive_current_rpt100_tail"
    )
    if (
        manifest.get("purpose") != expected_purpose
        or not isinstance(source_job_id, str)
        or source_job_id != expected_source_job_id
        or manifest.get("config_sha256") != expected_execution_config_sha256
        or manifest.get("tail_contract_sha256") != expected_execution_config_sha256
        or manifest.get("posterior_sha256") != expected_posterior_sha256
        or manifest.get("observation_sha256") != expected_observation_sha256
        or manifest.get("solver_recipe_sha256") != expected_solver_recipe_sha256
        or manifest.get("reference_state_file_read") is not False
        or manifest.get("accepted_reference_39393_is_eligibility_only") is not True
    ):
        raise ValueError("RPT100 source manifest identity, input hashes, or run scope differs")
    tail_scope = manifest.get("tail_scope")
    expected_scope = {
        "rpt_protocol_attempts": 1,
        "rpt_batch_attempts": _RPT100_TAIL_BATCH_COUNT,
        "rpt_step_attempts": _RPT100_TAIL_STEP_COUNT,
        "m_cycle_attempts": 0,
        "positive_current_candidate": True,
        "conditioned_prefix_not_simulated": True,
        "source_matched": False,
        "m_execution_authorized": False,
    }
    if not isinstance(tail_scope, Mapping) or any(
        tail_scope.get(key) != value for key, value in expected_scope.items()
    ):
        if material_volume_porosity_candidate:
            raise ValueError("source manifest does not bind the material-porosity zero-M tail scope")
        raise ValueError("source manifest does not bind the positive-current zero-M tail scope")
    if manifest.get("rpt_tail_component_atol") != _RPT100_TAIL_COMPONENT_ATOL:
        raise ValueError("source manifest component-atol contract differs")
    if material_volume_porosity_candidate:
        if manifest.get("mode") != _MATERIAL_POROSITY_RPT100_TAIL_MODE:
            raise ValueError("material-porosity tail source manifest mode differs")
        if manifest.get("material_volume_porosity_candidate") is not True:
            raise ValueError("material-porosity tail source manifest candidate flag is missing")
        runtime_sources = manifest.get("runtime_sources_sha256")
        if not isinstance(runtime_sources, Mapping):
            raise ValueError("material-porosity source runtime hashes are missing")
        for relative in _MATERIAL_POROSITY_RUNTIME_SOURCES:
            _check_sha_value(
                runtime_sources.get(relative),
                f"material-porosity source runtime SHA for {relative}",
            )

    expected_solver = expected_solver_provenance
    actual_solver = manifest.get("solver_provenance")
    if not isinstance(expected_solver, Mapping) or not isinstance(actual_solver, Mapping):
        raise ValueError("expected and recorded solver provenance must be JSON objects")
    options = expected_solver.get("effective_options")
    if (
        expected_solver.get("kind") != "IDAKLUSolver"
        or expected_solver.get("rtol") != 1e-7
        or expected_solver.get("atol") != 1e-12
        or not isinstance(expected_solver.get("versions"), Mapping)
        or dict(expected_solver["versions"])
        != {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
        or not isinstance(options, Mapping)
        or len(options) != 36
        or options.get("calc_ic") is not True
    ):
        raise ValueError("expected solver provenance is not the registered IDAKLU36 recipe")
    for key in ("kind", "rtol", "atol", "versions", "effective_options"):
        if actual_solver.get(key) != expected_solver.get(key):
            raise ValueError("source manifest solver provenance differs from the expected recipe")
    if manifest.get("solver_runtime_versions") != dict(expected_solver["versions"]):
        raise ValueError("source manifest solver runtime versions differ")
    runtime_sources = manifest.get("runtime_sources_sha256")
    if not isinstance(runtime_sources, Mapping):
        raise ValueError("source manifest runtime source hashes are missing")
    _check_sha_value(
        runtime_sources.get("src/degradation/joule_mj1_checkpoint.py"),
        "source checkpoint implementation SHA",
    )


def _validate_rpt100_tail_provenance(
    value: Any, *, material_volume_porosity_candidate: bool = False,
) -> None:
    expected = {
        "cell_id": 1,
        "completed_cycle": 100,
        "rpt_cycle": 100,
        "completed_event": "rpt100_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 101,
        "state_kind": "pybamm_solution",
        "protocol_code": PROTOCOL_CODE,
        "reference_id": _RPT100_TAIL_REFERENCE_ID,
        "source_matched": False,
        "expected_step_count": _RPT100_TAIL_STEP_COUNT,
        "completed_step_count": _RPT100_TAIL_STEP_COUNT,
        "expected_batch_count": _RPT100_TAIL_BATCH_COUNT,
        "completed_batch_count": _RPT100_TAIL_BATCH_COUNT,
        "conditioned_prefix_not_simulated": True,
        "scope": "conditioned_rpt100_tail",
    }
    if not isinstance(value, Mapping) or any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError("aggregate RPT100 provenance does not qualify the M101 handoff")
    if not isinstance(value.get("source"), str) or not value["source"].strip():
        raise ValueError("aggregate RPT100 provenance source is missing")
    if (material_volume_porosity_candidate
            and value.get("material_volume_porosity_candidate") is not True):
        raise ValueError("aggregate RPT100 provenance does not identify material porosity")


def _validate_rpt100_tail_anchor_provenance(
    value: Any, *, material_volume_porosity_candidate: bool = False,
) -> None:
    expected = {
        "cell_id": 1,
        "rpt_cycle": 100,
        "completed_event": "rpt100_effective_full_charge_state",
        "state_kind": "parameter_values_initial_conditions",
        "state_semantics": "rpt100_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True,
        "source": "SHA-bound fixed RPT100 candidate",
    }
    if not isinstance(value, Mapping) or any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise ValueError("RPT100 tail does not begin at its registered effective-state anchor")
    if (material_volume_porosity_candidate
            and value.get("material_volume_porosity_candidate") is not True):
        raise ValueError("RPT100 material-porosity anchor provenance is missing")


def _rpt100_tail_batch_shapes() -> list[tuple[float, str, int | None, list[str]]]:
    shapes: list[tuple[float, str, int | None, list[str]]] = [
        (0.1, "full_discharge", None, [
            "rpt100_0p1c_full_discharge_cc_00",
            "rpt100_0p1c_full_discharge_cv_01",
        ]),
    ]
    for soc_index in range(17):
        prefix = f"rpt100_0p5c_soc_{soc_index:02d}"
        shapes.append((0.5, "pulse_point", soc_index, [
            f"{prefix}_charge_to_reference_voltage",
            f"{prefix}_rest1",
            f"{prefix}_pulse_2c_discharge",
            f"{prefix}_rest2",
        ]))
    shapes.extend([
        (0.5, "full_charge", None, [
            "rpt100_0p5c_full_charge_cc_00",
            "rpt100_0p5c_full_charge_cv_01",
        ]),
        (0.5, "full_discharge", None, [
            "rpt100_0p5c_full_discharge_cc_00",
            "rpt100_0p5c_full_discharge_cv_01",
        ]),
    ])
    return shapes


def _validate_rpt100_tail_batch_shape(
    record: Mapping[str, Any],
    batch_index: int,
    expected: tuple[float, str, int | None, list[str]],
) -> None:
    mode, kind, soc_index, phases = expected
    batch = record.get("batch")
    if not isinstance(batch, Mapping):
        raise ValueError("RPT100 tail batch metadata is missing")
    recorded_mode = batch.get("mode_c_rate")
    steps = batch.get("steps")
    if (
        record.get("cycle_number") != 100
        or record.get("rpt_cycle") != 100
        or batch.get("rpt_cycle") != 100
        or batch.get("batch_index") != batch_index
        or isinstance(recorded_mode, bool)
        or not isinstance(recorded_mode, Real)
        or float(recorded_mode) != mode
        or batch.get("kind") != kind
        or batch.get("soc_index") != soc_index
        or batch.get("reference_id") != _RPT100_TAIL_REFERENCE_ID
        or not isinstance(steps, list)
        or [step.get("phase") if isinstance(step, Mapping) else None for step in steps] != phases
    ):
        raise ValueError("RPT100 tail must contain 20 ordered batches with the registered named steps")
    expected_soc = None if soc_index is None else 40.0 + 2.5 * soc_index
    if batch.get("nominal_soc_target_pct") != expected_soc:
        raise ValueError("RPT100 tail batch SOC target differs from the registered order")


def _validate_rpt100_tail_atol_audit(
    audits: list[Any],
    expected_batches: list[tuple[float, str, int | None, list[str]]],
) -> None:
    expected_steps = [
        (batch_index, step_index, phase)
        for batch_index, (_, _, _, phases) in enumerate(expected_batches)
        for step_index, phase in enumerate(phases)
    ]
    for audit, (batch_index, step_index, phase) in zip(audits, expected_steps):
        if not isinstance(audit, Mapping):
            raise ValueError("jtot-atol audit rows must be JSON objects")
        state_count = audit.get("state_count")
        is_cv = phase.endswith("_cv_01")
        expected_state_count = 181 if is_cv else 180
        expected_indices = [152, 153, 154, 155, 156]
        run_key = "rpt100_parameter_anchor" if batch_index == 0 else f"rpt100_batch_{batch_index}"
        expected_cv_indices = [180] if is_cv else []
        expected_cv_aliases = ([{"class": "Variable", "ranges": [[180, 181]]}] if is_cv else [])
        if (
            audit.get("run_key") != run_key
            or audit.get("step_index") != step_index
            or audit.get("phase") != phase
            or state_count != expected_state_count
            or audit.get("rhs_count") != 152
            or audit.get("alg_count") != expected_state_count - 152
            or audit.get("state_indices") != expected_indices
            or audit.get("variable_name") != "Total negative electrode interfacial current density variable [A.m-2]"
            or audit.get("variable_aliases") != [{"class": "Variable", "ranges": [[152, 157]], "scale": 1.0, "reference": 0.0}]
            or audit.get("scale") != 1.0
            or audit.get("reference") != 0.0
            or audit.get("cv_current_variable_name") != "Current variable [A]"
            or audit.get("cv_current_state_indices") != expected_cv_indices
            or audit.get("cv_current_variable_aliases") != expected_cv_aliases
            or audit.get("negative_jtot_atol_allow_cv") is not True
            or audit.get("base_atol") != 1e-12
            or audit.get("negative_jtot_atol_a_m2") != 1e-10
            or audit.get("unchanged_count") != expected_state_count - 5
            or audit.get("cv_current_atol_values") != ([1e-12] if is_cv else [])
            or audit.get("applied_before_solver_setup") is not True
            or audit.get("model_atol_values_at_state_indices") != [1e-10] * 5
        ):
            raise ValueError("74-step jtot-atol audit differs from the registered CV-aware mapping")


def _validate_material_porosity_tail_audit(
    summary: Mapping[str, Any], manifest: Mapping[str, Any],
) -> None:
    """Validate the material-model identity and its registered audit provenance."""
    if (summary.get("material_volume_porosity_candidate") is not True
            or manifest.get("material_volume_porosity_candidate") is not True):
        raise ValueError("material-porosity tail candidate identity is missing")
    if (summary.get("purpose") != _MATERIAL_POROSITY_RPT100_TAIL_PURPOSE
            or summary.get("mode") != _MATERIAL_POROSITY_RPT100_TAIL_MODE
            or manifest.get("purpose") != _MATERIAL_POROSITY_RPT100_TAIL_PURPOSE
            or manifest.get("mode") != _MATERIAL_POROSITY_RPT100_TAIL_MODE):
        raise ValueError("material-porosity tail purpose or mode differs")

    for key in ("material_porosity_method_authorization",
                "material_porosity_execution_authorization"):
        authorization = summary.get(key)
        if (not isinstance(authorization, Mapping)
                or not isinstance(authorization.get("source"), str)
                or not authorization["source"].strip()
                or not isinstance(authorization.get("scope"), str)
                or not authorization["scope"].strip()
                or manifest.get(key) != authorization):
            raise ValueError(f"material-porosity tail {key} differs between summary and manifest")

    if (summary.get("material_porosity_execution_scope")
            != _MATERIAL_POROSITY_RPT100_EXECUTION_SCOPE
            or manifest.get("material_porosity_execution_scope")
                != _MATERIAL_POROSITY_RPT100_EXECUTION_SCOPE):
        raise ValueError("material-porosity tail execution scope differs")

    initial = summary.get("material_porosity_initial_state_source")
    if not isinstance(initial, Mapping) or manifest.get(
            "material_porosity_initial_state_source") != initial:
        raise ValueError("material-porosity initial-state audit source differs")
    run = initial.get("run")
    report = initial.get("report")
    if (not isinstance(run, str) or not run.endswith("/39887")
            or Path(run).is_absolute() or ".." in Path(run).parts
            or report != f"{run}/initial_state_audit.json"
            or initial.get("draw_index") != 942
            or initial.get("initial_state_equality_is_compatibility_or_acceptance") is not False):
        raise ValueError("material-porosity initial-state audit identity differs")
    _check_sha_value(initial.get("summary_sha256"), "material-porosity initial summary SHA")
    _check_sha_value(initial.get("report_sha256"), "material-porosity initial report SHA")

    base = manifest.get("base_closed_tail_contract")
    if (not isinstance(base, Mapping)
            or summary.get("base_closed_tail_method_authorization_role")
                != "historical input/source only"
            or base.get("method_authorization_role") != "historical input/source only"
            or summary.get("base_closed_tail_execution_authorization_reused") is not False
            or base.get("execution_authorization_reused") is not False
            or summary.get("base_closed_tail_budget_reused") is not False
            or base.get("budget_reused") is not False):
        raise ValueError("material-porosity tail reuses or misidentifies the historical base")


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


def _check_sha_value(value: str | None, name: str) -> None:
    """Historical SHA arguments are accepted but no longer validated."""


def _read_verified(path: Path, expected: str | None, label: str) -> bytes:
    return path.read_bytes()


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
    wrapper_kind = summary.get("kind")
    if wrapper_kind in _DIRECT_RPT_BATCH_CYCLES:
        if summary.get("name") != case_name or not isinstance(summary.get("record"), dict):
            raise ValueError("accepted batch artifact must match its explicit case name")
        expected_cycle = _DIRECT_RPT_BATCH_CYCLES[wrapper_kind]
        if completed_cycle != expected_cycle:
            raise ValueError("accepted batch wrapper kind must match its completed cycle")
        attempts = [{"case": case_name, "cycle": summary["record"]}]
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
    state_sha256: str | None = None,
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
    *, cell_id: int = 1, history_code: str = PROTOCOL_CODE,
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
        or provenance.get("cell_id") != cell_id
        or provenance.get("rpt_cycle") != completed_cycle
        or provenance.get("completed_event") != f"rpt{completed_cycle}_batch_complete"
        or provenance.get("protocol_code") != history_code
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


def _record_state_path(
    source_run: Path, relative: Any, *, record_parent: Path | None = None,
) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("selected continuation state path must be relative to source_run")
    base = source_run if record_parent is None else record_parent.resolve(strict=True)
    if not base.is_relative_to(source_run):
        raise ValueError("record parent must stay inside source_run")
    try:
        path = (base / relative).resolve(strict=True)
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
