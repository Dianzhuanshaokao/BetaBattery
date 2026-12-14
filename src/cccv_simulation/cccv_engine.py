"""Nominal Joule MJ1 CCCV ageing from a completed native RPT endpoint."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, is_dataclass
import json
import math
from numbers import Real
from pathlib import Path
import time
import traceback
from typing import Any, Literal

import numpy as np

from cccv_simulation.ageing_forward import _contains_counterfactual_marker, _m_cycle_start_provenance
from cccv_simulation.endpoint_initial_state import (
    PostRPTPreparedState,
    compute_0p1c_qv_summary,
    prepare_post_rpt_state,
)
from cccv_simulation.rpt_protocol import (
    _valid_counterfactual_action_entry,
    cell_stage_list,
    cycle_step_list,
    rebuild_boundary_and_handoff,
)
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward,
    WettedDomainHandoff,
)


_CYCLE_PHASES = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
_NOMINAL_CAPACITY_AH = 3.5
_FROZEN_MECHANICS_TRACK = "joule_mj1_frozen_composite_mechanics"


def _frozen_composite_mechanics_identity() -> dict[str, str]:
    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME

    return {
        "mode": FROZEN_GR_SIOX_MODE_NAME,
        "volume_curve": FROZEN_GR_SIOX_MODE_NAME,
        "lam_mode": "stress-driven",
    }


def _is_registered_frozen_composite_spec(spec: Any | None) -> bool:
    if spec is None:
        return False
    from cccv_simulation.composite_anode_mechanics import (
        FROZEN_GR_SIOX_MODE_NAME,
        FROZEN_GR_SIOX_VOLUME_SPEC,
    )
    from cccv_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        _VolumeChangeSubmodelHook,
    )

    hook = getattr(spec, "submodel_hook", None)
    return bool(
        isinstance(spec, EquationDiagnosticSpec)
        and spec.track == _FROZEN_MECHANICS_TRACK
        and spec.candidate_id == FROZEN_GR_SIOX_MODE_NAME
        and not spec.model_option_overrides
        and not spec.parameter_overrides
        and spec.extra_external_reservoir_ul == 0.0
        and spec.metal_porosity_lambda == 1.0
        and spec.metal_porosity_reference_profile is None
        and spec.graphite_volume_stress_mode == FROZEN_GR_SIOX_MODE_NAME
        and spec.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
        and isinstance(hook, _VolumeChangeSubmodelHook)
        and hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC
        and not spec.enable_stress_lam_telemetry
    )


def _checkpoint_mechanical_identity(spec: Any | None) -> dict[str, str] | None:
    if _is_registered_frozen_composite_spec(spec):
        return _frozen_composite_mechanics_identity()
    return None


def _validate_checkpoint_mechanical_identity(
    checkpoint: Mapping[str, Any], *, requested_spec: Any | None,
) -> None:
    provenance = checkpoint.get("provenance")
    if requested_spec is None and not isinstance(provenance, Mapping):
        return
    if not isinstance(provenance, Mapping):
        raise ValueError("nominal CCCV checkpoint has no provenance mapping")
    if requested_spec is not None and not _is_registered_frozen_composite_spec(requested_spec):
        raise ValueError("arbitrary diagnostic mechanics overrides cannot reload a nominal CCCV checkpoint")
    declared = provenance.get("mechanical_model_identity")
    expected = _checkpoint_mechanical_identity(requested_spec)
    if declared is not None and declared != _frozen_composite_mechanics_identity():
        raise ValueError("checkpoint declares an unsupported composite mechanics identity")
    if declared != expected:
        raise ValueError("checkpoint and requested frozen composite mechanics identities differ")


def validate_conditioned_rpt100_tail_checkpoint_provenance(
    checkpoint: Mapping[str, Any], *, cell_id: int, protocol_history: str,
) -> dict[str, Any]:
    """Independently validate the completed, conditioned RPT100 continuation tail."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if not isinstance(protocol_history, str) or len(protocol_history) != 5:
        raise ValueError("conditioned RPT100 tail requires a five-letter protocol history")
    if any(code not in "MDH" for code in protocol_history):
        raise ValueError("conditioned RPT100 tail protocol history must contain only M/D/H")
    cell_stage_list(protocol_history, cell_id, start_cycle=101, end_cycle=500)
    metadata = dict(checkpoint)
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("conditioned RPT100 tail has no provenance mapping")
    if _contains_counterfactual_marker(metadata):
        raise ValueError("counterfactual conditioned RPT100 tail is not eligible for nominal CCCV")
    if _contains_mscc_upstream(metadata):
        raise ValueError("MSCC-upstream conditioned RPT100 tail is not eligible for nominal CCCV")
    identity = _frozen_composite_mechanics_identity()
    if (
        metadata.get("cell_id") != cell_id
        or metadata.get("rpt_cycle") != 100
        or provenance.get("cell_id") != cell_id
        or provenance.get("rpt_cycle") != 100
        or provenance.get("protocol_code") != protocol_history
    ):
        raise ValueError("conditioned RPT100 tail cell/protocol identity differs from the request")
    if (
        provenance.get("completed_event") != "rpt100_two_mode_protocol_complete"
        or provenance.get("full_rpt_protocol_complete") is not True
        or provenance.get("completed_mode_rates") != [0.1, 0.5]
        or provenance.get("next_m_cycle") != 101
        or provenance.get("scope") != "conditioned_rpt100_tail"
        or provenance.get("conditioned_prefix_not_simulated") is not True
        or provenance.get("state_kind") != "pybamm_solution"
        or provenance.get("source") != "joule_mj1_rpt.run_nominal_rpt"
        or provenance.get("expected_step_count") != 74
        or provenance.get("completed_step_count") != 74
        or provenance.get("expected_batch_count") != 20
        or provenance.get("completed_batch_count") != 20
        or provenance.get("mechanical_model_identity") != identity
    ):
        raise ValueError("conditioned RPT100 tail does not match the registered completed two-mode contract")
    batch = metadata.get("batch")
    if (
        not isinstance(batch, Mapping)
        or batch.get("cell_id") != cell_id
        or batch.get("rpt_cycle") != 100
        or batch.get("history_code") != protocol_history
        or batch.get("mode_c_rate") != 0.5
        or batch.get("kind") != "full_discharge"
        or batch.get("batch_index") != 19
        or batch.get("conditioned_prefix_not_simulated") is not True
    ):
        raise ValueError("conditioned RPT100 tail final batch does not match the registered protocol")
    try:
        residual = float(provenance["rpt100_capacity_bisection_residual_ah"])
        seven_d = tuple(float(value) for value in metadata["seven_d_log10_values"])
        coordinates = tuple(float(value) for value in provenance["sampling_coordinates_11d"])
        time_s = float(metadata["model_time_s"])
        lam = float(metadata["mechanical_lam_increment_mol"])
        lref = float(metadata["sei_reference_thickness_m"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("conditioned RPT100 tail lacks native state accounting or P1 source coordinates") from exc
    if (
        not math.isfinite(residual)
        or len(seven_d) != 7 or not all(math.isfinite(value) for value in seven_d)
        or len(coordinates) != 11 or not all(math.isfinite(value) for value in coordinates)
        or not math.isfinite(time_s) or time_s < 0.0
        or not math.isfinite(lam) or lam < 0.0
        or not math.isfinite(lref) or lref <= 0.0
    ):
        raise ValueError("conditioned RPT100 tail native state metadata is invalid")
    return {
        "status": "accepted",
        "scope": "conditioned_rpt100_tail",
        "cell_id": cell_id,
        "rpt_cycle": 100,
        "protocol_history": protocol_history,
        "completed_step_count": 74,
        "completed_batch_count": 20,
        "mechanical_model_identity": identity,
        "rpt100_capacity_bisection_residual_ah": residual,
        "upstream_source_verified": False,
    }


def _checkpoint_export_diagnostic_allowed(spec: Any | None) -> bool:
    return not _has_non_readonly_equation_overrides(spec)


def _has_non_readonly_equation_overrides(spec: Any | None) -> bool:
    """Return whether a diagnostic spec changes the solved physical model."""
    if spec is None:
        return False
    if _is_registered_frozen_composite_spec(spec):
        return False
    return bool(
        getattr(spec, "model_option_overrides", {})
        or getattr(spec, "parameter_overrides", {})
        or getattr(spec, "extra_external_reservoir_ul", 0.0) != 0.0
        or getattr(spec, "metal_porosity_lambda", 1.0) != 1.0
        or getattr(spec, "metal_porosity_reference_profile", None) is not None
        or getattr(spec, "graphite_volume_stress_mode", None) is not None
        or getattr(spec, "submodel_hook", None) is not None
        or getattr(spec, "volume_change_spec", None) is not None
    )


def _contains_mscc_upstream(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "upstream_protocol_mode" and item == "mscc_interval":
                return True
            if key == "incoming_protocol_code" and item == "MSCC":
                return True
            if key == "protocol_code" and item == "MSCC":
                return True
            if _contains_mscc_upstream(item):
                return True
    elif isinstance(value, (tuple, list)):
        return any(_contains_mscc_upstream(item) for item in value)
    return False


def _step_target_matches(actual: Any, expected: Mapping[str, Any]) -> bool:
    if not isinstance(actual, Mapping):
        return False
    expected_control = expected["control"]
    target = actual.get("target")
    if not isinstance(target, Mapping):
        return False
    if actual.get("phase") != expected["phase"]:
        return False
    if actual.get("control") != expected_control or actual.get("direction") != expected["direction"]:
        return False
    if expected_control == "CC":
        expected_target = {
            "c_rate": float(expected["c_rate"]),
            "voltage_v": float(expected["until_voltage_v"]),
            "current_cutoff_c_rate": None,
            "duration_s": None,
        }
    else:
        expected_target = {
            "c_rate": None,
            "voltage_v": float(expected["voltage_v"]),
            "current_cutoff_c_rate": float(expected["until_current_c_rate"]),
            "duration_s": None,
        }
    return all(target.get(key) == value for key, value in expected_target.items())


def _expected_step_termination(expected: Mapping[str, Any]) -> str:
    if expected["control"] == "CC":
        operator = ">" if expected["direction"] == "charge" else "<"
        return f"event: Voltage {operator} {float(expected['until_voltage_v'])} [V] [experiment]"
    return "event: C-rate cut-off [experiment]"


def _validate_nominal_cycle_record(
    record: Mapping[str, Any],
    *,
    cell_id: int,
    protocol_history: str,
    cycle_number: int,
    code: str,
    expected_previous_code: str | None,
) -> None:
    if (
        record.get("status") != "completed"
        or record.get("accepted_for_continuation") is not True
        or record.get("cycle_number") != cycle_number
    ):
        raise ValueError(f"historical nominal source cycle {cycle_number} is incomplete")
    forward = record.get("forward")
    if not isinstance(forward, Mapping):
        raise ValueError(f"historical nominal source cycle {cycle_number} has no forward record")
    expected_steps = cycle_step_list(code)
    steps = forward.get("step_results")
    if (
        forward.get("status") != "completed"
        or forward.get("phase") != "ageing_cycle"
        or forward.get("cell_id") != cell_id
        or forward.get("cycle_number") != cycle_number
        or forward.get("protocol_code") != code
        or forward.get("all_named_events_completed") is not True
        or forward.get("completed_event_count") != len(_CYCLE_PHASES)
        or not isinstance(steps, list)
        or len(steps) != len(expected_steps)
        or tuple(step.get("phase") for step in steps if isinstance(step, Mapping)) != _CYCLE_PHASES
    ):
        raise ValueError(
            f"historical cycle {cycle_number} does not match the nominal {code} CCCV contract"
        )
    if any(step.get("event_completed") is not True for step in steps):
        raise ValueError(f"historical nominal source cycle {cycle_number} missed a named event")
    if any(not _step_target_matches(actual, expected) for actual, expected in zip(steps, expected_steps)):
        raise ValueError(
            f"historical cycle {cycle_number} waveform differs from registered nominal {code}"
        )
    for actual, expected in zip(steps, expected_steps):
        expected_term = _expected_step_termination(expected)
        actual_term = actual.get("actual_termination")
        step_expected_term = actual.get("expected_termination")
        if actual_term != expected_term or (
            step_expected_term is not None and step_expected_term != expected_term
        ):
            raise ValueError(
                f"historical cycle {cycle_number} termination differs from registered nominal {code}"
            )
    state_prov = forward.get("continuation_state_provenance")
    if (
        not isinstance(state_prov, Mapping)
        or state_prov.get("cell_id") != cell_id
        or state_prov.get("completed_cycle") != cycle_number
        or state_prov.get("completed_event") != "m_cycle_complete"
        or state_prov.get("protocol_code") != code
        or state_prov.get("state_kind") != "pybamm_solution"
        or state_prov.get("source") != "joule_mj1_7d_forward.run_m_cycle"
    ):
        raise ValueError(f"historical cycle {cycle_number} lacks nominal M/D/H completion provenance")
    if _contains_mscc_upstream(record):
        raise ValueError(f"historical cycle {cycle_number} contains MSCC upstream provenance")
    if _contains_counterfactual_marker(record):
        raise ValueError(f"historical cycle {cycle_number} contains counterfactual provenance")
    if expected_previous_code is not None:
        starting = forward.get("starting_state_provenance")
        if not isinstance(starting, Mapping):
            raise ValueError(f"historical cycle {cycle_number} lacks its starting provenance")
        if (
            starting.get("cell_id") != cell_id
            or starting.get("completed_cycle") != cycle_number - 1
            or starting.get("completed_event") != "m_cycle_complete"
            or starting.get("protocol_code") != expected_previous_code
            or starting.get("state_kind") != "pybamm_solution"
        ):
            raise ValueError(f"historical cycle {cycle_number} does not continue the nominal history")
    else:
        starting = forward.get("starting_state_provenance")
        if (
            not isinstance(starting, Mapping)
            or starting.get("cell_id") != cell_id
            or starting.get("completed_cycle") != cycle_number - 1
            or starting.get("completed_event") != f"rpt{cycle_number - 1}_two_mode_protocol_complete"
            or starting.get("protocol_code") != protocol_history
            or starting.get("full_rpt_protocol_complete") is not True
            or starting.get("next_m_cycle") != cycle_number
            or starting.get("state_kind") != "pybamm_solution"
        ):
            raise ValueError(f"historical cycle {cycle_number} lacks its completed RPT start source")


def _historical_source_records(
    *, checkpoint_path: Path | None, rpt_cycle: int, source_evidence: Mapping[str, Any] | None,
) -> Sequence[Mapping[str, Any]]:
    if source_evidence is not None:
        records = source_evidence.get("cycle_records")
        if isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
            return records
        raise ValueError("source_evidence must contain the nominal cycle_records sequence")
    if checkpoint_path is None:
        raise ValueError("nominal CCCV checkpoint requires verifiable upstream source evidence")
    interval_dir = checkpoint_path.resolve().parent.parent
    first_cycle = rpt_cycle - 99
    expected_count = 100
    paths = [interval_dir / f"m_cycle_{cycle}.json" for cycle in range(first_cycle, rpt_cycle + 1)]
    if len(paths) != expected_count or any(not path.is_file() for path in paths):
        raise ValueError(
            "checkpoint has no complete adjacent 100-cycle nominal M/D/H source history; "
            "provide explicit source_evidence"
        )
    records: list[Mapping[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"historical cycle source must be a JSON object: {path}")
        records.append(payload)
    return records


def validate_nominal_cccv_checkpoint_provenance(
    checkpoint: Mapping[str, Any],
    *,
    cell_id: int,
    rpt_cycle: int,
    protocol_history: str,
    checkpoint_path: str | Path | None = None,
    source_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail closed unless this is a traceable, nominal 0.1C full-charge endpoint."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle not in (100, 200, 300, 400, 500):
        raise ValueError("rpt_cycle must be one of the registered RPT endpoints")
    cell_stage_list(protocol_history, cell_id, start_cycle=101, end_cycle=500)
    metadata = dict(checkpoint)
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("nominal CCCV checkpoint has no provenance mapping")
    declared_mechanics = provenance.get("mechanical_model_identity")
    if (
        declared_mechanics is not None
        and declared_mechanics != _frozen_composite_mechanics_identity()
    ):
        raise ValueError("checkpoint declares an unsupported composite mechanics identity")
    if provenance.get("scope") == "conditioned_rpt100_tail":
        if rpt_cycle != 100:
            raise ValueError("conditioned_rpt100_tail checkpoints can start only the RPT100 interval")
        return validate_conditioned_rpt100_tail_checkpoint_provenance(
            metadata, cell_id=cell_id, protocol_history=protocol_history
        )
    expected_event = f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
    for record, label in ((metadata, "checkpoint"), (provenance, "checkpoint provenance")):
        if record.get("cell_id") != cell_id or record.get("rpt_cycle") != rpt_cycle:
            raise ValueError(f"{label} cell_id/RPT cycle identity does not match the request")
    if _contains_counterfactual_marker(metadata):
        raise ValueError("counterfactual CCCV checkpoint is not eligible for nominal CCCV")
    if _contains_mscc_upstream(metadata):
        raise ValueError("MSCC-upstream checkpoint is not eligible for nominal CCCV")
    if (
        provenance.get("completed_event") != expected_event
        or provenance.get("state_kind") != "pybamm_solution"
        or provenance.get("source") != "joule_mj1_7d_forward.run_rpt_batch"
        or provenance.get("protocol_code") != protocol_history
    ):
        raise ValueError(
            "checkpoint must identify the nominal 0.1C RPT full-charge event, protocol_code and source"
        )
    batch = metadata.get("batch")
    if (
        not isinstance(batch, Mapping)
        or batch.get("rpt_cycle") != rpt_cycle
        or batch.get("cell_id") != cell_id
        or batch.get("history_code") != protocol_history
        or batch.get("mode_c_rate") != 0.1
        or batch.get("kind") != "full_charge"
        or batch.get("batch_index") != 17
    ):
        raise ValueError("checkpoint batch does not prove the registered 0.1C full-charge endpoint")
    source = provenance.get("source")
    if not isinstance(source, str) or not source.strip() or "run_rpt_batch" not in source:
        raise ValueError("checkpoint source must identify a nominal RPT batch producer")

    if checkpoint_path is None:
        resolved_path = None
    else:
        resolved_path = Path(checkpoint_path).expanduser().resolve()
    records = _historical_source_records(
        checkpoint_path=resolved_path,
        rpt_cycle=rpt_cycle,
        source_evidence=source_evidence,
    )
    first_cycle = rpt_cycle - 99
    if len(records) != 100:
        raise ValueError("nominal upstream evidence must cover exactly the preceding 100 cycles")
    for offset, record in enumerate(records):
        cycle = first_cycle + offset
        code = protocol_history[(cycle - 1) // 100]
        previous_code = (
            protocol_history[(cycle - 2) // 100]
            if cycle > first_cycle
            else None
        )
        _validate_nominal_cycle_record(
            record,
            cell_id=cell_id,
            protocol_history=protocol_history,
            cycle_number=cycle,
            code=code,
            expected_previous_code=previous_code,
        )
    return {
        "status": "accepted",
        "cell_id": cell_id,
        "rpt_cycle": rpt_cycle,
        "protocol_history": protocol_history,
        "upstream_source_verified": True,
        "source_cycle_count": len(records),
        "source_cycle_range": [first_cycle, rpt_cycle],
    }


def validate_counterfactual_cccv_checkpoint_provenance(
    checkpoint: Mapping[str, Any], *, cell_id: int, rpt_cycle: int,
    expected_action_history: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Validate a native checkpoint explicitly produced by simulated CCCV/RPT."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 100 or rpt_cycle % 100:
        raise ValueError("counterfactual rpt_cycle must be a positive 100-cycle endpoint")
    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, Mapping) or not _contains_counterfactual_marker(checkpoint):
        raise ValueError("checkpoint is not a marked counterfactual CCCV checkpoint")
    if (checkpoint.get("cell_id") != cell_id or checkpoint.get("rpt_cycle") != rpt_cycle
            or provenance.get("cell_id") != cell_id or provenance.get("completed_cycle") != rpt_cycle
            or provenance.get("state_kind") != "pybamm_solution"
            or provenance.get("full_rpt_protocol_complete") is not True
            or provenance.get("protocol_mode") != "counterfactual_cccv"
            or provenance.get("checkpoint_origin") != "counterfactual_simulated"
            or provenance.get("upstream_protocol_mode") != "counterfactual_cccv"
            or provenance.get("nominal_history_matched") is not False):
        raise ValueError("counterfactual checkpoint identity or native RPT provenance is invalid")
    history = provenance.get("counterfactual_action_history")
    if (not isinstance(history, Sequence) or isinstance(history, (str, bytes))
            or not history or any(not _valid_counterfactual_action_entry(action) for action in history)):
        raise ValueError("counterfactual checkpoint has no valid explicit action history")
    if rpt_cycle > 500 and provenance.get("beyond_registered_rpt500_domain") is not True:
        raise ValueError("beyond-RPT500 checkpoint is missing its explicit domain marker")
    if rpt_cycle <= 500 and provenance.get("beyond_registered_rpt500_domain") is True:
        raise ValueError("in-domain counterfactual checkpoint has an inconsistent domain marker")
    if expected_action_history is not None and list(expected_action_history) != list(history):
        raise ValueError("counterfactual checkpoint action history differs from expectation")
    return {"status": "accepted", "cell_id": cell_id, "rpt_cycle": rpt_cycle,
            "counterfactual_action_history": list(history),
            "beyond_registered_rpt500_domain": bool(rpt_cycle > 500)}


def _jsonable(value: Any, *, omit_native: bool = True) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value), omit_native=omit_native)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if omit_native and key in {"continuation_solution", "final_state", "native_state"}:
                continue
            result[str(key)] = _jsonable(item, omit_native=omit_native)
        return result
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_jsonable(item, omit_native=omit_native) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _compact_forward(forward: Mapping[str, Any]) -> dict[str, Any]:
    """Keep event evidence and boundary diagnostics without copying signal arrays."""
    record = _jsonable(forward)
    for step in record.get("step_results", []):
        if isinstance(step, dict):
            for key in ("time_s", "voltage_v", "current_a", "discharge_capacity_ah", "throughput_capacity_ah"):
                step.pop(key, None)
    return record


def _compact_rpt(rpt: Mapping[str, Any]) -> dict[str, Any]:
    record = _jsonable(rpt)
    for batch in record.get("batches", []):
        forward = batch.get("forward") if isinstance(batch, Mapping) else None
        if isinstance(forward, dict):
            forward["step_results"] = [
                {
                    key: value
                    for key, value in step.items()
                    if key not in {
                        "time_s", "voltage_v", "current_a", "discharge_capacity_ah",
                        "throughput_capacity_ah",
                    }
                }
                for step in (forward.get("step_results") or [])
            ]
    return record


@dataclass(frozen=True)
class ProbeSnapshot:
    state: Any
    model_time_s: float
    boundary: Any
    handoff: Any
    mechanical_lam_increment_mol: float
    provenance: Mapping[str, Any]
    anode_overhang_state: Any | None = None
    anode_overhang_params: Any | None = None


class JouleMj1CCCVEngine:
    """Atomically advance nominal M/D/H cycles from an accepted RPT tail."""

    reuse_step_runtime: bool = False
    reuse_audit_model: bool = False
    _step_runtime_cache: Any | None = None
    anode_overhang_params: Any | None = None
    anode_overhang_state: Any | None = None

    def __init__(
        self,
        *,
        candidate: Any,
        state: Any,
        boundary: AccessibleDomainBoundary,
        pending_handoff: WettedDomainHandoff,
        mechanical_lam_increment_mol: float,
        model_time_s: float,
        state_provenance: Mapping[str, Any],
        protocol_history: str,
        solver_factory: Callable[[], Any],
        var_pts: Mapping[str, int],
        amount_tolerance_mol: float,
        volume_tolerance_m3: float,
        ec_partial_molar_volume_m3_mol: float,
        max_step_duration: str | float = "48 hours",
        forward_factory: Callable[..., Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        equation_diagnostic: Any | None = None,
        seven_d_source: Mapping[str, Any] | None = None,
        counterfactual_protocol_code: Literal["M", "D", "H"] | None = None,
        research_full_nominal_rpt_tail: bool = False,
        reuse_step_runtime: bool = False,
        reuse_audit_model: bool = False,
        anode_overhang_params: Any | None = None,
        anode_overhang_state: Any | None = None,
    ) -> None:
        if state is None:
            raise ValueError("CCCV engine requires the native post-RPT PyBaMM state")
        if not isinstance(boundary, AccessibleDomainBoundary):
            raise TypeError("CCCV engine requires an explicit AccessibleDomainBoundary")
        if not isinstance(pending_handoff, WettedDomainHandoff):
            raise TypeError("CCCV engine requires an explicit pending WettedDomainHandoff")
        if not isinstance(state_provenance, Mapping):
            raise TypeError("state_provenance must be a mapping")
        if type(reuse_step_runtime) is not bool or type(reuse_audit_model) is not bool:
            raise TypeError("runtime reuse switches must be booleans")
        if not isinstance(protocol_history, str) or len(protocol_history) != 5:
            raise ValueError("protocol_history must be a registered five-letter M/D/H code")
        if counterfactual_protocol_code is not None and counterfactual_protocol_code not in (
            "M", "D", "H"
        ):
            raise ValueError("counterfactual_protocol_code must be None, 'M', 'D', or 'H'")
        if type(research_full_nominal_rpt_tail) is not bool:
            raise TypeError("research_full_nominal_rpt_tail must be a bool")
        is_counterfactual_state = _contains_counterfactual_marker(state_provenance)
        self._starting_rpt_cycle = state_provenance.get("rpt_cycle")
        if isinstance(self._starting_rpt_cycle, bool) or not isinstance(self._starting_rpt_cycle, int):
            raise ValueError("post-RPT state provenance must identify rpt_cycle")
        if self._starting_rpt_cycle not in (100, 200, 300, 400) and not (
            is_counterfactual_state and self._starting_rpt_cycle >= 100
            and self._starting_rpt_cycle % 100 == 0
        ):
            raise ValueError("CCCV continuation requires an RPT100-400 start")
        expected_event = f"rpt{self._starting_rpt_cycle}_two_mode_protocol_complete"
        if research_full_nominal_rpt_tail:
            if is_counterfactual_state or state_provenance.get("scope") != "full_nominal_rpt":
                raise ValueError("research nominal tail requires a completed full nominal RPT")
            _m_cycle_start_provenance(
                state_provenance, self._starting_rpt_cycle + 1,
                cell_id=state_provenance.get("cell_id"), history_code=protocol_history,
            )
        elif is_counterfactual_state:
            if (state_provenance.get("completed_event") != expected_event
                    or state_provenance.get("full_rpt_protocol_complete") is not True
                    or state_provenance.get("next_m_cycle") != self._starting_rpt_cycle + 1
                    or state_provenance.get("protocol_mode") != "counterfactual_cccv"):
                raise ValueError("counterfactual CCCV start must be a completed simulated RPT")
        elif (
            state_provenance.get("completed_event") != expected_event
            or state_provenance.get("full_rpt_protocol_complete") is not True
            or state_provenance.get("next_m_cycle") != self._starting_rpt_cycle + 1
            or state_provenance.get("scope") != f"conditioned_rpt{self._starting_rpt_cycle}_tail"
        ):
            raise ValueError("CCCV start must be a completed conditioned two-mode RPT tail")
        cell_id = state_provenance.get("cell_id")
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("post-RPT provenance must identify a positive cell_id")
        seven_d = tuple(float(value) for value in getattr(candidate, "seven_d_log10_values", ()))
        if len(seven_d) != 7 or not np.isfinite(seven_d).all():
            raise ValueError("candidate must retain seven finite log10 degradation parameters")
        parameter_values = getattr(candidate, "parameter_values", None)
        if parameter_values is None:
            raise ValueError("candidate must carry complete fixed ParameterValues")
        if not callable(solver_factory):
            raise TypeError("solver_factory must return a registered PyBaMM solver")
        if not isinstance(var_pts, Mapping) or not var_pts:
            raise ValueError("var_pts must explicitly define the registered spatial mesh")
        for name, value in (
            ("amount_tolerance_mol", amount_tolerance_mol),
            ("volume_tolerance_m3", volume_tolerance_m3),
            ("ec_partial_molar_volume_m3_mol", ec_partial_molar_volume_m3_mol),
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a positive finite scalar")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be a positive finite scalar")
        lam = float(mechanical_lam_increment_mol)
        model_time = float(model_time_s)
        if not math.isfinite(lam) or lam < 0:
            raise ValueError("mechanical_lam_increment_mol must be finite and nonnegative")
        if not math.isfinite(model_time) or model_time < 0:
            raise ValueError("model_time_s must be finite and nonnegative")
        if forward_factory is not None and not callable(forward_factory):
            raise TypeError("forward_factory must be callable")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")
        if (anode_overhang_params is None) != (anode_overhang_state is None):
            raise ValueError("anode overhang parameters and state must be supplied together")
        if anode_overhang_params is not None:
            from cccv_simulation.anode_overhang import (
                AnodeOverhangParameters,
                AnodeOverhangState,
            )

            if not isinstance(anode_overhang_params, AnodeOverhangParameters):
                raise TypeError("anode_overhang_params must be AnodeOverhangParameters")
            if not isinstance(anode_overhang_state, AnodeOverhangState):
                raise TypeError("anode_overhang_state must be AnodeOverhangState")
            anode_overhang_state.validate(anode_overhang_params)
        self.candidate = candidate
        self.parameter_values = parameter_values
        self.log10_7d_parameters = seven_d
        self.cell_id = cell_id
        self.protocol_history = protocol_history
        self.counterfactual_protocol_code = counterfactual_protocol_code
        self._research_full_nominal_rpt_tail = research_full_nominal_rpt_tail
        self.boundary = boundary
        self._pending_handoff = pending_handoff
        self.mechanical_lam_increment_mol = lam
        self._model_time_s = model_time
        self._state = state
        self._state_provenance = dict(state_provenance)
        self.anode_overhang_params = anode_overhang_params
        self.anode_overhang_state = anode_overhang_state
        self.solver_factory = solver_factory
        self.var_pts = dict(var_pts)
        self.amount_tolerance_mol = float(amount_tolerance_mol)
        self.volume_tolerance_m3 = float(volume_tolerance_m3)
        self.ec_partial_molar_volume_m3_mol = float(ec_partial_molar_volume_m3_mol)
        self.max_step_duration = max_step_duration
        self.forward_factory = forward_factory
        self.progress_callback = progress_callback
        self.equation_diagnostic = equation_diagnostic
        self.reuse_step_runtime = reuse_step_runtime
        self.reuse_audit_model = reuse_audit_model
        if reuse_step_runtime or reuse_audit_model:
            from cccv_simulation.step_runtime_cache import StepRuntimeCache

            self._step_runtime_cache = StepRuntimeCache()
        else:
            self._step_runtime_cache = None
        self.seven_d_source = dict(seven_d_source or {})
        self._counterfactual_action_history: list[Any] = list(
            state_provenance.get("counterfactual_action_history", ())
        ) if is_counterfactual_state else []
        self._counterfactual_planned_actions: list[Any] = []
        self.sei_reference_thickness_m = float(
            parameter_values["Initial SEI thickness [m]"]
        )
        if not math.isfinite(self.sei_reference_thickness_m) or self.sei_reference_thickness_m <= 0:
            raise ValueError("candidate must preserve a positive L_SEI,ref")
        self._trajectory: list[dict[str, Any]] = []
        self._terminal = False
        self.post_rpt_state: PostRPTPreparedState | None = None
        self.provenance_validation: Mapping[str, Any] | None = None

    @classmethod
    def from_post_rpt_state(
        cls,
        prepared_state: PostRPTPreparedState,
        *,
        protocol_history: str,
        candidate: Any | None = None,
        forward_factory: Callable[..., Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        seven_d_source: Mapping[str, Any] | None = None,
        counterfactual_protocol_code: Literal["M", "D", "H"] | None = None,
        reuse_step_runtime: bool = False,
        reuse_audit_model: bool = False,
    ) -> "JouleMj1CCCVEngine":
        if not isinstance(prepared_state, PostRPTPreparedState):
            raise TypeError("prepared_state must be a PostRPTPreparedState")
        if prepared_state.status != "completed":
            raise ValueError("post-RPT preparation did not complete")
        candidate = candidate or prepared_state.candidate
        if candidate is None:
            raise ValueError("post-RPT preparation has no fixed candidate")
        state = (
            prepared_state.candidate_engine_state
            if prepared_state.candidate_engine_state is not None
            else prepared_state.native_state
        )
        if prepared_state.mechanical_lam_increment_mol is None or prepared_state.model_time_s is None:
            raise ValueError("post-RPT preparation is missing mechanical LAM or cumulative time")
        engine = cls(
            candidate=candidate,
            state=state,
            boundary=prepared_state.boundary,
            pending_handoff=prepared_state.pending_handoff,
            mechanical_lam_increment_mol=prepared_state.mechanical_lam_increment_mol,
            model_time_s=prepared_state.model_time_s,
            state_provenance=prepared_state.state_provenance,
            protocol_history=protocol_history,
            solver_factory=prepared_state.engine_kwargs["solver_factory"],
            var_pts=prepared_state.engine_kwargs["var_pts"],
            amount_tolerance_mol=prepared_state.engine_kwargs["amount_tolerance_mol"],
            volume_tolerance_m3=prepared_state.engine_kwargs["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=prepared_state.engine_kwargs[
                "ec_partial_molar_volume_m3_mol"
            ],
            max_step_duration=prepared_state.engine_kwargs.get("max_step_duration", "48 hours"),
            forward_factory=forward_factory,
            progress_callback=progress_callback,
            equation_diagnostic=prepared_state.equation_diagnostic,
            seven_d_source=seven_d_source,
            counterfactual_protocol_code=counterfactual_protocol_code,
            reuse_step_runtime=reuse_step_runtime,
            reuse_audit_model=reuse_audit_model,
            anode_overhang_params=prepared_state.engine_kwargs.get("anode_overhang_params"),
            anode_overhang_state=prepared_state.engine_kwargs.get("anode_overhang_state"),
        )
        engine._baseline_0p1c_discharge_capacity_ah = (
            prepared_state.baseline_0p1c_discharge_capacity_ah
        )
        engine.post_rpt_state = prepared_state
        return engine

    @classmethod
    def from_nominal_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        cell_id: int,
        rpt_cycle: int,
        protocol_history: str,
        target_builder: Callable[[Any, Any], Any],
        source_evidence: Mapping[str, Any] | None = None,
        forward_factory: Callable[..., Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        seven_d_source: Mapping[str, Any] | None = None,
        counterfactual_protocol_code: Literal["M", "D", "H"] | None = None,
        reuse_step_runtime: bool = False,
        reuse_audit_model: bool = False,
    ) -> "JouleMj1CCCVEngine":
        """Validate the checkpoint before unpickling or projecting its state."""
        from cccv_simulation.endpoint_state import (
            NativeEndpointContext,
            load_endpoint_checkpoint,
        )

        if counterfactual_protocol_code is not None and counterfactual_protocol_code not in (
            "M", "D", "H"
        ):
            raise ValueError("counterfactual_protocol_code must be None, 'M', 'D', or 'H'")
        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metadata, Mapping):
            raise ValueError("endpoint checkpoint metadata must be a JSON object")
        validation = validate_nominal_cccv_checkpoint_provenance(
            metadata,
            cell_id=cell_id,
            rpt_cycle=rpt_cycle,
            protocol_history=protocol_history,
            checkpoint_path=path,
            source_evidence=source_evidence,
        )
        checkpoint = load_endpoint_checkpoint(path)
        context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
        if not callable(target_builder):
            raise TypeError("target_builder must be callable")
        target = target_builder(checkpoint, context)
        required = (
            "request", "forward", "accessible_fraction", "reference", "rpt_run_kwargs", "engine_kwargs"
        )
        missing = [name for name in required if not hasattr(target, name)]
        if missing:
            raise TypeError(f"target_builder result is missing endpoint fields: {missing}")
        if validation.get("scope") == "conditioned_rpt100_tail":
            reference_capacity = target.rpt_run_kwargs.get("m1_reference_capacity_ah")
            if isinstance(reference_capacity, bool) or not isinstance(reference_capacity, Real):
                raise ValueError("conditioned RPT100 tail requires a finite measured M1 capacity")
            q_obs = float(reference_capacity)
            if not math.isfinite(q_obs) or q_obs <= 0.0:
                raise ValueError("conditioned RPT100 tail requires a finite positive measured M1 capacity")
            residual = float(validation["rpt100_capacity_bisection_residual_ah"])
            q_sim = q_obs + residual
            if not math.isfinite(q_sim):
                raise ValueError("conditioned RPT100 tail M1 simulated capacity must be finite")
            m1_gate = {
                "m1_pass": abs(residual) < 0.005,
                "q_sim_ah": q_sim,
                "q_obs_ah": q_obs,
                "e0_ah": residual,
                "e0_mAh": residual * 1000.0,
                "rpt100_capacity_bisection_residual_ah": residual,
                "threshold_mAh": 5.0,
                "m1_source": "rpt100_capacity_bisection_residual_ah",
                "rpt100_start_mode": "p1_capacity_bisected_tail",
            }
            _validate_checkpoint_mechanical_identity(
                metadata,
                requested_spec=target.engine_kwargs.get("equation_diagnostic"),
            )
            prepared = PostRPTPreparedState(
                status="completed",
                corrected=None,
                rpt={
                    "status": "completed",
                    "accepted_batch_count": 20,
                    "completed_step_count": 74,
                    "full_rpt_protocol_complete": True,
                    "m1_gate": m1_gate,
                    "capacity_observation_record": {
                        "source": "rpt100_capacity_bisection_residual_ah",
                        "residual_ah": residual,
                    },
                    "continuation_state_provenance": dict(checkpoint.provenance),
                },
                native_state=checkpoint.native_solution,
                boundary=checkpoint.boundary,
                pending_handoff=checkpoint.pending_handoff,
                mechanical_lam_increment_mol=float(checkpoint.mechanical_lam_increment_mol),
                zero_anchor_discharge_capacity_ah=q_sim,
                baseline_0p1c_discharge_capacity_ah=q_sim,
                model_time_s=float(checkpoint.model_time_s),
                state_provenance=dict(checkpoint.provenance),
                observation_qv=getattr(target.request, "observation_qv", None),
                candidate=getattr(target, "candidate", None) or target.engine_kwargs.get("candidate"),
                engine_kwargs=dict(target.engine_kwargs),
                equation_diagnostic=target.engine_kwargs.get("equation_diagnostic"),
                engine_diagnostic_kwargs=(
                    {"equation_diagnostic": target.engine_kwargs["equation_diagnostic"]}
                    if target.engine_kwargs.get("equation_diagnostic") is not None else {}
                ),
                initialization_semantics={
                    "mode": "p1_capacity_bisected_tail",
                    "conditioned_prefix_not_simulated": True,
                    "rpt_replayed": False,
                    "eleven_d_reprojected": False,
                },
            )
            engine = cls.from_post_rpt_state(
                prepared,
                protocol_history=protocol_history,
                progress_callback=target.rpt_run_kwargs.get("publish_progress"),
                seven_d_source=seven_d_source,
                counterfactual_protocol_code=counterfactual_protocol_code,
                reuse_step_runtime=reuse_step_runtime,
                reuse_audit_model=reuse_audit_model,
            )
            checkpoint_overhang = getattr(checkpoint, "anode_overhang", None)
            if checkpoint_overhang is not None:
                if engine.anode_overhang_params is None:
                    raise ValueError("checkpoint contains overhang state; target parameters are required")
                checkpoint_overhang.validate(engine.anode_overhang_params)
                engine.anode_overhang_state = checkpoint_overhang
            elif engine.anode_overhang_params is not None:
                raise ValueError("target overhang parameters require checkpoint overhang state")
            engine.provenance_validation = validation
            engine.checkpoint_path = path
            return engine
        prepared = prepare_post_rpt_state(
            target.request,
            forward=target.forward,
            accessible_fraction=target.accessible_fraction,
            reference=target.reference,
            rpt_run_kwargs=target.rpt_run_kwargs,
            engine_kwargs=target.engine_kwargs,
        )
        _validate_checkpoint_mechanical_identity(
            metadata,
            requested_spec=prepared.equation_diagnostic,
        )
        engine = cls.from_post_rpt_state(
            prepared,
            protocol_history=protocol_history,
            candidate=prepared.candidate or getattr(target, "candidate", None),
            forward_factory=forward_factory,
            progress_callback=progress_callback,
            seven_d_source=seven_d_source,
            counterfactual_protocol_code=counterfactual_protocol_code,
            reuse_step_runtime=reuse_step_runtime,
            reuse_audit_model=reuse_audit_model,
        )
        checkpoint_overhang = getattr(checkpoint, "anode_overhang", None)
        if checkpoint_overhang is not None:
            if engine.anode_overhang_params is None:
                raise ValueError("checkpoint contains overhang state; target parameters are required")
            checkpoint_overhang.validate(engine.anode_overhang_params)
            engine.anode_overhang_state = checkpoint_overhang
        elif engine.anode_overhang_params is not None:
            raise ValueError("target overhang parameters require checkpoint overhang state")
        engine.provenance_validation = validation
        engine.post_rpt_state = prepared
        engine.checkpoint_path = path
        return engine

    @classmethod
    def from_counterfactual_checkpoint(
        cls, checkpoint_path: str | Path, *, candidate: Any, protocol_history: str,
        solver_factory: Callable[[], Any], var_pts: Mapping[str, int],
        amount_tolerance_mol: float, volume_tolerance_m3: float,
        ec_partial_molar_volume_m3_mol: float, expected_action_history: Sequence[Any] | None = None,
        max_step_duration: str | float = "48 hours", forward_factory=None,
        progress_callback=None, equation_diagnostic=None,
        reuse_step_runtime: bool = False, reuse_audit_model: bool = False,
        anode_overhang_params: Any | None = None,
    ) -> "JouleMj1CCCVEngine":
        """Restore an explicitly simulated native checkpoint without 11D remapping."""
        from cccv_simulation.endpoint_state import load_endpoint_checkpoint

        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metadata, Mapping):
            raise ValueError("counterfactual checkpoint metadata must be a JSON object")
        validation = validate_counterfactual_cccv_checkpoint_provenance(
            metadata, cell_id=metadata.get("cell_id"), rpt_cycle=metadata.get("rpt_cycle"),
            expected_action_history=expected_action_history,
        )
        checkpoint = load_endpoint_checkpoint(path)
        if tuple(checkpoint.seven_d_log10_values) != tuple(candidate.seven_d_log10_values):
            raise ValueError("checkpoint and frozen candidate 7D parameters differ")
        if checkpoint.anode_overhang is not None and anode_overhang_params is None:
            raise ValueError("checkpoint contains overhang state; matching parameters are required")
        if checkpoint.anode_overhang is None and anode_overhang_params is not None:
            raise ValueError("overhang parameters require a checkpoint overhang state")
        engine = cls(
            candidate=candidate, state=checkpoint.native_solution, boundary=checkpoint.boundary,
            pending_handoff=checkpoint.pending_handoff,
            mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
            model_time_s=checkpoint.model_time_s, state_provenance=dict(checkpoint.provenance),
            protocol_history=protocol_history, solver_factory=solver_factory, var_pts=var_pts,
            amount_tolerance_mol=amount_tolerance_mol, volume_tolerance_m3=volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            max_step_duration=max_step_duration, forward_factory=forward_factory,
            progress_callback=progress_callback, equation_diagnostic=equation_diagnostic,
            reuse_step_runtime=reuse_step_runtime,
            reuse_audit_model=reuse_audit_model,
            anode_overhang_params=anode_overhang_params,
            anode_overhang_state=checkpoint.anode_overhang,
        )
        engine.sei_reference_thickness_m = checkpoint.sei_reference_thickness_m
        engine.provenance_validation = validation
        engine.checkpoint_path = path
        return engine

    @property
    def state(self) -> Any:
        return self._state

    @property
    def state_provenance(self) -> Mapping[str, Any]:
        return deepcopy(self._state_provenance)

    @property
    def model_time_s(self) -> float:
        return float(self._model_time_s)

    @property
    def last_accepted_cycle(self) -> int:
        return int(self._state_provenance.get("completed_cycle", self._starting_rpt_cycle))

    def fork(self) -> "JouleMj1CCCVEngine":
        branch = copy(self)
        if self.reuse_step_runtime or self.reuse_audit_model:
            from cccv_simulation.step_runtime_cache import StepRuntimeCache

            branch._step_runtime_cache = StepRuntimeCache()
        else:
            branch._step_runtime_cache = None
        branch._state_provenance = deepcopy(self._state_provenance)
        branch._trajectory = deepcopy(self._trajectory)
        branch.seven_d_source = dict(self.seven_d_source)
        branch._counterfactual_action_history = deepcopy(self._counterfactual_action_history)
        branch._counterfactual_planned_actions = deepcopy(self._counterfactual_planned_actions)
        return branch

    def fork_counterfactual(
        self, *, protocol_code: Literal["M", "D", "H"] | None = None,
        action_sequence: Sequence[str] | None = None,
    ) -> "JouleMj1CCCVEngine":
        if (protocol_code is None) == (action_sequence is None):
            raise ValueError("provide exactly one of protocol_code or action_sequence")
        actions = [protocol_code] if protocol_code is not None else list(action_sequence or ())
        if not actions or any(code not in ("M", "D", "H") for code in actions):
            raise ValueError("counterfactual actions must be a nonempty M/D/H sequence")
        return self._fork_counterfactual_plan(actions)

    def fork_continuous_actions(
        self, action_sequence: Sequence[Any],
    ) -> "JouleMj1CCCVEngine":
        from cccv_simulation.rpt_protocol import ContinuousCCCVAction

        actions = list(action_sequence)
        if not actions or any(not isinstance(action, ContinuousCCCVAction) for action in actions):
            raise ValueError("continuous action sequence must be nonempty and contain only C1/V1 actions")
        return self._fork_counterfactual_plan([action.to_record() for action in actions])

    def _fork_counterfactual_plan(self, actions: Sequence[Any]) -> "JouleMj1CCCVEngine":
        try:
            branch = deepcopy(self)
        except Exception:
            branch = copy(self)
            try:
                branch._state = deepcopy(self._state)
            except Exception as exc:
                raise ValueError("native solution cannot be isolated for a counterfactual fork") from exc
            branch._state_provenance = deepcopy(dict(self._state_provenance))
            branch._trajectory = deepcopy(self._trajectory)
            branch.boundary = deepcopy(self.boundary)
            branch._pending_handoff = deepcopy(self._pending_handoff)
            branch.seven_d_source = deepcopy(self.seven_d_source)
            branch.parameter_values = deepcopy(self.parameter_values)
            branch.candidate = deepcopy(self.candidate)
        branch._trajectory = deepcopy(self._trajectory)
        branch._state_provenance = deepcopy(dict(self._state_provenance))
        branch.seven_d_source = deepcopy(self.seven_d_source)
        branch.counterfactual_protocol_code = None
        branch._counterfactual_action_history = deepcopy(self._counterfactual_action_history)
        branch._counterfactual_planned_actions = list(actions)
        if self.reuse_step_runtime or self.reuse_audit_model:
            from cccv_simulation.step_runtime_cache import StepRuntimeCache

            branch._step_runtime_cache = StepRuntimeCache()
        else:
            branch._step_runtime_cache = None
        branch.anode_overhang_state = self.anode_overhang_state
        branch.anode_overhang_params = self.anode_overhang_params
        branch._terminal = False
        return branch

    def _snapshot(self) -> ProbeSnapshot:
        return ProbeSnapshot(
            state=self._state,
            model_time_s=self._model_time_s,
            boundary=self.boundary,
            handoff=self._pending_handoff,
            mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
            provenance=dict(self._state_provenance),
            anode_overhang_state=getattr(self, "anode_overhang_state", None),
            anode_overhang_params=getattr(self, "anode_overhang_params", None),
        )

    def _make_forward(self) -> Any:
        kwargs = dict(
            full_parameter_values=self.parameter_values,
            log10_7d_parameters=self.log10_7d_parameters,
            solver=self.solver_factory(),
            handoff=self._pending_handoff,
            amount_tolerance_mol=self.amount_tolerance_mol,
            volume_tolerance_m3=self.volume_tolerance_m3,
            max_step_duration=self.max_step_duration,
            var_pts=self.var_pts,
            progress_callback=self.progress_callback,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10,
            negative_jtot_atol_allow_cv=True,
            reuse_step_runtime=self.reuse_step_runtime,
            reuse_audit_model=self.reuse_audit_model,
            step_runtime_cache=self._step_runtime_cache,
        )
        if self.equation_diagnostic is not None:
            kwargs["equation_diagnostic"] = self.equation_diagnostic
        allow_extended_prior = bool(
            getattr(self.equation_diagnostic, "allow_outside_registered_7d_prior", False)
        )
        if allow_extended_prior:
            from identification_7d.prior import outside_registered_7d_prior_diagnostic

            with outside_registered_7d_prior_diagnostic():
                if self.forward_factory is not None:
                    return self.forward_factory(**kwargs)
                return JouleMj1WettedDomainForward(**kwargs)
        if self.forward_factory is not None:
            return self.forward_factory(**kwargs)
        return JouleMj1WettedDomainForward(**kwargs)

    def _cycle_code(self, cycle_number: int, explicit_protocol_code: str | None = None) -> str:
        if isinstance(cycle_number, bool) or not isinstance(cycle_number, int):
            raise ValueError("cycle_number must be an integer")
        if explicit_protocol_code is not None and explicit_protocol_code not in ("M", "D", "H"):
            raise ValueError("explicit counterfactual protocol code must be M, D, or H")
        if self.counterfactual_protocol_code is not None:
            if explicit_protocol_code is not None and explicit_protocol_code != self.counterfactual_protocol_code:
                raise ValueError(
                    "explicit protocol_code conflicts with counterfactual_protocol_code"
                )
            return self.counterfactual_protocol_code
        if explicit_protocol_code is not None:
            return explicit_protocol_code
        block = cell_stage_list(
            self.protocol_history,
            self.cell_id,
            start_cycle=cycle_number,
            end_cycle=cycle_number,
        )
        if len(block) != 1:
            raise ValueError(f"cycle {cycle_number} is outside the registered nominal M/D/H stages")
        return str(block[0]["protocol_code"])

    def run_cycle(
        self, cycle_number: int, *, explicit_protocol_code: str | None = None,
        explicit_action: Any | None = None,
    ) -> dict[str, Any]:
        from cccv_simulation.rpt_protocol import ContinuousCCCVAction

        if self._terminal:
            raise RuntimeError("cannot continue a CCCV engine after terminal RPT")
        if cycle_number != self.last_accepted_cycle + 1:
            raise ValueError(
                f"cycle {cycle_number} must immediately follow accepted cycle {self.last_accepted_cycle}"
            )
        if explicit_action is not None and not isinstance(explicit_action, ContinuousCCCVAction):
            raise TypeError("explicit_action must be a ContinuousCCCVAction")
        if explicit_action is not None and explicit_protocol_code is not None:
            raise ValueError("provide a nominal code or a continuous action, not both")
        if explicit_action is not None and self.counterfactual_protocol_code is not None:
            raise ValueError("continuous action conflicts with fixed counterfactual_protocol_code")
        branch_is_counterfactual = self._is_counterfactual_branch()
        if (branch_is_counterfactual and explicit_protocol_code is None
                and explicit_action is None and self.counterfactual_protocol_code is None):
            raise ValueError(
                "counterfactual branch requires an explicit protocol_code or C1/V1 action"
            )
        code = "CONTINUOUS" if explicit_action is not None else self._cycle_code(
            cycle_number, explicit_protocol_code
        )
        is_counterfactual = bool(
            branch_is_counterfactual
            or self.counterfactual_protocol_code is not None
            or explicit_protocol_code is not None
            or explicit_action is not None
        )
        nominal_history_matched = False if is_counterfactual else True
        snapshot = self._snapshot()
        started = time.perf_counter()
        record: dict[str, Any] = {
            "cycle_number": cycle_number,
            "protocol_code": code,
            "protocol_history": self.protocol_history if not is_counterfactual else None,
            "protocol_mode": "counterfactual_cccv" if is_counterfactual else "nominal_cccv",
            "is_counterfactual": is_counterfactual,
            "nominal_history_matched": nominal_history_matched,
            "status": "running",
            "accepted_for_continuation": False,
            "last_accepted_cycle_before": self.last_accepted_cycle,
        }
        if explicit_action is not None:
            record["continuous_action"] = explicit_action.to_record()
        try:
            runner = self._make_forward()
            coupled_kwargs = dict(
                cycle_number=cycle_number,
                starting_solution=self._state,
                starting_state_provenance=dict(self._state_provenance),
                boundary=self.boundary,
                mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
                protocol_code=code,
                cell_id=self.cell_id,
                history_code=self.protocol_history,
            )
            if explicit_action is not None:
                coupled_kwargs["continuous_action"] = explicit_action
            if self.anode_overhang_params is not None:
                coupled_kwargs["anode_overhang_params"] = self.anode_overhang_params
                coupled_kwargs["anode_overhang_state"] = self.anode_overhang_state
            if is_counterfactual and isinstance(runner, JouleMj1WettedDomainForward):
                coupled_kwargs["allow_counterfactual_transition"] = True
            coupled = runner.run_coupled_m_cycle(**coupled_kwargs)
            next_anode_overhang_state = coupled.pop("_anode_overhang_state", None)
            record.update(_jsonable(coupled))
            record["protocol_code"] = code
            forward = coupled.get("forward")
            if (
                coupled.get("status") != "completed"
                or coupled.get("accepted_for_continuation") is not True
                or not isinstance(forward, Mapping)
            ):
                forward_map = forward if isinstance(forward, Mapping) else {}
                record["status"] = coupled.get("status", "cycle_rejected")
                for diag_key in (
                    "failure_message",
                    "failure_traceback",
                    "solver_error_event",
                    "failure_step_diagnostic",
                ):
                    diag_val = coupled.get(diag_key)
                    if diag_val is None:
                        diag_val = forward_map.get(diag_key)
                    if diag_val is not None:
                        record[diag_key] = _jsonable(diag_val)
                record.setdefault("failure_traceback", coupled.get("failure_traceback"))
                record["last_accepted_cycle"] = self.last_accepted_cycle
                return record
            step_results = forward.get("step_results")
            if (
                forward.get("status") != "completed"
                or forward.get("all_named_events_completed") is not True
                or not isinstance(step_results, list)
                or len(step_results) != len(_CYCLE_PHASES)
                or tuple(step.get("phase") for step in step_results) != _CYCLE_PHASES
                or any(step.get("event_completed") is not True for step in step_results)
            ):
                record.update(
                    status="cycle_named_event_rejected",
                    accepted_for_continuation=False,
                    failure_message="cycle must complete all six registered nominal events",
                    last_accepted_cycle=self.last_accepted_cycle,
                )
                return record
            native_state = forward.get("continuation_solution")
            if native_state is None:
                record.update(
                    status="cycle_missing_native_state",
                    accepted_for_continuation=False,
                    failure_message="accepted nominal cycle has no native continuation Solution",
                    last_accepted_cycle=self.last_accepted_cycle,
                )
                return record
            telemetry_requested = bool(
                getattr(self.equation_diagnostic, "enable_stress_lam_telemetry", False)
            )
            if telemetry_requested:
                try:
                    from cccv_simulation.equation_diagnostic import summarize_stress_lam_cycle

                    record["stress_lam_telemetry"] = summarize_stress_lam_cycle(
                        native_state, runner.parameter_values
                    )
                except Exception as exc:
                    record["stress_lam_telemetry"] = {
                        "status": "unavailable",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
            boundary_update = coupled.get("boundary_update")
            if isinstance(boundary_update, Mapping):
                if boundary_update.get("accepted") is not True:
                    raise ValueError("cycle boundary update is not accepted")
            elif not getattr(boundary_update, "accepted", False):
                raise ValueError("cycle boundary update is not accepted")
            rebuild_record = dict(coupled)
            if is_dataclass(boundary_update):
                rebuild_record["boundary_update"] = asdict(boundary_update)
            next_boundary, next_handoff = rebuild_boundary_and_handoff(rebuild_record)
            durations = [
                float(step["end_time_s"]) - float(step["start_time_s"])
                for step in step_results
            ]
            if any(not math.isfinite(value) or value < 0 for value in durations):
                raise ValueError("cycle step times must be finite and nonnegative")
            elapsed_model_s = float(sum(durations))
            if not math.isfinite(elapsed_model_s):
                raise ValueError("cycle model elapsed time must be finite")
            provenance = dict(forward["continuation_state_provenance"])
            provenance["upstream_protocol_mode"] = (
                "counterfactual_cccv" if is_counterfactual else "nominal_cccv"
            )
            provenance["incoming_protocol_code"] = code
            provenance["protocol_history"] = (
                None if explicit_protocol_code is not None or explicit_action is not None
                else self.protocol_history
            )
            if explicit_action is not None:
                provenance["continuous_action"] = explicit_action.to_record()
            provenance["is_counterfactual"] = is_counterfactual
            provenance["nominal_history_matched"] = nominal_history_matched
            if is_counterfactual:
                provenance.update(protocol_mode="counterfactual_cccv", is_counterfactual=True,
                    checkpoint_origin="counterfactual_simulated", nominal_history_matched=False,
                    upstream_protocol_mode="counterfactual_cccv")
            if provenance.get("completed_cycle") != cycle_number or provenance.get("protocol_code") != code:
                raise ValueError("cycle continuation provenance differs from nominal identity")
            forward_record = dict(forward)
            forward_record["continuation_state_provenance"] = provenance
            if self._state is not snapshot.state or self._model_time_s != snapshot.model_time_s:
                raise RuntimeError("forward modified the engine source state before cycle acceptance")
            self._state = native_state
            self._state_provenance = provenance
            self.boundary = next_boundary
            self._pending_handoff = next_handoff
            self.mechanical_lam_increment_mol = float(
                coupled["mechanical_lam_increment_mol"]
            )
            if self.anode_overhang_params is not None:
                if next_anode_overhang_state is None:
                    raise ValueError("accepted cycle did not return its overhang state")
                self.anode_overhang_state = next_anode_overhang_state
            self._model_time_s = snapshot.model_time_s + elapsed_model_s
            record.update(
                status="completed",
                accepted_for_continuation=True,
                completed_model_time_s=elapsed_model_s,
                model_time_s=self._model_time_s,
                last_accepted_cycle=cycle_number,
                whole_cell_lithium_balance_residual_mol=float(
                    coupled["whole_cell_lithium_balance_residual_mol"]
                ),
            )
            record["forward"] = _compact_forward(forward_record)
            self._trajectory.append(record)
            if is_counterfactual:
                self._counterfactual_action_history.append(
                    explicit_action.to_record() if explicit_action is not None else code
                )
            return record
        except Exception as exc:
            record.update(
                status="cycle_execution_error",
                accepted_for_continuation=False,
                failure_message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
                last_accepted_cycle=self.last_accepted_cycle,
            )
            return record
        finally:
            record["wall_time_s"] = time.perf_counter() - started
            if record.get("status") != "completed":
                # Failed attempts never advance any accepted state or ledger.
                self._state = snapshot.state
                self._state_provenance = dict(snapshot.provenance)
                self.boundary = snapshot.boundary
                self._pending_handoff = snapshot.handoff
                self.mechanical_lam_increment_mol = snapshot.mechanical_lam_increment_mol
                self.anode_overhang_state = snapshot.anode_overhang_state
                self.anode_overhang_params = snapshot.anode_overhang_params
                self._model_time_s = snapshot.model_time_s

    def probe_capacity(self, *, cycle_index: int, probe_rate_c: float = 0.1) -> dict[str, Any]:
        """Measure a non-mutating full 0.1C charge/discharge on a fork."""
        if probe_rate_c != 0.1:
            raise ValueError("the registered first version supports only a 0.1C capacity probe")
        main_before = self._snapshot()
        branch = self.fork()
        branch_before = branch._snapshot()
        modes = __import__("cccv_simulation.rpt_protocol", fromlist=["rpt_mode_list"]).rpt_mode_list()
        mode = next(item for item in modes if float(item["charge_c_rate"]) == 0.1)
        specs = []
        for group in ("full_charge_steps", "full_discharge_steps"):
            specs.extend(dict(step) for step in mode[group])
        for step in specs:
            step["termination_kind"] = "event"
        started = time.perf_counter()
        record: dict[str, Any] = {
            "cycle_index": int(cycle_index),
            "rpt_cycle": self._starting_rpt_cycle,
            "measurement_protocol": (
                "0.1C CC to 4.2V, CV to 0.175A; 0.1C CC to 2.5V, CV to 0.175A"
            ),
            "protocol_tag": "nominal_cccv_0p1c_capacity_probe",
            "status": "probe_failed",
            "fork_independent": True,
        }
        try:
            runner = branch._make_forward()
            completion = {
                "cell_id": self.cell_id,
                "completed_cycle": self.last_accepted_cycle,
                "completed_event": f"cccv_capacity_probe_{cycle_index}_complete",
                "protocol_code": self._state_provenance.get("protocol_code"),
                "state_kind": "pybamm_solution",
                "source": "joule_mj1_cccv_engine.probe_capacity",
            }
            forward = runner._run(
                key=f"cccv_capacity_probe_{cycle_index}",
                phase="capacity_probe",
                cycle_number=self.last_accepted_cycle,
                protocol_code=str(self._state_provenance.get("protocol_code", "")),
                specs=specs,
                starting_solution=branch._state,
                starting_state_provenance=dict(branch._state_provenance),
                completion_provenance=completion,
            )
            if forward.get("status") != "completed" or not forward.get("all_named_events_completed"):
                record.update(
                    status=forward.get("status", "probe_failed"),
                    failure_message=forward.get("failure_message"),
                    failure_traceback=forward.get("failure_traceback"),
                    forward=_jsonable(forward),
                )
                return record
            steps = forward.get("step_results") or []
            qv = compute_0p1c_qv_summary(steps[2:])
            record.update(
                status=qv.get("status"),
                qv_summary=_jsonable(qv),
                capacity_ah=qv.get("model_capacity_ah"),
                failure_message=qv.get("error"),
                forward=_jsonable(forward),
            )
            return record
        except Exception as exc:
            record.update(
                failure_message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
            )
            return record
        finally:
            main_after = self._snapshot()
            record["main_state_isolated"] = (
                main_after.state is main_before.state
                and main_after.boundary is main_before.boundary
                and main_after.handoff is main_before.handoff
                and main_after.model_time_s == main_before.model_time_s
                and main_after.mechanical_lam_increment_mol
                == main_before.mechanical_lam_increment_mol
                and dict(main_after.provenance) == dict(main_before.provenance)
            )
            record["branch_state_isolated"] = (
                branch._state is branch_before.state
                and branch.boundary is branch_before.boundary
                and branch._pending_handoff is branch_before.handoff
                and branch._model_time_s == branch_before.model_time_s
                and branch.mechanical_lam_increment_mol
                == branch_before.mechanical_lam_increment_mol
            )
            record["wall_time_s"] = time.perf_counter() - started

    def run_cycles(
        self,
        *,
        max_cycles: int,
        end_rpt_cycle: int,
        probe_every: int = 1,
        probe_at_start: bool = True,
        run_terminal_rpt: bool = False,
        full_two_mode_rpt: bool = False,
        rpt_reference: Mapping[str, Any] | None = None,
        rpt_method_contract: Mapping[str, Any] | None = None,
        end_observation_qv: Any | None = None,
        checkpoint_dir: str | Path | None = None,
        cycle_parameter_updater: Callable[
            ["JouleMj1CCCVEngine", int, Mapping[str, Any], Sequence[Mapping[str, Any]]], Any
        ] | None = None,
    ) -> dict[str, Any]:
        self._validate_terminal_export_options(
            run_terminal_rpt=run_terminal_rpt,
            full_two_mode_rpt=full_two_mode_rpt,
            checkpoint_dir=checkpoint_dir,
        )
        if self.counterfactual_protocol_code is None and self._is_counterfactual_branch():
            raise ValueError(
                "run_cycles cannot execute action-sequence counterfactual forks; "
                "use run_counterfactual_interval with explicit actions"
            )
        if isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 1:
            raise ValueError("max_cycles must be a positive integer")
        if isinstance(probe_every, bool) or not isinstance(probe_every, int) or probe_every <= 0:
            raise ValueError("probe_every must be a positive integer")
        if cycle_parameter_updater is not None and not callable(cycle_parameter_updater):
            raise TypeError("cycle_parameter_updater must be callable or None")
        available = end_rpt_cycle - self._starting_rpt_cycle
        if end_rpt_cycle not in (200, 300, 400, 500) or available != 100:
            raise ValueError(
                "CCCV interval requires adjacent 100-cycle RPT milestones "
                "(end_rpt_cycle == start_rpt_cycle + 100)"
            )
        cycles_to_run = min(max_cycles, available)
        if full_two_mode_rpt and (not run_terminal_rpt or cycles_to_run != available):
            raise ValueError("complete two-mode terminal RPT requires reaching end_rpt_cycle")
        if run_terminal_rpt and cycles_to_run != available:
            raise ValueError("terminal RPT may run only after reaching end_rpt_cycle")
        started = time.perf_counter()
        initial_state = self._snapshot()
        probes: list[dict[str, Any]] = []
        if probe_at_start:
            probes.append(self.probe_capacity(cycle_index=0))
            probes[-1]["absolute_cycle"] = self._starting_rpt_cycle
        cycle_records = []
        cycle_parameter_updater_failure: dict[str, Any] | None = None
        next_cycle = self._starting_rpt_cycle + 1
        for offset in range(1, cycles_to_run + 1):
            cycle = next_cycle + offset - 1
            record = self.run_cycle(cycle)
            record["cycle_index"] = offset
            cycle_records.append(record)
            if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
                break
            probe = None
            if cycle_parameter_updater is not None or offset % probe_every == 0 or offset == cycles_to_run:
                probe = self.probe_capacity(cycle_index=offset)
                probe["absolute_cycle"] = cycle
                probes.append(probe)
            if cycle_parameter_updater is not None:
                if not isinstance(probe, Mapping):
                    raise RuntimeError("cycle parameter updater requires a recorded isolated M2 probe")
                before = self._snapshot()
                seven_d_before = tuple(self.log10_7d_parameters)
                candidate_before = self.candidate
                parameter_values_before = self.parameter_values
                sei_reference_before = self.sei_reference_thickness_m
                try:
                    update_record = cycle_parameter_updater(self, offset, probe, tuple(probes))
                except Exception as exc:
                    self._state = before.state
                    self._state_provenance = dict(before.provenance)
                    self.boundary = before.boundary
                    self._pending_handoff = before.handoff
                    self._model_time_s = before.model_time_s
                    self.mechanical_lam_increment_mol = before.mechanical_lam_increment_mol
                    self.candidate = candidate_before
                    self.parameter_values = parameter_values_before
                    self.sei_reference_thickness_m = sei_reference_before
                    self.log10_7d_parameters = seven_d_before
                    cycle_parameter_updater_failure = {
                        "cycle_index": offset,
                        "absolute_cycle": cycle,
                        "failure_message": f"{type(exc).__name__}: {exc}",
                        "failure_traceback": traceback.format_exc(),
                    }
                    record["cycle_parameter_update"] = {
                        "status": "failed",
                        **cycle_parameter_updater_failure,
                    }
                    break
                seven_d_after = tuple(float(value) for value in self.log10_7d_parameters)
                parameter_values_preserved = self.parameter_values is parameter_values_before
                if not parameter_values_preserved:
                    try:
                        from identification_7d.fixed_parameters import (
                            _DRAW_TO_PARAMETER,
                            _same_parameter_value,
                        )

                        before_keys = set(parameter_values_before.keys())
                        after_keys = set(self.parameter_values.keys())
                        eleven_d_keys = {
                            name for names in _DRAW_TO_PARAMETER.values() for name in names
                        }
                        parameter_values_preserved = eleven_d_keys.issubset(before_keys & after_keys) and all(
                            _same_parameter_value(parameter_values_before[name], self.parameter_values[name])
                            for name in eleven_d_keys
                        )
                        sei_key = "Initial SEI thickness [m]"
                        d_sei_key = "SEI lithium interstitial diffusivity [m2.s-1]"
                        parameter_values_preserved = parameter_values_preserved and (
                            sei_key in before_keys and sei_key in after_keys
                            and float(parameter_values_before[sei_key]) == float(self.parameter_values[sei_key])
                            and d_sei_key in after_keys
                            and math.isclose(
                                float(self.parameter_values[d_sei_key]),
                                10.0 ** seven_d_after[0],
                                rel_tol=1e-12,
                                abs_tol=0.0,
                            )
                        )
                    except Exception:
                        parameter_values_preserved = False
                preserved = (
                    self._state is before.state
                    and self.boundary is before.boundary
                    and self._pending_handoff is before.handoff
                    and self._model_time_s == before.model_time_s
                    and self.mechanical_lam_increment_mol == before.mechanical_lam_increment_mol
                    and dict(self._state_provenance) == dict(before.provenance)
                    and self.candidate is candidate_before
                    and parameter_values_preserved
                    and self.sei_reference_thickness_m == sei_reference_before
                    and len(seven_d_after) == 7
                    and seven_d_after[1:] == seven_d_before[1:]
                    and all(math.isfinite(value) for value in seven_d_after)
                )
                if not preserved:
                    self._state = before.state
                    self._state_provenance = dict(before.provenance)
                    self.boundary = before.boundary
                    self._pending_handoff = before.handoff
                    self._model_time_s = before.model_time_s
                    self.mechanical_lam_increment_mol = before.mechanical_lam_increment_mol
                    self.candidate = candidate_before
                    self.parameter_values = parameter_values_before
                    self.sei_reference_thickness_m = sei_reference_before
                    self.log10_7d_parameters = seven_d_before
                    cycle_parameter_updater_failure = {
                        "cycle_index": offset,
                        "absolute_cycle": cycle,
                        "failure_message": (
                            "cycle parameter updater must preserve native state, reservoir, handoff, "
                            "L_SEI,ref, time, 11D parameters, and the other six 7D coordinates"
                        ),
                    }
                    record["cycle_parameter_update"] = {
                        "status": "failed",
                        **cycle_parameter_updater_failure,
                    }
                    break
                record["cycle_parameter_update"] = _jsonable(update_record)
        probes.sort(key=lambda entry: int(entry["cycle_index"]))
        baseline = next((p.get("capacity_ah") for p in probes if p.get("cycle_index") == 0), None)
        for probe in probes:
            capacity = probe.get("capacity_ah")
            probe["capacity_loss_from_probe0_mah"] = (
                None if baseline is None or capacity is None else 1000.0 * (baseline - capacity)
            )
        rpt_result = None
        checkpoint_path_result = None
        if run_terminal_rpt and self.last_accepted_cycle == end_rpt_cycle:
            rpt_result, checkpoint_path_result = self.run_terminal_rpt(
                rpt_cycle=end_rpt_cycle,
                reference=rpt_reference,
                method_contract=rpt_method_contract,
                observation_qv=end_observation_qv,
                full_two_mode=full_two_mode_rpt,
                checkpoint_dir=checkpoint_dir,
            )
        metrics = self._aggregate_metrics(cycle_records)
        start_q = None
        start_obs = None
        start_err = None
        if self.post_rpt_state is not None:
            qv = dict(self.post_rpt_state.qv_diagnostic or {})
            start_q = qv.get("model_capacity_ah")
            observation_qv = self.post_rpt_state.observation_qv
            if observation_qv is not None:
                start_obs = float(np.asarray(observation_qv, dtype=np.float64)[-1, 0]) * _NOMINAL_CAPACITY_AH
                if start_q is not None:
                    start_err = (float(start_q) - start_obs) * 1000.0
        is_counterfactual = self._is_counterfactual_branch()
        status = (
            "completed"
            if len(cycle_records) == cycles_to_run
            and all(
                r.get("status") == "completed" and r.get("accepted_for_continuation") is True
                for r in cycle_records
            )
            else "cycle_failed"
        )
        if run_terminal_rpt and status == "completed" and rpt_result is not None:
            if rpt_result.get("status") != "completed":
                status = "terminal_rpt_failed"
        cycle0_probe = next((p for p in probes if p.get("cycle_index") == 0), None)
        end_probe = next((p for p in reversed(probes) if int(p.get("cycle_index", 0)) > 0), None)
        return {
            "status": status,
            "cell_id": self.cell_id,
            "protocol_history": self.protocol_history,
            "protocol_mode": (
                "counterfactual_cccv"
                if is_counterfactual
                else "nominal_cccv"
            ),
            "is_counterfactual": is_counterfactual,
            "counterfactual_protocol_code": self.counterfactual_protocol_code,
            "nominal_history_matched": not is_counterfactual,
            "equation_diagnostic": (
                None
                if self.equation_diagnostic is None
                else self.equation_diagnostic.as_record()
            ),
            "equation_diagnostic_has_physics_overrides": _has_non_readonly_equation_overrides(
                self.equation_diagnostic
            ),
            "stress_lam_telemetry_enabled": bool(
                getattr(self.equation_diagnostic, "enable_stress_lam_telemetry", False)
            ),
            "protocol_code_by_cycle": {
                str(record["cycle_number"]): record["protocol_code"] for record in cycle_records
            },
            "start_rpt_cycle": self._starting_rpt_cycle,
            "end_rpt_cycle": end_rpt_cycle,
            "requested_max_cycles": max_cycles,
            "attempted_cycles": len(cycle_records),
            "completed_cycles": sum(
                record.get("status") == "completed"
                and record.get("accepted_for_continuation") is True
                for record in cycle_records
            ),
            "last_accepted_cycle": self.last_accepted_cycle,
            "initial_model_time_s": initial_state.model_time_s,
            "model_time_s": self._model_time_s,
            "wall_time_s": time.perf_counter() - started,
            "cycle_records": cycle_records,
            **(
                {"cycle_parameter_updater_failure": cycle_parameter_updater_failure}
                if cycle_parameter_updater_failure is not None else {}
            ),
            "capacity_probes": probes,
            "q_reload_ah": start_q,
            "q_obs_start_ah": start_obs,
            "reload_error_mah": start_err,
            "q0_minus_qend_probe_mah": (
                None
                if cycle0_probe is None
                or end_probe is None
                or cycle0_probe.get("capacity_ah") is None
                or end_probe.get("capacity_ah") is None
                else 1000.0 * (float(cycle0_probe["capacity_ah"]) - float(end_probe["capacity_ah"]))
            ),
            "terminal_rpt": rpt_result,
            "terminal_checkpoint_path": checkpoint_path_result,
            **metrics,
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def _aggregate_metrics(self, cycle_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        li_residuals: list[float] = []
        ec_residuals: list[float] = []
        volume_residuals: list[float] = []
        total_ec_consumed = 0.0
        accepted_records: list[Mapping[str, Any]] = []
        for record in cycle_records:
            if (
                record.get("status") != "completed"
                or record.get("accepted_for_continuation") is not True
            ):
                continue
            accepted_records.append(record)
            if record.get("whole_cell_lithium_balance_residual_mol") is not None:
                li_residuals.append(float(record["whole_cell_lithium_balance_residual_mol"]))
            coupled = record
            boundary_update = coupled.get("boundary_update")
            if not isinstance(boundary_update, Mapping):
                continue
            diagnostics = boundary_update.get("diagnostics") or {}
            if isinstance(diagnostics, Mapping):
                value = diagnostics.get("physical_pore_volume_conservation_residual_m3")
                if value is not None:
                    volume_residuals.append(float(value))
            external_update = boundary_update.get("external_update") or {}
            external_diagnostics = (
                external_update.get("diagnostics", {})
                if isinstance(external_update, Mapping)
                else {}
            )
            if isinstance(external_diagnostics, Mapping):
                for name, target in (
                    ("reaction_lithium_balance_residual_mol", li_residuals),
                    ("reaction_ec_balance_residual_mol", ec_residuals),
                    ("post_reservoir_ec_candidate_residual_mol", ec_residuals),
                    ("post_reservoir_volume_candidate_residual_m3", volume_residuals),
                ):
                    if external_diagnostics.get(name) is not None:
                        target.append(float(external_diagnostics[name]))
                external_batch = boundary_update.get("external_batch")
                if isinstance(external_batch, Mapping):
                    consumption = sum(
                        float(external_batch.get(path, {}).get("ec_mol", 0.0))
                        for path in ("planar_sei", "crack_sei")
                    )
                    total_ec_consumed += consumption
        named_event_passed = sum(
            sum(
                1
                for step in ((record.get("forward") or {}).get("step_results") or [])
                if isinstance(step, Mapping) and step.get("event_completed") is True
            )
            for record in cycle_records
            if record.get("status") == "completed"
            and record.get("accepted_for_continuation") is True
        )
        stress_fields = (
            ("compressive_stress_pa_s", "compressive_stress_pa_s_total"),
            ("tensile_stress_pa_s", "tensile_stress_pa_s_total"),
            ("compressive_stress_power_integral_s", "compressive_stress_power_integral_s_total"),
            ("tensile_stress_power_integral_s", "tensile_stress_power_integral_s_total"),
            ("peak_compressive_stress_pa", "peak_compressive_stress_pa"),
            ("peak_tensile_stress_pa", "peak_tensile_stress_pa"),
        )
        telemetry = [
            record.get("stress_lam_telemetry")
            for record in accepted_records
            if isinstance(record.get("stress_lam_telemetry"), Mapping)
        ]
        available_telemetry = [entry for entry in telemetry if entry.get("status") == "available"]
        stress_summary: dict[str, Any] = {
            "available_cycles": len(available_telemetry),
            "total_cycles": len(accepted_records),
        }
        telemetry_complete = bool(accepted_records) and len(available_telemetry) == len(accepted_records)
        for source_name, summary_name in stress_fields:
            values: list[float] = []
            complete = telemetry_complete
            for entry in available_telemetry:
                value = entry.get(source_name)
                if (
                    isinstance(value, Real)
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    values.append(float(value))
                else:
                    complete = False
            if source_name.startswith("peak_"):
                stress_summary[summary_name] = max(values) if complete else None
            else:
                stress_summary[summary_name] = sum(values) if complete else None

        loss_names = (
            "planar_sei_lithium_loss_mol",
            "crack_sei_lithium_loss_mol",
            "plating_lithium_loss_mol",
            "negative_lam_lithium_loss_mol",
            "positive_lam_lithium_loss_mol",
        )
        loss_totals: dict[str, Any] = {}
        for name in loss_names:
            values = []
            complete = bool(accepted_records)
            for record in accepted_records:
                losses = (record.get("dryout_observables") or {}).get("loss_increments_mol")
                value = losses.get(name) if isinstance(losses, Mapping) else None
                if (
                    isinstance(value, Real)
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ):
                    values.append(float(value))
                else:
                    complete = False
            loss_totals[name] = sum(values) if complete else None

        def nested_value(record: Mapping[str, Any], *path: str) -> Any:
            value: Any = record
            for key in path:
                if isinstance(value, Mapping):
                    value = value.get(key)
                else:
                    value = getattr(value, key, None)
                if value is None:
                    return None
            return value

        start_fraction = (
            nested_value(accepted_records[0], "handoff", "target_fraction")
            if accepted_records
            else None
        )
        end_fraction = (
            nested_value(accepted_records[-1], "boundary_update", "state", "accessible_fraction")
            if accepted_records
            else None
        )
        fractions = []
        fractions_complete = bool(accepted_records)
        for record in accepted_records:
            record_fractions = (
                nested_value(record, "handoff", "target_fraction"),
                nested_value(record, "boundary_update", "state", "accessible_fraction"),
            )
            if any(
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                for value in record_fractions
            ):
                fractions_complete = False
            else:
                fractions.extend(float(value) for value in record_fractions)
        if not fractions_complete:
            fractions = []
        throughput_values = []
        throughput_complete = bool(accepted_records)
        for record in accepted_records:
            steps = nested_value(record, "forward", "step_results")
            if not isinstance(steps, list) or len(steps) != len(_CYCLE_PHASES):
                throughput_complete = False
                continue
            cycle_throughput = 0.0
            for step in steps:
                value = step.get("throughput_capacity_change_ah") if isinstance(step, Mapping) else None
                if (
                    isinstance(value, Real)
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ):
                    cycle_throughput += float(value)
                else:
                    throughput_complete = False
            if throughput_complete:
                throughput_values.append(cycle_throughput)
        return {
            "named_event_passed": named_event_passed,
            "named_event_expected": len(_CYCLE_PHASES) * len(cycle_records),
            "named_event_pass_rate": (
                1.0
                if not cycle_records
                else named_event_passed / (len(_CYCLE_PHASES) * len(cycle_records))
            ),
            "li_balance_residual_cumulative_mol": float(sum(li_residuals)),
            "ec_balance_residual_cumulative_mol": float(sum(ec_residuals)),
            "pore_volume_residual_cumulative_m3": float(sum(volume_residuals)),
            "ec_consumption_cumulative_mol": total_ec_consumed,
            "max_abs_li_balance_residual_mol": max((abs(x) for x in li_residuals), default=0.0),
            "max_abs_ec_balance_residual_mol": max((abs(x) for x in ec_residuals), default=0.0),
            "max_abs_pore_volume_residual_m3": max((abs(x) for x in volume_residuals), default=0.0),
            "mechanical_lam_increment_mol": self.mechanical_lam_increment_mol,
            "stress_lam_summary": stress_summary,
            "loss_increments_cumulative_mol": loss_totals,
            "wetted_fraction_start": (
                float(start_fraction)
                if isinstance(start_fraction, Real)
                and not isinstance(start_fraction, bool)
                and math.isfinite(float(start_fraction))
                else None
            ),
            "wetted_fraction_end": (
                float(end_fraction)
                if isinstance(end_fraction, Real)
                and not isinstance(end_fraction, bool)
                and math.isfinite(float(end_fraction))
                else None
            ),
            "wetted_fraction_min": min(fractions) if fractions else None,
            "throughput_capacity_total_ah": (
                sum(throughput_values) if throughput_complete else None
            ),
        }

    def _is_counterfactual_branch(self) -> bool:
        return bool(
            self.counterfactual_protocol_code is not None
            or getattr(self, "_research_full_nominal_rpt_tail", False)
            or getattr(self, "_counterfactual_action_history", ())
            or getattr(self, "_counterfactual_planned_actions", ())
            or _contains_counterfactual_marker(self._state_provenance)
        )

    def _validate_terminal_export_options(
        self,
        *,
        run_terminal_rpt: bool,
        full_two_mode_rpt: bool,
        checkpoint_dir: str | Path | None,
    ) -> None:
        if self._is_counterfactual_branch() and (
            run_terminal_rpt or full_two_mode_rpt or checkpoint_dir is not None
        ):
            raise ValueError(
                "counterfactual CCCV does not support terminal RPT or checkpoint export"
            )
        if not _checkpoint_export_diagnostic_allowed(self.equation_diagnostic) and (
            checkpoint_dir is not None or full_two_mode_rpt
        ):
            raise ValueError(
                "diagnostic physical overrides cannot export nominal continuation checkpoints"
            )

    def run_counterfactual_interval(
        self, *, cycles: int = 100, protocol_code: str | None = None,
        action_sequence: Sequence[str] | None = None, allow_beyond_rpt500: bool = False,
    ) -> dict[str, Any]:
        """Advance an explicitly specified action vector with atomic cycle rollback."""
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
            raise ValueError("cycles must be a positive integer")
        if (protocol_code is None) == (action_sequence is None):
            raise ValueError("provide exactly one of protocol_code or action_sequence")
        actions = [protocol_code] * cycles if protocol_code is not None else list(action_sequence or ())
        if len(actions) != cycles or any(code not in ("M", "D", "H") for code in actions):
            raise ValueError("explicit action sequence must contain one M/D/H action per cycle")
        if type(allow_beyond_rpt500) is not bool:
            raise TypeError("allow_beyond_rpt500 must be a bool")
        start_cycle, initial_time = self.last_accepted_cycle, self.model_time_s
        if start_cycle + cycles > 500 and not allow_beyond_rpt500:
            raise ValueError("counterfactual interval exceeds RPT500; set allow_beyond_rpt500=True")
        records = []
        for offset, code in enumerate(actions, start=1):
            record = self.run_cycle(start_cycle + offset, explicit_protocol_code=code)
            record["cycle_index"] = offset
            records.append(record)
            if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
                break
        completed = sum(
            r["status"] == "completed" and r.get("accepted_for_continuation") is True
            for r in records
        )
        return {
            "status": "completed" if completed == cycles else "cycle_failed",
            "start_cycle": start_cycle, "end_cycle": self.last_accepted_cycle,
            "cycles_requested": cycles, "cycles_completed": completed,
            "model_time_delta_s": self.model_time_s - initial_time,
            "cycle_records": records, "action_history": deepcopy(self._counterfactual_action_history),
            "beyond_registered_rpt500_domain": self.last_accepted_cycle > 500,
            "simulated_model_prediction_only": True, "real_cell_policy_ranking_verified": False,
            "parameter_truth_available": False, "verdict_emitted": False,
        }

    def run_continuous_action_interval(
        self, action_sequence: Sequence[Any], *, allow_beyond_rpt500: bool = False,
    ) -> dict[str, Any]:
        from cccv_simulation.rpt_protocol import ContinuousCCCVAction

        actions = list(action_sequence)
        if not actions or any(not isinstance(action, ContinuousCCCVAction) for action in actions):
            raise ValueError("continuous action interval requires a nonempty explicit C1/V1 sequence")
        if type(allow_beyond_rpt500) is not bool:
            raise TypeError("allow_beyond_rpt500 must be a bool")
        start_cycle, initial_time = self.last_accepted_cycle, self.model_time_s
        if start_cycle + len(actions) > 500 and not allow_beyond_rpt500:
            raise ValueError("continuous action interval exceeds RPT500; set allow_beyond_rpt500=True")
        records = []
        for offset, action in enumerate(actions, start=1):
            record = self.run_cycle(start_cycle + offset, explicit_action=action)
            record["cycle_index"] = offset
            records.append(record)
            if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
                break
        completed = sum(
            record.get("status") == "completed"
            and record.get("accepted_for_continuation") is True
            for record in records
        )
        return {
            "status": "completed" if completed == len(actions) else "cycle_failed",
            "start_cycle": start_cycle,
            "end_cycle": self.last_accepted_cycle,
            "cycles_requested": len(actions),
            "cycles_completed": completed,
            "model_time_delta_s": self.model_time_s - initial_time,
            "cycle_records": records,
            "action_history": deepcopy(self._counterfactual_action_history),
            "beyond_registered_rpt500_domain": self.last_accepted_cycle > 500,
            "simulated_model_prediction_only": True,
            "real_cell_policy_ranking_verified": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def run_simulated_rpt(
        self, *, rpt_cycle: int, reference: Mapping[str, Any],
        method_contract: Mapping[str, Any] | None = None,
        full_two_mode: bool = True, checkpoint_dir: str | Path | None = None,
        allow_beyond_rpt500: bool = False,
    ) -> tuple[dict[str, Any], str | None]:
        if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle <= 0:
            raise ValueError("simulated RPT cycle must be a positive integer")
        if not isinstance(full_two_mode, bool):
            raise TypeError("full_two_mode must be a bool")
        if not isinstance(allow_beyond_rpt500, bool):
            raise TypeError("allow_beyond_rpt500 must be a bool")
        if not self._is_counterfactual_branch():
            raise ValueError("simulated RPT requires an explicit counterfactual branch")
        if self.last_accepted_cycle != rpt_cycle:
            raise ValueError("simulated RPT must follow the branch's accepted cycle exactly")
        completed_event = self._state_provenance.get("completed_event")
        if (
            completed_event == f"rpt{rpt_cycle}_two_mode_protocol_complete"
            and self._state_provenance.get("full_rpt_protocol_complete") is True
        ):
            raise ValueError("simulated RPT has already completed at this cycle")
        if rpt_cycle > 500 and (not allow_beyond_rpt500 or not full_two_mode):
            raise ValueError("RPT beyond RPT500 requires allow_beyond_rpt500 and a complete simulated RPT")
        if checkpoint_dir is not None and not full_two_mode:
            raise ValueError("counterfactual continuation checkpoints require a complete simulated RPT")
        from cccv_simulation.rpt_protocol import run_nominal_rpt

        rpt = run_nominal_rpt(
            rpt_cycle=rpt_cycle, reference=reference, starting_solution=self._state,
            starting_state_provenance=dict(self._state_provenance), boundary=self.boundary,
            handoff=self._pending_handoff, mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
            full_parameter_values=self.parameter_values, log10_7d_parameters=self.log10_7d_parameters,
            solver_factory=self.solver_factory, max_step_duration=self.max_step_duration,
            var_pts=self.var_pts, amount_tolerance_mol=self.amount_tolerance_mol,
            volume_tolerance_m3=self.volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
            positive_current_candidate=True, material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10, incoming_protocol_mode="counterfactual_cccv",
            method_contract=method_contract, mode_c_rates=None if full_two_mode else (0.1,),
            equation_diagnostic=self.equation_diagnostic,
            reuse_step_runtime=self.reuse_step_runtime,
            reuse_audit_model=self.reuse_audit_model,
            counterfactual_action_history=self._counterfactual_action_history,
            allow_beyond_rpt500=allow_beyond_rpt500,
            anode_overhang_params=self.anode_overhang_params,
            anode_overhang_state=self.anode_overhang_state,
        )
        status = rpt.get("status", "rpt_incomplete")
        if status == "completed" and (
            not full_two_mode or rpt.get("full_rpt_protocol_complete") is not True
        ):
            status = "rpt_incomplete"
        if status != "completed":
            return {"status": status, "rpt": _jsonable(rpt),
                    "checkpoint_exported": False, "parameter_truth_available": False,
                    "verdict_emitted": False}, None
        raw_provenance = rpt.get("continuation_state_provenance")
        if not isinstance(raw_provenance, Mapping):
            return {"status": "rpt_provenance_rejected", "rpt": _jsonable(rpt),
                    "checkpoint_exported": False, "parameter_truth_available": False,
                    "verdict_emitted": False}, None
        if rpt.get("continuation_solution") is None or rpt.get("final_boundary") is None or rpt.get("final_handoff") is None:
            return {"status": "rpt_incomplete", "rpt": _jsonable(rpt),
                    "checkpoint_exported": False, "parameter_truth_available": False,
                    "verdict_emitted": False}, None
        expected_event = f"rpt{rpt_cycle}_two_mode_protocol_complete"
        if (
            raw_provenance.get("cell_id") != self.cell_id
            or raw_provenance.get("completed_cycle") != rpt_cycle
            or raw_provenance.get("rpt_cycle") != rpt_cycle
            or raw_provenance.get("completed_event") != expected_event
            or raw_provenance.get("full_rpt_protocol_complete") is not True
            or tuple(raw_provenance.get("completed_mode_rates", ())) != (0.1, 0.5)
            or raw_provenance.get("next_m_cycle") != rpt_cycle + 1
            or raw_provenance.get("protocol_mode") != "counterfactual_cccv"
            or raw_provenance.get("is_counterfactual") is not True
            or tuple(raw_provenance.get("counterfactual_action_history", ()))
            != tuple(self._counterfactual_action_history)
        ):
            return {"status": "rpt_provenance_rejected", "rpt": _jsonable(rpt),
                    "checkpoint_exported": False, "parameter_truth_available": False,
                    "verdict_emitted": False}, None
        completed_model_time_s = float(rpt.get("completed_model_time_s", 0.0))
        mechanical_lam_increment_mol = float(rpt["mechanical_lam_increment_mol"])
        if (
            not math.isfinite(completed_model_time_s) or completed_model_time_s <= 0
            or not math.isfinite(mechanical_lam_increment_mol) or mechanical_lam_increment_mol < 0
        ):
            return {"status": "rpt_result_rejected", "rpt": _jsonable(rpt),
                    "checkpoint_exported": False, "parameter_truth_available": False,
                    "verdict_emitted": False}, None
        provenance = dict(raw_provenance)
        provenance.update(
            scope="counterfactual_simulated",
            protocol_mode="counterfactual_cccv",
            is_counterfactual=True,
            checkpoint_origin="counterfactual_simulated",
            nominal_history_matched=False,
            upstream_protocol_mode="counterfactual_cccv",
            counterfactual_action_history=list(self._counterfactual_action_history),
        )
        model_time_s = self._model_time_s + completed_model_time_s
        rpt_record = dict(rpt)
        rpt_record.update(protocol_mode="counterfactual_cccv", is_counterfactual=True,
            checkpoint_origin="counterfactual_simulated", nominal_history_matched=False,
            upstream_protocol_mode="counterfactual_cccv",
            counterfactual_action_history=list(self._counterfactual_action_history))
        serialized_rpt = _jsonable(rpt_record)
        saved_path = None
        if checkpoint_dir is not None:
            from cccv_simulation.endpoint_state import save_endpoint_checkpoint
            prov = dict(provenance)
            save_payload = {
                "cell_id": self.cell_id, "rpt_cycle": rpt_cycle,
                "batch": {"cell_id": self.cell_id, "rpt_cycle": rpt_cycle,
                          "kind": "simulated_two_mode_complete", "history_code": None},
                "provenance": prov, "solution": rpt["continuation_solution"],
                "boundary": rpt["final_boundary"], "handoff": rpt["final_handoff"],
                "mechanical_lam_increment_mol": mechanical_lam_increment_mol,
                "model_time_s": model_time_s,
                "seven_d_log10_values": self.log10_7d_parameters,
                "sei_reference_thickness_m": self.sei_reference_thickness_m,
                **({"anode_overhang": rpt["anode_overhang_state"].to_dict()}
                   if self.anode_overhang_params is not None else {}),
            }
            saved_path = str(save_endpoint_checkpoint(checkpoint_dir, save_payload))
        self._model_time_s = model_time_s
        self._state = rpt["continuation_solution"]
        self._state_provenance = provenance
        self.boundary, self._pending_handoff = rpt["final_boundary"], rpt["final_handoff"]
        self.mechanical_lam_increment_mol = mechanical_lam_increment_mol
        if self.anode_overhang_params is not None:
            self.anode_overhang_state = rpt["anode_overhang_state"]
        self._terminal = False
        return {"status": "completed", "rpt_cycle": rpt_cycle, "rpt": serialized_rpt,
                "checkpoint_exported": saved_path is not None, "checkpoint_path": saved_path,
                "model_time_s": self._model_time_s,
                "simulated_model_prediction_only": True, "real_cell_policy_ranking_verified": False,
                "parameter_truth_available": False, "verdict_emitted": False}, saved_path
    def run_terminal_rpt(
        self,
        *,
        rpt_cycle: int,
        reference: Mapping[str, Any] | None,
        method_contract: Mapping[str, Any] | None,
        observation_qv: Any | None = None,
        full_two_mode: bool = False,
        checkpoint_dir: str | Path | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        if self._is_counterfactual_branch():
            raise ValueError(
                "counterfactual CCCV does not support terminal RPT or checkpoint export"
            )
        if not _checkpoint_export_diagnostic_allowed(self.equation_diagnostic) and (
            checkpoint_dir is not None or full_two_mode
        ):
            raise ValueError(
                "diagnostic physical overrides cannot export nominal continuation checkpoints"
            )
        if reference is None or method_contract is None:
            raise ValueError("terminal RPT requires its registered reference and method contract")
        from cccv_simulation.endpoint_state import save_endpoint_checkpoint
        from cccv_simulation.rpt_protocol import run_nominal_rpt

        staged: list[dict[str, Any]] = []
        starting_model_time_s = float(self._model_time_s)
        can_stage_checkpoint = full_two_mode

        def stage_checkpoint(payload: Mapping[str, Any]) -> None:
            staged_payload = dict(payload)
            identity = _checkpoint_mechanical_identity(self.equation_diagnostic)
            if identity is not None:
                staged_payload["provenance"] = {
                    **dict(staged_payload["provenance"]),
                    "mechanical_model_identity": identity,
                }
            staged_payload["model_time_s"] = starting_model_time_s + float(
                payload["model_time_s"]
            )
            staged.append(staged_payload)

        started = time.perf_counter()
        rpt = run_nominal_rpt(
            rpt_cycle=rpt_cycle,
            reference=reference,
            starting_solution=self._state,
            starting_state_provenance=dict(self._state_provenance),
            boundary=self.boundary,
            handoff=self._pending_handoff,
            mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
            full_parameter_values=self.parameter_values,
            log10_7d_parameters=self.log10_7d_parameters,
            solver_factory=self.solver_factory,
            max_step_duration=self.max_step_duration,
            var_pts=self.var_pts,
            amount_tolerance_mol=self.amount_tolerance_mol,
            volume_tolerance_m3=self.volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10,
            incoming_protocol_mode="nominal_cccv",
            method_contract=method_contract,
            observed=None,
            on_full_charge_state=stage_checkpoint if can_stage_checkpoint else None,
            mode_c_rates=None if full_two_mode else (0.1,),
            equation_diagnostic=self.equation_diagnostic,
            reuse_step_runtime=self.reuse_step_runtime,
            reuse_audit_model=self.reuse_audit_model,
            anode_overhang_params=self.anode_overhang_params,
            anode_overhang_state=self.anode_overhang_state,
        )
        if rpt.get("status") != "completed":
            return {
                "status": rpt.get("status"),
                "rpt_cycle": rpt_cycle,
                "full_rpt_protocol_complete": False,
                "checkpoint_exported": False,
                "failure_message": rpt.get("failure_message"),
                "failure_traceback": rpt.get("failure_traceback"),
                "wall_time_s": time.perf_counter() - started,
                "rpt": _jsonable(rpt),
                "exact_waveform_match": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }, None
        full = rpt.get("full_rpt_protocol_complete") is True
        if can_stage_checkpoint and (not full or len(staged) != 1):
            return {
                "status": "checkpoint_staging_rejected",
                "rpt_cycle": rpt_cycle,
                "full_rpt_protocol_complete": full,
                "checkpoint_exported": False,
                "failure_message": "complete two-mode RPT did not stage exactly one checkpoint",
                "wall_time_s": time.perf_counter() - started,
                "rpt": _compact_rpt(rpt),
                "exact_waveform_match": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }, None
        cap_record = rpt.get("capacity_observation_record") or {}
        steps = (cap_record.get("forward") or {}).get("step_results")
        qv = compute_0p1c_qv_summary(steps, observation_qv)
        predicted_end = qv.get("model_capacity_ah") if qv.get("status") == "completed" else None
        observed_end = (
            float(np.asarray(observation_qv, dtype=np.float64)[-1, 0]) * _NOMINAL_CAPACITY_AH
            if observation_qv is not None
            else None
        )
        saved_path: str | None = None
        if staged and checkpoint_dir is not None:
            staged_checkpoint = staged[0]
            save_payload = {
                "cell_id": int(staged_checkpoint["cell_id"]),
                "rpt_cycle": int(staged_checkpoint["rpt_cycle"]),
                "batch": dict(staged_checkpoint["batch"]),
                "provenance": dict(staged_checkpoint["provenance"]),
                "solution": staged_checkpoint["solution"],
                "boundary": staged_checkpoint["boundary"],
                "handoff": staged_checkpoint["handoff"],
                "mechanical_lam_increment_mol": float(
                    staged_checkpoint["mechanical_lam_increment_mol"]
                ),
                "model_time_s": float(staged_checkpoint["model_time_s"]),
                "seven_d_log10_values": tuple(staged_checkpoint["seven_d_log10_values"]),
                "sei_reference_thickness_m": float(staged_checkpoint["sei_reference_thickness_m"]),
                **({"anode_overhang": staged_checkpoint["anode_overhang_state"].to_dict()}
                   if self.anode_overhang_params is not None else {}),
            }
            saved_path = str(save_endpoint_checkpoint(checkpoint_dir, save_payload))
        completed_time = float(rpt.get("completed_model_time_s", 0.0))
        self._model_time_s += completed_time
        self._state = rpt["continuation_solution"]
        self._state_provenance = dict(rpt["continuation_state_provenance"])
        self.boundary = rpt["final_boundary"]
        self._pending_handoff = rpt["final_handoff"]
        self.mechanical_lam_increment_mol = float(rpt["mechanical_lam_increment_mol"])
        if self.anode_overhang_params is not None:
            self.anode_overhang_state = rpt["anode_overhang_state"]
        self._terminal = True
        record = {
            "status": "completed",
            "rpt_cycle": rpt_cycle,
            "full_rpt_protocol_complete": full,
            "completed_mode_rates": rpt.get("continuation_state_provenance", {}).get(
                "completed_mode_rates"
            ),
            "checkpoint_exported": saved_path is not None,
            "checkpoint_path": saved_path,
            "q_pred_end_ah": predicted_end,
            "q_obs_end_ah": observed_end,
            "end_error_mah": (
                None
                if predicted_end is None or observed_end is None
                else 1000.0 * (float(predicted_end) - observed_end)
            ),
            "capacity_qv": _jsonable(qv),
            "completed_step_count": rpt.get("completed_step_count"),
            "completed_batch_count": rpt.get("accepted_batch_count"),
            "completed_model_time_s": completed_time,
            "wall_time_s": time.perf_counter() - started,
            "continuation_state_provenance": _jsonable(rpt.get("continuation_state_provenance")),
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        return record, saved_path
