"""Multi-cycle MSCC continuation from a saved corrected RPT200 endpoint.

This module owns the reusable long-run orchestration that the single-cycle
47030 validation did not provide:

1. load one ``EndpointCheckpoint`` and its pre-discharge
   ``NativeEndpointContext``;
2. assemble the existing endpoint correction target through the caller's
   explicit 11D request plus one fixed 11D/7D candidate;
3. run the RPT200 tail and the 0.5C preparation exactly once;
4. run a caller-supplied per-cycle ``[C1, C2, C3, C4]`` schedule, writing one
   JSON record per cycle and stopping at the first failure.

The native solution, boundary, pending handoff, SOC anchor, model time and
mechanical LAM stay in the engine; every per-cycle record snapshots them.
Nothing here retries, replaces a candidate, samples a posterior, or emits a
scientific verdict. The real P2D solve is supplied by
``mscc_simulation.mscc_endpoint_runtime.run_endpoint_rpt_and_prepare``; these
components do not by themselves demonstrate long-run physical validation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from pathlib import Path
import json
import math
import os
import traceback
from typing import Any

import numpy as np

from mscc_simulation.mscc_protocol import validate_mscc_action


DEFAULT_CYCLE_PREFIX = "mscc_cycle"
RPT_TAIL_FILENAME = "rpt200_tail.json"
PREPARATION_FILENAME = "preparation.json"
TERMINAL_DIAGNOSTIC_FILENAME = "endpoint_0p1c_diagnostic.json"
TERMINAL_NOMINAL_RPT_FILENAME = "terminal_nominal_rpt.json"
CAPACITY_MEASUREMENT_PREFIX = "capacity_measurement"
CAPACITY_MEASUREMENT_SUMMARY_FILENAME = "capacity_measurement_summary.json"
SUMMARY_FILENAME = "continuation_summary.json"
SEVEN_D_DIMENSION = 7


@dataclass(frozen=True)
class ContinuationTarget:
    """One corrected endpoint target ready for the RPT tail and MSCC engine.

    ``request`` is the complete 11D endpoint mapping request, ``forward`` is
    the corrected same-domain P2D forward, and the two kwargs mappings carry
    the explicit RPT-tail and engine assembly inputs. A sequential 7D update
    can preserve the checkpoint vector through the direct RPT reload gate and
    apply the interval posterior only to the MSCC engine candidate.
    """

    request: Any
    forward: Any
    accessible_fraction: float
    reference: Mapping[str, Any]
    rpt_run_kwargs: Mapping[str, Any]
    engine_kwargs: Mapping[str, Any]
    candidate: Any = None
    rpt_tail_seven_d_log10_values: tuple[float, ...] | None = None
    rpt_tail_seven_d_role: str | None = None


# ---------------------------------------------------------------------------
# Action schedule
# ---------------------------------------------------------------------------


def normalize_action_schedule(
    actions: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float, float], ...]:
    """Validate an explicit per-cycle four-rate schedule with the MSCC bounds."""
    if isinstance(actions, (str, bytes)):
        raise ValueError("action schedule must be a sequence of four-rate actions")
    try:
        entries = tuple(actions)
    except TypeError as exc:
        raise ValueError("action schedule must be a sequence of four-rate actions") from exc
    if not entries:
        raise ValueError("action schedule must contain at least one cycle")
    return tuple(validate_mscc_action(entry) for entry in entries)


def load_action_schedule(
    config: Mapping[str, Any],
) -> tuple[tuple[float, float, float, float], ...]:
    """Read the explicit per-cycle action list from one long-run config block."""
    block = config.get("action_schedule")
    if not isinstance(block, Mapping):
        raise ValueError("config must define an action_schedule mapping")
    actions = block.get("actions")
    if actions is None:
        raise ValueError("action_schedule must contain explicit per-cycle actions")
    schedule = normalize_action_schedule(actions)
    cycles = block.get("cycles")
    if cycles is not None:
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles <= 0:
            raise ValueError("action_schedule.cycles must be a positive integer")
        if cycles != len(schedule):
            raise ValueError(
                "action_schedule.cycles must equal the number of explicit actions"
            )
    return schedule


# ---------------------------------------------------------------------------
# Checkpoint/context loading
# ---------------------------------------------------------------------------


def _default_checkpoint_loader(path: str | Path) -> Any:
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint

    return load_endpoint_checkpoint(path)


def _default_context_factory(checkpoint: Any) -> Any:
    from mscc_simulation.endpoint_state import NativeEndpointContext

    return NativeEndpointContext.from_rpt_checkpoint(checkpoint)


def load_endpoint_continuation_context(
    checkpoint_path: str | Path,
    *,
    checkpoint_loader: Callable[[str | Path], Any] | None = None,
    context_factory: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    """Load one full-charge checkpoint and its pre-discharge native context.

    The checkpoint is read locally and trusted by the caller. A pre-discharge
    full-charge checkpoint must not already carry an SOC zero anchor; that
    anchor is established by the following 0.1C complete discharge.
    """
    loader = checkpoint_loader or _default_checkpoint_loader
    factory = context_factory or _default_context_factory
    path = Path(checkpoint_path)
    checkpoint = loader(path)
    context = factory(checkpoint)
    anchor = getattr(context, "soc_zero_anchor_discharge_capacity_ah", None)
    if anchor is not None:
        raise ValueError(
            "a full-charge endpoint context must not already carry an SOC anchor"
        )
    return checkpoint, context


# ---------------------------------------------------------------------------
# Target assembly
# ---------------------------------------------------------------------------


def _finite_seven_d(values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("seven_d_log10_values must contain seven finite log10 values")
    try:
        seven_d = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "seven_d_log10_values must contain seven finite log10 values"
        ) from exc
    if len(seven_d) != SEVEN_D_DIMENSION or not all(math.isfinite(v) for v in seven_d):
        raise ValueError("seven_d_log10_values must contain seven finite log10 values")
    return seven_d


def _default_candidate_builder(**kwargs: Any) -> Any:
    from identification_7d.fixed_parameters import (
        build_endpoint_fixed_parameter_candidate,
    )

    return build_endpoint_fixed_parameter_candidate(**kwargs)


def prepare_endpoint_targets(
    *,
    request: Any,
    source_parameter_values: Any,
    seven_d_log10_values: Sequence[float],
    seven_d_role: str,
    sei_reference_thickness_m: float,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
    forward_factory: Callable[[Any, tuple[float, ...]], Any],
    rpt_tail_seven_d_log10_values: Sequence[float] | None = None,
    rpt_tail_seven_d_role: str | None = None,
    candidate_builder: Callable[..., Any] | None = None,
    equation_diagnostic: Any | None = None,
) -> ContinuationTarget:
    """Build the fixed 11D/7D endpoint candidate and its corrected forward.

    The existing endpoint correction itself is executed by
    ``run_endpoint_rpt_and_prepare`` after this target is assembled. This
    function only replaces the 11D/7D keys on the caller's source parameter
    set, builds the target forward once from those parameters, and injects the
    candidate into the RPT-tail and engine assembly inputs. It does not solve,
    retry, or normalize anything.
    """
    seven_d = _finite_seven_d(seven_d_log10_values)
    builder = candidate_builder or _default_candidate_builder
    candidate = builder(
        source_parameter_values=source_parameter_values,
        sampling_parameter_names=tuple(request.sampling_parameter_names),
        physical_parameters_by_name=dict(request.physical_parameters_by_name),
        seven_d_log10_values=seven_d,
        seven_d_role=str(seven_d_role),
        sei_reference_thickness_m=float(sei_reference_thickness_m),
    )
    if candidate is None:
        raise ValueError("endpoint candidate builder returned no candidate")
    if rpt_tail_seven_d_log10_values is None:
        rpt_tail_seven_d = seven_d
        rpt_tail_role = str(seven_d_role)
        rpt_candidate = candidate
    else:
        if not isinstance(rpt_tail_seven_d_role, str) or not rpt_tail_seven_d_role.strip():
            raise ValueError("rpt_tail_seven_d_role is required with a separate RPT-tail vector")
        rpt_tail_seven_d = _finite_seven_d(rpt_tail_seven_d_log10_values)
        rpt_tail_role = rpt_tail_seven_d_role
        rpt_candidate = builder(
            source_parameter_values=source_parameter_values,
            sampling_parameter_names=tuple(request.sampling_parameter_names),
            physical_parameters_by_name=dict(request.physical_parameters_by_name),
            seven_d_log10_values=rpt_tail_seven_d,
            seven_d_role=rpt_tail_role,
            sei_reference_thickness_m=float(sei_reference_thickness_m),
        )
        if rpt_candidate is None:
            raise ValueError("RPT-tail candidate builder returned no candidate")
    forward = forward_factory(
        rpt_candidate.parameter_values,
        rpt_tail_seven_d,
        **(
            {"equation_diagnostic": equation_diagnostic}
            if equation_diagnostic is not None
            else {}
        ),
    )
    tail_kwargs = dict(rpt_run_kwargs)
    tail_kwargs["full_parameter_values"] = rpt_candidate.parameter_values
    tail_kwargs["log10_7d_parameters"] = rpt_tail_seven_d
    tail_kwargs["_endpoint_rpt_tail_seven_d_role"] = rpt_tail_role
    engine = dict(engine_kwargs)
    engine["candidate"] = candidate
    if equation_diagnostic is not None:
        tail_kwargs["equation_diagnostic"] = equation_diagnostic
        engine["equation_diagnostic"] = equation_diagnostic
        engine["_target_candidate_forward_factory"] = (
            lambda equation_diagnostic=equation_diagnostic: forward_factory(
                candidate.parameter_values,
                seven_d,
                equation_diagnostic=equation_diagnostic,
            )
        )
    elif rpt_tail_seven_d_log10_values is not None:
        engine["_target_candidate_forward_factory"] = lambda: forward_factory(
            candidate.parameter_values, seven_d
        )
    return ContinuationTarget(
        request=request,
        forward=forward,
        accessible_fraction=float(accessible_fraction),
        reference=dict(reference),
        rpt_run_kwargs=tail_kwargs,
        engine_kwargs=engine,
        candidate=candidate,
        rpt_tail_seven_d_log10_values=rpt_tail_seven_d,
        rpt_tail_seven_d_role=rpt_tail_role,
    )


# ---------------------------------------------------------------------------
# Engine-state snapshots and JSON files
# ---------------------------------------------------------------------------


def _optional_number(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, Real):
        return float(value)
    return None


def engine_state_snapshot(engine: Any) -> dict[str, Any]:
    """Snapshot the continuation accounting that must survive each cycle.

    Missing attributes are recorded as ``None`` rather than guessed. The real
    engine exposes all of them; toy engines in component tests may not.
    """
    boundary = getattr(engine, "boundary", None)
    handoff = getattr(engine, "_pending_handoff", None)
    return {
        "soc_zero_anchor_discharge_capacity_ah": _optional_number(
            getattr(engine, "_zero_anchor_discharge_capacity_ah", None)
        ),
        "model_time_s": _optional_number(getattr(engine, "_model_time_s", None)),
        "boundary_accessible_fraction": _optional_number(
            getattr(boundary, "accessible_fraction", None)
        ),
        "pending_handoff_source_fraction": _optional_number(
            getattr(handoff, "source_fraction", None)
        ),
        "pending_handoff_target_fraction": _optional_number(
            getattr(handoff, "target_fraction", None)
        ),
        "mechanical_lam_increment_mol": _optional_number(
            getattr(engine, "mechanical_lam_increment_mol", None)
        ),
    }


def _jsonable(value: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if hasattr(value, "as_record") and callable(value.as_record):
        return _jsonable(value.as_record())
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_value": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported continuation value type: {type(value).__name__}")


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Write one JSON artifact atomically under its final name."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.pending")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(pending, target)


def _result_record(result: Any) -> dict[str, Any]:
    if hasattr(result, "as_record") and callable(result.as_record):
        record = result.as_record()
    elif isinstance(result, Mapping):
        record = dict(result)
    else:
        raise TypeError("engine result must expose as_record() or be a mapping")
    if not isinstance(record, Mapping):
        raise TypeError("engine result record must be a mapping")
    return dict(record)


def _cycle_path(output_dir: Path, prefix: str, cycle_number: int) -> Path:
    return output_dir / f"{prefix}_{cycle_number:03d}.json"


def _run_capacity_measurement_on_forks(
    engine: Any,
    *,
    cycle_number: int,
    output_dir: Path,
    observation_qv: Any | None,
    anchor_discharge_capacity_ah: float | None,
    repeats: int,
    nominal_rpt_reference: Mapping[str, Any] | None = None,
    nominal_rpt_cycle: int | None = None,
    nominal_rpt_method_contract: Mapping[str, Any] | None = None,
    full_nominal_rpt: bool = False,
    writer: Callable[[str | Path, Any], None],
) -> dict[str, Any]:
    """Measure one post-preparation state on independent engine forks.

    The main continuation engine is never used for the measurement. Every
    repeat starts from the same state, so repeated values expose numerical
    spread without advancing the physical trajectory. With an RPT reference,
    points before the final one run the nominal 0.1C mode and the final point
    runs the complete two-mode RPT. Without a reference the legacy 0.1C CC+CV
    diagnostic remains available for lightweight smoke tests.
    """
    if isinstance(cycle_number, bool) or not isinstance(cycle_number, int) or cycle_number < 0:
        raise ValueError("capacity measurement cycle_number must be a non-negative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("capacity measurement repeats must be a positive integer")

    measurements: list[dict[str, Any]] = []
    for repeat_index in range(repeats):
        try:
            branch = engine.fork()
            if nominal_rpt_reference is not None and nominal_rpt_cycle is not None:
                if full_nominal_rpt:
                    diagnostic = branch.run_nominal_rpt_and_export_checkpoint(
                        rpt_cycle=int(nominal_rpt_cycle),
                        reference=nominal_rpt_reference,
                        method_contract=nominal_rpt_method_contract,
                        checkpoint_dir=None,
                        observation_qv=observation_qv,
                        anchor_discharge_capacity_ah=anchor_discharge_capacity_ah,
                    )
                else:
                    diagnostic = branch.run_0p1c_nominal_rpt_capacity_measurement(
                        rpt_cycle=int(nominal_rpt_cycle),
                        reference=nominal_rpt_reference,
                        method_contract=nominal_rpt_method_contract,
                        observation_qv=observation_qv,
                        anchor_discharge_capacity_ah=anchor_discharge_capacity_ah,
                    )
            else:
                diagnostic = branch.run_0p1c_capacity_qv_diagnostic(
                    observation_qv=observation_qv,
                    anchor_discharge_capacity_ah=anchor_discharge_capacity_ah,
                )
            record = _jsonable(diagnostic)
            if not isinstance(record, Mapping):
                raise TypeError("capacity diagnostic must return a mapping")
            record = dict(record)
        except Exception as exc:
            record = {
                "status": "exception",
                "failure_message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        record.update(
            {
                "measurement_cycle_number": cycle_number,
                "repeat_index": repeat_index,
                "state_source": "independent_engine_fork",
                "measurement_protocol": (
                    "nominal_rpt_0p1c_mode"
                    if nominal_rpt_reference is not None and not full_nominal_rpt
                    else "nominal_rpt_two_mode"
                    if nominal_rpt_reference is not None
                    else "diagnostic_0p1c_cc_cv"
                ),
                "full_nominal_rpt_complete": bool(record.get("full_rpt_protocol_complete", False)),
                "checkpoint_exported": bool(record.get("checkpoint_exported", False)),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        )
        measurements.append(record)

    result_path = _cycle_path(output_dir, CAPACITY_MEASUREMENT_PREFIX, cycle_number)
    payload = {
        "schema_version": 1,
        "purpose": "post_mscc_0p1c_capacity_measurement",
        "measurement_cycle_number": cycle_number,
        "repeat_count": repeats,
        "measurements": measurements,
        "measurement_protocol": (
            "nominal_rpt_two_mode"
            if full_nominal_rpt
            else "nominal_rpt_0p1c_mode"
            if nominal_rpt_reference is not None
            else "diagnostic_0p1c_cc_cv"
        ),
        "full_nominal_rpt_complete": all(
            item.get("full_nominal_rpt_complete") is True for item in measurements
        ),
        "checkpoint_exported": all(
            item.get("checkpoint_exported") is True for item in measurements
        ),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    writer(result_path, payload)
    capacities = [
        float(item["discharge_capacity_ah"])
        for item in measurements
        if item.get("status") == "completed"
        and item.get("discharge_capacity_ah") is not None
    ]
    completed = len(capacities) == repeats
    return {
        "cycle_number": cycle_number,
        "status": "completed" if completed else "measurement_failed",
        "measurement_protocol": (
            "nominal_rpt_two_mode"
            if full_nominal_rpt
            else "nominal_rpt_0p1c_mode"
            if nominal_rpt_reference is not None
            else "diagnostic_0p1c_cc_cv"
        ),
        "repeat_count": repeats,
        "completed_repeats": len(capacities),
        "discharge_capacity_ah": (capacities[0] if capacities else None),
        "discharge_capacity_values_ah": capacities,
        "capacity_spread_ah": (
            float(max(capacities) - min(capacities)) if len(capacities) > 1 else 0.0
        ),
        "full_nominal_rpt_complete": bool(payload["full_nominal_rpt_complete"]),
        "checkpoint_exported": bool(payload["checkpoint_exported"]),
        "result_path": result_path.name,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _write_start_only_terminal_measurement(
    *,
    output_dir: Path,
    cycle_number: int,
    nominal_rpt: Mapping[str, Any],
    writer: Callable[[str | Path, Any], None],
) -> dict[str, Any]:
    """Persist the authoritative main-engine terminal RPT as the last point."""
    record = dict(_jsonable(nominal_rpt))
    record.update(
        {
            "measurement_cycle_number": int(cycle_number),
            "repeat_index": 0,
            "state_source": "main_engine_terminal_nominal_rpt",
            "measurement_protocol": "nominal_rpt_two_mode",
            "full_nominal_rpt_complete": bool(record.get("full_rpt_protocol_complete", False)),
            "checkpoint_exported": bool(record.get("checkpoint_exported", False)),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    )
    result_path = _cycle_path(output_dir, CAPACITY_MEASUREMENT_PREFIX, cycle_number)
    writer(
        result_path,
        {
            "schema_version": 1,
            "purpose": "post_mscc_terminal_nominal_rpt_capacity_measurement",
            "measurement_cycle_number": int(cycle_number),
            "repeat_count": 1,
            "measurement_protocol": "nominal_rpt_two_mode",
            "measurements": [record],
            "full_nominal_rpt_complete": bool(record["full_nominal_rpt_complete"]),
            "checkpoint_exported": bool(record["checkpoint_exported"]),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
    )
    completed = record.get("status") == "completed" and record["full_nominal_rpt_complete"]
    capacity = record.get("discharge_capacity_ah")
    return {
        "cycle_number": int(cycle_number),
        "status": "completed" if completed else "measurement_failed",
        "measurement_protocol": "nominal_rpt_two_mode",
        "repeat_count": 1,
        "completed_repeats": 1 if completed else 0,
        "discharge_capacity_ah": capacity,
        "discharge_capacity_values_ah": [] if capacity is None else [float(capacity)],
        "capacity_spread_ah": 0.0 if capacity is not None else None,
        "full_nominal_rpt_complete": bool(record["full_nominal_rpt_complete"]),
        "checkpoint_exported": bool(record["checkpoint_exported"]),
        "result_path": result_path.name,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


# ---------------------------------------------------------------------------
# Per-cycle schedule
# ---------------------------------------------------------------------------


def run_mscc_cycle_schedule(
    engine: Any,
    action_schedule: Sequence[Sequence[float]],
    *,
    output_dir: str | Path,
    cycle_prefix: str = DEFAULT_CYCLE_PREFIX,
    cycle_number_start: int = 1,
    writer: Callable[[str | Path, Any], None] | None = None,
    on_cycle_complete: Callable[[int, Any, Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Run one explicit action sequence, stopping at the first failure.

    Each attempt writes one JSON record containing the action, the engine
    result, the per-call degradation increment, and a snapshot of the SOC
    anchor, model time, boundary, pending handoff and mechanical LAM. Remaining
    planned cycles are written as ``not_attempted``; nothing is retried or
    substituted.
    """
    schedule = normalize_action_schedule(action_schedule)
    if (
        isinstance(cycle_number_start, bool)
        or not isinstance(cycle_number_start, int)
        or cycle_number_start <= 0
    ):
        raise ValueError("cycle_number_start must be a positive integer")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write = writer or write_json_atomic

    entries: list[dict[str, Any]] = []
    summary_cycles: list[dict[str, Any]] = []
    attempted = 0
    completed = 0
    failed = 0
    first_failure: dict[str, Any] | None = None
    stop_reason: str | None = None

    for index, action in enumerate(schedule):
        cycle_number = cycle_number_start + index
        path = _cycle_path(output, cycle_prefix, cycle_number)
        if stop_reason is not None:
            entry = {
                "cycle_number": cycle_number,
                "action": [float(value) for value in action],
                "status": "not_attempted",
                "reason": stop_reason,
                "result_path": path.name,
                "engine_state": None,
            }
            write(path, entry)
            summary_cycles.append(
                {
                    "cycle_number": cycle_number,
                    "action": entry["action"],
                    "status": entry["status"],
                    "reason": entry["reason"],
                    "result_path": entry["result_path"],
                }
            )
            continue

        attempted += 1
        try:
            record = _result_record(engine.run_cycle(action))
        except Exception as exc:
            record = {
                "status": "exception",
                "terminal_reason": "engine_cycle_exception",
                "failure_message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        measurement = None
        if record.get("status") == "completed":
            if on_cycle_complete is not None:
                try:
                    measurement = on_cycle_complete(cycle_number, engine, record)
                except Exception as exc:
                    measurement = {
                        "cycle_number": cycle_number,
                        "status": "measurement_exception",
                        "failure_message": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "full_nominal_rpt_complete": False,
                        "checkpoint_exported": False,
                        "parameter_truth_available": False,
                        "verdict_emitted": False,
                    }
        entry = {
            "cycle_number": cycle_number,
            "action": [float(value) for value in action],
            "status": record.get("status"),
            "terminal_reason": record.get("terminal_reason"),
            "degradation": record.get("degradation"),
            "failure_message": record.get("failure_message"),
            "traceback": record.get("traceback"),
            "engine_state": engine_state_snapshot(engine),
            "result": record,
            "result_path": path.name,
        }
        if measurement is not None:
            entry["capacity_measurement"] = _jsonable(measurement)
        write(path, entry)
        summary_cycles.append(
            {
                "cycle_number": cycle_number,
                "action": entry["action"],
                "status": entry["status"],
                "terminal_reason": entry["terminal_reason"],
                "degradation": entry["degradation"],
                "result_path": entry["result_path"],
            }
        )
        if measurement is not None:
            summary_cycles[-1]["capacity_measurement"] = _jsonable(measurement)
        if entry["status"] == "completed":
            completed += 1
            continue
        failed += 1
        stop_reason = "prior_cycle_did_not_complete"
        first_failure = {
            "cycle_number": cycle_number,
            "action": entry["action"],
            "status": entry["status"],
            "terminal_reason": entry["terminal_reason"],
            "failure_message": record.get("failure_message"),
            "traceback": record.get("traceback"),
            "result_path": path.name,
        }

    return {
        "status": "completed" if failed == 0 else "cycle_failed",
        "expected_cycles": len(schedule),
        "attempted_cycles": attempted,
        "completed_cycles": completed,
        "failed_cycles": failed,
        "not_attempted_cycles": len(schedule) - attempted,
        "first_failure": first_failure,
        "cycles": summary_cycles,
        "final_engine_state": engine_state_snapshot(engine),
    }


# ---------------------------------------------------------------------------
# Full continuation chain
# ---------------------------------------------------------------------------


def _default_chain_runner(*args: Any, **kwargs: Any) -> Mapping[str, Any]:
    from mscc_simulation.mscc_endpoint_runtime import (
        run_endpoint_rpt_and_prepare,
    )

    return run_endpoint_rpt_and_prepare(*args, **kwargs)


def _context_record(context: Any) -> dict[str, Any]:
    seven_d = getattr(context, "seven_d_log10_values", ())
    return {
        "cell_id": getattr(context, "cell_id", None),
        "rpt_cycle": getattr(context, "rpt_cycle", None),
        "source_phase": getattr(context, "source_phase", None),
        "source_status": getattr(context, "source_status", None),
        "model_time_s": _optional_number(getattr(context, "model_time_s", None)),
        "seven_d_log10_values": [float(value) for value in tuple(seven_d or ())],
        "sei_reference_thickness_m": _optional_number(
            getattr(context, "sei_reference_thickness_m", None)
        ),
        "soc_zero_anchor_discharge_capacity_ah": _optional_number(
            getattr(context, "soc_zero_anchor_discharge_capacity_ah", None)
        ),
        "parameter_truth_available": False,
    }


def _compact_corrected(corrected: Any) -> dict[str, Any] | None:
    if corrected is None:
        return None
    return {
        "state_kind": getattr(corrected, "state_kind", None),
        "delta_particle_lithium_mol": _optional_number(
            getattr(corrected, "delta_particle_lithium_mol", None)
        ),
        "inventories_before": _jsonable(
            getattr(corrected, "inventories_before", None)
        ),
        "inventories_after": _jsonable(
            getattr(corrected, "inventories_after", None)
        ),
        "provenance": _jsonable(getattr(corrected, "provenance", None)),
    }


def _compact_rpt_record(workflow: Mapping[str, Any]) -> dict[str, Any]:
    rpt = workflow.get("rpt")
    if not isinstance(rpt, Mapping):
        rpt = {}
    qv_diag = workflow.get("qv_diagnostic")
    delta_cap = workflow.get("anchor_delta_capacity_ah")
    if delta_cap is None and isinstance(qv_diag, Mapping):
        delta_cap = qv_diag.get("model_capacity_ah")
    if delta_cap is None:
        delta_cap = workflow.get("anchor")
    record = {
        "status": workflow.get("status"),
        "failure_message": workflow.get("failure_message"),
        "anchor_discharge_capacity_ah": _optional_number(workflow.get("anchor")),
        "anchor_delta_capacity_ah": _optional_number(delta_cap),
        "model_time_s": _optional_number(workflow.get("model_time_s")),
        "qv_diagnostic": _jsonable(qv_diag),
        "corrected": _compact_corrected(workflow.get("corrected")),
        "corrected_handoff_delta": _jsonable(
            workflow.get("corrected_handoff_delta")
        ),
        "engine_candidate_handoff_rebind": _jsonable(
            workflow.get("engine_candidate_handoff_rebind")
        ),
        "rpt_status": rpt.get("status"),
        "rpt_completed_model_time_s": _optional_number(
            rpt.get("completed_model_time_s")
        ),
        "rpt_failure_message": rpt.get("failure_message"),
        "parameter_truth_available": False,
    }
    if workflow.get("equation_diagnostic") is not None:
        record["equation_diagnostic"] = _jsonable(workflow["equation_diagnostic"])
        record["equation_diagnostic_reservoir_injection"] = _jsonable(
            workflow.get("equation_diagnostic_reservoir_injection")
        )
    return record


def _write_not_attempted_cycles(
    output_dir: Path,
    schedule: tuple[tuple[float, float, float, float], ...],
    *,
    reason: str,
    writer: Callable[[str | Path, Any], None],
) -> list[dict[str, Any]]:
    entries = []
    for index, action in enumerate(schedule):
        cycle_number = index + 1
        path = _cycle_path(output_dir, DEFAULT_CYCLE_PREFIX, cycle_number)
        entry = {
            "cycle_number": cycle_number,
            "action": [float(value) for value in action],
            "status": "not_attempted",
            "reason": reason,
            "result_path": path.name,
            "engine_state": None,
        }
        writer(path, entry)
        entries.append(
            {
                "cycle_number": cycle_number,
                "action": entry["action"],
                "status": entry["status"],
                "reason": reason,
                "result_path": path.name,
            }
        )
    return entries


def _base_summary(
    context: Any,
    schedule: tuple[tuple[float, float, float, float], ...],
) -> dict[str, Any]:
    return {
        "status": "running",
        "purpose": "endpoint_long_run_multi_cycle_mscc",
        "checkpoint": _context_record(context),
        "action_schedule": [list(action) for action in schedule],
        "expected_cycles": len(schedule),
        "attempted_cycles": 0,
        "completed_cycles": 0,
        "failed_cycles": 0,
        "not_attempted_cycles": 0,
        "rpt_tail_status": "not_attempted",
        "preparation_status": "not_attempted",
        "anchor_discharge_capacity_ah": None,
        "model_time_s": None,
        "cycles": [],
        "first_failure": None,
        "final_engine_state": None,
        "parameter_truth_available": False,
        "scientific_verdict_enabled": False,
        "long_run_physical_validation": False,
    }


def run_continuation_from_context(
    checkpoint: Any,
    context: Any,
    *,
    target: ContinuationTarget,
    action_schedule: Sequence[Sequence[float]],
    output_dir: str | Path,
    chain_runner: Callable[..., Mapping[str, Any]] | None = None,
    writer: Callable[[str | Path, Any], None] | None = None,
    run_terminal_0p1c_diagnostic: bool = False,
    terminal_0p1c_observation_qv: Any | None = None,
    run_terminal_nominal_rpt: bool = False,
    terminal_rpt_cycle: int | None = None,
    terminal_rpt_reference: Mapping[str, Any] | None = None,
    terminal_rpt_method_contract: Mapping[str, Any] | None = None,
    terminal_checkpoint_dir: str | Path | None = None,
    terminal_nominal_rpt_qv: Any | None = None,
    rpt_tail_filename: str = RPT_TAIL_FILENAME,
    run_per_cycle_capacity_measurement: bool = False,
    capacity_measurement_observation_qv: Any | None = None,
    capacity_measurement_repeats: int = 1,
    capacity_measurement_reference: Mapping[str, Any] | None = None,
    capacity_measurement_rpt_cycle: int | None = None,
    capacity_measurement_method_contract: Mapping[str, Any] | None = None,
    run_start_only_capacity_measurement: bool = False,
    require_reload_capacity_within_5mah: bool = False,
    stop_after_reload_capacity_check: bool = False,
) -> dict[str, Any]:
    """Run the RPT tail, 0.5C preparation, MSCC schedule, and optional 0.1C check.

    The chain runner is the only scientific step: it applies the existing
    endpoint correction and runs the RPT tail. If it fails, the engine is
    never prepared and no cycle is attempted. If preparation fails, no cycle
    is attempted. Every branch writes a summary and never retries.
    """
    if not isinstance(target, ContinuationTarget):
        raise TypeError("target must be a ContinuationTarget")
    if run_terminal_0p1c_diagnostic and run_terminal_nominal_rpt:
        raise ValueError(
            "run_terminal_0p1c_diagnostic and run_terminal_nominal_rpt cannot both be True"
        )
    if run_terminal_nominal_rpt:
        if terminal_rpt_cycle is None or terminal_rpt_reference is None or terminal_rpt_method_contract is None:
            raise ValueError(
                "run_terminal_nominal_rpt requires terminal_rpt_cycle, terminal_rpt_reference, and terminal_rpt_method_contract"
            )
    if not isinstance(run_per_cycle_capacity_measurement, bool):
        raise ValueError("run_per_cycle_capacity_measurement must be boolean")
    if not isinstance(run_start_only_capacity_measurement, bool):
        raise ValueError("run_start_only_capacity_measurement must be boolean")
    if run_start_only_capacity_measurement and run_per_cycle_capacity_measurement:
        raise ValueError("start-only and per-cycle capacity measurements are mutually exclusive")
    if run_start_only_capacity_measurement and not run_terminal_nominal_rpt:
        raise ValueError("start-only capacity measurement requires terminal nominal RPT")
    if run_start_only_capacity_measurement and (
        capacity_measurement_reference is None
        or capacity_measurement_rpt_cycle is None
        or capacity_measurement_method_contract is None
    ):
        raise ValueError("start-only capacity measurement requires terminal RPT reference, cycle, and method contract")
    if not isinstance(require_reload_capacity_within_5mah, bool):
        raise ValueError("require_reload_capacity_within_5mah must be boolean")
    if not isinstance(stop_after_reload_capacity_check, bool):
        raise ValueError("stop_after_reload_capacity_check must be boolean")
    if isinstance(capacity_measurement_repeats, bool) or not isinstance(capacity_measurement_repeats, int) or capacity_measurement_repeats < 1:
        raise ValueError("capacity_measurement_repeats must be a positive integer")
    tail_filename = str(rpt_tail_filename)
    if not tail_filename or Path(tail_filename).name != tail_filename:
        raise ValueError(f"rpt_tail_filename must be a bare filename: {rpt_tail_filename!r}")
    schedule = normalize_action_schedule(action_schedule)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write = writer or write_json_atomic
    chain = chain_runner or _default_chain_runner
    summary = _base_summary(context, schedule)
    summary["capacity_measurement_enabled"] = run_per_cycle_capacity_measurement
    summary["start_only_capacity_measurement_enabled"] = run_start_only_capacity_measurement
    summary["capacity_measurement_repeats"] = capacity_measurement_repeats
    summary["capacity_measurement_series"] = []
    summary["capacity_measurement_expected_points"] = len(schedule) + 1
    if run_start_only_capacity_measurement:
        summary["capacity_measurement_expected_points"] = 2
        summary["capacity_measurement_point_cycles"] = [0, len(schedule)]
    summary["reload_capacity_gate_enabled"] = require_reload_capacity_within_5mah

    try:
        workflow = chain(
            target.request,
            forward=target.forward,
            accessible_fraction=target.accessible_fraction,
            reference=target.reference,
            rpt_run_kwargs=dict(target.rpt_run_kwargs),
            engine_kwargs=dict(target.engine_kwargs),
        )
    except Exception as exc:
        tail_record = {
            "status": "exception",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "parameter_truth_available": False,
        }
        write(output / tail_filename, tail_record)
        summary.update(
            status="rpt_failed",
            rpt_tail_status="exception",
            first_failure={
                "status": "exception",
                "failure_message": tail_record["failure_message"],
                "traceback": tail_record["traceback"],
            },
        )
        summary["cycles"] = _write_not_attempted_cycles(
            output, schedule, reason="rpt_tail_failed", writer=write
        )
        summary["not_attempted_cycles"] = len(schedule)
        write(output / SUMMARY_FILENAME, summary)
        return summary

    tail_record = _compact_rpt_record(workflow)
    write(output / tail_filename, tail_record)
    summary["rpt_tail_status"] = tail_record["status"]
    summary["anchor_discharge_capacity_ah"] = tail_record[
        "anchor_discharge_capacity_ah"
    ]
    summary["baseline_0p1c_discharge_capacity_ah"] = (
        tail_record["anchor_delta_capacity_ah"]
        if tail_record.get("anchor_delta_capacity_ah") is not None
        else tail_record["anchor_discharge_capacity_ah"]
    )
    summary["model_time_s"] = tail_record["model_time_s"]
    if tail_record["status"] != "completed":
        summary["status"] = "rpt_failed"
        summary["first_failure"] = {
            "status": tail_record["status"],
            "failure_message": tail_record["failure_message"],
            "traceback": None,
        }
        summary["cycles"] = _write_not_attempted_cycles(
            output, schedule, reason="rpt_tail_failed", writer=write
        )
        summary["not_attempted_cycles"] = len(schedule)
        write(output / SUMMARY_FILENAME, summary)
        return summary

    if require_reload_capacity_within_5mah:
        from mscc_simulation.capacity_metrics import capacity_error_ah, passes_capacity_tolerance

        request_qv = getattr(target.request, "observation_qv", None)
        observed_capacity_ah = None
        try:
            qv = np.asarray(request_qv, dtype=np.float64)
            if qv.shape == (100, 2) and np.isfinite(qv).all():
                observed_capacity_ah = float(qv[-1, 0]) * 3.5
        except (TypeError, ValueError):
            observed_capacity_ah = None
        model_capacity_ah = tail_record.get("anchor_delta_capacity_ah")
        if observed_capacity_ah is None or not isinstance(model_capacity_ah, (int, float)):
            summary.update(
                status="reload_capacity_failed",
                reload_capacity_observed_ah=observed_capacity_ah,
                reload_capacity_model_ah=model_capacity_ah,
                reload_capacity_error_ah=None,
                first_failure={
                    "status": "reload_capacity_unavailable",
                    "failure_message": "reload capacity gate requires finite start Q-V and model capacity",
                    "traceback": None,
                },
            )
        else:
            reload_error_decimal = capacity_error_ah(model_capacity_ah, observed_capacity_ah)
            reload_error = None if reload_error_decimal is None else float(reload_error_decimal)
            summary.update(
                reload_capacity_observed_ah=observed_capacity_ah,
                reload_capacity_model_ah=float(model_capacity_ah),
                reload_capacity_error_ah=reload_error,
            )
            if reload_error is None or not passes_capacity_tolerance(
                model_capacity_ah, observed_capacity_ah
            ):
                summary.update(
                    status="reload_capacity_failed",
                    first_failure={
                        "status": "reload_capacity_exceeds_5mah",
                        "failure_message": f"reload capacity error {reload_error:.9g} Ah is outside the strict 5 mAh gate",
                        "traceback": None,
                    },
                )
        if summary["status"] == "reload_capacity_failed":
            summary["cycles"] = _write_not_attempted_cycles(
                output, schedule, reason="reload_capacity_gate_failed", writer=write
            )
            summary["not_attempted_cycles"] = len(schedule)
            write(output / SUMMARY_FILENAME, summary)
            return summary

    if stop_after_reload_capacity_check:
        summary.update(
            status="hot_load_only_completed",
            hot_load_only=True,
            preparation_status="not_attempted",
            attempted_cycles=0,
            completed_cycles=0,
            failed_cycles=0,
            not_attempted_cycles=len(schedule),
            cycles=_write_not_attempted_cycles(
                output, schedule, reason="hot_load_only", writer=write
            ),
        )
        write(output / SUMMARY_FILENAME, summary)
        return summary

    engine = workflow.get("engine")
    if engine is None:
        summary["status"] = "rpt_failed"
        summary["first_failure"] = {
            "status": "missing_engine",
            "failure_message": "RPT tail completed without an MSCC engine",
            "traceback": None,
        }
        summary["cycles"] = _write_not_attempted_cycles(
            output, schedule, reason="rpt_tail_failed", writer=write
        )
        summary["not_attempted_cycles"] = len(schedule)
        write(output / SUMMARY_FILENAME, summary)
        return summary

    try:
        prepared = _result_record(engine.prepare_from_rpt_endpoint())
    except Exception as exc:
        prepared = {
            "status": "exception",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    write(output / PREPARATION_FILENAME, prepared)
    summary["preparation_status"] = prepared.get("status")
    if prepared.get("status") != "completed":
        summary["status"] = "preparation_failed"
        summary["first_failure"] = {
            "status": prepared.get("status"),
            "failure_message": prepared.get("failure_message"),
            "traceback": prepared.get("traceback"),
        }
        summary["cycles"] = _write_not_attempted_cycles(
            output, schedule, reason="preparation_failed", writer=write
        )
        summary["not_attempted_cycles"] = len(schedule)
        write(output / SUMMARY_FILENAME, summary)
        return summary

    capacity_anchor = (
        summary.get("baseline_0p1c_discharge_capacity_ah")
        if summary.get("baseline_0p1c_discharge_capacity_ah") is not None
        else summary.get("anchor_discharge_capacity_ah")
    )
    if run_per_cycle_capacity_measurement:
        initial_measurement = _run_capacity_measurement_on_forks(
            engine,
            cycle_number=0,
            output_dir=output,
            observation_qv=capacity_measurement_observation_qv,
            anchor_discharge_capacity_ah=capacity_anchor,
            repeats=capacity_measurement_repeats,
            nominal_rpt_reference=capacity_measurement_reference,
            nominal_rpt_cycle=capacity_measurement_rpt_cycle,
            nominal_rpt_method_contract=capacity_measurement_method_contract,
            full_nominal_rpt=False,
            writer=write,
        )
        summary["capacity_measurement_series"].append(initial_measurement)
    elif run_start_only_capacity_measurement:
        initial_measurement = _run_capacity_measurement_on_forks(
            engine,
            cycle_number=0,
            output_dir=output,
            observation_qv=capacity_measurement_observation_qv,
            anchor_discharge_capacity_ah=capacity_anchor,
            repeats=capacity_measurement_repeats,
            nominal_rpt_reference=capacity_measurement_reference,
            nominal_rpt_cycle=capacity_measurement_rpt_cycle,
            nominal_rpt_method_contract=capacity_measurement_method_contract,
            full_nominal_rpt=False,
            writer=write,
        )
        summary["capacity_measurement_series"].append(initial_measurement)

    def _measure_after_cycle(
        cycle_number: int,
        active_engine: Any,
        _cycle_record: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        return _run_capacity_measurement_on_forks(
            active_engine,
            cycle_number=cycle_number,
            output_dir=output,
            observation_qv=capacity_measurement_observation_qv,
            anchor_discharge_capacity_ah=capacity_anchor,
            repeats=(
                capacity_measurement_repeats
                if cycle_number == len(schedule)
                else 1
            ),
            nominal_rpt_reference=capacity_measurement_reference,
            nominal_rpt_cycle=capacity_measurement_rpt_cycle,
            nominal_rpt_method_contract=capacity_measurement_method_contract,
            full_nominal_rpt=(cycle_number == len(schedule)),
            writer=write,
        )

    cycle_summary = run_mscc_cycle_schedule(
        engine,
        schedule,
        output_dir=output,
        writer=write,
        on_cycle_complete=_measure_after_cycle if run_per_cycle_capacity_measurement else None,
    )
    summary.update(
        status=(
            "completed" if cycle_summary["status"] == "completed" else "cycle_failed"
        ),
        attempted_cycles=cycle_summary["attempted_cycles"],
        completed_cycles=cycle_summary["completed_cycles"],
        failed_cycles=cycle_summary["failed_cycles"],
        not_attempted_cycles=cycle_summary["not_attempted_cycles"],
        first_failure=cycle_summary["first_failure"],
        cycles=cycle_summary["cycles"],
        final_engine_state=cycle_summary["final_engine_state"],
    )
    if run_per_cycle_capacity_measurement:
        summary["capacity_measurement_series"].extend(
            cycle["capacity_measurement"]
            for cycle in cycle_summary["cycles"]
            if isinstance(cycle.get("capacity_measurement"), Mapping)
        )
        measured = summary["capacity_measurement_series"]
        summary["capacity_measurement_completed_points"] = sum(
            item.get("status") == "completed" for item in measured
        )
        summary["capacity_measurement_status"] = (
            "completed"
            if len(measured) == summary["capacity_measurement_expected_points"]
            and all(item.get("status") == "completed" for item in measured)
            else "incomplete"
        )
        write(output / CAPACITY_MEASUREMENT_SUMMARY_FILENAME, {
            "schema_version": 1,
            "purpose": "post_mscc_0p1c_capacity_measurement_series",
            "expected_points": summary["capacity_measurement_expected_points"],
            "completed_points": summary["capacity_measurement_completed_points"],
            "status": summary["capacity_measurement_status"],
            "series": summary["capacity_measurement_series"],
            "full_nominal_rpt_complete": False,
            "checkpoint_exported": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        })
    if run_terminal_0p1c_diagnostic and summary["status"] == "completed":
        try:
            diag = _jsonable(
                engine.run_0p1c_capacity_qv_diagnostic(
                    observation_qv=terminal_0p1c_observation_qv,
                    anchor_discharge_capacity_ah=(
                        summary.get("baseline_0p1c_discharge_capacity_ah")
                        if summary.get("baseline_0p1c_discharge_capacity_ah") is not None
                        else summary.get("anchor_discharge_capacity_ah")
                    ),
                )
            )
        except Exception as exc:
            diag = {
                "status": "exception",
                "failure_message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        write(output / TERMINAL_DIAGNOSTIC_FILENAME, diag)
        qv_block = diag.get("qv_summary")
        summary["terminal_0p1c_diagnostic"] = {
            "status": diag.get("status"),
            "terminal_reason": diag.get("terminal_reason"),
            "discharge_capacity_ah": diag.get("discharge_capacity_ah"),
            "nominal_soh": diag.get("nominal_soh"),
            "soh_vs_anchor": diag.get("soh_vs_anchor"),
            "encoded_qv_rmse": (
                qv_block.get("encoded_qv_rmse")
                if isinstance(qv_block, Mapping)
                else None
            ),
            "charge_time_s": diag.get("charge_time_s"),
            "discharge_time_s": diag.get("discharge_time_s"),
            "model_time_s": diag.get("model_time_s"),
            "result_path": TERMINAL_DIAGNOSTIC_FILENAME,
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        summary["post_0p1c_diagnostic_engine_state"] = engine_state_snapshot(engine)
        if diag.get("status") != "completed":
            summary["status"] = "diagnostic_failed"
            summary["first_failure"] = {
                "status": diag.get("status"),
                "failure_message": diag.get("failure_message"),
                "traceback": diag.get("traceback"),
                "result_path": TERMINAL_DIAGNOSTIC_FILENAME,
            }
    if run_terminal_nominal_rpt and summary["status"] == "completed":
        try:
            nominal_rpt = _jsonable(
                engine.run_nominal_rpt_and_export_checkpoint(
                    rpt_cycle=int(terminal_rpt_cycle),
                    reference=terminal_rpt_reference,
                    method_contract=terminal_rpt_method_contract,
                    checkpoint_dir=terminal_checkpoint_dir,
                    observation_qv=terminal_nominal_rpt_qv,
                    anchor_discharge_capacity_ah=(
                        summary.get("baseline_0p1c_discharge_capacity_ah")
                        if summary.get("baseline_0p1c_discharge_capacity_ah") is not None
                        else summary.get("anchor_discharge_capacity_ah")
                    ),
                )
            )
        except Exception as exc:
            nominal_rpt = {
                "status": "exception",
                "full_rpt_protocol_complete": False,
                "checkpoint_exported": False,
                "checkpoint_path": None,
                "failure_message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        write(output / TERMINAL_NOMINAL_RPT_FILENAME, nominal_rpt)
        qv_block = nominal_rpt.get("qv_summary")
        summary["terminal_nominal_rpt"] = {
            "status": nominal_rpt.get("status"),
            "rpt_cycle": nominal_rpt.get("rpt_cycle"),
            "full_rpt_protocol_complete": nominal_rpt.get("full_rpt_protocol_complete"),
            "checkpoint_exported": nominal_rpt.get("checkpoint_exported"),
            "checkpoint_path": nominal_rpt.get("checkpoint_path"),
            "discharge_capacity_ah": nominal_rpt.get("discharge_capacity_ah"),
            "nominal_soh": nominal_rpt.get("nominal_soh"),
            "soh_vs_anchor": nominal_rpt.get("soh_vs_anchor"),
            "encoded_qv_rmse": (
                qv_block.get("encoded_qv_rmse")
                if isinstance(qv_block, Mapping)
                else None
            ),
            "model_time_s": nominal_rpt.get("model_time_s"),
            "result_path": TERMINAL_NOMINAL_RPT_FILENAME,
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        summary["post_nominal_rpt_engine_state"] = engine_state_snapshot(engine)
        if nominal_rpt.get("status") != "completed":
            summary["status"] = "terminal_nominal_rpt_failed"
            summary["first_failure"] = {
                "status": nominal_rpt.get("status"),
                "failure_message": nominal_rpt.get("failure_message"),
                "traceback": nominal_rpt.get("traceback"),
                "result_path": TERMINAL_NOMINAL_RPT_FILENAME,
            }
    if run_start_only_capacity_measurement:
        if isinstance(summary.get("terminal_nominal_rpt"), Mapping):
            terminal_measurement = _write_start_only_terminal_measurement(
                output_dir=output,
                cycle_number=len(schedule),
                nominal_rpt=nominal_rpt,
                writer=write,
            )
            summary["capacity_measurement_series"].append(terminal_measurement)
        measured = summary["capacity_measurement_series"]
        summary["capacity_measurement_completed_points"] = sum(
            item.get("status") == "completed" for item in measured
        )
        summary["capacity_measurement_status"] = (
            "completed"
            if len(measured) == 2 and all(item.get("status") == "completed" for item in measured)
            else "incomplete"
        )
        write(
            output / CAPACITY_MEASUREMENT_SUMMARY_FILENAME,
            {
                "schema_version": 1,
                "purpose": "post_mscc_start_and_terminal_capacity_measurement",
                "expected_points": 2,
                "point_cycles": [0, len(schedule)],
                "completed_points": summary["capacity_measurement_completed_points"],
                "status": summary["capacity_measurement_status"],
                "series": summary["capacity_measurement_series"],
                "full_nominal_rpt_complete": bool(
                    measured and measured[-1].get("full_nominal_rpt_complete") is True
                ),
                "checkpoint_exported": bool(
                    measured and measured[-1].get("checkpoint_exported") is True
                ),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
        )
    write(output / SUMMARY_FILENAME, summary)
    return summary


def run_endpoint_continuation(
    *,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    action_schedule: Sequence[Sequence[float]],
    assemble: Callable[[Any, Any], ContinuationTarget],
    checkpoint_loader: Callable[[str | Path], Any] | None = None,
    context_factory: Callable[[Any], Any] | None = None,
    chain_runner: Callable[..., Mapping[str, Any]] | None = None,
    writer: Callable[[str | Path, Any], None] | None = None,
    run_terminal_0p1c_diagnostic: bool = False,
    terminal_0p1c_observation_qv: Any | None = None,
    run_terminal_nominal_rpt: bool = False,
    terminal_rpt_cycle: int | None = None,
    terminal_rpt_reference: Mapping[str, Any] | None = None,
    terminal_rpt_method_contract: Mapping[str, Any] | None = None,
    terminal_checkpoint_dir: str | Path | None = None,
    terminal_nominal_rpt_qv: Any | None = None,
    rpt_tail_filename: str = RPT_TAIL_FILENAME,
    run_per_cycle_capacity_measurement: bool = False,
    capacity_measurement_observation_qv: Any | None = None,
    capacity_measurement_repeats: int = 1,
    capacity_measurement_reference: Mapping[str, Any] | None = None,
    capacity_measurement_rpt_cycle: int | None = None,
    capacity_measurement_method_contract: Mapping[str, Any] | None = None,
    require_reload_capacity_within_5mah: bool = False,
    run_start_only_capacity_measurement: bool = False,
    stop_after_reload_capacity_check: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint, assemble one corrected target, and run the schedule."""
    if not callable(assemble):
        raise TypeError("assemble must be a callable target builder")
    checkpoint, context = load_endpoint_continuation_context(
        checkpoint_path,
        checkpoint_loader=checkpoint_loader,
        context_factory=context_factory,
    )
    target = assemble(checkpoint, context)
    if not isinstance(target, ContinuationTarget):
        raise TypeError("assemble must return a ContinuationTarget")
    return run_continuation_from_context(
        checkpoint,
        context,
        target=target,
        action_schedule=action_schedule,
        output_dir=output_dir,
        chain_runner=chain_runner,
        writer=writer,
        run_terminal_0p1c_diagnostic=run_terminal_0p1c_diagnostic,
        terminal_0p1c_observation_qv=terminal_0p1c_observation_qv,
        run_terminal_nominal_rpt=run_terminal_nominal_rpt,
        terminal_rpt_cycle=terminal_rpt_cycle,
        terminal_rpt_reference=terminal_rpt_reference,
        terminal_rpt_method_contract=terminal_rpt_method_contract,
        terminal_checkpoint_dir=terminal_checkpoint_dir,
        terminal_nominal_rpt_qv=terminal_nominal_rpt_qv,
        rpt_tail_filename=rpt_tail_filename,
        run_per_cycle_capacity_measurement=run_per_cycle_capacity_measurement,
        capacity_measurement_observation_qv=capacity_measurement_observation_qv,
        capacity_measurement_repeats=capacity_measurement_repeats,
        capacity_measurement_reference=capacity_measurement_reference,
        capacity_measurement_rpt_cycle=capacity_measurement_rpt_cycle,
        capacity_measurement_method_contract=capacity_measurement_method_contract,
        require_reload_capacity_within_5mah=require_reload_capacity_within_5mah,
        run_start_only_capacity_measurement=run_start_only_capacity_measurement,
        stop_after_reload_capacity_check=stop_after_reload_capacity_check,
    )
