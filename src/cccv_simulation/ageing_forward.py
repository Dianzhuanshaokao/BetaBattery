"""Single-cycle Joule MJ1 forward execution with the registered 7D DFN.

The caller supplies a complete MJ1 ParameterValues set, 7D prior coordinates,
solver, and state provenance. This module does not infer the RPT100 state from
an 11D posterior or apply the external Li2025 electrolyte-reservoir update.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import logging
import math
import traceback
from typing import Any, Sequence

import numpy as np

CELL_ID = 1
PROTOCOL_CODE = "DMMMM"
NOMINAL_CAPACITY_AH = 3.5
RPT_CONDITIONING_CYCLES = (100, 200, 300, 400)
RPT_DISCHARGE_CYCLES = (100, 200, 300, 400, 500)
FIRST_M_CYCLE_BY_RPT = {100: 101, 200: 201, 300: 301, 400: 401}
M_CYCLE_RANGE = (101, 500)
RPT100_EFFECTIVE_FULL_CHARGE_EVENT = "rpt100_effective_full_charge_state"
RPT100_EFFECTIVE_STATE_SEMANTICS = (
    "rpt100_effective_state_plus_explicit_7d_degradation_initial_conditions"
)
INITIAL_DEAD_LITHIUM_PARAMETER = "Initial negative dead lithium concentration [mol.m-3]"
PARAMETER_VALUES_STATE_KIND = "parameter_values_initial_conditions"
PYBAMM_SOLUTION_STATE_KIND = "pybamm_solution"
RPT100_FULL_DISCHARGE_COMPLETE_EVENT = "rpt100_full_discharge_complete"
M_CYCLE_COMPLETE_EVENT = "m_cycle_complete"
DEFAULT_MAX_STEP_DURATION = "48 hours"

_M_CYCLE_PHASES = ("CC1", "CV1", "CC2", "CV2", "discharge_CC", "discharge_CV")
_RPT_DISCHARGE_PHASES = ("RPT_discharge_CC", "RPT_discharge_CV")
_RPT_MODE_RATES = [0.1, 0.5]


class NamedForwardEventError(RuntimeError):
    """Raised internally when a nominal CC/CV event did not complete."""


def _solver_error_callback(
    pybamm_module: Any,
    *,
    progress_callback=None,
    forward_cycle_number=None,
    specs=(),
    capture_idaklu_failure_context: bool = False,
) -> Any:
    """Create a callback recorder without importing PyBaMM at module import time."""

    if type(capture_idaklu_failure_context) is not bool:
        raise TypeError("capture_idaklu_failure_context must be a bool")

    callback_base = pybamm_module.callbacks.Callback

    class SolverErrorRecorder(callback_base):
        def __init__(self):
            self.exception: Exception | None = None
            self.event: dict[str, Any] | None = None
            self.progress_callback_exception: Exception | None = None
            self.progress_callback_error: dict[str, str] | None = None
            self.active_step: dict[str, Any] | None = None
            self.last_ended_step: dict[str, Any] | None = None

        @staticmethod
        def _log_value(value: Any) -> Any:
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (tuple, list)):
                return [SolverErrorRecorder._log_value(item) for item in value]
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            return str(value)

        @staticmethod
        def _json_value(value: Any) -> Any:
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, Mapping):
                return {
                    str(key): SolverErrorRecorder._json_value(item)
                    for key, item in value.items()
                }
            if isinstance(value, (tuple, list)):
                return [SolverErrorRecorder._json_value(item) for item in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            return str(value)

        def _step_metadata(self, logs: Mapping[str, Any]) -> dict[str, Any]:
            step_number = self._json_value(logs.get("step number"))
            experiment_cycle_number = self._json_value(logs.get("cycle number"))
            step_index = None
            if (
                isinstance(step_number, list)
                and step_number
                and isinstance(step_number[0], int)
                and not isinstance(step_number[0], bool)
            ):
                candidate_index = step_number[0] - 1
                if 0 <= candidate_index < len(specs):
                    step_index = candidate_index
            step_spec = specs[step_index] if step_index is not None else None
            return {
                "experiment_cycle_number": experiment_cycle_number,
                "step_number": step_number,
                "step_index": step_index,
                "phase": (
                    self._json_value(step_spec.get("phase"))
                    if step_spec is not None
                    else None
                ),
                "step_spec": self._json_value(step_spec) if step_spec is not None else None,
            }

        def _emit_progress(self, event_name: str, logs: Mapping[str, Any]) -> None:
            if progress_callback is None:
                return
            event = {"event": event_name}
            if forward_cycle_number is not None:
                event["forward_cycle_number"] = self._json_value(forward_cycle_number)
            fields = {
                "cycle number": "experiment_cycle_number",
                "step number": "step_number",
                "step operating conditions": "step_operating_conditions",
                "step duration": "step_duration",
                "elapsed time": "elapsed_time",
            }
            # Simulation reuses logs: only step-end refreshes experiment time.
            if event_name == "solver_step_ended":
                fields["experiment time"] = "experiment_time"
            for source, target in fields.items():
                if source in logs:
                    event[target] = self._json_value(logs[source])

            step_metadata = self._step_metadata(logs)
            event["step_index"] = step_metadata["step_index"]
            event["phase"] = step_metadata["phase"]
            event["step_spec"] = step_metadata["step_spec"]

            if event_name == "pybamm_experiment_solver_error" and self.event is not None:
                event["exception_type"] = self.event["exception_type"]
                event["exception_message"] = self.event["exception_message"]

            try:
                progress_callback(event)
            except Exception as exc:
                self.progress_callback_exception = exc
                self.progress_callback_error = {
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback": "".join(
                        traceback.format_exception(type(exc), exc, exc.__traceback__)
                    ),
                }
                logging.getLogger(__name__).exception(
                    "PyBaMM progress callback failed while publishing %s",
                    event_name,
                )
                raise

        def on_step_start(self, logs: Mapping[str, Any]) -> None:
            self.active_step = self._step_metadata(logs)
            self._emit_progress("solver_step_started", logs)

        def on_step_end(self, logs: Mapping[str, Any]) -> None:
            self._emit_progress("solver_step_ended", logs)
            self.last_ended_step = self._step_metadata(logs)
            self.active_step = None

        def on_experiment_error(self, logs: Mapping[str, Any]) -> None:
            error = logs.get("error")
            if isinstance(error, Exception):
                self.exception = error
                exception_type = type(error).__name__
                exception_message = str(error)
                error_traceback = error.__traceback__
                formatted_traceback = (
                    "".join(traceback.format_exception(
                        type(error), error, error_traceback
                    ))
                    if error_traceback is not None
                    else None
                )
            else:
                fallback = RuntimeError(
                    "PyBaMM experiment-error callback did not provide logs['error']"
                )
                self.exception = fallback
                exception_type = "unknown"
                exception_message = str(fallback)
                formatted_traceback = None

            fields = {
                "cycle number": "cycle_number",
                "step number": "step_number",
                "step operating conditions": "step_operating_conditions",
                "step duration": "step_duration",
                "elapsed time": "elapsed_time",
                "experiment time": "experiment_time",
            }
            metadata = {
                target: self._log_value(logs[source])
                for source, target in fields.items()
                if source in logs
            }
            self.event = {
                "event": "pybamm_experiment_solver_error",
                "exception_type": exception_type,
                "exception_message": exception_message,
                "traceback": formatted_traceback,
                **metadata,
            }
            solver_error_type = getattr(pybamm_module, "SolverError", None)
            if (
                capture_idaklu_failure_context
                and isinstance(solver_error_type, type)
                and isinstance(error, solver_error_type)
            ):
                try:
                    from cccv_simulation.idaklu_diagnostic import (
                        summarize_idaklu_failure,
                    )

                    self.event["idaklu_failure_context"] = summarize_idaklu_failure(
                        error, pybamm_module
                    )
                except Exception as diagnostic_error:
                    self.event["idaklu_failure_context_error"] = {
                        "exception_type": type(diagnostic_error).__name__,
                        "exception_message": str(diagnostic_error)[:200],
                    }
            self._emit_progress("pybamm_experiment_solver_error", logs)

    return SolverErrorRecorder()


def _cycle_number(value: Any, allowed: range | tuple[int, ...], name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result not in allowed:
        raise ValueError(f"{name} must be one of {allowed}")
    return result


def _provenance_text(record: Mapping[str, Any], key: str, label: str) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} must be a non-empty string")


def _rpt100_parameter_state_provenance(value: Any, *, cell_id: int = CELL_ID, rpt_cycle: int = 100) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("explicit RPT100 effective full-charge state provenance is required")
    required = {
        "cell_id": cell_id,
        "rpt_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_effective_full_charge_state",
        "state_kind": PARAMETER_VALUES_STATE_KIND,
        "state_semantics": f"rpt{rpt_cycle}_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True,
    }
    if any(value.get(key) != expected for key, expected in required.items()):
        raise ValueError("RPT100 state must identify the explicit 11D-effective plus 7D initial state")
    _provenance_text(value, "source", "RPT100 state provenance")
    return dict(value)


def _rpt_full_charge_solution_provenance(value: Any, rpt_cycle: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("explicit RPT full-charge PyBaMM Solution provenance is required")
    required = {
        "cell_id": CELL_ID,
        "rpt_cycle": rpt_cycle,
        "completed_event": f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
        "protocol_code": PROTOCOL_CODE,
        "state_kind": PYBAMM_SOLUTION_STATE_KIND,
    }
    if any(value.get(key) != expected for key, expected in required.items()):
        raise ValueError(f"starting state must identify the completed RPT{rpt_cycle} full-charge event")
    _provenance_text(value, "source", "RPT full-charge provenance")
    return dict(value)


def _contains_counterfactual_marker(value: Any) -> bool:
    """Recognize counterfactual markers in state and checkpoint records."""
    if isinstance(value, Mapping):
        return (
            value.get("is_counterfactual") is True
            or value.get("nominal_history_matched") is False
            or value.get("protocol_mode") == "counterfactual_cccv"
            or value.get("upstream_protocol_mode") == "counterfactual_cccv"
            or value.get("checkpoint_origin") == "counterfactual_simulated"
            or value.get("scope") == "counterfactual_simulated"
            or value.get("counterfactual_protocol_code") is not None
            or any(_contains_counterfactual_marker(item) for item in value.values())
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_counterfactual_marker(item) for item in value)
    return False


def _m_cycle_start_provenance(
    value: Any,
    cycle_number: int,
    *,
    cell_id: int = CELL_ID,
    protocol_code: str = "M",
    history_code: str = PROTOCOL_CODE,
    allow_counterfactual_transition: bool = False,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("explicit M-cycle starting-state provenance is required")
    if not allow_counterfactual_transition and _contains_counterfactual_marker(value):
        raise ValueError("counterfactual provenance cannot enter the nominal M-cycle continuation path")
    if value.get("cell_id") != cell_id or value.get("state_kind") != PYBAMM_SOLUTION_STATE_KIND:
        raise ValueError("M-cycle start must be an explicit cell PyBaMM Solution")
    previous_cycle = value.get("completed_cycle")
    if isinstance(previous_cycle, bool) or not isinstance(previous_cycle, (int, np.integer)):
        raise ValueError("starting-state completed_cycle must be an integer")
    previous_cycle = int(previous_cycle)
    rates = value.get("completed_mode_rates")
    rates_list = list(rates) if isinstance(rates, (list, tuple)) else None

    if (
        allow_counterfactual_transition
        and value.get("scope") == "counterfactual_simulated"
        and value.get("protocol_mode") == "counterfactual_cccv"
        and value.get("is_counterfactual") is True
    ):
        expected_next = previous_cycle + 1
        if cycle_number != expected_next:
            raise ValueError(f"counterfactual RPT{previous_cycle} state can start cycle {expected_next}, not {cycle_number}")
        if (
            value.get("completed_event") != f"rpt{previous_cycle}_two_mode_protocol_complete"
            or value.get("full_rpt_protocol_complete") is not True
            or rates_list != _RPT_MODE_RATES
            or value.get("next_m_cycle") != expected_next
        ):
            raise ValueError(f"counterfactual RPT{previous_cycle} state must identify a completed two-mode simulated RPT")
    elif previous_cycle in RPT_CONDITIONING_CYCLES:
        expected_next = FIRST_M_CYCLE_BY_RPT[previous_cycle]
        is_conditioned_anchor = value.get("conditioned_prefix_not_simulated") is True
        expected_scope = (
            f"conditioned_rpt{previous_cycle}_tail" if is_conditioned_anchor else "full_nominal_rpt"
        )
        expected_step_count = 74 if is_conditioned_anchor else 144
        expected_batch_count = 20 if is_conditioned_anchor else 38
        if cycle_number != expected_next:
            raise ValueError(f"RPT{previous_cycle} state can start M cycle {expected_next}, not {cycle_number}")
        if (
            value.get("completed_event") != f"rpt{previous_cycle}_two_mode_protocol_complete"
            or value.get("protocol_code") != history_code
            or value.get("full_rpt_protocol_complete") is not True
            or rates_list != _RPT_MODE_RATES
            or value.get("next_m_cycle") != expected_next
            or value.get("scope") != expected_scope
            or value.get("conditioned_prefix_not_simulated") is not is_conditioned_anchor
            or value.get("source_matched") is not False
        ):
            raise ValueError(f"RPT{previous_cycle} state must identify a completed two-mode RPT")
        if (
            isinstance(value.get("expected_step_count"), bool)
            or not isinstance(value.get("expected_step_count"), (int, np.integer))
            or value.get("expected_step_count") != expected_step_count
            or isinstance(value.get("completed_step_count"), bool)
            or not isinstance(value.get("completed_step_count"), (int, np.integer))
            or value.get("completed_step_count") != expected_step_count
            or isinstance(value.get("expected_batch_count"), bool)
            or not isinstance(value.get("expected_batch_count"), (int, np.integer))
            or value.get("expected_batch_count") != expected_batch_count
            or isinstance(value.get("completed_batch_count"), bool)
            or not isinstance(value.get("completed_batch_count"), (int, np.integer))
            or value.get("completed_batch_count") != expected_batch_count
        ):
            raise ValueError(f"RPT{previous_cycle} state has incomplete two-mode RPT counts")
        _provenance_text(value, "reference_id", f"RPT{previous_cycle} provenance")
    elif allow_counterfactual_transition:
        from cccv_simulation.rpt_protocol import _valid_continuous_cycle_provenance

        if (
            previous_cycle != cycle_number - 1
            or value.get("completed_event") != M_CYCLE_COMPLETE_EVENT
            or (value.get("protocol_code") not in ("M", "D", "H")
                and not _valid_continuous_cycle_provenance(value))
        ):
            raise ValueError(f"cycle {cycle_number} must continue from the preceding completed counterfactual cycle")
    elif (
        previous_cycle != cycle_number - 1
        or value.get("completed_event") != M_CYCLE_COMPLETE_EVENT
        or value.get("protocol_code") != protocol_code
    ):
        raise ValueError(f"cycle {cycle_number} must continue from the preceding completed cycle")
    _provenance_text(value, "source", "M-cycle starting-state provenance")
    return dict(value)


def _rpt_batch_contract(value: Any, *, allow_beyond_rpt500: bool = False) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("batch must be an entry from nominal_rpt_batch_plan")
    batch = dict(value)
    required = ("rpt_cycle", "batch_index", "mode_c_rate", "kind", "reference_id", "steps")
    missing = [key for key in required if key not in batch]
    if missing:
        raise ValueError(f"RPT batch is missing required fields: {missing}")
    if allow_beyond_rpt500:
        raw_cycle = batch["rpt_cycle"]
        if isinstance(raw_cycle, bool) or not isinstance(raw_cycle, (int, np.integer)) or int(raw_cycle) < 100 or int(raw_cycle) % 100 != 0:
            raise ValueError("beyond-RPT500 batch.rpt_cycle must be a positive multiple of 100")
        batch["rpt_cycle"] = int(raw_cycle)
    else:
        batch["rpt_cycle"] = _cycle_number(
            batch["rpt_cycle"], RPT_DISCHARGE_CYCLES, "batch.rpt_cycle"
        )
    index = batch["batch_index"]
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("batch.batch_index must be a nonnegative integer")
    batch["batch_index"] = int(index)
    rate = float(batch["mode_c_rate"])
    if not math.isfinite(rate) or rate not in _RPT_MODE_RATES:
        raise ValueError("batch.mode_c_rate must be the registered 0.1C or 0.5C")
    batch["mode_c_rate"] = rate
    if batch["kind"] not in ("pulse_point", "full_charge", "full_discharge"):
        raise ValueError("batch.kind must identify a pulse point, full charge or full discharge")
    _provenance_text(batch, "reference_id", "RPT batch")
    steps = batch["steps"]
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("batch.steps must be a non-empty ordered sequence")
    for step in steps:
        if not isinstance(step, Mapping) or not isinstance(step.get("phase"), str) or not step["phase"]:
            raise ValueError("each RPT batch step must have a named phase")
    if batch["kind"] == "pulse_point":
        soc_index = batch.get("soc_index")
        if (
            isinstance(soc_index, bool)
            or not isinstance(soc_index, (int, np.integer))
            or not 0 <= soc_index < 17
        ):
            raise ValueError("pulse-point batches require an SOC index in [0, 16]")
        batch["soc_index"] = int(soc_index)
    return batch


def _rpt_batch_start_provenance(
    value: Any, batch: Mapping[str, Any], *, incoming_protocol_mode: str = "m_cycle",
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("explicit RPT batch starting-state provenance is required")
    if incoming_protocol_mode != "counterfactual_cccv" and _contains_counterfactual_marker(value):
        raise ValueError("counterfactual provenance cannot enter a nominal RPT batch")
    _provenance_text(value, "source", "RPT batch starting-state provenance")
    cycle = int(batch["rpt_cycle"])
    batch_index = int(batch["batch_index"])
    cell_id = batch.get("cell_id", CELL_ID)
    history_code = batch.get("history_code", PROTOCOL_CODE)
    anchor_discharge = (
        batch_index == 0
        and batch.get("kind") == "full_discharge"
        and batch.get("mode_c_rate") == 0.1
    )
    allowed_kinds = {PYBAMM_SOLUTION_STATE_KIND}
    if anchor_discharge:
        allowed_kinds.add("explicit_endpoint_state_correction")
    if value.get("cell_id") != cell_id or value.get("state_kind") not in allowed_kinds:
        raise ValueError("RPT batch start must be an explicit cell 1 PyBaMM Solution")

    if anchor_discharge:
        if (value.get("rpt_cycle") != cycle
                or value.get("completed_event") != f"rpt{cycle}_full_charge_after_soc_pulses"):
            raise ValueError("RPT anchor must identify the matching full-charge state")
        return dict(value)
    if batch_index == 0:
        if incoming_protocol_mode == "counterfactual_cccv":
            from cccv_simulation.rpt_protocol import _valid_continuous_cycle_provenance

            if (
                value.get("completed_cycle") != cycle
                or value.get("completed_event") != M_CYCLE_COMPLETE_EVENT
                or (value.get("protocol_code") not in ("M", "D", "H")
                    and not _valid_continuous_cycle_provenance(value))
            ):
                raise ValueError(f"counterfactual RPT{cycle} batch 0 requires a completed explicit CCCV cycle {cycle} state")
        elif (
            value.get("completed_cycle") != cycle
            or value.get("completed_event") != M_CYCLE_COMPLETE_EVENT
            or value.get("protocol_code") != history_code[cycle // 100 - 1]
        ):
            raise ValueError(f"RPT{cycle} batch 0 must start from the completed M{cycle} state")
    elif (
        value.get("rpt_cycle") != cycle
        or value.get("completed_cycle") != cycle
        or value.get("completed_event") != f"rpt{cycle}_batch_complete"
        or value.get("protocol_code") != history_code
        or value.get("batch_index") != batch_index - 1
        or value.get("reference_id") != batch["reference_id"]
        or value.get("full_rpt_protocol_complete") is not False
        or value.get("next_m_cycle") is not None
    ):
        raise ValueError("RPT batch must continue from the immediately preceding batch")
    return dict(value)


def _duration_guard(value: Any) -> str | float:
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("max_step_duration must be a positive time string or seconds")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("max_step_duration must be a positive time string or seconds")
    return result


class JouleMj1SevenDForward:
    """Reusable runner for one RPT discharge or one nominal cell 1 M cycle.

    ``full_parameter_values`` is assembled by the caller; 7D coordinates are
    applied through :func:`build_li2025_7d_dfn`. The solver is explicit. A
    completed result's ``continuation_solution`` and provenance are the inputs
    for the next cycle.
    """

    def __init__(
        self,
        *,
        full_parameter_values: Any,
        log10_7d_parameters: Sequence[float] | Mapping[str, float],
        solver: Any,
        max_step_duration: str | float = DEFAULT_MAX_STEP_DURATION,
        var_pts: Mapping[str, int] | None = None,
        electrolyte_wetting_fraction: float | None = None,
        electrolyte_reaction_area_feedback: bool = False,
        progress_callback=None,
        capture_idaklu_failure_context: bool = False,
        step_stderr_context: Mapping[str, Any] | None = None,
        step_stderr_callback=None,
        reuse_step_runtime: bool = False,
        reuse_audit_model: bool = False,
        step_runtime_cache=None,
    ) -> None:
        if step_stderr_context is None:
            if step_stderr_callback is not None:
                raise ValueError("step_stderr_context and step_stderr_callback must be supplied together")
        elif not isinstance(step_stderr_context, Mapping) or not step_stderr_context:
            raise TypeError("step_stderr_context must be a nonempty identity mapping")
        elif not callable(step_stderr_callback):
            raise TypeError("step_stderr_callback must be callable when observation is enabled")
        import pybamm
        from identification_7d.prior import build_li2025_7d_dfn
        from cccv_simulation.step_runtime_cache import StepRuntimeCache

        if type(reuse_step_runtime) is not bool or type(reuse_audit_model) is not bool:
            raise TypeError("runtime reuse switches must be booleans")
        if step_runtime_cache is not None and not isinstance(step_runtime_cache, StepRuntimeCache):
            raise TypeError("step_runtime_cache must be a StepRuntimeCache or None")
        if step_runtime_cache is not None and not (reuse_step_runtime or reuse_audit_model):
            raise ValueError("a runtime cache requires at least one reuse switch")

        self.pybamm = pybamm
        self.reuse_step_runtime = reuse_step_runtime
        self.reuse_audit_model = reuse_audit_model
        self.step_runtime_cache = step_runtime_cache
        if (reuse_step_runtime or reuse_audit_model) and self.step_runtime_cache is None:
            self.step_runtime_cache = StepRuntimeCache()
        self._runtime_log10_7d_parameters = log10_7d_parameters
        if solver is None or not callable(getattr(solver, "step", None)):
            raise TypeError("solver must be an explicit PyBaMM solver with a step method")
        if isinstance(full_parameter_values, pybamm.ParameterValues):
            base_values = full_parameter_values.copy()
        elif isinstance(full_parameter_values, Mapping) and full_parameter_values:
            base_values = pybamm.ParameterValues(dict(full_parameter_values))
        else:
            raise TypeError("full_parameter_values must be a complete PyBaMM ParameterValues set")
        self._runtime_full_parameter_values = (
            base_values.copy() if (reuse_step_runtime or reuse_audit_model) else None
        )

        self.model, values = build_li2025_7d_dfn(base_values, log10_7d_parameters)
        if electrolyte_reaction_area_feedback and electrolyte_wetting_fraction is None:
            raise ValueError("reaction-area wetting requires an explicit wetting fraction")
        self.electrolyte_reaction_area_feedback = bool(electrolyte_reaction_area_feedback)
        self.electrolyte_wetting_fraction = None
        if electrolyte_wetting_fraction is not None:
            from cccv_simulation.wetting import (
                WETTING_INPUT,
                build_joule_mj1_transport_wetting_dfn,
                require_wetting_fraction,
            )

            self.electrolyte_wetting_fraction = require_wetting_fraction(
                electrolyte_wetting_fraction
            )
            self.model = build_joule_mj1_transport_wetting_dfn(
                reaction_area_feedback=self.electrolyte_reaction_area_feedback
            )
            self._wetting_inputs = {WETTING_INPUT: self.electrolyte_wetting_fraction}
        else:
            self._wetting_inputs = None
        self.parameter_values = (
            values if isinstance(values, pybamm.ParameterValues) else pybamm.ParameterValues(values)
        )
        self.initial_dead_lithium_concentration_mol_m3 = self._wire_explicit_dead_lithium_state()
        try:
            capacity = float(self.parameter_values["Nominal cell capacity [A.h]"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("7D ParameterValues must define nominal cell capacity") from exc
        if not math.isclose(capacity, NOMINAL_CAPACITY_AH, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"cell 1 nominal capacity must be {NOMINAL_CAPACITY_AH:g} Ah")
        if var_pts is not None and (
            not isinstance(var_pts, Mapping)
            or not var_pts
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in var_pts.values())
        ):
            raise ValueError("var_pts must map model domains to positive integers")

        self.solver = solver
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")
        if type(capture_idaklu_failure_context) is not bool:
            raise TypeError("capture_idaklu_failure_context must be a bool")
        self.progress_callback = progress_callback
        self.capture_idaklu_failure_context = capture_idaklu_failure_context
        self.step_stderr_context = None if step_stderr_context is None else dict(step_stderr_context)
        self.step_stderr_callback = step_stderr_callback
        self.max_step_duration = _duration_guard(max_step_duration)
        self.var_pts = None if var_pts is None else dict(var_pts)
        self._simulations: dict[str, Any] = {}
        self._steps: dict[str, list[Any]] = {}

    def runtime_physics_options(self) -> dict[str, Any]:
        """Return every runner option that can change the discretised physics."""
        diagnostic = getattr(self, "equation_diagnostic", None)
        return {
            "positive_current_candidate": getattr(self, "positive_current_candidate", False),
            "material_volume_porosity_candidate": getattr(
                self, "material_volume_porosity_candidate", False
            ),
            "equation_diagnostic": diagnostic,
            "model_option_overrides": getattr(diagnostic, "model_option_overrides", None),
            "submodel_hook": getattr(diagnostic, "submodel_hook", None),
            "metal_porosity_lambda": getattr(self, "metal_porosity_lambda", 1.0),
            "metal_porosity_reference_profile": getattr(
                self, "metal_porosity_reference_profile", None
            ),
            "negative_jtot_atol_a_m2": getattr(self, "negative_jtot_atol_a_m2", None),
            "negative_jtot_atol_allow_cv": getattr(self, "negative_jtot_atol_allow_cv", False),
            "negative_jtot_atol_mesh_aware": getattr(
                self, "negative_jtot_atol_mesh_aware", False
            ),
            "volume_diagnostic": getattr(self, "volume_diagnostic", False),
            "volume_diagnostic_fraction": (
                getattr(getattr(self, "handoff", None), "target_fraction", None)
                if getattr(self, "volume_diagnostic", False)
                else None
            ),
            "builder": "joule_mj1_wetted_domain_dfn",
        }

    def runtime_context_key(self) -> str:
        if self.step_runtime_cache is None:
            raise RuntimeError("runtime context requested while runtime reuse is disabled")
        return self.step_runtime_cache.context_key(
            parameter_values={
                "full_parameter_values": self._runtime_full_parameter_values,
                "effective_parameter_values": self.parameter_values,
            },
            log10_7d_parameters=self._runtime_log10_7d_parameters,
            solver=self.solver,
            var_pts=self.var_pts,
            physics_options=self.runtime_physics_options(),
        )

    def _wire_explicit_dead_lithium_state(self) -> float:
        """Replace PyBaMM 26.4.3's hard-coded dead-Li zero initial condition."""
        if INITIAL_DEAD_LITHIUM_PARAMETER not in self.parameter_values.keys():
            raise ValueError(
                f"full ParameterValues must supply {INITIAL_DEAD_LITHIUM_PARAMETER!r}; "
                "the built-in zero dead-lithium state is not accepted"
            )
        try:
            value = float(self.parameter_values[INITIAL_DEAD_LITHIUM_PARAMETER])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{INITIAL_DEAD_LITHIUM_PARAMETER!r} must be a finite scalar") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{INITIAL_DEAD_LITHIUM_PARAMETER!r} must be finite and nonnegative")

        matches = [
            variable
            for variable in self.model.initial_conditions
            if getattr(variable, "name", None) == "Negative dead lithium concentration [mol.m-3]"
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "7D DFN must expose exactly one negative dead-lithium initial condition; "
                "refusing to use PyBaMM's default"
            )
        self.model.initial_conditions[matches[0]] = self.pybamm.Parameter(
            INITIAL_DEAD_LITHIUM_PARAMETER
        )
        expression = self.model.initial_conditions[matches[0]]
        if not isinstance(expression, self.pybamm.Parameter) or expression.name != INITIAL_DEAD_LITHIUM_PARAMETER:
            raise RuntimeError("explicit dead-lithium initial condition did not replace PyBaMM's zero")
        return value

    def run_rpt_discharge_conditioning(
        self,
        *,
        rpt_cycle: int,
        starting_state_provenance: Mapping[str, Any],
        starting_solution: Any | None = None,
    ) -> dict[str, Any]:
        """Run the legacy single 0.1C full-cell discharge substep.

        RPT100 may start from ParameterValues initial conditions only with the
        explicit effective-state provenance contract. This method does not run
        the two-mode RPT pulse/charge sequence and cannot release an M cycle.
        """
        if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 0:
            raise ValueError("rpt_cycle must be a non-negative integer")
        if rpt_cycle == 100 and starting_solution is None:
            provenance = _rpt100_parameter_state_provenance(starting_state_provenance)
        else:
            provenance = _rpt_full_charge_solution_provenance(
                starting_state_provenance, rpt_cycle
            )
            self._require_solution(starting_solution, "starting_solution")

        from data_processing.mj1_raw_qv import rpt_mode_spec_list as rpt_mode_list

        specs = rpt_mode_list()[0]["full_discharge_steps"]
        phases = tuple(spec["phase"] for spec in specs)
        if phases != _RPT_DISCHARGE_PHASES:
            raise RuntimeError("published RPT discharge phase contract changed")
        completion = {
            "cell_id": CELL_ID,
            "completed_cycle": rpt_cycle,
            "rpt_cycle": rpt_cycle,
            "completed_event": (
                RPT100_FULL_DISCHARGE_COMPLETE_EVENT
                if rpt_cycle == 100
                else f"rpt{rpt_cycle}_full_discharge_complete"
            ),
            "protocol_code": PROTOCOL_CODE,
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "source": "joule_mj1_7d_forward.run_rpt_discharge_conditioning",
            "scope": "single_0p1c_discharge",
            "full_rpt_protocol_complete": False,
            "mode_c_rate": 0.1,
            "kind": "full_discharge",
            "next_m_cycle": None,
        }
        result = self._run(
            key=f"rpt{rpt_cycle}_discharge",
            phase="rpt_discharge_conditioning",
            cycle_number=rpt_cycle,
            protocol_code=PROTOCOL_CODE,
            specs=specs,
            starting_solution=starting_solution,
            starting_state_provenance=provenance,
            completion_provenance=completion,
        )
        result.update({
            "scope": "single_0p1c_discharge",
            "full_rpt_protocol_complete": False,
        })
        return result

    def run_rpt_batch(
        self,
        *,
        batch: Mapping[str, Any],
        starting_solution: Any,
        starting_state_provenance: Mapping[str, Any],
        incoming_protocol_mode: str = "m_cycle",
        allow_beyond_rpt500: bool = False,
    ) -> dict[str, Any]:
        """Run one explicitly planned, nominal RPT batch from a native state.

        The batch and its voltage thresholds come from
        ``nominal_rpt_batch_plan``. No preparation state or observed voltage is
        inferred here. A completed batch is not a completed two-mode RPT and
        cannot release an M cycle.
        """
        batch = _rpt_batch_contract(batch, allow_beyond_rpt500=allow_beyond_rpt500)
        self._require_solution(starting_solution, "starting_solution")
        provenance = _rpt_batch_start_provenance(
            starting_state_provenance, batch, incoming_protocol_mode=incoming_protocol_mode,
        )
        rpt_cycle = batch["rpt_cycle"]
        batch_index = batch["batch_index"]
        completion = {
            "cell_id": batch.get("cell_id", CELL_ID),
            "completed_cycle": rpt_cycle,
            "rpt_cycle": rpt_cycle,
            "completed_event": f"rpt{rpt_cycle}_batch_complete",
            "protocol_code": batch.get("history_code", PROTOCOL_CODE),
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "source": "joule_mj1_7d_forward.run_rpt_batch",
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "batch_index": batch_index,
            "mode_c_rate": batch["mode_c_rate"],
            "kind": batch["kind"],
            "reference_id": batch["reference_id"],
            "source_matched": False,
            "next_m_cycle": None,
        }
        if incoming_protocol_mode == "counterfactual_cccv":
            completion.update(is_counterfactual=True, protocol_mode="counterfactual_cccv")
        result = self._run(
            key=f"rpt{rpt_cycle}_batch_{batch_index}",
            phase="rpt_protocol_batch",
            cycle_number=rpt_cycle,
            protocol_code=batch.get("history_code", PROTOCOL_CODE),
            specs=batch["steps"],
            starting_solution=starting_solution,
            starting_state_provenance=provenance,
            completion_provenance=completion,
        )
        result.update({
            "batch": batch,
            "scope": "single_rpt_batch",
            "full_rpt_protocol_complete": False,
            "source_matched": False,
        })
        return result

    def run_m_cycle(
        self,
        *,
        cycle_number: int,
        starting_solution: Any,
        starting_state_provenance: Mapping[str, Any],
        cell_id: int = CELL_ID,
        protocol_code: str = "M",
        history_code: str = PROTOCOL_CODE,
        allow_counterfactual_transition: bool = False,
        continuous_action=None,
    ) -> dict[str, Any]:
        """Run one registered M/D/H cycle or an explicitly marked C1/V1 cycle."""
        if allow_counterfactual_transition:
            if isinstance(cycle_number, bool) or not isinstance(cycle_number, int) or cycle_number < 1:
                raise ValueError("cycle_number must be a positive integer")
        else:
            cycle_number = _cycle_number(
                cycle_number, range(M_CYCLE_RANGE[0], M_CYCLE_RANGE[1] + 1), "cycle_number"
            )
        self._require_solution(starting_solution, "starting_solution")
        provenance = _m_cycle_start_provenance(
            starting_state_provenance, cycle_number,
            cell_id=cell_id, protocol_code=protocol_code, history_code=history_code,
            allow_counterfactual_transition=allow_counterfactual_transition,
        )

        from cccv_simulation.rpt_protocol import (
            ContinuousCCCVAction,
            continuous_action_cycle_step_list,
            cycle_step_list,
        )

        if continuous_action is None:
            if protocol_code not in ("M", "D", "H"):
                raise ValueError("protocol_code must be M, D or H")
            specs = cycle_step_list(protocol_code)
        else:
            if not allow_counterfactual_transition:
                raise ValueError("continuous actions require an explicit counterfactual transition")
            if not isinstance(continuous_action, ContinuousCCCVAction):
                raise TypeError("continuous_action must be a ContinuousCCCVAction")
            if protocol_code != "CONTINUOUS":
                raise ValueError("continuous actions use the independent CONTINUOUS protocol identity")
            specs = continuous_action_cycle_step_list(continuous_action)
        phases = tuple(spec["phase"] for spec in specs)
        if phases != _M_CYCLE_PHASES:
            raise RuntimeError("published cycle phase contract changed")
        completion = {
            "cell_id": cell_id,
            "completed_cycle": cycle_number,
            "completed_event": M_CYCLE_COMPLETE_EVENT,
            "protocol_code": protocol_code,
            "state_kind": PYBAMM_SOLUTION_STATE_KIND,
            "source": "joule_mj1_7d_forward.run_m_cycle",
        }
        if allow_counterfactual_transition:
            completion.update(is_counterfactual=True, protocol_mode="counterfactual_cccv")
        if continuous_action is not None:
            completion["continuous_action"] = continuous_action.to_record()
        return self._run(
            key="m_cycle",
            phase="ageing_cycle",
            cycle_number=cycle_number,
            protocol_code=protocol_code,
            specs=specs,
            starting_solution=starting_solution,
            starting_state_provenance=provenance,
            completion_provenance=completion,
        )

    def _require_solution(self, solution: Any, name: str) -> None:
        if not isinstance(solution, self.pybamm.Solution) or isinstance(
            solution, self.pybamm.EmptySolution
        ):
            raise TypeError(f"{name} must be a non-empty explicit PyBaMM Solution")
        if np.asarray(solution.t).size == 0 or not getattr(solution, "all_models", None):
            raise ValueError(f"{name} must retain a solved state and originating model")
        source_options = getattr(solution.all_models[-1], "options", None)
        if source_options is not None and dict(source_options) != dict(self.model.options):
            raise ValueError(f"{name} was not produced with the registered 7D DFN options")

    def _make_steps(self, specs: Sequence[Mapping[str, Any]]) -> list[Any]:
        steps = []
        for spec in specs:
            phase = spec["phase"]
            control = spec["control"]
            termination_kind = spec.get("termination_kind")
            if control == "REST":
                duration_s = self._duration_step_seconds(spec)
                step = self.pybamm.step.rest(
                    duration=f"{duration_s:.15g} seconds",
                    description=phase,
                    tags=[phase],
                    skip_ok=False,
                )
            elif control == "CC" and termination_kind == "duration":
                duration_s = self._duration_step_seconds(spec)
                direction = spec["direction"]
                c_rate = float(spec["c_rate"])
                if not math.isfinite(c_rate) or c_rate <= 0:
                    raise ValueError(f"{phase} requires a positive finite C-rate")
                if direction not in ("charge", "discharge"):
                    raise ValueError(f"{phase} requires charge or discharge direction")
                nominal_current = c_rate * NOMINAL_CAPACITY_AH
                if "nominal_current_a" in spec and float(spec["nominal_current_a"]) != nominal_current:
                    raise ValueError(f"{phase} nominal current differs from its C-rate")
                step = self.pybamm.step.c_rate(
                    -c_rate if direction == "charge" else c_rate,
                    duration=f"{duration_s:.15g} seconds",
                    description=phase,
                    tags=[phase],
                    direction=direction,
                    skip_ok=False,
                )
            elif control == "CC":
                if termination_kind not in (None, "event"):
                    raise ValueError(f"{phase} has an unsupported CC termination kind")
                direction = spec["direction"]
                c_rate = float(spec["c_rate"])
                step = self.pybamm.step.c_rate(
                    -c_rate if direction == "charge" else c_rate,
                    duration=self.max_step_duration,
                    termination=f"{float(spec['until_voltage_v'])!r} V",
                    description=phase,
                    tags=[phase],
                    direction=direction,
                    skip_ok=False,
                )
            elif control == "CV":
                if termination_kind not in (None, "event"):
                    raise ValueError(f"{phase} has an unsupported CV termination kind")
                step = self.pybamm.step.voltage(
                    float(spec["voltage_v"]),
                    duration=self.max_step_duration,
                    termination=f"{float(spec['until_current_c_rate']):g}C",
                    description=phase,
                    tags=[phase],
                    direction=direction,
                    skip_ok=False,
                )
            else:
                raise ValueError(f"unknown control {control!r} for {phase}")
            if step.description != phase or phase not in step.tags:
                raise RuntimeError(f"failed to preserve named event {phase!r}")
            steps.append(step)
        return steps

    @staticmethod
    def _duration_step_seconds(spec: Mapping[str, Any]) -> float:
        phase = spec.get("phase", "duration step")
        if spec.get("termination_kind") != "duration":
            raise ValueError(f"{phase} requires termination_kind='duration'")
        value = spec.get("duration_s")
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{phase} duration_s must be a positive finite number")
        duration = float(value)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"{phase} duration_s must be a positive finite number")
        return duration

    def _simulation(self, key: str, specs: Sequence[Mapping[str, Any]]):
        if key in self._simulations:
            return self._simulations[key]
        steps = self._make_steps(specs)
        experiment = self.pybamm.Experiment([tuple(steps)])
        kwargs = {
            "model": self.model,
            "experiment": experiment,
            "parameter_values": self.parameter_values,
            "solver": self.solver,
        }
        if self.var_pts is not None:
            kwargs["var_pts"] = self.var_pts
        simulation = self.pybamm.Simulation(**kwargs)
        self._steps[key] = steps
        self._simulations[key] = simulation
        if getattr(self, "reuse_step_runtime", False):
            from cccv_simulation.step_runtime_cache import install_step_runtime_cache

            install_step_runtime_cache(
                simulation,
                cache=self.step_runtime_cache,
                context_key=self.runtime_context_key(),
                specs=specs,
                steps=steps,
                max_step_duration=self.max_step_duration,
            )
        return simulation

    def _new_cycle_steps(self, solution: Any, starting_solution: Any | None) -> list[Any]:
        if solution is None:
            return []
        cycles = list(getattr(solution, "cycles", None) or [])
        if starting_solution is None:
            old_count = 0
        else:
            old_count = len(list(getattr(starting_solution, "cycles", None) or [])) or 1
        if len(cycles) <= old_count:
            return []
        return list(getattr(cycles[-1], "steps", None) or [])

    def _expected_termination(self, step: Any) -> str:
        if len(step.termination) != 1:
            raise RuntimeError(f"named step {step.description!r} must have one termination event")
        event_name = step.termination[0].get_event_name(step)
        if not event_name:
            raise RuntimeError(f"named step {step.description!r} has no event name")
        return f"event: {event_name}"

    @staticmethod
    def _entries(step_solution: Any, variable: str) -> np.ndarray:
        try:
            values = np.asarray(step_solution[variable].entries, dtype=np.float64).reshape(-1)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"required PyBaMM variable {variable!r} is unavailable") from exc
        if values.size < 2 or not np.isfinite(values).all():
            raise ValueError(f"required PyBaMM variable {variable!r} is nonfinite or incomplete")
        return values

    def _step_evidence(self, spec: Mapping[str, Any], step: Any, step_solution: Any) -> dict[str, Any]:
        phase = spec["phase"]
        duration_termination = spec.get("termination_kind") == "duration"
        expected = "final time" if duration_termination else self._expected_termination(step)
        actual = str(getattr(step_solution, "termination", ""))
        record = {
            "phase": phase,
            "control": spec["control"],
            "direction": spec["direction"],
            "target": {
                "c_rate": spec.get("c_rate"),
                "voltage_v": spec.get("until_voltage_v", spec.get("voltage_v")),
                "current_cutoff_c_rate": spec.get("until_current_c_rate"),
                "duration_s": spec.get("duration_s"),
            },
            "expected_termination": expected,
            "actual_termination": actual,
            "event_completed": actual == expected,
        }
        if isinstance(step_solution, self.pybamm.EmptySolution):
            empty_duration_evidence = {}
            if duration_termination:
                expected_duration = self._duration_step_seconds(spec)
                expected_current = 0.0
                if spec["control"] == "CC":
                    expected_current = (
                        -1.0 if spec["direction"] == "charge" else 1.0
                    ) * float(spec["c_rate"]) * NOMINAL_CAPACITY_AH
                record["event_completed"] = False
                empty_duration_evidence = {
                    "duration_s": expected_duration,
                    "actual_duration_s": None,
                    "duration_matches": False,
                    "expected_current_a": expected_current,
                    "current_matches_expected": False,
                }
            return {
                **record,
                **empty_duration_evidence,
                "time_s": [],
                "terminal_voltage_v": [],
                "current_a": [],
                "discharge_capacity_ah": [],
                "discharge_capacity_change_ah": None,
                "throughput_capacity_ah": [],
                "throughput_capacity_change_ah": None,
            }

        time = np.asarray(step_solution.t, dtype=np.float64).reshape(-1)
        if time.size < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError(f"{phase} requires finite, increasing time samples")
        voltage = self._entries(step_solution, "Terminal voltage [V]")
        current = self._entries(step_solution, "Current [A]")
        capacity = self._entries(step_solution, "Discharge capacity [A.h]")
        throughput = self._entries(step_solution, "Throughput capacity [A.h]")
        if not (len(time) == len(voltage) == len(current) == len(capacity) == len(throughput)):
            raise ValueError(f"{phase} voltage/current/capacity sample lengths differ")
        duration_evidence = {}
        if duration_termination:
            expected_duration = self._duration_step_seconds(spec)
            actual_duration = float(time[-1] - time[0])
            roundoff_tolerance = (
                8 * np.finfo(np.float64).eps
                * max(1.0, abs(expected_duration), abs(float(time[0])), abs(float(time[-1])))
            )
            duration_matches = math.isclose(
                actual_duration, expected_duration, rel_tol=0.0, abs_tol=roundoff_tolerance
            )
            expected_current = 0.0
            if spec["control"] == "CC":
                expected_current = (
                    -1.0 if spec["direction"] == "charge" else 1.0
                ) * float(spec["c_rate"]) * NOMINAL_CAPACITY_AH
            current_matches = bool(np.all(
                np.abs(current - expected_current) <= (
                    8 * np.finfo(np.float64).eps * max(1.0, abs(expected_current))
                )
            ))
            duration_evidence = {
                "duration_s": expected_duration,
                "actual_duration_s": actual_duration,
                "duration_matches": duration_matches,
                "expected_current_a": expected_current,
                "current_matches_expected": current_matches,
            }
            record["event_completed"] = bool(
                actual == "final time" and duration_matches and current_matches
            )
        return {
            **record,
            **duration_evidence,
            "start_time_s": float(time[0]),
            "end_time_s": float(time[-1]),
            "start_voltage_v": float(voltage[0]),
            "end_voltage_v": float(voltage[-1]),
            "start_current_a": float(current[0]),
            "end_current_a": float(current[-1]),
            "discharge_capacity_change_ah": float(capacity[-1] - capacity[0]),
            "throughput_capacity_change_ah": float(throughput[-1] - throughput[0]),
            "time_s": time.tolist(),
            "terminal_voltage_v": voltage.tolist(),
            "current_a": current.tolist(),
            "discharge_capacity_ah": capacity.tolist(),
            "throughput_capacity_ah": throughput.tolist(),
        }

    @staticmethod
    def _partial_solution(simulation: Any, starting_solution: Any | None) -> Any:
        if simulation is not None:
            try:
                candidate = simulation.solution
            except Exception:
                candidate = getattr(simulation, "_solution", None)
            if candidate is not None:
                return candidate
        return starting_solution

    def _run(
        self,
        *,
        key: str,
        phase: str,
        cycle_number: int,
        protocol_code: str,
        specs: Sequence[Mapping[str, Any]],
        starting_solution: Any | None,
        starting_state_provenance: Mapping[str, Any],
        completion_provenance: Mapping[str, Any],
    ) -> dict[str, Any]:
        simulation = None
        solution = None
        failure: Exception | None = None
        solver_error_callback = _solver_error_callback(
            self.pybamm,
            progress_callback=getattr(self, "progress_callback", None),
            forward_cycle_number=cycle_number,
            specs=specs,
            capture_idaklu_failure_context=getattr(
                self, "capture_idaklu_failure_context", False
            ),
        )
        try:
            simulation = self._simulation(key, specs)
            kwargs = {"calc_esoh": False}
            # PyBaMM 26.4.3 adds its default LoggingCallback when this callback is
            # supplied, so the existing stderr diagnostics remain enabled.
            kwargs["callbacks"] = solver_error_callback
            if self._wetting_inputs is not None:
                kwargs["inputs"] = dict(self._wetting_inputs)
            if getattr(self, "reuse_step_runtime", False):
                from cccv_simulation.step_runtime_cache import remap_solution_to_discretised_y0

                runtime_inputs = dict(self._wetting_inputs or {})
                simulation.build_for_experiment(inputs=runtime_inputs)
                first_step = simulation.experiment.steps[0]
                built_model = simulation.steps_to_built_models[first_step.basic_repr()]
                source_for_y0 = getattr(self, "_runtime_source_solution", None)
                if source_for_y0 is None:
                    fresh_y0 = np.asarray(
                        built_model.concatenated_initial_conditions.evaluate(
                            inputs=runtime_inputs
                        ),
                        dtype=np.float64,
                    ).reshape(-1)
                else:
                    multiplier = getattr(self, "_runtime_electrolyte_multiplier", None)
                    if multiplier is None:
                        raise RuntimeError("runtime state refresh is missing the electrolyte multiplier")
                    fresh_y0 = remap_solution_to_discretised_y0(
                        source_for_y0,
                        built_model,
                        electrolyte_multiplier=multiplier,
                        inputs=runtime_inputs,
                    )
                if not np.isfinite(fresh_y0).all():
                    raise ValueError("fresh cached-step initial conditions are nonfinite")
                built_model.concatenated_initial_conditions = self.pybamm.Vector(
                    fresh_y0.reshape(-1, 1)
                )
            if starting_solution is not None:
                kwargs["starting_solution"] = starting_solution
            stderr_scope = nullcontext()
            if getattr(self, "step_stderr_context", None) is not None:
                from cccv_simulation.idaklu_diagnostic import observe_idaklu_step_stderr

                stderr_scope = observe_idaklu_step_stderr(
                    self.pybamm,
                    get_step_identity=lambda solver, args, kwargs: solver_error_callback.active_step,
                    publish_record=self.step_stderr_callback,
                    context_identity=self.step_stderr_context,
                )
            with stderr_scope:
                solution = simulation.solve(**kwargs)
        except Exception as exc:
            failure = exc
            solution = self._partial_solution(simulation, starting_solution)
        if solver_error_callback.exception is not None and (
            failure is None or failure is solver_error_callback.progress_callback_exception
        ):
            # Experiment.solve may report a later-step SolverError to callbacks,
            # return the accumulated partial Solution, and not raise to its caller.
            failure = solver_error_callback.exception

        solver_error_event = solver_error_callback.event
        failed_step_index = None
        failed_active_phase = None
        if solver_error_event is not None:
            step_number = solver_error_event.get("step_number")
            if (
                isinstance(step_number, list)
                and step_number
                and not isinstance(step_number[0], bool)
                and isinstance(step_number[0], int)
            ):
                step_index = step_number[0] - 1
                if isinstance(step_index, int) and 0 <= step_index < len(specs):
                    failed_step_index = step_index
                    failed_active_phase = specs[step_index]["phase"]
                    solver_error_event["failed_active_phase"] = failed_active_phase
                    solver_error_event["not_attempted_phases"] = [
                        spec["phase"] for spec in specs[step_index + 1 :]
                    ]
                else:
                    solver_error_event["failed_active_phase"] = None
                    solver_error_event["not_attempted_phases"] = None
            else:
                solver_error_event["failed_active_phase"] = None
                solver_error_event["not_attempted_phases"] = None

        active_step = solver_error_callback.active_step
        last_ended_step = solver_error_callback.last_ended_step
        if solver_error_event is not None and "step_number" in solver_error_event:
            failure_step_diagnostic = {
                "basis": (
                    "solver_error_callback_step_number"
                    if failed_step_index is not None
                    else "solver_error_callback_step_number_unmapped"
                ),
                "failed_step_index": failed_step_index,
                "failed_active_phase": failed_active_phase,
                "experiment_cycle_number": solver_error_event.get("cycle_number"),
                "step_number": solver_error_event.get("step_number"),
            }
        elif active_step is not None:
            if failed_step_index is None:
                failed_step_index = active_step["step_index"]
                failed_active_phase = active_step["phase"]
            failure_step_diagnostic = {
                "basis": (
                    "solver_error_callback_active_step_start"
                    if solver_error_event is not None and failed_step_index is not None
                    else "solver_error_callback_active_step_start_unmapped"
                    if solver_error_event is not None
                    else "unended_step_start"
                    if failed_step_index is not None
                    else "unended_step_start_unmapped"
                ),
                "failed_step_index": failed_step_index,
                "failed_active_phase": failed_active_phase,
                "experiment_cycle_number": active_step["experiment_cycle_number"],
                "step_number": active_step["step_number"],
            }
        elif solver_error_event is not None:
            failure_step_diagnostic = {
                "basis": "solver_error_callback_without_step_number",
                "failed_step_index": None,
                "failed_active_phase": None,
                "experiment_cycle_number": solver_error_event.get("cycle_number"),
                "step_number": None,
            }
        elif last_ended_step is not None:
            failure_step_diagnostic = {
                "basis": "last_step_ended_no_active_step",
                "failed_step_index": None,
                "failed_active_phase": None,
                "experiment_cycle_number": None,
                "step_number": None,
                "last_ended_step": {
                    "experiment_cycle_number": last_ended_step["experiment_cycle_number"],
                    "step_number": last_ended_step["step_number"],
                    "phase": last_ended_step["phase"],
                },
            }
        else:
            failure_step_diagnostic = {
                "basis": "no_step_start_observed",
                "failed_step_index": None,
                "failed_active_phase": None,
                "experiment_cycle_number": None,
                "step_number": None,
            }

        try:
            step_solutions = self._new_cycle_steps(solution, starting_solution)
        except Exception as exc:
            step_solutions = []
            if failure is None:
                failure = exc
        steps = self._steps.get(key, [])
        evidence = []
        for index, spec in enumerate(specs):
            if index >= len(steps) or index >= len(step_solutions):
                missing = {
                    "phase": spec["phase"],
                    "event_completed": False,
                    "actual_termination": "missing_step_solution",
                    "time_s": [],
                    "terminal_voltage_v": [],
                    "current_a": [],
                    "discharge_capacity_ah": [],
                    "discharge_capacity_change_ah": None,
                    "throughput_capacity_ah": [],
                    "throughput_capacity_change_ah": None,
                }
                if index == failed_step_index:
                    missing["actual_termination"] = "solver_error"
                    missing["execution_status"] = "failed_active_phase"
                elif (
                    failed_step_index is not None
                    and index > failed_step_index
                ):
                    missing["execution_status"] = "not_attempted"
                evidence.append(missing)
                continue
            try:
                evidence.append(self._step_evidence(spec, steps[index], step_solutions[index]))
            except Exception as exc:
                evidence.append({
                    "phase": spec["phase"],
                    "event_completed": False,
                    "actual_termination": str(getattr(step_solutions[index], "termination", "")),
                    "evidence_error": f"{type(exc).__name__}: {exc}",
                })
                if failure is None:
                    failure = exc

        if solver_error_event is not None:
            for index, row in enumerate(evidence):
                if index == failed_step_index:
                    row["event_completed"] = False
                    row["actual_termination"] = "solver_error"
                    row["execution_status"] = "failed_active_phase"
                elif failed_step_index is not None and index > failed_step_index:
                    row["event_completed"] = False
                    row["actual_termination"] = "not_attempted"
                    row["execution_status"] = "not_attempted"
        elif failure_step_diagnostic["basis"] in (
            "unended_step_start", "solver_error_callback_active_step_start",
        ):
            for index, row in enumerate(evidence):
                if index == failed_step_index:
                    row["event_completed"] = False
                    row["actual_termination"] = "forward_exception"
                    row["execution_status"] = "failed_active_phase"
                    row["diagnostic_basis"] = failure_step_diagnostic["basis"]
                elif index > failed_step_index:
                    row["event_completed"] = False
                    row["actual_termination"] = "not_attempted"
                    row["execution_status"] = "not_attempted"
        incomplete = [row["phase"] for row in evidence if not row.get("event_completed", False)]
        if len(step_solutions) != len(specs) or incomplete:
            if failure is None:
                failure = NamedForwardEventError(
                    f"{phase} incomplete: {len(step_solutions)}/{len(specs)} steps; "
                    f"events not reached={incomplete}"
                )
        completed = failure is None and len(evidence) == len(specs) and not incomplete
        if completed:
            failure_step_diagnostic = None
        failure_traceback = None
        failure_message = None
        if failure is not None:
            failure_message = f"{type(failure).__name__}: {failure}"
            if isinstance(failure, NamedForwardEventError):
                try:
                    raise failure
                except NamedForwardEventError:
                    failure_traceback = traceback.format_exc()
            else:
                failure_traceback = "".join(
                    traceback.format_exception(type(failure), failure, failure.__traceback__)
                )

        result = {
            "status": "completed" if completed else "failed",
            "cell_id": completion_provenance.get("cell_id", CELL_ID),
            "cycle_number": cycle_number,
            "phase": phase,
            "protocol_code": protocol_code,
            "step_results": evidence,
            "completed_event_count": sum(row.get("event_completed", False) for row in evidence),
            "all_named_events_completed": completed,
            "external_dryout_reservoir_update_applied": False,
            "transport_wetting_fraction_applied": self.electrolyte_wetting_fraction,
            "reaction_area_wetting_feedback_applied": self.electrolyte_reaction_area_feedback,
            "initial_dead_lithium_parameter": INITIAL_DEAD_LITHIUM_PARAMETER,
            "initial_dead_lithium_concentration_mol_m3": (
                self.initial_dead_lithium_concentration_mol_m3
            ),
            "starting_state_provenance": dict(starting_state_provenance),
            "continuation_state_provenance": dict(completion_provenance) if completed else None,
            "final_state": solution,
            "continuation_solution": solution if completed else None,
            "failure_message": failure_message,
            "failure_traceback": failure_traceback,
            "solver_error_event": solver_error_event,
            "failure_step_diagnostic": failure_step_diagnostic,
        }
        if solver_error_callback.progress_callback_error is not None:
            result["progress_callback_error"] = solver_error_callback.progress_callback_error
        return result
