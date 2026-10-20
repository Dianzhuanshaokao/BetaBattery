"""Strict model-side protocol and sampling contract for Joule MJ1 RPT pulses.

This module defines and diagnoses a supplied model run. It does not generate
an ageing waveform or infer hidden SOC/state/time from the released files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from typing import Any, Mapping

import numpy as np

from degradation.joule_mj1_protocol import pybamm_rpt_pulse_steps, rpt_mode_list


CELL_ID = 1
PROTOCOL_CODE = "DMMMM"
NOMINAL_CAPACITY_AH = 3.5
RPT_SOURCE_CYCLES = (0, 100, 200, 300, 400, 500)
OFFICIAL_DCIR_EXTRACTOR_CYCLES = (100, 200, 300, 400)
OFFICIAL_SOC_DEFINITION_ID = "official_v1.0.4_SOC_Data"
OFFICIAL_SOC_Q_PULSE_AH = 0.019344
PREPARATION_CHARGE_C_RATES = (0.1, 0.5)
NOMINAL_SOC_TARGETS_PCT = tuple(40.0 + 2.5 * i for i in range(17))
PULSE_C_RATE = 2.0
PULSE_CURRENT_A = PULSE_C_RATE * NOMINAL_CAPACITY_AH
PULSE_DURATION_S = 10.0
REST2_DURATION_S = 20.0 * 60.0

_REST1_DURATION_S_BY_C_RATE = {0.1: 10.0 * 60.0, 0.5: 30.0 * 60.0}
_OFFICIAL_SAMPLE_ROWS_ZERO_BASED_BY_C_RATE = {
    0.1: {"pre": 300, "pulse": 301},
    0.5: {"pre": 900, "pulse": 901},
}
_REQUIRED_EVENTS = (
    "charge_target_reached",
    "rest1_end_pulse_start",
    "pulse_end_10s",
    "rest2_end_20min",
)
_CORE_DCIR_EVENTS = _REQUIRED_EVENTS[:3]
_TIME_TOLERANCE_S = 1e-6
_STATE_MATCH_TOLERANCE_PCT = 0.005


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def _canonical_member(value: Any, values: tuple[float, ...], name: str) -> float:
    value = _finite_number(value, name)
    for candidate in values:
        if math.isclose(value, candidate, rel_tol=0.0, abs_tol=1e-9):
            return candidate
    raise ValueError(f"{name} must be one of {values}")


def _require_initial_state(initial_state: Any) -> None:
    if initial_state is None or isinstance(initial_state, (bool, str, bytes, Real)):
        raise ValueError("an explicit non-scalar model initial_state is required")
    if isinstance(initial_state, (Mapping, list, tuple)) and not initial_state:
        raise ValueError("model initial_state must not be empty")


def rpt_pulse_protocol_metadata() -> dict[str, Any]:
    """Return the source-backed cell 1 pulse protocol and comparison limits."""
    return {
        "cell_id": CELL_ID,
        "protocol_code": PROTOCOL_CODE,
        "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
        "rpt_source_cycles": RPT_SOURCE_CYCLES,
        "official_dcir_extractor_rpt_cycles": OFFICIAL_DCIR_EXTRACTOR_CYCLES,
        "comparison_eligible_rpt_cycles": OFFICIAL_DCIR_EXTRACTOR_CYCLES,
        "official_soc_definition_id": OFFICIAL_SOC_DEFINITION_ID,
        "official_soc_q_pulse_ah": OFFICIAL_SOC_Q_PULSE_AH,
        "soc_target_match_tolerance_pct": _STATE_MATCH_TOLERANCE_PCT,
        "soc_target_match_tolerance_basis": "half of official SOC_Data round(2) resolution",
        "preparation_charge_c_rates": PREPARATION_CHARGE_C_RATES,
        "nominal_soc_targets_pct": NOMINAL_SOC_TARGETS_PCT,
        "pulse_c_rate": PULSE_C_RATE,
        "pulse_direction": "discharge",
        "model_discharge_current_a": PULSE_CURRENT_A,
        "model_current_sign_convention": "positive_discharge_negative_charge",
        "pulse_duration_s": PULSE_DURATION_S,
        "rest1_duration_s_by_charge_c_rate": dict(_REST1_DURATION_S_BY_C_RATE),
        "rest2_duration_s": REST2_DURATION_S,
        "official_voltage_sample_rows_zero_based_by_charge_c_rate": {
            rate: rows.copy()
            for rate, rows in _OFFICIAL_SAMPLE_ROWS_ZERO_BASED_BY_C_RATE.items()
        },
        "official_delta_v_rule": "(V_pre - V_pulse) / 7 A",
        "official_pulse_sample_elapsed_time_verified": False,
        "exact_soc_lookup_cycles": OFFICIAL_DCIR_EXTRACTOR_CYCLES,
        "actual_soc_target_must_be_supplied": True,
        "model_initial_state_must_be_supplied": True,
        "model_sample_events": _REQUIRED_EVENTS,
        "model_event_sample_fields": {
            "charge_target_reached": ("time_s", "soc_pct", "soc_definition_id"),
            "rest1_end_pulse_start": (
                "time_s",
                "voltage_v",
                "rest1_interval_current_a",
                "soc_pct",
                "soc_definition_id",
            ),
            "pulse_end_10s": ("time_s", "voltage_v", "pulse_interval_current_a"),
            "rest2_end_20min": ("time_s", "rest2_interval_current_a"),
        },
        "model_pre_voltage_event": "rest1_end_pulse_start",
        "model_pulse_voltage_event": "pulse_end_10s",
        "source_sample_time_alignment_verified": False,
    }


@dataclass(frozen=True)
class ModelRPTPulseDefinition:
    """One model-side pulse target with its explicit incoming model state."""

    cell_id: int
    rpt_cycle: int
    preparation_charge_c_rate: float
    nominal_soc_target_pct: float
    actual_soc_target_pct: float
    soc_definition_id: str
    rest1_duration_s: float
    rest2_duration_s: float
    pulse_current_a: float
    pulse_duration_s: float
    official_sample_rows_zero_based: Mapping[str, int]
    initial_state: Any = field(repr=False, compare=False)

    @property
    def official_dcir_extractor_cycle(self) -> bool:
        return self.rpt_cycle in OFFICIAL_DCIR_EXTRACTOR_CYCLES

    def metadata(self) -> dict[str, Any]:
        """Return serializable qualification metadata, omitting model state."""
        return {
            "cell_id": self.cell_id,
            "rpt_cycle": self.rpt_cycle,
            "preparation_charge_c_rate": self.preparation_charge_c_rate,
            "nominal_soc_target_pct": self.nominal_soc_target_pct,
            "actual_soc_target_pct": self.actual_soc_target_pct,
            "soc_definition_id": self.soc_definition_id,
            "soc_target_match_tolerance_pct": _STATE_MATCH_TOLERANCE_PCT,
            "rest1_duration_s": self.rest1_duration_s,
            "rest2_duration_s": self.rest2_duration_s,
            "pulse_c_rate": PULSE_C_RATE,
            "pulse_current_a": self.pulse_current_a,
            "model_current_sign_convention": "positive_discharge_negative_charge",
            "pulse_duration_s": self.pulse_duration_s,
            "official_sample_rows_zero_based": dict(self.official_sample_rows_zero_based),
            "official_delta_v_rule": "(V_pre - V_pulse) / 7 A",
            "official_dcir_extractor_cycle": self.official_dcir_extractor_cycle,
            "source_actual_soc_lookup_available_for_cycle": self.official_dcir_extractor_cycle,
            "initial_state_supplied": True,
            "official_pulse_sample_elapsed_time_verified": False,
            "source_sample_time_alignment_verified": False,
        }

    @property
    def model_event_sequence(self) -> tuple[dict[str, Any], ...]:
        """Describe the pulse events; this is not an executable time history."""
        return (
            {
                "event": "charge_target_reached",
                "control": "CC",
                "direction": "charge",
                "charge_c_rate": self.preparation_charge_c_rate,
                "current_a": -self.preparation_charge_c_rate * NOMINAL_CAPACITY_AH,
                "target_soc_pct": self.actual_soc_target_pct,
            },
            {
                "event": "rest1_end_pulse_start",
                "control": "rest",
                "current_a": 0.0,
                "duration_s": self.rest1_duration_s,
            },
            {
                "event": "pulse_end_10s",
                "control": "CC",
                "direction": "discharge",
                "current_a": self.pulse_current_a,
                "duration_s": self.pulse_duration_s,
                "sample": "voltage_at_10s_endpoint",
            },
            {
                "event": "rest2_end_20min",
                "control": "rest",
                "current_a": 0.0,
                "duration_s": self.rest2_duration_s,
            },
        )


def build_model_rpt_pulse_definition(
    *,
    rpt_cycle: int,
    preparation_charge_c_rate: float,
    nominal_soc_target_pct: float,
    actual_soc_target_pct: float,
    soc_definition_id: str,
    initial_state: Any,
) -> ModelRPTPulseDefinition:
    """Build a strict pulse definition for one cell 1 RPT SOC target.

    The nominal SOC labels identify the 17 released columns. The actual SOC
    target and full model state must come from the caller; neither is derived
    from the nominal label, capacity, nor a synthetic state trajectory. The
    target uses the official v1.0.4 SOC correction and capacity basis.
    """
    if (
        isinstance(rpt_cycle, bool)
        or not isinstance(rpt_cycle, Integral)
        or rpt_cycle not in RPT_SOURCE_CYCLES
    ):
        raise ValueError(f"rpt_cycle must be one of {RPT_SOURCE_CYCLES}")
    charge_rate = _canonical_member(
        preparation_charge_c_rate,
        PREPARATION_CHARGE_C_RATES,
        "preparation_charge_c_rate",
    )
    nominal_soc = _canonical_member(
        nominal_soc_target_pct,
        NOMINAL_SOC_TARGETS_PCT,
        "nominal_soc_target_pct",
    )
    actual_soc = _finite_number(actual_soc_target_pct, "actual_soc_target_pct")
    if not 0.0 <= actual_soc <= 100.0:
        raise ValueError("actual_soc_target_pct must be within [0, 100]")
    if soc_definition_id != OFFICIAL_SOC_DEFINITION_ID:
        raise ValueError(f"soc_definition_id must be {OFFICIAL_SOC_DEFINITION_ID!r}")
    _require_initial_state(initial_state)

    return ModelRPTPulseDefinition(
        cell_id=CELL_ID,
        rpt_cycle=int(rpt_cycle),
        preparation_charge_c_rate=charge_rate,
        nominal_soc_target_pct=nominal_soc,
        actual_soc_target_pct=actual_soc,
        soc_definition_id=soc_definition_id,
        rest1_duration_s=_REST1_DURATION_S_BY_C_RATE[charge_rate],
        rest2_duration_s=REST2_DURATION_S,
        pulse_current_a=PULSE_CURRENT_A,
        pulse_duration_s=PULSE_DURATION_S,
        official_sample_rows_zero_based=_OFFICIAL_SAMPLE_ROWS_ZERO_BASED_BY_C_RATE[charge_rate].copy(),
        initial_state=initial_state,
    )


def _sample(event_samples: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    sample = event_samples[name]
    if not isinstance(sample, Mapping):
        raise ValueError(f"event sample {name!r} must be a mapping")
    return sample


def _sample_number(sample: Mapping[str, Any], field_name: str, event_name: str) -> float:
    if field_name not in sample:
        raise ValueError(f"event sample {event_name!r} is missing {field_name!r}")
    return _finite_number(sample[field_name], f"{event_name}.{field_name}")


def _require_duration(actual_s: float, expected_s: float, name: str) -> None:
    if not math.isclose(actual_s, expected_s, rel_tol=0.0, abs_tol=_TIME_TOLERANCE_S):
        raise ValueError(f"{name} duration must be {expected_s:g} s; received {actual_s:g} s")


def diagnose_model_rpt_pulse(
    definition: ModelRPTPulseDefinition,
    event_samples: Mapping[str, Any],
) -> dict[str, Any]:
    """Qualify supplied model event samples and calculate model-side DCIR.

    Event records follow ``rpt_pulse_protocol_metadata()``. Both SOC event
    values must use the registered official ``SOC_Data`` capacity correction,
    identified by ``soc_definition_id``. The 10 s endpoint is the model sample;
    the released official row pair has no verified elapsed-time identity, so a
    successful model diagnostic still does not claim exact sample alignment.
    """
    if not isinstance(definition, ModelRPTPulseDefinition):
        raise TypeError("definition must come from build_model_rpt_pulse_definition")
    _require_initial_state(definition.initial_state)
    if not isinstance(event_samples, Mapping):
        raise ValueError("event_samples must be a mapping of named model events")

    event_completion_flags = {name: name in event_samples for name in _REQUIRED_EVENTS}
    core_complete = all(event_completion_flags[name] for name in _CORE_DCIR_EVENTS)
    sequence_complete = all(event_completion_flags.values())
    result = definition.metadata()
    result.update(
        {
            "event_completion_flags": event_completion_flags,
            "dcir_voltage_samples_complete": core_complete,
            "full_pulse_sequence_complete": sequence_complete,
            "model_soc_pct": None,
            "model_soc_target_error_pct": None,
            "soc_target_match_tolerance_pct": _STATE_MATCH_TOLERANCE_PCT,
            "model_soc_target_matched": False,
            "v_pre_v": None,
            "v_pulse_10s_v": None,
            "delta_v_v": None,
            "resistance_ohm": None,
            "model_dcir_candidate_available": False,
            "source_sample_time_alignment_verified": False,
            "official_pulse_sample_elapsed_time_verified": False,
            "cross_source_dcir_likelihood_qualified": False,
        }
    )
    if not core_complete:
        return result

    charge = _sample(event_samples, "charge_target_reached")
    pre = _sample(event_samples, "rest1_end_pulse_start")
    pulse = _sample(event_samples, "pulse_end_10s")
    charge_time = _sample_number(charge, "time_s", "charge_target_reached")
    pre_time = _sample_number(pre, "time_s", "rest1_end_pulse_start")
    pulse_time = _sample_number(pulse, "time_s", "pulse_end_10s")
    charge_soc = _sample_number(charge, "soc_pct", "charge_target_reached")
    model_soc = _sample_number(pre, "soc_pct", "rest1_end_pulse_start")
    if charge.get("soc_definition_id") != definition.soc_definition_id:
        raise ValueError("charge-target SOC must use the official SOC_Data definition")
    if pre.get("soc_definition_id") != definition.soc_definition_id:
        raise ValueError("pulse-start SOC must use the official SOC_Data definition")
    pre_voltage = _sample_number(pre, "voltage_v", "rest1_end_pulse_start")
    pulse_voltage = _sample_number(pulse, "voltage_v", "pulse_end_10s")
    rest1_current = _sample_number(
        pre,
        "rest1_interval_current_a",
        "rest1_end_pulse_start",
    )
    pulse_current = _sample_number(pulse, "pulse_interval_current_a", "pulse_end_10s")

    _require_duration(
        pre_time - charge_time,
        definition.rest1_duration_s,
        "Rest1",
    )
    _require_duration(pulse_time - pre_time, definition.pulse_duration_s, "2C pulse")
    if not math.isclose(rest1_current, 0.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Rest1 endpoint must be sampled at 0 A")
    if not math.isclose(
        pulse_current,
        definition.pulse_current_a,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("10 s pulse endpoint must be sampled during the 7 A discharge pulse")

    target_error = model_soc - definition.actual_soc_target_pct
    soc_target_matched = math.isclose(
        model_soc,
        definition.actual_soc_target_pct,
        rel_tol=0.0,
        abs_tol=_STATE_MATCH_TOLERANCE_PCT,
    ) and math.isclose(
        charge_soc,
        model_soc,
        rel_tol=0.0,
        abs_tol=_STATE_MATCH_TOLERANCE_PCT,
    )

    if sequence_complete:
        rest2 = _sample(event_samples, "rest2_end_20min")
        rest2_time = _sample_number(rest2, "time_s", "rest2_end_20min")
        rest2_current = _sample_number(
            rest2,
            "rest2_interval_current_a",
            "rest2_end_20min",
        )
        _require_duration(rest2_time - pulse_time, definition.rest2_duration_s, "Rest2")
        if not math.isclose(rest2_current, 0.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Rest2 endpoint must be sampled at 0 A")

    delta_v = pre_voltage - pulse_voltage
    if delta_v <= 0.0:
        raise ValueError("model (V_pre - V_pulse_10s) must be positive for a DCIR candidate")

    result.update(
        {
            "model_soc_pct": model_soc,
            "model_soc_target_error_pct": target_error,
            "model_soc_target_matched": soc_target_matched,
            "v_pre_v": pre_voltage,
            "v_pulse_10s_v": pulse_voltage,
            "delta_v_v": delta_v,
            "resistance_ohm": delta_v / definition.pulse_current_a,
            "model_dcir_candidate_available": True,
            "cross_source_dcir_likelihood_qualified": False,
        }
    )
    return result

def _entries(solution: Any, name: str) -> np.ndarray:
    try:
        values = np.asarray(solution[name].entries, dtype=np.float64).reshape(-1)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"RPT pulse solution lacks {name!r}") from exc
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError(f"RPT pulse variable {name!r} is incomplete or nonfinite")
    return values


def extract_nominal_pulse_diagnostic(
    solution: Any,
    *,
    preparation_charge_c_rate: float,
) -> dict[str, Any]:
    """Extract two distinct model voltage drops from a completed pulse triplet."""
    import pybamm

    if not isinstance(solution, pybamm.Solution) or not solution.cycles:
        raise TypeError("a solved PyBaMM pulse experiment Solution is required")
    modes = [
        mode for mode in rpt_mode_list()
        if mode["charge_c_rate"] == preparation_charge_c_rate
    ]
    if len(modes) != 1:
        raise ValueError("pulse preparation mode must be 0.1C or 0.5C")
    mode = modes[0]
    steps = list(getattr(solution.cycles[-1], "steps", None) or [])
    if len(steps) != 3 or any(isinstance(step, pybamm.EmptySolution) for step in steps):
        raise ValueError("the last cycle must contain three completed RPT pulse steps")
    before, pulse, after = steps
    times = [np.asarray(step.t, dtype=np.float64).reshape(-1) for step in steps]
    if any(t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) for t in times):
        raise ValueError("RPT rest/pulse times must be finite and increasing")
    if any(not math.isclose(times[index][-1], times[index + 1][0], rel_tol=0, abs_tol=1e-6) for index in (0, 1)):
        raise ValueError("RPT rest/pulse steps must be consecutive")
    if any(not np.allclose(_entries(step, "Current [A]"), 0, rtol=0, atol=1e-6) for step in (before, after)):
        raise ValueError("RPT pre/post pulse rests must have zero current")
    durations = [float(t[-1] - t[0]) for t in times]
    expected = (
        mode["rest_before_pulse_min"] * 60.0,
        float(mode["pulse_duration_s"]),
        mode["rest_after_pulse_min"] * 60.0,
    )
    if any(not math.isclose(actual, target, rel_tol=0, abs_tol=1e-3) for actual, target in zip(durations, expected, strict=True)):
        raise ValueError("RPT pulse triplet did not reach all nominal durations")
    v_before = float(_entries(before, "Terminal voltage [V]")[-1])
    pulse_voltage = _entries(pulse, "Terminal voltage [V]")
    current = _entries(pulse, "Current [A]")
    nominal_current = mode["pulse_c_rate"] * NOMINAL_CAPACITY_AH
    if not np.allclose(current, nominal_current, rtol=1e-3, atol=1e-3):
        raise ValueError("model pulse current is not the registered 2C discharge")
    drop_first = v_before - float(pulse_voltage[0])
    drop_end = v_before - float(pulse_voltage[-1])
    if not math.isfinite(drop_first) or not math.isfinite(drop_end):
        raise ValueError("model RPT pulse voltage drop is nonfinite")
    return {
        "preparation_charge_c_rate": preparation_charge_c_rate,
        "nominal_current_a": nominal_current,
        "rest_before_pulse_s": durations[0],
        "pulse_duration_s": durations[1],
        "rest_after_pulse_s": durations[2],
        "pre_pulse_voltage_v": v_before,
        "first_model_pulse_voltage_v": float(pulse_voltage[0]),
        "model_10s_endpoint_voltage_v": float(pulse_voltage[-1]),
        "first_model_sample_pulse_relative_s": float(times[1][0] - times[0][-1]),
        "model_first_sample_drop_ohm": drop_first / nominal_current,
        "model_10s_endpoint_drop_ohm": drop_end / nominal_current,
        "source_selected_voltage_row_elapsed_time_verified": False,
        "source_matched_resistance_claimed": False,
        "source_preparation_soc_state_verified": False,
    }


def run_nominal_rpt_pulse(
    *,
    model: Any,
    parameter_values: Any,
    solver: Any,
    starting_solution: Any,
    preparation_charge_c_rate: float,
    var_pts: Mapping[str, int] | None = None,
    inputs: Mapping[str, float] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run one published pulse triplet from an explicitly supplied model state.

    Supplying a state does not make it a source-qualified RPT/SOC state. The
    returned diagnostic retains this distinction and is not a likelihood.
    """
    import pybamm

    if not isinstance(starting_solution, pybamm.Solution):
        raise TypeError("an explicit PyBaMM state at the chosen SOC is required")
    experiment = pybamm.Experiment([
        tuple(pybamm_rpt_pulse_steps(preparation_charge_c_rate))
    ])
    kwargs = {
        "model": model,
        "parameter_values": parameter_values,
        "solver": solver,
        "experiment": experiment,
    }
    if var_pts is not None:
        kwargs["var_pts"] = dict(var_pts)
    simulation = pybamm.Simulation(**kwargs)
    solve_kwargs = {"starting_solution": starting_solution, "calc_esoh": False}
    if inputs is not None:
        solve_kwargs["inputs"] = dict(inputs)
    solution = simulation.solve(**solve_kwargs)
    return solution, extract_nominal_pulse_diagnostic(
        solution, preparation_charge_c_rate=preparation_charge_c_rate
    )
