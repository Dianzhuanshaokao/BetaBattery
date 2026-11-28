"""Joule MJ1 constant-current MSCC engine over the registered 7D P2D model.

The engine consumes an already assembled 11D/7D parameter candidate and an
explicit accessible-domain boundary. It owns protocol state and native
continuation only; source selection and hidden-state assumptions stay with the
caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field
import math
from numbers import Real
import traceback
from typing import Any, Callable

import numpy as np

from mscc_simulation.wetted_domain_forward import JouleMj1WettedDomainForward
from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary


SOC_CAPACITY_AH = 3.5
TEMPERATURE_K = 298.15
NEGATIVE_JTOT_ATOL_A_M2 = 1e-10
MSCC_SOC_TARGETS = (0.2, 0.4, 0.6, 0.8)
MSCC_ACTION_BOUNDS = ((0.5, 2.0), (0.5, 2.0), (0.5, 1.5), (0.5, 1.0))


def mscc_cycle_lithium_identity_residual_mol(traces: Sequence[Mapping[str, Any]]) -> float:
    """Sum one MSCC cycle's segment lithium-identity residuals.

    Charge and return segments are separate P2D batches. Their PyBaMM inventory
    versus side-reaction gaps are opposite in sign and are judged together.
    """
    total = 0.0
    for trace in traces:
        observed = trace.get("dryout_observables")
        if not isinstance(observed, Mapping):
            continue
        diagnostics = observed.get("lithium_balance_diagnostics_mol")
        if not isinstance(diagnostics, Mapping):
            continue
        value = diagnostics.get("inventory_vs_side_reactions_plus_lam_residual")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("MSCC lithium-identity residual must be a real number")
        total += float(value)
    if not math.isfinite(total):
        raise ValueError("MSCC cycle lithium-identity residual is nonfinite")
    return total


MSCC_PROTOCOL = {
    "nominal_capacity_ah": 3.5,
    "temperature_k": 298.15,
    "preparation": {
        "discharge_cc_c_rate": 0.1,
        "discharge_voltage_v": 2.5,
        "discharge_cv_voltage_v": 2.5,
        "discharge_cv_cutoff_current_a": 0.175,
        "recharge_cc_c_rate": 0.5,
        "recharge_target_soc_fraction": 0.1,
    },
    "charge": {
        "start_soc_fraction": 0.1,
        "stage_targets_soc_fraction": MSCC_SOC_TARGETS,
        "action_bounds_c_rate": MSCC_ACTION_BOUNDS,
        "pre_80_voltage_cutoff_v": 4.2,
        "cv_voltage_v": 4.2,
        "cv_cutoff_current_a": 0.175,
        "cv_stop": "current_below_0p05c",
    },
    "return_discharge": {
        "c_rate": 1.0,
        "target_soc_fraction": 0.1,
    },
    "extra_rest_s": 0.0,
    "current_sign": "charge_positive_discharge_negative",
}
OBSERVATION_UNITS = {
    "soc_fraction": "1",
    "terminal_voltage_v": "V",
    "current_a": "A",
    "model_time_s": "s",
    "temperature_k": "K",
}
DEGRADATION_UNITS = {
    "loss_increments_mol": "mol",
    "mechanical_lam_increment_mol": "mol",
}
RESULT_STATUSES = frozenset(
    {
        "completed",
        "protocol_infeasible",
        "solver_failure",
        "physical_state_rejected",
        "boundary_rejected",
    }
)


def validate_mscc_action(action: Sequence[float]) -> tuple[float, float, float, float]:
    """Validate the four rated-capacity C-rates used by one MSCC cycle."""
    if isinstance(action, (str, bytes)):
        raise ValueError("action must contain exactly four C-rates")
    try:
        values = tuple(action)
    except TypeError as exc:
        raise ValueError("action must contain exactly four C-rates") from exc
    if len(values) != 4:
        raise ValueError("action must contain exactly four C-rates")
    rates: list[float] = []
    for index, (value, (lower, upper)) in enumerate(zip(values, MSCC_ACTION_BOUNDS, strict=True)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"action[{index}] must be a finite real C-rate")
        rate = float(value)
        if not math.isfinite(rate) or rate < lower or rate > upper:
            raise ValueError(
                f"action[{index}] must be within [{lower:g}, {upper:g}] C"
            )
        rates.append(rate)
    return tuple(rates)  # type: ignore[return-value]


def mscc_charge_schedule(action: Sequence[float]) -> list[tuple[str, float, float, float, float]]:
    """Return the four CC segment limits and rated-capacity currents."""
    rates = validate_mscc_action(action)
    starts = (0.1, 0.2, 0.4, 0.6)
    schedule = []
    for start, stop, rate in zip(starts, MSCC_SOC_TARGETS, rates, strict=True):
        schedule.append(
            (f"cc_{int(start * 100)}_{int(stop * 100)}", start, stop, rate,
             rate * SOC_CAPACITY_AH)
        )
    return schedule


def soc_fraction_from_discharge_capacity(
    zero_anchor_discharge_capacity_ah: float,
    current_discharge_capacity_ah: float,
) -> float:
    """Compute SOC from signed net charge since the low-voltage zero anchor.

    PyBaMM's discharge-capacity state rises during discharge and falls during
    charge. The rated 3.5 Ah remains the denominator, regardless of modeled
    capacity fade.
    """
    values = (zero_anchor_discharge_capacity_ah, current_discharge_capacity_ah)
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError("discharge-capacity values must be finite real Ah values")
    anchor, current = map(float, values)
    if not math.isfinite(anchor) or not math.isfinite(current):
        raise ValueError("discharge-capacity values must be finite real Ah values")
    return (anchor - current) / SOC_CAPACITY_AH


def protocol_current_a(pybamm_current_a: float) -> float:
    """Convert PyBaMM's positive-discharge sign to charge-positive protocol sign."""
    if isinstance(pybamm_current_a, bool) or not isinstance(pybamm_current_a, Real):
        raise ValueError("PyBaMM current must be a finite real A value")
    value = float(pybamm_current_a)
    if not math.isfinite(value):
        raise ValueError("PyBaMM current must be a finite real A value")
    return -value


@dataclass(frozen=True)
class EngineResult:
    status: str
    phase: str
    terminal_reason: str
    observation: Mapping[str, float] | None
    trajectory: tuple[Mapping[str, Any], ...] = ()
    observation_units: Mapping[str, str] = field(default_factory=lambda: dict(OBSERVATION_UNITS))
    charge_time_s: float = 0.0
    preparation_time_s: float = 0.0
    mscc_charge_time_s: float = 0.0
    return_discharge_time_s: float = 0.0
    degradation: Mapping[str, Any] = field(default_factory=dict)
    degradation_units: Mapping[str, str] = field(default_factory=dict)
    violations: tuple[str, ...] = ()
    failure_message: str | None = None
    traceback: str | None = None
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in RESULT_STATUSES:
            raise ValueError(f"unknown MSCC engine status {self.status!r}")
        if dict(self.observation_units) != OBSERVATION_UNITS:
            raise ValueError("MSCC observation units differ from the registered five-field contract")
        if self.observation is not None:
            if set(self.observation) != set(OBSERVATION_UNITS):
                raise ValueError("MSCC observation must contain the five registered fields")
            normalized = {}
            for name in OBSERVATION_UNITS:
                value = self.observation[name]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                    raise ValueError(f"MSCC observation field {name!r} must be a finite scalar")
                normalized[name] = float(value)
            object.__setattr__(self, "observation", normalized)
        for name in (
            "charge_time_s", "preparation_time_s", "mscc_charge_time_s",
            "return_discharge_time_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def failure_traceback(self) -> str | None:
        return self.traceback

    def as_record(self) -> dict[str, Any]:
        observation = None
        if self.observation is not None:
            observation = dict(self.observation)
        return {
            "status": self.status,
            "phase": self.phase,
            "terminal_reason": self.terminal_reason,
            "observation": observation,
            "observation_units": dict(self.observation_units),
            "trajectory": [dict(item) for item in self.trajectory],
            "charge_time_s": self.charge_time_s,
            "preparation_time_s": self.preparation_time_s,
            "mscc_charge_time_s": self.mscc_charge_time_s,
            "return_discharge_time_s": self.return_discharge_time_s,
            "degradation": dict(self.degradation),
            "degradation_units": dict(self.degradation_units),
            "violations": list(self.violations),
            "failure_message": self.failure_message,
            "traceback": self.traceback,
            "source": dict(self.source),
        }


class JouleMj1MSCCEngine:
    """Advance one continuous 7D P2D branch under the registered MSCC protocol.

    ``fork`` shares the completed PyBaMM solution as an immutable source state,
    while copying protocol accounting and creating a new runner for each named
    step. This lets actions branch from the same prepared state without writing
    into one another.
    """

    def __init__(
        self,
        *,
        candidate: Any,
        boundary: Any,
        mechanical_lam_increment_mol: float,
        solver_factory: Callable[[], Any],
        var_pts: Mapping[str, int],
        amount_tolerance_mol: float,
        volume_tolerance_m3: float,
        ec_partial_molar_volume_m3_mol: float,
        max_step_duration: str | float = "48 hours",
        seven_d_source: Mapping[str, Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        equation_diagnostic: Any | None = None,
    ) -> None:
        if not isinstance(boundary, AccessibleDomainBoundary):
            raise TypeError("an explicit MJ1 accessible-domain boundary is required")
        self.candidate = candidate
        self.parameter_values = candidate.parameter_values
        self.log10_7d_parameters = tuple(float(x) for x in candidate.seven_d_log10_values)
        if len(self.log10_7d_parameters) != 7 or not np.isfinite(self.log10_7d_parameters).all():
            raise ValueError("candidate must contain the registered finite seven-coordinate log10 vector")
        if callable(getattr(self.parameter_values, "keys", None)):
            try:
                temperature = float(self.parameter_values["Ambient temperature [K]"])
                nominal_capacity = float(self.parameter_values["Nominal cell capacity [A.h]"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("candidate must specify MJ1 temperature and nominal capacity") from exc
        else:
            raise TypeError("candidate.parameter_values must be a complete PyBaMM ParameterValues")
        if not math.isclose(temperature, TEMPERATURE_K, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("MSCC engine requires the registered isothermal 298.15 K model")
        if not math.isclose(nominal_capacity, SOC_CAPACITY_AH, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("MSCC engine requires the registered rated capacity of 3.5 Ah")
        if not callable(solver_factory):
            raise TypeError("solver_factory must return an explicit registered PyBaMM solver")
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
        if not math.isfinite(lam) or lam < 0:
            raise ValueError("mechanical_lam_increment_mol must be finite and nonnegative")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")
        if equation_diagnostic is not None:
            from mscc_simulation.equation_diagnostic import (
                EquationDiagnosticSpec,
                apply_diagnostic_parameter_overrides,
            )

            if not isinstance(equation_diagnostic, EquationDiagnosticSpec):
                raise TypeError("equation_diagnostic must be an EquationDiagnosticSpec or None")
            self.parameter_values = apply_diagnostic_parameter_overrides(
                self.parameter_values, equation_diagnostic
            )
        if equation_diagnostic is not None:
            self.equation_diagnostic = equation_diagnostic

        self.boundary = boundary
        self.mechanical_lam_increment_mol = lam
        self.solver_factory = solver_factory
        self.var_pts = dict(var_pts)
        self.amount_tolerance_mol = float(amount_tolerance_mol)
        self.volume_tolerance_m3 = float(volume_tolerance_m3)
        self.ec_partial_molar_volume_m3_mol = float(ec_partial_molar_volume_m3_mol)
        self.max_step_duration = max_step_duration
        self.seven_d_source = dict(seven_d_source or {})
        self.progress_callback = progress_callback

        self._state = None
        self._state_provenance: dict[str, Any] | None = None
        self._pending_handoff = None
        self._zero_anchor_discharge_capacity_ah: float | None = None
        self._baseline_0p1c_discharge_capacity_ah: float | None = None
        self._model_time_s = 0.0
        self._preparation_time_s = 0.0
        self._mscc_charge_time_s = 0.0
        self._return_discharge_time_s = 0.0
        self._prepared = False
        self._prepare_attempted = False
        self._terminal = False
        self._cycles_completed = 0
        self._trajectory: list[dict[str, Any]] = []
        self._call_trajectory: list[dict[str, Any]] = []
        self._degradation: dict[str, Any] = {}
        self._call_degradation: dict[str, dict[str, float]] = {}
        self._call_lam_start = lam
        self._observation: dict[str, float] | None = None
        self.input_source: dict[str, Any] = {}

    @classmethod
    def from_candidate(
        cls,
        candidate: Any,
        *,
        boundary: Any,
        mechanical_lam_increment_mol: float,
        solver_factory: Callable[[], Any],
        var_pts: Mapping[str, int],
        amount_tolerance_mol: float,
        volume_tolerance_m3: float,
        ec_partial_molar_volume_m3_mol: float,
        max_step_duration: str | float = "48 hours",
        seven_d_source: Mapping[str, Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        equation_diagnostic: Any | None = None,
    ) -> "JouleMj1MSCCEngine":
        """Create an engine from an existing, explicitly assembled 11D/7D candidate."""
        required = (
            "parameter_values", "seven_d_log10_values", "seven_d_role", "draw_index",
            "model_keys_verified", "missing_model_keys",
        )
        missing = [name for name in required if not hasattr(candidate, name)]
        if missing:
            raise TypeError(f"candidate is missing registered fixed-parameter fields: {missing}")
        if candidate.seven_d_role not in (
            "explicit_prior_draw", "posterior_validation_draw", "interval_posterior_mean",
            "same_interval_fit_posterior_draw", "holdout_frozen_prediction_draw",
        ):
            raise ValueError("candidate must use an explicit registered 7D posterior/prior draw")
        if candidate.model_keys_verified is not True or tuple(candidate.missing_model_keys):
            raise ValueError("candidate must have complete audited model parameter keys")
        engine = cls(
            candidate=candidate,
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            solver_factory=solver_factory,
            var_pts=var_pts,
            amount_tolerance_mol=amount_tolerance_mol,
            volume_tolerance_m3=volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            max_step_duration=max_step_duration,
            seven_d_source=seven_d_source,
            progress_callback=progress_callback,
            equation_diagnostic=equation_diagnostic,
        )
        engine.input_source = {
            "cell_id": candidate.rpt100_conditioning_state.get("cell_id"),
            "rpt_cycle": candidate.rpt100_conditioning_state.get("rpt_cycle"),
            "eleven_d_draw_index": candidate.draw_index,
            "seven_d_role": candidate.seven_d_role,
            "seven_d_source": dict(engine.seven_d_source),
            "parameter_truth_available": False,
        }
        cls._require_positive_int(
            engine.input_source["cell_id"],
            message="MSCC requires a positive integer cell_id",
        )
        rpt_val = engine.input_source["rpt_cycle"]
        if isinstance(rpt_val, bool) or not isinstance(rpt_val, int) or rpt_val < 0:
            raise ValueError("MSCC requires a non-negative integer input rpt_cycle")
        engine._preparation_mode = "full"
        return engine

    @classmethod
    def from_rpt_endpoint(
        cls,
        *,
        candidate: Any,
        native_state: Any,
        boundary: Any,
        mechanical_lam_increment_mol: float,
        pending_handoff: Any,
        zero_anchor_discharge_capacity_ah: float,
        model_time_s: float,
        state_provenance: Mapping[str, Any],
        solver_factory: Callable[[], Any],
        var_pts: Mapping[str, int],
        amount_tolerance_mol: float,
        volume_tolerance_m3: float,
        ec_partial_molar_volume_m3_mol: float,
        max_step_duration: str | float = "48 hours",
        seven_d_source: Mapping[str, Any] | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
        equation_diagnostic: Any | None = None,
    ) -> "JouleMj1MSCCEngine":
        """Start from a completed RPT protocol endpoint without re-preparing.

        The caller owns the native endpoint state, the SOC zero anchor from
        the 0.1C complete discharge, the boundary/handoff, and the model time.
        The first preparation step is a 0.5C charge to 10% SOC, not another
        0.1C discharge.
        """
        if native_state is None or pending_handoff is None:
            raise ValueError("RPT endpoint entry requires a native state and pending handoff")
        if not isinstance(boundary, AccessibleDomainBoundary):
            raise TypeError("an explicit MJ1 accessible-domain boundary is required")
        if not isinstance(state_provenance, Mapping):
            raise TypeError("state_provenance must be a mapping")
        rpt_cycle = state_provenance.get("rpt_cycle")
        if isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int) or rpt_cycle < 0:
            raise ValueError("state_provenance must identify a non-negative integer rpt_cycle")
        if state_provenance.get("state_kind") != "pybamm_solution":
            raise ValueError("RPT endpoint state_provenance must be a pybamm_solution")
        expected_event = f"rpt{rpt_cycle}_two_mode_protocol_complete"
        if state_provenance.get("completed_event") != expected_event:
            raise ValueError("RPT endpoint state_provenance must identify the completed protocol")
        anchor = float(zero_anchor_discharge_capacity_ah)
        if not math.isfinite(anchor):
            raise ValueError("zero_anchor_discharge_capacity_ah must be finite")
        model_time = float(model_time_s)
        if not math.isfinite(model_time) or model_time < 0:
            raise ValueError("model_time_s must be finite and nonnegative")
        engine = cls(
            candidate=candidate,
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam_increment_mol,
            solver_factory=solver_factory,
            var_pts=var_pts,
            amount_tolerance_mol=amount_tolerance_mol,
            volume_tolerance_m3=volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol,
            max_step_duration=max_step_duration,
            seven_d_source=seven_d_source,
            progress_callback=progress_callback,
            equation_diagnostic=equation_diagnostic,
        )
        cell_id = cls._require_positive_int(
            state_provenance.get("cell_id"),
            message="RPT endpoint state_provenance must include a positive integer cell_id",
        )
        engine._state = native_state
        engine._state_provenance = dict(state_provenance)
        engine._pending_handoff = pending_handoff
        engine._zero_anchor_discharge_capacity_ah = anchor
        engine._model_time_s = model_time
        engine._prepared = False
        engine._prepare_attempted = False
        engine._preparation_mode = "endpoint_0p5c"
        engine._observation = None
        engine.input_source = {
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "source_state_kind": state_provenance.get("state_kind"),
            "source_status": state_provenance.get(
                "source_status", state_provenance["state_kind"]
            ),
            "source_event": expected_event,
            "seven_d_role": getattr(candidate, "seven_d_role", None),
            "seven_d_source": dict(engine.seven_d_source),
            "parameter_truth_available": False,
        }
        draw_index = getattr(candidate, "draw_index", None)
        if draw_index is not None:
            engine.input_source["eleven_d_draw_index"] = draw_index
        source_member = state_provenance.get("source_member")
        if source_member is not None:
            engine.input_source["source_member"] = source_member
        return engine

    def fork(self) -> "JouleMj1MSCCEngine":
        """Return an independent branch from the current prepared engine state.

        The branch keeps the native solution, boundary, mechanical LAM, pending
        domain handoff, SOC zero anchor, capacity meter and accumulated times.
        The native solution is only a read-only starting state for the next solve.
        """
        if not self._prepared or self._state is None:
            raise RuntimeError("prepare the engine before creating an independent action branch")
        branch = copy(self)
        branch._trajectory = deepcopy(self._trajectory)
        branch._call_trajectory = deepcopy(self._call_trajectory)
        branch._degradation = deepcopy(self._degradation)
        branch._call_degradation = deepcopy(self._call_degradation)
        branch._call_lam_start = self._call_lam_start
        branch._state_provenance = dict(self._state_provenance or {})
        branch._pending_handoff = self._pending_handoff
        branch._observation = dict(self._observation or {})
        branch.boundary = self.boundary
        # PyBaMM Solution is only passed as a starting state; each new forward
        # runner builds an independent Simulation and never mutates this source.
        branch._state = self._state
        return branch

    def _observation_from_step(
        self, step: Mapping[str, Any], *, model_time_s: float | None = None,
    ) -> dict[str, float]:
        if self._zero_anchor_discharge_capacity_ah is None:
            raise ValueError("MSCC SOC requires the completed low-voltage preparation anchor")
        q = float(step["discharge_capacity_ah"][-1])
        soc = soc_fraction_from_discharge_capacity(self._zero_anchor_discharge_capacity_ah, q)
        time = float(step["end_time_s"] - step["start_time_s"])
        current = protocol_current_a(float(step["current_a"][-1]))
        voltage = float(step["terminal_voltage_v"][-1])
        return {
            "soc_fraction": soc,
            "terminal_voltage_v": voltage,
            "current_a": current,
            "model_time_s": self._model_time_s + time if model_time_s is None else model_time_s,
            "temperature_k": TEMPERATURE_K,
        }

    def _result(
        self,
        *,
        status: str,
        phase: str,
        terminal_reason: str,
        charge_time_s: float = 0.0,
        mscc_charge_time_s: float = 0.0,
        return_discharge_time_s: float = 0.0,
        violations: Sequence[str] = (),
        failure_message: str | None = None,
        failure_traceback: str | None = None,
    ) -> EngineResult:
        return EngineResult(
            status=status,
            phase=phase,
            terminal_reason=terminal_reason,
            observation=None if self._observation is None else dict(self._observation),
            trajectory=tuple(deepcopy(self._call_trajectory)),
            observation_units=dict(OBSERVATION_UNITS),
            charge_time_s=charge_time_s,
            preparation_time_s=self._preparation_time_s,
            mscc_charge_time_s=mscc_charge_time_s,
            return_discharge_time_s=return_discharge_time_s,
            degradation={
                **deepcopy(self._call_degradation),
                "mechanical_lam_increment_mol": (
                    self.mechanical_lam_increment_mol - self._call_lam_start
                ),
            },
            degradation_units=dict(DEGRADATION_UNITS),
            violations=tuple(violations),
            failure_message=failure_message,
            traceback=failure_traceback,
            source=deepcopy(getattr(self, "input_source", {})),
        )

    def _soc_termination_from_anchor(self, phase: str, target_soc: float, direction: str):
        import pybamm

        if self._zero_anchor_discharge_capacity_ah is None:
            raise RuntimeError("the SOC zero anchor is not available")
        target_capacity = self._zero_anchor_discharge_capacity_ah - (
            float(target_soc) * SOC_CAPACITY_AH
        )
        name = f"{phase} SOC {target_soc:.6g} target"
        if direction == "charge":
            event_function = lambda variables: (
                variables["Discharge capacity [A.h]"] - target_capacity
            )
        elif direction == "discharge":
            event_function = lambda variables: (
                target_capacity - variables["Discharge capacity [A.h]"]
            )
        else:
            raise ValueError("SOC termination requires charge or discharge direction")
        return pybamm.step.CustomTermination(name, event_function)

    def _tail_cv_spec(self) -> dict[str, Any]:
        """Hold 4.2 V until the current falls below 0.05C."""
        return {
            "phase": "cv_4p2v_until_0p05c",
            "control": "CV",
            "direction": "charge",
            "voltage_v": 4.2,
            "current_cutoff_a": 0.175,
            "terminations": [],
        }

    def _cycle_checkpoint(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "state_provenance": None if self._state_provenance is None else dict(self._state_provenance),
            "pending_handoff": self._pending_handoff,
            "boundary": self.boundary,
            "lam": self.mechanical_lam_increment_mol,
            "degradation": deepcopy(self._degradation),
            "call_degradation": deepcopy(self._call_degradation),
            "model_time_s": self._model_time_s,
            "mscc_charge_time_s": self._mscc_charge_time_s,
            "trajectory_length": len(self._trajectory),
            "call_trajectory_length": len(self._call_trajectory),
            "observation": None if self._observation is None else dict(self._observation),
        }

    def _restore_cycle_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        self._state = checkpoint["state"]
        self._state_provenance = checkpoint["state_provenance"]
        self._pending_handoff = checkpoint["pending_handoff"]
        self.boundary = checkpoint["boundary"]
        self.mechanical_lam_increment_mol = checkpoint["lam"]
        self._degradation = checkpoint["degradation"]
        self._call_degradation = checkpoint["call_degradation"]
        self._model_time_s = checkpoint["model_time_s"]
        self._mscc_charge_time_s = checkpoint["mscc_charge_time_s"]
        del self._trajectory[checkpoint["trajectory_length"]:]
        del self._call_trajectory[checkpoint["call_trajectory_length"]:]
        self._observation = checkpoint["observation"]

    def _handoff(self):
        if self._state is None:
            from mscc_simulation.wetted_domain_forward import WettedDomainHandoff
            from mscc_simulation.rpt_protocol import _initial_handoff

            kwargs = dict(
                full_parameter_values=self.parameter_values,
                log10_7d_parameters=self.log10_7d_parameters,
                solver_factory=self.solver_factory,
                max_step_duration=self.max_step_duration,
                var_pts=self.var_pts,
                boundary=self.boundary,
                amount_tolerance_mol=self.amount_tolerance_mol,
                volume_tolerance_m3=self.volume_tolerance_m3,
                positive_current_candidate=True,
                material_volume_porosity_candidate=True,
            )
            equation_diagnostic = getattr(self, "equation_diagnostic", None)
            if equation_diagnostic is not None:
                kwargs["equation_diagnostic"] = equation_diagnostic
            return _initial_handoff(**kwargs)
        if self._pending_handoff is None:
            raise RuntimeError("accepted boundary update did not provide the next native-state handoff")
        return self._pending_handoff

    @staticmethod
    def _handoff_after_boundary_update(boundary_before: Any, boundary_update: Any):
        from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

        if not boundary_update.accepted or boundary_update.state is None:
            raise ValueError("only an accepted boundary update can produce a continuation handoff")
        transfer = boundary_update.solid_transfer
        if transfer is None:
            raise ValueError("accepted boundary update has no wet/dry solid transfer")
        return WettedDomainHandoff(
            source_fraction=boundary_before.accessible_fraction,
            target_fraction=boundary_update.state.accessible_fraction,
            source_liquid_lithium_mol=boundary_update.source_dfn_end_liquid_lithium_mol,
            target_liquid_lithium_mol=boundary_update.target_mixed_liquid_lithium_mol,
            target_pore_volume_m3=boundary_update.state.local.pore_volume_m3,
            target_solid_lithium=transfer.wetted,
        )

    @staticmethod
    def _plain_record(value: Any) -> Any:
        from dataclasses import asdict, is_dataclass

        if is_dataclass(value):
            return JouleMj1MSCCEngine._plain_record(asdict(value))
        if isinstance(value, Mapping):
            return {
                str(key): JouleMj1MSCCEngine._plain_record(item)
                for key, item in value.items()
                if key not in {"continuation_solution", "final_state", "final_boundary", "final_handoff"}
            }
        if isinstance(value, np.ndarray):
            return JouleMj1MSCCEngine._plain_record(value.tolist())
        if isinstance(value, np.generic):
            return JouleMj1MSCCEngine._plain_record(value.item())
        if isinstance(value, (tuple, list)):
            return [JouleMj1MSCCEngine._plain_record(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"unsupported MSCC trajectory value type: {type(value).__name__}")

    def _run_segment(
        self,
        *,
        spec: Mapping[str, Any] | None = None,
        specs: Sequence[Mapping[str, Any]] | None = None,
        group: str,
        reaction_lithium_identity_policy: str = "reject",
        batch_phase: str | None = None,
    ) -> tuple[str, str, Any, str | None, str | None]:
        """Run one named P2D segment, or one continued tail, and accept its handoff."""
        from mscc_simulation.spatial_average import corrected_spatial_averages
        from mscc_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

        if (spec is None) == (specs is None):
            raise ValueError("provide exactly one of spec or specs")
        spec_list = [spec] if spec is not None else list(specs)
        phase = (
            str(batch_phase)
            if batch_phase is not None
            else str(spec_list[0]["phase"] if len(spec_list) == 1 else "mscc_tail_cc_cv")
        )
        cycle_number = max(1, self._cycles_completed + 1)
        source_provenance = self._state_provenance
        input_source = getattr(self, "input_source", None)
        cell_id = self._resolve_positive_metadata(
            "cell_id", source_provenance, input_source, default=1
        )
        rpt_cycle = self._resolve_positive_metadata(
            "rpt_cycle", source_provenance, input_source, default=100
        )
        if source_provenance is None:
            source_provenance = {
                "cell_id": cell_id,
                "rpt_cycle": rpt_cycle,
                "completed_event": f"rpt{rpt_cycle}_effective_full_charge_state",
                "state_kind": "parameter_values_initial_conditions",
                "state_semantics": (
                    f"rpt{rpt_cycle}_effective_state_plus_explicit_7d_degradation_initial_conditions"
                ),
                "complete_7d_initial_conditions": True,
                "source": (
                    f"cell {cell_id} / RPT{rpt_cycle} 11D effective posterior mean and explicit 7D draw"
                ),
            }
        completion_provenance = {
            "cell_id": cell_id,
            "completed_cycle": cycle_number,
            "completed_event": f"mscc_{phase}_complete",
            "protocol_code": "MSCC",
            "state_kind": "pybamm_solution",
            "source": "joule_mj1_mscc.JouleMj1MSCCEngine",
            "material_volume_porosity_candidate": True,
            "phase": phase,
        }

        try:
            with corrected_spatial_averages():
                runner = _MSCCWettedDomainForward(
                    full_parameter_values=self.parameter_values,
                    log10_7d_parameters=self.log10_7d_parameters,
                    solver=self.solver_factory(),
                    handoff=self._handoff(),
                    amount_tolerance_mol=self.amount_tolerance_mol,
                    volume_tolerance_m3=self.volume_tolerance_m3,
                    max_step_duration=self.max_step_duration,
                    var_pts=self.var_pts,
                    progress_callback=self.progress_callback,
                    positive_current_candidate=True,
                    negative_jtot_atol_a_m2=NEGATIVE_JTOT_ATOL_A_M2,
                    negative_jtot_atol_allow_cv=True,
                    material_volume_porosity_candidate=True,
                    **(
                        {"equation_diagnostic": getattr(self, "equation_diagnostic")}
                        if getattr(self, "equation_diagnostic", None) is not None
                        else {}
                    ),
                )
                if self._state is None:
                    runner._parameter_anchor_active = True

                def forward_call():
                    return runner._run(
                        key=phase,
                        phase="mscc_protocol",
                        cycle_number=cycle_number,
                        protocol_code="MSCC",
                        specs=spec_list,
                        starting_solution=self._state,
                        starting_state_provenance=source_provenance,
                        completion_provenance=completion_provenance,
                    )

                coupled = _run_coupled_boundary_cycle(
                    runner,
                    cycle_number=cycle_number,
                    forward_call=forward_call,
                    boundary=self.boundary,
                    mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
                    ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
                    reaction_lithium_identity_policy=reaction_lithium_identity_policy,
                )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return "solver_failure", "engine_step_exception", None, message, traceback.format_exc()

        forward = coupled.get("forward", {})
        step_results = list(forward.get("step_results", []))
        equation_cycle_diagnostic = None
        if (
            getattr(self, "equation_diagnostic", None) is not None
            and getattr(self, "equation_diagnostic").model_option_overrides.get("SEI")
            == "VonKolzenberg2020"
            and forward.get("continuation_solution") is not None
        ):
            from mscc_simulation.equation_diagnostic import summarize_vonkolzenberg_cycle

            equation_cycle_diagnostic = summarize_vonkolzenberg_cycle(
                forward["continuation_solution"], self.parameter_values
            )
        diagnostic_spec = getattr(self, "equation_diagnostic", None)
        stress_telemetry_enabled = bool(
            diagnostic_spec is not None
            and diagnostic_spec.enable_stress_lam_telemetry is True
        )
        stress_lam_diagnostic = None
        if stress_telemetry_enabled:
            from mscc_simulation.equation_diagnostic import summarize_stress_lam_cycle

            try:
                stress_lam_diagnostic = summarize_stress_lam_cycle(
                    forward.get("continuation_solution"), self.parameter_values
                )
            except Exception as exc:
                stress_lam_diagnostic = {
                    "status": "unavailable",
                    "reason": f"stress_summary_error:{type(exc).__name__}:{exc}",
                    "missing_variables": [],
                    "compressive_stress_pa_s": None,
                    "tensile_stress_pa_s": None,
                    "compressive_stress_power_integral_s": None,
                    "tensile_stress_power_integral_s": None,
                    "peak_compressive_stress_pa": None,
                    "peak_tensile_stress_pa": None,
                }
        traces = []
        batch_ledger_keys = (
            "dryout_observables",
            "boundary_update",
            "mechanical_lam_increment_mol",
            "whole_cell_lithium_balance_residual_mol",
        )
        for index, one_spec in enumerate(spec_list):
            one_step = step_results[index] if index < len(step_results) else None
            # Batch-level ledger diagnostics belong only on the terminal step trace.
            excluded_keys = {"forward"}
            if index < len(spec_list) - 1:
                excluded_keys.update(batch_ledger_keys)
            trace = self._plain_record(
                {key: value for key, value in coupled.items() if key not in excluded_keys}
            )
            trace.update(
                {
                    "phase": one_spec["phase"],
                    "group": group,
                    "step_result": self._plain_record(one_step) if one_step is not None else None,
                    "forward_status": forward.get("status"),
                    "failure_message": forward.get("failure_message"),
                    "solver_error_event": self._plain_record(forward.get("solver_error_event")),
                }
            )
            if index == len(step_results) - 1 and equation_cycle_diagnostic is not None:
                trace["equation_diagnostic"] = equation_cycle_diagnostic
            if stress_telemetry_enabled:
                trace["equation_diagnostic_batch_phases"] = [
                    str(item["phase"]) for item in spec_list
                ]
            if (
                stress_telemetry_enabled
                and index == len(step_results) - 1
                and stress_lam_diagnostic is not None
            ):
                trace["equation_diagnostic_stress_lam"] = stress_lam_diagnostic
            traces.append((trace, one_step))
        returned = step_results if specs is not None else (step_results[0] if len(step_results) == 1 else None)
        if coupled.get("status") != "completed" or len(step_results) != len(spec_list):
            for trace, one_step in traces:
                if one_step is not None:
                    trace["termination_kind"] = one_step.get("termination_kind")
                    trace["termination_event_name"] = one_step.get("termination_event_name")
                    trace["event_completed"] = one_step.get("event_completed")
                self._trajectory.append(trace)
                self._call_trajectory.append(trace)
            if coupled.get("status") == "cycle_solver_failed" or len(step_results) != len(spec_list):
                return (
                    "solver_failure",
                    "named_event_or_solver_failure",
                    returned,
                    forward.get("failure_message"),
                    forward.get("failure_traceback"),
                )
            if coupled.get("status") == "cycle_physical_state_rejected":
                return "physical_state_rejected", "physical_state_gate_rejected", returned, None, None
            reasons = coupled.get("rejection_reasons")
            boundary_update = coupled.get("boundary_update")
            if boundary_update is not None:
                reasons = getattr(boundary_update, "rejection_reasons", reasons)
            traces[-1][0]["rejection_reasons"] = self._plain_record(reasons or ())
            return "boundary_rejected", "mass_or_boundary_acceptance_rejected", returned, None, None

        self._state = forward["continuation_solution"]
        self._state_provenance = dict(forward["continuation_state_provenance"])
        boundary_before = self.boundary
        boundary_update = coupled["boundary_update"]
        self._pending_handoff = self._handoff_after_boundary_update(
            boundary_before, boundary_update
        )
        self.boundary = boundary_update.state
        self.mechanical_lam_increment_mol = float(coupled["mechanical_lam_increment_mol"])
        observed = coupled["dryout_observables"]
        losses = dict(observed["loss_increments_mol"])
        group_values = self._degradation.setdefault(group, {})
        for name, value in losses.items():
            group_values[name] = float(group_values.get(name, 0.0)) + float(value)
        call_group = self._call_degradation.setdefault(group, {})
        for name, value in losses.items():
            call_group[name] = float(call_group.get(name, 0.0)) + float(value)
        self._degradation["mechanical_lam_increment_mol"] = self.mechanical_lam_increment_mol
        for index, (trace, step) in enumerate(traces):
            if step is None:
                return "solver_failure", "missing_named_step_result", returned, None, None
            if index == len(traces) - 1:
                trace.update(
                    {
                        "dryout_observables": self._plain_record(observed),
                        "boundary_update": self._plain_record(boundary_update),
                        "mechanical_lam_increment_mol": self.mechanical_lam_increment_mol,
                        "whole_cell_lithium_balance_residual_mol": coupled.get(
                            "whole_cell_lithium_balance_residual_mol"
                        ),
                    }
                )
            duration = float(step["end_time_s"] - step["start_time_s"])
            self._model_time_s += duration
            if group == "preparation":
                self._preparation_time_s += duration
            elif group == "mscc_charge":
                self._mscc_charge_time_s += duration
            elif group == "return_discharge":
                self._return_discharge_time_s += duration
            if self._zero_anchor_discharge_capacity_ah is not None:
                self._observation = self._observation_from_step(
                    step, model_time_s=self._model_time_s
                )
            trace["termination_kind"] = step.get("termination_kind")
            trace["termination_event_name"] = step.get("termination_event_name")
            trace["event_completed"] = step.get("event_completed")
            self._trajectory.append(trace)
            self._call_trajectory.append(trace)
        return "completed", "named_termination_event_reached", returned, None, None

    def _fail_result(
        self,
        *,
        status: str,
        phase: str,
        reason: str,
        message: str | None = None,
        failure_traceback: str | None = None,
        violations: Sequence[str] = (),
        charge_time_s: float = 0.0,
        mscc_charge_time_s: float = 0.0,
        return_discharge_time_s: float = 0.0,
    ) -> EngineResult:
        self._terminal = True
        return self._result(
            status=status,
            phase=phase,
            terminal_reason=reason,
            charge_time_s=charge_time_s,
            mscc_charge_time_s=mscc_charge_time_s,
            return_discharge_time_s=return_discharge_time_s,
            violations=violations,
            failure_message=message,
            failure_traceback=failure_traceback,
        )

    @staticmethod
    def _is_positive_int(value: Any) -> bool:
        """Return True when *value* is a strictly positive non-bool integer."""
        return not isinstance(value, bool) and isinstance(value, int) and value > 0

    @classmethod
    def _require_positive_int(cls, value: Any, *, message: str) -> int:
        """Validate a strictly positive non-bool integer identifier."""
        if not cls._is_positive_int(value):
            raise ValueError(message)
        return value

    @classmethod
    def _resolve_positive_metadata(cls, key: str, *sources: Any, default: int) -> int:
        """Return the first positive non-bool integer under *key* from *sources*."""
        for source in sources:
            if isinstance(source, Mapping):
                value = source.get(key)
                if cls._is_positive_int(value):
                    return value
        return default

    def prepare(self) -> EngineResult:
        """Run RPT100 low-voltage preparation and establish the 10% SOC state."""
        if getattr(self, "_preparation_mode", "full") == "endpoint_0p5c":
            return self.prepare_from_rpt_endpoint()
        if self._prepare_attempted:
            raise RuntimeError("preparation is a one-time operation for each engine branch")
        self._prepare_attempted = True
        self._call_trajectory = []
        self._call_degradation = {}
        self._call_lam_start = self.mechanical_lam_increment_mol
        if self._terminal:
            raise RuntimeError("cannot prepare a terminal engine branch")
        try:
            cc_spec = {
                "phase": "preparation_discharge_cc_to_2p5v",
                "control": "CC",
                "direction": "discharge",
                "c_rate": 0.1,
                "lower_voltage_v": 2.5,
                "terminations": [],
            }
            status, reason, step, message, trace = self._run_segment(
                spec=cc_spec, group="preparation"
            )
            if status != "completed":
                return self._fail_result(
                    status=status, phase=cc_spec["phase"], reason=reason,
                    message=message, failure_traceback=trace,
                )
            if step.get("termination_kind") != "VoltageTermination":
                return self._fail_result(
                    status="solver_failure", phase=cc_spec["phase"],
                    reason="discharge_cc_voltage_event_not_reached",
                )

            cv_spec = {
                "phase": "preparation_discharge_cv_to_0p175a",
                "control": "CV",
                "direction": "discharge",
                "voltage_v": 2.5,
                "current_cutoff_a": 0.175,
                "terminations": [],
            }
            status, reason, step, message, trace = self._run_segment(
                spec=cv_spec, group="preparation"
            )
            if status != "completed":
                return self._fail_result(
                    status=status, phase=cv_spec["phase"], reason=reason,
                    message=message, failure_traceback=trace,
                )
            if step.get("termination_kind") != "CurrentTermination":
                return self._fail_result(
                    status="solver_failure", phase=cv_spec["phase"],
                    reason="discharge_cv_current_event_not_reached",
                )
            self._zero_anchor_discharge_capacity_ah = float(step["discharge_capacity_ah"][-1])
            self._observation = self._observation_from_step(
                step, model_time_s=self._model_time_s
            )
            self._observation["soc_fraction"] = 0.0
            self._observation["model_time_s"] = self._model_time_s

            recharge_target = self._soc_termination_from_anchor(
                "preparation_recharge_cc", 0.1, "charge"
            )
            recharge_spec = {
                "phase": "preparation_recharge_cc_to_10pct_soc",
                "control": "CC",
                "direction": "charge",
                "c_rate": 0.5,
                "terminations": [recharge_target],
                "upper_voltage_v": 4.2,
            }
            status, reason, step, message, trace = self._run_segment(
                spec=recharge_spec, group="preparation"
            )
            if status != "completed":
                return self._fail_result(
                    status=status, phase=recharge_spec["phase"], reason=reason,
                    message=message, failure_traceback=trace,
                )
            if step.get("termination_kind") == "VoltageTermination":
                return self._fail_result(
                    status="protocol_infeasible", phase=recharge_spec["phase"],
                    reason="4.2v_reached_before_preparation_10pct_soc",
                    violations=("preparation_recharge_voltage_limit",),
                    charge_time_s=self._preparation_time_s,
                )
            if step.get("termination_kind") != "CustomTermination":
                return self._fail_result(
                    status="solver_failure", phase=recharge_spec["phase"],
                    reason="preparation_10pct_soc_event_not_reached",
                )
            self._prepared = True
            return self._result(
                status="completed",
                phase="preparation",
                terminal_reason="prepared_at_10pct_soc",
                charge_time_s=float(self._trajectory[-1]["step_result"]["end_time_s"]
                                    - self._trajectory[-1]["step_result"]["start_time_s"]),
            )
        except Exception as exc:
            return self._fail_result(
                status="solver_failure",
                phase="preparation",
                reason="preparation_engine_exception",
                message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
            )

    def prepare_from_rpt_endpoint(self) -> EngineResult:
        """Charge 0.5C from the RPT endpoint to the 10% SOC preparation state."""
        if self._prepare_attempted or self._prepared:
            raise RuntimeError("endpoint preparation is a one-time operation for each branch")
        self._prepare_attempted = True
        self._call_trajectory = []
        self._call_degradation = {}
        self._call_lam_start = self.mechanical_lam_increment_mol
        if self._terminal:
            raise RuntimeError("cannot prepare a terminal endpoint branch")
        try:
            recharge_target = self._soc_termination_from_anchor(
                "preparation_recharge_cc", 0.1, "charge"
            )
            recharge_spec = {
                "phase": "preparation_recharge_cc_to_10pct_soc",
                "control": "CC",
                "direction": "charge",
                "c_rate": 0.5,
                "terminations": [recharge_target],
                "upper_voltage_v": 4.2,
            }
            status, reason, step, message, trace = self._run_segment(
                spec=recharge_spec, group="preparation"
            )
            if status != "completed":
                return self._fail_result(
                    status=status,
                    phase=recharge_spec["phase"],
                    reason=reason,
                    message=message,
                    failure_traceback=trace,
                )
            charge_time = float(step["end_time_s"] - step["start_time_s"])
            if step.get("termination_kind") == "VoltageTermination":
                return self._fail_result(
                    status="protocol_infeasible",
                    phase=recharge_spec["phase"],
                    reason="4.2v_reached_before_preparation_10pct_soc",
                    violations=("preparation_recharge_voltage_limit",),
                    charge_time_s=charge_time,
                )
            if step.get("termination_kind") != "CustomTermination":
                return self._fail_result(
                    status="solver_failure",
                    phase=recharge_spec["phase"],
                    reason="preparation_10pct_soc_event_not_reached",
                )
            self._prepared = True
            prepared_provenance = dict(self._state_provenance or {})
            prepared_provenance.update(
                {
                    "cell_id": self._resolve_positive_metadata(
                        "cell_id", prepared_provenance, getattr(self, "input_source", None), default=1
                    ),
                    "completed_cycle": 0,
                    "completed_event": "mscc_prepared_at_10pct_soc",
                    "protocol_code": "MSCC",
                    "state_kind": "pybamm_solution",
                    "upstream_protocol_mode": "mscc_interval",
                }
            )
            self._state_provenance = prepared_provenance
            return self._result(
                status="completed",
                phase="preparation",
                terminal_reason="prepared_at_10pct_soc",
                charge_time_s=charge_time,
            )
        except Exception as exc:
            return self._fail_result(
                status="solver_failure",
                phase="preparation",
                reason="preparation_engine_exception",
                message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
            )

    def run_cycle(self, action: Sequence[float]) -> EngineResult:
        """Run one MSCC charge and the 1C discharge back to 10% SOC."""
        if not self._prepared:
            raise RuntimeError("prepare the engine before running an MSCC cycle")
        if self._terminal:
            raise RuntimeError("the engine branch is terminal")
        rates = validate_mscc_action(action)
        self._call_trajectory = []
        self._call_degradation = {}
        self._call_lam_start = self.mechanical_lam_increment_mol
        charge_time_start = self._mscc_charge_time_s
        discharge_time_start = self._return_discharge_time_s
        cycle_number = self._cycles_completed + 1
        try:
            voltage_limited = False
            for phase, start, stop, rate, nominal_current in mscc_charge_schedule(rates):
                soc_event = self._soc_termination_from_anchor(
                    f"mscc_{phase}", stop, "charge"
                )
                spec = {
                    "phase": phase,
                    "control": "CC",
                    "direction": "charge",
                    "c_rate": rate,
                    "terminations": [soc_event],
                    "upper_voltage_v": 4.2,
                    "start_soc_fraction": start,
                    "target_soc_fraction": stop,
                    "nominal_current_a": nominal_current,
                }
                checkpoint = self._cycle_checkpoint()
                status, reason, step, message, trace = self._run_segment(
                    spec=spec, group="mscc_charge",
                    reaction_lithium_identity_policy="record",
                )
                elapsed_charge = self._mscc_charge_time_s - charge_time_start
                if status != "completed":
                    return self._fail_result(
                        status=status, phase=phase, reason=reason,
                        message=message, failure_traceback=trace,
                        charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                    )
                if step.get("termination_kind") == "VoltageTermination":
                    self._restore_cycle_checkpoint(checkpoint)
                    voltage_spec = {
                        "phase": phase,
                        "control": "CC",
                        "direction": "charge",
                        "c_rate": rate,
                        "terminations": [],
                        "upper_voltage_v": 4.2,
                        "start_soc_fraction": start,
                        "nominal_current_a": nominal_current,
                    }
                    cv_spec = self._tail_cv_spec()
                    status, reason, tail_steps, message, trace = self._run_segment(
                        specs=[voltage_spec, cv_spec], group="mscc_charge",
                        reaction_lithium_identity_policy="record",
                    )
                    elapsed_charge = self._mscc_charge_time_s - charge_time_start
                    if status != "completed":
                        return self._fail_result(
                            status=status, phase=phase, reason=reason,
                            message=message, failure_traceback=trace,
                            charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                        )
                    cc_step, cv_step = tail_steps
                    if cc_step.get("termination_kind") != "VoltageTermination":
                        return self._fail_result(
                            status="solver_failure", phase=phase,
                            reason="early_4p2v_cc_event_not_reached",
                            charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                        )
                    if cv_step.get("termination_kind") != "CurrentTermination":
                        return self._fail_result(
                            status="solver_failure", phase=cv_spec["phase"],
                            reason="cv_0p05c_cutoff_not_reached",
                            charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                        )
                    voltage_limited = True
                    break
                if step.get("termination_kind") != "CustomTermination":
                    return self._fail_result(
                        status="solver_failure", phase=phase,
                        reason="named_soc_event_not_reached",
                        charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                    )

            if not voltage_limited:
                cv_spec = self._tail_cv_spec()
                status, reason, step, message, trace = self._run_segment(
                    spec=cv_spec, group="mscc_charge",
                    reaction_lithium_identity_policy="record",
                )
                elapsed_charge = self._mscc_charge_time_s - charge_time_start
                if status != "completed":
                    return self._fail_result(
                        status=status, phase=cv_spec["phase"], reason=reason,
                        message=message, failure_traceback=trace,
                        charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                    )
                if step.get("termination_kind") != "CurrentTermination":
                    return self._fail_result(
                        status="solver_failure", phase=cv_spec["phase"],
                        reason="cv_0p05c_cutoff_not_reached",
                        charge_time_s=elapsed_charge, mscc_charge_time_s=elapsed_charge,
                    )

            charge_time = self._mscc_charge_time_s - charge_time_start
            discharge_target = self._soc_termination_from_anchor(
                "mscc_return_discharge", 0.1, "discharge"
            )
            discharge_spec = {
                "phase": "return_discharge_1c_to_10pct_soc",
                "control": "CC",
                "direction": "discharge",
                "c_rate": 1.0,
                "terminations": [discharge_target],
                "lower_voltage_v": 2.5,
                "target_soc_fraction": 0.1,
            }
            status, reason, step, message, trace = self._run_segment(
                spec=discharge_spec, group="return_discharge",
                reaction_lithium_identity_policy="record",
            )
            return_time = self._return_discharge_time_s - discharge_time_start
            if status != "completed":
                return self._fail_result(
                    status=status, phase=discharge_spec["phase"], reason=reason,
                    message=message, failure_traceback=trace,
                    charge_time_s=charge_time, mscc_charge_time_s=charge_time,
                    return_discharge_time_s=return_time,
                )
            if step.get("termination_kind") == "VoltageTermination":
                return self._fail_result(
                    status="protocol_infeasible", phase=discharge_spec["phase"],
                    reason="2.5v_reached_before_return_to_10pct_soc",
                    violations=("return_discharge_voltage_limit",),
                    charge_time_s=charge_time, mscc_charge_time_s=charge_time,
                    return_discharge_time_s=return_time,
                )
            if step.get("termination_kind") != "CustomTermination":
                return self._fail_result(
                    status="solver_failure", phase=discharge_spec["phase"],
                    reason="return_10pct_soc_event_not_reached",
                    charge_time_s=charge_time, mscc_charge_time_s=charge_time,
                    return_discharge_time_s=return_time,
                )
            identity_residual = mscc_cycle_lithium_identity_residual_mol(self._call_trajectory)
            if abs(identity_residual) > self.amount_tolerance_mol:
                return self._fail_result(
                    status="boundary_rejected", phase="mscc_cycle",
                    reason="cycle_lithium_identity_residual_exceeds_tolerance",
                    message=(
                        "MSCC cycle lithium-identity residual "
                        f"{identity_residual} mol exceeds {self.amount_tolerance_mol} mol"
                    ),
                    charge_time_s=charge_time, mscc_charge_time_s=charge_time,
                    return_discharge_time_s=return_time,
                )

            self._cycles_completed = cycle_number
            return self._result(
                status="completed",
                phase="mscc_cycle",
                terminal_reason="mscc_charge_and_return_discharge_complete",
                charge_time_s=charge_time,
                mscc_charge_time_s=charge_time,
                return_discharge_time_s=return_time,
            )
        except Exception as exc:
            elapsed_charge = self._mscc_charge_time_s - charge_time_start
            return self._fail_result(
                status="solver_failure",
                phase="mscc_cycle",
                reason="mscc_engine_exception",
                message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
                charge_time_s=elapsed_charge,
                mscc_charge_time_s=elapsed_charge,
                return_discharge_time_s=self._return_discharge_time_s - discharge_time_start,
            )

    def _run_diagnostic_pair(
        self,
        *,
        specs: Sequence[Mapping[str, Any]],
        batch_phase: str,
        failure_status: str,
        cc_reason: str,
        cv_reason: str,
    ) -> tuple[list[Mapping[str, Any]] | None, dict[str, Any] | None, float]:
        """Run one CC+CV 0.1C diagnostic batch and validate both step terminations."""
        status, reason, steps, message, trace = self._run_segment(
            specs=specs,
            group="endpoint_0p1c_diagnostic",
            reaction_lithium_identity_policy="record",
            batch_phase=batch_phase,
        )
        elapsed_s = 0.0
        if isinstance(steps, Sequence):
            elapsed_s = float(
                sum(
                    float(item["end_time_s"] - item["start_time_s"])
                    for item in steps
                    if isinstance(item, Mapping) and "end_time_s" in item and "start_time_s" in item
                )
            )
        if status != "completed":
            return None, {
                "status": failure_status,
                "terminal_reason": reason,
                "failure_message": message,
                "traceback": trace,
            }, elapsed_s
        if not isinstance(steps, Sequence) or len(steps) != 2:
            return None, {
                "status": failure_status,
                "terminal_reason": f"{batch_phase}_incomplete_step_results",
                "failure_message": f"expected 2 steps in {batch_phase}, got {0 if steps is None else len(steps)}",
                "traceback": None,
            }, elapsed_s
        cc_step, cv_step = steps
        if cc_step.get("termination_kind") != "VoltageTermination":
            return None, {
                "status": failure_status,
                "terminal_reason": cc_reason,
                "failure_message": f"unexpected CC termination_kind: {cc_step.get('termination_kind')!r}",
                "traceback": None,
            }, elapsed_s
        if cv_step.get("termination_kind") != "CurrentTermination":
            return None, {
                "status": failure_status,
                "terminal_reason": cv_reason,
                "failure_message": f"unexpected CV termination_kind: {cv_step.get('termination_kind')!r}",
                "traceback": None,
            }, elapsed_s
        return list(steps), None, elapsed_s

    def run_0p1c_capacity_qv_diagnostic(
        self,
        *,
        observation_qv: Any | None = None,
        anchor_discharge_capacity_ah: float | None = None,
    ) -> dict[str, Any]:
        """Measure post-MSCC 0.1C full-charge + 0.1C full-discharge capacity and Q-V."""
        from mscc_simulation.endpoint_initial_state import compute_0p1c_qv_summary

        if self._terminal:
            raise RuntimeError("cannot run 0.1C diagnostic on a terminal MSCC engine branch")
        if not self._prepared or self._state is None:
            raise RuntimeError("prepare the MSCC engine before running the 0.1C diagnostic")
        self._call_trajectory = []
        self._call_degradation = {}
        self._call_lam_start = self.mechanical_lam_increment_mol
        baseline_cap = getattr(self, "_baseline_0p1c_discharge_capacity_ah", None)
        anchor_ref = (
            float(anchor_discharge_capacity_ah)
            if anchor_discharge_capacity_ah is not None
            else (
                float(baseline_cap)
                if baseline_cap is not None
                else (
                    None
                    if self._zero_anchor_discharge_capacity_ah is None
                    else float(self._zero_anchor_discharge_capacity_ah)
                )
            )
        )

        charge_specs = (
            {
                "phase": "endpoint_0p1c_charge_cc_to_4p2v",
                "control": "CC",
                "direction": "charge",
                "c_rate": 0.1,
                "upper_voltage_v": 4.2,
                "terminations": [],
            },
            {
                **self._tail_cv_spec(),
                "phase": "endpoint_0p1c_charge_cv_to_0p175a",
            },
        )
        discharge_specs = (
            {
                "phase": "endpoint_0p1c_discharge_cc_to_2p5v",
                "control": "CC",
                "direction": "discharge",
                "c_rate": 0.1,
                "lower_voltage_v": 2.5,
                "terminations": [],
            },
            {
                "phase": "endpoint_0p1c_discharge_cv_to_0p175a",
                "control": "CV",
                "direction": "discharge",
                "voltage_v": 2.5,
                "current_cutoff_a": 0.175,
                "terminations": [],
            },
        )

        charge_time_s = 0.0
        discharge_time_s = 0.0

        def _failure_payload(
            *,
            status: str,
            terminal_reason: str,
            failure_message: str | None = None,
            failure_traceback: str | None = None,
            qv_summary: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            return {
                "status": status,
                "phase": "endpoint_0p1c_diagnostic",
                "terminal_reason": terminal_reason,
                "failure_message": failure_message,
                "traceback": failure_traceback,
                "cycles_completed_at_measurement": int(self._cycles_completed),
                "model_time_s": float(self._model_time_s),
                "charge_time_s": charge_time_s,
                "discharge_time_s": discharge_time_s,
                "discharge_capacity_ah": None,
                "nominal_soh": None,
                "soh_vs_anchor": None,
                "anchor_discharge_capacity_ah": anchor_ref,
                "qv_summary": qv_summary,
                "trajectory": list(deepcopy(self._call_trajectory)),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

        try:
            _, charge_failure, charge_time_s = self._run_diagnostic_pair(
                specs=charge_specs,
                batch_phase="endpoint_0p1c_charge",
                failure_status="charge_failed",
                cc_reason="endpoint_0p1c_charge_cc_cutoff_not_reached",
                cv_reason="endpoint_0p1c_charge_cv_cutoff_not_reached",
            )
            if charge_failure is not None:
                return _failure_payload(
                    status=charge_failure["status"],
                    terminal_reason=charge_failure["terminal_reason"],
                    failure_message=charge_failure["failure_message"],
                    failure_traceback=charge_failure["traceback"],
                )

            discharge_steps, discharge_failure, discharge_time_s = self._run_diagnostic_pair(
                specs=discharge_specs,
                batch_phase="endpoint_0p1c_discharge",
                failure_status="discharge_failed",
                cc_reason="endpoint_0p1c_discharge_cc_cutoff_not_reached",
                cv_reason="endpoint_0p1c_discharge_cv_cutoff_not_reached",
            )
            if discharge_failure is not None:
                return _failure_payload(
                    status=discharge_failure["status"],
                    terminal_reason=discharge_failure["terminal_reason"],
                    failure_message=discharge_failure["failure_message"],
                    failure_traceback=discharge_failure["traceback"],
                )

            qv_summary = compute_0p1c_qv_summary(discharge_steps, observation_qv)
            if qv_summary.get("status") != "completed":
                return _failure_payload(
                    status="qv_extraction_failed",
                    terminal_reason="qv_summary_extraction_failed",
                    failure_message=qv_summary.get("error"),
                    qv_summary=qv_summary,
                )

            capacity_ah = float(qv_summary["model_capacity_ah"])
            return {
                "status": "completed",
                "phase": "endpoint_0p1c_diagnostic",
                "terminal_reason": "endpoint_0p1c_charge_and_discharge_complete",
                "cycles_completed_at_measurement": int(self._cycles_completed),
                "model_time_s": float(self._model_time_s),
                "charge_time_s": charge_time_s,
                "discharge_time_s": discharge_time_s,
                "discharge_capacity_ah": capacity_ah,
                "nominal_soh": capacity_ah / SOC_CAPACITY_AH,
                "soh_vs_anchor": (
                    capacity_ah / anchor_ref
                    if anchor_ref is not None and anchor_ref > 0
                    else None
                ),
                "anchor_discharge_capacity_ah": anchor_ref,
                "qv_summary": qv_summary,
                "degradation": {
                    **deepcopy(self._call_degradation),
                    "mechanical_lam_increment_mol": (
                        self.mechanical_lam_increment_mol - self._call_lam_start
                    ),
                },
                "degradation_units": dict(DEGRADATION_UNITS),
                "trajectory": list(deepcopy(self._call_trajectory)),
                "failure_message": None,
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        except Exception as exc:
            return _failure_payload(
                status="exception",
                terminal_reason="endpoint_0p1c_diagnostic_exception",
                failure_message=f"{type(exc).__name__}: {exc}",
                failure_traceback=traceback.format_exc(),
            )

    def run_0p1c_nominal_rpt_capacity_measurement(
        self,
        *,
        rpt_cycle: int,
        reference: Mapping[str, Any],
        method_contract: Mapping[str, Any] | None = None,
        observation_qv: Any | None = None,
        observed: Mapping[str, Any] | None = None,
        anchor_discharge_capacity_ah: float | None = None,
    ) -> dict[str, Any]:
        """Run the nominal 0.1C pulse/full-charge/full-discharge mode on this branch.

        This is a measurement branch. It deliberately runs only the registered
        0.1C RPT mode, never exports a checkpoint, and marks the result as a
        partial RPT. Callers should invoke it on ``fork()`` so the MSCC state
        used for the next cycle remains untouched.
        """
        from mscc_simulation.endpoint_initial_state import compute_0p1c_qv_summary
        import mscc_simulation.rpt_protocol as rpt_mod

        if self._terminal:
            raise RuntimeError("cannot run a nominal RPT measurement on a terminal branch")
        if not self._prepared or self._state is None:
            raise RuntimeError("prepare the engine before running a nominal RPT measurement")
        target_rpt = self._require_positive_int(
            rpt_cycle, message="rpt_cycle must be a positive integer"
        )
        if not isinstance(reference, Mapping):
            raise TypeError("reference must be a mapping")
        ref_cell_id = self._require_positive_int(
            reference.get("cell_id"), message="reference must include a positive integer cell_id"
        )
        provenance = self._state_provenance or {}
        state_cell_id = self._require_positive_int(
            provenance.get("cell_id"),
            message="MSCC measurement state provenance must include a positive integer cell_id",
        )
        if state_cell_id != ref_cell_id:
            raise ValueError(f"MSCC measurement cell_id {state_cell_id} != reference cell_id {ref_cell_id}")
        baseline_cap = getattr(self, "_baseline_0p1c_discharge_capacity_ah", None)
        anchor_ref = (
            float(anchor_discharge_capacity_ah)
            if anchor_discharge_capacity_ah is not None
            else (
                float(baseline_cap)
                if baseline_cap is not None
                else (
                    None
                    if self._zero_anchor_discharge_capacity_ah is None
                    else float(self._zero_anchor_discharge_capacity_ah)
                )
            )
        )
        start_model_time_s = float(self._model_time_s)
        rpt = rpt_mod.run_nominal_rpt(
            rpt_cycle=target_rpt,
            reference=reference,
            starting_solution=self._state,
            starting_state_provenance=dict(provenance),
            boundary=self.boundary,
            handoff=self._handoff(),
            mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
            full_parameter_values=self.parameter_values,
            log10_7d_parameters=self.log10_7d_parameters,
            solver_factory=self.solver_factory,
            max_step_duration=self.max_step_duration,
            var_pts=self.var_pts,
            amount_tolerance_mol=self.amount_tolerance_mol,
            volume_tolerance_m3=self.volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
            anchor_at_0p1c_discharge=False,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=NEGATIVE_JTOT_ATOL_A_M2,
            incoming_protocol_mode="mscc_interval",
            method_contract=method_contract,
            observed=observed,
            mode_c_rates=(0.1,),
            on_full_charge_state=None,
            **(
                {"equation_diagnostic": getattr(self, "equation_diagnostic")}
                if getattr(self, "equation_diagnostic", None) is not None
                else {}
            ),
        )
        if rpt.get("status") != "completed" or rpt.get("full_rpt_protocol_complete") is not False:
            return {
                "status": str(rpt.get("status", "rpt_failed")),
                "phase": "endpoint_0p1c_nominal_rpt_measurement",
                "rpt_cycle": target_rpt,
                "full_nominal_rpt_complete": False,
                "checkpoint_exported": False,
                "cycles_completed_at_measurement": int(self._cycles_completed),
                "model_time_s": start_model_time_s + float(rpt.get("completed_model_time_s", 0.0)),
                "discharge_capacity_ah": None,
                "anchor_discharge_capacity_ah": anchor_ref,
                "qv_summary": None,
                "pulse_diagnostics": rpt.get("pulse_diagnostics"),
                "failure_message": rpt.get("failure_message"),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        cap_record = rpt.get("capacity_observation_record") or {}
        discharge_steps = (cap_record.get("forward") or {}).get("step_results")
        qv_summary = compute_0p1c_qv_summary(discharge_steps, observation_qv)
        if qv_summary.get("status") != "completed":
            return {
                "status": "qv_extraction_failed",
                "phase": "endpoint_0p1c_nominal_rpt_measurement",
                "rpt_cycle": target_rpt,
                "full_nominal_rpt_complete": False,
                "checkpoint_exported": False,
                "cycles_completed_at_measurement": int(self._cycles_completed),
                "model_time_s": start_model_time_s + float(rpt.get("completed_model_time_s", 0.0)),
                "discharge_capacity_ah": None,
                "anchor_discharge_capacity_ah": anchor_ref,
                "qv_summary": qv_summary,
                "pulse_diagnostics": rpt.get("pulse_diagnostics"),
                "failure_message": qv_summary.get("error"),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        capacity_ah = float(qv_summary["model_capacity_ah"])
        self._state = rpt["continuation_solution"]
        self.boundary = rpt["final_boundary"]
        self._pending_handoff = rpt["final_handoff"]
        self.mechanical_lam_increment_mol = float(rpt["mechanical_lam_increment_mol"])
        self._model_time_s = start_model_time_s + float(rpt.get("completed_model_time_s", 0.0))
        self._state_provenance = dict(rpt["continuation_state_provenance"])
        self._terminal = True
        return {
            "status": "completed",
            "phase": "endpoint_0p1c_nominal_rpt_measurement",
            "terminal_reason": "endpoint_0p1c_nominal_mode_complete",
            "rpt_cycle": target_rpt,
            "full_nominal_rpt_complete": False,
            "checkpoint_exported": False,
            "cycles_completed_at_measurement": int(self._cycles_completed),
            "model_time_s": float(self._model_time_s),
            "rpt_elapsed_model_time_s": float(rpt.get("completed_model_time_s", 0.0)),
            "discharge_capacity_ah": capacity_ah,
            "nominal_soh": capacity_ah / SOC_CAPACITY_AH,
            "soh_vs_anchor": (
                capacity_ah / anchor_ref
                if anchor_ref is not None and anchor_ref > 0
                else None
            ),
            "anchor_discharge_capacity_ah": anchor_ref,
            "qv_summary": qv_summary,
            "pulse_diagnostics": rpt.get("pulse_diagnostics"),
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def run_nominal_rpt_and_export_checkpoint(
        self,
        *,
        rpt_cycle: int,
        reference: Mapping[str, Any],
        method_contract: Mapping[str, Any],
        checkpoint_dir: str | Path | None = None,
        observation_qv: Any | None = None,
        observed: Mapping[str, Any] | None = None,
        anchor_discharge_capacity_ah: float | None = None,
    ) -> dict[str, Any]:
        """Run the complete two-mode nominal RPT from post-MSCC 10% SOC and optionally export a checkpoint.

        The RPT full-charge state is staged in memory when batch 17 completes and
        persisted via ``save_endpoint_checkpoint`` ONLY after the entire nominal
        RPT (both 0.1C and 0.5C modes) completes without failure.
        """
        from mscc_simulation.ageing_forward import MSCC_RETURN_COMPLETE_EVENT
        from mscc_simulation.endpoint_initial_state import compute_0p1c_qv_summary
        from mscc_simulation.endpoint_state import (
            _CHECKPOINT_METADATA_FILE,
            save_endpoint_checkpoint,
        )
        from pathlib import Path
        import mscc_simulation.rpt_protocol as rpt_mod

        if self._terminal:
            raise RuntimeError("cannot run nominal RPT on a terminal MSCC engine branch")
        if not self._prepared or self._state is None:
            raise RuntimeError("prepare the MSCC engine before running the terminal nominal RPT")
        provenance = self._state_provenance or {}
        if (
            provenance.get("completed_event") != MSCC_RETURN_COMPLETE_EVENT
            or provenance.get("protocol_code") != "MSCC"
            or provenance.get("state_kind") != "pybamm_solution"
        ):
            raise ValueError(
                "nominal RPT checkpoint export requires a completed MSCC 10%-SOC return state"
            )
        target_rpt = self._require_positive_int(
            rpt_cycle, message="rpt_cycle must be a positive integer"
        )
        ref_cell_id = self._require_positive_int(
            reference.get("cell_id") if isinstance(reference, Mapping) else None,
            message="reference must include a positive integer cell_id",
        )
        state_cell_id = self._require_positive_int(
            provenance.get("cell_id"),
            message="MSCC state provenance must include a positive integer cell_id",
        )
        if state_cell_id != ref_cell_id:
            raise ValueError(
                f"MSCC cell_id {state_cell_id} != RPT reference cell_id {ref_cell_id}"
            )
        target_ckpt_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
        if target_ckpt_dir is not None and (target_ckpt_dir / _CHECKPOINT_METADATA_FILE).exists():
            raise FileExistsError(
                f"endpoint checkpoint already exists: {target_ckpt_dir / _CHECKPOINT_METADATA_FILE}"
            )

        baseline_cap = getattr(self, "_baseline_0p1c_discharge_capacity_ah", None)
        anchor_ref = (
            float(anchor_discharge_capacity_ah)
            if anchor_discharge_capacity_ah is not None
            else (
                float(baseline_cap)
                if baseline_cap is not None
                else (
                    None
                    if self._zero_anchor_discharge_capacity_ah is None
                    else float(self._zero_anchor_discharge_capacity_ah)
                )
            )
        )
        start_model_time_s = float(self._model_time_s)
        staged_checkpoints: list[dict[str, Any]] = []

        def _stage_full_charge(payload: Mapping[str, Any]) -> None:
            staged = dict(payload)
            staged["model_time_s"] = start_model_time_s + float(payload["model_time_s"])
            staged_prov = dict(payload["provenance"])
            staged_prov["upstream_protocol_mode"] = "mscc_interval"
            staged_prov["incoming_protocol_code"] = "MSCC"
            staged["provenance"] = staged_prov
            staged_checkpoints.append(staged)

        rpt = rpt_mod.run_nominal_rpt(
            rpt_cycle=target_rpt,
            reference=reference,
            starting_solution=self._state,
            starting_state_provenance=dict(provenance),
            boundary=self.boundary,
            handoff=self._handoff(),
            mechanical_lam_increment_mol=self.mechanical_lam_increment_mol,
            full_parameter_values=self.parameter_values,
            log10_7d_parameters=self.log10_7d_parameters,
            solver_factory=self.solver_factory,
            max_step_duration=self.max_step_duration,
            var_pts=self.var_pts,
            amount_tolerance_mol=self.amount_tolerance_mol,
            volume_tolerance_m3=self.volume_tolerance_m3,
            ec_partial_molar_volume_m3_mol=self.ec_partial_molar_volume_m3_mol,
            anchor_at_0p1c_discharge=False,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=NEGATIVE_JTOT_ATOL_A_M2,
            incoming_protocol_mode="mscc_interval",
            method_contract=method_contract,
            observed=observed,
            on_full_charge_state=_stage_full_charge,
            **(
                {"equation_diagnostic": getattr(self, "equation_diagnostic")}
                if getattr(self, "equation_diagnostic", None) is not None
                else {}
            ),
        )

        if (
            rpt.get("status") != "completed"
            or rpt.get("full_rpt_protocol_complete") is not True
            or len(staged_checkpoints) != 1
        ):
            return {
                "status": str(rpt.get("status", "rpt_failed")),
                "phase": "endpoint_nominal_rpt",
                "rpt_cycle": target_rpt,
                "full_rpt_protocol_complete": False,
                "checkpoint_exported": False,
                "checkpoint_path": None,
                "checkpoint_provenance": None,
                "continuation_state_provenance": rpt.get("continuation_state_provenance"),
                "failure_message": rpt.get("failure_message")
                or (
                    "nominal RPT full-charge state was not captured cleanly"
                    if rpt.get("status") == "completed"
                    else None
                ),
                "cycles_completed_at_measurement": int(self._cycles_completed),
                "model_time_s": start_model_time_s + float(rpt.get("completed_model_time_s", 0.0)),
                "discharge_capacity_ah": None,
                "nominal_soh": None,
                "soh_vs_anchor": None,
                "anchor_discharge_capacity_ah": anchor_ref,
                "qv_summary": None,
                "pulse_diagnostics": rpt.get("pulse_diagnostics"),
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

        saved_path: Path | None = None
        if target_ckpt_dir is not None:
            saved_path = save_endpoint_checkpoint(target_ckpt_dir, staged_checkpoints[0])

        cap_record = rpt.get("capacity_observation_record") or {}
        discharge_steps = (cap_record.get("forward") or {}).get("step_results")
        qv_summary = compute_0p1c_qv_summary(discharge_steps, observation_qv)
        capacity_ah = (
            float(qv_summary["model_capacity_ah"])
            if qv_summary.get("status") == "completed"
            else None
        )

        self._state = rpt["continuation_solution"]
        self.boundary = rpt["final_boundary"]
        self._pending_handoff = rpt["final_handoff"]
        self.mechanical_lam_increment_mol = float(rpt["mechanical_lam_increment_mol"])
        self._model_time_s = start_model_time_s + float(rpt.get("completed_model_time_s", 0.0))
        self._state_provenance = dict(rpt["continuation_state_provenance"])
        self._terminal = True

        return {
            "status": "completed",
            "phase": "endpoint_nominal_rpt",
            "rpt_cycle": target_rpt,
            "full_rpt_protocol_complete": True,
            "checkpoint_exported": saved_path is not None,
            "checkpoint_path": None if saved_path is None else str(saved_path),
            "checkpoint_provenance": dict(staged_checkpoints[0]["provenance"]),
            "continuation_state_provenance": dict(rpt["continuation_state_provenance"]),
            "cycles_completed_at_measurement": int(self._cycles_completed),
            "model_time_s": float(self._model_time_s),
            "rpt_elapsed_model_time_s": float(rpt.get("completed_model_time_s", 0.0)),
            "discharge_capacity_ah": capacity_ah,
            "nominal_soh": (None if capacity_ah is None else capacity_ah / SOC_CAPACITY_AH),
            "soh_vs_anchor": (
                capacity_ah / anchor_ref
                if capacity_ah is not None and anchor_ref is not None and anchor_ref > 0
                else None
            ),
            "anchor_discharge_capacity_ah": anchor_ref,
            "qv_summary": qv_summary,
            "pulse_diagnostics": rpt.get("pulse_diagnostics"),
            "failure_message": None,
            "source_matched": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }


class _MSCCWettedDomainForward(JouleMj1WettedDomainForward):
    """Thin custom-termination adapter around the current wetted-domain runner."""

    def _make_steps(self, specs):
        steps = []
        for spec in specs:
            phase = spec["phase"]
            direction = spec["direction"]
            terms = list(spec.get("terminations", ()))
            if "upper_voltage_v" in spec:
                terms.append(f"{float(spec['upper_voltage_v']):g} V")
            if "lower_voltage_v" in spec:
                terms.append(f"{float(spec['lower_voltage_v']):g} V")
            if "current_cutoff_a" in spec:
                terms.append(f"{float(spec['current_cutoff_a']):g} A")
            if not terms:
                raise ValueError(f"{phase} requires a named termination event")
            common = {
                "duration": self.max_step_duration,
                "termination": terms,
                "description": phase,
                "tags": [phase],
                "direction": direction,
                "skip_ok": False,
            }
            if spec["control"] == "CC":
                rate = float(spec["c_rate"])
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError(f"{phase} requires a positive finite C-rate")
                sign = -1.0 if direction == "charge" else 1.0
                step = self.pybamm.step.current(sign * rate * SOC_CAPACITY_AH, **common)
            elif spec["control"] == "CV":
                step = self.pybamm.step.voltage(float(spec["voltage_v"]), **common)
            else:
                raise ValueError(f"unknown MSCC control {spec['control']!r}")
            steps.append(step)
        return steps

    def _step_evidence(self, spec, step, step_solution):
        if len(step.termination) == 1:
            row = super()._step_evidence(spec, step, step_solution)
            selected = step.termination[0]
        else:
            actual = str(getattr(step_solution, "termination", ""))
            matching = [
                termination for termination in step.termination
                if actual == f"event: {termination.get_event_name(step)}"
            ]
            selected = matching[0] if matching else step.termination[0]
            proxy = copy(step)
            proxy.termination = [selected]
            row = super()._step_evidence(spec, proxy, step_solution)
            row["event_completed"] = bool(matching)
            row["expected_terminations"] = [
                f"event: {termination.get_event_name(step)}"
                for termination in step.termination
            ]
        row["termination_kind"] = type(selected).__name__
        row["termination_event_name"] = selected.get_event_name(step)
        return row

