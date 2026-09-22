"""Fail-closed SBI-gated, coulomb-counted BOL initialization contract."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Callable, Mapping

import numpy as np

from configs.cell_specs.lg_mj1_spec import CAPA_NOM, PARAMS_LOG_FLAG, get_base_params_mj1


SBI_PARAMETER_ORDER = tuple(PARAMS_LOG_FLAG)
SBI_LOG_FLAGS = tuple(PARAMS_LOG_FLAG[name] for name in SBI_PARAMETER_ORDER)
BOL_C_RATE = 0.5
PICKLE_PRIOR_LOW = np.array(
    [-16.0, -16.0, -8.0, -8.0, 0.3, 0.3, -5.0, 0.4, 0.4, 0.473, 0.193]
)
PICKLE_PRIOR_HIGH = np.array(
    [-10.0, -10.0, -2.0, -2.0, 6.0, 2.8, -1.0, 0.9, 0.9, 0.873, 0.3755]
)


class InitializationGateError(ValueError):
    """Raised when a BOL state cannot be established under the MJ1 contract."""


@dataclass(frozen=True)
class CoulombLeg:
    name: str
    direction: str
    c_rate: float
    current_a: float
    target_ah: float | None
    target_soc: float
    voltage_limit_v: float


@dataclass(frozen=True)
class BolConditioningPlan:
    effective_capacity_ah: float
    legs: tuple[CoulombLeg, CoulombLeg, CoulombLeg]
    counts_toward_life: bool = False
    counts_toward_reward: bool = False


@dataclass(frozen=True)
class LegExecution:
    delivered_ah: float
    voltage_limit_reached: bool
    state: object


@dataclass(frozen=True)
class BolInitializationResult:
    intrinsic_parameters: tuple[float, ...]
    effective_capacity_ah: float
    plan: BolConditioningPlan
    final_state: object


LegRunner = Callable[[Mapping[str, object], CoulombLeg, object | None], LegExecution]


def leg_experiment_string(leg: CoulombLeg) -> str:
    """Translate a project-sign Coulomb leg to an explicit PyBaMM experiment step."""
    if leg.direction not in {"charge", "discharge"}:
        raise ValueError("BOL leg direction must be charge or discharge")
    verb = "Charge" if leg.direction == "charge" else "Discharge"
    current = abs(leg.current_a)
    if not isfinite(current) or current <= 0:
        raise InitializationGateError("BOL leg current must be finite and nonzero")
    if leg.target_ah is None:
        return f"{verb} at {current:g} A until {leg.voltage_limit_v:g} V"
    duration_h = leg.target_ah / current
    return (
        f"{verb} at {current:g} A for {duration_h:.6f} hours "
        f"or until {leg.voltage_limit_v:g} V"
    )


def integrate_leg_capacity_ah(time_s: object, current_a: object) -> float:
    """Integrate absolute current over one solved BOL leg."""
    time = np.asarray(time_s, dtype=float)
    current = np.asarray(current_a, dtype=float)
    if (
        time.ndim != 1
        or current.shape != time.shape
        or len(time) < 2
        or not np.isfinite(time).all()
        or not np.isfinite(current).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise InitializationGateError("BOL leg requires finite, strictly increasing time and current")
    return float(np.trapezoid(np.abs(current), time) / 3600.0)


@dataclass
class CasadiSafeMj1BolRunner:
    """Author-consistent 11D-only DFN runner for the gated BOL sequence."""

    rtol: float = 1e-3
    atol: float = 1e-3
    var_pts: dict[str, int] = field(
        default_factory=lambda: {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
    )

    def voltage_limit_reached(self, leg: CoulombLeg, terminal_voltage_v: float) -> bool:
        voltage = float(terminal_voltage_v)
        if not isfinite(voltage):
            raise InitializationGateError("terminal voltage is nonfinite")
        if leg.direction == "discharge":
            return voltage <= leg.voltage_limit_v
        if leg.direction == "charge":
            return voltage >= leg.voltage_limit_v
        raise ValueError("BOL leg direction must be charge or discharge")

    def __call__(
        self,
        parameter_values: Mapping[str, object],
        leg: CoulombLeg,
        starting_state: object | None,
    ) -> LegExecution:
        import pybamm

        model = pybamm.lithium_ion.DFN(
            options={"SEI": "constant", "SEI film resistance": "distributed"}
        )
        values = pybamm.ParameterValues(dict(parameter_values))
        solver = pybamm.CasadiSolver(
            mode="safe",
            rtol=self.rtol,
            atol=self.atol,
            return_solution_if_failed_early=True,
        )
        experiment = pybamm.Experiment([leg_experiment_string(leg)])
        simulation = pybamm.Simulation(
            model,
            parameter_values=values,
            experiment=experiment,
            solver=solver,
            var_pts=self.var_pts,
        )
        solve_kwargs = {}
        if starting_state is not None:
            solve_kwargs["starting_solution"] = starting_state
        solution = simulation.solve(**solve_kwargs)
        step = solution.cycles[-1].steps[-1]
        delivered_ah = integrate_leg_capacity_ah(
            step["Time [s]"].entries, step["Current [A]"].entries
        )
        voltage = float(step["Terminal voltage [V]"].entries[-1])
        return LegExecution(
            delivered_ah=delivered_ah,
            voltage_limit_reached=self.voltage_limit_reached(leg, voltage),
            state=solution,
        )


def require_initialization_gate(metadata: Mapping[str, object]) -> None:
    """Require a formal, independently validated 11D SBI posterior."""
    if metadata.get("formal_posterior_ready") is not True:
        raise InitializationGateError("formal posterior is required for BOL initialization")
    if metadata.get("posterior_predictive_status") != "passed":
        raise InitializationGateError(
            "independent posterior-predictive Gate must pass before BOL initialization"
        )
    if (
        metadata.get("sample_count") != 50000
        or metadata.get("parameter_dimension") != 11
        or metadata.get("parameter_space") != "model_prior_coordinates"
    ):
        raise InitializationGateError(
            "formal BOL initialization requires the 50,000 x 11 model-coordinate posterior"
        )


def build_bol_conditioning_plan(effective_capacity_ah: float) -> BolConditioningPlan:
    """Create the mandatory anchor → 90% → 10% plan for one accepted sample."""
    q_eff = float(effective_capacity_ah)
    if not isfinite(q_eff) or q_eff <= 0:
        raise InitializationGateError("effective capacity must be finite and positive")
    current_a = BOL_C_RATE * CAPA_NOM
    return BolConditioningPlan(
        effective_capacity_ah=q_eff,
        legs=(
            CoulombLeg(
                name="soc_zero_anchor",
                direction="discharge",
                c_rate=0.5,
                current_a=-current_a,
                target_ah=None,
                target_soc=0.0,
                voltage_limit_v=2.5,
            ),
            CoulombLeg(
                name="charge_to_90pct",
                direction="charge",
                c_rate=0.5,
                current_a=current_a,
                target_ah=0.9 * q_eff,
                target_soc=0.9,
                voltage_limit_v=4.2,
            ),
            CoulombLeg(
                name="discharge_to_10pct",
                direction="discharge",
                c_rate=0.5,
                current_a=-current_a,
                target_ah=0.8 * q_eff,
                target_soc=0.1,
                voltage_limit_v=2.5,
            ),
        ),
    )


def decode_mj1_intrinsic_sample(sample: object) -> tuple[float, ...]:
    """Decode the fixed-model coordinate system for the matching MJ1 parameter set."""
    values = np.asarray(sample, dtype=float)
    if values.shape != (11,) or not np.isfinite(values).all():
        raise InitializationGateError("intrinsic sample must be a finite 11D vector")
    if np.any(values < PICKLE_PRIOR_LOW) or np.any(values > PICKLE_PRIOR_HIGH):
        raise InitializationGateError("intrinsic sample is outside fixed pickle prior support")
    decoded = tuple(
        10.0**raw if is_log else float(raw)
        for raw, is_log in zip(values, SBI_LOG_FLAGS, strict=True)
    )
    if not all(isfinite(value) and value > 0 for value in decoded[:4]) or not isfinite(
        decoded[6]
    ):
        raise InitializationGateError("decoded MJ1 transport parameters are nonfinite")
    return decoded


def _anchor_leg() -> CoulombLeg:
    return CoulombLeg(
        name="soc_zero_anchor",
        direction="discharge",
        c_rate=BOL_C_RATE,
        current_a=-BOL_C_RATE * CAPA_NOM,
        target_ah=None,
        target_soc=0.0,
        voltage_limit_v=2.5,
    )


def _run_leg(
    runner: LegRunner,
    parameter_values: Mapping[str, object],
    leg: CoulombLeg,
    starting_state: object | None,
) -> LegExecution:
    execution = runner(parameter_values, leg, starting_state)
    if not isinstance(execution, LegExecution):
        raise TypeError("BOL runner must return LegExecution")
    require_leg_completion(
        leg, execution.delivered_ah, execution.voltage_limit_reached
    )
    return execution


def execute_bol_initialization(
    posterior_metadata: Mapping[str, object], sample: object, runner: LegRunner
) -> BolInitializationResult:
    """Run the approved anchor → 90% → 10% state sequence for one SBI sample."""
    require_initialization_gate(posterior_metadata)
    intrinsic_parameters = decode_mj1_intrinsic_sample(sample)
    parameter_values = get_base_params_mj1(intrinsic_parameters)
    anchor = _run_leg(runner, parameter_values, _anchor_leg(), None)
    plan = build_bol_conditioning_plan(anchor.delivered_ah)
    charge = _run_leg(runner, parameter_values, plan.legs[1], anchor.state)
    discharge = _run_leg(runner, parameter_values, plan.legs[2], charge.state)
    return BolInitializationResult(
        intrinsic_parameters=intrinsic_parameters,
        effective_capacity_ah=plan.effective_capacity_ah,
        plan=plan,
        final_state=discharge.state,
    )


def require_leg_completion(
    leg: CoulombLeg,
    delivered_ah: float,
    voltage_limit_reached: bool,
    *,
    relative_tolerance: float = 1e-6,
) -> None:
    """Reject voltage-limited legs that did not deliver their coulomb target."""
    delivered = float(delivered_ah)
    if not isfinite(delivered) or delivered < 0:
        raise InitializationGateError("delivered capacity must be finite and nonnegative")
    if not 0 <= relative_tolerance < 1:
        raise ValueError("relative tolerance must be in [0, 1)")
    if leg.target_ah is None:
        if not voltage_limit_reached:
            raise InitializationGateError(f"{leg.name} must reach its voltage anchor")
        return
    if delivered < leg.target_ah * (1.0 - relative_tolerance):
        raise InitializationGateError(
            f"{leg.name} ended before its coulomb target; voltage cannot substitute for SOC"
        )
