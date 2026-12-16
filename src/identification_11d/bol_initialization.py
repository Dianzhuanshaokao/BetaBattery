"""SBI-centred, coulomb-counted BOL initialization."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Callable, Mapping

import numpy as np

from configs.cell_specs.lg_mj1_spec import CAPA_NOM, PARAMS_LOG_FLAG, get_base_params_mj1


SBI_PARAMETER_ORDER = tuple(PARAMS_LOG_FLAG)
SBI_LOG_FLAGS = tuple(PARAMS_LOG_FLAG[name] for name in SBI_PARAMETER_ORDER)
BOL_C_RATE = 0.5
CV_CURRENT_CUTOFF_A = 0.175
CV_ENTRY_MIN_SOC = 0.8
COULOMB_EVENT_TOLERANCE_AH = 2e-5


class BolInitializationError(ValueError):
    """Raised when a BOL step or state is incomplete or malformed."""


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
class ConstantVoltageLeg:
    name: str
    direction: str
    voltage_v: float
    current_cutoff_a: float
    target_discharge_capacity_ah: float
    target_soc: float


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
    termination: str | None = None
    current_limit_reached: bool = False
    charge_target_reached: bool = False


@dataclass(frozen=True)
class BolInitializationResult:
    intrinsic_parameters: tuple[float, ...]
    effective_capacity_ah: float
    plan: BolConditioningPlan
    final_state: object
    charge_cc_ah: float
    charge_cv_ah: float
    charge_end_soc: float
    reached_90pct: bool
    charge_termination: str
    final_soc: float


LegRunner = Callable[
    [Mapping[str, object], CoulombLeg | ConstantVoltageLeg, object | None],
    LegExecution,
]


def mj1_runtime_parameters(parameter_values):
    """Translate the author's two equal SEI layers to PyBaMM's single layer."""
    values = dict(parameter_values)
    if 'Initial inner SEI thickness [m]' in values:
        values['Initial SEI thickness [m]'] = (
            values['Initial inner SEI thickness [m]'] + values['Initial outer SEI thickness [m]']
        )
        values['SEI partial molar volume [m3.mol-1]'] = values['Outer SEI partial molar volume [m3.mol-1]']
    return values


def leg_experiment_string(leg: CoulombLeg) -> str:
    """Translate a project-sign Coulomb leg to an explicit PyBaMM experiment step."""
    if leg.direction not in {"charge", "discharge"}:
        raise ValueError("BOL leg direction must be charge or discharge")
    verb = "Charge" if leg.direction == "charge" else "Discharge"
    current = abs(leg.current_a)
    if not isfinite(current) or current <= 0:
        raise BolInitializationError("BOL leg current must be finite and nonzero")
    if leg.target_ah is None:
        return f"{verb} at {current:g} A until {leg.voltage_limit_v:g} V"
    duration_h = leg.target_ah / current
    return (
        f"{verb} at {current:g} A for {duration_h:.15g} hours "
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
        raise BolInitializationError("BOL leg requires finite, strictly increasing time and current")
    return float(np.trapezoid(np.abs(current), time) / 3600.0)


def capacity_state_delta_ah(discharge_capacity_ah: object) -> float:
    """Use PyBaMM's integrated capacity state to measure one leg's absolute Ah."""
    capacity = np.asarray(discharge_capacity_ah, dtype=float).ravel()
    if len(capacity) < 2 or not np.isfinite(capacity).all():
        raise BolInitializationError("BOL leg requires a finite integrated capacity state")
    return float(abs(capacity[-1] - capacity[0]))


def voltage_event_reached(leg, termination):
    operator = '<' if leg.direction == 'discharge' else '>'
    return termination == f'event: Voltage {operator} {leg.voltage_limit_v:g} [V] [experiment]'


def cv_experiment_step(pybamm, leg: ConstantVoltageLeg):
    """Build a CV step that stops at the Coulomb target or current cutoff."""
    if leg.direction != "charge":
        raise ValueError("BOL CV leg must be a charge step")

    def charge_target(variables):
        return variables["Discharge capacity [A.h]"] - leg.target_discharge_capacity_ah

    target = pybamm.step.CustomTermination("BOL 90% coulomb target", charge_target)
    return pybamm.step.voltage(
        leg.voltage_v,
        duration="24 hours",
        termination=[f"{leg.current_cutoff_a:g} A", target],
        direction="charge",
        description=f"Hold at {leg.voltage_v:g} V until 90% SOC or {leg.current_cutoff_a:g} A",
    )


@dataclass
class CasadiSafeMj1BolRunner:
    """Author-consistent 11D-only DFN runner for the CC-CV BOL sequence."""

    rtol: float = 1e-3
    atol: float = 1e-3
    var_pts: dict[str, int] = field(
        default_factory=lambda: {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
    )

    def voltage_limit_reached(self, leg: CoulombLeg, terminal_voltage_v: float) -> bool:
        voltage = float(terminal_voltage_v)
        if not isfinite(voltage):
            raise BolInitializationError("terminal voltage is nonfinite")
        if leg.direction == "discharge":
            return voltage <= leg.voltage_limit_v
        if leg.direction == "charge":
            return voltage >= leg.voltage_limit_v
        raise ValueError("BOL leg direction must be charge or discharge")

    def __call__(
        self,
        parameter_values: Mapping[str, object],
        leg: CoulombLeg | ConstantVoltageLeg,
        starting_state: object | None,
    ) -> LegExecution:
        import pybamm

        model = pybamm.lithium_ion.DFN(
            options={"SEI": "constant", "SEI film resistance": "distributed"}
        )
        values = pybamm.ParameterValues(mj1_runtime_parameters(parameter_values))
        solver = pybamm.CasadiSolver(
            mode="safe",
            rtol=self.rtol,
            atol=self.atol,
            return_solution_if_failed_early=True,
        )
        experiment_step = (
            cv_experiment_step(pybamm, leg)
            if isinstance(leg, ConstantVoltageLeg)
            else leg_experiment_string(leg)
        )
        experiment = pybamm.Experiment([experiment_step])
        simulation = pybamm.Simulation(
            model,
            parameter_values=values,
            experiment=experiment,
            solver=solver,
            var_pts=self.var_pts,
        )
        from cccv_simulation.step_runtime_cache import StepRuntimeCache, install_step_runtime_cache

        if getattr(self, "_step_runtime_cache", None) is None:
            self._step_runtime_cache = StepRuntimeCache()
        settings_key = {
            "builder": "bol_dfn",
            "model_options": {"SEI": "constant", "SEI film resistance": "distributed"},
        }
        context_key = StepRuntimeCache.context_key(
            parameter_values=values,
            log10_7d_parameters=(),
            solver=solver,
            var_pts=self.var_pts,
            physics_options=settings_key,
        )
        step_spec = (
            {
                "phase": "bol_cv",
                "control": "CV",
                "direction": "charge",
                "voltage_v": float(leg.voltage_v),
                "until_current_c_rate": float(leg.current_cutoff_a) / CAPA_NOM,
                "termination_kind": "event",
            }
            if isinstance(leg, ConstantVoltageLeg)
            else {
                "phase": "bol_cc",
                "control": "CC",
                "direction": leg.direction,
                "c_rate": abs(float(leg.current_a)) / CAPA_NOM,
                "until_voltage_v": float(leg.voltage_limit_v),
                "termination_kind": "event",
            }
        )
        install_step_runtime_cache(
            simulation,
            cache=self._step_runtime_cache,
            context_key=context_key,
            specs=[step_spec],
            steps=list(simulation.experiment.steps),
            max_step_duration="48 hours",
        )
        solve_kwargs = {"calc_esoh": False}
        if starting_state is not None:
            solve_kwargs["starting_solution"] = starting_state
        solution = simulation.solve(**solve_kwargs)
        step = solution.cycles[-1].steps[-1]
        delivered_ah = capacity_state_delta_ah(
            step["Discharge capacity [A.h]"].entries
        )
        voltage = float(step["Terminal voltage [V]"].entries[-1])
        termination = getattr(step, "termination", "")
        is_cv = isinstance(leg, ConstantVoltageLeg)
        return LegExecution(
            delivered_ah=delivered_ah,
            voltage_limit_reached=(not is_cv and (
                voltage_event_reached(leg, termination)
                or self.voltage_limit_reached(leg, voltage)
            )),
            state=solution,
            termination=termination,
            current_limit_reached=(is_cv and "abs(Current [A]) <" in termination),
            charge_target_reached=(is_cv and "BOL 90% coulomb target" in termination),
        )


def build_bol_conditioning_plan(effective_capacity_ah: float) -> BolConditioningPlan:
    """Create the mandatory anchor → 90% → 10% plan for one accepted sample."""
    q_eff = float(effective_capacity_ah)
    if not isfinite(q_eff) or q_eff <= 0:
        raise BolInitializationError("effective capacity must be finite and positive")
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
        raise BolInitializationError("intrinsic sample must be a finite 11D vector")
    decoded = tuple(
        10.0**raw if is_log else float(raw)
        for raw, is_log in zip(values, SBI_LOG_FLAGS, strict=True)
    )
    if not all(isfinite(value) and value > 0 for value in decoded[:4]) or not isfinite(
        decoded[6]
    ):
        raise BolInitializationError("decoded MJ1 transport parameters are nonfinite")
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
    leg: CoulombLeg | ConstantVoltageLeg,
    starting_state: object | None,
    *,
    require_completion: bool = True,
) -> LegExecution:
    execution = runner(parameter_values, leg, starting_state)
    if not isinstance(execution, LegExecution):
        raise TypeError("BOL runner must return LegExecution")
    if require_completion:
        if not isinstance(leg, CoulombLeg):
            raise TypeError("only Coulomb legs use the completion check")
        require_leg_completion(
            leg, execution.delivered_ah, execution.voltage_limit_reached
        )
    return execution


def execute_bol_initialization(sample: object, runner: LegRunner) -> BolInitializationResult:
    """Run anchor → CC/CV charge → discharge conditioning for one SBI flow center."""
    intrinsic_parameters = decode_mj1_intrinsic_sample(sample)
    parameter_values = get_base_params_mj1(intrinsic_parameters)
    anchor = _run_leg(runner, parameter_values, _anchor_leg(), None)
    plan = build_bol_conditioning_plan(anchor.delivered_ah)
    charge_cc = _run_leg(
        runner, parameter_values, plan.legs[1], anchor.state, require_completion=False
    )
    target_charge_ah = plan.legs[1].target_ah
    if target_charge_ah is None:
        raise AssertionError("BOL charge target must be defined")

    charge_cv_ah = 0.0
    charge_state = charge_cc.state
    total_charge_ah = float(charge_cc.delivered_ah)
    reached_90pct = total_charge_ah >= target_charge_ah * (1.0 - 1e-6)
    charge_termination = "cc_target_90pct" if reached_90pct else ""
    if not reached_90pct:
        cc_end_soc = total_charge_ah / plan.effective_capacity_ah
        if not charge_cc.voltage_limit_reached:
            raise BolInitializationError("CC charge ended before its target without reaching 4.2 V")
        if cc_end_soc < CV_ENTRY_MIN_SOC - 1e-6:
            raise BolInitializationError("CC charge reached 4.2 V before 80% SOC")
        cv_leg = ConstantVoltageLeg(
            name="charge_cv_to_90pct",
            direction="charge",
            voltage_v=4.2,
            current_cutoff_a=CV_CURRENT_CUTOFF_A,
            target_discharge_capacity_ah=0.1 * plan.effective_capacity_ah,
            target_soc=0.9,
        )
        charge_cv = _run_leg(
            runner, parameter_values, cv_leg, charge_cc.state, require_completion=False
        )
        charge_cv_ah = float(charge_cv.delivered_ah)
        total_charge_ah += charge_cv_ah
        charge_state = charge_cv.state
        coulomb_shortfall_ah = max(target_charge_ah - total_charge_ah, 0.0)
        reached_90pct = (
            total_charge_ah >= target_charge_ah * (1.0 - 1e-6)
            or (
                charge_cv.charge_target_reached
                and coulomb_shortfall_ah <= COULOMB_EVENT_TOLERANCE_AH
            )
        )
        if reached_90pct:
            charge_termination = "cv_target_90pct"
        elif charge_cv.current_limit_reached:
            charge_termination = "current_cutoff_before_90pct"
        else:
            raise BolInitializationError(
                "CV charge ended before 90% SOC without reaching the current cutoff"
            )

    charge_end_soc = total_charge_ah / plan.effective_capacity_ah
    discharge_target_ah = total_charge_ah - 0.1 * plan.effective_capacity_ah
    if discharge_target_ah <= 0:
        raise BolInitializationError("charge endpoint must remain above 10% SOC")
    discharge_leg = replace(plan.legs[2], target_ah=discharge_target_ah)
    discharge = _run_leg(runner, parameter_values, discharge_leg, charge_state)
    final_soc = charge_end_soc - discharge.delivered_ah / plan.effective_capacity_ah
    return BolInitializationResult(
        intrinsic_parameters=intrinsic_parameters,
        effective_capacity_ah=plan.effective_capacity_ah,
        plan=plan,
        final_state=discharge.state,
        charge_cc_ah=float(charge_cc.delivered_ah),
        charge_cv_ah=charge_cv_ah,
        charge_end_soc=charge_end_soc,
        reached_90pct=reached_90pct,
        charge_termination=charge_termination,
        final_soc=final_soc,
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
        raise BolInitializationError("delivered capacity must be finite and nonnegative")
    if not 0 <= relative_tolerance < 1:
        raise ValueError("relative tolerance must be in [0, 1)")
    if leg.target_ah is None:
        if not voltage_limit_reached:
            raise BolInitializationError(f"{leg.name} must reach its voltage anchor")
        return
    if delivered < leg.target_ah * (1.0 - relative_tolerance):
        raise BolInitializationError(
            f"{leg.name} ended before its coulomb target; voltage cannot substitute for SOC"
        )
