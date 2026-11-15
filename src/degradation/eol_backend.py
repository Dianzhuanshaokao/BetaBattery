"""One-cycle PyBaMM backend for resumable Gate 2B lifecycle trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from degradation.data_factory import (
    apply_stage_a_calibrated_parameters,
    extract_required_solution_signal,
    load_stage_a_calibrated_parameters,
)
from degradation.eol_inventory import EOLTrajectorySpec
from degradation.eol_protocol import build_charge_steps, build_full_cycle_steps
from lifecycle.contracts import LifecycleState, PrivilegedObservations, TransitionRisks


class SolverProfile(str, Enum):
    IDAKLU_DEFAULT = "idaklu_default"
    CASADI_CONSERVATIVE = "casadi_conservative"


@dataclass
class PhysicalCycleResult:
    next_state: LifecycleState
    diagnostics: dict[str, float]
    risks: TransitionRisks
    privileged_obs: PrivilegedObservations
    discharge_capacity_ah: float
    last_solution: Any


def solver_profile_kwargs(profile: SolverProfile | str) -> dict[str, Any]:
    selected = SolverProfile(profile)
    if selected is SolverProfile.IDAKLU_DEFAULT:
        return {"rtol": 1.0e-4, "atol": 1.0e-4}
    return {
        "mode": "safe",
        "rtol": 1.0e-5,
        "atol": 1.0e-6,
        "dt_max": 60.0,
        "max_step_decrease_count": 20,
        "return_solution_if_failed_early": False,
        "extra_options_setup": {"max_num_steps": 100000},
    }


def build_solver(profile: SolverProfile | str):
    import pybamm

    selected = SolverProfile(profile)
    options = solver_profile_kwargs(selected)
    if selected is SolverProfile.IDAKLU_DEFAULT:
        return pybamm.IDAKLUSolver(**options)
    return pybamm.CasadiSolver(**options)


def gate2b_parameter_updates(
    spec: EOLTrajectorySpec,
    config: Mapping[str, Any],
) -> dict[str, float]:
    return {
        "Ambient temperature [K]": float(spec.ambient_temperature_k),
        "Initial temperature [K]": float(spec.ambient_temperature_k),
        "Nominal cell capacity [A.h]": float(config["nominal_capacity_ah"]),
        "Electrode width [m]": float(config["effective_electrode_width_m"]),
        "Total heat transfer coefficient [W.m-2.K-1]": 45.0,
        "Cell cooling surface area [m2]": 0.015,
    }


def _cycle_steps(solution: Any) -> list[Any]:
    cycles = getattr(solution, "cycles", None)
    if cycles:
        return list(cycles[-1].steps)
    steps = getattr(solution, "steps", None)
    if steps:
        return list(steps)
    raise RuntimeError("Required cycle step solutions are missing or invalid")


def _final_mean(entries: np.ndarray) -> float:
    values = np.asarray(entries, dtype=np.float64)
    final = values[-1] if values.ndim == 1 else values[..., -1]
    return float(np.mean(final))


def _mean_increment(entries: np.ndarray) -> float:
    values = np.asarray(entries, dtype=np.float64)
    if values.ndim == 1:
        return float(values[-1] - values[0])
    return float(np.mean(values[..., -1] - values[..., 0]))


def _maximum_spatial_range(entries: np.ndarray) -> float:
    values = np.asarray(entries, dtype=np.float64)
    if values.ndim == 1:
        return float(np.max(values) - np.min(values))
    return float(np.max(np.max(values, axis=0) - np.min(values, axis=0)))


def _classify_cycle_steps(steps: list[Any]) -> tuple[list[Any], Any]:
    """Return executed charge steps and the discharge step, ignoring PyBaMM empty skips."""
    charge_steps: list[Any] = []
    discharge_step = None
    current_tolerance_a = 1.0e-10
    for step in steps:
        try:
            extract_required_solution_signal(step, ("Time [s]",), "step time")
        except RuntimeError:
            # PyBaMM represents protocol steps skipped after an earlier voltage
            # termination as EmptySolution objects without a time signal.
            continue
        current = extract_required_solution_signal(
            step,
            ("Current [A]",),
            "step current",
        ).reshape(-1)
        mean_current = float(np.mean(current))
        if mean_current < -current_tolerance_a and discharge_step is None:
            charge_steps.append(step)
        elif mean_current > current_tolerance_a:
            discharge_step = step
            break
    if not charge_steps:
        raise RuntimeError("Required executed charge step solutions are missing or invalid")
    if discharge_step is None:
        raise RuntimeError("Required discharge step solution is missing or invalid")
    return charge_steps, discharge_step


def extract_physical_cycle_result(
    solution: Any,
    state: LifecycleState,
    config: Mapping[str, Any],
    charge_step_count: int,
) -> PhysicalCycleResult:
    steps = _cycle_steps(solution)
    if int(charge_step_count) < 1:
        raise ValueError("charge_step_count must be positive")
    executed_charge_steps, discharge_step = _classify_cycle_steps(steps)

    discharge_entries = extract_required_solution_signal(
        discharge_step,
        ("Discharge capacity [A.h]",),
        "discharge capacity",
    ).reshape(-1)
    discharge_capacity_ah = float(np.max(discharge_entries) - np.min(discharge_entries))
    if not np.isfinite(discharge_capacity_ah) or discharge_capacity_ah <= 0.0:
        raise RuntimeError("Required discharge capacity variable is missing or invalid")

    charging_time_seconds = 0.0
    plating_entries: list[np.ndarray] = []
    plating_candidates = (
        "Negative electrode lithium plating reaction overpotential [V]",
        "X-averaged negative electrode lithium plating reaction overpotential [V]",
    )
    for charge_step in executed_charge_steps:
        times = extract_required_solution_signal(charge_step, ("Time [s]",), "charging time").reshape(-1)
        charging_time_seconds += float(times[-1] - times[0])
        plating_entries.append(
            extract_required_solution_signal(
                charge_step,
                plating_candidates,
                "plating overpotential",
            ).reshape(-1)
        )

    resistance = extract_required_solution_signal(solution, ("Resistance [Ohm]",), "resistance")
    lli = extract_required_solution_signal(solution, ("Loss of lithium inventory [%]",), "LLI")
    lam_ne = extract_required_solution_signal(
        solution,
        ("Loss of active material in negative electrode [%]",),
        "negative-electrode LAM",
    )
    lam_pe = extract_required_solution_signal(
        solution,
        ("Loss of active material in positive electrode [%]",),
        "positive-electrode LAM",
    )
    temperature = extract_required_solution_signal(
        solution,
        ("Volume-averaged cell temperature [K]", "Cell temperature [K]"),
        "cell temperature",
    )
    surface_temperature = extract_required_solution_signal(
        solution,
        ("Volume-averaged surface temperature [K]", "Surface temperature [K]"),
        "surface temperature",
    )
    voltage = extract_required_solution_signal(solution, ("Terminal voltage [V]",), "terminal voltage")
    throughput = extract_required_solution_signal(
        solution,
        ("Throughput capacity [A.h]",),
        "throughput capacity",
    )
    sei = extract_required_solution_signal(solution, ("Negative SEI thickness [m]",), "SEI thickness")
    cs_ne = extract_required_solution_signal(
        solution,
        ("Negative particle surface concentration [mol.m-3]",),
        "negative particle surface concentration",
    )
    cs_pe = extract_required_solution_signal(
        solution,
        ("Positive particle surface concentration [mol.m-3]",),
        "positive particle surface concentration",
    )
    phi_e = extract_required_solution_signal(solution, ("Electrolyte potential [V]",), "electrolyte potential")

    nominal_capacity = float(config["nominal_capacity_ah"])
    next_soh = 100.0 * discharge_capacity_ah / nominal_capacity
    next_resistance = _final_mean(resistance)
    next_temperature = _final_mean(temperature)
    eta_min = float(np.min(np.concatenate(plating_entries)))
    t_max = float(np.max(temperature))
    v_max = float(np.max(voltage))
    plating_risk = float(np.clip(-eta_min / 0.05, 0.0, 1.0)) if eta_min < 0.0 else 0.0

    next_state = LifecycleState(
        soh=next_soh,
        resistance_ohm=next_resistance,
        temperature_k=next_temperature,
        throughput_ah=_final_mean(throughput),
        lli_pct=_final_mean(lli),
        lam_ne_pct=_final_mean(lam_ne),
        lam_pe_pct=_final_mean(lam_pe),
        soh_trend=next_soh - float(state.soh),
        resistance_trend=next_resistance - float(state.resistance_ohm),
        uncertainty_score=0.0,
    )
    diagnostics = {
        "charging_time_hours": charging_time_seconds / 3600.0,
        "t_max_k": t_max,
        "v_max_v": v_max,
    }
    risks = TransitionRisks(
        life_damage=max(0.0, float(state.soh) - next_soh),
        plating_risk=plating_risk,
        thermal_risk=float(np.clip((t_max - 313.15) / 20.0, 0.0, 1.0)),
    )
    privileged_obs = PrivilegedObservations(
        negative_electrode_potential_v=eta_min,
        delta_l_sei=_mean_increment(sei),
        cs_surf_ne=_final_mean(cs_ne),
        cs_surf_pe=_final_mean(cs_pe),
        delta_phi_e=_maximum_spatial_range(phi_e),
        delta_temp_core_surf=float(np.max(np.abs(np.asarray(temperature) - np.asarray(surface_temperature)))),
    )
    return PhysicalCycleResult(
        next_state=next_state,
        diagnostics=diagnostics,
        risks=risks,
        privileged_obs=privileged_obs,
        discharge_capacity_ah=discharge_capacity_ah,
        last_solution=getattr(solution, "last_state", solution),
    )


class PyBaMMCycleBackend:
    def __init__(self, config: Mapping[str, Any], calibrated_params: dict[str, float] | None = None):
        self.config = dict(config)
        self.calibrated_params = calibrated_params
        self._simulations: dict[tuple[Any, ...], Any] = {}

    def _simulation(self, spec: EOLTrajectorySpec, profile: SolverProfile):
        action_key = tuple(float(value) for value in spec.action.to_array())
        key = (spec.protocol_family, action_key, spec.ambient_temperature_k, profile.value)
        if key in self._simulations:
            return self._simulations[key]

        import pybamm
        from degradation.simulator import DegradationModelConfig, build_pybamm_model

        project_root = Path(__file__).resolve().parents[2]
        model_config = DegradationModelConfig.from_config_file(project_root / "configs" / "degradation_config.json")
        model, params, _ = build_pybamm_model(model_config)
        calibrated = self.calibrated_params
        if calibrated is None:
            calibrated = load_stage_a_calibrated_parameters(project_root)
        apply_stage_a_calibrated_parameters(params, calibrated)
        params.update(gate2b_parameter_updates(spec, self.config), check_already_exists=False)
        params.set_initial_state(0.002, options=model.options)
        cycle_steps = build_full_cycle_steps(spec.protocol_family, spec.action, self.config)
        experiment = pybamm.Experiment([cycle_steps], period="30 seconds")
        simulation = pybamm.Simulation(
            model=model,
            experiment=experiment,
            parameter_values=params,
            solver=build_solver(profile),
        )
        self._simulations[key] = simulation
        return simulation

    def run_cycle(
        self,
        spec: EOLTrajectorySpec,
        state: LifecycleState,
        starting_solution: Any = None,
        solver_profile: SolverProfile | str = SolverProfile.IDAKLU_DEFAULT,
    ) -> PhysicalCycleResult:
        profile = SolverProfile(solver_profile)
        simulation = self._simulation(spec, profile)
        continuation = getattr(starting_solution, "last_state", starting_solution)
        if continuation is None:
            solution = simulation.solve()
        else:
            solution = simulation.solve(starting_solution=continuation)
        charge_step_count = len(build_charge_steps(spec.protocol_family, spec.action, self.config))
        return extract_physical_cycle_result(solution, state, self.config, charge_step_count)
