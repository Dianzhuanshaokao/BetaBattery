"""Conservative, opt-in lithium storage in a reversible anode overhang."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

import numpy as np


class AnodeOverhangProjectionInfeasible(ValueError):
    """Raised when a conservative particle concentration shift violates bounds."""


@dataclass(frozen=True)
class AnodeOverhangParameters:
    capacity_fraction: float
    tau_s: float
    reference_active_volume_m3: float
    c_n_max_mol_m3: float
    capacity_mol: float = field(init=False)

    def __post_init__(self) -> None:
        values = {}
        for name in ("capacity_fraction", "tau_s", "reference_active_volume_m3", "c_n_max_mol_m3"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            values[name] = value
        if not 0.0 < values["capacity_fraction"] < 0.5:
            raise ValueError("capacity_fraction must lie in (0, 0.5)")
        for name in ("tau_s", "reference_active_volume_m3", "c_n_max_mol_m3"):
            if values[name] <= 0.0:
                raise ValueError(f"{name} must be positive")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        capacity = (
            values["capacity_fraction"]
            * values["c_n_max_mol_m3"]
            * values["reference_active_volume_m3"]
        )
        if not math.isfinite(capacity) or capacity <= 0.0:
            raise ValueError("derived overhang capacity_mol must be positive and finite")
        object.__setattr__(self, "capacity_mol", capacity)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AnodeOverhangParameters":
        return cls(**{name: values[name] for name in (
            "capacity_fraction", "tau_s", "reference_active_volume_m3", "c_n_max_mol_m3"
        )})


@dataclass(frozen=True)
class AnodeOverhangState:
    stoichiometry: float
    lithium_mol: float
    cumulative_exchange_to_overhang_mol: float = 0.0

    def __post_init__(self) -> None:
        for name in ("stoichiometry", "lithium_mol", "cumulative_exchange_to_overhang_mol"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if not 0.0 <= self.stoichiometry <= 1.0:
            raise ValueError("overhang stoichiometry must lie in [0, 1]")
        if self.lithium_mol < 0.0:
            raise ValueError("overhang lithium_mol must be nonnegative")

    def validate(self, parameters: AnodeOverhangParameters) -> None:
        if not isinstance(parameters, AnodeOverhangParameters):
            raise TypeError("parameters must be AnodeOverhangParameters")
        if abs(self.lithium_mol - parameters.capacity_mol * self.stoichiometry) > 1e-15:
            raise ValueError("overhang state lithium does not match its fixed capacity and stoichiometry")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AnodeOverhangState":
        return cls(
            stoichiometry=values["stoichiometry"],
            lithium_mol=values["lithium_mol"],
            cumulative_exchange_to_overhang_mol=values.get("cumulative_exchange_to_overhang_mol", 0.0),
        )

    @classmethod
    def from_stoichiometry(
        cls,
        stoichiometry: float,
        parameters: AnodeOverhangParameters,
        *,
        cumulative_exchange_to_overhang_mol: float = 0.0,
    ) -> "AnodeOverhangState":
        theta = float(stoichiometry)
        state = cls(
            theta,
            parameters.capacity_mol * theta,
            cumulative_exchange_to_overhang_mol,
        )
        state.validate(parameters)
        return state


def _linear_input_update(theta_ov: float, theta0: float, theta1: float, dt_s: float, tau_s: float) -> float:
    """Exact update for a linearly varying input over one positive interval."""
    dt = float(dt_s)
    tau = float(tau_s)
    x = dt / tau
    if not all(math.isfinite(v) for v in (theta_ov, theta0, theta1, dt, tau)) or dt <= 0 or tau <= 0:
        raise ValueError("finite theta values and positive finite dt_s/tau_s are required")
    exp_neg = math.exp(-x) if x < 746.0 else 0.0
    one_minus_exp = -math.expm1(-x)
    if x < 1e-6:
        # 1 - (1 - exp(-x))/x, evaluated without cancellation.
        ramp_weight = x * (
            0.5 + x * (-1.0 / 6.0 + x * (1.0 / 24.0 + x * (-1.0 / 120.0 + x / 720.0)))
        )
    else:
        ramp_weight = 1.0 - one_minus_exp / x
    return (
        exp_neg * theta_ov
        + one_minus_exp * theta0
        + (theta1 - theta0) * ramp_weight
    )


def project_negative_concentration(
    concentration_mol_m3: Any,
    *,
    delta_overhang_lithium_mol: float,
    accessible_solid_volume_m3: float,
    c_n_max_mol_m3: float,
) -> tuple[np.ndarray, float]:
    """Apply the uniform, lithium-conserving concentration shift; never clip."""
    concentration = np.asarray(concentration_mol_m3, dtype=np.float64)
    if concentration.size == 0 or not np.isfinite(concentration).all():
        raise ValueError("negative particle concentration must be finite and nonempty")
    delta = float(delta_overhang_lithium_mol)
    volume = float(accessible_solid_volume_m3)
    cmax = float(c_n_max_mol_m3)
    if not math.isfinite(delta) or not math.isfinite(volume) or volume <= 0:
        raise ValueError("delta must be finite and accessible_solid_volume_m3 positive")
    if not math.isfinite(cmax) or cmax <= 0:
        raise ValueError("c_n_max_mol_m3 must be positive and finite")
    shift = -delta / volume
    projected = concentration + shift
    if np.any(projected <= 0.0) or np.any(projected >= cmax):
        raise AnodeOverhangProjectionInfeasible(
            "uniform overhang exchange would put negative particle concentration outside (0, c_n_max)"
        )
    return projected, shift


def merge_coincident_trajectory_points(
    times_s: Any,
    theta_n: Any,
    *,
    time_atol_s: float = 1e-9,
    theta_atol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge adjacent near-coincident points after checking state continuity."""
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    theta = np.asarray(theta_n, dtype=np.float64).reshape(-1)
    time_atol = float(time_atol_s)
    theta_tolerance = float(theta_atol)
    if times.size != theta.size or times.size == 0:
        raise ValueError("times_s and theta_n need at least one matching sample")
    if not math.isfinite(time_atol) or time_atol < 0.0:
        raise ValueError("time_atol_s must be finite and nonnegative")
    if not math.isfinite(theta_tolerance) or theta_tolerance < 0.0:
        raise ValueError("theta_atol must be finite and nonnegative")
    if not np.isfinite(times).all() or not np.isfinite(theta).all():
        raise ValueError("trajectory samples must be finite")

    merged_times = [float(times[0])]
    merged_theta = [float(theta[0])]
    previous_input_time = float(times[0])
    previous_input_theta = float(theta[0])
    for time_s, theta_v in zip(times[1:], theta[1:], strict=True):
        current_time = float(time_s)
        current_theta = float(theta_v)
        dt = current_time - previous_input_time
        if dt < -time_atol:
            raise ValueError(
                "trajectory times decrease beyond time_atol_s: "
                f"previous={previous_input_time:.17g}, current={current_time:.17g}"
            )
        if dt <= time_atol:
            if abs(current_theta - previous_input_theta) > theta_tolerance:
                raise ValueError(
                    "near-coincident trajectory points are discontinuous in theta_n: "
                    f"previous={previous_input_theta:.17g}, current={current_theta:.17g}, "
                    f"time_delta_s={dt:.17g}"
                )
        else:
            merged_times.append(current_time)
            merged_theta.append(current_theta)
        previous_input_time = current_time
        previous_input_theta = current_theta
    return (
        np.asarray(merged_times, dtype=np.float64),
        np.asarray(merged_theta, dtype=np.float64),
    )


def integrate_overhang_trajectory(
    times_s: Any,
    theta_n: Any,
    *,
    parameters: AnodeOverhangParameters,
    initial_state: AnodeOverhangState,
) -> tuple[AnodeOverhangState, dict[str, Any]]:
    """Integrate exact piecewise-linear stoichiometry forcing and its telemetry."""
    if not isinstance(parameters, AnodeOverhangParameters):
        raise TypeError("parameters must be AnodeOverhangParameters")
    if not isinstance(initial_state, AnodeOverhangState):
        raise TypeError("initial_state must be AnodeOverhangState")
    initial_state.validate(parameters)
    times = np.asarray(times_s, dtype=np.float64).reshape(-1)
    theta = np.asarray(theta_n, dtype=np.float64).reshape(-1)
    if times.size != theta.size or times.size < 2:
        raise ValueError("times_s and theta_n need at least two matching samples")
    if not np.isfinite(times).all() or not np.isfinite(theta).all():
        raise ValueError("trajectory samples must be finite")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("trajectory times must be strictly increasing")
    if np.any(theta < 0.0) or np.any(theta > 1.0):
        raise ValueError("native negative stoichiometry must lie in [0, 1]")

    duration = float(times[-1] - times[0])
    theta_ov = initial_state.stoichiometry
    exchange = 0.0
    theta_ov_zero = 0.0
    time_integral = 0.0
    segment_records = []
    for index in range(times.size - 1):
        dt = float(times[index + 1] - times[index])
        th0, th1 = float(theta[index]), float(theta[index + 1])
        previous = theta_ov
        theta_ov = _linear_input_update(previous, th0, th1, dt, parameters.tau_s)
        theta_ov_zero = _linear_input_update(theta_ov_zero, th0, th1, dt, parameters.tau_s)
        delta_n = parameters.capacity_mol * (theta_ov - previous)
        exchange += delta_n
        time_integral += dt * (th0 + th1) * 0.5
        segment_records.append({
            "time_start_s": float(times[index]),
            "time_end_s": float(times[index + 1]),
            "dt_s": dt,
            "theta_n_start": th0,
            "theta_n_end": th1,
            "theta_overhang_start": previous,
            "theta_overhang_end": theta_ov,
            "delta_overhang_lithium_mol": delta_n,
        })

    final = AnodeOverhangState(
        stoichiometry=theta_ov,
        lithium_mol=parameters.capacity_mol * theta_ov,
        cumulative_exchange_to_overhang_mol=(
            initial_state.cumulative_exchange_to_overhang_mol + exchange
        ),
    )
    final.validate(parameters)
    total_decay = -math.expm1(-duration / parameters.tau_s)
    theta_eff = theta_ov_zero / total_decay if total_decay > 0.0 else float(theta[-1])
    return final, {
        "duration_s": duration,
        "step_count": len(segment_records),
        "theta_n_start": float(theta[0]),
        "theta_n_end": float(theta[-1]),
        "theta_n_mean": time_integral / duration,
        "theta_eff": theta_eff,
        "theta_overhang_start": initial_state.stoichiometry,
        "theta_overhang_end": final.stoichiometry,
        "delta_overhang_lithium_mol": exchange,
        "cumulative_exchange_to_overhang_mol": final.cumulative_exchange_to_overhang_mol,
        "segments": segment_records,
    }


def extract_native_negative_stoichiometry(solution: Any, *, c_n_max_mol_m3: float) -> dict[str, Any]:
    """Extract inventory theta and cross-check the unweighted PyBaMM spatial mean."""
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from cccv_simulation.dryout_observables import (
        _normalized_axial_weights,
        _read_solution_spatial_variable,
        _solution_accessible_fraction,
        extract_solution_electrode_solid_lithium_mol,
    )

    cmax = float(c_n_max_mol_m3)
    if not math.isfinite(cmax) or cmax <= 0:
        raise ValueError("c_n_max_mol_m3 must be positive and finite")
    _, eps = _read_solution_spatial_variable(
        solution, "Negative electrode active material volume fraction"
    )
    eps_var, _ = _read_solution_spatial_variable(
        solution, "Negative electrode active material volume fraction"
    )
    rav_var, rav = _read_solution_spatial_variable(
        solution, "R-averaged negative particle concentration [mol.m-3]"
    )
    all_models = getattr(solution, "all_models", None) or ()
    model = all_models[-1] if all_models else None
    weights = _normalized_axial_weights(
        eps.shape[0], rav_var, eps_var, submesh_name="negative electrode", model=model
    )
    fraction = _solution_accessible_fraction(solution)
    volume = float(AREA) * float(L_N) * fraction * (weights @ eps)
    if np.any(volume <= 0.0):
        raise ValueError("native negative active solid volume must be positive")
    lithium = extract_solution_electrode_solid_lithium_mol(
        solution, "negative", accessible_fraction=fraction
    )
    theta_integral = np.asarray(lithium, dtype=np.float64) / (cmax * volume)
    theta_unweighted = np.mean(rav, axis=0) / cmax
    avg_var = np.asarray(solution["Average negative particle stoichiometry"].entries, dtype=np.float64).reshape(-1)
    if avg_var.size != theta_integral.size or theta_unweighted.size != theta_integral.size:
        raise ValueError("negative stoichiometry variables have inconsistent time dimensions")
    residual = theta_unweighted - avg_var
    max_abs = float(np.max(np.abs(residual)))
    if max_abs > 1e-10:
        raise ValueError(
            "unweighted negative particle stoichiometry and PyBaMM Average negative particle "
            "stoichiometry disagree: "
            f"max_abs={max_abs:.6g}"
        )
    times = np.asarray(solution.t, dtype=np.float64).reshape(-1)
    if times.size != theta_integral.size:
        raise ValueError("solution times and negative stoichiometry samples differ in length")
    unique_times, unique_theta = merge_coincident_trajectory_points(times, theta_integral)
    return {
        "times_s": unique_times,
        "theta_n": unique_theta,
        "theta_n_from_integrated_inventory": theta_integral,
        "theta_n_unweighted": theta_unweighted,
        "average_negative_particle_stoichiometry": avg_var,
        "max_abs_stoichiometry_consistency_residual": max_abs,
        "max_abs_eps_weighted_vs_unweighted_diff": float(
            np.max(np.abs(theta_integral - theta_unweighted))
        ),
        "accessible_negative_active_solid_volume_m3": volume,
        "accessible_fraction": fraction,
        "c_n_max_mol_m3": cmax,
    }


def project_solution_for_overhang(
    solution: Any,
    *,
    runner: Any,
    delta_overhang_lithium_mol: float,
    target_boundary: Any,
) -> tuple[Any, dict[str, float]]:
    """Map to the accepted accessible domain, then shift and DAE-initialize it."""
    from cccv_simulation.dryout_observables import extract_solution_electrode_solid_lithium_mol
    from cccv_simulation.endpoint_initial_state import (
        build_consistent_endpoint_solution,
        extract_native_particle_fields,
    )
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from cccv_simulation.wetted_domain import (
        ACCESSIBLE_DOMAIN_INPUT,
        initialise_wetted_domain_from_state,
    )

    import pybamm
    from configs.cell_specs.lg_mj1_spec import AREA, L_N

    source = getattr(solution, "last_state", None) or solution
    target_model = runner.model.new_copy()
    inputs = dict(source.all_inputs[-1])
    fraction_before = float(inputs[ACCESSIBLE_DOMAIN_INPUT])
    fraction_after = float(target_boundary.accessible_fraction)
    old_liquid = float(np.asarray(source["Total lithium in electrolyte [mol]"].entries).reshape(-1)[-1])
    initialise_wetted_domain_from_state(
        target_model,
        source,
        fraction_before=fraction_before,
        fraction_after=fraction_after,
        liquid_lithium_before_mol=old_liquid,
        liquid_lithium_after_mol=target_boundary.local.jelly_roll_lithium_mol,
    )
    inputs[ACCESSIBLE_DOMAIN_INPUT] = fraction_after
    native = extract_native_particle_fields(source, target_model=target_model)
    cmax = float(runner.parameter_values["Maximum concentration in negative electrode [mol.m-3]"])
    accessible_volume = (
        float(AREA)
        * float(L_N)
        * fraction_after
        * float(np.dot(native.negative_axial_weights / native.negative_axial_weights.sum(), native.negative_eps_s))
    )
    shifted, shift = project_negative_concentration(
        native.negative_c_s_mol_m3,
        delta_overhang_lithium_mol=delta_overhang_lithium_mol,
        accessible_solid_volume_m3=accessible_volume,
        c_n_max_mol_m3=cmax,
    )
    matches = [variable for variable in target_model.initial_conditions if variable.name == "Negative particle concentration [mol.m-3]"]
    if len(matches) != 1:
        raise ValueError("target model must expose one negative particle concentration initial condition")
    target_model.initial_conditions[matches[0]] = pybamm.Vector(shifted.reshape(-1, 1, order="C"))
    before_n = float(
        extract_solution_electrode_solid_lithium_mol(source, "negative")[-1]
        * fraction_after / fraction_before
    )
    with corrected_spatial_averages():
        projected = build_consistent_endpoint_solution(
            target_model,
            parameter_values=runner.parameter_values,
            solver=runner.solver,
            var_pts=runner.var_pts,
            inputs=inputs,
        )
    after_n = float(extract_solution_electrode_solid_lithium_mol(projected, "negative")[-1])
    residual = after_n - before_n + float(delta_overhang_lithium_mol)
    if not math.isfinite(residual) or abs(residual) > 1e-13:
        raise ValueError(f"uniform particle projection failed lithium conservation: {residual:.12g} mol")
    return projected, {
        "accessible_solid_volume_m3": accessible_volume,
        "concentration_shift_mol_m3": shift,
        "negative_particle_lithium_before_mol": before_n,
        "negative_particle_lithium_after_mol": after_n,
        "delta_overhang_lithium_mol": float(delta_overhang_lithium_mol),
        "instantaneous_lithium_residual_mol": residual,
    }
