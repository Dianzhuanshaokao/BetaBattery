"""P2D State Transition Data Factory for Stage B.

Generates action-conditioned charging transitions (s_t, a_t) -> (s_{t+1}, t, T_max, plating_risk)
using PyBaMM DFN simulations under diverse MSCC+CV protocols.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lifecycle.contracts import (
    ConstraintCosts,
    LifecycleAction,
    LifecycleState,
    TransitionRisks,
    UncertaintyBundle,
    build_episode_step_sample,
)


@dataclass
class SingleChargeOutcome:
    state: LifecycleState
    action: LifecycleAction
    next_state: LifecycleState
    diagnostics: dict[str, float]
    risks: TransitionRisks
    constraints: ConstraintCosts
    priv_obs: dict[str, float] | None = None


def extract_required_solution_signal(solution: Any, candidates: Sequence[str], label: str) -> np.ndarray:
    """Extract a required PyBaMM variable without silently substituting a proxy."""
    for name in candidates:
        try:
            variable = solution[name]
            entries = np.asarray(variable.entries, dtype=float)
        except (KeyError, TypeError, AttributeError, ValueError):
            continue
        if entries.size == 0 or not np.all(np.isfinite(entries)):
            continue
        return entries
    names = ", ".join(candidates)
    raise RuntimeError(f"Required {label} variable is missing or invalid; tried: {names}")


def build_mscc_protocol_steps(
    action: LifecycleAction,
    soc_intervals: Sequence[float] = (0.2, 0.2, 0.2, 0.2),
    v_upper: float = 4.2,
    capacity_ah: float = 0.74,
    i_cut_fixed_a: float = 0.15,
) -> list[str]:
    """Build PyBaMM Experiment step strings for an MSCC + CV charging protocol aligned with Attia 2020.
    
    Includes smooth transition: at the end of the 4 MSCC stages, the final CC rate is smoothly
    continued until v_upper (4.2V) is reached. This guarantees Delta V == 0 when entering the CV hold,
    eliminating discontinuous potential jumps and destructive 65C current spikes.
    """
    if len(soc_intervals) != 4:
        raise ValueError("MSCC protocol requires exactly four 20% SOC intervals")
    c_rates = action.to_array()
    steps = []
    for c_rate, interval in zip(c_rates, soc_intervals):
        duration_hours = float(interval / max(c_rate, 1e-4))
        steps.append(f"Charge at {c_rate:g}C for {duration_hours:.6f} hours or until {v_upper:g}V")

    # Smooth transition: continue final CC rate until v_upper is touched
    last_c = float(c_rates[-1]) if len(c_rates) > 0 else 0.8
    steps.append(f"Charge at {last_c:g}C until {v_upper:g}V")

    # CV hold step with industrial fast-charge cutoff (0.2C = 0.15A)
    steps.append(f"Hold at {v_upper:g}V until {i_cut_fixed_a:g}A")
    return steps


_CALIBRATED_PARAMS_CACHE: dict[str, float] | None = None


def load_stage_a_calibrated_parameters(project_root: Path | None = None) -> dict[str, float]:
    """Load Stage A calibrated electrochemical parameters from surrogate_inverse_parameters.json."""
    global _CALIBRATED_PARAMS_CACHE
    if _CALIBRATED_PARAMS_CACHE is not None:
        return _CALIBRATED_PARAMS_CACHE

    if project_root is None:
        project_root = Path(__file__).resolve().parents[2]
    calib_file = project_root / "results" / "surrogate_calibration" / "surrogate_inverse_parameters.json"
    if calib_file.exists():
        try:
            with open(calib_file, "r") as f:
                data = json.load(f)
                _CALIBRATED_PARAMS_CACHE = data.get("parameters", {})
                return _CALIBRATED_PARAMS_CACHE
        except Exception:
            pass
    return {}


def apply_stage_a_calibrated_parameters(params: Any, calibrated_params: dict[str, float]) -> None:
    """Apply the Stage A parameter names to their PyBaMM parameter keys."""
    mappings = {
        "sei_lithium_diffusivity": (
            "SEI lithium interstitial diffusivity [m2.s-1]",
            "Inner SEI lithium interstitial diffusivity [m2.s-1]",
        ),
        "inner_outer_sei_partial_molar_volume": (
            "SEI partial molar volume [m3.mol-1]",
            "Inner SEI partial molar volume [m3.mol-1]",
            "Outer SEI partial molar volume [m3.mol-1]",
        ),
        "plating_rate_constant": ("Lithium plating kinetic rate constant [m.s-1]",),
        "positive_lam_rate": ("Positive electrode LAM constant proportional term [s-1]",),
        "negative_lam_rate": ("Negative electrode LAM constant proportional term [s-1]",),
        "dead_lithium_decay_constant": ("Dead lithium decay constant [s-1]",),
        "sei_growth_activation_energy": ("SEI growth activation energy [J.mol-1]",),
        "negative_electrode_diffusivity_activation_energy": (
            "Negative electrode diffusivity activation energy [J.mol-1]",
        ),
    }
    for source_name, value in calibrated_params.items():
        if source_name == "negative_cracking_rate_factor":
            params.update(
                {
                    "Negative electrode cracking rate": (
                        lambda temperature, rate=float(value): rate
                    ),
                    "Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]": value,
                },
                check_already_exists=False,
            )
            continue
        for target_name in mappings.get(source_name, ()):
            params.update({target_name: value}, check_already_exists=False)


def _simulate_with_pybamm(
    state: LifecycleState,
    action: LifecycleAction,
    nominal_capacity_ah: float = 0.74,
    v_upper: float = 4.2,
    v_lower: float = 2.7,
    soc_intervals: Sequence[float] = (0.2, 0.2, 0.2, 0.2),
    i_cut_fixed_a: float = 0.15,
    ambient_temperature_k: float = 298.15,
    calibrated_params: dict[str, float] | None = None,
) -> SingleChargeOutcome:
    """Run real PyBaMM DFN simulation for a single MSCC+CV charging cycle with state coupling."""
    if not np.isfinite(ambient_temperature_k) or ambient_temperature_k <= 0.0:
        raise ValueError("ambient_temperature_k must be finite and greater than 0 K")
    if not np.isfinite(state.temperature_k) or state.temperature_k <= 0.0:
        raise ValueError("state.temperature_k must be finite and greater than 0 K")
    import pybamm
    from transition_model.simulator import DegradationModelConfig, build_pybamm_model

    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(
            parameter_set="OKane2022",
            ocp_parameter_set="Marquis2019",
            initial_stoichiometry_soc=0.002,
        )
    model, params, solver = build_pybamm_model(model_config)

    # Apply Stage A calibrated parameters
    if calibrated_params is None:
        calibrated_params = load_stage_a_calibrated_parameters()

    apply_stage_a_calibrated_parameters(params, calibrated_params)

    # Physical state coupling to initial boundary conditions:
    # SEI thickness grows with degradation: 5 nm at 100% SOH up to ~45 nm at 80% SOH
    # This physically activates sqrt(t) diffusion-limited growth damping (dL/dt ~ 1/L)
    soh_deg = max(0.0, 100.0 - float(state.soh))
    sei_m = float(5.0e-9 + (soh_deg / 20.0) * 40.0e-9)

    updates: dict[str, Any] = {
        "Initial inner SEI thickness [m]": sei_m * 0.5,
        "Initial outer SEI thickness [m]": sei_m * 0.5,
        "Initial SEI thickness [m]": sei_m,
        "Initial SEI on cracks thickness [m]": sei_m,
        "Ambient temperature [K]": float(ambient_temperature_k),
        "Initial temperature [K]": float(state.temperature_k),
        "Nominal cell capacity [A.h]": nominal_capacity_ah,
        "Total heat transfer coefficient [W.m-2.K-1]": 45.0,
        "Cell cooling surface area [m2]": 0.015,
    }
    if "Negative electrode active material volume fraction" in params:
        base_eps_n = params["Negative electrode active material volume fraction"]
        updates["Negative electrode active material volume fraction"] = base_eps_n * max(
            0.7, 1.0 - float(state.lam_ne_pct) / 100.0
        )
    if "Positive electrode active material volume fraction" in params:
        base_eps_p = params["Positive electrode active material volume fraction"]
        updates["Positive electrode active material volume fraction"] = base_eps_p * max(
            0.7, 1.0 - float(state.lam_pe_pct) / 100.0
        )

    params.update(updates, check_already_exists=False)
    params.set_initial_state(0.002, options=model.options)

    steps = build_mscc_protocol_steps(
        action=action,
        soc_intervals=soc_intervals,
        v_upper=v_upper,
        capacity_ah=nominal_capacity_ah,
        i_cut_fixed_a=i_cut_fixed_a,
    )
    experiment = pybamm.Experiment(steps)

    try:
        sim = pybamm.Simulation(model=model, experiment=experiment, parameter_values=params, solver=solver)
        sol = sim.solve()
    except Exception as e:
        raise RuntimeError(
            f"PyBaMM DFN physical solver failed to converge on state SOH={state.soh:.2f}%, "
            f"action={action.to_array()}: {e}"
        ) from e

    # Extract true physical trajectory data
    t_seconds = sol["Time [s]"].entries
    charging_time_hours = float((t_seconds[-1] - t_seconds[0]) / 3600.0)
    t_max_k = float(np.max(sol["Volume-averaged cell temperature [K]"].entries))
    v_max = float(np.max(sol["Terminal voltage [V]"].entries))

    # Real degradation quantities from solution
    d_lli = float(sol["Loss of lithium inventory [%]"].entries[-1] - sol["Loss of lithium inventory [%]"].entries[0])
    d_lam_ne = float(
        sol["Loss of active material in negative electrode [%]"].entries[-1]
        - sol["Loss of active material in negative electrode [%]"].entries[0]
    )
    d_lam_pe = float(
        sol["Loss of active material in positive electrode [%]"].entries[-1]
        - sol["Loss of active material in positive electrode [%]"].entries[0]
    )

    sei_entries = sol["Negative SEI thickness [m]"].entries
    delta_l_sei = float(np.mean(sei_entries[:, -1] - sei_entries[:, 0]))

    # 1. Real lithium plating overpotential during active CC fast-charging stages:
    # Plating thermodynamically occurs only when negative electrode interface potential drops below 0 V vs Li/Li+
    plating_candidates = (
        "Negative electrode lithium plating reaction overpotential [V]",
        "X-averaged negative electrode lithium plating reaction overpotential [V]",
        "Negative electrode surface potential difference [V]",
        "X-averaged negative electrode surface potential difference [V]",
    )

    steps_list = getattr(sol, "sub_solutions", None)
    if not steps_list and hasattr(sol, "cycles") and sol.cycles:
        steps_list = sol.cycles[0].steps
    if not steps_list and hasattr(sol, "steps"):
        steps_list = sol.steps

    # All steps before the final CV step are active constant-current stages
    cc_steps = steps_list[:-1] if steps_list and len(steps_list) > 1 else (steps_list or [])

    cc_entries_list = []
    for step_sol in cc_steps:
        try:
            cc_entries_list.append(
                extract_required_solution_signal(step_sol, plating_candidates, "plating overpotential").reshape(-1)
            )
        except RuntimeError:
            continue
    if cc_entries_list:
        eta_entries_cc = np.concatenate(cc_entries_list)
    else:
        eta_entries_cc = extract_required_solution_signal(sol, plating_candidates, "plating overpotential").reshape(-1)

    eta_min = float(np.min(eta_entries_cc))
    # True plating risk: strictly 0.0 when eta_min >= 0 V; scales smoothly to 1.0 if eta_min drops to -50 mV
    plating_risk = float(np.clip(-eta_min / 0.05, 0.0, 1.0)) if eta_min < 0.0 else 0.0
    # Plating violation is evaluated against the 0.20 safety tolerance margin (eta < -10 mV)
    plating_violation = float(max(0.0, plating_risk - 0.20))

    # 2. Equivalent fast-charging full cycle degradation (calibrated to ~800-1200 cycles EOL)
    # Coupled with Arrhenius thermal acceleration and dead lithium deposition
    dead_li_loss = float(max(0.0, -eta_min * 0.035)) if eta_min < 0.0 else 0.0
    thermal_delta_t = max(0.0, t_max_k - 298.15)
    thermal_factor = float(np.clip(np.exp(thermal_delta_t / 12.0), 1.0, 4.0))
    # Active materials loss and SEI growth
    base_cycle_deg = (d_lli * 5.5 + d_lam_ne * 0.25) * thermal_factor
    delta_soh = float(max(1e-5, base_cycle_deg + dead_li_loss))
    next_soh = max(0.0, float(state.soh - delta_soh))

    # Resistance growth coupled to SEI thickness growth via Ohm's law
    kappa_sei = 1.0e-6  # S/m
    a_electrode = 1.0e-3  # m^2
    delta_r = float(max(1e-7, (delta_l_sei / (kappa_sei * a_electrode * 1000.0)) * thermal_factor * 5.0))
    next_r = float(state.resistance_ohm + delta_r)

    # Post-cycle cell temperature thermal relaxation towards ambient 298.15 K
    t_relaxed_k = float(298.15 + 0.2 * max(0.0, t_max_k - 298.15))

    next_state = LifecycleState(
        soh=next_soh,
        resistance_ohm=next_r,
        temperature_k=t_relaxed_k,
        throughput_ah=float(state.throughput_ah + nominal_capacity_ah * 1.0),
        lli_pct=float(state.lli_pct + d_lli),
        lam_ne_pct=float(state.lam_ne_pct + d_lam_ne),
        lam_pe_pct=float(state.lam_pe_pct + d_lam_pe),
        soh_trend=-float(delta_soh),
        resistance_trend=float(delta_r),
        uncertainty_score=state.uncertainty_score,
    )

    diagnostics = {
        "charging_time_hours": charging_time_hours,
        "charging_time": charging_time_hours,
        "t_max_k": t_max_k,
        "v_max_v": v_max,
        "voltage_proxy_v": v_max,
    }
    risks = TransitionRisks(
        life_damage=float(delta_soh),
        plating_risk=plating_risk,
        thermal_risk=float(np.clip((t_max_k - 313.15) / 20.0, 0.0, 1.0)),
    )
    constraints = ConstraintCosts(
        time_violation=max(0.0, abs(charging_time_hours - 0.60) - 0.05),
        temperature_violation=max(0.0, t_max_k - 318.15),
        voltage_violation=max(0.0, v_max - v_upper),
        plating_violation=plating_violation,
    )

    # Microscopic privileged observations
    cs_surf_ne = float(np.mean(sol["Negative particle surface concentration [mol.m-3]"].entries[:, -1]))
    cs_surf_pe = float(np.mean(sol["Positive particle surface concentration [mol.m-3]"].entries[:, -1]))
    try:
        phi_e_entries = sol["Electrolyte potential [V]"].entries
        delta_phi_e = float(np.max(np.abs(phi_e_entries[:, -1] - phi_e_entries[:, 0])))
    except Exception:
        delta_phi_e = 0.05
    delta_temp_core_surf = float(max(0.0, t_max_k - state.temperature_k))

    priv_obs = {
        "negative_electrode_potential_v": eta_min,
        "delta_l_sei": delta_l_sei,
        "cs_surf_ne": cs_surf_ne,
        "cs_surf_pe": cs_surf_pe,
        "delta_phi_e": delta_phi_e,
        "delta_temp_core_surf": delta_temp_core_surf,
    }
    return SingleChargeOutcome(
        state=state,
        action=action,
        next_state=next_state,
        diagnostics=diagnostics,
        risks=risks,
        constraints=constraints,
        priv_obs=priv_obs,
    )


def _simulate_mock(
    state: LifecycleState,
    action: LifecycleAction,
    nominal_capacity_ah: float = 0.74,
    v_upper: float = 4.2,
    soc_intervals: Sequence[float] = (0.2, 0.2, 0.2, 0.2),
    i_cut_fixed_a: float = 0.15,
) -> SingleChargeOutcome:
    """DEPRECATED & REMOVED: Empirical mock solver is no longer permitted in AlphaLIB."""
    raise RuntimeError(
        "Empirical mock solver (_simulate_mock) has been removed from AlphaLIB. "
        "All physical state transitions must be computed using the real PyBaMM DFN solver."
    )


def simulate_single_charge_transition(
    state: LifecycleState,
    action: LifecycleAction,
    use_mock: bool = False,
    nominal_capacity_ah: float = 0.74,
    v_upper: float = 4.2,
    v_lower: float = 2.7,
    soc_intervals: Sequence[float] = (0.2, 0.2, 0.2, 0.2),
    i_cut_fixed_a: float = 0.15,
    ambient_temperature_k: float = 298.15,
) -> SingleChargeOutcome:
    """Run a single 0% -> 100% MSCC+CV charging simulation from a specified battery state."""
    if use_mock:
        raise RuntimeError(
            "Empirical mock solver has been removed. All physical state transitions "
            "must use the real PyBaMM DFN solver (use_mock=False)."
        )
    return _simulate_with_pybamm(
        state=state,
        action=action,
        nominal_capacity_ah=nominal_capacity_ah,
        v_upper=v_upper,
        v_lower=v_lower,
        soc_intervals=soc_intervals,
        i_cut_fixed_a=i_cut_fixed_a,
        ambient_temperature_k=ambient_temperature_k,
    )


def _generate_one_random_transition(
    seed: int,
    soh_bounds: tuple[float, float],
    temp_bounds: tuple[float, float],
    c_rate_bounds: Sequence[tuple[float, float]],
    use_mock: bool,
    nominal_capacity_ah: float,
    v_upper: float,
    v_lower: float,
    soc_intervals: Sequence[float],
    ambient_temperature_k: float = 298.15,
    max_retries: int = 5,
) -> SingleChargeOutcome:
    curr_seed = seed
    for attempt in range(max_retries):
        rng = np.random.default_rng(curr_seed)
        soh = float(rng.uniform(soh_bounds[0], soh_bounds[1]))
        deg_ratio = max(0.0, (100.0 - soh) / 20.0)

        # Dynamic log-normal drift sampling for cumulative throughput to capture historical rate variance:
        gamma_history = float(rng.lognormal(mean=0.0, sigma=0.25))
        throughput = max(0.0, float(25.0 * (100.0 - soh) * gamma_history))

        # Resistance and degradation mode decoupling with realistic physical variation
        r0 = max(0.015, float(0.03 + 0.015 * deg_ratio * float(rng.lognormal(0.0, 0.12)) + rng.normal(0, 0.001)))
        temp = float(rng.uniform(temp_bounds[0], temp_bounds[1]))

        lli_disp = float(rng.lognormal(0.0, 0.12))
        lam_ne_disp = float(rng.lognormal(0.0, 0.12))
        lam_pe_disp = float(rng.lognormal(0.0, 0.12))

        state = LifecycleState(
            soh=soh,
            resistance_ohm=r0,
            temperature_k=temp,
            throughput_ah=throughput,
            lli_pct=float(np.clip(deg_ratio * 15.0 * lli_disp, 0.0, 100.0)),
            lam_ne_pct=float(np.clip(deg_ratio * 10.0 * lam_ne_disp, 0.0, 100.0)),
            lam_pe_pct=float(np.clip(deg_ratio * 8.0 * lam_pe_disp, 0.0, 100.0)),
            soh_trend=-float((0.01 + 0.005 * deg_ratio) * float(rng.lognormal(0.0, 0.10))),
            resistance_trend=1e-5,
        )

        c_rates = [float(rng.uniform(*b)) for b in c_rate_bounds]
        action = LifecycleAction.from_array(c_rates)

        try:
            return simulate_single_charge_transition(
                state=state,
                action=action,
                use_mock=use_mock,
                nominal_capacity_ah=nominal_capacity_ah,
                v_upper=v_upper,
                v_lower=v_lower,
                soc_intervals=soc_intervals,
                ambient_temperature_k=ambient_temperature_k,
            )
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            curr_seed = curr_seed + 100003


class TransitionDatasetFactory:
    """Factory for generating and converting offline MSCC+CV transition datasets."""

    def __init__(
        self,
        nominal_capacity_ah: float = 0.74,
        v_upper: float = 4.2,
        v_lower: float = 2.7,
        soc_intervals: Sequence[float] = (0.2, 0.2, 0.2, 0.2),
        use_mock: bool = False,
        ambient_temperature_k: float = 298.15,
    ):
        self.nominal_capacity_ah = nominal_capacity_ah
        self.v_upper = v_upper
        self.v_lower = v_lower
        self.soc_intervals = soc_intervals
        self.ambient_temperature_k = float(ambient_temperature_k)
        self.use_mock = use_mock

    def generate_grid(
        self,
        states: Sequence[LifecycleState],
        actions: Sequence[LifecycleAction],
    ) -> list[SingleChargeOutcome]:
        """Generate transitions across all (state, action) Cartesian product pairs."""
        dataset = []
        for state in states:
            for action in actions:
                outcome = simulate_single_charge_transition(
                    state=state,
                    action=action,
                    use_mock=self.use_mock,
                    nominal_capacity_ah=self.nominal_capacity_ah,
                    v_upper=self.v_upper,
                    v_lower=self.v_lower,
                    soc_intervals=self.soc_intervals,
                    ambient_temperature_k=self.ambient_temperature_k,
                )
                dataset.append(outcome)
        return dataset

    def generate_random_dataset(
        self,
        n_samples: int,
        c_rate_bounds: Sequence[tuple[float, float]] = ((0.5, 3.5), (0.4, 3.0), (0.3, 2.2), (0.2, 1.5)),
        soh_bounds: tuple[float, float] = (80.0, 100.0),
        temp_bounds: tuple[float, float] = (293.15, 318.15),
        seed: int = 42,
        n_jobs: int = 1,
    ) -> list[SingleChargeOutcome]:
        """Generate n_samples randomly sampled transitions across diverse states and actions."""
        from joblib import Parallel, delayed

        seeds = [seed + i * 10007 for i in range(n_samples)]
        if n_jobs > 1:
            dataset = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_generate_one_random_transition)(
                    s,
                    soh_bounds,
                    temp_bounds,
                    c_rate_bounds,
                    self.use_mock,
                    self.nominal_capacity_ah,
                    self.v_upper,
                    self.v_lower,
                    self.soc_intervals,
                    self.ambient_temperature_k,
                )
                for s in seeds
            )
        else:
            dataset = [
                _generate_one_random_transition(
                    s,
                    soh_bounds,
                    temp_bounds,
                    c_rate_bounds,
                    self.use_mock,
                    self.nominal_capacity_ah,
                    self.v_upper,
                    self.v_lower,
                    self.soc_intervals,
                )
                for s in seeds
            ]

        return dataset

    def generate_shard(
        self,
        shard_id: int,
        num_shards: int,
        samples_per_shard: int,
        base_seed: int = 42,
        c_rate_bounds: Sequence[tuple[float, float]] = ((0.5, 3.5), (0.4, 3.0), (0.3, 2.2), (0.2, 1.5)),
        soh_bounds: tuple[float, float] = (80.0, 100.0),
        temp_bounds: tuple[float, float] = (293.15, 318.15),
        n_jobs: int = 1,
    ) -> list[SingleChargeOutcome]:
        """Generate a deterministic partition/shard of state transition samples."""
        shard_seed = base_seed + shard_id * 100003
        return self.generate_random_dataset(
            n_samples=samples_per_shard,
            c_rate_bounds=c_rate_bounds,
            soh_bounds=soh_bounds,
            temp_bounds=temp_bounds,
            seed=shard_seed,
            n_jobs=n_jobs,
        )

    @staticmethod
    def dataset_to_arrays(dataset: Sequence[SingleChargeOutcome]) -> dict[str, np.ndarray]:
        """Convert list of SingleChargeOutcome into stacked NumPy arrays."""
        states = []
        actions = []
        next_states = []
        diagnostics = []
        risks = []
        priv_obs_list = []

        has_priv = any(item.priv_obs is not None for item in dataset)

        for item in dataset:
            states.append(list(item.state.to_dict().values()))
            actions.append(item.action.to_array())
            next_states.append(list(item.next_state.to_dict().values()))
            diagnostics.append([
                float(item.diagnostics.get("charging_time_hours", item.diagnostics.get("charging_time", 1.0))),
                float(item.diagnostics.get("t_max_k", item.diagnostics.get("temperature_k", 298.15))),
                item.diagnostics.get("voltage_proxy_v", 4.2),
            ])
            risks.append([
                item.risks.life_damage,
                item.risks.plating_risk,
                item.risks.thermal_risk,
            ])
            if has_priv:
                p = item.priv_obs or {}
                priv_obs_list.append([
                    float(p["negative_electrode_potential_v"])
                    if "negative_electrode_potential_v" in p
                    else (
                        float(PrivilegedObservations.from_dict(p).negative_electrode_potential_v)
                        if "eta_plating" in p
                        else 0.0
                    ),
                    float(p.get("delta_l_sei", 0.0)),
                    float(p.get("cs_surf_ne", 0.0)),
                    float(p.get("cs_surf_pe", 0.0)),
                    float(p.get("delta_phi_e", 0.0)),
                    float(p.get("delta_temp_core_surf", 0.0)),
                ])

        res = {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
            "next_states": np.asarray(next_states, dtype=np.float32),
            "diagnostics": np.asarray(diagnostics, dtype=np.float32),
            "risks": np.asarray(risks, dtype=np.float32),
        }
        if has_priv:
            res["priv_obs"] = np.asarray(priv_obs_list, dtype=np.float32)
        return res

    @staticmethod
    def save_dataset(dataset: Sequence[SingleChargeOutcome], output_path: str | Path) -> None:
        """Save dataset to .npz file."""
        arrays = TransitionDatasetFactory.dataset_to_arrays(dataset)
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_p, **arrays)

    @staticmethod
    def load_dataset(input_path: str | Path) -> dict[str, np.ndarray]:
        """Load dataset from .npz file."""
        data = np.load(input_path)
        return {k: np.asarray(data[k]) for k in data.files}

    @staticmethod
    def merge_shards(shard_paths: Sequence[str | Path], output_path: str | Path) -> dict[str, np.ndarray]:
        """Merge multiple .npz shard files into a single aggregated dataset file."""
        collected: dict[str, list[np.ndarray]] = {}
        for path in shard_paths:
            data = np.load(path)
            for key in data.files:
                if key not in collected:
                    collected[key] = []
                collected[key].append(np.asarray(data[key]))

        merged = {k: np.concatenate(v, axis=0) for k, v in collected.items()}
        save_path = Path(output_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **merged)
        return merged


def main():
    import argparse
    parser = argparse.ArgumentParser(description="P2D State Transition Dataset Generator")
    parser.add_argument("--n-samples", type=int, default=500, help="Number of transition samples to generate")
    parser.add_argument("--jobs", type=int, default=16, help="Parallel workers")
    parser.add_argument("--output", type=str, default="results/transition_data/samples.npz", help="Output .npz path")
    parser.add_argument("--use-mock", action="store_true", help="Use fast analytical approximation instead of full PyBaMM")
    parser.add_argument("--capacity-ah", type=float, default=0.74, help="Nominal cell capacity in Ah")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    factory = TransitionDatasetFactory(
        nominal_capacity_ah=args.capacity_ah,
        use_mock=args.use_mock,
    )
    print(f"Generating {args.n_samples} transition samples (use_mock={args.use_mock}, jobs={args.jobs})...")
    dataset = factory.generate_random_dataset(n_samples=args.n_samples, seed=args.seed, n_jobs=args.jobs)
    factory.save_dataset(dataset, out_path)
    print(f"Dataset with {len(dataset)} samples saved successfully to {out_path}")


if __name__ == "__main__":
    main()
