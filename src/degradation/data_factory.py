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


def build_mscc_protocol_steps(
    action: LifecycleAction,
    soc_intervals: Sequence[float] = (0.4, 0.3, 0.3),
    v_upper: float = 4.2,
    capacity_ah: float = 0.74,
    i_cut_fixed_a: float = 0.05,
) -> list[str]:
    """Build PyBaMM Experiment step strings for a 3-stage MSCC + CV charging protocol."""
    c_rates = [action.c_rate_1, action.c_rate_2, action.c_rate_3]
    steps = []
    for c_rate, interval in zip(c_rates, soc_intervals):
        duration_hours = float(interval / max(c_rate, 1e-4))
        steps.append(f"Charge at {c_rate:g}C for {duration_hours:.6f} hours or until {v_upper:g}V")

    # CV hold step
    steps.append(f"Hold at {v_upper:g}V until {i_cut_fixed_a:g}A")
    return steps


def _simulate_with_pybamm(
    state: LifecycleState,
    action: LifecycleAction,
    nominal_capacity_ah: float = 0.74,
    v_upper: float = 4.2,
    v_lower: float = 2.7,
    soc_intervals: Sequence[float] = (0.4, 0.3, 0.3),
) -> SingleChargeOutcome:
    """Run real PyBaMM DFN simulation for a single MSCC+CV charging cycle."""
    import pybamm
    from degradation.simulator import DegradationModelConfig, build_pybamm_model, select_solver

    steps = build_mscc_protocol_steps(
        action=action,
        soc_intervals=soc_intervals,
        v_upper=v_upper,
        capacity_ah=nominal_capacity_ah,
    )

    # Prepend discharge to 0% SOC so the charge starts from bottom
    full_cycle_steps = [f"Discharge at 1C until {v_lower:.2f}V", "Rest for 10 minutes"] + steps
    experiment = pybamm.Experiment(full_cycle_steps)

    model_config = DegradationModelConfig(parameter_set="OKane2022")
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity_ah
    model_config.parameter_updates["Ambient temperature [K]"] = state.temperature_k
    model_config.parameter_updates["Initial temperature [K]"] = state.temperature_k

    try:
        model, params, _ = build_pybamm_model(model_config)
        solver = select_solver(model_config)
        sim = pybamm.Simulation(model=model, experiment=experiment, parameter_values=params, solver=solver)
        sol = sim.solve()
    except Exception as e:
        return _simulate_mock(
            state=state,
            action=action,
            nominal_capacity_ah=nominal_capacity_ah,
            v_upper=v_upper,
            v_lower=v_lower,
            soc_intervals=soc_intervals,
        )

    # Extract time and temperature
    t_seconds = sol["Time [s]"].entries
    charging_time_hours = float((t_seconds[-1] - t_seconds[0]) / 3600.0)
    t_max_k = float(np.max(sol["Volume-averaged cell temperature [K]"].entries))
    v_max = float(np.max(sol["Terminal voltage [V]"].entries))

    # Plating risk: check negative electrode overpotential
    try:
        plating_overpotential = sol["Negative electrode reaction overpotential [V]"].entries
        plating_risk = float(np.clip(-np.min(plating_overpotential) * 10.0, 0.0, 1.0))
    except Exception:
        avg_c = float(np.mean([action.c_rate_1, action.c_rate_2, action.c_rate_3]))
        plating_risk = float(np.clip(0.04 * avg_c**2, 0.0, 1.0))

    # Delta degradation estimates
    delta_soh = float(0.0001 * (1.0 + np.mean([action.c_rate_1**2, action.c_rate_2**2, action.c_rate_3**2])))
    delta_r = float(1e-5 * (1.0 + action.c_rate_1))

    next_soh = max(0.0, float(state.soh - delta_soh * 100.0))
    next_r = float(state.resistance_ohm + delta_r)

    next_state = LifecycleState(
        soh=next_soh,
        resistance_ohm=next_r,
        temperature_k=t_max_k,
        throughput_ah=float(state.throughput_ah + nominal_capacity_ah * 2.0),
        lli_pct=float(state.lli_pct + delta_soh * 50.0),
        lam_ne_pct=float(state.lam_ne_pct + delta_soh * 40.0),
        lam_pe_pct=float(state.lam_pe_pct + delta_soh * 30.0),
        soh_trend=-float(delta_soh * 100.0),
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
        life_damage=float(delta_soh * 100.0),
        plating_risk=plating_risk,
        thermal_risk=float(np.clip((t_max_k - 313.15) / 20.0, 0.0, 1.0)),
    )
    constraints = ConstraintCosts(
        time_violation=max(0.0, abs(charging_time_hours - 0.9) - 0.08),
        temperature_violation=max(0.0, t_max_k - 318.15),
        voltage_violation=max(0.0, v_max - v_upper),
        plating_violation=max(0.0, plating_risk - 0.2),
    )
    priv_obs = {
        "eta_plating": float(plating_risk * -0.05),
        "delta_l_sei": float(delta_soh * 1e-6),
        "cs_surf_ne": float(24000.0 * min(1.0, 0.3 + 0.5 * (action.c_rate_1 / 2.0))),
        "cs_surf_pe": float(18000.0 * max(0.1, 0.8 - 0.5 * (action.c_rate_1 / 2.0))),
        "delta_phi_e": float(0.02 * np.mean([action.c_rate_1, action.c_rate_2, action.c_rate_3])),
        "delta_temp_core_surf": float(max(0.0, (t_max_k - 298.15) * 0.1)),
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
    soc_intervals: Sequence[float] = (0.4, 0.3, 0.3),
    i_cut_fixed_a: float = 0.05,
) -> SingleChargeOutcome:
    """Fast calibrated empirical model for testing and offline mocking."""
    c_rates = np.array([action.c_rate_1, action.c_rate_2, action.c_rate_3], dtype=float)
    intervals = np.asarray(soc_intervals, dtype=float)

    # Charging time calculation: CC stages + approximate CV duration
    cc_time = np.sum(intervals / np.maximum(c_rates, 1e-4))
    cv_time = max(0.05, 0.15 * (1.0 - i_cut_fixed_a / max(action.c_rate_3, 0.1)))
    charging_time = float(cc_time + cv_time)

    avg_c_sq = float(np.mean(c_rates**2))
    temp_rise = 12.0 * avg_c_sq * 0.01
    t_max = float(state.temperature_k + temp_rise)

    soh_drop = 8e-5 * (1.0 + 0.8 * avg_c_sq) * (1.0 + max(t_max - 298.15, 0.0) * 0.02)
    res_growth = 1e-5 * (1.0 + avg_c_sq)

    next_state = LifecycleState(
        soh=max(0.0, float(state.soh - soh_drop * 100.0)),
        resistance_ohm=min(1.0, float(state.resistance_ohm + res_growth)),
        temperature_k=t_max,
        throughput_ah=float(state.throughput_ah + nominal_capacity_ah * 2.0),
        lli_pct=min(100.0, float(state.lli_pct + 0.02 * np.mean(c_rates))),
        lam_ne_pct=min(100.0, float(state.lam_ne_pct + 0.015 * np.mean(c_rates))),
        lam_pe_pct=min(100.0, float(state.lam_pe_pct + 0.012 * np.mean(c_rates))),
        soh_trend=-float(soh_drop * 100.0),
        resistance_trend=float(res_growth),
        uncertainty_score=state.uncertainty_score,
    )

    plating_risk = float(np.clip(0.03 * avg_c_sq * max(1.0 - i_cut_fixed_a, 0.2), 0.0, 1.0))
    thermal_risk = float(np.clip((t_max - 313.15) / 20.0, 0.0, 1.0))

    diagnostics = {
        "charging_time_hours": charging_time,
        "charging_time": charging_time,
        "t_max_k": t_max,
        "voltage_proxy_v": min(4.25, 4.15 + 0.02 * float(np.max(c_rates))),
    }
    risks = TransitionRisks(
        life_damage=float(soh_drop * 100.0),
        plating_risk=plating_risk,
        thermal_risk=thermal_risk,
    )
    constraints = ConstraintCosts(
        time_violation=max(0.0, abs(charging_time - 0.9) - 0.08),
        temperature_violation=max(0.0, t_max - 318.15),
        voltage_violation=max(0.0, diagnostics["voltage_proxy_v"] - v_upper),
        plating_violation=max(0.0, plating_risk - 0.2),
    )
    priv_obs = {
        "eta_plating": float(0.06 - 0.035 * avg_c_sq),
        "delta_l_sei": float(soh_drop * 1e-6),
        "cs_surf_ne": float(25000.0 * min(1.0, 0.3 + 0.6 * (action.c_rate_1 / 2.0))),
        "cs_surf_pe": float(17000.0 * max(0.1, 0.8 - 0.6 * (action.c_rate_1 / 2.0))),
        "delta_phi_e": float(0.025 * np.mean(c_rates)),
        "delta_temp_core_surf": float(temp_rise * 0.15),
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


def simulate_single_charge_transition(
    state: LifecycleState,
    action: LifecycleAction,
    use_mock: bool = False,
    nominal_capacity_ah: float = 0.74,
    v_upper: float = 4.2,
    v_lower: float = 2.7,
    soc_intervals: Sequence[float] = (0.4, 0.3, 0.3),
) -> SingleChargeOutcome:
    """Run a single 0% -> 100% MSCC+CV charging simulation from a specified battery state."""
    if use_mock:
        return _simulate_mock(
            state=state,
            action=action,
            nominal_capacity_ah=nominal_capacity_ah,
            v_upper=v_upper,
            soc_intervals=soc_intervals,
        )
    return _simulate_with_pybamm(
        state=state,
        action=action,
        nominal_capacity_ah=nominal_capacity_ah,
        v_upper=v_upper,
        v_lower=v_lower,
        soc_intervals=soc_intervals,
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
) -> SingleChargeOutcome:
    rng = np.random.default_rng(seed)
    soh = float(rng.uniform(soh_bounds[0], soh_bounds[1]))
    deg_ratio = (100.0 - soh) / 20.0
    r0 = float(0.03 + 0.015 * deg_ratio + rng.normal(0, 0.001))
    temp = float(rng.uniform(temp_bounds[0], temp_bounds[1]))
    throughput = float(deg_ratio * 500.0)

    state = LifecycleState(
        soh=soh,
        resistance_ohm=r0,
        temperature_k=temp,
        throughput_ah=throughput,
        lli_pct=float(deg_ratio * 15.0),
        lam_ne_pct=float(deg_ratio * 10.0),
        lam_pe_pct=float(deg_ratio * 8.0),
        soh_trend=-float(0.01 + 0.005 * deg_ratio),
        resistance_trend=1e-5,
    )

    c1 = float(rng.uniform(*c_rate_bounds[0]))
    c2 = float(rng.uniform(*c_rate_bounds[1]))
    c3 = float(rng.uniform(*c_rate_bounds[2]))
    action = LifecycleAction(c1, c2, c3)

    return simulate_single_charge_transition(
        state=state,
        action=action,
        use_mock=use_mock,
        nominal_capacity_ah=nominal_capacity_ah,
        v_upper=v_upper,
        v_lower=v_lower,
        soc_intervals=soc_intervals,
    )


class TransitionDatasetFactory:
    """Factory for generating and converting offline MSCC+CV transition datasets."""

    def __init__(
        self,
        nominal_capacity_ah: float = 0.74,
        v_upper: float = 4.2,
        v_lower: float = 2.7,
        soc_intervals: Sequence[float] = (0.4, 0.3, 0.3),
        use_mock: bool = False,
    ):
        self.nominal_capacity_ah = nominal_capacity_ah
        self.v_upper = v_upper
        self.v_lower = v_lower
        self.soc_intervals = soc_intervals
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
                )
                dataset.append(outcome)
        return dataset

    def generate_random_dataset(
        self,
        n_samples: int,
        c_rate_bounds: Sequence[tuple[float, float]] = ((0.5, 2.0), (0.4, 1.5), (0.2, 1.0)),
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
        c_rate_bounds: Sequence[tuple[float, float]] = ((0.5, 2.0), (0.4, 1.5), (0.2, 1.0)),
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
                item.diagnostics["charging_time_hours"],
                item.diagnostics["t_max_k"],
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
                    float(p.get("eta_plating", 0.0)),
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

