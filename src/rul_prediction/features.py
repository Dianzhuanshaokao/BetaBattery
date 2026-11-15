"""
Feature engineering utilities for battery cycle life and Remaining Useful Life (RUL) prediction.

Incorporates methodologies from:
1. Severson et al., Nature Energy 4, 383-391 (2019) (doi:10.1038/s41560-019-0356-8):
   - Early-cycle differential capacity statistics (Var(ΔQ(V)), min, skewness)
   - Internal resistance evolution (ΔR, resistance slope)
   - Degradation slope & capacity fade velocity
2. Zhang et al., Nature (2025/2026, doi:10.1038/s41586-025-09951-7):
   - Discovery Learning: Physics-guided electrochemistry inductive bias
   - Microscopic physical features (η_plating, Δl_sei, cs_surf, ΔΦ_e, ΔT_core_surf)
   - Multi-mode input dimensioning: Actor-observable (14-dim) vs Critic-privileged (20-dim)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import numpy as np


def extract_early_life_features(cycle_data: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Extract standard early-cycle linear degradation trend features.

    Preserves full backward compatibility with initial baseline.
    """
    capacities = np.asarray(cycle_data["Capacity [A.h]"], dtype=float)
    resistances = np.asarray(cycle_data["Resistance [Ohm]"], dtype=float)
    cycles = np.asarray(cycle_data["Cycle"], dtype=float)

    if len(cycles) < 2:
        return {
            "capacity_slope": 0.0,
            "resistance_slope": 0.0,
            "capacity_change": 0.0,
            "resistance_change": 0.0,
        }

    # Linear fits to extract rate of capacity fade and resistance growth
    cap_slope, _ = np.polyfit(cycles, capacities, 1)
    res_slope, _ = np.polyfit(cycles, resistances, 1)

    # Compute relative changes
    cap_change = (capacities[-1] - capacities[0]) / max(capacities[0], 1e-6)
    res_change = (resistances[-1] - resistances[0]) / max(resistances[0], 1e-6)

    return {
        "capacity_slope": float(cap_slope),
        "resistance_slope": float(res_slope),
        "capacity_change": float(cap_change),
        "resistance_change": float(res_change),
    }


def extract_severson_features(
    cycle_data: Mapping[str, Sequence[float]],
    voltage_curves: Mapping[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Extract physics-informed early-cycle differential features per Severson et al. (Nature Energy 2019).

    Computes:
    - Log variance of differential capacity: log10(Var(ΔQ(V))) proxy
    - Minimum and skewness of capacity differences
    - Delta resistance (ΔR) between later and initial cycles
    - Capacity decay slope and relative fade rate
    """
    base = extract_early_life_features(cycle_data)
    capacities = np.asarray(cycle_data["Capacity [A.h]"], dtype=float)
    resistances = np.asarray(cycle_data["Resistance [Ohm]"], dtype=float)

    # Internal resistance jump ΔR
    delta_r = float(resistances[-1] - resistances[0])
    delta_r_ratio = float(delta_r / max(resistances[0], 1e-6))

    # Differential capacity statistics
    if voltage_curves is not None and "q_early" in voltage_curves and "q_late" in voltage_curves:
        # Full ΔQ(V) curve provided
        delta_q = np.asarray(voltage_curves["q_late"]) - np.asarray(voltage_curves["q_early"])
        var_delta_q = float(np.var(delta_q))
        min_delta_q = float(np.min(delta_q))
        log_var_delta_q = float(np.log10(max(var_delta_q, 1e-12)))
        mean_diff = delta_q - np.mean(delta_q)
        std_diff = max(float(np.std(delta_q)), 1e-8)
        skew_delta_q = float(np.mean((mean_diff / std_diff) ** 3))
    else:
        # Proxy from sequential capacity decrements
        cap_diffs = np.diff(capacities)
        var_cap_diffs = float(np.var(cap_diffs)) if len(cap_diffs) > 1 else 1e-6
        log_var_delta_q = float(np.log10(max(var_cap_diffs, 1e-12)))
        min_delta_q = float(np.min(cap_diffs)) if len(cap_diffs) > 0 else 0.0
        skew_delta_q = 0.0

    return {
        "capacity_slope": base["capacity_slope"],
        "resistance_slope": base["resistance_slope"],
        "capacity_change": base["capacity_change"],
        "resistance_change": base["resistance_change"],
        "delta_r": delta_r,
        "delta_r_ratio": delta_r_ratio,
        "log_var_delta_q": log_var_delta_q,
        "min_delta_q": min_delta_q,
        "skew_delta_q": skew_delta_q,
    }


def extract_zhang_discovery_features(
    state_dict: Mapping[str, float],
    priv_obs_dict: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Extract physics-guided electrochemistry degradation features per Zhang et al. (Nature 2025/2026).

    Encodes:
    - Overpotential plating margin: min(0, η_plating)
    - SEI growth accumulation & velocity: Δl_sei
    - Solid-state diffusion limitation proxy: cs_surf_ne / cs_max, cs_surf_pe / cs_max
    - Liquid-phase ohmic polarization drop: ΔΦ_e
    - Cell thermal strain: ΔT_core_surf
    - Degradation Mode Analysis (DMA): LLI, LAM_ne, LAM_pe
    """
    feats: dict[str, float] = {
        "soh": float(state_dict.get("soh", 100.0)),
        "resistance_ohm": float(state_dict.get("resistance_ohm", 0.03)),
        "temperature_k": float(state_dict.get("temperature_k", 298.15)),
        "lli_pct": float(state_dict.get("lli_pct", 0.0)),
        "lam_ne_pct": float(state_dict.get("lam_ne_pct", 0.0)),
        "lam_pe_pct": float(state_dict.get("lam_pe_pct", 0.0)),
        "soh_trend": float(state_dict.get("soh_trend", 0.0)),
        "resistance_trend": float(state_dict.get("resistance_trend", 0.0)),
        "uncertainty_score": float(state_dict.get("uncertainty_score", 0.0)),
    }

    if priv_obs_dict is not None:
        if "eta_plating" in priv_obs_dict:
            raise ValueError(
                "Legacy privileged field 'eta_plating' is forbidden; use 'negative_electrode_potential_v' "
                "or migrate explicitly via PrivilegedObservations.migrate_legacy_dict."
            )
        neg_potential_v = float(priv_obs_dict.get("negative_electrode_potential_v", 0.05))
        feats.update({
            "negative_electrode_potential_v": neg_potential_v,
            "plating_severity": float(max(0.0, -neg_potential_v)),  # positive when plating occurs
            "delta_l_sei": float(priv_obs_dict.get("delta_l_sei", 0.0)),
            "cs_surf_ne": float(priv_obs_dict.get("cs_surf_ne", 0.0)),
            "cs_surf_pe": float(priv_obs_dict.get("cs_surf_pe", 0.0)),
            "delta_phi_e": float(priv_obs_dict.get("delta_phi_e", 0.0)),
            "delta_temp_core_surf": float(priv_obs_dict.get("delta_temp_core_surf", 0.0)),
        })
    return feats


def build_composite_rul_features(
    state_features: np.ndarray | Sequence[float] | Mapping[str, float],
    action_features: np.ndarray | Sequence[float] | Mapping[str, float],
    priv_obs_features: np.ndarray | Sequence[float] | Mapping[str, float] | None = None,
    mode: str = "auto",
) -> np.ndarray:
    """Build unified composite feature vector for RUL prediction.

    Supports two primary modes:
    1. Actor Mode (14-dim): [state_10, action_4]
       - 10 macroscopic observable states + 4 MSCC charging C-rates (C1, C2, C3, C4)
    2. Critic Mode (20-dim): [state_10, priv_obs_6, action_4]
       - 10 macroscopic states + 6 microscopic physics states + 4 MSCC C-rates (C1, C2, C3, C4)

    Parameters:
    - state_features: (10,) or (N, 10) array, or dict-like object
    - action_features: (4,) or (N, 4) array, or dict-like object
    - priv_obs_features: Optional (6,) or (N, 6) array or dict-like object
    - mode: 'actor', 'critic', or 'auto' (selects critic if priv_obs_features given)

    Returns:
    - np.ndarray of shape (N, 14) or (N, 20), float32.
    """
    # Convert state to 2D array
    if isinstance(state_features, Mapping):
        state_arr = np.array(list(state_features.values()), dtype=np.float32)
    elif hasattr(state_features, "to_array"):
        state_arr = np.array(state_features.to_array(), dtype=np.float32)
    else:
        state_arr = np.asarray(state_features, dtype=np.float32)
    if state_arr.ndim == 1:
        state_arr = state_arr.reshape(1, -1)
    if state_arr.shape[-1] != 10:
        raise ValueError(f"Expected 10 macro state features, got {state_arr.shape[-1]}")

    # Convert action to 2D array
    if isinstance(action_features, Mapping):
        action_arr = np.array(list(action_features.values()), dtype=np.float32)
    elif hasattr(action_features, "to_array"):
        action_arr = np.array(action_features.to_array(), dtype=np.float32)
    else:
        action_arr = np.asarray(action_features, dtype=np.float32)
    if action_arr.ndim == 1:
        action_arr = action_arr.reshape(1, -1)
    if action_arr.shape[-1] != 4:
        raise ValueError(f"Expected exactly 4 MSCC action features, got {action_arr.shape[-1]}")

    if state_arr.shape[0] != action_arr.shape[0]:
        raise ValueError(
            f"State sample count ({state_arr.shape[0]}) does not match action sample count ({action_arr.shape[0]})"
        )

    # Determine mode
    use_critic = False
    if mode == "critic":
        use_critic = True
    elif mode == "actor":
        use_critic = False
    elif mode == "auto":
        use_critic = priv_obs_features is not None
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'actor', 'critic', or 'auto'.")

    if use_critic:
        if priv_obs_features is None:
            raise ValueError("Critic mode requested but priv_obs_features is None.")
        if isinstance(priv_obs_features, Mapping):
            from lifecycle.contracts import PRIVILEGED_OBS_KEYS, PrivilegedObservations

            priv_obj = PrivilegedObservations.from_dict(dict(priv_obs_features))
            priv_arr = np.array([getattr(priv_obj, k) for k in PRIVILEGED_OBS_KEYS], dtype=np.float32)
        elif hasattr(priv_obs_features, "to_array"):
            priv_arr = np.array(priv_obs_features.to_array(), dtype=np.float32)
        else:
            priv_arr = np.asarray(priv_obs_features, dtype=np.float32)
        if priv_arr.ndim == 1:
            priv_arr = priv_arr.reshape(1, -1)
        if priv_arr.shape[-1] != 6:
            raise ValueError(f"Expected 6 privileged features, got {priv_arr.shape[-1]}")
        if priv_arr.shape[0] != state_arr.shape[0]:
            raise ValueError("priv_obs sample count does not match state sample count")
        out = np.concatenate([state_arr, priv_arr, action_arr], axis=1)
    else:
        out = np.concatenate([state_arr, action_arr], axis=1)

    return out.astype(np.float32)
