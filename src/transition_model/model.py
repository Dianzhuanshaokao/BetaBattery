from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TransitionOutput:
    next_state: dict[str, float]
    diagnostics: dict[str, float]
    risks: dict[str, float]
    uncertainty: dict[str, float]


class ProbabilisticTransitionModel:
    def __init__(self, config: dict):
        self.intervals = np.asarray(config.get("soc_intervals", [0.4, 0.3, 0.3]), dtype=float)
        self.time_coeff = float(config.get("time_coeff", 1.0))
        self.temp_coeff = float(config.get("temp_coeff", 12.0))
        self.soh_coeff = float(config.get("soh_coeff", 8e-5))
        self.resistance_coeff = float(config.get("resistance_coeff", 1e-5))
        self.plating_coeff = float(config.get("plating_coeff", 0.03))
        self.base_uncertainty = dict(config.get("base_uncertainty", {}))

    def step(self, state: dict[str, float], action: np.ndarray, context: dict[str, float] | None = None) -> TransitionOutput:
        context = context or {}
        c_rates = np.asarray(action[:3], dtype=float)
        i_cut = float(action[3])

        charging_time = float(np.sum(self.intervals / np.maximum(c_rates, 1e-6)))
        avg_c = float(np.mean(c_rates))
        avg_c_sq = float(np.mean(c_rates**2))

        temperature_k = float(state["temperature_k"] + self.temp_coeff * avg_c_sq * 0.01)
        soh_drop = self.soh_coeff * (1.0 + 0.8 * avg_c_sq) * (1.0 + max(temperature_k - 298.15, 0.0) * 0.02)
        resistance_growth = self.resistance_coeff * (1.0 + avg_c_sq)
        lli_growth = 0.02 * avg_c
        lam_ne_growth = 0.015 * avg_c
        lam_pe_growth = 0.012 * avg_c

        next_state = {
            "soh": max(0.0, float(state["soh"] - soh_drop * 100.0)),
            "resistance_ohm": min(1.0, float(state["resistance_ohm"] + resistance_growth)),
            "temperature_k": temperature_k,
            "throughput_ah": float(state["throughput_ah"] + 4.0),
            "lli_pct": min(100.0, float(state.get("lli_pct", 0.0) + lli_growth)),
            "lam_ne_pct": min(100.0, float(state.get("lam_ne_pct", 0.0) + lam_ne_growth)),
            "lam_pe_pct": min(100.0, float(state.get("lam_pe_pct", 0.0) + lam_pe_growth)),
            "soh_trend": -float(soh_drop * 100.0),
            "resistance_trend": float(resistance_growth),
            "uncertainty_score": float(np.mean(list(self.base_uncertainty.values()) or [0.0])),
        }

        plating_risk = float(np.clip(self.plating_coeff * avg_c_sq * max(1.0 - i_cut, 0.2), 0.0, 1.0))
        thermal_risk = float(np.clip((temperature_k - 313.15) / 20.0, 0.0, 1.0))

        uncertainty_scale = 1.0 + abs(float(context.get("soh", state["soh"]) - state["soh"])) * 0.01
        uncertainty = {
            "soh": float(self.base_uncertainty.get("soh", 0.2) * uncertainty_scale),
            "resistance_ohm": float(self.base_uncertainty.get("resistance_ohm", 1e-3) * uncertainty_scale),
            "temperature_k": float(self.base_uncertainty.get("temperature_k", 0.2) * uncertainty_scale),
            "throughput_ah": float(self.base_uncertainty.get("throughput_ah", 0.05) * uncertainty_scale),
            "lli_pct": float(self.base_uncertainty.get("lli_pct", 0.1) * uncertainty_scale),
            "lam_ne_pct": float(self.base_uncertainty.get("lam_ne_pct", 0.1) * uncertainty_scale),
            "lam_pe_pct": float(self.base_uncertainty.get("lam_pe_pct", 0.1) * uncertainty_scale),
            "soh_trend": float(self.base_uncertainty.get("soh_trend", 0.02) * uncertainty_scale),
            "resistance_trend": float(self.base_uncertainty.get("resistance_trend", 5e-5) * uncertainty_scale),
            "uncertainty_score": float(self.base_uncertainty.get("uncertainty_score", 0.01) * uncertainty_scale),
        }

        diagnostics = {
            "charging_time": charging_time,
            "avg_c_rate": avg_c,
            "i_cut_a": i_cut,
            "temperature_k": temperature_k,
            "voltage_proxy_v": min(4.25, 4.15 + 0.02 * float(np.max(c_rates))),
        }
        risks = {
            "life_damage": float(soh_drop * 100.0),
            "plating_risk": plating_risk,
            "thermal_risk": thermal_risk,
        }
        return TransitionOutput(next_state=next_state, diagnostics=diagnostics, risks=risks, uncertainty=uncertainty)
