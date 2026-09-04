from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConstraintReport:
    time_violation: float
    temperature_violation: float
    voltage_violation: float
    plating_violation: float
    feasible: bool


class SafetyShield:
    def __init__(self, config: dict):
        self.c_rate_min = np.asarray(config["c_rate_min"], dtype=float)
        self.c_rate_max = np.asarray(config["c_rate_max"], dtype=float)
        self.i_cut_bounds = np.asarray(config["i_cut_bounds"], dtype=float)
        self.tau_ref = float(config["tau_ref_hours"])
        self.tau_epsilon = float(config["tau_epsilon_hours"])
        self.t_limit = float(config["temperature_limit_k"])
        self.v_limit = float(config["voltage_limit_v"])
        self.plating_limit = float(config["plating_risk_limit"])
        self.v_proxy_nominal = float(config.get("voltage_proxy_nominal_v", 4.2))

    def project_action(self, action: np.ndarray) -> np.ndarray:
        projected = np.asarray(action, dtype=float).copy()
        projected[:3] = np.clip(projected[:3], self.c_rate_min, self.c_rate_max)
        projected[3] = float(np.clip(projected[3], self.i_cut_bounds[0], self.i_cut_bounds[1]))
        return projected

    def enforce(self, action: np.ndarray, transition_model, state: dict[str, float], context: dict[str, float]) -> tuple[np.ndarray, ConstraintReport]:
        candidate = self.project_action(action)

        for _ in range(12):
            outcome = transition_model.step(state=state, action=candidate, context=context)
            report = self.evaluate(outcome.diagnostics, outcome.risks)
            if report.feasible:
                return candidate, report

            candidate[:3] = np.maximum(self.c_rate_min, candidate[:3] * 0.92)
            candidate[3] = float(min(self.i_cut_bounds[1], candidate[3] + 0.02))

        final_outcome = transition_model.step(state=state, action=candidate, context=context)
        return candidate, self.evaluate(final_outcome.diagnostics, final_outcome.risks)

    def evaluate(self, diagnostics: dict[str, float], risks: dict[str, float]) -> ConstraintReport:
        charging_time = float(diagnostics.get("charging_time", self.tau_ref))
        time_violation = max(0.0, abs(charging_time - self.tau_ref) - self.tau_epsilon)

        temperature_est = float(diagnostics.get("temperature_k", 0.0) or 0.0)
        temperature_violation = max(0.0, temperature_est - self.t_limit)

        voltage_proxy = float(diagnostics.get("voltage_proxy_v", self.v_proxy_nominal))
        voltage_violation = max(0.0, voltage_proxy - self.v_limit)

        plating_violation = max(0.0, float(risks.get("plating_risk", 0.0)) - self.plating_limit)

        feasible = (time_violation <= 0.0 and temperature_violation <= 0.0 and voltage_violation <= 0.0 and plating_violation <= 0.0)
        return ConstraintReport(
            time_violation=float(time_violation),
            temperature_violation=float(temperature_violation),
            voltage_violation=float(voltage_violation),
            plating_violation=float(plating_violation),
            feasible=bool(feasible),
        )
