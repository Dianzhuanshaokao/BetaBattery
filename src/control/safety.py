from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ConstraintReport:
    time_violation: float
    temperature_violation: float
    voltage_violation: float
    plating_violation: float
    feasible: bool


class SafetyShield:
    """Safety Barrier Action Contraction Shield for AlphaLIB MSCC Charging Protocols.
    
    Adheres to AlphaLIB Engineering Specifications (AGENTS.md Section 2.6):
    1. Action space: 3-dimensional continuous rates a_t = [C1, C2, C3].
    2. Stage 1 (Time Deadline Alignment):
       Uses time sensitivity gradient nabla_C t_charge to adjust candidate rates towards
       [tau_ref - tau_epsilon, tau_ref + tau_epsilon].
    3. Stage 2 (Thermal & Plating Bisection Contraction):
       If temperature limit, plating limit, or voltage proxy limit is breached, uses bisection
       search over the convex combination between candidate action and safe baseline C_min.
    4. Fast execution latency: strictly < 5ms per projection.
    """

    def __init__(self, config: dict[str, Any]):
        if "soc_intervals" in config:
            self.soc_intervals = np.asarray(config["soc_intervals"], dtype=float)
        elif "c_rate_min" in config and len(config["c_rate_min"]) == 3:
            self.soc_intervals = np.array([0.4, 0.3, 0.3], dtype=float)
        else:
            self.soc_intervals = np.array([0.2, 0.2, 0.2, 0.2], dtype=float)
        dim = len(self.soc_intervals)
        c_min_cfg = config.get("c_rate_min", [0.1] * dim)
        c_max_cfg = config.get("c_rate_max", [2.0, 1.8, 1.5, 1.0] if dim == 4 else [2.0, 1.5, 1.0])
        c_min_arr = np.asarray(c_min_cfg, dtype=float).reshape(-1)
        if len(c_min_arr) < dim:
            c_min_arr = np.pad(c_min_arr, (0, dim - len(c_min_arr)), constant_values=c_min_arr[-1])
        c_max_arr = np.asarray(c_max_cfg, dtype=float).reshape(-1)
        if len(c_max_arr) < dim:
            c_max_arr = np.pad(c_max_arr, (0, dim - len(c_max_arr)), constant_values=c_max_arr[-1])
        self.c_rate_min = c_min_arr[:dim]
        self.c_rate_max = c_max_arr[:dim]
        self.i_cut_fixed_a = float(config.get("i_cut_fixed_a", 0.05))
        self.tau_ref = float(config["tau_ref_hours"])
        self.tau_epsilon = float(config["tau_epsilon_hours"])
        self.t_limit = float(config["temperature_limit_k"])
        self.v_limit = float(config["voltage_limit_v"])
        self.plating_limit = float(config["plating_risk_limit"])
        self.v_proxy_nominal = float(config.get("voltage_proxy_nominal_v", 4.2))

    def project_action(self, action: np.ndarray) -> np.ndarray:
        """Physical bounding box projection onto [C_min, C_max] with NaN defense."""
        dim = len(self.c_rate_min)
        act_arr = np.asarray(action, dtype=float).reshape(-1)
        if len(act_arr) < dim:
            padded = np.pad(act_arr, (0, dim - len(act_arr)), constant_values=act_arr[-1])
            projected = padded[:dim].copy()
        else:
            projected = act_arr[:dim].copy()
        projected = np.nan_to_num(projected, nan=float(np.mean(self.c_rate_min)))
        return np.clip(projected, self.c_rate_min, self.c_rate_max)

    def evaluate(self, diagnostics: dict[str, float], risks: dict[str, float]) -> ConstraintReport:
        """Evaluate 4-channel physical safety constraints with normalized cost scales."""
        charging_time_val = diagnostics.get("charging_time")
        if charging_time_val is None:
            charging_time_val = diagnostics.get("charging_time_hours", self.tau_ref)
        charging_time = float(charging_time_val)
        time_violation = max(0.0, abs(charging_time - self.tau_ref) - self.tau_epsilon)

        temperature_est = float(diagnostics.get("temperature_k", 0.0) or 0.0)
        raw_temp_viol = max(0.0, temperature_est - self.t_limit)
        temperature_violation = raw_temp_viol / 10.0  # 10K over-temperature corresponds to unit cost 1.0

        voltage_proxy = float(diagnostics.get("voltage_proxy_v", self.v_proxy_nominal))
        raw_volt_viol = max(0.0, voltage_proxy - self.v_limit)
        voltage_violation = raw_volt_viol / 0.05  # 50mV over-voltage corresponds to unit cost 1.0

        plating_violation = max(0.0, float(risks.get("plating_risk", 0.0)) - self.plating_limit)

        feasible = (
            time_violation <= 0.0
            and raw_temp_viol <= 0.0
            and raw_volt_viol <= 0.0
            and plating_violation <= 0.0
        )
        return ConstraintReport(
            time_violation=float(time_violation),
            temperature_violation=float(temperature_violation),
            voltage_violation=float(voltage_violation),
            plating_violation=float(plating_violation),
            feasible=bool(feasible),
        )

    def _align_time_deadline_gradient(
        self,
        candidate: np.ndarray,
        transition_model,
        state: dict[str, float],
        context: dict[str, float],
        max_iters: int = 4,
    ) -> np.ndarray:
        """Stage 1: Align candidate charging time with tau_ref using time sensitivity gradient."""
        c = self.project_action(candidate).copy()
        for _ in range(max_iters):
            outcome = transition_model.step(state=state, action=c, context=context)
            t_curr_val = outcome.diagnostics.get("charging_time")
            if t_curr_val is None:
                t_curr_val = outcome.diagnostics.get("charging_time_hours", self.tau_ref)
            t_curr = float(t_curr_val)
            error = t_curr - self.tau_ref

            if abs(error) <= self.tau_epsilon:
                break

            # Analytical gradient: dt / dC_i = -Delta_i / C_i^2
            intervals = getattr(transition_model, "soc_intervals", self.soc_intervals)
            if len(intervals) != len(c):
                intervals = self.soc_intervals if len(self.soc_intervals) == len(c) else np.full(len(c), 0.8 / len(c))
            grad = -intervals / np.maximum(c**2, 1e-6)
            norm_sq = float(np.sum(grad**2)) + 1e-8

            # Step direction: we want dt ~= -error. dt = grad . delta_c
            # delta_c = - (error / norm_sq) * grad
            step_alpha = 0.8
            delta_c = -(error / norm_sq) * grad * step_alpha
            c_next = np.clip(c + delta_c, self.c_rate_min, self.c_rate_max)

            if np.allclose(c, c_next, atol=1e-4):
                break
            c = c_next

        return c

    def _contract_safety_bisection(
        self,
        candidate: np.ndarray,
        transition_model,
        state: dict[str, float],
        context: dict[str, float],
        max_iters: int = 6,
    ) -> np.ndarray:
        """Stage 2: Contract high-risk actions to the thermal, voltage, and plating safe set via bisection."""
        init_outcome = transition_model.step(state=state, action=candidate, context=context)
        report = self.evaluate(init_outcome.diagnostics, init_outcome.risks)

        # If temperature, voltage, and plating are safe, no contraction needed
        if (
            report.temperature_violation <= 0.0
            and report.voltage_violation <= 0.0
            and report.plating_violation <= 0.0
        ):
            return candidate

        # Bisection search between safe lower bound (c_rate_min) and candidate
        safe_base = self.c_rate_min.copy()
        low = 0.0
        high = 1.0
        best_safe = safe_base.copy()

        for _ in range(max_iters):
            mid = (low + high) / 2.0
            test_c = (1.0 - mid) * safe_base + mid * candidate
            outcome = transition_model.step(state=state, action=test_c, context=context)
            r = self.evaluate(outcome.diagnostics, outcome.risks)

            if (
                r.temperature_violation <= 0.0
                and r.voltage_violation <= 0.0
                and r.plating_violation <= 0.0
            ):
                # Midpoint is safe: record and try larger currents
                best_safe = test_c.copy()
                low = mid
            else:
                # Midpoint violates safety: contract search space downwards
                high = mid

        return best_safe

    def enforce(
        self,
        action: np.ndarray,
        transition_model,
        state: dict[str, float],
        context: dict[str, float],
    ) -> tuple[np.ndarray, ConstraintReport]:
        """Execute the two-stage action contraction projection:
        Stage 0: Box projection onto [C_min, C_max]
        Stage 1: Time deadline gradient alignment
        Stage 2: Thermal, voltage, and plating bisection contraction
        """
        # Stage 0: Box clipping
        candidate = self.project_action(action)

        # Stage 1: Time gradient alignment
        candidate = self._align_time_deadline_gradient(candidate, transition_model, state, context)

        # Stage 2: Safety bisection contraction
        safe_action = self._contract_safety_bisection(candidate, transition_model, state, context)

        # Final evaluation
        final_outcome = transition_model.step(state=state, action=safe_action, context=context)
        report = self.evaluate(final_outcome.diagnostics, final_outcome.risks)
        return safe_action, report
