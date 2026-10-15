"""Compatibility exports; Q-V diagnostics now live in sbi_0p1c_simulation."""

from calibration.sbi_0p1c_simulation import (_physical_qv, pareto_curve_start_indices,
                                             qv_pair_metrics, qv_residual_components,
                                             solid_inventory_limits)

__all__ = ("_physical_qv", "pareto_curve_start_indices", "qv_pair_metrics",
           "qv_residual_components", "solid_inventory_limits")
