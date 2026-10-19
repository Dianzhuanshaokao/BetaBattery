"""Explicit near-zero numerical projection for a saved MJ1 plating state.

This is a diagnostic continuation option, not a degradation mechanism. The
original Solution and its SHA remain unchanged on disk; callers must record
the projected lithium amount and cannot claim an unprojected physical solve.
"""

from __future__ import annotations

import math

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA, L_N


_PLATED = "Negative lithium plating concentration [mol.m-3]"
_DEAD = "Negative dead lithium concentration [mol.m-3]"


def _state_slice(model, variable_name: str):
    matches = [(variable, slices) for variable, slices in model.y_slices.items()
               if getattr(variable, "name", None) == variable_name]
    if len(matches) != 1 or len(matches[0][1]) != 1:
        raise ValueError(f"expected one discretised state slice for {variable_name}")
    variable, slices = matches[0]
    scale = float(variable.scale.evaluate())
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid state scale for {variable_name}")
    return slices[0], scale


def project_near_zero_plated_lithium(
    solution,
    *,
    maximum_undershoot_mol_m3: float,
    maximum_added_lithium_mol: float,
) -> dict:
    """Project only the final negative plated-Li nodes after bounding history.

    The supplied Solution is a trusted, SHA-checked local copy. This function
    mutates that in-memory copy's last state and event state. It rejects a
    history with a more negative node than the explicit numerical bound, or a
    projection that would add more lithium than the explicit amount bound.
    """
    import pybamm

    if not isinstance(solution, pybamm.Solution) or not solution.cycles:
        raise TypeError("a completed, trusted PyBaMM experiment Solution is required")
    if (
        not math.isfinite(maximum_undershoot_mol_m3)
        or maximum_undershoot_mol_m3 <= 0
        or not math.isfinite(maximum_added_lithium_mol)
        or maximum_added_lithium_mol <= 0
    ):
        raise ValueError("numerical concentration and lithium bounds must be positive and finite")
    cycle = solution.cycles[-1]
    local_min = math.inf
    dead_min = math.inf
    for model, state in zip(cycle.all_models, cycle.all_ys, strict=True):
        plated_slice, plated_scale = _state_slice(model, _PLATED)
        dead_slice, dead_scale = _state_slice(model, _DEAD)
        plated = np.asarray(state, dtype=float)[plated_slice, :] * plated_scale
        dead = np.asarray(state, dtype=float)[dead_slice, :] * dead_scale
        if not np.isfinite(plated).all() or not np.isfinite(dead).all():
            raise ValueError("nonfinite plated or dead lithium state")
        local_min = min(local_min, float(plated.min()))
        dead_min = min(dead_min, float(dead.min()))
    if dead_min < -1e-12:
        raise ValueError("dead lithium is negative; plated-only projection is invalid")
    if not -maximum_undershoot_mol_m3 <= local_min < 0:
        raise ValueError(
            f"plated-lithium history min {local_min:g} lies outside explicit near-zero bound"
        )

    last_model = solution.all_models[-1]
    plated_slice, scale = _state_slice(last_model, _PLATED)
    final_state = solution.all_ys[-1]
    if not isinstance(final_state, np.ndarray) or final_state.ndim != 2:
        raise ValueError("last PyBaMM state must be a mutable two-dimensional ndarray")
    raw = np.asarray(final_state[plated_slice, -1], dtype=float).copy()
    physical = raw * scale
    corrected = np.maximum(physical, 0.0)
    nodes = physical.size
    if nodes < 1:
        raise ValueError("negative electrode plating state has no spatial nodes")
    # The registered pilot uses uniform x_n finite volumes over fixed MJ1 area.
    added_mol = float(np.sum(corrected - physical) * AREA * L_N / nodes)
    if added_mol > maximum_added_lithium_mol:
        raise ValueError("near-zero projection exceeds the explicit lithium-amount bound")
    final_state[plated_slice, -1] = corrected / scale
    if solution.y_event is not None and np.asarray(solution.y_event).shape[0] == final_state.shape[0]:
        solution.y_event[plated_slice, -1] = corrected / scale
    if "last_state" in solution.__dict__:
        del solution.__dict__["last_state"]
    solution._y = None
    return {
        "kind": "explicit_boundary_numerical_projection",
        "original_local_min_mol_m3": local_min,
        "original_final_nodes_mol_m3": physical.tolist(),
        "projected_final_nodes_mol_m3": corrected.tolist(),
        "maximum_allowed_undershoot_mol_m3": maximum_undershoot_mol_m3,
        "added_lithium_mol": added_mol,
        "maximum_allowed_added_lithium_mol": maximum_added_lithium_mol,
        "electrode_volume_m3": AREA * L_N,
        "uniform_negative_electrode_nodes": nodes,
        "source_artifact_modified": False,
        "projected_copy_last_state_modified": True,
        "projected_solution_is_scientific_truth": False,
    }
