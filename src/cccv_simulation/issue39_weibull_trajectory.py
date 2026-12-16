"""Extract causal fixed-reference mechanical LAM exposure drivers from twin states.

The native PyBaMM stress-driven LAM channel is linear in the branch rate
parameter ``k_b`` at the fixed 298.15 K context:
``deps_solid_dt = -beta_LAM * ((stress_tensile / stress_critical)^m_LAM)``
(PyBaMM ``loss_active_material.py``), so per cycle the branch Li-loss increment
is ``Delta_lam_b = k_b * E_b`` where ``E_b`` is the accumulated mechanical
stress exposure of that branch trajectory.  Variable-k damage (raw Delta_lam)
therefore is NOT a common fixed-k driver.  This module converts each cycle's
branch increment to the fixed-reference exposure ``Delta_E = sum_b Delta_lam_b /
k_b`` (units mol.s), preserving branch accessible-area/wetting factors already
embedded in ``branch_lam_mol`` without multiplying by weights a second time.
It performs no model solves and makes no formal calibration or prediction claim
from synthetic or historical mechanism trajectories.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.issue39_weibull import DamageHistory, WeibullModelError


_CYCLE_FILE = re.compile(r"^cycle_(\d+)\.json$")

DRIVER_DEFINITION = {
    "name": "fixed_reference_mechanical_lam_stress_exposure",
    "raw_branch_quantity": "branch_lam_mol increment (mol Li loss due to negative mechanical LAM; includes branch accessible area/wetting fraction)",
    "conversion": "Delta_E = sum_branch (Delta branch_lam_mol_b / k_b); k_b = Negative electrode LAM constant proportional term [s-1]",
    "units": "mol.s per unit LAM rate coefficient (k-normalized Li-loss exposure)",
    "linearity_basis": "PyBaMM stress-driven LAM deps_solid_dt = -beta_LAM(T) * ((stress_tensile/stress_critical)^m_LAM); isothermal 298.15 K and branch-constant k_b make the integrated branch Li-loss linear in k_b",
    "area_wetting_handling": "branch model A_cc = accessible_fraction * physical area is already inside branch_lam_mol; branch increments are summed once without extra weight/fraction multiplication",
    "reference_scale": "1.0 fixed unit (no per-cell lifetime-maximum or future normalization)",
}


def _metadata_files(state_dir: Path | Sequence[Path]) -> list[tuple[int, Path]]:
    dirs = [Path(state_dir)] if isinstance(state_dir, (str, Path)) else [Path(item) for item in state_dir]
    entries: list[tuple[int, Path]] = []
    seen_cycles: set[int] = set()
    for directory in dirs:
        for path in directory.glob("cycle_*.json"):
            if path.name.endswith(".history.json"):
                continue
            match = _CYCLE_FILE.match(path.name)
            if match:
                cycle = int(match.group(1))
                if cycle in seen_cycles:
                    raise WeibullModelError(f"duplicate cycle {cycle} across state directories")
                seen_cycles.add(cycle)
                entries.append((cycle, path))
    entries.sort(key=lambda item: item[0])
    return entries


def extract_mechanical_lam_history(
    state_dir: Path | Sequence[Path],
    *,
    cell_id: int,
    initial_lam_mol: float,
    start_cycle: int,
    reference_scale: float = 1.0,
) -> tuple[DamageHistory, dict[str, Any]]:
    """Extract fixed-k mechanical LAM exposure increments from per-cycle states.

    ``initial_lam_mol`` is the checkpoint's total mechanical LAM increment; the
    per-branch baseline is ``weight_b * initial_lam_mol`` (sum weights = 1).
    Returns a ``DamageHistory`` of k-normalized exposure increments (mol.s) and
    extraction metadata including raw actual-parameter LAM loss for audit.
    """

    if isinstance(state_dir, (str, Path)):
        state_dir_display = str(Path(state_dir))
    else:
        state_dir_display = [str(Path(item)) for item in state_dir]
    initial = float(initial_lam_mol)
    if not math.isfinite(initial) or initial < 0.0:
        raise WeibullModelError("initial_lam_mol must be finite and nonnegative")
    if not math.isfinite(float(reference_scale)) or float(reference_scale) <= 0.0:
        raise WeibullModelError("reference_scale must be positive finite")
    files = _metadata_files(state_dir)
    if not files:
        raise WeibullModelError(f"no cycle state metadata found in {state_dir_display}")
    cycles: list[int] = []
    deltas: list[float] = []
    raw_deltas: list[float] = []
    cumulative_exposure: list[float] = []
    previous_raw_cumulative: np.ndarray | None = None
    arm_names: set[str] = set()
    weights_ref: list[float] | None = None
    lam_rates_ref: list[float] | None = None
    fraction_sums: list[float] = []
    for index, (cycle, path) in enumerate(files):
        if index == 0 and int(cycle) <= int(start_cycle):
            raise WeibullModelError(
                f"first state cycle {cycle} must be after start_cycle {start_cycle}"
            )
        meta = json.loads(path.read_text(encoding="utf-8"))
        branch_lam = meta.get("branch_lam_mol")
        if not isinstance(branch_lam, Sequence) or isinstance(branch_lam, (str, bytes)) or not branch_lam:
            raise WeibullModelError(f"state metadata lacks branch_lam_mol: {path}")
        values = np.asarray([float(value) for value in branch_lam], dtype=float)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise WeibullModelError(f"nonfinite or negative branch_lam_mol in {path}")
        arm_meta = meta.get("arm")
        if not isinstance(arm_meta, Mapping) or not isinstance(arm_meta.get("name"), str):
            raise WeibullModelError(f"state metadata lacks arm identity: {path}")
        arm_name = str(arm_meta["name"])
        arm_names.add(arm_name)
        weights = arm_meta.get("weights")
        lam_rates = arm_meta.get("lam_values_mol_per_s")
        if not isinstance(weights, Sequence) or not isinstance(lam_rates, Sequence):
            raise WeibullModelError(f"state metadata arm lacks weights/lam_values_mol_per_s: {path}")
        weights_arr = np.asarray([float(v) for v in weights], dtype=float)
        rates_arr = np.asarray([float(v) for v in lam_rates], dtype=float)
        if weights_arr.shape != values.shape or rates_arr.shape != values.shape:
            raise WeibullModelError(f"branch weights/lam rates length mismatch in {path}")
        if (
            any(not math.isfinite(v) or v <= 0.0 for v in weights_arr)
            or abs(float(weights_arr.sum()) - 1.0) > 1e-12
            or any(not math.isfinite(v) or v <= 0.0 for v in rates_arr)
        ):
            raise WeibullModelError(f"invalid branch weights or lam rates in {path}")
        if weights_ref is None:
            weights_ref = weights_arr.tolist()
            lam_rates_ref = rates_arr.tolist()
        elif not (
            np.allclose(weights_arr, np.asarray(weights_ref), rtol=1e-12, atol=1e-15)
            and np.allclose(rates_arr, np.asarray(lam_rates_ref), rtol=1e-12, atol=1e-15)
        ):
            raise WeibullModelError(f"branch weights/lam rates changed across snapshots: {path}")
        base_branch = weights_arr * initial
        raw_cumulative = values - base_branch
        if np.any(raw_cumulative < -1e-15):
            raise WeibullModelError(
                f"cumulative branch mechanical LAM below checkpoint baseline at cycle {cycle}"
            )
        raw_cumulative = np.maximum(raw_cumulative, 0.0)
        if previous_raw_cumulative is None:
            delta_branch = raw_cumulative
        else:
            delta_branch = raw_cumulative - previous_raw_cumulative
            if np.any(delta_branch < -1e-15):
                raise WeibullModelError(
                    f"mechanical LAM decreased between cycles at cycle {cycle}: delta={delta_branch.tolist()}"
                )
            delta_branch = np.maximum(delta_branch, 0.0)
        exposure_delta = float(np.sum(delta_branch / rates_arr))
        raw_delta = float(np.sum(delta_branch))
        deltas.append(exposure_delta)
        raw_deltas.append(raw_delta)
        cycles.append(int(cycle))
        cumulative_exposure.append(float(sum(deltas)))
        previous_raw_cumulative = raw_cumulative
        fractions = meta.get("current_fractions")
        if isinstance(fractions, Sequence) and not isinstance(fractions, (str, bytes)):
            fraction_sums.append(float(sum(float(v) for v in fractions)))
    if len(arm_names) > 1:
        raise WeibullModelError(f"state directory mixes arms: {sorted(arm_names)}")
    history = DamageHistory(
        cell_id=int(cell_id),
        start_cycle=int(start_cycle),
        end_cycles=tuple(cycles),
        delta_damage=tuple(deltas),
        reference_scale=float(reference_scale),
    )
    return history, {
        "state_dir": state_dir_display,
        "arm": next(iter(arm_names)),
        "n_snapshots": len(cycles),
        "first_cycle": cycles[0],
        "last_cycle": cycles[-1],
        "initial_lam_mol": initial,
        "branch_weights": weights_ref,
        "branch_lam_rates_mol_per_s": lam_rates_ref,
        "driver_definition": dict(DRIVER_DEFINITION),
        "fixed_reference_exposure_sum_mol_s": float(sum(deltas)),
        "raw_actual_lam_loss_sum_mol": float(sum(raw_deltas)),
        "raw_actual_lam_loss_final_mol": float(raw_deltas and sum(raw_deltas)),
        "min_exposure_increment_mol_s": float(min(deltas)),
        "max_exposure_increment_mol_s": float(max(deltas)),
        "min_raw_lam_increment_mol": float(min(raw_deltas)),
        "max_raw_lam_increment_mol": float(max(raw_deltas)),
        "accessible_fraction_sum_first_last": (
            [fraction_sums[0], fraction_sums[-1]] if fraction_sums else None
        ),
        "weights_not_reapplied_to_area": True,
    }


def damage_quantile_cycles(
    history: DamageHistory,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 0.9),
) -> dict[str, float | None]:
    """Return first cycles when cumulative driver reaches fraction of final total.

    Purely descriptive and causal: only increments up to the crossing cycle are
    used; no model parameter, observed knee or future endpoint is fitted.
    """

    cycles, damage = history.cumulative_damage()
    final = float(damage[-1])
    result: dict[str, float | None] = {}
    for fraction in fractions:
        f = float(fraction)
        if not math.isfinite(f) or not 0.0 < f <= 1.0:
            raise WeibullModelError("quantile fractions must lie in (0, 1]")
        if final <= 0.0:
            result[f"{f:g}"] = None
            continue
        target = f * final
        index = int(np.searchsorted(damage, target, side="left"))
        result[f"{f:g}"] = float(cycles[index]) if 0 < index < cycles.size else float(history.start_cycle)
    return result
