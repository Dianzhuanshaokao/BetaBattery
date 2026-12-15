"""Extract causal mechanical-LAM damage drivers from twin continuous-history states.

Reads per-cycle twin state metadata written by Issue #39 continuous runners and
constructs a nonnegative, monotone mechanical LAM increment history suitable for
offline Weibull local-disconnection screening.  This module performs no model
solves and makes no formal calibration or prediction claim from synthetic or
historical mechanism trajectories.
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


def _metadata_files(state_dir: Path) -> list[tuple[int, Path]]:
    entries = []
    for path in Path(state_dir).glob("cycle_*.json"):
        if path.name.endswith(".history.json"):
            continue
        match = _CYCLE_FILE.match(path.name)
        if match:
            entries.append((int(match.group(1)), path))
    entries.sort(key=lambda item: item[0])
    return entries


def extract_mechanical_lam_history(
    state_dir: Path,
    *,
    cell_id: int,
    initial_lam_mol: float,
    start_cycle: int,
    reference_scale: float = 1.0,
) -> tuple[DamageHistory, dict[str, Any]]:
    """Extract cumulative mechanical-LAM increments from per-cycle state metadata."""

    state_dir = Path(state_dir)
    initial = float(initial_lam_mol)
    if not math.isfinite(initial) or initial < 0.0:
        raise WeibullModelError("initial_lam_mol must be finite and nonnegative")
    if not math.isfinite(float(reference_scale)) or float(reference_scale) <= 0.0:
        raise WeibullModelError("reference_scale must be positive finite")
    files = _metadata_files(state_dir)
    if not files:
        raise WeibullModelError(f"no cycle state metadata found in {state_dir}")
    cycles: list[int] = []
    deltas: list[float] = []
    cumulative_lam: list[float] = []
    previous_total: float | None = None
    arm_names: set[str] = set()
    for index, (cycle, path) in enumerate(files):
        if index == 0 and int(cycle) <= int(start_cycle):
            raise WeibullModelError(
                f"first state cycle {cycle} must be after start_cycle {start_cycle}"
            )
        meta = json.loads(path.read_text(encoding="utf-8"))
        branch_lam = meta.get("branch_lam_mol")
        if not isinstance(branch_lam, Sequence) or isinstance(branch_lam, (str, bytes)) or not branch_lam:
            raise WeibullModelError(f"state metadata lacks branch_lam_mol: {path}")
        values = [float(value) for value in branch_lam]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise WeibullModelError(f"nonfinite or negative branch_lam_mol in {path}")
        total = float(sum(values))
        arm_meta = meta.get("arm")
        if isinstance(arm_meta, Mapping) and isinstance(arm_meta.get("name"), str):
            arm_names.add(arm_meta["name"])
        cumulative = total - initial
        if cumulative < -1e-15:
            raise WeibullModelError(
                f"cumulative mechanical LAM {total} below checkpoint baseline {initial} at cycle {cycle}"
            )
        if previous_total is None:
            delta = cumulative
        else:
            delta = total - previous_total
            if delta < -1e-15:
                raise WeibullModelError(
                    f"mechanical LAM decreased between cycles at cycle {cycle}: delta={delta}"
                )
        deltas.append(float(max(delta, 0.0)))
        cycles.append(int(cycle))
        cumulative_lam.append(float(max(cumulative, 0.0)))
        previous_total = total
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
        "state_dir": str(state_dir),
        "arm": next(iter(arm_names)) if len(arm_names) == 1 else None,
        "n_snapshots": len(cycles),
        "first_cycle": cycles[0],
        "last_cycle": cycles[-1],
        "initial_lam_mol": initial,
        "final_cumulative_lam_mol": float(cumulative_lam[-1]),
        "sum_increment_mol": float(sum(deltas)),
        "min_increment_mol": float(min(deltas)),
        "max_increment_mol": float(max(deltas)),
    }


def damage_quantile_cycles(
    history: DamageHistory,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 0.9),
) -> dict[str, float | None]:
    """Return first cycles at which cumulative driver reaches fraction of final total.

    Purely descriptive and causal; no future increment beyond the crossing cycle
    is used and no model parameter is fitted.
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
