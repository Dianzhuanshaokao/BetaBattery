"""Observation-level series resistance for the cell-1 pulse comparison.

The DFN with the fixed 11D anchor predicts a pulse resistance about 12.85 mOhm
below the real cell across RPT100-400, both preparation modes and all 17 SOC
points. The offset is nearly constant (p10-p90 11.5-13.9 mOhm), which identifies
it as a missing contact/tab series term rather than a 7D ageing parameter.

The term is applied only to absolute pulse resistance. It cancels exactly in the
target-minus-reference difference used by the 19D summary, so the identification
and the frozen training data are unchanged. This is a descriptive observation
correction, not a DFN parameter or a posterior dimension.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs/internal/joule_mj1_7d_series_resistance.json"


def load_series_resistance(path=None) -> dict:
    contract = json.loads(Path(path or _DEFAULT_PATH).read_text(encoding="utf-8"))
    value = contract.get("series_resistance_ohm")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
        raise ValueError("series resistance must be a finite non-negative number")
    if contract.get("scientific_acceptance") is not False:
        raise ValueError("series resistance is not a scientific acceptance claim")
    return contract


def apply_series_resistance(resistance_ohm, contract: Mapping | None = None) -> np.ndarray:
    """Add the registered series term to absolute pulse resistance."""
    value = float(load_series_resistance()["series_resistance_ohm"] if contract is None
                  else contract["series_resistance_ohm"])
    array = np.asarray(resistance_ohm, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("pulse resistance must be finite")
    if np.any(array < 0.0):
        raise ValueError("pulse resistance must be non-negative")
    return array + value


def difference_cancels(contract: Mapping | None = None) -> bool:
    """Check that a target-reference difference is invariant to the term."""
    target = np.asarray([0.03, 0.04], dtype=np.float64)
    reference = np.asarray([0.02, 0.025], dtype=np.float64)
    adjusted = apply_series_resistance(np.stack([target, reference]), contract)
    return bool(np.allclose(adjusted[0] - adjusted[1], target - reference, rtol=0.0, atol=1e-12))
