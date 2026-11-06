"""Project-relative input/output roots with explicit environment overrides."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve(value, env_name: str, default: Path) -> Path:
    raw = value if value is not None else (os.environ.get(env_name) or default)
    return Path(raw).expanduser().resolve()


def data_root(value=None) -> Path:
    return _resolve(value, "BETABATTERY_DATA_DIR", PROJECT_ROOT / "data")


def results_root(value=None) -> Path:
    return _resolve(value, "BETABATTERY_RESULTS_DIR", PROJECT_ROOT / "results")


def lab_root(value=None) -> Path | None:
    raw = value if value is not None else os.environ.get("BETABATTERY_LAB_SIMULATION_ROOT")
    return Path(raw).expanduser().resolve() if raw else None
