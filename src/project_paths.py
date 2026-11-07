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


_ALIASES = {
    "mj1_li2025_7d_informative_prior.json": "configs/internal/joule_mj1_7d_prior_margins.json",
    "joule_mj1_7d_observation.json": "configs/internal/joule_mj1_7d_observation.json",
    "joule_mj1_7d_series_resistance.json": "configs/internal/joule_mj1_7d_series_resistance.json",
    "joule_mj1_7d_training.json": "configs/joule_mj1_7d_posterior.json",
    "joule_mj1_7d_identification.json": "configs/internal/joule_mj1_7d_identification.json",
    "joule_mj1_7d_candidate_campaign.json": "configs/internal/joule_mj1_7d_candidate_campaign.json",
    "joule_mj1_7d_calibration_flow.json": "configs/internal/joule_mj1_7d_calibration_flow.json",
    "joule_mj1_7d_plating_scale_0p00001.json": "configs/internal/joule_mj1_7d_plating_scale_0p00001.json",
    "joule_mj1_7d_wetted_domain_pilot.json": "configs/internal/joule_mj1_7d_wetted_domain_pilot.json",
    "joule_mj1_rpt_protocol.json": "configs/internal/joule_mj1_rpt_protocol.json",
    "joule_mj1_7d_rpt_derivative_context.json": "configs/internal/joule_mj1_7d_rpt_derivative_context.json",
    "sbi_0p1c_physical_prior.json": "configs/sbi_0p1c_prior.json",
    "sbi_0p1c_training.json": "configs/sbi_0p1c_posterior.json",
    "sbi_0p1c.json": "configs/internal/sbi_0p1c.json",
    "sbi_0p1c_real_split.json": "configs/internal/sbi_0p1c_real_split.json",
    "sbi_0p1c_real_identification.json": "configs/internal/sbi_0p1c_real_identification.json",
    "sbi_0p1c_physical_pilot.json": "configs/internal/sbi_0p1c_physical_pilot.json",
    "sbi_0p1c_pilot.json": "configs/internal/sbi_0p1c_pilot.json",
}


def resolve_config_path(path):
    """Resolve a historical config name to its internal block when needed."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    replacement = _ALIASES.get(candidate.name)
    if replacement is not None:
        resolved = PROJECT_ROOT / replacement
        if resolved.is_file():
            return resolved
    return candidate
