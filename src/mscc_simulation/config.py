"""Shared Joule P2D runtime configuration loader."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


DEFAULT_P2D_SIMULATION_CONFIG = Path("configs/mscc_simulation.json")
DEFAULT_MSCC_SIMULATION_CONFIG = DEFAULT_P2D_SIMULATION_CONFIG
LEGACY_SEVEN_D_SIMULATION_CONFIG = Path("configs/joule_mj1_7d_simulation.json")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_path(path_value: str | Path, *, root: Path) -> Path:
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (root / candidate).resolve()


def load_p2d_runtime_config(
    simulation_config_path: str | Path | None = None,
    *,
    root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]:
    """Load shared or legacy Joule P2D config into normalized ``(sim_cfg, base_cfg, domain_cfg, path)``.

    Supports:
    - unified runtime contract ``configs/mscc_simulation.json``
    - legacy nested ``configs/joule_mj1_7d_simulation.json`` (including mock unit-test payloads
      with ``fixed_condition_source.base_pilot_config`` and ``source_contracts.accessible_domain_contract``).
    """
    project_root = (
        Path(root).expanduser().resolve()
        if root is not None
        else Path(__file__).resolve().parents[2]
    )
    if simulation_config_path is None:
        unified = (project_root / DEFAULT_P2D_SIMULATION_CONFIG).resolve()
        legacy = (project_root / LEGACY_SEVEN_D_SIMULATION_CONFIG).resolve()
        resolved = unified if unified.is_file() else legacy
    else:
        resolved = _resolve_path(simulation_config_path, root=project_root)

    if not resolved.is_file():
        raise FileNotFoundError(f"Joule P2D simulation config not found: {resolved}")

    sim_cfg = _load_json(resolved)

    # New unified schema keeps mechanistic_state/reservoir_state and wetted_domain directly inside sim_cfg.
    if "mechanistic_state" in sim_cfg and "reservoir_state" in sim_cfg:
        base_cfg: dict[str, Any] = {
            "mechanistic_state": dict(sim_cfg["mechanistic_state"]),
            "reservoir_state": dict(sim_cfg["reservoir_state"]),
            "plating_state_scale_mol_m3": float(
                sim_cfg["mechanistic_state"].get("plating_state_scale_mol_m3", 1e-05)
            ),
            "solver": dict(sim_cfg.get("solver", {})),
            "protocol": dict(sim_cfg.get("protocol", {})),
            "source_contracts": dict(sim_cfg.get("source_contracts", {})),
        }
    else:
        base_rel = sim_cfg["fixed_condition_source"]["base_pilot_config"]
        base_cfg = _load_json(_resolve_path(base_rel, root=project_root))

    if isinstance(sim_cfg.get("wetted_domain"), Mapping):
        domain_cfg = dict(sim_cfg["wetted_domain"])
    else:
        domain_rel = sim_cfg["source_contracts"]["accessible_domain_contract"]
        domain_cfg = _load_json(_resolve_path(domain_rel, root=project_root))

    return sim_cfg, base_cfg, domain_cfg, resolved


def load_mscc_runtime_config(
    simulation_config_path: str | Path | None = None,
    *,
    root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]:
    """Compatibility entry for existing MSCC callers of the shared P2D loader."""
    return load_p2d_runtime_config(simulation_config_path, root=root)
