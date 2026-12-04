"""MSCC components and protocol-neutral P2D endpoint utilities.

Exports stay lazy so importing the shared CCCV engine does not load the MSCC
runner, action protocol, or engine.
"""

from __future__ import annotations

from importlib import import_module


_EXPORT_MODULES = {
    "DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE": "arbitrary_rpt_runner",
    "DEFAULT_SIMULATION_CONFIG": "arbitrary_rpt_runner",
    "DEFAULT_SNAPSHOT_11D_MODEL_RELATIVE": "arbitrary_rpt_runner",
    "expand_action_schedule": "arbitrary_rpt_runner",
    "expand_action_schedule_with_meta": "arbitrary_rpt_runner",
    "load_observation_qv": "arbitrary_rpt_runner",
    "resolve_endpoint_checkpoint_path": "arbitrary_rpt_runner",
    "run_adjacent_rpt_mscc": "arbitrary_rpt_runner",
    "run_mscc_from_rpt": "arbitrary_rpt_runner",
    "validate_adjacent_rpt_pair": "arbitrary_rpt_runner",
    "validate_rpt_interval": "arbitrary_rpt_runner",
    "load_mscc_runtime_config": "config",
    "JouleMj1MSCCEngine": "mscc_engine",
    "SOC_CAPACITY_AH": "mscc_engine",
    "DEFAULT_MSCC_ACTION": "mscc_protocol",
    "MDH_TO_MSCC_ACTIONS": "mscc_protocol",
    "MSCC_ACTION_BOUNDS": "mscc_protocol",
    "expand_mscc_schedule": "mscc_protocol",
    "mdh_to_mscc_action": "mscc_protocol",
    "resolve_mscc_action": "mscc_protocol",
    "validate_mscc_action": "mscc_protocol",
}

__all__ = sorted(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    return getattr(module, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
