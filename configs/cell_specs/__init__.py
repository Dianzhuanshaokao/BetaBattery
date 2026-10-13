"""Base Cell Parameter Specifications for PyBaMM Models.

There is no dispatch layer: every consumer imports the module it needs directly
(``from configs.cell_specs.lg_mj1_spec import ...`` or ``from configs.cell_specs
import lg_mj1_spec``). This package's re-exports are therefore not the only entry
point -- grep for the symbol, not for the module, before treating one as dead.

``lg_mj1_spec`` is the single isomorphous parameterisation of the mainline: the
SBI_0.1C stack and everything downstream of it is bound to it (root AGENTS.md
sections 1 and 3.1). The Oxford Kokam and LG HG2 specs were removed on
2026-10-13; neither had a consumer anywhere in this repository.
"""

from .lg_mj1_spec import (
    anode_ocp_mj1,
    cathode_ocp_mj1,
    get_base_params_mj1,
    PARAMS_LOG as PARAMS_LOG_MJ1,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_MJ1,
)

__all__ = [
    "anode_ocp_mj1",
    "cathode_ocp_mj1",
    "get_base_params_mj1",
    "PARAMS_LOG_MJ1",
    "PARAMS_LOG_FLAG_MJ1",
]
