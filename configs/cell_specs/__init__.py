"""Base Cell Parameter Specifications for PyBaMM Models.

There is no dispatch layer: every consumer imports the module it needs directly
(``from configs.cell_specs.lg_mj1_spec import ...`` or ``from configs.cell_specs
import lg_mj1_spec``). This package's imports are therefore not the only entry
point, and the re-exports below are not imported by anything -- grep for the
symbol, not for the module, before treating one as dead.

The SBI_0.1C stack is parameterised by ``lg_mj1_spec`` alone (see AGENTS.md
section 3.1 and root AGENTS.md section 1).
"""

from .lg_mj1_spec import (
    anode_ocp_mj1,
    cathode_ocp_mj1,
    get_base_params_mj1,
    PARAMS_LOG as PARAMS_LOG_MJ1,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_MJ1,
)
# No consumer inside this repository imports a symbol from lg_hg2_spec. The
# module is kept because the project owner named it as a live cell; nothing
# in src/ or tests/ was found to read it (checked 2026-10-13).
from .lg_hg2_spec import (
    anode_ocp_hg2,
    cathode_ocp_hg2,
    get_base_params_hg2,
    PARAMS_LOG as PARAMS_LOG_HG2,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_HG2,
)

__all__ = [
    "anode_ocp_mj1",
    "cathode_ocp_mj1",
    "get_base_params_mj1",
    "PARAMS_LOG_MJ1",
    "PARAMS_LOG_FLAG_MJ1",
    "anode_ocp_hg2",
    "cathode_ocp_hg2",
    "get_base_params_hg2",
    "PARAMS_LOG_HG2",
    "PARAMS_LOG_FLAG_HG2",
]
