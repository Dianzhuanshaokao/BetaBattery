"""Base Cell Parameter Specifications for PyBaMM Models."""

from .lg_mj1_spec import (
    anode_ocp_mj1,
    cathode_ocp_mj1,
    get_base_params_mj1,
    PARAMS_LOG as PARAMS_LOG_MJ1,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_MJ1,
)
from .lg_hg2_spec import (
    anode_ocp_hg2,
    cathode_ocp_hg2,
    get_base_params_hg2,
    PARAMS_LOG as PARAMS_LOG_HG2,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_HG2,
)
from .oxford_kokam_spec import (
    anode_ocp_kokam,
    cathode_ocp_kokam,
    get_base_params_oxford_kokam,
    PARAMS_LOG as PARAMS_LOG_KOKAM,
    PARAMS_LOG_FLAG as PARAMS_LOG_FLAG_KOKAM,
    CAPA_NOM as CAPA_NOM_KOKAM,
    V_CUT_LB as V_CUT_LB_KOKAM,
    V_CUT_UB as V_CUT_UB_KOKAM,
    I_CUT_FIXED_A as I_CUT_FIXED_A_KOKAM,
    EFFECTIVE_ELECTRODE_WIDTH_M as EFFECTIVE_ELECTRODE_WIDTH_M_KOKAM,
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
    "anode_ocp_kokam",
    "cathode_ocp_kokam",
    "get_base_params_oxford_kokam",
    "PARAMS_LOG_KOKAM",
    "PARAMS_LOG_FLAG_KOKAM",
    "CAPA_NOM_KOKAM",
    "V_CUT_LB_KOKAM",
    "V_CUT_UB_KOKAM",
    "I_CUT_FIXED_A_KOKAM",
    "EFFECTIVE_ELECTRODE_WIDTH_M_KOKAM",
]
