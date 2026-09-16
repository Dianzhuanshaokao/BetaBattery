"""Kokam SLPB533459H4 (Oxford Kokam) Base Cell Parameter Specification.

Chemistry: LiCoO2 (LCO) positive electrode / Graphite (MCMB 2528) negative electrode (Marquis2019 / Dualfoil1998 OCP).
Nominal capacity: 0.740 Ah, cut-off voltage: 2.7 V - 4.2 V, fixed CV cutoff: 0.15 A.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
import pybamm

##### Pre-given general parameters
CAPA_USED = 0.740          # Usable discharge capacity [Ah]
CAPA_NOM = 0.740           # Rated nominal capacity [Ah]
V_CUT_LB = 2.7             # Lower cut-off voltage [V]
V_CUT_UB = 4.2             # Upper cut-off voltage [V]
I_CUT_FIXED_A = 0.15       # Fixed CV termination current [A] (0.20C)

##### Design parameters
ENVELOPE_HEIGHT_M = 0.0585  # Pouch cell envelope height [m]
ENVELOPE_WIDTH_M = 0.0335   # Pouch cell outer envelope width [m]
# Calibrated effective coated electrode width under 298.15K 1C CCCV (Gate 2B frozen benchmark)
EFFECTIVE_ELECTRODE_WIDTH_M = 0.02409375  # Yields 0.739997 Ah (0.000371% error)
NUM_PARALLEL_ELECTRODES = 11

L_N = 0.000100             # Negative electrode thickness [m] (100 um)
L_P = 0.000100             # Positive electrode thickness [m] (100 um)
L_S = 0.000025             # Separator thickness [m] (25 um)
EPSE_N = 0.25639316407624945  # Negative electrode porosity
EPSE_P = 0.365             # Positive electrode porosity
EPSE_S = 0.470             # Separator porosity
EPSS_N = 0.716             # Negative active material volume fraction (OKane2023 / Oxford baseline)
EPSS_P = 0.635             # Positive active material volume fraction (OKane2023 / Oxford baseline)
RP_N = 10e-6               # Negative particle radius [m] (10 um, Marquis2019)
RP_P = 10e-6               # Positive particle radius [m] (10 um, Marquis2019)

##### Pre-calculated parameters
CS_MAX_N = 32544.0         # Max solid concentration in negative electrode [mol/m^3]
CS_MAX_P = 52787.0         # Max solid concentration in positive electrode [mol/m^3]
FARADAY = 96485.33212      # Faraday constant [C/mol]

##### Material and transport parameters
C_E_TYP = 1000.0           # Typical electrolyte concentration [mol/m^3]
SIGMA_S_N = 100.0          # Negative solid conductivity [S/m]
SIGMA_S_P = 10.0           # Positive solid conductivity [S/m]
T_0_PLUS = 0.40            # Transference number (Marquis2019)
BRUGGEMAN = 1.5            # Bruggeman exponent

# Stoichiometry limits & ranges
THETA_N_MIN = 0.002        # Fully discharged anode stoichiometry (avoids IDA singularity)
THETA_N_MAX = 0.800        # Fully charged anode stoichiometry
THETA_P_MIN = 0.400        # Fully charged cathode stoichiometry
THETA_P_MAX = 0.990        # Fully discharged cathode stoichiometry

THETA_N_LB = THETA_N_MIN
THETA_N_UB = THETA_N_MAX
THETA_P_LB = THETA_P_MIN
THETA_P_UB = THETA_P_MAX

EPSS_N_LB = 0.50
EPSS_N_UB = 0.85
EPSS_P_LB = 0.45
EPSS_P_UB = 0.80

# Lumped thermal parameters
TOTAL_HEAT_TRANSFER_COEFF = 45.0  # [W/(m^2*K)] Industrial forced-air cooling
CELL_COOLING_SURFACE_AREA = 0.015 # [m^2]
CELL_VOLUME_M3 = 0.00000979875    # [m^3]
REFERENCE_TEMPERATURE_K = 298.15  # 25 degC

##### 11 Intrinsic transmission parameters bounds
PARAMS_LOG = {
    'D_s_n [m2/s]': [np.log10(1e-16), np.log10(1e-10)],
    'D_s_p [m2/s]': [np.log10(1e-16), np.log10(1e-10)],
    'k_n [(A/m2)(mol/m3)^(-1.5)]': [np.log10(1e-8), np.log10(1e-2)],
    'k_p [(A/m2)(mol/m3)^(-1.5)]': [np.log10(1e-8), np.log10(1e-2)],
    'D_e': [0.3, 6.0],
    'sigma_e [S/m]': [0.3, 2.8],
    'R_f [ohm*m^2]': [np.log10(1e-5), np.log10(1e-1)],
    'eps_s_n': [EPSS_N_LB, EPSS_N_UB],
    'eps_s_p': [EPSS_P_LB, EPSS_P_UB],
    'theta_n_init': [THETA_N_LB, THETA_N_UB],
    'theta_p_init': [THETA_P_LB, THETA_P_UB],
}

PARAMS_LOG_FLAG = {
    'D_s_n [m2/s]': 1,
    'D_s_p [m2/s]': 1,
    'k_n [(A/m2)(mol/m3)^(-1.5)]': 1,
    'k_p [(A/m2)(mol/m3)^(-1.5)]': 1,
    'D_e': 0,
    'sigma_e': 0,
    'R_f [ohm*m^2]': 1,
    'eps_s_n': 0,
    'eps_s_p': 0,
    'theta_n_init': 0,
    'theta_p_init': 0,
}


def anode_ocp_kokam(sto):
    """Anode OCP function for Graphite MCMB 2528 (Marquis2019 / Dualfoil1998).

    Fit from Dualfoil (Chris Bogatu, Telcordia and PolyStor materials 2000).
    Formulation:
        U_eq(sto) = U_0 + U_exp * exp(-120 * sto) + sum_{i=1}^8 A_i * tanh((sto - C_i) / W_i)
    """
    # Base potential offset and exponential transition near zero stoichiometry
    u0 = 0.194
    u_exp = 1.5 * pybamm.exp(-120.0 * sto)

    # 8 tanh staging transitions: (amplitude A_i, center C_i, width W_i)
    t1 = 0.0351 * pybamm.tanh((sto - 0.286) / 0.083)
    t2 = -0.0045 * pybamm.tanh((sto - 0.849) / 0.119)
    t3 = -0.035 * pybamm.tanh((sto - 0.9233) / 0.05)
    t4 = -0.0147 * pybamm.tanh((sto - 0.5) / 0.034)
    t5 = -0.102 * pybamm.tanh((sto - 0.194) / 0.142)
    t6 = -0.022 * pybamm.tanh((sto - 0.9) / 0.0164)
    t7 = -0.011 * pybamm.tanh((sto - 0.124) / 0.0226)
    t8 = 0.0155 * pybamm.tanh((sto - 0.105) / 0.029)

    return u0 + u_exp + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8


def cathode_ocp_kokam(sto):
    """Cathode OCP function for LiCoO2 (LCO) (Marquis2019 / Dualfoil1998).

    Fit from Dualfoil (Oscar Garcia 2001 Quallion electrodes and Marc Doyle 1995 thesis).
    Formulation:
        sto_stretched = 1.062 * sto
        U_eq(sto) = U_0 + sum_{i=1}^6 A_i * tanh(alpha_i + beta_i * sto_stretched)
    """
    stretch = 1.062
    s = stretch * sto

    # Base reference potential [V]
    u0 = 2.16216

    # 6 tanh transition features with fitted coefficients
    t1 = 0.07645 * pybamm.tanh(30.834 - 54.4806 * s)
    t2 = 2.1581 * pybamm.tanh(52.294 - 50.294 * s)
    t3 = -0.14169 * pybamm.tanh(11.0923 - 19.8543 * s)
    t4 = 0.2051 * pybamm.tanh(1.4684 - 5.4888 * s)
    t5 = 0.2531 * pybamm.tanh((-s + 0.56478) / 0.1316)
    t6 = -0.02167 * pybamm.tanh((s - 0.525) / 0.006)

    return u0 + t1 + t2 + t3 + t4 + t5 + t6


def get_base_params_oxford_kokam(
    params: list[float] | None = None,
    use_effective_width: bool = True,
    parameter_overrides: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return full parameter dictionary for PyBaMM simulation of Oxford Kokam.

    Args:
        params: Optional 11-dim intrinsic transmission parameter vector:
                [D_s_n, D_s_p, k_n, k_p, D_e, sigma_e, R_f, eps_s_n, eps_s_p, theta_n_init, theta_p_init].
                If None, defaults to the nominal parameter vector.
        use_effective_width: If True, uses the calibrated effective coated width (0.02409375 m)
                             frozen in Gate 2B. If False, uses raw envelope width (0.0335 m).
        parameter_overrides: Optional user dictionary to overwrite specific values.
    """
    if params is None:
        # Default nominal parameter vector
        params = [
            3.9e-14, 1.0e-13,  # D_s_n, D_s_p [m^2/s]
            2.0e-5, 6.0e-7,    # k_n, k_p [(A/m^2)(mol/m^3)^(-1.5)]
            1.0, 1.0,          # D_e, sigma_e (multipliers)
            1.0e-3,            # R_f [Ohm*m^2]
            EPSS_N, EPSS_P,    # eps_s_n, eps_s_p
            0.70, 0.50         # theta_n_init, theta_p_init (nominal charged baseline ~4.0 V)
        ]

    theta_n_init = params[9]
    theta_p_init = params[10]
    width = EFFECTIVE_ELECTRODE_WIDTH_M if use_effective_width else ENVELOPE_WIDTH_M

    def anode_exchange_current_density(c_e, c_s_surf, c_s_max, T):
        E_r_n = 37480.0
        arrhenius = pybamm.exp(E_r_n / pybamm.constants.R * (1.0 / REFERENCE_TEMPERATURE_K - 1.0 / T))
        return params[2] * arrhenius * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf)**0.5

    def cathode_exchange_current_density(c_e, c_s_surf, c_s_max, T):
        E_r_p = 39570.0
        arrhenius = pybamm.exp(E_r_p / pybamm.constants.R * (1.0 / REFERENCE_TEMPERATURE_K - 1.0 / T))
        return params[3] * arrhenius * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf)**0.5

    def anode_diffusivity(sto, T):
        E_D_s_n = 42770.0
        arrhenius = pybamm.exp(E_D_s_n / pybamm.constants.R * (1.0 / REFERENCE_TEMPERATURE_K - 1.0 / T))
        return params[0] * arrhenius

    def cathode_diffusivity(sto, T):
        E_D_s_p = 18550.0
        arrhenius = pybamm.exp(E_D_s_p / pybamm.constants.R * (1.0 / REFERENCE_TEMPERATURE_K - 1.0 / T))
        return params[1] * arrhenius

    def electrolyte_conductivity(c_e, T):
        return params[5] * (0.1297 * (c_e / 1000.0)**3 - 2.51 * (c_e / 1000.0)**1.5 + 3.329 * (c_e / 1000.0))

    def electrolyte_diffusivity(c_e, T):
        return params[4] * (8.794e-11 * (c_e / 1000.0)**2 - 3.972e-10 * (c_e / 1000.0) + 4.862e-10)

    base_dict: Dict[str, Any] = {
        'Nominal cell capacity [A.h]': CAPA_NOM,
        'Number of cells connected in series to make a battery': 1,
        'Electrode height [m]': ENVELOPE_HEIGHT_M,
        'Electrode width [m]': width,
        'Number of electrodes connected in parallel to make a cell': NUM_PARALLEL_ELECTRODES,
        'Negative electrode thickness [m]': L_N,
        'Positive electrode thickness [m]': L_P,
        'Separator thickness [m]': L_S,
        'Negative electrode porosity': EPSE_N,
        'Positive electrode porosity': EPSE_P,
        'Separator porosity': EPSE_S,
        'Negative particle radius [m]': RP_N,
        'Positive particle radius [m]': RP_P,
        'Negative electrode active material volume fraction': params[7],
        'Positive electrode active material volume fraction': params[8],
        'Negative electrode Bruggeman coefficient (electrolyte)': BRUGGEMAN,
        'Positive electrode Bruggeman coefficient (electrolyte)': BRUGGEMAN,
        'Separator Bruggeman coefficient (electrolyte)': BRUGGEMAN,
        'Negative electrode Bruggeman coefficient (electrode)': BRUGGEMAN,
        'Positive electrode Bruggeman coefficient (electrode)': BRUGGEMAN,
        'Negative electrode exchange-current density [A.m-2]': anode_exchange_current_density,
        'Positive electrode exchange-current density [A.m-2]': cathode_exchange_current_density,
        'Negative electrode diffusivity [m2.s-1]': anode_diffusivity,
        'Positive electrode diffusivity [m2.s-1]': cathode_diffusivity,
        'Negative electrode OCP [V]': anode_ocp_kokam,
        'Positive electrode OCP [V]': cathode_ocp_kokam,
        'Maximum concentration in negative electrode [mol.m-3]': CS_MAX_N,
        'Maximum concentration in positive electrode [mol.m-3]': CS_MAX_P,
        'Negative electrode conductivity [S.m-1]': SIGMA_S_N,
        'Positive electrode conductivity [S.m-1]': SIGMA_S_P,
        'Negative electrode charge transfer coefficient': 0.5,
        'Positive electrode charge transfer coefficient': 0.5,
        'Negative electrode OCP entropic change [V.K-1]': 0.0,
        'Positive electrode OCP entropic change [V.K-1]': 0.0,
        'Electrolyte conductivity [S.m-1]': electrolyte_conductivity,
        'Electrolyte diffusivity [m2.s-1]': electrolyte_diffusivity,
        'Cation transference number': T_0_PLUS,
        'Thermodynamic factor': 1.0,
        'Contact resistance [Ohm]': params[6],
        'Initial concentration in electrolyte [mol.m-3]': C_E_TYP,
        'Typical electrolyte concentration [mol.m-3]': C_E_TYP,
        'Initial concentration in negative electrode [mol.m-3]': CS_MAX_N * theta_n_init,
        'Initial concentration in positive electrode [mol.m-3]': CS_MAX_P * theta_p_init,
        'Current function [A]': CAPA_NOM,
        'Typical current [A]': CAPA_NOM,
        'Lower voltage cut-off [V]': V_CUT_LB,
        'Upper voltage cut-off [V]': V_CUT_UB,
        'Ambient temperature [K]': REFERENCE_TEMPERATURE_K,
        'Initial temperature [K]': REFERENCE_TEMPERATURE_K,
        'Reference temperature [K]': REFERENCE_TEMPERATURE_K,
        'Total heat transfer coefficient [W.m-2.K-1]': TOTAL_HEAT_TRANSFER_COEFF,
        'Cell cooling surface area [m2]': CELL_COOLING_SURFACE_AREA,
        'Cell volume [m3]': CELL_VOLUME_M3,
    }
    if parameter_overrides:
        base_dict.update(parameter_overrides)
    return base_dict
