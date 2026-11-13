"""LG INR18650-MJ1 Base Cell Parameter Specification.

Chemistry: NMC811 positive electrode / Graphite-SiOx composite negative electrode.
Nominal capacity: 3.5 Ah, nominal voltage: 3.635 V, cut-off voltage: 2.5 V - 4.2 V.
"""

from __future__ import annotations

import numpy as np
import pybamm

##### Pre-given general parameters
CAPA_USED = 3.241967541  # Usable discharge capacity at target cycle [Ah]
CAPA_NOM = 3.5           # Rated nominal capacity [Ah]
V_CUT_LB = 2.5           # Lower cut-off voltage [V]
V_CUT_UB = 4.2           # Upper cut-off voltage [V]

##### Design parameters
AREA = 760e-4            # Total cross-sectional electrode area [m^2]
L_N = 85e-6              # Negative electrode thickness [m]
L_P = 72e-6              # Positive electrode thickness [m]
L_S = 15e-6              # Separator thickness [m]
EPSE_N = 0.27            # Negative electrode electrolyte porosity
EPSE_P = 0.36            # Positive electrode electrolyte porosity
EPSE_S = 0.393           # Separator porosity
RP_N = 7.5e-6            # Negative particle radius [m]
RP_P = 3e-6              # Positive particle radius [m]

##### Pre-calculated parameters
CS_MAX_N = 42102         # Max solid-phase lithium concentration in anode [mol/m^3]
CS_MAX_P = 50975         # Max solid-phase lithium concentration in cathode [mol/m^3]
FARADAY = 96485          # Faraday constant [C/mol]

##### Material and transport parameters
C_E_TYP = 1200           # Typical electrolyte concentration [mol/m^3]
SIGMA_S_N = 100          # Negative solid conductivity [S/m]
SIGMA_S_P = 10           # Positive solid conductivity [S/m]
T_0_PLUS = 0.38          # Transference number
BRUGGEMAN = 2.2          # Bruggeman exponent

THETA_N_MIN = 0.002 
THETA_N_MAX = 0.873
THETA_P_MIN = 0.193
THETA_P_MAX = 0.955

THETA_N_LB = THETA_N_MAX - 0.4
THETA_N_UB = THETA_N_MAX
THETA_P_LB = THETA_P_MIN
THETA_P_UB = 0.3755

EPSS_N_LB = 0.4
EPSS_N_UB = 0.9
EPSS_P_LB = 0.4
EPSS_P_UB = 0.9

##### 11 Intrinsic transmission parameters bounds
PARAMS_LOG = {
    'D_s_n [m2/s]': [np.log10(1e-16), np.log10(1e-10)],
    'D_s_p [m2/s]': [np.log10(1e-16), np.log10(1e-10)],
    'k_n [(A/m2)(mol/m3)^(-1.5)]': [np.log10(1e-8), np.log10(1e-2)],
    'k_p [(A/m2)(mol/m3)^(-1.5)]': [np.log10(1e-8), np.log10(1e-2)],
    'D_e': [0.3, 6],
    'sigma_e [S/m]': [0.3, 2.8],
    'R_f [ohm*m^2]': [np.log10(1e-5), np.log10(1e-1)],
    'eps_s_n': [EPSS_N_LB, EPSS_N_UB],
    'eps_s_p': [EPSS_P_LB, EPSS_P_UB],
    'theta_n_init': [THETA_N_LB, THETA_N_UB],
    'theta_p_init': [0, THETA_P_UB],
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


def anode_ocp_mj1(sto):
    """Anode OCP function for Si-C (TUM Strum fitting)."""
    a1, a2, a3, a4 = -2.09901437e+00, 6.35384968e+00, -2.38613565e+02, 2.52002108e+00
    a5, a6, a7, a8 = 6.37300924e+00, 2.94020752e-01, -6.26748326e-06, 1.47679135e+01
    b1, b2, b3 = 1.14019969e+00, -2.57294592e+01, 2.39521886e-02
    c1, c2, c3 = 1.95048580e+03, -3.24696837e+00, -1.40908634e+00
    d1, d2, d3 = 3.03950221e-02, -2.57729087e+01, -1.78695078e-01
    e1, e2, e3 = 2.54498737e+02, -4.45357904e+00, 2.11082141e+00
    f1, f2, f3 = 4.73190072e+02, -1.16490726e+01, 1.12036418e+00
    g1, g2, g3 = 3.53277403e+02, -3.68393711e+00, 3.44782030e+00
    h1, h2, h3 = 6.29679262e+02, -1.82156225e+02, 2.17594241e-02
    h4, h5, h6 = -1.43068638e-02, 6.71986256e+01, -4.69781321e-01
    
    u_eq = (a1 * pybamm.exp(a2 * sto) + a3 + a4 * pybamm.exp(a5 * sto) + a6 * (sto - 0.55)**2 + a7 * pybamm.exp(a8 * sto)
            + b1 * pybamm.tanh(b2 * (sto + b3))
            + c1 * pybamm.tanh(c2 * (sto + c3))
            + d1 * pybamm.tanh(d2 * (sto + d3))
            + e1 * pybamm.tanh(e2 * (sto + e3))
            + f1 * pybamm.tanh(f2 * (sto + f3))
            + g1 * pybamm.tanh(g2 * (sto + g3))
            + h1 * pybamm.tanh(h2 * (sto + h3))
            + h4 * pybamm.arctan(h5 * (sto + h6)))
    return u_eq


def cathode_ocp_mj1(sto):
    """Cathode OCP function for NMC811."""
    a1, a2 = -2.18493356e+02, 1.19712762e+02 
    b1, b2, b3 = 1.18752552e+02, -1.80371401e+00, -4.87054294e-01
    c1, c2, c3 = 6.75715460e-02, 1.29537935e+01, -4.07723172e-01
    d1, d2, d3 = 1.26951322e-01, 1.66532922e+01, -2.38124428e-01
    e1, e2, e3 = -3.73311025e+00, 4.07914776e+00, -7.99705211e-01
    f1, f2, f3 = 3.07216575e-01, -7.61133341e+01, -9.49909874e-01
    g1, g2, g3 = 3.72655720e+02, 1.16916449e+00, -5.17062307e-01

    u_eq = (a1 * sto + a2
            + b1 * pybamm.tanh(b2 * (sto + b3))
            + c1 * pybamm.tanh(c2 * (sto + c3))
            + d1 * pybamm.tanh(d2 * (sto + d3))
            + e1 * pybamm.tanh(e2 * (sto + e3))
            + f1 * pybamm.tanh(f2 * (sto + f3))
            + g1 * pybamm.tanh(g2 * (sto + g3)))
    return u_eq


def get_base_params_mj1(params=None):
    """Return full parameter dictionary for PyBaMM simulation of LG MJ1."""
    if params is None:
        # Default nominal parameter vector
        params = [
            1e-14, 1e-14,  # D_s_n, D_s_p
            1e-5, 1e-5,    # k_n, k_p
            1.0, 1.0,      # D_e, sigma_e
            1e-3,          # R_f
            0.6, 0.6,      # eps_s_n, eps_s_p
            0.7, 0.2       # theta_n_init, theta_p_init
        ]
    
    theta_n_init = params[9]
    theta_p_init = params[10]
    
    def anode_exchange_current_density(c_e, c_s_surf, c_s_max, T):
        return params[2] * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf)**0.5
    def cathode_exchange_current_density(c_e, c_s_surf, c_s_max, T):
        return params[3] * c_e**0.5 * c_s_surf**0.5 * (c_s_max - c_s_surf)**0.5
    def anode_diffusivity(sto, T):
        return params[0] * (1.5 - sto)**1.5
    def cathode_diffusivity(sto, T):
        return params[1] * (1.5 - sto)**1.5
    def electrolyte_conductivity(c_e, T):
        return params[5] * (0.1297 * (c_e / 1000)**3 - 2.51 * (c_e / 1000)**1.5 + 3.329 * (c_e / 1000))
    def electrolyte_diffusivity(c_e, T):
        return params[4] * (8.794e-11 * (c_e / 1000)**2 - 3.972e-10 * (c_e / 1000) + 4.862e-10)
    
    return {
        'Nominal cell capacity [A.h]': CAPA_NOM,
        'Number of cells connected in series to make a battery': 1,
        'Electrode height [m]': AREA,
        'Electrode width [m]': 1,
        'Number of electrodes connected in parallel to make a cell': 1,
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
        'Negative electrode OCP [V]': anode_ocp_mj1,
        'Positive electrode OCP [V]': cathode_ocp_mj1,
        'Maximum concentration in negative electrode [mol.m-3]': CS_MAX_N,
        'Maximum concentration in positive electrode [mol.m-3]': CS_MAX_P,
        'Negative electrode conductivity [S.m-1]': SIGMA_S_N, 
        'Positive electrode conductivity [S.m-1]': SIGMA_S_P, 
        'Negative electrode charge transfer coefficient': 0.5,
        'Positive electrode charge transfer coefficient': 0.5,
        'Negative electrode OCP entropic change [V.K-1]': 0,
        'Positive electrode OCP entropic change [V.K-1]': 0,
        'Electrolyte conductivity [S.m-1]': electrolyte_conductivity,
        'Electrolyte diffusivity [m2.s-1]': electrolyte_diffusivity,
        'Cation transference number': T_0_PLUS,
        'Thermodynamic factor': 2,
        # R_f is the equivalent film resistance at the 5 nm reference thickness.
        # rho_SEI,eff = R_f / 5 nm. The film term is R_f * L_SEI / 5 nm, so it
        # equals R_f only when the actual SEI thickness is 5 nm. Do not read R_f
        # as the resistance of the current thickness or as an identified resistivity.
        'SEI resistivity [Ohm.m]': params[6] / (5e-9),
        'Initial inner SEI thickness [m]': 2.5e-9,
        'Initial outer SEI thickness [m]': 2.5e-9,
        'Inner SEI partial molar volume [m3.mol-1]': 0.1,
        'Outer SEI partial molar volume [m3.mol-1]': 0.1,
        'Ratio of lithium moles to SEI moles': 0.1,
        'Initial concentration in electrolyte [mol.m-3]': C_E_TYP, 
        'Typical electrolyte concentration [mol.m-3]': C_E_TYP, 
        'Initial concentration in negative electrode [mol.m-3]': CS_MAX_N * theta_n_init,
        'Initial concentration in positive electrode [mol.m-3]': CS_MAX_P * theta_p_init,
        'Current function [A]': CAPA_NOM,
        'Typical current [A]': CAPA_NOM,
        'Lower voltage cut-off [V]': V_CUT_LB,
        'Upper voltage cut-off [V]': V_CUT_UB,
        'Ambient temperature [K]': 298.15,
        'Initial temperature [K]': 298.15,
        'Reference temperature [K]': 298.15,
        'Negative current collector conductivity [S.m-1]': 58411000.0,
        'Positive current collector conductivity [S.m-1]': 36914000.0,
        'Negative electrode electrons in reaction': 1,
        'Positive electrode electrons in reaction': 1,
    }
