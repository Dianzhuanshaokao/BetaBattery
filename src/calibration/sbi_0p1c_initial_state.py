"""Static quasi-equilibrium snapshot mapping; this module never solves a DFN."""

import numpy as np

from calibration.sbi_0p1c_observation import decode_parameters
from calibration.sbi_0p1c_prior import domain_diagnostics
from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from degradation.initialization import mj1_runtime_parameters


def _mapped_parameters(coordinates, config):
    physical = decode_parameters(coordinates, config)
    parameters = mj1_runtime_parameters(get_base_params_mj1(physical))
    parameters.update({"Current function [A]": config["protocol"]["discharge_current_a"],
                       "Ambient temperature [K]": config["protocol"]["temperature_k"],
                       "Initial temperature [K]": config["protocol"]["temperature_k"]})
    return parameters


def validate_initial_state(parameters, coordinates, config):
    """Check fixed scalars, uniform concentrations and the R_f/5nm mapping."""
    expected = _mapped_parameters(coordinates, config)
    for name, value in expected.items():
        if callable(value):
            continue
        actual = parameters.get(name)
        if (not isinstance(actual, (int, float, np.number)) or not np.isfinite(actual)
                or not np.isclose(actual, value, rtol=1e-12, atol=0)):
            raise ValueError(f"initial state parameter mapping changed: {name}")
    for electrode in ("Negative", "Positive"):
        name = f"{electrode} electrode OCP [V]"
        if parameters.get(name) is not expected[name]:
            raise ValueError(f"initial state fixed OCP changed: {name}")
    ocv = domain_diagnostics(np.asarray(coordinates)[None, :], config)["ocv_v"][0]
    return {"status": "static_mapping_validated_not_solved", "ocv_v": float(ocv),
            "uniform_concentrations": True, "algebraic_initialization_solved": False,
            "initial_soc_overridden": False, "preparation_history_reconstructed": False,
            "potential_initialization": "DFN_algebraic_system_under_discharge_current"}


def snapshot_parameters(coordinates, config):
    parameters = _mapped_parameters(coordinates, config)
    validate_initial_state(parameters, coordinates, config)
    return parameters
