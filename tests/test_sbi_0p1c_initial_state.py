from pathlib import Path

import numpy as np
import pybamm
import pytest

from calibration.sbi_0p1c_initial_state import snapshot_parameters, validate_initial_state
from calibration.sbi_0p1c_observation import load_config
from configs.cell_specs.lg_mj1_spec import CS_MAX_N, CS_MAX_P


ROOT = Path(__file__).resolve().parents[1]


def example():
    config = load_config(ROOT / "configs/sbi_0p1c_physical_prior.json")
    coordinates = np.array([(p["low"] + p["high"]) / 2 for p in config["prior"]["parameters"]])
    return config, coordinates


def test_quasi_equilibrium_state_maps_uniform_concentrations_and_film_resistance():
    config, coordinates = example()
    parameters = snapshot_parameters(coordinates, config)
    assert parameters["Initial concentration in negative electrode [mol.m-3]"] == CS_MAX_N * coordinates[9]
    assert parameters["Initial concentration in positive electrode [mol.m-3]"] == CS_MAX_P * coordinates[10]
    assert parameters["Initial concentration in electrolyte [mol.m-3]"] == 1200
    assert parameters["Initial temperature [K]"] == 298.15
    assert parameters["Current function [A]"] == 0.35
    assert parameters["Initial SEI thickness [m]"] == 5e-9
    assert parameters["SEI resistivity [Ohm.m]"] * 5e-9 == pytest.approx(10 ** coordinates[6])
    report = validate_initial_state(parameters, coordinates, config)
    assert report["status"] == "static_mapping_validated_not_solved"
    assert report["algebraic_initialization_solved"] is False
    assert report["initial_soc_overridden"] is False
    assert report["ocv_v"] != 4.2


@pytest.mark.parametrize("key", ["Initial concentration in negative electrode [mol.m-3]",
                                  "Initial concentration in electrolyte [mol.m-3]",
                                  "Initial temperature [K]", "Negative electrode porosity",
                                  "SEI resistivity [Ohm.m]"])
def test_static_consistency_check_rejects_mapping_drift(key):
    config, coordinates = example()
    parameters = snapshot_parameters(coordinates, config)
    parameters[key] *= 1.01
    with pytest.raises(ValueError, match="initial state"):
        validate_initial_state(parameters, coordinates, config)


def test_snapshot_processes_dfn_initial_conditions_without_a_solve(monkeypatch):
    config, coordinates = example()

    def forbidden(*args, **kwargs):
        pytest.fail("static model construction must not solve or override theta")

    monkeypatch.setattr(pybamm.Simulation, "solve", forbidden)
    monkeypatch.setattr(pybamm.ParameterValues, "set_initial_state", forbidden)
    values = pybamm.ParameterValues(snapshot_parameters(coordinates, config))
    model = pybamm.lithium_ion.DFN(options={"SEI": "constant", "SEI film resistance": "distributed"})
    values.process_model(model)
    assert model.algebraic
    initial = {key.name: expression for key, expression in model.initial_conditions.items()}
    assert initial["Negative particle concentration [mol.m-3]"].orphans[0].evaluate() == CS_MAX_N * coordinates[9]
    assert initial["Positive particle concentration [mol.m-3]"].orphans[0].evaluate() == CS_MAX_P * coordinates[10]
