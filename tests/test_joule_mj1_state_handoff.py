"""Preserve physical state when PyBaMM concatenates restored histories."""

import numpy as np
import pybamm
import pytest

from scripts.joule_mj1_7d_continue import _cache_serialized_state_variables


@pytest.mark.parametrize("reference", [0, 7])
def test_restored_state_lookup_survives_solution_concatenation(monkeypatch, reference):
    variable = pybamm.Variable("probe crack length", scale=1e-5, reference=reference)
    source_model = pybamm.BaseModel()
    source_model.rhs = {variable: pybamm.Scalar(0)}
    source_model.variables = {variable.name: variable}
    source_model.y_slices = {variable: [slice(0, 1)]}

    def unavailable_processor(**kwargs):
        raise pybamm.ModelError("restored discretisation lost the variable key")

    unavailable_processor.can_process_symbols = False
    source_model._symbol_processor = unavailable_processor
    target_model = pybamm.BaseModel()
    target_model.rhs = {variable: pybamm.Scalar(0)}
    target_model.variables = {variable.name: variable}
    target_model._variables_processed[variable.name] = reference + 1e-5 * pybamm.StateVector(slice(0, 1))
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e12)
    source = pybamm.Solution(np.array([0., 1.]), np.array([[1e8, 1e8]]), source_model, {})
    target = pybamm.Solution(np.array([2., 3.]), np.array([[1e8, 1.001e8]]), target_model, {})
    original = np.asarray(source.y).copy()
    report = _cache_serialized_state_variables(source)
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e5)
    joined = source + target
    assert joined[variable.name].entries == pytest.approx(np.array([1000, 1000, 1000, 1001]) + reference)
    np.testing.assert_array_equal(source.y, original)
    assert report["scientific_state_modified"] is False
