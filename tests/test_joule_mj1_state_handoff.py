"""Preserve physical state when PyBaMM concatenates restored histories."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from scripts.joule_mj1_7d_continue import _cache_serialized_state_variables


@pytest.mark.parametrize("reference", [0, 7])
@pytest.mark.parametrize("spatial", [False, True])
def test_restored_state_lookup_survives_solution_concatenation(monkeypatch, reference, spatial):
    domain = ["negative electrode"] if spatial else []
    variable = pybamm.Variable("probe crack length", scale=1e-5, reference=reference, domain=domain)
    count = 3 if spatial else 1
    mesh = None
    geometry = {}
    if spatial:
        x = pybamm.SpatialVariable("x_n", domain=domain)
        geometry = {"negative electrode": {x: {"min": 0, "max": 1}}}
        mesh = pybamm.Mesh(
            geometry,
            {"negative electrode": pybamm.Uniform1DSubMesh},
            {x: count},
        )
    source_model = pybamm.BaseModel()
    source_model._geometry = geometry
    source_model.rhs = {variable: pybamm.Scalar(0)}
    source_model.variables = {variable.name: variable}
    source_model.y_slices = {variable: [slice(0, count)]}

    def unavailable_processor(**kwargs):
        raise pybamm.ModelError("restored discretisation lost the variable key")

    unavailable_processor.can_process_symbols = False
    unavailable_processor.discretisation = SimpleNamespace(mesh=mesh)
    source_model._symbol_processor = unavailable_processor
    target_model = pybamm.BaseModel()
    target_model._geometry = geometry
    target_model.rhs = {variable: pybamm.Scalar(0)}
    target_model.variables = {variable.name: variable}
    expression = reference + 1e-5 * pybamm.StateVector(slice(0, count), domains=variable.domains)
    expression.mesh = mesh[domain] if spatial else None
    expression.secondary_mesh = None
    expression.tertiary_mesh = None
    target_model._variables_processed[variable.name] = expression
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e12)
    source = pybamm.Solution(np.array([0., 1.]), np.tile([1e8, 1e8], (count, 1)), source_model, {})
    target = pybamm.Solution(np.array([2., 3.]), np.tile([1e8, 1.001e8], (count, 1)), target_model, {})
    original = np.asarray(source.y).copy()
    report = _cache_serialized_state_variables(source)
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e5)
    joined = source + target
    expected = np.tile(np.array([1000, 1000, 1000, 1001]) + reference, (count, 1))
    np.testing.assert_allclose(np.asarray(joined[variable.name].entries).reshape(count, -1), expected)
    np.testing.assert_array_equal(source.y, original)
    assert report["scientific_state_modified"] is False


def test_whole_cell_concatenation_state_survives_size_diagnostic(monkeypatch):
    domains = ["negative electrode", "separator", "positive electrode"]
    coordinates = [pybamm.SpatialVariable(f"x_probe_{i}", domain=[d]) for i, d in enumerate(domains)]
    geometry = {d: {x: {"min": i, "max": i+1}} for i, (d, x) in enumerate(zip(domains, coordinates))}
    mesh = pybamm.Mesh(geometry, {d: pybamm.Uniform1DSubMesh for d in domains}, {x: 2 for x in coordinates})
    children = [pybamm.Variable(f"{d} probe concentration", domain=[d], scale=1e-5, reference=7) for d in domains]
    group = pybamm.ConcatenationVariable(*children, name="probe whole-cell concentration")
    source_model = pybamm.BaseModel()
    source_model._geometry = geometry
    source_model.rhs = {group: pybamm.Scalar(0)}
    source_model.variables = {v.name: v for v in [*children, group]}
    source_model.y_slices = {group: [slice(0, 6)]}
    source_model.y_slices.update({v: [slice(2*i, 2*i+2)] for i, v in enumerate(children)})

    def unavailable_processor(**kwargs):
        raise pybamm.ModelError("restored whole-cell discretisation lost its keys")

    unavailable_processor.can_process_symbols = False
    unavailable_processor.discretisation = SimpleNamespace(mesh=mesh)
    source_model._symbol_processor = unavailable_processor
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e12)
    source = pybamm.Solution(np.array([0., 1.]), np.full((6, 2), 1e8), source_model, {})
    original = source.y.copy()
    _cache_serialized_state_variables(source)
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e5)
    # Constructing a new Solution triggers the exact whole-cell RHS-name lookup.
    restored = pybamm.Solution(source.all_ts, source.all_ys, source.all_models, source.all_inputs)
    np.testing.assert_allclose(restored[group.name].entries, np.full((6, 2), 1007))
    np.testing.assert_array_equal(source.y, original)
