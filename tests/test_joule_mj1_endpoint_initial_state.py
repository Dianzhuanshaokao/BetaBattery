from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from degradation.joule_mj1_endpoint_initial_state import (
    NativeParticleFields,
    extract_native_particle_fields,
    project_native_particle_fields,
)
from degradation.joule_mj1_endpoint_state import EndpointStateMappingRequest


EPS_N_NAME = "Negative electrode active material volume fraction"
EPS_P_NAME = "Positive electrode active material volume fraction"
CS_N_NAME = "Negative particle concentration [mol.m-3]"
CS_P_NAME = "Positive particle concentration [mol.m-3]"


def _toy_mesh():
    x_n = pybamm.standard_spatial_vars.x_n
    x_p = pybamm.standard_spatial_vars.x_p
    r_n = pybamm.standard_spatial_vars.r_n
    r_p = pybamm.standard_spatial_vars.r_p
    return pybamm.Mesh(
        {
            "negative electrode": {x_n: {"min": 0, "max": 1}},
            "positive electrode": {x_p: {"min": 0, "max": 1}},
            "negative particle": {r_n: {"min": 0, "max": 1}},
            "positive particle": {r_p: {"min": 0, "max": 1}},
        },
        {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
            "positive particle": pybamm.Uniform1DSubMesh,
        },
        {x_n: 3, x_p: 2, r_n: 2, r_p: 3},
    )


def _toy_model_and_solution():
    mesh = _toy_mesh()
    eps_n = pybamm.Variable(EPS_N_NAME, domain="negative electrode")
    eps_p = pybamm.Variable(EPS_P_NAME, domain="positive electrode")
    cs_n = pybamm.Variable(
        CS_N_NAME,
        domain="negative particle",
        auxiliary_domains={"secondary": "negative electrode"},
    )
    cs_p = pybamm.Variable(
        CS_P_NAME,
        domain="positive particle",
        auxiliary_domains={"secondary": "positive electrode"},
    )
    model = pybamm.BaseModel()
    model.variables = {v.name: v for v in (eps_n, eps_p, cs_n, cs_p)}
    disc = pybamm.Discretisation(
        mesh,
        {
            "negative electrode": pybamm.FiniteVolume(),
            "positive electrode": pybamm.FiniteVolume(),
            "negative particle": pybamm.FiniteVolume(),
            "positive particle": pybamm.FiniteVolume(),
        },
    )
    disc.set_variable_slices([eps_n, eps_p, cs_n, cs_p])
    model.y_slices = disc.y_slices
    model.mesh = mesh
    eps_n_values = np.array([0.4, 0.5, 0.6])
    eps_p_values = np.array([0.45, 0.55])
    # PyBaMM state order for (particle, electrode) is r fastest, x slow.
    cs_n_values = np.arange(6, dtype=float)  # (x=3, r=2) in C order
    cs_p_values = np.arange(6, dtype=float)  # (x=2, r=3) in C order
    state = np.concatenate([eps_n_values, eps_p_values, cs_n_values, cs_p_values])[:, None]
    solution = pybamm.Solution(
        [np.array([0.0])], [state], [model], [{}], check_solution=False,
    )
    return model, solution, mesh, cs_n_values.reshape(3, 2), cs_p_values.reshape(2, 3)


def test_extraction_returns_x_and_xr_fields_in_pybamm_state_order():
    model, solution, mesh, expected_cs_n, expected_cs_p = _toy_model_and_solution()

    native = extract_native_particle_fields(solution, target_model=model)

    assert isinstance(native, NativeParticleFields)
    np.testing.assert_array_equal(native.negative_eps_s, [0.4, 0.5, 0.6])
    np.testing.assert_array_equal(native.positive_eps_s, [0.45, 0.55])
    np.testing.assert_array_equal(native.negative_c_s_mol_m3, expected_cs_n)
    np.testing.assert_array_equal(native.positive_c_s_mol_m3, expected_cs_p)
    np.testing.assert_allclose(
        native.negative_axial_weights, mesh["negative electrode"].d_edges
    )
    np.testing.assert_allclose(
        native.positive_axial_weights, mesh["positive electrode"].d_edges
    )
    np.testing.assert_allclose(
        native.negative_radial_weights,
        np.diff(mesh["negative particle"].edges ** 3),
    )
    np.testing.assert_allclose(
        native.positive_radial_weights,
        np.diff(mesh["positive particle"].edges ** 3),
    )


def test_projection_uses_request_targets_and_geometry():
    model, solution, _, _, _ = _toy_model_and_solution()
    native = extract_native_particle_fields(solution, target_model=model)
    request = object.__new__(EndpointStateMappingRequest)
    object.__setattr__(request, "native_context", object())
    object.__setattr__(request, "observation_qv", np.zeros((100, 2), dtype=np.float32))
    object.__setattr__(request, "sampling_parameter_names", tuple(f"p{i}" for i in range(11)))
    object.__setattr__(request, "sampling_coordinates_11d", tuple(float(i) for i in range(11)))
    object.__setattr__(
        request, "physical_parameters_by_name",
        {"eps_s_n": 0.6, "eps_s_p": 0.55, "theta_n_init": 0.7, "theta_p_init": 0.2},
    )

    negative, positive = project_native_particle_fields(
        native,
        request,
        negative_geometry={
            "c_s_max_mol_m3": 42102.0,
            "eps_s_upper": 0.73,
            "geometric_area_m2": 0.076,
            "accessible_fraction": 0.9,
            "electrode_thickness_m": 85e-6,
            "particle_radius_m": 7.5e-6,
        },
        positive_geometry={
            "c_s_max_mol_m3": 50975.0,
            "eps_s_upper": 0.64,
            "geometric_area_m2": 0.076,
            "accessible_fraction": 0.9,
            "electrode_thickness_m": 72e-6,
            "particle_radius_m": 3e-6,
        },
    )

    assert negative.eps_s_target_volume_mean == pytest.approx(0.6)
    assert positive.eps_s_target_volume_mean == pytest.approx(0.55)
    np.testing.assert_allclose(
        negative.c_s_after_mol_m3 - negative.c_s_before_mol_m3,
        np.full((3, 2), negative.c_offset_mol_m3),
    )
    np.testing.assert_allclose(
        positive.c_s_after_mol_m3 - positive.c_s_before_mol_m3,
        np.full((2, 3), positive.c_offset_mol_m3),
    )


def test_extraction_rejects_mesh_or_option_mismatch():
    model, solution, _, _, _ = _toy_model_and_solution()
    other = pybamm.BaseModel()
    other.options = {"different": True}
    other.y_slices = None
    other.mesh = None
    with pytest.raises(ValueError, match="mesh|options|var_pts|slice"):
        extract_native_particle_fields(solution, target_model=other)


def test_projection_rejects_eps_target_above_upper_bound():
    model, solution, _, _, _ = _toy_model_and_solution()
    native = extract_native_particle_fields(solution, target_model=model)
    request = object.__new__(EndpointStateMappingRequest)
    object.__setattr__(request, "native_context", object())
    object.__setattr__(request, "observation_qv", np.zeros((100, 2), dtype=np.float32))
    object.__setattr__(request, "sampling_parameter_names", tuple(f"p{i}" for i in range(11)))
    object.__setattr__(request, "sampling_coordinates_11d", tuple(float(i) for i in range(11)))
    object.__setattr__(
        request, "physical_parameters_by_name",
        {"eps_s_n": 0.8, "eps_s_p": 0.55, "theta_n_init": 0.7, "theta_p_init": 0.2},
    )

    with pytest.raises(ValueError, match="exceeds|outside"):
        project_native_particle_fields(
            native,
            request,
            negative_geometry={
                "c_s_max_mol_m3": 42102.0,
                "eps_s_upper": 0.73,
                "geometric_area_m2": 0.076,
                "accessible_fraction": 0.9,
                "electrode_thickness_m": 85e-6,
                "particle_radius_m": 7.5e-6,
            },
            positive_geometry={
                "c_s_max_mol_m3": 50975.0,
                "eps_s_upper": 0.64,
                "geometric_area_m2": 0.076,
                "accessible_fraction": 0.9,
                "electrode_thickness_m": 72e-6,
                "particle_radius_m": 3e-6,
            },
        )


def test_projection_rejects_theta_offset_out_of_concentration_bounds():
    model, solution, _, _, _ = _toy_model_and_solution()
    native = extract_native_particle_fields(solution, target_model=model)
    request = object.__new__(EndpointStateMappingRequest)
    object.__setattr__(request, "native_context", object())
    object.__setattr__(request, "observation_qv", np.zeros((100, 2), dtype=np.float32))
    object.__setattr__(request, "sampling_parameter_names", tuple(f"p{i}" for i in range(11)))
    object.__setattr__(request, "sampling_coordinates_11d", tuple(float(i) for i in range(11)))
    object.__setattr__(
        request, "physical_parameters_by_name",
        {"eps_s_n": 0.6, "eps_s_p": 0.55, "theta_n_init": 1.0, "theta_p_init": 0.2},
    )

    with pytest.raises(ValueError, match="outside"):
        project_native_particle_fields(
            native,
            request,
            negative_geometry={
                "c_s_max_mol_m3": 42102.0,
                "eps_s_upper": 0.73,
                "geometric_area_m2": 0.076,
                "accessible_fraction": 0.9,
                "electrode_thickness_m": 85e-6,
                "particle_radius_m": 7.5e-6,
            },
            positive_geometry={
                "c_s_max_mol_m3": 50975.0,
                "eps_s_upper": 0.64,
                "geometric_area_m2": 0.076,
                "accessible_fraction": 0.9,
                "electrode_thickness_m": 72e-6,
                "particle_radius_m": 3e-6,
            },
        )


from degradation.joule_mj1_endpoint_initial_state import (
    EndpointCorrectedState,
    build_consistent_endpoint_solution,
    write_particle_initial_conditions,
)


def test_write_particle_initial_conditions_replaces_only_four_vectors():
    model, solution, _, expected_n, expected_p = _toy_model_and_solution()
    eps_n = next(v for v in model.variables.values() if v.name == EPS_N_NAME)
    eps_p = next(v for v in model.variables.values() if v.name == EPS_P_NAME)
    cs_n = next(v for v in model.variables.values() if v.name == CS_N_NAME)
    cs_p = next(v for v in model.variables.values() if v.name == CS_P_NAME)
    untouched = pybamm.Scalar(123.0)
    model.initial_conditions = {
        eps_n: pybamm.Scalar(0.5),
        eps_p: pybamm.Scalar(0.5),
        cs_n: pybamm.Scalar(1.0),
        cs_p: pybamm.Scalar(1.0),
        pybamm.Variable("untouched", domain="negative electrode"): untouched,
    }

    class Projection:
        eps_s_after = np.array([0.6, 0.6, 0.6])
        c_s_after_mol_m3 = expected_n

    class PositiveProjection:
        eps_s_after = np.array([0.55, 0.55])
        c_s_after_mol_m3 = expected_p

    write_particle_initial_conditions(model, Projection(), PositiveProjection())

    assert np.asarray(model.initial_conditions[cs_n].evaluate()).reshape(-1).tolist() == [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
    ]
    assert np.asarray(model.initial_conditions[cs_p].evaluate()).reshape(-1).tolist() == [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
    ]
    assert np.asarray(model.initial_conditions[eps_n].evaluate()).reshape(-1).tolist() == [0.6, 0.6, 0.6]
    assert model.initial_conditions[
        next(v for v in model.initial_conditions if v.name == "untouched")
    ] is untouched


def test_consistent_solution_uses_solver_consistent_state_and_finite_values(monkeypatch):
    import degradation.joule_mj1_endpoint_initial_state as module

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)

    class BuiltModel:
        pass

    class Solver:
        def set_up(self, model):
            self.set_up_model = model

        def calculate_consistent_state(self, model, time, inputs):
            assert model is self.set_up_model
            assert time == 0.0
            return [np.array([[1.0], [2.0]])]

    class Solution:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    built = BuiltModel()
    solver = Solver()
    solution = build_consistent_endpoint_solution(
        built,
        parameter_values=object(),
        solver=solver,
        var_pts={"x_n": 3},
        inputs={"fraction": 0.9},
        simulation_factory=lambda model, **kwargs: type(
            "Simulation", (), {"build": lambda self: built}
        )(),
        solution_factory=Solution,
    )

    assert solver.set_up_model is built
    assert solution.args[1][0].tolist() == [[1.0], [2.0]]
    assert solution.kwargs["check_solution"] is False


def test_consistent_solution_rejects_nonfinite_state():
    class Solver:
        def set_up(self, model):
            pass

        def calculate_consistent_state(self, model, time, inputs):
            return [np.array([[np.nan]])]

    with pytest.raises(ValueError, match="finite"):
        build_consistent_endpoint_solution(
            object(),
            parameter_values=object(),
            solver=Solver(),
            var_pts={"x_n": 3},
            inputs={"fraction": 0.9},
            simulation_factory=lambda model, **kwargs: type(
                "Simulation", (), {"build": lambda self: object()}
            )(),
            solution_factory=lambda *a, **k: None,
        )
