from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from mscc_simulation.endpoint_initial_state import (
    NativeParticleFields,
    extract_native_particle_fields,
    project_native_particle_fields,
)
from mscc_simulation.endpoint_state import EndpointStateMappingRequest
import mscc_simulation.mscc_endpoint_runtime as mscc_runtime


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


from mscc_simulation.endpoint_initial_state import (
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
    import mscc_simulation.endpoint_initial_state as module

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)

    class BuiltModel:
        pass

    class Solver:
        def set_up(self, model, inputs=None):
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
        def set_up(self, model, inputs=None):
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


def test_endpoint_rpt_orchestration_uses_anchor_plan_and_engine_entry(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    corrected = SimpleNamespace(
        solution=object(),
        provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "explicit_endpoint_state_correction",
            "source_model_time_s": 1000.0,
        },
    )
    observed = []

    def fake_corrected(request, *, forward, accessible_fraction, inputs=None, seven_d_role=None):
        observed.append(("corrected", accessible_fraction))
        return corrected

    rpt_record = {
        "status": "completed",
        "batches": [{
            "forward": {"step_results": [
                {"discharge_capacity_ah": np.array([0.1, 0.2]), "terminal_voltage_v": np.array([3.6, 3.5])},
                {"discharge_capacity_ah": np.array([0.2, 0.3]), "terminal_voltage_v": np.array([3.5, 3.4])},
            ]},
        }],
        "continuation_solution": object(),
        "final_boundary": object(),
        "final_handoff": object(),
        "mechanical_lam_increment_mol": 2.5e-7,
        "completed_model_time_s": 500.0,
        "continuation_state_provenance": {
            "cell_id": 1, "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
    }

    def fake_rpt(**kwargs):
        observed.append(("rpt", kwargs["anchor_at_0p1c_discharge"], kwargs["rpt_cycle"]))
        return rpt_record

    engine = object()

    def fake_engine(**kwargs):
        observed.append(("engine", kwargs["zero_anchor_discharge_capacity_ah"], kwargs["model_time_s"]))
        return engine

    monkeypatch.setattr(module, "build_endpoint_corrected_state", fake_corrected)
    monkeypatch.setattr(module, "run_nominal_rpt", fake_rpt)
    monkeypatch.setattr(mscc_runtime.JouleMj1MSCCEngine, "from_rpt_endpoint", staticmethod(fake_engine))

    result = mscc_runtime.run_endpoint_rpt_and_prepare(
        SimpleNamespace(observation_qv=np.zeros((100, 2), dtype=np.float32)),
        forward=object(),
        accessible_fraction=0.9,
        reference={},
        rpt_run_kwargs={"boundary": object()},
        engine_kwargs={"candidate": object()},
    )

    assert result["status"] == "completed"
    assert observed == [
        ("corrected", 0.9),
        ("rpt", True, 200),
        ("engine", pytest.approx(0.3), pytest.approx(1500.0)),
    ]
    assert result["engine"] is engine
    assert result["anchor"] == pytest.approx(0.3)
    assert result["qv_diagnostic"]["status"] == "completed"


def test_endpoint_rpt_orchestration_stops_on_rpt_failure(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    monkeypatch.setattr(
        module, "build_endpoint_corrected_state",
        lambda *a, **k: SimpleNamespace(solution=object(), provenance={
            "source_model_time_s": 0.0,
        }),
    )
    monkeypatch.setattr(module, "run_nominal_rpt", lambda **k: {
        "status": "cycle_solver_failed",
        "failure_message": "raw solver error",
        "batches": [],
    })
    monkeypatch.setattr(
        mscc_runtime.JouleMj1MSCCEngine, "from_rpt_endpoint",
        staticmethod(lambda **k: pytest.fail("engine must not be built after RPT failure")),
    )

    result = mscc_runtime.run_endpoint_rpt_and_prepare(
        object(),
        forward=object(),
        accessible_fraction=1.0,
        reference={},
        rpt_run_kwargs={},
        engine_kwargs={},
    )

    assert result["status"] == "rpt_failed"
    assert result["failure_message"] == "raw solver error"


def test_extraction_rejects_expected_var_pts_mismatch():
    model, solution, _, _, _ = _toy_model_and_solution()
    with pytest.raises(ValueError, match="var_pts"):
        extract_native_particle_fields(
            solution,
            target_model=model,
            expected_var_pts={"x_n": 4},
        )


def test_consistent_solution_rejects_solver_without_root_method(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)

    class Solver:
        root_method = None

        def set_up(self, model, inputs=None):
            pass

        def calculate_consistent_state(self, model, time, inputs):
            pytest.fail("must not call calculate_consistent_state without a root method")

    with pytest.raises(ValueError, match="root method"):
        build_consistent_endpoint_solution(
            object(),
            parameter_values=object(),
            solver=Solver(),
            var_pts={},
            inputs={},
            simulation_factory=lambda model, **kwargs: type(
                "Simulation", (), {"build": lambda self: object()}
            )(),
            solution_factory=lambda *a, **k: None,
        )


def test_consistent_solution_rejects_state_size_mismatch(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)

    class BuiltModel:
        len_rhs_and_alg = 3

    class Solver:
        def set_up(self, model, inputs=None):
            pass

        def calculate_consistent_state(self, model, time, inputs):
            return [np.array([[1.0], [2.0]])]

    with pytest.raises(ValueError, match="state count"):
        build_consistent_endpoint_solution(
            object(),
            parameter_values=object(),
            solver=Solver(),
            var_pts={},
            inputs={},
            simulation_factory=lambda model, **kwargs: type(
                "Simulation", (), {"build": lambda self: BuiltModel()}
            )(),
            solution_factory=lambda *a, **k: None,
        )


def test_endpoint_orchestration_rebuilds_handoff_particle_fields(monkeypatch):
    from contextlib import nullcontext
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import WettedDomainHandoff
    import mscc_simulation.endpoint_initial_state as module

    source_solid = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    handoff = WettedDomainHandoff(0.9, 0.8, 1.0, 1.1, 1e-6, source_solid)
    boundary = AccessibleDomainBoundary(
        0.8,
        3e-8,
        DryoutBoundary(1e-6, 1e-6, 2e-8, 1.1, 0.75, 0.2, 0.3, 1.0),
        SolidLithiumInventory(0.01, 0.02, 0.001, 0.0002, 0.0003, 0.0004),
    )
    corrected = SimpleNamespace(
        solution=object(),
        provenance={
            "source_model_time_s": 0.0,
            "initialization_semantics": "accepted_handoff_then_particle_projection",
        },
    )
    rpt_record = {
        "status": "completed",
        "batches": [{"forward": {"step_results": [
            {"discharge_capacity_ah": np.array([0.1, 0.2]), "terminal_voltage_v": np.array([3.6, 3.5])},
            {"discharge_capacity_ah": np.array([0.2, 0.3]), "terminal_voltage_v": np.array([3.5, 3.4])},
        ]}}],
        "continuation_solution": object(),
        "final_boundary": object(),
        "final_handoff": object(),
        "mechanical_lam_increment_mol": 2.5e-7,
        "completed_model_time_s": 500.0,
        "continuation_state_provenance": {
            "cell_id": 1, "rpt_cycle": 200,
            "completed_event": "rpt200_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
    }
    captured = []
    captured_boundaries = []

    def fake_corrected(request, *, forward, accessible_fraction, inputs=None, seven_d_role=None):
        return corrected

    def fake_audit(*args, **kwargs):
        return {
            "solid_lithium_mol": {
                "negative_particles_mol": 0.11,
                "positive_particles_mol": 0.21,
                "planar_sei_mol": 0.01,
                "crack_sei_mol": 0.002,
                "plated_mol": 0.003,
                "dead_mol": 0.004,
            },
            "electrolyte_lithium_mol": 1.2,
            "accessible_pore_volume_m3": 2e-6,
        }

    def fake_rpt(**kwargs):
        captured.append(kwargs["handoff"])
        captured_boundaries.append(kwargs["boundary"])
        return rpt_record

    def fake_engine(**kwargs):
        return object()

    monkeypatch.setattr(module, "build_endpoint_corrected_state", fake_corrected)
    monkeypatch.setattr(module, "evaluate_wetted_initial_state", fake_audit)
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    monkeypatch.setattr(module, "run_nominal_rpt", fake_rpt)
    monkeypatch.setattr(mscc_runtime.JouleMj1MSCCEngine, "from_rpt_endpoint", staticmethod(fake_engine))

    result = mscc_runtime.run_endpoint_rpt_and_prepare(
        SimpleNamespace(observation_qv=np.zeros((100, 2), dtype=np.float32)),
        forward=SimpleNamespace(
            model=object(), parameter_values={}, solver=object(), var_pts={}
        ),
        accessible_fraction=0.8,
        reference={},
        rpt_run_kwargs={"handoff": handoff, "boundary": boundary},
        engine_kwargs={"candidate": object()},
    )

    carried = captured[0]
    assert carried.source_fraction == pytest.approx(0.8)
    assert carried.target_fraction == pytest.approx(0.8)
    assert carried.target_solid_lithium.negative_particles_mol == pytest.approx(0.11)
    assert carried.target_solid_lithium.positive_particles_mol == pytest.approx(0.21)
    assert carried.target_solid_lithium.planar_sei_mol == pytest.approx(0.01)
    assert carried.target_solid_lithium.crack_sei_mol == pytest.approx(0.002)
    assert carried.target_solid_lithium.plated_mol == pytest.approx(0.003)
    assert carried.target_solid_lithium.dead_mol == pytest.approx(0.004)
    assert carried.source_liquid_lithium_mol == pytest.approx(1.2)
    assert carried.target_liquid_lithium_mol == pytest.approx(1.2)
    assert carried.target_pore_volume_m3 == pytest.approx(2e-6)
    assert captured_boundaries[0].local.jelly_roll_ec_mol == pytest.approx(0.75)
    assert captured_boundaries[0].local.reservoir_lithium_mol == pytest.approx(0.2)
    assert captured_boundaries[0].local.reservoir_ec_mol == pytest.approx(0.3)
    assert captured_boundaries[0].dry_solid_increment == boundary.dry_solid_increment
    assert result["corrected_handoff_delta"]["negative_particles_mol"] == pytest.approx(0.01)
    assert result["corrected_handoff_delta"]["positive_particles_mol"] == pytest.approx(0.01)
    assert result["corrected_handoff_delta"]["electrolyte_lithium_mol"] == pytest.approx(0.1)
    assert result["corrected_handoff_delta"]["pore_volume_m3"] == pytest.approx(1e-6)
    assert result["accepted_handoff"]["source_fraction"] == pytest.approx(0.9)
    assert result["accepted_handoff"]["target_fraction"] == pytest.approx(0.8)
    assert result["accepted_handoff"]["source_liquid_lithium_mol"] == pytest.approx(1.0)
    assert result["accepted_handoff"]["target_liquid_lithium_mol"] == pytest.approx(1.1)
    assert result["candidate_projection_delta"] == result["corrected_handoff_delta"]
    assert result["initialization_semantics"] == "accepted_handoff_then_particle_projection"


def _corrected_state_fixture(
    material_candidate=True,
    positive_candidate=True,
    source_fraction=0.9,
    target_fraction=0.8,
    source_liquid=1.0,
    target_liquid=0.8,
):
    from mscc_simulation.endpoint_state import NativeEndpointContext
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

    names = (
        "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
    )
    values = {name: 1.0 for name in names}
    values.update({
        "eps_s_n": 0.6, "eps_s_p": 0.55,
        "theta_n_init": 0.7, "theta_p_init": 0.2,
    })
    source = SimpleNamespace(
        last_state=SimpleNamespace(marker="last"),
        all_models=[object()],
        all_ys=[np.zeros((1, 1))],
        all_inputs=[{ACCESSIBLE_DOMAIN_INPUT: source_fraction}],
    )
    source_solid = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    target_solid = SolidLithiumInventory(0.09, 0.18, 0.009, 0.0018, 0.0027, 0.0036)
    handoff = WettedDomainHandoff(
        source_fraction=source_fraction,
        target_fraction=target_fraction,
        source_liquid_lithium_mol=source_liquid,
        target_liquid_lithium_mol=target_liquid,
        target_pore_volume_m3=8e-7,
        target_solid_lithium=target_solid,
    )
    boundary = AccessibleDomainBoundary(
        target_fraction,
        2e-8,
        DryoutBoundary(8e-7, 8e-7, 2e-8, target_liquid, 8e-4, 0.02, 2e-5, 1.0),
        SolidLithiumInventory(0.01, 0.02, 0.001, 0.0002, 0.0003, 0.0004),
    )
    context = NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member=None,
        native_solution=source,
        boundary=boundary,
        mechanical_lam_increment_mol=2.5e-7,
        pending_handoff=handoff,
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=1000.0,
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        sei_reference_thickness_m=4.867e-9,
        source_state_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "pybamm_solution",
            "material_volume_porosity_candidate": material_candidate,
            "positive_current_candidate": positive_candidate,
        },
        source_input_metadata={"source": "fixture"},
    )
    request = EndpointStateMappingRequest(
        native_context=context,
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        sampling_parameter_names=names,
        sampling_coordinates_11d=tuple(float(i) for i in range(11)),
        physical_parameters_by_name=values,
    )
    target_model = SimpleNamespace(
        initial_conditions={
            pybamm.Variable(EPS_N_NAME, domain="negative electrode"): pybamm.Scalar(0.5),
            pybamm.Variable(EPS_P_NAME, domain="positive electrode"): pybamm.Scalar(0.5),
            pybamm.Variable(
                CS_N_NAME, domain="negative particle",
                auxiliary_domains={"secondary": "negative electrode"},
            ): pybamm.Scalar(1.0),
            pybamm.Variable(
                CS_P_NAME, domain="positive particle",
                auxiliary_domains={"secondary": "positive electrode"},
            ): pybamm.Scalar(1.0),
        },
        set_initial_conditions_from=lambda *a, **k: None,
    )
    forward = SimpleNamespace(
        model=target_model,
        parameter_values={
            "Maximum concentration in negative electrode [mol.m-3]": 42102.0,
            "Maximum concentration in positive electrode [mol.m-3]": 50975.0,
            "Negative electrode porosity": 0.27,
            "Positive electrode porosity": 0.36,
            "Electrode height [m]": 0.1,
            "Electrode width [m]": 0.76,
            "Negative electrode thickness [m]": 85e-6,
            "Positive electrode thickness [m]": 72e-6,
            "Negative particle radius [m]": 7.5e-6,
            "Positive particle radius [m]": 3e-6,
        },
        solver=object(),
        var_pts={},
        material_volume_porosity_candidate=material_candidate,
        positive_current_candidate=positive_candidate,
    )
    return request, forward, SolidLithiumInventory


def _patch_corrected_state_dependencies(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.wetted_domain import SolidLithiumInventory

    monkeypatch.setattr(module, "extract_native_particle_fields", lambda *a, **k: object())
    monkeypatch.setattr(
        module,
        "project_native_particle_fields",
        lambda *a, **k: (
            SimpleNamespace(eps_s_after=np.array([0.6]), c_s_after_mol_m3=np.array([[1.0]])),
            SimpleNamespace(eps_s_after=np.array([0.55]), c_s_after_mol_m3=np.array([[2.0]])),
        ),
    )
    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)
    monkeypatch.setattr(
        module,
        "initialise_wetted_domain_from_state",
        lambda model, source, **kwargs: {
            "fraction_before": kwargs["fraction_before"],
            "fraction_after": kwargs["fraction_after"],
            "liquid_lithium_before_mol": kwargs["liquid_lithium_before_mol"],
            "liquid_lithium_after_mol": kwargs["liquid_lithium_after_mol"],
            "source_state_vectors_modified": False,
        },
        raising=False,
    )
    monkeypatch.setattr(module, "write_particle_initial_conditions", lambda *a, **k: None)
    monkeypatch.setattr(
        module,
        "extract_wetted_solid_lithium",
        lambda *a, **k: SolidLithiumInventory(
            0.09, 0.18, 0.009, 0.0018, 0.0027, 0.0036
        ),
    )
    monkeypatch.setattr(module, "build_consistent_endpoint_solution", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(module, "_last_scalar", lambda *a, **k: 1.0)


def test_corrected_state_provenance_retains_candidate_and_parameter_identity(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.wetted_domain import SolidLithiumInventory

    request, forward, _ = _corrected_state_fixture()
    _patch_corrected_state_dependencies(monkeypatch)
    inventory = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *a, **k: inventory)

    corrected = module.build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=0.8,
        seven_d_role="interval_posterior_mean",
    )

    provenance = corrected.provenance
    assert provenance["material_volume_porosity_candidate"] is True
    assert provenance["positive_current_candidate"] is True
    identity = provenance["source_model_identity"]
    assert identity["material_volume_porosity_candidate"] is True
    assert identity["positive_current_candidate"] is True
    assert provenance["sampling_parameter_names"] == list(request.sampling_parameter_names)
    assert provenance["sampling_coordinates_11d"] == list(request.sampling_coordinates_11d)
    assert dict(provenance["physical_parameters_by_name"]) == dict(request.physical_parameters_by_name)
    assert len(provenance["seven_d_physical_values"]) == 7
    assert provenance["seven_d_role"] == "interval_posterior_mean"
    assert provenance["mechanical_lam_increment_mol"] == pytest.approx(2.5e-7)
    assert provenance["state_kind"] == "explicit_endpoint_state_correction"
    assert corrected.provenance["domain_initialisation"]["fraction_before"] == pytest.approx(0.9)
    assert corrected.provenance["domain_initialisation"]["fraction_after"] == pytest.approx(0.8)


def test_corrected_state_rejects_material_candidate_mismatch(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    request, forward, _ = _corrected_state_fixture(material_candidate=False)
    _patch_corrected_state_dependencies(monkeypatch)
    forward.material_volume_porosity_candidate = True

    with pytest.raises(ValueError, match="material_volume_porosity_candidate"):
        module.build_endpoint_corrected_state(
            request,
            forward=forward,
            accessible_fraction=0.8,
        )


def test_corrected_state_applies_accepted_handoff_before_projection_and_preserves_source(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.wetted_domain import SolidLithiumInventory

    request, forward, _ = _corrected_state_fixture()
    source = request.native_context.native_solution
    source_inputs_before = dict(source.all_inputs[-1])
    source_y_before = source.all_ys[-1].copy()
    calls = []
    corrected_solution = SimpleNamespace(marker="corrected")
    raw_solid = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    projected_solid = SolidLithiumInventory(0.08, 0.17, 0.009, 0.0018, 0.0027, 0.0036)

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: calls.append("cache"))

    def fake_handoff(model, source_solution, **kwargs):
        calls.append("handoff")
        assert model is forward.model
        assert source_solution is source.last_state
        assert kwargs == {
            "fraction_before": 0.9,
            "fraction_after": 0.8,
            "liquid_lithium_before_mol": 1.0,
            "liquid_lithium_after_mol": 0.8,
        }
        return {
            "fraction_before": 0.9,
            "fraction_after": 0.8,
            "electrolyte_concentration_multiplier": (0.8 / 1.0) * (0.9 / 0.8),
            "source_state_vectors_modified": False,
        }

    def fake_extract(*args, **kwargs):
        calls.append("extract")
        return object()

    def fake_project(*args, **kwargs):
        calls.append("project")
        return (
            SimpleNamespace(eps_s_after=np.array([0.6]), c_s_after_mol_m3=np.array([[1.0]])),
            SimpleNamespace(eps_s_after=np.array([0.55]), c_s_after_mol_m3=np.array([[2.0]])),
        )

    def fake_write(*args, **kwargs):
        calls.append("write_particle_ics")

    def fake_consistent(*args, **kwargs):
        calls.append("consistent_t0")
        return corrected_solution

    def fake_solid(solution, **kwargs):
        return raw_solid if solution is source.last_state else projected_solid

    def fake_liquid(solution, name):
        return 1.0 if solution is source.last_state else 0.85

    monkeypatch.setattr(module, "initialise_wetted_domain_from_state", fake_handoff, raising=False)
    monkeypatch.setattr(module, "extract_native_particle_fields", fake_extract)
    monkeypatch.setattr(module, "project_native_particle_fields", fake_project)
    monkeypatch.setattr(module, "write_particle_initial_conditions", fake_write)
    monkeypatch.setattr(module, "build_consistent_endpoint_solution", fake_consistent)
    monkeypatch.setattr(module, "extract_wetted_solid_lithium", fake_solid)
    monkeypatch.setattr(module, "_last_scalar", fake_liquid)

    corrected = module.build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=0.8,
        seven_d_role="posterior_validation_draw",
    )

    assert calls == ["cache", "handoff", "extract", "project", "write_particle_ics", "consistent_t0"]
    assert source.all_inputs[-1] == source_inputs_before
    np.testing.assert_array_equal(source.all_ys[-1], source_y_before)
    assert corrected.solution is corrected_solution
    # This field remains the raw source snapshot for the existing 24D condition contract.
    assert corrected.inventories_before["negative_particles_mol"] == pytest.approx(0.1)
    assert corrected.provenance["inventories_after_handoff_before_projection"]["negative_particles_mol"] == pytest.approx(0.09)
    assert corrected.provenance["inventories_after_handoff_before_projection"]["accessible_pore_volume_m3"] == pytest.approx(8e-7)
    assert corrected.provenance["source_to_handoff_delta"]["electrolyte_lithium_mol"] == pytest.approx(-0.2)
    assert corrected.provenance["candidate_projection_delta"]["negative_particles_mol"] == pytest.approx(-0.01)
    assert corrected.provenance["candidate_projection_delta"]["electrolyte_lithium_mol"] == pytest.approx(0.05)
    assert corrected.delta_particle_lithium_mol == pytest.approx(-0.02)
    assert corrected.provenance["initialization_semantics"] == "accepted_handoff_then_particle_projection"


def test_same_fraction_handoff_still_applies_nonidentity_liquid_mix(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    request, forward, _ = _corrected_state_fixture(
        source_fraction=0.8,
        target_fraction=0.8,
        source_liquid=1.0,
        target_liquid=1.1,
    )
    _patch_corrected_state_dependencies(monkeypatch)
    observed = []

    def record_handoff(model, source, **kwargs):
        observed.append(dict(kwargs))
        return {"electrolyte_concentration_multiplier": 1.1}

    monkeypatch.setattr(module, "initialise_wetted_domain_from_state", record_handoff)
    corrected = module.build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=0.8,
    )

    assert observed == [{
        "fraction_before": 0.8,
        "fraction_after": 0.8,
        "liquid_lithium_before_mol": 1.0,
        "liquid_lithium_after_mol": 1.1,
    }]
    assert corrected.provenance["accepted_handoff"]["source_fraction"] == pytest.approx(0.8)
    assert corrected.provenance["accepted_handoff"]["target_fraction"] == pytest.approx(0.8)
    assert corrected.provenance["accepted_handoff"]["source_liquid_lithium_mol"] == pytest.approx(1.0)
    assert corrected.provenance["accepted_handoff"]["target_liquid_lithium_mol"] == pytest.approx(1.1)


def test_corrected_state_accepts_only_the_target_accessible_fraction_input(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    request, forward, _ = _corrected_state_fixture()
    _patch_corrected_state_dependencies(monkeypatch)
    corrected = module.build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=0.8,
        inputs={ACCESSIBLE_DOMAIN_INPUT: 0.8},
    )
    assert corrected.solution is not None


def test_corrected_state_rejects_conflicting_accessible_fraction_input_before_mapping(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    request, forward, _ = _corrected_state_fixture()
    _patch_corrected_state_dependencies(monkeypatch)
    initializer_calls = []
    monkeypatch.setattr(
        module,
        "initialise_wetted_domain_from_state",
        lambda *args, **kwargs: initializer_calls.append((args, kwargs)),
    )

    with pytest.raises(ValueError, match="accessible-domain input conflicts"):
        module.build_endpoint_corrected_state(
            request,
            forward=forward,
            accessible_fraction=0.8,
            inputs={ACCESSIBLE_DOMAIN_INPUT: 0.75},
        )

    assert initializer_calls == []


@pytest.mark.skipif(
    not os.environ.get("BETABATTERY_REAL_MODEL_TESTS"),
    reason="set BETABATTERY_REAL_MODEL_TESTS=1 to build the real coarse 7D DFN",
)
def test_real_coarse_model_corrected_state_is_consistent():
    import json
    from pathlib import Path

    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from identification_7d.prior import load_li2025_7d_prior
    from mscc_simulation.arbitrary_rpt_runner import _build_cell_rpt_11d_draw_from_coords
    from mscc_simulation.config import load_mscc_runtime_config
    from mscc_simulation.endpoint_initial_state import build_endpoint_corrected_state
    from mscc_simulation.endpoint_state import NativeEndpointContext
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine
    from mscc_simulation.wetted_domain import (
        ACCESSIBLE_DOMAIN_INPUT,
        SolidLithiumInventory,
        transfer_solid_to_dry_domain,
    )
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        WettedDomainHandoff,
        extract_wetted_solid_lithium,
    )

    root = Path(__file__).resolve().parents[1]
    sim_cfg, base_cfg, domain_cfg, _ = load_mscc_runtime_config(root=root)
    prior_cfg = load_prior_config(root / "configs/sbi_0p1c_prior.json")
    coords_11d = sample_prior(prior_cfg, 1, seed=0)[0][0]
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d, prior_config=prior_cfg, cell_id=1, rpt_cycle=200,
        protocol_history="MSCC", summary_meta={"summary_role": "prior_sample"},
    )
    mech = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    seven_d = [float(s.mode) for s in load_li2025_7d_prior()]
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw, mechanistic_state=mech, reservoir_state=res,
        seven_d_log10_values=seven_d, seven_d_role="explicit_prior_draw",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides={
            "Negative electrode volume change": PyBaMMFunctionHypothesis(
                graphite_volume_change_Ai2020, "PyBaMM OKane2022 Ai2020",
                "source_transfer_hypothesis", "Existing explicit volume-change transfer hypothesis.",
            )
        },
    )
    seed_cfg = domain_cfg["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        float(seed_cfg["accessible_fraction"]), float(seed_cfg["dry_pore_volume_m3"]),
        DryoutBoundary.from_seed(base_cfg["reservoir_state"]["values"]),
        SolidLithiumInventory(**seed_cfg["dry_solid_increment_mol"]),
    )
    solver_cfg = sim_cfg["solver"]
    engine = JouleMj1MSCCEngine(
        candidate=candidate,
        boundary=boundary,
        mechanical_lam_increment_mol=0.0,
        solver_factory=lambda: pybamm.IDAKLUSolver(rtol=float(solver_cfg["rtol"]), atol=float(solver_cfg["atol"])),
        var_pts=solver_cfg["var_pts"],
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        ec_partial_molar_volume_m3_mol=float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        max_step_duration=solver_cfg["max_step_duration"],
    )
    source_boundary = engine.boundary
    source_fraction = source_boundary.accessible_fraction
    target_fraction = source_fraction * 0.98
    source_solid = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    source_handoff = WettedDomainHandoff(
        source_fraction=source_fraction,
        target_fraction=source_fraction,
        source_liquid_lithium_mol=source_boundary.local.jelly_roll_lithium_mol,
        target_liquid_lithium_mol=source_boundary.local.jelly_roll_lithium_mol,
        target_pore_volume_m3=source_boundary.local.pore_volume_m3,
        target_solid_lithium=source_solid,
    )

    def make_forward(handoff):
        return JouleMj1WettedDomainForward(
            full_parameter_values=engine.parameter_values,
            log10_7d_parameters=engine.log10_7d_parameters,
            solver=engine.solver_factory(),
            handoff=handoff,
            amount_tolerance_mol=engine.amount_tolerance_mol,
            volume_tolerance_m3=engine.volume_tolerance_m3,
            max_step_duration=engine.max_step_duration,
            var_pts=engine.var_pts,
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
        )

    source_forward = make_forward(source_handoff)
    source_solution = build_consistent_endpoint_solution(
        source_forward.model,
        parameter_values=source_forward.parameter_values,
        solver=source_forward.solver,
        var_pts=source_forward.var_pts,
        inputs={ACCESSIBLE_DOMAIN_INPUT: source_boundary.accessible_fraction},
    )
    source_input_before = dict(source_solution.all_inputs[-1])
    source_y_before = source_solution.all_ys[-1].copy()
    source_liquid = float(
        source_solution["Total lithium in electrolyte [mol]"].entries[-1]
    )
    target_liquid = source_liquid * 0.99
    source_fraction_value = source_solution.all_inputs[-1][ACCESSIBLE_DOMAIN_INPUT]
    source_fraction = float(
        source_fraction_value.item()
        if hasattr(source_fraction_value, "item")
        else source_fraction_value
    )
    source_wet_solid = extract_wetted_solid_lithium(
        source_solution.last_state, lithium_per_sei_mole=2.0
    )
    transfer = transfer_solid_to_dry_domain(
        source_wet_solid,
        source_boundary.dry_solid_increment,
        fraction_before=source_fraction,
        fraction_after=target_fraction,
    )
    target_pore = source_boundary.local.pore_volume_m3 * (target_fraction / source_fraction)
    target_handoff = WettedDomainHandoff(
        source_fraction=source_fraction,
        target_fraction=target_fraction,
        source_liquid_lithium_mol=source_liquid,
        target_liquid_lithium_mol=target_liquid,
        target_pore_volume_m3=target_pore,
        target_solid_lithium=transfer.wetted,
    )
    target_boundary = AccessibleDomainBoundary(
        accessible_fraction=target_fraction,
        dry_pore_volume_m3=source_boundary.dry_pore_volume_m3
        + source_boundary.local.pore_volume_m3 - target_pore,
        local=DryoutBoundary(
            pore_volume_m3=target_pore,
            jelly_roll_liquid_volume_m3=target_pore,
            reservoir_volume_m3=max(source_boundary.local.reservoir_volume_m3, 1e-9),
            jelly_roll_lithium_mol=target_liquid,
            jelly_roll_ec_mol=source_boundary.local.jelly_roll_ec_mol,
            reservoir_lithium_mol=source_boundary.local.reservoir_lithium_mol
            + source_liquid - target_liquid,
            reservoir_ec_mol=source_boundary.local.reservoir_ec_mol,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=transfer.dry_increment,
    )
    target_forward = make_forward(target_handoff)
    parameters = source_forward.parameter_values
    eps_n = float(parameters["Negative electrode active material volume fraction"])
    eps_p = float(parameters["Positive electrode active material volume fraction"])
    theta_n = float(parameters["Initial concentration in negative electrode [mol.m-3]"]) / float(
        parameters["Maximum concentration in negative electrode [mol.m-3]"]
    )
    theta_p = float(parameters["Initial concentration in positive electrode [mol.m-3]"]) / float(
        parameters["Maximum concentration in positive electrode [mol.m-3]"]
    )
    names = (
        "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
    )
    values = {name: 1.0 for name in names}
    values.update({
        "eps_s_n": eps_n * 0.95,
        "eps_s_p": eps_p * 0.95,
        "theta_n_init": theta_n * 1.02,
        "theta_p_init": theta_p * 1.02,
    })
    context = NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member=None,
        native_solution=source_solution.last_state,
        boundary=target_boundary,
        mechanical_lam_increment_mol=0.0,
        pending_handoff=target_handoff,
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=0.0,
        seven_d_log10_values=engine.log10_7d_parameters,
        sei_reference_thickness_m=float(parameters["Initial SEI thickness [m]"]),
        source_state_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "pybamm_solution",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={"source": "real-model fixture"},
    )
    request = EndpointStateMappingRequest(
        native_context=context,
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        sampling_parameter_names=names,
        sampling_coordinates_11d=tuple(float(i) for i in range(11)),
        physical_parameters_by_name=values,
    )

    corrected = build_endpoint_corrected_state(
        request,
        forward=target_forward,
        accessible_fraction=target_fraction,
        seven_d_role="interval_posterior_mean",
    )

    assert corrected.solution is not None
    assert np.isfinite(corrected.delta_particle_lithium_mol)
    assert source_solution.all_inputs[-1] == source_input_before
    np.testing.assert_array_equal(source_solution.all_ys[-1], source_y_before)
    corrected_fraction_value = corrected.solution.all_inputs[-1][ACCESSIBLE_DOMAIN_INPUT]
    corrected_fraction = float(
        corrected_fraction_value.item()
        if hasattr(corrected_fraction_value, "item")
        else corrected_fraction_value
    )
    source_fraction_after_value = source_solution.all_inputs[-1][ACCESSIBLE_DOMAIN_INPUT]
    source_fraction_after = float(
        source_fraction_after_value.item()
        if hasattr(source_fraction_after_value, "item")
        else source_fraction_after_value
    )
    assert corrected_fraction == pytest.approx(target_fraction)
    assert source_fraction_after == pytest.approx(source_fraction)
    assert corrected.provenance["domain_initialisation"]["fraction_before"] == pytest.approx(
        source_fraction
    )
    assert corrected.provenance["domain_initialisation"]["fraction_after"] == pytest.approx(
        target_fraction
    )
    assert corrected.provenance["domain_initialisation"][
        "electrolyte_concentration_multiplier"
    ] == pytest.approx((target_liquid / source_liquid) * (source_fraction / target_fraction))
    assert corrected.provenance["material_volume_porosity_candidate"] is True
    assert corrected.provenance["positive_current_candidate"] is True
    assert corrected.provenance["sampling_coordinates_11d"] == list(request.sampling_coordinates_11d)
    assert corrected.provenance["seven_d_role"] == "interval_posterior_mean"


def test_consistent_solution_uses_simulation_built_model_attribute(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    monkeypatch.setattr(module, "cache_physical_state", lambda solution: None)

    built = object()

    class Solver:
        def set_up(self, model, inputs=None):
            self.set_up_model = model

        def calculate_consistent_state(self, model, time, inputs):
            return [np.array([[1.0]])]

    class Solution:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    solver = Solver()
    simulation = SimpleNamespace(built_model=built, build=lambda: None)
    solution = build_consistent_endpoint_solution(
        object(),
        parameter_values=object(),
        solver=solver,
        var_pts={},
        inputs={},
        simulation_factory=lambda model, **kwargs: simulation,
        solution_factory=Solution,
    )

    assert solver.set_up_model is built
    assert solution.args[2][0] is built


def test_endpoint_rpt_orchestration_propagates_non_200_rpt_cycle(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    observed = []
    rpt_record = {
        "status": "completed",
        "batches": [
            {
                "forward": {
                    "step_results": [
                        {
                            "discharge_capacity_ah": [0.0, 0.15, 0.30],
                            "terminal_voltage_v": [4.2, 3.6, 2.5],
                        }
                    ]
                }
            }
        ],
        "continuation_solution": object(),
        "final_boundary": object(),
        "final_handoff": object(),
        "mechanical_lam_increment_mol": 2.5e-7,
        "completed_model_time_s": 500.0,
        "continuation_state_provenance": {
            "cell_id": 8,
            "rpt_cycle": 300,
            "completed_event": "rpt300_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
    }

    monkeypatch.setattr(
        module,
        "build_endpoint_corrected_state",
        lambda req, **k: SimpleNamespace(
            solution=object(),
            provenance={"source_model_time_s": 1000.0, "rpt_cycle": 300},
        ),
    )

    def fake_rpt(**kwargs):
        observed.append(kwargs["rpt_cycle"])
        return rpt_record

    monkeypatch.setattr(module, "run_nominal_rpt", fake_rpt)
    monkeypatch.setattr(
        mscc_runtime.JouleMj1MSCCEngine,
        "from_rpt_endpoint",
        staticmethod(lambda **k: "engine-300"),
    )

    result = mscc_runtime.run_endpoint_rpt_and_prepare(
        SimpleNamespace(
            native_context=SimpleNamespace(rpt_cycle=300),
            observation_qv=np.zeros((100, 2), dtype=np.float32),
        ),
        forward=object(),
        accessible_fraction=0.9,
        reference={},
        rpt_run_kwargs={"boundary": object()},
        engine_kwargs={"candidate": object()},
    )

    assert result["status"] == "completed"
    assert result["engine"] == "engine-300"
    assert observed == [300]

    summary_no_obs = module.compute_0p1c_qv_summary(
        rpt_record["batches"][0]["forward"]["step_results"], None
    )
    assert summary_no_obs["status"] == "completed"
    assert summary_no_obs["model_capacity_ah"] == pytest.approx(0.30)
    assert summary_no_obs["encoded_qv_rmse"] is None
    assert summary_no_obs["observed_encoded_qv"] is None


def test_run_bol_rpt_and_prepare_initializes_engine_at_rpt_zero(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module

    seen: list[dict[str, Any]] = []
    rpt_record = {
        "status": "completed",
        "batches": [
            {
                "forward": {
                    "step_results": [
                        {
                            "discharge_capacity_ah": np.array([0.0, 1.75, 3.45]),
                            "terminal_voltage_v": np.array([4.20, 3.70, 2.50]),
                        }
                    ]
                }
            }
        ],
        "continuation_solution": object(),
        "final_boundary": object(),
        "final_handoff": object(),
        "mechanical_lam_increment_mol": 0.0,
        "completed_model_time_s": 1200.0,
        "continuation_state_provenance": {
            "cell_id": 77,
            "rpt_cycle": 0,
            "completed_event": "rpt0_two_mode_protocol_complete",
            "state_kind": "pybamm_solution",
        },
    }

    def fake_nominal_rpt(**kwargs):
        seen.append(dict(kwargs))
        return rpt_record

    monkeypatch.setattr(
        mscc_runtime.JouleMj1MSCCEngine,
        "from_rpt_endpoint",
        staticmethod(lambda **kw: {"engine_anchor": kw["zero_anchor_discharge_capacity_ah"], "candidate": kw["candidate"]}),
    )

    out = mscc_runtime.run_bol_rpt_and_prepare(
        cell_id=77,
        rpt_cycle=0,
        reference={"reference_id": "custom_ref"},
        observation_qv=None,
        candidate="cand_obj",
        boundary="boundary_obj",  # type: ignore[arg-type]
        handoff="handoff_obj",  # type: ignore[arg-type]
        mechanical_lam_increment_mol=0.0,
        rpt_run_kwargs={"full_parameter_values": {}},
        engine_kwargs={},
        nominal_rpt_runner=fake_nominal_rpt,
    )
    assert out["status"] == "completed"
    assert out["anchor"] == pytest.approx(3.45)
    assert out["engine"] == {"engine_anchor": pytest.approx(3.45), "candidate": "cand_obj"}
    assert seen[0]["anchor_at_0p1c_discharge"] is True
    assert seen[0]["starting_solution"] is None
    assert seen[0]["starting_state_provenance"]["rpt_cycle"] == 0

    failed = mscc_runtime.run_bol_rpt_and_prepare(
        cell_id=77,
        rpt_cycle=0,
        reference={"reference_id": "custom_ref"},
        observation_qv=None,
        candidate="cand_obj",
        boundary="boundary_obj",  # type: ignore[arg-type]
        handoff="handoff_obj",  # type: ignore[arg-type]
        mechanical_lam_increment_mol=0.0,
        rpt_run_kwargs={},
        engine_kwargs={},
        nominal_rpt_runner=lambda **kw: {"status": "rpt_failed", "failure_message": "boom"},
    )
    assert failed["status"] == "rpt_failed"
    assert failed["failure_message"] == "boom"


def test_interval_candidate_rebind_updates_pore_volume_and_preserves_lithium(monkeypatch):
    import mscc_simulation.endpoint_initial_state as module
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(
        negative_particles_mol=0.10,
        positive_particles_mol=0.03,
        planar_sei_mol=1e-4,
        crack_sei_mol=2e-4,
        plated_mol=3e-5,
        dead_mol=4e-5,
    )
    boundary = AccessibleDomainBoundary(
        accessible_fraction=0.8,
        dry_pore_volume_m3=1e-7,
        local=DryoutBoundary(
            pore_volume_m3=4e-6,
            jelly_roll_liquid_volume_m3=4e-6,
            reservoir_volume_m3=1e-9,
            jelly_roll_lithium_mol=0.004,
            jelly_roll_ec_mol=0.018,
            reservoir_lithium_mol=1e-6,
            reservoir_ec_mol=1e-5,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    handoff = WettedDomainHandoff(
        source_fraction=0.82,
        target_fraction=0.8,
        source_liquid_lithium_mol=0.0042,
        target_liquid_lithium_mol=0.004,
        target_pore_volume_m3=4e-6,
        target_solid_lithium=solid,
    )
    domain_call = {}
    monkeypatch.setattr(
        module,
        "initialise_wetted_domain_from_state",
        lambda *args, **kwargs: domain_call.update(kwargs) or {"mapped": True},
    )
    monkeypatch.setattr(
        module,
        "evaluate_wetted_initial_state",
        lambda *args, **kwargs: {"accessible_pore_volume_m3": 3.9989e-6},
    )

    target_boundary, target_handoff, evidence = module._rebind_engine_handoff_to_candidate(
        boundary,
        handoff,
        candidate_forward=SimpleNamespace(
            model=object(), parameter_values=object(), solver=object(), var_pts={}
        ),
        source_solution=object(),
    )

    assert domain_call["fraction_before"] == handoff.source_fraction
    assert domain_call["fraction_after"] == handoff.target_fraction
    assert target_boundary.local.pore_volume_m3 == pytest.approx(3.9989e-6)
    assert target_boundary.local.jelly_roll_liquid_volume_m3 == pytest.approx(3.9989e-6)
    assert target_boundary.dry_pore_volume_m3 == boundary.dry_pore_volume_m3
    assert target_boundary.local.jelly_roll_lithium_mol == boundary.local.jelly_roll_lithium_mol
    assert target_handoff.target_pore_volume_m3 == pytest.approx(3.9989e-6)
    assert target_handoff.source_fraction == handoff.source_fraction
    assert target_handoff.target_fraction == handoff.target_fraction
    assert target_handoff.source_liquid_lithium_mol == handoff.source_liquid_lithium_mol
    assert target_handoff.target_liquid_lithium_mol == handoff.target_liquid_lithium_mol
    assert target_handoff.target_solid_lithium == solid
    assert evidence["pore_volume_delta_m3"] == pytest.approx(-1.1e-9)
