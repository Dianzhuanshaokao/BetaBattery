from __future__ import annotations

import os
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
    import degradation.joule_mj1_endpoint_initial_state as module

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
    monkeypatch.setattr(module.JouleMj1MSCCEngine, "from_rpt_endpoint", staticmethod(fake_engine))

    result = module.run_endpoint_rpt_and_prepare(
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
    import degradation.joule_mj1_endpoint_initial_state as module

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
        module.JouleMj1MSCCEngine, "from_rpt_endpoint",
        staticmethod(lambda **k: pytest.fail("engine must not be built after RPT failure")),
    )

    result = module.run_endpoint_rpt_and_prepare(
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
    import degradation.joule_mj1_endpoint_initial_state as module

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
    import degradation.joule_mj1_endpoint_initial_state as module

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
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary
    from degradation.joule_mj1_wetted_domain_forward import WettedDomainHandoff
    import degradation.joule_mj1_endpoint_initial_state as module

    source_solid = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    handoff = WettedDomainHandoff(1.0, 1.0, 1.0, 1.0, 1e-6, source_solid)
    boundary = AccessibleDomainBoundary(
        1.0,
        0.0,
        DryoutBoundary(1e-6, 1e-6, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0),
        SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    corrected = SimpleNamespace(
        solution=object(),
        provenance={"source_model_time_s": 0.0},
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
        return rpt_record

    def fake_engine(**kwargs):
        return object()

    monkeypatch.setattr(module, "build_endpoint_corrected_state", fake_corrected)
    monkeypatch.setattr(module, "evaluate_wetted_initial_state", fake_audit)
    monkeypatch.setattr(module, "corrected_spatial_averages", nullcontext)
    monkeypatch.setattr(module, "run_nominal_rpt", fake_rpt)
    monkeypatch.setattr(module.JouleMj1MSCCEngine, "from_rpt_endpoint", staticmethod(fake_engine))

    result = module.run_endpoint_rpt_and_prepare(
        SimpleNamespace(observation_qv=np.zeros((100, 2), dtype=np.float32)),
        forward=SimpleNamespace(
            model=object(), parameter_values={}, solver=object(), var_pts={}
        ),
        accessible_fraction=1.0,
        reference={},
        rpt_run_kwargs={"handoff": handoff, "boundary": boundary},
        engine_kwargs={"candidate": object()},
    )

    carried = captured[0]
    assert carried.target_solid_lithium.negative_particles_mol == pytest.approx(0.11)
    assert carried.target_solid_lithium.positive_particles_mol == pytest.approx(0.21)
    assert carried.target_solid_lithium.planar_sei_mol == pytest.approx(0.01)
    assert carried.target_solid_lithium.crack_sei_mol == pytest.approx(0.002)
    assert carried.target_solid_lithium.plated_mol == pytest.approx(0.003)
    assert carried.target_solid_lithium.dead_mol == pytest.approx(0.004)
    assert carried.source_liquid_lithium_mol == pytest.approx(1.2)
    assert carried.target_liquid_lithium_mol == pytest.approx(1.2)
    assert carried.target_pore_volume_m3 == pytest.approx(2e-6)
    assert result["corrected_handoff_delta"]["negative_particles_mol"] == pytest.approx(0.01)
    assert result["corrected_handoff_delta"]["positive_particles_mol"] == pytest.approx(0.01)
    assert result["corrected_handoff_delta"]["electrolyte_lithium_mol"] == pytest.approx(0.2)
    assert result["corrected_handoff_delta"]["pore_volume_m3"] == pytest.approx(1e-6)


def _corrected_state_fixture(material_candidate=True, positive_candidate=True):
    from degradation.joule_mj1_endpoint_state import NativeEndpointContext
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory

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
        all_inputs=[{}],
    )
    context = NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member=None,
        native_solution=source,
        boundary=object(),
        mechanical_lam_increment_mol=2.5e-7,
        pending_handoff=object(),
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
    import degradation.joule_mj1_endpoint_initial_state as module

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
    monkeypatch.setattr(module, "build_consistent_endpoint_solution", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(module, "_last_scalar", lambda *a, **k: 1.0)


def test_corrected_state_provenance_retains_candidate_and_parameter_identity(monkeypatch):
    import degradation.joule_mj1_endpoint_initial_state as module
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory

    request, forward, _ = _corrected_state_fixture()
    _patch_corrected_state_dependencies(monkeypatch)
    inventory = SolidLithiumInventory(0.1, 0.2, 0.01, 0.002, 0.003, 0.004)
    monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *a, **k: inventory)

    corrected = module.build_endpoint_corrected_state(
        request,
        forward=forward,
        accessible_fraction=1.0,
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


def test_corrected_state_rejects_material_candidate_mismatch(monkeypatch):
    import degradation.joule_mj1_endpoint_initial_state as module

    request, forward, _ = _corrected_state_fixture(material_candidate=False)
    _patch_corrected_state_dependencies(monkeypatch)
    forward.material_volume_porosity_candidate = True

    with pytest.raises(ValueError, match="material_volume_porosity_candidate"):
        module.build_endpoint_corrected_state(
            request,
            forward=forward,
            accessible_fraction=1.0,
        )


@pytest.mark.skipif(
    not os.environ.get("BETABATTERY_REAL_MODEL_TESTS"),
    reason="set BETABATTERY_REAL_MODEL_TESTS=1 to build the real coarse 7D DFN",
)
def test_real_coarse_model_corrected_state_is_consistent():
    import json
    from pathlib import Path

    from degradation.joule_mj1_endpoint_initial_state import build_endpoint_corrected_state
    from degradation.joule_mj1_endpoint_state import NativeEndpointContext
    from degradation.joule_mj1_mscc_inputs import build_mscc_engine_factory
    from degradation.joule_mj1_wetted_domain import (
        ACCESSIBLE_DOMAIN_INPUT,
        SolidLithiumInventory,
    )
    from degradation.joule_mj1_wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        WettedDomainHandoff,
    )

    root = Path(__file__).resolve().parents[1]
    config = json.loads(
        (root / "configs" / "joule_mj1_mscc_cell1_rpt200.json").read_text(encoding="utf-8")
    )
    factory, _ = build_mscc_engine_factory(
        config,
        project_root=root,
        data_root=root / "data",
        results_root=root / "results",
    )
    engine = factory()
    boundary = engine.boundary
    handoff = WettedDomainHandoff(
        source_fraction=boundary.accessible_fraction,
        target_fraction=boundary.accessible_fraction,
        source_liquid_lithium_mol=boundary.local.jelly_roll_lithium_mol,
        target_liquid_lithium_mol=boundary.local.jelly_roll_lithium_mol,
        target_pore_volume_m3=boundary.local.pore_volume_m3,
        target_solid_lithium=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )

    def make_forward():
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

    source_forward = make_forward()
    source_solution = build_consistent_endpoint_solution(
        source_forward.model,
        parameter_values=source_forward.parameter_values,
        solver=source_forward.solver,
        var_pts=source_forward.var_pts,
        inputs={ACCESSIBLE_DOMAIN_INPUT: boundary.accessible_fraction},
    )
    target_forward = make_forward()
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
        boundary=boundary,
        mechanical_lam_increment_mol=0.0,
        pending_handoff=handoff,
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
        accessible_fraction=boundary.accessible_fraction,
        seven_d_role="interval_posterior_mean",
    )

    assert corrected.solution is not None
    assert np.isfinite(corrected.delta_particle_lithium_mol)
    assert corrected.provenance["material_volume_porosity_candidate"] is True
    assert corrected.provenance["positive_current_candidate"] is True
    assert corrected.provenance["sampling_coordinates_11d"] == list(request.sampling_coordinates_11d)
    assert corrected.provenance["seven_d_role"] == "interval_posterior_mean"


def test_consistent_solution_uses_simulation_built_model_attribute(monkeypatch):
    import degradation.joule_mj1_endpoint_initial_state as module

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
