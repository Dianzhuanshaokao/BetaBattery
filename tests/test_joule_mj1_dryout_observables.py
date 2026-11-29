"""Tests for spatial-product solid lithium integration in wetted/dry-out ledgers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from mscc_simulation.dryout_bridge import DryoutBoundary, advance_dryout_boundary
from mscc_simulation.dryout_observables import (
    extract_joule_mj1_dryout_observables,
    extract_metal_porosity_reference_profile,
)
from mscc_simulation.graphite_mechanics_diagnostic import (
    build_e2_task_specs,
    build_graphite_lam_diagnostic_spec,
    install_graphite_volume_stress_submodel,
)
from mscc_simulation.porosity import replace_material_volume_porosity_submodel
from mscc_simulation.positive_current import replace_positive_current_submodel
from mscc_simulation.spatial_average import corrected_spatial_averages
from mscc_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory
from mscc_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward,
    WettedDomainHandoff,
    build_registered_idaklu_solver,
    evaluate_wetted_initial_state,
    extract_wetted_solid_lithium,
)


def _heterogeneous_solid_model(*, fraction: float = 0.9, nonuniform_weights: tuple[float, ...] | None = None):
    x_n = pybamm.SpatialVariable("x_n", domain=["negative electrode"], coord_sys="cartesian")
    x_s = pybamm.SpatialVariable("x_s", domain=["separator"], coord_sys="cartesian")
    x_p = pybamm.SpatialVariable("x_p", domain=["positive electrode"], coord_sys="cartesian")
    r_n = pybamm.SpatialVariable("r_n", domain=["negative particle"], coord_sys="spherical polar")
    r_p = pybamm.SpatialVariable("r_p", domain=["positive particle"], coord_sys="spherical polar")

    eps_n_var = pybamm.Variable("Negative electrode active material volume fraction", domain="negative electrode")
    eps_p_var = pybamm.Variable("Positive electrode active material volume fraction", domain="positive electrode")
    c_n = pybamm.Variable(
        "c_n",
        domain="negative particle",
        auxiliary_domains={"secondary": "negative electrode"},
    )
    c_p = pybamm.Variable(
        "c_p",
        domain="positive particle",
        auxiliary_domains={"secondary": "positive electrode"},
    )
    sei_n = pybamm.Variable("sei_n", domain="negative electrode")
    sei_cracks = pybamm.Variable("sei_cracks", domain="negative electrode")
    plating_n = pybamm.Variable(
        "Negative lithium plating concentration [mol.m-3]",
        domain="negative electrode",
    )
    dead_n = pybamm.Variable(
        "Negative dead lithium concentration [mol.m-3]",
        domain="negative electrode",
    )

    eps_n_profile = 0.55 + 0.15 * pybamm.cos(np.pi * x_n / L_N)
    xi_p = (x_p - (L_N + L_S)) / L_P
    eps_p_profile = 0.50 + 0.10 * pybamm.cos(np.pi * xi_p)
    c_n_init = 20000.0 * (1.0 + 0.3 * pybamm.cos(np.pi * x_n / L_N))
    c_p_init = 25000.0 * (1.0 - 0.2 * pybamm.cos(np.pi * xi_p))

    # Mean of cos(pi * xi) is identically zero on any mesh over xi in [0, 1],
    # so d(eps * c)/dt = amp * cos(...) conserves <eps * c> while
    # eps and c become increasingly correlated, creating covariance drift
    # if solid lithium uses <eps> * <c>.
    source_n = pybamm.PrimaryBroadcast(5000.0 * pybamm.cos(np.pi * x_n / L_N), "negative particle") / pybamm.PrimaryBroadcast(eps_n_var, "negative particle")
    source_p = pybamm.PrimaryBroadcast(4000.0 * pybamm.cos(np.pi * xi_p), "positive particle") / pybamm.PrimaryBroadcast(eps_p_var, "positive particle")

    model = pybamm.BaseModel()
    model.rhs = {
        eps_n_var: pybamm.Scalar(0.0),
        eps_p_var: pybamm.Scalar(0.0),
        c_n: source_n,
        c_p: source_p,
        sei_n: pybamm.Scalar(0.0),
        sei_cracks: pybamm.Scalar(0.0),
        plating_n: pybamm.Scalar(0.0),
        dead_n: pybamm.Scalar(0.0),
    }
    model.initial_conditions = {
        eps_n_var: eps_n_profile,
        eps_p_var: eps_p_profile,
        c_n: pybamm.PrimaryBroadcast(c_n_init, "negative particle"),
        c_p: pybamm.PrimaryBroadcast(c_p_init, "positive particle"),
        sei_n: pybamm.Scalar(10.0),
        sei_cracks: pybamm.Scalar(2.0),
        plating_n: pybamm.Scalar(0.5),
        dead_n: pybamm.Scalar(0.25),
    }

    f_in = pybamm.InputParameter(ACCESSIBLE_DOMAIN_INPUT)
    v_n = AREA * L_N * f_in
    v_p = AREA * L_P * f_in

    # Deliberately populate PyBaMM's buggy product-of-averages formula on the model
    # to mirror a model constructed outside corrected_spatial_averages().
    buggy_neg = v_n * pybamm.x_average(eps_n_var) * pybamm.x_average(pybamm.r_average(c_n))
    buggy_pos = v_p * pybamm.x_average(eps_p_var) * pybamm.x_average(pybamm.r_average(c_p))

    eps_por_n = pybamm.PrimaryBroadcast(pybamm.Scalar(0.27), "negative electrode")
    eps_por_s = pybamm.PrimaryBroadcast(pybamm.Scalar(0.393), "separator")
    eps_por_p = pybamm.PrimaryBroadcast(pybamm.Scalar(0.36), "positive electrode")

    li_elec = f_in * AREA * pybamm.Scalar(1200.0) * (
        L_N * pybamm.Scalar(0.27) + L_S * pybamm.Scalar(0.393) + L_P * pybamm.Scalar(0.36)
    )
    model.variables = {
        ACCESSIBLE_DOMAIN_INPUT: f_in,
        "Negative electrode active material volume fraction": eps_n_var,
        "Positive electrode active material volume fraction": eps_p_var,
        "R-averaged negative particle concentration [mol.m-3]": pybamm.r_average(c_n),
        "R-averaged positive particle concentration [mol.m-3]": pybamm.r_average(c_p),
        "Total lithium in negative electrode [mol]": buggy_neg,
        "Total lithium in positive electrode [mol]": buggy_pos,
        "Total lithium in particles [mol]": buggy_neg + buggy_pos,
        "Total lithium in electrolyte [mol]": li_elec,
        "Total lithium lost [mol]": pybamm.Scalar(0.0),
        "Total lithium lost to side reactions [mol]": pybamm.Scalar(0.0),
        "Loss of lithium to negative SEI [mol]": pybamm.Scalar(0.0),
        "Loss of lithium to negative SEI on cracks [mol]": pybamm.Scalar(0.0),
        "Loss of lithium to negative lithium plating [mol]": pybamm.Scalar(0.0),
        "Loss of lithium due to loss of active material in negative electrode [mol]": pybamm.Scalar(0.0),
        "Loss of lithium due to loss of active material in positive electrode [mol]": pybamm.Scalar(0.0),
        "X-averaged negative electrode porosity": pybamm.x_average(eps_por_n),
        "X-averaged separator porosity": pybamm.x_average(eps_por_s),
        "X-averaged positive electrode porosity": pybamm.x_average(eps_por_p),
        "X-averaged negative SEI concentration [mol.m-3]": pybamm.x_average(sei_n),
        "X-averaged negative SEI on cracks concentration [mol.m-3]": pybamm.x_average(sei_cracks),
        "X-averaged negative lithium plating concentration [mol.m-3]": pybamm.x_average(plating_n),
        "Negative lithium plating concentration [mol.m-3]": plating_n,
        "X-averaged negative dead lithium concentration [mol.m-3]": pybamm.x_average(dead_n),
        "Negative dead lithium concentration [mol.m-3]": dead_n,
        "Ratio of lithium moles to SEI moles": pybamm.Scalar(2.0),
    }

    geom = pybamm.Geometry({
        "negative electrode": {x_n: {"min": 0.0, "max": L_N}},
        "separator": {x_s: {"min": L_N, "max": L_N + L_S}},
        "positive electrode": {x_p: {"min": L_N + L_S, "max": L_N + L_S + L_P}},
        "negative particle": {r_n: {"min": 0.0, "max": 1.0}},
        "positive particle": {r_p: {"min": 0.0, "max": 1.0}},
    })
    if nonuniform_weights is not None:
        edges_n = np.concatenate([[0.0], np.cumsum(nonuniform_weights)]) * L_N
        edges_p = np.concatenate([[0.0], np.cumsum(nonuniform_weights)]) * L_P
        edges_p = L_N + L_S + edges_p
        class _NonUniformSubMeshN(pybamm.SubMesh1D):
            def __init__(self, lims, npts):
                super().__init__(edges_n, "cartesian")
        class _NonUniformSubMeshP(pybamm.SubMesh1D):
            def __init__(self, lims, npts):
                super().__init__(edges_p, "cartesian")
        submeshes = {
            "negative electrode": _NonUniformSubMeshN,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": _NonUniformSubMeshP,
            "negative particle": pybamm.Uniform1DSubMesh,
            "positive particle": pybamm.Uniform1DSubMesh,
        }
        n_pts = len(nonuniform_weights)
    else:
        submeshes = {
            "negative electrode": pybamm.Uniform1DSubMesh,
            "separator": pybamm.Uniform1DSubMesh,
            "positive electrode": pybamm.Uniform1DSubMesh,
            "negative particle": pybamm.Uniform1DSubMesh,
            "positive particle": pybamm.Uniform1DSubMesh,
        }
        n_pts = 5

    var_pts = {x_n: n_pts, x_s: 3, x_p: n_pts, r_n: 3, r_p: 3}
    spatial_methods = {
        "negative electrode": pybamm.FiniteVolume(),
        "separator": pybamm.FiniteVolume(),
        "positive electrode": pybamm.FiniteVolume(),
        "negative particle": pybamm.FiniteVolume(),
        "positive particle": pybamm.FiniteVolume(),
    }
    sim = pybamm.Simulation(
        model,
        geometry=geom,
        submesh_types=submeshes,
        var_pts=var_pts,
        spatial_methods=spatial_methods,
        solver=pybamm.CasadiSolver(),
    )
    sol = sim.solve([0.0, 1.0], inputs={ACCESSIBLE_DOMAIN_INPUT: fraction})
    param = pybamm.ParameterValues({
        "Negative electrode thickness [m]": L_N,
        "Separator thickness [m]": L_S,
        "Positive electrode thickness [m]": L_P,
        "Electrode height [m]": AREA,
        "Electrode width [m]": 1.0,
        "Ratio of lithium moles to SEI moles": 2.0,
    })
    # Attach default metadata expected by Simulation inside evaluate_wetted_initial_state
    model._default_geometry = geom
    return model, param, sim.solver, var_pts, sol, submeshes


def _manual_solid_li(sol, *, fraction: float, weights_n=None, weights_p=None):
    eps_n = np.asarray(sol["Negative electrode active material volume fraction"].entries, dtype=float)
    c_n = np.asarray(sol["R-averaged negative particle concentration [mol.m-3]"].entries, dtype=float)
    eps_p = np.asarray(sol["Positive electrode active material volume fraction"].entries, dtype=float)
    c_p = np.asarray(sol["R-averaged positive particle concentration [mol.m-3]"].entries, dtype=float)
    wn = np.full(eps_n.shape[0], 1.0 / eps_n.shape[0]) if weights_n is None else np.asarray(weights_n, float)
    wp = np.full(eps_p.shape[0], 1.0 / eps_p.shape[0]) if weights_p is None else np.asarray(weights_p, float)
    neg = AREA * L_N * fraction * (wn[:, None] * eps_n * c_n).sum(axis=0)
    pos = AREA * L_P * fraction * (wp[:, None] * eps_p * c_p).sum(axis=0)
    return neg, pos


def test_extract_dryout_observables_uses_exact_spatial_product():
    fraction = 0.9
    *_, sol, _ = _heterogeneous_solid_model(fraction=fraction)
    neg, pos = _manual_solid_li(sol, fraction=fraction)

    # Confirm the PyBaMM scalar product-of-averages really drifted here.
    buggy = np.asarray(sol["Total lithium in particles [mol]"].entries, dtype=float)
    assert abs((buggy[-1] - buggy[0]) - (neg[-1] + pos[-1] - neg[0] - pos[0])) > 1e-4

    observables = extract_joule_mj1_dryout_observables(sol)
    p0, p1 = observables["endpoint_values"]["particle_lithium_mol"]
    assert p0 == pytest.approx(float(neg[0] + pos[0]), rel=0, abs=1e-13)
    assert p1 == pytest.approx(float(neg[-1] + pos[-1]), rel=0, abs=1e-13)
    assert abs(observables["lithium_balance_diagnostics_mol"]["inventory_vs_side_reactions_plus_lam_residual"]) < 1e-11


def test_extract_wetted_solid_lithium_handles_spatial_product_and_snapshot_cache():
    fraction = 0.85
    *_, sol, _ = _heterogeneous_solid_model(fraction=fraction)
    neg, pos = _manual_solid_li(sol, fraction=fraction)

    solid = extract_wetted_solid_lithium(sol, lithium_per_sei_mole=2.0)
    assert solid.negative_particles_mol == pytest.approx(float(neg[-1]), rel=0, abs=1e-13)
    assert solid.positive_particles_mol == pytest.approx(float(pos[-1]), rel=0, abs=1e-13)

    # Emulate native_state.pkl's last_state where _variables holds SimpleNamespace(data=...)
    # for eps_s (1D snapshot) while R-averaged c_s evaluates from the pickled model.
    last_state = sol.last_state
    for key in (
        "Negative electrode active material volume fraction",
        "Positive electrode active material volume fraction",
    ):
        arr = np.asarray(last_state[key].entries, dtype=float).reshape(-1)
        last_state.data[key] = arr
        last_state._variables[key] = SimpleNamespace(data=arr)

    solid_snap = extract_wetted_solid_lithium(last_state, lithium_per_sei_mole=2.0)
    assert solid_snap.negative_particles_mol == pytest.approx(float(neg[-1]), rel=0, abs=1e-13)
    assert solid_snap.positive_particles_mol == pytest.approx(float(pos[-1]), rel=0, abs=1e-13)


def test_evaluate_wetted_initial_state_uses_exact_spatial_product(monkeypatch):
    fraction = 0.8
    model, param, solver, var_pts, sol, submeshes = _heterogeneous_solid_model(fraction=fraction)
    neg, pos = _manual_solid_li(sol, fraction=fraction)

    orig_sim = pybamm.Simulation
    monkeypatch.setattr(
        pybamm,
        "Simulation",
        lambda mdl, **kw: orig_sim(
            mdl,
            geometry=model._default_geometry,
            submesh_types=submeshes,
            spatial_methods={
                "negative electrode": pybamm.FiniteVolume(),
                "separator": pybamm.FiniteVolume(),
                "positive electrode": pybamm.FiniteVolume(),
                "negative particle": pybamm.FiniteVolume(),
                "positive particle": pybamm.FiniteVolume(),
            },
            **kw,
        ),
    )

    audit = evaluate_wetted_initial_state(model, param, solver, var_pts, fraction=fraction)
    assert audit["solid_lithium_mol"]["negative_particles_mol"] == pytest.approx(float(neg[0]), rel=0, abs=1e-13)
    assert audit["solid_lithium_mol"]["positive_particles_mol"] == pytest.approx(float(pos[0]), rel=0, abs=1e-13)


def test_nonuniform_subcell_weights_used_across_all_three_extractors(monkeypatch):
    weights = (0.1, 0.2, 0.7)
    fraction = 0.9
    model, param, solver, var_pts, sol, submeshes = _heterogeneous_solid_model(
        fraction=fraction, nonuniform_weights=weights
    )
    neg, pos = _manual_solid_li(sol, fraction=fraction, weights_n=weights, weights_p=weights)

    obs = extract_joule_mj1_dryout_observables(sol)
    assert obs["endpoint_values"]["particle_lithium_mol"][0] == pytest.approx(float(neg[0] + pos[0]), rel=0, abs=1e-13)
    assert obs["endpoint_values"]["particle_lithium_mol"][1] == pytest.approx(float(neg[-1] + pos[-1]), rel=0, abs=1e-13)

    solid = extract_wetted_solid_lithium(sol, lithium_per_sei_mole=2.0)
    assert solid.negative_particles_mol == pytest.approx(float(neg[-1]), rel=0, abs=1e-13)
    assert solid.positive_particles_mol == pytest.approx(float(pos[-1]), rel=0, abs=1e-13)

    orig_sim = pybamm.Simulation
    monkeypatch.setattr(
        pybamm,
        "Simulation",
        lambda mdl, **kw: orig_sim(
            mdl,
            geometry=model._default_geometry,
            submesh_types=submeshes,
            spatial_methods={
                "negative electrode": pybamm.FiniteVolume(),
                "separator": pybamm.FiniteVolume(),
                "positive electrode": pybamm.FiniteVolume(),
                "negative particle": pybamm.FiniteVolume(),
                "positive particle": pybamm.FiniteVolume(),
            },
            **kw,
        ),
    )
    audit = evaluate_wetted_initial_state(model, param, solver, var_pts, fraction=fraction)
    assert audit["solid_lithium_mol"]["negative_particles_mol"] == pytest.approx(float(neg[0]), rel=0, abs=1e-13)
    assert audit["solid_lithium_mol"]["positive_particles_mol"] == pytest.approx(float(pos[0]), rel=0, abs=1e-13)


def test_wetted_domain_forward_builds_exact_spatial_averages_without_outer_context():
    from pathlib import Path
    import pybamm
    import pybamm.expression_tree.averages as averages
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
    from mscc_simulation.dryout_bridge import DryoutBoundary
    from mscc_simulation.rpt_protocol import _initial_handoff
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from mscc_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    root = Path(__file__).resolve().parents[1]
    sim_cfg, base_cfg, domain_cfg, _ = load_mscc_runtime_config(root=root)
    prior_cfg = load_prior_config(root / "configs/sbi_0p1c_prior.json")
    coords_11d = sample_prior(prior_cfg, 1, seed=0)[0][0]
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d,
        prior_config=prior_cfg,
        cell_id=1,
        rpt_cycle=0,
        protocol_history="MSCC",
        summary_meta={"summary_role": "prior_sample"},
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
        eleven_d_draw=draw,
        mechanistic_state=mech,
        reservoir_state=res,
        seven_d_log10_values=seven_d,
        seven_d_role="explicit_prior_draw",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides={
            "Negative electrode volume change": PyBaMMFunctionHypothesis(
                graphite_volume_change_Ai2020,
                "PyBaMM OKane2022 Ai2020",
                "source_transfer_hypothesis",
                "Existing explicit volume-change transfer hypothesis.",
            )
        },
    )
    seed_cfg = domain_cfg["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        float(seed_cfg["accessible_fraction"]),
        float(seed_cfg["dry_pore_volume_m3"]),
        DryoutBoundary.from_seed(base_cfg["reservoir_state"]["values"]),
        SolidLithiumInventory(**seed_cfg["dry_solid_increment_mol"]),
    )
    solver_cfg = sim_cfg["solver"]

    def solver_factory():
        return pybamm.IDAKLUSolver(rtol=float(solver_cfg["rtol"]), atol=float(solver_cfg["atol"]))

    handoff = _initial_handoff(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=seven_d,
        solver_factory=solver_factory,
        max_step_duration=solver_cfg["max_step_duration"],
        var_pts=solver_cfg["var_pts"],
        boundary=boundary,
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
    )
    fwd = JouleMj1WettedDomainForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=seven_d,
        solver=solver_factory(),
        handoff=handoff,
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        max_step_duration=solver_cfg["max_step_duration"],
        var_pts=solver_cfg["var_pts"],
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
    )
    for domain in ("negative", "positive"):
        total = fwd.model.variables[f"Total lithium in {domain} electrode [mol]"]
        names = {
            f"{domain.capitalize()} electrode active material volume fraction",
            f"{domain.capitalize()} particle concentration [mol.m-3]",
        }
        integrals = [node for node in total.pre_order() if isinstance(node, averages.XAverage)]
        assert any(names.issubset({leaf.name for leaf in node.child.pre_order()}) for node in integrals)


def _mj1_test_context():
    from pathlib import Path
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

    root = Path(__file__).resolve().parents[1]
    sim_cfg, base_cfg, domain_cfg, _ = load_mscc_runtime_config(root=root)
    prior_cfg = load_prior_config(root / "configs/sbi_0p1c_prior.json")
    coords_11d = sample_prior(prior_cfg, 1, seed=0)[0][0]
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d,
        prior_config=prior_cfg,
        cell_id=9,
        rpt_cycle=200,
        protocol_history="DMM",
        summary_meta={"summary_role": "prior_sample"},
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
        eleven_d_draw=draw,
        mechanistic_state=mech,
        reservoir_state=res,
        seven_d_log10_values=seven_d,
        seven_d_role="explicit_prior_draw",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides={
            "Negative electrode volume change": PyBaMMFunctionHypothesis(
                graphite_volume_change_Ai2020,
                "PyBaMM OKane2022 Ai2020",
                "source_transfer_hypothesis",
                "Pure-graphite volume-change diagnostic hypothesis.",
            )
        },
    )
    return sim_cfg, domain_cfg, candidate.parameter_values


def _build_mj1_diagnostic_dfn(
    *,
    metal_porosity_lambda: float = 1.0,
    metal_porosity_reference_profile: np.ndarray | None = None,
    lam_spec: dict | None = None,
    volume_change_mode: str | None = None,
    volume_change_callable=None,
    volume_change_reference_sto: float = 0.0,
    submodel_hook=None,
):
    from identification_7d.prior import li2025_7d_model_options

    opts = li2025_7d_model_options()
    if lam_spec is not None:
        opts.update(lam_spec["model_option_overrides"])
    with corrected_spatial_averages():
        model = pybamm.lithium_ion.DFN(options=opts, build=False)
        model.set_submodels(build=False)
        replace_positive_current_submodel(model)
        replace_material_volume_porosity_submodel(
            model,
            metal_porosity_lambda=metal_porosity_lambda,
            metal_porosity_reference_profile=metal_porosity_reference_profile,
        )
        if submodel_hook is not None:
            submodel_hook(model)
        elif volume_change_mode is not None:
            install_graphite_volume_stress_submodel(
                model,
                volume_change_mode=volume_change_mode,
                volume_change_callable=volume_change_callable,
                volume_change_reference_sto=volume_change_reference_sto,
            )
        model.build_model()
        return model


def test_real_pybamm_metal_porosity_lambda_one_equivalence_and_lambda_zero_decoupling():
    sim_cfg, domain_cfg, base_pv = _mj1_test_context()
    pv = base_pv.copy()
    pv.update({"Initial plated lithium concentration [mol.m-3]": 5.0})
    var_pts = sim_cfg["solver"]["var_pts"]
    rtol = float(sim_cfg["solver"]["rtol"])
    atol = float(sim_cfg["solver"]["atol"])

    m_default = _build_mj1_diagnostic_dfn()
    m_explicit = _build_mj1_diagnostic_dfn(metal_porosity_lambda=1.0)
    assert str(m_default.variables["Negative electrode porosity"]) == str(
        m_explicit.variables["Negative electrode porosity"]
    )

    s_rpt = pybamm.Simulation(
        m_default,
        parameter_values=pv,
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve([0.0, 10.0])
    s_rpt_exp = pybamm.Simulation(
        m_explicit,
        parameter_values=pv,
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve([0.0, 10.0])
    np.testing.assert_allclose(
        s_rpt_exp["Negative electrode porosity"].entries,
        s_rpt["Negative electrode porosity"].entries,
        atol=1e-15,
        rtol=0.0,
    )

    ref = extract_metal_porosity_reference_profile(s_rpt)
    assert isinstance(ref, np.ndarray)
    assert ref.dtype == np.float64 and ref.ndim == 1 and ref.size == var_pts["x_n"]
    assert ref.flags.writeable is False
    assert np.isfinite(ref).all() and np.all(ref >= 0.0)

    # Mismatched axial grid length must fail closed at discretisation.
    m_bad_len = _build_mj1_diagnostic_dfn(
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=np.zeros(var_pts["x_n"] + 1),
    )
    with pytest.raises(ValueError, match="does not match negative axial grid size"):
        pybamm.Simulation(
            m_bad_len,
            parameter_values=pv,
            var_pts=var_pts,
            solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
        ).build()

    # Run a plating charge step at lambda=0.0 from the RPT tail state.
    m_lam0 = _build_mj1_diagnostic_dfn(
        metal_porosity_lambda=0.0,
        metal_porosity_reference_profile=ref,
    )
    m_lam0.set_initial_conditions_from(s_rpt)
    s_charge0 = pybamm.Simulation(
        m_lam0,
        parameter_values=pv,
        experiment=pybamm.Experiment(["Charge at 2C for 20 seconds"]),
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve()

    # Handoff porosity is continuous at t=0.
    eps_rpt_end = s_rpt["Negative electrode porosity"].entries[:, -1]
    eps_charge_start = s_charge0["Negative electrode porosity"].entries[:, 0]
    np.testing.assert_allclose(eps_charge_start, eps_rpt_end, atol=1e-13, rtol=0.0)

    # Net metal increased substantially, yet eps_n was reduced only by planar+crack SEI.
    c_pl_0 = s_charge0["Negative lithium plating concentration [mol.m-3]"].entries[:, 0]
    c_pl_1 = s_charge0["Negative lithium plating concentration [mol.m-3]"].entries[:, -1]
    c_dead_0 = s_charge0["Negative dead lithium concentration [mol.m-3]"].entries[:, 0]
    c_dead_1 = s_charge0["Negative dead lithium concentration [mol.m-3]"].entries[:, -1]
    v_bar_li = float(pv["Lithium metal partial molar volume [m3.mol-1]"])
    delta_v_metal = v_bar_li * ((c_pl_1 + c_dead_1) - (c_pl_0 + c_dead_0))
    assert float(np.max(np.abs(delta_v_metal))) > 1e-4

    # Check dry-out observables and bridge residual within 1e-11 m^3.
    obs = extract_joule_mj1_dryout_observables(s_charge0)
    assert obs["metal_porosity_lambda"] == 0.0
    assert obs["loss_increments_mol"]["plating_lithium_loss_mol"] > 0.0
    pore0, pore1 = obs["pore_volume_m3"]
    li0 = obs["endpoint_values"]["electrolyte_lithium_mol"][0]
    boundary = DryoutBoundary(
        pore_volume_m3=pore0,
        jelly_roll_liquid_volume_m3=pore0,
        reservoir_volume_m3=1e-4,
        jelly_roll_lithium_mol=li0,
        jelly_roll_ec_mol=0.05,
        reservoir_lithium_mol=0.1,
        reservoir_ec_mol=0.45,
        effective_wetted_fraction=1.0,
    )
    batch, upd = advance_dryout_boundary(
        boundary,
        obs,
        sei_partial_molar_volume_m3_mol=float(pv["SEI partial molar volume [m3.mol-1]"]),
        lithium_metal_partial_molar_volume_m3_mol=v_bar_li,
        ec_partial_molar_volume_m3_mol=float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        metal_porosity_lambda=0.0,
    )
    assert upd.accepted, upd.rejection_reasons
    assert abs(upd.diagnostics["solid_displacement_pore_residual_m3"]) <= 1e-11
    assert batch.plated_lithium_solid_volume_change_m3 == 0.0
    assert upd.diagnostics["pore_occupying_metal_solid_volume_change_m3"] == 0.0
    assert upd.diagnostics["non_transport_accommodated_metal_volume_change_m3"] == pytest.approx(
        upd.diagnostics["full_metal_solid_volume_change_m3"]
    )
    assert upd.diagnostics["full_metal_solid_volume_change_m3"] > 0.0


def test_real_pybamm_linear_graphite_stress_equivalence_with_native_crack_propagation():
    sim_cfg, _, base_pv = _mj1_test_context()
    var_pts = sim_cfg["solver"]["var_pts"]
    rtol = float(sim_cfg["solver"]["rtol"])
    atol = float(sim_cfg["solver"]["atol"])
    exp = pybamm.Experiment(["Discharge at 1C for 25 seconds", "Charge at 1C for 25 seconds"])

    m_native = _build_mj1_diagnostic_dfn(volume_change_mode=None)
    m_linear = _build_mj1_diagnostic_dfn(volume_change_mode="linear")
    s_nat = pybamm.Simulation(
        m_native,
        parameter_values=base_pv,
        experiment=exp,
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve()
    s_lin = pybamm.Simulation(
        m_linear,
        parameter_values=base_pv,
        experiment=exp,
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve()

    t_grid = np.linspace(0.0, min(float(s_nat.t[-1]), float(s_lin.t[-1])), 21)
    for var_name in (
        "Negative particle surface tangential stress [Pa]",
        "Negative particle surface radial stress [Pa]",
        "Negative electrode active material volume fraction change [s-1]",
        "Negative particle cracking rate [m.s-1]",
    ):
        a_nat = s_nat[var_name](t=t_grid)
        a_lin = s_lin[var_name](t=t_grid)
        np.testing.assert_allclose(a_lin, a_nat, rtol=1e-12, atol=1e-12)
    # Hydrostatic stress sigma_h = (sigma_r + 2 * sigma_t) / 3 = 2/3 * sigma_t.
    np.testing.assert_allclose(
        s_lin["Negative particle surface radial stress [Pa]"](t=t_grid), 0.0, atol=0.0
    )


@pytest.mark.parametrize(
    "case_name,lam_mode,vol_mode",
    [
        ("ai2020", None, "ai2020"),
        ("asymmetric_stress", "asymmetric_stress", None),
        ("stress_and_reaction", "stress_and_reaction", None),
    ],
)
def test_real_pybamm_graphite_mechanics_and_lam_diagnostics_preserve_state_layout(
    case_name, lam_mode, vol_mode
):
    sim_cfg, _, base_pv = _mj1_test_context()
    pv = base_pv.copy()
    lam_spec = build_graphite_lam_diagnostic_spec(lam_mode) if lam_mode else None
    if lam_spec is not None:
        pv.update(lam_spec["parameter_updates"], check_already_exists=False)
    model = _build_mj1_diagnostic_dfn(lam_spec=lam_spec, volume_change_mode=vol_mode)

    var_pts = sim_cfg["solver"]["var_pts"]
    rtol = float(sim_cfg["solver"]["rtol"])
    atol = float(sim_cfg["solver"]["atol"])
    exp = pybamm.Experiment([
        "Discharge at 1C for 20 seconds",
        "Charge at 1C for 15 seconds",
        "Hold at 4.2 V for 10 seconds",
    ])
    sol = pybamm.Simulation(
        model,
        parameter_values=pv,
        experiment=exp,
        var_pts=var_pts,
        solver=build_registered_idaklu_solver(rtol=rtol, atol=atol),
    ).solve()

    bm_cc = sol.cycles[0].all_models[-1]
    bm_cv = sol.cycles[2].all_models[-1]
    assert (bm_cc.len_rhs, bm_cc.len_alg) == (152, 28)
    assert (bm_cv.len_rhs, bm_cv.len_alg) == (152, 29)

    for var_name in (
        "Negative electrode active material volume fraction",
        "Negative electrode porosity",
        "Negative particle surface tangential stress [Pa]",
        "Negative particle crack length [m]",
        "Negative lithium plating concentration [mol.m-3]",
        "Negative dead lithium concentration [mol.m-3]",
    ):
        entries = np.asarray(sol[var_name].entries, dtype=float)
        assert np.isfinite(entries).all(), f"nonfinite {var_name} in {case_name}"
        if "stress" not in var_name:
            assert np.all(entries >= 0.0), f"negative {var_name} in {case_name}"


def test_graphite_mechanics_diagnostic_fail_closed_and_e2_task_specs():
    from pathlib import Path
    import json
    from identification_7d.prior import li2025_7d_model_options

    with pytest.raises(ValueError, match="unsupported graphite LAM diagnostic mode"):
        build_graphite_lam_diagnostic_spec("unknown_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        build_graphite_lam_diagnostic_spec("stress_and_reaction", reaction_factor_m3_mol=0.0)
    with pytest.raises(TypeError):
        build_graphite_lam_diagnostic_spec("asymmetric_stress", beta_n_log10=True)

    built_model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options(), build=True)
    with pytest.raises(ValueError, match="unbuilt"):
        install_graphite_volume_stress_submodel(built_model, volume_change_mode="linear")

    unbuilt_model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options(), build=False)
    unbuilt_model.set_submodels(build=False)
    with pytest.raises(ValueError, match="unsupported volume_change_mode"):
        install_graphite_volume_stress_submodel(
            unbuilt_model, volume_change_mode="siox"  # type: ignore[arg-type]
        )

    specs = build_e2_task_specs()
    assert len(specs) == 24
    assert len({row["task_id"] for row in specs}) == 24
    assert len({row["output_subdir"] for row in specs}) == 24

    split_path = Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c_real_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))["cell_ids"]
    dev_cells = set(split["development"])
    val_test_cells = set(split["validation"]) | set(split["test"])
    for row in specs:
        assert row["development_only"] is True
        assert row["cell_split"] == "development"
        assert row["cell_id"] in dev_cells
        assert row["cell_id"] not in val_test_cells
        assert row["anode_chemistry"] == "pure_graphite"
        assert row["parameter_truth_available"] is False
        assert row["verdict_emitted"] is False

    subgroup_counts = {}
    for row in specs:
        subgroup_counts[row["subgroup"]] = subgroup_counts.get(row["subgroup"], 0) + 1
    assert subgroup_counts == {
        "lambda0_ab_cross": 12,
        "r07_lambda1_fill": 4,
        "graphite_lam_mode": 6,
        "graphite_ai2020_stress": 1,
        "lambda0_c_anchor": 1,
    }


def _synthetic_composite_volume_spec(*, linear: bool = False):
    from mscc_simulation.composite_anode_mechanics import CompositeVolumeStrainSpec

    if linear:
        knots = (0.0, 0.5, 1.0)
        volume = tuple(0.1305162 * value for value in knots)
        name = "synthetic linear composite volume strain"
    else:
        knots = (0.0, 0.04, 0.15, 0.4, 0.7, 1.0)
        volume = (0.0, 0.03, 0.075, 0.125, 0.15, 0.16)
        name = "synthetic nonlinear composite volume strain"
    return CompositeVolumeStrainSpec(
        name=name,
        sto_knots=knots,
        volume_strain_knots=volume,
        provenance={"status": "synthetic_test_curve"},
    )


def test_composite_volume_fraction_and_frozen_gr_siox_provenance():
    import json

    from mscc_simulation.composite_anode_mechanics import (
        gr_siox_volume_change,
        gr_siox_volume_change_provenance,
        sturm_siox_volume_fraction,
    )

    converted = sturm_siox_volume_fraction()
    assert converted["w_ox"] == pytest.approx(0.05494, abs=1e-5)
    assert converted["w_ox_active"] == pytest.approx(0.06037, abs=1e-5)
    assert converted["f_ox"] == pytest.approx(0.06272, abs=1e-5)
    assert converted["provenance"]["explicit_assumptions"]
    for invalid in (
        {"si_wt_frac": 0.0},
        {"oxygen_stoich_x": -1.0},
        {"inactive_wt_frac": 1.0},
        {"rho_gr_g_cm3": 0.0},
        {"si_wt_frac": True},
    ):
        with pytest.raises((TypeError, ValueError)):
            sturm_siox_volume_fraction(**invalid)

    provenance = gr_siox_volume_change_provenance()
    json.dumps(provenance, allow_nan=False)
    assert provenance["status"] == "frozen_development_diagnostic_curve"
    assert provenance["frozen"] is True
    assert provenance["registered_mode_enabled"] is True
    assert provenance["mode_name"] == "gr_siox_garrick2024_sturm2019"
    assert provenance["parameter_truth_available"] is False
    assert provenance["verdict_emitted"] is False
    assert provenance["exact_waveform_match"] is False
    assert provenance["provenance"]["sources"]["sturm_2019"]["doi"] == "10.1016/j.jpowsour.2018.11.043"
    assert float(gr_siox_volume_change(0.0)) == 0.0


def test_frozen_gr_siox_curve_201_node_reproducibility_and_callable_forms():
    import json
    from scipy.interpolate import PchipInterpolator

    from mscc_simulation.composite_anode_mechanics import (
        FROZEN_GR_SIOX_MODE_NAME,
        FROZEN_GR_SIOX_VOLUME_SPEC,
        build_garrick2024_sturm2019_gr_siox_volume_spec,
        gr_siox_volume_change,
    )

    spec = FROZEN_GR_SIOX_VOLUME_SPEC
    assert build_garrick2024_sturm2019_gr_siox_volume_spec() == spec
    assert spec.name == FROZEN_GR_SIOX_MODE_NAME
    assert spec.reference_sto == 0.0
    assert spec.interpolator == "pchip"
    assert len(spec.sto_knots) == 201
    assert spec.volume_strain_knots[0] == 0.0
    expected = {
        0.0: 0.0,
        0.1: 0.032957649246,
        0.25: 0.075583923018,
        0.5: 0.109715330086,
        0.75: 0.132087736245,
        0.9: 0.149992397798,
        1.0: 0.162089962039,
    }
    for sto, target in expected.items():
        assert abs(float(gr_siox_volume_change(sto)) - target) < 1e-12

    increments = np.diff(spec.volume_strain_knots)
    interpolator = PchipInterpolator(spec.sto_knots, spec.volume_strain_knots)
    derivative = interpolator.derivative()(np.linspace(0.0, 1.0, 20001))
    assert float(np.min(increments)) > 0.0
    assert float(np.min(derivative)) >= 0.0
    assert FROZEN_GR_SIOX_VOLUME_SPEC.from_record(spec.as_record()) == spec
    provenance = json.loads(json.dumps(spec.as_record()["provenance"], allow_nan=False))
    assert set(provenance["sources"]) == {
        "sturm_2019",
        "project_assumptions",
        "garrick_2024",
        "garrick_2023",
        "qiao_2022",
        "schamel_2025",
    }
    assert provenance["sources"]["sturm_2019"]["icp_oes_reported"]["si_wt_frac"] == pytest.approx(0.035)
    assert provenance["sources"]["sturm_2019"]["author_assumed"]["inactive_wt_frac"] == pytest.approx(0.09)
    assert provenance["sources"]["project_assumptions"]["oxygen_stoich_x"] == pytest.approx(1.0)
    assert provenance["sources"]["garrick_2024"]["tables"] == {
        "II": "graphite deintercalation MSMR parameters",
        "IV": "SiOx deintercalation MSMR parameters",
        "V": "graphite and SiOx densities",
    }
    assert provenance["sources"]["garrick_2023"]["equation"] == "34"
    assert provenance["sources"]["qiao_2022"]["doi"] == "10.13208/j.electrochem.210812"
    assert provenance["sources"]["schamel_2025"]["equation"] == "6"
    assert provenance["derived"]["q_siox_over_q_total"] == pytest.approx(
        0.202577962089, abs=1e-12
    )
    assert provenance["derived"]["volume_fraction_siox"] == pytest.approx(
        0.062718527647, abs=1e-12
    )
    assert all(
        provenance[key] is False
        for key in ("parameter_truth_available", "verdict_emitted", "exact_waveform_match")
    )
    assert "P2D electrode thickness uses v_eff(<theta>_R)" in provenance[
        "explicit_boundaries"
    ][0]
    assert "Existing negative-electrode OCP" in provenance["explicit_boundaries"][1]

    values = gr_siox_volume_change(np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(values, [0.0, expected[0.5], expected[1.0]], atol=1e-12, rtol=0.0)
    symbolic = gr_siox_volume_change(pybamm.Scalar(0.5)).evaluate()
    assert float(np.asarray(symbolic).reshape(-1)[0]) == pytest.approx(expected[0.5], abs=1e-12)


def test_frozen_gr_siox_equation_spec_and_interval_cli_wiring(tmp_path):
    from dataclasses import replace as dc_replace

    from mscc_simulation.composite_anode_mechanics import (
        FROZEN_GR_SIOX_MODE_NAME,
        FROZEN_GR_SIOX_VOLUME_SPEC,
        gr_siox_volume_change,
    )
    from mscc_simulation.equation_diagnostic import (
        SUPPORTED_VOLUME_STRESS_MODES,
        EquationDiagnosticSpec,
        _Ai2020VolumeStressSubmodelHook,
        _VolumeChangeSubmodelHook,
        apply_diagnostic_parameter_overrides,
        equation_diagnostic_from_row,
    )
    from scripts import joule_mj1_cccv_interval as interval

    assert SUPPORTED_VOLUME_STRESS_MODES == ("ai2020", FROZEN_GR_SIOX_MODE_NAME)
    spec = EquationDiagnosticSpec(
        track="frozen_curve_test",
        candidate_id="auto-bound",
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    assert spec.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert isinstance(spec.submodel_hook, _VolumeChangeSubmodelHook)
    assert spec.submodel_hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC
    replaced = dc_replace(spec, candidate_id="replaced")
    assert replaced.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert isinstance(replaced.submodel_hook, _VolumeChangeSubmodelHook)
    assert replaced.submodel_hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC
    switched_ai2020 = dc_replace(
        spec, graphite_volume_stress_mode="ai2020", volume_change_spec=None
    )
    assert switched_ai2020.volume_change_spec is None
    assert isinstance(switched_ai2020.submodel_hook, _Ai2020VolumeStressSubmodelHook)
    cleared_from_ai2020 = dc_replace(switched_ai2020, graphite_volume_stress_mode=None)
    assert cleared_from_ai2020.submodel_hook is None
    switched_back_frozen = dc_replace(
        switched_ai2020, graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME
    )
    assert switched_back_frozen.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert isinstance(switched_back_frozen.submodel_hook, _VolumeChangeSubmodelHook)
    cleared_from_frozen = dc_replace(
        switched_back_frozen, graphite_volume_stress_mode=None, volume_change_spec=None
    )
    assert cleared_from_frozen.submodel_hook is None
    explicit = equation_diagnostic_from_row(
        {
            "track": "frozen_curve_test",
            "candidate_id": "explicit-equal",
            "graphite_volume_stress_mode": FROZEN_GR_SIOX_MODE_NAME,
            "volume_change_spec": FROZEN_GR_SIOX_VOLUME_SPEC,
        }
    )
    assert explicit.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert explicit.submodel_hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC
    with pytest.raises(ValueError, match="graphite_volume_stress_mode conflicts with volume_change_spec"):
        EquationDiagnosticSpec(
            track="frozen_curve_test",
            candidate_id="explicit-conflict",
            graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
            volume_change_spec=_synthetic_composite_volume_spec(),
        )
    with pytest.raises(ValueError, match="graphite_volume_stress_mode conflicts with volume_change_spec"):
        EquationDiagnosticSpec(
            track="frozen_curve_test",
            candidate_id="ai2020-conflict",
            graphite_volume_stress_mode="ai2020",
            volume_change_spec=FROZEN_GR_SIOX_VOLUME_SPEC,
        )
    with pytest.raises(ValueError, match="graphite_volume_stress_mode conflicts with volume_change_spec"):
        equation_diagnostic_from_row(
            {
                "track": "frozen_curve_test",
                "candidate_id": "serialized-conflict",
                "graphite_volume_stress_mode": FROZEN_GR_SIOX_MODE_NAME,
                "volume_change_spec": _synthetic_composite_volume_spec(),
            }
        )
    with pytest.raises(ValueError, match="graphite_volume_stress_mode conflicts with volume_change_spec"):
        equation_diagnostic_from_row(
            {
                "track": "frozen_curve_test",
                "candidate_id": "ai2020-record-conflict",
                "graphite_volume_stress_mode": "ai2020",
                "volume_change_spec": FROZEN_GR_SIOX_VOLUME_SPEC.as_record(),
            }
        )

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    model_dir = tmp_path / "n8-model"
    for path in (data_dir, results_dir, model_dir):
        path.mkdir()
    base_args = [
        "--cell-id", "8", "--start-rpt", "400", "--end-rpt", "500",
        "--max-cycles", "10", "--model-dir", str(model_dir),
        "--seven-d-mode", "b0_corner", "--data-dir", str(data_dir),
        "--results-dir", str(results_dir), "--output-dir", str(results_dir / "diagnostic"),
    ]
    only_volume_args = interval._parser().parse_args(
        [*base_args, "--volume-stress-mode", FROZEN_GR_SIOX_MODE_NAME]
    )
    only_volume = interval._equation_diagnostic_spec(
        only_volume_args, interval._seven_d_info(only_volume_args)
    )
    assert only_volume.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert isinstance(only_volume.submodel_hook, _VolumeChangeSubmodelHook)
    assert only_volume.submodel_hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC

    combined_args = interval._parser().parse_args(
        [
            *base_args,
            "--volume-stress-mode", FROZEN_GR_SIOX_MODE_NAME,
            "--lam-mode", "asymmetric_stress",
            "--lam-beta-n-log10", "-8.0",
        ]
    )
    combined = interval._equation_diagnostic_spec(
        combined_args, interval._seven_d_info(combined_args)
    )
    assert combined.volume_change_spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert isinstance(combined.submodel_hook, _VolumeChangeSubmodelHook)
    assert combined.submodel_hook.spec == FROZEN_GR_SIOX_VOLUME_SPEC
    assert combined.model_option_overrides["loss of active material"] == (
        "asymmetric stress-driven", "stress-driven"
    )
    assert combined.parameter_overrides[
        "Negative electrode LAM constant proportional term (compressive) [s-1]"
    ] == pytest.approx(1e-8)
    assert combined.parameter_overrides[
        "Negative electrode LAM constant proportional term (tensile) [s-1]"
    ] == pytest.approx(1e-8)

    _, _, base_pv = _mj1_test_context()
    combined_pv = apply_diagnostic_parameter_overrides(base_pv, combined)
    volume_change = combined_pv["Negative electrode volume change"]
    assert volume_change.__name__ == FROZEN_GR_SIOX_MODE_NAME
    for sto in (0.0, 0.1, 0.5, 1.0):
        assert float(volume_change(sto)) == pytest.approx(
            float(gr_siox_volume_change(sto)), abs=1e-12
        )

    full_rpt_args = interval._parser().parse_args(
        [
            *base_args,
            "--full-two-mode-rpt",
            "--volume-stress-mode", FROZEN_GR_SIOX_MODE_NAME,
            "--lam-mode", "asymmetric_stress",
            "--lam-beta-n-log10", "-8.0",
        ]
    )
    with pytest.raises(ValueError, match="cannot export a full two-mode nominal RPT checkpoint"):
        interval._validate_cli_args(full_rpt_args)


def test_composite_pchip_validation_zero_reference_and_custom_stress_signs():
    from mscc_simulation.composite_anode_mechanics import build_pchip_volume_change_callable

    spec = _synthetic_composite_volume_spec()
    volume_change = build_pchip_volume_change_callable(spec)
    assert float(volume_change(0.0)) == pytest.approx(0.0, abs=0.0)
    assert float(volume_change(pybamm.Scalar(0.0)).evaluate().reshape(-1)[0]) == 0.0
    values = volume_change(np.linspace(0.0, 1.0, 101))
    assert np.isfinite(values).all()
    assert np.all(np.diff(values) >= 0.0)

    with pytest.raises(ValueError, match="equal lengths"):
        type(spec)("bad", (0.0, 1.0), (0.0, 0.1, 0.2))
    with pytest.raises(ValueError, match="strictly increasing"):
        type(spec)("bad", (0.0, 0.5, 0.5, 1.0), (0.0, 0.03, 0.04, 0.1))
    with pytest.raises(ValueError, match="zero at reference"):
        type(spec)("bad", (0.0, 1.0), (0.01, 0.1))
    with pytest.raises(ValueError, match="cover \\[0.0, 1.0\\]"):
        type(spec)("bad", (0.1, 1.0), (0.0, 0.1))
    with pytest.raises(ValueError, match="nonnegative and monotone"):
        type(spec)("bad", (0.0, 0.5, 1.0), (0.0, 0.08, 0.07))
    with pytest.raises(ValueError, match="interpolator"):
        type(spec)("bad", (0.0, 1.0), (0.0, 0.1), interpolator="cubic")

    model = _build_mj1_diagnostic_dfn(
        volume_change_mode="custom", volume_change_callable=volume_change
    )
    mechanics = model.submodels["negative primaryparticle mechanics"]

    def stress_at(sto_rav: float, sto_surf: float) -> tuple[float, float]:
        domain_value = lambda value: pybamm.PrimaryBroadcast(
            pybamm.Scalar(value), "negative electrode"
        )
        result = mechanics._compute_stress_and_displacement(
            {
                "E": domain_value(15e9),
                "nu": domain_value(0.3),
                "R": pybamm.Scalar(5e-6),
                "v_rav": domain_value(float(volume_change(sto_rav))),
                "v_surf": domain_value(float(volume_change(sto_surf))),
                "v_ref": domain_value(float(volume_change(0.0))),
                "electrode_thickness_change": pybamm.Scalar(0.0),
            }
        )
        return (
            float(result["stress_t_surf_av"].evaluate()),
            float(result["stress_r_surf"].evaluate()),
        )

    assert stress_at(0.4, 0.4) == pytest.approx((0.0, 0.0), abs=0.0)
    assert stress_at(0.35, 0.55)[0] < 0.0
    assert stress_at(0.55, 0.35)[0] > 0.0


def test_custom_linear_volume_change_matches_linear_mechanics_and_thickness():
    from mscc_simulation.composite_anode_mechanics import build_pchip_volume_change_callable
    from mscc_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        apply_diagnostic_parameter_overrides,
    )

    sim_cfg, _, base_pv = _mj1_test_context()
    spec = _synthetic_composite_volume_spec(linear=True)
    diagnostic = EquationDiagnosticSpec(
        track="synthetic_composite_mechanics",
        candidate_id="linear-equivalence",
        volume_change_spec=spec,
    )
    import json

    json.dumps(diagnostic.as_record(), allow_nan=False)
    assert diagnostic.requires_cross_option_state_migration is True
    assert callable(diagnostic.submodel_hook)
    direct_model = _build_mj1_diagnostic_dfn(submodel_hook=diagnostic.submodel_hook)
    assert direct_model.submodels["negative primaryparticle mechanics"].volume_change_mode == "custom"
    from dataclasses import replace as dc_replace

    other_spec = _synthetic_composite_volume_spec(linear=False)
    replaced = dc_replace(diagnostic, volume_change_spec=other_spec)
    assert replaced.submodel_hook is not None
    assert replaced.submodel_hook.spec == other_spec
    replaced_model = _build_mj1_diagnostic_dfn(submodel_hook=replaced.submodel_hook)
    replaced_mech = replaced_model.submodels["negative primaryparticle mechanics"]
    assert float(replaced_mech.volume_change_callable(0.04)) == pytest.approx(0.03, abs=1e-12)
    cleared = dc_replace(diagnostic, volume_change_spec=None)
    assert cleared.submodel_hook is None
    with pytest.raises(ValueError, match="volume_change_spec owns submodel_hook"):
        EquationDiagnosticSpec(
            track="synthetic_composite_mechanics",
            candidate_id="conflicting-hook",
            volume_change_spec=spec,
            submodel_hook=lambda model: None,
        )
    with pytest.raises(TypeError, match="CompositeVolumeStrainSpec"):
        EquationDiagnosticSpec(
            track="synthetic_composite_mechanics",
            candidate_id="record-is-not-a-spec",
            volume_change_spec=spec.as_record(),  # type: ignore[arg-type]
        )
    original_volume_change = base_pv["Negative electrode volume change"]
    custom_pv = apply_diagnostic_parameter_overrides(base_pv, diagnostic)
    assert custom_pv is not base_pv
    assert base_pv["Negative electrode volume change"] is original_volume_change
    np.testing.assert_allclose(
        [custom_pv["Negative electrode volume change"](sto) for sto in (0.0, 0.5, 1.0)],
        [0.0, 0.0652581, 0.1305162],
        rtol=0.0,
        atol=1e-12,
    )

    curve = build_pchip_volume_change_callable(spec)
    linear_model = _build_mj1_diagnostic_dfn(volume_change_mode="linear")
    custom_model = _build_mj1_diagnostic_dfn(
        volume_change_mode="custom",
        volume_change_callable=curve,
        volume_change_reference_sto=spec.reference_sto,
    )
    var_pts = sim_cfg["solver"]["var_pts"]
    solver_factory = lambda: build_registered_idaklu_solver(
        rtol=float(sim_cfg["solver"]["rtol"]),
        atol=float(sim_cfg["solver"]["atol"]),
    )
    experiment = pybamm.Experiment(
        ["Discharge at 1C for 25 seconds", "Charge at 1C for 25 seconds"]
    )
    linear_solution = pybamm.Simulation(
        linear_model,
        parameter_values=custom_pv,
        experiment=experiment,
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()
    custom_solution = pybamm.Simulation(
        custom_model,
        parameter_values=custom_pv,
        experiment=experiment,
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()
    t_grid = np.linspace(
        0.0,
        min(float(linear_solution.t[-1]), float(custom_solution.t[-1])),
        21,
    )
    for variable in (
        "Negative particle surface tangential stress [Pa]",
        "Negative particle surface radial stress [Pa]",
        "Negative particle surface displacement [m]",
        "Negative electrode thickness change [m]",
    ):
        np.testing.assert_allclose(
            custom_solution[variable](t=t_grid),
            linear_solution[variable](t=t_grid),
            rtol=1e-8,
            atol=1e-2 if "stress" in variable else 1e-12,
            err_msg=variable,
        )
    assert float(custom_solution["Negative electrode thickness change [m]"].entries[0]) == pytest.approx(
        0.0, abs=1e-15
    )


def test_custom_composite_curve_real_idaklu_dfn_transfer_cycle_and_conservation():
    import json

    from mscc_simulation.composite_anode_mechanics import (
        build_pchip_volume_change_callable,
    )
    from mscc_simulation.dryout_bridge import DryoutBoundary, advance_dryout_boundary
    from mscc_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        apply_diagnostic_parameter_overrides,
        audit_differential_physical_state_transfer,
        equation_diagnostic_from_row,
        summarize_stress_lam_cycle,
        transfer_differential_physical_state,
    )

    sim_cfg, domain_cfg, base_pv = _mj1_test_context()
    curve_spec = _synthetic_composite_volume_spec()
    diagnostic = EquationDiagnosticSpec(
        track="synthetic_composite_mechanics",
        candidate_id="nonlinear-transfer-cycle",
        volume_change_spec=curve_spec,
    )
    volume_change = build_pchip_volume_change_callable(curve_spec)
    parameter_values = apply_diagnostic_parameter_overrides(base_pv, diagnostic)
    row_spec = equation_diagnostic_from_row(
        {
            "track": "synthetic_composite_mechanics",
            "candidate_id": "nonlinear-transfer-cycle",
            "volume_change_spec": curve_spec,
        }
    )
    assert row_spec.submodel_hook is not None
    assert row_spec.requires_cross_option_state_migration is True
    assert row_spec.as_record()["volume_change_spec"]["name"] == curve_spec.name
    serialized_row_spec = equation_diagnostic_from_row(
        {
            "track": "synthetic_composite_mechanics",
            "candidate_id": "serialized-nonlinear-transfer-cycle",
            "volume_change_spec": json.loads(json.dumps(curve_spec.as_record())),
        }
    )
    assert serialized_row_spec.volume_change_spec == curve_spec
    with pytest.raises(ValueError, match="conflicts"):
        equation_diagnostic_from_row(
            {
                "track": "synthetic_composite_mechanics",
                "candidate_id": "conflict",
                "graphite_volume_stress_mode": "ai2020",
                "volume_change_spec": curve_spec,
            }
        )
    with pytest.raises(ValueError, match="requires volume_change_callable"):
        install_graphite_volume_stress_submodel(
            pybamm.lithium_ion.DFN(build=False),
            volume_change_mode="custom",
        )

    var_pts = sim_cfg["solver"]["var_pts"]
    rtol = float(sim_cfg["solver"]["rtol"])
    atol = float(sim_cfg["solver"]["atol"])
    solver_factory = lambda: build_registered_idaklu_solver(rtol=rtol, atol=atol)

    source_model = _build_mj1_diagnostic_dfn(volume_change_mode="linear")
    source_solution = pybamm.Simulation(
        source_model,
        parameter_values=parameter_values,
        experiment=pybamm.Experiment(["Discharge at 1C for 20 seconds"]),
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()

    migration_model = _build_mj1_diagnostic_dfn(
        submodel_hook=row_spec.submodel_hook,
    )
    transfer = transfer_differential_physical_state(source_solution, migration_model)
    assert transfer["differential_variable_group_count"] == 14
    assert transfer["differential_state_count"] == 152
    migration_solution = pybamm.Simulation(
        migration_model,
        parameter_values=parameter_values,
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve([0.0, 1e-9])
    initial_target_solution = SimpleNamespace(
        all_models=migration_solution.all_models,
        all_ys=[np.asarray(migration_solution.all_ys[-1])[:, :1]],
        all_inputs=migration_solution.all_inputs,
    )
    migration_audit = audit_differential_physical_state_transfer(
        source_solution,
        initial_target_solution,
        transfer["expected_physical_values"],
    )
    assert migration_audit["status"] == "verified"
    assert migration_audit["differential_variable_group_count"] == 14
    assert migration_audit["differential_state_count"] == 152

    charge_model = _build_mj1_diagnostic_dfn(
        submodel_hook=row_spec.submodel_hook,
    )
    charge_transfer = transfer_differential_physical_state(source_solution, charge_model)
    charge_solution = pybamm.Simulation(
        charge_model,
        parameter_values=parameter_values,
        experiment=pybamm.Experiment(["Charge at 1C for 20 seconds"]),
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()
    assert charge_transfer["differential_state_count"] == 152
    stress_summary = summarize_stress_lam_cycle(charge_solution, parameter_values)
    assert stress_summary["status"] == "available"
    stress_values = [
        stress_summary[key]
        for key in (
            "compressive_stress_pa_s",
            "tensile_stress_pa_s",
            "compressive_stress_power_integral_s",
            "tensile_stress_power_integral_s",
            "peak_compressive_stress_pa",
            "peak_tensile_stress_pa",
        )
    ]
    assert np.isfinite(stress_values).all()
    assert any(value > 0.0 for value in stress_values)

    observables = extract_joule_mj1_dryout_observables(charge_solution)
    assert observables["physical_state_valid"] is True
    assert abs(
        observables["lithium_balance_diagnostics_mol"][
            "inventory_vs_side_reactions_plus_lam_residual"
        ]
    ) < 1e-11
    pore_before, _ = observables["pore_volume_m3"]
    electrolyte_before = observables["endpoint_values"]["electrolyte_lithium_mol"][0]
    reservoir_volume = 1e-4
    boundary = DryoutBoundary(
        pore_volume_m3=pore_before,
        jelly_roll_liquid_volume_m3=pore_before,
        reservoir_volume_m3=reservoir_volume,
        jelly_roll_lithium_mol=electrolyte_before,
        jelly_roll_ec_mol=4541.0 * pore_before,
        reservoir_lithium_mol=1000.0 * reservoir_volume,
        reservoir_ec_mol=4541.0 * reservoir_volume,
        effective_wetted_fraction=1.0,
    )
    _, dryout_update = advance_dryout_boundary(
        boundary,
        observables,
        sei_partial_molar_volume_m3_mol=float(
            parameter_values["SEI partial molar volume [m3.mol-1]"]
        ),
        lithium_metal_partial_molar_volume_m3_mol=float(
            parameter_values["Lithium metal partial molar volume [m3.mol-1]"]
        ),
        ec_partial_molar_volume_m3_mol=float(
            domain_cfg["ec_partial_molar_volume_m3_mol"]
        ),
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
    )
    assert dryout_update.accepted, dryout_update.rejection_reasons
    for key in (
        "reaction_lithium_balance_residual_mol",
        "reaction_ec_balance_residual_mol",
        "post_reservoir_lithium_candidate_residual_mol",
        "post_reservoir_ec_candidate_residual_mol",
    ):
        assert abs(dryout_update.diagnostics[key]) <= float(domain_cfg["amount_tolerance_mol"])
    assert abs(dryout_update.diagnostics["post_reservoir_volume_candidate_residual_m3"]) <= float(
        domain_cfg["volume_tolerance_m3"]
    )
    assert abs(dryout_update.diagnostics["solid_displacement_pore_residual_m3"]) <= float(
        domain_cfg["volume_tolerance_m3"]
    )


def test_frozen_gr_siox_asymmetric_stress_real_idaklu_transfer_and_telemetry():
    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from mscc_simulation.dryout_observables import extract_joule_mj1_dryout_observables
    from mscc_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        apply_diagnostic_parameter_overrides,
        audit_differential_physical_state_transfer,
        summarize_stress_lam_cycle,
        transfer_differential_physical_state,
    )
    from mscc_simulation.graphite_mechanics_diagnostic import (
        build_graphite_lam_diagnostic_spec,
    )
    from mscc_simulation.wetted_domain_forward import build_registered_idaklu_solver

    sim_cfg, _, base_pv = _mj1_test_context()
    lam_spec = build_graphite_lam_diagnostic_spec(
        "asymmetric_stress", beta_n_log10=-8.0
    )
    diagnostic = EquationDiagnosticSpec(
        track="frozen_gr_siox_idaklu_test",
        candidate_id="frozen_curve_plus_asymmetric_stress",
        model_option_overrides=lam_spec["model_option_overrides"],
        parameter_overrides=lam_spec["parameter_updates"],
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
        enable_stress_lam_telemetry=True,
    )
    parameter_values = apply_diagnostic_parameter_overrides(base_pv, diagnostic)
    var_pts = sim_cfg["solver"]["var_pts"]
    solver_factory = lambda: build_registered_idaklu_solver(
        rtol=float(sim_cfg["solver"]["rtol"]),
        atol=float(sim_cfg["solver"]["atol"]),
    )

    source_model = _build_mj1_diagnostic_dfn(lam_spec=lam_spec)
    source_solution = pybamm.Simulation(
        source_model,
        parameter_values=parameter_values,
        experiment=pybamm.Experiment(["Discharge at 1C for 20 seconds"]),
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()

    migration_model = _build_mj1_diagnostic_dfn(
        lam_spec=lam_spec,
        submodel_hook=diagnostic.submodel_hook,
    )
    transfer = transfer_differential_physical_state(source_solution, migration_model)
    assert transfer["differential_variable_group_count"] == 14
    assert transfer["differential_state_count"] == 152
    migration_solution = pybamm.Simulation(
        migration_model,
        parameter_values=parameter_values,
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve([0.0, 1e-9])
    initial_target_solution = SimpleNamespace(
        all_models=migration_solution.all_models,
        all_ys=[np.asarray(migration_solution.all_ys[-1])[:, :1]],
        all_inputs=migration_solution.all_inputs,
    )
    audit = audit_differential_physical_state_transfer(
        source_solution,
        initial_target_solution,
        transfer["expected_physical_values"],
    )
    assert audit["status"] == "verified"
    assert audit["differential_variable_group_count"] == 14
    assert audit["differential_state_count"] == 152

    linear_charge_model = _build_mj1_diagnostic_dfn(lam_spec=lam_spec)
    transfer_differential_physical_state(source_solution, linear_charge_model)
    linear_charge_solution = pybamm.Simulation(
        linear_charge_model,
        parameter_values=parameter_values,
        experiment=pybamm.Experiment(["Charge at 1C for 20 seconds"]),
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()
    custom_charge_model = _build_mj1_diagnostic_dfn(
        lam_spec=lam_spec,
        submodel_hook=diagnostic.submodel_hook,
    )
    transfer_differential_physical_state(source_solution, custom_charge_model)
    custom_charge_solution = pybamm.Simulation(
        custom_charge_model,
        parameter_values=parameter_values,
        experiment=pybamm.Experiment(["Charge at 1C for 20 seconds"]),
        var_pts=var_pts,
        solver=solver_factory(),
    ).solve()

    linear_stress = summarize_stress_lam_cycle(linear_charge_solution, parameter_values)
    custom_stress = summarize_stress_lam_cycle(custom_charge_solution, parameter_values)
    assert linear_stress["status"] == custom_stress["status"] == "available"
    assert not np.allclose(
        [
            linear_stress["compressive_stress_power_integral_s"],
            linear_stress["peak_compressive_stress_pa"],
        ],
        [
            custom_stress["compressive_stress_power_integral_s"],
            custom_stress["peak_compressive_stress_pa"],
        ],
        rtol=1e-10,
        atol=1e-10,
    )
    observables = extract_joule_mj1_dryout_observables(custom_charge_solution)
    assert observables["physical_state_valid"] is True
    li_residual = observables["lithium_balance_diagnostics_mol"][
        "inventory_vs_side_reactions_plus_lam_residual"
    ]
    assert np.isfinite(li_residual)
    assert abs(li_residual) < 1e-11


def _stage_a_test_checkpoints(tmp_path):
    import json

    from scripts import joule_mj1_cccv_stage_a_screen as screen

    _, endpoints = screen._source_contract()
    checkpoints = {}
    for cell_id, rpt_cycle in (
        (60, 200), (77, 200), (33, 300), (47, 300), (8, 400), (21, 400)
    ):
        history = endpoints[cell_id]["protocol_history"]
        path = tmp_path / "checkpoints" / f"cell_{cell_id}_rpt_{rpt_cycle}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "cell_id": cell_id,
                    "rpt_cycle": rpt_cycle,
                    "provenance": {
                        "cell_id": cell_id,
                        "rpt_cycle": rpt_cycle,
                        "protocol_code": history,
                        "completed_event": f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
                        "state_kind": "pybamm_solution",
                        "source": "joule_mj1_7d_forward.run_rpt_batch",
                    },
                    "batch": {
                        "cell_id": cell_id,
                        "rpt_cycle": rpt_cycle,
                        "history_code": history,
                        "mode_c_rate": 0.1,
                        "kind": "full_charge",
                        "batch_index": 17,
                    },
                }
            ),
            encoding="utf-8",
        )
        checkpoints[(cell_id, rpt_cycle)] = path
    return checkpoints


def _stage_a_write_complete_report(
    row,
    *,
    delta_mah,
    negative_lam,
    stress_power,
    peak_stress,
    wetted_end,
    status="completed",
    available_cycles=10,
):
    import json
    from pathlib import Path

    output_dir = Path(row["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    q0 = 3.5
    report = {
        "status": status,
        "completed_cycles": 10,
        "named_event_passed": 60,
        "named_event_expected": 60,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": q0},
            {"cycle_index": 10, "status": "completed", "capacity_ah": q0 - delta_mah / 1000.0},
        ],
        "stress_lam_summary": {
            "available_cycles": available_cycles,
            "total_cycles": 10,
            "compressive_stress_pa_s_total": stress_power * 1e6,
            "tensile_stress_pa_s_total": stress_power * 0.5e6,
            "compressive_stress_power_integral_s_total": stress_power,
            "tensile_stress_power_integral_s_total": stress_power * 0.5,
            "peak_compressive_stress_pa": peak_stress,
            "peak_tensile_stress_pa": peak_stress * 0.5,
        },
        "loss_increments_cumulative_mol": {
            "negative_lam_lithium_loss_mol": negative_lam,
        },
        "wetted_fraction_end": wetted_end,
    }
    (output_dir / "cccv_interval_report.json").write_text(
        json.dumps(report), encoding="utf-8"
    )


def test_stage_a_legacy_14_rows_and_frozen_asymmetric_15_row_interaction(
    tmp_path, monkeypatch
):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from mscc_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from scripts import joule_mj1_cccv_interval as interval
    from scripts import joule_mj1_cccv_stage_a_screen as screen

    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    model_dir = tmp_path / "shared_n8_model"
    for path in (data_dir, results_dir, model_dir):
        path.mkdir()
    checkpoints = _stage_a_test_checkpoints(tmp_path)
    monkeypatch.setattr(screen, "_resolve_checkpoints", lambda _results: checkpoints)

    legacy_manifest = screen.prepare(
        screen._parser().parse_args(
            [
                "prepare",
                "--manifest", str(results_dir / "legacy" / "manifest.json"),
                "--data-dir", str(data_dir),
                "--results-dir", str(results_dir),
            ]
        )
    )
    legacy = json.loads(legacy_manifest.read_text(encoding="utf-8"))
    assert len(legacy["rows"]) == legacy["row_count"] == 14
    assert legacy["slice_counts"] == {"slice_1": 10, "slice_2": 4}
    assert legacy["rows"][13]["row_id"] == "l8_ctrl4_gr_siox_composite"
    assert legacy["rows"][13]["run_eligibility"] == "pending_curve_freeze"
    assert screen._gr_siox_freeze_state("gr_siox_composite")[0] is False
    assert screen.run_one(SimpleNamespace(manifest=legacy_manifest, index=13)) == 3

    current_manifest = screen.prepare(
        screen._parser().parse_args(
            [
                "prepare",
                "--manifest", str(results_dir / "current" / "manifest.json"),
                "--data-dir", str(data_dir),
                "--results-dir", str(results_dir),
                "--model-dir", str(model_dir),
                "--volume-stress-mode", FROZEN_GR_SIOX_MODE_NAME,
                "--include-gr-siox-asym-row",
            ]
        )
    )
    current = json.loads(current_manifest.read_text(encoding="utf-8"))
    assert len(current["rows"]) == current["row_count"] == 15
    assert current["slice_counts"] == {"slice_1": 10, "slice_2": 5}
    assert Path(current["model_dir"]) == model_dir.resolve()
    assert current["rows"][13]["run_eligibility"] == "ready"
    row14 = current["rows"][14]
    assert row14["row_id"] == "l8_ctrl5_gr_siox_asymmetric_stress_bnm8"
    assert row14["slice"] == 2
    assert (row14["cell_id"], row14["start_rpt"], row14["end_rpt"]) == (8, 400, 500)
    assert row14["nominal_protocol_code"] == row14["protocol_code"] == "D"
    assert row14["counterfactual_protocol_code"] is None
    assert row14["seven_d_mode"] == "b0_corner"
    assert row14["lam_mode"] == "asymmetric_stress"
    assert row14["lam_beta_n_log10"] == -8.0
    assert row14["volume_stress_mode"] == FROZEN_GR_SIOX_MODE_NAME
    assert row14["enable_stress_lam_telemetry"] is True
    assert row14["max_cycles"] == row14["probe_every"] == 10
    assert screen._validate_execution_row(row14, 14) == (True, None)
    invalid_row14 = dict(row14, lam_beta_n_log10=-7.0)
    with pytest.raises(ValueError, match="row 14 must run B0"):
        screen._validate_execution_row(invalid_row14, 14)
    with pytest.raises(ValueError, match="row 13 must run B0"):
        screen._validate_execution_row(dict(current["rows"][13], extra_reservoir_ul=25.0), 13)
    with pytest.raises(ValueError, match="row 14 must run B0"):
        screen._validate_execution_row(dict(row14, extra_reservoir_ul=25.0), 14)

    interval_calls = []
    complete_report = {
        "status": "completed",
        "completed_cycles": 10,
        "named_event_passed": 60,
        "named_event_expected": 60,
        "capacity_probes": [
            {"cycle_index": 0, "status": "completed", "capacity_ah": 3.5},
            {"cycle_index": 10, "status": "completed", "capacity_ah": 3.49},
        ],
        "stress_lam_summary": {
            "available_cycles": 10,
            "total_cycles": 10,
            "compressive_stress_pa_s_total": 1.0e8,
            "tensile_stress_pa_s_total": 5.0e7,
            "compressive_stress_power_integral_s_total": 1.0e5,
            "tensile_stress_power_integral_s_total": 2.0e4,
            "peak_compressive_stress_pa": 2.0e8,
            "peak_tensile_stress_pa": 1.0e8,
        },
    }
    monkeypatch.setattr(
        interval,
        "run",
        lambda args: interval_calls.append(args) or complete_report,
    )
    assert screen.run_one(SimpleNamespace(manifest=legacy_manifest, index=0)) == 0
    assert interval_calls[0].cell_id == 60
    interval_calls.clear()
    assert screen.run_one(SimpleNamespace(manifest=current_manifest, index=14)) == 0
    assert len(interval_calls) == 1
    assert interval_calls[0].lam_mode == "asymmetric_stress"
    assert interval_calls[0].lam_beta_n_log10 == -8.0
    assert interval_calls[0].volume_stress_mode == FROZEN_GR_SIOX_MODE_NAME
    assert Path(interval_calls[0].model_dir) == model_dir.resolve()
    partial_telemetry_report = {
        **complete_report,
        "stress_lam_summary": {**complete_report["stress_lam_summary"], "available_cycles": 9},
    }
    monkeypatch.setattr(interval, "run", lambda args: partial_telemetry_report)
    assert screen.run_one(SimpleNamespace(manifest=current_manifest, index=13)) == 1

    reference_rows = screen._registered_rows(
        checkpoint_by_cell_rpt=checkpoints,
        output_root=results_dir / "reference_rows",
        volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
        model_dir=model_dir,
    )
    reference_manifest = results_dir / "reference_manifest.json"
    reference_manifest.write_text(
        json.dumps(
            {
                "row_count": 14,
                "results_dir": str(results_dir),
                "data_dir": str(data_dir),
                "rows": reference_rows,
            }
        ),
        encoding="utf-8",
    )
    _stage_a_write_complete_report(
        reference_rows[4],
        delta_mah=10.0,
        negative_lam=0.1,
        stress_power=4.0,
        peak_stress=40.0,
        wetted_end=0.8,
    )
    _stage_a_write_complete_report(
        reference_rows[12],
        delta_mah=13.0,
        negative_lam=0.4,
        stress_power=8.0,
        peak_stress=70.0,
        wetted_end=0.6,
    )
    _stage_a_write_complete_report(
        current["rows"][13],
        delta_mah=12.0,
        negative_lam=0.2,
        stress_power=6.0,
        peak_stress=60.0,
        wetted_end=0.7,
    )
    _stage_a_write_complete_report(
        current["rows"][14],
        delta_mah=20.0,
        negative_lam=0.7,
        stress_power=15.0,
        peak_stress=100.0,
        wetted_end=0.5,
    )
    current_before = json.loads(current_manifest.read_text(encoding="utf-8"))
    summary = screen.aggregate(
        SimpleNamespace(
            manifest=current_manifest,
            output_dir=results_dir / "aggregate_15",
            old_step_c_report=None,
            reference_manifest=reference_manifest,
        )
    )
    assert summary["row_count"] == 15
    assert summary["rows"][4]["status"] == "missing"
    assert summary["rows"][12]["status"] == "missing"
    baseline_comparison = summary["comparisons"]["l8_d_single_factor_controls_vs_row4"]
    assert "14" not in baseline_comparison
    assert baseline_comparison["13"]["deltas"]["q0_minus_q10_mah"] == pytest.approx(2.0)
    assert baseline_comparison["13"]["baseline_source"]["source_manifest"] == str(
        reference_manifest.resolve()
    )
    interaction = summary["comparisons"]["gr_siox_2x2_interaction"]
    assert interaction["status"] == "complete"
    assert interaction["rows"]["row_04"]["source_manifest"] == str(reference_manifest.resolve())
    assert interaction["rows"]["row_12"]["source_manifest"] == str(reference_manifest.resolve())
    assert interaction["rows"]["row_13"]["source_manifest"] == str(current_manifest.resolve())
    assert interaction["rows"]["row_14"]["source_manifest"] == str(current_manifest.resolve())
    assert interaction["effects"]["q0_minus_q10_mah"]["interaction"] == pytest.approx(5.0)
    assert interaction["effects"]["negative_lam_lithium_loss_mol"]["interaction"] == pytest.approx(0.2)
    assert interaction["effects"]["compressive_stress_power_integral_s_total"]["interaction"] == pytest.approx(5.0)
    assert interaction["effects"]["peak_compressive_stress_pa"]["interaction"] == pytest.approx(10.0)
    assert interaction["effects"]["wetted_fraction_end"]["interaction"] == pytest.approx(0.0)
    assert interaction["exact_waveform_match"] is False
    assert interaction["parameter_truth_available"] is False
    assert interaction["verdict_emitted"] is False
    assert json.loads(current_manifest.read_text(encoding="utf-8")) == current_before
    incomplete_components = {
        4: interaction["rows"]["row_04"],
        12: interaction["rows"]["row_12"],
        13: interaction["rows"]["row_13"],
        14: dict(interaction["rows"]["row_14"], wetted_fraction_end=None),
    }
    incomplete = screen._gr_siox_interaction(incomplete_components)
    assert incomplete["status"] == "incomplete"
    assert all(
        value is None
        for metric_effects in incomplete["effects"].values()
        for value in metric_effects.values()
    )
    failed_status_components = {
        4: interaction["rows"]["row_04"],
        12: interaction["rows"]["row_12"],
        13: interaction["rows"]["row_13"],
        14: dict(interaction["rows"]["row_14"], status="cycle_failed"),
    }
    assert screen._gr_siox_interaction(failed_status_components)["status"] == "incomplete"
    partial_telem_components = {
        4: interaction["rows"]["row_04"],
        12: interaction["rows"]["row_12"],
        13: dict(interaction["rows"]["row_13"], stress_telemetry_complete=False),
        14: interaction["rows"]["row_14"],
    }
    assert screen._gr_siox_interaction(partial_telem_components)["status"] == "incomplete"

    bad_row14_manifest_payload = json.loads(current_manifest.read_text(encoding="utf-8"))
    bad_row14_manifest_payload["rows"][14]["eleven_d_seed"] = 7
    bad_row14_manifest = results_dir / "bad_row14_manifest.json"
    bad_row14_manifest.write_text(json.dumps(bad_row14_manifest_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from current manifest row 14 on 'eleven_d_seed'"):
        screen.aggregate(
            SimpleNamespace(
                manifest=bad_row14_manifest,
                output_dir=results_dir / "aggregate_bad_row14",
                old_step_c_report=None,
                reference_manifest=reference_manifest,
            )
        )

    summary_14 = screen.aggregate(
        SimpleNamespace(
            manifest=legacy_manifest,
            output_dir=results_dir / "aggregate_14",
            old_step_c_report=None,
        )
    )
    assert summary_14["comparisons"]["gr_siox_2x2_interaction"] == {
        "status": "not_in_14_row_manifest"
    }

    bad_ref_rows = [dict(r) for r in reference_rows]
    bad_ref_rows[4] = dict(bad_ref_rows[4], eleven_d_seed=99)
    bad_ref_manifest = results_dir / "bad_reference_manifest.json"
    bad_ref_manifest.write_text(
        json.dumps(
            {
                "row_count": 14,
                "results_dir": str(results_dir),
                "data_dir": str(data_dir),
                "rows": bad_ref_rows,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="differs from current manifest row 13 on 'eleven_d_seed'"):
        screen.aggregate(
            SimpleNamespace(
                manifest=current_manifest,
                output_dir=results_dir / "aggregate_bad_ref",
                old_step_c_report=None,
                reference_manifest=bad_ref_manifest,
            )
        )
