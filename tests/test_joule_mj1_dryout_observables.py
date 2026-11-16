"""Tests for spatial-product solid lithium integration in wetted/dry-out ledgers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
from mscc_simulation.dryout_observables import extract_joule_mj1_dryout_observables
from mscc_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT, SolidLithiumInventory
from mscc_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward,
    WettedDomainHandoff,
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
