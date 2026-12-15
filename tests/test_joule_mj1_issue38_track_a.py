from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cccv_simulation.issue38_track_a import (
    ACTIVATION_ENERGIES_J_MOL,
    arrhenius_factor,
    CONDITIONED_BRACKET_SOURCE_KIND,
    PLATING_JV_VARIABLE,
    lumped_thermal_config,
    _candidate_source_kind_for_proposal,
    _batch_initial_conservation,
    _compare_thermal_discharge_curves,
    compare_thermal_energy_convergence,
    _discharge_capacity_components,
    expected_lithium_pool_deltas_from_fluxes,
    p1_plating_perturbation,
    resolve_cell8_input_path,
    strict_conservation_gates,
    thermal_and_plating_step_diagnostics,
    _integrate_dead_lithium_conversion,
    validate_ai2020_clean_tail,
    validate_initial_liquid_integral_against_nominal_pore,
    verify_p1_fork_isolation,
)
from cccv_simulation.wetted_domain_forward import (
    _apply_wetted_lumped_heat_generation_scaling,
    _LUMPED_TEMPERATURE_VARIABLE,
    _NEGATIVE_JTOT_VARIABLE,
    _install_negative_jtot_atol,
    _negative_jtot_state_mapping,
    _remap_solution_to_discretised_y0_with_thermal_state,
    _thermal_transition_options_match,
    _validated_lumped_thermal_config,
)


@dataclass(eq=False)
class _Variable:
    name: str
    scale: float = 1.0
    reference: float = 0.0
    domain: tuple[str, ...] = ()


class _Vector:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def evaluate(self, inputs=None):
        return self.values.copy()


class _State:
    def __init__(self, y):
        self.y = np.asarray(y, dtype=np.float64).reshape(-1, 1)


class _ToySolution:
    def __init__(self, model, y, inputs=None):
        self.all_models = [model]
        self.all_ys = [np.asarray(y, dtype=np.float64).reshape(-1, 1)]
        self.all_inputs = [dict(inputs or {})]
        self.last_state = _State(y)
        self.t = np.asarray([0.0])


class _Series:
    def __init__(self, entries):
        self.entries = np.asarray(entries, dtype=np.float64)


class _FakeStepSolution:
    def __init__(self, times, values):
        self.t = np.asarray(times, dtype=np.float64)
        self._values = {name: _Series(entries) for name, entries in values.items()}

    def __getitem__(self, name):
        return self._values[name]


def _toy_isothermal_and_lumped_models(*, malformed_temperature=False):
    bulk_source = _Variable("bulk", domain=("negative electrode",))
    jtot_source = _Variable(_NEGATIVE_JTOT_VARIABLE)
    alg_source = _Variable("other algebraic")
    source = SimpleNamespace(
        len_rhs=152,
        len_alg=28,
        len_rhs_and_alg=180,
        y_slices={
            bulk_source: [slice(0, 152)],
            jtot_source: [slice(152, 157)],
            alg_source: [slice(157, 180)],
        },
        options={"thermal": "isothermal", "lithium plating": "partially reversible"},
    )

    bulk_target = _Variable("bulk", domain=("negative electrode",))
    temp_idx = 153 if malformed_temperature else 132
    temp_target = _Variable(
        _LUMPED_TEMPERATURE_VARIABLE,
        scale=298.15,
        reference=0.0,
    )
    jtot_target = _Variable(_NEGATIVE_JTOT_VARIABLE)
    alg_target = _Variable("other algebraic")
    bulk_slices = [slice(0, 132), slice(133, 153)]
    jtot_start = 153
    target = SimpleNamespace(
        len_rhs=153,
        len_alg=28,
        len_rhs_and_alg=181,
        y_slices={
            bulk_target: bulk_slices,
            temp_target: [slice(temp_idx, temp_idx + 1)],
            jtot_target: [slice(jtot_start, jtot_start + 5)],
            alg_target: [slice(158, 181)],
        },
        options={"thermal": "lumped", "lithium plating": "partially reversible"},
        concatenated_initial_conditions=_Vector(
            np.r_[np.zeros(132), 1.0, np.zeros(48)]
        ),
    )
    return source, target


def test_default_152_state_mapping_remains_isothermal_and_has_no_thermal_identity():
    source, _ = _toy_isothermal_and_lumped_models()
    mapping = _negative_jtot_state_mapping(source)
    assert mapping["rhs_count"] == 152
    assert mapping["state_count"] == 180
    assert mapping["state_indices"] == [152, 153, 154, 155, 156]
    assert "thermal_state" not in mapping
    assert _validated_lumped_thermal_config(None) is None


def test_lumped_thermal_state_uses_named_layout_and_maps_from_isothermal_source(monkeypatch):
    import pybamm

    source, target = _toy_isothermal_and_lumped_models()
    source_y = np.arange(180, dtype=np.float64)
    source_solution = _ToySolution(source, source_y)
    monkeypatch.setattr(pybamm, "Solution", _ToySolution)

    target_mapping = _negative_jtot_state_mapping(target, thermal_enabled=True)
    assert target_mapping["rhs_count"] == 153
    assert target_mapping["state_count"] == 181
    assert target_mapping["state_indices"] == [153, 154, 155, 156, 157]
    assert target_mapping["thermal_state"]["variable_name"] == _LUMPED_TEMPERATURE_VARIABLE
    assert target_mapping["thermal_state"]["state_indices"] == [132]
    assert target_mapping["thermal_state"]["scale"] == 298.15

    mapped, audit = _remap_solution_to_discretised_y0_with_thermal_state(
        source_solution,
        target,
        electrolyte_multiplier=1.0,
        initial_temperature_k=298.15,
    )
    assert mapped.shape == (181,)
    assert np.array_equal(mapped[:132], source_y[:132])
    assert mapped[132] == 1.0
    assert np.array_equal(mapped[133:153], source_y[132:152])
    assert audit["thermal_state"]["mapping"] == "registered_initial_temperature_from_parameter_values"


def test_lumped_thermal_state_maps_native_temperature_on_thermal_continuation(monkeypatch):
    import pybamm

    _source_isothermal, target = _toy_isothermal_and_lumped_models()
    source_model = SimpleNamespace(
        len_rhs=153,
        len_alg=28,
        len_rhs_and_alg=181,
        y_slices={
            _Variable("bulk", domain=("negative electrode",)): [slice(0, 132), slice(133, 153)],
            _Variable(_LUMPED_TEMPERATURE_VARIABLE, scale=298.15): [slice(132, 133)],
            _Variable(_NEGATIVE_JTOT_VARIABLE): [slice(153, 158)],
            _Variable("other algebraic"): [slice(158, 181)],
        },
        options={"thermal": "lumped", "lithium plating": "partially reversible"},
    )
    source_y = np.arange(181, dtype=np.float64)
    source_y[132] = 1.01
    source_solution = _ToySolution(source_model, source_y)
    monkeypatch.setattr(pybamm, "Solution", _ToySolution)

    mapped, audit = _remap_solution_to_discretised_y0_with_thermal_state(
        source_solution,
        target,
        electrolyte_multiplier=1.0,
        initial_temperature_k=298.15,
    )
    assert mapped[132] == pytest.approx(1.01)
    assert audit["thermal_state"]["mapping"] == "named_native_temperature_field"
    assert audit["thermal_state"]["temperature_k_min"] == pytest.approx(298.15 * 1.01)


def test_malformed_lumped_layout_fails_closed_instead_of_guessing_temperature_index():
    _source, malformed = _toy_isothermal_and_lumped_models(malformed_temperature=True)
    with pytest.raises(ValueError, match="differential state"):
        _negative_jtot_state_mapping(malformed, thermal_enabled=True)


def test_lumped_component_atol_is_applied_to_named_jtot_only():
    _source, model = _toy_isothermal_and_lumped_models()
    result = _install_negative_jtot_atol(
        model,
        solver=SimpleNamespace(atol=1e-12),
        candidate=1e-10,
        allow_cv=False,
        thermal_enabled=True,
    )
    values = model.atol
    assert np.all(values[[153, 154, 155, 156, 157]] == 1e-10)
    assert values[132] == 1e-12
    assert result["negative_jtot_atol_thermal_enabled"] is True
    assert result["thermal_state"]["state_indices"] == [132]


def test_thermal_jtot_audit_accepts_named_temperature_and_exact_component_layout():
    from cccv_simulation.rpt_protocol import _negative_jtot_atol_audit_matches_batch

    entry = {
        "state_count": 181,
        "rhs_count": 153,
        "alg_count": 28,
        "state_indices": [153, 154, 155, 156, 157],
        "variable_name": _NEGATIVE_JTOT_VARIABLE,
        "variable_aliases": [{"class": "Variable", "ranges": [[153, 158]], "scale": 1.0, "reference": 0.0}],
        "scale": 1.0,
        "reference": 0.0,
        "negative_jtot_atol_thermal_enabled": True,
        "thermal_state": {
            "variable_name": _LUMPED_TEMPERATURE_VARIABLE,
            "rhs_count": 153,
            "state_indices": [132],
            "scale": 298.15,
            "reference": 0.0,
        },
        "negative_jtot_atol_a_m2": 1e-10,
        "base_atol": 1e-12,
        "unchanged_count": 176,
        "run_key": "rpt100",
        "model_identity": 1,
        "initial_source": "solver.atol",
        "negative_jtot_atol_allow_cv": True,
        "applied_before_solver_setup": True,
        "phase": "rpt100_step",
        "step_index": 0,
        "model_atol_values_at_state_indices": [1e-10] * 5,
        "cv_current_state_indices": [],
        "cv_current_atol_values": [],
        "cv_current_variable_aliases": [],
        "cv_current_variable_name": "Current variable [A]",
    }
    batch = {"steps": [{"phase": "rpt100_step"}]}
    assert _negative_jtot_atol_audit_matches_batch([entry], batch, 1e-10)
    malformed = {**entry, "thermal_state": {**entry["thermal_state"], "state_indices": [153]}}
    assert not _negative_jtot_atol_audit_matches_batch([malformed], batch, 1e-10)


def test_reloaded_native_isothermal_state_maps_to_lumped_and_continues(tmp_path, monkeypatch):
    import pybamm
    from cccv_simulation.issue38_track_a import _atomic_solution_pickle, _load_solution_pickle

    source, target = _toy_isothermal_and_lumped_models()
    original_y = np.arange(180, dtype=np.float64)
    original_solution = _ToySolution(source, original_y)
    monkeypatch.setattr(pybamm, "Solution", _ToySolution)
    checkpoint = _atomic_solution_pickle(tmp_path / "native.pkl", original_solution)
    reloaded = _load_solution_pickle(checkpoint)
    mapped, audit = _remap_solution_to_discretised_y0_with_thermal_state(
        reloaded,
        target,
        electrolyte_multiplier=1.0,
        initial_temperature_k=298.15,
    )
    assert np.array_equal(reloaded.last_state.y.reshape(-1), original_y)
    assert mapped[132] == 1.0
    assert audit["thermal_state"]["mapping"] == "registered_initial_temperature_from_parameter_values"


def test_thermal_and_p1_changes_produce_distinct_issue36_cache_context_keys():
    from cccv_simulation.step_runtime_cache import StepRuntimeCache

    cache = StepRuntimeCache()
    solver = SimpleNamespace(rtol=1e-7, atol=1e-12, options={}, root_method=None)
    p0 = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.2)
    p1 = (*p0[:3], -8.60206, *p0[4:])
    base_values = {"parameter": 1.0}
    thermal = lumped_thermal_config()
    high_h = lumped_thermal_config(heat_transfer_coefficient_w_m2_k=56.0)

    def key(theta, config):
        return cache.context_key(
            parameter_values=base_values,
            log10_7d_parameters=theta,
            solver=solver,
            var_pts={"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10},
            physics_options={"thermal_config": config, "builder": "wetted"},
        )

    p0_thermal = key(p0, thermal)
    assert p0_thermal == key(p0, thermal)
    assert p0_thermal != key(p1, thermal)
    assert p0_thermal != key(p0, high_h)


def test_p1_perturbs_only_registered_axis_and_parent_branch_state_stays_unchanged():
    specs = [SimpleNamespace(name=f"axis_{i}", upper=0.0) for i in range(7)]
    specs[3] = SimpleNamespace(name="plating_rate_constant", upper=-8.60206)
    p0 = (-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558)
    parent_y = np.asarray([1.0, 2.0, 3.0])
    solution = SimpleNamespace(last_state=SimpleNamespace(y=parent_y.copy()))
    boundary = {"solid": {"plated_mol": 1e-6}, "liquid": 0.005}
    handoff = {"target_solid_lithium": {"plated_mol": 1e-6}}
    perturbed = p1_plating_perturbation(p0, prior_specs=specs)
    audit = verify_p1_fork_isolation(
        parent_solution=solution,
        parent_native_y_before=parent_y.copy(),
        parent_boundary_before=boundary,
        parent_handoff_before=handoff,
        parent_boundary_after=boundary,
        parent_handoff_after=handoff,
    )
    assert perturbed[3] == -8.60206
    assert [i for i, (left, right) in enumerate(zip(p0, perturbed)) if left != right] == [3]
    assert audit["p1_fork_isolated"] is True


def test_synthetic_11d_config_names_map_to_fixed_draw_order():
    from identification_7d.fixed_parameters import _EXPECTED_11D_CONFIG_NAMES
    from cccv_simulation.issue38_track_a import _fixed_draw_physical_vector

    values = {name: float(index + 1) for index, name in enumerate(_EXPECTED_11D_CONFIG_NAMES)}
    result = _fixed_draw_physical_vector(_EXPECTED_11D_CONFIG_NAMES, values)
    assert result == tuple(float(index + 1) for index in range(11))
    with pytest.raises(ValueError, match="names/order"):
        _fixed_draw_physical_vector(_EXPECTED_11D_CONFIG_NAMES[:-1], values)


def test_track_a_registered_p0_mode_assembles_as_an_explicit_prior_draw():
    from cccv_simulation.issue38_track_a import (
        _candidate_parameter_bundle,
        _load_runtime_configs,
    )
    from identification_11d.sbi_0p1c_prior import sample_prior
    from identification_7d.prior import load_li2025_7d_prior

    root = Path(__file__).resolve().parents[1]
    sim_cfg, mech_cfg, _domain_cfg, prior_cfg = _load_runtime_configs(root)
    draws, _ = sample_prior(prior_cfg, 1, seed=3811)
    specs = load_li2025_7d_prior(root / "configs/internal/joule_mj1_7d_prior_margins.json")
    p0 = tuple(float(spec.mode) for spec in specs)
    candidate, _physical, _mechanism, _reservoir = _candidate_parameter_bundle(
        coordinates=draws[0],
        prior_config=prior_cfg,
        mech_config=mech_cfg,
        p0_log10=p0,
    )
    assert candidate.seven_d_role == "explicit_prior_draw"
    assert candidate.seven_d_log10_values == p0
    assert candidate.model_keys_verified is True


def test_ai2020_clean_tail_validator_requires_the_full_anchored_20_by_74_record():
    result = {
        "material_volume_porosity_candidate": True,
        "continuation_state_provenance": {
            "rpt_cycle": 100,
            "completed_event": "rpt100_two_mode_protocol_complete",
            "full_rpt_protocol_complete": True,
            "conditioned_prefix_not_simulated": True,
            "scope": "conditioned_rpt100_tail",
            "expected_batch_count": 20,
            "completed_batch_count": 20,
            "expected_step_count": 74,
            "completed_step_count": 74,
        },
        "candidate_provenance": {
            "source_kind": "pure_synthetic_11d_prior_draw",
            "source_checkpoint": None,
            "posterior_sha256": None,
        },
    }
    assert validate_ai2020_clean_tail(result)["status"] == "validated"
    result["continuation_state_provenance"]["completed_step_count"] = 73
    with pytest.raises(ValueError, match="20-batch/74-step"):
        validate_ai2020_clean_tail(result)


def test_cell8_preopen_guard_rejects_noncell8_path_and_symlink(tmp_path):
    root = tmp_path / "data"
    allowed = root / "LG_MJ1/observations/cell_8/rpt_100/observation_qv.npy"
    allowed.parent.mkdir(parents=True)
    allowed.write_bytes(b"cell8")
    assert resolve_cell8_input_path(root, allowed) == allowed.resolve()

    sealed = root / "LG_MJ1/observations/cell_9/rpt_100/observation_qv.npy"
    sealed.parent.mkdir(parents=True)
    sealed.write_bytes(b"cell9")
    symlink = allowed.parent / "from_other_cell.npy"
    symlink.symlink_to(sealed)
    with pytest.raises(PermissionError):
        resolve_cell8_input_path(root, symlink)


def test_liquid_ledger_labels_raw_config_delta_and_strict_pore_gate_never_rounds():
    from cccv_simulation.issue38_track_a import initial_liquid_inventory_ledger

    ledger = initial_liquid_inventory_ledger(
        actual_pore_volume_m3=4.0e-6,
        actual_liquid_lithium_mol=1200.0 * 4.0e-6,
        nominal_reservoir={
            "jelly_roll_electrolyte_volume_m3": 3.9e-6,
            "jelly_roll_lithium_mol": 1200.0 * 3.9e-6,
            "jelly_roll_ec_mol": 4541.0 * 3.9e-6,
            "external_reservoir_volume_m3": 0.0,
            "external_reservoir_lithium_mol": 0.0,
            "external_reservoir_ec_mol": 0.0,
        },
    )
    assert ledger["definition"] == "initial_state_definition_difference"
    assert ledger["raw_signed_delta_unrounded"]["pore_volume_m3"] == pytest.approx(1e-7)
    gates = strict_conservation_gates(lithium_residuals_mol=[0.0], pore_residuals_m3=[1e-20])
    assert gates["pore_exact_zero_passed"] is False
    assert gates["pore_residuals_rounded_or_truncated"] is False


def test_native_liquid_integral_gate_uses_nominal_initial_wet_pore_and_records_raw_delta():
    gate = validate_initial_liquid_integral_against_nominal_pore(
        direct_liquid_lithium_mol=0.004994568,
        nominal_wet_pore_volume_m3=4.16214e-6,
    )
    assert gate["matches_nominal_1200_mol_m3_times_initial_wet_pore"] is True
    assert gate["raw_initial_state_definition_difference_mol"] == 0.0
    failed = validate_initial_liquid_integral_against_nominal_pore(
        direct_liquid_lithium_mol=0.00499455,
        nominal_wet_pore_volume_m3=4.16214e-6,
    )
    assert failed["matches_nominal_1200_mol_m3_times_initial_wet_pore"] is False


def test_stepwise_lumped_heat_balance_and_directional_plating_integrals():
    assert PLATING_JV_VARIABLE == (
        "X-averaged negative electrode lithium plating volumetric interfacial current density [A.m-3]"
    )
    config = lumped_thermal_config()
    volume = config["cell_volume_m3"]
    net_heat_density = 84.2 / volume
    solution = _FakeStepSolution(
        [0.0, 1.0],
        {
            "Volume-averaged cell temperature [K]": [298.15, 300.15],
            "Volume-averaged total heating [W.m-3]": [2 * net_heat_density] * 2,
            "Surface total cooling [W.m-3]": [-net_heat_density] * 2,
            "Cell thermal volume [m3]": [volume] * 2,
            "Negative electrode surface potential difference [V]": [0.02, 0.02],
            "Negative electrode SEI film overpotential [V]": [0.03, 0.03],
            PLATING_JV_VARIABLE: [-1.0, 1.0],
        },
    )
    record = thermal_and_plating_step_diagnostics(solution, thermal_config=config)
    assert record["heat_balance_residual_j"] == pytest.approx(0.0, abs=1e-8)
    assert record["negative_sei_included_overpotential_observed"] is True
    assert record["deposition_flux_integral_mol"] > 0.0
    assert record["stripping_flux_integral_mol"] > 0.0


def test_arrhenius_reference_temperature_is_exactly_unity_and_invalid_state_fails():
    assert all(
        arrhenius_factor(298.15, energy) == 1.0
        for energy in ACTIVATION_ENERGIES_J_MOL.values()
    )
    with pytest.raises(ValueError):
        arrhenius_factor(0.0, 10.0)


def test_brentq_stoichiometry_proposal_has_conditioned_provenance():
    assert _candidate_source_kind_for_proposal("synthetic_prior_screen") == (
        "pure_synthetic_11d_prior_draw"
    )
    assert _candidate_source_kind_for_proposal("stoichiometry_only_ocv_bracket") == (
        CONDITIONED_BRACKET_SOURCE_KIND
    )
    with pytest.raises(ValueError, match="unregistered"):
        _candidate_source_kind_for_proposal("unknown")


def test_signed_lithium_fluxes_close_every_pool_without_counting_reaction_as_error():
    changes = expected_lithium_pool_deltas_from_fluxes(
        j_n_signed_mol=2.0,
        j_p_signed_mol=-2.0,
        j_sei_signed_mol=-0.3,
        j_crack_signed_mol=-0.05,
        deposition_mol=1.0,
        stripping_mol=0.4,
        dead_conversion_mol=0.1,
        lam_negative_mol=0.01,
        lam_positive_mol=0.02,
    )
    assert changes["negative_particles_mol"] == pytest.approx(-2.01)
    assert changes["positive_particles_mol"] == pytest.approx(1.98)
    assert changes["plated_mol"] == pytest.approx(0.5)
    assert changes["dead_mol"] == pytest.approx(0.1)
    assert sum(changes.values()) == pytest.approx(0.0, abs=1e-14)


def test_discharge_capacity_components_keep_cc_cv_and_total_separate():
    result = _discharge_capacity_components([
        {"phase": "CC1", "discharge_capacity_change_ah": 0.0},
        {"phase": "discharge_CC", "discharge_capacity_change_ah": 2.1},
        {"phase": "discharge_CV", "discharge_capacity_change_ah": 0.3},
    ])
    assert result == {"q_cc_ah": 2.1, "q_cv_ah": 0.3, "q_total_ah": 2.4}


def test_batch_initial_conservation_returns_per_pool_and_pore_residuals():
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(1, 2, 3, 4, 5, 6)
    handoff = WettedDomainHandoff(1, 1, 0.5, 0.5, 2.0, solid)
    result = _batch_initial_conservation(
        {
            "forward": {
                "initial_state_audit": {
                    "solid_lithium_mol": {
                        "negative_particles_mol": 1.0,
                        "positive_particles_mol": 2.0,
                        "planar_sei_mol": 3.0,
                        "crack_sei_mol": 4.0,
                        "plated_mol": 5.0,
                        "dead_mol": 6.0,
                    },
                    "electrolyte_lithium_mol": 0.5,
                    "accessible_pore_volume_m3": 2.0 + 1e-16,
                }
            },
            "whole_cell_lithium_balance_residual_mol": 0.0,
        },
        handoff,
    )
    assert result["max_abs_li_residual_mol"] == 0.0
    assert result["raw_pore_volume_residual_m3"] == pytest.approx(1e-16)


def test_lumped_rhs_scales_generation_once_and_keeps_signed_cooling_physical():
    import pybamm
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    temperature = pybamm.Variable(_LUMPED_TEMPERATURE_VARIABLE)
    fraction = pybamm.InputParameter(ACCESSIBLE_DOMAIN_INPUT)
    model = SimpleNamespace(
        options={"thermal": "lumped", "use lumped thermal capacity": "true"},
        variables={
            "Volume-averaged total heating [W.m-3]": pybamm.Scalar(10.0),
            "Lumped contact resistance heating [W.m-3]": pybamm.Scalar(0.0),
            "Surface total cooling [W.m-3]": pybamm.Scalar(-2.0),
            "Volume-averaged effective heat capacity [J.K-1.m-3]": pybamm.Scalar(2.0),
            ACCESSIBLE_DOMAIN_INPUT: fraction,
        },
        rhs={temperature: pybamm.Scalar(0.0)},
    )
    _apply_wetted_lumped_heat_generation_scaling(model)
    rhs = float(model.rhs[temperature].evaluate(inputs={ACCESSIBLE_DOMAIN_INPUT: 0.5}))
    assert rhs == pytest.approx((0.5 * 10.0 - 2.0) / 2.0)
    assert model.variables["Surface total cooling [W.m-3]"].evaluate() == -2.0
    model.options["use lumped thermal capacity"] = "false"
    with pytest.raises(ValueError, match="both registered lumped"):
        _apply_wetted_lumped_heat_generation_scaling(model)


def test_thermal_option_transition_tracks_lumped_capacity_flag():
    common = {"lithium plating": "partially reversible"}
    assert _thermal_transition_options_match(
        {**common, "thermal": "isothermal", "use lumped thermal capacity": "false"},
        {**common, "thermal": "lumped", "use lumped thermal capacity": "true"},
    )
    assert _thermal_transition_options_match(
        {**common, "thermal": "lumped", "use lumped thermal capacity": "true"},
        {**common, "thermal": "lumped", "use lumped thermal capacity": "true"},
    )
    assert not _thermal_transition_options_match(
        {**common, "thermal": "isothermal", "use lumped thermal capacity": "false"},
        {**common, "thermal": "lumped", "use lumped thermal capacity": "false"},
    )


def test_half_wet_thermal_integral_scales_generation_once_only():
    config = lumped_thermal_config()
    volume = config["cell_volume_m3"]
    source = 84.2 / volume
    solution = _FakeStepSolution(
        [0.0, 1.0],
        {
            "Volume-averaged cell temperature [K]": [298.15, 298.15],
            "Volume-averaged total heating [W.m-3]": [2 * source, 2 * source],
            "Surface total cooling [W.m-3]": [-source, -source],
            "Cell thermal volume [m3]": [volume, volume],
            "Negative electrode surface potential difference [V]": [0.02, 0.02],
            "Negative electrode SEI film overpotential [V]": [0.03, 0.03],
            PLATING_JV_VARIABLE: [-1.0, 1.0],
        },
    )
    record = thermal_and_plating_step_diagnostics(
        solution, thermal_config=config, accessible_fraction=0.5
    )
    assert record["integrated_heat_plus_cooling_j"] == pytest.approx(0.0)
    assert record["heat_balance_passed"] is True
    assert record["wet_fraction_applied_to_generation_once"] is True
    assert record["cooling_and_cell_capacity_scaled_with_wetting"] is False


def test_dead_lithium_flux_uses_uniform_df_n_weights_without_assuming_model_mesh():
    import pybamm

    class SpatialSeries:
        def __init__(self, values):
            self.entries = np.asarray(values, dtype=np.float64)

    class Step:
        t = np.asarray([0.0, 1.0])

        def __getitem__(self, name):
            if name == "Negative SEI thickness [m]":
                return SpatialSeries([[5e-9, 5e-9], [5e-9, 5e-9]])
            if name == "Negative lithium plating concentration [mol.m-3]":
                return SpatialSeries([[1.0, 1.0], [1.0, 1.0]])
            raise KeyError(name)

    model = SimpleNamespace(
        default_submesh_types={"negative electrode": pybamm.Uniform1DSubMesh}
    )
    solution = SimpleNamespace(cycles=[SimpleNamespace(steps=[Step()])], all_models=[model])
    amount = _integrate_dead_lithium_conversion(
        solution,
        accessible_fraction=1.0,
        gamma0_s=1.0,
        sei_reference_thickness_m=5e-9,
    )
    assert amount == pytest.approx(0.076 * 8.5e-5)


def test_numerical_isothermal_limit_requires_stepwise_temperature_qv_and_capacity_convergence():
    result = _compare_thermal_discharge_curves(
        isothermal_q_ah=[0.0, 0.5, 1.0],
        isothermal_voltage_v=[4.0, 3.5, 3.0],
        thermal_curves=[
            {
                "heat_transfer_coefficient_w_m2_k": h,
                "q_ah": q,
                "voltage_v": v,
                "temperature_k": t,
            }
            for h, q, v, t in [
                (28.0, [0.0, 0.5, 0.99], [4.0, 3.48, 2.98], [298.15, 298.4]),
                (280.0, [0.0, 0.5, 0.999], [4.0, 3.498, 2.998], [298.15, 298.2]),
                (2800.0, [0.0, 0.5, 1.0], [4.0, 3.5, 3.0], [298.15, 298.151]),
            ]
        ],
    )
    assert result["temperature_qv_and_cutoff_capacity_converge_stepwise"] is True
    assert result["analytical_arrhenius_unity_is_not_used_as_the_physical_gate"] is True


def test_thermal_energy_convergence_compares_cc_cv_and_rest_under_quarter_threshold():
    coarse = [
        {
            "batch_index": 0,
            "step_index": index,
            "protocol_phase": phase,
            "heat_balance_threshold_j": 0.04,
            "integrated_heat_plus_cooling_j": float(index),
            "stored_energy_change_j": float(index) + 0.1,
            "heat_balance_passed": True,
        }
        for index, phase in enumerate(("cc", "cv", "rest"))
    ]
    fine = [
        {
            **record,
            "integrated_heat_plus_cooling_j": record["integrated_heat_plus_cooling_j"] + 0.001,
            "stored_energy_change_j": record["stored_energy_change_j"] + 0.001,
        }
        for record in coarse
    ]
    result = compare_thermal_energy_convergence(coarse, fine)
    assert result["required_cc_cv_rest_phases_present"] is True
    assert result["coarse_fine_differences_below_quarter_threshold"] is True
    assert result["fine_solution_closes_each_step"] is True
    assert result["thermal_energy_convergence_passed"] is True
