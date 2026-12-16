from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import plot_issue38_track_a_figures as track_a_figures
from cccv_simulation.issue38_track_a import (
    ACTIVATION_ENERGIES_J_MOL,
    arrhenius_factor,
    CONDITIONED_BRACKET_SOURCE_KIND,
    PLATING_JV_VARIABLE,
    lumped_thermal_config,
    _candidate_source_kind_for_proposal,
    _batch_initial_conservation,
    _candidate_indexed_conservation_rows,
    _compare_thermal_discharge_curves,
    compare_thermal_energy_convergence,
    _thermal_cache_equivalence_passed,
    _tightened_solver_rtol_preserving_registered_atol,
    _discharge_capacity_components,
    expected_lithium_pool_deltas_from_fluxes,
    p1_plating_perturbation,
    load_cell8_wave1b_observations,
    _wave1b_observed_shape_metrics,
    resolve_cell8_input_path,
    strict_conservation_gates,
    _hard_conservation_gate,
    _collect_p1_cycle_step_records,
    _load_verified_cccv_anchor,
    _solution_endpoint_value,
    thermal_and_plating_step_diagnostics,
    _integrate_dead_lithium_conversion,
    validate_ai2020_clean_tail,
    validate_initial_liquid_integral_against_nominal_pore,
    verify_p1_fork_isolation,
    _wave1b_assign_lifetime_history,
    _accepted_boundary_transition_parts,
)
from cccv_simulation.wetted_domain_forward import (
    _apply_wetted_lumped_heat_generation_scaling,
    _install_issue38_flux_diagnostic_accumulators,
    _issue38_flux_diagnostic_state_names,
    _negative_jtot_state_mapping,
    _thermal_state_identity,
    _initialise_wetted_domain_from_state_with_thermal,
    _LUMPED_TEMPERATURE_VARIABLE,
    _NEGATIVE_JTOT_VARIABLE,
    _install_negative_jtot_atol,
    _negative_jtot_state_mapping,
    _remap_solution_to_discretised_y0_with_thermal_state,
    _initialise_wetted_domain_from_state_native_vector,
    _temperature_state_rhs_to_k_s,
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
        options={
            "thermal": "lumped",
            "use lumped thermal capacity": "true",
            "lithium plating": "partially reversible",
        },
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


def _configure_thermal_initializer_test_target(monkeypatch, model):
    import pybamm
    import cccv_simulation.wetted_domain as wetted_domain
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    monkeypatch.setattr(pybamm, "Solution", _ToySolution)
    monkeypatch.setattr(
        wetted_domain,
        "initialise_wetted_domain_from_state",
        lambda *_args, **_kwargs: None,
    )
    model.variables = {ACCESSIBLE_DOMAIN_INPUT: object()}
    model.param = SimpleNamespace(physical_electrode_area=1.0)
    model.initial_conditions = {
        _Variable("Porosity times concentration [mol.m-3]"): 1200.0,
    }
    model.set_initial_conditions_from = lambda *_args, **_kwargs: None


def test_wetted_thermal_initializer_maps_directly_from_isothermal_source(monkeypatch):
    source, target = _toy_isothermal_and_lumped_models()
    _configure_thermal_initializer_test_target(monkeypatch, target)
    source_solution = _ToySolution(source, np.zeros(180))

    audit = _initialise_wetted_domain_from_state_with_thermal(
        target,
        source_solution,
        fraction_before=1.0,
        fraction_after=1.0,
        liquid_lithium_before_mol=0.5,
        liquid_lithium_after_mol=0.5,
    )

    assert audit["thermal_state_transition"] == ["isothermal", "lumped"]
    assert audit["electrolyte_concentration_multiplier"] == pytest.approx(1.0)


def test_wetted_thermal_initializer_accepts_native_lumped_continuation(monkeypatch):
    _source, lumped_source = _toy_isothermal_and_lumped_models()
    _configure_thermal_initializer_test_target(monkeypatch, lumped_source)
    _source2, target = _toy_isothermal_and_lumped_models()
    _configure_thermal_initializer_test_target(monkeypatch, target)
    source_solution = _ToySolution(lumped_source, np.zeros(181))

    audit = _initialise_wetted_domain_from_state_with_thermal(
        target,
        source_solution,
        fraction_before=1.0,
        fraction_after=1.0,
        liquid_lithium_before_mol=0.5,
        liquid_lithium_after_mol=0.5,
    )

    assert audit["thermal_state_transition"] == ["lumped", "lumped"]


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
    flux_diagnostic_entry = {
        **entry,
        "state_count": 199,
        "rhs_count": 171,
        "alg_count": 28,
        "state_indices": [171, 172, 173, 174, 175],
        "unchanged_count": 194,
        "issue38_flux_diagnostic_state_count": 18,
        "thermal_state": {
            **entry["thermal_state"],
            "rhs_count": 171,
            "state_indices": [152],
            "issue38_flux_diagnostic_state_count": 18,
        },
    }
    assert _negative_jtot_atol_audit_matches_batch(
        [flux_diagnostic_entry], batch, 1e-10
    )
    cv_flux_diagnostic_entry = {
        **flux_diagnostic_entry,
        "state_count": 200,
        "alg_count": 29,
        "unchanged_count": 195,
        "cv_current_state_indices": [199],
        "cv_current_atol_values": [1e-12],
        "cv_current_variable_aliases": [{"class": "Variable", "ranges": [[199, 200]]}],
    }
    assert _negative_jtot_atol_audit_matches_batch(
        [cv_flux_diagnostic_entry], batch, 1e-10
    )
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
    from identification_11d.startpoint_prior import sample_prior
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


def test_lumped_thermal_collector_overrides_process_and_discretise_without_missing_parameters():
    import pybamm

    from cccv_simulation.issue38_track_a import (
        _candidate_parameter_bundle,
        _initial_placeholder_runner,
        _load_runtime_configs,
    )
    from identification_11d.startpoint_prior import sample_prior
    from identification_7d.prior import load_li2025_7d_prior

    root = Path(__file__).resolve().parents[1]
    sim_cfg, mech_cfg, domain_cfg, prior_cfg = _load_runtime_configs(root)
    coordinates, _ = sample_prior(prior_cfg, 1, seed=3811)
    p0_specs = load_li2025_7d_prior(
        root / "configs/internal/joule_mj1_7d_prior_margins.json"
    )
    p0 = tuple(float(spec.mode) for spec in p0_specs)
    candidate, _physical, _mechanism, reservoir = _candidate_parameter_bundle(
        coordinates=coordinates[0],
        prior_config=prior_cfg,
        mech_config=mech_cfg,
        p0_log10=p0,
    )
    thermal = lumped_thermal_config()
    runner = _initial_placeholder_runner(
        candidate=candidate,
        p0_log10=p0,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=reservoir,
        thermal_config=thermal,
    )

    assert runner.parameter_values["Negative current collector thickness [m]"] == 0.0
    assert runner.parameter_values["Positive current collector thickness [m]"] == 0.0
    assert runner.thermal_parameter_audit[
        "current_collector_ohmic_heating_excluded_0d_lumped"
    ] is True
    assert runner.thermal_parameter_audit[
        "current_collector_ohmic_heating_upper_bound_w_at_1c"
    ] == pytest.approx(1.0e-10)

    parameterised = runner.parameter_values.process_model(
        runner.model, inplace=False
    )
    geometry = parameterised.default_geometry
    runner.parameter_values.process_geometry(geometry)
    mesh = pybamm.Mesh(
        geometry,
        parameterised.default_submesh_types,
        parameterised.default_var_pts,
    )
    discretisation = pybamm.Discretisation(
        mesh, parameterised.default_spatial_methods
    )
    discretised = discretisation.process_model(
        parameterised,
        inplace=False,
        delayed_variable_processing=True,
    )
    assert discretised.len_rhs > 0
    assert discretised.len_rhs_and_alg >= discretised.len_rhs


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


def test_wave1b_observation_loader_reads_cell8_only_and_records_provenance(tmp_path):
    import csv

    data_root = tmp_path / "data"
    retention = data_root / "LG_MJ1/raw/retention/Retention.csv"
    retention.parent.mkdir(parents=True)
    header = [""] + [str(value) for value in range(1, 9)]
    action_row = ["CYC"] + ["DMMMM"] * 7 + ["DMMHD"]
    rows = [header, action_row]
    for cycle in (200, 201, 300, 400, 401, 500):
        rows.append([str(cycle)] + ["9.0"] * 7 + [str(3.5 - cycle / 10000)])
    with retention.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)
    qv_dir = data_root / "LG_MJ1/observations/cell_8"
    for cycle in (200, 300, 400, 500):
        target = qv_dir / f"rpt_{cycle}"
        target.mkdir(parents=True)
        np.save(target / "observation_qv.npy", np.zeros((100, 2), dtype=np.float32))

    loaded = load_cell8_wave1b_observations(data_root)

    assert loaded["history_code"] == "DMMHD"
    assert loaded["observed_cycle_capacity_ah"][400] == pytest.approx(3.46)
    assert set(loaded["rpt_qv"]) == {200, 300, 400, 500}
    assert loaded["provenance"]["cell8_rpt200_to_500_observations_read"] is True
    assert loaded["provenance"]["test48_read"] is False
    assert loaded["provenance"]["sealed_six_cells_read"] is False
    assert loaded["provenance"]["sac_read"] is False
    assert loaded["provenance"]["parameter_truth_available"] is False
    assert loaded["provenance"]["verdict_emitted"] is False


def test_wave1b_cli_exposes_one_arm_and_shared_source_checkpoint(tmp_path):
    from scripts.joule_mj1_issue38_track_a import _parser

    args = _parser().parse_args([
        "--wave", "1B",
        "--arm", "lumped_P1",
        "--data-root", str(tmp_path / "data"),
        "--output-dir", str(tmp_path / "wave1b"),
        "--source-dir", str(tmp_path / "wave1a2"),
        "--resume",
    ])

    assert args.wave == "1B"
    assert args.arm == "lumped_P1"
    assert args.source_dir == tmp_path / "wave1a2"
    assert args.resume is True


def test_wave1b_arm_passes_registered_solver_subconfig_to_engine(monkeypatch, tmp_path):
    import identification_7d.prior as prior_module
    import cccv_simulation.issue38_track_a as track_a

    data_root = tmp_path / "data"
    data_root.mkdir()
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    solver_config = {
        "rtol": 1e-7,
        "atol": 1e-12,
        "registered_algebraic_root_tol": 1e-10,
        "registered_algebraic_root_step_tol": 1e-12,
        "max_step_duration": 60.0,
        "var_pts": {"x_n": 5},
        "negative_jtot_atol_a_m2": 1e-10,
    }
    captured = {}
    monkeypatch.setattr(
        track_a,
        "_wave1b_load_parent",
        lambda **kwargs: ({}, {}, object(), source_dir / "native.pkl"),
    )
    monkeypatch.setattr(
        track_a,
        "_load_runtime_configs",
        lambda _root: ({"solver": solver_config}, {}, {}, {}),
    )
    monkeypatch.setattr(prior_module, "load_li2025_7d_prior", lambda _path: [])
    monkeypatch.setattr(
        track_a,
        "load_cell8_wave1b_observations",
        lambda _root: {"provenance": {"cell8_rpt200_to_500_observations_read": True}},
    )
    monkeypatch.setattr(
        track_a,
        "load_cell8_fresh_reference",
        lambda *args, **kwargs: {"protocol_code": "DMMHD"},
    )

    def capture_prepare(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("captured Wave1B engine preparation")

    monkeypatch.setattr(track_a, "_wave1b_prepare_arm", capture_prepare)
    with pytest.raises(RuntimeError, match="captured Wave1B engine preparation"):
        track_a.run_wave1b_arm(
            data_root=data_root,
            source_dir=source_dir,
            output_dir=tmp_path / "output",
            arm="iso_P0",
        )

    assert captured["solver_config"] is solver_config


def test_wave1b_rejects_parent_with_replaced_wet_pore_target(tmp_path):
    from cccv_simulation.issue38_track_a import _wave1b_load_parent

    (tmp_path / "1a2_summary.json").write_text('{"all_wave1a_gates_passed": true}')
    (tmp_path / "cell8_rpt100_checkpoint.json").write_text("{}")
    (tmp_path / "cell8_rpt100_isothermal_anchor.pkl").write_bytes(b"unused")
    mapping = {
        "external_target_pore_volume_m3": 4.150491267951453e-6,
        "model_representable_pore_volume_m3": 4.150491267951452e-6,
    }
    tail = {"batch_records": [{"accessible_fraction_exact_pore_mapping": mapping}]}
    (tmp_path / "1a1_summary.json").write_text(json.dumps({"clean_tail": tail}))

    with pytest.raises(ValueError, match="replaced wet-pore target"):
        _wave1b_load_parent(source_dir=tmp_path)


def test_wave1b_shape_metrics_keep_unshifted_1c_errors_and_fixed_denominator():
    observed = {cycle: 3.2 - (cycle - 401) * 0.0005 for cycle in range(401, 501)}
    simulated_rows = [
        {"cycle": cycle, "q_1c_ah": value + 0.01}
        for cycle, value in observed.items()
    ]

    result = _wave1b_observed_shape_metrics(observed, simulated_rows)

    assert result["status"] == "completed"
    assert result["fixed_cycle_denominator"] == 100
    assert result["unshifted_1c_rmse_mAh"] == pytest.approx(10.0)
    assert result["unshifted_1c_mae_mAh"] == pytest.approx(10.0)
    assert result["wave_frozen_e10_mAh"] == pytest.approx(
        ((3.21 - 3.205) - (10.0 / 99.0) * (3.21 - 3.1605)) * 1000.0
    )

    incomplete = dict(observed)
    incomplete[450] = None
    result = _wave1b_observed_shape_metrics(incomplete, simulated_rows)
    assert result["status"] == "incomplete"
    assert result["observed_valid_count"] == 99
    assert result["no_values_imputed"] is True


def test_nominal_rpt_exposes_the_validated_model_ode_flux_accumulator_option():
    from inspect import signature
    from cccv_simulation.rpt_protocol import run_nominal_rpt

    parameter = signature(run_nominal_rpt).parameters["flux_diagnostic_accumulators"]

    assert parameter.kind.name == "KEYWORD_ONLY"
    assert parameter.default is False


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


def test_heat_audit_includes_contact_heating_and_records_zero_when_disabled():
    config = lumped_thermal_config()
    volume = config["cell_volume_m3"]
    source = 84.2 / volume
    solution = _FakeStepSolution(
        [0.0, 1.0],
        {
            "Volume-averaged cell temperature [K]": [298.15, 300.15],
            "Volume-averaged total heating [W.m-3]": [0.0, 0.0],
            "Lumped contact resistance heating [W.m-3]": [source, source],
            "Surface total cooling [W.m-3]": [0.0, 0.0],
            "Cell thermal volume [m3]": [volume, volume],
            "Negative electrode surface potential difference [V]": [0.02, 0.02],
            "Negative electrode SEI film overpotential [V]": [0.03, 0.03],
            PLATING_JV_VARIABLE: [0.0, 0.0],
        },
    )
    solution.all_models = [
        SimpleNamespace(
            variables={"Lumped contact resistance heating [W.m-3]": object()},
            options={"contact resistance": "true"},
        )
    ]

    record = thermal_and_plating_step_diagnostics(solution, thermal_config=config)

    assert record["integrated_contact_resistance_heating_j"] == pytest.approx(84.2)
    assert record["contact_resistance_heating_variable_present"] is True
    assert record["contact_resistance_heating_zero_asserted"] is False
    assert record["heat_balance_residual_j"] == pytest.approx(0.0, abs=1e-8)

    disabled = _FakeStepSolution(
        [0.0, 1.0],
        {
            "Volume-averaged cell temperature [K]": [298.15, 298.15],
            "Volume-averaged total heating [W.m-3]": [0.0, 0.0],
            "Lumped contact resistance heating [W.m-3]": [0.0, 0.0],
            "Surface total cooling [W.m-3]": [0.0, 0.0],
            "Cell thermal volume [m3]": [volume, volume],
            "Negative electrode surface potential difference [V]": [0.02, 0.02],
            "Negative electrode SEI film overpotential [V]": [0.03, 0.03],
            PLATING_JV_VARIABLE: [0.0, 0.0],
        },
    )
    disabled.all_models = [
        SimpleNamespace(
            variables={"Lumped contact resistance heating [W.m-3]": object()},
            options={"contact resistance": "false"},
        )
    ]
    disabled_record = thermal_and_plating_step_diagnostics(disabled, thermal_config=config)
    assert disabled_record["contact_resistance_disabled_by_model_option"] is True
    assert disabled_record["contact_resistance_heating_zero_asserted"] is True

    disabled._values["Lumped contact resistance heating [W.m-3]"] = _Series([1.0, 1.0])
    with pytest.raises(ValueError, match="exactly zero"):
        thermal_and_plating_step_diagnostics(disabled, thermal_config=config)


def test_p1_cycle_loop_collects_step_diagnostics_by_cycle_identity():
    config = lumped_thermal_config()
    volume = config["cell_volume_m3"]

    class Step(_FakeStepSolution):
        _step_name = "H-CC"
        all_models = [SimpleNamespace(mesh=None, default_submesh_types=None)]

        def __init__(self):
            super().__init__(
                [0.0, 1.0],
                {
                    "Volume-averaged cell temperature [K]": [298.15, 298.15],
                    "Volume-averaged total heating [W.m-3]": [0.0, 0.0],
                    "Surface total cooling [W.m-3]": [0.0, 0.0],
                    "Cell thermal volume [m3]": [volume, volume],
                    "Negative electrode surface potential difference [V]": [0.02, 0.02],
                    "Negative electrode SEI film overpotential [V]": [0.03, 0.03],
                    PLATING_JV_VARIABLE: [0.0, 0.0],
                    "Negative SEI thickness [m]": [[5e-9, 5e-9]],
                    "Negative lithium plating concentration [mol.m-3]": [[0.0, 0.0]],
                },
            )

    step = Step()
    solution = SimpleNamespace(cycles=[SimpleNamespace(steps=[step])])
    records = _collect_p1_cycle_step_records(
        solution=solution,
        cycle_number=101,
        thermal_config=config,
        accessible_fraction=1.0,
        parameter_values={
            "Dead lithium decay constant [s-1]": 1e-7,
            "Initial SEI thickness [m]": 5e-9,
        },
    )

    assert records[0]["cycle_number"] == 101
    assert records[0]["batch_index"] == 101
    assert records[0]["step_index"] == 0
    assert records[0]["heat_balance_passed"] is True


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


def test_hard_conservation_gate_requires_strict_lithium_and_exact_raw_pore_closure():
    initial = {
        "per_pool_solid_lithium_residuals_mol": {"negative_particles_mol": 0.0},
        "liquid_lithium_residual_mol": 0.0,
        "whole_cell_lithium_residual_mol": 0.0,
        "raw_pore_volume_residual_m3": 0.0,
    }
    coupled = {"whole_cell_lithium_balance_residual_mol": 0.0}
    flux = {
        "independent_whole_cell_total_lithium_residual_mol": 0.0,
        "all_strict_lithium_residuals_mol": [0.0, -9e-13],
    }
    passed = _hard_conservation_gate(initial, coupled, flux)
    assert passed["passed"] is True

    failed = _hard_conservation_gate(
        {**initial, "raw_pore_volume_residual_m3": 1e-20},
        {"whole_cell_lithium_balance_residual_mol": 1e-12},
        {**flux, "all_strict_lithium_residuals_mol": [1.1e-12]},
    )
    assert failed["passed"] is False
    assert "raw_pore_volume_residual_not_exact_zero" in failed["reasons"]
    assert "forward_whole_cell_lithium_residual_ge_1e-12_mol" in failed["reasons"]
    assert "per_pool_flux_or_handoff_residual_ge_1e-12_mol" in failed["reasons"]


def test_isothermal_posthoc_per_pool_quadrature_remains_diagnostic():
    initial = {
        "per_pool_solid_lithium_residuals_mol": {"negative_particles_mol": 0.0},
        "liquid_lithium_residual_mol": 0.0,
        "whole_cell_lithium_residual_mol": 0.0,
        "raw_pore_volume_residual_m3": 0.0,
    }
    result = _hard_conservation_gate(
        initial,
        {"whole_cell_lithium_balance_residual_mol": 1e-16},
        {
            "independent_whole_cell_total_lithium_residual_mol": 2e-16,
            "all_strict_lithium_residuals_mol": [4.3e-9, -3.0e-9],
        },
        require_flux_closure=False,
    )

    assert result["passed"] is True
    assert result["per_pool_flux_closure_is_diagnostic"] is True
    assert result["per_pool_and_handoff_flux_residuals_mol"] == [4.3e-9, -3.0e-9]


def test_posthoc_flux_residuals_do_not_enter_hard_lithium_gate():
    from cccv_simulation.issue38_track_a import (
        _lithium_residuals_for_conservation_gate,
    )

    lithium_residuals = [2.8e-17]
    posthoc_flux_residuals = [2.944490192086091e-7]
    hard_gate_residuals = _lithium_residuals_for_conservation_gate(
        lithium_residuals,
        posthoc_flux_residuals,
        flux_is_hard_gate=False,
    )
    diagnostic_gate = strict_conservation_gates(
        lithium_residuals_mol=hard_gate_residuals,
        pore_residuals_m3=[0.0],
    )
    ode_flux_gate = strict_conservation_gates(
        lithium_residuals_mol=_lithium_residuals_for_conservation_gate(
            lithium_residuals,
            posthoc_flux_residuals,
            flux_is_hard_gate=True,
        ),
        pore_residuals_m3=[0.0],
    )

    assert diagnostic_gate["lithium_closure_passed"] is True
    assert ode_flux_gate["lithium_closure_passed"] is False


def test_clean_tail_conservation_gate_uses_only_physical_inventory_balances():
    from cccv_simulation.issue38_track_a import (
        _lithium_residuals_for_conservation_gate,
    )

    physical_inventory_residuals = [1.0e-16, -2.0e-17]
    posthoc_per_pool_flux_residuals = [2.944490192086091e-7, -8.0e-8]

    tail_gate = strict_conservation_gates(
        lithium_residuals_mol=_lithium_residuals_for_conservation_gate(
            physical_inventory_residuals,
            posthoc_per_pool_flux_residuals,
            flux_is_hard_gate=False,
        ),
        pore_residuals_m3=[0.0],
    )
    registered_ode_flux_gate = strict_conservation_gates(
        lithium_residuals_mol=_lithium_residuals_for_conservation_gate(
            physical_inventory_residuals,
            posthoc_per_pool_flux_residuals,
            flux_is_hard_gate=True,
        ),
        pore_residuals_m3=[0.0],
    )

    assert tail_gate["lithium_closure_passed"] is True
    assert tail_gate["pore_exact_zero_passed"] is True
    assert registered_ode_flux_gate["lithium_closure_passed"] is False


def test_handoff_after_fraction_change_retains_native_source_fraction():
    from cccv_simulation.issue38_track_a import _handoff_after_coupled_result
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain import SolidLithiumInventory

    solid = SolidLithiumInventory(1, 2, 3, 4, 5, 6)
    typed_boundary = AccessibleDomainBoundary(
        accessible_fraction=0.8,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=3e-6,
            jelly_roll_liquid_volume_m3=3e-6,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=0.09,
            jelly_roll_ec_mol=0.2,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    transition = {
        "accepted": True,
        "state": asdict(typed_boundary),
        "diagnostics": {"old_accessible_fraction": 1.0},
        "source_dfn_end_liquid_lithium_mol": 0.1,
        "target_mixed_liquid_lithium_mol": 0.09,
        "solid_transfer": {"wetted": asdict(solid)},
    }
    native = SimpleNamespace(last_state="native-state")
    result = {
        "boundary_update": transition,
        "mechanical_lam_increment_mol": 1e-9,
        "forward": {
            "continuation_solution": native,
            "continuation_state_provenance": {"completed_cycle": 100},
        },
    }

    next_boundary, handoff, _lam, next_state, provenance = _handoff_after_coupled_result(result)

    assert next_boundary.accessible_fraction == 0.8
    assert handoff.source_fraction == 1.0
    assert handoff.target_fraction == 0.8
    assert handoff.source_liquid_lithium_mol == 0.1
    assert handoff.target_liquid_lithium_mol == 0.09
    assert next_state == native.last_state
    assert provenance == {"completed_cycle": 100}


def test_thermal_handoff_electrolyte_multiplier_preserves_target_liquid_inventory():
    from cccv_simulation.issue38_track_a import _electrolyte_multiplier_for_handoff

    source_fraction = 0.9990939856151567
    target_fraction = 0.9978880233646439
    source_liquid_mol = 0.004993010437715131
    target_liquid_mol = 0.004994568000000008
    handoff = SimpleNamespace(
        source_fraction=source_fraction,
        target_fraction=target_fraction,
        source_liquid_lithium_mol=source_liquid_mol,
        target_liquid_lithium_mol=target_liquid_mol,
    )

    multiplier = _electrolyte_multiplier_for_handoff(handoff)
    reconstructed_target = (
        source_liquid_mol
        * multiplier
        * target_fraction
        / source_fraction
    )

    assert multiplier > 1.0
    assert reconstructed_target == pytest.approx(target_liquid_mol, rel=0.0, abs=1e-18)


def test_handoff_fraction_rounding_preserves_exact_raw_pore_equality():
    import math
    from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.issue38_track_a import _handoff_after_coupled_result
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary

    porosity = {"negative_porosity": 0.27, "separator_porosity": 0.4, "positive_porosity": 0.31}
    pore_by_fraction = (
        L_N * porosity["negative_porosity"]
        + L_S * porosity["separator_porosity"]
        + L_P * porosity["positive_porosity"]
    )
    source_fraction = 0.9994726931746989
    source_model_pore = source_fraction * AREA * pore_by_fraction
    target_pore = math.nextafter(source_model_pore, 0.0)
    solid = SolidLithiumInventory(1, 2, 3, 4, 5, 6)
    boundary = AccessibleDomainBoundary(
        accessible_fraction=source_fraction,
        dry_pore_volume_m3=1e-9,
        local=DryoutBoundary(
            pore_volume_m3=target_pore,
            jelly_roll_liquid_volume_m3=target_pore,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=0.09,
            jelly_roll_ec_mol=0.2,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    transition = {
        "accepted": True,
        "state": asdict(boundary),
        "diagnostics": {"old_accessible_fraction": 1.0},
        "source_dfn_end_liquid_lithium_mol": 0.1,
        "target_mixed_liquid_lithium_mol": 0.09,
        "solid_transfer": {"wetted": asdict(solid)},
    }
    native = SimpleNamespace(last_state="native-state")
    result = {
        "boundary_update": transition,
        "mechanical_lam_increment_mol": 0.0,
        "forward": {
            "continuation_solution": native,
            "continuation_state_provenance": {"completed_cycle": 100},
        },
        "dryout_observables": {
            "endpoint_values": {
                "negative_porosity": (porosity["negative_porosity"],) * 2,
                "separator_porosity": (porosity["separator_porosity"],) * 2,
                "positive_porosity": (porosity["positive_porosity"],) * 2,
            }
        },
    }

    next_boundary, handoff, _lam, _state, _provenance = _handoff_after_coupled_result(result)

    assert source_model_pore != target_pore
    assert next_boundary.accessible_fraction == handoff.target_fraction
    assert handoff.source_fraction == 1.0
    assert (
        handoff.target_fraction * AREA * pore_by_fraction
        == handoff.target_pore_volume_m3
        == target_pore
    )
    assert result["accessible_fraction_exact_pore_mapping"]["tolerance_changed"] is False


def test_handoff_preserves_original_residual_when_native_fraction_skips_target():
    import math
    from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.issue38_track_a import _handoff_after_coupled_result
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary

    porosity = {
        "negative_porosity": 0.5605493337919373,
        "separator_porosity": 0.3579853616002976,
        "positive_porosity": 0.47036350839409136,
    }
    pore_by_fraction = (
        L_N * porosity["negative_porosity"]
        + L_S * porosity["separator_porosity"]
        + L_P * porosity["positive_porosity"]
    )
    source_fraction = 0.8333863168152282
    represented_pore = source_fraction * AREA * pore_by_fraction
    target_pore = math.nextafter(represented_pore, 0.0)
    dry_pore = 8.788787736720078e-9
    adjacent_fraction = math.nextafter(source_fraction, 0.0)
    assert adjacent_fraction * AREA * pore_by_fraction < target_pore < represented_pore
    solid = SolidLithiumInventory(1, 2, 3, 4, 5, 6)
    boundary = AccessibleDomainBoundary(
        accessible_fraction=source_fraction,
        dry_pore_volume_m3=dry_pore,
        local=DryoutBoundary(
            pore_volume_m3=target_pore,
            jelly_roll_liquid_volume_m3=target_pore,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=0.09,
            jelly_roll_ec_mol=0.2,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    transition = {
        "accepted": True,
        "state": asdict(boundary),
        "diagnostics": {"old_accessible_fraction": 1.0},
        "source_dfn_end_liquid_lithium_mol": 0.1,
        "target_mixed_liquid_lithium_mol": 0.09,
        "solid_transfer": {"wetted": asdict(solid)},
    }
    result = {
        "boundary_update": transition,
        "mechanical_lam_increment_mol": 0.0,
        "whole_cell_lithium_balance_residual_mol": 0.0,
        "forward": {
            "continuation_solution": SimpleNamespace(last_state="native-state"),
            "continuation_state_provenance": {"completed_cycle": 100},
            "initial_state_audit": {
                "accessible_pore_volume_m3": represented_pore,
                "electrolyte_lithium_mol": 0.09,
                "solid_lithium_mol": asdict(solid),
            },
        },
        "dryout_observables": {
            "endpoint_values": {
                "negative_porosity": (porosity["negative_porosity"],) * 2,
                "separator_porosity": (porosity["separator_porosity"],) * 2,
                "positive_porosity": (porosity["positive_porosity"],) * 2,
            }
        },
    }

    next_boundary, handoff, _lam, _state, _provenance = _handoff_after_coupled_result(result)

    assert "accessible_fraction_exact_pore_mapping" not in result
    assert next_boundary == boundary
    assert handoff.target_pore_volume_m3 == target_pore
    assert _batch_initial_conservation(result, handoff)["raw_pore_volume_residual_m3"] == math.ulp(target_pore)


def test_tail_checkpoint_payload_accepts_detached_native_checkpoint():
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.issue38_track_a import _tail_checkpoint_payload
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    solid = SolidLithiumInventory(1, 2, 3, 4, 5, 6)
    zero_solid = SolidLithiumInventory(0, 0, 0, 0, 0, 0)
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=DryoutBoundary(
            pore_volume_m3=4e-6,
            jelly_roll_liquid_volume_m3=4e-6,
            reservoir_volume_m3=0.0,
            jelly_roll_lithium_mol=0.1,
            jelly_roll_ec_mol=0.2,
            reservoir_lithium_mol=0.0,
            reservoir_ec_mol=0.0,
            effective_wetted_fraction=1.0,
        ),
        dry_solid_increment=zero_solid,
    )
    handoff = WettedDomainHandoff(1.0, 1.0, 0.1, 0.1, 4e-6, solid)
    tail = {
        "candidate_index": 3,
        "candidate_provenance": {
            "source_kind": "test_anchor",
            "proposal_role": "verified_anchor",
            "theta_p_source": "test_source",
        },
        "selected_sampling_coordinates_11d": [0.0] * 11,
        "selected_7d_p0_log10": [0.0] * 7,
        "continuation_state_provenance": {"completed_cycle": 100},
        "initial_liquid_inventory_ledger": {},
    }
    detached_checkpoint = {
        "state_provenance": {"source": "test"},
        "boundary": boundary,
        "handoff": handoff,
        "mechanical_lam_increment_mol": 0.0,
    }

    payload = _tail_checkpoint_payload(tail, checkpoint=detached_checkpoint)

    assert payload["candidate"]["candidate_index"] == 3
    assert payload["state_provenance"] == {"source": "test"}
    assert payload["boundary"]["accessible_fraction"] == 1.0
    assert payload["handoff"]["target_pore_volume_m3"] == 4e-6


def test_manual_rpt_failure_details_keep_nested_forward_solver_diagnostic():
    from cccv_simulation.issue38_track_a import _rpt_batch_failure_details

    details = _rpt_batch_failure_details({
        "status": "cycle_solver_failed",
        "forward": {
            "status": "failed",
            "failure_message": "registered solver failure",
            "failure_traceback": "solver traceback",
            "failure_step_diagnostic": {"phase": "RPT100 full_charge"},
        },
        "boundary_update": {"accepted": False},
        "dryout_observables": {"physical_state_valid": True},
    })

    assert details["failure_message"] == "registered solver failure"
    assert details["failure_traceback"] == "solver traceback"
    assert details["forward_status"] == "failed"
    assert details["forward_failure_step_diagnostic"] == {
        "phase": "RPT100 full_charge"
    }
    assert details["boundary_update"] == {"accepted": False}


def test_registered_rpt100_discharge_anchor_plan_is_twenty_batches_seventy_four_steps():
    from cccv_simulation.issue38_track_a import _protocol_phase_for_control
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    targets = np.arange(40.0, 80.1, 2.5)
    reference = {
        "cell_id": 8,
        "protocol_code": "DMMMM",
        "reference_id": "cell_8_registered_test_proxy",
        "source": {"kind": "external_explicit_proxy"},
        "source_matched": False,
        "controller_stop_event_verified": False,
        "nominal_soc_targets_pct": targets,
        "charge_c_rates": np.asarray([0.1, 0.5]),
        "reference_voltage_v": np.stack([
            np.linspace(3.6, 4.0, targets.size),
            np.linspace(3.65, 4.05, targets.size),
        ]),
    }

    plan = nominal_rpt_batch_plan(
        100,
        reference,
        anchor_at_0p1c_discharge=True,
    )

    assert plan["batch_count"] == 20
    assert plan["step_count"] == 74
    assert plan["batches"][0]["kind"] == "full_discharge"
    assert plan["batches"][0]["mode_c_rate"] == 0.1
    assert len(plan["batches"][0]["steps"]) == 2
    assert [
        _protocol_phase_for_control(step["control"])
        for step in plan["batches"][0]["steps"]
    ] == ["cc", "cv"]
    assert [
        _protocol_phase_for_control(step["control"])
        for step in plan["batches"][1]["steps"]
    ] == ["cc", "rest", "cc", "rest"]
    assert not any(
        batch["mode_c_rate"] == 0.1 and batch["kind"] == "pulse_point"
        for batch in plan["batches"]
    )


def test_clean_rpt100_tail_rebuilds_each_batch_runner_for_current_handoff(monkeypatch):
    import cccv_simulation.issue38_track_a as track_a
    import cccv_simulation.wetted_domain_forward as wetted_forward

    runtime_cache = object()
    constructed_fractions = []
    constructed_caches = []
    executed_fractions = []

    class FakeRunner:
        def __init__(self, **kwargs):
            self.handoff = kwargs["handoff"]
            fraction = self.handoff.target_fraction
            self._wetting_inputs = {
                "Joule MJ1 accessible electrode domain fraction": fraction
            }
            self._runtime_log10_7d_parameters = kwargs.get(
                "log10_7d_parameters", (0.0,) * 7
            )
            self.step_runtime_cache = kwargs.get("step_runtime_cache")
            self.parameter_values = kwargs.get("full_parameter_values")
            self.negative_jtot_atol_a_m2 = None
            self.thermal_config = kwargs.get("thermal_config")
            self.output_period_s = kwargs.get("output_period_s")
            self.flux_diagnostic_accumulators_enabled = kwargs.get(
                "flux_diagnostic_accumulators", False
            )
            constructed_fractions.append(fraction)
            constructed_caches.append(self.step_runtime_cache)

        def run_coupled_rpt_batch(self, **kwargs):
            executed_fractions.append(
                self._wetting_inputs[
                    "Joule MJ1 accessible electrode domain fraction"
                ]
            )
            return {
                "status": "completed",
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "forward": {"negative_jtot_atol_audit": []},
            }

    monkeypatch.setattr(wetted_forward, "JouleMj1WettedDomainForward", FakeRunner)
    monkeypatch.setattr(
        wetted_forward, "build_registered_idaklu_solver", lambda **kwargs: object()
    )

    def handoff(fraction):
        return SimpleNamespace(target_fraction=fraction)

    def boundary(fraction):
        return SimpleNamespace(accessible_fraction=fraction)

    batches = [
        {
            "batch_index": index,
            "kind": "full_discharge" if index == 0 else "pulse_point",
            "mode_c_rate": 0.1,
            "soc_index": None,
            "steps": [{"step": index}],
        }
        for index in range(3)
    ]
    monkeypatch.setattr(
        "cccv_simulation.rpt_protocol.nominal_rpt_batch_plan",
        lambda *args, **kwargs: {
            "batches": batches,
            "step_count": 3,
            "batch_count": 3,
        },
    )
    monkeypatch.setattr(
        track_a,
        "_batch_initial_conservation",
        lambda *args, **kwargs: {
            "raw_pore_volume_residual_m3": 0.0,
            "whole_cell_lithium_residual_mol": 0.0,
            "per_pool_solid_lithium_residuals_mol": {},
        },
    )
    monkeypatch.setattr(
        track_a,
        "flux_consistent_lithium_closure",
        lambda *args, **kwargs: {"all_strict_lithium_residuals_mol": [0.0]},
    )
    monkeypatch.setattr(
        track_a,
        "_hard_conservation_gate",
        lambda *args, **kwargs: {"passed": True},
    )
    transitions = iter([
        (boundary(0.8), handoff(0.8), 0.0, "state-1", {"batch": 1}),
        (boundary(0.7), handoff(0.7), 0.0, "state-2", {"batch": 2}),
    ])
    monkeypatch.setattr(
        track_a, "_handoff_after_coupled_result", lambda coupled: next(transitions)
    )
    monkeypatch.setattr(track_a, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        track_a, "validate_ai2020_clean_tail", lambda tail: {"status": "tested"}
    )

    candidate = SimpleNamespace(parameter_values=object())
    initial_runner = FakeRunner(
        handoff=handoff(1.0),
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=(0.0,) * 7,
        step_runtime_cache=runtime_cache,
    )
    selected = {
        "candidate_index": 2,
        "candidate_provenance": {"source_kind": "test"},
        "m1_pass": True,
        "q_sim_ah": 3.5,
        "q_obs_ah": 3.5,
        "capacity_error_mah": 0.0,
        "initial_state_conservation": {
            "raw_pore_volume_residual_m3": 0.0,
        },
        "flux_consistent_lithium_closure": {
            "all_strict_lithium_residuals_mol": [0.0],
        },
        "hard_conservation_gate": {"passed": True},
        "_runtime": {
            "candidate": candidate,
            "runner": initial_runner,
            "reference": {"protocol_code": "DMMMM", "reference_id": "rpt100"},
            "boundary": boundary(0.9),
            "handoff": handoff(0.9),
            "mechanical_lam_increment_mol": 0.0,
            "state": "state-0",
            "state_provenance": {"batch": 0},
            "coupled_result": {
                "status": "completed",
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "forward": {"negative_jtot_atol_audit": []},
            },
            "initial_liquid_inventory_ledger": {},
            "sampling_coordinates_11d": (0.0,),
            "physical_parameters_11d": (0.0,),
        },
    }

    tail = track_a._run_clean_rpt100_tail(
        selected,
        solver_config={
            "rtol": 1e-7,
            "atol": 1e-8,
            "registered_algebraic_root_tol": 1e-10,
            "registered_algebraic_root_step_tol": 1e-12,
            "max_step_duration": 10.0,
            "var_pts": {"x_n": 4},
            "negative_jtot_atol_a_m2": 1e-10,
        },
        domain_config={
            "amount_tolerance_mol": 1e-12,
            "volume_tolerance_m3": 1e-12,
            "ec_partial_molar_volume_m3_mol": 1e-5,
        },
    )

    assert [record["batch_index"] for record in tail["batch_records"]] == [0, 1, 2]
    assert executed_fractions == [0.9, 0.8]
    assert constructed_fractions == [1.0, 0.9, 0.8, 0.7]
    assert constructed_caches == [runtime_cache] * 4
    assert tail["_checkpoint"]["runner"]._wetting_inputs[
        "Joule MJ1 accessible electrode domain fraction"
    ] == 0.7


def test_candidate_conservation_columns_remain_attached_to_candidate_index():
    rows = _candidate_indexed_conservation_rows([
        {
            "candidate_index": 7,
            "status": "completed",
            "capacity_error_mah": -1.25,
            "initial_state_conservation": {"whole_cell_lithium_residual_mol": 1e-14},
            "whole_cell_lithium_residual_mol": 2e-14,
            "flux_consistent_lithium_closure": {
                "per_pool_flux_residuals_mol": {"plated_mol": 3e-14},
                "all_strict_lithium_residuals_mol": [3e-14],
            },
            "raw_pore_volume_residual_m3": 0.0,
        },
        {
            "candidate_index": 2,
            "status": "rejected_hard_conservation_gate",
            "capacity_error_mah": 9.5,
            "initial_state_conservation": {"whole_cell_lithium_residual_mol": 4e-14},
            "whole_cell_lithium_residual_mol": 5e-14,
            "flux_consistent_lithium_closure": {
                "per_pool_flux_residuals_mol": {"plated_mol": 6e-14},
                "all_strict_lithium_residuals_mol": [6e-14],
            },
            "raw_pore_volume_residual_m3": 1e-20,
        },
    ])

    assert [row["candidate_index"] for row in rows] == [2, 7]
    assert rows[0]["capacity_error_mah"] == 9.5
    assert rows[0]["per_pool_flux_residuals_mol"] == {"plated_mol": 6e-14}
    assert rows[1]["capacity_error_mah"] == -1.25
    assert rows[1]["whole_cell_total_lithium_residual_mol"] == 2e-14


def test_verified_anchor_loader_requires_actual_cccv_m1_and_11d_identity(tmp_path):
    path = tmp_path / "verified_anchor.json"
    path.write_text(
        '{"cell_id":8,"rpt_cycle":100,"candidate":{"sampling_coordinates_11d":'
        '[1,2,3,4,5,6,7,8,9,10,11]},"m1_verification":'
        '{"status":"passed","protocol":"actual CCCV","e0_mAh":-4.9}}\n',
        encoding="utf-8",
    )

    loaded = _load_verified_cccv_anchor(path)

    assert loaded["coordinates_11d"] == [float(value) for value in range(1, 12)]
    assert loaded["m1_error_mah"] == -4.9

    path.write_text(
        '{"cell_id":8,"rpt_cycle":100,"coordinates_11d":'
        '[1,2,3,4,5,6,7,8,9,10,11],"m1_validation":'
        '{"status":"passed","protocol":"RPT discharge","e0_mAh":-4.9}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="actual CCCV M1"):
        _load_verified_cccv_anchor(path)


def test_verified_anchor_loader_accepts_worker_b_actual_cccv_independent_replay_schema(tmp_path):
    path = tmp_path / "worker_b_verified_anchor.json"
    path.write_text(
        json.dumps({
            "cell_id": 8,
            "rpt_cycle": 100,
            "sampling_coordinates_11d": [float(value) for value in range(11)],
            "physical_parameters_11d": [float(value + 1) for value in range(11)],
            "actual_cccv_independent_replay": {
                "stage": "selected_saved_candidate_fresh_independent_actual_cccv_replay",
                "status": "completed",
                "m1_passed": True,
                "metrics": {"capacity_error_mAh": 0.07309034561986394},
            },
        }),
        encoding="utf-8",
    )

    loaded = _load_verified_cccv_anchor(path)

    assert loaded["coordinates_11d"] == [float(value) for value in range(11)]
    assert loaded["physical_parameters_11d"] == [float(value + 1) for value in range(11)]
    assert loaded["m1_error_mah"] == pytest.approx(0.07309034561986394)
    assert loaded["m1_evidence"]["m1_passed"] is True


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


def test_processed_temperature_rhs_restores_pybamm_state_scale():
    physical_rhs_k_s = 0.125
    state_scale_k = 298.15
    processed_rhs_per_s = physical_rhs_k_s / state_scale_k

    assert _temperature_state_rhs_to_k_s(
        processed_rhs_per_s, state_scale_k
    ) == pytest.approx(physical_rhs_k_s)


def test_thermal_cache_compatibility_requires_exact_p0_or_p1_state_mapping():
    record = {
        "same_physics_context_key": True,
        "cached_fresh_initial_state_exactly_equal": True,
        "cached_fresh_max_abs_initial_state_difference": 0.0,
        "cached_thermal_state_mapping": {
            "thermal_state": {"temperature_k": 298.15}
        },
        "fresh_thermal_state_mapping": {
            "thermal_state": {"temperature_k": 298.15}
        },
    }

    assert _thermal_cache_equivalence_passed(record) is True
    assert _thermal_cache_equivalence_passed({
        **record,
        "cached_fresh_max_abs_initial_state_difference": 1e-15,
    }) is False


def test_solver_tolerance_refinement_preserves_registered_base_atol():
    tightened = _tightened_solver_rtol_preserving_registered_atol({
        "rtol": 1e-7,
        "atol": 1e-12,
        "registered_algebraic_root_tol": 5e-10,
    })

    assert tightened["rtol"] == pytest.approx(1e-8)
    assert tightened["atol"] == 1e-12
    assert tightened["registered_algebraic_root_tol"] == 5e-10


def test_issue38_flux_diagnostic_accumulators_are_physical_rhs_states():
    import pybamm

    sei = pybamm.Variable("Negative SEI thickness [m]", domain=["negative electrode"])
    plated = pybamm.Variable(
        "Negative lithium plating concentration [mol.m-3]",
        domain=["negative electrode"],
    )
    lam_n = pybamm.Variable(
        "Loss of lithium due to loss of active material in negative electrode [mol]"
    )
    lam_p = pybamm.Variable(
        "Loss of lithium due to loss of active material in positive electrode [mol]"
    )
    variables = {
        "X-averaged negative electrode volumetric interfacial current density [A.m-3]": pybamm.Scalar(1.0),
        "X-averaged positive electrode volumetric interfacial current density [A.m-3]": pybamm.Scalar(-1.0),
        "X-averaged negative electrode SEI volumetric interfacial current density [A.m-3]": pybamm.Scalar(0.1),
        "X-averaged negative electrode SEI on cracks volumetric interfacial current density [A.m-3]": pybamm.Scalar(0.01),
        "X-averaged negative electrode lithium plating volumetric interfacial current density [A.m-3]": pybamm.Scalar(-0.1),
        "Negative SEI thickness [m]": sei,
        "Negative lithium plating concentration [mol.m-3]": plated,
        lam_n.name: lam_n,
        lam_p.name: lam_p,
    }
    model = SimpleNamespace(
        variables=variables,
        param=SimpleNamespace(A_cc=pybamm.Scalar(1.0)),
        rhs={lam_n: pybamm.Scalar(0.0), lam_p: pybamm.Scalar(0.0)},
        initial_conditions={},
    )

    audit = _install_issue38_flux_diagnostic_accumulators(model)

    assert audit["enabled"] is True
    assert audit["inventory_difference_used_as_flux_integral"] is False
    assert len(audit["pool_names"]) == 9
    assert len(audit["state_variable_names"]) == 18
    assert len(model.initial_conditions) == 18
    assert all(name in model.variables for name in audit["state_variable_names"])


def test_ode_flux_gate_uses_registered_pool_rule_and_strict_whole_cell_total():
    from cccv_simulation.issue38_track_a import _issue38_ode_flux_gate_residuals

    audit = {
        "pools": {
            "negative_particles_mol": {"model_ode_flux_residual_mol": 4.087410965247784e-12},
            "positive_particles_mol": {"model_ode_flux_residual_mol": -4.085246030349765e-12},
        },
        "all_pool_diagnostics_passed": True,
        "independent_whole_cell_total_lithium_residual_mol": 3e-16,
    }

    raw_residuals, passed = _issue38_ode_flux_gate_residuals(audit)

    assert raw_residuals[:2] == [
        4.087410965247784e-12,
        -4.085246030349765e-12,
    ]
    assert passed is True
    assert _issue38_ode_flux_gate_residuals({
        **audit,
        "all_pool_diagnostics_passed": False,
    })[1] is False
    assert _issue38_ode_flux_gate_residuals({
        **audit,
        "independent_whole_cell_total_lithium_residual_mol": 1e-12,
    })[1] is False


def test_thermal_state_identity_allows_only_named_issue38_accumulator_states():
    _source, model = _toy_isothermal_and_lumped_models()
    old_slices = model.y_slices
    new_slices = {}
    state_vars = {}
    for variable, slices in old_slices.items():
        if variable.name == _NEGATIVE_JTOT_VARIABLE:
            new_slices[variable] = [slice(171, 176)]
        elif variable.name == "other algebraic":
            new_slices[variable] = [slice(176, 199)]
        else:
            new_slices[variable] = slices
    for index, name in enumerate(_issue38_flux_diagnostic_state_names()):
        variable = _Variable(name)
        state_vars[name] = variable
        new_slices[variable] = [slice(153 + index, 154 + index)]
    model.y_slices = new_slices
    model.len_rhs = 171
    model.len_alg = 28
    model.len_rhs_and_alg = 199
    model._issue38_flux_diagnostic_accumulators = {
        "state_variable_names": list(state_vars)
    }

    thermal = _thermal_state_identity(model)
    jtot = _negative_jtot_state_mapping(model, thermal_enabled=True)

    assert thermal["rhs_count"] == 171
    assert thermal["issue38_flux_diagnostic_state_count"] == 18
    assert jtot["state_indices"] == list(range(171, 176))


def test_opt_in_output_period_is_applied_to_each_event_step(monkeypatch):
    from cccv_simulation.ageing_forward import JouleMj1SevenDForward
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    class Step:
        def __init__(self):
            self.period = None

    monkeypatch.setattr(
        JouleMj1SevenDForward,
        "_make_steps",
        lambda _self, specs: [Step() for _ in specs],
    )
    forward = object.__new__(JouleMj1WettedDomainForward)
    forward.output_period_s = 0.5

    steps = forward._make_steps([{}, {}, {}])

    assert [step.period for step in steps] == [0.5, 0.5, 0.5]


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


def test_native_thermal_source_identity_is_detected_by_named_state():
    from cccv_simulation.wetted_domain_forward import (
        _LUMPED_TEMPERATURE_VARIABLE,
        _check_initial_lumped_temperature_parameter,
        _solution_has_lumped_temperature_state,
    )

    class Variable:
        def __init__(self, name):
            self.name = name

    isothermal = SimpleNamespace(
        y_slices={Variable("other state"): [slice(0, 1)]}
    )
    lumped = SimpleNamespace(
        y_slices={Variable(_LUMPED_TEMPERATURE_VARIABLE): [slice(0, 1)]}
    )

    assert _solution_has_lumped_temperature_state(None) is False
    assert _solution_has_lumped_temperature_state(
        SimpleNamespace(all_models=[isothermal])
    ) is False
    assert _solution_has_lumped_temperature_state(SimpleNamespace(all_models=[lumped])) is True
    assert _check_initial_lumped_temperature_parameter(
        310.0,
        298.15,
        source_temperature_state_present=True,
    ) is None
    assert _check_initial_lumped_temperature_parameter(
        298.15,
        298.15,
        source_temperature_state_present=False,
    ) is True
    with pytest.raises(ValueError, match="named lumped temperature state"):
        _check_initial_lumped_temperature_parameter(
            310.0,
            298.15,
            source_temperature_state_present=False,
        )


def test_solution_endpoint_value_reads_scalar_py_bamm_data_wrapper():
    class DataOnlySolution:
        def __getitem__(self, name):
            assert name == "Volume-averaged cell temperature [K]"
            return SimpleNamespace(data=np.asarray([301.05225482]))

    assert _solution_endpoint_value(
        DataOnlySolution(), "Volume-averaged cell temperature [K]", -1
    ) == pytest.approx(301.05225482)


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


def test_track_a_figure_loader_reads_arm_json_from_isolated_wave1b_directories(tmp_path):
    arm = "iso_P0"
    path = tmp_path / "wave1b_v2" / arm / "data" / f"arm_{arm}.json"
    path.parent.mkdir(parents=True)
    payload = {
        "arm": arm,
        "status": "incomplete_or_failed",
        "cycle_capacity_rows": [],
        "provenance": {"cell8_rpt200_to_500_observations_read": True},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    arms, artifact_paths = track_a_figures._load_arm_data(tmp_path)

    assert arms == {arm: payload}
    assert artifact_paths == {arm: str(path)}


def test_track_a_figure_loader_rejects_ambiguous_flat_and_isolated_arm_json(tmp_path):
    arm = "iso_P0"
    payload = {"arm": arm, "status": "incomplete_or_failed"}
    flat_path = tmp_path / "data" / f"arm_{arm}.json"
    isolated_path = tmp_path / "wave1b_v2" / arm / "data" / f"arm_{arm}.json"
    flat_path.parent.mkdir(parents=True)
    isolated_path.parent.mkdir(parents=True)
    flat_path.write_text(json.dumps(payload), encoding="utf-8")
    isolated_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="ambiguous Wave 1B data sources"):
        track_a_figures._load_arm_data(tmp_path)


def test_track_a_figure_loader_uses_the_explicit_wave_version_without_mixing(tmp_path):
    arm = "iso_P0"
    old_path = tmp_path / "wave1b_v2" / arm / "data" / f"arm_{arm}.json"
    new_path = tmp_path / "wave1b_v3" / arm / "data" / f"arm_{arm}.json"
    old_path.parent.mkdir(parents=True)
    new_path.parent.mkdir(parents=True)
    old_path.write_text(json.dumps({"arm": arm, "status": "old"}), encoding="utf-8")
    new_payload = {"arm": arm, "status": "new"}
    new_path.write_text(json.dumps(new_payload), encoding="utf-8")

    arms, artifact_paths = track_a_figures._load_arm_data(
        tmp_path,
        wave1b_dir=tmp_path / "wave1b_v3",
    )

    assert arms == {arm: new_payload}
    assert artifact_paths == {arm: str(new_path)}


def test_track_a_figure_manifest_keeps_incomplete_arms_out_of_measured_status():
    arms = {
        arm: {
            "status": "incomplete_or_failed" if arm == "iso_P0" else "completed",
            "cycle_capacity_rows": [{"cycle": 101, "q_1c_ah": 3.4}],
            "observed_cycle_capacity_rows": [{"cycle": 200, "q_1c_ah": 3.3}],
        }
        for arm in track_a_figures.ARM_NAMES
    }

    availability = track_a_figures._data_availability(arms)

    assert availability[track_a_figures.FIGURES[1]]["status"] == "partially_measured_or_unmeasured"
    assert availability[track_a_figures.FIGURES[1]]["incomplete_arms"] == ["iso_P0"]
    assert availability[track_a_figures.FIGURES[1]]["tables"]["observed_cycle_capacity_rows"]["row_count"] == 1
    assert availability[track_a_figures.FIGURES[3]]["tables"]["sham_rows"]["row_count"] == 0
    assert availability[track_a_figures.FIGURES[3]]["tables"]["sham_rows"]["plot_row_count"] == 0


def test_track_a_figure_availability_excludes_placeholder_interaction_rows():
    placeholder = {"dd_j_mAh": None, "dd_G_H_minus_D_mAh": None}
    arms = {
        arm: {
            "status": "incomplete_or_failed",
            "interaction_rows": [dict(placeholder)] if arm in {"iso_P0", "iso_P1"} else [],
        }
        for arm in track_a_figures.ARM_NAMES
    }

    availability = track_a_figures._data_availability(arms)[track_a_figures.FIGURES[3]]
    interaction = availability["tables"]["interaction_rows"]

    assert interaction["row_count"] == 2
    assert interaction["arms_with_rows"] == ["iso_P0", "iso_P1"]
    assert interaction["plot_row_count"] == 0
    assert interaction["arms_with_plot_data"] == []
    assert availability["arms_with_data"] == []


def test_partial_track_a_summary_never_reports_schema_placeholder_flux_as_measured():
    incomplete = {
        "status": "incomplete_or_failed",
        "thermal_time_constant_s": 359.2,
        "mechanism_analysis": {
            "directional_integrals_by_action_branch": {
                "H": {"deposition_mol": 0.0, "stripping_mol": 0.0},
                "D": {"deposition_mol": 0.0, "stripping_mol": 0.0},
            },
            "reversible_plated_lithium_benchmarks": {"0.000634": {}},
        },
        "recovery_analysis": {"post_rpt_shape_comparison": {"status": "incomplete"}},
        "interaction_rows": [],
        "probe_rows": [],
        "sham_rows": [],
        "completed_rpt_cycles": [200, 300, 400],
    }
    arms = {arm: incomplete if arm == "lumped_P0" else {} for arm in track_a_figures.ARM_NAMES}
    summary = track_a_figures._scientific_summary(
        arms,
        artifact_paths={"lumped_P0": "arm_lumped_P0.json"},
        data_dir=Path("."),
    )

    assert "预置的零值不作为观测" in summary
    assert "热松弛的间接记忆与直接温度效应均不可估计" in summary
    assert "沉积/剥离/死锂转化 = 0.0000/0.0000" not in summary


def test_partial_track_a_plating_figure_builds_five_separate_diagnostic_panels():
    figure = track_a_figures._plot_plating_dead_fluxes({}, "required panel data are absent")
    try:
        assert len(figure.axes) == 5
        assert [axis.get_ylabel() for axis in figure.axes] == [
            "Reversible Li (mol)",
            "Dead Li (mol)",
            "Deposition (mol)",
            "Stripping (mol)",
            "Plating overpotential (V)",
        ]
    finally:
        track_a_figures.plt.close(figure)


def test_partial_track_a_thermal_figure_deduplicates_arm_legend_entries():
    payload = {
        "status": "incomplete_or_failed",
        "time_traces": [
            {
                "time_s": [0.0, 1.0],
                "temperature_k": [298.15, 298.2],
                "voltage_v": [3.7, 3.8],
                "current_a": [1.0, 0.0],
            },
            {
                "time_s": [1.0, 2.0],
                "temperature_k": [298.2, 298.25],
                "voltage_v": [3.8, 4.0],
                "current_a": [0.0, 0.0],
            },
        ],
    }
    figure = track_a_figures._plot_thermal_traces(Path("."), {"iso_P0": payload}, "no traces")
    try:
        for axis in figure.axes:
            labels = [text.get_text() for text in axis.get_legend().get_texts()]
            assert labels == ["iso_P0"]
    finally:
        track_a_figures.plt.close(figure)


def test_track_a_figure_source_csv_deduplicates_shared_cell8_observations():
    observed = {"cycle": 200, "q_1c_ah": 3.4, "cell_id": 8, "source": "Retention.csv"}
    arms = {
        arm: {
            "status": "completed",
            "observed_cycle_capacity_rows": [dict(observed)],
        }
        for arm in track_a_figures.ARM_NAMES
    }

    rows = track_a_figures._flatten_source_rows(arms)

    shared_rows = [row for row in rows if row["source_table"] == "observed_cycle_capacity_rows"]
    assert shared_rows == [{"arm": "shared_cell8_observation", "source_table": "observed_cycle_capacity_rows", **observed}]


def test_track_a_figure_loader_rejects_inconsistent_shared_observations():
    arms = {
        arm: {
            "observed_cycle_capacity_rows": [
                {"cycle": 200, "q_1c_ah": 3.4 if arm == "iso_P0" else 3.5, "cell_id": 8}
            ]
        }
        for arm in track_a_figures.ARM_NAMES
    }

    with pytest.raises(ValueError, match="shared cell_8 observation differs across arm JSON"):
        track_a_figures._shared_observation_rows(arms, "observed_cycle_capacity_rows")


def test_track_a_figure_exports_300_dpi_png_and_vector_svg(tmp_path):
    import matplotlib.pyplot as plt
    from PIL import Image

    figure, axis = plt.subplots(figsize=(2.0, 1.5))
    axis.plot([0.0, 1.0], [1.0, 0.0])

    outputs = track_a_figures._save_figure(figure, tmp_path, "figure")

    with Image.open(outputs["png"]) as image:
        assert image.info["dpi"][0] == pytest.approx(300.0, abs=0.5)
    assert "<svg" in Path(outputs["svg"]).read_text(encoding="utf-8")
    assert Path(outputs["pdf_for_quality_audit"]).read_bytes().startswith(b"%PDF-")


def test_wave1b_assigns_dmmhd_history_without_losing_the_rpt100_rpt_schedule():
    from cccv_simulation.ageing_forward import _m_cycle_start_provenance

    source = {
        "cell_id": 8,
        "completed_cycle": 100,
        "rpt_cycle": 100,
        "completed_event": "rpt100_two_mode_protocol_complete",
        "completed_mode_rates": [0.1, 0.5],
        "full_rpt_protocol_complete": True,
        "next_m_cycle": 101,
        "scope": "conditioned_rpt100_tail",
        "conditioned_prefix_not_simulated": True,
        "source_matched": False,
        "completed_step_count": 74,
        "expected_step_count": 74,
        "completed_batch_count": 20,
        "expected_batch_count": 20,
        "protocol_code": "DMMMM",
        "reference_id": "cell_8_fresh_first_logged_voltage",
        "source": "issue38_track_a.clean_cell8_rpt100_rebuild",
        "state_kind": "pybamm_solution",
    }

    normalized = _wave1b_assign_lifetime_history(source, history_code="DMMHD")
    accepted = _m_cycle_start_provenance(
        normalized,
        101,
        cell_id=8,
        protocol_code="M",
        history_code="DMMHD",
    )

    assert source["protocol_code"] == "DMMMM"
    assert accepted["protocol_code"] == "DMMHD"
    assert accepted["rpt_state_protocol_code"] == "DMMMM"
    assert accepted["assigned_history_code"] == "DMMHD"


def test_isothermal_native_state_initializer_leaves_runtime_vector_mapping_authoritative(monkeypatch):
    import pybamm
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT

    class NativeSolution:
        def __init__(self):
            self.all_models = [SimpleNamespace(options={"thermal": "isothermal"})]
            self.all_inputs = [{ACCESSIBLE_DOMAIN_INPUT: 0.9}]

    monkeypatch.setattr(pybamm, "Solution", NativeSolution)
    electrolyte = _Variable("Porosity times concentration [mol.m-3]")
    initial_conditions = {electrolyte: 1200.0}
    model = SimpleNamespace(
        options={"thermal": "isothermal"},
        variables={ACCESSIBLE_DOMAIN_INPUT: object()},
        param=SimpleNamespace(physical_electrode_area=1.0),
        initial_conditions=initial_conditions,
    )

    audit = _initialise_wetted_domain_from_state_native_vector(
        model,
        NativeSolution(),
        fraction_before=0.9,
        fraction_after=0.8,
        liquid_lithium_before_mol=0.004,
        liquid_lithium_after_mol=0.005,
    )

    assert audit["electrolyte_concentration_multiplier"] == pytest.approx(1.40625)
    assert audit["native_state_mapping"] == "StepRuntimeCache.remap_solution_to_discretised_y0"
    assert initial_conditions[electrolyte] == 1200.0


def test_flux_closure_accepts_serialized_rpt_boundary_transition():
    transition = {
        "accepted": True,
        "solid_transfer": {"wetted": {"negative_particles_mol": 1.0}},
        "state": {
            "dry_solid_increment": {"negative_particles_mol": 2.0},
            "local": {
                "jelly_roll_lithium_mol": 0.3,
                "reservoir_lithium_mol": 0.4,
            },
        },
    }

    wet, dry, local = _accepted_boundary_transition_parts(transition)

    assert wet == {"negative_particles_mol": 1.0}
    assert dry == {"negative_particles_mol": 2.0}
    assert local == {"jelly_roll_lithium_mol": 0.3, "reservoir_lithium_mol": 0.4}
    with pytest.raises(ValueError, match="accepted wet/dry/reservoir handoff"):
        _accepted_boundary_transition_parts({**transition, "accepted": False})
