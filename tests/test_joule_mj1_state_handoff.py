"""Preserve physical state when PyBaMM concatenates restored histories."""

from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from cccv_simulation.early_rul_control import (
    CENSORED_BEYOND_500_STATUS,
    EOLLabelRecord,
    IntervalStepInput,
    IntervalStepPrediction,
    PropagationRegime,
    SOHDefinition,
    TwinChargingControlEnv,
    TwinControlAction,
    TwinControlState,
    TwinRewardSpec,
    TwinSafetyConstraints,
    WITHIN_500_DOMAIN_STATUS,
    audit_eol_label_eligibility,
    enumerate_mdh_policies,
    propagate_multi_interval_soh,
)
from cccv_simulation.state_transfer import cache_physical_state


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
    report = cache_physical_state(source)
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e5)
    joined = source + target
    expected = np.tile(np.array([1000, 1000, 1000, 1001]) + reference, (count, 1))
    np.testing.assert_allclose(np.asarray(joined[variable.name].entries).reshape(count, -1), expected)
    np.testing.assert_array_equal(source.y, original)
    assert report["scientific_state_modified"] is False


def test_input_dependent_scale_and_reference_use_the_source_inputs():
    scale = pybamm.InputParameter("probe scale")
    reference = pybamm.InputParameter("probe reference")
    variable = pybamm.Variable("probe input-dependent state", scale=scale, reference=reference)
    model = pybamm.BaseModel()
    model.rhs = {variable: pybamm.Scalar(0)}
    model.variables = {variable.name: variable}
    model.y_slices = {variable: [slice(0, 1)]}
    source = pybamm.Solution(
        np.array([0., 1.]), np.array([[2., 3.]]), model,
        {"probe scale": 10., "probe reference": 7.},
    )
    original = source.y.copy()
    report = cache_physical_state(source)
    np.testing.assert_array_equal(source[variable.name].data, [37.])
    np.testing.assert_array_equal(source.last_state[variable.name].data, [37.])
    restored = pybamm.Solution(source.all_ts, source.all_ys, source.all_models, source.all_inputs)
    np.testing.assert_allclose(restored[variable.name].entries, [27., 37.])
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
    cache_physical_state(source)
    monkeypatch.setattr(pybamm.settings, "max_y_value", 1e5)
    # Constructing a new Solution triggers the exact whole-cell RHS-name lookup.
    restored = pybamm.Solution(source.all_ts, source.all_ys, source.all_models, source.all_inputs)
    np.testing.assert_allclose(restored[group.name].entries, np.full((6, 2), 1007))
    np.testing.assert_array_equal(source.y, original)


def test_eol_censoring_audit_and_extrapolation_guard():
    with pytest.raises(ValueError, match="extrapolated_eol_cycle must remain None"):
        EOLLabelRecord(
            cell_id=1,
            soh_definition=SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
            eol_threshold=0.80,
            observation_window_max_cycle=500,
            observed_eol_cycle=None,
            right_censored=True,
            censoring_cycle=500,
            label_eligible_for_supervised_rul=False,
            extrapolated_eol_cycle=640,  # type: ignore[arg-type]
        )

    # Synthetic cohort: cell 1 hits 80% at 500, cell 2 hits 85% at 400 (censored at 80%; 600 ignored),
    # cell 3 hits 90% at 200 (censored at 85%/80%), cell 4 missing RPT100 reference (censored at 85%/80%).
    series = {
        1: {100: 3.18, 200: 3.10, 300: 2.99, 400: 2.88, 500: 2.79},
        2: {100: 3.19, 200: 3.12, 300: 3.01, 400: 2.95, 500: 2.86, 600: 2.60},
        3: {100: 3.20, 200: 3.14, 300: 3.09, 400: 3.04, 500: 2.99},
        4: {200: 3.12, 300: 3.05, 400: 3.01, 500: 2.99},
    }

    audit_80 = audit_eol_label_eligibility(
        series,
        soh_definition=SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
        eol_threshold=0.80,
        max_observed_cycle=500,
    )
    assert audit_80.observed_eol_count == 1
    assert audit_80.right_censored_count == 3
    assert audit_80.supervised_rul_domain_supported is False
    assert "fixed_horizon_soh_at_500" in audit_80.recommended_evaluation_domains
    assert "censored_milestone_85_90" in audit_80.recommended_evaluation_domains
    assert audit_80.records[2].observed_eol_cycle is None  # cycle 600 ignored, 2.86 > 2.80
    assert audit_80.records[2].right_censored is True
    assert audit_80.records[2].extrapolated_eol_cycle is None
    assert audit_80.records[2].censoring_status == "right_censored"
    assert audit_80.records[2].censoring_bounds == (500, None)
    assert audit_80.records[1].censoring_bounds == (400, 500)
    assert audit_80.records[1].censoring_status == "interval_censored"
    assert not audit_80.records[1].label_eligible_for_supervised_rul

    audit_85 = audit_eol_label_eligibility(
        series,
        soh_definition=SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
        eol_threshold=0.85,
        max_observed_cycle=500,
    )
    assert audit_85.observed_eol_count == 2
    assert audit_85.right_censored_count == 2
    assert audit_85.supervised_rul_domain_supported is False

    audit_90 = audit_eol_label_eligibility(
        series,
        soh_definition=SOHDefinition.Q0P1C_OVER_NOMINAL_3P5AH,
        eol_threshold=0.90,
        max_observed_cycle=500,
    )
    assert audit_90.observed_eol_count == 4
    assert audit_90.right_censored_count == 0
    assert audit_90.supervised_rul_domain_supported is False
    assert audit_90.records[4].censoring_status == "left_censored"
    assert audit_90.records[4].censoring_bounds == (None, 200)
    assert audit_90.to_dict()["left_censored_count"] == 1

    # RPT100 relative definition excludes cell 4 (missing cycle 100) cleanly
    audit_rel100 = audit_eol_label_eligibility(
        series,
        soh_definition=SOHDefinition.Q0P1C_OVER_RPT100,
        eol_threshold=0.90,
        max_observed_cycle=500,
    )
    assert audit_rel100.n_evaluated == 3
    assert audit_rel100.excluded_cell_ids == (4,)
    assert audit_rel100.observed_eol_count == 2  # cell 1 (0.877) and cell 2 (0.897) <= 0.90
    assert audit_rel100.supervised_rul_domain_supported is False


def test_multi_interval_propagation_regimes_and_500_cycle_domain():
    def stub_transition(step: IntervalStepInput) -> IntervalStepPrediction:
        fade_by_action = {"M": 0.045, "D": 0.055, "H": 0.070}
        return IntervalStepPrediction(
            predicted_fade_ah=fade_by_action[step.action.code],
            interval_uncertainty_std_ah=0.010,
            regime_adjusted=False,
        )

    open_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),  # crosses 500 -> 600 at step 4
        transition_fn=stub_transition,
        regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
    )
    rpt_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),
        transition_fn=stub_transition,
        regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
        observed_rpt_capacities_ah={300: 3.12, 400: 3.05},
    )
    online_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),
        transition_fn=stub_transition,
        regime=PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50,
    )

    # Check uncertainty ordering at cycle 500 (index 3)
    assert rpt_res.forecasts[3].cumulative_uncertainty_ah < open_res.forecasts[3].cumulative_uncertainty_ah
    assert online_res.forecasts[3].cumulative_uncertainty_ah < open_res.forecasts[3].cumulative_uncertainty_ah
    assert len(rpt_res.reset_ledger) == 2
    assert rpt_res.forecasts[1].real_observation_reset is True
    assert rpt_res.forecasts[1].q_mean_ah == pytest.approx(3.12)
    assert rpt_res.forecasts[1].pre_assimilation_q_mean_ah is not None
    assert rpt_res.forecasts[1].pre_assimilation_q_mean_ah != pytest.approx(3.12)

    # Without real RPT observations, PERIODIC_REAL_RPT_UPDATE must NOT shrink variance or claim real_observation_reset.
    no_obs_rpt = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M"),
        transition_fn=stub_transition,
        regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
        observed_rpt_capacities_ah=None,
    )
    assert len(no_obs_rpt.reset_ledger) == 0
    assert all(fc.real_observation_reset is False for fc in no_obs_rpt.forecasts[1:])
    assert no_obs_rpt.forecasts[-1].uncertainty_std_ah > 0.015

    # Check 500-cycle boundary & mandatory censoring warning at cycle 600 (index 4)
    for res in (open_res, rpt_res, online_res):
        assert res.forecasts[3].cycle == 500
        assert res.forecasts[3].within_observed_500_cycle_domain is True
        assert res.forecasts[3].rul_estimate_status == WITHIN_500_DOMAIN_STATUS
        assert res.forecasts[4].cycle == 600
        assert res.forecasts[4].within_observed_500_cycle_domain is False
        assert res.forecasts[4].rul_estimate_status == CENSORED_BEYOND_500_STATUS
        assert res.forecasts[4].censoring_warning is not None
        assert res.any_beyond_observed_500_domain is True
        assert res.simulated_prediction_only is True
        assert res.real_cell_lifetime_gain_verified is False


def test_control_env_safety_constraints_and_unforgeable_disclaimers():
    with pytest.raises(ValueError, match="isothermal_25c_model_only"):
        TwinSafetyConstraints(isothermal_25c_model_only=False)
    with pytest.raises(ValueError, match="thermal_safety_verified"):
        TwinSafetyConstraints(thermal_safety_verified=True)
    for bad_action in ("MSCC", "X", "", "MM", 1.5):
        with pytest.raises(ValueError):
            TwinControlAction.from_value(bad_action)  # type: ignore[arg-type]

    def transition(step: IntervalStepInput) -> IntervalStepPrediction:
        fade = {"M": 0.04, "D": 0.06, "H": 0.14}[step.action.code]
        return IntervalStepPrediction(fade, 0.012)

    constraints = TwinSafetyConstraints(min_soh_lower_bound=0.84, max_single_interval_fade_ah=0.20)
    env = TwinChargingControlEnv(
        transition_fn=transition,
        safety_constraints=constraints,
        reward_spec=TwinRewardSpec(),
    )
    state, reset_info = env.reset(initial_q_ah=3.12, start_cycle=200, horizon_intervals=3)
    assert reset_info["isothermal_25c_model_only"] is True
    assert reset_info["thermal_safety_verified"] is False
    assert reset_info["simulated_model_prediction_only"] is True
    assert reset_info["real_cell_lifetime_gain_verified"] is False
    assert state.belief_state.parameter_truth_available is False

    # OOD action rejected when reject_ood_actions=True
    with pytest.raises(ValueError):
        env.step("MSCC")

    # Safe step with M, then aggressive H triggers safety constraint violation
    s1, r1, done1, trunc1, info1 = env.step("M")
    assert not done1 and not trunc1
    assert s1.executed_action_history == ("M",)
    assert info1["isothermal_25c_model_only"] is True
    assert info1["thermal_safety_verified"] is False

    s2, r2, done2, trunc2, info2 = env.step("H")
    assert done2 is True
    assert trunc2 is False
    assert info2["termination_reason"] == "safety_constraint_violated"
    assert "min_soh_lower_bound_violated" in info2["constraint_violations"]
    assert r2 < r1
    with pytest.raises(RuntimeError, match="terminated"):
        env.step("M")


def test_enumerate_mdh_policies_reproducibility_and_pareto_front():
    def transition(step: IntervalStepInput) -> IntervalStepPrediction:
        fade = {"M": 0.035, "D": 0.050, "H": 0.080}[step.action.code]
        return IntervalStepPrediction(fade, 0.008)

    safety = TwinSafetyConstraints(min_soh_lower_bound=0.80, max_cycle_horizon=500)
    reward_spec = TwinRewardSpec(charge_speed_weight=1.0, fade_penalty_weight=25.0)

    def make_env() -> tuple[TwinChargingControlEnv, TwinControlState]:
        env = TwinChargingControlEnv(
            transition_fn=transition,
            safety_constraints=safety,
            reward_spec=reward_spec,
        )
        st, _ = env.reset(initial_q_ah=3.12, start_cycle=200, horizon_intervals=2, initial_prior_fade_ah=0.06)
        return env, st

    res_a = enumerate_mdh_policies(make_env, horizon_intervals=2, reward_spec=reward_spec, safety_constraints=safety)
    res_b = enumerate_mdh_policies(make_env, horizon_intervals=2, reward_spec=reward_spec, safety_constraints=safety)

    assert len(res_a.enumerated_policies) == 9
    assert len(res_a.rule_baselines) == 4
    assert res_a.to_dict() == res_b.to_dict()
    assert res_a.simulated_model_ranking_only is True
    assert res_a.real_cell_lifetime_gain_verified is False
    assert res_a.isothermal_25c_model_only is True
    assert res_a.thermal_safety_verified is False

    # Pure M (slowest, least fade) and pure H (fastest, most fade) lie on the Pareto front
    pareto_ids = {p.policy_id for p in res_a.pareto_front}
    assert "seq_MM" in pareto_ids
    assert "seq_HH" in pareto_ids
    for p in (*res_a.enumerated_policies, *res_a.rule_baselines):
        assert p.simulated_model_ranking_only is True
        assert p.real_cell_lifetime_gain_verified is False
        assert p.isothermal_25c_model_only is True
        assert p.thermal_safety_verified is False


def _synthetic_control_history(prefix, end_cycle):
    from cccv_simulation.twin_observation import QVObsRecord, TwinObservationHistory

    qv = {}
    for cycle in range(100, end_cycle + 1, 100):
        capacity = 3.5 - 0.0004 * cycle
        q = np.linspace(0.0, capacity / 3.5, 100)
        v = np.linspace((4.2 - 2.5) / 1.7, 0.0, 100)
        qv[cycle] = QVObsRecord(np.column_stack((q, v)), capacity, cycle)
    retention = {cycle: 3.5 - 0.0003 * cycle for cycle in range(1, end_cycle + 1)}
    return TwinObservationHistory(
        tuple(prefix),
        qv,
        retention,
        {cycle: "real_observation" for cycle in retention},
        frozenset(),
        end_cycle,
    )


def _patch_frozen_transition_features(monkeypatch):
    from identification_7d import cccv_interval_model

    names = cccv_interval_model.STAGE1_7DC_FEATURE_NAMES

    def features(history, *, start_rpt_cycle, proposed_protocol_code):
        values = {name: 0.0 for name in names}
        values.update(
            {
                "start_rpt_cycle": float(start_rpt_cycle),
                "is_protocol_D": float(proposed_protocol_code == "D"),
                "is_protocol_H": float(proposed_protocol_code == "H"),
                "prev_is_D": float(history.executed_protocol_history[-1] == "D"),
                "prev_is_H": float(history.executed_protocol_history[-1] == "H"),
                "prior_fade_rate": 0.02,
            }
        )
        return values

    monkeypatch.setattr(cccv_interval_model, "compute_cccv_7dc_start_features_from_history", features)


class _FrozenTransitionModel:
    def __init__(self):
        self.calls = []

    def predict_stage1_only(self, features, *, start_rpt_cycle, horizon_k):
        self.calls.append((dict(features), start_rpt_cycle, horizon_k))
        return {"predicted_delta_q_obs_ah": -0.02}


def test_frozen_transition_uses_absolute_prefix_and_matches_env_and_propagate(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D"), 200)
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    safety = TwinSafetyConstraints(min_soh_lower_bound=0.70, max_cycle_horizon=500)

    env_model = _FrozenTransitionModel()
    env = TwinChargingControlEnv(
        transition_fn=make_frozen_7de_transition(
            model=env_model,
            base_history=history,
            base_start_cycle=200,
            support_domain=support,
        ),
        safety_constraints=safety,
    )
    env.reset(initial_q_ah=3.2, start_cycle=200, horizon_intervals=3, initial_action_history=("D", "D"))
    env_infos = []
    for _ in range(3):
        _, _, done, truncated, info = env.step("D")
        assert not done and not truncated
        env_infos.append(info)

    propagate_model = _FrozenTransitionModel()
    propagated = propagate_multi_interval_soh(
        initial_q_ah=3.2,
        start_cycle=200,
        action_sequence=("D", "D", "D"),
        initial_action_history=("D", "D"),
        transition_fn=make_frozen_7de_transition(
            model=propagate_model,
            base_history=history,
            base_start_cycle=200,
            support_domain=support,
        ),
    )

    expected_consecutive = (2.0, 3.0, 4.0)
    assert tuple(call[0]["consec_same_curr_proto"] for call in env_model.calls) == expected_consecutive
    assert tuple(call[0]["consec_same_curr_proto"] for call in propagate_model.calls) == expected_consecutive
    assert env_model.calls == propagate_model.calls
    assert tuple(info["forecast"]["q_mean_ah"] for info in env_infos) == pytest.approx(
        tuple(fc.q_mean_ah for fc in propagated.forecasts[1:])
    )
    assert tuple(
        info["forecast"]["transition_metadata"]["action_support"]["executed_prefix"]
        for info in env_infos
    ) == (("D", "D"), ("D", "D", "D"), ("D", "D", "D", "D"))
    assert tuple(
        fc.transition_metadata["action_support"]["prefix_count"] for fc in propagated.forecasts[1:]
    ) == (1, 1, 1)


def test_frozen_transition_rejects_unsupported_dddh_to_m_in_env_and_enumeration(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D", "D", "H"), 400)
    support = ActionSupportDomain.from_histories(
        [("M", "M", "H", "H", "M"), ("D", "D", "D", "H", "H")]
    )
    model = _FrozenTransitionModel()

    def make_env():
        env = TwinChargingControlEnv(
            transition_fn=make_frozen_7de_transition(
                model=model,
                base_history=history,
                base_start_cycle=400,
                support_domain=support,
            ),
            safety_constraints=TwinSafetyConstraints(min_soh_lower_bound=0.70, max_cycle_horizon=500),
        )
        state, _ = env.reset(
            initial_q_ah=3.1,
            start_cycle=400,
            horizon_intervals=1,
            initial_action_history=("D", "D", "D", "H"),
            initial_prior_fade_ah=0.05,
        )
        return env, state

    env, _ = make_env()
    with pytest.raises(ValueError, match="full-prefix|prefix") as exc_info:
        env.step("M")
    rejected = exc_info.value.support_diagnostics
    assert rejected["executed_prefix"] == ("D", "D", "D", "H")
    assert rejected["candidate_action"] == "M"
    assert rejected["transition_count"] == 1
    assert rejected["prefix_count"] == 0
    assert model.calls == []

    result = enumerate_mdh_policies(
        make_env,
        horizon_intervals=1,
        safety_constraints=TwinSafetyConstraints(min_soh_lower_bound=0.70, max_cycle_horizon=500),
    )
    assert {policy.policy_id for policy in result.enumerated_policies} == {"seq_H"}
    assert result.best_reward_policy.policy_id == "seq_H"
    rejected_ids = {record.policy_id for record in result.rejected_policies}
    assert "seq_M" in rejected_ids
    assert "seq_M" not in {policy.policy_id for policy in result.enumerated_policies}
    assert model.calls and all(call[1] == 400 for call in model.calls)


def test_frozen_transition_rejects_missing_prefix_table_and_severe_feature_ood(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import (
        ActionSupportDomain,
        MahalanobisOODDetector,
    )

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D", "D", "H"), 400)

    missing_prefix = ActionSupportDomain.from_audit_part1(
        {
            "transitions": {"RPT400_stage4_to_5": {"matrix": {"H": {"M": 1}}}},
            "prefix_coverage": {"len_5": {"n_prefixes": 18, "coverage": 0.25}},
        }
    )
    no_table_model = _FrozenTransitionModel()
    with pytest.raises(ValueError, match="prefix") as missing_exc:
        make_frozen_7de_transition(
            model=no_table_model,
            base_history=history,
            base_start_cycle=400,
            support_domain=missing_prefix,
        )(
            IntervalStepInput(
                current_q_ah=3.1,
                action=TwinControlAction("M"),
                start_cycle=400,
                end_cycle=500,
                step_index=1,
                regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
                executed_actions=("D", "D", "D", "H"),
            )
        )
    assert missing_exc.value.support_diagnostics["prefix_count"] is None
    assert no_table_model.calls == []

    supported = ActionSupportDomain.from_histories([("D", "D", "D", "H", "M")])
    supported.ood_detector = MahalanobisOODDetector(
        center=np.array([0.0]),
        scale=np.array([1.0]),
        inv_cov=np.array([[1.0]]),
        threshold=1.0,
        feature_names=("start_rpt_cycle",),
    )
    ood_model = _FrozenTransitionModel()
    with pytest.raises(ValueError, match="Mahalanobis|OOD") as ood_exc:
        make_frozen_7de_transition(
            model=ood_model,
            base_history=history,
            base_start_cycle=400,
            support_domain=supported,
        )(
            IntervalStepInput(
                current_q_ah=3.1,
                action=TwinControlAction("M"),
                start_cycle=400,
                end_cycle=500,
                step_index=1,
                regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
                executed_actions=("D", "D", "D", "H"),
            )
        )
    diagnostic = ood_exc.value.support_diagnostics
    assert diagnostic["transition_count"] == 1
    assert diagnostic["prefix_count"] == 1
    assert diagnostic["feature_support"]["status"] == "severe_ood"
    assert ood_model.calls == []


def test_unsupported_open_prediction_is_diagnostic_only_and_not_rankable(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D"), 200)
    model = _FrozenTransitionModel()
    transition = make_frozen_7de_transition(
        model=model,
        base_history=history,
        base_start_cycle=200,
        allow_unsupported_diagnostic=True,
    )
    result = propagate_multi_interval_soh(
        initial_q_ah=3.2,
        start_cycle=200,
        action_sequence=("D",),
        initial_action_history=("D", "D"),
        transition_fn=transition,
    )
    metadata = result.forecasts[-1].transition_metadata
    assert metadata["diagnostic_only"] is True
    assert metadata["ranking_eligible"] is False
    assert metadata["uncertainty_estimate"]["std_ah"] == pytest.approx(
        DEFAULT_INTERVAL_STD_AH_BY_K[0]
    )
    assert model.calls

    env = TwinChargingControlEnv(transition_fn=transition)
    env.reset(initial_q_ah=3.2, start_cycle=200, horizon_intervals=1, initial_action_history=("D", "D"))
    with pytest.raises(ValueError, match="diagnostic-only|ranking"):
        enumerate_mdh_policies(
            lambda: (env, env._state),  # type: ignore[arg-type]
            horizon_intervals=1,
        )
