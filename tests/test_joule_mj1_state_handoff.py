"""Preserve physical state when PyBaMM concatenates restored histories."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from cccv_simulation.early_rul_control import (
    CENSORED_BEYOND_500_STATUS,
    DEFAULT_INTERVAL_STD_AH_BY_K,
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
from cccv_simulation.twin_observation import TwinBeliefState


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

    # Nominal-replay identity binding for the bare RPT capacity dict: the observed
    # capacities must match a same-cell/trajectory history whose executed action in
    # each interval equals the propagated candidate.
    real_obs = _synthetic_control_history(
        ("D", "D", "D", "H"), 400,
        cell_id=7, trajectory_id="joule:7",
        qv_capacity_overrides={300: 3.12, 400: 3.05},
    )

    open_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),  # crosses 500 -> 600 at step 4
        initial_action_history=("D", "D"),
        transition_fn=stub_transition,
        regime=PropagationRegime.FULLY_OPEN_LOOP_K0,
    )
    rpt_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),
        initial_action_history=("D", "D"),
        transition_fn=stub_transition,
        regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
        observed_rpt_capacities_ah={300: 3.12, 400: 3.05},
        real_observation_history=real_obs,
        execution_history=real_obs,
        initial_belief=TwinBeliefState(None, None, 200, None, cell_id=7, trajectory_id="joule:7"),
    )
    online_res = propagate_multi_interval_soh(
        initial_q_ah=3.18,
        start_cycle=200,
        action_sequence=("D", "H", "M", "M"),
        initial_action_history=("D", "D"),
        transition_fn=stub_transition,
        regime=PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50,
    )

    # A genuine real-RPT reset narrows the interval; a regime-only ONLINE enum with
    # no validated real observation must NOT shrink (it matches the open-loop path).
    assert rpt_res.forecasts[3].cumulative_uncertainty_ah < open_res.forecasts[3].cumulative_uncertainty_ah
    assert online_res.forecasts[3].cumulative_uncertainty_ah == pytest.approx(
        open_res.forecasts[3].cumulative_uncertainty_ah
    )
    scenario = propagate_multi_interval_soh(
        initial_q_ah=3.18, start_cycle=200, action_sequence=("D", "H", "M"),
        initial_action_history=("D", "D"), transition_fn=stub_transition,
        regime=PropagationRegime.HYPOTHETICAL_ONLINE_UNCERTAINTY,
    )
    assert scenario.forecasts[-1].q_mean_ah == open_res.forecasts[3].q_mean_ah
    assert scenario.forecasts[-1].uncertainty_std_ah < open_res.forecasts[3].uncertainty_std_ah
    assert scenario.forecasts[-1].transition_metadata["assimilation"]["real_observation_assimilated"] is False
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
        initial_action_history=("D", "D"),
        transition_fn=stub_transition,
        regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
        observed_rpt_capacities_ah=None,
    )
    assert len(no_obs_rpt.reset_ledger) == 0
    assert all(fc.real_observation_reset is False for fc in no_obs_rpt.forecasts[1:])
    assert no_obs_rpt.forecasts[-1].uncertainty_std_ah == open_res.forecasts[3].uncertainty_std_ah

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
        return IntervalStepPrediction(fade, 0.012, metadata={"decision_eligible": True})

    constraints = TwinSafetyConstraints(min_soh_lower_bound=0.84, max_single_interval_fade_ah=0.20)
    env = TwinChargingControlEnv(
        transition_fn=transition,
        safety_constraints=constraints,
        reward_spec=TwinRewardSpec(),
    )
    state, reset_info = env.reset(initial_q_ah=3.12, start_cycle=200, horizon_intervals=3, initial_action_history=("D", "D"))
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
    assert s1.executed_action_history == ("D", "D", "M")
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
        return IntervalStepPrediction(fade, 0.008, metadata={"decision_eligible": True})

    safety = TwinSafetyConstraints(min_soh_lower_bound=0.80, max_cycle_horizon=500)
    reward_spec = TwinRewardSpec(charge_speed_weight=1.0, fade_penalty_weight=25.0)

    def make_env() -> tuple[TwinChargingControlEnv, TwinControlState]:
        env = TwinChargingControlEnv(
            transition_fn=transition,
            safety_constraints=safety,
            reward_spec=reward_spec,
        )
        st, _ = env.reset(
            initial_q_ah=3.12,
            start_cycle=200,
            horizon_intervals=2,
            initial_action_history=("D", "D"),
            initial_prior_fade_ah=0.06,
        )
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


def _synthetic_control_history(prefix, end_cycle, *, cell_id=None, trajectory_id=None, qv_capacity_overrides=None, retention_overrides=None):
    from cccv_simulation.twin_observation import QVObsRecord, TwinObservationHistory

    overrides = dict(qv_capacity_overrides or {})
    qv = {}
    for cycle in range(100, end_cycle + 1, 100):
        capacity = overrides.get(cycle, 3.5 - 0.0004 * cycle)
        q = np.linspace(0.0, capacity / 3.5, 100)
        v = np.linspace((4.2 - 2.5) / 1.7, 0.0, 100)
        qv[cycle] = QVObsRecord(np.column_stack((q, v)), capacity, cycle)
    retention_overrides = dict(retention_overrides or {})
    retention = {
        cycle: retention_overrides.get(cycle, 3.5 - 0.0003 * cycle)
        for cycle in range(1, end_cycle + 1)
    }
    actions = {
        cycle: prefix[(cycle - 1) // 100]
        for cycle in range(1, end_cycle + 1)
        if (cycle - 1) // 100 < len(prefix)
    }
    return TwinObservationHistory(
        prefix[: end_cycle // 100],
        qv,
        retention,
        {cycle: "real_observation" for cycle in retention},
        frozenset(),
        end_cycle,
        executed_action_by_cycle=actions,
        cell_id=cell_id,
        trajectory_id=trajectory_id,
    )


def _patch_frozen_transition_features(monkeypatch):
    from identification_7d import cccv_interval_model

    names = cccv_interval_model.STAGE1_7DC_FEATURE_NAMES

    def features(history, *, start_rpt_cycle, proposed_protocol_code):
        values = {name: 0.0 for name in names}
        consecutive = 0
        for code in reversed(history.executed_protocol_history[: start_rpt_cycle // 100]):
            if code != proposed_protocol_code:
                break
            consecutive += 1
        values.update(
            {
                "start_rpt_cycle": float(start_rpt_cycle),
                "is_protocol_D": float(proposed_protocol_code == "D"),
                "is_protocol_H": float(proposed_protocol_code == "H"),
                "prev_is_D": float(history.executed_protocol_history[-1] == "D"),
                "prev_is_H": float(history.executed_protocol_history[-1] == "H"),
                "consec_same_curr_proto": float(consecutive),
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


def test_multi_interval_propagation_passes_current_proxy_belief():
    observation = _synthetic_control_history(("M", "M"), 200, cell_id=1, trajectory_id="joule:1")
    physical = SimpleNamespace(last_accepted_cycle=200, model_time_s=123.0)
    initial = TwinBeliefState(physical, None, 200, 123.0, observation_history=observation,
                              cell_id=1, trajectory_id="joule:1")
    calls = []

    def transition(step):
        calls.append(step)
        return IntervalStepPrediction(0.02, 0.01)

    propagate_multi_interval_soh(
        initial_q_ah=3.2, start_cycle=200, initial_action_history=("M", "M"),
        action_sequence=("D", "H"), initial_belief=initial, transition_fn=transition,
    )

    first, second = calls
    assert first.belief_state is initial
    assert second.belief_state.current_cycle == second.start_cycle == 300
    assert second.belief_state.physical_state_ref is None
    assert second.belief_state.model_time_s is None
    assert second.belief_state.counterfactual
    assert second.belief_state.observation_history is observation
    assert second.belief_state.simulated_history.executed_protocol_history == ("M", "M", "D")
    assert second.belief_state.prediction_uncertainty_ah == pytest.approx(0.01)
    assert initial.current_cycle == 200 and initial.physical_state_ref is physical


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
        # No safety violation; the final step may legitimately end the planning horizon.
        assert not done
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
    result = enumerate_mdh_policies(
        lambda: (env, env._state),  # type: ignore[arg-type]
        horizon_intervals=1,
    )
    # A diagnostic-only open prediction is never ranked; every candidate lands in
    # the rejection ledger (kept in the denominator), not in the enumerated list.
    assert len(result.enumerated_policies) == 0
    assert len(result.rule_baselines) == 0
    assert result.best_reward_policy is None
    rejected_ids = {r.policy_id for r in result.rejected_policies}
    assert {"seq_M", "seq_D", "seq_H"} <= rejected_ids


def _patch_frozen_online_features(monkeypatch):
    from identification_7d import cccv_interval_model

    def online_features(history, *, start_rpt_cycle, proposed_protocol_code, horizon_k, require_real_observation=True):
        # Echo the retention at the K checkpoint so the model stub can produce a
        # horizon-dependent prediction; this exercises the control wiring only.
        return {
            "online_probe": float(history.retention_1c_ah[start_rpt_cycle + horizon_k]),
            "horizon_k": float(horizon_k),
        }

    monkeypatch.setattr(cccv_interval_model, "compute_cccv_7de_online_features_from_history", online_features)


class _OnlineFrozenModel:
    def __init__(self):
        self.calls = []

    def predict_stage1_only(self, features, *, start_rpt_cycle, horizon_k):
        self.calls.append((dict(features), start_rpt_cycle, horizon_k))
        probe = float(features.get("online_probe", 0.0))
        return {"predicted_delta_q_obs_ah": -(probe - 3.0)}


def test_online_regime_without_real_observation_does_not_shrink(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D"), 200)
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    model = _FrozenTransitionModel()
    transition = make_frozen_7de_transition(
        model=model, base_history=history, base_start_cycle=200, support_domain=support,
    )
    result = propagate_multi_interval_soh(
        initial_q_ah=3.2,
        start_cycle=200,
        action_sequence=("D",),
        initial_action_history=("D", "D"),
        transition_fn=transition,
        regime=PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50,
    )
    metadata = result.forecasts[-1].transition_metadata
    assert metadata["assimilation"]["real_observation_assimilated"] is False
    assert metadata["stage1_source"] == "7de_v7_k0"
    assert metadata["uncertainty_estimate"]["std_ah"] == pytest.approx(DEFAULT_INTERVAL_STD_AH_BY_K[0])
    # No real observation -> open-loop K0 standard deviation, no online shrinkage.
    assert result.forecasts[-1].uncertainty_std_ah == pytest.approx(DEFAULT_INTERVAL_STD_AH_BY_K[0])
    assert all(call[2] == 0 for call in model.calls)


def test_online_real_assimilation_rejects_cross_cell_observation(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    base = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    obs = _synthetic_control_history(("D", "D", "D"), 250, cell_id=2, trajectory_id="joule:2")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    model = _FrozenTransitionModel()
    transition = make_frozen_7de_transition(
        model=model, base_history=base, base_start_cycle=200, support_domain=support,
        observation_history=obs, execution_history=obs,
    )
    result = propagate_multi_interval_soh(
        initial_q_ah=3.2, start_cycle=200, action_sequence=("D",),
        initial_action_history=("D", "D"), transition_fn=transition,
        regime=PropagationRegime.NOMINAL_K50_STAGE1_REPLAY,
        initial_belief=TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1"),
    )
    metadata = result.forecasts[-1].transition_metadata
    assert metadata["assimilation"]["real_observation_assimilated"] is False
    assert metadata["stage1_source"] == "7de_v7_k0"
    assert all(call[2] == 0 for call in model.calls)


def test_online_real_assimilation_rejects_cross_action_observation(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    base = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    # Same cell, but the actually-executed K-window action is M while the branch proposes D.
    obs = _synthetic_control_history(("D", "D", "M"), 250, cell_id=1, trajectory_id="joule:1")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    model = _FrozenTransitionModel()
    transition = make_frozen_7de_transition(
        model=model, base_history=base, base_start_cycle=200, support_domain=support,
        observation_history=obs, execution_history=obs,
    )
    result = propagate_multi_interval_soh(
        initial_q_ah=3.2, start_cycle=200, action_sequence=("D",),
        initial_action_history=("D", "D"), transition_fn=transition,
        regime=PropagationRegime.NOMINAL_K50_STAGE1_REPLAY,
        initial_belief=TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1"),
    )
    metadata = result.forecasts[-1].transition_metadata
    assert metadata["assimilation"]["real_observation_assimilated"] is False
    assert metadata["stage1_source"] == "7de_v7_k0"
    assert all(call[2] == 0 for call in model.calls)


def test_online_real_assimilation_uses_validated_k_window_and_is_causal(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    _patch_frozen_online_features(monkeypatch)
    base = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])

    def run(obs, exec_h):
        model = _OnlineFrozenModel()
        transition = make_frozen_7de_transition(
            model=model, base_history=base, base_start_cycle=200, support_domain=support,
            observation_history=obs, execution_history=exec_h, online_horizon_k=50,
        )
        result = propagate_multi_interval_soh(
            initial_q_ah=3.2, start_cycle=200, action_sequence=("D",),
            initial_action_history=("D", "D"), transition_fn=transition,
            regime=PropagationRegime.NOMINAL_K50_STAGE1_REPLAY,
            initial_belief=TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1"),
        )
        return result, model

    obs_a = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1",
                                       retention_overrides={250: 3.40})
    exec_a = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1")
    res_a, model_a = run(obs_a, exec_a)
    meta_a = res_a.forecasts[-1].transition_metadata
    assert meta_a["assimilation"]["real_observation_assimilated"] is True
    assert meta_a["assimilation"]["horizon_k"] == 50
    assert meta_a["stage1_source"] == "7de_v7_k50_nominal_replay"
    assert (meta_a["decision_cycle"], meta_a["issued_at_cycle"], meta_a["target_cycle"]) == (200, 250, 300)
    assert all(call[2] == 50 for call in model_a.calls)

    # A different real K-checkpoint retention value moves the propagated mean.
    obs_b = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1",
                                       retention_overrides={250: 3.30})
    exec_b = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1")
    res_b, _ = run(obs_b, exec_b)
    assert res_b.forecasts[-1].q_mean_ah != pytest.approx(res_a.forecasts[-1].q_mean_ah)

    # Changing a real value AFTER the K checkpoint (cycle 260 > 250) must not change
    # the prediction (only the causal prefix through the K window is used).
    obs_c = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1",
                                       retention_overrides={250: 3.40, 260: 2.00})
    exec_c = _synthetic_control_history(("D", "D", "D"), 260, cell_id=1, trajectory_id="joule:1")
    res_c, _ = run(obs_c, exec_c)
    assert res_c.forecasts[-1].q_mean_ah == pytest.approx(res_a.forecasts[-1].q_mean_ah)


def test_bare_rpt_capacity_dict_requires_identity_and_executed_history_match():
    def stub_transition(step: IntervalStepInput) -> IntervalStepPrediction:
        return IntervalStepPrediction(predicted_fade_ah=0.05, interval_uncertainty_std_ah=0.010)

    # Without a binding real-observation/executed-history the bare dict is refused.
    with pytest.raises(ValueError, match="real_observation_history"):
        propagate_multi_interval_soh(
            initial_q_ah=3.18, start_cycle=200, action_sequence=("D",),
            initial_action_history=("D", "D"), transition_fn=stub_transition,
            regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
            observed_rpt_capacities_ah={300: 3.12},
        )

    # A counterfactual branch (M) injecting a nominal D observation is refused.
    obs_d = _synthetic_control_history(("D", "D", "D"), 300, cell_id=1, trajectory_id="joule:1",
                                       qv_capacity_overrides={300: 3.12})
    initial = TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1")
    with pytest.raises(ValueError, match="action"):
        propagate_multi_interval_soh(
            initial_q_ah=3.18, start_cycle=200, action_sequence=("M",),
            initial_action_history=("D", "D"), transition_fn=stub_transition,
            regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
            observed_rpt_capacities_ah={300: 3.12},
            real_observation_history=obs_d, execution_history=obs_d,
            initial_belief=initial,
        )

    # An execution log from another cell is refused.
    obs_cell1 = _synthetic_control_history(("D", "D", "D"), 300, cell_id=1, trajectory_id="joule:1",
                                           qv_capacity_overrides={300: 3.12})
    exec_cell2 = _synthetic_control_history(("D", "D", "D"), 300, cell_id=2, trajectory_id="joule:2")
    with pytest.raises(ValueError, match="cell identity"):
        propagate_multi_interval_soh(
            initial_q_ah=3.18, start_cycle=200, action_sequence=("D",),
            initial_action_history=("D", "D"), transition_fn=stub_transition,
            regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
            observed_rpt_capacities_ah={300: 3.12},
            real_observation_history=obs_cell1, execution_history=exec_cell2,
            initial_belief=initial,
        )
    # Both supplied logs can agree with each other and still belong to the wrong initial cell.
    with pytest.raises(ValueError, match="cell identity"):
        propagate_multi_interval_soh(
            initial_q_ah=3.18, start_cycle=200, action_sequence=("D",),
            initial_action_history=("D", "D"), transition_fn=stub_transition,
            regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
            observed_rpt_capacities_ah={300: 3.12}, real_observation_history=obs_cell1,
            execution_history=obs_cell1, initial_belief=replace(initial, cell_id=2, trajectory_id="joule:2"),
        )
    # The independently anchored trajectory also binds its measured start capacity.
    anchor = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1",
                                        qv_capacity_overrides={200: 3.18})
    measured_initial = replace(initial, observation_history=anchor)
    with pytest.raises(ValueError, match="initial_q_ah differs"):
        propagate_multi_interval_soh(
            initial_q_ah=3.25, start_cycle=200, action_sequence=("D",),
            initial_action_history=("D", "D"), transition_fn=stub_transition,
            regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE,
            real_observation_history=obs_cell1, execution_history=obs_cell1,
            initial_belief=measured_initial,
        )
    env = TwinChargingControlEnv(transition_fn=stub_transition, regime=PropagationRegime.PERIODIC_REAL_RPT_UPDATE)
    init = dict(initial_q_ah=3.18, start_cycle=200, initial_action_history=("D", "D"), belief_state=initial,
                real_observation_history=obs_cell1, execution_history=obs_cell1)
    with pytest.raises(ValueError, match="standalone nominal replay"):
        env.reset(**init, observed_rpt_capacities_ah={300: 3.12})
    with pytest.raises(ValueError, match="initial_q_ah differs"):
        env.reset(**{**init, "initial_q_ah": 3.25, "belief_state": measured_initial})
    replay_env = TwinChargingControlEnv(transition_fn=stub_transition, regime=PropagationRegime.NOMINAL_K50_STAGE1_REPLAY)
    with pytest.raises(ValueError, match="initial_q_ah differs"):
        replay_env.reset(**{**init, "initial_q_ah": 3.25, "belief_state": measured_initial})
    env.reset(**init)
    with pytest.raises(ValueError, match="action"):
        env.step("H")
    state, _, _, _, info = env.step("D")
    assert state.current_q_ah == 3.12
    assert state.belief_state.observation_history.as_of_cycle == 300
    assert info["forecast"]["pre_assimilation_q_mean_ah"] == pytest.approx(3.13)
    assert info["predicted_fade_ah"] == pytest.approx(0.05)
    assert info["reset_entry"]["assimilation_residual_ah"] == pytest.approx(-0.01)


def test_proxy_step_drops_stale_native_reference(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from cccv_simulation.twin_observation import TwinBeliefState
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    env = TwinChargingControlEnv(
        transition_fn=make_frozen_7de_transition(
            model=_FrozenTransitionModel(), base_history=history, base_start_cycle=200, support_domain=support,
        ),
        safety_constraints=TwinSafetyConstraints(min_soh_lower_bound=0.70, max_cycle_horizon=500),
    )
    native = TwinBeliefState(
        physical_state_ref=SimpleNamespace(last_accepted_cycle=200, model_time_s=1234.5),
        checkpoint_ref=None,
        current_cycle=200,
        model_time_s=1234.5,
        cell_id=1,
        trajectory_id="joule:1",
        observation_history=history,
    )
    with pytest.raises(ValueError, match="differs from the supplied belief"):
        env.reset(initial_q_ah=3.2, start_cycle=200, belief_state=native, initial_action_history=("D", "H"))
    state, _ = env.reset(
        initial_q_ah=3.2, start_cycle=200, horizon_intervals=1,
        initial_action_history=("D", "D"), belief_state=native,
    )
    assert state.belief_state.state_kind == "native_physical"

    next_state, _, _, _, _ = env.step("D")
    # A proxy step only produces a prediction summary: it must drop the stale native
    # physical/checkpoint references and their cumulative native model time.
    assert next_state.belief_state.state_kind == "predictive_belief"
    assert next_state.belief_state.physical_state_ref is None
    assert next_state.belief_state.checkpoint_ref is None
    assert next_state.belief_state.model_time_s is None
    assert next_state.belief_state.counterfactual
    assert next_state.belief_state.simulated_history.executed_protocol_history == ("D", "D", "D")
    assert next_state.belief_state.prediction_uncertainty_ah == 0.010694
    # The known real observation anchor is preserved (the proxy never fabricates one).
    assert next_state.belief_state.observation_history is history


def test_control_and_propagation_bind_real_updates_to_full_execution_prefix(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from cccv_simulation.twin_observation import TwinBeliefState
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    _patch_frozen_online_features(monkeypatch)
    base = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    actual = _synthetic_control_history(("D", "D", "D", "M"), 360, cell_id=1, trajectory_id="joule:1")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "M"), ("D", "D", "H", "M")])
    model = _OnlineFrozenModel()
    transition = make_frozen_7de_transition(
        model=model, base_history=base, base_start_cycle=200, support_domain=support,
        observation_history=actual, execution_history=actual,
    )
    regime = PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50
    predicted = propagate_multi_interval_soh(
        initial_q_ah=3.2, start_cycle=200, action_sequence=("H", "M"),
        initial_action_history=("D", "D"), transition_fn=transition, regime=PropagationRegime.NOMINAL_K50_STAGE1_REPLAY,
        initial_belief=TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1"),
    )
    # The second action matches, but the preceding H is from another trajectory.
    assert [p.transition_metadata["stage1_source"] for p in predicted.forecasts[1:]] == ["7de_v7_k0"] * 2

    env = TwinChargingControlEnv(transition_fn=transition, regime=regime)
    foreign = TwinBeliefState(None, None, 200, None, cell_id=2, trajectory_id="joule:2")
    env.reset(initial_q_ah=3.2, start_cycle=200, belief_state=foreign, initial_action_history=("D", "D"))
    wrong_cell, _, _, _, info = env.step("D")
    assert wrong_cell.belief_state.observation_history is None
    assert info["forecast"]["transition_metadata"]["stage1_source"] == "7de_v7_k0"

    live = TwinBeliefState(None, None, 200, None, cell_id=1, trajectory_id="joule:1", observation_history=base)
    env.reset(initial_q_ah=3.2, start_cycle=200, belief_state=live, initial_action_history=("D", "D"))
    same_cell, _, _, _, info = env.step("D")
    assert same_cell.belief_state.observation_history.as_of_cycle == 200
    assert same_cell.belief_state.model_time_s is None
    meta = info["forecast"]["transition_metadata"]
    assert (meta["decision_cycle"], meta["issued_at_cycle"], meta["target_cycle"]) == (200, 200, 300)
    assert meta["stage1_source"] == "7de_v7_k0"

    arrived = replace(live, current_cycle=250, observation_history=actual.causal_slice(250))
    issue = IntervalStepInput(3.2, TwinControlAction.from_value("D"), 200, 300, 1, regime, ("D", "D"),
                              belief_state=arrived, issued_at_cycle=250)
    updated = transition(issue)
    assert updated.metadata["stage1_source"] == "7de_v7_k50_real_assimilation"
    assert updated.accepted_observation_history.as_of_cycle == 250
    assert updated.metadata["decision_eligible"] is False
    assert transition(replace(issue, belief_state=live)).accepted_observation_history is None
    assert transition(replace(issue, issued_at_cycle=200)).accepted_observation_history is None


def test_policy_enumeration_rejects_real_observation_bound_env(monkeypatch):
    from cccv_simulation.early_rul_control import make_frozen_7de_transition
    from identification_7d.action_conditioned_degradation import ActionSupportDomain

    _patch_frozen_transition_features(monkeypatch)
    history = _synthetic_control_history(("D", "D"), 200, cell_id=1, trajectory_id="joule:1")
    obs = _synthetic_control_history(("D", "D", "D"), 250, cell_id=1, trajectory_id="joule:1")
    support = ActionSupportDomain.from_histories([("D", "D", "D", "D", "D")])
    transition = make_frozen_7de_transition(
        model=_FrozenTransitionModel(), base_history=history, base_start_cycle=200, support_domain=support,
        observation_history=obs, execution_history=obs,
    )
    env = TwinChargingControlEnv(
        transition_fn=transition,
        regime=PropagationRegime.ONLINE_CAUSAL_ASSIMILATION_K20_K50,
    )
    env.reset(initial_q_ah=3.2, start_cycle=200, horizon_intervals=1, initial_action_history=("D", "D"))
    with pytest.raises(ValueError, match="open-loop"):
        enumerate_mdh_policies(lambda: (env, env._state), horizon_intervals=1)


@pytest.mark.parametrize("output", [0.01, (0.01, 0.002), IntervalStepPrediction(0.01, 0.002)])
def test_unqualified_transition_is_diagnostic_only(output):
    def factory():
        env = TwinChargingControlEnv(transition_fn=lambda step: output)
        state, _ = env.reset(initial_q_ah=3.2, start_cycle=200, initial_action_history=("D", "D"))
        return env, state

    report = enumerate_mdh_policies(factory, horizon_intervals=1)
    assert report.best_reward_policy is None
    assert len(report.rejected_policies) == 7
    diagnostic = propagate_multi_interval_soh(
        initial_q_ah=3.2, start_cycle=200, initial_action_history=("D", "D"),
        action_sequence=("D",), transition_fn=lambda step: output,
    )
    assert diagnostic.forecasts[-1].q_mean_ah == pytest.approx(3.19)
