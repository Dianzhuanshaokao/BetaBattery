import numpy as np
import pytest

from evaluation.replay import (
    AlphaLIBPolicy,
    Attia2020MSCCPolicy,
    CCCVPolicy,
    FastCCCVPolicy,
    P2DPolicyReferee,
    UnconstrainedSACPolicy,
    compare_strategy_rankings,
    compute_replay_consistency,
)
from lifecycle.contracts import LifecycleAction, LifecycleState


def test_compute_replay_consistency_metrics():
    pred = np.array([1.0, 2.0, 3.0])
    obs = np.array([1.0, 2.5, 2.5])
    metrics = compute_replay_consistency(pred, obs)
    assert metrics["rmse"] > 0
    assert metrics["mae"] > 0
    assert abs(metrics["bias"]) >= 0


def test_compare_strategy_rankings_returns_spearman_and_top1():
    twin = {"a": 0.9, "b": 0.8, "c": 0.6}
    real = {"a": 0.88, "b": 0.7, "c": 0.4}
    out = compare_strategy_rankings(twin, real)
    assert out["spearman"] > 0.9
    assert out["same_top1"] is True


def test_five_policy_suite_action_generation(lifecycle_env_config):
    import json
    from transition_model.model import ProbabilisticTransitionModel

    state = LifecycleState(
        soh=92.0,
        resistance_ohm=0.038,
        temperature_k=301.0,
        throughput_ah=150.0,
        lli_pct=4.0,
        lam_ne_pct=2.0,
        lam_pe_pct=1.5,
        soh_trend=-0.04,
        resistance_trend=0.0001,
        uncertainty_score=0.06,
    )

    p_1c = CCCVPolicy(c_rate=1.0)
    p_15c = FastCCCVPolicy(c_rate=1.5)
    p_attia = Attia2020MSCCPolicy(c_rates=(2.4, 1.8, 1.2, 0.8))
    p_unconstrained = UnconstrainedSACPolicy()
    with open(lifecycle_env_config, encoding="utf-8") as handle:
        transition_config = json.load(handle)["transition_model"]
    p_alphalib = AlphaLIBPolicy(transition_model=ProbabilisticTransitionModel(transition_config))

    a_1c = p_1c.get_action(state)
    a_15c = p_15c.get_action(state)
    a_attia = p_attia.get_action(state)
    a_unconstrained = p_unconstrained.get_action(state)
    a_alphalib = p_alphalib.get_action(state)

    assert a_1c.c_rate_1 == 1.0 and a_1c.c_rate_2 == 1.0 and a_1c.c_rate_4 == 1.0
    assert a_15c.c_rate_1 == 1.5 and a_15c.c_rate_2 == 1.5 and a_15c.c_rate_4 == 1.5
    assert a_attia.c_rate_1 == 2.4 and a_attia.c_rate_2 == 1.8 and a_attia.c_rate_3 == 1.2 and a_attia.c_rate_4 == 0.8
    assert a_unconstrained.c_rate_1 > 0
    assert a_alphalib.c_rate_1 > 0
    # SafetyShield guarantees reasonable bounds
    assert 0.1 <= a_alphalib.c_rate_1 <= 3.1


def test_p2d_policy_referee_benchmark_pybamm_run():
    referee = P2DPolicyReferee(
        nominal_capacity_ah=0.74,
        v_upper=4.2,
        t_ref=0.60,
        use_mock=False,
    )
    p_1c = CCCVPolicy(c_rate=1.0)
    p_alphalib = AlphaLIBPolicy()

    # Single policy evaluation (1 cycle using real PyBaMM DFN solver)
    res_1c = referee.evaluate_policy(p_1c, max_cycles=1)
    assert res_1c["policy_name"] == "1C CC-CV"
    assert res_1c["eol_cycles"] > 0
    assert len(res_1c["history"]["soh"]) == 1
    assert "solver_divergences" in res_1c
    assert res_1c["solver_divergences"] == 0

    # Test direct step_physics call unpacking (6 items)
    dummy_state = LifecycleState(soh=95.0, resistance_ohm=0.03, temperature_k=298.15, throughput_ah=50.0, lli_pct=2.0, lam_ne_pct=1.0, lam_pe_pct=1.0, soh_trend=-0.01, resistance_trend=0.0, uncertainty_score=0.05)
    act = p_1c.get_action(dummy_state)
    next_st, diags, risks, costs, priv, diverged = referee.step_physics(dummy_state, act)
    assert next_st.soh < dummy_state.soh
    assert diverged is False
    assert priv.eta_plating is not None


def test_p2d_policy_referee_mock_raises_error():
    referee = P2DPolicyReferee(use_mock=True)
    dummy_state = LifecycleState(soh=95.0, resistance_ohm=0.03, temperature_k=298.15, throughput_ah=50.0)
    act = LifecycleAction(1.0, 1.0, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="Empirical mock solver is deprecated"):
        referee.step_physics(dummy_state, act)
