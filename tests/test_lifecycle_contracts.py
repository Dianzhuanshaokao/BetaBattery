from lifecycle.contracts import (
    ConstraintCosts,
    LifecycleAction,
    LifecycleState,
    TransitionRisks,
    UncertaintyBundle,
    build_episode_step_sample,
    summary_row_to_lifecycle_state,
)


def test_summary_row_to_lifecycle_state_maps_main_fields():
    row = {
        "soh_pct": 97.5,
        "r50_ohm": 0.041,
        "temperature_k": 301.1,
        "throughput_ah": 12.0,
        "lli_pct": 1.5,
        "lam_ne_pct": 2.5,
        "lam_pe_pct": 3.5,
    }
    state = summary_row_to_lifecycle_state(row)
    assert state.soh == 97.5
    assert state.resistance_ohm == 0.041
    assert state.lli_pct == 1.5


def test_build_episode_step_sample_contains_all_channels():
    sample = build_episode_step_sample(
        state=LifecycleState(100.0, 0.03, 298.15, 0.0),
        action=LifecycleAction(1.0, 0.8, 0.5, 0.05),
        next_state=LifecycleState(99.8, 0.031, 300.15, 4.0),
        constraints=ConstraintCosts(0.0, 0.0, 0.0, 0.01),
        risks=TransitionRisks(0.2, 0.05, 0.01),
        uncertainty=UncertaintyBundle(next_state_std={"soh": 0.2}, risk_std={"life_damage": 0.03}),
        labels={"rulrepeat_proxy": 19.8},
    )
    assert sample.labels["rulrepeat_proxy"] == 19.8
    assert sample.constraints.plating_violation == 0.01
