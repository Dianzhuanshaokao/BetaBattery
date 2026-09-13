import pytest

from lifecycle.contracts import (
    ConstraintCosts,
    LifecycleAction,
    LifecycleContext,
    LifecycleState,
    TransitionRisks,
    UncertaintyBundle,
    build_episode_step_sample,
    summary_row_to_lifecycle_state,
)


def test_lifecycle_context_round_trips_one_kelvin_value():
    context = LifecycleContext(283.15)

    assert context.to_array() == [283.15]
    assert LifecycleContext.from_array([283.15]) == context


@pytest.mark.parametrize("values", [[], [283.15, 298.15]])
def test_lifecycle_context_rejects_non_scalar_arrays(values):
    with pytest.raises(ValueError, match="exactly 1"):
        LifecycleContext.from_array(values)


@pytest.mark.parametrize("temperature_k", [0.0, -1.0, float("nan"), float("inf")])
def test_lifecycle_context_rejects_invalid_kelvin(temperature_k):
    with pytest.raises(ValueError, match="greater than 0 K"):
        LifecycleContext(temperature_k)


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
        action=LifecycleAction(1.0, 0.8, 0.5, 0.4),
        next_state=LifecycleState(99.8, 0.031, 300.15, 4.0),
        constraints=ConstraintCosts(0.0, 0.0, 0.0, 0.01),
        risks=TransitionRisks(0.2, 0.05, 0.01),
        uncertainty=UncertaintyBundle(next_state_std={"soh": 0.2}, risk_std={"life_damage": 0.03}),
        labels={"rulrepeat_proxy": 19.8},
    )
    assert sample.labels["rulrepeat_proxy"] == 19.8
    assert sample.constraints.plating_violation == 0.01


def test_lifecycle_state_and_action_serialization():
    state = LifecycleState(98.0, 0.035, 300.0, 50.0, lli_pct=2.0)
    d = state.to_dict()
    assert d["soh"] == 98.0
    assert d["lli_pct"] == 2.0
    reconstructed = LifecycleState.from_dict(d)
    assert reconstructed.soh == state.soh
    assert reconstructed.resistance_ohm == state.resistance_ohm

    action = LifecycleAction(1.2, 0.9, 0.6, 0.4)
    arr = action.to_array()
    assert arr == [1.2, 0.9, 0.6, 0.4]
    action_reconstructed = LifecycleAction.from_array(arr)
    assert action_reconstructed == action

    with pytest.raises(ValueError, match="exactly 4"):
        LifecycleAction.from_array([1.5, 1.0, 0.5])


def test_privileged_observations_contract():
    from lifecycle.contracts import PrivilegedObservations

    priv = PrivilegedObservations(
        eta_plating=-0.02,
        delta_l_sei=1.5e-7,
        cs_surf_ne=25000.0,
        cs_surf_pe=12000.0,
        delta_phi_e=0.035,
        delta_temp_core_surf=0.8,
    )
    arr = priv.to_array()
    assert len(arr) == 6
    assert arr[0] == -0.02
    assert arr[5] == 0.8

    d = priv.to_dict()
    assert d["cs_surf_ne"] == 25000.0
    from_d = PrivilegedObservations.from_dict(d)
    assert from_d == priv

    from_arr = PrivilegedObservations.from_array(arr)
    assert from_arr == priv
