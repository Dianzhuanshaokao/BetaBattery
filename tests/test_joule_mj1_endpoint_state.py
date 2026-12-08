from __future__ import annotations

import numpy as np
import pytest

from cccv_simulation.twin_observation import (
    AssimilationHorizon, AssimilationMode, ObservationSource, QVObsRecord,
    TwinActionPlan, TwinBeliefState, TwinObservationHistory,
    assimilate_observation, build_transition_context,
    validate_real_observation_window,
)
from identification_7d.cccv_interval_model import (
    compute_cccv_7dc_start_features_from_history,
    compute_cccv_7de_online_features_from_history,
    compute_cccv_7de_rpt100_features_from_history,
    extract_cccv_7dc_start_features, extract_cccv_7de_online_features,
    extract_cccv_7de_rpt100_features,
)

from cccv_simulation.endpoint_state import (
    EndpointStateMappingRequest,
    EndpointStateMappingResult,
    EndpointStateMappingUnavailable,
    NativeEndpointContext,
    apply_endpoint_state_mapping,
    project_particle_fields,
)


PARAMETER_NAMES = tuple(f"coordinate_{index}" for index in range(11))


class FakeEngine:
    """State carrier fixture only; it does not model a battery."""

    def __init__(self):
        self._prepared = True
        self._state = object()
        self.boundary = object()
        self.mechanical_lam_increment_mol = 2.5e-7
        self._pending_handoff = object()
        self._zero_anchor_discharge_capacity_ah = 2.1
        self._model_time_s = 12345.0
        self.log10_7d_parameters = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
        self.parameter_values = {"Initial SEI thickness [m]": 4.8e-9}
        self.input_source = {
            "cell_id": 1,
            "rpt_cycle": 100,
            "eleven_d_draw_index": 0,
            "seven_d_role": "posterior_validation_draw",
        }
        self._state_provenance = {
            "cell_id": 1,
            "rpt_cycle": 100,
            "phase": "rpt100_full_discharge_terminal",
            "completed_event": "rpt100_0p1c_discharge_complete",
            "state_kind": "pybamm_solution",
            "source": "fixture source metadata",
        }


def make_request(context=None, *, qv=None):
    context = NativeEndpointContext.from_engine(FakeEngine()) if context is None else context
    qv = np.zeros((100, 2), dtype=np.float32) if qv is None else qv
    return EndpointStateMappingRequest(
        native_context=context,
        observation_qv=qv,
        sampling_parameter_names=PARAMETER_NAMES,
        sampling_coordinates_11d=tuple(float(i) for i in range(11)),
        physical_parameters_by_name={
            name: float(i + 1) for i, name in enumerate(PARAMETER_NAMES)
        },
    )


def test_context_retains_same_native_objects_and_engine_provenance():
    engine = FakeEngine()
    engine._zero_anchor_discharge_capacity_ah = 0.0
    engine.input_source["source_member"] = "declared/D_1.csv"
    engine.input_source["nested"] = {"declared": "before"}
    native_state = engine._state
    boundary = engine.boundary
    pending_handoff = engine._pending_handoff

    context = NativeEndpointContext.from_engine(engine)

    assert context.native_solution is native_state
    assert context.boundary is boundary
    assert context.pending_handoff is pending_handoff
    assert context.cell_id == 1
    assert context.rpt_cycle == 100
    assert context.source_phase == "rpt100_full_discharge_terminal"
    assert context.source_status == "pybamm_solution"
    assert context.source_member is None
    assert context.source_identity_verified is False
    assert context.measured_q0_event_verified is False
    assert context.mechanical_lam_increment_mol == 2.5e-7
    assert context.model_time_s == 12345.0
    assert context.soc_zero_anchor_discharge_capacity_ah == 0.0
    assert context.seven_d_log10_values == engine.log10_7d_parameters
    assert context.sei_reference_thickness_m == 4.8e-9
    engine.input_source["nested"]["declared"] = "after"
    assert context.source_input_metadata["nested"]["declared"] == "before"


def test_context_preserves_unverified_state_metadata_and_requires_phase():
    engine = FakeEngine()
    engine._prepared = False

    context = NativeEndpointContext.from_engine(engine)
    assert context.native_solution is engine._state
    assert context.source_identity_verified is False
    assert context.measured_q0_event_verified is False

    engine._state_provenance.pop("phase")
    with pytest.raises(ValueError, match="source phase"):
        NativeEndpointContext.from_engine(engine)

    engine._state_provenance["phase"] = "rpt100_full_discharge_terminal"
    engine._state_provenance.pop("rpt_cycle")
    with pytest.raises(ValueError, match="rpt_cycle"):
        NativeEndpointContext.from_engine(engine)


def test_request_carries_all_11_sampling_and_physical_values_separately():
    source_qv = np.arange(200, dtype=np.float32).reshape(100, 2)
    request = make_request(qv=source_qv)

    assert request.sampling_parameter_names == PARAMETER_NAMES
    assert request.sampling_coordinates_11d == tuple(float(i) for i in range(11))
    assert dict(request.physical_parameters_by_name) == {
        name: float(i + 1) for i, name in enumerate(PARAMETER_NAMES)
    }
    assert request.observation_qv.shape == (100, 2)
    assert request.observation_qv.dtype == np.float32
    assert request.observation_qv.flags.writeable is False
    assert request.observation_qv is not source_qv
    np.testing.assert_array_equal(request.observation_qv, source_qv)
    source_qv[0, 0] = -1.0
    assert request.observation_qv[0, 0] == np.float32(0.0)


@pytest.mark.parametrize(
    "names, coordinates, physical",
    [
        (PARAMETER_NAMES[:-1], tuple(range(10)), {name: 1.0 for name in PARAMETER_NAMES[:-1]}),
        (PARAMETER_NAMES, tuple(range(10)), {name: 1.0 for name in PARAMETER_NAMES}),
        (PARAMETER_NAMES, tuple(range(11)), {name: 1.0 for name in PARAMETER_NAMES[:-1]}),
    ],
)
def test_request_rejects_incomplete_11d_target(names, coordinates, physical):
    with pytest.raises(ValueError, match="eleven"):
        EndpointStateMappingRequest(
            native_context=NativeEndpointContext.from_engine(FakeEngine()),
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            sampling_parameter_names=names,
            sampling_coordinates_11d=coordinates,
            physical_parameters_by_name=physical,
        )


def test_missing_mapping_raises_instead_of_identity_or_thermal_fallback():
    request = make_request()

    with pytest.raises(EndpointStateMappingUnavailable, match="not implemented"):
        apply_endpoint_state_mapping(request)


def test_explicit_mapping_result_is_payload_not_a_solved_solution():
    request = make_request()
    result = EndpointStateMappingResult(
        request=request,
        mapping_name="component_fixture_only",
        mapped_initial_conditions={"opaque_state_payload": (1.0, 2.0)},
        inventories_before={"wet_particle_li": 1.0},
        inventories_after={"wet_particle_li": 1.2},
        external_correction_delta={"wet_particle_li": 0.2},
    )

    returned = apply_endpoint_state_mapping(request, mapper=lambda candidate: result)

    assert returned is result
    assert returned.request is request
    assert returned.state_transition_kind == "explicit_endpoint_state_mapping"
    assert returned.inventories_before == {"wet_particle_li": 1.0}
    assert returned.inventories_after == {"wet_particle_li": 1.2}
    assert returned.external_correction_delta == {"wet_particle_li": 0.2}
    assert not hasattr(returned, "solution")


def test_mapping_result_for_another_request_is_rejected():
    request = make_request()
    other_request = make_request()
    wrong_result = EndpointStateMappingResult(
        request=other_request,
        mapping_name="component_fixture_only",
        mapped_initial_conditions={"opaque_state_payload": (1.0,)},
    )

    with pytest.raises(ValueError, match="same mapping request"):
        apply_endpoint_state_mapping(request, mapper=lambda candidate: wrong_result)


def test_particle_projection_preserves_eps_ratio_and_concentration_gradient():
    eps_native = np.asarray([0.3, 0.5, 0.7], dtype=np.float64)
    c_native = np.asarray(
        [[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]],
        dtype=np.float64,
    )
    axial_weights = np.asarray([1.0, 2.0, 1.0])
    radial_weights = np.asarray([0.25, 0.75])
    eps_mean = float(np.average(eps_native, weights=axial_weights))

    result = project_particle_fields(
        eps_native,
        c_native,
        axial_volume_weights=axial_weights,
        radial_volume_weights=radial_weights,
        eps_s_target=0.6,
        theta_target=0.35,
        c_s_max_mol_m3=1000.0,
        eps_s_upper=0.9,
        geometric_area_m2=0.076,
        accessible_fraction=0.7,
        electrode_thickness_m=85e-6,
        particle_radius_m=7.5e-6,
    )

    np.testing.assert_allclose(
        result.eps_s_after / result.eps_s_before,
        np.full(3, 0.6 / eps_mean),
    )
    np.testing.assert_allclose(
        result.c_s_after_mol_m3 - result.c_s_before_mol_m3,
        np.full((3, 2), result.c_offset_mol_m3),
    )
    assert result.eps_s_target_volume_mean == pytest.approx(0.6)
    assert result.c_s_native_mean_under_target_eps_mol_m3 + result.c_offset_mol_m3 == pytest.approx(
        350.0
    )
    assert result.particle_lithium_after_mol - result.particle_lithium_before_mol == pytest.approx(
        result.delta_particle_lithium_mol
    )
    assert result.particle_radius_m == 7.5e-6
    assert result.c_s_after_mol_m3.flags.writeable is False
    assert result.state_transition_kind == "particle_field_projection_payload_only"


@pytest.mark.parametrize(
    "eps_native, c_native, eps_target, theta_target, eps_upper",
    [
        ([0.2, 0.8], [[100.0], [200.0]], 0.8, 0.3, 1.0),
        ([0.4, 0.6], [[0.0, 1000.0], [0.0, 1000.0]], 0.5, 1.0, 0.8),
    ],
)
def test_particle_projection_rejects_bounds_without_clipping(
    eps_native, c_native, eps_target, theta_target, eps_upper
):
    with pytest.raises(ValueError, match="outside|exceeds"):
        project_particle_fields(
            np.asarray(eps_native, dtype=np.float64),
            np.asarray(c_native, dtype=np.float64),
            axial_volume_weights=np.ones(len(eps_native)),
            radial_volume_weights=np.ones(np.asarray(c_native).shape[1]),
            eps_s_target=eps_target,
            theta_target=theta_target,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=eps_upper,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


def _real_cell14_history(as_of_cycle, qv_cycles, retention_through):
    import os
    from pathlib import Path
    from cccv_simulation.twin_observation import load_joule_observation_history
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    return load_joule_observation_history(cell_id=14, as_of_cycle=as_of_cycle,
        data_dir=data_dir, include_qv_cycles=qv_cycles, include_retention_through=retention_through)


def _identified_history(as_of_cycle, *, protocols, action_by_cycle, qv=None, retention=None,
                        cell_id=14, trajectory_id="joule:14"):
    retention = {} if retention is None else retention
    return TwinObservationHistory(
        tuple(protocols), {} if qv is None else qv, retention,
        {cycle: ObservationSource.REAL.value for cycle in retention},
        frozenset(), as_of_cycle, executed_action_by_cycle=action_by_cycle,
        cell_id=cell_id, trajectory_id=trajectory_id,
    )


def test_joule_observation_adapter_sets_identity_and_slice_preserves_it():
    history = _real_cell14_history(220, (100, 200), 220)

    assert history.cell_id == 14
    assert history.trajectory_id == "joule:14"
    sliced = history.causal_slice(210)
    assert sliced.cell_id == 14
    assert sliced.trajectory_id == "joule:14"
    assert sliced.as_of_cycle == 210


def test_qv_record_rejects_nonfinite_unmasked_data_and_inconsistent_masks():
    curve = np.ones((100, 2), dtype=np.float64)
    curve[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        QVObsRecord(curve, 3.0, 100)
    with pytest.raises(ValueError, match="mask.*shape|shape.*mask"):
        QVObsRecord(np.ones((100, 2)), 3.0, 100, missing_mask=np.zeros(100, dtype=bool))
    with pytest.raises(ValueError, match="cannot carry|unavailable"):
        QVObsRecord(np.ones((100, 2)), None, 100, available=False)


def test_qv_masked_curve_is_rejected_at_feature_boundary():
    history = _real_cell14_history(200, (100, 200), 200)
    record = history.qv_observations[200]
    mask = np.zeros((100, 2), dtype=bool)
    mask[5, 1] = True
    masked = QVObsRecord(record.qv, record.endpoint_capacity_ah, 200,
        missing_mask=mask, cell_id=14, trajectory_id="joule:14")
    qv = dict(history.qv_observations)
    qv[200] = masked
    history = TwinObservationHistory(history.executed_protocol_history, qv,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles,
        history.as_of_cycle, executed_action_by_cycle=history.executed_action_by_cycle,
        cell_id=14, trajectory_id="joule:14")

    with pytest.raises(ValueError, match="masked|missing channels"):
        compute_cccv_7dc_start_features_from_history(
            history, start_rpt_cycle=200, proposed_protocol_code="D")


def test_observation_history_rejects_identity_stage_and_cycle_action_conflicts():
    record = QVObsRecord(np.ones((100, 2)), 3.0, 100, cell_id=15, trajectory_id="joule:15")
    with pytest.raises(ValueError, match="identity"):
        TwinObservationHistory((), {100: record}, {}, {}, frozenset(), 100,
            cell_id=14, trajectory_id="joule:14")
    with pytest.raises(ValueError, match="completed.*stage|stage.*completed"):
        _identified_history(199, protocols=("M", "D"), action_by_cycle={})
    with pytest.raises(ValueError, match="disagree|conflict|protocol"):
        _identified_history(100, protocols=("M",), action_by_cycle={1: "D"})


def test_real_observation_window_validates_identity_action_and_causal_cut():
    qv = {cycle: QVObsRecord(np.ones((100, 2)), 3.0, cycle,
        cell_id=14, trajectory_id="joule:14") for cycle in (200, 300)}
    actions = {cycle: ("M" if cycle <= 100 else "D" if cycle <= 200 else "H")
        for cycle in range(1, 301)}
    retention = {cycle: 3.0 - cycle / 10000 for cycle in range(1, 301)}
    history = _identified_history(300, protocols=("M", "D", "H"),
        action_by_cycle=actions, qv=qv, retention=retention)

    clipped = validate_real_observation_window(history,
        cell_id=14, trajectory_id="joule:14", counterfactual=False,
        start_cycle=200, end_cycle=220, proposed_action="H", executed_history=history)
    assert clipped.as_of_cycle == 220
    assert clipped.cell_id == 14 and clipped.trajectory_id == "joule:14"
    assert clipped.executed_protocol_history == ("M", "D")
    assert max(clipped.retention_1c_ah) == 220
    assert 300 not in clipped.qv_observations

    rpt = validate_real_observation_window(history,
        cell_id=14, trajectory_id="joule:14", counterfactual=False,
        start_cycle=200, end_cycle=300, proposed_action="H", executed_history=history)
    assert 300 in rpt.qv_observations

    with pytest.raises(ValueError, match="cell"):
        validate_real_observation_window(history,
            cell_id=15, trajectory_id="joule:14", counterfactual=False,
            start_cycle=200, end_cycle=220, proposed_action="H", executed_history=history)
    with pytest.raises(ValueError, match="trajectory"):
        validate_real_observation_window(history,
            cell_id=14, trajectory_id="other:14", counterfactual=False,
            start_cycle=200, end_cycle=220, proposed_action="H", executed_history=history)
    with pytest.raises(ValueError, match="counterfactual"):
        validate_real_observation_window(history,
            cell_id=14, trajectory_id="joule:14", counterfactual=True,
            start_cycle=200, end_cycle=220, proposed_action="H", executed_history=history)
    with pytest.raises(ValueError, match="action"):
        validate_real_observation_window(history,
            cell_id=14, trajectory_id="joule:14", counterfactual=False,
            start_cycle=200, end_cycle=220, proposed_action="D", executed_history=history)


def test_real_observation_window_rejects_mismatched_executed_prefix():
    qv = {200: QVObsRecord(np.ones((100, 2)), 3.0, 200,
        cell_id=14, trajectory_id="joule:14")}
    history = _identified_history(200, protocols=("M", "D"),
        action_by_cycle={cycle: ("M" if cycle <= 100 else "D") for cycle in range(1, 201)},
        qv=qv, retention={cycle: 3.0 for cycle in range(1, 201)})
    other_path = _identified_history(200, protocols=("D", "D"),
        action_by_cycle={cycle: "D" for cycle in range(1, 201)}, qv=qv,
        retention={cycle: 3.0 for cycle in range(1, 201)})

    with pytest.raises(ValueError, match="prefix|path"):
        validate_real_observation_window(history,
            cell_id=14, trajectory_id="joule:14", counterfactual=False,
            start_cycle=100, end_cycle=200, proposed_action="D", executed_history=other_path)


def test_real_assimilation_requires_identity_and_the_actual_executed_path():
    matching = _identified_history(100, protocols=("M",),
        action_by_cycle={cycle: "M" for cycle in range(1, 101)},
        qv={100: QVObsRecord(np.ones((100, 2)), 3.0, 100,
            cell_id=14, trajectory_id="joule:14")},
        retention={cycle: 3.0 for cycle in range(1, 101)})
    state = TwinBeliefState(None, None, 100, None, observation_history=matching,
        cell_id=14, trajectory_id="joule:14")
    updated_state = TwinBeliefState(None, None, 100, None, observation_history=matching,
        cell_id=14, trajectory_id="joule:14", eleven_d_coordinates=tuple(range(11)),
        parameter_support={"validated_by": "fixture"})

    updated = assimilate_observation(state, matching, executed_history=matching,
        validated_state_update=updated_state)
    assert updated.eleven_d_coordinates == tuple(float(i) for i in range(11))
    assert updated.parameter_support["validated_by"] == "fixture"

    wrong_cell = _identified_history(100, protocols=("M",),
        action_by_cycle={cycle: "M" for cycle in range(1, 101)},
        qv={100: QVObsRecord(np.ones((100, 2)), 3.0, 100,
            cell_id=15, trajectory_id="joule:15")},
        retention={cycle: 3.0 for cycle in range(1, 101)}, cell_id=15, trajectory_id="joule:15")
    with pytest.raises(ValueError, match="cell"):
        assimilate_observation(state, wrong_cell, executed_history=wrong_cell)

    other_path = _identified_history(100, protocols=("D",),
        action_by_cycle={cycle: "D" for cycle in range(1, 101)},
        qv=matching.qv_observations, retention=matching.retention_1c_ah)
    with pytest.raises(ValueError, match="prefix|path"):
        assimilate_observation(state, matching, executed_history=other_path)

    counterfactual_state = TwinBeliefState(None, None, 100, None,
        cell_id=14, trajectory_id="joule:14", counterfactual=True)
    with pytest.raises(ValueError, match="counterfactual"):
        assimilate_observation(counterfactual_state, matching, executed_history=matching)


def test_belief_allows_surrogate_time_and_checks_verifiable_native_cycle_time():
    from types import SimpleNamespace

    surrogate = TwinBeliefState(None, None, 0, None, cell_id=14, trajectory_id="joule:14")
    assert surrogate.model_time_s is None
    native = SimpleNamespace(last_accepted_cycle=100, model_time_s=12.5, cell_id=14)
    TwinBeliefState(native, None, 100, 12.5, cell_id=14, trajectory_id="joule:14")
    with pytest.raises(ValueError, match="current_cycle"):
        TwinBeliefState(native, None, 99, 12.5, cell_id=14, trajectory_id="joule:14")
    with pytest.raises(ValueError, match="model_time_s"):
        TwinBeliefState(native, None, 100, 12.4, cell_id=14, trajectory_id="joule:14")
    with pytest.raises(ValueError, match="model_time_s"):
        TwinBeliefState(native, None, 100, None, cell_id=14, trajectory_id="joule:14")


def test_online_features_change_when_valid_real_k_window_changes():
    history = _real_cell14_history(220, (100, 200), 220)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_through_cycle
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _, _ = _load_retention_through_cycle(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, max_cycle=220)
    history = TwinObservationHistory(tuple(protocols[:2]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, 220,
        executed_action_by_cycle=history.executed_action_by_cycle,
        cell_id=14, trajectory_id="joule:14")
    baseline = compute_cccv_7de_online_features_from_history(history,
        start_rpt_cycle=200, proposed_protocol_code=protocols[2], horizon_k=20)
    changed_retention = dict(history.retention_1c_ah)
    for cycle in range(201, 221):
        changed_retention[cycle] += 0.005
    changed = TwinObservationHistory(history.executed_protocol_history, history.qv_observations,
        changed_retention, history.retention_1c_source, history.missing_cycles, 220,
        executed_action_by_cycle=history.executed_action_by_cycle,
        cell_id=14, trajectory_id="joule:14")
    altered = compute_cccv_7de_online_features_from_history(changed,
        start_rpt_cycle=200, proposed_protocol_code=protocols[2], horizon_k=20)

    assert altered != baseline


@pytest.mark.parametrize("start", [200, 300])
def test_explicit_history_7dc_matches_legacy_adapter(start):
    history = _real_cell14_history(start, (start - 100, start), start)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_prefix
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _ = _load_retention_prefix(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, start_rpt_cycle=start)
    history = TwinObservationHistory(tuple(protocols[:start // 100]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, start)
    expected = extract_cccv_7dc_start_features(cell_id=14, start_rpt_cycle=start, data_dir=data_dir)
    actual = compute_cccv_7dc_start_features_from_history(history,
        start_rpt_cycle=start, proposed_protocol_code=protocols[start // 100])
    assert tuple(actual) == tuple(expected)
    assert actual == expected


@pytest.mark.parametrize("horizon", [20, 50])
def test_explicit_history_online_features_match_legacy_adapter(horizon):
    start = 200
    history = _real_cell14_history(start + horizon, (100, 200), start + horizon)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_through_cycle
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _, _ = _load_retention_through_cycle(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, max_cycle=start + horizon)
    history = TwinObservationHistory(tuple(protocols[:2]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, start + horizon,
        executed_action_by_cycle=history.executed_action_by_cycle)
    expected = extract_cccv_7de_online_features(cell_id=14, start_rpt_cycle=start, horizon_k=horizon, data_dir=data_dir)
    actual = compute_cccv_7de_online_features_from_history(history, start_rpt_cycle=start,
        proposed_protocol_code=protocols[2], horizon_k=horizon)
    assert tuple(actual) == tuple(expected)
    assert actual == expected
    # Cross-action K-window real retention must fail closed when proposed action differs from executed action.
    other_action = "H" if protocols[2] != "H" else "M"
    with pytest.raises(ValueError, match="counterfactual action"):
        compute_cccv_7de_online_features_from_history(history, start_rpt_cycle=start,
            proposed_protocol_code=other_action, horizon_k=horizon)


def test_rpt100_history_matches_adapter_and_uses_explicit_action():
    history = _real_cell14_history(100, (100,), 100)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_through_cycle
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _, _ = _load_retention_through_cycle(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, max_cycle=100)
    history = TwinObservationHistory(tuple(protocols[:1]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, 100)
    assert compute_cccv_7de_rpt100_features_from_history(history,
        proposed_protocol_code=protocols[1]) == extract_cccv_7de_rpt100_features(cell_id=14, data_dir=data_dir)


def test_causal_history_rejects_future_and_simulated_real_assimilation():
    rec = QVObsRecord(np.ones((100, 2)), 3.0, 100, ObservationSource.SIMULATED)
    with pytest.raises(ValueError, match="future"):
        TwinObservationHistory((), {200: QVObsRecord(np.ones((100, 2)), 3.0, 200)}, {}, {}, frozenset(), 100)
    history = TwinObservationHistory((), {100: rec}, {}, {}, frozenset(), 100)
    state = TwinBeliefState(None, None, 100, 12.0, observation_history=history)
    with pytest.raises(ValueError, match="simulated"):
        assimilate_observation(state, history, horizon=AssimilationHorizon(0, 100), executed_history=history)


def test_future_history_changes_are_removed_by_causal_slice():
    from dataclasses import replace
    base = _real_cell14_history(300, (100, 200, 300), 300)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_through_cycle
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _, _ = _load_retention_through_cycle(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, max_cycle=300)
    baseline = TwinObservationHistory(tuple(protocols[:3]), base.qv_observations,
        base.retention_1c_ah, base.retention_1c_source, base.missing_cycles, 300,
        executed_action_by_cycle=base.executed_action_by_cycle,
        cell_id=14, trajectory_id="joule:14")
    altered_qv = np.array(baseline.qv_observations[300].qv, copy=True)
    altered_qv[:, 1] += 0.1
    qv = dict(baseline.qv_observations)
    qv[300] = QVObsRecord(altered_qv, 3.0, 300)
    retention = dict(baseline.retention_1c_ah)
    retention.update({cycle: value + 0.2 for cycle, value in retention.items() if cycle > 200})
    altered_actions = dict(baseline.executed_action_by_cycle)
    altered_actions.update({cycle: "H" for cycle in range(201, 301)})
    altered = TwinObservationHistory((protocols[0], protocols[1], "H"), qv, retention,
        baseline.retention_1c_source, baseline.missing_cycles, 300,
        executed_action_by_cycle=altered_actions,
        cell_id=14, trajectory_id="joule:14")
    current_a = baseline.causal_slice(200)
    current_b = altered.causal_slice(200)
    assert compute_cccv_7dc_start_features_from_history(current_a,
        start_rpt_cycle=200, proposed_protocol_code="D") == compute_cccv_7dc_start_features_from_history(
            current_b, start_rpt_cycle=200, proposed_protocol_code="D")
    state = TwinBeliefState(None, None, 200, 12.0, cell_id=14, trajectory_id="joule:14")
    bounded = assimilate_observation(state, altered, horizon=AssimilationHorizon(0, 200),
        executed_history=altered)
    assert bounded.observation_history.executed_protocol_history == tuple(protocols[:2])
    assert 300 not in bounded.observation_history.qv_observations
    with pytest.raises(ValueError, match="future"):
        assimilate_observation(state, altered, executed_history=baseline)


def test_counterfactual_protocol_is_explicit_and_simulated_features_fail_closed():
    history = _real_cell14_history(201, (100, 200), 201)
    from pathlib import Path
    import os
    from identification_7d.cccv_interval_model import _load_retention_prefix
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
    protocols, _ = _load_retention_prefix(data_dir / "LG_MJ1/raw/retention/Retention.csv",
        cell_id=14, start_rpt_cycle=200)
    history = TwinObservationHistory(tuple(protocols[:2]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, 201)
    mild = compute_cccv_7dc_start_features_from_history(history,
        start_rpt_cycle=200, proposed_protocol_code="M")
    harsh = compute_cccv_7dc_start_features_from_history(history,
        start_rpt_cycle=200, proposed_protocol_code="H")
    assert mild["is_protocol_H"] == 0.0 and harsh["is_protocol_H"] == 1.0
    simulated_qv = dict(history.qv_observations)
    record = simulated_qv[200]
    simulated_qv[200] = QVObsRecord(record.qv, record.endpoint_capacity_ah, 200,
        ObservationSource.SIMULATED)
    retention_sources = dict(history.retention_1c_source)
    retention_sources[200] = ObservationSource.SIMULATED.value
    simulated = TwinObservationHistory(history.executed_protocol_history, simulated_qv,
        history.retention_1c_ah, retention_sources, history.missing_cycles, 201)
    with pytest.raises(ValueError, match="not a real"):
        compute_cccv_7de_online_features_from_history(simulated,
            start_rpt_cycle=200, proposed_protocol_code="D", horizon_k=1)


def test_assimilation_keeps_physical_and_estimation_ledger_separate():
    history = TwinObservationHistory((), {}, {}, {}, frozenset(), 0,
        cell_id=14, trajectory_id="joule:14")
    update = TwinObservationHistory((), {}, {}, {}, frozenset(), 0,
        cell_id=14, trajectory_id="joule:14")
    state = TwinBeliefState("physical", "checkpoint", 0, 123.0, observation_history=history,
        cell_id=14, trajectory_id="joule:14")
    updated = assimilate_observation(state, update,
        executed_history=update,
        assimilation_11d_lithium_delta_mol=1e-8,
        assimilation_11d_capacity_delta_ah=0.002, m1_e0_ah=3.4)
    assert state.observation_history is history
    assert updated.ledger.physical_evolution_lithium_delta_mol == 0.0
    assert updated.ledger.assimilation_11d_lithium_delta_mol == 1e-8
    assert updated.ledger.assimilation_11d_capacity_delta_ah == 0.002
    transition = build_transition_context(updated, TwinActionPlan(proposed_protocol_code="D"))
    assert transition.assimilation_mode is AssimilationMode.AUTONOMOUS_OPEN_LOOP
    assert transition.transition_context["proposed_protocol_code"] == "D"


def test_particle_projection_requires_one_dimensional_radial_weights():
    with pytest.raises(ValueError, match="one-dimensional"):
        project_particle_fields(
            np.asarray([0.4, 0.6]),
            np.asarray([[100.0, 200.0], [300.0, 400.0]]),
            axial_volume_weights=np.ones(2),
            radial_volume_weights=np.ones((1, 2)),
            eps_s_target=0.5,
            theta_target=0.3,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=0.8,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


def test_particle_projection_rejects_active_material_upper_bound_above_one():
    with pytest.raises(ValueError, match="eps_s_upper"):
        project_particle_fields(
            np.asarray([0.4, 0.6]),
            np.asarray([[100.0, 200.0], [300.0, 400.0]]),
            axial_volume_weights=np.ones(2),
            radial_volume_weights=np.ones(2),
            eps_s_target=0.5,
            theta_target=0.3,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=1.01,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


from pathlib import Path
from types import SimpleNamespace
import json

from cccv_simulation.endpoint_state import (
    EndpointCheckpoint,
    load_endpoint_checkpoint,
    save_endpoint_checkpoint,
)


def _checkpoint_payload(tmp_path: Path):
    return {
        "cell_id": 1,
        "rpt_cycle": 200,
        "batch": {"batch_index": 18, "kind": "full_charge", "mode_c_rate": 0.1},
        "solution": SimpleNamespace(marker="native-state"),
        "boundary": SimpleNamespace(marker="boundary"),
        "handoff": SimpleNamespace(marker="handoff"),
        "mechanical_lam_increment_mol": 3.5e-7,
        "model_time_s": 1234.5,
        "seven_d_log10_values": (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        "sei_reference_thickness_m": 4.867e-9,
        "provenance": {
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "pybamm_solution",
        },
    }


def test_endpoint_checkpoint_round_trips_native_objects_and_metadata(tmp_path):
    path = save_endpoint_checkpoint(tmp_path / "endpoint", _checkpoint_payload(tmp_path))

    checkpoint = load_endpoint_checkpoint(path)

    assert isinstance(checkpoint, EndpointCheckpoint)
    assert checkpoint.native_solution.marker == "native-state"
    assert checkpoint.boundary.marker == "boundary"
    assert checkpoint.pending_handoff.marker == "handoff"
    assert checkpoint.mechanical_lam_increment_mol == pytest.approx(3.5e-7)
    assert checkpoint.model_time_s == pytest.approx(1234.5)
    assert checkpoint.seven_d_log10_values == (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
    assert checkpoint.sei_reference_thickness_m == pytest.approx(4.867e-9)
    assert checkpoint.provenance["completed_event"] == "rpt200_full_charge_after_soc_pulses"
    metadata = json.loads((path.parent / "endpoint_checkpoint.json").read_text())
    assert metadata["rpt_cycle"] == 200
    assert metadata["batch"]["kind"] == "full_charge"
    assert "sha256" not in json.dumps(metadata).lower()


def test_endpoint_checkpoint_refuses_to_overwrite(tmp_path):
    directory = tmp_path / "endpoint"
    save_endpoint_checkpoint(directory, _checkpoint_payload(tmp_path))
    with pytest.raises(FileExistsError):
        save_endpoint_checkpoint(directory, _checkpoint_payload(tmp_path))


def test_context_accepts_missing_soc_anchor_for_pre_discharge_checkpoint(tmp_path):
    path = save_endpoint_checkpoint(tmp_path / "endpoint", _checkpoint_payload(tmp_path))
    checkpoint = load_endpoint_checkpoint(path)

    context = NativeEndpointContext.from_rpt_checkpoint(
        checkpoint,
        source_input_metadata={"source_member": "declared/DM_1.csv"},
    )

    assert context.cell_id == 1
    assert context.rpt_cycle == 200
    assert context.source_phase == "rpt200_full_charge_after_soc_pulses"
    assert context.source_status == "pybamm_solution"
    assert context.soc_zero_anchor_discharge_capacity_ah is None
    assert context.model_time_s == pytest.approx(1234.5)
    assert context.seven_d_log10_values == (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
    assert context.sei_reference_thickness_m == pytest.approx(4.867e-9)
    assert context.native_solution is checkpoint.native_solution
    assert context.boundary is checkpoint.boundary
    assert context.pending_handoff is checkpoint.pending_handoff


def test_from_engine_still_requires_a_finite_soc_anchor():
    engine = FakeEngine()
    engine._zero_anchor_discharge_capacity_ah = None
    with pytest.raises(ValueError, match="soc_zero_anchor"):
        NativeEndpointContext.from_engine(engine)


def test_autonomous_open_loop_rollout_allows_current_cycle_ahead_of_last_real_observation():
    history = TwinObservationHistory(
        ("D", "M"),
        {},
        {200: 3.10},
        {200: ObservationSource.REAL.value},
        frozenset(),
        200,
    )
    rolled_state = TwinBeliefState("physical", "checkpoint", 300, 500.0, observation_history=history)
    transition = build_transition_context(
        rolled_state,
        TwinActionPlan(proposed_action_sequence=("H", "M")),
        assimilation_mode=AssimilationMode.AUTONOMOUS_OPEN_LOOP,
    )
    assert transition.transition_context["current_cycle"] == 300
    assert transition.transition_context["proposed_protocol_code"] == "H"
    assert transition.transition_context["observation_history"].as_of_cycle == 200
    assert transition.horizon.k == 0
    assert transition.horizon.max_observed_cycle == 200


def test_assimilate_observation_rejects_simulated_retention_and_invalid_action_codes():
    sim_ret = TwinObservationHistory(
        ("D",), {}, {100: 3.2}, {100: ObservationSource.SIMULATED.value}, frozenset(), 100
    )
    state = TwinBeliefState(None, None, 100, 10.0, observation_history=sim_ret)
    with pytest.raises(ValueError, match="1C retention"):
        assimilate_observation(state, sim_ret, executed_history=sim_ret)
    with pytest.raises(ValueError, match="single-character"):
        TwinActionPlan(proposed_action_sequence=("",))
    with pytest.raises(ValueError, match="single-character"):
        TwinActionPlan(proposed_action_sequence=("MD",))
