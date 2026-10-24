"""Synthetic contracts for partial cell-1 7D prediction comparisons.

These tests use only fixed axis fixtures and recorded-result-shaped mappings;
they do not read real observations or run a DFN.
"""

from copy import deepcopy

import numpy as np
import pytest

from degradation import joule_mj1_7d_comparison as comparison


CHANNELS = (
    "cycling_discharge_capacity_ah",
    "rpt_discharge_capacity_ah",
    "pulse_resistance_ohm",
)


@pytest.mark.parametrize("flag", [None, 0, "false"])
def test_partial_comparison_requires_an_explicit_boolean(flag):
    observed = _observed()
    predicted = _build(observed)
    with pytest.raises(ValueError, match="boolean"):
        comparison.compare_cell_1_7d_candidate_prediction(observed, predicted, require_complete=flag)


def test_conditioning_anchor_does_not_count_as_future_capacity_validation():
    observed = _observed()
    predicted = _build(observed, cycling=[_cycle_result(101)], rpt=[_rpt_result(100)])
    result = comparison.compare_cell_1_7d_candidate_prediction(observed, predicted, require_complete=False)
    assert result["rpt100_is_conditioning_anchor"]
    assert result["compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert result["future_compared_point_counts"]["rpt_discharge_capacity_ah"] == 0
    assert result["future_compared_point_counts"]["cycling_discharge_capacity_ah"] == 1


@pytest.mark.parametrize(("cycle", "batch_index"), [(100, 0), (200, 18)])
def test_protocol_batch_capacity_accepts_registered_cycle_and_mode(cycle, batch_index):
    observed = _observed()
    record = _rpt_protocol_batch_result(cycle)
    assert record["batch"]["batch_index"] == batch_index

    prediction = _build(observed, rpt=[record])

    index = int(np.flatnonzero(observed["rpt_cycles"] == cycle)[0])
    assert prediction["prediction_available"]["rpt_discharge_capacity_ah"][index]
    assert prediction["rpt_discharge_capacity_ah"][index] == pytest.approx(0.3)


def test_protocol_batch_capacity_rejects_batch_cycle_mismatch():
    observed = _observed()
    record = _rpt_protocol_batch_result(200)
    record["batch"]["rpt_cycle"] = 300

    with pytest.raises(ValueError, match="cycle"):
        _build(observed, rpt=[record])


def _observed():
    cycles = np.arange(101, 501, dtype=np.int64)
    rpt_cycles = np.asarray([100, 200, 300, 400, 500], dtype=np.int64)
    pulse_cycles = np.asarray([100, 200, 300, 400], dtype=np.int64)
    modes = np.asarray([0.1, 0.5], dtype=np.float64)
    nominal_soc = np.arange(40.0, 80.1, 2.5)
    actual_soc = np.broadcast_to(nominal_soc, (4, 2, 17)).copy()
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "conditional_start_cycle": 100,
        "cycling_cycles": cycles,
        "cycling_discharge_capacity_ah": np.linspace(3.2, 3.0, cycles.size),
        "rpt_cycles": rpt_cycles,
        "rpt_discharge_capacity_ah": np.linspace(3.2, 3.0, rpt_cycles.size),
        "pulse_rpt_cycles": pulse_cycles,
        "pulse_preparation_charge_c_rate": modes,
        "pulse_nominal_soc_targets_pct": nominal_soc,
        "pulse_actual_soc_targets_pct": actual_soc,
        "pulse_resistance_ohm": np.full((4, 2, 17), 0.05),
        "available_channels": CHANNELS,
    }


def _steps(count, *, capacity_total=None, incomplete_at=None):
    if capacity_total is None:
        capacities = [0.1 * (i + 1) for i in range(count)]
    else:
        capacities = list(capacity_total)
    return [
        {
            "event_completed": i != incomplete_at,
            "discharge_capacity_change_ah": capacities[i],
        }
        for i in range(count)
    ]


def _cycle_result(cycle=101, *, capacity_total=None):
    steps = _steps(6, capacity_total=capacity_total)
    forward = {
        "status": "completed",
        "cell_id": 1,
        "cycle_number": cycle,
        "protocol_code": "M",
        "all_named_events_completed": True,
        "completed_event_count": 6,
        "step_results": steps,
    }
    return {
        "cycle_number": cycle,
        "accepted_for_continuation": True,
        "forward": forward,
        "dryout_observables": {"physical_state_valid": True},
        "boundary_update": {"accepted": True},
        "whole_cell_lithium_balance_residual_mol": 0.0,
    }


def _rpt_result(cycle=100, *, capacity_total=None):
    steps = _steps(2, capacity_total=capacity_total)
    forward = {
        "status": "completed",
        "cell_id": 1,
        "cycle_number": cycle,
        "phase": "rpt_discharge_conditioning",
        "protocol_code": "DMMMM",
        "all_named_events_completed": True,
        "completed_event_count": 2,
        "step_results": steps,
    }
    return {
        "cycle_number": cycle,
        "accepted_for_continuation": True,
        "forward": forward,
        "dryout_observables": {"physical_state_valid": True},
        "boundary_update": {"accepted": True},
    }


def _rpt_protocol_batch_result(cycle=200, *, capacity_total=None):
    batch_index = 0 if cycle == 100 else 18
    phases = [f"rpt{cycle}_0p1c_full_discharge_{step}" for step in ("cc", "cv")]
    reference_id = "cell_1_fresh_first_logged_voltage"
    batch = {
        "rpt_cycle": cycle,
        "batch_index": batch_index,
        "mode_c_rate": 0.1,
        "kind": "full_discharge",
        "reference_id": reference_id,
        "steps": [{"phase": phase} for phase in phases],
    }
    capacities = capacity_total or (0.1, 0.2)
    forward = {
        "status": "completed",
        "cell_id": 1,
        "cycle_number": cycle,
        "phase": "rpt_protocol_batch",
        "protocol_code": "DMMMM",
        "scope": "single_rpt_batch",
        "full_rpt_protocol_complete": False,
        "all_named_events_completed": True,
        "completed_event_count": 2,
        "batch": batch,
        "step_results": [
            {"phase": phase, "event_completed": True,
             "discharge_capacity_change_ah": capacity}
            for phase, capacity in zip(phases, capacities)
        ],
        "continuation_state_provenance": {
            "cell_id": 1,
            "rpt_cycle": cycle,
            "completed_event": f"rpt{cycle}_batch_complete",
            "protocol_code": "DMMMM",
            "state_kind": "pybamm_solution",
            "source": "synthetic accepted RPT batch",
            "batch_index": batch_index,
            "mode_c_rate": 0.1,
            "kind": "full_discharge",
            "reference_id": reference_id,
            "source_matched": False,
            "next_m_cycle": None,
        },
    }
    return {
        "cycle_number": cycle,
        "batch": batch,
        "accepted_for_continuation": True,
        "forward": forward,
        "dryout_observables": {"physical_state_valid": True},
        "boundary_update": {"accepted": True},
    }


def _pulse_record(observed, checkpoint=0, mode=0, soc_index=0, *, resistance=0.07):
    return {
        "cell_id": 1,
        "rpt_cycle": int(observed["pulse_rpt_cycles"][checkpoint]),
        "preparation_charge_c_rate": float(
            observed["pulse_preparation_charge_c_rate"][mode]
        ),
        "nominal_soc_target_pct": float(
            observed["pulse_nominal_soc_targets_pct"][soc_index]
        ),
        "actual_soc_target_pct": float(
            observed["pulse_actual_soc_targets_pct"][checkpoint, mode, soc_index]
        ),
        "soc_definition_id": "official_v1.0.4_SOC_Data",
        "official_dcir_extractor_cycle": True,
        "full_pulse_sequence_complete": True,
        "model_soc_target_matched": True,
        "model_dcir_candidate_available": True,
        "source_sample_time_alignment_verified": False,
        "cross_source_dcir_likelihood_qualified": False,
        "resistance_ohm": resistance,
    }


def _fresh_reference():
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.asarray([0.1, 0.5]),
        "reference_voltage_v": np.vstack((
            np.linspace(3.60, 4.00, 17),
            np.linspace(3.70, 4.10, 17),
        )),
        "reference_id": "cell_1_fresh_first_logged_voltage",
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_1.csv",
            "sha256": "a" * 64,
            "row_zero_based": 0,
            "columns_zero_based_by_mode": {
                "0.1C": list(range(1, 18)),
                "0.5C": list(range(18, 35)),
            },
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }


def _nominal_voltage_pulse_record(
    observed, reference, checkpoint=0, mode=0, soc_index=0,
    *, resistance=0.07, model_soc=55.0,
):
    return {
        "cell_id": 1,
        "rpt_cycle": int(observed["pulse_rpt_cycles"][checkpoint]),
        "preparation_charge_c_rate": float(
            observed["pulse_preparation_charge_c_rate"][mode]
        ),
        "nominal_soc_target_pct": float(
            observed["pulse_nominal_soc_targets_pct"][soc_index]
        ),
        "reference_id": reference["reference_id"],
        "source_reference_voltage_v": float(reference["reference_voltage_v"][mode, soc_index]),
        "source_actual_soc_target_pct": float(
            observed["pulse_actual_soc_targets_pct"][checkpoint, mode, soc_index]
        ),
        "model_charge_normalized_soc_pct": model_soc,
        "full_pulse_sequence_complete": True,
        "model_dcir_candidate_available": True,
        "source_matched": False,
        "source_sample_time_alignment_verified": False,
        "cross_source_dcir_likelihood_qualified": False,
        "resistance_ohm": resistance,
    }


def _all_pulse_records(observed):
    return [
        _pulse_record(observed, cycle, mode, soc_index)
        for cycle in range(4)
        for mode in range(2)
        for soc_index in range(17)
    ]


def _build(
    observed, *, cycling=(), rpt=(), pulses=(),
    alignment_basis="legacy_actual_soc", reference_voltages=None,
):
    kwargs = {
        "cycling_results": cycling,
        "rpt_results": rpt,
        "pulse_diagnostics": pulses,
    }
    if alignment_basis != "legacy_actual_soc":
        kwargs["alignment_basis"] = alignment_basis
    if reference_voltages is not None:
        kwargs["reference_voltages"] = reference_voltages
    return comparison.build_cell_1_7d_candidate_prediction(observed, **kwargs)


def _complete_prediction(observed):
    cycling = [_cycle_result(cycle) for cycle in observed["cycling_cycles"]]
    rpt = [_rpt_result(cycle) for cycle in observed["rpt_cycles"]]
    return _build(
        observed,
        cycling=cycling,
        rpt=rpt,
        pulses=_all_pulse_records(observed),
    )


def test_builder_preserves_conditional_source_axes_and_marks_only_run_points():
    observed = _observed()
    source_before = deepcopy(observed)
    prediction = _build(
        observed,
        cycling=[_cycle_result(101)],
        rpt=[_rpt_result(200)],
        pulses=[_pulse_record(observed)],
    )

    assert prediction["cell_id"] == 1
    assert prediction["protocol_code"] == "DMMMM"
    assert prediction["conditional_start_cycle"] == 100
    for name in (
        "cycling_cycles",
        "rpt_cycles",
        "pulse_rpt_cycles",
        "pulse_preparation_charge_c_rate",
        "pulse_nominal_soc_targets_pct",
        "pulse_actual_soc_targets_pct",
    ):
        np.testing.assert_array_equal(prediction[name], observed[name])

    cycling = np.asarray(prediction["cycling_discharge_capacity_ah"], dtype=object)
    rpt = np.asarray(prediction["rpt_discharge_capacity_ah"], dtype=object)
    pulse = np.asarray(prediction["pulse_diagnostics"], dtype=object)
    assert cycling.shape == (400,) and cycling[0] == pytest.approx(1.1)
    assert cycling[1:].tolist() == [None] * 399
    assert rpt.shape == (5,) and rpt[1] == pytest.approx(0.3)
    assert rpt[[0, 2, 3, 4]].tolist() == [None] * 4
    assert pulse.shape == (4, 2, 17)
    assert pulse[0, 0, 0]["resistance_ohm"] == pytest.approx(0.07)
    assert all(pulse[index] is None for index in np.ndindex(4, 2, 17) if index != (0, 0, 0))

    available = prediction["prediction_available"]
    assert set(available) == set(CHANNELS)
    assert all(np.asarray(available[name]).dtype == np.bool_ for name in CHANNELS)
    assert np.asarray(available["cycling_discharge_capacity_ah"]).shape == (400,)
    assert np.asarray(available["rpt_discharge_capacity_ah"]).shape == (5,)
    assert np.asarray(available["pulse_resistance_ohm"]).shape == (4, 2, 17)
    assert np.asarray(available["cycling_discharge_capacity_ah"]).tolist() == [True] + [False] * 399
    assert np.asarray(available["rpt_discharge_capacity_ah"]).tolist() == [False, True, False, False, False]
    pulse_mask = np.asarray(available["pulse_resistance_ohm"])
    assert pulse_mask[0, 0, 0] and pulse_mask.sum() == 1
    for name, original in source_before.items():
        if isinstance(original, np.ndarray):
            np.testing.assert_array_equal(observed[name], original)
        else:
            assert observed[name] == original


def test_default_comparison_rejects_partial_predictions_but_explicit_partial_compares_only_available_points():
    observed = _observed()
    prediction = _build(
        observed,
        cycling=[_cycle_result(101)],
        rpt=[_rpt_result(200)],
        pulses=[_pulse_record(observed)],
    )

    with pytest.raises(ValueError, match="complete|partial|prediction"):
        comparison.compare_cell_1_7d_candidate_prediction(observed, prediction)

    result = comparison.compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False,
    )
    assert result["comparison_is_partial"] is True
    assert result["compared_point_counts"] == {
        "cycling_discharge_capacity_ah": 1,
        "rpt_discharge_capacity_ah": 1,
        "pulse_resistance_ohm": 1,
    }
    assert result["prediction_available"]["cycling_discharge_capacity_ah"].dtype == np.bool_
    cycling_residual = np.asarray(
        result["signed_residuals_model_minus_source"]["cycling_discharge_capacity_ah"],
        dtype=object,
    )
    assert cycling_residual[0] == pytest.approx(1.1 - observed["cycling_discharge_capacity_ah"][0])
    assert cycling_residual[1:].tolist() == [None] * 399
    rpt_residual = np.asarray(
        result["signed_residuals_model_minus_source"]["rpt_discharge_capacity_ah"],
        dtype=object,
    )
    assert rpt_residual.tolist()[0] is None
    assert rpt_residual[1] == pytest.approx(0.3 - observed["rpt_discharge_capacity_ah"][1])
    assert rpt_residual.tolist()[2:] == [None] * 3
    pulse_residual = np.asarray(
        result["signed_residuals_model_minus_source"]["pulse_resistance_ohm"],
        dtype=object,
    )
    assert pulse_residual[0, 0, 0] == pytest.approx(0.02)
    assert sum(value is not None for value in pulse_residual.flat) == 1
    for name in (
        "cycling_cycles", "rpt_cycles", "pulse_rpt_cycles",
        "likelihood_defined", "parameter_truth_available", "verdict_emitted",
    ):
        assert name in result
    assert result["likelihood_defined"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False


def test_legacy_complete_prediction_without_mask_keeps_full_comparison_behavior():
    observed = _observed()
    predicted = {
        key: deepcopy(observed[key])
        for key in (
            "cell_id", "protocol_code", "conditional_start_cycle", "cycling_cycles",
            "rpt_cycles", "pulse_rpt_cycles", "pulse_preparation_charge_c_rate",
            "pulse_nominal_soc_targets_pct", "pulse_actual_soc_targets_pct",
        )
    }
    predicted["cycling_discharge_capacity_ah"] = observed["cycling_discharge_capacity_ah"] + 0.01
    predicted["rpt_discharge_capacity_ah"] = observed["rpt_discharge_capacity_ah"] - 0.02
    predicted["pulse_diagnostics"] = np.asarray(_all_pulse_records(observed), dtype=object).reshape(4, 2, 17)

    result = comparison.compare_cell_1_7d_candidate_prediction(observed, predicted)
    assert result["comparison_is_partial"] is False
    assert result["compared_point_counts"] == {
        "cycling_discharge_capacity_ah": 400,
        "rpt_discharge_capacity_ah": 5,
        "pulse_resistance_ohm": 136,
    }
    np.testing.assert_allclose(
        result["signed_residuals_model_minus_source"]["cycling_discharge_capacity_ah"],
        0.01,
    )
    np.testing.assert_allclose(
        result["signed_residuals_model_minus_source"]["rpt_discharge_capacity_ah"],
        -0.02,
    )
    assert np.all(result["prediction_available"]["pulse_resistance_ohm"])


def test_nominal_reference_voltage_basis_retains_source_soc_and_model_soc_response():
    observed = _observed()
    reference = _fresh_reference()
    model_soc = 53.25
    pulse = _nominal_voltage_pulse_record(
        observed, reference, checkpoint=2, mode=1, soc_index=4, model_soc=model_soc,
    )
    prediction = _build(
        observed,
        pulses=[pulse],
        alignment_basis="nominal_reference_voltage",
        reference_voltages=reference,
    )

    assert prediction["alignment_basis"] == "nominal_reference_voltage"
    assert prediction["reference_id"] == reference["reference_id"]
    np.testing.assert_array_equal(
        prediction["source_actual_soc_target_pct"], observed["pulse_actual_soc_targets_pct"],
    )
    assert prediction["model_charge_normalized_soc_pct"][2, 1, 4] == pytest.approx(model_soc)
    assert prediction["model_charge_normalized_soc_pct"][0, 0, 0] is None
    assert prediction["source_reference_voltage_v"][2, 1, 4] == pytest.approx(
        reference["reference_voltage_v"][1, 4]
    )

    result = comparison.compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False, reference_voltages=reference,
    )
    assert result["alignment_basis"] == "nominal_reference_voltage"
    assert result["reference_id"] == reference["reference_id"]
    assert result["source_actual_soc_target_pct"][2, 1, 4] == pytest.approx(
        observed["pulse_actual_soc_targets_pct"][2, 1, 4]
    )
    assert result["model_charge_normalized_soc_pct"][2, 1, 4] == pytest.approx(model_soc)
    assert result["model_charge_normalized_soc_pct"][2, 1, 4] != pytest.approx(
        observed["pulse_actual_soc_targets_pct"][2, 1, 4]
    )
    assert result["signed_residuals_model_minus_source"]["pulse_resistance_ohm"][2, 1, 4] == pytest.approx(
        pulse["resistance_ohm"] - observed["pulse_resistance_ohm"][2, 1, 4]
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda record: record.update(reference_id="other_reference"), "reference_id"),
        (lambda record: record.update(source_reference_voltage_v=3.9), "reference voltage"),
        (lambda record: record.update(source_actual_soc_target_pct=10.0), "source SOC"),
        (lambda record: record.update(model_charge_normalized_soc_pct=101.0), "model charge-normalized SOC"),
        (lambda record: record.update(source_matched=True), "source_matched"),
    ],
)
def test_nominal_reference_voltage_basis_rejects_unaligned_or_unqualified_records(
    mutation, message,
):
    observed = _observed()
    reference = _fresh_reference()
    pulse = _nominal_voltage_pulse_record(observed, reference)
    mutation(pulse)

    with pytest.raises(ValueError, match=message):
        _build(
            observed,
            pulses=[pulse],
            alignment_basis="nominal_reference_voltage",
            reference_voltages=reference,
        )


def test_nominal_reference_voltage_basis_requires_sha_bound_payload_in_builder_and_compare():
    observed = _observed()
    reference = _fresh_reference()
    pulse = _nominal_voltage_pulse_record(observed, reference)
    with pytest.raises(ValueError, match="reference payload"):
        _build(
            observed, pulses=[pulse], alignment_basis="nominal_reference_voltage",
        )

    prediction = _build(
        observed,
        pulses=[pulse],
        alignment_basis="nominal_reference_voltage",
        reference_voltages=reference,
    )
    with pytest.raises(ValueError, match="reference payload"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, require_complete=False,
        )


@pytest.mark.parametrize("mutation", [
    lambda reference: reference.update(reference_id="other_reference"),
    lambda reference: reference["source"].update(relative_path="raw/other.csv"),
    lambda reference: reference["source"].update(row_zero_based=1),
    lambda reference: reference["source"].update(
        columns_zero_based_by_mode={"0.1C": list(range(18, 35)), "0.5C": list(range(1, 18))}
    ),
])
def test_nominal_reference_alignment_rejects_unregistered_fresh_source_metadata(mutation):
    observed = _observed()
    reference = _fresh_reference()
    mutation(reference)
    pulse = _nominal_voltage_pulse_record(observed, reference)

    with pytest.raises(ValueError, match="registered|source|identity|reference payload"):
        _build(
            observed,
            pulses=[pulse],
            alignment_basis="nominal_reference_voltage",
            reference_voltages=reference,
        )


@pytest.mark.parametrize("channel,shape", [
    ("cycling_discharge_capacity_ah", (400,)),
    ("rpt_discharge_capacity_ah", (5,)),
    ("pulse_resistance_ohm", (4, 2, 17)),
])
def test_comparison_rejects_wrong_or_non_boolean_prediction_masks(channel, shape):
    observed = _observed()
    prediction = _complete_prediction(observed)
    prediction["prediction_available"][channel] = np.ones((shape[0] - 1,), dtype=bool)
    with pytest.raises(ValueError, match="mask|prediction_available|shape"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, require_complete=False,
        )

    prediction = _complete_prediction(observed)
    prediction["prediction_available"][channel] = np.ones(shape, dtype=np.uint8)
    with pytest.raises(ValueError, match="bool|mask|prediction_available"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, require_complete=False,
        )


@pytest.mark.parametrize("channel,index,value", [
    ("cycling_discharge_capacity_ah", 2, 3.1),
    ("rpt_discharge_capacity_ah", 3, 3.1),
])
def test_comparison_rejects_values_at_masked_out_capacity_positions(channel, index, value):
    observed = _observed()
    prediction = _build(observed)
    prediction[channel][index] = value
    with pytest.raises(ValueError, match="mask|unavailable|None"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, require_complete=False,
        )


def test_comparison_rejects_pulse_record_at_a_masked_out_position():
    observed = _observed()
    prediction = _build(observed, pulses=[_pulse_record(observed)])
    prediction["pulse_diagnostics"][1, 0, 0] = _pulse_record(observed, checkpoint=1)
    with pytest.raises(ValueError, match="unavailable|None"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, require_complete=False,
        )


@pytest.mark.parametrize("change", [
    {"cell_id": 2},
    {"protocol_code": "MMMMM"},
    {"conditional_start_cycle": 99},
    {"cycling_cycles": np.arange(102, 502)},
])
def test_builder_rejects_identity_or_axis_drift(change):
    observed = _observed()
    altered = dict(observed)
    altered.update(change)
    with pytest.raises(ValueError):
        _build(altered)


@pytest.mark.parametrize("mutation", [
    lambda item: item.update(cycle_number=102),
    lambda item: item.update(accepted_for_continuation=False),
    lambda item: item["forward"].update(cell_id=2),
    lambda item: item["forward"].update(protocol_code="DMMMM"),
    lambda item: item["forward"].update(all_named_events_completed=False),
    lambda item: item["forward"].update(completed_event_count=5),
    lambda item: item["forward"]["step_results"].pop(),
    lambda item: item["forward"]["step_results"][4].update(event_completed=False),
    lambda item: item["dryout_observables"].update(physical_state_valid=False),
    lambda item: item["boundary_update"].update(accepted=False),
    lambda item: item.update(whole_cell_lithium_balance_residual_mol=float("nan")),
])
def test_builder_rejects_unaccepted_or_incomplete_cycle_results(mutation):
    observed = _observed()
    item = _cycle_result()
    mutation(item)
    with pytest.raises(ValueError):
        _build(observed, cycling=[item])


@pytest.mark.parametrize("mutation", [
    lambda item: item.update(cycle_number=200),
    lambda item: item.update(accepted_for_continuation=False),
    lambda item: item["forward"].update(cell_id=2),
    lambda item: item["forward"].update(protocol_code="M"),
    lambda item: item["forward"].update(phase="ageing_cycle"),
    lambda item: item["forward"].update(all_named_events_completed=False),
    lambda item: item["forward"].update(completed_event_count=1),
    lambda item: item["forward"]["step_results"].pop(),
    lambda item: item["forward"]["step_results"][0].update(event_completed=False),
    lambda item: item["dryout_observables"].update(physical_state_valid=False),
    lambda item: item["boundary_update"].update(accepted=False),
])
def test_builder_rejects_unaccepted_or_incomplete_rpt_results(mutation):
    observed = _observed()
    item = _rpt_result()
    mutation(item)
    with pytest.raises(ValueError):
        _build(observed, rpt=[item])


@pytest.mark.parametrize("capacities", [
    [0.1, 0.1, 0.1, 0.1, 0.5, -0.5],
    [0.1, 0.1, 0.1, 0.1, -0.5, 0.1],
])
def test_builder_rejects_nonpositive_discharge_capacity(capacities):
    observed = _observed()
    with pytest.raises(ValueError):
        _build(observed, cycling=[_cycle_result(101, capacity_total=capacities)])


@pytest.mark.parametrize("capacities", [
    [0.1, -0.1],
    [-0.5, 0.1],
])
def test_builder_rejects_nonpositive_rpt_discharge_capacity(capacities):
    observed = _observed()
    with pytest.raises(ValueError):
        _build(observed, rpt=[_rpt_result(100, capacity_total=capacities)])


def test_builder_rejects_duplicate_cycle_or_rpt_axes():
    observed = _observed()
    with pytest.raises(ValueError, match="duplicate|repeated|cycle"):
        _build(observed, cycling=[_cycle_result(101), _cycle_result(101)])
    with pytest.raises(ValueError, match="duplicate|repeated|RPT|cycle"):
        _build(observed, rpt=[_rpt_result(200), _rpt_result(200)])


@pytest.mark.parametrize("mutation", [
    lambda item: item.update(cell_id=2),
    lambda item: item.update(rpt_cycle=201),
    lambda item: item.update(preparation_charge_c_rate=0.3),
    lambda item: item.update(nominal_soc_target_pct=42.5),
    lambda item: item.update(actual_soc_target_pct=42.5),
    lambda item: item.update(model_dcir_candidate_available=False),
    lambda item: item.update(full_pulse_sequence_complete=False),
    lambda item: item.update(source_sample_time_alignment_verified=True),
    lambda item: item.update(cross_source_dcir_likelihood_qualified=True),
    lambda item: item.update(resistance_ohm=0.0),
])
def test_builder_rejects_unqualified_or_misaligned_pulse_records(mutation):
    observed = _observed()
    record = _pulse_record(observed)
    mutation(record)
    with pytest.raises(ValueError):
        _build(observed, pulses=[record])


def test_builder_rejects_duplicate_pulse_axis_entry():
    observed = _observed()
    record = _pulse_record(observed)
    with pytest.raises(ValueError, match="duplicate|repeated|pulse"):
        _build(observed, pulses=[record, deepcopy(record)])


@pytest.mark.parametrize("key", ["actual_soc_target_pct", "rpt_cycle"])
def test_legacy_comparison_rejects_wrong_pulse_soc_or_rpt_metadata(key):
    observed = _observed()
    predicted = _complete_prediction(observed)
    record = predicted["pulse_diagnostics"][0, 0, 0]
    record[key] += 1
    with pytest.raises(ValueError, match="pulse|source axis|official"):
        comparison.compare_cell_1_7d_candidate_prediction(observed, predicted)


def _trajectory_rpt_record(observed, reference, cycle, *, accepted=True, with_pulses=True):
    capacity = _rpt_protocol_batch_result(cycle)
    pulses = []
    if with_pulses:
        modes = (1,) if cycle == 100 else (0, 1)
        for mode in modes:
            for soc_index in range(17):
                if cycle == 500:
                    pulse = _nominal_voltage_pulse_record(
                        observed, reference, checkpoint=3, mode=mode, soc_index=soc_index,
                    )
                    pulse["rpt_cycle"] = 500
                    pulse["source_actual_soc_target_pct"] = None
                    pulse["official_dcir_extractor_cycle"] = False
                else:
                    checkpoint = [100, 200, 300, 400].index(cycle)
                    pulse = _nominal_voltage_pulse_record(
                        observed, reference, checkpoint=checkpoint, mode=mode, soc_index=soc_index,
                    )
                pulses.append(pulse)
    return {
        "status": "completed" if accepted else "cycle_solver_failed",
        "cell_id": 1,
        "rpt_cycle": cycle,
        "reference_id": reference["reference_id"],
        "full_rpt_protocol_complete": accepted,
        "capacity_observation_record": capacity,
        "pulse_diagnostics": pulses,
    }


def _trajectory_record(observed, reference, *, end_cycle=500, fail_at=None):
    steps = [{
        "kind": "rpt", "rpt_cycle": 100, "status": "completed",
        "accepted_for_continuation": True,
        "record": _trajectory_rpt_record(observed, reference, 100),
    }]
    accepted_m = 0
    completed_rpt = 1
    completed_through = 100
    for cycle in range(101, end_cycle + 1):
        accepted = fail_at != ("m_cycle", cycle)
        steps.append({
            "kind": "m_cycle", "cycle_number": cycle,
            "status": "completed" if accepted else "cycle_boundary_rejected",
            "accepted_for_continuation": accepted,
            "record": _cycle_result(cycle) if accepted else {
                "cycle_number": cycle, "accepted_for_continuation": False,
                "forward": {"cycle_number": cycle},
            },
        })
        if not accepted:
            break
        accepted_m += 1
        completed_through = cycle
        if cycle % 100 == 0:
            rpt_accepted = fail_at != ("rpt", cycle)
            steps.append({
                "kind": "rpt", "rpt_cycle": cycle,
                "status": "completed" if rpt_accepted else "cycle_solver_failed",
                "accepted_for_continuation": rpt_accepted,
                "record": _trajectory_rpt_record(
                    observed, reference, cycle, accepted=rpt_accepted,
                    with_pulses=rpt_accepted,
                ),
            })
            if not rpt_accepted:
                break
            completed_rpt += 1

    status = "stopped_at_m_cycle_failure" if fail_at and fail_at[0] == "m_cycle" else (
        "stopped_at_rpt_failure" if fail_at else "completed"
    )
    return {
        "status": status,
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "start_event": "rpt100_effective_full_charge_state",
        "end_cycle": end_cycle,
        "steps": steps,
        "attempted_m_cycle_count": sum(item["kind"] == "m_cycle" for item in steps),
        "accepted_m_cycle_count": accepted_m,
        "attempted_rpt_cycle_count": sum(item["kind"] == "rpt" for item in steps),
        "completed_rpt_cycle_count": completed_rpt,
        "completed_through_cycle": completed_through,
        "full_cell_1_trajectory_complete": status == "completed" and end_cycle == 500,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _assert_nested_equal(actual, expected):
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def test_trajectory_summary_maps_full_run_and_keeps_comparison_partial():
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(observed, reference)
    observed_before, trajectory_before = deepcopy(observed), deepcopy(trajectory)

    prediction = comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
        observed, trajectory, reference_voltages=reference,
    )
    report = comparison.compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False, reference_voltages=reference,
    )

    assert report["compared_point_counts"] == {
        "cycling_discharge_capacity_ah": 400,
        "rpt_discharge_capacity_ah": 5,
        "pulse_resistance_ohm": 119,
    }
    assert report["future_compared_point_counts"] == {
        "cycling_discharge_capacity_ah": 400,
        "rpt_discharge_capacity_ah": 4,
        "pulse_resistance_ohm": 102,
    }
    pulse_mask = prediction["prediction_available"]["pulse_resistance_ohm"]
    assert pulse_mask[0, 0].sum() == 0
    assert pulse_mask[0, 1].sum() == 17
    assert pulse_mask.sum() == 119
    assert prediction["trajectory_provenance"]["full_cell_1_trajectory_complete"] is True
    assert prediction["trajectory_provenance"]["excluded_pulse_diagnostics"] == {
        "rpt_cycles": [500], "record_count": 34,
        "reason": "rpt500_outside_registered_source_pulse_axis",
    }
    assert prediction["likelihood_defined"] is False
    assert prediction["parameter_truth_available"] is False
    assert prediction["verdict_emitted"] is False
    assert report["comparison_is_partial"] is True
    with pytest.raises(ValueError, match="complete predictions"):
        comparison.compare_cell_1_7d_candidate_prediction(
            observed, prediction, reference_voltages=reference,
        )
    _assert_nested_equal(observed, observed_before)
    _assert_nested_equal(trajectory, trajectory_before)


def test_failed_rpt_keeps_accepted_discharge_capacity_but_no_following_m():
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(
        observed, reference, end_cycle=200, fail_at=("rpt", 200),
    )
    prediction = comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
        observed, trajectory, reference_voltages=reference,
    )
    report = comparison.compare_cell_1_7d_candidate_prediction(
        observed, prediction, require_complete=False, reference_voltages=reference,
    )

    assert report["compared_point_counts"] == {
        "cycling_discharge_capacity_ah": 100,
        "rpt_discharge_capacity_ah": 2,
        "pulse_resistance_ohm": 17,
    }
    assert report["future_compared_point_counts"]["rpt_discharge_capacity_ah"] == 1
    assert not prediction["prediction_available"]["cycling_discharge_capacity_ah"][101]
    assert prediction["rpt_discharge_capacity_ah"][1] is not None


def test_failed_m_is_excluded_and_steps_after_failure_are_rejected():
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(
        observed, reference, end_cycle=103, fail_at=("m_cycle", 102),
    )
    prediction = comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
        observed, trajectory, reference_voltages=reference,
    )
    assert prediction["prediction_available"]["cycling_discharge_capacity_ah"][:3].tolist() == [True, False, False]

    forged = deepcopy(trajectory)
    forged["steps"].append({
        "kind": "m_cycle", "cycle_number": 103,
        "accepted_for_continuation": True, "record": _cycle_result(103),
    })
    with pytest.raises(ValueError, match="follow|prefix|failed"):
        comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
            observed, forged, reference_voltages=reference,
        )


@pytest.mark.parametrize("mutation", [
    lambda t: t.update(cell_id=2),
    lambda t: t.update(protocol_code="MMMMM"),
    lambda t: t.update(start_event="wrong_start"),
    lambda t: t.update(end_cycle=501),
    lambda t: t["steps"][1].update(cycle_number=102),
])
def test_trajectory_summary_rejects_identity_or_step_drift(mutation):
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(observed, reference, end_cycle=101)
    mutation(trajectory)
    with pytest.raises(ValueError):
        comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
            observed, trajectory, reference_voltages=reference,
        )


def test_trajectory_summary_rejects_duplicate_steps_and_illegal_pulse_cycle():
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(observed, reference, end_cycle=101)
    trajectory["steps"].append(deepcopy(trajectory["steps"][-1]))
    with pytest.raises(ValueError, match="duplicate|order|identity"):
        comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
            observed, trajectory, reference_voltages=reference,
        )


@pytest.mark.parametrize("change", ["capacity_cycle", "reference", "missing_capacity"])
def test_trajectory_rpt_capacity_and_reference_belong_to_parent_rpt(change):
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(observed, reference, end_cycle=101)
    record = trajectory["steps"][0]["record"]
    if change == "capacity_cycle":
        record["capacity_observation_record"] = _rpt_protocol_batch_result(200)
    elif change == "reference":
        record["reference_id"] = "another_reference"
    else:
        record["capacity_observation_record"] = None
    with pytest.raises(ValueError, match="capacity|reference"):
        comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
            observed, trajectory, reference_voltages=reference,
        )

def test_trajectory_summary_rejects_illegal_pulse_cycle():
    observed, reference = _observed(), _fresh_reference()
    trajectory = _trajectory_record(observed, reference, end_cycle=101)
    trajectory["steps"][0]["record"]["pulse_diagnostics"].append(
        _nominal_voltage_pulse_record(observed, reference, 0, 0, 0) | {"rpt_cycle": 150}
    )
    with pytest.raises(ValueError, match="pulse|cycle|source axis"):
        comparison.build_cell_1_7d_candidate_prediction_from_trajectory(
            observed, trajectory, reference_voltages=reference,
        )

