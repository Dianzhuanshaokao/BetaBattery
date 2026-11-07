"""Fake-only tests for the fixed 7D capacity/R difference operator."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from calibration import joule_mj1_7d_observation as observation


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/internal/joule_mj1_7d_observation.json"
CHANNELS = (
    "cycling_discharge_capacity_ah",
    "rpt_discharge_capacity_ah",
    "pulse_resistance_ohm",
)
AXES = (
    "cycling_cycles",
    "rpt_cycles",
    "pulse_rpt_cycles",
    "pulse_preparation_charge_c_rate",
    "pulse_nominal_soc_targets_pct",
    "pulse_actual_soc_targets_pct",
)


def _observed():
    cycling_cycles = np.arange(101, 501, dtype=np.int64)
    rpt_cycles = np.arange(100, 501, 100, dtype=np.int64)
    pulse_cycles = np.arange(100, 401, 100, dtype=np.int64)
    modes = np.asarray([0.1, 0.5], dtype=np.float64)
    nominal_soc = np.arange(40.0, 80.1, 2.5)
    actual_soc = np.empty((4, 2, 17), dtype=np.float64)
    resistance = np.empty((4, 2, 17), dtype=np.float64)
    for cycle_index in range(4):
        for mode_index in range(2):
            actual_soc[cycle_index, mode_index] = (
                nominal_soc - 3.0 + 0.5 * cycle_index + 0.2 * mode_index
            )
            resistance[cycle_index, mode_index] = (
                0.04 + 0.001 * cycle_index + 0.0001 * mode_index
                + 0.00001 * np.arange(17)
            )
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "conditional_start_cycle": 100,
        "cycling_cycles": cycling_cycles,
        "cycling_discharge_capacity_ah": 3.2 - 0.0005 * np.arange(400),
        "rpt_cycles": rpt_cycles,
        "rpt_discharge_capacity_ah": np.asarray([3.20, 3.15, 3.10, 3.05, 3.00]),
        "pulse_rpt_cycles": pulse_cycles,
        "pulse_preparation_charge_c_rate": modes,
        "pulse_nominal_soc_targets_pct": nominal_soc,
        "pulse_actual_soc_targets_pct": actual_soc,
        "pulse_resistance_ohm": resistance,
        "available_channels": CHANNELS,
        "unavailable_channels": ("LLI", "LAM_NE", "LAM_PE"),
    }


def _reference(observed):
    return {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "nominal_soc_targets_pct": observed["pulse_nominal_soc_targets_pct"].copy(),
        "charge_c_rates": observed["pulse_preparation_charge_c_rate"].copy(),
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


def _pulse_record(observed, reference, cycle_index, mode_index, soc_index):
    cycle = int(observed["pulse_rpt_cycles"][cycle_index])
    model_soc = float(observed["pulse_actual_soc_targets_pct"][cycle_index, mode_index, soc_index] + 3.0)
    return {
        "cell_id": 1,
        "rpt_cycle": cycle,
        "preparation_charge_c_rate": float(observed["pulse_preparation_charge_c_rate"][mode_index]),
        "nominal_soc_target_pct": float(observed["pulse_nominal_soc_targets_pct"][soc_index]),
        "reference_id": reference["reference_id"],
        "source_reference_voltage_v": float(reference["reference_voltage_v"][mode_index, soc_index]),
        "source_actual_soc_target_pct": float(
            observed["pulse_actual_soc_targets_pct"][cycle_index, mode_index, soc_index]
        ),
        "model_charge_normalized_soc_pct": model_soc,
        "full_pulse_sequence_complete": True,
        "model_dcir_candidate_available": True,
        "source_matched": False,
        "source_sample_time_alignment_verified": False,
        "cross_source_dcir_likelihood_qualified": False,
        "resistance_ohm": 0.07 + 0.001 * cycle_index + 0.0001 * mode_index + 0.00001 * soc_index,
    }


def _prediction(observed, reference, *, missing=None):
    missing = missing or {}
    predicted = {name: observed[name].copy() for name in AXES}
    predicted.update({
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "conditional_start_cycle": 100,
        "alignment_basis": "nominal_reference_voltage",
        "likelihood_defined": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "unavailable_channels": ("LLI", "LAM_NE", "LAM_PE"),
    })

    cycling = np.asarray(observed["cycling_discharge_capacity_ah"] + 0.01, dtype=object)
    rpt = np.asarray(observed["rpt_discharge_capacity_ah"] + 0.02, dtype=object)
    masks = {
        "cycling_discharge_capacity_ah": np.ones(400, dtype=bool),
        "rpt_discharge_capacity_ah": np.ones(5, dtype=bool),
        "pulse_resistance_ohm": np.ones((4, 2, 17), dtype=bool),
    }
    diagnostics = np.empty((4, 2, 17), dtype=object)
    model_soc = np.empty((4, 2, 17), dtype=object)
    for cycle_index in range(4):
        for mode_index in range(2):
            for soc_index in range(17):
                point = (int(observed["pulse_rpt_cycles"][cycle_index]), mode_index, soc_index)
                diagnostics[cycle_index, mode_index, soc_index] = _pulse_record(
                    observed, reference, cycle_index, mode_index, soc_index,
                )
                model_soc[cycle_index, mode_index, soc_index] = diagnostics[
                    cycle_index, mode_index, soc_index
                ]["model_charge_normalized_soc_pct"]

    for channel, mask_key, values, axis_key in (
        ("cycling", "cycling_discharge_capacity_ah", cycling, "cycling_cycles"),
        ("rpt", "rpt_discharge_capacity_ah", rpt, "rpt_cycles"),
    ):
        for index in missing.get(channel, ()):
            loc = int(np.flatnonzero(predicted[axis_key] == index)[0])
            masks[mask_key][loc] = False
            values[loc] = None

    for cycle, mode_index, soc_index in missing.get("pulse", ()):
        cycle_index = int(np.flatnonzero(predicted["pulse_rpt_cycles"] == cycle)[0])
        masks["pulse_resistance_ohm"][cycle_index, mode_index, soc_index] = False
        diagnostics[cycle_index, mode_index, soc_index] = None
        model_soc[cycle_index, mode_index, soc_index] = None

    predicted.update({
        "cycling_discharge_capacity_ah": cycling,
        "rpt_discharge_capacity_ah": rpt,
        "pulse_diagnostics": diagnostics,
        "prediction_available": masks,
        "reference_id": reference["reference_id"],
        "source_actual_soc_target_pct": observed["pulse_actual_soc_targets_pct"].copy(),
        "source_reference_voltage_v": np.broadcast_to(
            reference["reference_voltage_v"], (4, 2, 17),
        ).copy(),
        "model_charge_normalized_soc_pct": model_soc,
    })
    return predicted


def test_builds_raw506_and_difference488_on_registered_axes():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(observed, reference)
    result = observation.build_cell_1_7d_difference_observation(
        observed, predicted, reference_voltages=reference,
    )

    raw = result["representations"]["raw_506"]
    diff = result["representations"]["difference_488"]
    assert raw["dimension"] == 506
    assert diff["dimension"] == 488
    assert result["default_representation"] == "difference"
    assert result["mutually_exclusive_representations"] is True
    assert result["source_matched"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert result["likelihood_defined"] is False
    assert result["dataset_ready_for_training"] is False
    assert result["uncertainty_propagated"] is False

    assert raw["observed_values"]["cycling_discharge_capacity_ah"].shape == (400,)
    assert raw["observed_values"]["rpt_discharge_capacity_ah"].shape == (4,)
    assert raw["observed_values"]["pulse_resistance_ohm"].shape == (3, 2, 17)
    assert diff["observed_values"]["cycling_discharge_capacity_ah"].shape == (399,)
    assert diff["observed_values"]["rpt_discharge_capacity_ah"].shape == (4,)
    assert diff["observed_values"]["pulse_resistance_ohm"].shape == (85,)

    np.testing.assert_allclose(
        diff["observed_values"]["cycling_discharge_capacity_ah"],
        observed["cycling_discharge_capacity_ah"][1:] - observed["cycling_discharge_capacity_ah"][0],
    )
    np.testing.assert_allclose(
        diff["predicted_values"]["rpt_discharge_capacity_ah"],
        (predicted["rpt_discharge_capacity_ah"][1:] - predicted["rpt_discharge_capacity_ah"][0]).astype(float),
    )
    np.testing.assert_array_equal(raw["source_available"]["pulse_resistance_ohm"], True)
    np.testing.assert_array_equal(diff["prediction_available"]["pulse_resistance_ohm"], True)
    assert raw["coordinates"]["pulse_resistance_ohm"]["rpt_cycle"].shape == (3, 2, 17)
    assert diff["coordinates"]["pulse_resistance_ohm"]["model_minus_source_soc_response_pct"].shape == (85,)
    assert result["pulse_alignment"]["source_matched"] is False
    assert result["pulse_alignment"]["source_sample_time_alignment_verified"] is False
    assert diff["reference_mapping"]["pulse_r_0p1c"]["reference_cycle"] == 200
    assert diff["reference_mapping"]["pulse_r_0p5c"]["reference_cycle"] == 100

    expected_r_delta = np.repeat([0.001, 0.002, 0.003, 0.001, 0.002], 17)
    np.testing.assert_allclose(diff["observed_values"]["pulse_resistance_ohm"], expected_r_delta)
    np.testing.assert_allclose(diff["predicted_values"]["pulse_resistance_ohm"], expected_r_delta)
    pulse_coordinates = diff["coordinates"]["pulse_resistance_ohm"]
    np.testing.assert_array_equal(pulse_coordinates["preparation_charge_c_rate"][:51], 0.5)
    np.testing.assert_array_equal(pulse_coordinates["preparation_charge_c_rate"][51:], 0.1)
    np.testing.assert_array_equal(pulse_coordinates["reference_rpt_cycle"][:51], 100)
    np.testing.assert_array_equal(pulse_coordinates["reference_rpt_cycle"][51:], 200)


def test_missing_pulse_reference_masks_only_its_soc_across_target_cycles():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(
        observed,
        reference,
        missing={
            "cycling": [101],
            "rpt": [100],
            "pulse": [(100, 1, 0), (200, 0, 0)],
        },
    )
    result = observation.build_cell_1_7d_difference_observation(
        observed, predicted, reference_voltages=reference,
    )
    raw = result["representations"]["raw_506"]
    diff = result["representations"]["difference_488"]

    assert raw["prediction_available"]["cycling_discharge_capacity_ah"][0] == np.False_
    assert raw["prediction_available"]["cycling_discharge_capacity_ah"][1]
    assert not diff["prediction_available"]["cycling_discharge_capacity_ah"].any()
    assert raw["prediction_available"]["rpt_discharge_capacity_ah"].all()
    assert not diff["prediction_available"]["rpt_discharge_capacity_ah"].any()
    pulse_mask = diff["prediction_available"]["pulse_resistance_ohm"]
    assert not pulse_mask[[0, 17, 34, 51, 68]].any()
    assert pulse_mask[[*range(1, 17), *range(18, 34), *range(35, 51), *range(52, 68), *range(69, 85)]].all()
    assert diff["source_available"]["pulse_resistance_ohm"].all()
    assert not diff["paired_available"]["pulse_resistance_ohm"][[0, 17, 34, 51, 68]].any()
    assert np.isnan(diff["predicted_values"]["pulse_resistance_ohm"][[0, 17, 34, 51, 68]]).all()


def test_missing_prediction_target_keeps_individual_masks_and_nan_values():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(
        observed,
        reference,
        missing={"cycling": [102], "pulse": [(300, 1, 4)]},
    )
    result = observation.build_cell_1_7d_difference_observation(
        observed, predicted, reference_voltages=reference,
    )
    raw = result["representations"]["raw_506"]
    diff = result["representations"]["difference_488"]

    m_index = 102 - 101
    assert not raw["prediction_available"]["cycling_discharge_capacity_ah"][m_index]
    assert not diff["prediction_available"]["cycling_discharge_capacity_ah"][0]
    assert diff["prediction_available"]["cycling_discharge_capacity_ah"][1:].all()
    assert np.isnan(diff["predicted_values"]["cycling_discharge_capacity_ah"][0])

    # Difference R order is 0.5C cycles 200/300/400, then 0.1C cycles 300/400.
    pulse_index = 17 + 4
    assert not raw["prediction_available"]["pulse_resistance_ohm"][1, 1, 4]
    assert not diff["prediction_available"]["pulse_resistance_ohm"][pulse_index]
    assert diff["prediction_available"]["pulse_resistance_ohm"][pulse_index + 1:].all()
    assert np.isnan(diff["predicted_values"]["pulse_resistance_ohm"][pulse_index])


def test_configuration_rejects_wrong_dimensions_and_enabled_scoring():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(observed, reference)
    config = json.loads(CONFIG_PATH.read_text())

    wrong_dimension = deepcopy(config)
    wrong_dimension["difference_dimension"] = 487
    with pytest.raises(ValueError, match="difference_dimension"):
        observation.build_cell_1_7d_difference_observation(
            observed, predicted, reference_voltages=reference, config=wrong_dimension,
        )

    enabled_training = deepcopy(config)
    enabled_training["training_authorized"] = True
    with pytest.raises(ValueError, match="training_authorized"):
        observation.build_cell_1_7d_difference_observation(
            observed, predicted, reference_voltages=reference, config=enabled_training,
        )


def test_input_mappings_are_not_mutated():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(observed, reference)
    observed_before = deepcopy(observed)
    predicted_before = deepcopy(predicted)

    observation.build_cell_1_7d_difference_observation(
        observed, predicted, reference_voltages=reference,
    )

    for key, value in observed_before.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(observed[key], value)
    for key in AXES:
        np.testing.assert_array_equal(predicted[key], predicted_before[key])
    np.testing.assert_array_equal(
        predicted["prediction_available"]["pulse_resistance_ohm"],
        predicted_before["prediction_available"]["pulse_resistance_ohm"],
    )


def test_common_additive_prediction_offset_remains_in_raw_and_cancels_in_differences():
    observed = _observed()
    reference = _reference(observed)
    predicted = _prediction(observed, reference)
    shifted = deepcopy(predicted)
    for name in ("cycling_discharge_capacity_ah", "rpt_discharge_capacity_ah"):
        values = np.asarray(shifted[name], dtype=object)
        for index in zip(*np.where(shifted["prediction_available"][name])):
            values[index] = float(values[index]) + 0.125
        shifted[name] = values
    for index in zip(*np.where(shifted["prediction_available"]["pulse_resistance_ohm"])):
        shifted["pulse_diagnostics"][index]["resistance_ohm"] += 0.0125

    base_view = observation.build_cell_1_7d_difference_observation(
        observed, predicted, reference_voltages=reference,
    )["representations"]
    shifted_view = observation.build_cell_1_7d_difference_observation(
        observed, shifted, reference_voltages=reference,
    )["representations"]
    for channel in CHANNELS:
        np.testing.assert_allclose(
            shifted_view["raw_506"]["predicted_values"][channel],
            base_view["raw_506"]["predicted_values"][channel] + (0.0125 if channel == "pulse_resistance_ohm" else 0.125),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            shifted_view["difference_488"]["predicted_values"][channel],
            base_view["difference_488"]["predicted_values"][channel],
            equal_nan=True,
        )
