"""Contract tests for the 7D adjacent-RPT candidate dataset."""

import csv
import json

import numpy as np
import pytest

from calibration import joule_mj1_7d_interval_dataset as dataset


def _write_observation(root, cell_id, cycle, *, status="encoded_not_inferred", notes=None):
    report_rel = f"cell_{cell_id}/rpt_{cycle}/report.json"
    report_path = root / report_rel
    report_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.column_stack((np.linspace(0.0, 1.0, 100),
                               np.linspace(0.1, 0.9, 100))).astype(np.float32)
    report = {
        "cell_id": cell_id,
        "nominal_checkpoint_cycles": cycle,
        "source_member": f"DMMMM/DMMMM_{cell_id}.csv",
        "status": status,
        "endpoint_capacity_ah": 3.0 + cycle / 10000,
        "endpoint_voltage_v": 4.2,
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    if status == "encoded_not_inferred":
        np.save(report_path.parent / "observation_qv.npy", encoded)
    return {
        "cell_id": str(cell_id),
        "nominal_checkpoint_cycles": str(cycle),
        "source_member": report["source_member"],
        "status": status,
        "quality_notes": json.dumps(notes or []),
        "report": report_rel,
    }


def _small_catalog(tmp_path):
    data_root = tmp_path / "data"
    observation_root = data_root / "LG_MJ1" / "observations"
    results_root = tmp_path / "results"
    results_dir = results_root / "11D" / "closed_loop"
    results_dir.mkdir(parents=True)
    records = []
    for cell_id in (1, 2):
        for cycle in dataset.RPT_CYCLES:
            status = "source_curve_not_encodable" if cell_id == 2 and cycle == 100 else "encoded_not_inferred"
            notes = ["capacity_reset", "nonzero_capacity_start"] if status != "encoded_not_inferred" else []
            records.append(_write_observation(observation_root, cell_id, cycle, status=status, notes=notes))
    records_path = observation_root / "records.csv"
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with records_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    # Summary row indices correspond to encoded records in records.csv order.
    encoded_count = sum(row["status"] == "encoded_not_inferred" for row in records)
    indices = np.arange(encoded_count, dtype=np.int64)
    posterior_mean = np.arange(encoded_count * 11, dtype=np.float64).reshape(encoded_count, 11) / 100
    np.savez(results_dir / "posterior_summary.npz", index=indices, posterior_mean=posterior_mean)
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"cell_ids": {
        "development": [1], "validation": [2], "test": [],
    }}), encoding="utf-8")
    index = dataset.build_interval_index(
        data_root, results_root, split_config_path=split_path, cells=[1, 2],
    )
    return index, observation_root


def test_feature_contract_is_433_row_major_and_protocol_is_numeric():
    protocol = dataset.interval_protocol("DMMMM", 100)
    start = np.arange(200, dtype=np.float32).reshape(100, 2)
    end = start + 1000
    coords = np.linspace(-1, 1, 11)
    feature = dataset.encode_interval_features(
        start, end, 3.1, 3.0, coords, coords + 1, protocol,
    )

    assert dataset.FEATURE_DIMENSION == 433
    assert len(dataset.FEATURE_NAMES) == 433
    assert feature.shape == (433,)
    assert feature[:6].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert feature[200:206].tolist() == [1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0]
    assert feature[400:402].tolist() == pytest.approx([3.1, 3.0])
    assert protocol["protocol_code"] == "M"
    assert protocol["cc_charge_stages"] == [
        {"c_rate": 0.5, "cutoff_voltage_v": 3.8, "cv_cutoff_c_rate": 0.1},
        {"c_rate": 0.5, "cutoff_voltage_v": 4.2, "cv_cutoff_c_rate": 0.05},
    ]
    assert protocol["cc_discharge_stages"] == [
        {"c_rate": 1.0, "cutoff_voltage_v": 2.5, "cv_cutoff_c_rate": 0.1},
    ]
    assert dataset.FEATURE_NAMES[0] == "start_qv_000_q_ah_over_3p5"
    assert dataset.FEATURE_NAMES[1] == "start_qv_000_v_minus_2p5_over_1p7"


def test_catalog_keeps_expected_intervals_and_source_exclusions(tmp_path):
    index, _observation_root = _small_catalog(tmp_path)
    assert len(index["expected_keys"]) == 8
    assert sum(row["status"] == "ready" for row in index["intervals"]) == 7
    excluded = next(row for row in index["intervals"] if row["cell_id"] == 2 and row["start_rpt_cycle"] == 100)
    assert excluded["status"] == "excluded"
    assert "start:source_curve_not_encodable:capacity_reset,nonzero_capacity_start" in excluded["failure_reason"]
    assert excluded["forward_dir"] is None
    assert excluded["protocol"]["protocol_code"] == "M"
    assert excluded["observed_end_observation"]["use_for_training_features"] is False
    assert excluded["split"] == "validation"


def test_collector_keeps_successes_and_failures_without_residual_screening(tmp_path):
    index, observation_root = _small_catalog(tmp_path)
    protocol = next(row["protocol"] for row in index["intervals"]
                    if row["cell_id"] == 1 and row["start_rpt_cycle"] == 100)
    qv = np.column_stack((np.linspace(0.0, 1.0, 100), np.linspace(0.2, 0.8, 100)))
    coordinates = index["intervals"][0]["initial_11d"]["sampling_coordinates"]
    candidates = [
        {
            "candidate_id": 9, "cell_id": 1, "start_rpt_cycle": 100,
            "end_rpt_cycle": 200, "status": "completed", "output_dir": "c1/candidate_9",
            "failure_reason": None, "theta_log10": [-18, -4.2, -7, -10, -17, -8, -24],
            "initial_11d_source": "posterior_summary_mean_at_start_rpt",
            "simulated_end_qv": qv, "simulated_end_capacity_ah": 3.0,
            "simulated_end_11d_coordinates": np.asarray(coordinates) + 0.01,
            "simulated_end_11d_source": "sbi_from_simulated_qv",
        },
        {
            "candidate_id": 10, "cell_id": 1, "start_rpt_cycle": 100,
            "end_rpt_cycle": 200, "status": "failed", "output_dir": "c1/candidate_10",
            "failure_reason": "solver stopped", "theta_log10": [-18, -4.2, -7, -10, -17, -8, -24],
            "initial_11d_source": "posterior_summary_mean_at_start_rpt",
        },
        {
            "candidate_id": 11, "cell_id": 2, "start_rpt_cycle": 100,
            "end_rpt_cycle": 200, "status": "completed", "output_dir": "c2/candidate_11",
            "failure_reason": None, "theta_log10": [-18, -4.2, -7, -10, -17, -8, -24],
            "initial_11d_source": None,
            "simulated_end_qv": qv, "simulated_end_capacity_ah": 3.0,
            "simulated_end_11d_coordinates": np.asarray(coordinates) + 0.01,
            "simulated_end_11d_source": "observed_rpt",
        },
    ]
    updated, arrays = dataset.collect_interval_candidates(
        index, candidates, observation_root=observation_root,
    )

    assert arrays["theta_log10"].shape == (1, 7)
    assert arrays["x"].shape == (1, 433)
    assert arrays["split"].tolist() == ["development"]
    assert arrays["cell_id"].tolist() == [1]
    assert updated["dataset"]["row_order"][0]["candidate_id"] == 9
    interval = next(row for row in updated["intervals"]
                    if row["cell_id"] == 1 and row["start_rpt_cycle"] == 100)
    assert interval["forward_dir"] is None
    assert [row["feature_status"] for row in interval["candidates"]] == [
        "included_in_dataset", "not_included_simulation_incomplete",
    ]
    excluded_interval = next(row for row in updated["intervals"]
                             if row["cell_id"] == 2 and row["start_rpt_cycle"] == 100)
    assert excluded_interval["candidates"][0]["feature_status"] == "not_included_interval_excluded"


def test_encode_rejects_nonfinite_or_wrong_shape_qv():
    protocol = dataset.interval_protocol("DMMMM", 100)
    valid = np.zeros((100, 2))
    coords = np.zeros(11)
    with pytest.raises(ValueError, match=r"finite \(100, 2\)"):
        dataset.encode_interval_features(
            valid[:, :1], valid, 3.0, 3.0, coords, coords, protocol,
        )
    valid[0, 0] = np.nan
    with pytest.raises(ValueError, match=r"finite \(100, 2\)"):
        dataset.encode_interval_features(valid, np.zeros((100, 2)), 3.0, 3.0, coords, coords, protocol)


def test_sampling_summary_uses_producer_sorted_record_order(tmp_path):
    records = [
        {"cell_id": "10", "nominal_checkpoint_cycles": "200", "status": "encoded_not_inferred"},
        {"cell_id": "2", "nominal_checkpoint_cycles": "500", "status": "encoded_not_inferred"},
        {"cell_id": "2", "nominal_checkpoint_cycles": "100", "status": "source_curve_not_encodable"},
        {"cell_id": "2", "nominal_checkpoint_cycles": "200", "status": "encoded_not_inferred"},
        {"cell_id": "1", "nominal_checkpoint_cycles": "100", "status": "encoded_not_inferred"},
    ]
    summary_path = tmp_path / "posterior_summary.npz"
    np.savez(
        summary_path,
        index=np.asarray([0, 1, 2, 3], dtype=np.int64),
        posterior_mean=np.asarray([
            [1.0] * 11,
            [2.0] * 11,
            [3.0] * 11,
            [10.0] * 11,
        ], dtype=np.float64),
    )
    coordinates = dataset._sampling_summary(records, summary_path)
    assert coordinates[(1, 100)][0] == 1.0
    assert coordinates[(2, 200)][0] == 2.0
    assert coordinates[(2, 500)][0] == 3.0
    assert coordinates[(10, 200)][0] == 10.0
