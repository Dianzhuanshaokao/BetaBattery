"""Pilot endpoint metrics retain capacity bias while using the 10% development threshold."""

import json

import numpy as np
import pytest

from calibration.joule_mj1_7d_interval_runner import (
    add_interval_capacity_diagnostics,
    endpoint_comparison,
    persist_interval_batch,
    try_endpoint_comparison,
)


def test_pilot_threshold_is_10_percent_and_qv_remains_30_mv():
    config = json.loads(open("configs/joule_mj1_7d_simulation.json", encoding="utf-8").read())
    assert config["interval_pilot"]["capacity_relative_error_max"] == pytest.approx(0.10)
    assert config["interval_pilot"]["qv_rmse_v_max"] == pytest.approx(0.03)


def test_endpoint_comparison_keeps_absolute_capacity_error_and_encoded_simulated_qv(tmp_path):
    rpt = tmp_path / "cell_4" / "rpt_200"
    rpt.mkdir(parents=True)
    q_fraction = np.linspace(0.0, 1.0, 100)
    q_source = q_fraction * (3.0 / 3.5)
    voltage = 4.2 - 1.7 * q_fraction
    observed = np.column_stack((q_source, (voltage - 2.5) / 1.7)).astype(np.float32)
    np.save(rpt / "observation_qv.npy", observed)
    model_capacity = 3.3
    model_q = np.array([0.0, model_capacity / 2, model_capacity])
    model_v = 4.2 - 1.7 * model_q / model_capacity
    steps = [{"discharge_capacity_ah": model_q, "terminal_voltage_v": model_v}]

    comparison = endpoint_comparison(
        steps, tmp_path, 4, 200,
        {"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )

    assert comparison["rpt_qv_rmse_v"] == pytest.approx(0.0, abs=1e-7)
    assert comparison["capacity_abs_error_ah"] == pytest.approx(0.3)
    assert comparison["capacity_relative_error"] == pytest.approx(0.10)
    assert comparison["passes_curve_criteria"] is True
    encoded_simulated = np.asarray(comparison["simulated_qv_encoded"])
    assert encoded_simulated.shape == (100, 2)
    assert encoded_simulated[0].tolist() == pytest.approx([0.0, 1.0])
    assert encoded_simulated[-1].tolist() == pytest.approx([3.3 / 3.5, 0.0])


def test_interval_capacity_diagnostics_retain_start_offset_and_delta():
    comparisons = {
        "100": {"model_capacity_ah": 3.2, "real_capacity_ah": 3.0},
        "200": {"model_capacity_ah": 3.1, "real_capacity_ah": 2.85},
    }

    result = add_interval_capacity_diagnostics(comparisons, 100, 200)

    assert result["100"]["start_capacity_bias_ah"] == pytest.approx(0.2)
    assert result["100"]["start_capacity_abs_error_ah"] == pytest.approx(0.2)
    assert result["200"]["model_capacity_change_ah"] == pytest.approx(-0.1)
    assert result["200"]["observed_capacity_change_ah"] == pytest.approx(-0.15)
    assert result["200"]["capacity_change_abs_error_ah"] == pytest.approx(0.05)
    assert result["200"]["start_capacity_bias_ah"] == pytest.approx(0.2)


def test_endpoint_comparison_reconciles_only_roundoff_at_cc_cv_step_boundary(tmp_path):
    rpt = tmp_path / "cell_4" / "rpt_200"
    rpt.mkdir(parents=True)
    q_fraction = np.linspace(0.0, 1.0, 100)
    q_capacity = q_fraction * (3.0 / 3.5)
    voltage = 4.2 - 1.7 * q_fraction
    np.save(rpt / "observation_qv.npy", np.column_stack((q_capacity, (voltage - 2.5) / 1.7)))
    endpoint_capacity = 3.214005580554839
    step0_q = np.array([0.0, 1.0, 3.213266106284621])
    step1_q = np.array([3.2132661062846206, endpoint_capacity])
    steps = [
        {"discharge_capacity_ah": step0_q, "terminal_voltage_v": 4.2 - 1.7 * step0_q / endpoint_capacity},
        {"discharge_capacity_ah": step1_q, "terminal_voltage_v": 4.2 - 1.7 * step1_q / endpoint_capacity},
    ]

    comparison = endpoint_comparison(
        steps, tmp_path, 4, 200,
        {"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )

    assert comparison["model_capacity_ah"] == pytest.approx(endpoint_capacity)
    assert comparison["qv_step_boundary_reconciliation"]["shared_boundary_count"] == 1
    assert comparison["qv_step_boundary_reconciliation"]["max_abs_roundoff_ah"] == pytest.approx(4.44e-16)
    assert comparison["rpt_qv_rmse_v"] < 1e-7


def test_real_capacity_reset_is_a_diagnostic_failure_not_a_rpt_exception(tmp_path, monkeypatch):
    rpt = tmp_path / "cell_4" / "rpt_200"
    rpt.mkdir(parents=True)
    q_fraction = np.linspace(0.0, 1.0, 100)
    q_capacity = q_fraction * (3.0 / 3.5)
    voltage = 4.2 - 1.7 * q_fraction
    np.save(rpt / "observation_qv.npy", np.column_stack((q_capacity, (voltage - 2.5) / 1.7)))
    steps = [
        {"discharge_capacity_ah": [0.0, 1.0, 2.0], "terminal_voltage_v": [4.2, 3.6, 3.0]},
        {"discharge_capacity_ah": [0.0, 0.5, 1.0], "terminal_voltage_v": [3.0, 2.8, 2.5]},
    ]
    record = {
        "batch": {"kind": "full_discharge", "mode_c_rate": 0.1},
        "forward": {
            "status": "completed", "all_named_events_completed": True,
            "step_results": [dict(step) for step in steps],
        },
    }
    result = try_endpoint_comparison(
        steps, tmp_path, 4, 200,
        {"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert result["status"] == "failed"
    assert "boundary Q discontinuity" in result["error"]

    record_path = tmp_path / "rpt200_batch_18.json"
    npz_path = tmp_path / "rpt200_batch_18_trajectory.npz"
    comparison = persist_interval_batch(
        record, output_dir=tmp_path, name="rpt200_batch_18",
        observation_root=tmp_path, cell_id=4, cycle=200,
        criteria={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert comparison["status"] == "failed"
    assert npz_path.is_file()
    saved = json.loads(record_path.read_text(encoding="utf-8"))
    assert saved["forward"]["status"] == "completed"
    assert saved["endpoint_comparison"]["status"] == "failed"
