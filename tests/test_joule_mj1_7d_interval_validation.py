"""Tests for per-interval endpoint criteria and explicit-scope completion."""

import json

import numpy as np

from calibration.joule_mj1_7d_interval_validation import (
    compare_interval,
    full_interval_keys,
    summarize_intervals,
)


def _curve(offset=0.0):
    return np.linspace(4.2, 2.5, 100) + offset


def _passed_report(cell_id=1, start=100, end=200):
    return compare_interval(
        expected_key=(cell_id, start, end),
        model_start_qv_v=_curve(),
        observed_start_qv_v=_curve(),
        model_end_qv_v=_curve(),
        observed_end_qv_v=_curve(),
        model_start_capacity_ah=3.4,
        observed_start_capacity_ah=3.4,
        model_end_capacity_ah=3.2,
        observed_end_capacity_ah=3.2,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )


def test_start_bias_and_capacity_change_are_reported_but_not_gates():
    report = compare_interval(
        expected_key=(7, 200, 300),
        model_start_qv_v=_curve(0.05),
        observed_start_qv_v=_curve(),
        model_end_qv_v=_curve(0.02),
        observed_end_qv_v=_curve(),
        model_start_capacity_ah=3.3,
        observed_start_capacity_ah=3.0,
        model_end_capacity_ah=3.0,
        observed_end_capacity_ah=2.8,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )

    assert report["status"] == "completed"
    assert report["passed_criteria"] is True
    np.testing.assert_allclose(report["start_qv_rmse_v"], 0.05, atol=1e-12)
    np.testing.assert_allclose(report["start_capacity_relative_error"], 0.1)
    assert report["end_capacity_relative_error"] < 0.10
    np.testing.assert_allclose(report["model_capacity_delta_ah"], -0.3)
    np.testing.assert_allclose(report["observed_capacity_delta_ah"], -0.2)
    np.testing.assert_allclose(report["capacity_delta_abs_error_ah"], 0.1)
    assert len(report["start_qv_error_v"]) == 100
    assert len(report["end_qv_error_v"]) == 100


def test_endpoint_thresholds_apply_to_each_completed_interval():
    report = compare_interval(
        expected_key={"cell_id": 2, "start_rpt_cycle": 300, "end_rpt_cycle": 400},
        model_start_qv_v=_curve(),
        observed_start_qv_v=_curve(),
        model_end_qv_v=_curve(0.031),
        observed_end_qv_v=_curve(),
        model_start_capacity_ah=3.2,
        observed_start_capacity_ah=3.2,
        model_end_capacity_ah=3.2,
        observed_end_capacity_ah=2.9,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )

    assert report["status"] == "completed"
    assert report["passed_criteria"] is False
    assert report["end_qv_rmse_v"] > 0.03
    assert report["end_capacity_relative_error"] > 0.10
    assert set(report["criteria_failures"]) == {
        "end_qv_rmse_v_exceeds_threshold",
        "end_capacity_relative_error_exceeds_threshold",
    }


def test_invalid_numeric_inputs_are_not_passed():
    curve = _curve()
    curve[20] = np.nan
    report = compare_interval(
        expected_key=(3, 100, 200),
        model_start_qv_v=curve,
        observed_start_qv_v=_curve(),
        model_end_qv_v=_curve(),
        observed_end_qv_v=_curve(),
        model_start_capacity_ah=3.2,
        observed_start_capacity_ah=3.2,
        model_end_capacity_ah=3.0,
        observed_end_capacity_ah=3.0,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert report["status"] == "invalid"
    assert report["passed_criteria"] is False
    assert report["failure_reason"]


def test_summary_requires_every_expected_interval_and_does_not_promote_a_local_list():
    expected = [
        (1, 100, 200),
        (1, 200, 300),
        (1, 300, 400),
        (1, 400, 500),
    ]
    completed_pass = _passed_report()
    completed_fail = compare_interval(
        expected_key=expected[1],
        model_start_qv_v=_curve(),
        observed_start_qv_v=_curve(),
        model_end_qv_v=_curve(0.04),
        observed_end_qv_v=_curve(),
        model_start_capacity_ah=3.4,
        observed_start_capacity_ah=3.4,
        model_end_capacity_ah=3.0,
        observed_end_capacity_ah=3.0,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    execution_failure = {
        "cell_id": 1,
        "start_rpt_cycle": 300,
        "end_rpt_cycle": 400,
        "status": "failed",
        "failure_reason": "solver stopped before RPT400",
    }

    report = summarize_intervals(
        expected_keys=expected,
        interval_reports=[completed_pass, completed_fail, execution_failure],
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )

    assert report["expected_count"] == 4
    assert report["completed_count"] == 2
    assert report["passed_count"] == 1
    assert report["criteria_failed_count"] == 1
    assert report["execution_failed_count"] == 1
    assert report["missing_count"] == 1
    assert report["requested_scope_complete"] is False
    assert report["all_cells_intervals_complete"] is False
    assert report["missing_keys"] == [
        {"cell_id": 1, "start_rpt_cycle": 400, "end_rpt_cycle": 500}
    ]
    assert report["execution_failed_keys"][0]["failure_reason"] == "solver stopped before RPT400"
    assert "end_qv_error_v" not in report["intervals"][0]


def test_excluded_data_interval_keeps_reason_and_counts_as_incomplete():
    expected = [(67, 100, 200)]
    excluded = {
        "cell_id": 67,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "status": "excluded",
        "failure_reason": "RPT100 capacity_reset/nonzero_capacity_start; no 11D initial state",
    }
    report = summarize_intervals(
        expected_keys=expected,
        interval_reports=[excluded],
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert report["status"] == "incomplete"
    assert report["excluded_count"] == 1
    assert report["missing_count"] == 1
    assert report["execution_failed_count"] == 0
    assert report["excluded_keys"][0]["failure_reason"] == excluded["failure_reason"]
    assert report["intervals"][0]["status"] == "excluded"
    assert report["requested_scope_complete"] is False


def test_full_scope_status_only_reflects_81_cells_times_four_intervals():
    expected = full_interval_keys()
    records = [_passed_report(cell, start, end) for cell, start, end in expected]
    report = summarize_intervals(
        expected_keys=expected,
        interval_reports=records,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert report["expected_count"] == 324
    assert report["requested_scope_complete"] is True
    assert report["full_scope_requested"] is True
    assert report["all_cells_intervals_complete"] is True
    assert report["parameter_truth_available"] is False
    assert report["scientific_acceptance"] is False


def test_full_scope_is_exact_and_not_inferred_from_count():
    expected = full_interval_keys()
    expected[-1] = (81, 300, 400)  # duplicate key replaces a different full-scope interval
    records = [_passed_report(cell, start, end) for cell, start, end in expected]
    report = summarize_intervals(
        expected_keys=expected,
        interval_reports=records,
        thresholds={"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    )
    assert report["full_scope_requested"] is False
    assert report["all_cells_intervals_complete"] is False


def test_closed_loop_contract_registers_development_thresholds():
    with open("configs/joule_mj1_7d_closed_loop.json", encoding="utf-8") as handle:
        config = json.load(handle)
    validation = config["interval_validation"]
    assert validation["thresholds"] == {
        "qv_rmse_v_max": 0.03,
        "capacity_relative_error_max": 0.10,
    }
    assert validation["qv_points"] == 100


def test_full_cc_cv_loader_combines_cc_and_cv_steps_and_keeps_absolute_capacity(tmp_path):
    from calibration.joule_mj1_7d_interval_validation import _read_batch_qv

    record = {
        "status": "completed",
        "batch": {
            "kind": "full_discharge",
            "mode_c_rate": 0.1,
            "steps": [{"control": "CC"}, {"control": "CV"}],
        },
        "forward": {
            "status": "completed",
            "all_named_events_completed": True,
            "completed_event_count": 2,
            "batch": {
                "kind": "full_discharge",
                "mode_c_rate": 0.1,
                "steps": [{"control": "CC"}, {"control": "CV"}],
            },
            "step_results": [{}, {}],
        },
    }
    (tmp_path / "rpt200_batch_00.json").write_text(json.dumps(record), encoding="utf-8")
    q_cc = np.array([4.0, 5.0, 6.0])
    v_cc = np.array([4.2, 3.6, 2.5])
    q_cv = np.array([np.nextafter(6.0, -np.inf), 6.5, 7.0])
    v_cv = np.array([2.5, 2.5, 2.5])
    np.savez_compressed(
        tmp_path / "rpt200_batch_00_trajectory.npz",
        rpt200_batch_00_step_0_discharge_capacity_ah=q_cc,
        rpt200_batch_00_step_0_terminal_voltage_v=v_cc,
        rpt200_batch_00_step_1_discharge_capacity_ah=q_cv,
        rpt200_batch_00_step_1_terminal_voltage_v=v_cv,
    )

    qv, capacity, boundary = _read_batch_qv(tmp_path, 200)

    np.testing.assert_allclose(capacity, 3.0)
    assert qv.shape == (100,)
    np.testing.assert_allclose(qv[-1], 2.5)
    assert np.all(qv[-10:] == 2.5)
    assert boundary["shared_boundary_count"] == 1
    assert abs(boundary["boundary_q_delta_ah"][0]) <= boundary["tolerance_ah"]


def test_interval_index_cli_writes_scalar_summary_and_error_vectors_separately(
    tmp_path, monkeypatch,
):
    from scripts import joule_mj1_7d_interval_validate as cli

    index_path = tmp_path / "interval_index.json"
    index_path.write_text('{"expected_keys": [[1, 100, 200]], "intervals": []}', encoding="utf-8")
    output = tmp_path / "validation.json"
    detail_path = tmp_path / "validation.details.json"
    monkeypatch.setattr(cli, "load_interval_validation_config", lambda _path: {
        "thresholds": {"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    })
    summary = {
        "status": "complete",
        "expected_count": 1,
        "completed_count": 1,
        "passed_count": 1,
        "missing_count": 0,
        "execution_failed_count": 0,
        "criteria_failed_count": 0,
        "requested_scope_complete": True,
        "all_cells_intervals_complete": False,
        "intervals": [{"cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
                       "status": "completed"}],
    }
    details = [{
        "cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
        "end_qv_error_v": [0.0] * 100,
    }]
    monkeypatch.setattr(cli, "evaluate_interval_index", lambda **_kwargs: (summary, details))

    status = cli.main([
        "--index", str(index_path), "--output", str(output),
    ])

    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    detail_report = json.loads(detail_path.read_text(encoding="utf-8"))
    assert report["requested_scope_complete"] is True
    assert report["all_cells_intervals_complete"] is False
    assert report["details_path"] == str(detail_path)
    assert len(detail_report[0]["end_qv_error_v"]) == 100
