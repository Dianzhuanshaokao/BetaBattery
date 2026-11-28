from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.joule_mj1_mscc_capacity_acceptance import (
    aggregate_endpoint_acceptance,
    aggregate_acceptance,
    build_full_endpoint_roster,
    build_full_interval_roster,
    build_interval_roster,
    calibrate_resolution,
    results_root,
    score_capacity_series,
)


ROOT = Path(__file__).resolve().parents[1]


def _manifest(split: str) -> dict:
    path = results_root() / f"MSCC/joule_mj1_phase2_ablation/eval_manifests/{split}_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_build_interval_rosters_use_adjacent_manifest_endpoints() -> None:
    validation = build_interval_roster(_manifest("validation"), split="validation")
    test = build_interval_roster(_manifest("test"), split="test")
    assert len(validation) == 27
    assert len(test) == 18
    assert {row["cell_id"] for row in test} == {22, 43, 66}
    assert all(row["end_rpt_cycle"] == row["start_rpt_cycle"] + 100 for row in validation + test)
    assert all(len(row["action"]) == 4 for row in validation + test)
    assert sum(row["protocol_source"] == "mdh" for row in validation) == 9
    assert sum(row["protocol_source"] == "mscc" for row in validation) == 18


def _install_checkpoint_fixture(monkeypatch) -> None:
    def resolve(*, cell_id: int, start_rpt_cycle: int, **_kwargs) -> Path | None:
        available = (
            (start_rpt_cycle in (200, 300, 400) and cell_id <= 36)
            or (start_rpt_cycle == 500 and cell_id <= 27)
        )
        return Path(f"/fixture/MSCC/cell_{cell_id}/rpt_{start_rpt_cycle}/endpoint_checkpoint.json") if available else None

    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.resolve_endpoint_checkpoint_path", resolve)


def test_build_full_joule_roster_preserves_missing_checkpoints_and_provenance(monkeypatch) -> None:
    _install_checkpoint_fixture(monkeypatch)
    roster = build_full_interval_roster()
    assert len(roster) == 324
    assert {row["cell_id"] for row in roster} == set(range(1, 82))
    assert {row["start_rpt_cycle"] for row in roster} == {100, 200, 300, 400}
    assert {row["cell_split"] for row in roster} == {"development", "validation", "test"}
    assert {group: sum(row["cell_split"] == group for row in roster) for group in ("development", "validation", "test")} == {
        "development": 57 * 4,
        "validation": 12 * 4,
        "test": 12 * 4,
    }
    assert all(row["end_rpt_cycle"] == row["start_rpt_cycle"] + 100 for row in roster)
    assert all(row["cycles"] == 100 and len(row["action"]) == 4 for row in roster)
    assert all(row["protocol_source"] == "joule_mj1_real_rpt" for row in roster)
    assert all(row["protocol_code"] == "MSCC" for row in roster)
    assert all(row["schedule_source"] == "registered_mdh_to_mscc_action" for row in roster)
    assert all(row["exact_waveform_match"] is False for row in roster)
    assert all(row["source_protocol_code"] in {"M", "D", "H"} for row in roster)
    assert sum(row["checkpoint_path"] is not None for row in roster) == 108
    assert sum(row["checkpoint_path"] is None for row in roster if row["start_rpt_cycle"] == 100) == 81
    assert all(row["checkpoint_status"] == ("available" if row["checkpoint_path"] else "unavailable_checkpoint") for row in roster)
    assert all(row["physical_observation_source"] == "Joule_LG_MJ1_0p1C_RPT" for row in roster)
    assert sum(row["observation_status"] == "ready" for row in roster) == 320
    assert sum(row["observation_status"] == "unavailable_observation" for row in roster) == 4
    missing_obs = {
        (row["cell_id"], row["start_rpt_cycle"], row["end_rpt_cycle"])
        for row in roster
        if row["observation_status"] == "unavailable_observation"
    }
    assert missing_obs == {(67, 100, 200), (74, 100, 200), (75, 100, 200), (78, 100, 200)}
    assert all(
        row["unavailable_observations"] == ["start_observation_qv"]
        for row in roster
        if row["observation_status"] == "unavailable_observation"
    )


def test_build_full_endpoint_roster_retains_missing_qv_and_checkpoint_keys(monkeypatch) -> None:
    _install_checkpoint_fixture(monkeypatch)
    roster = build_full_endpoint_roster()
    assert len(roster) == 405
    assert len({(row["cell_id"], row["rpt_cycle"]) for row in roster}) == 405
    assert sum(row["checkpoint_path"] is not None for row in roster) == 135
    assert {rpt: sum(row["checkpoint_path"] is not None and row["rpt_cycle"] == rpt for row in roster) for rpt in (100, 200, 300, 400, 500)} == {
        100: 0,
        200: 36,
        300: 36,
        400: 36,
        500: 27,
    }
    missing_qv = {
        (row["cell_id"], row["rpt_cycle"])
        for row in roster
        if row["observation_status"] == "unavailable_observation"
    }
    assert missing_qv == {(67, 100), (74, 100), (75, 100), (78, 100)}


def test_endpoint_aggregate_retains_all_405_keys_and_missing_states(monkeypatch, tmp_path: Path) -> None:
    _install_checkpoint_fixture(monkeypatch)
    roster = build_full_endpoint_roster()
    summary = aggregate_endpoint_acceptance(roster=roster, results_root=tmp_path)
    assert summary["total"] == 405
    assert sum(row["status"] == "not_attempted" for row in summary["rows"]) == 135
    assert summary["by_status"] == {
        "not_attempted": 135,
        "unavailable_checkpoint": 266,
        "unavailable_observation": 4,
    }


def test_endpoint_aggregate_rejects_a_wrong_405_key_set(tmp_path: Path) -> None:
    roster = build_full_endpoint_roster()
    roster[0] = {**roster[0], "cell_id": 999}
    with pytest.raises(ValueError, match="key set differs"):
        aggregate_endpoint_acceptance(roster=roster, results_root=tmp_path)


def test_equation_diagnostic_rosters_and_curve_rules_are_fixed():
    from mscc_simulation.equation_diagnostic import (
        ACTION_BY_CODE,
        B0_LOG10,
        LAM_CASES,
        build_equation_diagnostic_roster,
    )
    from scripts.joule_mj1_mscc_equation_diagnostic import (
        _capacity_curve_metrics,
        _group_rate_order,
        _merge_vonkolzenberg_cycle_audits,
        _required_differential_meshes_verified,
    )

    e1 = build_equation_diagnostic_roster("e1_intermediate_lam")
    e3 = build_equation_diagnostic_roster("e3_mixed_sei_reservoir")
    assert len(e1) == len({row["candidate_id"] for row in e1}) == 24
    assert len(e3) == len({row["candidate_id"] for row in e3}) == 24
    assert ACTION_BY_CODE == {
        "M": (0.5, 0.5, 0.5, 0.5),
        "D": (2.0, 2.0, 0.5, 0.5),
        "H": (2.0, 2.0, 1.5, 0.5),
    }
    assert all(row["split"] == "development" for row in e1 + e3)
    assert all(row["exact_waveform_match"] is False for row in e1 + e3)
    assert all(row["allow_outside_registered_7d_prior"] for row in e1)
    for row in e1:
        beta_n, beta_p = row["seven_d_log10"][5], row["seven_d_log10"][4]
        assert (beta_n, beta_p) in LAM_CASES or (beta_n, beta_p) == (-8.0, -8.0)
    assert B0_LOG10[4] == B0_LOG10[5] == -8.0
    assert {row["model_option_overrides"].get("SEI") for row in e3 if row["model_option_overrides"]} == {
        "ec reaction limited",
        "VonKolzenberg2020",
    }

    q = {0: 3.5}
    block = (0.010, 0.020, 0.030, 0.040)
    cursor = q[0]
    for block_index, loss_ah in enumerate(block):
        start_cycle = 25 * block_index
        for offset in range(1, 26):
            q[start_cycle + offset] = cursor - loss_ah * offset / 25.0
        cursor -= loss_ah
    metrics = _capacity_curve_metrics(q)
    assert metrics["finite_101_points"] is True
    assert metrics["L100_mAh"] == pytest.approx(100.0)
    np.testing.assert_allclose(metrics["block_losses_b1_to_b4_mAh"], [10, 20, 30, 40])
    assert metrics["curve_screen_applies"] is True
    assert metrics["curve_screen_pass"] is True
    assert len(metrics["per_cycle_second_differences"]) == 99
    mesh_audit = {
        "mesh_checks": [
            {"domain": domain, "exact_match": True}
            for domain in (
                "negative electrode",
                "separator",
                "positive electrode",
                "negative particle",
                "positive particle",
            )
        ]
    }
    assert _required_differential_meshes_verified(mesh_audit) is True
    mesh_audit["mesh_checks"][0]["exact_match"] = None
    assert _required_differential_meshes_verified(mesh_audit) is False

    incomplete_triplet = [
        {
            "candidate_id": f"candidate-{action}",
            "anchor": "A",
            "action_code": action,
            "seven_d_log10": list(B0_LOG10),
            "model_option_overrides": {},
            "extra_external_reservoir_ul": 0.0,
            "L100_mAh": None if action == "H" else 70.0,
        }
        for action in ("M", "D", "H")
    ]
    rate_check = _group_rate_order(incomplete_triplet)
    assert len(rate_check) == 1
    assert rate_check[0]["status"] == "incomplete_missing_capacity"
    assert rate_check[0]["missing_actions"] == ["H"]
    assert rate_check[0]["pass"] is False

    segment_audit = {
        "status": "completed",
        "domains": [
            {
                "domain": "planar",
                "migration_numerator_min": 1.2,
                "migration_denominator_min": 2.0,
                "j_sei_local_min_a_m2": -2e-5,
                "j_sei_local_max_a_m2": -1e-6,
                "nonfinite_values": False,
                "nonpositive_migration_denominator": False,
                "reverse_sei_growth": False,
            },
            {
                "domain": "cracks",
                "migration_numerator_min": 1.1,
                "migration_denominator_min": 1.9,
                "j_sei_local_min_a_m2": -3e-5,
                "j_sei_local_max_a_m2": -2e-6,
                "nonfinite_values": False,
                "nonpositive_migration_denominator": False,
                "reverse_sei_growth": False,
            },
        ],
    }
    failed_segment = {
        **segment_audit,
        "status": "candidate_failure",
        "domains": [
            {**segment_audit["domains"][0], "migration_denominator_min": -0.1},
            {**segment_audit["domains"][1], "reverse_sei_growth": True},
        ],
        "failure_reasons": ["nonpositive denominator and reverse growth"],
    }
    merged = _merge_vonkolzenberg_cycle_audits(
        1,
        [("cc_10_20", segment_audit), ("return_discharge", failed_segment)],
    )
    assert merged["status"] == "candidate_failure"
    assert merged["domains"]["planar"]["migration_denominator_min"] == pytest.approx(-0.1)
    assert merged["domains"]["cracks"]["reverse_sei_growth"] is True


def test_equation_diagnostic_run_task_builds_candidate_metadata_before_call(
    monkeypatch, tmp_path: Path
) -> None:
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    qv_path = tmp_path / "observation_qv.npy"
    np.save(qv_path, np.column_stack((np.linspace(0, 0.9, 100), np.linspace(1, 0, 100))).astype(np.float32))
    captured = {}

    def fake_runner(**kwargs):
        captured.update(kwargs)
        return {"status": "completed", "continuation": {"status": "completed", "completed_cycles": 1}}

    import mscc_simulation.arbitrary_rpt_runner as runner
    monkeypatch.setattr(runner, "run_mscc_from_rpt", fake_runner)
    row = {
        "candidate_id": "unit-e1",
        "track": "e1_intermediate_lam",
        "anchor": "A",
        "cell_id": 9,
        "start_rpt_cycle": 200,
        "action_code": "M",
        "action": [0.5, 0.5, 0.5, 0.5],
        "seven_d_log10": [-17.0, -4.522879, -5.60206, -8.60206, -8.0, -6.56, -20.0],
        "anchor_source": {
            "checkpoint_path": str(tmp_path / "checkpoint.json"),
            "observation_qv_path": str(qv_path),
            "source_inputs_path": str(tmp_path / "inputs.json"),
            "end_rpt_cycle": 300,
            "eleven_d_info": {
                "model_dir": str(tmp_path / "model"),
                "eleven_d_mode": "in_domain_medoid",
                "sampling_coordinates_11d": [0.0] * 11,
                "draw_count": 64,
                "draw_index": 0,
                "effective_seed": 3,
                "seed_mode": "per_endpoint_hash",
            },
        },
        "allow_outside_registered_7d_prior": True,
    }
    spec = diagnostic.equation_diagnostic_from_row(row)
    result = diagnostic._run_candidate(
        row=row,
        task_dir=tmp_path / "task",
        project_root=ROOT,
        results_path=tmp_path,
        data_path=tmp_path,
        cycles=1,
        full_acceptance=False,
    )
    assert result["status"] == "completed"
    assert captured["equation_diagnostic"].candidate_id == "unit-e1"
    assert captured["seven_d_inferer"]()["seven_d_log10"] == row["seven_d_log10"]
    assert captured["allow_outside_registered_7d_prior"] is True
    assert spec.as_record()["allow_outside_registered_7d_prior"] is True


def test_full_interval_aggregate_rejects_a_wrong_324_key_set(tmp_path: Path) -> None:
    roster = build_full_interval_roster()
    roster[0] = {**roster[0], "cell_id": 999}
    with pytest.raises(ValueError, match="registered 81.*scope"):
        aggregate_acceptance(roster=roster, results_root=tmp_path, resolution_ah=0.0)


def test_fit_replay_defers_terminal_scoring_until_every_candidate_is_terminal(
    monkeypatch, tmp_path: Path
) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    def fail_if_scored(**_kwargs):
        raise AssertionError("terminal reference scoring ran before the fixed pool ended")

    monkeypatch.setattr(acceptance, "score_capacity_series", fail_if_scored)
    roster = {
        "interval": {
            "cell_id": 5,
            "cell_split": "validation",
            "start_rpt_cycle": 200,
            "end_rpt_cycle": 300,
            "action": [1.0, 1.0, 1.0, 0.75],
            "cycles": 100,
        },
        "candidates": [
            {
                "candidate_id": 1200,
                "theta_log10": [-18.0, -4.5, -7.0, -10.0, -16.0, -11.0, -22.0],
            }
        ],
    }
    summary = acceptance.aggregate_fit_replay_candidates(
        candidate_roster=roster,
        candidate_results_root=tmp_path / "candidates",
        summary_output=tmp_path / "summary.json",
        posterior_output=tmp_path / "posterior.json",
    )

    assert summary["candidate_pool_terminal"] is False
    assert summary["posterior_status"] == "incomplete_candidate_pool"
    assert summary["rows"][0]["status"] == "not_attempted"
    assert (tmp_path / "summary.json").is_file()
    assert not (tmp_path / "posterior.json").exists()


def test_endpoint_reload_records_rpt100_without_native_checkpoint(tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import run_one_endpoint_reload

    row = next(
        entry
        for entry in build_full_endpoint_roster()
        if entry["cell_id"] == 1 and entry["rpt_cycle"] == 100
    )
    result = run_one_endpoint_reload(roster_entry=row, output_dir=tmp_path / "rpt100")
    assert result["status"] == "not_attempted_missing_checkpoint"
    assert result["checkpoint_path"] is None
    assert (tmp_path / "rpt100" / "endpoint_reload_result.json").is_file()


def _write_qv(path: Path, capacity_ah: float) -> None:
    qv = np.zeros((100, 2), dtype=np.float32)
    qv[:, 0] = np.linspace(0.0, capacity_ah / 3.5, 100)
    qv[:, 1] = np.linspace(1.0, 0.0, 100)
    np.save(path, qv)


def _write_result(root: Path, *, q_start: float, q_end: float, reload_q: float, q100: float) -> None:
    root.mkdir(parents=True)
    series = [q_start - (q_start - q100) * i / 100.0 for i in range(101)]
    measured = [
        {"measurements": [{"status": "completed", "discharge_capacity_ah": value}]}
        for value in series
    ]
    (root / "capacity_measurement_summary.json").write_text(
        json.dumps({"status": "completed", "expected_points": 101, "series": measured}),
        encoding="utf-8",
    )
    (root / "reload.json").write_text(json.dumps({"reload_capacity_ah": reload_q}), encoding="utf-8")
    (root / "terminal_nominal_rpt.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "discharge_capacity_ah": q_end,
            }
        ),
        encoding="utf-8",
    )
    (root / "acceptance_metadata.json").write_text(
        json.dumps(
            {
                "diagnostic": False,
                "fit_replay_candidate": False,
                "seven_d": {
                    "inference_kind": "holdout_prediction",
                    "seven_d_role": "holdout_frozen_prediction_draw",
                    "terminal_observation_used": False,
                    "fit_replay_only": False,
                },
            }
        ),
        encoding="utf-8",
    )


def _row(tmp_path: Path) -> dict:
    start = tmp_path / "start.npy"
    end = tmp_path / "end.npy"
    _write_qv(start, 3.0)
    _write_qv(end, 2.99)
    checkpoint = tmp_path / "native_endpoint_checkpoint.json"
    checkpoint.write_text(
        json.dumps({"cell_id": 5, "rpt_cycle": 200, "seven_d_log10_values": [-18.0, -4.5, -7.0, -10.0, -16.0, -11.0, -22.0]}),
        encoding="utf-8",
    )
    return {
        "slug": "mscc_cell_5_rpt_200_300",
        "split": "validation",
        "cell_id": 5,
        "protocol_source": "mscc",
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "cycles": 100,
        "action": [1.0, 1.0, 1.0, 0.75],
        "checkpoint_path": str(checkpoint),
        "start_observation_qv_path": str(start),
        "end_observation_qv_path": str(end),
    }


def _write_posterior(path: Path, row: dict, *, terminal_used: bool = True) -> Path:
    path.write_text(
        json.dumps(
            {
                "cell_id": row["cell_id"],
                "start_rpt_cycle": row["start_rpt_cycle"],
                "end_rpt_cycle": row["end_rpt_cycle"],
                "action": row["action"],
                "theta_log10": [-18.0, -4.5, -7.0, -10.0, -16.0, -11.0, -22.0],
                "parameter_source": "posterior_draw",
                "inference_kind": "same_interval_fit_replay" if terminal_used else "holdout_prediction",
                "seven_d_role": "same_interval_fit_posterior_draw" if terminal_used else "holdout_frozen_prediction_draw",
                "terminal_observation_used": terminal_used,
                "fit_replay_only": terminal_used,
                "draw_index": 0,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_resolution_calibration_and_interval_scoring(tmp_path: Path) -> None:
    duplicate_a = tmp_path / "a"
    duplicate_b = tmp_path / "b"
    _write_result(duplicate_a, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    _write_result(duplicate_b, q_start=3.0002, q_end=2.99, reload_q=3.0002, q100=2.9902)
    resolution = calibrate_resolution(mdh_dir=duplicate_a, mscc_dir=duplicate_b)
    assert resolution["mdh"]["cycle_0"]["repeat_count"] == 1
    assert resolution["resolution_ah"] == pytest.approx(0.0)

    row = _row(tmp_path)
    result = score_capacity_series(
        roster_entry=row,
        result_dir=duplicate_a,
        resolution_ah=float(resolution["resolution_ah"]),
    )
    assert result["accepted"] is True
    assert result["reload_pass"] is True
    assert result["endpoint_pass"] is True
    assert result["monotonic_pass"] is True
    assert result["decreasing_pass"] is True


def test_resolution_calibration_reads_summary_repeat_values(tmp_path: Path) -> None:
    mdh_dir = tmp_path / "mdh"
    mscc_dir = tmp_path / "mscc"
    mdh_dir.mkdir()
    mscc_dir.mkdir()
    mdh_series = [
        {"cycle_number": i, "discharge_capacity_values_ah": [3.1 - 0.001 * i, 3.1 - 0.001 * i]}
        for i in range(101)
    ]
    mscc_series = [
        {
            "cycle_number": i,
            "discharge_capacity_values_ah": (
                [3.2, 3.20005] if i == 100 else [3.21 - 0.0001 * i, 3.21 - 0.0001 * i]
            ),
        }
        for i in range(101)
    ]
    (mdh_dir / "capacity_measurement_summary.json").write_text(
        json.dumps({"series": mdh_series}), encoding="utf-8"
    )
    (mscc_dir / "capacity_measurement_summary.json").write_text(
        json.dumps({"series": mscc_series}), encoding="utf-8"
    )
    resolution = calibrate_resolution(mdh_dir=mdh_dir, mscc_dir=mscc_dir)
    assert resolution["mdh"]["cycle_0"]["repeat_count"] == 2
    assert resolution["mscc"]["cycle_100"]["repeat_count"] == 2
    assert resolution["resolution_ah"] == pytest.approx(0.00005)


def test_score_requires_complete_trace_and_strict_capacity_bound(tmp_path: Path) -> None:
    row = _row(tmp_path)
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "capacity_series.json").write_text(json.dumps({"capacity_series": [3.0] * 101}), encoding="utf-8")
    (incomplete / "reload.json").write_text(json.dumps({"reload_capacity_ah": 3.006}), encoding="utf-8")
    (incomplete / "terminal_nominal_rpt.json").write_text(json.dumps({"discharge_capacity_ah": 2.99}), encoding="utf-8")
    (incomplete / "acceptance_metadata.json").write_text(
        json.dumps(
            {
                "diagnostic": False,
                "fit_replay_candidate": False,
                "seven_d": {
                    "inference_kind": "holdout_prediction",
                    "seven_d_role": "holdout_frozen_prediction_draw",
                    "terminal_observation_used": False,
                    "fit_replay_only": False,
                },
            }
        ),
        encoding="utf-8",
    )
    result = score_capacity_series(roster_entry=row, result_dir=incomplete, resolution_ah=1.0e-6)
    assert result["reload_pass"] is False
    assert result["decreasing_pass"] is False
    assert result["accepted"] is False


def test_score_rejects_terminal_mismatch_and_incomplete_rpt(tmp_path: Path) -> None:
    row = _row(tmp_path)
    result_dir = tmp_path / "terminal_mismatch"
    _write_result(result_dir, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    terminal = json.loads((result_dir / "terminal_nominal_rpt.json").read_text(encoding="utf-8"))
    terminal["discharge_capacity_ah"] = 2.9900001
    (result_dir / "terminal_nominal_rpt.json").write_text(json.dumps(terminal), encoding="utf-8")
    result = score_capacity_series(roster_entry=row, result_dir=result_dir, resolution_ah=0.0)
    assert result["q100_terminal_match"] is False
    assert result["endpoint_pass"] is False
    assert result["accepted"] is False

    terminal["discharge_capacity_ah"] = 2.99
    terminal["full_rpt_protocol_complete"] = False
    (result_dir / "terminal_nominal_rpt.json").write_text(json.dumps(terminal), encoding="utf-8")
    result = score_capacity_series(roster_entry=row, result_dir=result_dir, resolution_ah=0.0)
    assert result["endpoint_pass"] is False

    terminal["discharge_capacity_ah"] = 2.985
    (result_dir / "terminal_nominal_rpt.json").write_text(json.dumps(terminal), encoding="utf-8")
    reload = json.loads((result_dir / "reload.json").read_text(encoding="utf-8"))
    reload["reload_capacity_ah"] = 3.0051
    (result_dir / "reload.json").write_text(json.dumps(reload), encoding="utf-8")
    result = score_capacity_series(roster_entry=row, result_dir=result_dir, resolution_ah=0.0)
    assert result["reload_pass"] is False
    assert result["endpoint_pass"] is False

    from mscc_simulation.capacity_metrics import passes_capacity_tolerance

    assert passes_capacity_tolerance(3.005, 3.0) is False


def test_run_one_opens_only_start_qv_and_uses_fixed_draw_zero(monkeypatch, tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"status": "dry_run_ready"}

    posterior_path = tmp_path / "seven_d_posterior.json"
    posterior_path.write_text(
        json.dumps(
            {
                "cell_id": row["cell_id"],
                "start_rpt_cycle": 200,
                "end_rpt_cycle": 300,
                "action": row["action"],
                "theta_log10": [-18.0, -4.5, -7.0, -10.0, -16.0, -11.0, -22.0],
                "parameter_source": "posterior_draw",
                "inference_kind": "same_interval_fit_replay",
                "seven_d_role": "same_interval_fit_posterior_draw",
                "terminal_observation_used": True,
                "draw_index": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.run_mscc_from_rpt", fake_run)
    result = acceptance.run_one_interval(
        roster_entry=row,
        output_dir=tmp_path / "forward",
        seven_d_posterior_path=posterior_path,
        capacity_measurement_repeats=2,
        diagnostic=True,
    )
    assert result["status"] == "dry_run_ready"
    assert captured["start_rpt_cycle"] == 200
    assert captured["end_rpt_cycle"] == 300
    assert captured["cycles"] == 100
    assert captured["action"] == tuple(row["action"])
    assert "checkpoint_path" in captured
    assert "initial_checkpoint_path" not in captured
    assert captured["eleven_d_draw_count"] == 1
    assert captured["eleven_d_seed"] == 0
    assert captured["seed"] == 0
    assert captured["seven_d_source"] == "explicit"
    assert captured["seven_d_log10"] is None
    assert captured["seven_d_inferer"]()["seven_d_role"] == "same_interval_fit_posterior_draw"
    assert captured["run_terminal_nominal_rpt"] is True
    assert captured["export_terminal_rpt_checkpoint"] is True
    assert captured["stop_after_reload_capacity_check"] is False
    assert captured["run_per_cycle_capacity_measurement"] is True
    assert captured["capacity_measurement_repeats"] == 2
    assert captured["require_reload_capacity_within_5mah"] is False
    assert captured["protocol_metadata_only"] is True
    assert "end_observation_qv" not in captured


def test_run_one_refuses_existing_output_before_solver(monkeypatch, tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    output_dir = tmp_path / "existing_forward"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel.json"
    sentinel.write_text("keep", encoding="utf-8")
    posterior_path = _write_posterior(tmp_path / "posterior.json", row)

    def fail_if_called(**_kwargs):
        raise AssertionError("solver must not run for an existing output directory")

    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.run_mscc_from_rpt", fail_if_called)
    with pytest.raises(FileExistsError, match="existing interval output"):
        acceptance.run_one_interval(
            roster_entry=row,
            output_dir=output_dir,
            seven_d_posterior_path=posterior_path,
            dry_run=False,
        )
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_holdout_7d_posterior_must_not_use_terminal_observation(tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _load_interval_seven_d_posterior

    row = _row(tmp_path)
    row["cell_id"] = 22
    row["split"] = "test"
    leaked = _write_posterior(tmp_path / "leaked.json", row, terminal_used=True)
    with pytest.raises(ValueError, match="terminal observation|fit_replay_only"):
        _load_interval_seven_d_posterior(leaked, roster_entry=row)
    held_out = _write_posterior(tmp_path / "held_out.json", row, terminal_used=False)
    theta, metadata = _load_interval_seven_d_posterior(held_out, roster_entry=row)
    assert len(theta) == 7
    assert metadata["inference_kind"] == "holdout_prediction"
    assert metadata["terminal_observation_used"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "boolean_draw_index",
        "nonzero_draw_index",
        "float_draw_index",
        "conflicting_cell_split",
        "missing_fit_replay_only",
        "integer_fit_replay_only",
        "none_fit_replay_only",
        "out_of_support",
    ],
)
def test_holdout_7d_posterior_requires_fixed_draw_zero_and_registered_support(
    tmp_path: Path, mutation: str
) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _load_interval_seven_d_posterior

    row = _row(tmp_path)
    payload_path = _write_posterior(tmp_path / "posterior.json", row, terminal_used=False)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    if mutation == "boolean_draw_index":
        payload["draw_index"] = True
    elif mutation == "nonzero_draw_index":
        payload["draw_index"] = 1
    elif mutation == "float_draw_index":
        payload["draw_index"] = 0.0
    elif mutation == "conflicting_cell_split":
        payload["cell_split"] = "test"
    elif mutation == "missing_fit_replay_only":
        payload.pop("fit_replay_only")
    elif mutation == "integer_fit_replay_only":
        payload["fit_replay_only"] = 0
    elif mutation == "none_fit_replay_only":
        payload["fit_replay_only"] = None
    else:
        payload["theta_log10"][0] = -21.0
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    match = (
        "outside the registered 7D prior support"
        if mutation == "out_of_support"
        else "cell_split|draw_index|fit_replay_only"
    )
    with pytest.raises(ValueError, match=match):
        _load_interval_seven_d_posterior(payload_path, roster_entry=row)


def test_run_one_rejects_unavailable_canonical_checkpoint(monkeypatch, tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    row["split"] = "all"
    row["cell_id"] = 81
    row["start_rpt_cycle"] = 100
    row["end_rpt_cycle"] = 200
    row["checkpoint_path"] = None
    with pytest.raises(FileNotFoundError, match="native start checkpoint"):
        acceptance.run_one_interval(
            roster_entry=row,
            output_dir=tmp_path / "forward",
            diagnostic=True,
            dry_run=True,
        )

    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"status": "dry_run_ready"}

    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.run_mscc_from_rpt", fake_run)
    override_ckpt = tmp_path / "override_checkpoint.json"
    posterior_path = _write_posterior(tmp_path / "posterior.json", row)
    result = acceptance.run_one_interval(
        roster_entry=row,
        output_dir=tmp_path / "forward",
        checkpoint_path_override=override_ckpt,
        seven_d_posterior_path=posterior_path,
        diagnostic=True,
        dry_run=True,
    )
    assert result["status"] == "dry_run_ready"
    assert captured["checkpoint_path"] == override_ckpt.resolve()


def test_all_roster_test_cell_consumes_cell_split_release_gate(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    row["split"] = "all"
    row["cell_id"] = 22
    with pytest.raises(RuntimeError, match="requires"):
        acceptance.run_one_interval(
            roster_entry=row,
            output_dir=tmp_path / "forward",
            dry_run=True,
            diagnostic=False,
        )


def test_validation_run_requires_independent_reload_artifact(monkeypatch, tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"status": "dry_run_ready"}

    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.run_mscc_from_rpt", fake_run)
    fit_replay_posterior = _write_posterior(tmp_path / "fit_posterior.json", row, terminal_used=True)
    with pytest.raises(ValueError, match="non-diagnostic validation run requires a zero-leakage holdout_prediction"):
        acceptance.run_one_interval(
            roster_entry=row,
            output_dir=tmp_path / "forward_rejected",
            seven_d_posterior_path=fit_replay_posterior,
            diagnostic=False,
            dry_run=True,
        )
    posterior_path = _write_posterior(tmp_path / "posterior.json", row, terminal_used=False)
    result = acceptance.run_one_interval(
        roster_entry=row,
        output_dir=tmp_path / "forward",
        seven_d_posterior_path=posterior_path,
        diagnostic=False,
        dry_run=True,
    )
    assert result["status"] == "dry_run_ready"
    assert captured["require_reload_capacity_within_5mah"] is True


def test_official_score_rejects_persisted_diagnostic_result(tmp_path: Path) -> None:
    row = _row(tmp_path)
    result_dir = tmp_path / "diagnostic"
    _write_result(result_dir, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    (result_dir / "acceptance_metadata.json").write_text(
        json.dumps({"diagnostic": True}), encoding="utf-8"
    )
    result = score_capacity_series(roster_entry=row, result_dir=result_dir, resolution_ah=0.0)
    assert result["status"] == "diagnostic_result_rejected"
    assert result["accepted"] is False

    leaked_val = tmp_path / "leaked_val"
    _write_result(leaked_val, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    (leaked_val / "acceptance_metadata.json").write_text(
        json.dumps(
            {
                "diagnostic": False,
                "seven_d": {
                    "inference_kind": "same_interval_fit_replay",
                    "terminal_observation_used": True,
                    "fit_replay_only": True,
                },
            }
        ),
        encoding="utf-8",
    )
    leaked_score = score_capacity_series(roster_entry=row, result_dir=leaked_val, resolution_ah=0.0)
    assert leaked_score["status"] == "terminal_conditioned_fit_replay_rejected"
    assert leaked_score["accepted"] is False
    diag_leaked_score = score_capacity_series(
        roster_entry=row, result_dir=leaked_val, resolution_ah=0.0, diagnostic=True
    )
    assert diag_leaked_score["accepted"] is True

    missing = tmp_path / "missing"
    missing.mkdir()
    result = score_capacity_series(roster_entry=row, result_dir=missing, resolution_ah=1.0e-6)
    assert result["status"] == "missing_capacity_series"
    assert result["accepted"] is False


@pytest.mark.parametrize(("cell_id", "split"), [(5, "validation"), (22, "test")])
@pytest.mark.parametrize(
    "metadata_mutation",
    ["missing_metadata", "missing_seven_d", "terminal_zero", "terminal_none"],
)
def test_holdout_score_fails_closed_on_missing_or_malformed_metadata(
    tmp_path: Path, cell_id: int, split: str, metadata_mutation: str
) -> None:
    row = _row(tmp_path)
    row["cell_id"] = cell_id
    row["split"] = split
    result_dir = tmp_path / f"{split}_{metadata_mutation}"
    _write_result(result_dir, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    metadata_path = result_dir / "acceptance_metadata.json"
    if metadata_mutation == "missing_metadata":
        metadata_path.unlink()
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_mutation == "missing_seven_d":
            metadata.pop("seven_d")
        elif metadata_mutation == "terminal_zero":
            metadata["seven_d"]["terminal_observation_used"] = 0
        else:
            metadata["seven_d"]["terminal_observation_used"] = None
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    result = score_capacity_series(
        roster_entry=row,
        result_dir=result_dir,
        resolution_ah=0.0,
        diagnostic=False,
    )
    expected_status = (
        "missing_acceptance_metadata_rejected"
        if metadata_mutation == "missing_metadata"
        else "terminal_conditioned_fit_replay_rejected"
    )
    assert result["status"] == expected_status
    assert result["accepted"] is False


def test_validation_score_rejects_continuation_and_hot_reload_without_metadata(
    tmp_path: Path,
) -> None:
    row = _row(tmp_path)
    result_dir = tmp_path / "continuation_without_metadata"
    result_dir.mkdir()
    (result_dir / "continuation_summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "capacity_series": [3.0 - 0.0001 * index for index in range(101)],
            }
        ),
        encoding="utf-8",
    )
    (result_dir / "hot_reload.json").write_text(
        json.dumps({"reload_capacity_ah": 3.0}), encoding="utf-8"
    )

    result = score_capacity_series(
        roster_entry=row,
        result_dir=result_dir,
        resolution_ah=0.0,
        diagnostic=False,
    )

    assert result["status"] == "missing_acceptance_metadata_rejected"
    assert result["accepted"] is False


def test_cell_split_is_canonical_and_rejects_unknown_or_mismatched_ids() -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _canonical_cell_split, _roster_cell_split

    assert _canonical_cell_split(5) == "validation"
    assert _canonical_cell_split(22) == "test"
    with pytest.raises(ValueError, match="not in the registered cell split"):
        _canonical_cell_split(999)
    with pytest.raises(ValueError, match="does not match registered split"):
        _roster_cell_split({"cell_id": 5, "cell_split": "development"})


def test_holdout_requires_validation_release_gate(tmp_path: Path) -> None:
    row = _row(tmp_path)
    row["split"] = "test"
    row["cell_id"] = 22
    with pytest.raises(RuntimeError, match="requires"):
        aggregate_acceptance(
            roster=[row],
            results_root=tmp_path,
            resolution_ah=1.0e-6,
            release_artifacts=None,
        )
    model = tmp_path / "model"
    model.mkdir()
    (model / "estimator.pt").write_bytes(b"model")
    (model / "estimator_spec.json").write_text("{}", encoding="utf-8")
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))
    validation_cells = split["cell_ids"]["validation"]
    test_cells = split["cell_ids"]["test"]
    artifact_rows = {
        "forward_validation": [
            {
                "cell_id": cell,
                "start_rpt_cycle": start,
                "end_rpt_cycle": start + 100,
                "accepted": True,
                "status": "completed",
                "selected_model_dir": str(model),
            }
            for cell in validation_cells
            for start in (100, 200, 300, 400)
        ],
        "reload_validation": [
            {
                "cell_id": cell,
                "rpt_cycle": rpt,
                "accepted": True,
                "status": "completed",
                "model_dir": str(model),
            }
            for cell in validation_cells
            for rpt in (100, 200, 300, 400, 500)
        ],
        "reload_test": [
            {
                "cell_id": cell,
                "rpt_cycle": rpt,
                "accepted": True,
                "status": "completed",
                "model_dir": str(model),
            }
            for cell in test_cells
            for rpt in (100, 200, 300, 400, 500)
        ],
    }
    artifacts = {}
    for name, rows in artifact_rows.items():
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "release_ready": True,
                    "model_attribution_verified": True,
                    "accepted": len(rows),
                    "rows": rows,
                    "model_dir": str(model),
                }
            ),
            encoding="utf-8",
        )
        artifacts[name] = path
    result_dir = tmp_path / row["slug"]
    _write_result(result_dir, q_start=3.0, q_end=2.99, reload_q=3.0, q100=2.99)
    summary = aggregate_acceptance(
        roster=[row],
        results_root=tmp_path,
        resolution_ah=0.0,
        release_artifacts=artifacts,
        model_dir=model,
    )
    assert summary["selected_model_dir"] == str(model.resolve())
    assert summary["rows"][0]["accepted"] is True

    from scripts.joule_mj1_mscc_capacity_acceptance import _require_test_release_artifacts

    other_model = tmp_path / "other_model"
    other_model.mkdir()
    original = json.loads(artifacts["forward_validation"].read_text(encoding="utf-8"))
    invalid_artifacts = [
        ("release_ready", lambda payload: payload.pop("release_ready")),
        ("missing_attribution_flag", lambda payload: payload.pop("model_attribution_verified")),
        ("missing_row_model", lambda payload: payload["rows"][0].pop("selected_model_dir")),
        (
            "conflicting_row_model_fields",
            lambda payload: payload["rows"][0].update(
                model_dir=str(model), selected_model_dir=str(other_model)
            ),
        ),
        ("payload_diagnostic_zero", lambda payload: payload.update(diagnostic=0)),
        ("row_accepted", lambda payload: payload["rows"][0].pop("accepted")),
        ("row_status", lambda payload: payload["rows"][0].update(status="forward_failed")),
        ("row_diagnostic", lambda payload: payload["rows"][0].update(diagnostic=True)),
        ("row_diagnostic_integer", lambda payload: payload["rows"][0].update(diagnostic=1)),
        ("row_diagnostic_string", lambda payload: payload["rows"][0].update(diagnostic="true")),
    ]
    for label, mutate in invalid_artifacts:
        invalid = json.loads(json.dumps(original))
        mutate(invalid)
        artifacts["forward_validation"].write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(
            RuntimeError,
            match="complete|release_ready|accepted|incomplete|diagnostic|attribution|model",
        ):
            _require_test_release_artifacts(release_artifacts=artifacts, model_dir=model)
    artifacts["forward_validation"].write_text(json.dumps(original), encoding="utf-8")


def test_eleven_d_seed_flag_forwards_and_rejects_mismatched_evidence(monkeypatch, tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_capacity_acceptance as acceptance

    row = _row(tmp_path)
    row["cell_id"] = 1
    row["cell_split"] = "development"
    row["split"] = "all"
    checkpoint_payload = json.loads(Path(row["checkpoint_path"]).read_text(encoding="utf-8"))
    checkpoint_payload["cell_id"] = 1
    Path(row["checkpoint_path"]).write_text(json.dumps(checkpoint_payload), encoding="utf-8")
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps({"intervals": [row]}), encoding="utf-8")
    ep_roster_path = tmp_path / "endpoint_roster.json"
    ep_roster_path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "slug": "cell1_rpt200",
                        "cell_id": 1,
                        "rpt_cycle": 200,
                        "cell_split": "development",
                        "protocol_history": "M",
                        "checkpoint_path": str(row["checkpoint_path"]),
                        "observation_qv_path": str(row["start_observation_qv_path"]),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    posterior_path = _write_posterior(tmp_path / "posterior.json", row)
    captured_calls: list[dict] = []

    def fake_run(**kwargs):
        captured_calls.append(dict(kwargs))
        return {"status": "dry_run_ready"}

    monkeypatch.setattr("mscc_simulation.arbitrary_rpt_runner.run_mscc_from_rpt", fake_run)
    rc_one = acceptance.main(
        [
            "run-one",
            "--roster",
            str(roster_path),
            "--index",
            "0",
            "--seven-d-posterior",
            str(posterior_path),
            "--eleven-d-seed",
            "1106",
            "--diagnostic",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out_one"),
        ]
    )
    rc_ep = acceptance.main(
        [
            "run-endpoint",
            "--roster",
            str(ep_roster_path),
            "--index",
            "0",
            "--eleven-d-seed",
            "1106",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out_ep"),
        ]
    )
    assert rc_one == 0 and rc_ep == 0
    assert [call["eleven_d_seed"] for call in captured_calls] == [1106, 1106]

    ckpt_resolved = tmp_path / "resolved_ckpt.json"
    ckpt_resolved.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "mscc_simulation.arbitrary_rpt_runner.resolve_endpoint_checkpoint_path",
        lambda **_kw: ckpt_resolved,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "estimator.pt").write_bytes(b"pt")
    (model_dir / "estimator_spec.json").write_text("{}", encoding="utf-8")
    ev_dir = tmp_path / "ep_ev"
    ev_dir.mkdir()
    (ev_dir / "endpoint_reload_result.json").write_text(
        json.dumps(
            {
                "cell_id": 1,
                "rpt_cycle": 200,
                "status": "completed",
                "accepted": True,
                "reload_capacity_error_ah": -0.001,
                "checkpoint_path": str(ckpt_resolved),
            }
        ),
        encoding="utf-8",
    )
    ev_dir_base = {
        "draw_start_11d": {
            "draw_index": 0,
            "seed": 0,
            "sampling_coordinates_11d": [0.0] * 11,
            "model_dir": str(model_dir),
            "summary_role": "bounded_posterior_draw",
        }
    }
    (ev_dir / "inputs.json").write_text(json.dumps(ev_dir_base), encoding="utf-8")
    row_fit = dict(row, source_protocol_history="MMMM", cell_split="development")
    with pytest.raises(ValueError, match="seed 1106"):
        acceptance._load_passing_11d_endpoint_draw(
            ev_dir,
            interval=row_fit,
            expected_eleven_d_seed=1106,
        )
    ev_dir_base["draw_start_11d"]["seed"] = 1106
    (ev_dir / "inputs.json").write_text(json.dumps(ev_dir_base), encoding="utf-8")
    info, resolved = acceptance._load_passing_11d_endpoint_draw(
        ev_dir,
        interval=row_fit,
        expected_eleven_d_seed=1106,
    )
    assert info["seed"] == 1106
    assert resolved == ckpt_resolved


# --- Issue #30 P1: canonical split, results-root priority, provenance, projections ---

_SYNTHETIC_RPT_CAPACITY_AH = {100: 3.01, 200: 3.00, 300: 2.99, 400: 2.98, 500: 2.97}

_EXPECTED_TEST_EXPOSURE = {
    22: ["phase1_rpt200_observation_residual_search", "phase2_mscc_chain_and_mdh_checkpoints"],
    43: ["phase2_mscc_chain_and_mdh_checkpoints"],
    66: ["phase2_mscc_chain_and_mdh_checkpoints"],
}


def _registered_validation_cells() -> set[int]:
    split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))
    return {int(value) for value in split["cell_ids"]["validation"]}


def _synthetic_endpoint_roster(*, checkpointed_cells: set[int] | None = None) -> list[dict]:
    from scripts.joule_mj1_mscc_capacity_acceptance import RPT_CYCLES, _canonical_cell_split

    available_cells = set(checkpointed_cells or ())
    rows: list[dict] = []
    for cell in range(1, 82):
        for rpt in RPT_CYCLES:
            available = cell in available_cells
            rows.append(
                {
                    "slug": f"joule_mj1_cell_{cell}_rpt_{rpt}",
                    "split": "all",
                    "cell_id": cell,
                    "cell_split": _canonical_cell_split(cell),
                    "rpt_cycle": rpt,
                    "checkpoint_path": (
                        f"/fixture/MSCC/cell_{cell}/rpt_{rpt}/endpoint_checkpoint.json"
                        if available
                        else None
                    ),
                    "checkpoint_status": "available" if available else "unavailable_checkpoint",
                    "observation_status": "ready",
                    "observation_qv_path": f"/fixture/obs/cell_{cell}_rpt_{rpt}.npy",
                }
            )
    return rows


def _write_endpoint_results(
    root: Path,
    roster: list[dict],
    *,
    cells: set[int],
    model_dir: Path | None = None,
) -> None:
    for entry in roster:
        if int(entry["cell_id"]) not in cells:
            continue
        target = root / str(entry["slug"])
        target.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "cell_id": int(entry["cell_id"]),
            "rpt_cycle": int(entry["rpt_cycle"]),
            "status": "completed",
            "accepted": True,
            "reload_capacity_error_ah": 0.0,
        }
        if model_dir is not None:
            payload["model_dir"] = str(model_dir)
        (target / "endpoint_reload_result.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )


def _synthetic_interval_roster(tmp_path: Path) -> list[dict]:
    from scripts.joule_mj1_mscc_capacity_acceptance import _canonical_cell_split

    obs = tmp_path / "synthetic_obs"
    obs.mkdir(parents=True, exist_ok=True)
    paths: dict[tuple[int, int], Path] = {}
    for cell in range(1, 82):
        for rpt, capacity in _SYNTHETIC_RPT_CAPACITY_AH.items():
            path = obs / f"cell_{cell}_rpt_{rpt}.npy"
            _write_qv(path, capacity)
            paths[(cell, rpt)] = path
    rows: list[dict] = []
    for cell in range(1, 82):
        for start in (100, 200, 300, 400):
            end = start + 100
            rows.append(
                {
                    "slug": f"joule_mj1_cell_{cell}_rpt_{start}_{end}",
                    "split": "all",
                    "cell_id": cell,
                    "cell_split": _canonical_cell_split(cell),
                    "protocol_source": "joule_mj1_real_rpt",
                    "start_rpt_cycle": start,
                    "end_rpt_cycle": end,
                    "cycles": 100,
                    "start_observation_qv_path": str(paths[(cell, start)]),
                    "end_observation_qv_path": str(paths[(cell, end)]),
                    "checkpoint_path": None,
                }
            )
    return rows


def _write_interval_results(
    root: Path,
    roster: list[dict],
    *,
    cells: set[int],
    model_dir: Path | None = None,
) -> None:
    for entry in roster:
        if int(entry["cell_id"]) not in cells:
            continue
        start = int(entry["start_rpt_cycle"])
        end = int(entry["end_rpt_cycle"])
        q_start = _SYNTHETIC_RPT_CAPACITY_AH[start]
        q_end = _SYNTHETIC_RPT_CAPACITY_AH[end]
        target = root / str(entry["slug"])
        _write_result(target, q_start=q_start, q_end=q_end, reload_q=q_start, q100=q_end)
        if model_dir is not None:
            (target / "inputs.json").write_text(
                json.dumps(
                    {
                        "cell_id": int(entry["cell_id"]),
                        "start_rpt_cycle": start,
                        "draw_start_11d": {"model_dir": str(model_dir)},
                    }
                ),
                encoding="utf-8",
            )


def test_endpoint_reload_uses_canonical_cell_split_and_rejects_conflicts(tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import run_one_endpoint_reload

    conflicting = {
        "slug": "joule_mj1_cell_22_rpt_500",
        "cell_id": 22,
        "rpt_cycle": 500,
        "cell_split": "development",
        "protocol_history": "MDHMM",
        "observation_qv_path": str(tmp_path / "missing.npy"),
        "checkpoint_path": None,
    }
    with pytest.raises(ValueError, match="does not match registered split"):
        run_one_endpoint_reload(roster_entry=conflicting, output_dir=tmp_path / "reload")

    canonical = {**conflicting, "cell_split": "test", "rpt_cycle": 100}
    result = run_one_endpoint_reload(roster_entry=canonical, output_dir=tmp_path / "canonical")
    assert result["status"] == "not_attempted_missing_observation"


def test_endpoint_reload_validates_registered_split_when_field_is_absent(tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import run_one_endpoint_reload

    row = {
        "slug": "joule_mj1_cell_999_rpt_200",
        "cell_id": 999,
        "rpt_cycle": 200,
        "observation_qv_path": str(tmp_path / "missing.npy"),
        "checkpoint_path": None,
    }
    with pytest.raises(ValueError, match="not in the registered cell split"):
        run_one_endpoint_reload(roster_entry=row, output_dir=tmp_path / "reload")


def test_endpoint_aggregate_prefers_results_root_over_stale_roster_path(
    monkeypatch, tmp_path: Path
) -> None:
    _install_checkpoint_fixture(monkeypatch)
    roster = build_full_endpoint_roster()

    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    stale_result = stale_dir / "endpoint_reload_result.json"
    stale_result.write_text(
        json.dumps(
            {
                "status": "completed",
                "accepted": True,
                "reload_capacity_error_ah": 0.004,
            }
        ),
        encoding="utf-8",
    )
    entry = next(row for row in roster if row["cell_id"] == 5 and row["rpt_cycle"] == 200)
    entry["result_path"] = str(stale_result)

    new_root = tmp_path / "selected_model"
    new_dir = new_root / str(entry["slug"])
    new_dir.mkdir(parents=True)
    new_result = new_dir / "endpoint_reload_result.json"
    new_result.write_text(
        json.dumps(
            {
                "status": "capacity_failed",
                "accepted": False,
                "reload_capacity_error_ah": 0.009,
            }
        ),
        encoding="utf-8",
    )
    stale_only = next(row for row in roster if row["cell_id"] == 6 and row["rpt_cycle"] == 200)
    stale_only["result_path"] = str(stale_result)

    summary = aggregate_endpoint_acceptance(roster=roster, results_root=new_root)
    selected_row = next(
        row for row in summary["rows"] if row["cell_id"] == 5 and row["rpt_cycle"] == 200
    )
    assert selected_row["status"] == "capacity_failed"
    assert selected_row["accepted"] is False
    assert selected_row["result_path"] == str(new_result.resolve())

    unread_row = next(
        row for row in summary["rows"] if row["cell_id"] == 6 and row["rpt_cycle"] == 200
    )
    assert unread_row["status"] == "not_attempted"
    assert unread_row["accepted"] is False


def test_checkpoint_provenance_classification() -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _classify_checkpoint_provenance

    assert _classify_checkpoint_provenance(None) == "unavailable"
    assert _classify_checkpoint_provenance("") == "unavailable"
    cases = {
        "MSCC/joule_mj1_phase2_mscc_chains/cell_1/interval_100_200/rpt_200_checkpoint/endpoint_checkpoint.json": "phase2_mscc_chain",
        "MSCC/endpoint_shared_native/multi_rpt/rpt_300/cell_1/interval/endpoint_full_charge/endpoint_checkpoint.json": "mdh_multi_rpt",
        "MSCC/endpoint_shared_native/cell_1/rpt_200/endpoint_checkpoint.json": "mdh_rpt200_legacy",
        "MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json": "mdh_rpt200_legacy",
        "MSCC/registered_mscc_chains/cell_1/rpt_200/endpoint_checkpoint.json": "registered_mscc_chain",
        "7D/interval_campaign/cell_1/rpt_200/endpoint_checkpoint.json": "other",
    }
    for path, expected in cases.items():
        assert _classify_checkpoint_provenance(path) == expected


def test_builders_record_checkpoint_provenance_class(monkeypatch) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _classify_checkpoint_provenance

    _install_checkpoint_fixture(monkeypatch)
    endpoints = build_full_endpoint_roster()
    intervals = build_full_interval_roster()
    assert all("checkpoint_provenance_class" in row for row in endpoints + intervals)
    assert all(
        row["checkpoint_provenance_class"] == _classify_checkpoint_provenance(row["checkpoint_path"])
        for row in endpoints + intervals
    )
    assert sum(row["checkpoint_provenance_class"] == "unavailable" for row in endpoints) == 270
    assert sum(row["checkpoint_provenance_class"] == "other" for row in endpoints) == 135


def test_aggregate_summaries_record_provenance_and_exposure(monkeypatch, tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import HISTORICAL_TEST_EXPOSURE

    assert HISTORICAL_TEST_EXPOSURE == _EXPECTED_TEST_EXPOSURE
    _install_checkpoint_fixture(monkeypatch)
    endpoint_summary = aggregate_endpoint_acceptance(
        roster=build_full_endpoint_roster(), results_root=tmp_path
    )
    expected_accounting = {
        "zero_contact_cell_count": 9,
        "historical_exposure_cell_count": 3,
        "historical_exposure_cells": _EXPECTED_TEST_EXPOSURE,
    }
    assert endpoint_summary["test_exposure_accounting"] == expected_accounting
    assert endpoint_summary["by_checkpoint_provenance"] == {"other": 135, "unavailable": 270}
    stratified = endpoint_summary["stratified_metrics"]
    assert stratified["rpt100_chain_origin_count"] == 81
    assert stratified["named_missing_rpt100_observation_cells"] == [67, 74, 75, 78]
    assert stratified["rpt200_500_attemptable"] == 135
    assert stratified["rpt200_500_accepted"] == 0
    assert stratified["rpt200_500_pass_rate"] == pytest.approx(0.0)

    interval_summary = aggregate_acceptance(
        roster=build_full_interval_roster(),
        results_root=tmp_path,
        resolution_ah=0.0,
        project_cell_split="validation",
    )
    assert interval_summary["expected_key_count"] == 48
    assert interval_summary["test_exposure_accounting"] == expected_accounting
    assert interval_summary["by_checkpoint_provenance"] == {"other": 15, "unavailable": 33}
    interval_stratified = interval_summary["stratified_metrics"]
    assert interval_stratified["rpt100_chain_origin_intervals"] == 12
    assert interval_stratified["completed_count"] == 0
    assert interval_stratified["mae_mah"] is None
    assert interval_stratified["lt5_hit_count"] == 0
    assert interval_stratified["tail_ge66_count"] == 0


def test_validation_endpoint_projection_rejects_missing_duplicate_and_foreign_keys(
    tmp_path: Path,
) -> None:
    roster = _synthetic_endpoint_roster(checkpointed_cells=_registered_validation_cells())
    missing = [row for row in roster if not (row["cell_id"] == 5 and row["rpt_cycle"] == 100)]
    with pytest.raises(ValueError, match="validation endpoint"):
        aggregate_endpoint_acceptance(roster=missing, results_root=tmp_path, split="validation")

    duplicated = roster + [next(row for row in roster if row["cell_id"] == 5 and row["rpt_cycle"] == 100)]
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_endpoint_acceptance(roster=duplicated, results_root=tmp_path, split="validation")


def test_validation_interval_projection_rejects_missing_and_duplicate_keys(tmp_path: Path) -> None:
    roster = _synthetic_interval_roster(tmp_path)
    missing = [
        row for row in roster if not (row["cell_id"] == 5 and row["start_rpt_cycle"] == 100)
    ]
    with pytest.raises(ValueError, match="validation interval"):
        aggregate_acceptance(
            roster=missing,
            results_root=tmp_path / "results",
            resolution_ah=0.0,
            project_cell_split="validation",
        )

    duplicated = roster + [
        next(row for row in roster if row["cell_id"] == 5 and row["start_rpt_cycle"] == 100)
    ]
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_acceptance(
            roster=duplicated,
            results_root=tmp_path / "results",
            resolution_ah=0.0,
            project_cell_split="validation",
        )


def test_projected_60_and_48_summaries_pass_and_fail_the_release_gate(tmp_path: Path) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _require_test_release_artifacts

    validation_cells = _registered_validation_cells()
    model = tmp_path / "model"
    model.mkdir()
    (model / "estimator.pt").write_bytes(b"model")
    (model / "estimator_spec.json").write_text("{}", encoding="utf-8")
    results = tmp_path / "results"

    endpoint_roster = _synthetic_endpoint_roster(checkpointed_cells=validation_cells)
    _write_endpoint_results(results, endpoint_roster, cells=validation_cells, model_dir=model)
    reload_summary = aggregate_endpoint_acceptance(
        roster=endpoint_roster,
        results_root=results,
        model_dir=model,
        split="validation",
    )
    assert reload_summary["split"] == "validation"
    assert reload_summary["total"] == 60
    assert reload_summary["expected_key_count"] == 60
    assert reload_summary["accepted"] == 60
    assert reload_summary["release_ready"] is True
    assert reload_summary["model_attribution_verified"] is True
    assert reload_summary["status"] == "complete"
    assert reload_summary["diagnostic"] is False
    assert reload_summary["stratified_metrics"]["rpt100_chain_origin_count"] == 12
    assert reload_summary["stratified_metrics"]["rpt200_500_attemptable"] == 48
    assert reload_summary["stratified_metrics"]["rpt200_500_accepted"] == 48

    interval_roster = _synthetic_interval_roster(tmp_path)
    _write_interval_results(results, interval_roster, cells=validation_cells, model_dir=model)
    forward_summary = aggregate_acceptance(
        roster=interval_roster,
        results_root=results,
        resolution_ah=0.0,
        model_dir=model,
        project_cell_split="validation",
    )
    assert forward_summary["split"] == "validation"
    assert forward_summary["total"] == 48
    assert forward_summary["expected_key_count"] == 48
    assert forward_summary["accepted"] == 48
    assert forward_summary["release_ready"] is True
    assert forward_summary["status"] == "complete"
    assert forward_summary["diagnostic"] is False
    stratified = forward_summary["stratified_metrics"]
    assert stratified["rpt100_chain_origin_intervals"] == 12
    assert stratified["completed_count"] == 48
    assert stratified["mae_mah"] == pytest.approx(0.0, abs=1.0e-3)
    assert stratified["median_abs_err_mah"] == pytest.approx(0.0, abs=1.0e-3)
    assert stratified["lt5_hit_count"] == 48
    assert stratified["lt5_hit_rate"] == pytest.approx(1.0)
    assert stratified["tail_ge66_count"] == 0
    assert stratified["tail_ge66_lt5_hit_count"] == 0

    base: dict[str, dict] = {
        "forward_validation": forward_summary,
        "reload_validation": reload_summary,
    }
    paths: dict[str, Path] = {}
    for name, payload in base.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = path
    _require_test_release_artifacts(release_artifacts=paths, model_dir=model)

    def _missing_key(payload: dict) -> None:
        payload["rows"].pop()

    def _superset(payload: dict) -> None:
        payload["rows"].append({**payload["rows"][0], "cell_id": 22})

    def _test_row(payload: dict) -> None:
        payload["rows"][0]["cell_id"] = 22

    def _unaccepted_row(payload: dict) -> None:
        payload["rows"][0]["accepted"] = False

    def _uncompleted_row(payload: dict) -> None:
        payload["rows"][0]["status"] = "failed"

    def _diagnostic_row(payload: dict) -> None:
        payload["rows"][0]["diagnostic"] = True

    def _wrong_model(payload: dict) -> None:
        payload["selected_model_dir"] = str((tmp_path / "other_model").resolve())

    mutations = {
        "missing_key": _missing_key,
        "superset": _superset,
        "test_row": _test_row,
        "unaccepted_row": _unaccepted_row,
        "uncompleted_row": _uncompleted_row,
        "diagnostic_row": _diagnostic_row,
        "wrong_model": _wrong_model,
    }
    for artifact_name in base:
        for label, mutate in mutations.items():
            payload = copy.deepcopy(base[artifact_name])
            payload["status"] = "complete"
            payload["release_ready"] = True
            mutate(payload)
            path = tmp_path / f"{artifact_name}_{label}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            mutated_paths = dict(paths)
            mutated_paths[artifact_name] = path
            with pytest.raises(RuntimeError):
                _require_test_release_artifacts(release_artifacts=mutated_paths, model_dir=model)


def test_interval_stratified_metrics_tracks_observed_rollover_tail_and_lt5_hits() -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import _interval_stratified_metrics

    metrics = _interval_stratified_metrics(
        [
            {
                "status": "completed",
                "start_rpt_cycle": 200,
                "q_start_reference_ah": 3.100,
                "q_end_reference_ah": 3.060,
                "q_end_error_ah": 0.002,
            },
            {
                "status": "completed",
                "start_rpt_cycle": 300,
                "q_start_reference_ah": 3.060,
                "q_end_reference_ah": 2.980,
                "q_end_error_ah": -0.003,
            },
            {
                "status": "completed",
                "start_rpt_cycle": 400,
                "q_start_reference_ah": 2.980,
                "q_end_reference_ah": 2.880,
                "q_end_error_ah": 0.030,
            },
        ]
    )
    assert metrics["completed_count"] == 3
    assert metrics["lt5_hit_count"] == 2
    assert metrics["tail_ge66_count"] == 2
    assert metrics["tail_ge66_lt5_hit_count"] == 1
    assert metrics["mae_mah"] == pytest.approx((2.0 + 3.0 + 30.0) / 3.0)
    assert metrics["median_abs_err_mah"] == pytest.approx(3.0)


def test_run_one_endpoint_reload_forwards_d1b_medoid_and_seed_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mscc_simulation.arbitrary_rpt_runner as runner_mod
    from scripts.joule_mj1_mscc_capacity_acceptance import run_one_endpoint_reload

    obs_path = tmp_path / "obs.npy"
    np.save(obs_path, np.full((100, 2), 0.5, dtype=np.float32))
    ckpt_path = tmp_path / "endpoint_checkpoint.json"
    ckpt_path.write_text(
        json.dumps({"seven_d_log10_values": [-18.0, -4.3, -7.0, -10.0, -17.5, -8.5, -24.2]}),
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def _fake_runner(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "status": "hot_load_only_completed",
            "continuation": {
                "reload_capacity_observed_ah": 3.100,
                "reload_capacity_model_ah": 3.101,
                "reload_capacity_error_ah": 0.001,
            },
        }

    monkeypatch.setattr(runner_mod, "run_mscc_from_rpt", _fake_runner)
    entry = {
        "slug": "joule_mj1_cell_1_rpt_200",
        "cell_id": 1,
        "cell_split": "development",
        "rpt_cycle": 200,
        "protocol_history": "DMMMM",
        "source_protocol_code": "M",
        "checkpoint_path": str(ckpt_path),
        "observation_qv_path": str(obs_path),
    }
    res = run_one_endpoint_reload(
        roster_entry=entry,
        output_dir=tmp_path / "out",
        eleven_d_mode="in_domain_medoid",
        eleven_d_draw_count=64,
        eleven_d_seed=0,
        eleven_d_seed_mode="per_endpoint_hash",
    )
    assert res["accepted"] is True
    assert captured["eleven_d_mode"] == "in_domain_medoid"
    assert captured["eleven_d_draw_count"] == 64
    assert captured["eleven_d_seed_mode"] == "per_endpoint_hash"


def test_run_one_endpoint_reload_forwards_capacity_weighted_medoid_and_surrogate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import mscc_simulation.arbitrary_rpt_runner as runner_mod
    from scripts.joule_mj1_mscc_capacity_acceptance import run_one_endpoint_reload

    obs_path = tmp_path / "obs.npy"
    np.save(obs_path, np.full((100, 2), 0.5, dtype=np.float32))
    ckpt_path = tmp_path / "endpoint_checkpoint.json"
    ckpt_path.write_text(
        json.dumps({"seven_d_log10_values": [-18.0, -4.3, -7.0, -10.0, -17.5, -8.5, -24.2]}),
        encoding="utf-8",
    )
    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=1, random_state=0),
    )
    est.fit(np.random.default_rng(0).normal(size=(4, 41)), np.zeros(4))
    surrogate_path = tmp_path / "dev24_layer2_qeq_local_phys_cell_equal.joblib"
    joblib.dump(est, surrogate_path)
    sha256 = hashlib.sha256(surrogate_path.read_bytes()).hexdigest()
    surrogate_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [1, 2],
                "feature_schema": "qeq_local_phys",
                "feature_dim": 41,
                "prediction_target": "Q_P2D - Q_eq_bounded",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
                "surrogate_sha256": sha256,
            }
        ),
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def _fake_runner(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "status": "hot_load_only_completed",
            "continuation": {
                "reload_capacity_observed_ah": 3.100,
                "reload_capacity_model_ah": 3.102,
                "reload_capacity_error_ah": 0.002,
            },
        }

    monkeypatch.setattr(runner_mod, "run_mscc_from_rpt", _fake_runner)
    entry = {
        "slug": "joule_mj1_cell_1_rpt_200",
        "cell_id": 1,
        "cell_split": "development",
        "rpt_cycle": 200,
        "protocol_history": "DMMMM",
        "source_protocol_code": "M",
        "checkpoint_path": str(ckpt_path),
        "observation_qv_path": str(obs_path),
    }
    with pytest.raises(ValueError, match="eleven_d_capacity_surrogate"):
        run_one_endpoint_reload(
            roster_entry=entry,
            output_dir=tmp_path / "missing_surr",
            eleven_d_mode="capacity_weighted_medoid",
            eleven_d_draw_count=64,
            eleven_d_seed=0,
            eleven_d_seed_mode="per_endpoint_hash",
        )

    res = run_one_endpoint_reload(
        roster_entry=entry,
        output_dir=tmp_path / "out_capmedoid",
        eleven_d_mode="capacity_weighted_medoid",
        eleven_d_draw_count=64,
        eleven_d_seed=0,
        eleven_d_seed_mode="per_endpoint_hash",
        eleven_d_capacity_surrogate=surrogate_path,
    )
    assert res["accepted"] is True
    assert res["eleven_d_mode"] == "capacity_weighted_medoid"
    assert res["eleven_d_capacity_surrogate"] == str(surrogate_path.resolve())
    assert res["selector_identity"] == {
        "eleven_d_mode": "capacity_weighted_medoid",
        "feature_schema": "qeq_local_phys",
        "surrogate_sha256": sha256,
        "surrogate_path": str(surrogate_path.resolve()),
    }
    assert captured["eleven_d_mode"] == "capacity_weighted_medoid"
    assert captured["eleven_d_draw_count"] == 64
    assert captured["eleven_d_seed_mode"] == "per_endpoint_hash"
    assert captured["eleven_d_capacity_surrogate"] == surrogate_path.resolve()


def test_aggregate_acceptance_reads_checkpoint_provenance_from_inputs_json_fallback(
    tmp_path: Path,
) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import aggregate_acceptance

    roster = [
        {
            "slug": "joule_mj1_cell_5_rpt_200_300",
            "split": "validation",
            "cell_id": 5,
            "cell_split": "validation",
            "start_rpt_cycle": 200,
            "end_rpt_cycle": 300,
            "protocol_source": "joule_mj1_real_rpt",
            "checkpoint_path": "/abs/results/MSCC/endpoint_shared_native/cell_5/endpoint_checkpoint.json",
            "start_observation_qv_path": str(tmp_path / "missing_start.npy"),
            "end_observation_qv_path": str(tmp_path / "missing_end.npy"),
        }
    ]
    run_dir = tmp_path / "runs" / "joule_mj1_cell_5_rpt_200_300"
    run_dir.mkdir(parents=True)
    # Matching inputs.json takes precedence over roster checkpoint_path.
    (run_dir / "inputs.json").write_text(
        json.dumps(
            {
                "cell_id": 5,
                "start_rpt_cycle": 200,
                "checkpoint_path": "/abs/results/MSCC/joule_mj1_phase2_mscc_chains/cell_5/rpt200/endpoint_checkpoint.json",
            }
        ),
        encoding="utf-8",
    )
    summary = aggregate_acceptance(
        roster=roster,
        results_root=tmp_path / "runs",
        resolution_ah=0.0,
        diagnostic=True,
    )
    assert summary["by_checkpoint_provenance"] == {"phase2_mscc_chain": 1}
    assert summary["rows"][0]["checkpoint_provenance_class"] == "phase2_mscc_chain"

    # Stale inputs.json for another cell is ignored and falls back to roster checkpoint_path.
    (run_dir / "inputs.json").write_text(
        json.dumps(
            {
                "cell_id": 12,
                "start_rpt_cycle": 200,
                "checkpoint_path": "/abs/results/MSCC/joule_mj1_phase2_mscc_chains/cell_12/rpt200/endpoint_checkpoint.json",
            }
        ),
        encoding="utf-8",
    )
    summary_stale = aggregate_acceptance(
        roster=roster,
        results_root=tmp_path / "runs",
        resolution_ah=0.0,
        diagnostic=True,
    )
    assert summary_stale["by_checkpoint_provenance"] == {"mdh_rpt200_legacy": 1}
    assert summary_stale["rows"][0]["checkpoint_provenance_class"] == "mdh_rpt200_legacy"

    # Matching cell/start but mismatched end_rpt_cycle or checkpoint identity is also rejected.
    for bad_inputs in (
        {
            "cell_id": 5,
            "start_rpt_cycle": 200,
            "end_rpt_cycle": 400,
            "checkpoint_path": "/abs/results/MSCC/joule_mj1_phase2_mscc_chains/cell_5/rpt200/endpoint_checkpoint.json",
        },
        {
            "cell_id": 5,
            "start_rpt_cycle": 200,
            "end_rpt_cycle": 300,
            "checkpoint_cell_id": 12,
            "checkpoint_rpt_cycle": 300,
            "checkpoint_path": "/abs/results/MSCC/joule_mj1_phase2_mscc_chains/cell_12/rpt300/endpoint_checkpoint.json",
        },
    ):
        (run_dir / "inputs.json").write_text(json.dumps(bad_inputs), encoding="utf-8")
        res_bad = aggregate_acceptance(
            roster=roster,
            results_root=tmp_path / "runs",
            resolution_ah=0.0,
            diagnostic=True,
        )
        assert res_bad["by_checkpoint_provenance"] == {"mdh_rpt200_legacy": 1}
        assert res_bad["rows"][0]["checkpoint_provenance_class"] == "mdh_rpt200_legacy"


def test_aggregate_model_attribution_blocks_mismatched_release_ready(
    tmp_path: Path,
) -> None:
    from scripts.joule_mj1_mscc_capacity_acceptance import (
        aggregate_acceptance,
        aggregate_endpoint_acceptance,
    )

    old_model = tmp_path / "old_model"
    new_model = tmp_path / "new_model"
    old_model.mkdir()
    new_model.mkdir()

    obs_start = tmp_path / "start.npy"
    obs_end = tmp_path / "end.npy"
    qv_start = np.zeros((100, 2), dtype=np.float32)
    qv_start[:, 0] = np.linspace(0.0, 3.100 / 3.5, 100, dtype=np.float32)
    qv_end = np.zeros((100, 2), dtype=np.float32)
    qv_end[:, 0] = np.linspace(0.0, 3.060 / 3.5, 100, dtype=np.float32)
    np.save(obs_start, qv_start)
    np.save(obs_end, qv_end)

    slug = "joule_mj1_cell_5_rpt_200_300"
    run_dir = tmp_path / "runs" / slug
    _write_result(run_dir, q_start=3.100, q_end=3.060, reload_q=3.100, q100=3.060)
    (run_dir / "inputs.json").write_text(
        json.dumps(
            {
                "cell_id": 5,
                "start_rpt_cycle": 200,
                "draw_start_11d": {"model_dir": str(old_model)},
            }
        ),
        encoding="utf-8",
    )
    roster = [
        {
            "slug": slug,
            "split": "validation",
            "cell_id": 5,
            "cell_split": "validation",
            "start_rpt_cycle": 200,
            "end_rpt_cycle": 300,
            "protocol_source": "joule_mj1_real_rpt",
            "start_observation_qv_path": str(obs_start),
            "end_observation_qv_path": str(obs_end),
        }
    ]
    matched = aggregate_acceptance(
        roster=roster, results_root=tmp_path / "runs", resolution_ah=0.0, model_dir=old_model
    )
    assert matched["accepted"] == 1
    assert matched["model_attribution_verified"] is True
    assert matched["release_ready"] is True

    mismatched = aggregate_acceptance(
        roster=roster, results_root=tmp_path / "runs", resolution_ah=0.0, model_dir=new_model
    )
    assert mismatched["accepted"] == 1
    assert mismatched["model_attribution_verified"] is False
    assert mismatched["mismatched_model_rows"] == 1
    assert mismatched["release_ready"] is False

    # Endpoint projection check: 60 validation endpoints recorded under old_model cannot be release_ready under new_model.
    split_doc = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))
    val_cells = [int(c) for c in split_doc["cell_ids"]["validation"]]
    ep_root = tmp_path / "ep_runs"
    ep_roster = []
    for cell_id in val_cells:
        for rpt in (100, 200, 300, 400, 500):
            ep_slug = f"joule_mj1_cell_{cell_id}_rpt_{rpt}"
            ep_roster.append(
                {
                    "slug": ep_slug,
                    "split": "all",
                    "cell_id": cell_id,
                    "cell_split": "validation",
                    "rpt_cycle": rpt,
                    "observation_status": "ready",
                    "checkpoint_status": "available",
                    "checkpoint_path": "/abs/results/MSCC/endpoint_shared_native/cell_5/endpoint_checkpoint.json",
                }
            )
            d = ep_root / ep_slug
            d.mkdir(parents=True)
            (d / "endpoint_reload_result.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "accepted": True,
                        "reload_capacity_error_ah": 0.001,
                        "model_dir": str(old_model),
                    }
                ),
                encoding="utf-8",
            )
    ep_matched = aggregate_endpoint_acceptance(
        roster=ep_roster, results_root=ep_root, split="validation", model_dir=old_model
    )
    assert ep_matched["release_ready"] is True
    assert ep_matched["model_attribution_verified"] is True
    ep_mismatched = aggregate_endpoint_acceptance(
        roster=ep_roster, results_root=ep_root, split="validation", model_dir=new_model
    )
    assert ep_mismatched["model_attribution_verified"] is False
    assert ep_mismatched["mismatched_model_rows"] == 60
    assert ep_mismatched["release_ready"] is False


def test_selector_identity_release_gate_blocks_cross_mode_and_surrogate_mismatch(
    tmp_path: Path,
) -> None:
    import hashlib
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from scripts.joule_mj1_mscc_capacity_acceptance import (
        _require_test_release_artifacts,
        aggregate_acceptance,
        aggregate_endpoint_acceptance,
    )

    validation_cells = _registered_validation_cells()
    model = tmp_path / "model"
    model.mkdir()
    (model / "estimator.pt").write_bytes(b"model")
    (model / "estimator_spec.json").write_text("{}", encoding="utf-8")

    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=1, random_state=0),
    )
    est.fit(np.random.default_rng(0).normal(size=(4, 41)), np.zeros(4))
    surr_path = tmp_path / "dev24_layer2_qeq_local_phys_cell_equal.joblib"
    joblib.dump(est, surr_path)
    sha256 = hashlib.sha256(surr_path.read_bytes()).hexdigest()
    surr_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [1, 2],
                "feature_schema": "qeq_local_phys",
                "feature_dim": 41,
                "prediction_target": "Q_P2D - Q_eq_bounded",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
                "surrogate_sha256": sha256,
            }
        ),
        encoding="utf-8",
    )

    in_domain_sel = {
        "eleven_d_mode": "in_domain_medoid",
        "feature_schema": None,
        "surrogate_sha256": None,
        "surrogate_path": None,
    }
    cap_sel = {
        "eleven_d_mode": "capacity_weighted_medoid",
        "feature_schema": "qeq_local_phys",
        "surrogate_sha256": sha256,
        "surrogate_path": str(surr_path.resolve()),
    }

    results = tmp_path / "results"
    endpoint_roster = _synthetic_endpoint_roster(checkpointed_cells=validation_cells)
    _write_endpoint_results(results, endpoint_roster, cells=validation_cells, model_dir=model)
    for row in endpoint_roster:
        p = results / row["slug"] / "endpoint_reload_result.json"
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["selector_identity"] = in_domain_sel
            p.write_text(json.dumps(doc), encoding="utf-8")

    interval_roster = _synthetic_interval_roster(tmp_path)
    _write_interval_results(results, interval_roster, cells=validation_cells, model_dir=model)
    for row in interval_roster:
        p = results / row["slug"] / "acceptance_metadata.json"
        if p.is_file():
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["selector_identity"] = in_domain_sel
            p.write_text(json.dumps(doc), encoding="utf-8")

    reload_summary = aggregate_endpoint_acceptance(
        roster=endpoint_roster,
        results_root=results,
        model_dir=model,
        split="validation",
        eleven_d_mode="in_domain_medoid",
    )
    assert reload_summary["selected_selector_identity"] == in_domain_sel
    forward_summary = aggregate_acceptance(
        roster=interval_roster,
        results_root=results,
        resolution_ah=0.0,
        model_dir=model,
        project_cell_split="validation",
        eleven_d_mode="in_domain_medoid",
    )
    assert forward_summary["selected_selector_identity"] == in_domain_sel

    rel_path = tmp_path / "reload_val.json"
    fwd_path = tmp_path / "fwd_val.json"
    rel_path.write_text(json.dumps(reload_summary), encoding="utf-8")
    fwd_path.write_text(json.dumps(forward_summary), encoding="utf-8")
    paths = {"forward_validation": fwd_path, "reload_validation": rel_path}

    # Same selector passes
    _require_test_release_artifacts(
        release_artifacts=paths, model_dir=model, selector_identity=in_domain_sel
    )
    # Cross-mode release attempt (in_domain_medoid summary releasing capacity_weighted_medoid) MUST fail!
    with pytest.raises(RuntimeError, match="selector_identity"):
        _require_test_release_artifacts(
            release_artifacts=paths, model_dir=model, selector_identity=cap_sel
        )

    # Wrong surrogate SHA-256 must also fail!
    wrong_sha_sel = {**cap_sel, "surrogate_sha256": "f" * 64}
    cap_rel = copy.deepcopy(reload_summary)
    cap_fwd = copy.deepcopy(forward_summary)
    cap_rel["selected_selector_identity"] = cap_sel
    cap_fwd["selected_selector_identity"] = cap_sel
    (tmp_path / "cap_rel.json").write_text(json.dumps(cap_rel), encoding="utf-8")
    (tmp_path / "cap_fwd.json").write_text(json.dumps(cap_fwd), encoding="utf-8")
    with pytest.raises(RuntimeError, match="selector_identity"):
        _require_test_release_artifacts(
            release_artifacts={
                "forward_validation": tmp_path / "cap_fwd.json",
                "reload_validation": tmp_path / "cap_rel.json",
            },
            model_dir=model,
            selector_identity=wrong_sha_sel,
        )

    # aggregate_endpoint_acceptance with explicit --eleven-d-mode rejects mixed/mismatched rows
    with pytest.raises(ValueError, match="selector_identity"):
        aggregate_endpoint_acceptance(
            roster=endpoint_roster,
            results_root=results,
            model_dir=model,
            split="validation",
            eleven_d_mode="capacity_weighted_medoid",
            eleven_d_capacity_surrogate=surr_path,
        )

    # Probe A: deleting one row's selector_identity while keeping top-level verified=True must fail!
    missing_one_rel = copy.deepcopy(reload_summary)
    missing_one_rel["rows"][0].pop("selector_identity", None)
    missing_one_path = tmp_path / "missing_one_row_sel.json"
    missing_one_path.write_text(json.dumps(missing_one_rel), encoding="utf-8")
    with pytest.raises(RuntimeError, match="selector_identity"):
        _require_test_release_artifacts(
            release_artifacts={"forward_validation": fwd_path, "reload_validation": missing_one_path},
            model_dir=model,
            selector_identity=in_domain_sel,
        )

    # Probe B: swapping top-level selected_selector_identity to target and deleting all per-row
    # identities & top-level selector_attribution_verified must also fail!
    stripped_rel = copy.deepcopy(reload_summary)
    stripped_fwd = copy.deepcopy(forward_summary)
    for doc in (stripped_rel, stripped_fwd):
        doc["selected_selector_identity"] = cap_sel
        doc.pop("selector_attribution_verified", None)
        for r in doc["rows"]:
            r.pop("selector_identity", None)
    stripped_rel_p = tmp_path / "stripped_rel.json"
    stripped_fwd_p = tmp_path / "stripped_fwd.json"
    stripped_rel_p.write_text(json.dumps(stripped_rel), encoding="utf-8")
    stripped_fwd_p.write_text(json.dumps(stripped_fwd), encoding="utf-8")
    with pytest.raises(RuntimeError, match="selector_identity"):
        _require_test_release_artifacts(
            release_artifacts={"forward_validation": stripped_fwd_p, "reload_validation": stripped_rel_p},
            model_dir=model,
            selector_identity=cap_sel,
        )


def test_e2_roster_preflight_spec_rebuild_and_aggregation(tmp_path: Path) -> None:
    from mscc_simulation.equation_diagnostic import (
        B0_LOG10,
        build_equation_diagnostic_roster,
        equation_diagnostic_from_row,
    )
    from mscc_simulation.graphite_mechanics_diagnostic import build_e2_task_specs
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    e2 = build_equation_diagnostic_roster("e2_plating_porosity_graphite_lam")
    raw_specs = build_e2_task_specs()
    assert len(e2) == len({row["candidate_id"] for row in e2}) == 24
    assert [row["candidate_id"] for row in e2] == [spec["task_id"] for spec in raw_specs]
    assert all(row["split"] == "development" for row in e2)
    assert all(row["anode_chemistry"] == "pure_graphite" for row in e2)
    assert all(row["exact_waveform_match"] is False for row in e2)
    assert sum(row["metal_porosity_lambda"] == 0.0 for row in e2) == 13
    assert sum(row["graphite_volume_stress_mode"] == "ai2020" for row in e2) == 1

    ai2020_row = next(row for row in e2 if row["graphite_volume_stress_mode"] == "ai2020")
    spec_ai = equation_diagnostic_from_row(ai2020_row)
    assert spec_ai.submodel_hook is not None
    assert spec_ai.requires_cross_option_state_migration is True
    rebuilt_ai = diagnostic._spec_for_task({
        "candidate_id": ai2020_row["candidate_id"],
        "equation_diagnostic": {
            **spec_ai.as_record(),
            "metal_porosity_reference_profile": [0.001, 0.002],
        },
    })
    assert rebuilt_ai is not None
    assert rebuilt_ai.submodel_hook is not None
    assert rebuilt_ai.metal_porosity_reference_profile == (0.001, 0.002)

    preflight_rows = diagnostic._preflight_rows("e2_plating_porosity_graphite_lam")
    assert [row["candidate_id"] for row in preflight_rows] == [
        "preflight_E2_B_D_lam0_B0",
        "preflight_E2_B_D_asym_stress",
        "preflight_E2_B_D_stress_rxn",
        "preflight_E2_B_D_ai2020",
    ]
    assert all("equation_diagnostic" in row for row in preflight_rows)

    # _row_parameters_key separates lambda=0 from lambda=1 and ai2020 from linear
    key_lam0 = diagnostic._row_parameters_key({
        "anchor": "B",
        "seven_d_log10": list(B0_LOG10),
        "model_option_overrides": {},
        "extra_external_reservoir_ul": 0.0,
        "metal_porosity_lambda": 0.0,
        "graphite_volume_stress_mode": None,
    })
    key_lam1 = diagnostic._row_parameters_key({
        "anchor": "B",
        "seven_d_log10": list(B0_LOG10),
        "model_option_overrides": {},
        "extra_external_reservoir_ul": 0.0,
        "metal_porosity_lambda": 1.0,
        "graphite_volume_stress_mode": None,
    })
    key_ai2020 = diagnostic._row_parameters_key({
        "anchor": "B",
        "seven_d_log10": list(B0_LOG10),
        "model_option_overrides": {},
        "extra_external_reservoir_ul": 0.0,
        "metal_porosity_lambda": 1.0,
        "graphite_volume_stress_mode": "ai2020",
    })
    assert len({key_lam0, key_lam1, key_ai2020}) == 3

    # Reference grouping with synthetic B0 + C1-B r07 baseline and missing e1_summary.json
    res_dir = tmp_path / "results"
    b0_path = res_dir / diagnostic.B0_CROSS_SUMMARY
    b0_path.parent.mkdir(parents=True, exist_ok=True)
    b0_groups = []
    for cell_id, action in ((9, "M"), (9, "D"), (9, "H"), (17, "M"), (17, "D"), (17, "H")):
        b0_groups.append({
            "cell_id": cell_id,
            "protocol_action": list(diagnostic.ACTION_BY_CODE[action]),
            "theta_log10": list(B0_LOG10),
            "q0_ah": 3.1,
            "q100_ah": 3.0,
            "delta_q_sim_mah": {"M": 50.0, "D": 60.0, "H": 70.0}[action],
            "cycle0_branch_drift_q0_minus_qreload_mah": -5.0,
            "q_reload_ah_soc_zero_anchor": 3.105,
            "runner_status": "completed",
            "capacity_measurement_completed_points": 101,
            "capacity_measurement_expected_points": 101,
            "terminal_rpt_status": "completed",
        })
    b0_path.write_text(json.dumps({"groups": b0_groups}), encoding="utf-8")

    r07_theta = list(e2[1]["seven_d_log10"])
    c1b_path = res_dir / diagnostic.C1B_LEDGER_SUMMARY
    c1b_path.write_text(
        json.dumps({
            "rows": [
                {
                    "row_label": "r07_out_gamma0_m4p602",
                    "cell_id": 9,
                    "action_first": [0.5, 0.5, 0.5, 0.5],
                    "theta_log10": r07_theta,
                    "q0_ah": 3.11,
                    "q100_ah": 3.04,
                    "delta_q_sim_mah": 70.0,
                    "cycle0_branch_drift_q0_minus_qreload_mah": -7.5,
                    "q_reload_ah_soc_zero_anchor": 3.12,
                    "runner_status": "completed",
                    "capacity_measurement_completed_points": 101,
                    "capacity_measurement_expected_points": 101,
                    "terminal_rpt_status": "completed",
                },
                {
                    "row_label": "r07_out_gamma0_m4p602",
                    "cell_id": 17,
                    "action_first": [2.0, 2.0, 0.5, 0.5],
                    "theta_log10": r07_theta,
                    "q0_ah": 2.97,
                    "q100_ah": 2.92,
                    "delta_q_sim_mah": 50.0,
                    "cycle0_branch_drift_q0_minus_qreload_mah": -57.0,
                    "q_reload_ah_soc_zero_anchor": 3.03,
                    "runner_status": "completed",
                    "capacity_measurement_completed_points": 101,
                    "capacity_measurement_expected_points": 101,
                    "terminal_rpt_status": "completed",
                },
            ]
        }),
        encoding="utf-8",
    )

    ref_rows = diagnostic._existing_b0_rows(res_dir) + diagnostic._existing_c1b_r07_rows(res_dir)
    assert len(ref_rows) == 8
    fake_candidates = [
        {
            "candidate_id": row["candidate_id"],
            "anchor": row["anchor"],
            "action_code": row["action_code"],
            "seven_d_log10": list(row["seven_d_log10"]),
            "extra_external_reservoir_ul": 0.0,
            "model_option_overrides": dict(row["model_option_overrides"]),
            "metal_porosity_lambda": float(row["metal_porosity_lambda"]),
            "graphite_volume_stress_mode": row["graphite_volume_stress_mode"],
            "theta_label": row["theta_label"],
            "L100_mAh": 80.0 if row["action_code"] == "H" else 65.0 if row["action_code"] == "D" else 55.0,
            "branch_drift_d_mAh": -5.0,
            "gate_results": {
                "rate_order": {"applicable": False, "pass": None, "group_id": None},
                "start_drift_and_conservation": {"applicable": True, "pass": True},
            },
        }
        for row in e2
    ]
    assigned, comparisons = diagnostic._assign_gate_groups(
        fake_candidates,
        reference_rows=ref_rows,
        track="e2_plating_porosity_graphite_lam",
        results_path=res_dir,
    )
    rate_comparisons = [c for c in comparisons if "L100_H_minus_D_mAh" in c]
    assert len(rate_comparisons) == 10
    c_row = next(r for r in assigned if r["anchor"] == "C")
    assert c_row["gate_results"]["start_drift_and_conservation"]["d_B0_mAh"] is None
    a_m_lam0 = next(r for r in assigned if r["anchor"] == "A" and r["action_code"] == "M" and r["theta_label"] == "B0")
    assert a_m_lam0["gate_results"]["start_drift_and_conservation"]["d_B0_mAh"] == pytest.approx(-5.0)


def test_equation_diagnostic_adversarial_contract_guards(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify Lead A Round-1 adversarial counterexamples are rejected fail-closed."""
    from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt
    from mscc_simulation.dryout_bridge import DryoutBoundary, advance_dryout_boundary
    from mscc_simulation.equation_diagnostic import (
        B0_LOG10,
        EquationDiagnosticSpec,
        equation_diagnostic_from_row,
    )
    from mscc_simulation.wetted_domain import build_joule_mj1_wetted_domain_dfn
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    # 1. Critical #1: non-development cells (validation cell_5, test cell_6) rejected
    #    against registered split BEFORE reading checkpoint or trusting metadata_loader.
    checkpoint_read_called = False

    def boom_checkpoint(*args, **kwargs):
        nonlocal checkpoint_read_called
        checkpoint_read_called = True
        raise AssertionError("checkpoint loader must not be reached for non-development cells")

    import mscc_simulation.arbitrary_rpt_runner as runner_mod

    monkeypatch.setattr(runner_mod, "resolve_endpoint_checkpoint_path", boom_checkpoint)
    spec = EquationDiagnosticSpec(
        track="e2_plating_porosity_graphite_lam",
        candidate_id="adv-dev-only",
        metal_porosity_lambda=0.0,
    )
    for forbidden_cell, label in ((5, "validation"), (6, "test"), (999, "not registered")):
        with pytest.raises(ValueError, match=label):
            run_mscc_from_rpt(
                cell_id=forbidden_cell,
                start_rpt_cycle=200,
                cycles=1,
                action_schedule=[[0.5, 0.5, 0.5, 0.5]],
                checkpoint_path=tmp_path / "synthetic_ckpt",
                initialization_mode="native_checkpoint",
                metadata_loader=lambda **kw: {
                "split": "development",
                "protocol_code": "M",
                "protocol_history": "M",
            },
                seven_d_source="explicit",
                seven_d_log10=B0_LOG10,
                dry_run=True,
                project_root=ROOT,
                equation_diagnostic=spec,
            )
    assert checkpoint_read_called is False

    # 2. Important #2: bool and np.bool_ rejected uncast across spec, row decoder, CLI, builder, bridge.
    for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            EquationDiagnosticSpec(
                track="e2_plating_porosity_graphite_lam",
                candidate_id="bad-bool",
                metal_porosity_lambda=bad_bool,
            )
        with pytest.raises(TypeError, match="extra_external_reservoir_ul"):
            EquationDiagnosticSpec(
                track="e1_intermediate_lam",
                candidate_id="bad-res-bool",
                extra_external_reservoir_ul=bad_bool,
            )
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            equation_diagnostic_from_row({
                "track": "e2_plating_porosity_graphite_lam",
                "candidate_id": "bad-row-bool",
                "metal_porosity_lambda": bad_bool,
            })
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            diagnostic._spec_for_task({
                "candidate_id": "bad-stored-bool",
                "equation_diagnostic": {
                    "track": "e2_plating_porosity_graphite_lam",
                    "metal_porosity_lambda": bad_bool,
                },
            })
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            build_joule_mj1_wetted_domain_dfn(metal_porosity_lambda=bad_bool)
        dummy_boundary = DryoutBoundary(1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0)
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            advance_dryout_boundary(
                dummy_boundary,
                {"physical_state_valid": True},
                sei_partial_molar_volume_m3_mol=9.585e-5,
                lithium_metal_partial_molar_volume_m3_mol=1.3e-5,
                ec_partial_molar_volume_m3_mol=6.66e-5,
                amount_tolerance_mol=2e-9,
                volume_tolerance_m3=1e-11,
                metal_porosity_lambda=bad_bool,
            )

    # 3. Important #3 + 4cf5322 port: option_migration_pore_delta_m3 must be present & finite
    #    with NO fallback to pore_volume_delta_m3 when missing or NaN.
    mesh_checks = [
        {"domain": domain, "exact_match": True}
        for domain in (
            "negative electrode",
            "separator",
            "positive electrode",
            "negative particle",
            "positive particle",
        )
    ]
    for candidate_id, option_delta, total_delta, expected_pass in (
        ("option-delta-pass", 0.0, 1.8054158310871072e-9, True),
        ("missing-option-delta-fail", None, 0.0, False),
        ("nan-option-delta-fail", float("nan"), 0.0, False),
        ("over-tol-option-delta-fail", 2e-11, 0.0, False),
    ):
        task_dir = tmp_path / "tasks" / candidate_id
        run_dir = task_dir / "run"
        run_dir.mkdir(parents=True)
        (task_dir / "candidate_result.json").write_text(
            json.dumps({"status": "completed", "run_dir": str(run_dir)}),
            encoding="utf-8",
        )
        initial_audit: dict[str, Any] = {
            "pore_volume_delta_m3": total_delta,
            "electrolyte_lithium_delta_mol": 0.0,
            "solid_lithium_delta_mol": {f"pool-{i}": 0.0 for i in range(6)},
            "dry_pore_volume_preserved": True,
            "dry_solid_inventory_preserved": True,
            "mechanical_lam_increment_mol_before": 0.0,
            "mechanical_lam_increment_mol_after": 0.0,
            "external_jelly_roll_lithium_mol_preserved": 0.0,
            "external_jelly_roll_ec_mol_preserved": 0.0,
            "external_reservoir_lithium_mol_preserved": 0.0,
            "external_reservoir_ec_mol_preserved": 0.0,
        }
        if option_delta is not None:
            initial_audit["option_migration_pore_delta_m3"] = option_delta
        (run_dir / "rpt200_tail.json").write_text(
            json.dumps({
                "engine_candidate_handoff_rebind": {
                    "status": "completed",
                    "candidate_initial_state_audit": initial_audit,
                    "differential_field_transfer": {
                        "post_consistency_audit": {"mesh_checks": mesh_checks},
                    },
                },
            }, allow_nan=True),
            encoding="utf-8",
        )
        row_metric = diagnostic._metric_row(
            {
                "candidate_id": candidate_id,
                "track": "e3_mixed_sei_reservoir",
                "anchor": "A",
                "anchor_source": {
                    "qv_endpoint_capacity_ah": 3.0,
                    "observed_interval_capacity_loss_mAh": 95.0,
                    "native_protocol_history": "M",
                    "source_member": "DM/DM_9.csv",
                    "source_inputs_path": str(tmp_path / "inputs.json"),
                },
                "cell_id": 9,
                "start_rpt_cycle": 200,
                "action_code": "M",
                "action": [0.5, 0.5, 0.5, 0.5],
                "seven_d_log10": list(B0_LOG10),
                "extra_external_reservoir_ul": 0.0,
                "model_option_overrides": {"SEI": "VonKolzenberg2020"},
                "parameter_overrides": {},
            },
            task_root=tmp_path / "tasks",
            results_path=tmp_path,
        )
        assert row_metric["initial_conservation_checks"]["cross_option_migration_pass"] is expected_pass

    # 4. Important #4: exact_waveform_match=False propagates into runner dry_run summary even for action_schedule.
    synth_ckpt = tmp_path / "cell9_ckpt.json"
    synth_ckpt.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner_mod, "resolve_endpoint_checkpoint_path", lambda **kw: synth_ckpt)
    monkeypatch.setattr(
        runner_mod,
        "load_endpoint_continuation_context",
        lambda *args, **kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        runner_mod,
        "validate_checkpoint_for_adjacent_rpt",
        lambda *args, **kwargs: None,
    )
    for protocol_kw in (
        {"action_schedule": [[0.5, 0.5, 0.5, 0.5]]},
        {"mdh_protocol": "M"},
    ):
        dry_res = run_mscc_from_rpt(
            cell_id=9,
            start_rpt_cycle=200,
            cycles=1,
            **protocol_kw,
            checkpoint_path=synth_ckpt,
            initialization_mode="native_checkpoint",
            metadata_loader=lambda **kw: {
                "split": "development",
                "protocol_code": "M",
                "protocol_history": "M",
            },
            rpt_reference={"reference_id": "unit_proxy", "cell_id": 9, "protocol_code": "M"},
            target_assembler=lambda: None,
            seven_d_source="explicit",
            seven_d_log10=B0_LOG10,
            dry_run=True,
            project_root=ROOT,
            results_dir=tmp_path,
            data_dir=tmp_path,
            equation_diagnostic=spec,
        )
        assert dry_res["status"] == "dry_run_ready"
        assert dry_res["mscc_protocol_adaptation"]["exact_waveform_match"] is False

    # 5. Minor #1: VK substep audit coverage catches a single missing substep out of 6.
    good_seg = {
        "status": "completed",
        "failure_reasons": [],
        "domains": [
            {
                "domain": dom,
                "migration_numerator_min": 0.9,
                "migration_denominator_min": 1.1,
                "j_sei_local_min_a_m2": -1e-4,
                "j_sei_local_max_a_m2": -1e-6,
                "nonfinite_values": False,
                "nonpositive_migration_denominator": False,
                "reverse_sei_growth": False,
            }
            for dom in ("planar", "cracks")
        ],
    }
    full_cycle = diagnostic._merge_vonkolzenberg_cycle_audits(
        1, [(f"s{i}", good_seg) for i in range(6)], expected_segment_count=6
    )
    assert full_cycle["status"] == "completed"
    assert full_cycle["missing_segment_audit_count"] == 0

    missing_one = diagnostic._merge_vonkolzenberg_cycle_audits(
        1, [(f"s{i}", good_seg) for i in range(5)], expected_segment_count=6
    )
    assert missing_one["status"] == "incomplete_segment_audit"
    assert missing_one["missing_segment_audit_count"] == 1

    # 6. Round-2 counterexample A (Critical #1): tampered caller project_root split
    #    moving cell_5/cell_6 into development MUST still be rejected against canonical split.
    forged_root = tmp_path / "forged_project"
    forged_split = forged_root / "configs" / "internal" / "sbi_0p1c_real_split.json"
    forged_split.parent.mkdir(parents=True)
    real_split = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))
    forged_cell_ids = {
        "development": sorted(set(real_split["cell_ids"]["development"]) | {5, 6}),
        "validation": [c for c in real_split["cell_ids"]["validation"] if c != 5],
        "test": [c for c in real_split["cell_ids"]["test"] if c != 6],
    }
    forged_split.write_text(json.dumps({"cell_ids": forged_cell_ids}), encoding="utf-8")
    for forbidden_cell in (5, 6):
        with pytest.raises(ValueError, match="canonical registered split"):
            run_mscc_from_rpt(
                cell_id=forbidden_cell,
                start_rpt_cycle=200,
                cycles=1,
                action_schedule=[[0.5, 0.5, 0.5, 0.5]],
                checkpoint_path=synth_ckpt,
                initialization_mode="native_checkpoint",
                metadata_loader=lambda **kw: {
                    "split": "development",
                    "protocol_code": "M",
                    "protocol_history": "M",
                },
                seven_d_source="explicit",
                seven_d_log10=B0_LOG10,
                dry_run=True,
                project_root=forged_root,
                equation_diagnostic=spec,
            )

    # 7. Round-2 counterexample B (Critical #1): default_path=True on formal manifest row
    #    or on validation cell_5 MUST be rejected fail-closed.
    with pytest.raises(ValueError, match="default_path"):
        diagnostic._spec_for_task(
            {"candidate_id": "B0_B_D_r0_default", "cell_id": 17, "default_path": True},
            allow_default_path=False,
        )
    with pytest.raises(ValueError, match="validation"):
        diagnostic._run_candidate(
            row={
                "candidate_id": "B0_B_D_r0_default",
                "cell_id": 5,
                "start_rpt_cycle": 200,
                "default_path": True,
                "track": "e1_intermediate_lam",
                "action_code": "M",
                "action": [0.5, 0.5, 0.5, 0.5],
                "seven_d_log10": list(B0_LOG10),
            },
            task_dir=tmp_path / "forged_default_task",
            project_root=ROOT,
            results_path=tmp_path,
            data_path=tmp_path,
            cycles=1,
            full_acceptance=False,
            allow_default_path=True,
        )

    # 8. Round-2 counterexample C (Important #2): aggregate _metric_row and _row_parameters_key
    #    MUST reject boolean/string metal_porosity_lambda and extra_external_reservoir_ul.
    bad_metric_base = {
        "candidate_id": "bad-agg-row",
        "track": "e2_plating_porosity_graphite_lam",
        "anchor": "A",
        "anchor_source": {
            "qv_endpoint_capacity_ah": 3.0,
            "observed_interval_capacity_loss_mAh": 95.0,
            "native_protocol_history": "M",
            "source_member": "DM/DM_9.csv",
            "source_inputs_path": str(tmp_path / "inputs.json"),
        },
        "cell_id": 9,
        "start_rpt_cycle": 200,
        "action_code": "M",
        "action": [0.5, 0.5, 0.5, 0.5],
        "seven_d_log10": list(B0_LOG10),
        "extra_external_reservoir_ul": 0.0,
        "model_option_overrides": {},
        "parameter_overrides": {},
    }
    for bad_lam in (True, False, np.bool_(True), "1.0"):
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            diagnostic._metric_row(
                {**bad_metric_base, "metal_porosity_lambda": bad_lam},
                task_root=tmp_path / "tasks",
                results_path=tmp_path,
            )
        with pytest.raises(TypeError, match="metal_porosity_lambda"):
            diagnostic._row_parameters_key({**bad_metric_base, "metal_porosity_lambda": bad_lam})
    for bad_res in (True, np.bool_(False), "25.0"):
        with pytest.raises(TypeError, match="extra_external_reservoir_ul"):
            diagnostic._metric_row(
                {**bad_metric_base, "extra_external_reservoir_ul": bad_res},
                task_root=tmp_path / "tasks",
                results_path=tmp_path,
            )
        with pytest.raises(TypeError, match="extra_external_reservoir_ul"):
            diagnostic._row_parameters_key({**bad_metric_base, "extra_external_reservoir_ul": bad_res})

    # 9. Round-2 counterexample D (Minor #1): deleting an entire cc_20_40 trajectory entry
    #    from a completed cycle MUST fail phase-sequence audit as incomplete_segment_audit.
    vk_run_dir = tmp_path / "vk_deleted_phase_run"
    vk_run_dir.mkdir()
    full_phases = [
        ("cc_10_20", "CustomTermination", "mscc_cc_10_20 SOC 0.2 target"),
        ("cc_20_40", "CustomTermination", "mscc_cc_20_40 SOC 0.4 target"),
        ("cc_40_60", "CustomTermination", "mscc_cc_40_60 SOC 0.6 target"),
        ("cc_60_80", "CustomTermination", "mscc_cc_60_80 SOC 0.8 target"),
        ("cv_4p2v_until_0p05c", "CurrentTermination", "abs(Current [A]) < 0.175 [A]"),
        ("return_discharge_1c_to_10pct_soc", "CustomTermination", "mscc_return_discharge SOC 0.1 target"),
    ]
    dropped_traj = [
        {
            "phase": ph,
            "forward_status": "completed",
            "termination_kind": tk,
            "termination_event_name": te,
            "boundary_update": {"diagnostics": {}, "state": {"accessible_fraction": 1.0, "local": {}}},
            "equation_diagnostic": good_seg,
        }
        for ph, tk, te in full_phases
        if ph != "cc_20_40"
    ]
    (vk_run_dir / "cycle_049.json").write_text(
        json.dumps({"result": {"trajectory": dropped_traj}}), encoding="utf-8"
    )
    diag_dropped = diagnostic._cycle_diagnostics(
        {"cycles": [{"cycle_number": 49, "status": "completed", "result_path": "cycle_049.json"}]},
        vk_run_dir,
    )
    vk_rec = diag_dropped["vonkolzenberg_by_cycle"][0]
    assert vk_rec["status"] == "incomplete_segment_audit"
    assert vk_rec["missing_segment_audit_count"] >= 1
    assert any(r.get("condition") == "incomplete_mscc_phase_sequence" for r in vk_rec["failure_reasons"])

    # 10. Round-3 micro-bypasses:
    #     (a) aggregate_preflight rejects non-preflight purpose manifest;
    bad_preflight = tmp_path / "forged_preflight_manifest.json"
    bad_preflight.write_text(
        json.dumps({
            "purpose": "development_only_mscc_equation_diagnostic_experiment_matrix",
            "track": "e1_intermediate_lam",
            "rows": [],
        }),
        encoding="utf-8",
    )
    import argparse

    with pytest.raises(ValueError, match="equation_diagnostic_preflight"):
        diagnostic.aggregate_preflight(
            argparse.Namespace(
                track="e1_intermediate_lam",
                manifest=str(bad_preflight),
                results_dir=str(tmp_path),
            )
        )

    #     (b) nested equation_diagnostic invalid type or mismatch with top-level rejected;
    with pytest.raises(TypeError, match="metal_porosity_lambda"):
        diagnostic._metric_row(
            {
                **bad_metric_base,
                "metal_porosity_lambda": 1.0,
                "equation_diagnostic": {
                    "track": "e2_plating_porosity_graphite_lam",
                    "metal_porosity_lambda": True,
                },
            },
            task_root=tmp_path / "tasks",
            results_path=tmp_path,
        )
    with pytest.raises(ValueError, match="disagree"):
        diagnostic._metric_row(
            {
                **bad_metric_base,
                "metal_porosity_lambda": 1.0,
                "equation_diagnostic": {
                    "track": "e2_plating_porosity_graphite_lam",
                    "metal_porosity_lambda": 0.0,
                },
            },
            task_root=tmp_path / "tasks",
            results_path=tmp_path,
        )
    with pytest.raises(ValueError, match="disagree"):
        diagnostic._row_parameters_key({
            **bad_metric_base,
            "metal_porosity_lambda": 1.0,
            "equation_diagnostic": {
                "track": "e2_plating_porosity_graphite_lam",
                "metal_porosity_lambda": 0.0,
            },
        })

    #     (c) truncated CC ending at Voltage > 4.1 [V] (not registered 4.2V cutoff) rejected.
    fake_41v_traj = [
        {
            "phase": ph,
            "forward_status": "completed",
            "termination_kind": "VoltageTermination" if ph == "cc_40_60" else tk,
            "termination_event_name": "Voltage > 4.1 [V] [experiment]" if ph == "cc_40_60" else te,
            "boundary_update": {"diagnostics": {}, "state": {"accessible_fraction": 1.0, "local": {}}},
            "equation_diagnostic": good_seg,
        }
        for ph, tk, te in full_phases
        if ph != "cc_60_80"
    ]
    (vk_run_dir / "cycle_050.json").write_text(
        json.dumps({"result": {"trajectory": fake_41v_traj}}), encoding="utf-8"
    )
    diag_41v = diagnostic._cycle_diagnostics(
        {"cycles": [{"cycle_number": 50, "status": "completed", "result_path": "cycle_050.json"}]},
        vk_run_dir,
    )
    vk_41v = diag_41v["vonkolzenberg_by_cycle"][0]
    assert vk_41v["status"] == "incomplete_segment_audit"
    assert any(
        "truncated_cc_phases_without_4p2v_cutoff" in str(r.get("reason", ""))
        for r in vk_41v["failure_reasons"]
    )


def test_direction_a_roster_q_over_f_and_aggregate(tmp_path: Path) -> None:
    import math

    from mscc_simulation.equation_diagnostic import (
        build_equation_diagnostic_roster,
        equation_diagnostic_from_row,
    )
    from mscc_simulation.graphite_mechanics_diagnostic import (
        DIRECTION_A_BETA_N_GRID,
        DIRECTION_A_RESERVOIR_UL_GRID,
        DIRECTION_A_REUSED_E2_BASELINE_IDS,
        build_direction_a_task_specs,
    )
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    specs = build_direction_a_task_specs()
    roster = build_equation_diagnostic_roster("direction_a_asym_stress_reservoir")
    assert len(specs) == len(roster) == 33
    assert len({row["candidate_id"] for row in roster}) == 33
    assert all(row["anchor"] == "B" and row["cell_id"] == 17 and row["start_rpt_cycle"] == 400 for row in roster)
    assert all(row["lam_mode"] == "asymmetric_stress" for row in roster)
    assert all(row["anode_chemistry"] == "pure_graphite" for row in roster)
    assert all(row["metal_porosity_lambda"] == 1.0 for row in roster)
    assert all(row["graphite_volume_stress_mode"] is None for row in roster)
    assert all(
        row["model_option_overrides"] == {"loss of active material": ("asymmetric stress-driven", "stress-driven")}
        for row in roster
    )
    assert all(row["allow_outside_registered_7d_prior"] is True for row in roster)
    for row in roster:
        spec = equation_diagnostic_from_row(row)
        assert spec.requires_cross_option_state_migration is True
        assert not (row["beta_n_log10"] == -6.56 and row["extra_external_reservoir_ul"] == 0.0)

    # Set up synthetic results + data roots to test prepare_track & aggregate_track end-to-end.
    results_dir = tmp_path / "results"
    data_dir = tmp_path / "data"
    anchor_inputs = results_dir / diagnostic.ANCHOR_INPUTS["B"]
    anchor_inputs.parent.mkdir(parents=True)
    ckpt = tmp_path / "cell17_rpt400_ckpt.json"
    ckpt.write_text("{}", encoding="utf-8")
    anchor_inputs.write_text(json.dumps({
        "split": "development",
        "cell_id": 17,
        "start_rpt_cycle": 400,
        "checkpoint_path": str(ckpt),
        "protocol_history": "D",
        "draw_start_11d": {"sampling_coordinates_11d": [0.1] * 11},
    }), encoding="utf-8")
    qv_path = data_dir / "LG_MJ1" / "observations" / "cell_17" / "rpt_400" / "observation_qv.npy"
    qv_path.parent.mkdir(parents=True)
    qv_arr = np.column_stack((np.linspace(0.0, 0.86, 100), np.linspace(4.2, 2.5, 100))).astype(np.float32)
    np.save(qv_path, qv_arr)
    qv_path.with_name("report.json").write_text(json.dumps({
        "endpoint_capacity_ah": float(qv_arr[-1, 0] * 3.5),
        "source_member": "DM/DM_17.csv",
        "observation_sha256": "abc123",
    }), encoding="utf-8")

    b0_cross = results_dir / diagnostic.B0_CROSS_SUMMARY
    b0_cross.parent.mkdir(parents=True)
    b0_cross.write_text(json.dumps({
        "groups": [
            {
                "cell_id": 17,
                "protocol_action": list(diagnostic.ACTION_BY_CODE[act]),
                "theta_log10": list(diagnostic.B0_LOG10),
                "delta_q_sim_mah": 50.0,
                "cycle0_branch_drift_q0_minus_qreload_mah": -1.0,
                "runner_status": "completed",
            }
            for act in ("M", "D", "H")
        ]
    }), encoding="utf-8")

    import argparse
    manifest_path = diagnostic.prepare_track(argparse.Namespace(
        track="direction_a_asym_stress_reservoir",
        results_dir=results_dir,
        data_dir=data_dir,
    ))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["candidate_count"] == 33
    assert manifest["fixed_denominator"] == 33
    assert manifest["full_grid_denominator"] == 36
    assert manifest["reused_e2_baseline_count"] == 3

    def write_synthetic_run(run_dir: Path, *, cid: str, l100_mah: float, convex: bool, r_ul: float, deplete_cyc: int | None) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        q0 = 3.01
        if convex:
            blocks = [0.010, 0.020, 0.030, l100_mah / 1000.0 - 0.060]
        else:
            b = (l100_mah / 1000.0) / 4.0
            blocks = [b + 0.002, b + 0.001, b - 0.001, b - 0.002]
        q_series = [q0]
        cur = q0
        for blk in blocks:
            for k in range(1, 26):
                q_series.append(cur - blk * k / 25.0)
            cur -= blk
        cap_series = []
        for idx, qval in enumerate(q_series):
            mpath = f"capacity_measurement_{idx:03d}.json"
            (run_dir / mpath).write_text(json.dumps({
                "measurements": [{"state_source": "independent_engine_fork"}],
            }), encoding="utf-8")
            cap_series.append({
                "measurement_cycle_number": idx,
                "status": "completed",
                "discharge_capacity_ah": qval,
                "measurement_protocol": "nominal_rpt_0p1c_mode",
                "full_nominal_rpt_complete": idx == 100,
                "result_path": mpath,
            })
        cycles_list = []
        for cyc in range(1, 101):
            cpath = f"cycle_{cyc:03d}.json"
            f_old = 0.974 if cyc == 1 else (0.974 - 0.0001 * (cyc - 1))
            f_new = 0.974 - 0.0001 * cyc
            res_vol = 0.0 if (deplete_cyc is not None and cyc >= deplete_cyc) else (r_ul * 1e-9 if r_ul > 0 else 0.0)
            traj = [{
                "phase": "return_discharge_1c_to_10pct_soc",
                "forward_status": "completed",
                "whole_cell_lithium_balance_residual_mol": 1e-12,
                "boundary_update": {
                    "state": {"accessible_fraction": f_new, "local": {"reservoir_volume_m3": res_vol}},
                    "diagnostics": {
                        "old_accessible_fraction": f_old,
                        "new_accessible_fraction": f_new,
                        "reaction_lithium_balance_residual_mol": 1e-12,
                        "post_reservoir_lithium_candidate_residual_mol": 1e-12,
                        "reaction_ec_balance_residual_mol": 1e-18,
                        "post_reservoir_ec_candidate_residual_mol": 1e-18,
                        "post_reservoir_volume_candidate_residual_m3": 1e-21,
                        "physical_pore_volume_conservation_residual_m3": 1e-21,
                        "solid_displacement_pore_residual_m3": 1e-21,
                    },
                },
            }]
            (run_dir / cpath).write_text(json.dumps({"result": {"trajectory": traj}}), encoding="utf-8")
            cycles_list.append({"cycle_number": cyc, "status": "completed", "result_path": cpath})
        mesh_checks = [
            {"domain": d, "exact_match": True}
            for d in ("negative electrode", "separator", "positive electrode", "negative particle", "positive particle")
        ]
        inj = {
            "added_volume_m3": r_ul * 1e-9,
            "added_lithium_mol": r_ul * 1e-9 * 1000.0,
            "added_ec_mol": r_ul * 1e-9 * 4541.0,
            "before": {"reservoir_volume_m3": 0.0, "reservoir_lithium_mol": 0.0, "reservoir_ec_mol": 0.0},
            "after": {
                "reservoir_volume_m3": r_ul * 1e-9,
                "reservoir_lithium_mol": r_ul * 1e-9 * 1000.0,
                "reservoir_ec_mol": r_ul * 1e-9 * 4541.0,
            },
        }
        (run_dir / "rpt400_tail.json").write_text(json.dumps({
            "equation_diagnostic": {
                "track": "direction_a_asym_stress_reservoir",
                "candidate_id": cid,
                "model_option_overrides": {
                    "loss of active material": ["asymmetric stress-driven", "stress-driven"],
                },
                "parameter_overrides": {},
                "extra_external_reservoir_ul": r_ul,
                "metal_porosity_lambda": 1.0,
                "graphite_volume_stress_mode": None,
                "allow_outside_registered_7d_prior": True,
            },
            "equation_diagnostic_reservoir_injection": inj,
            "engine_candidate_handoff_rebind": {
                "status": "completed",
                "candidate_initial_state_audit": {
                    "option_migration_pore_delta_m3": 0.0,
                    "electrolyte_lithium_delta_mol": 0.0,
                    "solid_lithium_delta_mol": {f"p{i}": 0.0 for i in range(6)},
                    "dry_pore_volume_preserved": True,
                    "dry_solid_inventory_preserved": True,
                    "mechanical_lam_increment_mol_before": 0.0,
                    "mechanical_lam_increment_mol_after": 0.0,
                    "external_jelly_roll_lithium_mol_preserved": 0.0,
                    "external_jelly_roll_ec_mol_preserved": 0.0,
                    "external_reservoir_lithium_mol_preserved": 0.0,
                    "external_reservoir_ec_mol_preserved": 0.0,
                },
                "differential_field_transfer": {"post_consistency_audit": {"mesh_checks": mesh_checks}},
            },
        }), encoding="utf-8")
        (run_dir / "adjacent_rpt_mscc_summary.json").write_text(json.dumps({
            "continuation": {
                "status": "completed",
                "completed_cycles": 100,
                "anchor_discharge_capacity_ah": 3.011,
                "baseline_0p1c_discharge_capacity_ah": float(qv_arr[-1, 0] * 3.5),
                "capacity_measurement_status": "completed",
                "capacity_measurement_series": cap_series,
                "cycles": cycles_list,
                "terminal_nominal_rpt": {
                    "status": "completed",
                    "full_rpt_protocol_complete": True,
                    "discharge_capacity_ah": q_series[-1],
                },
            }
        }), encoding="utf-8")

    # Populate 3 E2 baseline rows at (-6.56, r0) with H-D < 0.
    e2_summary_path = results_dir / diagnostic.E2_SUMMARY_RELATIVE
    e2_summary_path.parent.mkdir(parents=True, exist_ok=True)
    e2_rows = []
    for act, l100 in (("M", 61.0), ("D", 62.0), ("H", 59.0)):
        cid = DIRECTION_A_REUSED_E2_BASELINE_IDS[act]
        tdir = e2_summary_path.parent / "tasks" / cid
        rdir = tdir / "run"
        write_synthetic_run(rdir, cid=cid, l100_mah=l100, convex=False, r_ul=0.0, deplete_cyc=None)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "candidate_result.json").write_text(json.dumps({
            "status": "completed",
            "runner_status": "completed",
            "run_dir": str(rdir),
            "runner_summary_path": str(rdir / "adjacent_rpt_mscc_summary.json"),
        }), encoding="utf-8")
        e2_rows.append(diagnostic._metric_row(
            {
                "candidate_id": cid,
                "track": "e2_plating_porosity_graphite_lam",
                "anchor": "B",
                "anchor_source": manifest["anchors"][0],
                "cell_id": 17,
                "start_rpt_cycle": 400,
                "action_code": act,
                "action": list(diagnostic.ACTION_BY_CODE[act]),
                "seven_d_log10": [-17.0, -4.522879, -5.60206, -8.60206, -8.0, -6.56, -20.0],
                "extra_external_reservoir_ul": 0.0,
                "model_option_overrides": {"loss of active material": ("asymmetric stress-driven", "stress-driven")},
                "parameter_overrides": {},
                "allow_outside_registered_7d_prior": True,
            },
            task_root=e2_summary_path.parent / "tasks",
            results_path=results_dir,
        ))
    e2_summary_path.write_text(json.dumps({"candidate_rows": e2_rows}), encoding="utf-8")

    # Populate 33 Direction A synthetic runs where one triplet (-6.0, r=25) hits dual gate
    # and adding reservoir increases H-D across all beta_n.
    task_root = manifest_path.parent / "tasks"
    for row in manifest["rows"]:
        bn = float(row["beta_n_log10"])
        res = float(row["extra_external_reservoir_ul"])
        act = str(row["action_code"])
        if math.isclose(bn, -6.0, abs_tol=1e-12) and res == 25.0:
            l100 = {"M": 96.0, "D": 100.0, "H": 104.0}[act]
            convex = True
        else:
            base = 60.0 if res == 0.0 else (50.0 if res == 25.0 else 45.0)
            offset = {"M": 0.0, "D": 1.0, "H": -2.0 if res == 0.0 else (-1.0 if res == 25.0 else -0.5)}[act]
            l100 = base + offset
            convex = False
        tdir = task_root / row["candidate_id"]
        rdir = tdir / "run"
        write_synthetic_run(rdir, cid=row["candidate_id"], l100_mah=l100, convex=convex, r_ul=res, deplete_cyc=40 if res > 0 else None)
        (tdir / "candidate_result.json").write_text(json.dumps({
            "status": "completed",
            "runner_status": "completed",
            "run_dir": str(rdir),
            "runner_summary_path": str(rdir / "adjacent_rpt_mscc_summary.json"),
        }), encoding="utf-8")

    summary = diagnostic.aggregate_track(argparse.Namespace(
        track="direction_a_asym_stress_reservoir",
        results_dir=results_dir,
        data_dir=data_dir,
        manifest=manifest_path,
    ))
    assert summary["fixed_denominator"] == 33
    assert summary["terminal_candidate_count"] == 33
    assert len(summary["reused_e2_baseline_rows"]) == 3
    grid = summary["direction_a_grid_analysis"]
    assert grid["full_grid_denominator"] == 36
    assert grid["triplet_count"] == 12
    assert grid["dual_gate_hits_in_33_new"] == 3
    assert grid["dual_gate_hits_in_36_grid"] == 3
    assert grid["reservoir_interaction_on_H_minus_D"]["sign_summary"] == "positive_increases_H_minus_D"
    sample_row = summary["candidate_rows"][0]
    assert sample_row["initial_accessible_fraction_f0"] == pytest.approx(0.974)
    assert len(sample_row["q_over_f_by_cycle"]) == 101
    assert sample_row["q_over_f_0_ah"] == pytest.approx(3.01 / 0.974)
    assert grid["rate_order_1mAh_margin_triplets"] == 1

    # Lead A review regression guards:
    # 1. Breaking 101-point monotonicity must invalidate dual_gate_pass even if curve_screen_pass=True.
    broken_rows = [dict(r) for r in summary["candidate_rows"]]
    for item in broken_rows:
        if math.isclose(float(item["beta_n_log10"]), -6.0, abs_tol=1e-12) and float(item["extra_external_reservoir_ul"]) == 25.0:
            if item["action_code"] == "M":
                item["strictly_monotone_101_points"] = False
    broken_grid = diagnostic._direction_a_grid_analysis(broken_rows, summary["reused_e2_baseline_rows"])
    assert broken_grid["dual_gate_hits_in_33_new"] == 0
    assert broken_grid["dual_gate_hits_in_36_grid"] == 0
    assert broken_grid["l100_95_107_and_convex_rows_in_33_new"] == 3

    # 2. Duplicate coordinate keys in Direction A grid must raise ValueError instead of silent overwrite.
    dup_rows = [dict(r) for r in summary["candidate_rows"]]
    dup_rows[0] = {**dup_rows[1], "candidate_id": "duplicate-coord"}
    with pytest.raises(ValueError, match="duplicate Direction A grid coordinate"):
        diagnostic._direction_a_grid_analysis(dup_rows, summary["reused_e2_baseline_rows"])

    # 3. prepare-preflight for Direction A must emit Direction A probes, never E3 probes.
    preflight_dir_a = diagnostic._preflight_rows("direction_a_asym_stress_reservoir")
    assert [row["candidate_id"] for row in preflight_dir_a] == [
        "preflight_dirA_B_D_bnm6_r0",
        "preflight_dirA_B_D_bnm6_r25",
        "preflight_dirA_B_H_bnm6_r50",
    ]
    assert all(row["track"] == "direction_a_asym_stress_reservoir" for row in preflight_dir_a)
    with pytest.raises(ValueError, match="unsupported equation diagnostic preflight track"):
        diagnostic._preflight_rows("unknown_track")


def test_summarize_stress_lam_cycle_broadcasts_weights_and_fails_honestly() -> None:
    from mscc_simulation.equation_diagnostic import summarize_stress_lam_cycle

    class Variable:
        def __init__(self, entries, mesh=None):
            self.entries = np.asarray(entries, dtype=np.float64)
            self.mesh = mesh

    class Solution:
        def __init__(self, values, *, d_edges=(0.25, 0.75)):
            self.t = np.array([0.0, 1.0])
            mesh = SimpleNamespace(d_edges=np.asarray(d_edges, dtype=np.float64))
            self.all_models = [SimpleNamespace(mesh={"negative electrode": mesh})]
            self._values = values

        def __getitem__(self, name):
            return self._values[name]

    radial_name = "Negative particle surface radial stress [Pa]"
    tangential_name = "Negative particle surface tangential stress [Pa]"
    parameters = {
        "Negative electrode critical stress [Pa]": 1.0,
        "Negative electrode LAM constant exponential term": 1.0,
    }
    radial_1d = Variable([-3.0, -3.0])
    tangential_2d = Variable([[0.0, 0.0], [3.0, 3.0]])
    summary = summarize_stress_lam_cycle(
        Solution({radial_name: radial_1d, tangential_name: tangential_2d}),
        parameters,
    )
    assert summary["status"] == "available"
    assert summary["spatial_average"] == "negative_electrode_axial_cell_width_weighted"
    assert summary["compressive_stress_pa_s"] == pytest.approx(0.25)
    assert summary["tensile_stress_pa_s"] == pytest.approx(0.75)
    assert summary["compressive_stress_power_integral_s"] == pytest.approx(0.25)
    assert summary["tensile_stress_power_integral_s"] == pytest.approx(0.75)

    two_dimensional = summarize_stress_lam_cycle(
        Solution({
            radial_name: Variable([[-3.0, -3.0], [-3.0, -3.0]]),
            tangential_name: tangential_2d,
        }),
        parameters,
    )
    assert two_dimensional["status"] == "available"
    assert two_dimensional["compressive_stress_pa_s"] == pytest.approx(0.25)
    assert two_dimensional["tensile_stress_pa_s"] == pytest.approx(0.75)

    missing = summarize_stress_lam_cycle(
        Solution({radial_name: radial_1d}), parameters
    )
    assert missing["status"] == "unavailable"
    assert missing["reason"] == "missing_stress_variables"
    assert tangential_name in missing["missing_variables"]

    grid_mismatch = summarize_stress_lam_cycle(
        Solution(
            {radial_name: radial_1d, tangential_name: tangential_2d},
            d_edges=(0.2, 0.3, 0.5),
        ),
        parameters,
    )
    assert grid_mismatch["status"] == "unavailable"
    assert grid_mismatch["reason"] == "stress_spatial_grid_mismatch"

    nonfinite = summarize_stress_lam_cycle(
        Solution({
            radial_name: Variable([[-3.0, np.nan], [-3.0, -3.0]]),
            tangential_name: tangential_2d,
        }),
        parameters,
    )
    assert nonfinite["status"] == "unavailable"
    assert nonfinite["reason"] == "nonfinite_stress_field"
    for invalid_parameters in (
        {**parameters, "Negative electrode critical stress [Pa]": 0.0},
        {**parameters, "Negative electrode LAM constant exponential term": 0.0},
    ):
        invalid = summarize_stress_lam_cycle(
            Solution({radial_name: radial_1d, tangential_name: tangential_2d}),
            invalid_parameters,
        )
        assert invalid["status"] == "unavailable"
        assert invalid["reason"] == "invalid_stress_lam_parameters"


def test_named_mscc_event_check_requires_exact_complete_protocol_events() -> None:
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    phases = [
        ("cc_10_20", "CustomTermination", "mscc_cc_10_20 SOC 0.2 target"),
        ("cc_20_40", "CustomTermination", "mscc_cc_20_40 SOC 0.4 target"),
        ("cc_40_60", "CustomTermination", "mscc_cc_40_60 SOC 0.6 target"),
        ("cc_60_80", "CustomTermination", "mscc_cc_60_80 SOC 0.8 target"),
        ("cv_4p2v_until_0p05c", "CurrentTermination", "abs(Current [A]) < 0.175 [A]"),
        (
            "return_discharge_1c_to_10pct_soc",
            "CustomTermination",
            "mscc_return_discharge SOC 0.1 target",
        ),
    ]

    def trace(phase, termination_kind, event_name, *, event_completed=True):
        return {
            "phase": phase,
            "forward_status": "completed",
            "termination_kind": termination_kind,
            "termination_event_name": event_name,
            "event_completed": event_completed,
        }

    full = [trace(*item) for item in phases]
    assert diagnostic._named_mscc_event_check(full)["pass"] is True

    early = [
        trace("cc_10_20", "VoltageTermination", "Voltage > 4.2 [V]"),
        trace(*phases[4]),
        trace(*phases[5]),
    ]
    assert diagnostic._named_mscc_event_check(early)["pass"] is True

    early_425 = [
        trace("cc_10_20", "VoltageTermination", "Voltage > 4.25 [V]"),
        trace(*phases[4]),
        trace(*phases[5]),
    ]
    assert diagnostic._named_mscc_event_check(early_425)["pass"] is False

    missing_step = full[:1] + full[2:]
    assert diagnostic._named_mscc_event_check(missing_step)["pass"] is False

    incomplete_event = [dict(item) for item in full]
    incomplete_event[1]["event_completed"] = False
    assert diagnostic._named_mscc_event_check(incomplete_event)["pass"] is False
    incomplete_event[1]["event_completed"] = 1
    assert diagnostic._named_mscc_event_check(incomplete_event)["pass"] is False

    low_voltage_return = [dict(item) for item in full]
    low_voltage_return[-1].update({
        "termination_kind": "VoltageTermination",
        "termination_event_name": "Voltage < 2.5 [V]",
    })
    assert diagnostic._named_mscc_event_check(low_voltage_return)["pass"] is False


def test_lam_lli_merge_preserves_sign_units_and_missingness(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    first = diagnostic._lam_lli_from_degradation({
        "negative_lam_lithium_loss_mol": 2e-6,
        "planar_sei_lithium_loss_mol": 2e-6,
        "crack_sei_lithium_loss_mol": 3e-6,
        "plating_lithium_loss_mol": -10e-6,
    })
    second = diagnostic._lam_lli_from_degradation({
        "negative_lam_lithium_loss_mol": 3e-6,
        "planar_sei_lithium_loss_mol": 1e-6,
        "crack_sei_lithium_loss_mol": 2e-6,
        "plating_lithium_loss_mol": -8e-6,
    })
    assert first["LLI_SEI_plus_net_plating_mol"] == pytest.approx(-5e-6)
    assert second["LLI_SEI_plus_net_plating_mol"] == pytest.approx(-5e-6)
    merged = diagnostic._merge_lam_lli_records(
        [
            {**first, "cycle_number": 1, "cycle_status": "completed"},
            {**second, "cycle_number": 2, "cycle_status": "completed"},
        ],
        expected_cycle_numbers=[1, 2],
        complete_cycles=2,
    )
    assert merged["LAM_NE_lithium_loss_mol"] == pytest.approx(5e-6)
    assert merged["LLI_SEI_plus_net_plating_mol"] == pytest.approx(-10e-6)
    assert merged["LAM_PE_lithium_loss_mol"] is None
    assert merged["available_partial_LAM_PE_lithium_loss_mol"] is None

    run_dir = tmp_path / "lam_cycle_run"
    run_dir.mkdir()
    (run_dir / "cycle.json").write_text(
        json.dumps({
            "result": {
                "trajectory": [],
                "degradation": {
                    "negative_lam_lithium_loss_mol": 2e-6,
                    "planar_sei_lithium_loss_mol": 1e-6,
                    "crack_sei_lithium_loss_mol": 2e-6,
                    "plating_lithium_loss_mol": -4e-6,
                },
            }
        }),
        encoding="utf-8",
    )
    audited = diagnostic._cycle_diagnostics(
        {
            "completed_cycles": 1,
            "cycles": [{
                "cycle_number": 1,
                "status": "completed",
                "result_path": "cycle.json",
            }],
        },
        run_dir,
    )
    assert audited["degradation_lam_lli_total"]["LAM_NE_lithium_loss_mol"] == pytest.approx(2e-6)
    assert audited["degradation_channel_semantics"]["LAM_NE_lithium_loss_mol"]["unit"] == "mol"
    assert audited["degradation_channel_semantics"]["LAM_NE_lithium_loss_mol"]["dimensionless_lam_fraction"] is False
    assert audited["degradation_channel_semantics"]["LLI_SEI_plus_net_plating_mol"]["plating_sign_preserved"] is True


def test_cycle_diagnostics_audits_enabled_stress_telemetry(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_equation_diagnostic as diagnostic

    run_dir = tmp_path / "stress_cycle_run"
    run_dir.mkdir()
    cc_phase = "cc_10_20"
    cv_phase = "cv_4p2v_until_0p05c"
    return_phase = "return_discharge_1c_to_10pct_soc"
    stress = {
        "status": "available",
        "compressive_stress_pa_s": 1.0,
        "tensile_stress_pa_s": 2.0,
        "compressive_stress_power_integral_s": 0.1,
        "tensile_stress_power_integral_s": 0.2,
        "peak_compressive_stress_pa": 3.0,
        "peak_tensile_stress_pa": 4.0,
    }
    trajectory = [
        {
            "phase": cc_phase,
            "forward_status": "completed",
            "termination_kind": "VoltageTermination",
            "termination_event_name": "Voltage > 4.2 [V]",
            "event_completed": True,
            "equation_diagnostic_batch_phases": [cc_phase, cv_phase],
        },
        {
            "phase": cv_phase,
            "forward_status": "completed",
            "termination_kind": "CurrentTermination",
            "termination_event_name": "abs(Current [A]) < 0.175 [A]",
            "event_completed": True,
            "equation_diagnostic_batch_phases": [cc_phase, cv_phase],
            "equation_diagnostic_stress_lam": stress,
        },
        {
            "phase": return_phase,
            "forward_status": "completed",
            "termination_kind": "CustomTermination",
            "termination_event_name": "mscc_return_discharge SOC 0.1 target",
            "event_completed": True,
            "equation_diagnostic_batch_phases": [return_phase],
            "equation_diagnostic_stress_lam": stress,
        },
    ]
    (run_dir / "cycle.json").write_text(
        json.dumps({"result": {"trajectory": trajectory}}),
        encoding="utf-8",
    )
    audited = diagnostic._cycle_diagnostics(
        {
            "completed_cycles": 1,
            "cycles": [{
                "cycle_number": 1,
                "status": "completed",
                "result_path": "cycle.json",
            }],
        },
        run_dir,
        stress_telemetry_expected=True,
    )
    cycle = audited["cycles"][0]
    assert cycle["named_event_audit"]["pass"] is True
    assert cycle["equation_diagnostic_stress_batch_coverage_pass"] is True
    assert cycle["equation_diagnostic_stress_lam"]["status"] == "available"
    assert cycle["equation_diagnostic_stress_lam"]["compressive_stress_pa_s"] == pytest.approx(2.0)
    assert audited["equation_diagnostic_stress_lam_total"]["status"] == "available"


def test_mscc_engine_stress_telemetry_keeps_step_event_and_reports_errors(monkeypatch) -> None:
    from contextlib import nullcontext

    from mscc_simulation import equation_diagnostic, mscc_engine, spatial_average, wetted_domain_forward
    from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

    class FakeRunner:
        def __init__(self, **_kwargs):
            pass

    coupled = {
        "status": "cycle_physical_state_rejected",
        "rejection_reasons": ["test_rejection"],
        "forward": {
            "status": "completed",
            "continuation_solution": object(),
            "step_results": [{
                "termination_kind": "CustomTermination",
                "termination_event_name": "mscc_cc_10_20 SOC 0.2 target",
                "event_completed": True,
            }],
        },
    }
    monkeypatch.setattr(spatial_average, "corrected_spatial_averages", nullcontext)
    monkeypatch.setattr(mscc_engine, "_MSCCWettedDomainForward", FakeRunner)
    monkeypatch.setattr(
        wetted_domain_forward,
        "_run_coupled_boundary_cycle",
        lambda *_args, **_kwargs: coupled,
    )

    engine = object.__new__(mscc_engine.JouleMj1MSCCEngine)
    engine._cycles_completed = 0
    engine._state_provenance = {"cell_id": 1, "rpt_cycle": 100}
    engine.input_source = None
    engine.parameter_values = {}
    engine.log10_7d_parameters = ()
    engine.solver_factory = object
    engine.amount_tolerance_mol = 2e-9
    engine.volume_tolerance_m3 = 1e-11
    engine.max_step_duration = 600.0
    engine.var_pts = {}
    engine.progress_callback = None
    engine._state = None
    engine.boundary = object()
    engine.mechanical_lam_increment_mol = 0.0
    engine.ec_partial_molar_volume_m3_mol = 1.0
    engine._trajectory = []
    engine._call_trajectory = []
    engine.equation_diagnostic = EquationDiagnosticSpec(
        "telemetry-probe",
        "telemetry-probe",
        enable_stress_lam_telemetry=True,
    )
    engine._handoff = lambda: object()

    solution = coupled["forward"]["continuation_solution"]
    calls = []

    def summary(value, parameter_values):
        calls.append((value, parameter_values))
        return {"status": "available", "compressive_stress_pa_s": 1.25}

    monkeypatch.setattr(equation_diagnostic, "summarize_stress_lam_cycle", summary)
    status = engine._run_segment(
        spec={"phase": "cc_10_20"},
        group="mscc_charge",
    )
    assert status[0] == "physical_state_rejected"
    assert calls == [(solution, engine.parameter_values)]
    trace = engine._trajectory[-1]
    assert trace["event_completed"] is True
    assert trace["equation_diagnostic_batch_phases"] == ["cc_10_20"]
    assert trace["equation_diagnostic_stress_lam"] == {
        "status": "available",
        "compressive_stress_pa_s": 1.25,
    }

    engine._trajectory.clear()
    engine._call_trajectory.clear()

    def fail_summary(*_args, **_kwargs):
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr(equation_diagnostic, "summarize_stress_lam_cycle", fail_summary)
    engine._run_segment(spec={"phase": "cc_10_20"}, group="mscc_charge")
    failed_trace = engine._trajectory[-1]
    assert failed_trace["event_completed"] is True
    assert failed_trace["equation_diagnostic_stress_lam"]["status"] == "unavailable"
    assert failed_trace["equation_diagnostic_stress_lam"]["reason"].startswith(
        "stress_summary_error:RuntimeError"
    )
