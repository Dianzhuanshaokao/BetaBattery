"""CLI and file collection tests for the adjacent-RPT campaign entry point."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior
from scripts import joule_mj1_7d_interval_campaign as campaign


def test_catalog_cli_writes_authoritative_index_and_directory_readme(tmp_path, monkeypatch):
    index = {
        "expected_keys": [[1, 100, 200]],
        "intervals": [{
            "cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
            "status": "ready", "failure_reason": None,
        }],
        "feature_dimension": 433,
    }
    monkeypatch.setattr(campaign, "build_interval_index", lambda **_kwargs: index)
    output_dir = tmp_path / "catalog"
    assert campaign.main(["catalog", "--output-dir", str(output_dir)]) == 0
    written = json.loads((output_dir / "interval_index.json").read_text(encoding="utf-8"))
    assert written["expected_keys"] == [[1, 100, 200]]
    assert "authoritative" in (output_dir / "README.md").read_text(encoding="utf-8")


def test_task_table_reader_loads_only_planned_candidate_features(tmp_path):
    candidate_dir = tmp_path / "cell_1/rpt_100_200/candidate_0001"
    candidate_dir.mkdir(parents=True)
    metadata = {
        "candidate_id": 1,
        "cell_id": 1,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "status": "completed",
        "theta_log10": [-18, -4, -7, -10, -17, -8, -24],
        "initial_11d_source": "posterior_summary_mean_at_start_rpt",
        "simulated_end_11d_source": "sbi_from_simulated_qv",
        "output_dir": "cell_1/rpt_100_200/candidate_0001",
        "feature_path": "candidate_features.npz",
    }
    (candidate_dir / "candidate.json").write_text(json.dumps(metadata), encoding="utf-8")
    np.savez(
        candidate_dir / "candidate_features.npz",
        simulated_end_qv=np.zeros((100, 2), dtype=np.float32),
        simulated_end_capacity_ah=np.asarray(3.0, dtype=np.float32),
        simulated_end_11d_coordinates=np.zeros(11, dtype=np.float32),
    )
    rogue_dir = tmp_path / "rogue/candidate_9999"
    rogue_dir.mkdir(parents=True)
    (rogue_dir / "candidate.json").write_text(json.dumps(metadata), encoding="utf-8")
    plan_table = tmp_path / "candidate_plan.npz"
    np.savez(
        plan_table,
        task_id=np.asarray([1], dtype=np.int32), candidate_id=np.asarray([1], dtype=np.int32),
        draw_index=np.asarray([1], dtype=np.int32), candidate_within_interval=np.asarray([0], dtype=np.int16),
        cell_id=np.asarray([1], dtype=np.int16), start_rpt_cycle=np.asarray([100], dtype=np.int16),
        end_rpt_cycle=np.asarray([200], dtype=np.int16), split=np.asarray(["development"], dtype="U12"),
        protocol_code=np.asarray(["M"], dtype="U1"), protocol_history=np.asarray(["DMMMM"], dtype="U5"),
        theta_log10=np.zeros((1, 7), dtype=np.float64), seed=np.asarray([7], dtype=np.int64),
    )

    candidates = campaign._read_candidate_plan_outputs(plan_table, tmp_path)

    assert len(candidates) == 1
    assert candidates[0]["simulated_end_qv"].shape == (100, 2)
    assert candidates[0]["simulated_end_capacity_ah"].shape == ()
    assert candidates[0]["simulated_end_11d_coordinates"].shape == (11,)
    assert candidates[0]["simulated_end_11d_source"] == "sbi_from_simulated_qv"
    assert candidates[0]["candidate_id"] == 1


def _catalog_fixture(path):
    index = {
        "expected_keys": [[1, 100, 200], [2, 100, 200], [3, 100, 200]],
        "feature_dimension": 433,
        "feature_names": [f"f{i}" for i in range(433)],
        "intervals": [],
    }
    for cell, code in ((1, "M"), (2, "D"), (3, "H")):
        index["intervals"].append({
            "cell_id": cell, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
            "split": "development", "status": "ready", "failure_reason": None,
            "forward_dir": None, "candidates": [],
            "protocol_history": f"D{code}MMM",
            "protocol_code": code,
            "protocol": {"numeric_parameters": [0.5, 3.8, 0.1, 0.5, 4.2, 0.05, 1.0, 2.5, 0.1]},
            "initial_11d": {"source": "posterior_summary_mean_at_start_rpt", "sampling_coordinates": [0.0] * 11},
            "start_observation": {"report": f"cell_{cell}/rpt_100/report.json", "capacity_ah": 3.0},
            "observed_end_observation": {"report": f"cell_{cell}/rpt_200/report.json", "capacity_ah": 2.9},
        })
    path.write_text(json.dumps(index), encoding="utf-8")
    return index


def test_formal_plan_uses_one_global_prior_stream_and_chunks_by_live_limit(tmp_path, monkeypatch):
    index_path = tmp_path / "interval_index.json"
    _catalog_fixture(index_path)
    monkeypatch.setattr(campaign, "_slurm_array_task_limit", lambda: 2)
    monkeypatch.setattr(campaign, "_findmnt", lambda _path: ("/", "/dev/root", "ext4"))
    output_dir = tmp_path / "formal_plan"
    assert campaign.main([
        "plan", "--index", str(index_path), "--output-dir", str(output_dir),
        "--candidates-per-interval", "2", "--seed", "7", "--max-concurrent", "2",
        "--results-root", str(tmp_path / "results"), "--lab-root", str(tmp_path / "lab"),
    ]) == 0
    plan = json.loads((output_dir / "candidate_plan.json").read_text(encoding="utf-8"))
    with np.load(output_dir / "candidate_plan.npz", allow_pickle=False) as table:
        theta = table["theta_log10"]
        task_ids = table["task_id"]
        pending = table["pending_task_ids"]

    prior = JouleMj1SevenDPrior(generator=torch.Generator(device="cpu").manual_seed(7))
    expected = prior.sample((6,)).numpy()
    assert theta.shape == (6, 7)
    assert np.array_equal(theta, expected)
    assert np.array_equal(task_ids, np.arange(6))
    assert np.isfinite(theta).all()
    assert torch.all(prior.support.check(torch.as_tensor(theta)))
    assert plan["candidate_count_per_interval"] == 2
    assert plan["protocol_counts"] == {"M": 2, "D": 2, "H": 2}
    assert plan["representative_task_ids_by_protocol"] == {"M": 0, "D": 2, "H": 4}
    assert pending.tolist() == [1, 3, 5]
    assert plan["array"]["chunks"] == [
        {"task_offset": 0, "task_count": 2, "array_expression": "0-1%2"},
        {"task_offset": 2, "task_count": 1, "array_expression": "0-0%2"},
    ]


def test_array_offset_maps_to_global_task_id(tmp_path):
    task_table = tmp_path / "tasks.npz"
    np.savez(task_table, task_id=np.arange(6), pending_task_ids=np.asarray([1, 3, 5]))
    plan = {"submission": {"array_task_ids": [1, 3, 5]}}

    assert campaign._task_id_for_array_position(plan, task_table, task_offset=2, array_id=0) == 5
    with pytest.raises(ValueError, match="outside the pending"):
        campaign._task_id_for_array_position(plan, task_table, task_offset=3, array_id=0)


def test_array_submission_chunks_with_offsets_and_afterany_dependency(tmp_path, monkeypatch):
    plan_path = tmp_path / "candidate_plan.json"
    task_table = tmp_path / "candidate_plan.npz"
    np.savez(
        task_table,
        task_id=np.arange(6, dtype=np.int32),
        candidate_id=np.arange(6, dtype=np.int32),
        draw_index=np.arange(6, dtype=np.int32),
        candidate_within_interval=np.tile(np.arange(2, dtype=np.int16), 3),
        cell_id=np.repeat(np.arange(1, 4, dtype=np.int16), 2),
        start_rpt_cycle=np.full(6, 100, dtype=np.int16),
        end_rpt_cycle=np.full(6, 200, dtype=np.int16),
        split=np.asarray(["development"] * 6, dtype="U12"),
        protocol_code=np.asarray(["M", "M", "D", "D", "H", "H"], dtype="U1"),
        protocol_history=np.asarray(["DMMMM", "DMMMM", "DDMMM", "DDMMM", "DHMMM", "DHMMM"], dtype="U5"),
        theta_log10=np.zeros((6, 7), dtype=np.float64),
        seed=np.full(6, 7, dtype=np.int64),
    )
    plan = {
        "task_table": task_table.name,
        "interval_index": "interval_index.json",
        "candidate_root": str(tmp_path / "candidates"),
        "representative_task_ids_by_protocol": {"M": 0, "D": 2, "H": 4},
        "array": {"max_concurrent": 2},
        "submission": {
            "submitted_task_ids": [0, 2, 4],
            "jobs": [
                {"kind": "single_task", "task_id": 0, "job_id": "10"},
                {"kind": "single_task", "task_id": 2, "job_id": "11"},
                {"kind": "single_task", "task_id": 4, "job_id": "12"},
            ],
        },
    }
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(campaign, "_slurm_array_task_limit", lambda: 2)
    submitted = []

    def fake_sbatch(*, export, array_expression=None, dependency=None,
                    dependency_type="afterok", script_path=None):
        submitted.append({"array": array_expression, "dependency": dependency,
                          "dependency_type": dependency_type})
        return str(100 + len(submitted))

    monkeypatch.setattr(campaign, "_submit_sbatch", fake_sbatch)
    args = SimpleNamespace(
        plan=plan_path, data_root=tmp_path / "data", results_root=tmp_path / "results",
    )

    assert campaign.submit_arrays(args) == 0
    saved = json.loads(plan_path.read_text(encoding="utf-8"))
    assert saved["submission"]["array_task_ids"] == [1, 3, 5]
    assert [call["array"] for call in submitted] == ["0-1%2", "0-0%2"]
    assert submitted[0]["dependency"] == "10:11:12"
    assert submitted[1]["dependency"] == "101"


def test_collect_updates_existing_interval_index_without_overwrite_flag(tmp_path):
    data_root = tmp_path / "data"
    observation_root = data_root / "LG_MJ1" / "observations"
    start_dir = observation_root / "cell_1/rpt_100"
    start_dir.mkdir(parents=True)
    start_qv = np.column_stack((np.linspace(0.0, 3.0 / 3.5, 100), np.linspace(1.0, 0.0, 100))).astype(np.float32)
    np.save(start_dir / "observation_qv.npy", start_qv)
    (start_dir / "report.json").write_text(json.dumps({"endpoint_capacity_ah": 3.0}), encoding="utf-8")

    output_dir = tmp_path / "campaign"
    output_dir.mkdir()
    interval = {
        "cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200, "split": "development",
        "status": "ready", "failure_reason": None, "forward_dir": None, "candidates": [],
        "protocol": {"numeric_parameters": [0.5, 3.8, 0.1, 0.5, 4.2, 0.05, 1.0, 2.5, 0.1]},
        "initial_11d": {"sampling_coordinates": [0.0] * 11, "source": "posterior_summary_mean_at_start_rpt"},
        "start_observation": {"report": "cell_1/rpt_100/report.json", "capacity_ah": 3.0},
    }
    index_path = output_dir / "interval_index.json"
    index_path.write_text(json.dumps({
        "expected_keys": [[1, 100, 200]], "intervals": [interval],
        "feature_names": [f"feature_{i}" for i in range(433)], "feature_dimension": 433,
    }), encoding="utf-8")
    task_table_path = output_dir / "candidate_plan.npz"
    np.savez(
        task_table_path,
        task_id=np.asarray([0]), candidate_id=np.asarray([0]), draw_index=np.asarray([0]),
        candidate_within_interval=np.asarray([0]), cell_id=np.asarray([1]),
        start_rpt_cycle=np.asarray([100]), end_rpt_cycle=np.asarray([200]),
        split=np.asarray(["development"], dtype="U12"), protocol_code=np.asarray(["M"], dtype="U1"),
        protocol_history=np.asarray(["DMMMM"], dtype="U5"), theta_log10=np.zeros((1, 7)),
        seed=np.asarray([7]),
    )
    candidate_root = output_dir / "candidates"
    candidate_dir = candidate_root / "cell_1/rpt_100_200/candidate_0000"
    candidate_dir.mkdir(parents=True)
    (candidate_dir / "candidate.json").write_text(json.dumps({
        "candidate_id": 0, "cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
        "status": "completed", "output_dir": "cell_1/rpt_100_200/candidate_0000",
        "theta_log10": [0.0] * 7, "initial_11d_source": "posterior_summary_mean_at_start_rpt",
        "simulated_end_11d_source": "sbi_from_simulated_qv", "feature_path": "candidate_features.npz",
    }), encoding="utf-8")
    np.savez(
        candidate_dir / "candidate_features.npz",
        simulated_end_qv=start_qv,
        simulated_end_capacity_ah=np.asarray(3.0),
        simulated_end_11d_coordinates=np.zeros(11),
    )
    plan_path = output_dir / "candidate_plan.json"
    plan_path.write_text(json.dumps({
        "interval_index": "interval_index.json", "task_table": "candidate_plan.npz",
        "candidate_root": str(candidate_root), "representative_task_ids_by_protocol": {"M": 0},
    }), encoding="utf-8")

    assert campaign.main(["collect", "--plan", str(plan_path), "--data-root", str(data_root)]) == 0
    assert (output_dir / "dataset.npz").is_file()
    updated = json.loads(index_path.read_text(encoding="utf-8"))
    assert updated["dataset"]["row_count"] == 1
    assert updated["intervals"][0]["candidates"][0]["feature_status"] == "included_in_dataset"


def test_sbi_feature_failure_preserves_completed_p2d_and_does_not_raise(tmp_path, monkeypatch):
    index = _catalog_fixture(tmp_path / "interval_index.json")
    index_path = tmp_path / "interval_index.json"
    (tmp_path / "LG_MJ1/observations").mkdir(parents=True)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    candidate_spec = {
        "candidate_id": 77, "task_id": 77, "cell_id": 1,
        "start_rpt_cycle": 100, "end_rpt_cycle": 200,
        "theta_log10": [-18, -4.2, -7, -10, -17, -8, -24],
        "candidate_role": "training_prior_draw", "candidate_source": "registered_prior",
        "proposal": "test prior", "seed": 7,
    }
    spec_path = tmp_path / "candidate.json"
    spec_path.write_text(json.dumps(candidate_spec), encoding="utf-8")
    output_root = tmp_path / "candidates"

    def fake_run_interval_candidate(_config, *, output_dir, **_kwargs):
        output_dir.mkdir(parents=True, exist_ok=True)
        curve = np.column_stack((np.linspace(0.0, 3.0 / 3.5, 100), np.linspace(1.0, 0.0, 100)))
        campaign._publish_json(output_dir / "summary.json", {
            "status": "completed", "accepted_cycle_count": 100,
            "rpt_comparisons": {"200": {
                "simulated_qv_encoded": curve.tolist(), "model_capacity_ah": 3.0,
                "rpt_qv_rmse_v": 0.01, "capacity_abs_error_ah": 0.1,
            }},
        })
        return 0

    import calibration.joule_mj1_7d_interval_runner as runner
    monkeypatch.setattr(runner, "run_interval_candidate", fake_run_interval_candidate)
    monkeypatch.setattr(
        campaign, "_summarize_endpoint_11d",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("SBI unavailable")),
    )
    args = SimpleNamespace(
        index=index_path, candidate_spec=spec_path, candidate_root=output_root,
        data_root=tmp_path, results_root=tmp_path / "results",
        config=campaign.PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json",
    )

    assert campaign.run_candidate(args) == 0
    result_dir = output_root / "cell_1/rpt_100_200/candidate_0077"
    candidate = json.loads((result_dir / "candidate.json").read_text(encoding="utf-8"))
    with np.load(result_dir / "candidate_features.npz", allow_pickle=False) as features:
        assert features["simulated_end_qv"].shape == (100, 2)
        assert "simulated_end_11d_coordinates" not in features.files
    assert candidate["status"] == "completed"
    assert candidate["feature_status"] == "failed"
    assert candidate["feature_failure"]["stage"] == "simulated_end_11d_sbi"
    assert candidate["simulated_end_11d_source"] is None


def test_sbi_summary_is_attached_to_simulated_endpoint_features(tmp_path, monkeypatch):
    index = _catalog_fixture(tmp_path / "interval_index.json")
    index_path = tmp_path / "interval_index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    candidate_spec = {
        "candidate_id": 78, "task_id": 78, "cell_id": 1,
        "start_rpt_cycle": 100, "end_rpt_cycle": 200,
        "theta_log10": [-18, -4.2, -7, -10, -17, -8, -24],
        "candidate_role": "training_prior_draw", "candidate_source": "registered_prior",
        "proposal": "test prior", "seed": 7,
    }
    spec_path = tmp_path / "candidate.json"
    spec_path.write_text(json.dumps(candidate_spec), encoding="utf-8")
    output_root = tmp_path / "candidates"

    def fake_run_interval_candidate(_config, *, output_dir, **_kwargs):
        output_dir.mkdir(parents=True, exist_ok=True)
        curve = np.column_stack((np.linspace(0.0, 3.0 / 3.5, 100), np.linspace(1.0, 0.0, 100)))
        campaign._publish_json(output_dir / "summary.json", {
            "status": "completed", "accepted_cycle_count": 100,
            "rpt_comparisons": {"200": {
                "simulated_qv_encoded": curve.tolist(), "model_capacity_ah": 3.0,
                "rpt_qv_rmse_v": 0.01, "capacity_abs_error_ah": 0.1,
            }},
        })
        return 0

    import calibration.joule_mj1_7d_interval_runner as runner
    monkeypatch.setattr(runner, "run_interval_candidate", fake_run_interval_candidate)
    expected_coordinates = np.linspace(-15.0, 0.5, 11)
    monkeypatch.setattr(campaign, "_summarize_endpoint_11d", lambda *_args, **_kwargs: {
        "coordinates": expected_coordinates,
        "std": np.full(11, 0.1),
        "sample_count": 1000,
        "coordinate_space": "registered_sbi_sampling_coordinates",
        "summary_statistic": "arithmetic_sample_mean",
        "std_convention": "population",
    })
    args = SimpleNamespace(
        index=index_path, candidate_spec=spec_path, candidate_root=output_root,
        data_root=tmp_path, results_root=tmp_path / "results",
        config=campaign.PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json",
    )

    assert campaign.run_candidate(args) == 0
    result_dir = output_root / "cell_1/rpt_100_200/candidate_0078"
    candidate = json.loads((result_dir / "candidate.json").read_text(encoding="utf-8"))
    with np.load(result_dir / "candidate_features.npz", allow_pickle=False) as features:
        assert np.array_equal(features["simulated_end_11d_coordinates"], expected_coordinates.astype(np.float32))
        assert np.array_equal(features["simulated_end_11d_std"], np.full(11, 0.1, dtype=np.float32))
        assert int(features["simulated_end_11d_sample_count"]) == 1000
    assert candidate["status"] == "completed"
    assert candidate["feature_status"] == "complete"
    assert candidate["simulated_end_11d_source"] == "sbi_from_simulated_qv"
