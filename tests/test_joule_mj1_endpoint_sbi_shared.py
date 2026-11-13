from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import calibration.joule_mj1_endpoint_sbi_shared as shared
from project_paths import PROJECT_ROOT
from scripts import joule_mj1_endpoint_sbi_shared as shared_cli


def test_fixed_update_stream_stops_after_2000_minibatches_even_when_pass_has_multiple_batches():
    class Loader:
        batch_size = 256

        def __init__(self):
            self.passes = 0

        def __len__(self):
            return 3

        def __iter__(self):
            self.passes += 1
            return iter(("a", "b", "c"))

    class Network:
        def __init__(self):
            self.train_calls = 0
            self.eval_calls = 0

        def train(self):
            self.train_calls += 1

        def eval(self):
            self.eval_calls += 1

    class Inference:
        def __init__(self):
            self._neural_net = Network()
            self.updates = 0

        def _train_epoch(self, batches, clip_max_norm, loss_args):
            assert len(batches) == 1
            self.updates += 1
            return 1.25

    loader = Loader()
    inference = Inference()
    losses, stats = shared._run_exact_update_loop(
        inference,
        loader,
        updates=2000,
        clip_max_norm=21.0,
        loss_args=None,
        training_example_count=770,
    )

    assert len(losses) == inference.updates == 2000
    assert inference._neural_net.train_calls == 2000
    assert inference._neural_net.eval_calls == 1
    assert loader.passes == 667
    assert stats["optimizer_steps"] == 2000
    assert stats["training_example_count"] == 770
    assert stats["steps_per_full_data_pass"] == 3
    assert stats["full_data_passes_completed"] == 666
    assert stats["partial_pass_batches"] == 2
    assert stats["rows_dropped_per_full_pass"] == 770 - 3 * 256
    assert stats["rows_presented_total"] == 2000 * 256
    assert 2000 != 2000 * len(loader)


def test_shared_prepare_reports_all_expected_groups_without_fabricating_attempts():
    config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    report = shared.summarize_shared_pool_status(
        config,
        dataset_roots={},
        checkpoint_paths={},
    )

    assert report["status"] == "inputs_incomplete"
    assert report["initialization_semantics_compatible"] is False
    assert report["expected_endpoint_count"] == 12
    assert report["expected_attempt_count_total"] == 12000
    assert report["actual_attempt_count_total"] is None
    assert report["attempts_are_not_fabricated"] is True
    assert all(pool["status"] == "unknown" for pool in report["pools"])
    assert all(pool["actual_attempt_count"] is None for pool in report["pools"])


def test_preflight_only_accepts_zero_attempts_from_explicit_not_attempted_marker(tmp_path):
    config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    explicit = tmp_path / "cell_8"
    explicit.mkdir()
    (explicit / "not_attempted.json").write_text(
        '{"status":"not_attempted","attempts_created":false,"attempted_count":0}',
        encoding="utf-8",
    )
    incomplete = tmp_path / "cell_21"
    incomplete.mkdir()
    (incomplete / "not_attempted.json").write_text(
        '{"status":"not_attempted","attempted_count":0}', encoding="utf-8"
    )

    report = shared.summarize_shared_pool_status(
        config,
        dataset_roots={8: explicit, 21: incomplete},
        checkpoint_paths={},
    )
    records = {record["cell_id"]: record for record in report["pools"]}

    assert records[8]["status"] == "not_attempted"
    assert records[8]["expected_attempt_count"] == 1000
    assert records[8]["actual_attempt_count"] == 0
    assert records[8]["attempts_created"] is False
    assert records[21]["status"] == "not_attempted"
    assert records[21]["actual_attempt_count"] is None


def test_shared_cli_incomplete_preflight_does_not_create_model_or_train(monkeypatch, tmp_path, capsys):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "results"
    report_path = tmp_path / "preflight.json"

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unresolved preflight must not train")

    monkeypatch.setattr(shared, "train_and_evaluate_shared", fail_if_called)

    result = shared_cli.main([
        "--config", str(PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"),
        "--pool", f"8={tmp_path / 'missing_pool'}",
        "--model-dir", str(model_dir),
        "--output-dir", str(output_dir),
        "--report-path", str(report_path),
        "--train",
    ])

    captured = capsys.readouterr()
    assert result == 2
    assert not model_dir.exists()
    assert not output_dir.exists()
    assert '"preflight_status": "inputs_incomplete"' in captured.out
    assert '"expected_initialization_semantics": "accepted_handoff_then_particle_projection"' in captured.out
    assert '"expected_attempt_count_total": 12000' in captured.out
    assert '"training_performed": false' in captured.out
    assert '"native_state_deserialized": false' in captured.out
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["report_path"] == str(report_path.resolve())
    assert not model_dir.exists()
    assert not output_dir.exists()


def test_shared_cli_reports_known_attempt_total_but_no_model_or_native_load(
    monkeypatch, tmp_path, capsys
):
    config_path = PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    pool = tmp_path / "cell_8"
    pool.mkdir()
    (pool / "smoke_summary.json").write_text(
        '{"status":"completed","candidate_count_generated":1000}', encoding="utf-8"
    )
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "results"

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("unresolved forward contract must not deserialize a P2D state")

    monkeypatch.setattr(shared, "load_endpoint_checkpoint", fail_if_loaded)
    result = shared_cli.main([
        "--config", str(config_path),
        "--pool", f"8={pool}",
        "--model-dir", str(model_dir),
        "--output-dir", str(output_dir),
    ])

    captured = capsys.readouterr()
    assert result == 0
    assert '"status": "inputs_incomplete"' in captured.out
    assert '"pool_metadata_status": "inputs_incomplete"' in captured.out
    assert '"pre_fix_diagnostic_only": 1' in captured.out
    assert '"expected_attempt_count_total": 12000' in captured.out
    assert '"known_attempt_count_sum": 1000' in captured.out
    assert not model_dir.exists()
    assert not output_dir.exists()
    report = json.loads(captured.out)
    cell_8 = next(item for item in report["pool_records"] if item["cell_id"] == 8)
    assert cell_8["generation_status"] == "completed"
    assert cell_8["initialization_semantics_status"] == "unverified"
    assert cell_8["status"] == "pre_fix_diagnostic_only"
