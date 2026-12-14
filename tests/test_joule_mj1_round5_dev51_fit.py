from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS
from identification_11d.dev51_clean_pool import (
    AuditSession,
    Dev51PathRejected,
    _fit_and_score_stage1,
    _registered_dev51_cells,
    assess_upstream_provenance,
    assert_dev51_path_allowed,
    construct_stage1_intervals,
    deterministic_dev51_split,
    deterministic_track2a_cohorts,
    deterministic_track2a_prior_candidates,
    read_dev51_retention_actions,
    TRACK2A_AUDIT_NAME,
    TRACK2A_PRIOR_SEED,
    TRACK2A_REPORT_NAME,
    TRACK2A_ROUND3_FILE_NAMES,
    _publish_track2a_audit,
    _track2a_round3_hashes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _dev51_ids() -> tuple[int, ...]:
    return _registered_dev51_cells(PROJECT_ROOT, AuditSession())[0]


def test_path_allowlist_rejects_sealed_validation_test_tokens_before_open(monkeypatch):
    allowed = _dev51_ids()
    split = json.loads((PROJECT_ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text())
    blocked_ids = set(PREREGISTERED_CELL_IDS)
    blocked_ids.update(split["cell_ids"]["validation"])
    blocked_ids.update(split["cell_ids"]["test"])
    paths = [Path(f"data/LG_MJ1/observations/cell_{cell}/rpt_200/report.json") for cell in sorted(blocked_ids)]
    paths += [Path("results/test48/report.json"), Path("results/heldout/cell_8/report.json")]
    paths += [Path("data/raw/sac_archive.csv"), Path("data/raw/Retention_9.csv")]
    open_calls: list[Path] = []

    def forbidden_open(self, *args, **kwargs):
        open_calls.append(Path(self))
        raise AssertionError(f"open called for rejected path: {self}")

    monkeypatch.setattr(Path, "open", forbidden_open)
    for path in paths:
        with pytest.raises(Dev51PathRejected):
            assert_dev51_path_allowed(path, allowed_cell_ids=allowed)
    assert open_calls == []


def test_symlink_escape_and_poisoned_sentinels_reject_before_open(tmp_path, monkeypatch):
    allowed = _dev51_ids()
    sealed_target = tmp_path / "source" / "cell_9" / "rpt_200" / "report.json"
    sealed_target.parent.mkdir(parents=True)
    sealed_target.write_text("POISONED_SEALED_CELL_SENTINEL", encoding="utf-8")
    safe_alias_dir = tmp_path / "cache" / "cell_1"
    safe_alias_dir.mkdir(parents=True)
    alias = safe_alias_dir / "report.json"
    alias.symlink_to(sealed_target)
    test48_path = tmp_path / "observations" / "test48" / "report.json"
    open_calls: list[Path] = []

    def forbidden_open(self, *args, **kwargs):
        open_calls.append(Path(self))
        raise AssertionError(f"open called before path rejection: {self}")

    monkeypatch.setattr(Path, "open", forbidden_open)
    for path in (alias, test48_path):
        with pytest.raises(Dev51PathRejected):
            assert_dev51_path_allowed(path, allowed_cell_ids=allowed)
    assert open_calls == []


def test_upstream_sealed_reference_disables_verified_status():
    audit = assess_upstream_provenance({
        "checkpoint": "/results/stage_a/cell_9/rpt_200/endpoint_checkpoint.json",
        "training_cell_ids": [10, 36, 48],
    })
    assert audit["upstream_sealed_exposure"] is True
    assert audit["heldout_cells_excluded_verified"] is False
    assert 9 in audit["sealed_cell_references"]


def test_deterministic_split_is_whole_cell_balanced_and_keeps_cell_8_in_val():
    cells = _dev51_ids()
    actions = {
        cell: tuple(("M", "D", "H")[(cell + offset) % 3] for offset in range(3))
        for cell in cells
    }
    available_pool_ids = tuple(cells[:9])
    first = deterministic_dev51_split(
        cells,
        actions_by_cell=actions,
        available_pool_cell_ids=available_pool_ids,
    )
    second = deterministic_dev51_split(
        cells,
        actions_by_cell=actions,
        available_pool_cell_ids=available_pool_ids,
    )
    train = set(first["training_cell_ids"])
    val = set(first["val_cell_ids"])
    assert first == second
    assert len(train) + len(val) == 51
    assert train.isdisjoint(val)
    assert train | val == set(cells)
    assert 8 in val
    assert not (train | val) & set(PREREGISTERED_CELL_IDS)
    assert set(first["training_pool_cell_ids"])
    assert set(first["validation_pool_cell_ids"])
    for partition in ("dev51_train", "dev51_val"):
        for counts in first["action_counts_by_start_rpt"].values():
            assert set(counts[partition]) == {"M", "D", "H"}
            assert all(counts[partition][action] > 0 for action in ("M", "D", "H"))


def test_retention_projection_ignores_poisoned_sealed_column_and_keeps_153_denominator(tmp_path):
    cells = _dev51_ids()
    sealed = 9
    columns = ["Index", *(str(cell) for cell in (*cells, sealed) if cell != sealed), str(sealed)]
    action_row = ["CYC"]
    for cell in cells:
        action_row.append(("M", "D", "H")[cell % 3] * 5)
    action_row.append("SEALED_SENTINEL_DO_NOT_PARSE")
    retention_path = tmp_path / "Retention.csv"
    with retention_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerow(action_row)
        writer.writerow(["1", *("1.0" for _ in cells), "SEALED_SENTINEL_DO_NOT_PARSE"])

    session = AuditSession()
    histories = read_dev51_retention_actions(
        retention_path,
        allowed_cell_ids=cells,
        session=session,
    )
    assert len(histories) == 51
    assert sealed not in histories
    assert histories[cells[0]] in {"M" * 5, "D" * 5, "H" * 5}

    capacities = {
        cell: {
            cycle: 3.3 - cycle * 1e-5 - cell * 1e-6
            for cycle in (100, 200, 300, 400, 500)
        }
        for cell in cells
    }
    capacities[8][300] = None
    intervals = construct_stage1_intervals(
        dev51_cell_ids=cells,
        action_histories=histories,
        capacities_by_cell_rpt=capacities,
    )
    split = deterministic_dev51_split(
        cells,
        actions_by_cell={cell: tuple(histories[cell][rpt // 100] for rpt in (200, 300, 400)) for cell in cells},
    )
    fit = _fit_and_score_stage1(
        intervals,
        training_cell_ids=split["training_cell_ids"],
        val_cell_ids=split["val_cell_ids"],
    )
    assert len(intervals) == 153
    assert fit["expected_interval_denominator"] == 153
    assert fit["valid_interval_count"] == 150
    assert fit["missing_interval_count"] == 3
    assert fit["whole_cell_cv"]["fold_count"] == 5
    assert all(
        not (set(fold["training_cell_ids"]) & set(fold["heldout_cell_ids"]))
        for fold in fit["whole_cell_cv"]["folds"]
    )


def test_cli_refuses_to_overwrite_existing_artifact(tmp_path, capsys):
    from scripts.joule_mj1_round5_dev51_fit import main
    from identification_11d.dev51_clean_pool import OUTPUT_JSON_NAMES

    output_dir = tmp_path / "round3_dev51"
    output_dir.mkdir()
    existing = output_dir / OUTPUT_JSON_NAMES[0]
    existing.write_text("existing", encoding="utf-8")
    status = main([
        "--data-root", str(tmp_path / "missing-data"),
        "--results-root", str(tmp_path / "results"),
        "--output-dir", str(output_dir),
    ])
    assert status == 2
    assert existing.read_text(encoding="utf-8") == "existing"
    assert "refused_overwrite" in capsys.readouterr().err


def test_cli_publishes_only_missing_canonical_reports_from_persisted_fit_inputs(tmp_path):
    import hashlib

    from scripts.joule_mj1_round5_dev51_fit import main

    output_dir = tmp_path / "round3_dev51"
    output_dir.mkdir()
    condition = {
        "git_commit_sha": "abc123",
        "created_at_utc": "2026-12-14T00:00:00+00:00",
        "status": "not_fitted_no_verified_clean_contexts",
        "QUALITY_FLAGS": {"heldout_cells_excluded_verified": False},
        "fit_selection_provenance": {"heldout_cells_excluded_verified": False},
        "pool_audit": {
            "pool_count": 1,
            "clean_prior_pool_count": 0,
            "contaminated_pool_count": 1,
            "pools": [{"clean_for_dev51_condition_fit": False}],
        },
        "split": {
            "cell_8_in_validation": True,
            "training_cell_ids": [10],
            "val_cell_ids": [8],
        },
    }
    stage1 = {
        "status": "fitted",
        "git_commit_sha": "abc123",
        "created_at_utc": "2026-12-14T00:00:00+00:00",
        "fixed_denominator": 153,
        "expected_interval_denominator": 153,
        "valid_interval_count": 152,
        "missing_interval_count": 1,
        "whole_cell_cv": {
            "overall": {
                "expected_count": 120,
                "scored_count": 119,
                "mae_mah": 12.7,
                "rmse_mah": 18.8,
            }
        },
        "holdout": {
            "overall": {
                "expected_count": 33,
                "scored_count": 33,
                "mae_mah": 10.0,
                "rmse_mah": 15.5,
            },
            "cell_8": {
                "expected_count": 3,
                "scored_count": 3,
                "mae_mah": 8.4,
                "rmse_mah": 10.4,
            },
        },
        "fit_selection_provenance": {"heldout_cells_excluded_verified": True},
        "split": condition["split"],
    }
    condition_path = output_dir / "dev51_11d_condition_scaler_projector.json"
    stage1_path = output_dir / "dev51_7d_stage1_fit.json"
    summary_path = output_dir / "summary.md"
    condition_path.write_text(json.dumps(condition), encoding="utf-8")
    stage1_path.write_text(json.dumps(stage1), encoding="utf-8")
    summary_path.write_text("existing compact summary\n", encoding="utf-8")
    original_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (condition_path, stage1_path, summary_path)
    }

    status = main([
        "--publish-missing-reports",
        "--results-root", str(tmp_path / "unused-results"),
        "--output-dir", str(output_dir),
    ])

    audit_path = output_dir / "dev51_pool_audit.json"
    report_path = output_dir / "dev51_round3_report.md"
    assert status == 0
    assert audit_path.is_file() and report_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    assert audit["pool_count"] == 1
    assert audit["condition_fit_status"] == "not_fitted_no_verified_clean_contexts"
    assert "152/153" in report
    assert "10.4" in report
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (condition_path, stage1_path, summary_path)
    } == original_hashes


def test_cli_publish_missing_reports_refuses_existing_canonical_target(tmp_path, capsys):
    from scripts.joule_mj1_round5_dev51_fit import main

    output_dir = tmp_path / "round3_dev51"
    output_dir.mkdir()
    existing = output_dir / "dev51_pool_audit.json"
    existing.write_text("preserve this report\n", encoding="utf-8")
    status = main([
        "--publish-missing-reports",
        "--results-root", str(tmp_path / "unused-results"),
        "--output-dir", str(output_dir),
    ])
    assert status == 2
    assert existing.read_text(encoding="utf-8") == "preserve this report\n"
    assert not (output_dir / "dev51_round3_report.md").exists()
    assert "refused_overwrite" in capsys.readouterr().err


def test_track2a_cohorts_are_deterministic_balanced_and_disjoint():
    cells = _dev51_ids()
    split = deterministic_dev51_split(cells, validation_count=11)
    train = tuple(split["training_cell_ids"])
    validation = tuple(split["val_cell_ids"])
    action_by_cell: dict[int, str] = {}
    for group in (train, tuple(cell for cell in validation if cell != 8)):
        for index, cell_id in enumerate(sorted(group)):
            action_by_cell[cell_id] = ("M", "D", "H")[index % 3]
    action_by_cell[8] = "M"
    observed = {cell_id: (100, 200) for cell_id in cells if cell_id != 8}

    first = deterministic_track2a_cohorts(
        training_cell_ids=train,
        validation_cell_ids=validation,
        action_by_cell=action_by_cell,
        observed_rpts_by_cell=observed,
    )
    second = deterministic_track2a_cohorts(
        training_cell_ids=train,
        validation_cell_ids=validation,
        action_by_cell=action_by_cell,
        observed_rpts_by_cell=observed,
    )
    pilot = first["pilot_3x128"]
    follow = first["follow_up_6_3_3"]
    assert first == second
    assert len(pilot["contexts"]) == 3
    assert pilot["action_counts"] == {"M": 1, "D": 1, "H": 1}
    assert pilot["attempts_per_context"] == 128
    assert pilot["total_fixed_attempts"] == 384
    assert pilot["sampling_mode"] == "p_phys"
    assert pilot["resources"] == {"partition": "CPUcompute", "cpus_per_task": 1, "gpu_count": 0}
    assert len(follow["train"]) == 6
    assert len(follow["validation"]) == len(follow["dev_test"]) == 3
    assert follow["action_counts"] == {
        "train": {"M": 2, "D": 2, "H": 2},
        "validation": {"M": 1, "D": 1, "H": 1},
        "dev_test": {"M": 1, "D": 1, "H": 1},
    }
    partitions = [
        {row["cell_id"] for row in follow[name]}
        for name in ("train", "validation", "dev_test")
    ]
    assert all(partitions[i].isdisjoint(partitions[j]) for i in range(3) for j in range(i + 1, 3))
    selected = set().union(*partitions, {row["cell_id"] for row in pilot["contexts"]})
    assert 8 not in selected
    assert not selected & set(PREREGISTERED_CELL_IDS)
    assert selected <= set(cells)


def test_track2a_prior_candidates_are_deterministic_and_within_triangular_bounds():
    prior_config = json.loads((PROJECT_ROOT / "configs/joule_mj1_7d_prior.json").read_text())
    margins = json.loads((PROJECT_ROOT / prior_config["prior_margins"]).read_text())
    first = deterministic_track2a_prior_candidates(project_root=PROJECT_ROOT, seed=TRACK2A_PRIOR_SEED)
    second = deterministic_track2a_prior_candidates(project_root=PROJECT_ROOT, seed=TRACK2A_PRIOR_SEED)
    assert first == second
    assert first["seed"] == TRACK2A_PRIOR_SEED
    assert first["prior_only"] is True
    assert first["real_cell_tuning_count"] == 0
    assert len(first["candidates"]) == 8
    assert all(len(candidate["values_log10"]) == 7 for candidate in first["candidates"])
    for candidate in first["candidates"]:
        for value, parameter in zip(candidate["values_log10"], margins, strict=True):
            assert parameter["bounds"][0] <= value <= parameter["bounds"][1]


def test_track2a_report_precedes_atomic_json_and_outputs_are_non_overwriting(tmp_path, monkeypatch):
    import identification_11d.dev51_clean_pool as module

    calls: list[str] = []
    atomic_write = module._atomic_write_exclusive

    def record_write(path, body):
        calls.append(Path(path).name)
        return atomic_write(path, body)

    monkeypatch.setattr(module, "_atomic_write_exclusive", record_write)
    output_dir = tmp_path / "track2a"
    payload = {"schema_version": 1, "generated_at_utc": "test", "source_lineage": []}
    result = _publish_track2a_audit(payload, output_dir)
    report_path = output_dir / TRACK2A_REPORT_NAME
    audit_path = output_dir / TRACK2A_AUDIT_NAME
    assert result["report_written_before_json"] is True
    assert calls == [TRACK2A_REPORT_NAME, TRACK2A_AUDIT_NAME]
    original = {path.name: path.read_bytes() for path in (report_path, audit_path)}
    with pytest.raises(FileExistsError):
        _publish_track2a_audit(payload, output_dir)
    assert {path.name: path.read_bytes() for path in (report_path, audit_path)} == original


def test_round3_dev51_sha256_snapshot_reads_all_five_files_without_mutation(tmp_path):
    for name in TRACK2A_ROUND3_FILE_NAMES:
        (tmp_path / name).write_text(f"fixture:{name}\n", encoding="utf-8")
    before_contents = {name: (tmp_path / name).read_bytes() for name in TRACK2A_ROUND3_FILE_NAMES}
    before_hashes = _track2a_round3_hashes(tmp_path)
    after_hashes = _track2a_round3_hashes(tmp_path)
    assert tuple(before_hashes) == TRACK2A_ROUND3_FILE_NAMES
    assert before_hashes == after_hashes
    assert {name: (tmp_path / name).read_bytes() for name in TRACK2A_ROUND3_FILE_NAMES} == before_contents
