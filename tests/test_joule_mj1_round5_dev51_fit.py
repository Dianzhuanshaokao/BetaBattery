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
    read_dev51_retention_actions,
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
