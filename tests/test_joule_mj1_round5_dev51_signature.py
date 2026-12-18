from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from cccv_simulation.round5_dev51_signature import (
    EXPECTED_WINDOW_COUNT,
    _read_split,
    build_dev51_boundary_signature,
)
from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS
from scripts import joule_mj1_round5_dev51_signature as signature_cli
from cccv_simulation.rpt_shape_metrics import shape_metrics


ROOT = Path(__file__).resolve().parents[1]
DEV51, _, _ = _read_split(ROOT / "configs/internal/sbi_0p1c_real_split.json")
SEALED_VALUE = "SEALED_DO_NOT_READ"


def _capacity_for_cycle(cycle: int) -> float:
    offset = (cycle - 1) % 100
    value = 3.55 - 0.00035 * cycle - 0.012 * (1.0 - np.exp(-offset / 9.0)) + 0.000002 * offset**2
    return float(f"{value:.12f}")


def _write_retention_fixture(data_root: Path, *, omitted_cycles: set[int] | None = None) -> Path:
    omitted_cycles = omitted_cycles or set()
    path = data_root / "LG_MJ1/raw/retention/Retention.csv"
    path.parent.mkdir(parents=True)
    allowed = set(DEV51)
    header = [""] + [str(cell_id) for cell_id in range(1, 82)]
    action_row = ["CYC"] + ["DMMHD" if cell_id in allowed else SEALED_VALUE for cell_id in range(1, 82)]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(action_row)
        for cycle in range(1, 501):
            if cycle in omitted_cycles:
                continue
            row = [str(cycle)]
            for cell_id in range(1, 82):
                row.append(f"{_capacity_for_cycle(cycle) + cell_id * 1e-6:.12f}" if cell_id in allowed else SEALED_VALUE)
            writer.writerow(row)
    return path


def _build(data_root: Path):
    return build_dev51_boundary_signature(data_root=data_root, repo_root=ROOT, git_commit_sha="test-sha")


def test_poisoned_sealed_and_heldout_columns_are_never_converted_or_emitted(tmp_path: Path) -> None:
    _write_retention_fixture(tmp_path / "data")

    payload = _build(tmp_path / "data")

    assert payload["source_provenance"]["sealed_columns_unread"] is True
    assert payload["source_provenance"]["test48_read"] is False
    assert payload["source_provenance"]["allowed_cell_count"] == 51
    assert payload["source_provenance"]["allowed_cell_ids"] == DEV51
    assert payload["source_provenance"]["excluded_sealed_cell_ids"] == list(PREREGISTERED_CELL_IDS)
    assert len(payload["windows"]) == EXPECTED_WINDOW_COUNT == 204
    assert {row["cell_id"] for row in payload["windows"]} == set(DEV51)
    assert set(PREREGISTERED_CELL_IDS).isdisjoint({row["cell_id"] for row in payload["windows"]})


def test_fixed_denominator_keeps_incomplete_windows(tmp_path: Path) -> None:
    _write_retention_fixture(tmp_path / "data", omitted_cycles={250})

    payload = _build(tmp_path / "data")
    overall = payload["summaries"]["overall_dev51"]
    missing = [row for row in payload["windows"] if row["status"] != "complete"]

    assert overall["expected_count"] == 204
    assert overall["valid_count"] == 153
    assert overall["missing_count"] == 51
    assert len(missing) == 51
    assert {row["rpt_cycle"] for row in missing} == {200}
    assert all(row["missing_reason"]["missing_cycle_rows"] == [250] for row in missing)


def test_shape_metrics_match_frozen_rpt_boundary_shape_function(tmp_path: Path) -> None:
    _write_retention_fixture(tmp_path / "data")

    payload = _build(tmp_path / "data")
    observed = next(row for row in payload["windows"] if row["cell_id"] == 8 and row["rpt_cycle"] == 200)
    q = np.asarray([_capacity_for_cycle(cycle) + 8e-6 for cycle in range(201, 301)])
    q_start = _capacity_for_cycle(200) + 8e-6
    expected = shape_metrics(q * 1000.0)

    assert observed["j_obs_mah"] == pytest.approx((q[0] - q_start) * 1000.0, abs=1e-12)
    for key in (
        "raw_drop_q1_q10_mah",
        "wave_frozen_e10_mah",
        "slope_10_50_mah_per_cycle",
        "slope_50_100_mah_per_cycle",
        "quadratic_second_derivative_mah_per_cycle2",
    ):
        assert observed[key] == pytest.approx(expected[key], abs=1e-12)


def test_action_pair_indexing_matches_round5_preregistration_mapping(tmp_path: Path) -> None:
    _write_retention_fixture(tmp_path / "data")

    payload = _build(tmp_path / "data")
    cell8 = {row["rpt_cycle"]: row for row in payload["windows"] if row["cell_id"] == 8}
    history_code = "DMMHD"

    for start_rpt in (100, 200, 300, 400):
        expected_preceding = history_code[(start_rpt // 100) - 1]
        expected_current = history_code[start_rpt // 100]
        assert cell8[start_rpt]["preceding_action"] == expected_preceding
        assert cell8[start_rpt]["current_action"] == expected_current
        assert cell8[start_rpt]["action_pair"] == f"{expected_preceding}->{expected_current}"

    assert [cell8[cycle]["action_pair"] for cycle in (100, 200, 300, 400)] == [
        "D->M", "M->M", "M->H", "H->D"
    ]


@pytest.mark.parametrize("existing_name", [
    "dev51_boundary_signature.json",
    "dev51_boundary_signature_report.md",
])
def test_cli_refuses_to_overwrite_either_output(tmp_path: Path, existing_name: str, capsys) -> None:
    output_dir = tmp_path / "published"
    output_dir.mkdir()
    existing = output_dir / existing_name
    existing.write_text("sealed-existing-output\n", encoding="utf-8")
    missing_data_root = tmp_path / "no-data"

    exit_code = signature_cli.main(
        [
            "--data-root", str(missing_data_root),
            "--results-root", str(tmp_path / "results"),
            "--output-dir", str(output_dir),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "refusing to overwrite" in captured.err
    assert existing.read_text(encoding="utf-8") == "sealed-existing-output\n"
    assert len(list(output_dir.iterdir())) == 1
