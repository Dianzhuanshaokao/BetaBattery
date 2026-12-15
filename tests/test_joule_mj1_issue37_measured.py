from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from cccv_simulation.issue37_measured import (
    _action_runs,
    _fit_piecewise,
    _weak_acceleration,
    analyze_dev51,
    dev51_cell_ids,
)
from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS


ROOT = Path(__file__).resolve().parents[1]
SEALED_VALUE = "SEALED_DO_NOT_READ"


def test_action_runs_merge_repeated_protocol_stages() -> None:
    assert _action_runs("DMMHD") == [(0, 0, "D"), (1, 2, "M"), (3, 3, "H"), (4, 4, "D")]
    assert _action_runs("DDHHH") == [(0, 1, "D"), (2, 4, "H")]


def test_piecewise_fit_recovers_accelerating_knee() -> None:
    cycles = np.arange(101, 201, dtype=float)
    y = 1000.0 - 0.5 * cycles - 0.5 * np.maximum(0.0, cycles - 150.0)
    fit = _fit_piecewise(cycles, y, min_side=15)
    assert abs(fit["knee_cycle"] - 150.0) <= 1.0
    assert fit["early_slope_mah_per_cycle"] < -0.49
    assert fit["late_slope_mah_per_cycle"] < fit["early_slope_mah_per_cycle"] - 0.4
    assert fit["delta_bic"] > 10.0
    assert _weak_acceleration(fit)


def _write_fixture(data_root: Path) -> None:
    dev51 = dev51_cell_ids(ROOT / "configs/internal/sbi_0p1c_real_split.json")
    allowed = set(dev51)
    retention = data_root / "LG_MJ1/raw/retention/Retention.csv"
    retention.parent.mkdir(parents=True)
    header = [""] + [str(cid) for cid in range(1, 82)]
    actions = ["CYC"] + [
        "DMMHD" if cid in allowed else SEALED_VALUE for cid in range(1, 82)
    ]
    with retention.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(actions)
        for cycle in range(1, 501):
            row = [str(cycle)]
            for cid in range(1, 82):
                if cid in allowed:
                    value = 3.4 - 0.0004 * cycle
                    if cid == 55 and cycle > 425:
                        value -= 0.0005 * (cycle - 425)
                    if cid == 8 and cycle > 100 and (cycle - 1) % 100 < 5:
                        value += 0.02
                    row.append(f"{value + cid * 1e-6:.12f}")
                else:
                    row.append(SEALED_VALUE)
            writer.writerow(row)
    rpt = data_root / "LG_MJ1/raw/retention/Retention_RPT.csv"
    with rpt.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerow(actions)
        for checkpoint in range(1, 7):
            row = [str(checkpoint)]
            for cid in range(1, 82):
                row.append(
                    f"{3.4 - 0.0004 * (checkpoint * 100) + cid * 1e-6:.12f}"
                    if cid in allowed
                    else SEALED_VALUE
                )
            writer.writerow(row)


def test_dev51_analysis_never_reads_sealed_columns_and_keeps_fixed_denominator(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    _write_fixture(data_root)
    payload = analyze_dev51(data_root, ROOT)
    assert payload["cohort"]["dev51_cell_count"] == 51
    assert payload["cohort"]["sealed_columns_unread"] is True
    assert payload["cohort"]["test48_read"] is False
    assert set(payload["cohort"]["sealed_cell_ids_excluded"]) == set(PREREGISTERED_CELL_IDS)
    assert len(payload["cells"]) == 51
    assert payload["boundary_summary"]["expected_window_count"] == 204
    assert payload["boundary_summary"]["observed_window_count"] == 204
    cell55 = next(row for row in payload["cells"] if row["cell_id"] == 55)
    assert cell55["classification"] == "clear_sustained_acceleration"
    assert not any(row["cell_id"] in set(PREREGISTERED_CELL_IDS) for row in payload["cells"])
