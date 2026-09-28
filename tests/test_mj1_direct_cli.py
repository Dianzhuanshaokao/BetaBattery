import numpy as np
import pytest

from scripts import validate_mj1_direct as cli


def test_prepare_rejects_other_cell_before_reading_curves(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(
        cli, "prepare_input", lambda *a: SimpleNamespace(report={"cell_id": 79})
    )
    with pytest.raises(ValueError, match="Cell78"):
        cli.prepare_cell78(tmp_path, {})


def test_prepare_preserves_independent_curves_and_fixed_time(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import pandas as pd

    reports = [
        dict(measurement_id=m, source_rows=[r, r + 2], c_rate=1.0)
        for m, r in [(11, 10), (17, 20)]
    ]
    prepared = SimpleNamespace(
        report=dict(
            cell_id=78,
            source_sha256=cli.CELL78_SHA256,
            inference=reports[0],
            blind=reports[1],
            freshness_status="first_observed_not_proven_bol",
        ),
        inference=np.zeros((1, 100), np.float32),
        blind=np.zeros((1, 100), np.float32),
    )
    monkeypatch.setattr(cli, "prepare_input", lambda *a: prepared)
    curves = {
        r["measurement_id"]: pd.DataFrame(
            dict(
                source_row=range(r["source_rows"][0], r["source_rows"][1] + 1),
                measurement_id=[r["measurement_id"]] * 3,
                time_s=[0.0, 1800.0, 3600.0],
                voltage_v=[4.2, 3.5, 2.5],
                current_a=[-3.5] * 3,
            )
        )
        for r in reports
    }
    monkeypatch.setattr(cli, "measurement_curves", lambda *a: curves)
    x, b, report = cli.prepare_cell78(tmp_path, {})
    assert x[0, -1] == b[0, -1] == 1.0
    assert report["time_normalization"] == "t/3600"
    assert report["blind_used_for_conditioning"] is False
    assert report["formal_posterior_ready"] is False


def test_entry_requires_explicit_execution_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["validate_mj1_direct"])
    with pytest.raises(SystemExit):
        cli.main()


def test_entry_cannot_write_into_data(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_mj1_direct",
            "--execute-approved-cell78",
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "cleaned"),
        ],
    )
    with pytest.raises(ValueError, match="data"):
        cli.main()
