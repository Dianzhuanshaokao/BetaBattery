from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.VITO_MJ1.process_vito_4tu import VitoCellCleaner, normalize_vito_columns


FIXTURE = Path(__file__).parent / "fixtures" / "vito_mini" / "cell78.csv"


def test_vito_processor_lives_in_canonical_data_root():
    assert Path("data/VITO_MJ1/process_vito_4tu.py").is_file()


def test_normalize_vito_columns_maps_real_source_names_and_preserves_sign():
    raw = pd.read_csv(FIXTURE)

    normalized = normalize_vito_columns(raw, temperature_k=298.15)

    assert list(normalized.columns[:7]) == [
        "time_s", "step_index", "current_a", "voltage_v", "temperature_k", "cycle", "source_row",
    ]
    assert normalized["temperature_k"].iat[0] == pytest.approx(298.15)
    assert normalized.loc[normalized["voltage_v"] == 3.60, "current_a"].min() < 0
    assert normalized["time_s"].is_monotonic_increasing


def test_normalize_vito_columns_rejects_non_monotonic_time():
    raw = pd.read_csv(FIXTURE)
    raw.loc[4, "Total_Time_Seconds"] = 1.0

    with pytest.raises(ValueError, match="monotonic"):
        normalize_vito_columns(raw, temperature_k=298.15)


def test_cleaner_emits_schema_v2_cell_artifacts(tmp_path):
    output_cell = tmp_path / "cells" / "cell_78"
    cleaner = VitoCellCleaner(nominal_capacity_ah=3.5)

    report = cleaner.clean(
        source_file=FIXTURE,
        cell_id=78,
        temperature_k=298.15,
        protocol_family="cycling",
        output_cell_dir=output_cell,
    )

    assert report["cell_id"] == 78
    for name in (
        "summary.csv", "cycle_summary.csv", "traces.csv", "protocol.json", "preprocessing_manifest.json"
    ):
        assert (output_cell / name).exists()
    traces = pd.read_csv(output_cell / "traces.csv")
    assert traces["current_a"].min() < 0
    assert traces["current_a"].max() > 0
    assert np.all(np.isfinite(traces[["time_s", "voltage_v", "current_a", "temperature_k"]].to_numpy()))
    summary = pd.read_csv(output_cell / "summary.csv")
    assert set(summary["cell_id"]) == {78}
    assert summary["capacity_ah"].notna().all()
