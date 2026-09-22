from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.VITO_MJ1.process_vito_4tu import (
    VitoCellCleaner,
    build_rpt_summary_and_dva_inputs,
    extract_reference_capacity_events,
    normalize_vito_columns,
)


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


def test_normalize_vito_columns_uses_absolute_timestamp_across_elapsed_time_reset():
    raw = pd.read_csv(FIXTURE)
    raw.loc[6:, "Total_Time_Seconds"] -= raw.loc[6, "Total_Time_Seconds"]

    normalized = normalize_vito_columns(raw, temperature_k=298.15)

    assert normalized["time_s"].is_monotonic_increasing
    assert normalized.loc[6, "time_s"] == pytest.approx(60.0)


def test_normalize_vito_columns_sorts_out_of_order_recording_batches_by_timestamp():
    raw = pd.read_csv(FIXTURE)
    raw.loc[6:, "Total_Time_Seconds"] -= raw.loc[6, "Total_Time_Seconds"]
    raw.loc[6, "Unnamed: 0"] = "2020-12-31 23:59:59"

    normalized = normalize_vito_columns(raw, temperature_k=298.15)

    assert normalized["time_s"].is_monotonic_increasing
    assert normalized["source_row"].iat[0] == 6


def test_cleaner_emits_schema_v2_cell_artifacts(tmp_path):
    source = tmp_path / "synthetic.csv"
    raw = _rpt_frame_with_two_c20_discharges().rename(columns={
        "time_s": "Total_Time_Seconds",
        "step_index": "Step",
        "current_a": "Current_A",
        "voltage_v": "Voltage_V",
        "charge_capacity_ah": "Charge_Capacity_Ah",
        "discharge_capacity_ah": "Discharge_Capacity_Ah",
        "charge_energy_wh": "Charge_Capacity_Wh",
        "discharge_energy_wh": "Discharge_Capacity_Wh",
    })
    raw["Current_A"] = raw["Current_A"].astype(float)
    charge_row = raw.iloc[-1].copy()
    charge_row["Total_Time_Seconds"] = float(raw["Total_Time_Seconds"].max()) + 60.0
    charge_row["Step"] = 200
    charge_row["Current_A"] = 1.75
    raw.loc[len(raw)] = charge_row
    raw.insert(0, "timestamp", pd.date_range("2021-01-01", periods=len(raw), freq="s"))
    raw.to_csv(source, index=False)

    output_cell = tmp_path / "cells" / "cell_78"
    cleaner = VitoCellCleaner(nominal_capacity_ah=3.5)

    report = cleaner.clean(
        source_file=source,
        cell_id=78,
        temperature_k=298.15,
        protocol_family="cycling",
        output_cell_dir=output_cell,
    )

    assert report["cell_id"] == 78
    assert "cycles" not in report
    assert report["reference_capacity_events"] == 6
    assert report["rpt_blocks"] == 2
    for name in (
        "summary.csv", "cycle_summary.csv", "dva_input_curves.csv", "traces.csv", "protocol.json",
        "preprocessing_manifest.json",
    ):
        assert (output_cell / name).exists()
    traces = pd.read_csv(output_cell / "traces.csv")
    assert traces["current_a"].min() < 0
    assert traces["current_a"].max() > 0
    assert np.all(np.isfinite(traces[["time_s", "voltage_v", "current_a", "temperature_k"]].to_numpy()))
    summary = pd.read_csv(output_cell / "summary.csv")
    assert set(summary["cell_id"]) == {78}
    assert summary["capacity_ah"].notna().all()
    assert summary["rpt_id"].tolist() == [0, 1]
    assert summary["cycle"].isna().all()


def _synthetic_capacity_frame() -> pd.DataFrame:
    rows = []
    source_row = 0
    for cycle, step, current, voltage, capacities in [
        (0, 10, -1.75, [4.15, 3.20, 2.55], [0.0, 1.6, 3.2]),
        (0, 11, 0.0, [2.55, 2.55], [3.2, 3.2]),
        (0, 12, -1.75, [3.80, 3.00], [3.2, 3.8]),
        (1, 10, -5.25, [4.12, 3.10, 2.50], [100.0, 101.5, 103.1]),
    ]:
        for point, (voltage_v, capacity_ah) in enumerate(zip(voltage, capacities)):
            rows.append({
                "time_s": float(source_row * 10),
                "step_index": step,
                "current_a": current,
                "voltage_v": voltage_v,
                "temperature_k": 298.15,
                "cycle": cycle,
                "source_row": source_row,
                "charge_capacity_ah": 0.0,
                "discharge_capacity_ah": capacity_ah,
                "charge_energy_wh": 0.0,
                "discharge_energy_wh": capacity_ah * 3.5,
            })
            source_row += 1
    return pd.DataFrame(rows)


def test_reference_capacity_events_use_episode_increment_not_cycle_maximum():
    events = extract_reference_capacity_events(_synthetic_capacity_frame())

    assert "event_id" in events.columns
    assert "cycle" not in events.columns
    assert list(events["capacity_ah"]) == pytest.approx([3.2, 3.1])
    assert list(events["source_row_start"]) == [0, 7]
    assert list(events["source_row_end"]) == [2, 9]
    assert events["capacity_ah"].max() < 4.0
    assert events["soh_pct"].max() == pytest.approx(100.0)


def test_cleaner_rejects_cumulative_capacity_as_physical_capacity(tmp_path):
    source = tmp_path / "synthetic.csv"
    raw = _synthetic_capacity_frame().rename(columns={
        "time_s": "Total_Time_Seconds",
        "step_index": "Step",
        "current_a": "Current_A",
        "voltage_v": "Voltage_V",
        "charge_capacity_ah": "Charge_Capacity_Ah",
        "discharge_capacity_ah": "Discharge_Capacity_Ah",
        "charge_energy_wh": "Charge_Capacity_Wh",
        "discharge_energy_wh": "Discharge_Capacity_Wh",
    })
    raw.insert(0, "timestamp", pd.date_range("2021-01-01", periods=len(raw), freq="s"))
    raw.to_csv(source, index=False)

    output_cell = tmp_path / "cells" / "cell_78"
    VitoCellCleaner().clean(source, 78, 298.15, "cycling", output_cell)
    cycle_summary = pd.read_csv(output_cell / "cycle_summary.csv")

    assert cycle_summary["capacity_ah"].tolist() == pytest.approx([3.2, 3.1])
    assert cycle_summary["soh_pct"].max() <= 100.0 + 1e-6


def test_bol_uses_maximum_initial_low_rate_reference_event():
    rows = []
    source_row = 0
    for step, end_capacity in [(1, 3.2), (2, 3.3), (3, 3.0)]:
        for voltage_v, capacity_ah in [(4.15, 0.0), (3.1, end_capacity / 2), (2.5, end_capacity)]:
            rows.append({
                "cycle": 0 if step < 3 else 1,
                "step_index": step,
                "current_a": -0.175,
                "voltage_v": voltage_v,
                "source_row": source_row,
                "discharge_capacity_ah": capacity_ah,
            })
            source_row += 1

    events = extract_reference_capacity_events(pd.DataFrame(rows))

    assert events["bol_capacity_ah"].iloc[0] == pytest.approx(3.3)
    assert events["soh_pct"].max() == pytest.approx(100.0)


def test_rpt_block_uses_only_first_complete_c20_discharge_for_dva():
    frame = _rpt_frame_with_two_c20_discharges()
    events = extract_reference_capacity_events(frame)

    summary, dva = build_rpt_summary_and_dva_inputs(frame, events, cell_id=78, temperature_k=298.15)

    assert summary["rpt_id"].tolist() == [0, 1]
    assert summary["source_cycle"].tolist() == [10, 260]
    assert summary["cycle"].isna().all()
    assert set(summary["physical_cycle_status"]) == {"not_available_from_source"}
    assert set(summary["dva_status"]) == {"pending_stage0"}
    assert summary[["lli_pct", "lam_ne_pct", "lam_pe_pct"]].isna().all().all()
    assert summary["dva_step_index"].tolist() == [98, 98]
    assert dva.groupby("rpt_id")["step_index"].first().tolist() == [98, 98]
    assert set(dva["step_index"]) == {98}
    assert dva.groupby("rpt_id")["capacity_ah"].min().tolist() == pytest.approx([0.0, 0.0])


def _rpt_frame_with_two_c20_discharges() -> pd.DataFrame:
    rows = []
    source_row = 0
    time_s = 0.0
    for source_cycle, scale in [(10, 1.0), (260, 0.95)]:
        for step_index, current_a in [(98, -0.175), (108, -0.175), (118, -1.165)]:
            capacity_end = 3.3 * scale - (step_index - 98) * 0.001
            for voltage_v, fraction in [(4.15, 0.0), (3.5, 0.5), (2.5, 1.0)]:
                rows.append({
                    "time_s": time_s,
                    "step_index": step_index,
                    "current_a": current_a,
                    "voltage_v": voltage_v,
                    "temperature_k": 298.15,
                    "cycle": source_cycle,
                    "source_row": source_row,
                    "charge_capacity_ah": 0.0,
                    "discharge_capacity_ah": 100.0 + capacity_end * fraction,
                    "charge_energy_wh": 0.0,
                    "discharge_energy_wh": capacity_end * fraction * 3.5,
                })
                source_row += 1
                time_s += 60.0
        time_s += 250.0 * 3600.0
    return pd.DataFrame(rows)
