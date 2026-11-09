import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from degradation import joule_mj1_ageing_observation as observation


PULSE_CHARGE_CORRECTION_AH = 0.019344
SOC_RELATIVE_PATHS = (
    "raw/relaxation data/F/RAW CSV/SOC_F.csv",
    "raw/relaxation data/D/RAW CSV/SOC_D.csv",
    "raw/relaxation data/DM/RAW CSV/SOC_2.5%_DM.csv",
    "raw/relaxation data/DMM/RAW CSV/SOC_2.5%_DMM.csv",
    "raw/relaxation data/DMMM/RAW CSV/SOC_2.5%_DMMM.csv",
)
PULSE_RELATIVE_PATHS = (
    "raw/relaxation data/F/RAW CSV/F_1.csv",
    "raw/relaxation data/D/RAW CSV/D_1.csv",
    "raw/relaxation data/DM/RAW CSV/DM_1.csv",
    "raw/relaxation data/DMM/RAW CSV/DMM_1.csv",
    "raw/relaxation data/DMMM/RAW CSV/DMMM_1.csv",
    "raw/relaxation data/DMMMM/RAW CSV/DMMMM.csv",
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


def _source_charge_values():
    return np.asarray(
        [
            [1.0, *([0.1] * 16), 0.8],
            [1.2, *([0.12] * 16), 0.7],
        ],
        dtype=np.float64,
    )


def _source_voltage_values():
    return np.vstack(
        (
            np.linspace(3.60, 4.00, 17, dtype=np.float64),
            np.linspace(3.70, 4.10, 17, dtype=np.float64),
        )
    )


def _make_source_tree(tmp_path):
    data_root = tmp_path / "data"
    lg_root = data_root / "LG_MJ1"
    rows_per_mode = _source_charge_values()
    sources = []

    for checkpoint, pulse_relative_path in enumerate(PULSE_RELATIVE_PATHS):
        pulse_rows = [[""] * 35 for _ in range(1502)]
        pulse_rows[0][0] = "0"
        for mode, first_column in enumerate((1, 18)):
            for soc_index, voltage in enumerate(_source_voltage_values()[mode]):
                pulse_rows[0][first_column + soc_index] = f"{voltage:.6f}"
        for row, value in zip((300, 301, 900, 901), ("600", "600", "1798", "1800")):
            pulse_rows[row][0] = value
        for mode, first_column in enumerate((1, 18)):
            for soc_index in range(17):
                pulse_rows[300 if mode == 0 else 900][first_column + soc_index] = "4.0"
                pulse_rows[301 if mode == 0 else 901][first_column + soc_index] = "3.65"

        pulse_path = lg_root / pulse_relative_path
        _write_csv(pulse_path, pulse_rows)
        record = {
            "rpt_cycle": checkpoint * 100,
            "relative_path": pulse_relative_path,
            "sha256": _sha256(pulse_path),
            "soc_relative_path": None,
            "soc_sha256": None,
        }

        if checkpoint < len(SOC_RELATIVE_PATHS):
            soc_relative_path = SOC_RELATIVE_PATHS[checkpoint]
            soc_rows = [["0", "999"] for _ in range(37)]
            for mode in range(2):
                first_row = mode * 18 + 1
                for row, value in enumerate(rows_per_mode[mode]):
                    soc_rows[first_row + row][0] = str(value)
                    soc_rows[first_row + row][1] = str(value + 1000)
            soc_path = lg_root / soc_relative_path
            _write_csv(soc_path, soc_rows)
            record["soc_relative_path"] = soc_relative_path
            record["soc_sha256"] = _sha256(soc_path)

        sources.append(record)

    manifest = {
        "cell_id": 1,
        "protocol_code": "DMMMM",
        "official_dcir_extractor_cycles": [100, 200, 300, 400],
        "raw_first_column_time_evidence": {
            "rows_300_301_900_901": ["600", "600", "1798", "1800"],
            "row_902_first_column": "",
        },
        "sources": sources,
    }
    manifest_path = lg_root / "manifests/joule_mj1_cell_1_dcir.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return data_root, rows_per_mode, sources


def _expected_cumulative_net_charge(raw_charge):
    cumulative = np.cumsum(raw_charge, axis=-1)
    cumulative[..., 1:] -= PULSE_CHARGE_CORRECTION_AH * np.arange(1, 18)
    return cumulative


def test_pulse_loader_preserves_charge_rows_and_full_rpt_axis(tmp_path):
    data_root, rows_per_mode, sources = _make_source_tree(tmp_path)
    result = observation.load_cell_1_pulse_resistance_observations(data_root=data_root)

    assert result["rpt_cycles"].tolist() == [0, 100, 200, 300, 400, 500]
    raw_charge = np.full((6, 2, 18), np.nan, dtype=np.float64)
    raw_charge[:5] = np.broadcast_to(rows_per_mode, (5, 2, 18))
    cumulative = np.full_like(raw_charge, np.nan)
    cumulative[:5] = _expected_cumulative_net_charge(raw_charge[:5])

    np.testing.assert_array_equal(result["source_charge_increment_ah"], raw_charge)
    np.testing.assert_allclose(
        result["source_cumulative_net_charge_ah"], cumulative, equal_nan=True,
    )
    np.testing.assert_array_equal(
        result["source_charge_available"],
        np.asarray([[True, True]] * 5 + [[False, False]], dtype=bool),
    )
    assert result["source_charge_available"].dtype == np.bool_
    assert result["source_charge_increment_ah"].shape == (6, 2, 18)
    assert result["source_cumulative_net_charge_ah"].shape == (6, 2, 18)
    assert np.isnan(result["source_charge_increment_ah"][5]).all()
    assert np.isnan(result["source_cumulative_net_charge_ah"][5]).all()

    expected_soc = np.round(100.0 * cumulative[:5, :, :-1] / cumulative[:5, :, -1:], 2)
    np.testing.assert_array_equal(result["actual_soc_targets_pct"][:5], expected_soc)
    assert np.isnan(result["actual_soc_targets_pct"][5]).all()
    np.testing.assert_allclose(result["resistance_ohm"], 0.05)

    provenance = result["source_charge_provenance"]
    assert provenance["column_index_zero_based"] == 0
    assert provenance["column_number_one_based"] == 1
    assert provenance["row_numbers_1based_by_mode"] == {
        "0.1C": list(range(2, 20)),
        "0.5C": list(range(20, 38)),
    }
    assert provenance["unit"] == "Ah"
    assert "inferred" in provenance["unit_basis"].lower()
    assert provenance["pulse_charge_correction_ah"] == PULSE_CHARGE_CORRECTION_AH
    assert provenance["time_axis_available"] is False
    assert provenance["current_samples_available"] is False
    assert provenance["time_or_current_reconstructed"] is False
    assert provenance["chronology_verified"] is False
    assert "chronology" in provenance["chronology_note"].lower()

    source_records = provenance["sources_by_rpt_cycle"]
    assert [record["rpt_cycle"] for record in source_records] == [0, 100, 200, 300, 400, 500]
    for index, record in enumerate(source_records[:5]):
        assert record["relative_path"] == SOC_RELATIVE_PATHS[index]
        assert record["sha256"] == sources[index]["soc_sha256"]
        assert record["available"] is True
    assert source_records[5] == {
        "rpt_cycle": 500,
        "relative_path": None,
        "sha256": None,
        "available": False,
    }


def test_candidate_observation_contract_does_not_expose_charge_metadata(tmp_path, monkeypatch):
    data_root, _, _ = _make_source_tree(tmp_path)
    pulse = observation.load_cell_1_pulse_resistance_observations(data_root=data_root)
    rpt_cycles = np.asarray([0, 100, 200, 300, 400, 500], dtype=np.int64)
    capacity = {
        "protocol_code": "DMMMM",
        "rpt_cycles": rpt_cycles,
        "rpt_discharge_capacity_ah": np.linspace(3.4, 3.0, 6),
        "cycling_cycles": np.arange(1, 501, dtype=np.int64),
        "cycling_discharge_capacity_ah": np.linspace(3.4, 3.0, 500),
    }
    monkeypatch.setattr(
        observation, "load_cell_1_capacity_observations", lambda **_: capacity,
    )
    monkeypatch.setattr(
        observation, "load_cell_1_pulse_resistance_observations", lambda **_: pulse,
    )

    candidate = observation.load_cell_1_7d_candidate_observations(data_root=data_root)

    assert set(candidate) == {
        "cell_id",
        "conditional_start_cycle",
        "protocol_code",
        "cycling_cycles",
        "cycling_discharge_capacity_ah",
        "rpt_cycles",
        "rpt_discharge_capacity_ah",
        "pulse_rpt_cycles",
        "pulse_preparation_charge_c_rate",
        "pulse_nominal_soc_targets_pct",
        "pulse_actual_soc_targets_pct",
        "pulse_resistance_ohm",
        "available_channels",
        "unavailable_channels",
        "likelihood_defined",
        "model_side_matching_pulse_diagnostic_available",
    }
    np.testing.assert_array_equal(candidate["pulse_rpt_cycles"], [100, 200, 300, 400])
    np.testing.assert_array_equal(
        candidate["pulse_actual_soc_targets_pct"], pulse["actual_soc_targets_pct"][1:5],
    )
    np.testing.assert_array_equal(candidate["pulse_resistance_ohm"], pulse["resistance_ohm"][1:5])
    assert "source_charge_increment_ah" not in candidate
    assert "source_cumulative_net_charge_ah" not in candidate


def test_fresh_reference_voltage_loader_is_sha_bound_and_keeps_unverified_flags_false(tmp_path):
    data_root, _, sources = _make_source_tree(tmp_path)

    reference = observation.load_cell_1_rpt_reference_voltages(data_root=data_root)

    assert reference["cell_id"] == 1
    assert reference["protocol_code"] == "DMMMM"
    np.testing.assert_array_equal(
        reference["nominal_soc_targets_pct"], np.arange(40.0, 80.1, 2.5),
    )
    np.testing.assert_array_equal(reference["charge_c_rates"], [0.1, 0.5])
    np.testing.assert_allclose(
        reference["reference_voltage_v"], _source_voltage_values(), atol=5e-7, rtol=0,
    )
    assert reference["reference_voltage_v"].shape == (2, 17)
    assert reference["reference_id"] == "cell_1_fresh_first_logged_voltage"
    assert reference["source"] == {
        "relative_path": PULSE_RELATIVE_PATHS[0],
        "sha256": sources[0]["sha256"],
        "row_zero_based": 0,
        "columns_zero_based_by_mode": {
            "0.1C": list(range(1, 18)),
            "0.5C": list(range(18, 35)),
        },
    }
    assert reference["source_matched"] is False
    assert reference["controller_stop_event_verified"] is False


def test_fresh_reference_voltage_loader_rejects_source_sha_drift(tmp_path):
    data_root, _, _ = _make_source_tree(tmp_path)
    pulse_path = data_root / "LG_MJ1" / PULSE_RELATIVE_PATHS[0]
    rows = list(csv.reader(pulse_path.open(newline="", encoding="utf-8")))
    rows[0][1] = "3.601000"
    _write_csv(pulse_path, rows)

    with pytest.raises(ValueError, match="source hash mismatch"):
        observation.load_cell_1_rpt_reference_voltages(data_root=data_root)


def test_generic_fresh_reference_reads_requested_cell_without_sha_binding(tmp_path):
    root = tmp_path / "LG_MJ1/raw/relaxation data/F/RAW CSV"
    root.mkdir(parents=True)
    values = ["0"] + [str(v) for v in np.linspace(3.6, 4, 17)] + [str(v) for v in np.linspace(3.7, 4.1, 17)]
    _write_csv(root / "F_2.csv", [values])
    reference = observation.load_rpt_reference_voltages(2, "DMMMD", data_root=tmp_path)
    assert reference["cell_id"] == 2 and reference["protocol_code"] == "DMMMD"
    assert reference["source"]["relative_path"].endswith("F_2.csv")
    assert "sha256" not in reference["source"]
    np.testing.assert_allclose(reference["reference_voltage_v"][0], np.linspace(3.6, 4, 17))
