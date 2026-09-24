import numpy as np
import pandas as pd
import pytest

from calibration.mj1_degradation_observations import (
    DEGRADATION_FEATURE_NAMES,
    build_cell_observations,
    rpt_display_label,
)


def _summary():
    return pd.DataFrame(
        [
            {
                "cell_id": 78,
                "rpt_id": 0,
                "rpt_type": "ECU",
                "timestamp_start_s": 10.0,
                "rpt_duration_s": 100.0,
                "interval_days": np.nan,
                "soh_pct": 100.0,
                "capacity_measurement_id": 11.0,
                "resistance_ohm": 0.061,
                "resistance_measurement_id": 529.0,
                "lli_pct": 0.0,
                "lam_ne_pct": 0.0,
                "lam_pe_pct": 0.0,
                "dva_measurement_id": 422.0,
            },
            {
                "cell_id": 78,
                "rpt_id": 1,
                "rpt_type": "SCU",
                "timestamp_start_s": 20.0,
                "rpt_duration_s": 50.0,
                "interval_days": 1.0,
                "soh_pct": 96.0,
                "capacity_measurement_id": 1779.0,
                "resistance_ohm": np.nan,
                "resistance_measurement_id": np.nan,
                "lli_pct": np.nan,
                "lam_ne_pct": np.nan,
                "lam_pe_pct": np.nan,
                "dva_measurement_id": np.nan,
            },
        ]
    )


def _metadata():
    return {
        "cell_id": 78,
        "preprocessing": {"source_sha256": "source-hash"},
        "dva": {
            "published_records": [
                {"rpt_id": 0, "measurement_id": 422, "values": [0.0, 0.0, 0.0]}
            ]
        },
    }


def test_five_channel_contract_adds_resistance_in_fixed_order():
    assert DEGRADATION_FEATURE_NAMES == (
        "soh_pct",
        "resistance_ohm",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
    )


def test_pre_first_ageing_starts_display_labels_at_rpt1_without_renumbering_source_ids():
    rows = build_cell_observations(
        _summary(),
        _metadata(),
        center_path="center.npy",
        center_sha256="center-hash",
        bol_outcome="completed",
        bol_charge_end_soc=0.9,
        pre_first_ageing_runs=3,
    )

    assert rows.rpt_id.tolist() == [0, 1]
    assert rows.rpt_label.tolist() == ["RPT1", "RPT2"]
    assert rows.dva_measurement_id.iloc[0] == 422
    assert rpt_display_label(0, pre_first_ageing_runs=0) == "RPT0"
    assert rpt_display_label(0, pre_first_ageing_runs=2777) == "RPT1"


def test_manifest_keeps_missing_dva_values_empty_and_masks_them_false():
    rows = build_cell_observations(
        _summary(),
        _metadata(),
        center_path="results/centers/cell_78/center_11.npy",
        center_sha256="center-hash",
        bol_outcome="completed_to_10pct_from_90pct",
        bol_charge_end_soc=0.9,
    )

    assert len(rows) == 2
    assert rows.loc[0, ["soh_mask", "resistance_mask", "lli_mask", "lam_ne_mask", "lam_pe_mask"]].all()
    assert rows.loc[1, "soh_mask"]
    assert not rows.loc[1, ["resistance_mask", "lli_mask", "lam_ne_mask", "lam_pe_mask"]].any()
    assert rows.loc[1, ["lli_pct", "lam_ne_pct", "lam_pe_pct"]].isna().all()
    assert rows.loc[0, "dva_measurement_id"] == 422
    assert pd.isna(rows.loc[1, "dva_measurement_id"])


def test_manifest_rejects_partial_or_unpublished_dva_triplets():
    partial = _summary()
    partial.loc[1, "lli_pct"] = 1.0
    with pytest.raises(ValueError, match="DVA triplet"):
        build_cell_observations(
            partial,
            _metadata(),
            center_path="center.npy",
            center_sha256="center-hash",
            bol_outcome="completed",
            bol_charge_end_soc=0.9,
        )

    unpublished = _summary()
    unpublished.loc[1, ["lli_pct", "lam_ne_pct", "lam_pe_pct"]] = [1.0, 2.0, 3.0]
    unpublished.loc[1, "dva_measurement_id"] = 500.0
    with pytest.raises(ValueError, match="published DVA"):
        build_cell_observations(
            unpublished,
            _metadata(),
            center_path="center.npy",
            center_sha256="center-hash",
            bol_outcome="completed",
            bol_charge_end_soc=0.9,
        )
