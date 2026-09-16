import numpy as np
import pandas as pd
import pytest

from degradation.ocv_fitting import fit_degradation_modes_from_ocv_traces, full_cell_ocv_from_windows


def _synthetic_trace(checkpoint, qmax, x_full, x_empty, y_full, y_empty):
    capacity = np.linspace(0.0, qmax, 160)
    voltage = full_cell_ocv_from_windows(capacity, x_full, x_empty, y_full, y_empty)
    return pd.DataFrame(
        {
            "checkpoint": checkpoint,
            "capacity_ah": capacity,
            "voltage_v": voltage,
        }
    )


def test_fit_degradation_modes_recovers_positive_lam_and_lli_from_marquis_ocp():
    bol = _synthetic_trace(0, 0.70, 0.90, 0.15, 0.20, 0.95)
    aged = _synthetic_trace(1, 0.60, 0.86, 0.154, 0.18, 0.93)
    traces = pd.concat([bol, aged], ignore_index=True)

    modes = fit_degradation_modes_from_ocv_traces(traces, nominal_capacity_ah=0.70)

    assert modes["checkpoint"].tolist() == [0, 1]
    assert modes.loc[0, "lli_pct"] == pytest.approx(0.0, abs=1e-6)
    assert modes.loc[0, "lam_ne_pct"] == pytest.approx(0.0, abs=1e-6)
    assert modes.loc[0, "lam_pe_pct"] == pytest.approx(0.0, abs=1e-6)
    assert modes.loc[1, "lam_ne_pct"] > 5.0
    assert modes.loc[1, "lam_pe_pct"] > 10.0
    assert modes.loc[1, "lli_pct"] > 5.0
    assert modes[["lli_pct", "lam_ne_pct", "lam_pe_pct"]].max().max() <= 100.0
    assert modes["ocv_fit_rmse_v"].max() < 1e-3


def test_get_ocp_functions_evaluates_various_parameter_sets():
    from degradation.ocv_fitting import get_ocp_functions

    for ps in ["Marquis2019", "Chen2020", "Mohtat2020"]:
        neg_fn, pos_fn = get_ocp_functions(ps)
        val_neg = neg_fn(0.5)
        val_pos = pos_fn(0.5)
        assert isinstance(val_neg, float)
        assert isinstance(val_pos, float)
        assert 0.0 < val_neg < 2.0
        assert 2.5 < val_pos < 5.0


def test_dataset_ocp_mapping_resolution():
    from degradation.simulator import resolve_ocp_parameter_set, DATASET_OCP_MAPPING

    assert resolve_ocp_parameter_set("Oxford_Kokam") == "Marquis2019"
    assert resolve_ocp_parameter_set("40T_DriveCycle_Oxford_Kokam_cell_1") == "Marquis2019"
    assert resolve_ocp_parameter_set("LG_M50T") == "Chen2020"
    assert resolve_ocp_parameter_set("25T_SimSatellite_XJTU_cell_1") == "Mohtat2020"
    assert resolve_ocp_parameter_set("CALCE") == "Mohtat2020"
    assert resolve_ocp_parameter_set("LFP_Severson") == "Prada2013"
    # Explicit override takes precedence
    assert resolve_ocp_parameter_set("LG_M50T", explicit_ocp="Marquis2019") == "Marquis2019"


def test_fit_degradation_modes_with_chen2020_ocp():
    from degradation.ocv_fitting import get_ocp_functions

    neg_fn, pos_fn = get_ocp_functions("Chen2020")
    capacity = np.linspace(0.0, 4.8, 120)
    voltage = full_cell_ocv_from_windows(
        capacity, 0.88, 0.12, 0.22, 0.92, negative_ocp=neg_fn, positive_ocp=pos_fn
    )
    trace = pd.DataFrame({"checkpoint": 0, "capacity_ah": capacity, "voltage_v": voltage})
    modes = fit_degradation_modes_from_ocv_traces(
        trace, nominal_capacity_ah=4.8, ocp_parameter_set="Chen2020"
    )
    assert len(modes) == 1
    assert modes.loc[0, "ocv_fit_rmse_v"] < 0.05

