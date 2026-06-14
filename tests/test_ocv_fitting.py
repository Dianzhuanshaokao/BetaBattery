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
