import sys
from pathlib import Path

import numpy as np
import pandas as pd


project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from calibration.oxford_cp_window_comparison import (  # noqa: E402
    comparison_checkpoints,
    plot_cp_window_comparison,
    prepare_c185_discharge_trace,
)


def _summary(source_scale: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "checkpoint": [0, 1, 2, 3],
            "throughput_ah": [0.0, 148.0, 296.0, 444.0],
            "soh_pct": [100.0, 99.0, 98.0, 97.0],
            "lli_pct": [0.0, 1.0, 2.0, 3.0],
            "lam_ne_pct": [0.0, 0.5, 1.0, 1.5],
            "lam_pe_pct": [0.0, 0.25, 0.5, 0.75],
        }
    ).assign(
        soh_pct=lambda df: df["soh_pct"] * source_scale,
        lli_pct=lambda df: df["lli_pct"] * source_scale,
    )


def _traces(role: str, voltage_start: float, voltage_end: float) -> pd.DataFrame:
    frames = []
    for checkpoint in [0, 1, 2, 3]:
        capacity = np.linspace(0.0, 0.74 - 0.01 * checkpoint, 32)
        voltage = np.linspace(voltage_start, voltage_end, 32)
        frames.append(
            pd.DataFrame(
                {
                    "checkpoint": checkpoint,
                    "source": "synthetic",
                    "trace_role": role,
                    "time_s": np.arange(32, dtype=float) * 30.0,
                    "current_a": -0.04 if role == "low_rate_discharge" else 0.04,
                    "voltage_v": voltage,
                    "capacity_ah": capacity,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_comparison_checkpoints_includes_cp0_to_requested_end():
    assert comparison_checkpoints(3) == [0, 1, 2, 3]


def test_prepare_c185_discharge_trace_orients_real_discharge_capacity_from_zero():
    raw_trace = pd.DataFrame(
        {
            "checkpoint": [0, 0, 0],
            "source": ["exp", "exp", "exp"],
            "trace_role": ["low_rate_discharge", "low_rate_discharge", "low_rate_discharge"],
            "time_s": [0.0, 30.0, 60.0],
            "current_a": [-0.04, -0.04, -0.04],
            "voltage_v": [4.18, 3.50, 2.72],
            "capacity_ah": [0.74, 0.37, 0.00],
        }
    )

    discharge_trace = prepare_c185_discharge_trace(raw_trace, checkpoint=0)

    assert discharge_trace["capacity_ah"].tolist() == [0.0, 0.37, 0.74]
    assert discharge_trace["voltage_v"].tolist() == [4.18, 3.50, 2.72]


def test_plot_cp_window_comparison_writes_summary_voltage_and_dqdv_figures(tmp_path):
    sim_summary = _summary(source_scale=1.0)
    exp_summary = _summary(source_scale=0.99)
    sim_traces = pd.concat(
        [
            _traces("low_rate_discharge", 4.2, 2.7),
            _traces("low_rate_charge", 2.7, 4.2),
        ],
        ignore_index=True,
    )
    exp_traces = _traces("low_rate_discharge", 4.18, 2.72)

    outputs = plot_cp_window_comparison(
        sim_summary=sim_summary,
        sim_traces=sim_traces,
        exp_summary=exp_summary,
        exp_traces=exp_traces,
        output_dir=tmp_path,
        checkpoints=[0, 1, 2, 3],
    )

    assert set(outputs) == {
        "summary_metrics",
        "c185_voltage_capacity",
        "c185_dqdv",
        "c185_trace_metrics",
    }
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    trace_metrics = pd.read_csv(outputs["c185_trace_metrics"])
    assert trace_metrics["trace_role"].unique().tolist() == ["low_rate_discharge"]
    assert trace_metrics["checkpoint"].tolist() == [0, 1, 2, 3]
