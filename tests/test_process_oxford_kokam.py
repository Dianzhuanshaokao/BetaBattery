import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy.io import savemat

DATA_OXFORD_DIR = Path(__file__).resolve().parents[1] / "data" / "Oxford_Kokam"
if str(DATA_OXFORD_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_OXFORD_DIR))

from process_oxford_kokam import process_dataset


def test_process_dataset_writes_lg_compatible_outputs(tmp_path: Path):
    mat_path = tmp_path / "Oxford_Battery_Degradation_Dataset_1.mat"
    output_dir = tmp_path / "cleaned"

    savemat(
        mat_path,
        {
            "Cell1": {
                "cyc0000": {
                    "C1dc": {
                        "t": [[0.0], [10.0], [20.0]],
                        "v": [[4.1], [3.8], [3.5]],
                        "q": [[0.0], [370.0], [740.0]],
                        "T": [[40.0], [40.1], [40.2]],
                    },
                    "OCVdc": {
                        "t": [[735955.0], [735955.0 + 30.0 / 86400.0], [735955.0 + 60.0 / 86400.0]],
                        "v": [[4.05], [3.85], [3.55]],
                        "q": [[0.0], [20.0], [40.0]],
                        "T": [[40.0], [40.0], [40.0]],
                    },
                },
                "cyc0100": {
                    "C1dc": {
                        "t": [[0.0], [10.0], [20.0]],
                        "v": [[4.0], [3.7], [3.4]],
                        "q": [[0.0], [333.0], [666.0]],
                        "T": [[40.0], [40.1], [40.2]],
                    },
                    "OCVdc": {
                        "t": [[735956.0], [735956.0 + 30.0 / 86400.0], [735956.0 + 60.0 / 86400.0]],
                        "v": [[4.0], [3.8], [3.5]],
                        "q": [[0.0], [18.0], [36.0]],
                        "T": [[40.0], [40.0], [40.0]],
                    },
                },
            }
        },
    )

    written = process_dataset(mat_path, output_dir, cells=["Cell1"])

    assert written == [output_dir / "40T_DriveCycle_Oxford_Kokam_cell_1"]

    summary = pd.read_csv(written[0] / "summary.csv")
    assert list(summary.columns) == [
        "checkpoint",
        "cycle",
        "throughput_ah",
        "soh_pct",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
        "ocv_fit_rmse_v",
        "ocv_fit_voltage_offset_v",
    ]
    assert summary["cycle"].tolist() == [0, 100]
    assert summary["soh_pct"].tolist() == pytest.approx([100.0, 90.0])
    assert summary["throughput_ah"].tolist() == pytest.approx([0.0, 148.0])
    assert "dcir_ohm" not in summary.columns

    traces = pd.read_csv(written[0] / "traces.csv")
    assert list(traces.columns) == [
        "checkpoint",
        "trace_role",
        "time_s",
        "current_a",
        "voltage_v",
        "capacity_ah",
    ]
    assert traces["trace_role"].unique().tolist() == ["low_rate_discharge"]
    assert traces.groupby("checkpoint").size().to_dict() == {0: 3, 1: 3}
    assert traces[traces["checkpoint"] == 0]["time_s"].tolist() == pytest.approx([0.0, 30.0, 60.0])
    assert traces[traces["checkpoint"] == 0]["current_a"].tolist() == pytest.approx([-0.04, -0.04, -0.04])
    assert traces[traces["checkpoint"] == 0]["capacity_ah"].tolist() == pytest.approx([0.0, 0.02, 0.04])
