import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibration.vito_observation import resample_observation_100, write_observation_pair


def _curve(offset=0.0):
    return pd.DataFrame({
        "time_s": [offset, offset + 10.0, offset + 20.0],
        "voltage_v": [4.2, 3.35, 2.5],
        "current_a": [-3.5, -3.5, -3.5],
        "source_row": [1, 2, 3],
    })


def test_resample_observation_100_is_uniform_normalized_float32():
    observation = resample_observation_100(_curve())

    assert observation.shape == (1, 100)
    assert observation.dtype == np.float32
    np.testing.assert_allclose(observation[0, 0], 1.0)
    np.testing.assert_allclose(observation[0, -1], 20.0 / 3600.0)


def test_write_observation_pair_writes_csv_npy_and_manifest(tmp_path: Path):
    report = write_observation_pair(tmp_path, _curve(), _curve(offset=30.0))

    assert report["observation_shape"] == [1, 100]
    assert (tmp_path / "inference_curve.csv").exists()
    assert (tmp_path / "blind_check_curve.csv").exists()
    assert np.load(tmp_path / "observation_100.npy").shape == (1, 100)
    manifest = json.loads((tmp_path / "preprocessing_manifest.json").read_text())
    assert manifest["source_rows"]["inference"] == [1, 3]
