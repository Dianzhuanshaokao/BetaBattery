import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibration.vito_observation import resample_observation_100, write_observation_pair


def _curve(offset=0.0, current_a=-3.5, duration_s=20.0):
    return pd.DataFrame({
        "time_s": [offset, offset + duration_s / 2.0, offset + duration_s],
        "voltage_v": [4.2, 3.35, 2.5],
        "current_a": [current_a, current_a, current_a],
        "source_row": [1, 2, 3],
    })


def test_resample_observation_100_is_uniform_normalized_float32():
    observation = resample_observation_100(_curve(current_a=-1.75))

    assert observation.shape == (1, 100)
    assert observation.dtype == np.float32
    np.testing.assert_allclose(observation[0, 0], 1.0)
    np.testing.assert_allclose(observation[0, -1], 20.0 / 7200.0)


def test_rate_normalization_maps_equivalent_1c_and_c20_profiles_to_same_observation():
    one_c = resample_observation_100(_curve(current_a=-3.5, duration_s=3600.0))
    c20 = resample_observation_100(_curve(current_a=-0.175, duration_s=72000.0))

    np.testing.assert_allclose(one_c, c20, atol=1e-6)


def test_write_observation_pair_writes_csv_npy_and_manifest(tmp_path: Path):
    report = write_observation_pair(tmp_path, _curve(), _curve(offset=30.0))

    assert report["observation_shape"] == [1, 100]
    assert report["sbi_preprocessing"]["time_normalization"] == "t/t_typ"
    assert report["sbi_preprocessing"]["inference_c_rate"] == 1.0
    assert (tmp_path / "inference_curve.csv").exists()
    assert (tmp_path / "blind_check_curve.csv").exists()
    assert np.load(tmp_path / "observation_100.npy").shape == (1, 100)
    manifest = json.loads((tmp_path / "preprocessing_manifest.json").read_text())
    assert manifest["source_rows"]["inference"] == [1, 3]


def test_write_observation_pair_preserves_cleaner_source_row_count(tmp_path: Path):
    (tmp_path / "preprocessing_manifest.json").write_text(json.dumps({"source_rows": 123}))

    report = write_observation_pair(tmp_path, _curve(), _curve(offset=30.0))

    assert report["source_row_count"] == 123
    assert report["source_rows"]["blind"] == [1, 3]
