import numpy as np
import pytest

from calibration.visualize_sampling_shard import load_shard_theta


def test_load_shard_theta_returns_requested_row(tmp_path):
    shard_path = tmp_path / "shard_000.npz"
    np.savez(shard_path, theta_train=np.asarray([[1.0, 2.0], [3.0, 4.0]]))

    assert load_shard_theta(shard_path, 1).tolist() == [3.0, 4.0]


def test_load_shard_theta_rejects_missing_or_out_of_range_rows(tmp_path):
    shard_path = tmp_path / "shard_000.npz"
    np.savez(shard_path, theta_train=np.asarray([[1.0, 2.0]]))

    with pytest.raises(IndexError, match="outside"):
        load_shard_theta(shard_path, 1)
