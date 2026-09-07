"""
Unit and integration tests for transition dataset sharding and aggregation.
"""

from pathlib import Path
import numpy as np
import pytest

from degradation.data_factory import TransitionDatasetFactory, SingleChargeOutcome
from lifecycle.contracts import LifecycleAction, LifecycleState


def test_generate_shard_and_merge_shards(tmp_path: Path):
    factory = TransitionDatasetFactory(nominal_capacity_ah=0.74, use_mock=True)

    # 1. Generate 3 shards of 10 samples each
    shard_paths = []
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    for shard_id in range(3):
        dataset = factory.generate_shard(
            shard_id=shard_id,
            num_shards=3,
            samples_per_shard=10,
            base_seed=100,
            n_jobs=1,
        )
        assert len(dataset) == 10
        assert isinstance(dataset[0], SingleChargeOutcome)
        assert dataset[0].priv_obs is not None
        assert "eta_plating" in dataset[0].priv_obs

        shard_file = shards_dir / f"shard_{shard_id:03d}.npz"
        factory.save_dataset(dataset, shard_file)
        assert shard_file.exists()
        shard_paths.append(shard_file)

    # 2. Merge all 3 shards
    merged_file = tmp_path / "merged_transitions.npz"
    merged_data = TransitionDatasetFactory.merge_shards(shard_paths, merged_file)

    assert merged_file.exists()
    assert merged_data["states"].shape == (30, 10)
    assert merged_data["actions"].shape == (30, 3)
    assert merged_data["next_states"].shape == (30, 10)
    assert merged_data["diagnostics"].shape == (30, 3)
    assert merged_data["risks"].shape == (30, 3)
    assert "priv_obs" in merged_data
    assert merged_data["priv_obs"].shape == (30, 6)

    # 3. Verify load_dataset matches
    loaded = TransitionDatasetFactory.load_dataset(merged_file)
    assert np.allclose(loaded["states"], merged_data["states"])
    assert np.allclose(loaded["actions"], merged_data["actions"])
