"""
Unit and integration tests for transition dataset sharding and aggregation.
"""

from pathlib import Path
import numpy as np
import pytest

from degradation.data_factory import TransitionDatasetFactory, SingleChargeOutcome
from lifecycle.contracts import ConstraintCosts, LifecycleAction, LifecycleState, TransitionRisks


def test_generate_shard_and_merge_shards(tmp_path: Path):
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)

    # 1. Generate 3 shards of 10 samples each from real physics transitions
    shard_paths = []
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    for shard_id in range(3):
        start_idx = shard_id * 10
        end_idx = start_idx + 10
        dataset = [
            SingleChargeOutcome(
                state=LifecycleState.from_array(raw["states"][i]),
                action=LifecycleAction.from_array(raw["actions"][i]),
                next_state=LifecycleState.from_array(raw["next_states"][i]),
                diagnostics={
                    "charging_time": float(raw["diagnostics"][i, 0]),
                    "temperature_k": float(raw["diagnostics"][i, 1]),
                    "v_max": float(raw["diagnostics"][i, 2]),
                },
                risks=TransitionRisks(
                    life_damage=float(raw["risks"][i, 0]),
                    plating_risk=float(raw["risks"][i, 1]),
                    thermal_risk=float(raw["risks"][i, 2]),
                ),
                constraints=ConstraintCosts(0.0, 0.0, 0.0, 0.0),
                priv_obs={
                    "eta_plating": float(raw["priv_obs"][i, 0]),
                    "delta_l_sei": float(raw["priv_obs"][i, 1]),
                },
            )
            for i in range(start_idx, end_idx)
        ]
        assert len(dataset) == 10
        assert dataset[0].priv_obs is not None
        assert "eta_plating" in dataset[0].priv_obs

        shard_file = shards_dir / f"shard_{shard_id:03d}.npz"
        TransitionDatasetFactory.save_dataset(dataset, shard_file)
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
