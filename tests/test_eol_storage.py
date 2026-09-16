from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import degradation.eol_storage as eol_storage
from degradation.eol_storage import (
    append_jsonl_locked,
    atomic_save_npz,
    load_checkpoint,
    resolve_eol_storage_root,
    save_checkpoint,
    save_trajectory_shard,
)
from lifecycle.contracts import LifecycleState


def test_storage_preflight_cleans_probe_and_falls_back_when_free_space_is_low(tmp_path, monkeypatch):
    preferred = tmp_path / "preferred"
    fallback = tmp_path / "fallback"

    def fake_disk_usage(path):
        free = 1 if Path(path) == preferred else 20 * 1024**3
        return SimpleNamespace(total=30 * 1024**3, used=10 * 1024**3, free=free)

    monkeypatch.setattr(eol_storage.shutil, "disk_usage", fake_disk_usage)

    assert resolve_eol_storage_root(preferred, fallback, min_free_gb=5.0) == fallback
    assert not list(preferred.glob(".write_probe_*.tmp"))
    assert not list(fallback.glob(".write_probe_*.tmp"))


def test_atomic_save_npz_replaces_target_without_leaving_temporary_files(tmp_path):
    target = tmp_path / "trajectory.npz"

    atomic_save_npz(target, {"states": np.asarray([[1.0, 2.0]], dtype=np.float32)})

    with np.load(target) as data:
        np.testing.assert_array_equal(data["states"], [[1.0, 2.0]])
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_checkpoint_round_trip_and_hash_validation(tmp_path):
    path = tmp_path / "checkpoint.pkl"
    state = LifecycleState(95.0, 0.04, 298.15, 100.0, lli_pct=2.0)

    save_checkpoint(
        path,
        cycle_index=25,
        state=state,
        crossed_branch_thresholds=(97.5,),
        accumulated={"states": [state.to_array()]},
        solver_profile="idaklu_default",
        attempt_metadata={"trajectory_id": 7, "attempt_index": 0},
        config_hash="config-sha",
        inventory_hash="inventory-sha",
        last_solution={"hidden_state": [1.0, 2.0]},
    )

    checkpoint = load_checkpoint(path, "config-sha", "inventory-sha")
    assert checkpoint.cycle_index == 25
    assert checkpoint.state == state
    assert checkpoint.crossed_branch_thresholds == (97.5,)
    assert checkpoint.last_solution == {"hidden_state": [1.0, 2.0]}

    with pytest.raises(ValueError, match="config hash"):
        load_checkpoint(path, "different", "inventory-sha")
    with pytest.raises(ValueError, match="inventory hash"):
        load_checkpoint(path, "config-sha", "different")


def test_completed_trajectory_shard_is_idempotent_but_rejects_wrong_owner(tmp_path):
    path = tmp_path / "trajectory_000007.npz"
    arrays = {"states": np.asarray([[100.0] * 10], dtype=np.float32)}

    assert save_trajectory_shard(path, arrays, trajectory_id=7) is True
    assert save_trajectory_shard(path, arrays, trajectory_id=7) is False
    with pytest.raises(ValueError, match="trajectory_id"):
        save_trajectory_shard(path, arrays, trajectory_id=8)


def test_append_jsonl_locked_writes_one_json_object_per_line(tmp_path):
    path = tmp_path / "failures.jsonl"

    append_jsonl_locked(path, {"trajectory_id": 1, "status": "failed"})
    append_jsonl_locked(path, {"trajectory_id": 2, "status": "complete"})

    assert path.read_text(encoding="utf-8").splitlines() == [
        '{"status":"failed","trajectory_id":1}',
        '{"status":"complete","trajectory_id":2}',
    ]
