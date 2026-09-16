import json
from pathlib import Path

import numpy as np
import pytest

from degradation.eol_aggregate import aggregate_eol_shards, replace_canonical_dataset

from test_eol_audit import _write_shard


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


def _ten_shards(tmp_path):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["ambient_temperatures_k"] = [298.15]
    config["protocol_families"] = ["cccv"]
    config["primary_per_stratum"] = 10
    paths = []
    for trajectory_id in reversed(range(10)):
        path = tmp_path / f"trajectory_{trajectory_id:06d}.npz"
        _write_shard(path, trajectory_id, 298.15, 0)
        paths.append(path)
    return config, paths


def test_aggregation_orders_rows_and_assigns_grouped_split_with_exact_dtypes(tmp_path):
    config, paths = _ten_shards(tmp_path)
    output = tmp_path / "staging.npz"

    aggregate_eol_shards(paths, output, config, split_seed=20260911)

    with np.load(output) as data:
        assert data["states"].dtype == np.float32
        assert data["trajectory_ids"].dtype == np.int32
        assert data["protocol_family"].dtype == np.uint8
        assert data["split"].dtype == np.uint8
        keys = list(
            zip(
                data["trajectory_ids"].tolist(),
                data["cycle_indices"].tolist(),
                data["sample_kind"].tolist(),
            )
        )
        assert keys == sorted(keys)
        parent_split = {}
        for parent, split in zip(data["parent_trajectory_ids"], data["split"]):
            parent_split.setdefault(int(parent), int(split))
            assert parent_split[int(parent)] == int(split)
        assert list(parent_split.values()).count(0) == 7
        assert list(parent_split.values()).count(1) == 1
        assert list(parent_split.values()).count(2) == 2


def test_aggregation_does_not_touch_existing_output_when_audit_fails(tmp_path):
    config, paths = _ten_shards(tmp_path)
    output = tmp_path / "staging.npz"
    output.write_bytes(b"existing-staging")
    paths.pop()

    with pytest.raises(ValueError):
        aggregate_eol_shards(paths, output, config, split_seed=20260911)

    assert output.read_bytes() == b"existing-staging"


def test_canonical_replacement_archives_previous_file_and_is_atomic(tmp_path):
    config, paths = _ten_shards(tmp_path)
    staging = tmp_path / "staging.npz"
    canonical = tmp_path / "oxford_transitions_physics.npz"
    archive_dir = tmp_path / "archive"
    np.savez_compressed(canonical, old=np.asarray([1]))
    aggregate_eol_shards(paths, staging, config, split_seed=20260911)

    archive = replace_canonical_dataset(staging, canonical, archive_dir, audit_passed=True)

    assert archive is not None and archive.exists()
    with np.load(archive) as old_data:
        np.testing.assert_array_equal(old_data["old"], [1])
    with np.load(canonical) as new_data:
        assert new_data["trajectory_ids"].shape[0] == 300
    assert not staging.exists()


def test_canonical_replacement_refuses_failed_audit(tmp_path):
    staging = tmp_path / "staging.npz"
    canonical = tmp_path / "canonical.npz"
    staging.write_bytes(b"new")
    canonical.write_bytes(b"old")

    with pytest.raises(ValueError, match="audit"):
        replace_canonical_dataset(staging, canonical, tmp_path / "archive", audit_passed=False)

    assert staging.read_bytes() == b"new"
    assert canonical.read_bytes() == b"old"
