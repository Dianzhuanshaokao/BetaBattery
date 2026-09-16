import json
from pathlib import Path

import numpy as np
import pytest

from degradation.eol_audit import audit_eol_shards, build_grouped_split, validate_grouped_split


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


def _config(primary_per_stratum=1):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["primary_per_stratum"] = primary_per_stratum
    return config


def _write_shard(path, trajectory_id, temperature_k, backbone_protocol, *, eol=True, invalid_action=False):
    backbone_count = 5
    branch_count = 25
    n = backbone_count + branch_count
    states = np.zeros((n, 10), dtype=np.float32)
    next_states = np.zeros((n, 10), dtype=np.float32)
    states[:, 0] = np.linspace(100.0, 82.0, n)
    next_states[:, 0] = states[:, 0] - 1.0
    states[:, 1] = 0.03
    next_states[:, 1] = 0.031
    states[:, 2] = temperature_k
    next_states[:, 2] = temperature_k + 1.0
    actions = np.empty((n, 4), dtype=np.float32)
    backbone_action = [1.0, 1.0, 1.0, 1.0] if backbone_protocol == 0 else [2.0, 1.5, 1.0, 0.5]
    actions[:backbone_count] = backbone_action
    protocol = np.empty(n, dtype=np.uint8)
    protocol[:backbone_count] = backbone_protocol
    for group in range(5):
        offset = backbone_count + group * 5
        actions[offset : offset + 2] = [0.8, 0.8, 0.8, 0.8]
        actions[offset + 2 : offset + 5] = [2.0, 1.5, 1.0, 0.5]
        protocol[offset : offset + 5] = [0, 0, 1, 1, 1]
    if invalid_action:
        actions[0, 0] = 9.0
    sample_kind = np.asarray([0] * backbone_count + [1] * branch_count, dtype=np.uint8)
    cycle_indices = np.asarray(
        list(range(1, backbone_count + 1)) + [cycle for cycle in range(1, 6) for _ in range(5)],
        dtype=np.int32,
    )
    priv_obs = np.ones((n, 6), dtype=np.float32)
    priv_obs[:, 0] = -0.01 if trajectory_id == 0 else 0.01
    np.savez_compressed(
        path,
        states=states,
        actions=actions,
        contexts=np.full((n, 1), temperature_k, dtype=np.float32),
        next_states=next_states,
        diagnostics=np.tile([1.0, temperature_k + 5.0, 4.2], (n, 1)).astype(np.float32),
        risks=np.tile([0.01, 0.2, 0.0], (n, 1)).astype(np.float32),
        priv_obs=priv_obs,
        trajectory_ids=np.full(n, trajectory_id, dtype=np.int32),
        cycle_indices=cycle_indices,
        protocol_family=protocol,
        sample_kind=sample_kind,
        parent_trajectory_ids=np.full(n, trajectory_id, dtype=np.int32),
        trajectory_id=np.asarray(trajectory_id, dtype=np.int32),
        __complete__=np.asarray(1, dtype=np.uint8),
        eol_reached=np.asarray(int(eol), dtype=np.uint8),
        cycles_completed=np.asarray(backbone_count, dtype=np.int32),
        final_soh=np.asarray(79.9 if eol else 85.0, dtype=np.float64),
    )


def _six_valid_shards(tmp_path):
    paths = []
    for temperature_index, temperature_k in enumerate((283.15, 298.15, 313.15)):
        for protocol in (0, 1):
            trajectory_id = temperature_index * 2 + protocol
            path = tmp_path / f"trajectory_{trajectory_id:06d}.npz"
            _write_shard(path, trajectory_id, temperature_k, protocol)
            paths.append(path)
    return paths


def test_audit_accepts_complete_balanced_eol_shards_with_both_plating_signs(tmp_path):
    report = audit_eol_shards(_six_valid_shards(tmp_path), _config())

    assert report["passed"] is True
    assert report["trajectory_count"] == 6
    assert report["row_count"] == 180
    assert report["eta_plating_negative_count"] > 0
    assert report["eta_plating_nonnegative_count"] > 0


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "non_eol", "invalid_action", "missing_branches"])
def test_audit_rejects_incomplete_or_invalid_trajectory_sets(tmp_path, mutation):
    paths = _six_valid_shards(tmp_path)
    if mutation == "missing":
        paths.pop()
    elif mutation == "duplicate":
        paths.append(paths[0])
    elif mutation == "non_eol":
        _write_shard(paths[0], 0, 283.15, 0, eol=False)
    elif mutation == "invalid_action":
        _write_shard(paths[0], 0, 283.15, 0, invalid_action=True)
    else:
        with np.load(paths[0]) as data:
            arrays = {key: data[key] for key in data.files}
        keep = arrays["sample_kind"] == 0
        for key in (
            "states", "actions", "contexts", "next_states", "diagnostics", "risks", "priv_obs",
            "trajectory_ids", "cycle_indices", "protocol_family", "sample_kind", "parent_trajectory_ids",
        ):
            arrays[key] = arrays[key][keep]
        np.savez_compressed(paths[0], **arrays)

    with pytest.raises(ValueError):
        audit_eol_shards(paths, _config())


def test_audit_rejects_primary_failure_rate_above_five_percent(tmp_path):
    failures = tmp_path / "original_failures.jsonl"
    failures.write_text('{"trajectory_id":0}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="failure rate"):
        audit_eol_shards(_six_valid_shards(tmp_path), _config(), original_failures_path=failures)


def test_grouped_split_keeps_every_parent_in_one_partition():
    assignments = build_grouped_split(range(20), seed=20260911)
    assert list(assignments.values()).count(0) == 14
    assert list(assignments.values()).count(1) == 3
    assert list(assignments.values()).count(2) == 3

    parents = np.asarray([0, 0, 1, 1, 19, 19], dtype=np.int32)
    row_splits = np.asarray([assignments[int(parent)] for parent in parents], dtype=np.uint8)
    validate_grouped_split(parents, row_splits, assignments)
    row_splits[1] = (row_splits[1] + 1) % 3
    with pytest.raises(ValueError, match="leakage"):
        validate_grouped_split(parents, row_splits, assignments)
