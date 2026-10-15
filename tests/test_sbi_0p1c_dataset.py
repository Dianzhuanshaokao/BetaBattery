import json

import numpy as np
import pytest

from calibration.sbi_0p1c_training import (COORDINATE_SEMANTICS, DATASET_FILES, OBSERVATION_FLATTEN_ORDER,
                                          load_frozen_dataset, verify_frozen_dataset)
from test_sbi_0p1c_training import digest, frozen_dataset

CANDIDATES = 16


@pytest.fixture
def dataset(tmp_path):
    return frozen_dataset(tmp_path / "dataset")


def rewrite_split(dataset, name, ids, *, manifest_updates=None):
    np.save(dataset / name, np.asarray(ids, dtype=np.int64))
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["files_sha256"][name] = digest(dataset / name)
    manifest.update(manifest_updates or {})
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2))


def rewrite_manifest(dataset, **updates):
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest.update(updates)
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def raw(dataset):
    with np.load(dataset / "completed_samples.npz", allow_pickle=False) as data:
        return data["candidate_ids"], data["theta"], data["observations"]


def test_unsorted_split_ids_select_the_matching_rows(tmp_path, dataset):
    """The frozen splits are a seeded permutation, so mapping must not assume ascending ids."""
    candidate_ids, theta, _ = raw(dataset)
    train_ids = candidate_ids[[4, 1, 0, 15, 2, 3, 5, 6, 7, 8, 9, 10, 11]]
    validation_ids = candidate_ids[[12, 13, 14]]
    assert not np.array_equal(train_ids, np.sort(train_ids))
    rewrite_split(dataset, "train_ids.npy", train_ids)
    rewrite_split(dataset, "validation_ids.npy", validation_ids)
    loaded = load_frozen_dataset(dataset)
    assert np.array_equal(loaded["train_ids"], train_ids)
    assert np.array_equal(loaded["theta_train"],
                          theta[np.searchsorted(candidate_ids, train_ids)].astype(np.float32))
    assert np.array_equal(loaded["theta_validation"],
                          theta[np.searchsorted(candidate_ids, validation_ids)].astype(np.float32))
    assert loaded["theta_train"].shape == (13, 11)


def test_dataset_reports_its_flatten_order_and_coordinate_semantics(tmp_path, dataset):
    loaded = load_frozen_dataset(dataset)
    assert loaded["metadata"]["observation_flatten_order"] == OBSERVATION_FLATTEN_ORDER
    assert loaded["metadata"]["coordinates"] == COORDINATE_SEMANTICS
    assert loaded["metadata"]["solver_success_conditioned_dataset"] is True
    assert loaded["metadata"]["train_count"] == 13 and loaded["metadata"]["validation_count"] == 3


def test_observations_flatten_row_major_over_qv_pairs(tmp_path, dataset):
    candidate_ids, _, observations = raw(dataset)
    loaded = load_frozen_dataset(dataset)
    rows = np.searchsorted(candidate_ids, np.load(dataset / "train_ids.npy"))
    assert np.array_equal(loaded["x_train"],
                          np.ascontiguousarray(observations[rows].reshape(len(rows), -1), dtype=np.float32))
    assert loaded["x_train"].shape == (13, 200)
    for point in range(3):
        assert loaded["x_train"][0, 2 * point] == observations[rows[0], point, 0]
        assert loaded["x_train"][0, 2 * point + 1] == observations[rows[0], point, 1]


def test_dataset_refuses_overlapping_train_and_validation_ids(tmp_path, dataset):
    candidate_ids, _, _ = raw(dataset)
    rewrite_split(dataset, "validation_ids.npy", candidate_ids[:3])
    with pytest.raises(ValueError, match="overlap"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_splits_that_do_not_cover_every_candidate(tmp_path, dataset):
    candidate_ids, _, _ = raw(dataset)
    rewrite_split(dataset, "validation_ids.npy", candidate_ids[13:15],
                  manifest_updates={"validation_count": 2})
    with pytest.raises(ValueError, match="do not cover every successful candidate"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_duplicate_ids_within_a_split(tmp_path, dataset):
    candidate_ids, _, _ = raw(dataset)
    rewrite_split(dataset, "train_ids.npy", [*candidate_ids[:12], candidate_ids[0]])
    with pytest.raises(ValueError, match="duplicate candidate ids"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_ids_that_are_not_frozen_candidates(tmp_path, dataset):
    candidate_ids, _, _ = raw(dataset)
    assert candidate_ids[0] + 1 not in set(candidate_ids.tolist())
    rewrite_split(dataset, "train_ids.npy", [*candidate_ids[:12], candidate_ids[0] + 1])
    with pytest.raises(ValueError, match="not in the frozen sample set"):
        load_frozen_dataset(dataset)
    rewrite_split(dataset, "train_ids.npy", [*candidate_ids[:12], 10_000])
    with pytest.raises(ValueError, match="outside the frozen range"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_a_split_size_that_disagrees_with_the_manifest(tmp_path, dataset):
    candidate_ids, _, _ = raw(dataset)
    rewrite_split(dataset, "validation_ids.npy", candidate_ids[13:],
                  manifest_updates={"validation_count": 7})
    with pytest.raises(ValueError, match="disagree with the frozen manifest"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_a_coordinate_array_that_is_not_finite(tmp_path, dataset):
    candidate_ids, theta, observations = raw(dataset)
    theta = theta.copy()
    theta[0, 0] = np.nan
    np.savez_compressed(dataset / "completed_samples.npz", candidate_ids=candidate_ids, theta=theta,
                        observations=observations)
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["files_sha256"]["completed_samples.npz"] = digest(dataset / "completed_samples.npz")
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with pytest.raises(ValueError, match=r"finite \(N, 11\) float64"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_an_observation_array_that_is_not_100_by_2(tmp_path, dataset):
    candidate_ids, theta, observations = raw(dataset)
    np.savez_compressed(dataset / "completed_samples.npz", candidate_ids=candidate_ids, theta=theta,
                        observations=np.ascontiguousarray(observations[:, :, :1]))
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["files_sha256"]["completed_samples.npz"] = digest(dataset / "completed_samples.npz")
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with pytest.raises(ValueError, match=r"\(N, 100, 2\) float32"):
        load_frozen_dataset(dataset)


def test_dataset_refuses_unknown_status_or_a_selection_blind_flag(tmp_path, dataset):
    rewrite_manifest(dataset, status="simulation_dataset_partial")
    with pytest.raises(ValueError, match="not simulation_dataset_complete"):
        load_frozen_dataset(dataset)
    rewrite_manifest(dataset, status="simulation_dataset_complete", solver_success_conditioned_dataset=False)
    with pytest.raises(ValueError, match="success-conditioned"):
        load_frozen_dataset(dataset)


def test_manifest_must_declare_exactly_the_frozen_file_set(tmp_path, dataset):
    rewrite_manifest(dataset, files_sha256={"completed_samples.npz": digest(dataset / "completed_samples.npz")})
    with pytest.raises(ValueError, match="exactly the expected file set"):
        load_frozen_dataset(dataset)
    assert set(DATASET_FILES) == {"completed_samples.npz", "train_ids.npy", "validation_ids.npy", "attempts.json"}


def test_verify_refuses_a_pinned_manifest_hash_that_no_longer_holds(tmp_path, dataset):
    with pytest.raises(ValueError, match="manifest changed"):
        verify_frozen_dataset(dataset, manifest_sha256="0" * 64)
    verify_frozen_dataset(dataset, manifest_sha256=digest(dataset / "manifest.json"))


def test_verify_refuses_a_registered_file_hash_set_that_drifted(tmp_path, dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    drifted = dict(manifest["files_sha256"], **{"attempts.json": "0" * 64})
    with pytest.raises(ValueError, match="registered dataset file hashes changed"):
        load_frozen_dataset(dataset, files_sha256=drifted)


def test_verify_needs_a_manifest_to_exist(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing frozen dataset manifest"):
        verify_frozen_dataset(tmp_path / "absent")
