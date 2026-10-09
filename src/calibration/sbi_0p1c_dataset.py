"""Verify and load the frozen success-conditioned SBI_0.1C training dataset.

This module never solves a DFN and never trains. It only re-derives the identity
of the published dataset so that training and evaluation cannot silently drift
from the runs that produced it.
"""

import json
from pathlib import Path

import numpy as np

from calibration.sbi_0p1c_intake import sha256


DATASET_FILES = ("completed_samples.npz", "train_ids.npy", "validation_ids.npy", "attempts.json")
DATASET_STATUS = "simulation_dataset_complete"
OBSERVATION_FLATTEN_ORDER = "row-major over (100, 2) -> [Q_0, V_0, Q_1, V_1, ..., Q_99, V_99]"
COORDINATE_SEMANTICS = ("sampling coordinates exactly as stored in the frozen candidates; dims 0,1,2,3,6 are log10, "
                        "dims 4,5,7,8,9,10 are linear; never decoded to physical units at train time")


def verify_frozen_dataset(dataset_root, *, manifest_sha256=None, files_sha256=None):
    """Re-hash the published dataset and refuse anything that no longer matches."""
    root = Path(dataset_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing frozen dataset manifest: {manifest_path}")
    digest = sha256(manifest_path)
    if manifest_sha256 is not None and digest != manifest_sha256:
        raise ValueError("frozen dataset manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != DATASET_STATUS:
        raise ValueError(f"dataset is not {DATASET_STATUS}: {manifest.get('status')!r}")
    if manifest.get("solver_success_conditioned_dataset") is not True:
        raise ValueError("dataset is not flagged success-conditioned; refusing to train blind to the selection effect")
    expected = manifest.get("files_sha256")
    if not isinstance(expected, dict) or set(expected) != set(DATASET_FILES):
        raise ValueError("frozen dataset does not declare exactly the expected file set")
    for name, recorded in expected.items():
        if sha256(root / name) != recorded:
            raise ValueError(f"frozen dataset file changed: {name}")
    if files_sha256 is not None and dict(files_sha256) != expected:
        raise ValueError("registered dataset file hashes changed")
    return manifest, digest


def _load_split_ids(path, name):
    """Load a split file. These are a seeded permutation, so they are NOT sorted."""
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 1 or len(ids) == 0 or ids.dtype != np.int64:
        raise ValueError(f"{name} must be a non-empty 1D int64 array")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate candidate ids")
    return ids


def _map_rows(candidate_ids, ids, name):
    """Map global candidate ids to compact rows. Only candidate_ids is ordered."""
    if np.any(ids < candidate_ids[0]) or np.any(ids > candidate_ids[-1]):
        raise ValueError(f"{name} reference candidate ids outside the frozen range")
    rows = np.searchsorted(candidate_ids, ids)
    if not np.array_equal(candidate_ids[rows], ids):
        raise ValueError(f"{name} reference candidate ids that are not in the frozen sample set")
    return rows


def load_frozen_dataset(dataset_root, *, manifest_sha256=None, files_sha256=None):
    """Return float32 training/validation pairs plus the provenance of the split."""
    root = Path(dataset_root)
    manifest, digest = verify_frozen_dataset(root, manifest_sha256=manifest_sha256, files_sha256=files_sha256)
    with np.load(root / "completed_samples.npz", allow_pickle=False) as data:
        candidate_ids, theta, observations = data["candidate_ids"], data["theta"], data["observations"]
    if candidate_ids.ndim != 1 or candidate_ids.dtype != np.int64 or len(candidate_ids) == 0:
        raise ValueError("candidate ids must be a non-empty 1D int64 array")
    if np.any(np.diff(candidate_ids) <= 0):
        raise ValueError("candidate ids must be strictly increasing")
    if theta.shape != (len(candidate_ids), 11) or theta.dtype != np.float64 or not np.isfinite(theta).all():
        raise ValueError("theta must be a finite (N, 11) float64 array")
    if (observations.shape != (len(candidate_ids), 100, 2) or observations.dtype != np.float32
            or not np.isfinite(observations).all()):
        raise ValueError("observations must be a finite (N, 100, 2) float32 array")

    train_ids = _load_split_ids(root / "train_ids.npy", "train ids")
    validation_ids = _load_split_ids(root / "validation_ids.npy", "validation ids")
    if len(np.intersect1d(train_ids, validation_ids)):
        raise ValueError("train and validation candidate ids overlap")
    if len(train_ids) + len(validation_ids) != len(candidate_ids):
        raise ValueError("train+validation do not cover every successful candidate")
    if manifest.get("training_count") != len(train_ids) or manifest.get("validation_count") != len(validation_ids):
        raise ValueError("split sizes disagree with the frozen manifest")

    train_rows = _map_rows(candidate_ids, train_ids, "train ids")
    validation_rows = _map_rows(candidate_ids, validation_ids, "validation ids")
    covered = np.sort(np.concatenate((train_rows, validation_rows)))
    if not np.array_equal(covered, np.arange(len(candidate_ids))):
        raise ValueError("train/validation rows are not a partition of the successful samples")

    flat = np.ascontiguousarray(observations.reshape(len(candidate_ids), -1), dtype=np.float32)
    if flat.shape[1] != 200:
        raise ValueError("flattened observations must be 200D")
    metadata = {
        "dataset_root": root.as_posix(), "dataset_manifest_sha256": digest,
        "dataset_files_sha256": manifest["files_sha256"],
        "run_manifest_sha256": manifest["run_manifest_sha256"],
        "candidate_count": manifest["candidate_count"], "completed_count": manifest["completed_count"],
        "forward_failed_count": manifest["forward_failed_count"],
        "solver_success_conditioned_dataset": True,
        "failure_selection_effect": manifest.get("failure_selection_effect"),
        "train_count": len(train_ids), "validation_count": len(validation_ids),
        "observation_flatten_order": OBSERVATION_FLATTEN_ORDER, "coordinates": COORDINATE_SEMANTICS,
    }
    return {
        "theta_train": np.ascontiguousarray(theta[train_rows], dtype=np.float32),
        "x_train": np.ascontiguousarray(flat[train_rows], dtype=np.float32),
        "theta_validation": np.ascontiguousarray(theta[validation_rows], dtype=np.float32),
        "x_validation": np.ascontiguousarray(flat[validation_rows], dtype=np.float32),
        "train_ids": train_ids, "validation_ids": validation_ids,
        "candidate_ids": candidate_ids, "theta": theta, "metadata": metadata,
    }
