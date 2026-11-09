"""Shared SNPE-C model for simulated Joule MJ1 adjacent-RPT intervals.

The model learns ``q(theta_7d | x_interval)`` from simulated interval labels. It
uses the registered Li2025 prior and NSF recipe, with input width read from the
dataset manifest. The model has no real 7D parameter labels and does not add a
working-error model to the interval features.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/joule_mj1_7d_posterior.json"
SPLIT_NAMES = ("development", "validation", "test")
THETA_DIMENSION = 7
ARTIFACT_VERSION = 1
ARTIFACT_FILES = (
    "artifact.json",
    "x_scaler.npz",
    "construction_theta.npy",
    "construction_x.npy",
    "estimator_state.pt",
)


@dataclass(frozen=True)
class IntervalDataset:
    """A complete simulation dataset with the frozen cell-level split."""

    theta_log10: np.ndarray
    x: np.ndarray
    cell_id: np.ndarray
    start_rpt_cycle: np.ndarray
    end_rpt_cycle: np.ndarray
    split: np.ndarray
    feature_names: tuple[str, ...]
    manifest: Mapping[str, Any]

    def rows_for(self, split_name: str) -> np.ndarray:
        if split_name not in SPLIT_NAMES:
            raise ValueError(f"split_name must be one of {SPLIT_NAMES}")
        return np.flatnonzero(self.split == split_name)


@dataclass(frozen=True)
class IntervalFeatureScaler:
    """Per-feature standardization fitted on development rows only."""

    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        mean = np.array(self.mean, dtype=np.float64, copy=True)
        scale = np.array(self.scale, dtype=np.float64, copy=True)
        if mean.ndim != 1 or scale.shape != mean.shape or mean.size != len(self.feature_names):
            raise ValueError("scaler arrays must match the feature-name axis")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("scaler mean/scale must be finite and scale must be positive")
        mean.setflags(write=False)
        scale.setflags(write=False)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)

    @classmethod
    def fit(cls, x: np.ndarray, feature_names: tuple[str, ...]) -> "IntervalFeatureScaler":
        values = _finite_matrix(x, "development x")
        if values.shape[1] != len(feature_names):
            raise ValueError("feature_names do not match development x width")
        mean = values.mean(axis=0, dtype=np.float64)
        scale = values.std(axis=0, ddof=0, dtype=np.float64)
        # A constant training feature carries no scale; retaining it at zero is
        # equivalent to division by one and keeps the serialized transform finite.
        scale[scale == 0.0] = 1.0
        return cls(tuple(feature_names), mean, scale)

    def transform(self, x: np.ndarray) -> np.ndarray:
        values = _finite_matrix(x, "x to standardize")
        if values.shape[1] != len(self.feature_names):
            raise ValueError("x width differs from the scaler feature axis")
        transformed = (values.astype(np.float64, copy=False) - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise FloatingPointError("standardized x contains nonfinite values")
        return np.ascontiguousarray(transformed, dtype=np.float32)


def _finite_matrix(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"{name} must be a real numeric matrix")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _load_manifest(dataset_path: Path, manifest_path=None) -> dict[str, Any]:
    path = Path(manifest_path) if manifest_path is not None else dataset_path.with_name("interval_index.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dataset manifest must contain a JSON object")
    names = payload.get("feature_names")
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("manifest.feature_names must be a nonempty list of unique names")
    return payload


def load_interval_dataset(dataset_path, *, manifest_path=None) -> IntervalDataset:
    """Read ``dataset.npz`` and its authoritative sibling ``interval_index.json``."""
    path = Path(dataset_path)
    manifest = _load_manifest(path, manifest_path)
    required = {
        "theta_log10", "x", "cell_id", "start_rpt_cycle", "end_rpt_cycle", "split",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"dataset.npz is missing arrays: {sorted(missing)}")
        theta = np.asarray(archive["theta_log10"], dtype=np.float64)
        x = np.asarray(archive["x"], dtype=np.float64)
        cell_id = np.asarray(archive["cell_id"])
        start = np.asarray(archive["start_rpt_cycle"])
        end = np.asarray(archive["end_rpt_cycle"])
        split_raw = np.asarray(archive["split"])

    if theta.ndim != 2 or theta.shape[1] != THETA_DIMENSION:
        raise ValueError("theta_log10 must have shape (N, 7)")
    if x.ndim != 2 or x.shape[0] != theta.shape[0]:
        raise ValueError("x must have shape (N, F) with the same row count as theta_log10")
    count = theta.shape[0]
    if count < 1 or any(axis.shape != (count,) for axis in (cell_id, start, end, split_raw)):
        raise ValueError("identity and split arrays must have shape (N,)")
    if x.shape[1] != len(manifest["feature_names"]):
        raise ValueError("manifest.feature_names length differs from x width")
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("theta_log10 and x must be finite")
    if (not np.issubdtype(start.dtype, np.integer)
            or not np.issubdtype(end.dtype, np.integer)
            or np.any(end <= start)
            or np.any(end - start != 100)):
        raise ValueError("RPT cycle axes must be integer adjacent 100-cycle intervals")
    if np.issubdtype(cell_id.dtype, np.number) and not np.isfinite(cell_id).all():
        raise ValueError("cell_id must not contain nonfinite values")
    cell_keys = np.asarray([str(value) for value in cell_id], dtype=str)
    if any(not value for value in cell_keys):
        raise ValueError("cell_id values must be nonempty")
    split = np.asarray([str(value) for value in split_raw], dtype=str)
    unknown = sorted(set(split.tolist()).difference(SPLIT_NAMES))
    if unknown:
        raise ValueError(f"split contains unsupported labels: {unknown}")
    for cell in np.unique(cell_keys):
        labels = np.unique(split[cell_keys == cell])
        if labels.size != 1:
            raise ValueError(f"cell_id {cell} occurs in multiple split groups")
    if set(split.tolist()) != set(SPLIT_NAMES):
        raise ValueError("dataset must include development, validation, and test rows")

    return IntervalDataset(
        theta_log10=np.ascontiguousarray(theta),
        x=np.ascontiguousarray(x),
        cell_id=np.ascontiguousarray(cell_id),
        start_rpt_cycle=np.ascontiguousarray(start, dtype=np.int64),
        end_rpt_cycle=np.ascontiguousarray(end, dtype=np.int64),
        split=np.ascontiguousarray(split),
        feature_names=tuple(manifest["feature_names"]),
        manifest=manifest,
    )


def summarize_simulated_endpoint_11d(
    posterior, observation_qv: np.ndarray, *, num_samples: int = 1000,
) -> dict[str, Any]:
    """Summarize one simulated endpoint with the registered 11D SBI posterior.

    ``observation_qv`` is the encoded full CC-CV ``(100, 2)`` curve. The
    posterior wrapper applies its registered physical-region rejection to the
    draws. The returned 11D coordinates are the arithmetic sample mean in the
    original SBI sampling coordinates; they remain a condition feature, not a
    parameter truth or a new physical initial state. The mean is not projected
    back into the prior region.

    The caller owns seeding PyTorch once for its whole worker process, matching
    the existing 11D closed-loop producer, and records an SBI failure against
    this feature while preserving the completed P2D result.
    """
    if (isinstance(num_samples, bool) or not isinstance(num_samples, (int, np.integer))
            or int(num_samples) < 1):
        raise ValueError("num_samples must be a positive integer")
    qv = np.asarray(observation_qv, dtype=np.float64)
    if qv.shape != (100, 2) or not np.isfinite(qv).all():
        raise ValueError("simulated endpoint Q-V must be a finite encoded (100, 2) array")
    if not callable(getattr(posterior, "sample_batched", None)):
        raise TypeError("posterior must provide the registered sample_batched interface")
    device = torch.device(getattr(posterior, "device", "cpu"))
    condition = torch.as_tensor(
        qv.reshape(1, 200), dtype=torch.float32, device=device
    )
    draws = posterior.sample_batched((int(num_samples),), condition)
    if isinstance(draws, torch.Tensor):
        draws = draws.detach().cpu().numpy()
    draws = np.asarray(draws, dtype=np.float64)
    if draws.shape != (int(num_samples), 1, 11) or not np.isfinite(draws).all():
        raise ValueError("11D SBI must return finite posterior draws with shape (samples, 1, 11)")
    endpoint_draws = draws[:, 0, :]
    return {
        "coordinates": endpoint_draws.mean(axis=0),
        "std": endpoint_draws.std(axis=0, ddof=0),
        "sample_count": int(num_samples),
        "coordinate_space": "registered_sbi_sampling_coordinates",
        "summary_statistic": "arithmetic_sample_mean",
        "std_convention": "population",
    }


def _read_config(config=None) -> tuple[dict[str, Any], dict[str, Any]]:
    if config is None:
        payload = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = dict(config)
    elif isinstance(config, (str, os.PathLike)):
        payload = json.loads(Path(config).read_text(encoding="utf-8"))
    else:
        raise ValueError("config must be a mapping or JSON path")
    block = payload.get("interval_model")
    if not isinstance(block, dict) or block.get("purpose") != "joule_mj1_7d_shared_interval_model":
        raise ValueError("config must contain the interval_model contract")
    recipe = block.get("network_recipe")
    training = block.get("training_hyperparameters")
    conditioning = block.get("conditioning_contract")
    if not isinstance(recipe, dict) or not isinstance(training, dict):
        raise ValueError("interval_model network_recipe and training_hyperparameters are required")
    if not isinstance(conditioning, dict):
        raise ValueError("interval_model conditioning_contract is required")
    expected_recipe = {
        "method": "SNPE_C", "model": "nsf", "parameter_count": 7,
        "z_score_theta": "independent", "z_score_x": "none",
        "hidden_features": 128, "num_transforms": 5, "num_bins": 10,
        "embedding_output_dim": 64, "embedding_num_layers": 2,
        "embedding_num_hiddens": 128,
    }
    if any(recipe.get(key) != value for key, value in expected_recipe.items()):
        raise ValueError("interval_model recipe differs from the registered SNPE-C/NSF settings")
    if (recipe.get("embedding_input_dim") != "manifest.feature_names"
            or recipe.get("x_preprocessing") != "development_mean_std"):
        raise ValueError("interval_model input width or x preprocessing differs from contract")
    if (block.get("parameter_coordinates") != "log10"
            or block.get("prior_contract") != "configs/joule_mj1_7d_prior.json"
            or conditioning.get("feature_names_source") != "manifest.feature_names"
            or conditioning.get("input_dimension") != "dynamic_from_manifest"
            or conditioning.get("training_split") != "development"
            or conditioning.get("validation_split") != "validation"
            or conditioning.get("test_split") != "test"
            or conditioning.get("group_key") != "cell_id"
            or conditioning.get("interval_cycles") != 100):
        raise ValueError("interval_model prior, coordinates, or split policy differs from contract")
    if block.get("x_noise_augmentation") is not False or block.get("working_error") is not None:
        raise ValueError("interval_model must not add noise augmentation or a working-error model")
    expected_training = {
        "epochs": 200, "batch_size": 32, "learning_rate": 0.001,
        "weight_decay": 0.0001, "clip_max_norm": 5.0,
        "early_stop_patience": 20, "restore_best_validation_epoch": True,
        "seed": 1106, "device": "cuda",
    }
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise ValueError("interval_model training settings differ from the registered 7D recipe")
    return payload, block


def _effective_network_recipe(block: Mapping, feature_count: int) -> dict[str, Any]:
    if feature_count < 1:
        raise ValueError("feature_count must be positive")
    return {
        "method": "SNPE_C",
        "model": "nsf",
        "parameter_count": THETA_DIMENSION,
        "z_score_theta": "independent",
        "z_score_x": "none",
        "hidden_features": 128,
        "num_transforms": 5,
        "num_bins": 10,
        "embedding": {
            "kind": "fc",
            "input_dim": int(feature_count),
            "output_dim": 64,
            "num_layers": 2,
            "num_hiddens": 128,
        },
        "x_preprocessing": "development_mean_std",
    }


def build_interval_network_builder(feature_count: int, *, config=None):
    """Build the registered SNPE-C/NSF estimator with a manifest-sized input."""
    _, block = _read_config(config)
    recipe = _effective_network_recipe(block, feature_count)
    spec = {
        "model": recipe["model"],
        "z_score_theta": recipe["z_score_theta"],
        "z_score_x": recipe["z_score_x"],
        "hidden_features": recipe["hidden_features"],
        "num_transforms": recipe["num_transforms"],
        "num_bins": recipe["num_bins"],
        "embedding": recipe["embedding"],
    }
    from calibration.sbi_0p1c_posterior import build_network_builder

    builder = build_network_builder(spec)

    def checked_builder(theta, x):
        if getattr(theta, "ndim", None) != 2 or theta.shape[-1] != THETA_DIMENSION:
            raise ValueError("theta must have shape (N, 7) in log10 coordinates")
        if getattr(x, "ndim", None) != 2 or x.shape[-1] != feature_count:
            raise ValueError(f"standardized x must have shape (N, {feature_count})")
        if theta.shape[0] != x.shape[0]:
            raise ValueError("theta and x must have the same number of rows")
        return builder(theta, x)

    return checked_builder


def _conditional_nll(network, theta, x, *, device: torch.device, batch_size: int) -> float:
    network.eval()
    total = 0.0
    rows = 0
    with torch.no_grad():
        for start in range(0, len(theta), batch_size):
            stop = min(start + batch_size, len(theta))
            t = torch.as_tensor(theta[start:stop], dtype=torch.float32, device=device)
            condition = torch.as_tensor(x[start:stop], dtype=torch.float32, device=device)
            values = network.log_prob(t, condition)
            if int(values.numel()) != stop - start:
                raise ValueError("network.log_prob must return one value per row")
            total -= float(values.sum().item())
            rows += stop - start
    if rows == 0 or not np.isfinite(total):
        raise ValueError("conditional NLL is empty or nonfinite")
    return total / rows


def _training_loader(theta, x, batch_size: int, seed: int):
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.sampler import SubsetRandomSampler

    count = int(theta.shape[0])
    dataset = TensorDataset(
        torch.as_tensor(theta, dtype=torch.float32),
        torch.as_tensor(x, dtype=torch.float32),
        torch.ones(count, 1, dtype=torch.bool),
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = SubsetRandomSampler(list(range(count)), generator=generator)
    return DataLoader(dataset, batch_size=min(batch_size, count), drop_last=False, sampler=sampler)


def _fit_network(train_theta, train_x, validation_theta, validation_x, *, block, on_epoch=None):
    from sbi.inference import NPE_C
    from sbi.inference.trainers._contracts import LossArgsNPE

    training = block["training_hyperparameters"]
    device = torch.device(training["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("interval_model requests CUDA, but CUDA is unavailable")
    seed = int(training["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    prior_generator = torch.Generator(device=device)
    prior_generator.manual_seed(seed)
    from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior

    prior = JouleMj1SevenDPrior(generator=prior_generator)
    builder = build_interval_network_builder(train_x.shape[1])
    inference = NPE_C(
        prior=prior,
        density_estimator=builder,
        device=device,
        logging_level="WARNING",
        tracker=_noop_tracker(),
        show_progress_bars=False,
    )
    construction_theta = torch.as_tensor(train_theta, dtype=torch.float32)
    construction_x = torch.as_tensor(train_x, dtype=torch.float32)
    inference._neural_net = builder(construction_theta, construction_x).to(device)
    inference.optimizer = torch.optim.Adam(
        inference._neural_net.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    loader = _training_loader(
        train_theta, train_x, int(training["batch_size"]), seed
    )
    inference._round = 0
    loss_args = LossArgsNPE(
        proposal=inference._prior,
        calibration_kernel=lambda x: torch.ones(len(x), device=device),
        force_first_round_loss=False,
    )
    best_state = None
    best_validation_nll = float("inf")
    best_epoch = 0
    stale_epochs = 0
    records: list[dict[str, Any]] = []
    batch_size = min(int(training["batch_size"]), len(train_theta))
    for epoch in range(1, int(training["epochs"]) + 1):
        started = time.monotonic()
        inference._neural_net.train()
        inference._train_epoch(loader, float(training["clip_max_norm"]), loss_args)
        train_nll = _conditional_nll(
            inference._neural_net, train_theta, train_x, device=device, batch_size=batch_size
        )
        validation_nll = _conditional_nll(
            inference._neural_net,
            validation_theta,
            validation_x,
            device=device,
            batch_size=batch_size,
        )
        improved = validation_nll < best_validation_nll
        if improved:
            best_validation_nll = validation_nll
            best_epoch = epoch
            best_state = deepcopy(inference._neural_net.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch,
            "train_nll": train_nll,
            "validation_nll": validation_nll,
            "selected_for_weights": improved,
            "elapsed_seconds": time.monotonic() - started,
        }
        records.append(record)
        if on_epoch is not None:
            on_epoch(dict(record))
        if stale_epochs >= int(training["early_stop_patience"]):
            break
    if best_state is None:
        raise RuntimeError("training did not produce finite validation weights")
    inference._neural_net.load_state_dict(best_state)
    inference._neural_net.eval()
    for record in records:
        record["selected_for_weights"] = record["epoch"] == best_epoch
    return inference._neural_net, records, best_epoch, construction_theta.numpy(), construction_x.numpy()


def _noop_tracker():
    class NoopTracker:
        def log_metric(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    return NoopTracker()


def _write_json(path: Path, payload: Mapping) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_interval_model_artifact(output_dir, *, estimator, scaler: IntervalFeatureScaler,
                                 construction_theta, construction_x, metadata) -> None:
    """Save one trained estimator with its dynamic feature axis and scaler."""
    output_dir = Path(output_dir)
    if tuple(metadata.get("feature_names", ())) != scaler.feature_names:
        raise ValueError("artifact metadata feature names differ from the fitted scaler")
    if metadata.get("feature_count") != len(scaler.feature_names):
        raise ValueError("artifact metadata feature count differs from the fitted scaler")
    theta = np.asarray(construction_theta)
    x = np.asarray(construction_x)
    if (theta.ndim != 2 or theta.shape[1] != THETA_DIMENSION
            or x.shape != (theta.shape[0], len(scaler.feature_names)) or theta.shape[0] < 2):
        raise ValueError("construction rows must contain at least two matching theta/x rows")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite interval model artifact: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging_", dir=output_dir.parent))
    try:
        np.savez_compressed(
            stage / "x_scaler.npz",
            mean=scaler.mean,
            scale=scaler.scale,
            feature_names=np.asarray(scaler.feature_names, dtype="U"),
        )
        np.save(stage / "construction_theta.npy", np.asarray(theta, dtype=np.float32)[:2])
        np.save(stage / "construction_x.npy", np.asarray(x, dtype=np.float32)[:2])
        torch.save(estimator.state_dict(), stage / "estimator_state.pt")
        _write_json(stage / "artifact.json", metadata)
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite interval model artifact: {output_dir}")
        stage.rename(output_dir)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def train_interval_model(
    dataset_path, output_dir, *, config=None, manifest_path=None,
    on_epoch=None, epochs: int | None = None,
) -> dict[str, Any]:
    """Train one shared SNPE-C/NSF model on simulated development rows."""
    _, block = _read_config(config)
    if epochs is not None:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer or None")
        block = deepcopy(block)
        block["training_hyperparameters"]["epochs"] = epochs
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite interval model artifact: {output_dir}")
    dataset = load_interval_dataset(dataset_path, manifest_path=manifest_path)
    development_rows = dataset.rows_for("development")
    validation_rows = dataset.rows_for("validation")
    test_rows = dataset.rows_for("test")
    scaler = IntervalFeatureScaler.fit(dataset.x[development_rows], dataset.feature_names)
    x_all = scaler.transform(dataset.x)
    train_theta = np.ascontiguousarray(dataset.theta_log10[development_rows], dtype=np.float32)
    train_x = np.ascontiguousarray(x_all[development_rows], dtype=np.float32)
    validation_theta = np.ascontiguousarray(dataset.theta_log10[validation_rows], dtype=np.float32)
    validation_x = np.ascontiguousarray(x_all[validation_rows], dtype=np.float32)
    estimator, records, best_epoch, construction_theta, construction_x = _fit_network(
        train_theta,
        train_x,
        validation_theta,
        validation_x,
        block=block,
        on_epoch=on_epoch,
    )
    device = torch.device(block["training_hyperparameters"]["device"])
    test_nll = _conditional_nll(
        estimator,
        dataset.theta_log10[test_rows].astype(np.float32),
        x_all[test_rows],
        device=device,
        batch_size=int(block["training_hyperparameters"]["batch_size"]),
    )
    effective_recipe = _effective_network_recipe(block, len(dataset.feature_names))
    metadata = {
        "schema_version": ARTIFACT_VERSION,
        "artifact_type": "joule_mj1_7d_shared_interval_posterior",
        "status": "trained",
        "parameter_coordinates": "log10",
        "parameter_count": THETA_DIMENSION,
        "feature_names": list(dataset.feature_names),
        "feature_count": len(dataset.feature_names),
        "network_recipe": effective_recipe,
        "training_hyperparameters": dict(block["training_hyperparameters"]),
        "preprocessing": {
            "kind": "development_mean_std",
            "fit_split": "development",
            "population_standard_deviation": True,
            "zero_variance_scale": 1.0,
        },
        "dataset": {
            "path_name": Path(dataset_path).name,
            "rows": int(len(dataset.theta_log10)),
            "rows_by_split": {name: int(dataset.rows_for(name).size) for name in SPLIT_NAMES},
            "cells_by_split": {
                name: int(np.unique(dataset.cell_id[dataset.split == name]).size)
                for name in SPLIT_NAMES
            },
            "manifest": dict(dataset.manifest),
        },
        "training": {
            "method": "SNPE_C_round0_conditional_nll",
            "loss": "-log q(theta_log10 | x_interval)",
            "best_epoch": int(best_epoch),
            "epochs_completed": len(records),
            "best_validation_nll": float(min(item["validation_nll"] for item in records)),
            "test_nll": float(test_nll),
            "epoch_records": records,
            "x_noise_augmentation": False,
            "working_error_model": False,
        },
        "parameter_truth_available": False,
        "real_data_training": False,
        "posterior_sampling_performed": False,
        "scientific_acceptance": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_interval_model_artifact(
        output_dir,
        estimator=estimator,
        scaler=scaler,
        construction_theta=construction_theta,
        construction_x=construction_x,
        metadata=metadata,
    )
    return metadata


class IntervalPosterior:
    """Posterior adapter that standardizes raw interval features before each call."""

    def __init__(self, posterior, scaler: IntervalFeatureScaler, *, device="cpu",
                 max_standardized: float = 8.0) -> None:
        if not callable(getattr(posterior, "sample", None)) or not callable(
            getattr(posterior, "log_prob", None)
        ):
            raise TypeError("posterior must provide sample and log_prob methods")
        if not math.isfinite(float(max_standardized)) or float(max_standardized) <= 0:
            raise ValueError("max_standardized must be a positive finite number")
        self.posterior = posterior
        self.scaler = scaler
        self.device = torch.device(device)
        self.max_standardized = float(max_standardized)

    def _condition(self, raw_x) -> torch.Tensor:
        values = np.asarray(raw_x)
        if values.ndim == 1:
            values = values[None, :]
        standardized = self.scaler.transform(values)
        # The shared model was trained on simulated endpoints.  Observed
        # endpoints can leave the training support, especially for nearly
        # constant Q-V features; clip the standardized query only to keep the
        # NSF spline numerically defined, not as a scientific acceptance step.
        standardized = np.clip(standardized, -self.max_standardized, self.max_standardized)
        if standardized.shape[0] != 1:
            raise ValueError("one interval feature vector is required per posterior call")
        return torch.as_tensor(standardized, dtype=torch.float32, device=self.device)

    def sample(self, raw_x, *, num_samples: int) -> np.ndarray:
        if isinstance(num_samples, bool) or int(num_samples) < 1:
            raise ValueError("num_samples must be a positive integer")
        condition = self._condition(raw_x)
        result = self.posterior.sample(torch.Size((int(num_samples),)), x=condition)
        samples = np.asarray(result.detach().cpu() if isinstance(result, torch.Tensor) else result)
        if samples.shape != (int(num_samples), THETA_DIMENSION) or not np.isfinite(samples).all():
            raise ValueError("posterior must return finite samples with shape (samples, 7)")
        return np.asarray(samples, dtype=np.float64)

    def log_prob(self, theta_log10, raw_x) -> np.ndarray:
        theta = np.asarray(theta_log10, dtype=np.float32)
        if theta.ndim == 1:
            theta = theta[None, :]
        if theta.ndim != 2 or theta.shape[1] != THETA_DIMENSION or not np.isfinite(theta).all():
            raise ValueError("theta_log10 must be finite with shape (7,) or (N, 7)")
        condition = self._condition(raw_x)
        values = self.posterior.log_prob(
            torch.as_tensor(theta, dtype=torch.float32, device=self.device), x=condition
        )
        values = np.asarray(values.detach().cpu() if isinstance(values, torch.Tensor) else values)
        if values.shape != (theta.shape[0],) or not np.isfinite(values).all():
            raise ValueError("posterior log_prob must return one finite value per theta row")
        return np.asarray(values, dtype=np.float64)


def predict_interval_posterior(posterior: IntervalPosterior, x, *, num_samples: int) -> dict[str, Any]:
    """Return posterior draws and a clearly labeled draw mean for each input row."""
    values = np.asarray(x)
    if values.ndim == 1:
        values = values[None, :]
    values = _finite_matrix(values, "query x")
    if values.shape[1] != len(posterior.scaler.feature_names):
        raise ValueError("query x width differs from the model feature axis")
    draws = np.stack([posterior.sample(row, num_samples=num_samples) for row in values])
    return {
        "samples": draws,
        "posterior_mean": draws.mean(axis=1),
        "posterior_mean_role": "diagnostic_summary_only",
        "parameter_coordinates": "log10",
    }


def load_interval_posterior(artifact_dir, *, device="cpu", prior_generator=None,
                            max_standardized: float = 8.0) -> IntervalPosterior:
    """Rebuild an NSF from tensor weights and the saved dynamic feature axis."""
    root = Path(artifact_dir)
    metadata = json.loads((root / "artifact.json").read_text(encoding="utf-8"))
    if (metadata.get("schema_version") != ARTIFACT_VERSION
            or metadata.get("artifact_type") != "joule_mj1_7d_shared_interval_posterior"
            or metadata.get("status") != "trained"):
        raise ValueError("unsupported or untrained interval model artifact")
    missing = [name for name in ARTIFACT_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"interval model artifact is missing files: {missing}")
    requested_device = torch.device(device)
    with np.load(root / "x_scaler.npz", allow_pickle=False) as archive:
        names = tuple(str(value) for value in archive["feature_names"].tolist())
        scaler = IntervalFeatureScaler(names, archive["mean"], archive["scale"])
    if names != tuple(metadata.get("feature_names", [])):
        raise ValueError("artifact feature names differ between metadata and scaler")
    if len(names) != metadata.get("feature_count"):
        raise ValueError("artifact feature count differs from its feature names")
    theta = np.load(root / "construction_theta.npy", allow_pickle=False)
    x = np.load(root / "construction_x.npy", allow_pickle=False)
    if theta.ndim != 2 or theta.shape[1] != 7 or x.shape != (theta.shape[0], len(names)):
        raise ValueError("artifact construction arrays have incompatible shapes")
    block = {
        "purpose": "joule_mj1_7d_shared_interval_model",
        "network_recipe": {
            "method": "SNPE_C", "model": "nsf", "parameter_count": 7,
            "z_score_theta": "independent", "z_score_x": "none",
            "hidden_features": 128, "num_transforms": 5, "num_bins": 10,
            "embedding_output_dim": 64, "embedding_num_layers": 2,
            "embedding_num_hiddens": 128,
            "embedding_input_dim": "manifest.feature_names",
            "x_preprocessing": "development_mean_std",
        },
        "training_hyperparameters": {
            "epochs": 200, "batch_size": 32, "learning_rate": 0.001,
            "weight_decay": 0.0001, "clip_max_norm": 5.0,
            "early_stop_patience": 20, "restore_best_validation_epoch": True,
            "seed": 1106, "device": "cuda",
        },
        "parameter_coordinates": "log10",
        "prior_contract": "configs/joule_mj1_7d_prior.json",
        "conditioning_contract": {
            "feature_names_source": "manifest.feature_names",
            "input_dimension": "dynamic_from_manifest",
            "training_split": "development", "validation_split": "validation",
            "test_split": "test", "group_key": "cell_id", "interval_cycles": 100,
        },
        "x_noise_augmentation": False, "working_error": None,
    }
    builder = build_interval_network_builder(len(names), config={"interval_model": block})
    estimator = builder(
        torch.as_tensor(theta, dtype=torch.float32),
        torch.as_tensor(x, dtype=torch.float32),
    ).to(requested_device)
    state = torch.load(root / "estimator_state.pt", map_location=requested_device, weights_only=True)
    estimator.load_state_dict(state, strict=True)
    estimator.eval()
    if prior_generator is None:
        prior_generator = torch.Generator(device=requested_device)
        prior_generator.manual_seed(int(metadata["training_hyperparameters"]["seed"]))
    if (not isinstance(prior_generator, torch.Generator)
            or torch.device(prior_generator.device) != requested_device):
        raise ValueError("prior_generator must be a torch.Generator on the requested device")
    from sbi.inference.posteriors.direct_posterior import DirectPosterior
    from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior

    prior = JouleMj1SevenDPrior(generator=prior_generator)
    posterior = DirectPosterior(posterior_estimator=estimator, prior=prior)
    return IntervalPosterior(posterior, scaler, device=requested_device)
