"""7D conditional working-error, frozen-data and gated trainer interfaces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
from pathlib import Path

from project_paths import resolve_config_path
import tempfile
import time
import traceback
from types import MappingProxyType
from typing import Any

import numpy as np

from calibration.joule_mj1_7d_training_release import (
    enforce_training_release_precheck,
    evaluate_training_release,
    release_record_from_payload,
    run_release_epoch_loop,
    scheduled_network_recipe,
)


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/joule_mj1_7d_posterior.json"
_ROOT = _CONFIG_PATH.parents[1]
_SCENARIOS = ("low", "base", "high")
_FROZEN_FILES = (
    "README.md",
    "candidate_ids.npy",
    "theta_log10.npy",
    "predicted_difference_488.npy",
    "masks.npy",
    "train_candidate_ids.npy",
    "validation_candidate_ids.npy",
    "candidate_records.json",
)
_EXPECTED_BLOCKS = (
    ("m_capacity", 399),
    ("rpt_capacity", 4),
    ("pulse_r_0p5c", 51),
    ("pulse_r_0p1c", 34),
)
_EXPECTED_SCENARIOS = {"low": 0.5, "base": 1.0, "high": 2.0}


@dataclass(frozen=True)
class WorkingErrorModel:
    """A frozen covariance/factor pair for one registered working-error case."""

    scenario: str
    amplitude_multiplier: float
    mean: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    block_slices: Mapping[str, slice]
    block_units: Mapping[str, str]
    distribution: str = "gaussian"
    interpretation: str = "direct conditional working discrepancy; not calibrated sensor noise"
    cross_block_independence_assumed: bool = True
    jitter: float = 0.0
    working_model_defined: bool = True
    measurement_error_calibrated: bool = False
    uncertainty_propagated: bool = False
    likelihood_defined: bool = False
    source_matched: bool = False
    parameter_truth_available: bool = False
    verdict_emitted: bool = False
    dataset_ready_for_training: bool = False
    network_implemented: bool = False
    trainer_implemented: bool = False
    training_authorized: bool = False
    posterior_execution_authorized: bool = False

    def __post_init__(self) -> None:
        covariance = np.array(self.covariance, dtype=np.float64, copy=True)
        cholesky = np.array(self.cholesky, dtype=np.float64, copy=True)
        mean = np.array(self.mean, dtype=np.float64, copy=True)
        if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
                or cholesky.shape != covariance.shape or mean.shape != (covariance.shape[0],)):
            raise ValueError("working-error arrays have inconsistent dimensions")
        if not all(np.isfinite(value).all() for value in (covariance, cholesky, mean)):
            raise ValueError("working-error arrays must be finite")
        for value in (covariance, cholesky, mean):
            value.setflags(write=False)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "cholesky", cholesky)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "block_slices", MappingProxyType(dict(self.block_slices)))
        object.__setattr__(self, "block_units", MappingProxyType(dict(self.block_units)))

    @property
    def dimension(self) -> int:
        return int(self.mean.size)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one working-error vector using a caller-owned Generator."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be an explicit numpy.random.Generator")
        result = self.mean + self.cholesky @ rng.standard_normal(self.dimension)
        if not np.isfinite(result).all():
            raise FloatingPointError("working-error draw is nonfinite")
        return result


def _read_config(config: Mapping | None) -> Mapping:
    if config is None:
        payload = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = config
    else:
        raise ValueError("config must be a mapping")
    if not isinstance(payload, Mapping):
        raise ValueError("training config must be a mapping")
    if (payload.get("purpose") != "joule_mj1_7d_conditional_training"
            or payload.get("development_stage") not in {
                "working_error_components_only", "network_interfaces_only",
                "dataset_and_trainer_interfaces",
            }
            or payload.get("method_approved") is not True):
        raise ValueError("training config does not authorize the registered working-error component")
    if payload.get("representation") != "difference_488" or payload.get("dimension") != 488:
        raise ValueError("working-error input must be the registered difference_488 representation")
    if payload.get("measurement_error_calibrated") is not False or payload.get("source_matched") is not False:
        raise ValueError("working error must remain uncalibrated and source-unmatched")
    error = payload.get("working_error")
    if not isinstance(error, Mapping):
        raise ValueError("working_error config must be a mapping")
    if (error.get("distribution") != "gaussian" or error.get("mean") != 0.0
            or error.get("cross_block_independence_assumed") is not True
            or error.get("kernel") != "amplitude_squared_times_exponential_l1_distance"
            or error.get("covariance_construction") != "block_diag(D_i @ K_i @ D_i.T)"):
        raise ValueError("working_error definition differs from the registered Gaussian block model")
    if (error.get("jitter") != 0.0 or error.get("fit_scales_from_real_residuals") is not False
            or error.get("select_best_scenario_by_real_residual") is not False
            or error.get("rpt100_capacity_is_independent_target") is not False):
        raise ValueError("working_error must not jitter, fit/select on real residuals, or retarget RPT100")
    scenarios = error.get("scenarios")
    if not isinstance(scenarios, Mapping) or {
        name: scenarios.get(name, {}).get("amplitude_multiplier")
        for name in _EXPECTED_SCENARIOS
    } != _EXPECTED_SCENARIOS:
        raise ValueError("working_error scenarios must be low/base/high at multipliers 0.5/1/2")
    blocks = error.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != len(_EXPECTED_BLOCKS):
        raise ValueError("working_error must contain the four registered blocks")
    if tuple((b.get("name"), b.get("dimension")) for b in blocks) != _EXPECTED_BLOCKS:
        raise ValueError("working_error block order or dimensions differ from the registered 488D axis")
    if sum(int(b["dimension"]) for b in blocks) != 488:
        raise ValueError("working_error blocks do not sum to 488 dimensions")
    if payload.get("new_dfn_or_ic_or_integration_authorized") is not False:
        raise ValueError("working-error preparation must not authorize new numerical solves")
    return payload


def _cycle_axis(block: Mapping) -> np.ndarray:
    if "source_cycles" in block:
        cycles = np.asarray(block["source_cycles"], dtype=np.float64)
    else:
        low, high = block["source_cycle_range_inclusive"]
        cycles = np.arange(int(low), int(high) + 1, dtype=np.float64)
    if (cycles.ndim != 1 or not cycles.size or not np.isfinite(cycles).all()
            or np.any(np.diff(cycles) <= 0)):
        raise ValueError(f"{block['name']} source cycles must be strictly increasing")
    return cycles


def _target_cycles(block: Mapping) -> np.ndarray:
    if "target_cycles" in block:
        targets = np.asarray(block["target_cycles"], dtype=np.float64)
    else:
        low, high = block["target_cycle_range_inclusive"]
        targets = np.arange(int(low), int(high) + 1, dtype=np.float64)
    if targets.ndim != 1 or not targets.size or not np.isfinite(targets).all():
        raise ValueError(f"{block['name']} target cycles are invalid")
    return targets


def _soc_axis(block: Mapping) -> np.ndarray | None:
    if "nominal_soc_range_percentage_points" not in block:
        return None
    low, high = map(float, block["nominal_soc_range_percentage_points"])
    step = float(block["nominal_soc_step_percentage_points"])
    if not np.isfinite([low, high, step]).all() or step <= 0 or high < low:
        raise ValueError(f"{block['name']} nominal SOC axis is invalid")
    intervals = (high - low) / step
    if not np.isclose(intervals, round(intervals), rtol=0, atol=1e-12):
        raise ValueError(f"{block['name']} nominal SOC range is not divisible by its step")
    return low + step * np.arange(int(round(intervals)) + 1, dtype=np.float64)


def _difference_operator(
    raw_size: int, target_indices: np.ndarray, reference_indices: np.ndarray,
) -> np.ndarray:
    targets = np.asarray(target_indices, dtype=np.int64)
    references = np.asarray(reference_indices, dtype=np.int64)
    if targets.ndim != 1 or references.shape != targets.shape or not targets.size:
        raise ValueError("difference targets and references must be equal-length vectors")
    if (np.any(targets < 0) or np.any(references < 0)
            or np.any(targets >= raw_size) or np.any(references >= raw_size)
            or np.any(targets == references)):
        raise ValueError("difference operator indices are outside the raw axis")
    matrix = np.zeros((targets.size, raw_size), dtype=np.float64)
    rows = np.arange(targets.size)
    matrix[rows, targets] = 1.0
    matrix[rows, references] -= 1.0
    return matrix


def _exponential_l1_kernel(points: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    if (points.ndim != 2 or lengths.shape != (points.shape[1],)
            or not np.isfinite(points).all() or not np.isfinite(lengths).all()
            or np.any(lengths <= 0)):
        raise ValueError("kernel coordinates/length scales are invalid")
    distances = np.abs(points[:, None, :] - points[None, :, :]) / lengths
    return np.exp(-np.sum(distances, axis=2))


def _block_geometry(block: Mapping) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cycles = _cycle_axis(block)
    targets = _target_cycles(block)
    reference = float(block["reference_cycle"])
    positions = {float(cycle): i for i, cycle in enumerate(cycles)}
    if reference not in positions or any(float(cycle) not in positions for cycle in targets):
        raise ValueError(f"{block['name']} target/reference cycle is outside its source axis")

    soc = _soc_axis(block)
    cycle_length = float(block["cycle_length"])
    if not np.isfinite(cycle_length) or cycle_length <= 0:
        raise ValueError(f"{block['name']} cycle length must be positive")
    if soc is None:
        raw_points = cycles[:, None]
        target_indices = np.asarray([positions[cycle] for cycle in targets], dtype=np.int64)
        reference_indices = np.full(targets.size, positions[reference], dtype=np.int64)
        lengths = np.asarray([cycle_length], dtype=np.float64)
    else:
        raw_points = np.asarray([(cycle, point) for cycle in cycles for point in soc], dtype=np.float64)
        point_count = soc.size
        point_positions = {
            (float(cycle), float(point)): i * point_count + j
            for i, cycle in enumerate(cycles) for j, point in enumerate(soc)
        }
        target_indices = np.asarray([
            point_positions[(float(cycle), float(point))]
            for cycle in targets for point in soc
        ], dtype=np.int64)
        reference_indices = np.asarray([
            point_positions[(reference, float(point))]
            for _cycle in targets for point in soc
        ], dtype=np.int64)
        lengths = np.asarray([
            cycle_length, float(block["soc_length_percentage_points"]),
        ], dtype=np.float64)
    operator = _difference_operator(raw_points.shape[0], target_indices, reference_indices)
    if operator.shape[0] != int(block["dimension"]):
        raise ValueError(f"{block['name']} coordinate axes do not match its registered dimension")
    return raw_points, lengths, operator


def build_working_error_model(
    scenario: str = "base",
    *,
    config: Mapping | None = None,
) -> WorkingErrorModel:
    """Build one of the registered 488D Gaussian working-discrepancy scenarios.

    This prepares a direct conditional working model given D0; it does not
    calibrate sensor noise, define a likelihood or implement a trainer/network.
    """
    payload = _read_config(config)
    error = payload["working_error"]
    if not isinstance(scenario, str) or scenario not in _EXPECTED_SCENARIOS:
        raise ValueError("scenario must be one of low, base, or high")
    multiplier = float(error["scenarios"][scenario]["amplitude_multiplier"])
    total_dimension = int(payload["dimension"])
    covariance = np.zeros((total_dimension, total_dimension), dtype=np.float64)
    block_slices: dict[str, slice] = {}
    block_units: dict[str, str] = {}
    start = 0
    for block in error["blocks"]:
        points, lengths, difference = _block_geometry(block)
        raw_kernel = _exponential_l1_kernel(points, lengths)
        amplitude = float(block["base_amplitude"]) * multiplier
        if not np.isfinite(amplitude) or amplitude <= 0:
            raise ValueError(f"{block['name']} amplitude must be positive")
        block_covariance = (amplitude**2) * (difference @ raw_kernel @ difference.T)
        block_covariance = 0.5 * (block_covariance + block_covariance.T)
        stop = start + int(block["dimension"])
        if stop > total_dimension:
            raise ValueError("working-error block dimensions exceed the registered output size")
        covariance[start:stop, start:stop] = block_covariance
        block_slices[block["name"]] = slice(start, stop)
        block_units[block["name"]] = str(block["unit"])
        start = stop
    if start != total_dimension:
        raise ValueError("working-error blocks do not fill the registered output size")

    # Deliberately no jitter, eigenvalue clipping or fallback; preserve failures.
    cholesky = np.linalg.cholesky(covariance)
    mean = np.full(total_dimension, float(error["mean"]), dtype=np.float64)
    training = payload.get("training_execution", {})
    return WorkingErrorModel(
        scenario=scenario,
        amplitude_multiplier=multiplier,
        mean=mean,
        covariance=covariance,
        cholesky=cholesky,
        block_slices=block_slices,
        block_units=block_units,
        distribution=str(error["distribution"]),
        interpretation=str(error["interpretation"]),
        cross_block_independence_assumed=bool(error["cross_block_independence_assumed"]),
        jitter=float(error["jitter"]),
        working_model_defined=True,
        measurement_error_calibrated=payload.get("measurement_error_calibrated") is True,
        uncertainty_propagated=False,
        likelihood_defined=False,
        source_matched=payload.get("source_matched") is True,
        dataset_ready_for_training=payload.get("dataset_ready_for_training") is True,
        network_implemented=payload.get("network_recipe", {}).get("implemented") is True,
        trainer_implemented=payload.get("trainer_method", {}).get("implemented") is True,
        training_authorized=training.get("approved") is True,
        posterior_execution_authorized=payload.get("posterior_execution_authorized") is True,
    )


def whiten_difference_observation(values, *, base_cholesky=None) -> np.ndarray:
    """Whiten one 488D difference vector or a batch with the shared base factor.

    ``values`` are converted to float64 for the solve and returned as float32 for
    the network. Pass the base-scenario Cholesky explicitly when whitening more
    than one array; the same factor is used for low/base/high discrepancy cases.
    Missing and nonfinite entries cannot be whitened without changing the model.
    """
    if np.ma.isMaskedArray(values) and np.ma.getmaskarray(values).any():
        raise ValueError("difference observations with masked values cannot be whitened")
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError("difference observations must be real-valued")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim not in (1, 2) or array.shape[-1] != 488:
        raise ValueError("difference observations must have shape (488,) or (N, 488)")
    if not np.isfinite(array).all():
        raise ValueError("difference observations must be finite and complete")

    if base_cholesky is None:
        base_cholesky = build_working_error_model("base").cholesky
    factor = np.asarray(base_cholesky, dtype=np.float64)
    if (factor.shape != (488, 488) or not np.isfinite(factor).all()
            or np.any(np.triu(factor, k=1) != 0.0)
            or np.any(np.diag(factor) <= 0.0)):
        raise ValueError("base_cholesky must be a finite lower-triangular 488x488 factor")

    from scipy.linalg import solve_triangular

    if array.ndim == 1:
        whitened = solve_triangular(factor, array, lower=True, check_finite=False)
    else:
        whitened = solve_triangular(factor, array.T, lower=True, check_finite=False).T
    if not np.isfinite(whitened).all():
        raise FloatingPointError("whitened difference observation is nonfinite")
    return whitened.astype(np.float32)


def _network_interface_mismatch(recipe: Mapping, widths: tuple[int, int, int]) -> bool:
    embedding = recipe.get("embedding")
    preprocessing = recipe.get("preprocessing")
    expected_embedding = {
        "kind": "fc", "input_dim": 488, "output_dim": 64,
        "num_layers": 2, "num_hiddens": widths[2],
    }
    return (
        recipe.get("method") != "SNPE_C"
        or recipe.get("model") != "nsf"
        or recipe.get("parameter_count") != 7
        or recipe.get("z_score_theta") != "independent"
        or recipe.get("z_score_x") != "none"
        or recipe.get("hidden_features") != widths[0]
        or recipe.get("num_transforms") != widths[1]
        or recipe.get("num_bins") != 10
        or not isinstance(embedding, Mapping)
        or dict(embedding) != expected_embedding
        or not isinstance(preprocessing, Mapping)
        or dict(preprocessing) != {
            "kind": "base_cholesky_whitening", "factor_scenario": "base",
            "factor_dtype": "float64", "network_input_dtype": "float32",
            "shared_across_scenarios": True, "fit_to_real_residuals": False,
        }
    )


def _builder_from_recipe(recipe: Mapping):
    from calibration.sbi_0p1c_posterior import build_network_builder as build_shared_builder

    embedding = recipe["embedding"]
    spec = {
        "model": recipe["model"],
        "z_score_theta": recipe["z_score_theta"],
        "z_score_x": recipe["z_score_x"],
        "hidden_features": recipe["hidden_features"],
        "num_transforms": recipe["num_transforms"],
        "num_bins": recipe["num_bins"],
        "embedding": dict(embedding),
    }
    sbi_builder = build_shared_builder(spec)

    def checked_builder(theta, x):
        theta_shape = getattr(theta, "shape", ())
        x_shape = getattr(x, "shape", ())
        if len(theta_shape) != 2 or theta_shape[1] != 7:
            raise ValueError("network theta input must have shape (N, 7)")
        if len(x_shape) != 2 or x_shape[1] != 488:
            raise ValueError("network x input must be whitened with shape (N, 488)")
        if theta_shape[0] != x_shape[0]:
            raise ValueError("network theta and x inputs must have the same batch size")
        return sbi_builder(theta, x)

    return checked_builder


def build_network_builder(config: Mapping | None = None):
    """Return the registered SNPE-C/NSF builder for whitened difference vectors.

    The caller must whiten ``x`` with the shared base factor before invoking the
    returned builder. The sbi builder infers the seven-dimensional parameter
    event from ``theta``; this wrapper rejects any other theta or x axis first.
    The registered widths stay 128/5. A smaller release schedule uses
    ``build_trained_network_builder`` and does not change this entry.
    """
    payload = _read_config(config)
    recipe = payload.get("network_recipe")
    if not isinstance(recipe, Mapping) or recipe.get("approved") is not True:
        raise ValueError("network recipe is not approved")
    if _network_interface_mismatch(recipe, (128, 5, 128)):
        raise ValueError("network recipe differs from the registered whitened 7D NSF interface")
    return _builder_from_recipe(recipe)


def _train_candidate_ids(value) -> list[int] | None:
    """Return a distinct candidate-id list, or None when the field is absent."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("use_capacity_schedule requires the distinct training-candidate count")
    if any(type(item) is not int or item < 0 for item in value) or len(set(value)) != len(value):
        raise ValueError("use_capacity_schedule requires distinct non-negative training-candidate ids")
    return list(value)


def _recorded_capacity_train_ids(payload: Mapping, trainer_metadata: Mapping | None) -> list[int] | None:
    """Read the candidate ids that select a capacity-scheduled width.

    The hashed training config is the primary record. Trainer metadata is the
    same list written by ``train_posterior``. When both are present they must
    name the same ids; the schedule uses that count and does not invent one.
    """
    policy = payload.get("dataset_policy")
    config_ids = _train_candidate_ids(
        policy.get("train_candidate_ids") if isinstance(policy, Mapping) else None
    )
    meta_ids = _train_candidate_ids(
        trainer_metadata.get("train_candidate_ids") if isinstance(trainer_metadata, Mapping) else None
    )
    if config_ids is not None and meta_ids is not None and config_ids != meta_ids:
        raise ValueError(
            "capacity-schedule training-candidate ids differ between the saved "
            "training config and trainer metadata"
        )
    return config_ids if config_ids is not None else meta_ids


def resolve_trained_network_recipe(
    config: Mapping | None = None,
    *,
    n_train_candidates: int | None = None,
    trainer_metadata: Mapping | None = None,
) -> dict:
    """Return the effective recipe ``train_posterior`` fitted.

    The registered 128/5/128 recipe is returned unchanged unless
    ``training_hyperparameters.use_capacity_schedule`` is true. In that case the
    distinct training-candidate count comes from ``n_train_candidates`` or, when
    omitted, from the saved training config / trainer metadata, and the width is
    the registered capacity-scheduled recipe. An explicit non-integer count is
    rejected instead of being replaced by the recorded count.
    """
    payload = _read_config(config)
    hyper = payload.get("training_hyperparameters")
    recipe = payload.get("network_recipe")
    if not isinstance(recipe, Mapping):
        raise ValueError("training payload is missing the network recipe")
    if not isinstance(hyper, Mapping) or hyper.get("use_capacity_schedule") is not True:
        return dict(recipe)
    recorded_ids = _recorded_capacity_train_ids(payload, trainer_metadata)
    if n_train_candidates is None:
        if recorded_ids is None:
            raise ValueError("use_capacity_schedule requires the distinct training-candidate count")
        n_train_candidates = len(recorded_ids)
    elif isinstance(n_train_candidates, bool) or not isinstance(n_train_candidates, int):
        raise TypeError("n_train_candidates must be an integer or None")
    elif n_train_candidates < 1:
        raise ValueError("use_capacity_schedule requires the distinct training-candidate count")
    elif recorded_ids is not None and len(recorded_ids) != n_train_candidates:
        raise ValueError(
            "capacity-schedule training-candidate count differs from the saved artifact"
        )
    scheduled = scheduled_network_recipe(recipe, n_train_candidates)
    if scheduled.get("approved") is not True or _network_interface_mismatch(scheduled, (
        scheduled["hidden_features"], scheduled["num_transforms"],
        scheduled["embedding"]["num_hiddens"],
    )):
        raise ValueError("scheduled network recipe leaves the registered NSF interface")
    return scheduled


def build_trained_network_builder(
    config: Mapping | None = None,
    *,
    n_train_candidates: int | None = None,
    trainer_metadata: Mapping | None = None,
):
    """Return the NSF builder ``train_posterior`` fitted, including a capacity schedule.

    ``build_network_builder`` remains the registered 128/5/128 entry. When
    ``training_hyperparameters.use_capacity_schedule`` is true, widths come from
    ``scheduled_network_recipe`` and the saved distinct training-candidate count.
    Counts below 128 rebuild hidden/transforms/embedding 32/3/32. The top-level
    recipe is not rewritten; callers that persist artifacts write
    ``resolve_trained_network_recipe`` separately.
    """
    payload = _read_config(config)
    hyper = payload.get("training_hyperparameters")
    if not isinstance(hyper, Mapping) or hyper.get("use_capacity_schedule") is not True:
        return build_network_builder(payload)
    recipe = resolve_trained_network_recipe(
        payload, n_train_candidates=n_train_candidates, trainer_metadata=trainer_metadata
    )
    return _builder_from_recipe(recipe)


def _read_training_payload(config=None) -> tuple[Mapping, Path | None]:
    if config is None:
        path = _CONFIG_PATH
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        path, payload = None, config
    elif isinstance(config, (str, os.PathLike)):
        path = Path(config)
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("config must be a mapping or JSON path")
    _read_config(payload)
    return payload, path


def _named_approval(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PermissionError(f"{name} requires a non-empty named authorization")


def _candidate_ids(values, name: str) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name} must be a non-empty explicit list of candidate IDs")
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{name} must contain non-negative integer candidate IDs")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate candidate IDs")
    return list(values)


def _dataset_policy(payload: Mapping) -> dict[str, Any]:
    policy = payload.get("dataset_policy")
    if not isinstance(policy, Mapping) or policy.get("approved") is not True:
        raise PermissionError("candidate dataset freezing requires dataset_policy.approved=true")
    _named_approval(policy.get("authorization"), "dataset_policy")
    candidate_ids = _candidate_ids(policy.get("candidate_ids"), "candidate_ids")
    train_ids = _candidate_ids(policy.get("train_candidate_ids"), "train_candidate_ids")
    validation_ids = _candidate_ids(policy.get("validation_candidate_ids"), "validation_candidate_ids")
    if set(train_ids) & set(validation_ids):
        raise ValueError("training and validation candidate groups overlap")
    if len(train_ids) + len(validation_ids) != len(candidate_ids) or set(train_ids + validation_ids) != set(candidate_ids):
        raise ValueError("training and validation candidate IDs must partition candidate_ids exactly")
    fingerprint = policy.get("generator_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("dataset_policy.generator_fingerprint must identify one frozen generator")
    admission = policy.get("admission_policy")
    if not isinstance(admission, str) or not admission.strip():
        raise ValueError("dataset_policy.admission_policy must name the candidate admission rule")
    return {
        "authorization": policy["authorization"],
        "candidate_ids": candidate_ids,
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "generator_fingerprint": fingerprint,
        "admission_policy": admission,
    }


def _training_gates(payload: Mapping) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    method = payload.get("trainer_method")
    if (not isinstance(method, Mapping) or method.get("approved") is not True
            or method.get("method") != "NPE_C_round0_conditional_nll"
            or method.get("optimizer") != "Adam"
            or method.get("epoch_policy") != "fixed_last_epoch"
            or method.get("validation_policy") != "external_candidate_groups"):
        raise PermissionError("the registered NPE_C fixed-epoch trainer method is not approved")
    _named_approval(method.get("method_authorization"), "trainer_method")
    if payload.get("dataset_ready_for_training") is not True:
        raise PermissionError("the top-level dataset_ready_for_training flag is not approved")
    if payload.get("network_recipe", {}).get("training_hyperparameters_approved") is not True:
        raise PermissionError("the registered network recipe does not record training-hyperparameter approval")

    dataset = _dataset_policy(payload)
    hyper = payload.get("training_hyperparameters")
    if not isinstance(hyper, Mapping) or hyper.get("approved") is not True:
        raise PermissionError("training requires training_hyperparameters.approved=true")
    _named_approval(hyper.get("authorization"), "training_hyperparameters")
    for key in ("augmentation_count", "batch_size", "epochs"):
        if type(hyper.get(key)) is not int or hyper[key] < 1:
            raise ValueError(f"training_hyperparameters.{key} must be a positive integer")
    for key in ("augmentation_seed", "seed"):
        if type(hyper.get(key)) is not int or hyper[key] < 0:
            raise ValueError(f"training_hyperparameters.{key} must be a non-negative integer")
    if not isinstance(hyper.get("device"), str) or hyper["device"] not in {"cpu", "cuda"}:
        raise ValueError("training_hyperparameters.device must be cpu or cuda")
    for key in ("learning_rate", "clip_max_norm"):
        value = hyper.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"training_hyperparameters.{key} must be finite and positive")

    execution = payload.get("training_execution")
    if (not isinstance(execution, Mapping) or execution.get("approved") is not True
            or execution.get("budget_consumed") is not False):
        raise PermissionError("training requires an approved, unconsumed training_execution")
    _named_approval(execution.get("authorization"), "training_execution")
    return dict(method), dict(dataset), dict(hyper)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json(path: Path, payload) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_bytes(path: Path, value: bytes) -> None:
    with Path(path).open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())


def _append_jsonl(path: Path, payload) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_npy(path: Path, values: np.ndarray) -> None:
    with Path(path).open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())


def _contract_hashes(payload: Mapping) -> tuple[str, str]:
    prior_rel = payload.get("prior_config")
    observation_rel = payload.get("observation_contract")
    prior_expected = payload.get("prior_config_sha256")
    observation_expected = payload.get("observation_contract_sha256")
    if not all(isinstance(value, str) and value.strip() for value in
               (prior_rel, observation_rel, prior_expected, observation_expected)):
        raise ValueError("training config must pin the 7D prior and observation contract")
    if (prior_rel != "configs/mj1_li2025_7d_informative_prior.json"
            or observation_rel != "configs/joule_mj1_7d_observation.json"):
        raise ValueError("training requires the uniquely registered prior and observation contract paths")
    prior_path, observation_path = resolve_config_path(_ROOT / prior_rel), resolve_config_path(_ROOT / observation_rel)
    if _sha256_file(prior_path) != prior_expected:
        raise ValueError("registered 7D prior file changed since the training contract was recorded")
    if _sha256_file(observation_path) != observation_expected:
        raise ValueError("registered observation contract changed since the training contract was recorded")
    return prior_expected, observation_expected


def _relative_source_file(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("source file paths must be non-empty relative strings")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("source file paths must stay inside source_root")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"source file is missing or outside source_root: {value}")
    return path


def _prior_bounds() -> tuple[np.ndarray, np.ndarray]:
    from degradation.li2025_7d_parameters import load_li2025_7d_prior

    specs = load_li2025_7d_prior()
    if len(specs) != 7:
        raise ValueError("registered 7D prior must contain exactly seven coordinates")
    return (np.asarray([item.lower for item in specs], dtype=np.float64),
            np.asarray([item.upper for item in specs], dtype=np.float64))


def _validate_source_identity(record: Mapping, root: Path) -> dict[str, str]:
    identity = record.get("source_identity")
    files = identity.get("source_files") if isinstance(identity, Mapping) else None
    if not isinstance(files, list) or not files:
        raise ValueError("each candidate source_identity must bind source_files and SHA-256 values")
    seen = set()
    hashes = {}
    for item in files:
        if not isinstance(item, Mapping) or set(item) != {"path", "sha256"}:
            raise ValueError("source_files entries must contain exactly path and sha256")
        path = _relative_source_file(root, item["path"])
        if item["path"] in seen or not isinstance(item["sha256"], str) or _sha256_file(path) != item["sha256"]:
            raise ValueError("candidate source file hash changed or is duplicated")
        seen.add(item["path"])
        hashes[item["path"]] = item["sha256"]
    return hashes


def _candidate_record_by_id(source_manifest: Mapping) -> dict[int, Mapping]:
    records = source_manifest.get("candidates")
    if not isinstance(records, list) or not records:
        raise ValueError("source manifest must retain every candidate terminal record")
    indexed = {}
    for record in records:
        if not isinstance(record, Mapping) or type(record.get("candidate_id")) is not int:
            raise ValueError("each source candidate record needs an integer candidate_id")
        candidate_id = record["candidate_id"]
        if candidate_id < 0 or candidate_id in indexed:
            raise ValueError("source candidate IDs must be unique and non-negative")
        indexed[candidate_id] = record
    return indexed


def freeze_candidate_dataset(source_root, output_dir, *, config=None) -> dict[str, Any]:
    """Freeze explicit candidate groups before any synthetic noise is generated.

    The source adapter contract is ``source_root/manifest.json`` plus one no-pickle NPZ
    per successful candidate. The manifest carries every terminal/diagnostic record;
    NPZs contain only the synthetic model prediction and its three availability masks,
    never measured observation values.
    """
    payload, _ = _read_training_payload(config)
    policy = _dataset_policy(payload)
    prior_hash, observation_hash = _contract_hashes(payload)
    source_root, output_dir = Path(source_root).resolve(), Path(output_dir).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"candidate source directory does not exist: {source_root}")
    if output_dir == source_root or output_dir.is_relative_to(source_root) or source_root.is_relative_to(output_dir):
        raise ValueError("frozen dataset output and source directories must not overlap")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")

    source_manifest_path = source_root / "manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"missing candidate source manifest: {source_manifest_path}")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(source_manifest, Mapping)
            or source_manifest.get("purpose") != "joule_mj1_7d_candidate_training_source"
            or source_manifest.get("generator_fingerprint") != policy["generator_fingerprint"]
            or source_manifest.get("prior_config_sha256") != prior_hash
            or source_manifest.get("observation_contract_sha256") != observation_hash
            or source_manifest.get("conditioning") != payload.get("conditioning")
            or not isinstance(source_manifest.get("failure_selection_effect"), Mapping)):
        raise ValueError("candidate source manifest differs from the frozen generator/prior/condition contracts")
    records_by_id = _candidate_record_by_id(source_manifest)
    lower, upper = _prior_bounds()
    condition = payload.get("conditioning")
    if not isinstance(condition, Mapping):
        raise ValueError("the registered conditioning identity must be an object")
    # Validate every terminal record before selecting rows. Diagnostic and failed
    # candidates remain in the frozen provenance, but cannot become rows by omission.
    for candidate_id, record in records_by_id.items():
        if (record.get("generator_fingerprint") != policy["generator_fingerprint"]
                or record.get("prior_config_sha256") != prior_hash
                or record.get("observation_contract_sha256") != observation_hash
                or record.get("conditioning") != condition
                or not isinstance(record.get("sampling_role"), str)
                or not record["sampling_role"].strip()
                or not isinstance(record.get("status"), str)
                or not record["status"].strip()
                or not isinstance(record.get("ic_resolution_status"), str)
                or not record["ic_resolution_status"].strip()
                or type(record.get("initial_state_audit_passed")) is not bool
                or not isinstance(record.get("terminal_metadata"), Mapping)
                or not isinstance(record.get("diagnostics"), Mapping)):
            raise ValueError(f"candidate {candidate_id} terminal record lacks shared source/condition metadata")
        files = _validate_source_identity(record, source_root)
        identity = record.get("candidate_identity")
        if (not isinstance(identity, Mapping)
                or any(identity.get(key) != condition.get(key) for key in ("cell_id", "rpt_cycle", "draw_index"))):
            raise ValueError(f"candidate {candidate_id} has a different physical conditioning identity")
        phi = np.asarray(identity.get("seven_d_log10_values"), dtype=np.float64)
        if phi.shape != (7,) or not np.isfinite(phi).all() or np.any(phi < lower) or np.any(phi > upper):
            raise ValueError(f"candidate {candidate_id} is outside the registered seven-dimensional prior")
        observation_file = record.get("observation_file")
        observation_sha = record.get("observation_file_sha256")
        if observation_file is not None:
            if not isinstance(observation_sha, str) or files.get(observation_file) != observation_sha:
                raise ValueError(f"candidate {candidate_id} observation file is not bound by source_identity")

    selected_theta, selected_predictions, selected_masks = [], [], []
    for candidate_id in policy["candidate_ids"]:
        record = records_by_id.get(candidate_id)
        if record is None:
            raise ValueError(f"configured candidate_id {candidate_id} is absent from source records")
        if (record.get("sampling_role") != "iid_prior_draw"
                or record.get("status") != "completed"
                or record.get("ic_resolution_status") != "resolved"
                or record.get("initial_state_audit_passed") is not True):
            raise ValueError(f"candidate {candidate_id} is not an admitted completed IID prior draw with resolved IC")
        identity = record.get("candidate_identity")
        theta = np.asarray(identity.get("seven_d_log10_values"), dtype=np.float64)
        if not isinstance(record.get("observation_file"), str):
            raise ValueError(f"candidate {candidate_id} has no registered model-prediction artifact")
        observation_file = record.get("observation_file")
        observation_path = _relative_source_file(source_root, observation_file)
        observation_hash_recorded = record.get("observation_file_sha256")
        if not isinstance(observation_hash_recorded, str) or _sha256_file(observation_path) != observation_hash_recorded:
            raise ValueError(f"candidate {candidate_id} observation artifact hash changed")
        source_files = record["source_identity"]["source_files"]
        if not any(item.get("path") == observation_file and item.get("sha256") == observation_hash_recorded
                   for item in source_files):
            raise ValueError(f"candidate {candidate_id} observation artifact is not bound by source_identity")
        with np.load(observation_path, allow_pickle=False) as candidate:
            required = {"candidate_id", "theta_log10", "predicted_difference_488",
                        "source_available", "prediction_available", "paired_available"}
            if set(candidate.files) != required:
                raise ValueError(f"candidate {candidate_id} NPZ has an unexpected member set")
            if int(candidate["candidate_id"]) != candidate_id:
                raise ValueError(f"candidate {candidate_id} NPZ physical ID does not match its record")
            array_theta = candidate["theta_log10"]
            prediction = candidate["predicted_difference_488"]
            masks = np.stack([candidate[name] for name in
                              ("source_available", "prediction_available", "paired_available")])
        if (array_theta.shape != (7,) or array_theta.dtype != np.float64
                or not np.array_equal(array_theta, theta)):
            raise ValueError(f"candidate {candidate_id} NPZ theta does not match its source record")
        if prediction.shape != (488,) or not np.issubdtype(prediction.dtype, np.floating) or not np.isfinite(prediction).all():
            raise ValueError(f"candidate {candidate_id} must have a complete finite 488D model prediction")
        if masks.shape != (3, 488) or masks.dtype != np.bool_ or not masks.all():
            raise ValueError(f"candidate {candidate_id} must have complete source, prediction and paired masks")
        selected_theta.append(theta)
        selected_predictions.append(np.asarray(prediction, dtype=np.float64))
        selected_masks.append(masks)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging_", dir=output_dir.parent))
    try:
        arrays = {
            "candidate_ids.npy": np.asarray(policy["candidate_ids"], dtype=np.int64),
            "theta_log10.npy": np.stack(selected_theta).astype(np.float64, copy=False),
            "predicted_difference_488.npy": np.stack(selected_predictions).astype(np.float64, copy=False),
            "masks.npy": np.stack(selected_masks).astype(np.bool_, copy=False),
            "train_candidate_ids.npy": np.asarray(policy["train_candidate_ids"], dtype=np.int64),
            "validation_candidate_ids.npy": np.asarray(policy["validation_candidate_ids"], dtype=np.int64),
        }
        for name, values in arrays.items():
            _write_npy(stage / name, values)
        _write_bytes(stage / "README.md",
            "# Frozen Joule MJ1 7D candidate dataset\n\n"
            "This directory stores explicitly admitted IID prior-draw candidates, their raw finite 488D model predictions, masks, and candidate-ID train/validation groups. "
            "It retains all source terminal and diagnostic records, including failed and excluded candidates. Noise augmentation is generated later by the gated trainer; measured observation values are not part of the training arrays.\n".encode("utf-8"))
        annotated_records = []
        selected = set(policy["candidate_ids"])
        for record in source_manifest["candidates"]:
            annotated_records.append({
                "record": record,
                "selected_for_training_dataset": record["candidate_id"] in selected,
                "admitted_as_iid_prior_draw": record["candidate_id"] in selected,
            })
        _write_json(stage / "candidate_records.json", {
            "source_manifest": source_manifest,
            "candidates": annotated_records,
        })
        manifest = {
            "schema_version": 1,
            "purpose": "joule_mj1_7d_frozen_candidate_dataset",
            "status": "frozen_candidate_dataset",
            "candidate_ids": policy["candidate_ids"],
            "train_candidate_ids": policy["train_candidate_ids"],
            "validation_candidate_ids": policy["validation_candidate_ids"],
            "candidate_count": len(policy["candidate_ids"]),
            "generator_fingerprint": policy["generator_fingerprint"],
            "prior_config_sha256": prior_hash,
            "observation_contract_sha256": observation_hash,
            "conditioning": payload["conditioning"],
            "conditioning_sha256": _json_sha256(payload["conditioning"]),
            "dataset_policy_authorization": policy["authorization"],
            "admission_policy": policy["admission_policy"],
            "source_manifest_sha256": _sha256_file(source_manifest_path),
            "failure_selection_effect": source_manifest["failure_selection_effect"],
            "source_terminal_records_retained": True,
            "sampling_role_admitted": "iid_prior_draw",
            "unresolved_ic_admitted": False,
            "measured_observation_values_used": False,
            "synthetic_augmentation_applied": False,
            "files_sha256": {name: _sha256_file(stage / name) for name in _FROZEN_FILES},
        }
        _write_json(stage / "manifest.json", manifest)
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite {output_dir}")
        stage.rename(output_dir)
        return manifest | {"manifest_sha256": _sha256_file(output_dir / "manifest.json")}
    except BaseException:
        import shutil

        shutil.rmtree(stage, ignore_errors=True)
        raise


def load_frozen_candidate_dataset(dataset_root, *, config=None) -> dict[str, Any]:
    """Read and revalidate the candidate-ID-first frozen synthetic-training source."""
    payload, _ = _read_training_payload(config)
    policy = _dataset_policy(payload)
    prior_hash, observation_hash = _contract_hashes(payload)
    root = Path(dataset_root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing frozen dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("purpose") != "joule_mj1_7d_frozen_candidate_dataset":
        raise ValueError("directory is not a frozen candidate dataset")
    expected = manifest.get("files_sha256")
    if not isinstance(expected, Mapping) or set(expected) != set(_FROZEN_FILES):
        raise ValueError("frozen dataset does not declare exactly its required file set")
    for name, recorded in expected.items():
        if _sha256_file(root / name) != recorded:
            raise ValueError(f"frozen dataset file changed: {name}")
    identity_fields = (
        ("candidate_ids", policy["candidate_ids"]),
        ("train_candidate_ids", policy["train_candidate_ids"]),
        ("validation_candidate_ids", policy["validation_candidate_ids"]),
        ("generator_fingerprint", policy["generator_fingerprint"]),
        ("prior_config_sha256", prior_hash),
        ("observation_contract_sha256", observation_hash),
        ("conditioning", payload["conditioning"]),
        ("admission_policy", policy["admission_policy"]),
    )
    if any(manifest.get(key) != value for key, value in identity_fields):
        raise ValueError("frozen dataset identity no longer matches the approved candidate policy")
    ids = np.load(root / "candidate_ids.npy", allow_pickle=False)
    theta = np.load(root / "theta_log10.npy", allow_pickle=False)
    predictions = np.load(root / "predicted_difference_488.npy", allow_pickle=False)
    masks = np.load(root / "masks.npy", allow_pickle=False)
    train_ids = np.load(root / "train_candidate_ids.npy", allow_pickle=False)
    validation_ids = np.load(root / "validation_candidate_ids.npy", allow_pickle=False)
    count = len(policy["candidate_ids"])
    lower, upper = _prior_bounds()
    if (ids.dtype != np.int64 or ids.shape != (count,) or ids.tolist() != policy["candidate_ids"]
            or theta.dtype != np.float64 or theta.shape != (count, 7) or not np.isfinite(theta).all()
            or np.any(theta < lower) or np.any(theta > upper)):
        raise ValueError("frozen candidate IDs/theta fail the registered 7D prior coordinate contract")
    if (predictions.shape != (count, 488) or predictions.dtype != np.float64
            or not np.isfinite(predictions).all()):
        raise ValueError("frozen model predictions must be complete finite 488D float64 rows")
    if masks.shape != (count, 3, 488) or masks.dtype != np.bool_ or not masks.all():
        raise ValueError("frozen source/prediction/paired masks must be complete for every admitted row")
    if (train_ids.dtype != np.int64 or train_ids.tolist() != policy["train_candidate_ids"]
            or validation_ids.dtype != np.int64 or validation_ids.tolist() != policy["validation_candidate_ids"]):
        raise ValueError("frozen candidate-ID groups differ from the explicit configured groups")
    rows = {int(candidate_id): index for index, candidate_id in enumerate(ids)}
    train_rows = np.asarray([rows[candidate_id] for candidate_id in train_ids.tolist()], dtype=np.int64)
    validation_rows = np.asarray([rows[candidate_id] for candidate_id in validation_ids.tolist()], dtype=np.int64)
    record_payload = json.loads((root / "candidate_records.json").read_text(encoding="utf-8"))
    if (not isinstance(record_payload, Mapping) or not isinstance(record_payload.get("candidates"), list)
            or record_payload.get("source_manifest", {}).get("failure_selection_effect")
            != manifest.get("failure_selection_effect")):
        raise ValueError("frozen dataset lost its failed-candidate selection metadata")
    return {
        "manifest": manifest,
        "manifest_sha256": _sha256_file(manifest_path),
        "candidate_ids": ids,
        "theta_log10": theta,
        "predicted_difference_488": predictions,
        "masks": masks,
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "candidate_records": record_payload,
    }


def _augment_split(dataset, rows, *, augmentation_count, rng, working_error, base_cholesky):
    raw_theta, raw_x = [], []
    for row in rows:
        for _ in range(augmentation_count):
            raw_theta.append(dataset["theta_log10"][row])
            raw_x.append(dataset["predicted_difference_488"][row] + working_error.sample(rng))
    theta = np.asarray(raw_theta, dtype=np.float64)
    x = whiten_difference_observation(np.asarray(raw_x, dtype=np.float64), base_cholesky=base_cholesky)
    if theta.shape != (len(rows) * augmentation_count, 7) or x.shape != (len(rows) * augmentation_count, 488):
        raise ValueError("synthetic augmentation returned an unexpected training axis")
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise FloatingPointError("synthetic theta/x arrays must be complete and finite")
    return np.ascontiguousarray(theta, dtype=np.float32), np.ascontiguousarray(x, dtype=np.float32)


def _conditional_nll(network, theta, x, *, device, batch_size):
    import torch

    network.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(theta), batch_size):
            stop = min(start + batch_size, len(theta))
            t = torch.as_tensor(theta[start:stop], dtype=torch.float32, device=device)
            condition = torch.as_tensor(x[start:stop], dtype=torch.float32, device=device)
            values = network.log_prob(t, condition)
            if int(values.numel()) != stop - start:
                raise ValueError("conditional log_prob must return one value per held row")
            total -= float(values.sum().item())
            count += stop - start
    if count == 0 or not np.isfinite(total):
        raise ValueError("conditional NLL could not be evaluated on an empty or nonfinite split")
    return total / count


def _noop_tracker():
    class NoopTracker:
        def log_metric(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    return NoopTracker()


def _training_loader(theta, x, batch_size):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.sampler import SubsetRandomSampler

    rows = int(theta.shape[0])
    dataset = TensorDataset(
        torch.as_tensor(theta, dtype=torch.float32),
        torch.as_tensor(x, dtype=torch.float32),
        torch.ones(rows, 1, dtype=torch.bool),
    )
    return DataLoader(
        dataset,
        batch_size=min(int(batch_size), rows),
        drop_last=False,
        sampler=SubsetRandomSampler(list(range(rows))),
    )


def _train_epochs(inference, loader, train_theta, train_x, validation_theta, validation_x, *,
                  epochs, batch_size, clip_max_norm, on_epoch=None):
    """Drive sbi's round-0 epoch core; validation is diagnostic and never selects weights."""
    import torch
    from sbi.inference.trainers._contracts import LossArgsNPE

    inference._round = 0
    device = inference._device
    loss_args = LossArgsNPE(
        proposal=inference._prior,
        calibration_kernel=lambda x: torch.ones([len(x)], device=device),
        force_first_round_loss=False,
    )
    records = []
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        inference._neural_net.train()
        inference._train_epoch(loader, clip_max_norm, loss_args)
        # Re-evaluate the exact conditional NLL with a true row-count denominator. The
        # private sbi helper is retained for optimizer updates, but its reported mean
        # divides partial batches by the configured batch size.
        train_nll = _conditional_nll(inference._neural_net, train_theta, train_x,
                                     device=device, batch_size=batch_size)
        validation_nll = _conditional_nll(inference._neural_net, validation_theta, validation_x,
                                          device=device, batch_size=batch_size)
        record = {
            "epoch": epoch,
            "epochs": epochs,
            "train_nll": train_nll,
            "external_validation_nll": validation_nll,
            "elapsed_seconds": time.monotonic() - started,
            "optimizer_steps": epoch * len(loader),
        }
        records.append(record)
        if on_epoch is not None:
            on_epoch(dict(record))
    inference._neural_net.eval()
    return records


def _run_restoring_epochs(inference, loader, train_theta, train_x, validation_theta, validation_x, *,
                          epochs, batch_size, clip_max_norm, patience, on_epoch=None):
    """Opt-in early stopping. The default fixed-last-epoch path does not call this."""
    inference._round = 0
    steps = len(loader)

    def train_one_epoch():
        import torch
        from sbi.inference.trainers._contracts import LossArgsNPE

        device = inference._device
        loss_args = LossArgsNPE(
            proposal=inference._prior,
            calibration_kernel=lambda x: torch.ones([len(x)], device=device),
            force_first_round_loss=False,
        )
        inference._neural_net.train()
        inference._train_epoch(loader, clip_max_norm, loss_args)

    def evaluate():
        device = inference._device
        return (
            _conditional_nll(inference._neural_net, train_theta, train_x,
                             device=device, batch_size=batch_size),
            _conditional_nll(inference._neural_net, validation_theta, validation_x,
                             device=device, batch_size=batch_size),
        )

    def capture_state():
        return copy.deepcopy(inference._neural_net.state_dict())

    def restore_state(state):
        inference._neural_net.load_state_dict(state)

    records, selected = run_release_epoch_loop(
        train_one_epoch,
        evaluate,
        epochs=int(epochs),
        patience=int(patience),
        steps_per_epoch=steps,
        capture_state=capture_state,
        restore_state=restore_state,
        on_epoch=on_epoch,
    )
    for index, record in enumerate(records):
        record["selected_for_weights"] = index == selected
    inference._neural_net.eval()
    return records


def _fit_scenario(payload, scenario, train_theta, train_x, validation_theta, validation_x, *,
                  on_epoch=None, n_train_candidates=None):
    _training_gates(payload)
    import torch
    from sbi.inference import NPE_C

    from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior

    hyper = payload["training_hyperparameters"]
    device = hyper["device"]
    torch.manual_seed(int(hyper["seed"]))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(hyper["seed"]))
    prior = JouleMj1SevenDPrior(generator=generator)
    if hyper.get("use_capacity_schedule") is True:
        if isinstance(n_train_candidates, bool) or not isinstance(n_train_candidates, int):
            raise ValueError("use_capacity_schedule requires the distinct training-candidate count")
    builder = build_trained_network_builder(payload, n_train_candidates=n_train_candidates)
    inference = NPE_C(
        prior=prior,
        density_estimator=builder,
        device=device,
        logging_level="WARNING",
        tracker=_noop_tracker(),
        show_progress_bars=False,
    )
    theta_tensor = torch.as_tensor(train_theta, dtype=torch.float32)
    x_tensor = torch.as_tensor(train_x, dtype=torch.float32)
    inference._neural_net = builder(theta_tensor, x_tensor).to(device)
    adam_kwargs = {"lr": float(hyper["learning_rate"])}
    if hyper.get("weight_decay") is not None:
        adam_kwargs["weight_decay"] = float(hyper["weight_decay"])
    inference.optimizer = torch.optim.Adam(
        list(inference._neural_net.parameters()), **adam_kwargs
    )
    loader = _training_loader(train_theta, x_tensor, int(hyper["batch_size"]))
    batch_size = min(int(hyper["batch_size"]), len(train_theta))
    if hyper.get("restore_best_validation_epoch") is True:
        patience = hyper.get("early_stop_patience")
        if isinstance(patience, bool) or not isinstance(patience, int) or not 5 <= patience <= 30:
            raise ValueError("early_stop_patience must be an integer from 5 to 30")
        records = _run_restoring_epochs(
            inference, loader, train_theta, train_x, validation_theta, validation_x,
            epochs=int(hyper["epochs"]), batch_size=batch_size,
            clip_max_norm=float(hyper["clip_max_norm"]), patience=patience, on_epoch=on_epoch,
        )
    else:
        records = _train_epochs(
            inference,
            loader,
            train_theta,
            train_x,
            validation_theta,
            validation_x,
            epochs=int(hyper["epochs"]),
            batch_size=batch_size,
            clip_max_norm=float(hyper["clip_max_norm"]),
            on_epoch=on_epoch,
        )
    return inference._neural_net, records, len(loader)


def train_posterior(dataset_root, output_dir, *, config=None, on_epoch=None) -> dict[str, Any]:
    """Run the explicitly gated three-scenario, candidate-held-out 7D SNPE-C trainer."""
    payload, _ = _read_training_payload(config)
    method, policy, hyper = _training_gates(payload)
    if payload.get("network_recipe", {}).get("approved") is not True:
        raise PermissionError("the registered 7D NSF network recipe is not approved")
    output_dir = Path(output_dir).resolve()
    failed_dir = output_dir.with_name(f"{output_dir.name}.failed")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    if failed_dir.exists():
        raise FileExistsError(f"refusing to reuse failed training evidence at {failed_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_frozen_candidate_dataset(dataset_root, config=payload)
    factor = build_working_error_model("base", config=payload).cholesky
    rngs = [np.random.default_rng(np.random.SeedSequence([int(hyper["augmentation_seed"]), index]))
            for index in range(len(_SCENARIOS))]
    row_map = {int(candidate_id): index for index, candidate_id in enumerate(dataset["candidate_ids"])}
    train_rows = np.asarray([row_map[candidate_id] for candidate_id in policy["train_candidate_ids"]], dtype=np.int64)
    validation_rows = np.asarray([row_map[candidate_id] for candidate_id in policy["validation_candidate_ids"]], dtype=np.int64)
    if hyper.get("refuse_unless_release_precheck") is True:
        enforce_training_release_precheck(payload, policy, dataset["manifest"])
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging_", dir=output_dir.parent))
    readme = (
        "# Joule MJ1 7D conditional training artifact\n\n"
        "This directory holds separate low, base, and high working-discrepancy scenario weights and their preprocessing/provenance artifacts. "
        "Training uses candidate-ID training groups; external candidate validation is diagnostic and does not select weights. No posterior sampling or scientific acceptance is recorded.\n"
    )
    _write_bytes(stage / "README.md", readme.encode("utf-8"))
    progress_path = stage / "epochs.jsonl"
    with progress_path.open("x", encoding="utf-8") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    scenario_records = {}
    active_scenario = None
    optimizer_updates_may_have_occurred = False
    try:
        for scenario, rng in zip(_SCENARIOS, rngs, strict=True):
            active_scenario = scenario
            working_error = build_working_error_model(scenario, config=payload)
            train_theta, train_x = _augment_split(
                dataset, train_rows, augmentation_count=int(hyper["augmentation_count"]), rng=rng,
                working_error=working_error, base_cholesky=factor,
            )
            validation_theta, validation_x = _augment_split(
                dataset, validation_rows, augmentation_count=int(hyper["augmentation_count"]), rng=rng,
                working_error=working_error, base_cholesky=factor,
            )
            optimizer_updates_may_have_occurred = True

            def report_epoch(record, *, _scenario=scenario):
                entry = {"scenario": _scenario, **record}
                _append_jsonl(progress_path, entry)
                if on_epoch is not None:
                    on_epoch(_scenario, dict(record))

            network, epoch_records, steps_per_epoch = _fit_scenario(
                payload, scenario, train_theta, train_x, validation_theta, validation_x,
                on_epoch=report_epoch,
                n_train_candidates=len(policy["train_candidate_ids"]),
            )
            restore = hyper.get("restore_best_validation_epoch") is True
            selected = next(
                (item for item in epoch_records if item.get("selected_for_weights") is True),
                None,
            )
            metadata = {
                "epochs": int(hyper["epochs"]),
                "optimizer_steps": len(epoch_records) * steps_per_epoch,
                "final_train_nll": epoch_records[-1]["train_nll"],
                "external_validation_nll": epoch_records[-1]["external_validation_nll"],
                "train_nll_per_epoch": [item["train_nll"] for item in epoch_records],
                "external_validation_nll_per_epoch": [item["external_validation_nll"] for item in epoch_records],
                "candidate_ids": policy["candidate_ids"],
                "train_candidate_ids": policy["train_candidate_ids"],
                "validation_candidate_ids": policy["validation_candidate_ids"],
                "augmentation_count": int(hyper["augmentation_count"]),
                "augmentation_seed": int(hyper["augmentation_seed"]),
                "scenario_seed_sequence": [int(hyper["augmentation_seed"]), _SCENARIOS.index(scenario)],
                "seed": int(hyper["seed"]),
                "batch_size": min(int(hyper["batch_size"]), len(train_theta)),
                "clip_max_norm": float(hyper["clip_max_norm"]),
                "method_authorization": method["method_authorization"],
                "training_authorization": payload["training_execution"]["authorization"],
                "last_epoch_weights_kept": not restore,
                "internal_split_used": False,
                "early_stopping_used": restore,
                "best_validation_weights_selected": restore,
                "real_observation_noise_added": False,
            }
            if restore:
                if selected is None:
                    raise RuntimeError("early stopping did not mark a restored epoch")
                metadata["selected_epoch"] = selected["epoch"]
                metadata["selected_train_nll"] = selected["train_nll"]
                metadata["selected_external_validation_nll"] = selected["external_validation_nll"]
                metadata["early_stop_patience"] = int(hyper["early_stop_patience"])
                if hyper.get("weight_decay") is not None:
                    metadata["weight_decay"] = float(hyper["weight_decay"])
            from calibration.joule_mj1_7d_posterior import save_seven_d_posterior

            scenario_dir = stage / scenario
            save_seven_d_posterior(
                scenario_dir,
                estimator=network,
                scenario=scenario,
                base_cholesky=factor,
                construction_theta=train_theta,
                construction_x=train_x,
                dataset_manifest=dataset["manifest"],
                config=payload,
                trainer_metadata=metadata,
            )
            scenario_records[scenario] = {
                "path": scenario,
                "metadata_sha256": _sha256_file(scenario_dir / "metadata.json"),
                "trainer_metadata": metadata,
            }
            active_scenario = None
        parent_manifest = {
            "schema_version": 1,
            "purpose": "joule_mj1_7d_three_scenario_training",
            "status": "training_complete",
            "trainer_method": method,
            "training_hyperparameters": hyper,
            "dataset_manifest_sha256": dataset["manifest_sha256"],
            "candidate_ids": policy["candidate_ids"],
            "train_candidate_ids": policy["train_candidate_ids"],
            "validation_candidate_ids": policy["validation_candidate_ids"],
            "generator_fingerprint": policy["generator_fingerprint"],
            "failure_selection_effect": dataset["manifest"]["failure_selection_effect"],
            "scenarios": scenario_records,
            "progress_file": progress_path.name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "posterior_sampling_performed": False,
            "scientific_acceptance": False,
        }
        if hyper.get("restore_best_validation_epoch") is True or hyper.get("refuse_unless_release_precheck") is True:
            scenario_reports = []
            for scenario_name in _SCENARIOS:
                trainer_metadata = scenario_records[scenario_name]["trainer_metadata"]
                scenario_record = release_record_from_payload(
                    payload,
                    policy,
                    manifest=dataset["manifest"],
                    selected_train_nll=trainer_metadata.get(
                        "selected_train_nll", trainer_metadata["final_train_nll"]
                    ),
                    selected_validation_nll=trainer_metadata.get(
                        "selected_external_validation_nll",
                        trainer_metadata["external_validation_nll"],
                    ),
                    selected_epoch=trainer_metadata.get("selected_epoch"),
                )
                scenario_reports.append({
                    "scenario": scenario_name,
                    **evaluate_training_release(scenario_record),
                })
            parent_manifest["training_release"] = {
                "training_release_allowed": all(
                    item["training_release_allowed"] for item in scenario_reports
                ),
                "scientific_acceptance": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "dataset_identity": "joule_adapted",
                "scenarios": scenario_reports,
            }
        parent_manifest["files_sha256"] = {
            path.relative_to(stage).as_posix(): _sha256_file(path)
            for path in sorted(stage.rglob("*")) if path.is_file() and path.name != "training_manifest.json"
        }
        _write_json(stage / "training_manifest.json", parent_manifest)
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite {output_dir}")
        stage.rename(output_dir)
        return parent_manifest | {"manifest_sha256": _sha256_file(output_dir / "training_manifest.json")}
    except BaseException as error:
        if stage.exists():
            failure = {
                "schema_version": 1,
                "status": "training_failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "failed_scenario": active_scenario,
                "completed_scenarios": sorted(scenario_records),
                "optimizer_updates_may_have_occurred": optimizer_updates_may_have_occurred,
                "resume_supported": False,
                "training_execution_authorization": payload["training_execution"]["authorization"],
            }
            try:
                _write_json(stage / "failure.json", failure)
                if failed_dir.exists():
                    raise FileExistsError(f"refusing to overwrite failed training evidence at {failed_dir}")
                stage.rename(failed_dir)
            except BaseException as preserve_error:
                error.add_note(f"Could not publish failed training evidence at {failed_dir}: {preserve_error}")
        raise
