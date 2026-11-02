"""Conditional working-error, whitening and network-builder interfaces; no trainer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/joule_mj1_7d_training.json"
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


def build_network_builder(config: Mapping | None = None):
    """Return the registered SNPE-C/NSF builder for whitened difference vectors.

    The caller must whiten ``x`` with the shared base factor before invoking the
    returned builder. The sbi builder infers the seven-dimensional parameter
    event from ``theta``; this wrapper rejects any other theta or x axis first.
    """
    payload = _read_config(config)
    recipe = payload.get("network_recipe")
    if not isinstance(recipe, Mapping) or recipe.get("approved") is not True:
        raise ValueError("network recipe is not approved")
    embedding = recipe.get("embedding")
    preprocessing = recipe.get("preprocessing")
    if (
        recipe.get("method") != "SNPE_C"
        or recipe.get("model") != "nsf"
        or recipe.get("parameter_count") != 7
        or recipe.get("z_score_theta") != "independent"
        or recipe.get("z_score_x") != "none"
        or recipe.get("hidden_features") != 128
        or recipe.get("num_transforms") != 5
        or recipe.get("num_bins") != 10
        or not isinstance(embedding, Mapping)
        or dict(embedding) != {
            "kind": "fc", "input_dim": 488, "output_dim": 64,
            "num_layers": 2, "num_hiddens": 128,
        }
        or not isinstance(preprocessing, Mapping)
        or dict(preprocessing) != {
            "kind": "base_cholesky_whitening", "factor_scenario": "base",
            "factor_dtype": "float64", "network_input_dtype": "float32",
            "shared_across_scenarios": True, "fit_to_real_residuals": False,
        }
    ):
        raise ValueError("network recipe differs from the registered whitened 7D NSF interface")

    from calibration.sbi_0p1c_posterior import build_network_builder as build_shared_builder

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
