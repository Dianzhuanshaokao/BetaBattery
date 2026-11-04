"""Posterior sampling, simulation-based calibration, and P2D replay plans.

Ranks use the known simulation label. They are not a Joule parameter truth.
Sampling stays closed until a training manifest says ``training_release_allowed``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SBC_FORMAL_MIN_SIMULATIONS = 32
PARAMETER_DIMENSION = 7


def assert_flow_execution_authorized(contract: Mapping[str, Any]) -> None:
    if contract.get("execution_approved") is not True:
        raise PermissionError(
            "calibration-flow execution_approved is false; no posterior sample or DFN replay was started"
        )
    authorization = contract.get("authorization")
    if not isinstance(authorization, str) or not authorization.strip():
        raise PermissionError("calibration-flow execution requires a non-empty named authorization")


def assert_training_release_allowed(manifest: Mapping[str, Any]) -> None:
    release = manifest.get("training_release")
    if not isinstance(release, Mapping) or release.get("training_release_allowed") is not True:
        raise PermissionError("posterior sampling requires training_release_allowed=true")
    if manifest.get("scientific_acceptance") is True or release.get("scientific_acceptance") is True:
        raise PermissionError("scientific_acceptance must remain false")


def simulation_based_calibration_ranks(theta: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Rank each known simulation coordinate among its posterior draws.

    ``ranks[i, d]`` counts samples strictly below ``theta[i, d]`` and therefore
    lies in ``0 .. S`` inclusive. ``theta`` is a simulation label.
    """
    coordinates = np.asarray(theta, dtype=np.float64)
    draws = np.asarray(samples, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != PARAMETER_DIMENSION:
        raise ValueError("theta must have shape (N, 7)")
    if (
        draws.ndim != 3
        or draws.shape[0] != coordinates.shape[0]
        or draws.shape[2] != PARAMETER_DIMENSION
        or draws.shape[1] < 1
    ):
        raise ValueError("samples must have shape (N, S, 7) with S >= 1")
    if not np.isfinite(coordinates).all() or not np.isfinite(draws).all():
        raise ValueError("SBC theta and samples must be finite")
    return (draws < coordinates[:, None, :]).sum(axis=1).astype(np.int64)


def sbc_report(theta: np.ndarray, samples: np.ndarray) -> dict[str, Any]:
    """Summarize ranks. Calibration is not claimed below the formal count."""
    ranks = simulation_based_calibration_ranks(theta, samples)
    simulation_count = int(ranks.shape[0])
    return {
        "ranks": ranks.tolist(),
        "simulation_count": simulation_count,
        "posterior_draws_per_simulation": int(samples.shape[1] if np.ndim(samples) == 3 else 0),
        "rank_axis": "count_of_posterior_samples_strictly_below_simulation_theta",
        "sbc_theta_is_simulation_label": True,
        "joule_parameter_truth_available": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "calibration_claim_allowed": simulation_count >= SBC_FORMAL_MIN_SIMULATIONS,
    }


def sample_released_posterior(
    posterior: Any,
    raw_observation: np.ndarray,
    *,
    sample_count: int,
    training_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Draw log10 samples after the training-release and posterior gates."""
    assert_training_release_allowed(training_manifest)
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    samples = posterior.sample((sample_count,), raw_observation=raw_observation)
    array = np.asarray(samples, dtype=np.float64)
    if array.shape != (sample_count, PARAMETER_DIMENSION) or not np.isfinite(array).all():
        raise ValueError("posterior samples must be finite with shape (sample_count, 7)")
    return {
        "samples_log10": array,
        "sample_count": sample_count,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "sbc_theta_is_simulation_label": False,
        "joule_parameter_truth_available": False,
    }


def select_p2d_replay_draws(
    samples: np.ndarray,
    *,
    count: int,
    seed: int,
) -> dict[str, Any]:
    """Choose replay rows from posterior samples. The choice is descriptive."""
    array = np.asarray(samples, dtype=np.float64)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("replay count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("replay seed must be a non-negative integer")
    if array.ndim != 2 or array.shape[1] != PARAMETER_DIMENSION or array.shape[0] < count:
        raise ValueError("posterior samples must have shape (N, 7) with N >= count")
    if not np.isfinite(array).all():
        raise ValueError("posterior samples must be finite")
    rng = np.random.default_rng(np.random.SeedSequence([seed, count]))
    indices = rng.choice(array.shape[0], size=count, replace=False)
    return {
        "row_indices": [int(index) for index in indices],
        "seven_d_log10": array[indices].tolist(),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "purpose": "descriptive_p2d_replay",
        "joule_parameter_truth_available": False,
    }


def assign_holdout_split(
    successful_ids: Sequence[int],
    *,
    validation_count: int = 8,
) -> dict[str, Any]:
    """Hold out the highest successful ids. Failures stay out of both groups."""
    if isinstance(validation_count, bool) or not isinstance(validation_count, int) or validation_count < 1:
        raise ValueError("validation_count must be a positive integer")
    if isinstance(successful_ids, (str, bytes)):
        raise TypeError("successful_ids must be a sequence of candidate ids")
    identifications = sorted({int(candidate_id) for candidate_id in successful_ids})
    if len(identifications) <= validation_count:
        raise ValueError("not enough successful candidates to hold out validation")
    validation_ids = identifications[-validation_count:]
    train_ids = identifications[:-validation_count]
    return {
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "disjoint": set(train_ids).isdisjoint(validation_ids),
        "selection_conditioned_on_success": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "dataset_identity": "joule_adapted",
    }


def flow_plan(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the gated stages without sampling or integrating."""
    sbc_start = int(contract["sbc_candidate_id_start"])
    p2d_start = int(contract["p2d_replay_candidate_id_start"])
    sbc_pilot = int(contract["sbc_pilot_simulations"])
    sbc_formal = int(contract["sbc_formal_min_simulations"])
    p2d_pilot = int(contract["p2d_replay_pilot_count"])
    p2d_formal = int(contract["p2d_replay_formal_count"])
    return {
        "purpose": "joule_mj1_7d_calibration_flow_plan",
        "execution_approved": contract.get("execution_approved") is True,
        "requires_training_release_allowed": True,
        "posterior_sample_count": int(contract["posterior_sample_count"]),
        "sbc_pilot_candidate_ids": list(range(sbc_start, sbc_start + sbc_pilot)),
        "sbc_formal_candidate_ids": list(range(sbc_start, sbc_start + sbc_formal)),
        "p2d_replay_pilot_candidate_ids": list(range(p2d_start, p2d_start + p2d_pilot)),
        "p2d_replay_formal_candidate_ids": list(range(p2d_start, p2d_start + p2d_formal)),
        "sbc_theta_is_simulation_label": True,
        "joule_parameter_truth_available": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "calibration_claim_allowed": False,
    }
