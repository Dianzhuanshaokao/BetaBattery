"""Descriptive NLL evaluation and draw-0 export for endpoint 11D SBI."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
from identification_11d.endpoint_train import EndpointSbiPosterior
from identification_11d.startpoint_posterior import physical_domain_mask
from identification_11d.startpoint_prior import domain_diagnostics, sample_prior, validate_prior


def _uniform_box_draws(bounds: np.ndarray, count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(
        bounds[:, 0], bounds[:, 1], size=(count, bounds.shape[0])
    )


def estimate_raw_prior_domain(
    author_config: dict[str, Any], registered_config: dict[str, Any], *, sample_count: int, seed: int
) -> dict[str, Any]:
    """Estimate author-box, registered-box, and joint-domain proportions and p_phys NLL."""
    author_bounds = validate_prior(author_config)
    registered_bounds = validate_prior(registered_config)
    if author_bounds.shape != (11, 2) or registered_bounds.shape != (11, 2):
        raise ValueError("expected registered 11D prior boxes")
    count = sample_count
    points = _uniform_box_draws(author_bounds, count, seed)
    author = domain_diagnostics(points, author_config)
    registered = domain_diagnostics(points, registered_config)
    in_author = ~author["outside_box"]
    in_registered = ~registered["outside_box"]
    geometry = ~author["outside_geometry"]
    ocv = ~author["outside_ocv"]
    joint = in_author & geometry & ocv & ~author["nonfinite"]
    probability = float(joint.mean())
    if probability <= 0:
        raise ValueError("raw-box Monte Carlo found no jointly physical points")
    volume = float(np.prod(author_bounds[:, 1] - author_bounds[:, 0]))
    standard_error = math.sqrt(probability * (1 - probability) / count)

    def summary(mask):
        accepted = int(np.asarray(mask, dtype=bool).sum())
        return {"count": accepted, "sample_count": int(count), "proportion": accepted / count}

    return {
        "seed": int(seed),
        "author_box": summary(in_author),
        "registered_sampling_box": summary(in_registered),
        "geometry_domain": summary(geometry),
        "ocv_domain": summary(ocv),
        "joint_physical_domain": summary(joint),
        "author_box_coordinate_volume": volume,
        "normalizer_monte_carlo_standard_error": standard_error,
        "normalizer_mc_standard_error": standard_error,
        "prior_only_negative_log_density": math.log(volume * probability),
        "prior_only_nll_standard_error_delta_method": standard_error / probability,
        "prior_only_density": "uniform author-coordinate density conditioned on D_geom and D_OCV",
        "precision_note": "Monte-Carlo standard error is descriptive; no acceptance threshold is applied.",
    }


def bounded_prior_rejection_report(
    config: dict[str, Any], *, count: int, seed: int, max_proposals: int | None = None
) -> dict[str, Any]:
    """Run the existing finite-budget physical-prior rejection sampler."""
    if max_proposals is None:
        max_proposals = 100 * count
    _, source = sample_prior(config, count, seed=seed, max_proposals=max_proposals)
    keys = (
        "proposals_drawn", "accepted_proposals", "proposal_acceptance_fraction",
        "rejected_ocv", "rejected_geometry", "rejected_box", "rejected_nonfinite",
    )
    return {
        "status": "requested_count_reached",
        "seed": seed,
        "requested_count": count,
        "max_proposals": max_proposals,
        "sampling": source["sampling"],
        **{key: source[key] for key in keys},
        "solver_success_conditioned": False,
    }


def pairwise_negative_log_density(
    posterior: Any, *, theta: Any, observations: Any, candidate_ids: Any,
    condition_candidate_ids: Any | None = None, batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Calculate one raw conditional -log q(theta_i|x_i) for every paired row."""
    import torch

    theta = np.asarray(theta, dtype=np.float32)
    x = np.asarray(observations, dtype=np.float32)
    ids = np.asarray(candidate_ids)
    condition_ids = ids if condition_candidate_ids is None else np.asarray(condition_candidate_ids)
    if theta.ndim != 2 or theta.shape[1] != 11 or x.ndim != 2 or len(x) != len(theta):
        raise ValueError("expected matching (N,11) theta and (N,observation_dim) inputs")
    if ids.shape != (len(theta),) or condition_ids.shape != ids.shape:
        raise ValueError("candidate and condition IDs must match the paired rows")
    if not np.isfinite(theta).all() or not np.isfinite(x).all():
        raise ValueError("pairwise NLL inputs must be finite")
    if x.shape[1] != posterior.observation_dim:
        raise ValueError("observation width does not match the estimator")
    values = []
    with torch.inference_mode():
        for start in range(0, len(theta), batch_size):
            stop = min(start + batch_size, len(theta))
            logp = posterior.estimator_log_prob(theta[start:stop], x[start:stop])
            values.extend((-torch.as_tensor(logp).detach().cpu().reshape(-1)).tolist())
    if len(values) != len(theta) or not np.isfinite(values).all():
        raise ValueError("estimator returned malformed or non-finite pairwise log densities")
    return [
        {"candidate_id": int(ids[i]), "condition_candidate_id": int(condition_ids[i]),
         "negative_log_density": float(values[i])}
        for i in range(len(ids))
    ]


def _nll_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([row["negative_log_density"] for row in records], dtype=float)
    return {
        "count": len(values), "mean": float(values.mean()),
        "median": float(np.median(values)), "standard_deviation": float(values.std()),
        "minimum": float(values.min()), "maximum": float(values.max()), "pairs": records,
    }


def shuffled_condition_pairs(theta: Any, observations: Any, candidate_ids: Any, *, seed: int):
    """Shuffle only observations within a split; leave theta and split membership fixed."""
    ids = np.asarray(candidate_ids, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(len(ids))
    return ids[order], np.ascontiguousarray(np.asarray(observations)[order])


def evaluate_model_pairwise_nll(
    posterior: Any, inputs: dict[str, Any], train_ids: Any, validation_ids: Any, *,
    prior_nll: float, shuffle_seed: int, batch_size: int = 128,
) -> dict[str, Any]:
    if not np.array_equal(train_ids, inputs["train_ids"]) or not np.array_equal(
        validation_ids, inputs["validation_ids"]
    ):
        raise ValueError("pairwise evaluation must preserve the frozen split ID order")
    output = {}
    for split, theta_key, x_key, ids, offset in (
        ("training", "theta_train", "x_train", train_ids, 0),
        ("validation", "theta_validation", "x_validation", validation_ids, 1),
    ):
        theta, x = inputs[theta_key], inputs[x_key]
        paired = pairwise_negative_log_density(
            posterior, theta=theta, observations=x, candidate_ids=ids, batch_size=batch_size
        )
        shuffled_ids, shuffled_x = shuffled_condition_pairs(
            theta, x, ids, seed=shuffle_seed + offset
        )
        shuffled = pairwise_negative_log_density(
            posterior, theta=theta, observations=shuffled_x, candidate_ids=ids,
            condition_candidate_ids=shuffled_ids, batch_size=batch_size,
        )
        output[split] = {
            "pairwise_nll": _nll_summary(paired),
            "condition_shuffled_baseline": {
                "seed": shuffle_seed + offset, **_nll_summary(shuffled),
            },
            "prior_only_baseline": {"mean_negative_log_density": float(prior_nll), "count": len(ids)},
        }
    return output


def _attempt_coordinate_map(attempts, *, source_name: str):
    result = {}
    coordinates = {}
    for attempt in attempts:
        candidate_id = int(attempt["candidate_id"])
        if candidate_id in coordinates:
            raise ValueError(f"{source_name} dataset has duplicate local candidate IDs")
        row = np.asarray(attempt.get("sampling_coordinates_11d"), dtype=np.float64)
        if row.shape != (11,) or not np.isfinite(row).all():
            raise ValueError(f"{source_name} attempt {candidate_id} lacks a finite 11D coordinate")
        key = tuple(float(value) for value in row)
        result.setdefault(key, []).append(candidate_id)
        coordinates[candidate_id] = key
    return result, coordinates


def exact_attempt_coordinate_overlap(test_attempts, reference_attempts) -> dict[str, Any]:
    """Check all attempts for exact theta reuse; candidate IDs are only local labels."""
    reference_map, _ = _attempt_coordinate_map(reference_attempts, source_name="reference")
    test_map, test_coordinates = _attempt_coordinate_map(test_attempts, source_name="test")
    overlaps = []
    for attempt in test_attempts:
        key = test_coordinates[int(attempt["candidate_id"])]
        reference_ids = reference_map.get(key, [])
        if reference_ids:
            overlaps.append({
                "test_candidate_id": int(attempt["candidate_id"]),
                "test_status": attempt["status"],
                "reference_candidate_ids": reference_ids,
            })
    return {
        "reference_attempt_count": len(reference_attempts),
        "test_attempt_count": len(test_attempts),
        "overlap_test_attempt_count": len(overlaps),
        "overlaps": overlaps,
        "candidate_ids_are_pool_local_labels": True,
        "identity_check": "exact equality of complete 11D sampling_coordinates_11d across every attempt",
    }


def _attempt_counts(attempts) -> dict[str, int]:
    counts: dict[str, int] = {}
    for attempt in attempts:
        status = str(attempt.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def _same_endpoint_context(test_context, reference_context):
    test_context = dict(test_context)
    reference_context = dict(reference_context)
    keys = sorted(set(test_context) | set(reference_context))
    differences = [
        key for key in keys if test_context.get(key) != reference_context.get(key)
    ]
    return not differences, differences


def _actual_initialization_semantics(
    dataset: Any,
    *,
    smoke_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect recorded forward semantics without inferring them from config or code."""
    evidence: list[dict[str, Any]] = []
    invalid_sources: list[str] = []

    def add(source: str, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, str) or not value:
            invalid_sources.append(source)
            return
        evidence.append({"source": source, "value": value})

    manifest = getattr(dataset, "metadata", None)
    if isinstance(manifest, Mapping):
        add("manifest.initialization_semantics", manifest.get("initialization_semantics"))
        nested = manifest.get("metadata")
        if isinstance(nested, Mapping):
            add("manifest.metadata.initialization_semantics", nested.get("initialization_semantics"))
    if isinstance(smoke_summary, Mapping):
        add("smoke_summary.initialization_semantics", smoke_summary.get("initialization_semantics"))
        nested = smoke_summary.get("metadata")
        if isinstance(nested, Mapping):
            add("smoke_summary.metadata.initialization_semantics", nested.get("initialization_semantics"))

    for row, attempt in enumerate(getattr(dataset, "attempts", ())):
        add(f"attempts[{row}].initialization_semantics", attempt.get("initialization_semantics"))
        diagnostics = attempt.get("diagnostics")
        if isinstance(diagnostics, Mapping):
            add(
                f"attempts[{row}].diagnostics.initialization_semantics",
                diagnostics.get("initialization_semantics"),
            )
            runner = diagnostics.get("runner_diagnostics")
            if isinstance(runner, Mapping):
                add(
                    f"attempts[{row}].diagnostics.runner_diagnostics.initialization_semantics",
                    runner.get("initialization_semantics"),
                )

    for row, diagnostics in enumerate(getattr(dataset, "diagnostics", ())):
        if not isinstance(diagnostics, Mapping):
            invalid_sources.append(f"sample_diagnostics[{row}]")
            continue
        add(f"sample_diagnostics[{row}].initialization_semantics", diagnostics.get("initialization_semantics"))
        corrected = diagnostics.get("corrected_state")
        if isinstance(corrected, Mapping):
            add(
                f"sample_diagnostics[{row}].corrected_state.initialization_semantics",
                corrected.get("initialization_semantics"),
            )
        runner = diagnostics.get("runner_diagnostics")
        if isinstance(runner, Mapping):
            add(
                f"sample_diagnostics[{row}].runner_diagnostics.initialization_semantics",
                runner.get("initialization_semantics"),
            )

    values = sorted({item["value"] for item in evidence})
    consistent = not invalid_sources and len(values) <= 1
    if not consistent:
        status = "inconsistent_declarations"
        value = None
    elif not values:
        status = "unverified_missing"
        value = None
    else:
        status = "recorded_consistent"
        value = values[0]
    return {
        "status": status,
        "value": value,
        "evidence": evidence,
        "invalid_sources": invalid_sources,
    }


def compare_forward_semantics(
    test_dataset: Any,
    reference_dataset: Any,
    *,
    test_smoke_summary: Mapping[str, Any] | None = None,
    reference_smoke_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare only actual recorded initialization semantics for the two pools."""
    test = _actual_initialization_semantics(test_dataset, smoke_summary=test_smoke_summary)
    reference = _actual_initialization_semantics(
        reference_dataset, smoke_summary=reference_smoke_summary
    )
    if test["status"] == "inconsistent_declarations" or reference["status"] == "inconsistent_declarations":
        status = "forward_semantics_mismatch"
        reason = "a pool contains conflicting or malformed actual initialization_semantics records"
    elif test["value"] is None and reference["value"] is None:
        status = "unverified_both_missing"
        reason = "both pools lack actual initialization_semantics records; comparison is limited to the historical forward"
    elif test["value"] is None or reference["value"] is None:
        status = "forward_semantics_mismatch"
        reason = "one pool records corrected forward semantics and the other has no actual semantics record"
    elif test["value"] != reference["value"]:
        status = "forward_semantics_mismatch"
        reason = "test and reference pools record different initialization semantics"
    else:
        status = "matched_recorded_semantics"
        reason = "test and reference pools record the same actual initialization semantics"
    return {"status": status, "test": test, "reference": reference, "reason": reason}


def inspect_fixed_endpoint_test(
    test_dataset: Any,
    reference_dataset: Any,
    *,
    test_smoke_summary: Mapping[str, Any] | None = None,
    reference_smoke_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit fixed-endpoint scope and exact coordinate reuse before loading weights."""
    test_attempts = tuple(test_dataset.attempts)
    reference_attempts = tuple(reference_dataset.attempts)
    attempt_count = len(test_attempts)
    if attempt_count < 1 or int(test_dataset.metadata.get("candidate_count", -1)) != attempt_count:
        raise ValueError("test attempts must match the dataset's fixed candidate-attempt count")
    test_ids = np.asarray(test_dataset.candidate_ids, dtype=np.int64)
    if len(np.unique(test_ids)) != len(test_ids):
        raise ValueError("test dataset candidate IDs must be unique within their local pool")
    theta = np.asarray(test_dataset.sampling_coordinates, dtype=np.float64)
    observations = np.asarray(test_dataset.observations, dtype=np.float32)
    if theta.shape != (len(test_ids), 11) or not np.isfinite(theta).all():
        raise ValueError("test success rows require finite complete 11D generating coordinates")
    if observations.shape != (len(test_ids), 100, 2) or not np.isfinite(observations).all():
        raise ValueError("test success rows require finite registered (100,2) Q-V observations")
    completed = {
        int(attempt["candidate_id"]): attempt
        for attempt in test_attempts if attempt.get("status") == "completed"
    }
    if set(completed) != set(test_ids.tolist()):
        raise ValueError("completed attempts do not match the test dataset success rows")
    rows_by_id = {int(i): row for i, row in zip(test_ids, theta, strict=True)}
    for candidate_id, attempt in completed.items():
        if not np.array_equal(
            np.asarray(attempt["sampling_coordinates_11d"], dtype=np.float64),
            rows_by_id[candidate_id],
        ):
            raise ValueError("test attempt coordinates differ from the successful dataset row")

    overlap = exact_attempt_coordinate_overlap(test_attempts, reference_attempts)
    context_equal, context_differences = _same_endpoint_context(
        test_dataset.native_condition, reference_dataset.native_condition
    )
    forward_semantics = compare_forward_semantics(
        test_dataset,
        reference_dataset,
        test_smoke_summary=test_smoke_summary,
        reference_smoke_summary=reference_smoke_summary,
    )
    query_equal = compare_qv_observations(
        np.asarray(test_dataset.measured_condition_qv, dtype=np.float32),
        np.asarray(reference_dataset.measured_condition_qv, dtype=np.float32),
    )["array_equal"]
    attempt_status_counts = _attempt_counts(test_attempts)
    success_count = len(test_ids)
    if forward_semantics["status"] == "forward_semantics_mismatch":
        status = "forward_semantics_mismatch"
    elif overlap["overlap_test_attempt_count"]:
        status = "independence_rejected_coordinate_overlap"
    elif not context_equal or not query_equal:
        status = "independence_rejected_context_mismatch"
    else:
        status = "independent_test_ready"
    return {
        "status": status,
        "attempt_denominator": attempt_count,
        "success_count": success_count,
        "failure_count": attempt_count - success_count,
        "success_fraction": success_count / attempt_count,
        "attempt_status_counts": attempt_status_counts,
        "failure_counts_by_status": {
            name: count for name, count in attempt_status_counts.items() if name != "completed"
        },
        "coordinate_overlap": overlap,
        "same_native_endpoint_declaration": context_equal,
        "native_context_difference_fields": context_differences,
        "native_context_comparison_note": (
            "Exact comparison of serialized endpoint declarations only; this does not "
            "certify equality of native P2D state arrays or source identity."
        ),
        "measured_query_matches_reference_dataset": query_equal,
        "forward_semantics_comparison": forward_semantics,
    }


def evaluate_fixed_endpoint_test(
    posterior: Any | None,
    test_dataset: Any,
    reference_dataset: Any,
    *,
    prior_report: dict[str, Any] | None,
    query_provenance: dict[str, Any],
    selected_model: dict[str, Any],
    shuffle_seed: int,
    pair_batch_size: int = 128,
    raw_posterior_domain: dict[str, Any] | None = None,
    test_dataset_path: str | None = None,
    reference_dataset_path: str | None = None,
    test_smoke_summary: Mapping[str, Any] | None = None,
    reference_smoke_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score all successful rows from a new, fixed-endpoint test attempt set."""
    audit = inspect_fixed_endpoint_test(
        test_dataset,
        reference_dataset,
        test_smoke_summary=test_smoke_summary,
        reference_smoke_summary=reference_smoke_summary,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "SBI_endpoint_conditioned",
        "evaluation_role": "fixed_endpoint_independent_test",
        **audit,
        "selection_frozen": True,
        "selected_model": dict(selected_model),
        "test_used_for_training": False,
        "test_used_for_model_selection": False,
        "test_preprocessing_fitted": False,
        "stored_test_train_validation_split_used": False,
        "test_dataset_path": test_dataset_path,
        "reference_dataset_path": reference_dataset_path,
        "success_conditioned_test_rows": True,
        "query_provenance": dict(query_provenance),
        "native_endpoint_condition": dict(test_dataset.native_condition),
        "parameter_truth_available": False,
        "synthetic_generating_coordinates_available": True,
        "verdict_emitted": False,
        "raw_posterior_domain": raw_posterior_domain,
        "limitations": [
            "Pairwise NLL applies only to successful test forwards; all failures remain in the attempt denominator.",
            "The test rows are solver-success-conditioned and do not establish calibration guarantees under the unconditional p_phys prior.",
            "Synthetic generating coordinates are available for this forward test; real cell parameter truth remains unavailable.",
            "This evaluation supports only the declared fixed endpoint and does not assess cross-endpoint generalization.",
            "If both pools lack actual initialization_semantics records, the result is unverified for forward equivalence and describes only the historical endpoint forward.",
        ],
    }
    if audit["status"] != "independent_test_ready":
        return report
    if posterior is None or prior_report is None:
        report["status"] = "independent_test_ready"
        return report

    test_ids = np.asarray(test_dataset.candidate_ids, dtype=np.int64)
    theta = np.asarray(test_dataset.sampling_coordinates, dtype=np.float64)
    observations = np.asarray(test_dataset.observations, dtype=np.float32)
    x = np.ascontiguousarray(observations.reshape(len(test_ids), 200), dtype=np.float32)
    paired = pairwise_negative_log_density(
        posterior, theta=theta, observations=x, candidate_ids=test_ids,
        batch_size=pair_batch_size,
    )
    shuffled_ids, shuffled_x = shuffled_condition_pairs(theta, x, test_ids, seed=shuffle_seed)
    shuffled = pairwise_negative_log_density(
        posterior, theta=theta, observations=shuffled_x, candidate_ids=test_ids,
        condition_candidate_ids=shuffled_ids, batch_size=pair_batch_size,
    )
    prior_nll = float(prior_report["prior_only_negative_log_density"])
    report["status"] = "independent_test_complete"
    report["prior_report"] = dict(prior_report)
    report["test"] = {
        "count": len(test_ids),
        "pairwise_nll": _nll_summary(paired),
        "condition_shuffled_baseline": {"seed": int(shuffle_seed), **_nll_summary(shuffled)},
        "prior_only_baseline": {
            "mean_negative_log_density": prior_nll,
            "count": len(test_ids),
            "note": "registered p_phys baseline; not conditioned on solver success",
        },
    }
    return report


def select_model_by_validation_nll(models: dict[str, dict[str, Any]]) -> str:
    return min(models, key=lambda name: (models[name]["validation_nll"]["mean"], name))


def compare_qv_observations(stored: Any, registered: Any) -> dict[str, Any]:
    stored, registered = np.asarray(stored), np.asarray(registered)
    if stored.shape != (100, 2) or registered.shape != (100, 2):
        raise ValueError("Q-V observations must both have shape (100,2)")
    if stored.dtype != np.float32 or registered.dtype != np.float32:
        raise ValueError("Q-V observations must be float32")
    if not np.isfinite(stored).all() or not np.isfinite(registered).all():
        raise ValueError("Q-V observations must be finite")
    delta = np.abs(stored.astype(float) - registered.astype(float))
    return {
        "array_equal": bool(np.array_equal(stored, registered)),
        "max_abs_diff": float(delta.max()),
        "different_value_count": int(np.count_nonzero(stored != registered)),
        "q0_event_verified": False,
    }


def load_query_provenance(dataset: Any, dataset_root: Path, source_qv_path: Path,
                          source_report_path: Path) -> dict[str, Any]:
    report = json.loads(source_report_path.read_text(encoding="utf-8"))
    native = dict(dataset.native_condition)
    if report.get("cell_id") != native.get("cell_id") or report.get(
        "nominal_checkpoint_cycles"
    ) != native.get("rpt_cycle"):
        raise ValueError("registered Q-V report does not match the endpoint cell/RPT")
    stored = dataset.measured_condition_qv
    registered = np.load(source_qv_path, allow_pickle=False)
    comparison = compare_qv_observations(stored, registered)
    if not comparison["array_equal"]:
        raise ValueError("stored query differs from registered Q-V; automatic replacement is forbidden")
    return {
        "observation_role": "stored Joule-adapted RPT200 Q-V posterior query",
        "stored_observation_path": dataset_root.as_posix() + "/measured_condition_qv.npy",
        "registered_observation_path": source_qv_path.as_posix(),
        "source_report_path": source_report_path.as_posix(),
        "source_member": report.get("source_member"),
        "cell_id": int(native["cell_id"]), "rpt_cycle": int(native["rpt_cycle"]),
        "source_phase": native.get("source_phase"),
        "array_equal_to_registered_observation": True,
        "max_abs_diff": comparison["max_abs_diff"],
        "source_identity_verified": bool(native.get("source_identity_verified", False)),
        "measured_q0_event_verified": bool(native.get("measured_q0_event_verified", False)),
        "source_matched": bool(native.get("source_matched", False)),
        "q0_event_verified": False,
    }


class _CountingPosterior(EndpointSbiPosterior):
    def _draw_columns(self, *args, **kwargs):
        result = super()._draw_columns(*args, **kwargs)
        self.rounds = getattr(self, "rounds", 0) + 1
        return result

    def _mask(self, draws):
        mask = super()._mask(draws)
        self.proposals = getattr(self, "proposals", 0) + int(mask.numel())
        self.accepted = getattr(self, "accepted", 0) + int(mask.sum().item())
        return mask


def raw_posterior_domain_report(posterior: EndpointSbiPosterior, observation: Any, *,
                                author_config: dict[str, Any], registered_config: dict[str, Any],
                                count: int, seed: int, max_time_s: float = 600.0):
    """Measure unfiltered flow leakage on one query before any box/domain rejection."""
    import torch

    values = np.asarray(observation, dtype=np.float32)
    if values.shape == (100, 2) and posterior.observation_dim == 200:
        values = values.reshape(200)
    else:
        values = values.reshape(-1)
    if values.shape != (posterior.observation_dim,) or not np.isfinite(values).all():
        raise ValueError("raw posterior query must be finite and match the trained input dimension")
    torch.manual_seed(seed)
    target_device = getattr(posterior, "device", "cpu")
    raw = posterior._posterior.sample_batched(
        (count,),
        torch.as_tensor(values.reshape(1, posterior.observation_dim)).to(target_device),
        reject_outside_prior=False, max_sampling_time=max_time_s,
        return_partial_on_timeout=False, show_progress_bars=False,
    )
    draws = raw.detach().cpu().numpy().reshape(-1, 11).astype(np.float64)
    if draws.shape != (count, 11):
        raise ValueError("raw flow sampler returned an unexpected number of samples")
    finite = np.isfinite(draws).all(axis=1)
    author_bounds = validate_prior(author_config)
    registered_bounds = validate_prior(registered_config)
    in_author_box = finite & np.all(
        (draws >= author_bounds[:, 0]) & (draws <= author_bounds[:, 1]), axis=1
    )
    in_registered_box = finite & np.all(
        (draws >= registered_bounds[:, 0]) & (draws <= registered_bounds[:, 1]), axis=1
    )
    physical = domain_diagnostics(draws, registered_config)
    joint = finite & np.asarray(physical["valid"], dtype=bool)

    def summary(mask):
        hits = int(np.asarray(mask, dtype=bool).sum())
        return {"count": hits, "sample_count": count, "proportion": hits / count}

    return {
        "status": "raw_flow_samples_complete", "seed": seed, "count": count,
        "sampling": "DirectPosterior.sample_batched(reject_outside_prior=False)",
        "finite": summary(finite), "author_box": summary(in_author_box),
        "registered_sampling_box": summary(in_registered_box),
        "joint_physical_domain": summary(joint),
        "rejection_applied": False,
    }


def bounded_posterior_draws(posterior: EndpointSbiPosterior, observation: Any, *, count: int, seed: int,
                            max_time_s: float = 600.0):
    import torch

    values = np.asarray(observation, dtype=np.float32)
    if values.shape == (100, 2) and posterior.observation_dim == 200:
        values = values.reshape(200)
    else:
        values = values.reshape(-1)
    if values.shape != (posterior.observation_dim,) or not np.isfinite(values).all():
        raise ValueError("posterior query must be finite and match the trained input dimension")
    torch.manual_seed(seed)
    posterior.rounds = posterior.proposals = posterior.accepted = 0
    try:
        draws = posterior.sample(
            (count,), x=torch.as_tensor(values), reject_outside_prior=True,
            max_sampling_time=max_time_s, show_progress_bars=False,
        ).detach().cpu().numpy().astype(float)
    except RuntimeError as exc:
        proposed, accepted = posterior.proposals, posterior.accepted
        return np.empty((0, 11)), {
            "status": "bounded_rejection_failed", "seed": seed, "requested_count": count,
            "proposals_drawn": proposed, "region_valid_proposals": accepted,
            "proposal_region_valid_fraction": accepted / proposed if proposed else None,
            "rounds_used": posterior.rounds, "overdraw": posterior._overdraw,
            "max_rounds": posterior._max_rounds, "max_sampling_time_s": max_time_s,
            "failure": str(exc),
        }
    if draws.shape != (count, 11) or not physical_domain_mask(draws, posterior._config).all():
        raise ValueError("bounded sampler returned malformed or physically invalid draws")
    proposed, accepted = posterior.proposals, posterior.accepted
    return draws, {
        "status": "bounded_rejection_complete", "seed": seed, "requested_count": count,
        "returned_valid_count": len(draws), "proposals_drawn": proposed,
        "region_valid_proposals": accepted,
        "proposal_region_valid_fraction": accepted / proposed if proposed else None,
        "rounds_used": posterior.rounds, "overdraw": posterior._overdraw,
        "max_rounds": posterior._max_rounds, "max_sampling_time_s": max_time_s,
    }


def deterministic_endpoint_seed(*, cell_id: int, rpt_cycle: int, base_seed: int = 0) -> int:
    """Return a stable 31-bit seed derived from a Joule MJ1 endpoint identity."""
    identity = (
        f"joule_mj1:cell={int(cell_id)}:rpt={int(rpt_cycle)}:base_seed={int(base_seed)}"
    ).encode("utf-8")
    digest = hashlib.sha256(identity).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def select_in_domain_medoid(
    draws: np.ndarray, *, prior_config: Mapping[str, Any]
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Select the prior-box-standardized geometric medoid from physical draws."""
    coordinates = np.asarray(draws)
    if coordinates.ndim != 2 or coordinates.shape[1] != 11 or coordinates.shape[0] < 1:
        raise ValueError(f"draws must have shape (K, 11) with K >= 1, got {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ValueError("draws must be finite and inside the joint physical domain")
    if not np.asarray(physical_domain_mask(coordinates, prior_config), dtype=bool).all():
        raise ValueError("draws contain coordinates outside the joint physical domain")

    parameters = prior_config["prior"]["parameters"]
    if len(parameters) != 11:
        raise ValueError(f"expected 11 registered prior parameters, got {len(parameters)}")
    lows = np.asarray([float(parameter["low"]) for parameter in parameters], dtype=np.float64)
    scales = np.asarray(
        [float(parameter["high"]) - float(parameter["low"]) for parameter in parameters],
        dtype=np.float64,
    )
    if not np.isfinite(lows).all() or not np.isfinite(scales).all() or np.any(scales <= 0.0):
        raise ValueError("registered prior box widths must be finite and positive")

    normalized = (coordinates - lows) / scales
    pairwise_distances = np.linalg.norm(normalized[:, None, :] - normalized[None, :, :], axis=2)
    selected_index = int(np.argmin(pairwise_distances.sum(axis=1)))
    report = {
        "selection_rule": "prior_box_standardized_l2_medoid",
        "candidate_count": int(coordinates.shape[0]),
        "selected_index": selected_index,
        "mean_l2_distance_normalized": float(pairwise_distances[selected_index].mean()),
    }
    return coordinates[selected_index].copy(), selected_index, report


def select_density_top_half_medoid(
    draws: np.ndarray, log_prob: np.ndarray, *, prior_config: Mapping[str, Any]
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Select the prior-standardized medoid among the highest-density half.

    Stable sorting makes ties deterministic and preserves the original particle
    index as the final tie breaker.
    """
    coordinates = np.asarray(draws)
    scores = np.asarray(log_prob, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 11 or coordinates.shape[0] < 2:
        raise ValueError("draws must have shape (K, 11) with K >= 2")
    if scores.shape != (len(coordinates),) or not np.isfinite(scores).all():
        raise ValueError("log_prob must contain one finite score per draw")
    if (
        not np.isfinite(coordinates).all()
        or not physical_domain_mask(coordinates, prior_config).all()
    ):
        raise ValueError("draws must be finite and inside the joint physical domain")
    order = np.argsort(-scores, kind="stable")
    top = order[: (len(order) + 1) // 2]
    selected, local_index, report = select_in_domain_medoid(
        coordinates[top], prior_config=prior_config
    )
    index = int(top[local_index])
    report.update(
        selection_rule="density_top_half_prior_box_standardized_l2_medoid",
        selected_index=index,
        candidate_count=len(draws),
        density_subset_count=len(top),
        selected_log_prob=float(scores[index]),
    )
    return selected, index, report


def capacity_features(theta: np.ndarray, accessible_fraction: float) -> np.ndarray:
    """Candidate coordinates, accessible liquid fraction and electrode capacity terms."""
    coordinates = np.asarray(theta, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 11:
        raise ValueError(f"theta must have shape (K, 11), got {coordinates.shape}")
    fraction = float(accessible_fraction)
    if not math.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise ValueError(
            f"accessible_fraction must lie in (0, 1], got {accessible_fraction!r}"
        )
    return np.column_stack(
        (
            coordinates,
            np.full(len(coordinates), fraction, dtype=np.float64),
            coordinates[:, 7] * coordinates[:, 9],
            coordinates[:, 8] * (1.0 - coordinates[:, 10]),
        )
    )


def select_capacity_weighted_medoid(
    draws: np.ndarray,
    predicted_capacity_ah: np.ndarray,
    *,
    prior_config: Mapping[str, Any],
    capacity_scale_ah: float = 0.005,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Select a medoid combining standardized parameter and predicted-capacity distance."""
    coordinates = np.asarray(draws)
    capacity = np.asarray(predicted_capacity_ah, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 11 or coordinates.shape[0] < 1:
        raise ValueError("draws must have shape (K, 11) with K >= 1")
    if capacity.shape != (len(coordinates),) or not np.isfinite(capacity).all():
        raise ValueError("predicted_capacity_ah must contain one finite value per draw")
    if not np.isfinite(capacity_scale_ah) or capacity_scale_ah <= 0:
        raise ValueError("capacity_scale_ah must be finite and positive")
    params = prior_config["prior"]["parameters"]
    lows = np.asarray([float(p["low"]) for p in params])
    widths = np.asarray([float(p["high"]) - float(p["low"]) for p in params])
    if (
        len(params) != 11
        or not np.isfinite(coordinates).all()
        or not np.isfinite(widths).all()
        or np.any(widths <= 0)
    ):
        raise ValueError("invalid coordinates or prior box")
    if not np.asarray(physical_domain_mask(coordinates, prior_config), dtype=bool).all():
        raise ValueError("draws contain coordinates outside the joint physical domain")
    normalized = (coordinates - lows) / widths
    dp = normalized[:, None, :] - normalized[None, :, :]
    dq = (capacity[:, None] - capacity[None, :]) / capacity_scale_ah
    distances = np.sqrt(np.sum(dp * dp, axis=2) + dq * dq)
    index = int(np.argmin(distances.sum(axis=1)))
    return (
        coordinates[index].copy(),
        index,
        {
            "selection_rule": "prior_box_standardized_l2_plus_capacity_l2_medoid",
            "candidate_count": int(len(coordinates)),
            "selected_index": index,
            "capacity_scale_ah": float(capacity_scale_ah),
            "mean_combined_distance": float(distances[index].mean()),
        },
    )


def select_capacity_anchored(
    draws: np.ndarray,
    predicted_capacity_ah: np.ndarray,
    *,
    q_query_ah: float,
    prior_config: Mapping[str, Any],
    predicted_sigma_ah: np.ndarray | None = None,
    q_42_bounded_ah: np.ndarray | None = None,
    v_at_q0_v: np.ndarray | None = None,
    root_42_feasible: np.ndarray | None = None,
    quantile_crossed_mask: np.ndarray | None = None,
    medoid_risk_gate_ah: float | None = None,
    medoid_dims: Sequence[int] | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Select the unique bounded posterior draw minimizing capacity-anchored risk (lexicographic tie-break)."""
    coordinates = np.asarray(draws, dtype=np.float64)
    capacity = np.asarray(predicted_capacity_ah, dtype=np.float64)
    q_query = float(q_query_ah)
    if coordinates.ndim != 2 or coordinates.shape[1] != 11 or coordinates.shape[0] < 1:
        raise ValueError("draws must have shape (K, 11) with K >= 1")
    if capacity.shape != (len(coordinates),) or not np.isfinite(capacity).all():
        raise ValueError("predicted_capacity_ah must contain one finite value per draw")
    if not math.isfinite(q_query) or q_query <= 0.0:
        raise ValueError("q_query_ah must be finite and positive")
    if not np.isfinite(coordinates).all():
        raise ValueError("draws must contain only finite coordinates")
    if not np.asarray(physical_domain_mask(coordinates, prior_config), dtype=bool).all():
        raise ValueError("draws contain coordinates outside the joint physical domain")
    residuals = capacity - q_query
    abs_residuals = np.abs(residuals)
    sigma: np.ndarray | None = None
    q42: np.ndarray | None = None
    v0_arr: np.ndarray | None = None
    r42_arr: np.ndarray | None = None
    crossed: np.ndarray | None = None
    if quantile_crossed_mask is not None:
        crossed = np.asarray(quantile_crossed_mask, dtype=bool)
        if crossed.shape != (len(coordinates),):
            raise ValueError("quantile_crossed_mask must contain one boolean per draw")
        if bool(crossed.all()):
            raise ValueError(
                "all posterior draws exhibited quantile crossing (q90 < q10); selection failed closed"
            )
    if predicted_sigma_ah is not None:
        sigma = np.asarray(predicted_sigma_ah, dtype=np.float64)
        valid_sig = np.ones(len(coordinates), dtype=bool) if crossed is None else (~crossed)
        if (
            sigma.shape != (len(coordinates),)
            or not np.isfinite(sigma[valid_sig]).all()
            or np.any(sigma[valid_sig] < 0.0)
        ):
            raise ValueError(
                "predicted_sigma_ah must contain one finite nonnegative value per non-crossing draw"
            )
    if q_42_bounded_ah is not None:
        q42 = np.asarray(q_42_bounded_ah, dtype=np.float64)
        if q42.shape != (len(coordinates),) or not np.isfinite(q42).all():
            raise ValueError("q_42_bounded_ah must contain one finite value per draw")
    if v_at_q0_v is not None:
        v0_arr = np.asarray(v_at_q0_v, dtype=np.float64)
        if v0_arr.shape != (len(coordinates),) or not np.isfinite(v0_arr).all():
            raise ValueError("v_at_q0_v must contain one finite value per draw")
    if root_42_feasible is not None:
        r42_arr = np.asarray(root_42_feasible, dtype=bool)
        if r42_arr.shape != (len(coordinates),):
            raise ValueError("root_42_feasible must contain one boolean per draw")
    if medoid_risk_gate_ah is not None and (
        not math.isfinite(float(medoid_risk_gate_ah)) or float(medoid_risk_gate_ah) <= 0.0
    ):
        raise ValueError("medoid_risk_gate_ah must be finite and positive when provided")

    valid_mask = np.ones(len(coordinates), dtype=bool) if crossed is None else (~crossed)
    scores: np.ndarray
    if sigma is not None and q42 is not None:
        scores = np.where(
            valid_mask, np.square(residuals) + np.square(sigma) + np.square(q42), np.inf
        )
        selection_rule = "capacity_anchored_mmse_full_charge_risk_argmin"
    elif sigma is not None:
        scores = np.where(valid_mask, np.square(residuals) + np.square(sigma), np.inf)
        selection_rule = "capacity_anchored_mmse_risk_argmin"
    elif q42 is not None:
        scores = np.where(valid_mask, np.square(residuals) + np.square(q42), np.inf)
        selection_rule = "capacity_anchored_full_charge_risk_argmin"
    else:
        scores = np.where(valid_mask, abs_residuals, np.inf)
        selection_rule = "capacity_anchored_surrogate_residual_argmin"

    medoid_eligible_count: int | None = None
    medoid_fallback_used: bool | None = None
    selected_medoid_mean_l2: float | None = None
    resolved_medoid_dims: tuple[int, ...] | None = None
    if medoid_risk_gate_ah is not None and (sigma is not None or q42 is not None):
        risk_ah = np.sqrt(scores)
        params = prior_config["prior"]["parameters"]
        lows = np.asarray([float(p["low"]) for p in params], dtype=np.float64)
        widths = np.asarray([float(p["high"]) - float(p["low"]) for p in params], dtype=np.float64)
        if len(params) != 11 or not np.isfinite(widths).all() or np.any(widths <= 0.0):
            raise ValueError("invalid prior box for standardized medoid")
        if medoid_dims is not None:
            dims_list = [int(d) for d in medoid_dims]
            if (
                not dims_list
                or len(set(dims_list)) != len(dims_list)
                or any(d < 0 or d >= 11 for d in dims_list)
            ):
                raise ValueError("medoid_dims must contain distinct indices in 0..10")
            resolved_medoid_dims = tuple(dims_list)
        normalized = (coordinates - lows) / widths
        sub = normalized if resolved_medoid_dims is None else normalized[:, list(resolved_medoid_dims)]
        dp = sub[:, None, :] - sub[None, :, :]
        centrality = np.sqrt(np.sum(dp * dp, axis=2)).mean(axis=1)
        eligible = np.flatnonzero(valid_mask & (risk_ah < float(medoid_risk_gate_ah)))
        medoid_eligible_count = int(len(eligible))
        if len(eligible) > 0:
            medoid_fallback_used = False
            local_best = int(np.argmin(centrality[eligible]))
            index = int(eligible[local_best])
            selection_rule = (
                f"capacity_anchored_mmse_full_charge_option_h_4d_medoid_{str(round(float(medoid_risk_gate_ah) * 1000.0, 2)).rstrip('0').rstrip('.').replace('.', 'p')}mah"
                if resolved_medoid_dims == (7, 8, 9, 10)
                else "capacity_anchored_mmse_full_charge_medoid_3p5mah"
            )
        else:
            medoid_fallback_used = True
            index = int(np.argmin(scores))
            selection_rule = (
                "capacity_anchored_mmse_full_charge_option_h_4d_medoid_fallback_argmin"
                if resolved_medoid_dims == (7, 8, 9, 10)
                else "capacity_anchored_mmse_full_charge_medoid_fallback_argmin"
            )
        selected_medoid_mean_l2 = float(centrality[index])
    else:
        index = int(np.argmin(scores))

    cap_min = float(np.min(capacity))
    cap_max = float(np.max(capacity))
    report: dict[str, Any] = {
        "selection_rule": selection_rule,
        "candidate_count": int(len(coordinates)),
        "selected_index": index,
        "q_query_ah": q_query,
        "selected_predicted_capacity_ah": float(capacity[index]),
        "selected_predicted_residual_ah": float(residuals[index]),
        "predicted_capacity_min_ah": cap_min,
        "predicted_capacity_max_ah": cap_max,
        "q_query_within_predicted_range": bool(cap_min <= q_query <= cap_max),
        "within_5mah_count": int(np.sum(abs_residuals < 0.005)),
        "draw0_predicted_capacity_ah": float(capacity[0]),
        "draw0_predicted_residual_ah": float(residuals[0]),
        "draw0_sampling_coordinates_11d": [float(v) for v in coordinates[0]],
    }
    if crossed is not None:
        report["quantile_crossed_count"] = int(np.sum(crossed))
        report["draw0_quantile_crossed"] = bool(crossed[0])
    if medoid_risk_gate_ah is not None:
        report["medoid_risk_gate_ah"] = float(medoid_risk_gate_ah)
        report["medoid_eligible_count"] = medoid_eligible_count
        report["medoid_fallback_used"] = medoid_fallback_used
        report["selected_medoid_mean_l2_distance"] = selected_medoid_mean_l2
        if resolved_medoid_dims is not None:
            report["medoid_dims"] = list(resolved_medoid_dims)
    if sigma is not None:
        valid_sig_vals = sigma[valid_mask]
        report.update(
            {
                "selected_predicted_sigma_ah": float(sigma[index]),
                "selected_mmse_score_ah2": float(scores[index]),
                "selected_risk_ah": float(math.sqrt(scores[index])),
                "draw0_predicted_sigma_ah": (
                    None if (crossed is not None and bool(crossed[0])) else float(sigma[0])
                ),
                "draw0_mmse_score_ah2": (
                    None if (crossed is not None and bool(crossed[0])) else float(scores[0])
                ),
                "predicted_sigma_min_ah": float(np.min(valid_sig_vals)),
                "predicted_sigma_max_ah": float(np.max(valid_sig_vals)),
            }
        )
    if q42 is not None:
        report.update(
            {
                "selected_q_42_bounded_ah": float(q42[index]),
                "draw0_q_42_bounded_ah": float(q42[0]),
                "q_42_bounded_min_ah": float(np.min(q42)),
                "q_42_bounded_max_ah": float(np.max(q42)),
                "within_5mah_and_q42_5mah_count": int(
                    np.sum(valid_mask & (abs_residuals < 0.005) & (np.abs(q42) < 0.005))
                ),
            }
        )
    if sigma is not None or q42 is not None:
        report["selected_risk_terms_ah2"] = {
            "residual_sq_ah2": float(residuals[index] ** 2),
            "sigma_sq_ah2": None if sigma is None else float(sigma[index] ** 2),
            "q_42_sq_ah2": None if q42 is None else float(q42[index] ** 2),
        }
    if v0_arr is not None:
        report["selected_v_at_q0_v"] = float(v0_arr[index])
        report["draw0_v_at_q0_v"] = float(v0_arr[0])
    if r42_arr is not None:
        report["selected_root_42_feasible"] = bool(r42_arr[index])
        report["draw0_root_42_feasible"] = bool(r42_arr[0])
    return coordinates[index].copy(), index, report


def build_draw0_candidate_document(theta: Any, *, prior_config: dict[str, Any],
                                   selected_model: dict[str, Any],
                                   query_provenance: dict[str, Any]) -> dict[str, Any]:
    candidate = decode_endpoint_11d_candidate(theta, prior_config=prior_config)
    return {
        "schema_version": 1,
        "purpose": "endpoint_rpt200_qv_conditioned_11d_candidate",
        "cell_id": query_provenance["cell_id"], "rpt_cycle": query_provenance["rpt_cycle"],
        "draw_index": 0,
        "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
        "source": {
            "model_name": selected_model["name"],
            "posterior_artifact_dir": selected_model["artifact_dir"],
            "posterior_weights_path": selected_model["weight_path"],
            "validation_negative_log_density": selected_model[
                "validation_negative_log_density"
            ],
            "selection_evidence_path": selected_model["selection_evidence_path"],
        },
        "selected_model": selected_model,
        "query_provenance": query_provenance,
        "source_identity_verified": query_provenance["source_identity_verified"],
        "measured_q0_event_verified": query_provenance["measured_q0_event_verified"],
        "source_matched": query_provenance["source_matched"],
        "parameter_truth_available": False, "verdict_emitted": False,
    }


def publish_evaluation(output_dir: Path, report: dict[str, Any], candidate: dict[str, Any] | None):
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}_staging_", dir=output_dir.parent) as tmp:
        stage = Path(tmp)
        for name, payload in (("evaluation_report.json", report), ("draw0_candidate.json", candidate)):
            if payload is not None:
                temporary = stage / f".{name}.pending"
                temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
                os.replace(temporary, stage / name)
        if report.get("evaluation_role") == "fixed_endpoint_independent_test":
            readme = (
                "# Endpoint SBI independent test\n\n"
                "This is a fixed-model, fixed-endpoint test report. It uses all successful "
                "test forwards as test rows and retains every failed attempt in the denominator. "
                "The test dataset's stored train/validation split is ignored; no fitting, model "
                "selection, or preprocessing fit occurs here. Synthetic generating coordinates "
                "are known for this forward test, while real cell parameter truth and scientific "
                "acceptance remain unavailable. See `evaluation_report.json` for NLL, prior and "
                "condition-shuffled baselines, query provenance, and exact coordinate-overlap audit.\n"
            )
        else:
            readme = (
                "# Endpoint SBI evaluation\n\n"
                "Complete-pair train/validation NLL comparison, prior and shuffled-condition baselines, "
                "domain/rejection diagnostics, and (when sampling succeeds) the draw-index-zero query "
                "candidate. Descriptive only; no parameter truth or scientific verdict is available.\n"
            )
        (stage / "README.md").write_text(readme, encoding="utf-8")
        stage.rename(output_dir)
