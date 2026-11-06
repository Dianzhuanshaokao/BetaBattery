"""Engineering release gate for the Joule-adapted 7D SNPE-C trainer.

Passing this gate does not make parameters correct, identifiable, or a blind
test of the Joule cells. ``scientific_acceptance`` stays false. The registered
fixed-last-epoch method remains the default; early stopping is opt-in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import time
from typing import Any, Callable

import numpy as np


MIN_TRAIN_CANDIDATES = 32
MIN_VALIDATION_CANDIDATES = 8
MAX_VALIDATION_MINUS_TRAIN_NATS = 5.0
EARLY_STOP_PATIENCE = 20
EARLY_STOP_PATIENCE_MIN = 5
EARLY_STOP_PATIENCE_MAX = 30
MIN_WEIGHT_DECAY = 1e-4
REDUCED_CAPACITY_BELOW_TRAIN = 64
FULL_CAPACITY_MIN_TRAIN = 128
MAX_HIDDEN_FEATURES_BELOW_FULL = 32
MAX_TRANSFORMS_BELOW_FULL = 3
MAX_EMBEDDING_HIDDENS_BELOW_FULL = 32
EXCLUDED_GENERATOR_FINGERPRINTS = ("40196_legacy_voltage_format_g",)


def capacity_limits(n_train: int) -> dict[str, Any]:
    """Return the width cap for a distinct training-candidate count.

    The registered 128/5 network is allowed only at 128 or more distinct
    training candidates. Counts below that, including the 64–127 band, use
    the reduced width. There is no third width.
    """
    if isinstance(n_train, bool) or not isinstance(n_train, (int, np.integer)):
        raise TypeError("n_train must be an integer")
    if int(n_train) < 1:
        raise ValueError("n_train must be positive")
    n_train = int(n_train)
    if n_train >= FULL_CAPACITY_MIN_TRAIN:
        return {
            "n_train": n_train,
            "capacity_band": "registered_full",
            "hidden_features": 128,
            "num_transforms": 5,
            "embedding_num_hiddens": 128,
            "full_capacity": True,
        }
    band = "reduced" if n_train < REDUCED_CAPACITY_BELOW_TRAIN else "reduced_until_full_evidence"
    return {
        "n_train": n_train,
        "capacity_band": band,
        "hidden_features": MAX_HIDDEN_FEATURES_BELOW_FULL,
        "num_transforms": MAX_TRANSFORMS_BELOW_FULL,
        "embedding_num_hiddens": MAX_EMBEDDING_HIDDENS_BELOW_FULL,
        "full_capacity": False,
    }


def scheduled_network_recipe(recipe: Mapping[str, Any], n_train: int) -> dict[str, Any]:
    """Copy a recipe and replace only the three scheduled widths."""
    if not isinstance(recipe, Mapping):
        raise TypeError("network recipe must be a mapping")
    embedding = recipe.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("network recipe embedding must be a mapping")
    limits = capacity_limits(n_train)
    scheduled = dict(recipe)
    scheduled_embedding = dict(embedding)
    scheduled_embedding["num_hiddens"] = limits["embedding_num_hiddens"]
    scheduled["hidden_features"] = limits["hidden_features"]
    scheduled["num_transforms"] = limits["num_transforms"]
    scheduled["embedding"] = scheduled_embedding
    return scheduled


def nll_gap_report(train_nll: float, validation_nll: float) -> dict[str, Any]:
    """Compare one external-validation NLL with the paired training NLL."""
    train = float(train_nll)
    validation = float(validation_nll)
    gap = validation - train
    finite = math.isfinite(train) and math.isfinite(validation) and math.isfinite(gap)
    return {
        "train_nll": train,
        "external_validation_nll": validation,
        "gap_nats": gap,
        "max_validation_minus_train_nats": MAX_VALIDATION_MINUS_TRAIN_NATS,
        "within_cap": bool(finite and gap <= MAX_VALIDATION_MINUS_TRAIN_NATS),
        "scientific_acceptance": False,
    }


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


def release_precheck(record: Mapping[str, Any]) -> dict[str, Any]:
    """Check sample size, split, capacity, and regularization before training."""
    reasons: list[str] = []
    train_ids = record.get("train_candidate_ids")
    validation_ids = record.get("validation_candidate_ids")
    if not isinstance(train_ids, Sequence) or isinstance(train_ids, (str, bytes)):
        train_ids = []
        reasons.append("empty_split")
    if not isinstance(validation_ids, Sequence) or isinstance(validation_ids, (str, bytes)):
        validation_ids = []
        if "empty_split" not in reasons:
            reasons.append("empty_split")
    train_set = set(train_ids)
    validation_set = set(validation_ids)
    if not train_ids or not validation_ids:
        if "empty_split" not in reasons:
            reasons.append("empty_split")
    if train_set & validation_set:
        reasons.append("train_validation_overlap")
    if len(train_set) < MIN_TRAIN_CANDIDATES:
        reasons.append("train_candidate_count")
    if len(validation_set) < MIN_VALIDATION_CANDIDATES:
        reasons.append("validation_candidate_count")
    if record.get("augmentation_after_split") is not True:
        reasons.append("augmentation_order")
    fingerprints = record.get("generator_fingerprints")
    if (
        not isinstance(fingerprints, Sequence)
        or isinstance(fingerprints, (str, bytes))
        or len(fingerprints) < 1
        or len(set(fingerprints)) != 1
        or not isinstance(fingerprints[0], str)
        or not fingerprints[0].strip()
    ):
        reasons.append("generator_fingerprint")
        fingerprint = None
    else:
        fingerprint = fingerprints[0]
    excluded = record.get("excluded_generator_fingerprints", EXCLUDED_GENERATOR_FINGERPRINTS)
    if fingerprint is not None and fingerprint in set(excluded):
        reasons.append("excluded_generator_fingerprint")
    if record.get("failure_selection_effect_recorded") is not True:
        reasons.append("failure_selection_effect")
    if record.get("z_score_fit_on_train_only") is not True:
        reasons.append("z_score_scope")
    if record.get("early_stopping_enabled") is not True:
        reasons.append("early_stopping")
    patience = record.get("early_stop_patience")
    if (
        isinstance(patience, bool)
        or not isinstance(patience, (int, np.integer))
        or not EARLY_STOP_PATIENCE_MIN <= int(patience) <= EARLY_STOP_PATIENCE_MAX
    ):
        reasons.append("early_stop_patience")
    weight_decay = record.get("weight_decay")
    if not _finite_number(weight_decay) or float(weight_decay) < MIN_WEIGHT_DECAY:
        reasons.append("weight_decay")
    limits = capacity_limits(max(len(train_set), 1))
    hidden = record.get("hidden_features")
    transforms = record.get("num_transforms")
    embedding = record.get("embedding_num_hiddens")
    if not _finite_number(hidden) or int(hidden) > limits["hidden_features"]:
        reasons.append("hidden_features")
    if not _finite_number(transforms) or int(transforms) > limits["num_transforms"]:
        reasons.append("num_transforms")
    if not _finite_number(embedding) or int(embedding) > limits["embedding_num_hiddens"]:
        reasons.append("embedding_num_hiddens")
    return _release_shell(
        training_release_allowed=not reasons,
        reasons=reasons,
        extra={
            "stage": "precheck",
            "capacity_limits": {
                key: limits[key]
                for key in (
                    "capacity_band", "hidden_features", "num_transforms",
                    "embedding_num_hiddens", "full_capacity",
                )
            },
            "distinct_train_candidates": len(train_set),
            "distinct_validation_candidates": len(validation_set),
        },
    )


def evaluate_training_release(record: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the precheck and the selected-epoch validation-gap cap."""
    precheck = release_precheck(record)
    reasons = list(precheck["reasons"])
    if record.get("early_stopping_enabled") is True:
        selected_epoch = record.get("selected_epoch")
        if (
            isinstance(selected_epoch, bool)
            or not isinstance(selected_epoch, (int, np.integer))
            or int(selected_epoch) < 2
        ):
            reasons.append("validation_improvement")
    train_nll = record.get("selected_train_nll")
    validation_nll = record.get("selected_validation_nll")
    gap = None
    if not _finite_number(train_nll) or not _finite_number(validation_nll):
        reasons.append("validation_nll_gap")
    else:
        gap = nll_gap_report(float(train_nll), float(validation_nll))
        if gap["within_cap"] is not True:
            reasons.append("validation_nll_gap")
    return _release_shell(
        training_release_allowed=not reasons,
        reasons=reasons,
        extra={
            "stage": "selected_epoch",
            "precheck_passed": precheck["training_release_allowed"],
            "nll_gap": gap,
            "distinct_train_candidates": precheck["distinct_train_candidates"],
            "distinct_validation_candidates": precheck["distinct_validation_candidates"],
            "capacity_limits": precheck["capacity_limits"],
        },
    )


def release_record_from_payload(
    payload: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    selected_train_nll: float | None = None,
    selected_validation_nll: float | None = None,
    selected_epoch: int | None = None,
) -> dict[str, Any]:
    """Build the gate record from the trainer contract and one loaded manifest."""
    hyper = payload.get("training_hyperparameters")
    recipe = payload.get("network_recipe")
    if not isinstance(hyper, Mapping) or not isinstance(recipe, Mapping):
        raise ValueError("training payload is missing hyperparameters or the network recipe")
    embedding = recipe.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("network recipe embedding must be a mapping")
    n_train = len(policy["train_candidate_ids"])
    if hyper.get("use_capacity_schedule") is True:
        limits = capacity_limits(n_train)
        hidden = limits["hidden_features"]
        transforms = limits["num_transforms"]
        embedding_hiddens = limits["embedding_num_hiddens"]
    else:
        hidden = recipe.get("hidden_features")
        transforms = recipe.get("num_transforms")
        embedding_hiddens = embedding.get("num_hiddens")
    effect = None if manifest is None else manifest.get("failure_selection_effect")
    recorded = (
        isinstance(effect, Mapping)
        and effect.get("selection_conditioned_on_success") is True
        and "failed_candidate_ids" in effect
    )
    release = payload.get("training_release", {})
    excluded = EXCLUDED_GENERATOR_FINGERPRINTS
    if isinstance(release, Mapping) and release.get("excluded_generator_fingerprints") is not None:
        excluded = tuple(release["excluded_generator_fingerprints"])
    return {
        "train_candidate_ids": list(policy["train_candidate_ids"]),
        "validation_candidate_ids": list(policy["validation_candidate_ids"]),
        "augmentation_after_split": True,
        "generator_fingerprints": [policy["generator_fingerprint"]],
        "excluded_generator_fingerprints": list(excluded),
        "failure_selection_effect_recorded": recorded,
        "z_score_fit_on_train_only": (
            recipe.get("z_score_theta") == "independent" and recipe.get("z_score_x") == "none"
        ),
        "early_stopping_enabled": hyper.get("restore_best_validation_epoch") is True,
        "early_stop_patience": hyper.get("early_stop_patience"),
        "weight_decay": hyper.get("weight_decay"),
        "hidden_features": hidden,
        "num_transforms": transforms,
        "embedding_num_hiddens": embedding_hiddens,
        "selected_train_nll": selected_train_nll,
        "selected_validation_nll": selected_validation_nll,
        "selected_epoch": selected_epoch,
    }


def enforce_training_release_precheck(
    payload: Mapping[str, Any],
    policy: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Refuse optimizer startup when the caller asked for the release precheck."""
    report = release_precheck(
        release_record_from_payload(payload, policy, manifest=manifest)
    )
    if report["training_release_allowed"] is not True:
        raise PermissionError(
            "training release precheck refused: " + ",".join(report["reasons"])
        )
    return report


def run_release_epoch_loop(
    train_one_epoch: Callable[[], None],
    evaluate: Callable[[], tuple[float, float]],
    *,
    epochs: int,
    patience: int,
    steps_per_epoch: int,
    capture_state: Callable[[], Any],
    restore_state: Callable[[Any], None],
    on_epoch: Callable[[Mapping[str, Any]], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Train until patience expires and restore the lowest validation NLL.

    A later epoch replaces the saved state only when its validation NLL is
    strictly smaller. The returned index points at that saved epoch.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if (
        isinstance(patience, bool)
        or not isinstance(patience, int)
        or not EARLY_STOP_PATIENCE_MIN <= patience <= EARLY_STOP_PATIENCE_MAX
    ):
        raise ValueError("early stopping patience must be an integer from 5 to 30")
    if isinstance(steps_per_epoch, bool) or not isinstance(steps_per_epoch, int) or steps_per_epoch < 1:
        raise ValueError("steps_per_epoch must be a positive integer")
    now = time.perf_counter if clock is None else clock
    best_val = math.inf
    best_state = None
    best_index = None
    wait = 0
    records: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        started = now()
        train_one_epoch()
        train_nll, validation_nll = evaluate()
        if not _finite_number(train_nll) or not _finite_number(validation_nll):
            raise ValueError("release epoch NLL must be finite")
        record = {
            "epoch": epoch,
            "epochs": epochs,
            "train_nll": float(train_nll),
            "external_validation_nll": float(validation_nll),
            "elapsed_seconds": float(now() - started),
            "optimizer_steps": epoch * steps_per_epoch,
        }
        records.append(record)
        if on_epoch is not None:
            on_epoch(dict(record))
        if float(validation_nll) < best_val:
            best_val = float(validation_nll)
            best_state = capture_state()
            best_index = len(records) - 1
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is None or best_index is None:
        raise RuntimeError("release epoch loop captured no validation minimum")
    restore_state(best_state)
    return records, best_index


def _release_shell(*, training_release_allowed: bool, reasons: list[str], extra: Mapping[str, Any]) -> dict[str, Any]:
    report = {
        "training_release_allowed": training_release_allowed,
        "reasons": list(reasons),
        "scientific_acceptance": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "dataset_identity": "joule_adapted",
        "joule_parameter_truth_available": False,
    }
    report.update(dict(extra))
    return report
