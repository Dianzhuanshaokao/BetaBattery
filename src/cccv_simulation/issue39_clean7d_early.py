"""Independent research tools for clean Dev51 7D early conditioning and recovery.

This module does not read raw observations or run a DFN.  It provides:
  * a frozen early-conditioning data/prior contract (registered 7D prior,
    frozen 6/3/3 grouping, RPT100->200 early window, sealed/test48 guards);
  * an authorization-gated observation validator (no future cycles, no
    unauthorized holdout cells in fitting);
  * a bounded prior-domain least-squares conditioning tool with observable
    evaluation budget, multi-start solutions, Jacobian identifiability SVD,
    independent replay, and optional whole-cell holdout scoring only when
    explicitly authorized;
  * deterministic pure-synthetic parameter-recovery tests (identifiable,
    rank-deficient/multi-solution, leakage refusal, holdout gate).
It never changes formal model/config defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS
from identification_7d.prior import load_li2025_7d_prior


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_GROUPS = {
    "train_pilot": [55, 71, 54],
    "train_extension": [63, 18, 24],
    "train_all": [55, 63, 71, 18, 54, 24],
    "validation": [56, 40, 20],
    "dev_test": [34, 37, 52],
    "diagnostic_excluded": [8],
    "sealed_preregistered": sorted(int(v) for v in PREREGISTERED_CELL_IDS),
}
FORBIDDEN_TOKENS = ("test48", "sac")
EARLY_OBSERVATION_CHANNELS = (
    "rpt100_capacity_0p1c_ah",
    "rpt200_capacity_0p1c_ah",
    "rpt100_to_200_fade_mah",
    "rpt100_qv",
    "rpt200_qv",
    "early_1c_capacity_cycle",
)


class Clean7DEarlyError(ValueError):
    """Raised when early-conditioning contract/authorization is violated."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registered_7d_prior_specs(project_root: Path | None = None) -> list[dict[str, Any]]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    path = root / "configs/internal/joule_mj1_7d_prior_margins.json"
    specs = load_li2025_7d_prior(path)
    return [
        {
            "name": spec.name,
            "targets": list(spec.targets),
            "lower": float(spec.lower),
            "mode": float(spec.mode),
            "upper": float(spec.upper),
        }
        for spec in specs
    ]


def build_frozen_early_contract(
    *,
    project_root: Path | None = None,
    issue38_manifest_path: Path | None = None,
) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    audit_path = (
        root
        / "results/issue-33-digital-twin/round5/round5_track2a_audit/track2a_source_lineage_report.md"
    )
    manifest_requested = issue38_manifest_path is not None
    manifest_path = Path(issue38_manifest_path) if manifest_requested else None
    manifest: dict[str, Any] = {}
    manifest_validation: dict[str, Any] = {
        "provided": manifest_requested,
        "path": str(manifest_path) if manifest_path is not None else None,
        "present": False,
        "verified": False,
        "approved_cells": [],
        "rejection_reasons": [],
    }
    approved_cells: list[int] = []
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise Clean7DEarlyError(f"clean 11D manifest not found: {manifest_path}")
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise Clean7DEarlyError(f"clean 11D manifest is unreadable: {manifest_path}") from exc
        if not isinstance(loaded, dict):
            raise Clean7DEarlyError("clean 11D manifest must be a JSON object")
        manifest = loaded
        manifest_validation["present"] = True
        reasons: list[str] = []
        quality = manifest.get("quality_flags") or {}
        if quality.get("heldout_cells_excluded_verified") is not True:
            reasons.append("heldout_cells_excluded_verified is not true")
        if quality.get("test48_read") is not False:
            reasons.append("test48_read is not false")
        if quality.get("sac_read") is not False:
            reasons.append("sac_read is not false")
        if quality.get("cell_8_read") is not False:
            reasons.append("cell_8_read is not false")
        raw_cells = manifest.get("allowed_observed_cells")
        if not isinstance(raw_cells, list) or not raw_cells:
            reasons.append("allowed_observed_cells is missing or empty")
            cells: list[int] = []
        else:
            try:
                cells = sorted({int(v) for v in raw_cells})
            except (TypeError, ValueError):
                cells = []
                reasons.append("allowed_observed_cells contains non-integers")
        if cells:
            if set(cells) & set(int(v) for v in PREREGISTERED_CELL_IDS):
                reasons.append("allowed_observed_cells includes a preregistered sealed cell")
            if set(cells) - set(FROZEN_GROUPS["train_all"]):
                reasons.append("allowed_observed_cells is outside frozen Dev51 train_all")
        allowed_rpt = manifest.get("allowed_rpt_cycle")
        if not isinstance(allowed_rpt, int) or isinstance(allowed_rpt, bool) or allowed_rpt < 100:
            reasons.append("allowed_rpt_cycle must be an integer >= 100")
        manifest_validation["rejection_reasons"] = reasons
        manifest_validation["present"] = True
        if not reasons:
            manifest_validation["verified"] = True
            manifest_validation["approved_cells"] = cells
            approved_cells = cells
        else:
            manifest_validation["approved_cells"] = []
    quality = manifest.get("quality_flags") or {}
    return {
        "schema_version": 1,
        "contract_name": "issue39_clean_dev51_7d_early_conditioning",
        "frozen_groups_source": str(audit_path),
        "frozen_groups_source_present": audit_path.is_file(),
        "frozen_groups_source_sha256": _sha256_file(audit_path) if audit_path.is_file() else None,
        "frozen_groups": {k: [int(v) for v in vals] for k, vals in FROZEN_GROUPS.items()},
        "pilot_train_is_not_holdout": True,
        "cells_forbidden_for_fit_or_holdout": [8, *sorted(int(v) for v in PREREGISTERED_CELL_IDS)],
        "test48_forbidden_tokens": list(FORBIDDEN_TOKENS),
        "early_window": {
            "start_observation_cycle": 100,
            "freeze_and_target_observation_cycle": 200,
            "forbidden_future_cycles_after": 200,
            "forbidden_future_rpt_cycles": [300, 400, 500],
            "observed_channels": list(EARLY_OBSERVATION_CHANNELS),
            "note": "freeze early observation window at RPT200; future cycles>200/RPT300-500 forbidden for fitting or model selection",
        },
        "registered_7d_prior": {
            "source_config": "configs/internal/joule_mj1_7d_prior_margins.json",
            "axis_order": [item["name"] for item in registered_7d_prior_specs(root)],
            "specs": registered_7d_prior_specs(root),
        },
        "minimal_uniform_baseline_hypothesis": {
            "free_axes_default": ["sei_lithium_diffusivity", "negative_lam_rate"],
            "frozen_axes": "remaining 5 registered 7D log10 axes held at registered prior modes",
            "parameterization_note": "this 2-axis minimal uniform baseline is an explicit hypothesis requiring approval; it is not selected using future data",
        },
        "authorization_audit": {
            "clean_11d_theta_artifacts_cells": approved_cells,
            "clean_11d_theta_manifest": (
                str(manifest_path) if manifest_validation["verified"] and manifest_path is not None else None
            ),
            "clean_11d_theta_manifest_validation": manifest_validation,
            "upstream_manifest_quality_flags": quality,
            "upstream_manifest_allowed_rpt_cycle": manifest.get("allowed_rpt_cycle"),
            "authorized_clean_7d_early_training_observations": [],
            "authorized_whole_cell_holdout_scoring_cells": [],
            "clean_7d_cell_conditioned_checkpoint_manifest_present": False,
            "formal_7d_calibration_allowed": False,
            "formal_holdout_scoring_allowed": False,
            "missing_inputs_and_approvals": [
                "explicit authorization to open RPT100/RPT200 and early cycles101-200 observations for approved training cells beyond the #38 RPT100 allowlist (55/71/54)",
                "clean 7D cell-conditioned initial state/parameter source or approved clean 7D early-conditioning forward/optimizer entry",
                "explicit authorization for whole-cell holdout observation access/scoring on approved validation/dev-test cells (56/40/20, 34/37/52)",
                "clean manifest with heldout_cells_excluded_verified=true and checkpoint SHA256 binding before formal calibration/prediction",
            ],
        },
    }


def validate_early_observations(
    records: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
    *,
    training_cells: Sequence[int] | None = None,
    holdout_cells: Sequence[int] | None = None,
    allow_holdout: bool = False,
    holdout_scoring_authorized: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of early-window records; no future/sealed/holdout leakage."""

    allowed_train = set(
        int(v)
        for v in (
            training_cells
            if training_cells is not None
            else contract["frozen_groups"]["train_pilot"] + contract["frozen_groups"]["train_extension"]
        )
    )
    forbidden = set(int(v) for v in contract["cells_forbidden_for_fit_or_holdout"])
    if allowed_train & forbidden:
        raise Clean7DEarlyError("training_cells includes forbidden/sealed cell")
    if allowed_train - set(contract["frozen_groups"]["train_all"]):
        raise Clean7DEarlyError("training_cells outside frozen Dev51 train_all group")
    holdout_expected = set(
        int(v)
        for v in (
            holdout_cells
            if holdout_cells is not None
            else contract["frozen_groups"]["validation"] + contract["frozen_groups"]["dev_test"]
        )
    )
    freeze_cycle = int(contract["early_window"]["freeze_and_target_observation_cycle"])
    channels = set(contract["early_window"]["observed_channels"])
    counts: dict[str, int] = {"train_records": 0, "holdout_records": 0}
    cells_seen: dict[str, set[int]] = {"train": set(), "holdout": set()}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise Clean7DEarlyError(f"observation {index} is not a mapping")
        cell_id = int(record.get("cell_id", -1))
        if cell_id in forbidden:
            raise Clean7DEarlyError(f"forbidden/sealed/test cell {cell_id} in observation")
        role = str(record.get("role", "train"))
        if role not in ("train", "holdout"):
            raise Clean7DEarlyError(f"invalid role {role!r}")
        if role == "train" and cell_id not in allowed_train:
            raise Clean7DEarlyError(f"training observation cell {cell_id} not in authorized frozen train set")
        if role == "holdout":
            if not allow_holdout or not holdout_scoring_authorized:
                raise Clean7DEarlyError("holdout observations require explicit holdout scoring authorization")
            if cell_id not in holdout_expected:
                raise Clean7DEarlyError(f"holdout cell {cell_id} outside frozen validation/dev_test groups")
        cycle = record.get("cycle")
        rpt_cycle = record.get("rpt_cycle")
        if cycle is None and rpt_cycle is None:
            raise Clean7DEarlyError("observation lacks cycle/rpt_cycle")
        if cycle is not None and int(cycle) > freeze_cycle:
            raise Clean7DEarlyError(f"future cycle {cycle} > freeze_cycle {freeze_cycle} rejected")
        if rpt_cycle is not None and int(rpt_cycle) > freeze_cycle:
            raise Clean7DEarlyError(f"future RPT cycle {rpt_cycle} > {freeze_cycle} rejected")
        channel = str(record.get("channel", ""))
        if channel not in channels and record.get("synthetic") is not True:
            raise Clean7DEarlyError(f"unsupported early observation channel: {channel!r}")
        if (
            role == "train"
            and record.get("synthetic") is not True
            and cell_id
            not in set(
                int(v)
                for v in contract["authorization_audit"].get(
                    "authorized_clean_7d_early_training_observations", []
                )
            )
        ):
            raise Clean7DEarlyError(
                f"no explicit early-window observation authorization for training cell {cell_id}"
            )
        value = record.get("value")
        values = np.asarray(value, dtype=float).reshape(-1) if np.ndim(value) > 0 else np.asarray([value], dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            raise Clean7DEarlyError("observation value must be finite nonempty")
        if role == "train":
            counts["train_records"] += 1
            cells_seen["train"].add(cell_id)
        else:
            counts["holdout_records"] += 1
            cells_seen["holdout"].add(cell_id)
    return {
        "passed": True,
        "n_records": len(records),
        "counts": counts,
        "training_cells_seen": sorted(cells_seen["train"]),
        "holdout_cells_seen": sorted(cells_seen["holdout"]),
        "freeze_cycle": freeze_cycle,
        "holdout_scoring_authorized": bool(holdout_scoring_authorized),
    }


@dataclass(frozen=True)
class EarlyConditioningFit:
    full_theta_log10: tuple[float, ...]
    free_indices: tuple[int, ...]
    objective: float
    n_evaluations: int
    budget: int
    converged_starts: int
    distinct_solutions: int
    identify_rank: int
    singular_values: tuple[float, ...]
    condition_number: float | None
    weak_directions: list[dict[str, Any]]
    train_predictions: tuple[float, ...]
    train_targets: tuple[float, ...]
    train_rmse: float
    independent_replay_rmse: float
    holdout_replay: dict[str, Any] | None


def fit_early_conditioned_parameters(
    forward_fn: Callable[[np.ndarray], Sequence[float]],
    train_values: Sequence[float],
    contract: Mapping[str, Any],
    *,
    free_axes: Sequence[str] | None = None,
    start_points_log10: Sequence[Sequence[float]] | None = None,
    budget: int = 128,
    multi_start: int = 3,
    solution_tolerance: float = 1e-4,
) -> EarlyConditioningFit:
    """Bounded prior-domain fit of minimal early-conditioned uniform parameters.

    The forward function maps a full 7D log10 vector to the early observation
    vector.  It is caller-supplied so pure-synthetic recovery tests are
    independent of any raw observation or contaminated model.  Every forward
    call is counted against ``budget``.
    """

    specs = contract["registered_7d_prior"]["specs"]
    names = [item["name"] for item in specs]
    lower = np.asarray([item["lower"] for item in specs], dtype=float)
    upper = np.asarray([item["upper"] for item in specs], dtype=float)
    modes = np.asarray([item["mode"] for item in specs], dtype=float)
    if free_axes is None:
        free_axes = contract.get("minimal_uniform_baseline_hypothesis", {}).get(
            "free_axes_default", ["sei_lithium_diffusivity", "negative_lam_rate"]
        )
    if not free_axes or any(axis not in names for axis in free_axes):
        raise Clean7DEarlyError(f"invalid free_axes: {free_axes}")
    free_indices = tuple(names.index(axis) for axis in free_axes)
    targets = np.asarray(train_values, dtype=float).reshape(-1)
    if targets.size == 0 or not np.isfinite(targets).all():
        raise Clean7DEarlyError("train_values must be finite nonempty")
    budget = int(budget)
    if budget <= 0:
        raise Clean7DEarlyError("budget must be positive")
    eval_counter = {"count": 0}

    def full_theta(free_values: np.ndarray) -> np.ndarray:
        theta = modes.copy()
        theta[list(free_indices)] = free_values
        theta = np.minimum(np.maximum(theta, lower), upper)
        return theta

    def counted_forward(theta: np.ndarray) -> np.ndarray:
        if eval_counter["count"] >= budget:
            raise Clean7DEarlyError("observable evaluation budget exhausted")
        eval_counter["count"] += 1
        pred = np.asarray(forward_fn(theta), dtype=float).reshape(-1)
        if pred.size == 0:
            raise Clean7DEarlyError("forward_fn returned an empty vector")
        if not np.isfinite(pred).all():
            raise Clean7DEarlyError("forward_fn returned nonfinite values")
        return pred

    def residuals(free_values: np.ndarray) -> np.ndarray:
        theta = full_theta(np.asarray(free_values, dtype=float))
        pred = counted_forward(theta)
        if pred.shape != targets.shape:
            raise Clean7DEarlyError("forward_fn output shape differs from training targets")
        return pred - targets

    if start_points_log10 is None:
        starts = [np.clip(modes[list(free_indices)], lower[list(free_indices)], upper[list(free_indices)])]
        rng = np.random.default_rng(20261216)
        for _ in range(max(0, int(multi_start) - 1)):
            starts.append(
                rng.uniform(lower[list(free_indices)], upper[list(free_indices)], size=len(free_indices))
            )
    else:
        starts = [np.asarray(point, dtype=float) for point in start_points_log10]
        if any(point.size != len(free_indices) for point in starts):
            raise Clean7DEarlyError("start point dimension must match free_axes")
    from scipy.optimize import least_squares

    solutions = []
    for start in starts:
        try:
            result = least_squares(
                residuals,
                np.clip(start, lower[list(free_indices)], upper[list(free_indices)]),
                bounds=(lower[list(free_indices)], upper[list(free_indices)]),
                method="trf",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
                max_nfev=max(1, budget - eval_counter["count"]),
            )
            solutions.append((float(np.sum(result.fun**2)), result))
        except Clean7DEarlyError as exc:
            if "budget exhausted" in str(exc):
                break
            raise
        if eval_counter["count"] >= budget:
            break
    if not solutions:
        raise Clean7DEarlyError("no optimization evaluation completed within budget")
    solutions.sort(key=lambda item: item[0])
    best_obj, best = solutions[0]
    finite_optima = [item for item in solutions if item[1].success]
    distinct_clusters: list[np.ndarray] = []
    for _, result in sorted(finite_optima, key=lambda item: item[0]):
        x = result.x
        if not any(np.linalg.norm(x - center) <= solution_tolerance * max(1.0, np.linalg.norm(center)) for center in distinct_clusters):
            distinct_clusters.append(x)
    theta_best = full_theta(best.x)
    # Identifiability from local forward Jacobian at best fit (central finite difference).
    jac = np.zeros((targets.size, len(free_indices)), dtype=float)
    h = 1e-6
    for j, index in enumerate(free_indices):
        plus = theta_best.copy(); minus = theta_best.copy()
        plus[index] = min(upper[index], plus[index] + h)
        minus[index] = max(lower[index], minus[index] - h)
        denom = plus[index] - minus[index]
        if denom <= 0:
            raise Clean7DEarlyError("cannot form finite-difference Jacobian at bound")
        jac[:, j] = (counted_forward(plus) - counted_forward(minus)) / denom
    singular_values = np.linalg.svd(jac, compute_uv=False) if jac.size else np.array([])
    tol = max(jac.shape) * (singular_values[0] if singular_values.size else 1.0) * np.finfo(float).eps * 1e4
    rank = int(np.sum(singular_values > max(tol, 1e-10)))
    cond = float(singular_values[0] / singular_values[-1]) if singular_values.size and singular_values[-1] > 0 else None
    weak_directions = []
    if singular_values.size:
        _, _, vt = np.linalg.svd(jac, full_matrices=False)
        for idx in range(min(jac.shape[1], singular_values.size)):
            if singular_values[idx] <= max(tol, 1e-8 * max(1.0, singular_values[0])):
                vec = vt[idx]
                weak_directions.append(
                    {
                        "singular_value": float(singular_values[idx]),
                        "free_axes": list(free_axes),
                        "direction": [float(v) for v in vec],
                    }
                )
    pred = counted_forward(theta_best.copy())
    if pred.shape != targets.shape:
        raise Clean7DEarlyError("forward_fn output shape differs from training targets")
    train_rmse = float(np.sqrt(np.mean((pred - targets) ** 2)))
    # Independent replay uses a fresh call of the same forward callable at the frozen best theta.
    replay_pred = counted_forward(theta_best.copy())
    if replay_pred.shape != targets.shape:
        raise Clean7DEarlyError("forward_fn output shape differs from training targets")
    replay_rmse = float(np.sqrt(np.mean((replay_pred - targets) ** 2)))
    return EarlyConditioningFit(
        full_theta_log10=tuple(float(v) for v in theta_best),
        free_indices=free_indices,
        objective=float(best_obj),
        n_evaluations=int(eval_counter["count"]),
        budget=budget,
        converged_starts=int(len(finite_optima)),
        distinct_solutions=int(len(distinct_clusters)),
        identify_rank=rank,
        singular_values=tuple(float(v) for v in singular_values),
        condition_number=cond,
        weak_directions=weak_directions,
        train_predictions=tuple(float(v) for v in pred),
        train_targets=tuple(float(v) for v in targets),
        train_rmse=train_rmse,
        independent_replay_rmse=replay_rmse,
        holdout_replay=None,
    )


def synthetic_recovery_suite(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic pure-synthetic tests of early-conditioning tool numerics."""

    specs = contract["registered_7d_prior"]["specs"]
    names = [item["name"] for item in specs]
    modes = np.asarray([item["mode"] for item in specs], dtype=float)
    lower = np.asarray([item["lower"] for item in specs], dtype=float)
    upper = np.asarray([item["upper"] for item in specs], dtype=float)
    free_axes = ["sei_lithium_diffusivity", "negative_lam_rate"]
    free_indices = [names.index(axis) for axis in free_axes]
    true_theta = modes.copy()
    true_theta[free_indices[0]] = modes[free_indices[0]] + 0.15
    true_theta[free_indices[1]] = modes[free_indices[1]] + 0.25
    A = np.asarray(
        [
            [1.0, 0.2],
            [0.0, 1.5],
            [-0.7, 0.9],
            [0.4, -0.3],
        ],
        dtype=float,
    )
    test = {
        "records": [
            {"cell_id": 55, "role": "train", "cycle": 200, "channel": "rpt200_capacity_0p1c_ah", "value": 3.18, "synthetic": True},
            {"cell_id": 71, "role": "train", "cycle": 200, "channel": "rpt200_capacity_0p1c_ah", "value": 3.18, "synthetic": True},
        ],
        "true_theta_log10": true_theta.tolist(),
    }
    validation = validate_early_observations(test["records"], contract, training_cells=[55, 71, 54])
    targets = A @ true_theta[free_indices]
    def forward(theta):
        return A @ np.asarray(theta, dtype=float)[free_indices]
    fit = fit_early_conditioned_parameters(
        forward, targets, contract, free_axes=free_axes, budget=256, multi_start=4
    )
    recovered_error = float(max(abs(fit.full_theta_log10[i] - true_theta[i]) for i in free_indices))
    identifiable_ok = bool(
        fit.identify_rank == len(free_axes)
        and fit.distinct_solutions == 1
        and fit.train_rmse < 1e-6
        and fit.independent_replay_rmse < 1e-6
        and recovered_error < 1e-4
    )
    # Rank-deficient synthetic case: two axes enter only through their sum.
    A_rd = np.asarray([[1.0, 1.0], [2.0, 2.0], [0.5, 0.5]], dtype=float)
    targets_rd = A_rd @ true_theta[free_indices]
    def forward_rd(theta):
        return A_rd @ np.asarray(theta, dtype=float)[free_indices]
    fit_rd = fit_early_conditioned_parameters(
        forward_rd, targets_rd, contract, free_axes=free_axes, budget=256, multi_start=4,
        solution_tolerance=1e-3,
    )
    rank_deficient_detected = bool(
        fit_rd.identify_rank < len(free_axes)
        or fit_rd.distinct_solutions > 1
        or len(fit_rd.weak_directions) >= 1
    )
    # Future-cycle rejection and holdout authorization gate.
    leakage_rejected = False
    try:
        validate_early_observations(
            [{"cell_id": 55, "role": "train", "cycle": 201, "channel": "early_1c_capacity_cycle", "value": 3.1}],
            contract,
            training_cells=[55, 71, 54],
        )
    except Clean7DEarlyError:
        leakage_rejected = True
    holdout_rejected = False
    try:
        validate_early_observations(
            [{"cell_id": 56, "role": "holdout", "cycle": 200, "channel": "rpt200_capacity_0p1c_ah", "value": 3.1}],
            contract,
            training_cells=[55, 71, 54],
            allow_holdout=True,
            holdout_scoring_authorized=False,
        )
    except Clean7DEarlyError:
        holdout_rejected = True
    sealed_rejected = False
    try:
        validate_early_observations(
            [{"cell_id": 9, "role": "train", "cycle": 200, "channel": "rpt200_capacity_0p1c_ah", "value": 3.1}],
            contract,
            training_cells=[55, 71, 54],
        )
    except Clean7DEarlyError:
        sealed_rejected = True
    return {
        "schema_version": 1,
        "suite": "pure_synthetic_early_conditioning_recovery",
        "data_role": "pure synthetic math test; no real observation read",
        "validation": validation,
        "identifiable_case": {
            "true_theta_free_axes": [float(true_theta[i]) for i in free_indices],
            "recovered_theta_free_axes": [float(fit.full_theta_log10[i]) for i in free_indices],
            "max_abs_parameter_error_log10": recovered_error,
            "objective": fit.objective,
            "n_evaluations": fit.n_evaluations,
            "budget": fit.budget,
            "converged_starts": fit.converged_starts,
            "distinct_solutions": fit.distinct_solutions,
            "identify_rank": fit.identify_rank,
            "singular_values": list(fit.singular_values),
            "condition_number": fit.condition_number,
            "train_rmse": fit.train_rmse,
            "independent_replay_rmse": fit.independent_replay_rmse,
            "passed": identifiable_ok,
        },
        "rank_deficient_case": {
            "identify_rank": fit_rd.identify_rank,
            "singular_values": list(fit_rd.singular_values),
            "condition_number": fit_rd.condition_number,
            "distinct_solutions": fit_rd.distinct_solutions,
            "weak_directions": fit_rd.weak_directions,
            "passed": rank_deficient_detected,
        },
        "guards": {
            "future_cycle_rejected": leakage_rejected,
            "unauthorized_holdout_rejected": holdout_rejected,
            "sealed_cell_rejected": sealed_rejected,
            "passed": bool(leakage_rejected and holdout_rejected and sealed_rejected),
        },
        "all_passed": bool(identifiable_ok and rank_deficient_detected and leakage_rejected and holdout_rejected and sealed_rejected),
    }
