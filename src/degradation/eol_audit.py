"""Fail-closed audit for complete Gate 2B trajectory shards."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from degradation.transition_audit import CANONICAL_ACTION_HIGH, CANONICAL_ACTION_LOW


ROW_WIDTHS = {
    "states": 10,
    "actions": 4,
    "contexts": 1,
    "next_states": 10,
    "diagnostics": 3,
    "risks": 3,
    "priv_obs": 6,
}
ROW_VECTORS = (
    "trajectory_ids",
    "cycle_indices",
    "protocol_family",
    "sample_kind",
    "parent_trajectory_ids",
)


def build_grouped_split(trajectory_ids: Iterable[int], seed: int) -> dict[int, int]:
    unique_ids = np.asarray(sorted({int(value) for value in trajectory_ids}), dtype=np.int64)
    permutation = np.random.default_rng(int(seed)).permutation(unique_ids)
    train_end = int(0.70 * len(permutation))
    validation_end = train_end + int(0.15 * len(permutation))
    assignments: dict[int, int] = {}
    for value in permutation[:train_end]:
        assignments[int(value)] = 0
    for value in permutation[train_end:validation_end]:
        assignments[int(value)] = 1
    for value in permutation[validation_end:]:
        assignments[int(value)] = 2
    return assignments


def validate_grouped_split(
    parent_trajectory_ids: np.ndarray,
    row_splits: np.ndarray,
    assignments: Mapping[int, int],
) -> None:
    for parent, split in zip(parent_trajectory_ids, row_splits):
        expected = assignments.get(int(parent))
        if expected is None or int(split) != expected:
            raise ValueError(f"Grouped split leakage detected for parent trajectory {int(parent)}")


def _require_rows(data: Any) -> int:
    if "states" not in data or np.asarray(data["states"]).ndim != 2:
        raise ValueError("states must be a two-dimensional shard array")
    n = int(data["states"].shape[0])
    for key, width in ROW_WIDTHS.items():
        if key not in data:
            raise ValueError(f"Shard is missing required array {key}")
        values = np.asarray(data[key])
        if values.shape != (n, width):
            raise ValueError(f"{key} must have shape ({n}, {width}), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{key} contains non-finite values")
    for key in ROW_VECTORS:
        if key not in data or np.asarray(data[key]).shape != (n,):
            raise ValueError(f"{key} must have shape ({n},)")
    return n


def _audit_actions(actions: np.ndarray, protocol: np.ndarray) -> None:
    if not np.all(np.isin(protocol, [0, 1])):
        raise ValueError("protocol_family contains an unsupported code")
    cccv = protocol == 0
    if np.any(cccv):
        cccv_actions = actions[cccv]
        if not np.all(np.abs(cccv_actions - cccv_actions[:, :1]) <= 1.0e-6):
            raise ValueError("CCCV rows must contain four equal action rates")
        if np.any(cccv_actions[:, 0] < 0.5 - 1.0e-6) or np.any(cccv_actions[:, 0] > 1.5 + 1.0e-6):
            raise ValueError("CCCV action falls outside [0.5, 1.5]C")
    mscc = protocol == 1
    if np.any(mscc):
        values = actions[mscc]
        if np.any(values < CANONICAL_ACTION_LOW - 1.0e-6) or np.any(
            values > CANONICAL_ACTION_HIGH + 1.0e-6
        ):
            raise ValueError("MSCCCV action falls outside canonical bounds")


def _original_failure_count(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    return len(
        {
            int(json.loads(line)["trajectory_id"])
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    )


def audit_eol_shards(
    shard_paths: Sequence[str | Path],
    config: Mapping[str, Any],
    *,
    original_failures_path: str | Path | None = None,
) -> dict[str, Any]:
    expected_total = (
        len(config["ambient_temperatures_k"])
        * len(config["protocol_families"])
        * int(config["primary_per_stratum"])
    )
    if len(shard_paths) != expected_total:
        raise ValueError(f"Expected {expected_total} trajectory shards, found {len(shard_paths)}")

    seen_ids: set[int] = set()
    strata: Counter[tuple[float, str]] = Counter()
    row_count = 0
    eta_negative = 0
    eta_nonnegative = 0
    expected_branches = len(config["branch_soh_pct"]) * int(
        config["counterfactual_actions_per_checkpoint"]
    )
    for path_value in shard_paths:
        path = Path(path_value)
        with np.load(path, allow_pickle=False) as data:
            n = _require_rows(data)
            if "__complete__" not in data or int(data["__complete__"]) != 1:
                raise ValueError(f"Trajectory shard is incomplete: {path}")
            trajectory_id = int(data["trajectory_id"])
            if trajectory_id in seen_ids:
                raise ValueError(f"Duplicate trajectory_id {trajectory_id}")
            seen_ids.add(trajectory_id)
            if not np.all(data["trajectory_ids"] == trajectory_id) or not np.all(
                data["parent_trajectory_ids"] == trajectory_id
            ):
                raise ValueError(f"Trajectory ownership mismatch in {path}")
            if int(data["eol_reached"]) != 1 or float(data["final_soh"]) > float(config["eol_soh_pct"]):
                raise ValueError(f"Trajectory {trajectory_id} did not reach EOL")

            sample_kind = np.asarray(data["sample_kind"])
            backbone = sample_kind == 0
            branches = sample_kind == 1
            cycles_completed = int(data["cycles_completed"])
            if np.count_nonzero(backbone) != cycles_completed:
                raise ValueError(f"Trajectory {trajectory_id} backbone count does not match cycles_completed")
            if np.count_nonzero(branches) != expected_branches:
                raise ValueError(f"Trajectory {trajectory_id} does not contain all counterfactual branches")
            branch_cycles, branch_counts = np.unique(data["cycle_indices"][branches], return_counts=True)
            if len(branch_cycles) != len(config["branch_soh_pct"]) or not np.all(
                branch_counts == int(config["counterfactual_actions_per_checkpoint"])
            ):
                raise ValueError(f"Trajectory {trajectory_id} branch checkpoints are incomplete")
            for cycle in branch_cycles:
                group = branches & (data["cycle_indices"] == cycle)
                codes = np.asarray(data["protocol_family"])[group]
                if np.count_nonzero(codes == 0) != 2 or np.count_nonzero(codes == 1) != 3:
                    raise ValueError(f"Trajectory {trajectory_id} branch protocol balance is invalid")

            protocol = np.asarray(data["protocol_family"])
            _audit_actions(np.asarray(data["actions"], dtype=np.float64), protocol)
            ambient = np.asarray(data["contexts"][:, 0], dtype=np.float64)
            if not np.allclose(ambient, ambient[0], rtol=0.0, atol=1.0e-4):
                raise ValueError(f"Trajectory {trajectory_id} changes ambient temperature")
            temperature = min(
                (float(value) for value in config["ambient_temperatures_k"]),
                key=lambda value: abs(value - ambient[0]),
            )
            if abs(temperature - ambient[0]) > 1.0e-3:
                raise ValueError(f"Trajectory {trajectory_id} uses an unsupported ambient temperature")
            backbone_codes = np.unique(protocol[backbone])
            if len(backbone_codes) != 1:
                raise ValueError(f"Trajectory {trajectory_id} changes its backbone protocol")
            family = "cccv" if int(backbone_codes[0]) == 0 else "mscccv"
            if family not in config["protocol_families"]:
                raise ValueError(f"Trajectory {trajectory_id} uses an unexpected backbone protocol")
            strata[(temperature, family)] += 1

            eta = np.asarray(data["priv_obs"][:, 0], dtype=np.float64)
            eta_negative += int(np.count_nonzero(eta < 0.0))
            eta_nonnegative += int(np.count_nonzero(eta >= 0.0))
            row_count += n

    if seen_ids != set(range(expected_total)):
        raise ValueError("Trajectory IDs are missing or outside the expected logical matrix")
    expected_strata = {
        (float(temperature), str(family)): int(config["primary_per_stratum"])
        for temperature in config["ambient_temperatures_k"]
        for family in config["protocol_families"]
    }
    if dict(strata) != expected_strata:
        raise ValueError(f"Wrong trajectory stratum counts: {dict(strata)}")
    if eta_negative == 0 or eta_nonnegative == 0:
        raise ValueError("Dataset must contain both negative and nonnegative plating overpotential labels")

    failure_path = Path(original_failures_path) if original_failures_path is not None else None
    original_failures = _original_failure_count(failure_path)
    failure_rate = original_failures / expected_total
    if failure_rate > float(config["original_failure_stop_fraction"]):
        raise ValueError(f"Original LHS failure rate {failure_rate:.3%} exceeds the approved limit")
    return {
        "passed": True,
        "trajectory_count": expected_total,
        "row_count": row_count,
        "stratum_counts": {f"{key[0]:.2f}K/{key[1]}": value for key, value in sorted(strata.items())},
        "negative_electrode_potential_v_negative_count": eta_negative,
        "negative_electrode_potential_v_nonnegative_count": eta_nonnegative,
        "original_failure_count": original_failures,
        "original_failure_rate": failure_rate,
    }
