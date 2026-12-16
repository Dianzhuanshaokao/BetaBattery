"""Continuous-history state save/restore for Issue #39 twin-branch runs.

The Issue #37 official twin runner already stores the native combined state
vector (X, Z) and branch boundary/handoff metadata.  This module adds a
separate, auditable continuous-history envelope for approved Issue #39 runs:
checkpoint identity (including clean-lineage flag), arm identity, cycle
continuity, model-time monotonicity, and persisted cycle history rows.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


class HistoryStateError(ValueError):
    """Raised when a saved continuous-history state cannot be validated."""


SCHEMA_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise HistoryStateError("non-finite value cannot be persisted in history state")
    return value


def _write_json_atomic(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite history state: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite history state: {path}")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def build_checkpoint_identity(
    checkpoint_path: Path,
    *,
    cell_id: int,
    rpt_cycle: int,
    protocol_history: str,
    clean_lineage_verified: bool,
    clean_manifest_path: Path | None = None,
    lineage_tier: str = "clean_dev51",
    lineage_label: str | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise HistoryStateError(f"checkpoint JSON not found: {checkpoint_path}")
    if lineage_tier not in (
        "clean_dev51",
        "historical_mechanism",
        "synthetic_reference_mechanism",
        "clean_dev51_cell_conditioned_11d_prior7d_mechanism",
    ):
        raise HistoryStateError(f"unsupported lineage_tier: {lineage_tier}")
    if lineage_tier == "clean_dev51" and clean_lineage_verified is not True:
        raise HistoryStateError("continuous history requires a verified clean Dev51 checkpoint")
    if lineage_tier != "clean_dev51" and clean_lineage_verified:
        raise HistoryStateError(f"{lineage_tier} tier cannot claim clean lineage verification")
    identity = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_json_sha256": _sha256_file(checkpoint_path),
        "cell_id": int(cell_id),
        "rpt_cycle": int(rpt_cycle),
        "protocol_history": str(protocol_history),
        "clean_lineage_verified": bool(clean_lineage_verified),
        "lineage_tier": lineage_tier,
        "historical_mechanism_only": lineage_tier == "historical_mechanism",
        "synthetic_reference_mechanism_only": lineage_tier == "synthetic_reference_mechanism",
        "clean_cell_conditioned_11d_prior7d_mechanism_only": (
            lineage_tier == "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
        ),
        "formal_calibration_allowed": lineage_tier == "clean_dev51",
        "lineage_label": lineage_label
        or (
            "clean_dev51_verified"
            if lineage_tier == "clean_dev51"
            else (
                "historical_mechanism_lineage_limited"
                if lineage_tier == "historical_mechanism"
                else "issue39_synthetic_reference_lineage_limited"
            )
        ),
    }
    if clean_manifest_path is not None:
        manifest = Path(clean_manifest_path).resolve()
        if not manifest.is_file():
            raise HistoryStateError(f"clean lineage manifest not found: {manifest}")
        identity["clean_manifest_path"] = str(manifest)
        identity["clean_manifest_sha256"] = _sha256_file(manifest)
    return identity


def _arm_identity(runner: Any) -> dict[str, Any]:
    if not hasattr(runner, "arm"):
        raise HistoryStateError("runner lacks arm specification")
    arm = runner.arm
    if hasattr(arm, "record"):
        base = float(getattr(runner, "base_lam", 1.0))
        return arm.record(base)
    if isinstance(arm, Mapping):
        return dict(arm)
    raise HistoryStateError("runner arm cannot be serialized")


def _validate_history_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    clean_rows: list[dict[str, Any]] = []
    previous_cycle = None
    previous_time = None
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or "cycle" not in row:
            raise HistoryStateError(f"history row {index} lacks cycle")
        cycle = int(row["cycle"])
        if cycle <= 0:
            raise HistoryStateError("cycle must be positive")
        if previous_cycle is not None and cycle != previous_cycle + 1:
            raise HistoryStateError(
                f"history cycle discontinuity: {previous_cycle} -> {cycle}"
            )
        if "model_time_s" in row and row["model_time_s"] is not None:
            model_time = float(row["model_time_s"])
            if not math.isfinite(model_time):
                raise HistoryStateError("non-finite model time in history")
            if previous_time is not None and model_time < previous_time:
                raise HistoryStateError("model time decreases in history")
            previous_time = model_time
        clean_rows.append(dict(row))
        previous_cycle = cycle
    return clean_rows


def save_continuous_runner_state(
    runner: Any,
    path: Path,
    *,
    checkpoint_identity: Mapping[str, Any],
    history_rows: Sequence[Mapping[str, Any]],
    last_cycle: int,
    next_cycle: int | None = None,
) -> dict[str, Any]:
    """Save native runner state (via runner.save_state) plus continuous history."""

    path = Path(path)
    history_path = path.with_suffix(".history.json")
    if path.exists() or path.with_suffix(".json").exists() or history_path.exists():
        raise FileExistsError(f"refusing to overwrite continuous state at {path}")
    if next_cycle is None:
        next_cycle = int(last_cycle) + 1
    if int(next_cycle) != int(last_cycle) + 1:
        raise HistoryStateError("next_cycle must equal last_cycle + 1")
    rows = _validate_history_rows(list(history_rows))
    if not rows or int(rows[-1]["cycle"]) != int(last_cycle):
        raise HistoryStateError("history rows must end at last_cycle")
    if (
        checkpoint_identity.get("clean_lineage_verified") is not True
        and checkpoint_identity.get("historical_mechanism_only") is not True
        and checkpoint_identity.get("synthetic_reference_mechanism_only") is not True
        and checkpoint_identity.get("clean_cell_conditioned_11d_prior7d_mechanism_only") is not True
    ):
        raise HistoryStateError(
            "checkpoint identity lacks clean, historical, synthetic-reference or clean-11D-conditioned lineage attestation"
        )
    arm = _arm_identity(runner)
    saved = runner.save_state(path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "state_kind": "continuous_twin_history",
        "checkpoint_identity": dict(checkpoint_identity),
        "arm": arm,
        "last_cycle": int(last_cycle),
        "next_cycle": int(next_cycle),
        "model_time_s": float(getattr(runner, "model_time_s")),
        "cumulative_discharge_ah": float(getattr(runner, "cumulative_discharge_ah", 0.0)),
        "current_fractions": [float(v) for v in getattr(runner, "current_fractions", [])],
        "history_rows": rows,
    }
    _write_json_atomic(history_path, payload)
    return {"state_path": str(saved["path"]), "state_metadata": str(saved["metadata"]), "history_path": str(history_path)}


def load_continuous_runner_state(
    runner: Any,
    path: Path,
    *,
    expected_checkpoint_identity: Mapping[str, Any],
    expected_next_cycle: int | None = None,
) -> dict[str, Any]:
    """Validate checkpoint/arm/cycle identity, then restore native runner state and history."""

    path = Path(path)
    history_path = path.with_suffix(".history.json")
    if not path.is_file() or not history_path.is_file():
        raise HistoryStateError("state or history metadata file is missing")
    payload = json.loads(history_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("state_kind") != "continuous_twin_history":
        raise HistoryStateError("unsupported continuous history state schema")
    identity = payload.get("checkpoint_identity") or {}
    if (
        identity.get("clean_lineage_verified") is not True
        and identity.get("historical_mechanism_only") is not True
        and identity.get("synthetic_reference_mechanism_only") is not True
        and identity.get("clean_cell_conditioned_11d_prior7d_mechanism_only") is not True
    ):
        raise HistoryStateError(
            "saved state lacks clean, historical, synthetic-reference or clean-11D-conditioned lineage attestation"
        )
    for key, expected in expected_checkpoint_identity.items():
        if (
            key not in identity
            and expected is False
            and key.endswith("_mechanism_only")
        ):
            # Backward compatibility for states saved before an additional
            # non-active mechanism-tier flag was added; absent means False.
            continue
        if identity.get(key) != expected:
            raise HistoryStateError(
                f"checkpoint identity mismatch for {key}: {identity.get(key)!r} != {expected!r}"
            )
    saved_arm = payload.get("arm") or {}
    current_arm = _arm_identity(runner)
    for key in ("name", "weights", "lam_values", "contact_resistances_ohm_m2"):
        if key in saved_arm or key in current_arm:
            expected = current_arm.get(key)
            actual = saved_arm.get(key)
            if key in ("weights", "lam_values", "contact_resistances_ohm_m2") and expected is not None and actual is not None:
                if len(expected) != len(actual) or not np.allclose(expected, actual, rtol=1e-12, atol=1e-15):
                    raise HistoryStateError(f"arm mismatch in saved state: {key}")
            elif expected != actual:
                raise HistoryStateError(f"arm mismatch in saved state: {key}")
    if int(payload["next_cycle"]) != int(payload["last_cycle"]) + 1:
        raise HistoryStateError("saved next_cycle is not last_cycle+1")
    if expected_next_cycle is not None and int(payload["next_cycle"]) != int(expected_next_cycle):
        raise HistoryStateError("saved next_cycle does not match expected next cycle")
    rows = _validate_history_rows(payload.get("history_rows", []))
    if not rows or int(rows[-1]["cycle"]) != int(payload["last_cycle"]):
        raise HistoryStateError("history rows do not match saved last_cycle")
    loaded = runner.load_state(path)
    if not math.isclose(float(getattr(runner, "model_time_s")), float(payload["model_time_s"]), rel_tol=1e-12, abs_tol=1e-9):
        raise HistoryStateError("loaded model_time_s differs from history metadata")
    if not math.isclose(
        float(getattr(runner, "cumulative_discharge_ah", 0.0)),
        float(payload["cumulative_discharge_ah"]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise HistoryStateError("loaded cumulative_discharge_ah differs from history metadata")
    saved_fractions = payload.get("current_fractions") or []
    loaded_fractions = [float(v) for v in getattr(runner, "current_fractions", [])]
    if saved_fractions and (
        len(saved_fractions) != len(loaded_fractions)
        or not np.allclose(saved_fractions, loaded_fractions, rtol=1e-12, atol=1e-15)
    ):
        raise HistoryStateError("loaded current fractions differ from history metadata")
    return {
        "state": loaded,
        "history_path": str(history_path),
        "history_payload": payload,
        "next_cycle": int(payload["next_cycle"]),
    }
