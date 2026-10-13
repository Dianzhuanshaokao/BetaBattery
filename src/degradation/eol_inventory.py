"""Deterministic primary and reserve inventories for Gate 2B."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import qmc

from degradation.transition_audit import CANONICAL_ACTION_HIGH, CANONICAL_ACTION_LOW
from lifecycle.contracts import LifecycleAction


@dataclass(frozen=True)
class EOLTrajectorySpec:
    matrix_index: int
    trajectory_id: int
    simulation_attempt_id: str
    stratum_index: int
    local_index: int
    ambient_temperature_k: float
    protocol_family: str
    action: LifecycleAction
    sampler: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.to_array()
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EOLTrajectorySpec:
        return cls(
            matrix_index=int(data["matrix_index"]),
            trajectory_id=int(data["trajectory_id"]),
            simulation_attempt_id=str(data["simulation_attempt_id"]),
            stratum_index=int(data["stratum_index"]),
            local_index=int(data["local_index"]),
            ambient_temperature_k=float(data["ambient_temperature_k"]),
            protocol_family=str(data["protocol_family"]),
            action=LifecycleAction.from_array(data["action"]),
            sampler=str(data["sampler"]),
        )


def _validate_config(config: Mapping[str, Any]) -> None:
    low = np.asarray(config["action_low"], dtype=np.float64)
    high = np.asarray(config["action_high"], dtype=np.float64)
    if not np.array_equal(low, CANONICAL_ACTION_LOW) or not np.array_equal(high, CANONICAL_ACTION_HIGH):
        raise ValueError("Gate 2B action bounds must match the canonical four-dimensional bounds")
    if tuple(config["protocol_families"]) != ("cccv", "mscccv"):
        raise ValueError("Gate 2B protocol_families must be ['cccv', 'mscccv']")


def _strata(config: Mapping[str, Any]):
    for temperature_index, temperature_k in enumerate(config["ambient_temperatures_k"]):
        for protocol_index, protocol_family in enumerate(config["protocol_families"]):
            yield temperature_index, protocol_index, temperature_index * 2 + protocol_index, float(temperature_k), protocol_family


def _scaled_actions(
    unit_samples: np.ndarray,
    protocol_family: str,
    config: Mapping[str, Any],
) -> np.ndarray:
    if protocol_family == "cccv":
        low, high = (float(value) for value in config["cccv_rate_bounds"])
        rates = qmc.scale(unit_samples[:, :1], [low], [high])
        return np.repeat(rates, 4, axis=1)
    return qmc.scale(unit_samples, config["action_low"], config["action_high"])


def build_primary_inventory(config: Mapping[str, Any]) -> list[EOLTrajectorySpec]:
    _validate_config(config)
    count = int(config["primary_per_stratum"])
    base_seed = int(config["seed"])
    rows: list[EOLTrajectorySpec] = []
    for temperature_index, protocol_index, stratum_index, temperature_k, family in _strata(config):
        dimension = 1 if family == "cccv" else 4
        sampler = qmc.LatinHypercube(d=dimension, seed=base_seed + stratum_index * 100003)
        actions = _scaled_actions(sampler.random(count), family, config)
        for local_index, values in enumerate(actions):
            trajectory_id = temperature_index * (2 * count) + protocol_index * count + local_index
            rows.append(
                EOLTrajectorySpec(
                    matrix_index=trajectory_id,
                    trajectory_id=trajectory_id,
                    simulation_attempt_id=f"lhs-{trajectory_id:06d}",
                    stratum_index=stratum_index,
                    local_index=local_index,
                    ambient_temperature_k=temperature_k,
                    protocol_family=family,
                    action=LifecycleAction.from_array(values),
                    sampler="latin_hypercube",
                )
            )
    return rows


def build_replacement_inventory(config: Mapping[str, Any]) -> list[EOLTrajectorySpec]:
    _validate_config(config)
    primary = build_primary_inventory(config)
    primary_by_stratum = {
        stratum_index: {
            tuple(np.round(row.action.to_array(), 12))
            for row in primary
            if row.stratum_index == stratum_index
        }
        for stratum_index in range(6)
    }
    count = int(config["replacement_per_stratum"])
    base_seed = int(config["seed"])
    primary_count = len(primary)
    rows: list[EOLTrajectorySpec] = []
    for _, _, stratum_index, temperature_k, family in _strata(config):
        dimension = 1 if family == "cccv" else 4
        sampler = qmc.Sobol(d=dimension, scramble=True, seed=base_seed + stratum_index * 100003)
        raw = sampler.random_base2(m=max(1, math.ceil(math.log2(count))))
        actions = _scaled_actions(raw, family, config)
        accepted: list[np.ndarray] = []
        seen = set(primary_by_stratum[stratum_index])
        for values in actions:
            key = tuple(np.round(values, 12))
            if key not in seen:
                accepted.append(values)
                seen.add(key)
            if len(accepted) == count:
                break
        if len(accepted) != count:
            raise RuntimeError(f"Could not build {count} unique reserve actions for stratum {stratum_index}")
        for local_index, values in enumerate(accepted):
            candidate_id = primary_count + stratum_index * count + local_index
            rows.append(
                EOLTrajectorySpec(
                    matrix_index=candidate_id,
                    trajectory_id=candidate_id,
                    simulation_attempt_id=f"sobol-{candidate_id:06d}",
                    stratum_index=stratum_index,
                    local_index=local_index,
                    ambient_temperature_k=temperature_k,
                    protocol_family=family,
                    action=LifecycleAction.from_array(values),
                    sampler="sobol_replacement",
                )
            )
    return rows


def write_inventory_jsonl(rows: Sequence[EOLTrajectorySpec], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(row.to_json())
            handle.write("\n")


def load_inventory_row(path: str | Path, matrix_index: int) -> EOLTrajectorySpec:
    target = int(matrix_index)
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            row = EOLTrajectorySpec.from_dict(json.loads(line))
            if row.matrix_index == target:
                return row
    raise KeyError(f"No inventory row for matrix_index={target}")


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_inventory_bundle(
    config: Mapping[str, Any],
    output_dir: str | Path,
    *,
    new_run_id: str | None = None,
) -> dict[str, Any]:
    base = Path(output_dir).resolve()
    if new_run_id is not None:
        if Path(new_run_id).name != new_run_id or new_run_id in {"", ".", ".."}:
            raise ValueError("new_run_id must be one safe path component")
        base = base / new_run_id
    primary_path = base / "primary.jsonl"
    replacement_path = base / "replacements.jsonl"
    manifest_path = base / "manifest.json"
    config_text = json.dumps(dict(config), sort_keys=True, separators=(",", ":"))
    config_hash = _content_sha256(config_text)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_sha256") != config_hash:
            raise ValueError("Existing inventory config hash differs; supply a new run ID")
        if not primary_path.exists() or _file_sha256(primary_path) != manifest.get("primary_sha256"):
            raise ValueError("Existing primary inventory hash differs from its manifest")
        if not replacement_path.exists() or _file_sha256(replacement_path) != manifest.get("replacement_sha256"):
            raise ValueError("Existing replacement inventory hash differs from its manifest")
        return manifest

    primary = build_primary_inventory(config)
    replacements = build_replacement_inventory(config)
    primary_text = "".join(f"{row.to_json()}\n" for row in primary)
    replacement_text = "".join(f"{row.to_json()}\n" for row in replacements)
    manifest = {
        "schema_version": "route-a-gate2b-inventory-v1",
        "config_sha256": config_hash,
        "primary_count": len(primary),
        "replacement_count": len(replacements),
        "primary_path": str(primary_path),
        "replacement_path": str(replacement_path),
        "manifest_path": str(manifest_path),
        "primary_sha256": _content_sha256(primary_text),
        "replacement_sha256": _content_sha256(replacement_text),
    }
    _atomic_write_text(primary_path, primary_text)
    _atomic_write_text(replacement_path, replacement_text)
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
