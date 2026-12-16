"""Fail-closed clean Dev51 checkpoint gate for Issue #39 dependencies.

No contaminated legacy Stage A / coupled-191d state and no path naming test48
or a preregistered sealed cell may pass.  A clean manifest must explicitly
verify Dev51-only lineage and bind to the target checkpoint JSON by SHA256.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from cccv_simulation.round5_preregistration import PREREGISTERED_CELL_IDS


class CleanCheckpointRejected(ValueError):
    """Raised when a checkpoint fails clean-Dev51 lineage or path checks."""


_DEFAULT_SPLIT_RELATIVE = Path("configs/internal/sbi_0p1c_real_split.json")
_LEGACY_RELATIVE_ROOTS = (
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells",
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02",
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02_stage2",
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1",
    "MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development",
)
_HISTORICAL_MECHANISM_RELATIVE_ROOT = (
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55"
)
_VALID_LINEAGE_TIERS = (
    "clean_dev51",
    "historical_mechanism",
    "synthetic_reference_mechanism",
    "clean_dev51_cell_conditioned_11d_prior7d_mechanism",
)
_CELL_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9])cell[_-](\d+)(?!\d)", re.IGNORECASE)
_CSV_CELL_PATTERN = re.compile(r"_(\d+)\.csv(?:$|[?#])", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_root_default() -> Path:
    return Path(__file__).resolve().parents[2]


def registered_dev51_cell_ids(
    project_root: Path | None = None,
    *,
    split_path: Path | None = None,
) -> tuple[int, ...]:
    root = Path(project_root) if project_root is not None else _project_root_default()
    path = Path(split_path) if split_path is not None else root / _DEFAULT_SPLIT_RELATIVE
    payload = json.loads(path.read_text(encoding="utf-8"))
    development = [int(v) for v in payload["cell_ids"]["development"]]
    validation = [int(v) for v in payload["cell_ids"]["validation"]]
    test = [int(v) for v in payload["cell_ids"]["test"]]
    sealed = {int(v) for v in PREREGISTERED_CELL_IDS}
    dev51 = tuple(sorted(set(development) - sealed))
    if len(development) != 57 or len(dev51) != 51 or len(validation) != 12 or len(test) != 12:
        raise CleanCheckpointRejected("registered split is not the 57/12/12 split with 51 Dev51 cells")
    if set(dev51) & (sealed | set(validation) | set(test)):
        raise CleanCheckpointRejected("Dev51 overlaps sealed/validation/test cells")
    return dev51


def _guard_path(
    path: Path,
    *,
    allowed_cell_ids: Sequence[int],
    results_root: Path | None,
    allow_legacy: bool,
    lineage_tier: str = "clean_dev51",
) -> Path:
    candidate = Path(path)
    resolved = candidate.resolve(strict=False)
    allowed = {int(v) for v in allowed_cell_ids}
    sealed = {int(v) for v in PREREGISTERED_CELL_IDS}
    if allowed & sealed:
        raise CleanCheckpointRejected("allowlist includes a preregistered sealed cell")
    for checked in (candidate, resolved):
        text = checked.as_posix()
        lowered = text.lower()
        if any(token in lowered for token in ("test48", "heldout", "sac")):
            raise CleanCheckpointRejected(f"blocked path token in {checked}")
        referenced = {int(m.group(1)) for m in _CELL_PATH_PATTERN.finditer(text)}
        referenced.update(int(m.group(1)) for m in _CSV_CELL_PATTERN.finditer(text))
        if referenced & sealed:
            raise CleanCheckpointRejected(f"sealed cell reference in path: {sorted(referenced & sealed)}")
        if referenced - allowed:
            raise CleanCheckpointRejected(f"non-Dev51 cell reference in path: {sorted(referenced - allowed)}")
    if results_root is not None:
        root = Path(results_root).resolve(strict=False)
        if lineage_tier == "historical_mechanism":
            historical_root = (root / _HISTORICAL_MECHANISM_RELATIVE_ROOT).resolve(strict=False)
            if not (resolved == historical_root or historical_root in resolved.parents):
                raise CleanCheckpointRejected(
                    "historical_mechanism tier is only authorized for the approved "
                    f"Cell55 Stage-A/RPT historical root: {_HISTORICAL_MECHANISM_RELATIVE_ROOT}"
                )
        elif lineage_tier == "synthetic_reference_mechanism":
            try:
                relative = resolved.relative_to(root).as_posix()
            except ValueError as exc:
                raise CleanCheckpointRejected("synthetic reference baseline must live under results_root") from exc
            if not (
                relative.startswith("CCCV/issue39_heterogeneity/reference_baseline_cell")
            ):
                raise CleanCheckpointRejected(
                    "synthetic_reference_mechanism tier is only authorized under "
                    "CCCV/issue39_heterogeneity/reference_baseline_cell*"
                )
        elif lineage_tier == "clean_dev51_cell_conditioned_11d_prior7d_mechanism":
            try:
                relative = resolved.relative_to(root).as_posix()
            except ValueError as exc:
                raise CleanCheckpointRejected(
                    "cell-conditioned 11D/prior-7D baseline must live under results_root"
                ) from exc
            if not relative.startswith("CCCV/issue39_heterogeneity/clean_cell_conditioned_11d_cell"):
                raise CleanCheckpointRejected(
                    "clean_dev51_cell_conditioned_11d_prior7d_mechanism tier is only authorized under "
                    "CCCV/issue39_heterogeneity/clean_cell_conditioned_11d_cell*"
                )
        elif not allow_legacy:
            for relative in _LEGACY_RELATIVE_ROOTS:
                legacy_root = (root / relative).resolve(strict=False)
                if resolved == legacy_root or legacy_root in resolved.parents:
                    raise CleanCheckpointRejected(f"contaminated legacy checkpoint path rejected: {relative}")
    return resolved


def _collect_referenced_cells(value: Any, *, context: str = "") -> set[int]:
    found: set[int] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key).lower()
            nested = context
            if (
                "cell" in name
                or name in {"train", "validation", "test"}
                or "cell_groups" in context
                or name == "cell_groups"
            ):
                nested = f"{context}.{name}"
            found.update(_collect_referenced_cells(child, context=nested))
        return found
    if isinstance(value, (list, tuple, set, frozenset)):
        for child in value:
            found.update(_collect_referenced_cells(child, context=context))
        return found
    if isinstance(value, str):
        found.update(int(m.group(1)) for m in _CELL_PATH_PATTERN.finditer(value))
        found.update(int(m.group(1)) for m in _CSV_CELL_PATTERN.finditer(value))
        return found
    if isinstance(value, int) and not isinstance(value, bool):
        if any(token in context for token in ("cell", "train", "validation", "test")):
            found.add(int(value))
    return found


def _manifest_binds_checkpoint(manifest: Mapping[str, Any], checkpoint_path: Path, checkpoint_sha: str) -> bool:
    candidates = []
    for key in (
        "checkpoint_json_sha256",
        "checkpoint_sha256",
        "native_checkpoint_sha256",
        "checkpoint_sha",
    ):
        if key in manifest:
            candidates.append((key, manifest[key]))
    for container_key in ("files_sha256", "artifact_sha256", "parents_sha256", "sha256"):
        container = manifest.get(container_key)
        if isinstance(container, Mapping):
            for name, digest in container.items():
                if Path(str(name)).name == checkpoint_path.name or str(name).endswith(
                    checkpoint_path.as_posix()
                ):
                    candidates.append((f"{container_key}[{name}]", digest))
    if "checkpoint_path" in manifest:
        try:
            if Path(manifest["checkpoint_path"]).resolve(strict=False) != checkpoint_path:
                return False
            candidates.append(("checkpoint_path", None))
        except (TypeError, ValueError):
            return False
    if "checkpoint" in manifest and isinstance(manifest["checkpoint"], Mapping):
        entry = manifest["checkpoint"]
        if "path" in entry:
            try:
                if Path(entry["path"]).resolve(strict=False) != checkpoint_path:
                    return False
            except (TypeError, ValueError):
                return False
        for key in ("sha256", "json_sha256"):
            if key in entry:
                candidates.append((f"checkpoint.{key}", entry[key]))
    sha_matches = [value for _, value in candidates if value is not None]
    if not candidates:
        return False
    if any(value is not None and str(value) != checkpoint_sha for _, value in candidates if value is not None):
        return False
    return len(sha_matches) > 0


def validate_clean_dev51_checkpoint(
    checkpoint_path: Path,
    *,
    clean_manifest_path: Path | None,
    results_root: Path | None = None,
    project_root: Path | None = None,
    expected_cell_id: int | None = None,
    expected_rpt_cycle: int | None = None,
    expected_protocol_history: str | None = None,
    allow_legacy: bool = False,
    require_manifest: bool = True,
    lineage_tier: str = "clean_dev51",
) -> dict[str, Any]:
    """Validate a checkpoint for clean Dev51 or historical-mechanism sensitivity.

    ``clean_dev51`` is the strict fail-closed tier for formal cross-cell
    calibration/prediction. ``historical_mechanism`` is explicitly limited to
    the approved original #37 Cell55 historical checkpoint for mechanism
    sensitivity; it is lineage-limited, is not clean Dev51 calibration, and
    still rejects sealed/test48 paths and trapping_pool legacy states.
    """

    if lineage_tier not in _VALID_LINEAGE_TIERS:
        raise CleanCheckpointRejected(f"unknown lineage_tier: {lineage_tier}")
    dev51 = registered_dev51_cell_ids(project_root)
    checkpoint_path = _guard_path(
        checkpoint_path,
        allowed_cell_ids=dev51,
        results_root=results_root,
        allow_legacy=allow_legacy,
        lineage_tier=lineage_tier,
    )
    if not checkpoint_path.is_file():
        raise CleanCheckpointRejected(f"checkpoint JSON not found: {checkpoint_path}")
    native_state = checkpoint_path.parent / "native_state.pkl"
    if not native_state.is_file():
        raise CleanCheckpointRejected("native_state.pkl missing beside checkpoint JSON")
    checkpoint_sha = _sha256_file(checkpoint_path)
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    provenance = payload.get("provenance") or {}
    cell_id = payload.get("cell_id", provenance.get("cell_id"))
    if cell_id is None:
        raise CleanCheckpointRejected("checkpoint lacks cell_id")
    cell_id = int(cell_id)
    if cell_id not in set(dev51):
        raise CleanCheckpointRejected(f"cell_id {cell_id} is not Dev51")
    rpt_cycle = payload.get("rpt_cycle", provenance.get("rpt_cycle"))
    if rpt_cycle is None:
        raise CleanCheckpointRejected("checkpoint lacks rpt_cycle")
    protocol = provenance.get("protocol_code") or provenance.get("protocol_history")
    if not protocol:
        raise CleanCheckpointRejected("checkpoint lacks protocol history/code")
    if expected_cell_id is not None and cell_id != int(expected_cell_id):
        raise CleanCheckpointRejected("checkpoint cell_id does not match expected")
    if expected_rpt_cycle is not None and int(rpt_cycle) != int(expected_rpt_cycle):
        raise CleanCheckpointRejected("checkpoint rpt_cycle does not match expected")
    if expected_protocol_history is not None and str(protocol) != str(expected_protocol_history):
        raise CleanCheckpointRejected("checkpoint protocol history does not match expected")
    trapping = provenance.get("trapping_pool")
    if isinstance(trapping, Mapping) and bool(trapping.get("enabled", False)):
        raise CleanCheckpointRejected("legacy trapping_pool coupling is not allowed")
    if (
        lineage_tier == "clean_dev51"
        and provenance.get("heldout_cells_excluded_verified") is not None
        and provenance.get("heldout_cells_excluded_verified") is not True
    ):
        raise CleanCheckpointRejected("checkpoint provenance denies clean lineage")
    if provenance.get("test48_read") is True:
        raise CleanCheckpointRejected("checkpoint provenance indicates test48 read")
    sealed_accessed = provenance.get("sealed_cells_accessed")
    if sealed_accessed:
        raise CleanCheckpointRejected("checkpoint provenance lists sealed cell access")

    manifest: Mapping[str, Any] | None = None
    if lineage_tier == "historical_mechanism" and cell_id != 55:
        raise CleanCheckpointRejected("historical_mechanism tier currently authorizes Cell55 only")
    if lineage_tier == "synthetic_reference_mechanism":
        if provenance.get("synthetic_reference") is not True:
            raise CleanCheckpointRejected("synthetic_reference_mechanism requires synthetic_reference=true provenance")
        if provenance.get("not_cell_calibrated") is not True:
            raise CleanCheckpointRejected("synthetic_reference_mechanism requires not_cell_calibrated=true provenance")
        if provenance.get("formal_clean_dev51") is not False:
            raise CleanCheckpointRejected("synthetic_reference_mechanism must not claim formal clean Dev51 lineage")
        if "issue39_synthetic_reference" not in str(provenance.get("lineage_label", "")):
            raise CleanCheckpointRejected("synthetic_reference_mechanism lacks issue39_synthetic_reference lineage label")
    if lineage_tier == "clean_dev51_cell_conditioned_11d_prior7d_mechanism":
        if provenance.get("cell_conditioned_11d") is not True:
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism requires cell_conditioned_11d=true"
            )
        if provenance.get("seven_d_cell_conditioned") is not False:
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism requires seven_d_cell_conditioned=false"
            )
        if provenance.get("seven_d_prior_reference") is not True:
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism requires seven_d_prior_reference=true"
            )
        if provenance.get("formal_clean_7d_calibration") is not False:
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism must not claim formal clean 7D calibration"
            )
        if provenance.get("synthetic_reference") is not False:
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism must not claim synthetic_reference=true"
            )
        if "issue39_clean_dev51_cell_conditioned_11d_prior7d" not in str(
            provenance.get("lineage_label", "")
        ):
            raise CleanCheckpointRejected(
                "clean_dev51_cell_conditioned_11d_prior7d_mechanism lacks lineage label"
            )
    if clean_manifest_path is not None:
        manifest_path = _guard_path(
            clean_manifest_path,
            allowed_cell_ids=dev51,
            results_root=results_root,
            allow_legacy=allow_legacy,
            lineage_tier=lineage_tier,
        )
        if not manifest_path.is_file():
            raise CleanCheckpointRejected(f"clean manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    elif require_manifest and lineage_tier == "clean_dev51":
        raise CleanCheckpointRejected("clean lineage manifest is required")
    if manifest is not None:
        if manifest.get("heldout_cells_excluded_verified") is not True:
            raise CleanCheckpointRejected("manifest heldout_cells_excluded_verified is not true")
        if manifest.get("test48_read") is not False:
            raise CleanCheckpointRejected("manifest test48_read must be explicitly false")
        if manifest.get("sealed_cells_accessed") not in ([], None):
            raise CleanCheckpointRejected("manifest reports sealed cell access")
        if manifest.get("sealed_cell_data_opened") not in (False, None):
            raise CleanCheckpointRejected("manifest reports sealed cell data opened")
        scope_text = " ".join(
            str(manifest.get(key, ""))
            for key in ("scope", "experiment", "source", "dataset_role", "description")
        ).lower()
        if "dev51" not in scope_text:
            raise CleanCheckpointRejected("manifest does not attest a Dev51-only scope")
        references = _collect_referenced_cells(manifest)
        if references & {int(v) for v in PREREGISTERED_CELL_IDS}:
            raise CleanCheckpointRejected("manifest references a preregistered sealed cell")
        if references - set(dev51):
            raise CleanCheckpointRejected(
                f"manifest references non-Dev51 cells: {sorted(references - set(dev51))}"
            )
        if not _manifest_binds_checkpoint(manifest, checkpoint_path, checkpoint_sha):
            raise CleanCheckpointRejected("clean manifest does not cryptographically bind this checkpoint JSON")
    historical = lineage_tier == "historical_mechanism"
    synthetic = lineage_tier == "synthetic_reference_mechanism"
    cell_conditioned_11d_prior7d = (
        lineage_tier == "clean_dev51_cell_conditioned_11d_prior7d_mechanism"
    )
    if historical:
        lineage_label = "historical_mechanism_stage_a_cell55_lineage_limited"
    elif synthetic:
        lineage_label = str(provenance.get("lineage_label"))
    elif cell_conditioned_11d_prior7d:
        lineage_label = str(provenance.get("lineage_label"))
    else:
        lineage_label = "clean_dev51_verified"
    return {
        "passed": True,
        "lineage_tier": lineage_tier,
        "lineage_label": lineage_label,
        "historical_mechanism_only": historical,
        "synthetic_reference_mechanism_only": synthetic,
        "clean_cell_conditioned_11d_prior7d_mechanism_only": cell_conditioned_11d_prior7d,
        "formal_calibration_allowed": lineage_tier == "clean_dev51",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_json_sha256": checkpoint_sha,
        "native_state_path": str(native_state.resolve()),
        "cell_id": cell_id,
        "rpt_cycle": int(rpt_cycle),
        "protocol_history": str(protocol),
        "dev51_cells_verified": True,
        "clean_lineage_verified": lineage_tier == "clean_dev51",
        "manifest_verified": manifest is not None,
    }
