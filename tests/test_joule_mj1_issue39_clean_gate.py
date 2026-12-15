from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cccv_simulation.issue39_clean_gate import (
    CleanCheckpointRejected,
    validate_clean_dev51_checkpoint,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_checkpoint(
    base: Path,
    *,
    cell_id: int = 54,
    rpt_cycle: int = 200,
    protocol: str = "DDHHH",
    trapping: bool = False,
) -> Path:
    checkpoint = base / "continuation_tail" / "endpoint_checkpoint.json"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    (checkpoint.parent / "native_state.pkl").write_bytes(b"synthetic-state")
    payload = {
        "cell_id": cell_id,
        "rpt_cycle": rpt_cycle,
        "provenance": {
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "protocol_code": protocol,
            "completed_cycle": rpt_cycle,
            "heldout_cells_excluded_verified": True,
            "test48_read": False,
            "sealed_cells_accessed": [],
        },
    }
    if trapping:
        payload["provenance"]["trapping_pool"] = {"enabled": True}
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    return checkpoint


def _write_manifest(path: Path, checkpoint: Path, *, verified: bool = True) -> Path:
    manifest = {
        "scope": "issue38_track_b_clean_dev51",
        "heldout_cells_excluded_verified": verified,
        "test48_read": False,
        "sealed_cells_accessed": [],
        "checkpoint_json_sha256": _sha(checkpoint),
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_clean_dev51_checkpoint_passes_with_bound_manifest(tmp_path: Path) -> None:
    results = tmp_path / "results"
    checkpoint = _write_checkpoint(results / "CCCV/issue38_clean/cell_54/rpt_200")
    manifest = _write_manifest(tmp_path / "clean_manifest.json", checkpoint)
    attestation = validate_clean_dev51_checkpoint(
        checkpoint,
        clean_manifest_path=manifest,
        results_root=results,
        project_root=Path(__file__).resolve().parents[1],
        expected_cell_id=54,
        expected_rpt_cycle=200,
        expected_protocol_history="DDHHH",
    )
    assert attestation["passed"] is True
    assert attestation["clean_lineage_verified"] is True
    assert attestation["cell_id"] == 54


def test_clean_gate_rejects_legacy_contaminated_and_invalid(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    results = tmp_path / "results"
    legacy = _write_checkpoint(
        results / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55/rpt_200",
        cell_id=55,
        protocol="DHMMM",
    )
    manifest = _write_manifest(tmp_path / "manifest_legacy.json", legacy)
    with pytest.raises(CleanCheckpointRejected, match="legacy"):
        validate_clean_dev51_checkpoint(
            legacy,
            clean_manifest_path=manifest,
            results_root=results,
            project_root=project_root,
        )
    clean = _write_checkpoint(results / "CCCV/clean/cell_54/rpt_200")
    clean_manifest = _write_manifest(tmp_path / "manifest_clean.json", clean)
    # Missing manifest fails closed.
    with pytest.raises(CleanCheckpointRejected):
        validate_clean_dev51_checkpoint(
            clean, clean_manifest_path=None, results_root=results, project_root=project_root
        )
    # False verification flag.
    bad_manifest = _write_manifest(tmp_path / "manifest_bad.json", clean, verified=False)
    with pytest.raises(CleanCheckpointRejected, match="heldout_cells_excluded_verified"):
        validate_clean_dev51_checkpoint(
            clean, clean_manifest_path=bad_manifest, results_root=results, project_root=project_root
        )
    # Hash mismatch.
    mismatch_manifest = tmp_path / "manifest_mismatch.json"
    manifest_payload = json.loads(clean_manifest.read_text(encoding="utf-8"))
    manifest_payload["checkpoint_json_sha256"] = "0" * 64
    mismatch_manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
    with pytest.raises(CleanCheckpointRejected, match="cryptographically bind"):
        validate_clean_dev51_checkpoint(
            clean, clean_manifest_path=mismatch_manifest, results_root=results, project_root=project_root
        )
    # Sealed cell path is rejected before reading.
    sealed_path = _write_checkpoint(results / "CCCV/clean/cell_9/rpt_200", cell_id=9)
    sealed_manifest = _write_manifest(tmp_path / "manifest_sealed.json", sealed_path)
    with pytest.raises(CleanCheckpointRejected, match="sealed cell"):
        validate_clean_dev51_checkpoint(
            sealed_path,
            clean_manifest_path=sealed_manifest,
            results_root=results,
            project_root=project_root,
        )
    # Legacy trapping pool in provenance is rejected.
    trapped = _write_checkpoint(results / "CCCV/other/cell_54/rpt_200", trapping=True)
    trapped_manifest = _write_manifest(tmp_path / "manifest_trapped.json", trapped)
    with pytest.raises(CleanCheckpointRejected, match="trapping_pool"):
        validate_clean_dev51_checkpoint(
            trapped,
            clean_manifest_path=trapped_manifest,
            results_root=results,
            project_root=project_root,
        )
    # Non-Dev51 (validation) cell is rejected.
    non_dev51 = _write_checkpoint(results / "CCCV/clean/cell_12/rpt_200", cell_id=12)
    non_manifest = _write_manifest(tmp_path / "manifest_non_dev51.json", non_dev51)
    with pytest.raises(CleanCheckpointRejected, match="Dev51"):
        validate_clean_dev51_checkpoint(
            non_dev51,
            clean_manifest_path=non_manifest,
            results_root=results,
            project_root=project_root,
        )
    # Expected metadata mismatch.
    with pytest.raises(CleanCheckpointRejected, match="protocol"):
        validate_clean_dev51_checkpoint(
            clean,
            clean_manifest_path=clean_manifest,
            results_root=results,
            project_root=project_root,
            expected_protocol_history="DHMMM",
        )
