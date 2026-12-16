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


def test_historical_mechanism_tier_allows_only_approved_cell55_root_and_keeps_trapping_block(tmp_path: Path) -> None:
    results = tmp_path / "results"
    project_root = Path(__file__).resolve().parents[1]
    checkpoint = _write_checkpoint(
        results / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55/rpt_400",
        cell_id=55,
        rpt_cycle=400,
        protocol="DHMMM",
    )
    attestation = validate_clean_dev51_checkpoint(
        checkpoint,
        clean_manifest_path=None,
        results_root=results,
        project_root=project_root,
        expected_protocol_history="DHMMM",
        lineage_tier="historical_mechanism",
    )
    assert attestation["passed"] is True
    assert attestation["lineage_tier"] == "historical_mechanism"
    assert attestation["historical_mechanism_only"] is True
    assert attestation["clean_lineage_verified"] is False
    assert attestation["formal_calibration_allowed"] is False
    # trapping_pool is still rejected in the historical tier.
    trapped = _write_checkpoint(
        results / "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/cell_55/rpt_300",
        cell_id=55,
        rpt_cycle=300,
        protocol="DHMMM",
        trapping=True,
    )
    with pytest.raises(CleanCheckpointRejected, match="trapping_pool"):
        validate_clean_dev51_checkpoint(
            trapped,
            clean_manifest_path=None,
            results_root=results,
            project_root=project_root,
            lineage_tier="historical_mechanism",
        )
    # Other legacy roots (e.g., cell81 coupled_191d) are rejected in historical tier.
    other = _write_checkpoint(
        results / "MSCC/joule_mj1_stage_a_nonlinear_m3/coupled_191d_development/native_chains/cell_81/rpt_100",
        cell_id=81,
        rpt_cycle=100,
        protocol="DHHHH",
    )
    with pytest.raises(CleanCheckpointRejected, match="historical_mechanism tier"):
        validate_clean_dev51_checkpoint(
            other,
            clean_manifest_path=None,
            results_root=results,
            project_root=project_root,
            lineage_tier="historical_mechanism",
        )


def test_cell_conditioned_11d_prior7d_tier_requires_explicit_hybrid_flags_and_path(tmp_path: Path) -> None:
    results = tmp_path / "results"
    project_root = Path(__file__).resolve().parents[1]
    checkpoint = _write_checkpoint(
        results / "CCCV/issue39_heterogeneity/clean_cell_conditioned_11d_cell54_rpt100/continuation_tail",
        cell_id=54,
        rpt_cycle=100,
        protocol="DDHHH",
    )
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["provenance"].update(
        {
            "lineage_label": "issue39_clean_dev51_cell_conditioned_11d_prior7d_mechanism_only",
            "cell_conditioned_11d": True,
            "seven_d_cell_conditioned": False,
            "seven_d_prior_reference": True,
            "formal_clean_7d_calibration": False,
            "synthetic_reference": False,
        }
    )
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    attestation = validate_clean_dev51_checkpoint(
        checkpoint,
        clean_manifest_path=None,
        results_root=results,
        project_root=project_root,
        expected_protocol_history="DDHHH",
        lineage_tier="clean_dev51_cell_conditioned_11d_prior7d_mechanism",
    )
    assert attestation["passed"] is True
    assert attestation["clean_cell_conditioned_11d_prior7d_mechanism_only"] is True
    assert attestation["formal_calibration_allowed"] is False
    # Must not accidentally claim full cell-conditioned 7D calibration.
    payload["provenance"]["seven_d_cell_conditioned"] = True
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CleanCheckpointRejected, match="seven_d_cell_conditioned"):
        validate_clean_dev51_checkpoint(
            checkpoint,
            clean_manifest_path=None,
            results_root=results,
            project_root=project_root,
            lineage_tier="clean_dev51_cell_conditioned_11d_prior7d_mechanism",
        )
    # Wrong root is rejected for this tier.
    wrong_root = results / "CCCV/issue39_heterogeneity/reference_baseline_cell54_rpt100"
    wrong = _write_checkpoint(wrong_root, cell_id=54, rpt_cycle=100, protocol="DDHHH")
    payload = json.loads(wrong.read_text(encoding="utf-8"))
    payload["provenance"].update(
        {
            "lineage_label": "issue39_clean_dev51_cell_conditioned_11d_prior7d_mechanism_only",
            "cell_conditioned_11d": True,
            "seven_d_cell_conditioned": False,
            "seven_d_prior_reference": True,
            "formal_clean_7d_calibration": False,
            "synthetic_reference": False,
        }
    )
    wrong.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CleanCheckpointRejected, match="clean_dev51_cell_conditioned"):
        validate_clean_dev51_checkpoint(
            wrong,
            clean_manifest_path=None,
            results_root=results,
            project_root=project_root,
            lineage_tier="clean_dev51_cell_conditioned_11d_prior7d_mechanism",
        )
