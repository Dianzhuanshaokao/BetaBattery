from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cccv_simulation.issue39_clean7d_early import (
    Clean7DEarlyError,
    build_frozen_early_contract,
    fit_early_conditioned_parameters,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _manifest_payload(**quality_overrides):
    quality = {
        "cell_8_read": False,
        "exact_waveform_match": False,
        "heldout_cells_excluded_verified": True,
        "parameter_truth_available": False,
        "release_ready": False,
        "sac_read": False,
        "test48_read": False,
        "verdict_emitted": False,
    }
    quality.update(quality_overrides)
    return {
        "allowed_observed_cells": [55, 71, 54],
        "allowed_rpt_cycle": 100,
        "quality_flags": quality,
    }


def test_contract_has_no_implicit_allowlist_or_hardcoded_main_path() -> None:
    contract = build_frozen_early_contract(project_root=REPO_ROOT)
    authorization = contract["authorization_audit"]
    assert authorization["clean_11d_theta_artifacts_cells"] == []
    assert authorization["clean_11d_theta_manifest"] is None
    assert authorization["clean_11d_theta_manifest_validation"]["provided"] is False
    assert authorization["formal_7d_calibration_allowed"] is False
    assert authorization["formal_holdout_scoring_allowed"] is False
    expected_source = (
        REPO_ROOT
        / "results/issue-33-digital-twin/round5/round5_track2a_audit/track2a_source_lineage_report.md"
    )
    assert contract["frozen_groups_source"] == str(expected_source)


def test_contract_requires_verified_manifest_for_approved_cells(tmp_path: Path) -> None:
    unverified = tmp_path / "unverified.json"
    unverified.write_text(
        json.dumps(_manifest_payload(heldout_cells_excluded_verified=False)),
        encoding="utf-8",
    )
    contract = build_frozen_early_contract(
        project_root=REPO_ROOT, issue38_manifest_path=unverified
    )
    audit = contract["authorization_audit"]
    assert audit["clean_11d_theta_artifacts_cells"] == []
    assert audit["clean_11d_theta_manifest"] is None
    assert audit["clean_11d_theta_manifest_validation"]["verified"] is False
    assert any(
        "heldout_cells_excluded_verified" in reason
        for reason in audit["clean_11d_theta_manifest_validation"]["rejection_reasons"]
    )

    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps(_manifest_payload()), encoding="utf-8")
    contract = build_frozen_early_contract(
        project_root=REPO_ROOT, issue38_manifest_path=valid
    )
    audit = contract["authorization_audit"]
    assert audit["clean_11d_theta_artifacts_cells"] == [54, 55, 71]
    assert audit["clean_11d_theta_manifest"] == str(valid)
    assert audit["clean_11d_theta_manifest_validation"]["verified"] is True
    assert audit["formal_7d_calibration_allowed"] is False

    sealed = tmp_path / "sealed.json"
    payload = _manifest_payload()
    payload["allowed_observed_cells"] = [55, 9]
    sealed.write_text(json.dumps(payload), encoding="utf-8")
    contract = build_frozen_early_contract(
        project_root=REPO_ROOT, issue38_manifest_path=sealed
    )
    assert contract["authorization_audit"]["clean_11d_theta_artifacts_cells"] == []
    assert contract["authorization_audit"]["clean_11d_theta_manifest_validation"]["verified"] is False

    with pytest.raises(Clean7DEarlyError, match="not found"):
        build_frozen_early_contract(
            project_root=REPO_ROOT, issue38_manifest_path=tmp_path / "missing.json"
        )


def test_fit_budget_counts_every_forward_call() -> None:
    contract = build_frozen_early_contract(project_root=REPO_ROOT)
    names = [item["name"] for item in contract["registered_7d_prior"]["specs"]]
    free_axes = ["sei_lithium_diffusivity", "negative_lam_rate"]
    free_indices = [names.index(axis) for axis in free_axes]
    modes = np.asarray([item["mode"] for item in contract["registered_7d_prior"]["specs"]], dtype=float)
    matrix = np.asarray([[1.0, 0.2], [0.0, 1.5], [-0.7, 0.9], [0.4, -0.3]], dtype=float)
    truth = modes.copy()
    truth[free_indices[0]] += 0.12
    truth[free_indices[1]] += 0.18
    targets = matrix @ truth[free_indices]
    calls = {"count": 0}

    def forward(theta):
        calls["count"] += 1
        return matrix @ np.asarray(theta, dtype=float)[free_indices]

    fit = fit_early_conditioned_parameters(
        forward, targets, contract, free_axes=free_axes, budget=256, multi_start=3
    )
    assert fit.n_evaluations == calls["count"]
    assert fit.n_evaluations <= fit.budget
    # Optimization calls plus central-difference Jacobian and prediction/replay calls.
    assert fit.n_evaluations >= 2 * len(free_axes) + 2 + 1


def test_issue39_code_has_no_main_tree_absolute_path() -> None:
    files = sorted((REPO_ROOT / "scripts").glob("joule_mj1_issue39_*.py"))
    files += sorted((REPO_ROOT / "src/cccv_simulation").glob("issue39_*.py"))
    bad = [str(path.relative_to(REPO_ROOT)) for path in files if "/home/zxsun/BetaBattery" in path.read_text(encoding="utf-8")]
    assert bad == []
