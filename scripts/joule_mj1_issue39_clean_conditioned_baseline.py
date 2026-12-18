#!/usr/bin/env python3
"""Build independent clean Dev51 11D-cell-conditioned / fixed-prior-7D RPT100 baseline.

Uses only approved Issue #38 Round 1 Track B 11D identified parameters for the
allowlisted training cells 55/71/54 (pure prior domain, RPT100 Dev51 observation)
plus the registered Li2025 7D prior centers as a shared fixed 7D reference.
This is a clean cell-conditioned 11D + prior-reference-7D mechanism trajectory;
7D parameters are NOT cell-conditioned and this is NOT formal clean 7D calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_reference_baseline import (  # noqa: E402
    FIXED_7D_LOG10_CENTERS,
    build_fresh_rpt100_baseline,
)

ALLOWED_CELLS = {54, 55, 71}
LINEAGE_LABEL = "issue39_clean_dev51_cell_conditioned_11d_prior7d_mechanism_only"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument("--protocol-history", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/home/zxsun/BetaBattery/data"))
    parser.add_argument("--results-root", type=Path, default=Path("/home/zxsun/BetaBattery/results"))
    args = parser.parse_args(argv)
    cell_id = int(args.cell_id)
    if cell_id not in ALLOWED_CELLS:
        print(json.dumps({"status": "rejected", "error": f"cell {cell_id} not in approved clean training subset {sorted(ALLOWED_CELLS)}"}))
        return 3
    source_root = args.source_root.expanduser().resolve()
    prepared_manifest_path = source_root / "prepared_manifest.json"
    results_manifest_path = source_root / "results_manifest.json"
    result_path = source_root / f"cell_{cell_id}_result.json"
    theta_path = source_root / f"cell_{cell_id}_local" / f"cell_{cell_id}_identified_curve.npz"
    for path in (prepared_manifest_path, results_manifest_path, result_path, theta_path):
        if not path.is_file():
            print(json.dumps({"status": "rejected", "error": f"missing clean source artifact: {path}"}))
            return 3
    prepared_manifest = json.loads(prepared_manifest_path.read_text(encoding="utf-8"))
    results_manifest = json.loads(results_manifest_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    quality = prepared_manifest.get("quality_flags") or results_manifest.get("qualityFlags") or {}
    allowed_observed = [int(v) for v in prepared_manifest.get("allowed_observed_cells", [])]
    blocked_reasons = []
    if (
        quality.get("test48_read") is not False
        or quality.get("sac_read") is not False
        or quality.get("cell_8_read") is not False
    ):
        blocked_reasons.append(f"upstream data isolation flags are not clean: {quality}")
    if set(allowed_observed) != ALLOWED_CELLS:
        blocked_reasons.append(f"upstream allowed_observed_cells mismatch: {allowed_observed}")
    if int(result.get("cell_id", -1)) != cell_id:
        blocked_reasons.append("result cell_id mismatch")
    if result.get("status") != "completed" or result.get("m1_passed") is not True:
        blocked_reasons.append("upstream identification did not complete with M1 passed")
    if blocked_reasons:
        print(json.dumps({"status": "rejected", "error": "; ".join(blocked_reasons)}))
        return 3
    theta_npz = np.load(theta_path, allow_pickle=False)
    theta = [float(v) for v in np.asarray(theta_npz["theta_11d"], dtype=float).reshape(-1)]
    if len(theta) != 11 or not np.isfinite(theta).all():
        print(json.dumps({"status": "rejected", "error": "source theta_11d is not a finite 11-vector"}))
        return 3
    extra_provenance = {
        "lineage_label": LINEAGE_LABEL,
        "cell_conditioned_11d": True,
        "partial_cell_conditioned_11d_only": True,
        "seven_d_cell_conditioned": False,
        "seven_d_prior_reference": True,
        "seven_d_prior_reference_values_log10": [float(v) for v in FIXED_7D_LOG10_CENTERS],
        "formal_clean_7d_calibration": False,
        "source_issue38_theta_artifact": str(theta_path),
        "source_issue38_theta_sha256": _sha256(theta_path),
        "source_issue38_result_artifact": str(result_path),
        "source_issue38_result_sha256": _sha256(result_path),
        "source_issue38_prepared_manifest_sha256": _sha256(prepared_manifest_path),
        "source_issue38_results_manifest_sha256": _sha256(results_manifest_path),
        "source_issue38_allowed_observed_cells": allowed_observed,
        "source_issue38_quality_flags": quality,
        "source_observation_cell_id": cell_id,
        "source_observation_unseen_holdout_claimed": False,
        "upstream_replay_is_same_curve_not_out_of_sample": True,
    }
    summary = build_fresh_rpt100_baseline(
        cell_id=cell_id,
        protocol_history=args.protocol_history,
        output_dir=args.output_dir,
        data_root=args.data_root,
        repo_root=ROOT,
        coords=theta,
        seven_d_log10_values=FIXED_7D_LOG10_CENTERS,
        lineage_label=LINEAGE_LABEL,
        synthetic_reference=False,
        not_cell_calibrated=True,
        formal_clean_dev51=False,
        parameter_source_label="clean Dev51 RPT100 cell-conditioned 11D theta (Issue #38 Round 1 Track B) + fixed registered Li2025 7D prior centers",
        extra_provenance=extra_provenance,
        eleven_d_source="issue39_clean_cell_conditioned_11d_from_issue38_allowed_training_cell",
        seven_d_role="explicit_prior_draw",
    )
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
