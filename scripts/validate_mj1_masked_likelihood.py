#!/usr/bin/env python
"""Validate the registered MJ1 five-channel masked likelihood contract."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibration.mj1_degradation_likelihood import (
    channel_spans,
    masked_student_t_nll,
    relative_observations,
)
from calibration.mj1_degradation_observations import DEGRADATION_FEATURE_NAMES, sha256


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=root / "results/degradation_calibration/lg_mj1_25c/observation_manifest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results/degradation_calibration/lg_mj1_25c/likelihood_validation",
    )
    parser.add_argument("--dof", type=float, default=4.0)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    stage = output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists() or stage.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir} or {stage}")

    source_manifest_path = args.manifest_dir / "manifest.json"
    observations_path = args.manifest_dir / "observations.csv"
    source_manifest = json.loads(source_manifest_path.read_text())
    if sha256(observations_path) != source_manifest["observations_sha256"]:
        raise ValueError("observation CSV hash does not match its manifest")
    observations = pd.read_csv(observations_path)
    relative, mask, references = relative_observations(observations)
    scales = channel_spans(relative, mask)

    self_fit = masked_student_t_nll(
        relative, relative, mask, scales=scales, dof=args.dof
    )
    shifted = relative.copy()
    for feature_idx, scale in enumerate(scales):
        shifted[mask[:, feature_idx], feature_idx] += scale
    one_scale_shift = masked_student_t_nll(
        shifted, relative, mask, scales=scales, dof=args.dof
    )
    buffered = masked_student_t_nll(
        np.where(mask, relative, -1e12),
        np.where(mask, relative, 1e12),
        mask,
        scales=scales,
        dof=args.dof,
    )

    expected_counts = [source_manifest["observed_counts"][name] for name in DEGRADATION_FEATURE_NAMES]
    checks = {
        "counts_match_manifest": self_fit["counts"] == expected_counts,
        "one_scale_shift_increases_nll": one_scale_shift["total_nll"] > self_fit["total_nll"],
        "missing_placeholder_invariant": bool(
            np.isclose(buffered["total_nll"], self_fit["total_nll"], rtol=0, atol=1e-12)
        ),
        "missing_relative_values_remain_nan": int(np.isfinite(relative[~mask]).sum()) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"masked likelihood validation failed: {checks}")

    report = {
        "kind": "masked_likelihood_validation",
        "scope": "registered observation transformation and likelihood contract; not a degradation posterior",
        "p2d_simulations_run": 0,
        "feature_order": list(DEGRADATION_FEATURE_NAMES),
        "reference_policy": {
            "soh_pct": "per-cell first valid SOH; value-reference",
            "resistance_ohm": "per-cell first valid R; value/reference-1",
            "lli_pct": "per-cell first published DVA; value-reference",
            "lam_ne_pct": "per-cell first published DVA; value-reference",
            "lam_pe_pct": "per-cell first published DVA; value-reference",
        },
        "normalization": "per-channel observed q95-q05",
        "student_t_dof": args.dof,
        "channel_weights": "equal after per-channel observed-count averaging",
        "source_manifest": str(source_manifest_path.resolve().relative_to(root)),
        "source_manifest_sha256": sha256(source_manifest_path),
        "source_observations_sha256": sha256(observations_path),
        "references": references,
        "self_fit": self_fit,
        "one_scale_shift": one_scale_shift,
        "checks": checks,
    }
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    (stage / "validation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    stage.rename(output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
