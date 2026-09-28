#!/usr/bin/env python
"""Build the sparse five-channel MJ1 degradation observation manifest."""

import argparse
import json
from pathlib import Path

from calibration.mj1_degradation_observations import build_manifest


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=root / "data/VITO_MJ1")
    parser.add_argument(
        "--centers-root",
        type=Path,
        default=root / "results/sbi_lg_mj1/sbi_raw_flow_centers/20260922T154500Z",
    )
    parser.add_argument(
        "--bol-summary",
        type=Path,
        default=root / "results/sbi_lg_mj1/bol_comparison/20260923_cccv_run03/bol_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results/degradation_calibration/lg_mj1_25c/observation_manifest",
    )
    args = parser.parse_args()
    manifest = build_manifest(
        project_root=root,
        data_root=args.data_root,
        centers_root=args.centers_root,
        bol_summary_path=args.bol_summary,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
