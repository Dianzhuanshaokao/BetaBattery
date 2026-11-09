#!/usr/bin/env python3
"""Train the shared SNPE-C 7D interval model from simulation dataset.npz."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibration.joule_mj1_7d_interval_model import train_interval_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="simulation dataset.npz")
    parser.add_argument("--manifest", type=Path, help="authoritative interval index; defaults to sibling interval_index.json")
    parser.add_argument("--config", type=Path, help="posterior configuration JSON")
    parser.add_argument("--output-dir", required=True, type=Path, help="new model artifact directory")
    parser.add_argument(
        "--epochs", type=int,
        help="explicit short run override for temporary smoke checks; defaults to the registered 200 epochs",
    )
    args = parser.parse_args()

    def report_epoch(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    metadata = train_interval_model(
        args.dataset,
        args.output_dir,
        config=args.config,
        manifest_path=args.manifest,
        on_epoch=report_epoch,
        epochs=args.epochs,
    )
    summary = {
        "status": metadata["status"],
        "artifact_dir": str(args.output_dir),
        "feature_count": metadata["feature_count"],
        "rows_by_split": metadata["dataset"]["rows_by_split"],
        "best_epoch": metadata["training"]["best_epoch"],
        "best_validation_nll": metadata["training"]["best_validation_nll"],
        "test_nll": metadata["training"]["test_nll"],
        "parameter_truth_available": metadata["parameter_truth_available"],
        "scientific_acceptance": metadata["scientific_acceptance"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
