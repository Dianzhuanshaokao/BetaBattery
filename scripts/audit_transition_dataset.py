#!/usr/bin/env python3
"""Run the Route A fail-closed quality gate on a saved transition dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from degradation.transition_audit import audit_transition_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("results/transition_data/oxford_transitions_physics.npz"),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=Path("results/transition_data/transition_audit.json"),
    )
    args = parser.parse_args()
    data_path = args.data_path if args.data_path.is_absolute() else PROJECT_ROOT / args.data_path
    output_path = args.audit_output if args.audit_output.is_absolute() else PROJECT_ROOT / args.audit_output
    with np.load(data_path) as dataset:
        report = audit_transition_arrays({key: dataset[key] for key in dataset.files})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Audit report written to {output_path}")


if __name__ == "__main__":
    main()
