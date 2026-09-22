#!/usr/bin/env python
"""MJ1 parameter-identification entry: prepare inputs / inspect fixed model, no sampling yet."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from calibration.mj1_identification import prepare_input
from calibration.mj1_pretrained_model import inspect_model


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare-input", "inspect-model"])
    parser.add_argument("--cell-id", type=int)
    parser.add_argument("--data-root", type=Path, default=root / "data/VITO_MJ1")
    parser.add_argument(
        "--model", type=Path, default=root / "data/VITO_MJ1/inference_MJ1_new_200.pkl"
    )
    parser.add_argument("--provenance", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=root / "results/sbi_lg_mj1/identification"
    )
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.data_root.resolve()):
        raise ValueError("identification outputs must not be written inside data")
    if args.action == "prepare-input" and args.cell_id is None:
        parser.error("--cell-id is required for prepare-input")
    target = args.output_dir / (
        f"cell_{args.cell_id}" if args.action == "prepare-input" else "model"
    )
    if target.exists():
        raise FileExistsError("refusing to overwrite an identification artifact")
    prepared = None
    if args.action == "prepare-input":
        provenance_path = (
            args.provenance
            or args.data_root / "manifests/sbi_mj1_model_provenance.json"
        )
        provenance = json.loads(provenance_path.read_text())
        prepared = prepare_input(
            args.data_root / "cleaned" / f"cell_{args.cell_id}", provenance
        )
        report = prepared.report
        if report["cell_id"] != args.cell_id:
            raise ValueError(
                "requested cell identity does not match canonical metadata"
            )
    else:
        report = inspect_model(args.model)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".mj1-identification-", dir=target.parent
    ) as temporary:
        stage = Path(temporary) / target.name
        stage.mkdir()
        if prepared is not None:
            np.save(stage / "observation_100.npy", prepared.inference)
            np.save(stage / "blind_observation_100.npy", prepared.blind)
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        stage.rename(target)
    print(
        json.dumps(dict(output=str(target), report=report), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
