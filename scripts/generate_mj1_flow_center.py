#!/usr/bin/env python
"""Generate one SBI raw-flow center from a prepared MJ1 input."""

import argparse
import json
from pathlib import Path

import numpy as np

from calibration.mj1_direct_validation import _state_hash, write_json
from calibration.mj1_flow_center import RAW_FLOW_DRAWS, raw_flow_center
from calibration.mj1_pretrained_model import MODEL_SHA256, _load_native, _sha256


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, default=root / "data/VITO_MJ1/inference_MJ1_new_200.pkl"
    )
    parser.add_argument("--seed", type=int, default=0, choices=[0])
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("refusing to overwrite flow-center output")
    if args.output_dir.resolve().is_relative_to((root / "data").resolve()):
        raise ValueError("flow-center output cannot be written under data")
    if _sha256(args.model) != MODEL_SHA256:
        raise ValueError("unapproved model SHA256")
    observation = np.load(args.input, allow_pickle=False)
    model = _load_native(args.model)
    before = _state_hash(model)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    center = raw_flow_center(model._neural_net, observation, seed=args.seed)
    unchanged = _state_hash(model) == before and _sha256(args.model) == MODEL_SHA256
    if not unchanged:
        raise ValueError("model changed while generating flow center")
    args.output_dir.mkdir(parents=True)
    np.save(args.output_dir / "center_11.npy", center)
    report = {
        "kind": "sbi_raw_flow_center",
        "model_sha256": MODEL_SHA256,
        "input_sha256": _sha256(args.input),
        "draw_count": RAW_FLOW_DRAWS,
        "seed": args.seed,
        "center_method": "coordinatewise_median",
        "rejection_sampling": False,
        "acceptance_rate_evaluated": False,
        "formal_posterior": False,
        "model_unchanged": unchanged,
        "center_model_coordinates": center.tolist(),
    }
    write_json(args.output_dir / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
