#!/usr/bin/env python
"""Register or encode the independent SBI_0.1C sources; never launch compute implicitly."""

import argparse
import json
import os
from pathlib import Path

from calibration.sbi_0p1c_intake import register_inputs, sha256
from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_preparation import prepare_observations


def main():
    root = Path(__file__).resolve().parents[1]
    data_parent = Path(os.getenv("BETABATTERY_DATA_DIR", root / "data"))
    results_parent = Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "prepare"))
    parser.add_argument("--data-root", type=Path, default=data_parent / "LG_MJ1")
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c.json")
    parser.add_argument("--output-dir", type=Path, default=results_parent / "SBI_0.1C")
    parser.add_argument("--source-audit-root", type=Path,
                        default=results_parent / "joule_mj1/discharge_source_audit")
    parser.add_argument("--extracted-root", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    source = root / config["prior"]["source_path"]
    if sha256(source) != config["prior"]["source_sha256"]:
        raise ValueError("author prior source hash changed")
    old_model = data_parent / "VITO_MJ1/inference_MJ1_new_200.pkl"
    if old_model.exists() and sha256(old_model) != config["protected_pretrained_model_sha256"]:
        raise ValueError("protected original 1C model hash changed")
    if args.extracted_root is None:
        verification = json.loads((args.data_root / "manifests/joule_discharge_verification.json").read_text())
        args.extracted_root = Path(verification["archive"]["extracted_root"])
    if args.action == "register":
        report = register_inputs(args.data_root, args.source_audit_root,
                                 args.extracted_root, args.output_dir)
    else:
        report = prepare_observations(args.config, args.output_dir / "inputs",
                                      args.extracted_root, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
