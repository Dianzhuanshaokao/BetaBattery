#!/usr/bin/env python
"""Register, encode, split, explore or train SBI_0.1C; observation work never solves the DFN."""

import argparse
import json
import os
from pathlib import Path

from calibration.sbi_0p1c_observation import (
    load_config, prepare_observations, register_inputs, sha256,
)
from calibration.sbi_0p1c_prior import prepare_prior
from calibration.sbi_0p1c_region_exploration import explore_regions
from calibration.sbi_0p1c_split import prepare_real_split
from calibration.sbi_0p1c_simulation import prepare_simulations, collect_simulations


def _parse_drift_acceptances(entries, parser):
    """Turn repeated NAME=RATIONALE flags into the mapping verify_training_run expects."""
    acceptances = {}
    for entry in entries or ():
        name, separator, rationale = entry.partition("=")
        if not separator or not rationale.strip():
            parser.error("--accept-source-drift takes NAME=RATIONALE, and the rationale cannot be empty")
        acceptances[name.strip()] = rationale.strip()
    return acceptances or None


def main():
    root = Path(__file__).resolve().parents[1]
    data_parent = Path(os.getenv("BETABATTERY_DATA_DIR", root / "data"))
    results_parent = Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "prepare", "prior", "explore", "split", "prepare-simulations",
                                           "collect-simulations", "train-posterior", "evaluate-posterior"))
    parser.add_argument("--data-root", type=Path, default=data_parent / "LG_MJ1")
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c_prior.json")
    parser.add_argument("--split-config", type=Path, default=root / "configs/internal/sbi_0p1c_real_split.json")
    parser.add_argument("--simulation-config", type=Path, default=root / "configs/sbi_0p1c_simulation.json")
    parser.add_argument("--training-config", type=Path, default=root / "configs/sbi_0p1c_posterior.json")
    parser.add_argument("--run-root", type=Path,
                        help="explicit frozen run: the simulation root for collect-simulations, the trained "
                             "posterior root for evaluate-posterior")
    parser.add_argument("--epochs", type=int, help="short verification run only; recorded as a recipe deviation")
    parser.add_argument("--device", help="short verification run only; recorded as a recipe deviation")
    parser.add_argument("--accept-source-drift", action="append", metavar="NAME=RATIONALE",
                        help="evaluate-posterior only: accept that one tracked source file changed after the run "
                             "published, with the reason. Repeatable; recorded verbatim in the report")
    parser.add_argument("--output-dir", type=Path, default=results_parent / "11D")
    parser.add_argument("--source-audit-root", type=Path,
                        default=results_parent / "7D/source_audit/discharge_source_audit")
    parser.add_argument("--extracted-root", type=Path)
    parser.add_argument("--observation-root", type=Path, default=None)
    parser.add_argument("--count", type=int, help="mathematical prior draws only; required for prior")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-proposals", type=int, help="finite rejection budget; default 100*count")
    args = parser.parse_args()
    if args.observation_root is None:
        args.observation_root = args.data_root / "observations"
    if args.action == "prepare-simulations":
        report = prepare_simulations(args.config, args.simulation_config, args.output_dir)
        print(json.dumps(report, indent=2))
        return
    if args.action == "collect-simulations":
        if args.run_root is None:
            parser.error("--run-root is required for collect-simulations")
        print(json.dumps(collect_simulations(args.run_root), indent=2))
        return
    if args.action == "train-posterior":
        from calibration.sbi_0p1c_training import train_posterior

        report = train_posterior(args.config, args.training_config, args.output_dir,
                                 device=args.device, epochs=args.epochs)
        print(json.dumps(report, indent=2))
        return
    if args.action == "evaluate-posterior":
        from calibration.sbi_0p1c_posterior_eval import evaluate_posterior

        if args.run_root is None:
            parser.error("--run-root is required for evaluate-posterior")
        report = evaluate_posterior(args.config, args.training_config, args.run_root, args.output_dir,
                                    device=args.device or "cpu",
                                    accepted_source_drift=_parse_drift_acceptances(args.accept_source_drift, parser))
        print(json.dumps(report, indent=2))
        return
    if args.action == "split":
        report = prepare_real_split(args.split_config, args.observation_root, args.output_dir)
        print(json.dumps(report, indent=2))
        return
    config = load_config(args.config)
    old_model = data_parent / "VITO_MJ1/inference_MJ1_new_200.pkl"
    if old_model.exists() and sha256(old_model) != config["protected_pretrained_model_sha256"]:
        raise ValueError("protected original 1C model hash changed")
    if args.action == "prior":
        if args.count is None:
            parser.error("--count is required for prior")
        report = prepare_prior(args.config, args.count, args.seed, args.output_dir, args.max_proposals)
        print(json.dumps(report, indent=2))
        return
    if args.action == "explore":
        report = explore_regions(
            args.config, args.observation_root, args.output_dir,
            count=20000 if args.count is None else args.count, seed=args.seed,
            max_proposals=100000 if args.max_proposals is None else args.max_proposals,
        )
        print(json.dumps(report, indent=2))
        return
    if args.extracted_root is None:
        parser.error("--extracted-root is required for register/prepare; historical paths are provenance only")
    if args.action == "register":
        report = register_inputs(args.data_root, args.source_audit_root,
                                 args.extracted_root, args.output_dir)
    else:
        report = prepare_observations(args.config, args.output_dir / "inputs",
                                      args.extracted_root, args.data_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
