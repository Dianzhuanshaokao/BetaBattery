#!/usr/bin/env python
"""Unified SBI_0.1C (11D protocol-agnostic) CLI: data prep, shards, training, eval, closed-loop."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile

import numpy as np

from data_processing.mj1_raw_qv import (
    load_config,
    prepare_observations,
    register_inputs,
    sha256,
    validate_output_root,
)
from data_processing.split import prepare_real_split
from identification_11d.startpoint_prior import prepare_prior
from identification_11d.startpoint_region_exploration import explore_regions
from identification_11d.startpoint_simulation import (
    collect_simulations,
    draw_candidates,
    prepare_simulations,
    run_pilot,
    run_shard,
)


def _parse_drift_acceptances(entries, parser):
    """Turn repeated NAME=RATIONALE flags into the mapping verify_training_run expects."""
    acceptances = {}
    for entry in entries or ():
        name, separator, rationale = entry.partition("=")
        if not separator or not rationale.strip():
            parser.error("--accept-source-drift takes NAME=RATIONALE, and the rationale cannot be empty")
        acceptances[name.strip()] = rationale.strip()
    return acceptances or None


def _training_summary(manifest):
    report = json.loads((Path(manifest["run_root"]) / "training_report.json").read_text())
    return {
        "status": manifest["status"],
        "run_root": manifest["run_root"],
        "device": manifest["device"],
        "epochs": report["epochs"],
        "epochs_planned": report["epochs_planned"],
        "epoch_time_s": report.get("epoch_time_s"),
        "wall_time_s": report.get("wall_time_s"),
        "progress_directory": manifest.get("progress_directory"),
        "registered_recipe_reproduced": manifest.get("registered_recipe_reproduced"),
        "registered_recipe_deviations": manifest.get("registered_recipe_deviations"),
        "model": manifest.get("model"),
        "node": os.getenv("SLURMD_NODENAME", socket.gethostname()),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }


def main():
    root = Path(__file__).resolve().parents[1]
    data_parent = Path(os.getenv("BETABATTERY_DATA_DIR", root / "data"))
    results_parent = Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "register",
            "prepare",
            "prior",
            "explore",
            "split",
            "prepare-simulations",
            "collect-simulations",
            "run-shard",
            "train-posterior",
            "train",
            "evaluate-posterior",
            "closed-loop",
            "real-identify",
            "pilot",
        ),
    )
    parser.add_argument("--data-root", type=Path, default=data_parent / "LG_MJ1")
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c_prior.json")
    parser.add_argument("--split-config", type=Path, default=root / "configs/internal/sbi_0p1c_real_split.json")
    parser.add_argument("--simulation-config", type=Path, default=root / "configs/sbi_0p1c_simulation.json")
    parser.add_argument("--training-config", type=Path, default=root / "configs/sbi_0p1c_posterior.json")
    parser.add_argument("--closed-loop-config", type=Path, default=root / "configs/sbi_0p1c_closed_loop.json")
    parser.add_argument("--real-id-config", type=Path, default=root / "configs/internal/sbi_0p1c_real_identification.json")
    parser.add_argument("--pilot-config", type=Path, default=None)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--epochs", type=int, help="short verification run only; recorded as a recipe deviation"
    )
    parser.add_argument(
        "--device", default=None, help="short verification run only; recorded as a recipe deviation"
    )
    parser.add_argument("--model-dir", type=Path, default=root / "model/11D/SBI_0.1C")
    parser.add_argument("--accept-source-drift", action="append", metavar="NAME=RATIONALE")
    parser.add_argument("--output-dir", type=Path, default=results_parent / "11D")
    parser.add_argument(
        "--source-audit-root",
        type=Path,
        default=results_parent / "7D/source_audit/discharge_source_audit",
    )
    parser.add_argument("--extracted-root", type=Path)
    parser.add_argument("--observation-root", type=Path, default=None)
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-proposals", type=int)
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
    if args.action == "run-shard":
        if args.run_root is None:
            parser.error("--run-root is required for run-shard")
        if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "CPUcompute":
            raise RuntimeError("forward execution requires Slurm on CPUcompute")
        runtime = {
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "slurm_array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID"),
            "partition": os.environ["SLURM_JOB_PARTITION"],
            "node": os.getenv("SLURMD_NODENAME", socket.gethostname()),
        }
        report = run_shard(args.run_root, args.shard_id, runtime=runtime)
        print(json.dumps(report, indent=2), flush=True)
        if report["status"] == "aborted_configuration_error":
            raise SystemExit(1)
        return
    if args.action in {"train-posterior", "train"}:
        from identification_11d.startpoint_training import train_posterior

        out = validate_output_root(args.output_dir)
        if args.action == "train":
            if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "GPUcompute":
                raise RuntimeError("training requires Slurm on GPUcompute; CPU nodes run the DFN, not the flow")
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("training requires a visible CUDA device; the registered recipe trains on 'cuda'")
            manifest = train_posterior(
                args.config, args.training_config, out, epochs=args.epochs, model_dir=args.model_dir
            )
            print(json.dumps(_training_summary(manifest), indent=2), flush=True)
        else:
            report = train_posterior(
                args.config, args.training_config, out, device=args.device, epochs=args.epochs
            )
            print(json.dumps(report, indent=2))
        return
    if args.action == "evaluate-posterior":
        from identification_11d.startpoint_posterior_eval import evaluate_posterior

        if args.run_root is None:
            parser.error("--run-root is required for evaluate-posterior")
        report = evaluate_posterior(
            args.config,
            args.training_config,
            args.run_root,
            args.output_dir,
            device=args.device or "cpu",
            accepted_source_drift=_parse_drift_acceptances(args.accept_source_drift, parser),
        )
        print(json.dumps(report, indent=2))
        return
    if args.action in {"closed-loop", "real-identify"}:
        from identification_11d.startpoint_posterior_eval import verify_training_run

        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("the forward solve must run through Slurm, not on the login node")
        run_root = args.run_root or (results_parent / "SBI_0.1C/training")
        manifest = verify_training_run(run_root, config_path=root / "configs/sbi_0p1c_prior.json")
        if args.action == "closed-loop":
            from identification_11d.startpoint_closed_loop import run_closed_loop

            if args.workers < 1:
                parser.error("--workers must be at least 1")
            meta = {
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
                "node": os.environ.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0],
                "workers": args.workers,
                "config_sha256": sha256(args.closed_loop_config),
                "split_config_sha256": sha256(args.split_config),
                "training_config_sha256": sha256(args.training_config),
                "training_run_status": manifest.get("status"),
            }
            report = run_closed_loop(
                args.closed_loop_config,
                args.split_config,
                args.observation_root,
                run_root,
                args.output_dir,
                device=args.device or "cpu",
                workers=args.workers,
                metadata=meta,
            )
            print(json.dumps(report["headline"], indent=2), flush=True)
        else:
            from identification_11d.startpoint_real_identification import identify_real_observation

            meta = {
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
                "node": os.environ.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0],
                "config_sha256": sha256(args.real_id_config),
                "split_config_sha256": sha256(args.split_config),
                "training_config_sha256": sha256(args.training_config),
                "training_run_status": manifest.get("status"),
            }
            report = identify_real_observation(
                args.real_id_config,
                args.split_config,
                args.observation_root,
                run_root,
                args.output_dir,
                device=args.device or "cpu",
                metadata=meta,
            )
            print(json.dumps(report, indent=2), flush=True)
        return
    if args.action == "pilot":
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("DFN trials must run through Slurm, not on the login node")
        out = validate_output_root(args.output_dir)
        config = load_config(args.config)
        pilot_cfg_path = args.pilot_config or args.simulation_config
        pilot = json.loads(pilot_cfg_path.read_text())
        node = os.environ.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0]
        candidates = draw_candidates(config, pilot)
        candidate_hash = hashlib.sha256(np.asarray(candidates, dtype="<f8").tobytes()).hexdigest()
        resolved_data_parent = args.data_root.parent if args.data_root.name == "LG_MJ1" else args.data_root
        old_model = resolved_data_parent / "VITO_MJ1/inference_MJ1_new_200.pkl"
        old_model_hash = sha256(old_model) if old_model.exists() else None
        degradation_hash = sha256(root / "configs/internal/joule_mj1_7d_prior_margins.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(out.parent).free < 5 * 1024**3:
            raise OSError("pilot results filesystem has less than 5 GiB free")
        with tempfile.TemporaryFile(dir=out.parent) as probe:
            probe.write(b"SBI_0.1C write probe")
            probe.flush()
        metadata = {
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "node": node,
            "base_config_sha256": sha256(args.config),
            "pilot_config_sha256": sha256(pilot_cfg_path),
            "protected_1c_model_sha256": old_model_hash,
            "7d_prior_sha256": degradation_hash,
            "protected_1c_model_status": "hash_verified" if old_model_hash else "absent_not_required",
            "author_source_sha256": config["prior"].get("source_sha256"),
            "author_source_status": "registered_provenance_not_read_at_runtime",
            "candidate_coordinates_sha256": candidate_hash,
            "package_versions": {
                name: importlib.metadata.version(name) for name in ("pybamm", "casadi", "numpy", "pandas")
            },
        }
        report = run_pilot(config, pilot, out, metadata=metadata)
        print(json.dumps(report, indent=2), flush=True)
        if report["status"] == "aborted_configuration_error":
            raise SystemExit(1)
        return
    if args.action == "split":
        report = prepare_real_split(args.split_config, args.observation_root, args.output_dir)
        print(json.dumps(report, indent=2))
        return
    config = load_config(args.config)
    resolved_data_parent = args.data_root.parent if args.data_root.name == "LG_MJ1" else args.data_root
    old_model = resolved_data_parent / "VITO_MJ1/inference_MJ1_new_200.pkl"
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
            args.config,
            args.observation_root,
            args.output_dir,
            count=20000 if args.count is None else args.count,
            seed=args.seed,
            max_proposals=100000 if args.max_proposals is None else args.max_proposals,
        )
        print(json.dumps(report, indent=2))
        return
    if args.extracted_root is None:
        parser.error("--extracted-root is required for register/prepare; historical paths are provenance only")
    if args.action == "register":
        report = register_inputs(args.data_root, args.source_audit_root, args.extracted_root, args.output_dir)
    else:
        report = prepare_observations(args.config, args.output_dir / "inputs", args.extracted_root, args.data_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
