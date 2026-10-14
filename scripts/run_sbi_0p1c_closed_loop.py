#!/usr/bin/env python
"""Close the loop on every encoded MJ1 RPT curve and publish the metric summary.

Slurm only: the DFN solves are the expensive part and belong on CPUcompute, not the login node.
The published posterior is pinned before anything is sampled, under the same registered
source-drift acceptance the 2026-10-13 evaluation used, so the weights this reports on are
identifiably job 38056's.
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import socket

from calibration.sbi_0p1c_closed_loop import load_config, run_closed_loop
from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_posterior_eval import verify_training_run


TRACKED_SOURCE = ("scripts/run_sbi_0p1c_closed_loop.py",
                  "src/calibration/sbi_0p1c_closed_loop.py",
                  "src/calibration/sbi_0p1c_posterior.py",
                  "src/calibration/sbi_0p1c_dfn_pilot.py",
                  "src/calibration/sbi_0p1c_observation.py",
                  "src/calibration/sbi_0p1c_prior.py",
                  "src/calibration/sbi_0p1c_initial_state.py",
                  "src/calibration/sbi_0p1c_diagnostics.py",
                  "src/calibration/sbi_0p1c_split.py",
                  "src/degradation/initialization.py",
                  "configs/cell_specs/lg_mj1_spec.py")
PACKAGES = ("numpy", "pandas", "pybamm", "casadi", "torch", "sbi")


def _parse_drift_acceptances(entries, parser):
    acceptances = {}
    for entry in entries or ():
        name, separator, rationale = entry.partition("=")
        if not separator or not rationale.strip():
            parser.error("--accept-source-drift takes NAME=RATIONALE, and the rationale cannot be empty")
        acceptances[name.strip()] = rationale.strip()
    return acceptances or None


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c_closed_loop.json")
    parser.add_argument("--split-config", type=Path, default=root / "configs/sbi_0p1c_real_split.json")
    parser.add_argument("--observation-root", type=Path,
                        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results"))
                        / "SBI_0.1C/observations")
    parser.add_argument("--run-root", type=Path,
                        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results"))
                        / "SBI_0.1C/training")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results")) / "SBI_0.1C")
    parser.add_argument("--training-config", type=Path, default=root / "configs/sbi_0p1c_training.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel DFN worker processes; each rebuilds the PyBaMM model")
    parser.add_argument("--accept-source-drift", action="append", metavar="NAME=RATIONALE",
                        help="accept that one tracked source file changed after the run published, with the "
                             "reason. Repeatable; recorded verbatim in the report")
    args = parser.parse_args()

    config = load_config(args.config)
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("the forward solves must run through Slurm, not on the login node")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    manifest, manifest_hash, source_verification = verify_training_run(
        args.run_root, config_path=root / "configs/sbi_0p1c_physical_prior.json",
        training_config_path=args.training_config,
        accepted_source_drift=_parse_drift_acceptances(args.accept_source_drift, parser))
    before = {name: sha256(root / name) for name in TRACKED_SOURCE}
    metadata = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "node": os.environ.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0],
        "workers": args.workers,
        "config_sha256": sha256(args.config), "split_config_sha256": sha256(args.split_config),
        "training_config_sha256": sha256(args.training_config),
        "training_manifest_sha256": manifest_hash,
        "training_run_status": manifest.get("status"),
        "source_verification": source_verification,
        "source_sha256": before,
        "package_versions": {name: importlib.metadata.version(name) for name in PACKAGES},
    }
    print(json.dumps(metadata, indent=2), flush=True)

    def progress(done, total):
        print(f"forward solves: {done}/{total}", flush=True)

    def verify_source_unchanged():
        changed = [name for name, digest in before.items() if sha256(root / name) != digest]
        if changed:
            raise RuntimeError(f"inference source changed during the run: {changed}")

    report = run_closed_loop(
        args.config, args.split_config, args.observation_root, args.run_root, args.output_dir,
        device=args.device, workers=args.workers, metadata=metadata, progress=progress,
        before_publish=verify_source_unchanged)
    print(json.dumps(report["counts"], indent=2), flush=True)
    print(json.dumps(report["headline"], indent=2), flush=True)
    print(f"published: {report['output_directory']}", flush=True)


if __name__ == "__main__":
    main()
