#!/usr/bin/env python
"""Train the SBI_0.1C 200D -> 11D SNPE/NSF posterior on one GPU node.

This worker never samples the prior, never solves a DFN and never touches the real
cells: it consumes the frozen success-conditioned dataset and writes an estimator.
"""

import argparse
import json
import os
from pathlib import Path
import socket

from calibration.sbi_0p1c_observation import validate_output_root
from calibration.sbi_0p1c_training import train_posterior


def summary(manifest):
    """The run's headline numbers, read back from the artifacts it just published.

    ``train_posterior`` returns the manifest, which indexes the run; the per-epoch numbers
    live in ``training_report.json`` inside the run. Reaching for them on the manifest is
    what killed job 37747 after a successful two-epoch run on c3, so the report is read
    from disk here instead -- which also proves the published report parses.
    """
    report = json.loads((Path(manifest["run_root"]) / "training_report.json").read_text())
    return {
        "status": manifest["status"], "run_root": manifest["run_root"], "device": manifest["device"],
        "epochs": report["epochs"], "epochs_planned": report["epochs_planned"],
        "epoch_time_s": report["epoch_time_s"], "wall_time_s": report["wall_time_s"],
        "progress_directory": manifest["progress_directory"],
        "registered_recipe_reproduced": manifest["registered_recipe_reproduced"],
        "registered_recipe_deviations": manifest["registered_recipe_deviations"],
        "model": manifest["model"],
        "node": os.getenv("SLURMD_NODENAME", socket.gethostname()),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c_prior.json")
    parser.add_argument("--training-config", type=Path, default=root / "configs/sbi_0p1c_posterior.json")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.getenv("BETABATTERY_RESULTS_DIR", root / "results")) / "11D")
    parser.add_argument("--epochs", type=int,
                        help="short verification run only; recorded as a recipe deviation")
    parser.add_argument("--model-dir", type=Path, default=root / "model/11D/SBI_0.1C")
    args = parser.parse_args()
    args.output_dir = validate_output_root(args.output_dir)
    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_JOB_PARTITION") != "GPUcompute":
        raise RuntimeError("training requires Slurm on GPUcompute; CPU nodes run the DFN, not the flow")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("training requires a visible CUDA device; the registered recipe trains on 'cuda'")
    manifest = train_posterior(args.config, args.training_config, args.output_dir,
                               epochs=args.epochs, model_dir=args.model_dir)
    print(json.dumps(summary(manifest), indent=2), flush=True)


if __name__ == "__main__":
    main()
