"""Train a short endpoint-conditioned SBI smoke posterior from a saved dataset.

This CLI is a thin wrapper around ``joule_mj1_endpoint_sbi_train``. It is for
code-path validation only: the registered 200-epoch recipe is reused, but the
caller must pass a short ``--epochs`` explicitly. It does not choose a formal
dataset, likelihood, or scientific acceptance criterion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_paths import PROJECT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--training-config",
        type=Path,
        default=PROJECT_ROOT / "configs/sbi_0p1c_posterior.json",
    )
    args = parser.parse_args()

    from calibration.joule_mj1_endpoint_sbi_dataset import load_endpoint_sbi_dataset
    from calibration.joule_mj1_endpoint_sbi_train import (
        load_registered_training_recipe,
        train_endpoint_posterior,
    )

    prior_config = json.loads(
        (PROJECT_ROOT / "configs/sbi_0p1c_prior.json").read_text(encoding="utf-8")
    )
    recipe = load_registered_training_recipe(args.training_config)
    dataset = load_endpoint_sbi_dataset(args.dataset)
    report = train_endpoint_posterior(
        dataset,
        prior_config=prior_config,
        base_spec=recipe["flow"],
        output_root=args.output_dir,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        training=recipe["training"],
    )
    summary = {
        "status": report.get("status"),
        "epochs": report.get("epochs"),
        "device": report.get("device"),
        "seed": report.get("seed"),
        "training_example_count": report.get("training_example_count"),
        "validation_example_count": report.get("validation_example_count"),
        "final_train_loss": report.get("final_train_loss"),
        "parameter_truth_available": report.get("parameter_truth_available"),
        "scientific_acceptance": report.get("scientific_acceptance"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
