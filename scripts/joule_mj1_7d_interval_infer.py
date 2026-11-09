#!/usr/bin/env python3
"""Draw 7D interval posterior samples from a trained shared model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from calibration.joule_mj1_7d_interval_model import (
    load_interval_posterior,
    predict_interval_posterior,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", required=True, type=Path, help="trained model artifact directory")
    parser.add_argument("--features", required=True, type=Path, help="raw interval feature vector(s), NumPy .npy")
    parser.add_argument("--manifest", required=True, type=Path, help="interval_index.json or query manifest with feature_names")
    parser.add_argument("--output", required=True, type=Path, help="new .npz output for posterior draws")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1106)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-standardized", type=float, default=8.0)
    args = parser.parse_args()

    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    query_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    feature_names = query_manifest.get("feature_names") if isinstance(query_manifest, dict) else None
    if (not isinstance(feature_names, list) or not feature_names
            or any(not isinstance(name, str) or not name for name in feature_names)
            or len(set(feature_names)) != len(feature_names)):
        parser.error("query manifest must contain a feature_names list")
    x = np.load(args.features, allow_pickle=False)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != len(feature_names):
        parser.error("feature matrix width must match query manifest.feature_names")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    posterior = load_interval_posterior(
        args.artifact_dir, device=device, prior_generator=generator,
        max_standardized=args.max_standardized,
    )
    if tuple(feature_names) != posterior.scaler.feature_names:
        parser.error("query feature_names differ from the trained model feature axis")
    result = predict_interval_posterior(posterior, x, num_samples=args.num_samples)

    output = args.output
    if output.suffix != ".npz":
        parser.error("--output must have a .npz suffix")
    metadata_path = output.with_suffix(".json")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite inference output: {output}")
    if metadata_path.exists():
        raise FileExistsError(f"refusing to overwrite inference metadata: {metadata_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        samples=result["samples"],
        posterior_mean=result["posterior_mean"],
        feature_names=np.asarray(feature_names, dtype="U"),
    )
    metadata_path.write_text(
        json.dumps(
            {
                "artifact_dir": str(args.artifact_dir),
                "feature_names": feature_names,
                "num_queries": int(x.shape[0]),
                "num_samples_per_query": int(args.num_samples),
                "parameter_coordinates": result["parameter_coordinates"],
                "max_standardized_query": float(args.max_standardized),
                "posterior_mean_role": result["posterior_mean_role"],
                "parameter_truth_available": False,
                "scientific_acceptance": False,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "metadata": str(metadata_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
