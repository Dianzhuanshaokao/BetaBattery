"""Select three descriptive forward draws from a posterior sample matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


AUTHORIZATION_REF = "goal-2026-11-06-7d-closed-loop"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_draws(samples, *, seed: int = 1106) -> dict:
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 7 or len(samples) < 10:
        raise ValueError("posterior samples must have shape (n>=10, 7)")
    if not np.isfinite(samples).all():
        raise ValueError("posterior samples must be finite")
    mean = samples.mean(axis=0)
    std = samples.std(axis=0, ddof=1)
    axis = int(np.argmax(std))
    q10, q90 = np.percentile(samples[:, axis], [10, 90])
    low_row = int(np.argmin(np.abs(samples[:, axis] - q10)))
    high_row = int(np.argmin(np.abs(samples[:, axis] - q90)))
    return {
        "selection_method": "mean+quantiles_argmax_marginal_variance",
        "quantile_axis_index": axis,
        "quantile_axis_name": [
            "sei_lithium_diffusivity",
            "inner_outer_sei_partial_molar_volume",
            "dead_lithium_decay_constant",
            "plating_rate_constant",
            "positive_lam_rate",
            "negative_lam_rate",
            "negative_cracking_rate_factor",
        ][axis],
        "quantile_values": {"q10": float(q10), "q90": float(q90)},
        "draws": [
            {
                "candidate_id": 400,
                "selection": "posterior_mean",
                "sample_row": None,
                "seven_d_log10": mean.tolist(),
                "generator_fingerprint": "posterior_gp_mcmc_descriptive_forward",
                "seed_sequence": [seed, 400],
            },
            {
                "candidate_id": 401,
                "selection": "posterior_q10_nearest_row",
                "sample_row": low_row,
                "seven_d_log10": samples[low_row].tolist(),
                "generator_fingerprint": "posterior_gp_mcmc_descriptive_forward",
                "seed_sequence": [seed, 401],
            },
            {
                "candidate_id": 402,
                "selection": "posterior_q90_nearest_row",
                "sample_row": high_row,
                "seven_d_log10": samples[high_row].tolist(),
                "generator_fingerprint": "posterior_gp_mcmc_descriptive_forward",
                "seed_sequence": [seed, 402],
            },
        ],
    }


def select_local_draws(samples, anchor, *, count: int = 3, seed: int = 1106) -> dict:
    """Select samples closest to a validated local anchor in max-norm."""
    samples = np.asarray(samples, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 7 or len(samples) < count:
        raise ValueError("posterior samples must have shape (n>=count, 7)")
    if anchor.shape != (7,) or not np.isfinite(anchor).all():
        raise ValueError("anchor must be a finite seven-vector")
    distance = np.max(np.abs(samples - anchor), axis=1)
    rows = np.argsort(distance, kind="stable")[:int(count)]
    return {
        "selection_method": "local_posterior_nearest_anchor_rows",
        "anchor_theta_log10": anchor.tolist(),
        "draws": [
            {
                "candidate_id": 410 + index,
                "selection": "local_posterior_nearest_anchor_row",
                "sample_row": int(row),
                "seven_d_log10": samples[int(row)].tolist(),
                "anchor_max_abs_distance_log10": float(distance[int(row)]),
                "generator_fingerprint": "posterior_gp_mcmc_local_trust_region",
                "seed_sequence": [seed, 410 + index],
            }
            for index, row in enumerate(rows)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--anchor-theta", type=float, nargs=7, default=None)
    parser.add_argument("--anchor-count", type=int, default=3)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    samples = np.load(args.samples, allow_pickle=False)
    if args.anchor_theta is None:
        payload = select_draws(samples)
    else:
        if args.anchor_count < 1:
            raise ValueError("anchor count must be positive")
        payload = select_local_draws(samples, args.anchor_theta, count=args.anchor_count)
    payload.update({
        "authorization": args.authorization,
        "authorization_ref": AUTHORIZATION_REF,
        "samples_path": str(args.samples),
        "samples_sha256": _sha256(args.samples),
        "samples_shape": list(samples.shape),
        "not_contract_rng_formal": True,
        "scientific_acceptance": False,
        "parameter_truth_available": False,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "posterior_draws_selected", "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
