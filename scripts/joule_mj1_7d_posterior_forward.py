"""Run one selected posterior draw through the registered fresh-phi forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from project_paths import data_root as _data_root, results_root as _results_root

from calibration.joule_mj1_7d_interval import simulated_support_bounds
from scripts.joule_mj1_7d_campaign import run_forward_draw
from scripts.joule_mj1_7d_select_posterior_draws import AUTHORIZATION_REF


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--task-id", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--simulation-config", type=Path, default=Path("configs/joule_mj1_7d_simulation.json")
    )
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    args = parser.parse_args(argv)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection.get("authorization_ref") != AUTHORIZATION_REF:
        raise PermissionError("posterior forward requires the closed-loop authorization")
    selection_methods = {
        "mean+quantiles_argmax_marginal_variance",
        "local_posterior_nearest_anchor_rows",
        "supported_posterior_nearest_mean_rows",
    }
    if selection.get("selection_method") not in selection_methods:
        raise PermissionError("posterior draw selection method is not the registered one")
    samples_path = Path(selection["samples_path"])
    if _sha256(samples_path) != selection["samples_sha256"]:
        raise ValueError("posterior samples changed after selection")
    samples = np.load(samples_path, allow_pickle=False)
    draw = selection["draws"][args.task_id]
    vector = np.asarray(draw["seven_d_log10"], dtype=np.float64)
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise ValueError("selected posterior vector is invalid")
    support_low, support_high = simulated_support_bounds(Path(__file__).resolve().parents[1])
    if np.any(vector < support_low) or np.any(vector > support_high):
        raise ValueError(
            "selected posterior draw is outside the completed-candidate simulation support; "
            "refusing an unsupported P2D forward"
        )
    if draw["selection"] == "posterior_mean":
        if not np.array_equal(vector, samples.mean(axis=0)):
            raise ValueError("posterior mean draw is not the exact sample mean")
    elif not np.array_equal(vector, samples[int(draw["sample_row"])]):
        raise ValueError("quantile draw does not match its posterior sample row")

    output = args.output_root / "forward" / f"candidate_{draw['candidate_id']}"
    forward = {
        "candidate_id": int(draw["candidate_id"]),
        "seven_d_log10": vector.tolist(),
        "generator_fingerprint": draw["generator_fingerprint"],
        "seed_sequence": draw["seed_sequence"],
    }
    print(json.dumps({
        "event": "posterior_forward_selected",
        "candidate_id": forward["candidate_id"],
        "selection": draw["selection"],
        "sample_row": draw["sample_row"],
        "authorization_ref": AUTHORIZATION_REF,
        "scientific_acceptance": False,
    }), flush=True)
    return run_forward_draw(
        forward,
        output_dir=output,
        data_root=args.data_root,
        results_root=args.results_root,
        simulation_config=args.simulation_config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
