"""Cache 11D posterior means for candidate RPT Q-V curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calibration.joule_mj1_7d_interval import (
    INTERVALS,
    RPT_CYCLES,
    candidate_rpt_qv,
    load_successful_candidates,
)
from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_posterior import Sbi0p1cPosterior

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _encoded_curve(directory: Path, cycle: int) -> np.ndarray:
    voltage, capacity_end = candidate_rpt_qv(directory, cycle, points=100)
    capacity = np.linspace(0.0, capacity_end, 100)
    encoded = np.column_stack((
        capacity / 3.5,
        (voltage - 2.5) / 1.7,
    )).astype(np.float32)
    return encoded.reshape(-1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "results/7D/interval_identification/11d_cache.json")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    config = load_config(args.project_root / "configs/sbi_0p1c_prior.json")
    posterior = Sbi0p1cPosterior.load(
        args.project_root / "results/11D/training", config, device=args.device,
    )
    cache = {}
    candidates = list(load_successful_candidates(args.project_root))
    print(f"candidates={len(candidates)} curves={len(candidates) * len(RPT_CYCLES)}", flush=True)
    for index, (_theta, directory, summary) in enumerate(candidates, 1):
        key = str(directory.resolve())
        entry = {"candidate_id": summary.get("candidate_id"), "rpt": {}}
        for cycle in RPT_CYCLES:
            encoded = _encoded_curve(directory, cycle)
            try:
                draws = posterior.sample_batched(
                    (args.samples,), encoded[None, :], max_sampling_time=60,
                    show_progress_bars=False,
                )
                values = draws[:, 0].detach().numpy() if hasattr(draws, "detach") else np.asarray(draws[:, 0])
                entry["rpt"][str(cycle)] = {
                    "mean": values.mean(axis=0).tolist(),
                    "std": values.std(axis=0, ddof=1).tolist(),
                    "sample_count": int(values.shape[0]),
                }
            except Exception as exc:
                entry["rpt"][str(cycle)] = {"error": f"{type(exc).__name__}: {exc}"}
        cache[key] = entry
        if index % 10 == 0:
            print(f"{index}/{len(candidates)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errors = sum("error" in item for entry in cache.values() for item in entry["rpt"].values())
    print(f"wrote {args.output} curves={sum(len(entry['rpt']) for entry in cache.values())} errors={errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
