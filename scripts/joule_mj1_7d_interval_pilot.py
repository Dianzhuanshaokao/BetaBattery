"""Run one caller-specified 7D interval candidate through the shared source runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

from project_paths import PROJECT_ROOT, data_root, results_root
from calibration.joule_mj1_7d_interval_runner import publish, run_interval_candidate


def run_pilot(config, *, output_dir, data_dir, results_dir):
    """Compatibility call for the existing standalone pilot runner signature."""
    return run_interval_candidate(
        config, output_dir=output_dir, data_dir=data_dir, results_dir=results_dir,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--results-root", type=Path, default=results_root())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "README.md").write_text(
        "# Adjacent RPT 7D pilot\n\nInputs: inputs.json. Accepted steps: JSON/NPZ. "
        "Progress: progress.json. Final status: summary.json and trajectory.json; "
        "an exception is retained in failure.json. Model time is nominal. "
        "The 11D initial state and 7D control have no parameter truth. "
        "Keep these artifacts for reproduction.\n", encoding="utf-8")
    try:
        return run_interval_candidate(
            json.loads(args.config.read_text()), output_dir=args.output_dir,
            data_dir=args.data_root, results_dir=args.results_root,
        )
    except Exception as exc:
        failure = {"status": "execution_error", "error": str(exc), "traceback": traceback.format_exc()}
        publish(args.output_dir / "failure.json", failure)
        print(failure["traceback"], flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
