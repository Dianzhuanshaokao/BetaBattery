"""Gated 7D training entry. Default contracts exit before any optimizer step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def refusal_reason(payload: dict) -> str | None:
    """Return a reason to stop before training, or None when the release CLI may start."""
    execution = payload.get("training_execution")
    if not isinstance(execution, dict) or execution.get("approved") is not True:
        return "training_execution is not approved"
    if execution.get("budget_consumed") is not False:
        return "training_execution budget is consumed or ambiguous"
    hyper = payload.get("training_hyperparameters")
    if not isinstance(hyper, dict) or hyper.get("approved") is not True:
        return "training_hyperparameters are not approved"
    if hyper.get("restore_best_validation_epoch") is not True:
        return "restore_best_validation_epoch is not enabled"
    if hyper.get("refuse_unless_release_precheck") is not True:
        return "refuse_unless_release_precheck is not enabled"
    if hyper.get("use_capacity_schedule") is not True:
        return "use_capacity_schedule is not enabled"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = json.loads(args.config.read_text(encoding="utf-8"))
    reason = refusal_reason(payload)
    if reason is not None:
        print(f"ERROR: {reason}", file=sys.stderr)
        return 2
    from calibration.joule_mj1_7d_training import train_posterior

    manifest = train_posterior(args.dataset_root, args.output_dir, config=payload)
    release = manifest.get("training_release", {})
    print(json.dumps({
        "event": "training_release_finished",
        "training_release_allowed": release.get("training_release_allowed", False),
        "scientific_acceptance": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }), flush=True)
    if release.get("training_release_allowed") is not True:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
