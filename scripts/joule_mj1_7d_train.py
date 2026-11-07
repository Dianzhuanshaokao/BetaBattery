"""Train the 7D conditional NSF and publish weights under model/7D/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from calibration.joule_mj1_7d_training import train_posterior


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/joule_mj1_7d_posterior.json"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = train_posterior(args.dataset_root, args.output_dir, config=Path(args.config))
    print(json.dumps({
        "event": "training_finished",
        "output_dir": str(args.output_dir),
        "model_dir": "model/7D/" + Path(args.output_dir).name,
        "scenarios": manifest["scenarios"],
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
