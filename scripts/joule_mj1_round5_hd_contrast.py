#!/usr/bin/env python3
"""Run the frozen cell-8 H/D × full-RPT/sham Round 5 contrast."""

from __future__ import annotations

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA_ROOT = Path("/home/zxsun/BetaBattery/data")
RESULTS_ROOT = Path("/home/zxsun/BetaBattery/results")


def _pinned_environment() -> tuple[Path, Path]:
    data_value = os.environ.get("BETABATTERY_DATA_DIR")
    results_value = os.environ.get("BETABATTERY_RESULTS_DIR")
    if data_value is None or Path(data_value).expanduser().resolve() != DATA_ROOT.resolve():
        raise RuntimeError(f"BETABATTERY_DATA_DIR must be set to {DATA_ROOT}")
    if results_value is None or Path(results_value).expanduser().resolve() != RESULTS_ROOT.resolve():
        raise RuntimeError(f"BETABATTERY_RESULTS_DIR must be set to {RESULTS_ROOT}")
    return DATA_ROOT, RESULTS_ROOT


def main() -> int:
    from cccv_simulation.round5_hd_contrast import (
        OUTPUT_RELATIVE_PATH,
        run_four_arm_contrast,
        write_contrast_outputs,
    )

    data_root, results_root = _pinned_environment()
    output_dir = results_root / OUTPUT_RELATIVE_PATH
    print("Starting cell-8 H/D × RPT/sham contrast.", flush=True)
    payload = run_four_arm_contrast(
        repo_root=ROOT,
        data_root=data_root,
        results_root=results_root,
        announce=lambda message: print(message, flush=True),
    )
    report_path, json_path = write_contrast_outputs(output_dir, payload)
    print(f"Status: {payload['status']}", flush=True)
    print(f"Report: {report_path} ({report_path.stat().st_size} bytes)", flush=True)
    print(f"JSON: {json_path} ({json_path.stat().st_size} bytes)", flush=True)
    print(f"Verdict: {payload['verdict']['native_model_explains_hd_gap']} / {payload['verdict']['dominant_component']}", flush=True)
    return 0 if payload["status"] in ("completed", "indeterminate") else 1


if __name__ == "__main__":
    raise SystemExit(main())
