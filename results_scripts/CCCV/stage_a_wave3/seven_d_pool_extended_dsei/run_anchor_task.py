#!/usr/bin/env python3
"""Run one Wave 3 pure-dev extended-upper-anchor Option-H task (no M2 probes, exact Stage-2 anchor match)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path("/home/zxsun/BetaBattery")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from identification_7d.prior import outside_registered_7d_prior_diagnostic
import scripts.joule_mj1_cccv_interval as cccv_cli


def main() -> int:
    spec_path = Path(sys.argv[1]).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task = spec["tasks"][int(os.environ["SLURM_ARRAY_TASK_ID"])]
    argv = [
        "--cell-id", str(task["cell_id"]),
        "--start-rpt", str(task["start_rpt"]),
        "--end-rpt", str(task["end_rpt"]),
        "--max-cycles", str(task["max_cycles"]),
        "--checkpoint-path", str(task["checkpoint_path"]),
        "--eleven-d-mode", "conditional_sbi",
        "--eleven-d-selection", "capacity_anchored",
        "--eleven-d-count", "1024",
        "--eleven-d-seed", "0",
        "--model-dir", str(PROJECT_ROOT / "model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"),
        "--capacity-surrogate", str(
            PROJECT_ROOT
            / "results/MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_m1/conditional_11d_r1r2/surrogate_train9/train9_q25_local_phys_mmse_cell_equal.joblib"
        ),
        "--full-two-mode-rpt",
        "--seven-d-mode", "explicit",
        "--seven-d-values", *[repr(float(v)) for v in task["seven_d_log10"]],
        "--output-dir", str(task["output_dir"]),
    ]
    args = cccv_cli._parser().parse_args(argv)
    with outside_registered_7d_prior_diagnostic():
        report = cccv_cli.run(args)
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
