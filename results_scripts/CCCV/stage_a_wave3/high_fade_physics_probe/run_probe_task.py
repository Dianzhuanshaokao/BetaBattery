#!/usr/bin/env python3
"""Wave 3 Track 3A probe driver: run one explicit 7D task via scripts.joule_mj1_cccv_interval."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from identification_7d.prior import (
    is_outside_registered_li2025_7d_prior,
    outside_registered_7d_prior_diagnostic,
)
import scripts.joule_mj1_cccv_interval as cccv_cli


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: run_probe_task.py <probe_tasks.json>")
    spec_path = Path(sys.argv[1]).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task_idx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task = spec["tasks"][task_idx]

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
        "--collect-m2-probes",
        "--full-two-mode-rpt",
        "--seven-d-mode", "explicit",
        "--seven-d-values", *[repr(float(v)) for v in task["seven_d_log10"]],
        "--output-dir", str(task["output_dir"]),
    ]
    parser = cccv_cli._parser()
    args = parser.parse_args(argv)
    outside = is_outside_registered_li2025_7d_prior(task["seven_d_log10"])
    print(
        json.dumps(
            {
                "probe_id": task["probe_id"],
                "task_index": task_idx,
                "cell_id": task["cell_id"],
                "start_rpt": task["start_rpt"],
                "seven_d_log10": task["seven_d_log10"],
                "outside_registered_li2025_prior": outside,
                "output_dir": task["output_dir"],
            }
        ),
        flush=True,
    )
    with outside_registered_7d_prior_diagnostic():
        report = cccv_cli.run(args)

    meta_path = Path(task["output_dir"]) / "probe_task_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(
            {
                "probe_id": task["probe_id"],
                "arm": task["arm"],
                "task_index": task_idx,
                "outside_registered_li2025_prior": outside,
                "dev_cells_only": True,
                "validation_cells_read": 0,
                "test_cells_read": 0,
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "exact_waveform_match": False,
                "report_status": report.get("status"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if report.get("status") in {"completed", "m1_only_complete", "m1_gate_failed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
