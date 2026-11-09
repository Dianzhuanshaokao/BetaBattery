"""Validate explicit adjacent-RPT interval results and historical selected draws."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from calibration.joule_mj1_7d_interval import INTERVALS, candidate_rpt_qv, real_rpt_qv
from calibration.joule_mj1_7d_interval_validation import (
    evaluate_interval_index,
    load_interval_validation_config,
)
from project_paths import PROJECT_ROOT, data_root


def _validate_interval_index(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate explicitly selected full CC-CV trajectories for expected 7D intervals."
    )
    parser.add_argument("--index", type=Path, required=True,
                        help="data-side interval_index.json with explicit expected_keys")
    parser.add_argument("--forward-root", type=Path,
                        help="base path for relative forward_dir values (default: index directory)")
    parser.add_argument("--selection", type=Path,
                        help="explicit selected_draws.json overlay; source index is never modified")
    parser.add_argument("--observation-root", type=Path,
                        default=data_root() / "LG_MJ1/observations")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/joule_mj1_7d_closed_loop.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="summary JSON path; a sibling .details.json keeps per-interval Q-V errors")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    detail_output = args.output.with_name(args.output.stem + ".details.json")
    if detail_output.exists():
        raise FileExistsError(f"refusing to overwrite {detail_output}")

    validation = load_interval_validation_config(args.config)
    summary, details = evaluate_interval_index(
        index_path=args.index,
        observation_root=args.observation_root,
        forward_root=args.forward_root,
        thresholds=validation["thresholds"],
        selection_path=args.selection,
    )
    detail_output.parent.mkdir(parents=True, exist_ok=True)
    for detail in details:
        detail["detail_path"] = str(detail_output)
    for row in summary["intervals"]:
        row["detail_path"] = str(detail_output) if row["status"] == "completed" else None
    summary["details_path"] = str(detail_output)
    detail_output.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "expected_count": summary["expected_count"],
        "completed_count": summary["completed_count"],
        "passed_count": summary["passed_count"],
        "missing_count": summary["missing_count"],
        "execution_failed_count": summary["execution_failed_count"],
        "criteria_failed_count": summary["criteria_failed_count"],
        "requested_scope_complete": summary["requested_scope_complete"],
        "all_cells_intervals_complete": summary["all_cells_intervals_complete"],
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


def _validate_selected_draws(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--observation-root", type=Path,
                        default=Path("data/LG_MJ1/observations"))
    parser.add_argument("--cell-id", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    draws = []
    for draw in selection["draws"]:
        directory = Path(draw.get(
            "forward_dir",
            args.forward_root / "forward" / f"candidate_{draw['candidate_id']}",
        ))
        record = {
            "candidate_id": draw["candidate_id"],
            "selection": draw["selection"],
            "seven_d_log10": draw["seven_d_log10"],
        }
        rows = []
        try:
            for start, end in INTERVALS:
                model_curve, model_capacity = candidate_rpt_qv(directory, end, points=100)
                real_curve, real_capacity = real_rpt_qv(
                    args.observation_root, args.cell_id, end, points=100,
                )
                rows.append({
                    "interval": [start, end],
                    "rpt_qv_rmse_v": float(np.sqrt(np.mean((model_curve - real_curve) ** 2))),
                    "rpt_qv_max_abs_error_v": float(np.max(np.abs(model_curve - real_curve))),
                    "model_capacity_ah": float(model_capacity),
                    "real_capacity_ah": float(real_capacity),
                    "capacity_relative_error": float(abs(model_capacity - real_capacity) / real_capacity),
                })
        except (KeyError, OSError, ValueError) as exc:
            terminal = directory / "terminal.json"
            record.update({
                "status": "incomplete",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "terminal": (
                    json.loads(terminal.read_text(encoding="utf-8"))
                    if terminal.is_file() else None
                ),
            })
            draws.append(record)
            continue
        record.update({
            "status": "completed",
            "intervals": rows,
            "mean_qv_rmse_v": float(np.mean([row["rpt_qv_rmse_v"] for row in rows])),
            "max_capacity_relative_error": float(max(row["capacity_relative_error"] for row in rows)),
        })
        draws.append(record)
    completed = [draw for draw in draws if draw["status"] == "completed"]
    incomplete = [draw for draw in draws if draw["status"] == "incomplete"]
    completed_pass = all(
        draw["mean_qv_rmse_v"] <= 0.03 and draw["max_capacity_relative_error"] <= 0.01
        for draw in completed
    )
    report = {
        "draws": draws,
        "criteria": {
            "rpt_qv_rmse_v_max": 0.03,
            "capacity_relative_error_max": 0.01,
        },
        "validation_definition": (
            "Q-V/capacity criteria are applied to every completed selected draw. "
            "Solver-incomplete draws are reported separately and do not supply a curve error."
        ),
        "completed_draw_ids": [draw["candidate_id"] for draw in completed],
        "incomplete_draw_ids": [draw["candidate_id"] for draw in incomplete],
        "all_completed_draws_pass": bool(completed_pass),
        "all_selected_draws_completed": not incomplete,
        "p2d_closed_loop_validated": bool(completed and completed_pass),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "output": str(args.output),
        "p2d_closed_loop_validated": report["p2d_closed_loop_validated"],
    }))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--index" in argv:
        return _validate_interval_index(argv)
    # Keep the historical selected-draw report available. New adjacent-RPT
    # interval validation uses --index and the shared development criteria.
    return _validate_selected_draws(argv)


if __name__ == "__main__":
    raise SystemExit(main())
