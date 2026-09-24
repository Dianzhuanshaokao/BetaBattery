#!/usr/bin/env python
"""Publish measured inter-RPT ageing exposure and matched 30 s pulse contracts."""

import argparse
import json
from pathlib import Path

import pandas as pd

from calibration.mj1_ageing_exposure import (
    build_intervals,
    integrate_ageing_traces,
    outside_ageing_runs,
    summarize_intervals,
)
from calibration.mj1_degradation_observations import (
    MJ1_CELL_IDS, rpt_display_label, sha256,
)
from calibration.mj1_resistance_protocol import (
    build_pulse_contracts,
    selected_endpoint_rows,
)
from data_ingestion.vito_compact import read_cell


def build_cell(cell_id: int, data_root: Path, output_root: Path):
    cell_dir = data_root / "cleaned" / f"cell_{cell_id}"
    target = output_root / f"cell_{cell_id}"
    stage = output_root / f"cell_{cell_id}.partial"
    if target.exists() or stage.exists():
        raise FileExistsError(f"refusing to overwrite {target} or {stage}")
    tables, metadata = read_cell(cell_dir)
    intervals, age_runs = build_intervals(tables["summary"], tables["measurements"])
    age_runs["window"] = "between_rpts"
    outside = outside_ageing_runs(
        tables["summary"], tables["measurements"], len(age_runs)
    )
    all_age_runs = pd.concat([age_runs, outside], ignore_index=True)
    endpoint_rows = selected_endpoint_rows(tables["summary"], tables["dcir"])
    integrated, endpoints = integrate_ageing_traces(
        cell_dir / "traces.csv", all_age_runs, endpoint_rows
    )
    if integrated.attrs["trace_rows_seen"] != int(tables["measurements"].row_count.sum()):
        raise ValueError("trace row count differs from canonical measurement inventory")
    paired_runs = integrated[integrated.window.eq("between_rpts")]
    outside_runs = integrated[integrated.window.ne("between_rpts")]
    interval_summary = summarize_intervals(intervals, paired_runs)
    pulses = build_pulse_contracts(
        tables["summary"], tables["dcir"], tables["measurements"], endpoints
    )
    source_summary = pd.read_csv(cell_dir / "summary.csv")
    if len(interval_summary) != len(source_summary) - 1:
        raise ValueError("expected one ageing interval between adjacent RPT rows")
    if len(pulses) != int(source_summary.resistance_ohm.notna().sum()):
        raise ValueError("pulse contracts do not match published R observations")

    output_root.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    run_columns = [
        "window", "interval_index", "measurement_id", "source_row_start", "source_row_end",
        "timestamp_start_s", "timestamp_end_s", "measurement_role", "current_median_a",
        "trace_row_count", "measurement_span_s", "max_sample_gap_s",
        "charge_ah", "discharge_ah",
    ]
    outputs = {
        "runs.csv": paired_runs[run_columns],
        "outside_runs.csv": outside_runs[run_columns],
        "intervals.csv": interval_summary,
        "resistance_pulses.csv": pulses,
    }
    for filename, frame in outputs.items():
        frame.to_csv(stage / filename, index=False, na_rep="")
    audit = {
        "schema_version": 1,
        "cell_id": cell_id,
        "meaning": "source-metered ageing capacity between RPT programmes; no inferred physical cycles",
        "current_sign": "charge_positive_discharge_negative",
        "integration": "positive charge/discharge capacity-counter increments within each ageing measurement; no cross-run delta",
        "time_span": "first-to-last measurement span is not proof of continuous sampling; max internal sample gap is reported",
        "outside_run_spans": "calendar interval minus ageing and other measurement spans; not assigned a current",
        "resistance_definition": "selected first valid discharge pulse: pulse-end minus adjacent-rest-end dV/dI",
        "resistance_soc_status": "not_established_by_source",
        "raw_source_sha256": metadata["preprocessing"]["source_sha256"],
        "summary_sha256": sha256(cell_dir / "summary.csv"),
        "measurements_sha256": sha256(cell_dir / "measurements.csv"),
        "dcir_sha256": sha256(cell_dir / "dcir_measurements.csv"),
        "trace_file_bytes": (cell_dir / "traces.csv").stat().st_size,
        "trace_rows_seen": integrated.attrs["trace_rows_seen"],
        "rpt_count": len(source_summary),
        "interval_count": len(interval_summary),
        "ageing_run_count": len(paired_runs),
        "ageing_runs_outside_rpt_pairs": len(outside_runs),
        "ageing_runs_before_first_rpt": int(
            outside_runs.window.eq("before_first_rpt").sum()
        ),
        "ageing_runs_after_last_rpt": int(
            outside_runs.window.eq("after_last_rpt").sum()
        ),
        "outside_charge_ah": float(outside_runs.charge_ah.sum()),
        "outside_discharge_ah": float(outside_runs.discharge_ah.sum()),
        "empty_interval_count": int(interval_summary.ageing_run_count.eq(0).sum()),
        "pulse_count": len(pulses),
        "total_charge_ah": float(interval_summary.charge_ah.sum()),
        "total_discharge_ah": float(interval_summary.discharge_ah.sum()),
        "total_throughput_ah": float(interval_summary.throughput_ah.sum()),
        "total_ageing_rest_span_s": float(interval_summary.ageing_rest_span_s.sum()),
        "total_other_measurement_span_s": float(interval_summary.other_measurement_span_s.sum()),
        "total_outside_measurement_spans_s": float(interval_summary.outside_measurement_spans_s.sum()),
        "max_internal_sample_gap_s": float(integrated.max_sample_gap_s.max()),
        "files": {filename: sha256(stage / filename) for filename in outputs},
    }
    (stage / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    stage.rename(target)
    return audit


def summarize(output_root: Path, data_root: Path):
    manifest_path = output_root / "manifest.json"
    stage = output_root / "manifest.json.partial"
    report_path = output_root / "report.md"
    report_stage = output_root / "report.md.partial"
    labels_path = output_root / "rpt_labels.csv"
    labels_stage = output_root / "rpt_labels.csv.partial"
    if any(path.exists() for path in (
        manifest_path, stage, report_path, report_stage, labels_path, labels_stage,
    )):
        raise FileExistsError("refusing to overwrite exposure manifest")
    cells = {}
    label_rows = []
    project_root = Path(__file__).resolve().parents[1]
    for cell_id in MJ1_CELL_IDS:
        cell_dir = output_root / f"cell_{cell_id}"
        audit_path = cell_dir / "audit.json"
        audit = json.loads(audit_path.read_text())
        for filename, expected in audit["files"].items():
            if sha256(cell_dir / filename) != expected:
                raise ValueError(f"Cell {cell_id} {filename} hash mismatch")
        trace_path = data_root / "cleaned" / f"cell_{cell_id}" / "traces.csv"
        try:
            trace_reference = str(trace_path.resolve().relative_to(project_root))
        except ValueError:
            trace_reference = str(trace_path.resolve())
        cells[str(cell_id)] = {
            "canonical_trace_path": trace_reference,
            "audit_sha256": sha256(audit_path),
            **audit,
        }
        rpt_summary = pd.read_csv(
            data_root / "cleaned" / f"cell_{cell_id}" / "summary.csv",
            usecols=["rpt_id", "rpt_type", "timestamp_start_s"],
        )
        for rpt in rpt_summary.itertuples(index=False):
            label_rows.append({
                "cell_id": cell_id,
                "rpt_id": int(rpt.rpt_id),
                "rpt_label": rpt_display_label(
                    int(rpt.rpt_id),
                    pre_first_ageing_runs=audit["ageing_runs_before_first_rpt"],
                ),
                "rpt_type": rpt.rpt_type,
                "timestamp_start_s": float(rpt.timestamp_start_s),
                "pre_first_ageing_runs": audit["ageing_runs_before_first_rpt"],
            })
    manifest = {
        "schema_version": 2,
        "cell_ids": list(MJ1_CELL_IDS),
        "rpt_label_policy": "display offset one when ageing precedes first source RPT; source rpt_id remains unchanged",
        "rpt_intervals": sum(item["interval_count"] for item in cells.values()),
        "ageing_runs": sum(item["ageing_run_count"] for item in cells.values()),
        "selected_discharge_pulses": sum(item["pulse_count"] for item in cells.values()),
        "empty_intervals": sum(item["empty_interval_count"] for item in cells.values()),
        "ageing_runs_outside_rpt_pairs": sum(
            item["ageing_runs_outside_rpt_pairs"] for item in cells.values()
        ),
        "ageing_runs_before_first_rpt": sum(
            item["ageing_runs_before_first_rpt"] for item in cells.values()
        ),
        "ageing_runs_after_last_rpt": sum(
            item["ageing_runs_after_last_rpt"] for item in cells.values()
        ),
        "total_charge_ah": sum(item["total_charge_ah"] for item in cells.values()),
        "total_discharge_ah": sum(item["total_discharge_ah"] for item in cells.values()),
        "total_outside_measurement_spans_s": sum(
            item["total_outside_measurement_spans_s"] for item in cells.values()
        ),
        "cells": cells,
    }
    pd.DataFrame(label_rows).to_csv(labels_stage, index=False)
    labels_stage.rename(labels_path)
    manifest["rpt_labels_sha256"] = sha256(labels_path)
    report = [
        "# VITO MJ1 25°C inter-RPT ageing exposure and selected R pulses",
        "",
        "Charge and discharge Ah use source capacity-counter increments inside each ageing measurement.",
        "Measurement spans and their largest internal sample gaps are separate; no physical cycle count is inferred.",
        "The first valid 30 s discharge pulse in each RPT is defined by adjacent rest-end and pulse-end endpoints.",
        "Pulse SOC is not established by the source. Simulated R still requires a matched pre-pulse P2D state.",
        "",
        "| Cell | RPT intervals | Ageing runs | Charge Ah | Discharge Ah | Outside-span days | Max sample gap days | Pre-first runs | Post-last runs | Selected R pulses |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell_id in MJ1_CELL_IDS:
        item = cells[str(cell_id)]
        report.append(
            f"| {cell_id} | {item['interval_count']} | {item['ageing_run_count']} | "
            f"{item['total_charge_ah']:.2f} | {item['total_discharge_ah']:.2f} | "
            f"{item['total_outside_measurement_spans_s']/86400:.1f} | "
            f"{item['max_internal_sample_gap_s']/86400:.2f} | "
            f"{item['ageing_runs_before_first_rpt']} | {item['ageing_runs_after_last_rpt']} | "
            f"{item['pulse_count']} |"
        )
    report += [
        "",
        f"Total: {manifest['rpt_intervals']} intervals, {manifest['ageing_runs']} inter-RPT ageing runs, "
        f"{manifest['selected_discharge_pulses']} selected pulses. "
        f"{manifest['empty_intervals']} intervals have no ageing run.",
        "Pre-first and post-last ageing exposure is preserved in each cell's outside_runs.csv and excluded from inter-RPT totals.",
        f"Cell89 has {cells['89']['outside_charge_ah']:.2f} Ah charge and "
        f"{cells['89']['outside_discharge_ah']:.2f} Ah discharge before its first RPT; "
        "source rpt_id=0 is displayed as RPT1 and is first-observed, not proven pristine BOL.",
        f"Cell85 has {cells['85']['outside_charge_ah']:.2f} Ah charge and "
        f"{cells['85']['outside_discharge_ah']:.2f} Ah discharge after its last RPT.",
        "Each runs.csv row points to a measurement ID and source-row range in the canonical traces.csv named in manifest.json.",
    ]
    report_stage.write_text("\n".join(report) + "\n")
    report_stage.rename(report_path)
    manifest["report_sha256"] = sha256(report_path)
    stage.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    stage.rename(manifest_path)
    return manifest


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, choices=MJ1_CELL_IDS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--data-root", type=Path, default=root / "data/VITO_MJ1")
    parser.add_argument("--output-dir", type=Path,
                        default=root / "results/degradation_calibration/lg_mj1_25c/ageing_exposure")
    args = parser.parse_args()
    if args.summarize:
        result = summarize(args.output_dir, args.data_root)
    elif args.cell_id is not None:
        result = build_cell(args.cell_id, args.data_root, args.output_dir)
    else:
        parser.error("--cell-id or --summarize is required")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
