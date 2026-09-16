#!/usr/bin/env python3
"""Preprocessing script for LG INR18650-MJ1 dataset (Category A).

Extracts standardized summary.csv (6 RPT checkpoints with DCIR statistics)
and traces.csv (40%-80% SOC relaxation and 2C pulse time series) for all 81 cells.
Also exports cycle_summary.csv containing the continuous 500-cycle retention curve.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess LG MJ1 battery aging dataset.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "raw",
        help="Path to uncompressed raw directory containing 'retention' and 'relaxation data'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "cleaned",
        help="Output directory for cleaned cell folders.",
    )
    parser.add_argument(
        "--cell-id",
        type=int,
        default=None,
        help="Optional: process only a single cell ID (1-81) for testing.",
    )
    return parser.parse_args()


def load_retention_data(raw_dir: Path):
    """Load Retention.csv and Retention_RPT.csv."""
    ret_path = raw_dir / "retention" / "Retention.csv"
    ret_rpt_path = raw_dir / "retention" / "Retention_RPT.csv"

    if not ret_path.exists() or not ret_rpt_path.exists():
        raise FileNotFoundError(f"Missing retention files in {raw_dir / 'retention'}")

    # Parse Retention_RPT.csv (6 RPT checkpoints)
    with open(ret_rpt_path, "r", encoding="utf-8-sig") as f:
        rpt_lines = [line.strip().split(",") for line in f if line.strip()]

    header_cell_nums = [int(x) for x in rpt_lines[0][1:]]
    cell_codes = [x.strip() for x in rpt_lines[1][1:]]

    # rpt_capacities: dict of cell_id -> list of 6 float capacities (CYC 1 to 6)
    rpt_capacities = {cid: [] for cid in header_cell_nums}
    for row in rpt_lines[2:]:
        for col_idx, cid in enumerate(header_cell_nums):
            rpt_capacities[cid].append(float(row[col_idx + 1]))

    # Parse Retention.csv (500 cycles)
    with open(ret_path, "r", encoding="utf-8-sig") as f:
        ret_lines = [line.strip().split(",") for line in f if line.strip()]

    cycle_capacities = {cid: [] for cid in header_cell_nums}
    for row in ret_lines[2:]:
        for col_idx, cid in enumerate(header_cell_nums):
            cycle_capacities[cid].append(float(row[col_idx + 1]))

    return header_cell_nums, cell_codes, rpt_capacities, cycle_capacities


def get_checkpoint_filepath(raw_dir: Path, cell_id: int, cell_code: str, checkpoint: int) -> Path:
    """Resolve file path for a given checkpoint (0..5)."""
    relax_root = raw_dir / "relaxation data"
    if checkpoint == 0:
        return relax_root / "F" / "RAW CSV" / f"F_{cell_id}.csv"
    elif checkpoint == 1:
        return relax_root / "D" / "RAW CSV" / f"D_{cell_id}.csv"
    elif checkpoint == 2:
        prefix = cell_code[:2]
        return relax_root / prefix / "RAW CSV" / f"{prefix}_{cell_id}.csv"
    elif checkpoint == 3:
        prefix = cell_code[:3]
        return relax_root / prefix / "RAW CSV" / f"{prefix}_{cell_id}.csv"
    elif checkpoint == 4:
        prefix = cell_code[:4]
        return relax_root / prefix / "RAW CSV" / f"{prefix}_{cell_id}.csv"
    elif checkpoint == 5:
        prefix = cell_code[:5]
        return relax_root / prefix / "RAW CSV" / f"{prefix}.csv"
    else:
        raise ValueError(f"Invalid checkpoint index: {checkpoint}")


def parse_relaxation_file(filepath: Path):
    """Parse relaxation CSV and extract DCIR and timeseries.

    Returns:
        times: list of float timestamps (0..1800s)
        seq2_curves: list of 17 curves (each a list of float voltages across times)
        dcir_mean: float mean DCIR across 17 SOC points (Ohms)
        dcir_var: float variance of DCIR across 17 SOC points (Ohms^2)
    """
    with open(filepath, "r", encoding="utf-8-sig") as f:
        raw_lines = [line.strip().split(",") for line in f if line.strip()]

    valid_lines = [l for l in raw_lines if l[0].strip().replace(".", "", 1).isdigit()]
    if not valid_lines:
        raise ValueError(f"No numeric rows in {filepath}")

    times = [float(l[0]) for l in valid_lines]
    # In each line, col 0 is time.
    # cols 1..17 are Sequence (i) (0.1C charge, 10 min rest, 2C pulse, 20 min rest)
    # cols 18..34 are Sequence (ii) (0.5C charge, 30 min rest, 2C pulse, 20 min rest)
    seq2_curves = []
    for k in range(17):
        col_idx = 18 + k
        curve = [float(l[col_idx]) for l in valid_lines]
        seq2_curves.append(curve)

    # Compute DCIR from 2C 10s discharge pulse at end of 30min rest
    # t=1798s is row -2, t=1800s is row -1
    row_pre_pulse = [float(x) for x in valid_lines[-2][1:]]
    row_pulse = [float(x) for x in valid_lines[-1][1:]]

    seq2_pre = row_pre_pulse[17:34]
    seq2_pul = row_pulse[17:34]
    pulse_current_a = 7.0  # 2C for 3.5 Ah nominal capacity

    dcir_values = [(v_pre - v_pul) / pulse_current_a for v_pre, v_pul in zip(seq2_pre, seq2_pul)]
    dcir_mean = sum(dcir_values) / len(dcir_values)
    dcir_var = sum((r - dcir_mean) ** 2 for r in dcir_values) / len(dcir_values)

    return times, seq2_curves, dcir_mean, dcir_var


def process_cell(
    cell_id: int,
    cell_code: str,
    raw_dir: Path,
    output_dir: Path,
    rpt_caps: list[float],
    cycle_caps: list[float],
):
    """Process a single cell and output summary.csv, traces.csv, and cycle_summary.csv."""
    cell_folder_name = f"25T_RPT_LG_MJ1_cell_{cell_id:02d}_{cell_code}"
    cell_dir = output_dir / cell_folder_name
    cell_dir.mkdir(parents=True, exist_ok=True)

    cycles = [0, 100, 200, 300, 400, 500]
    initial_cap = rpt_caps[0]

    summary_rows = []
    all_traces = []
    cumulative_time_s = 0.0
    step_index = 0

    for cp in range(6):
        cyc = cycles[cp]
        cap = rpt_caps[cp]
        soh_pct = (cap / initial_cap) * 100.0
        throughput_ah = 2.0 * 3.5 * cyc  # Estimated cumulative 1C equivalent throughput

        filepath = get_checkpoint_filepath(raw_dir, cell_id, cell_code, cp)
        times, seq2_curves, dcir_mean, dcir_var = parse_relaxation_file(filepath)

        summary_rows.append({
            "checkpoint": cp,
            "cycle": cyc,
            "throughput_ah": throughput_ah,
            "capacity_ah": cap,
            "soh_pct": soh_pct,
            "dcir_ohm": dcir_mean,
            "Resistance_mean": dcir_mean,
            "Resistance_var": dcir_var,
        })

        # Append to traces
        # 17 SOC slices from 40.0% to 80.0%
        for k, curve in enumerate(seq2_curves):
            soc_pct = 40.0 + k * 2.5
            prev_t = 0.0
            for idx, (t, v) in enumerate(zip(times, curve)):
                dt = t - prev_t if idx > 0 else 0.0
                prev_t = t
                cumulative_time_s += dt

                # Current: 0.0A during rest, -7.0A during 2C discharge pulse (last point)
                current_a = -7.0 if idx == len(times) - 1 else 0.0

                all_traces.append(
                    f"{cumulative_time_s:.1f},{step_index},{current_a:.2f},{v:.6f},25.0,{cp},{soc_pct:.1f}\n"
                )
                step_index += 1

    # Write summary.csv
    summary_path = cell_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("checkpoint,cycle,throughput_ah,capacity_ah,soh_pct,dcir_ohm,Resistance_mean,Resistance_var\n")
        for row in summary_rows:
            f.write(
                f"{row['checkpoint']},{row['cycle']},{row['throughput_ah']:.1f},"
                f"{row['capacity_ah']:.6f},{row['soh_pct']:.4f},{row['dcir_ohm']:.6f},"
                f"{row['Resistance_mean']:.6f},{row['Resistance_var']:.6e}\n"
            )

    # Write cycle_summary.csv (500 cycles continuous)
    cycle_summary_path = cell_dir / "cycle_summary.csv"
    with open(cycle_summary_path, "w", encoding="utf-8") as f:
        f.write("cycle,capacity_ah,soh_pct\n")
        for c_idx, c_cap in enumerate(cycle_caps):
            c_soh = (c_cap / initial_cap) * 100.0
            f.write(f"{c_idx + 1},{c_cap:.6f},{c_soh:.4f}\n")

    # Write traces.csv
    traces_path = cell_dir / "traces.csv"
    with open(traces_path, "w", encoding="utf-8") as f:
        f.write("time_s,step_index,current_a,voltage_v,temperature_degc,checkpoint,soc_pct\n")
        f.writelines(all_traces)


def main():
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()

    print(f"=== LG MJ1 Dataset Preprocessing ===")
    print(f"Raw directory:    {raw_dir}")
    print(f"Output directory: {output_dir}")

    cell_nums, cell_codes, rpt_caps, cycle_caps = load_retention_data(raw_dir)
    print(f"Loaded metadata for {len(cell_nums)} cells.")

    cells_to_process = [args.cell_id] if args.cell_id else cell_nums
    total = len(cells_to_process)

    print(f"Processing {total} cell(s)...")
    for count, cid in enumerate(cells_to_process, start=1):
        idx = cid - 1
        code = cell_codes[idx]
        process_cell(cid, code, raw_dir, output_dir, rpt_caps[cid], cycle_caps[cid])
        if count % 10 == 0 or count == total:
            print(f"  [{count:2d}/{total}] Cell {cid:02d} ({code}) processed successfully.")

    print(f"\nAll {total} cell(s) processed into {output_dir}!")


if __name__ == "__main__":
    main()
