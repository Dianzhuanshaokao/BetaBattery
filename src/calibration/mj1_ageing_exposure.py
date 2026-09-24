"""Measure VITO MJ1 ageing exposure from recorded capacity counters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TRACE_COLUMNS = [
    "source_row", "measurement_id", "timestamp_s", "current_a", "voltage_v",
    "charge_capacity_ah", "discharge_capacity_ah", "phase",
]


def build_intervals(summary: pd.DataFrame, measurements: pd.DataFrame):
    """Locate complete source-run ranges between consecutive RPT programmes."""
    rpt = summary.sort_values("source_row_start").reset_index(drop=True)
    runs = measurements.sort_values("source_row_start")
    if rpt.rpt_id.duplicated().any() or runs.measurement_id.duplicated().any():
        raise ValueError("duplicate RPT or measurement ID")
    intervals = []
    age_runs = []
    for index in range(len(rpt) - 1):
        earlier, later = rpt.iloc[index], rpt.iloc[index + 1]
        start = int(earlier.source_row_end) + 1
        end = int(later.source_row_start) - 1
        elapsed = float(later.timestamp_start_s - earlier.timestamp_end_s)
        if end < start - 1 or elapsed < 0:
            raise ValueError("RPT boundaries overlap or reverse in time")
        between = runs[runs.source_row_start.ge(start) & runs.source_row_end.le(end)]
        if int(between.row_count.sum()) != max(end - start + 1, 0):
            raise ValueError("source runs do not cover the RPT interval")
        ageing = between[between.phase.eq("ageing")].copy()
        ageing["interval_index"] = index
        age_runs.append(ageing)
        intervals.append({
            "interval_index": index,
            "from_rpt_id": int(earlier.rpt_id),
            "to_rpt_id": int(later.rpt_id),
            "source_row_start": start,
            "source_row_end": end,
            "elapsed_s": elapsed,
            "ageing_run_count": len(ageing),
            "other_run_count": len(between) - len(ageing),
            "ageing_source_rows": int(ageing.row_count.sum()),
            "other_source_rows": int(between.row_count.sum() - ageing.row_count.sum()),
            "other_measurement_span_s": float(
                between.loc[between.phase.ne("ageing"), "duration_s"].sum()
            ),
        })
    selected = pd.concat(age_runs, ignore_index=True) if age_runs else runs.iloc[:0].copy()
    return pd.DataFrame(intervals), selected


def outside_ageing_runs(summary: pd.DataFrame, measurements: pd.DataFrame, selected_count: int):
    """Preserve ageing before the first RPT and after the last RPT separately."""
    rpt = summary.sort_values("source_row_start")
    ageing = measurements[measurements.phase.eq("ageing")]
    before = ageing[ageing.source_row_end.lt(rpt.source_row_start.iloc[0])].copy()
    after = ageing[ageing.source_row_start.gt(rpt.source_row_end.iloc[-1])].copy()
    if len(before) + len(after) + selected_count != len(ageing):
        raise ValueError("ageing runs inside RPT bounds were not assigned to an interval")
    before["interval_index"] = -1
    before["window"] = "before_first_rpt"
    after["interval_index"] = len(rpt) - 1
    after["window"] = "after_last_rpt"
    return pd.concat([before, after], ignore_index=True)


def integrate_ageing_traces(
    trace_path: Path,
    age_runs: pd.DataFrame,
    endpoint_rows: tuple[int, ...] | list[int],
    *,
    chunksize: int = 200_000,
):
    """Stream source capacity counters, without interpolating unsampled current."""
    run_ids = age_runs.measurement_id.to_numpy(dtype=int)
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate ageing measurement ID")
    size = int(max(run_ids.max(initial=0), 0)) + 1
    selected = np.zeros(size, dtype=bool)
    selected[run_ids] = True
    counts = np.zeros(size, dtype=np.int64)
    span = np.zeros(size)
    max_gap = np.zeros(size)
    charge = np.zeros(size)
    discharge = np.zeros(size)
    source_min = np.full(size, np.iinfo(np.int64).max, dtype=np.int64)
    source_max = np.full(size, -1, dtype=np.int64)
    targets = np.asarray(sorted(set(endpoint_rows)), dtype=np.int64)
    endpoints = {}
    previous = None
    trace_rows_seen = 0
    last_source_row = -1

    for chunk in pd.read_csv(trace_path, usecols=TRACE_COLUMNS, chunksize=chunksize):
        rows = chunk.source_row.to_numpy(dtype=np.int64)
        if rows[0] != last_source_row + 1 or np.any(np.diff(rows) != 1):
            raise ValueError("canonical trace source rows are not contiguous")
        last_source_row = int(rows[-1])
        trace_rows_seen += len(rows)
        ids = chunk.measurement_id.to_numpy(dtype=np.int64)
        time = chunk.timestamp_s.to_numpy(dtype=float)
        current = chunk.current_a.to_numpy(dtype=float)
        charge_counter = chunk.charge_capacity_ah.to_numpy(dtype=float)
        discharge_counter = chunk.discharge_capacity_ah.to_numpy(dtype=float)
        voltage = chunk.voltage_v.to_numpy(dtype=float)
        phase = chunk.phase.to_numpy()
        if len(targets):
            lo = np.searchsorted(targets, rows[0])
            hi = np.searchsorted(targets, rows[-1], side="right")
            for row in targets[lo:hi]:
                position = np.searchsorted(rows, row)
                if position == len(rows) or rows[position] != row:
                    raise ValueError(f"missing pulse source row {row}")
                endpoints[int(row)] = (
                    float(time[position]), float(voltage[position]),
                    float(current[position]), int(ids[position]),
                )
        eligible = (ids < size) & selected[np.minimum(ids, size - 1)]
        if np.any(phase[eligible] != "ageing"):
            raise ValueError("ageing run contains a non-ageing trace phase")
        counts += np.bincount(ids[eligible], minlength=size)
        np.minimum.at(source_min, ids[eligible], rows[eligible])
        np.maximum.at(source_max, ids[eligible], rows[eligible])

        if previous is not None:
            ids = np.concatenate(([previous[0]], ids))
            time = np.concatenate(([previous[1]], time))
            charge_counter = np.concatenate(([previous[2]], charge_counter))
            discharge_counter = np.concatenate(([previous[3]], discharge_counter))
        same_run = ids[:-1] == ids[1:]
        eligible_pair = same_run & (ids[:-1] < size) & selected[np.minimum(ids[:-1], size - 1)]
        dt = np.diff(time)[eligible_pair]
        if not np.isfinite(dt).all() or np.any(dt < 0):
            raise ValueError("ageing trace time is nonfinite or reverses")
        indices = ids[:-1][eligible_pair]
        dq_charge = np.diff(charge_counter)[eligible_pair]
        dq_discharge = np.diff(discharge_counter)[eligible_pair]
        if (
            not np.isfinite(dq_charge).all() or not np.isfinite(dq_discharge).all()
            or np.any(dq_charge < -1e-6) or np.any(dq_discharge < -1e-6)
        ):
            raise ValueError("ageing capacity counter is nonfinite or resets within a measurement")
        span += np.bincount(indices, weights=dt, minlength=size)
        np.maximum.at(max_gap, indices, dt)
        charge += np.bincount(indices, weights=np.maximum(dq_charge, 0), minlength=size)
        discharge += np.bincount(indices, weights=np.maximum(dq_discharge, 0), minlength=size)
        previous = (
            int(ids[-1]), float(time[-1]),
            float(charge_counter[-1]), float(discharge_counter[-1]),
        )

    if set(endpoints) != set(targets.tolist()):
        raise ValueError("not all selected pulse endpoints were found in traces")
    result = age_runs.copy().reset_index(drop=True)
    result["trace_row_count"] = counts[run_ids]
    result["measurement_span_s"] = span[run_ids]
    result["max_sample_gap_s"] = max_gap[run_ids]
    result["charge_ah"] = charge[run_ids]
    result["discharge_ah"] = discharge[run_ids]
    if not np.array_equal(result.trace_row_count.to_numpy(), result.row_count.to_numpy()):
        raise ValueError("ageing trace row count differs from measurement inventory")
    if not np.array_equal(source_min[run_ids], result.source_row_start.to_numpy(dtype=int)) or not np.array_equal(
        source_max[run_ids], result.source_row_end.to_numpy(dtype=int)
    ):
        raise ValueError("ageing trace source range differs from measurement inventory")
    if not np.allclose(result.measurement_span_s, result.duration_s, rtol=0, atol=1e-3):
        raise ValueError("ageing duration differs from measurement inventory")
    result.attrs["trace_rows_seen"] = trace_rows_seen
    return result, endpoints


def summarize_intervals(intervals: pd.DataFrame, integrated_runs: pd.DataFrame):
    """Aggregate exact run integrals while retaining unobserved calendar time."""
    result = intervals.copy()
    group = integrated_runs.groupby("interval_index") if len(integrated_runs) else None
    for column in ("measurement_span_s", "charge_ah", "discharge_ah"):
        values = group[column].sum() if group is not None else pd.Series(dtype=float)
        result[column] = result.interval_index.map(values).fillna(0.0)
    result["throughput_ah"] = result.charge_ah + result.discharge_ah
    result["net_charge_ah"] = result.charge_ah - result.discharge_ah
    rests = (
        integrated_runs.loc[integrated_runs.measurement_role.eq("rest")]
        .groupby("interval_index").measurement_span_s.sum()
    ) if len(integrated_runs) else pd.Series(dtype=float)
    result["ageing_rest_span_s"] = result.interval_index.map(rests).fillna(0.0)
    result["outside_measurement_spans_s"] = (
        result.elapsed_s - result.measurement_span_s - result.other_measurement_span_s
    )
    if (result.outside_measurement_spans_s < -1e-3).any():
        raise ValueError("recorded duration exceeds inter-RPT elapsed time")
    return result
