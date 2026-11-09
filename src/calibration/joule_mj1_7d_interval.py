"""Adjacent-RPT interval features for 7D identification.

The released Joule discharge package contains Q-V curves at the five RPT
checkpoints, not for every cycling discharge.  An interval is therefore
represented by the two adjacent RPT Q-V curves, their voltage difference on a
common normalized-capacity grid, the per-cycle capacity history between them,
and the RPT capacities.  Adjacent 11D posterior means are optional features when
they are available.

All arrays are built from stored observations; no time, current or missing Q-V
segment is reconstructed.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from calibration.joule_mj1_7d_interval_dataset import ordered_encoded_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RPT_CYCLES = (200, 300, 400, 500)
INTERVALS = tuple(zip(RPT_CYCLES[:-1], RPT_CYCLES[1:], strict=True))
QV_POINTS = 10
CYCLE_POINTS = 20
ELEVEN_D_DIMENSION = 11
NOMINAL_CAPACITY_AH = 3.5
LOWER_VOLTAGE_V = 2.5
UPPER_VOLTAGE_V = 4.2


def _grid(n: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


FEATURE_NAMES = (
    "rpt_capacity_start",
    "rpt_capacity_end",
    "rpt_capacity_delta",
    *(f"rpt_qv_v_start_{i:02d}" for i in range(QV_POINTS)),
    *(f"rpt_qv_v_end_{i:02d}" for i in range(QV_POINTS)),
    *(f"rpt_qv_dv_{i:02d}" for i in range(QV_POINTS)),
    *(f"cycle_capacity_relative_{i:02d}" for i in range(CYCLE_POINTS)),
    "interval_cycles",
    *(f"rpt_11d_start_{i:02d}" for i in range(ELEVEN_D_DIMENSION)),
    *(f"rpt_11d_end_{i:02d}" for i in range(ELEVEN_D_DIMENSION)),
    *(f"rpt_11d_delta_{i:02d}" for i in range(ELEVEN_D_DIMENSION)),
    *(f"pulse_{mode}_{stat}_{side}" for mode in ("0p5c", "0p1c")
      for stat, side in (("span", "start"), ("span", "end"), ("span", "delta"), ("mean", "delta"))),
)
FEATURE_DIMENSION = len(FEATURE_NAMES)


def decode_observation_qv(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode the registered 100x2 encoded Q-V observation."""
    encoded = np.asarray(observation, dtype=np.float64)
    if encoded.shape != (100, 2) or not np.isfinite(encoded).all():
        raise ValueError("observation_qv must be a finite (100, 2) array")
    capacity = encoded[:, 0] * NOMINAL_CAPACITY_AH
    voltage = encoded[:, 1] * (UPPER_VOLTAGE_V - LOWER_VOLTAGE_V) + LOWER_VOLTAGE_V
    return capacity, voltage


def resample_qv(capacity: np.ndarray, voltage: np.ndarray, points: int = QV_POINTS) -> np.ndarray:
    """Resample a discharge Q-V curve onto normalized discharged capacity."""
    q = np.asarray(capacity, dtype=np.float64)
    v = np.asarray(voltage, dtype=np.float64)
    if q.ndim != 1 or v.shape != q.shape or q.size < 2 or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError("Q-V arrays must be finite, equally sized and non-empty")
    if np.any(np.diff(q) <= 0):
        raise ValueError("Q-V capacity must be strictly increasing")
    normalized = (q - q[0]) / (q[-1] - q[0])
    grid = _grid(points)
    return np.interp(grid, normalized, v)


def candidate_rpt_qv(directory, cycle: int, batch: int = 18, points: int = QV_POINTS) -> tuple[np.ndarray, float]:
    """Read the candidate RPT 0.1C full discharge from batch 18 step 0."""
    path = Path(directory) / f"rpt{cycle}_batch_{batch:02d}_trajectory.npz"
    with np.load(path, allow_pickle=False) as archive:
        prefix = f"rpt{cycle}_batch_{batch:02d}_step_0_"
        current = np.asarray(archive[prefix + "current_a"], dtype=np.float64)
        voltage = np.asarray(archive[prefix + "terminal_voltage_v"], dtype=np.float64)
        capacity = np.asarray(archive[prefix + "discharge_capacity_ah"], dtype=np.float64)
    if current.shape != voltage.shape or current.shape != capacity.shape or current.size < 2:
        raise ValueError(f"RPT{cycle} batch-{batch} arrays are incomplete")
    if not np.all((current > 0.25) & (current < 0.45)):
        raise ValueError(f"RPT{cycle} batch-{batch} step 0 is not the 0.1C discharge")
    capacity = capacity - capacity[0]
    if capacity[0] != 0.0 or np.any(np.diff(capacity) <= 0):
        raise ValueError(f"RPT{cycle} batch-{batch} capacity is not a discharge")
    if not voltage[0] > voltage[-1]:
        raise ValueError(f"RPT{cycle} batch-{batch} voltage does not decrease")
    curve = resample_qv(capacity, voltage, points)
    return curve, float(capacity[-1])


def real_rpt_qv(observation_root: Path, cell_id: int, cycle: int, points: int = QV_POINTS) -> tuple[np.ndarray, float]:
    path = Path(observation_root) / f"cell_{cell_id}" / f"rpt_{cycle}" / "observation_qv.npy"
    capacity, voltage = decode_observation_qv(np.load(path, allow_pickle=False))
    return resample_qv(capacity, voltage, points), float(capacity[-1])


def real_cycle_capacity(data_root: Path, cell_id: int) -> tuple[np.ndarray, np.ndarray]:
    matches = sorted((Path(data_root) / "cleaned").glob(f"25T_RPT_LG_MJ1_cell_{cell_id:02d}_*"))
    if len(matches) != 1:
        raise ValueError(f"expected one cleaned trace for cell {cell_id}")
    path = matches[0] / "cycle_summary.csv"
    cycles, capacities = [], []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            cycles.append(int(row["cycle"]))
            capacities.append(float(row["capacity_ah"]))
    return np.asarray(cycles, dtype=np.float64), np.asarray(capacities, dtype=np.float64)


def candidate_cycle_capacity(summary: Mapping, start: int, end: int, points: int = CYCLE_POINTS) -> np.ndarray:
    prediction = summary.get("prediction")
    if not isinstance(prediction, Mapping):
        raise ValueError("candidate summary has no prediction block")
    cycles = np.asarray(prediction["cycling_cycles"], dtype=np.float64)
    values = np.asarray(prediction["cycling_discharge_capacity_ah"], dtype=np.float64)
    mask = (cycles > start) & (cycles < end)
    if mask.sum() < 2:
        raise ValueError(f"candidate has fewer than two cycles between RPT{start} and RPT{end}")
    return np.interp(_grid(points), (cycles[mask] - cycles[mask][0]) / (cycles[mask][-1] - cycles[mask][0]), values[mask])


def real_cycle_curve(data_root: Path, cell_id: int, start: int, end: int, points: int = CYCLE_POINTS) -> np.ndarray:
    cycles, values = real_cycle_capacity(data_root, cell_id)
    mask = (cycles > start) & (cycles < end)
    if mask.sum() < 2:
        raise ValueError(f"cell {cell_id} has fewer than two cycles between RPT{start} and RPT{end}")
    return np.interp(_grid(points), (cycles[mask] - cycles[mask][0]) / (cycles[mask][-1] - cycles[mask][0]), values[mask])


def _assemble(cap_start, cap_end, qv_start, qv_end, cycle_curve, start, end,
              eleven_start=None, eleven_end=None, pulse_start=None, pulse_end=None) -> np.ndarray:
    if cap_start <= 0.0:
        raise ValueError("start RPT capacity must be positive")
    if eleven_start is None and eleven_end is None:
        eleven_start = np.full(ELEVEN_D_DIMENSION, np.nan)
        eleven_end = np.full(ELEVEN_D_DIMENSION, np.nan)
    elif eleven_start is None or eleven_end is None:
        raise ValueError("both adjacent 11D vectors must be provided or both omitted")
    eleven_start = np.asarray(eleven_start, dtype=np.float64)
    eleven_end = np.asarray(eleven_end, dtype=np.float64)
    if eleven_start.shape != (ELEVEN_D_DIMENSION,) or eleven_end.shape != (ELEVEN_D_DIMENSION,):
        raise ValueError("adjacent 11D vectors must have shape (11,)")
    pulse_size = 8
    if pulse_start is None and pulse_end is None:
        pulse_start = np.full((2, 2), np.nan)
        pulse_end = np.full((2, 2), np.nan)
    elif pulse_start is None or pulse_end is None:
        raise ValueError("both adjacent pulse summaries must be provided or both omitted")
    pulse_start = np.asarray(pulse_start, dtype=np.float64)
    pulse_end = np.asarray(pulse_end, dtype=np.float64)
    if pulse_start.shape != (2, 2) or pulse_end.shape != (2, 2):
        raise ValueError("pulse summaries must have shape (2 modes, 2 statistics)")
    values = [
        float(cap_start),
        float(cap_end),
        float(cap_end - cap_start),
        *qv_start,
        *qv_end,
        *(qv_end - qv_start),
        *(np.asarray(cycle_curve, dtype=np.float64) / cap_start),
        float(end - start),
        *eleven_start,
        *eleven_end,
        *(eleven_end - eleven_start),
    ]
    for mode in range(2):
        values.extend((
            pulse_start[mode, 1],
            pulse_end[mode, 1],
            pulse_end[mode, 1] - pulse_start[mode, 1],
            pulse_end[mode, 0] - pulse_start[mode, 0],
        ))
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (FEATURE_DIMENSION,):
        raise ValueError("interval feature vector is incomplete")
    if not np.isfinite(vector[:-pulse_size]).all():
        raise ValueError("non-pulse interval features are not finite")
    return vector


def _pulse_statistics(values: np.ndarray) -> np.ndarray:
    """Return (2 modes, [mean, 90-10 span]) for one RPT pulse block."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (2, 17):
        raise ValueError("pulse resistance must have shape (2 modes, 17 SOC points)")
    out = np.empty((2, 2), dtype=np.float64)
    for mode in range(2):
        finite = array[mode][np.isfinite(array[mode])]
        if finite.size < 2:
            out[mode] = np.nan
        else:
            out[mode, 0] = float(np.mean(finite))
            out[mode, 1] = float(np.percentile(finite, 90) - np.percentile(finite, 10))
    return out


def load_real_pulse(data_root: Path, cell_id: int) -> dict[int, np.ndarray]:
    """Load real RPT pulse summaries; currently only cell 1 has the frozen snapshot."""
    path = Path(data_root) / "LG_MJ1/observations" / f"cell_{cell_id}_ageing_observations.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    pulse = payload.get("pulse_resistance")
    if not isinstance(pulse, Mapping):
        return {}
    cycles = [int(item) for item in pulse["rpt_cycle"]]
    values = np.asarray(pulse["resistance_ohm"], dtype=np.float64)
    mask = np.asarray(pulse["available_mask"], dtype=bool)
    return {
        cycle: _pulse_statistics(np.where(mask[index], values[index], np.nan))
        for index, cycle in enumerate(cycles)
    }


def load_candidate_pulse(summary: Mapping) -> dict[int, np.ndarray]:
    prediction = summary.get("prediction")
    if not isinstance(prediction, Mapping):
        return {}
    cycles = [int(item) for item in prediction["pulse_rpt_cycles"]]
    diagnostics = prediction.get("pulse_diagnostics")
    if not isinstance(diagnostics, list):
        return {}
    out = {}
    for index, cycle in enumerate(cycles):
        if index >= len(diagnostics):
            continue
        block = []
        for mode in range(2):
            row = []
            for item in diagnostics[index][mode]:
                value = item.get("resistance_ohm") if isinstance(item, Mapping) else None
                row.append(np.nan if value is None else float(value))
            block.append(row)
        out[cycle] = _pulse_statistics(block)
    return out


def load_real_11d_std_map(project_root: Path) -> dict[tuple[int, int], np.ndarray]:
    """Map (cell_id, RPT cycle) to the 11D posterior standard deviation."""
    root = Path(project_root)
    records = ordered_encoded_records(
        list(csv.DictReader((root / "data/LG_MJ1/observations/records.csv").open(newline="")))
    )
    with np.load(root / "results/11D/closed_loop/posterior_summary.npz", allow_pickle=False) as summary:
        indices = np.asarray(summary["index"], dtype=np.int64)
        stds = np.asarray(summary["posterior_std"], dtype=np.float64)
    if len(records) != stds.shape[0] or indices.shape != (stds.shape[0],):
        raise ValueError("11D posterior summary does not match the encoded record count")
    return {
        (int(records[index]["cell_id"]), int(records[index]["nominal_checkpoint_cycles"])): stds[index]
        for index in indices
    }


def load_real_11d_map(project_root: Path) -> dict[tuple[int, int], np.ndarray]:
    """Map (cell_id, RPT cycle) to the 11D posterior mean from the closed loop."""
    root = Path(project_root)
    records = ordered_encoded_records(
        list(csv.DictReader((root / "data/LG_MJ1/observations/records.csv").open(newline="")))
    )
    with np.load(root / "results/11D/closed_loop/posterior_summary.npz", allow_pickle=False) as summary:
        indices = np.asarray(summary["index"], dtype=np.int64)
        means = np.asarray(summary["posterior_mean"], dtype=np.float64)
    if len(records) != means.shape[0] or indices.shape != (means.shape[0],):
        raise ValueError("11D posterior summary does not match the encoded record count")
    return {
        (int(records[index]["cell_id"]), int(records[index]["nominal_checkpoint_cycles"])): means[index]
        for index in indices
    }


def load_11d_cache(path: Path | None) -> dict[str, Mapping]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("11D candidate cache must be a JSON object")
    return payload


def real_interval_feature(data_root: Path, observation_root: Path, cell_id: int, start: int, end: int,
                          eleven_map: Mapping | None = None, pulse_map: Mapping | None = None) -> np.ndarray:
    qv_start, cap_start = real_rpt_qv(observation_root, cell_id, start)
    qv_end, cap_end = real_rpt_qv(observation_root, cell_id, end)
    curve = real_cycle_curve(data_root, cell_id, start, end)
    eleven_start = eleven_end = None
    if eleven_map is not None:
        eleven_start = eleven_map[(cell_id, start)]
        eleven_end = eleven_map[(cell_id, end)]
    pulse_start = pulse_end = None
    if pulse_map is not None and start in pulse_map and end in pulse_map:
        pulse_start = pulse_map[start]
        pulse_end = pulse_map[end]
    return _assemble(cap_start, cap_end, qv_start, qv_end, curve, start, end,
                     eleven_start=eleven_start, eleven_end=eleven_end,
                     pulse_start=pulse_start, pulse_end=pulse_end)


def candidate_interval_feature(summary: Mapping, candidate_dir: Path, start: int, end: int,
                               eleven_cache: Mapping | None = None,
                               pulse_map: Mapping | None = None) -> np.ndarray:
    qv_start, cap_start = candidate_rpt_qv(candidate_dir, start)
    qv_end, cap_end = candidate_rpt_qv(candidate_dir, end)
    curve = candidate_cycle_capacity(summary, start, end)
    eleven_start = eleven_end = None
    if eleven_cache is not None:
        entry = eleven_cache.get(str(Path(candidate_dir).resolve()))
        if entry is not None:
            start_entry = entry.get("rpt", {}).get(str(start), {})
            end_entry = entry.get("rpt", {}).get(str(end), {})
            if "mean" in start_entry and "mean" in end_entry:
                eleven_start = np.asarray(start_entry["mean"], dtype=np.float64)
                eleven_end = np.asarray(end_entry["mean"], dtype=np.float64)
    pulse_start = pulse_end = None
    if pulse_map is not None and start in pulse_map and end in pulse_map:
        pulse_start = pulse_map[start]
        pulse_end = pulse_map[end]
    return _assemble(cap_start, cap_end, qv_start, qv_end, curve, start, end,
                     eleven_start=eleven_start, eleven_end=eleven_end,
                     pulse_start=pulse_start, pulse_end=pulse_end)


def load_candidate_theta(project_root: Path, candidate_id: int) -> np.ndarray:
    """Return the registered 7D log10 vector for one completed candidate."""
    for theta, directory, summary in load_successful_candidates(project_root):
        if int(summary.get("candidate_id", -1)) == int(candidate_id):
            return theta
        if Path(directory).name == f"candidate_{int(candidate_id)}":
            return theta
    raise ValueError(f"completed 7D candidate {candidate_id} is not available")


def load_successful_candidates(project_root: Path = PROJECT_ROOT):
    """Yield (theta_log10, candidate_dir, summary) for completed 7D candidates."""
    root = Path(project_root) / "results" / "7D" / "candidate_campaign"
    for summary_path in sorted(root.glob("*/candidate_*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "completed":
            continue
        theta = np.asarray(summary.get("seven_d_log10"), dtype=np.float64)
        if theta.shape != (7,) or not np.isfinite(theta).all():
            continue
        yield theta, summary_path.parent, summary


def simulated_support_bounds(project_root: Path = PROJECT_ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-coordinate min/max of completed candidate draws."""
    thetas = [theta for theta, _directory, _summary in load_successful_candidates(project_root)]
    if not thetas:
        raise ValueError("no completed 7D candidate draws are available")
    values = np.asarray(thetas, dtype=np.float64)
    return values.min(axis=0), values.max(axis=0)


def candidate_training_set(project_root: Path = PROJECT_ROOT, eleven_cache: Mapping | None = None):
    """Return theta, features and names for all available adjacent RPT intervals."""
    thetas, rows, intervals = [], [], []
    for theta, directory, summary in load_successful_candidates(project_root):
        for start, end in INTERVALS:
            try:
                feature = candidate_interval_feature(
                    summary, directory, start, end,
                    eleven_cache=eleven_cache, pulse_map=load_candidate_pulse(summary),
                )
            except (OSError, KeyError, ValueError):
                continue
            thetas.append(theta)
            rows.append(feature)
            intervals.append((start, end))
    if not rows:
        raise ValueError("no candidate interval features are available")
    return np.asarray(thetas, dtype=np.float64), np.asarray(rows, dtype=np.float64), intervals


def real_target_features(project_root: Path, cell_id: int, eleven_map: Mapping | None = None):
    root = Path(project_root)
    data_root = root / "data" / "LG_MJ1"
    pulse_map = load_real_pulse(root / "data", cell_id)
    rows = [real_interval_feature(data_root, data_root / "observations",
                                  cell_id, start, end, eleven_map=eleven_map, pulse_map=pulse_map)
            for start, end in INTERVALS]
    return np.asarray(rows, dtype=np.float64), list(INTERVALS)
