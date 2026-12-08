"""CCCV interval 7D candidate selection from start-only features.

The fitted response is the signed terminal capacity residual in Ah,
``Q_sim - Q_obs``.  The model selects among the fixed 23-point 7D grid; it
does not estimate continuous parameter truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from cccv_simulation.twin_observation import (
    ObservationSource, TwinObservationHistory, QVObsRecord,
    load_joule_observation_history,
)

from identification_7d.prior import PARAMETER_ORDER, decode_li2025_7d


FEATURE_NAMES = (
    "is_protocol_D",
    "is_protocol_H",
    "start_rpt_cycle",
    "q_start_norm",
    "prior_fade_rate",
    "mean_log10_l_sei_m",
    "accessible_wetted_fraction",
)
FEATURE_COUNT = len(FEATURE_NAMES)
NOMINAL_CAPACITY_AH = 3.5
BASE_SEVEN_D_LOG10 = (-17.60, -4.522879, -7.0, -10.0, -17.525828, -8.40, -25.00)
TUNED_AXES = (0, 1, 5, 6)
# The registered 7D order keeps positive LAM beta_p at index 4 and negative
# LAM beta_n at index 5; the coarse grid varies beta_n, not beta_p.
TUNED_AXIS_NAMES = tuple(PARAMETER_ORDER[index] for index in TUNED_AXES)
TUNED_BOUNDS = {
    0: (-17.75, -17.00),
    1: (-4.522879, -4.282255),
    5: (-9.00, -8.00),
    6: (-25.00, -22.00),
}
DEFAULT_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
MODEL_FILENAME = "joule_mj1_cccv_interval_model.json"
MODEL_KIND = "joule_mj1_cccv_shared_slope_ridge_v1"
MODEL_KIND_7DB = "joule_mj1_cccv_7db_continuous_dsei_v1"
MODEL_KIND_7DC = "joule_mj1_cccv_7dc_curated23_quad_u_v1"
MODEL_KIND_7DD = "joule_mj1_cccv_7dd_curated23_ext6_cubic_u_v1"
MODEL_KIND_7DE = "joule_mj1_cccv_7de_online_k20_rpt100_v1"
STAGE1_FEATURE_NAMES = FEATURE_NAMES[:5]
STAGE1_FEATURE_COUNT = len(STAGE1_FEATURE_NAMES)
STAGE1_7DC_FEATURE_NAMES = (
    "is_protocol_D",
    "is_protocol_H",
    "start_rpt_cycle",
    "prior_fade_rate",
    "prev_is_D",
    "prev_is_H",
    "sev_delta",
    "consec_same_curr_proto",
    "qv_q_lt_35",
    "qv_dq_lt_35",
    "qv_fade_lo_share",
    "qv_dv_mean",
    "qv_d_ic_max",
    "r1c_pol_gap_r",
    "r1c_d_pol_gap",
    "r1c_slope_late",
    "r1c_accel_late_mid",
    "r1c_next_fade_linear",
    "r1c_next_fade_quad",
    "r1c_next_fade_tail",
    "prev_H_prior_fade",
    "sev_delta_prior_fade",
    "r1c_knee_depth",
)
STAGE1_7DC_FEATURE_COUNT = len(STAGE1_7DC_FEATURE_NAMES)
STAGE1_7DC_EXTRA_TREES_CV_PARAMS = {
    "criterion": "absolute_error",
    "n_estimators": 60,
    "random_state": 0,
    "n_jobs": 1,
}
STAGE1_7DC_EXTRA_TREES_GRID = tuple(
    {
        **STAGE1_7DC_EXTRA_TREES_CV_PARAMS,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
    }
    for max_depth in (4, 8, None)
    for min_samples_leaf in (2, 5)
    for max_features in (0.6, 1.0)
)
ANCHOR_D_SEI_LOG10 = (-17.75, -17.60, -17.30, -17.00)
SQRT_D_SEI_MIN = 10.0 ** (0.5 * ANCHOR_D_SEI_LOG10[0])
SQRT_D_SEI_MAX = 10.0 ** (0.5 * ANCHOR_D_SEI_LOG10[-1])
EXTENDED_ANCHOR_D_SEI_LOG10 = (*ANCHOR_D_SEI_LOG10, -16.50, -16.25)
EXTENDED_D_SEI_BOUNDS_LOG10 = (EXTENDED_ANCHOR_D_SEI_LOG10[0], EXTENDED_ANCHOR_D_SEI_LOG10[-1])
ALPHA_K20_NET_7DE = 0.7725
MAX_DOWNWARD_DEX_PER_CYCLE_7DE = 0.12
PARABOLIC_SEI_Q0_AH_7DE = 0.100
REGISTERED_LI2025_D_SEI_UPPER_LOG10 = -17.0
RPT100_ANCHOR_D_SEI_LOG10 = (-18.25, -17.85, -17.45, -17.00)
RPT100_STAGE2_FEATURE_NAMES = (
    "1", "is_D", "is_H", "q_rpt100_sim_ah", "u", "u*is_D", "u*is_H",
    "u^2", "u^2*is_D", "u^2*is_H", "u^3",
)
RPT100_STAGE2_LAMBDA = 1e-8
SQRT_D_SEI_EXTENDED_MIN = 10.0 ** (0.5 * EXTENDED_D_SEI_BOUNDS_LOG10[0])
SQRT_D_SEI_EXTENDED_MAX = 10.0 ** (0.5 * EXTENDED_D_SEI_BOUNDS_LOG10[1])
STAGE2_7DD_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
STAGE1_GBR_PARAMS = {
    "loss": "absolute_error",
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "random_state": 0,
}


def extended_dsei_log10_to_u(d_sei_log10: float) -> float:
    """Normalize sqrt(D_sei) onto [0, 1] over the 7D-D extended anchor span."""
    value = float(d_sei_log10)
    if not math.isfinite(value):
        raise ValueError("d_sei_log10 must be finite")
    return float(
        (10.0 ** (0.5 * value) - SQRT_D_SEI_EXTENDED_MIN)
        / (SQRT_D_SEI_EXTENDED_MAX - SQRT_D_SEI_EXTENDED_MIN)
    )


def u_ext_to_dsei_log10(u_ext: float) -> float:
    """Map normalized extended sqrt(D_sei) coordinate in [0, 1] back to log10(D_sei)."""
    value = float(u_ext)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"extended normalized sqrt(D_sei) coordinate must lie in [0, 1], got {u_ext!r}")
    sqrt_d = SQRT_D_SEI_EXTENDED_MIN + value * (
        SQRT_D_SEI_EXTENDED_MAX - SQRT_D_SEI_EXTENDED_MIN
    )
    return float(2.0 * math.log10(sqrt_d))


def _anchor_grid_7dd() -> tuple[tuple[float, ...], ...]:
    return tuple(
        (float(d_sei), *(float(value) for value in BASE_SEVEN_D_LOG10[1:]))
        for d_sei in EXTENDED_ANCHOR_D_SEI_LOG10
    )


ANCHOR_GRID_7DD = _anchor_grid_7dd()
ANCHOR_GRID_7DD_SHA256 = hashlib.sha256(
    json.dumps(ANCHOR_GRID_7DD, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


def _anchor_grid_7db() -> tuple[tuple[float, ...], ...]:
    anchors: list[tuple[float, ...]] = []
    for d_sei in ANCHOR_D_SEI_LOG10:
        candidate = (float(d_sei), *(float(v) for v in BASE_SEVEN_D_LOG10[1:]))
        decode_li2025_7d(candidate)
        anchors.append(candidate)
    return tuple(anchors)


ANCHOR_GRID_7DB = _anchor_grid_7db()
ANCHOR_GRID_7DB_SHA256 = hashlib.sha256(
    json.dumps(ANCHOR_GRID_7DB, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


def dsei_log10_to_u(d_sei_log10: float) -> float:
    """Normalize sqrt(D_sei) onto [0, 1] over the registered 7D-B anchor span."""
    val = float(d_sei_log10)
    if not math.isfinite(val):
        raise ValueError("d_sei_log10 must be finite")
    return float((10.0 ** (0.5 * val) - SQRT_D_SEI_MIN) / (SQRT_D_SEI_MAX - SQRT_D_SEI_MIN))


def u_to_dsei_log10(u: float) -> float:
    """Map normalized u in [0, 1] back to log10(D_sei)."""
    val = float(u)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"normalized sqrt(D_sei) coordinate u must lie in [0, 1], got {u!r}")
    sqrt_d = SQRT_D_SEI_MIN + val * (SQRT_D_SEI_MAX - SQRT_D_SEI_MIN)
    return float(2.0 * math.log10(sqrt_d))


def _candidate_grid() -> tuple[tuple[float, ...], ...]:
    if TUNED_AXIS_NAMES != (
        "sei_lithium_diffusivity",
        "inner_outer_sei_partial_molar_volume",
        "negative_lam_rate",
        "negative_cracking_rate_factor",
    ):
        raise RuntimeError("registered 7D prior axis order changed for the CCCV coarse grid")
    base = tuple(float(value) for value in BASE_SEVEN_D_LOG10)
    bounds = tuple(TUNED_BOUNDS[index] for index in TUNED_AXES)

    def normalized(values: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            round((float(values[index]) - lower) / (upper - lower), 12)
            for index, (lower, upper) in zip(TUNED_AXES, bounds, strict=True)
        )

    def vector(u4: Sequence[float]) -> tuple[float, ...]:
        result = list(base)
        for index, coordinate, (lower, upper) in zip(
            TUNED_AXES, u4, bounds, strict=True
        ):
            result[index] = lower + float(coordinate) * (upper - lower)
        candidate = tuple(float(value) for value in result)
        decode_li2025_7d(candidate)
        return candidate

    points: list[tuple[float, ...]] = []
    seen: set[str] = set()

    def add(u4: Sequence[float]) -> None:
        candidate = vector(u4)
        key = ",".join(format(value, ".12g") for value in candidate)
        if key not in seen:
            seen.add(key)
            points.append(candidate)

    add(normalized(base))
    for axis in range(4):
        for boundary in (0.0, 1.0):
            neighbor = list(normalized(base))
            neighbor[axis] = boundary
            add(neighbor)
    from itertools import product

    for corner in product((0.0, 1.0), repeat=4):
        add(corner)
    if len(points) != 23:
        raise RuntimeError(f"registered coarse 7D grid must contain 23 unique points, got {len(points)}")
    return tuple(points)


CANDIDATE_GRID = _candidate_grid()
CANDIDATE_GRID_SHA256 = hashlib.sha256(
    json.dumps(CANDIDATE_GRID, separators=(",", ":"), ensure_ascii=True).encode("ascii")
).hexdigest()


def extract_cccv_7d_start_features(
    *,
    protocol_code: str,
    start_rpt_cycle: int,
    observed_capacities_ah: Mapping[int | str, float],
    mean_log10_l_sei_m: float,
    accessible_wetted_fraction: float,
) -> dict[str, float]:
    """Extract the seven fixed features from the start RPT and its predecessor.

    The function accepts no end-RPT identity or observation. For an RPT100
    start, the predecessor capacity is unavailable in this dataset and the
    caller must use a later start rather than inventing Q_obs(0).
    """
    if protocol_code not in ("M", "D", "H"):
        raise ValueError("protocol_code must be M, D, or H")
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int):
        raise ValueError("start_rpt_cycle must be an integer")
    if start_rpt_cycle not in (200, 300, 400):
        raise ValueError("start-only fade features require a registered RPT200-400 start")

    def capacity(cycle: int) -> float:
        try:
            value = float(observed_capacities_ah[cycle])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"observed capacity for RPT{cycle} is required") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"observed capacity for RPT{cycle} must be finite and positive")
        return value

    q_start = capacity(start_rpt_cycle)
    q_previous = capacity(start_rpt_cycle - 100)
    sei = float(mean_log10_l_sei_m)
    wetted = float(accessible_wetted_fraction)
    if not math.isfinite(sei):
        raise ValueError("mean_log10_l_sei_m must be finite")
    if not math.isfinite(wetted) or not 0.0 < wetted <= 1.0:
        raise ValueError("accessible_wetted_fraction must lie in (0, 1]")
    features = {
        "is_protocol_D": float(protocol_code == "D"),
        "is_protocol_H": float(protocol_code == "H"),
        "start_rpt_cycle": float(start_rpt_cycle),
        "q_start_norm": q_start / NOMINAL_CAPACITY_AH,
        "prior_fade_rate": (q_previous - q_start) / NOMINAL_CAPACITY_AH,
        "mean_log10_l_sei_m": sei,
        "accessible_wetted_fraction": wetted,
    }
    if tuple(features) != FEATURE_NAMES:
        raise RuntimeError("CCCV feature ordering changed")
    return features


def _csv_field(line: str, index: int) -> str:
    """Return one unquoted CSV field without parsing values in other columns."""
    start = 0
    for _ in range(index):
        comma = line.find(",", start)
        if comma < 0:
            raise ValueError("Retention.csv row has fewer fields than its registered cell column")
        start = comma + 1
    end = line.find(",", start)
    if end < 0:
        end = len(line)
    return line[start:end].rstrip("\r\n")


def _band_capacity(q: np.ndarray, v: np.ndarray, v_lo: float, v_hi: float) -> float:
    total = 0.0
    for i in range(len(q) - 1):
        dq = float(q[i + 1] - q[i])
        va, vb = float(v[i]), float(v[i + 1])
        hi, lo = max(va, vb), min(va, vb)
        if hi <= v_lo or lo >= v_hi:
            continue
        if hi == lo:
            if v_lo <= va < v_hi:
                total += dq
            continue
        overlap = min(hi, v_hi) - max(lo, v_lo)
        if overlap > 0.0:
            total += dq * (overlap / (hi - lo))
    return float(total)


def _ic_curve(q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v_grid = np.linspace(2.60, 4.15, 156)
    q_grid = np.interp(v_grid, v[::-1], q[::-1])
    kx = np.arange(-9, 10, dtype=np.float64)
    kernel = np.exp(-0.5 * (kx / 3.0) ** 2)
    kernel /= kernel.sum()
    q_smooth = np.convolve(np.pad(q_grid, 9, mode="edge"), kernel, mode="valid")
    return v_grid, -np.gradient(q_smooth, 0.01)


def _single_qv_stats(q: np.ndarray, v: np.ndarray) -> dict[str, float]:
    q_end = float(q[-1])
    v_mean = float(np.sum(0.5 * (v[:-1] + v[1:]) * np.diff(q)) / q_end)
    q_ge_39 = _band_capacity(q, v, 3.90, 5.0)
    q_37_39 = _band_capacity(q, v, 3.70, 3.90)
    q_35_37 = _band_capacity(q, v, 3.50, 3.70)
    q_lt_35 = _band_capacity(q, v, 0.0, 3.50)
    v_q10 = float(np.interp(0.10 * q_end, q, v))
    v_q50 = float(np.interp(0.50 * q_end, q, v))
    v_q80 = float(np.interp(0.80 * q_end, q, v))
    v_q95 = float(np.interp(0.95 * q_end, q, v))
    v_grid, ic = _ic_curve(q, v)
    mask_all = (v_grid >= 2.80) & (v_grid <= 4.10)
    idx_all = int(np.argmax(ic[mask_all]))
    ic_max = float(ic[mask_all][idx_all])
    ic_v = float(v_grid[mask_all][idx_all])
    return {
        "q_end": q_end,
        "v_mean": v_mean,
        "q_ge_39": q_ge_39,
        "q_lt_35": q_lt_35,
        "v_q10": v_q10,
        "v_q50": v_q50,
        "v_q80": v_q80,
        "v_q95": v_q95,
        "ic_max": ic_max,
        "ic_v": ic_v,
    }


def _extrap_1c(retention: Mapping[int, float], rpt_cycle: int) -> dict[str, float]:
    x21 = np.arange(21, 101, dtype=np.float64)
    y21 = np.asarray(
        [retention[rpt_cycle - 100 + int(t)] for t in x21], dtype=np.float64
    )
    slope21, _ = np.polyfit(x21, y21, 1)
    quad_a, quad_b, quad_c = np.polyfit(x21, y21, 2)
    next_fade_quad = (
        quad_a * 200.0**2 + quad_b * 200.0 + quad_c
        - (quad_a * 100.0**2 + quad_b * 100.0 + quad_c)
    )
    x_tail = np.arange(91, 101, dtype=np.float64)
    y_tail = np.asarray(
        [retention[rpt_cycle - 100 + int(t)] for t in x_tail], dtype=np.float64
    )
    slope_tail, _ = np.polyfit(x_tail, y_tail, 1)
    y_segment = np.asarray(
        [retention[rpt_cycle - 100 + t] for t in range(1, 101)], dtype=np.float64
    )
    second_diff = np.diff(y_segment, 2)
    knee_idx = int(np.argmax(np.abs(second_diff))) + 2
    return {
        "r1c_next_fade_linear": float(-slope21 * 100.0),
        "r1c_next_fade_quad": float(next_fade_quad),
        "r1c_next_fade_tail": float(-slope_tail * 100.0),
        "r1c_knee_depth": float(second_diff[knee_idx - 2]),
    }


def _load_retention_prefix(
    retention_path: Path, *, cell_id: int, start_rpt_cycle: int
) -> tuple[str, dict[int, float]]:
    with retention_path.open("r", encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        second = handle.readline()
        if not first or not second:
            raise ValueError(f"Retention.csv is missing registered headers: {retention_path}")
        if _csv_field(first, cell_id) != str(cell_id):
            raise ValueError(f"Retention.csv cell column {cell_id} is not registered in column order")
        prefix_length = start_rpt_cycle // 100 + 1
        history = _csv_field(second, cell_id)[:prefix_length]
        if len(history) != prefix_length or any(code not in "MDH" for code in history):
            raise ValueError(f"Retention.csv has an invalid causal protocol-history prefix for cell {cell_id}")
        values: dict[int, float] = {}
        for expected_cycle in range(1, start_rpt_cycle + 1):
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"Retention.csv ends before cell {cell_id} reaches cycle {expected_cycle}"
                )
            cycle_text = _csv_field(line, 0)
            cycle = int(cycle_text)
            if cycle != expected_cycle:
                raise ValueError(
                    f"Retention.csv cycle sequence breaks at {expected_cycle}: found {cycle}"
                )
            value = float(_csv_field(line, cell_id))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"invalid 1C retention capacity at cell {cell_id}, cycle {cycle}")
            values[cycle] = value
    return history, values


def _load_observation_qv(
    observations_dir: Path, *, cell_id: int, rpt_cycle: int
) -> tuple[np.ndarray, np.ndarray, float]:
    rpt_dir = observations_dir / f"cell_{cell_id}" / f"rpt_{rpt_cycle}"
    report_path = rpt_dir / "report.json"
    qv_path = rpt_dir / "observation_qv.npy"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("cell_id") != cell_id
        or report.get("nominal_checkpoint_cycles") != rpt_cycle
        or report.get("status") != "encoded_not_inferred"
    ):
        raise ValueError(f"RPT{rpt_cycle} is not an encoded observation for cell {cell_id}")
    qv = np.asarray(np.load(qv_path, allow_pickle=False), dtype=np.float64)
    if qv.shape != (100, 2) or not np.isfinite(qv).all():
        raise ValueError(f"invalid encoded Q-V array at {qv_path}")
    q = qv[:, 0] * NOMINAL_CAPACITY_AH
    v = qv[:, 1] * 1.7 + 2.5
    if not np.all(np.diff(q) > 0.0) or not np.all(np.diff(v) < 0.0):
        raise ValueError(f"Q-V observation must have increasing Q and decreasing V: {qv_path}")
    capacity = float(report.get("endpoint_capacity_ah"))
    if not math.isfinite(capacity) or not 0.0 < capacity <= NOMINAL_CAPACITY_AH:
        raise ValueError(f"invalid observed capacity in {report_path}")
    return q, v, capacity


def extract_cccv_7dc_start_features(
    *,
    cell_id: int,
    start_rpt_cycle: int,
    data_dir: str | Path | None = None,
    protocol_code: str | None = None,
) -> dict[str, float]:
    """Extract the exact 23 causal F_curated23 features for a CCCV interval.

    Only the start and preceding RPT Q-V files and Retention.csv rows through
    ``start_rpt_cycle`` are read.  No relaxation or cleaned data is accessed.
    """
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int):
        raise ValueError("start_rpt_cycle must be an integer")
    if start_rpt_cycle == 100:
        raise ValueError("7D-C start features fail closed at RPT100: no preceding RPT exists")
    if start_rpt_cycle not in (200, 300, 400):
        raise ValueError("7D-C start features require a registered RPT200-400 start")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    root = Path(__file__).resolve().parents[2]
    resolved_data_dir = Path(
        data_dir or os.environ.get("BETABATTERY_DATA_DIR", root / "data")
    ).expanduser().resolve()
    observations_dir = resolved_data_dir / "LG_MJ1" / "observations"
    retention_path = resolved_data_dir / "LG_MJ1" / "raw" / "retention" / "Retention.csv"

    registered, retention = _load_retention_prefix(
        retention_path, cell_id=cell_id, start_rpt_cycle=start_rpt_cycle
    )
    stage_index = start_rpt_cycle // 100
    current_protocol = registered[stage_index]
    if protocol_code is not None and protocol_code != current_protocol:
        raise ValueError(
            f"provided protocol {protocol_code!r} differs from registered protocol {current_protocol!r}"
        )
    obs_history = load_joule_observation_history(cell_id=cell_id, as_of_cycle=start_rpt_cycle,
        data_dir=resolved_data_dir, include_qv_cycles=(start_rpt_cycle - 100, start_rpt_cycle),
        include_retention_through=start_rpt_cycle)
    obs_history = TwinObservationHistory(tuple(registered[:stage_index]), obs_history.qv_observations,
        obs_history.retention_1c_ah, obs_history.retention_1c_source, obs_history.missing_cycles,
        obs_history.as_of_cycle, cell_id=obs_history.cell_id,
        trajectory_id=obs_history.trajectory_id)
    return compute_cccv_7dc_start_features_from_history(
        obs_history, start_rpt_cycle=start_rpt_cycle,
        proposed_protocol_code=protocol_code or current_protocol)


def compute_cccv_7dc_start_features_from_history(
    history: TwinObservationHistory, *, start_rpt_cycle: int,
    proposed_protocol_code: str,
) -> dict[str, float]:
    """Pure F_curated23 calculation over an explicit causal observation history."""
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int):
        raise ValueError("start_rpt_cycle must be an integer")
    if start_rpt_cycle == 100:
        raise ValueError("7D-C start features fail closed at RPT100: no preceding RPT exists")
    if start_rpt_cycle not in (200, 300, 400):
        raise ValueError("7D-C start features require a registered RPT200-400 start")
    if len(proposed_protocol_code) != 1 or proposed_protocol_code not in "MDH":
        raise ValueError("proposed_protocol_code must be M, D, or H")
    if history.as_of_cycle < start_rpt_cycle:
        raise ValueError("history ends before requested start RPT")
    if start_rpt_cycle in history.missing_cycles or start_rpt_cycle - 100 in history.missing_cycles:
        raise ValueError("required Q-V observation cycle is missing")
    for cycle in (start_rpt_cycle - 100, start_rpt_cycle):
        if cycle not in history.qv_observations:
            raise ValueError(f"required Q-V observation at RPT{cycle} is missing")
    stage_index = start_rpt_cycle // 100
    if len(history.executed_protocol_history) < stage_index:
        raise ValueError("executed protocol history is incomplete before proposed action")
    codes = history.executed_protocol_history
    current_protocol = proposed_protocol_code
    previous_protocol = codes[stage_index - 1]
    q_r, v_r, q_start_ah = _qv_record_arrays(history.qv_observations[start_rpt_cycle])
    q_p, v_p, q_previous_ah = _qv_record_arrays(history.qv_observations[start_rpt_cycle - 100])
    s_r = _single_qv_stats(q_r, v_r)
    s_p = _single_qv_stats(q_p, v_p)
    q_common_max = min(s_r["q_end"], s_p["q_end"])
    q_common = np.linspace(0.0, q_common_max, 50)
    v_r_common = np.interp(q_common, q_r, v_r)
    v_p_common = np.interp(q_common, q_p, v_p)
    total_fade_qv = max(s_p["q_end"] - s_r["q_end"], 1e-4)

    prior_fade_rate = (q_previous_ah - q_start_ah) / NOMINAL_CAPACITY_AH
    prior_fade_mah = prior_fade_rate * NOMINAL_CAPACITY_AH * 1000.0
    sev_map = {"M": 0.0, "D": 1.0, "H": 2.0}
    sev_delta = sev_map[current_protocol] - sev_map[previous_protocol]
    prior_history = codes[:stage_index]
    consecutive = 0
    for code in reversed(prior_history):
        if code != current_protocol:
            break
        consecutive += 1

    retention = history.retention_1c_ah
    needed = set(range(start_rpt_cycle - 100, start_rpt_cycle + 1))
    if not needed.issubset(retention):
        raise ValueError(f"1C retention observations are missing through RPT{start_rpt_cycle}")
    q1c_prev = retention[start_rpt_cycle - 100]
    q1c_30 = retention[start_rpt_cycle - 70]
    q1c_70 = retention[start_rpt_cycle - 30]
    q1c_r = retention[start_rpt_cycle]
    slope_mid = (q1c_70 - q1c_30) / 40.0
    slope_late = (q1c_r - q1c_70) / 30.0
    prior_pol_gap = s_p["q_end"] - q1c_prev
    current_pol_gap = s_r["q_end"] - q1c_r
    extrapolated = _extrap_1c(retention, start_rpt_cycle)

    features = {
        "is_protocol_D": float(current_protocol == "D"),
        "is_protocol_H": float(current_protocol == "H"),
        "start_rpt_cycle": float(start_rpt_cycle),
        "prior_fade_rate": float(prior_fade_rate),
        "prev_is_D": float(previous_protocol == "D"),
        "prev_is_H": float(previous_protocol == "H"),
        "sev_delta": float(sev_delta),
        "consec_same_curr_proto": float(consecutive),
        "qv_q_lt_35": float(s_r["q_lt_35"]),
        "qv_dq_lt_35": float(s_r["q_lt_35"] - s_p["q_lt_35"]),
        "qv_fade_lo_share": float((s_p["q_lt_35"] - s_r["q_lt_35"]) / total_fade_qv),
        "qv_dv_mean": float(s_r["v_mean"] - s_p["v_mean"]),
        "qv_d_ic_max": float(s_r["ic_max"] - s_p["ic_max"]),
        "r1c_pol_gap_r": float(current_pol_gap),
        "r1c_d_pol_gap": float(current_pol_gap - prior_pol_gap),
        "r1c_slope_late": float(slope_late),
        "r1c_accel_late_mid": float(slope_late - slope_mid),
        "r1c_next_fade_linear": extrapolated["r1c_next_fade_linear"],
        "r1c_next_fade_quad": extrapolated["r1c_next_fade_quad"],
        "r1c_next_fade_tail": extrapolated["r1c_next_fade_tail"],
        "prev_H_prior_fade": float(previous_protocol == "H") * prior_fade_mah,
        "sev_delta_prior_fade": float(sev_delta * prior_fade_mah),
        "r1c_knee_depth": extrapolated["r1c_knee_depth"],
    }
    if tuple(features) != STAGE1_7DC_FEATURE_NAMES:
        raise RuntimeError("7D-C curated feature order changed")
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError(f"7D-C start features contain non-finite values @ RPT{start_rpt_cycle}")
    return features


def _qv_record_arrays(record: QVObsRecord) -> tuple[np.ndarray, np.ndarray, float]:
    if not record.available or record.source is ObservationSource.NONE:
        raise ValueError(f"RPT{record.rpt_cycle} Q-V observation is unavailable")
    if record.missing_mask is not None and bool(np.any(record.missing_mask)):
        raise ValueError(f"RPT{record.rpt_cycle} Q-V observation contains missing channels")
    qv = np.asarray(record.qv, dtype=np.float64)
    if qv.shape != (100, 2) or not np.isfinite(qv).all():
        raise ValueError(f"RPT{record.rpt_cycle} Q-V observation must be a finite (100, 2) curve")
    return qv[:, 0] * NOMINAL_CAPACITY_AH, qv[:, 1] * 1.7 + 2.5, float(record.endpoint_capacity_ah)


def _load_retention_through_cycle(
    retention_path: Path, *, cell_id: int, max_cycle: int
) -> tuple[str, dict[int, float], int]:
    """Read exactly the registered Retention.csv prefix through ``max_cycle``."""
    if isinstance(max_cycle, bool) or not isinstance(max_cycle, int) or max_cycle < 1:
        raise ValueError("max_cycle must be a positive integer")
    with retention_path.open("r", encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        second = handle.readline()
        if not first or not second:
            raise ValueError(f"Retention.csv is missing registered headers: {retention_path}")
        if _csv_field(first, cell_id) != str(cell_id):
            raise ValueError(f"Retention.csv cell column {cell_id} is not registered in column order")
        history = _csv_field(second, cell_id)
        if len(history) < max_cycle // 100 + 1 or any(code not in "MDH" for code in history[: max_cycle // 100 + 1]):
            raise ValueError(f"Retention.csv has an invalid protocol-history prefix for cell {cell_id}")
        values: dict[int, float] = {}
        for expected_cycle in range(1, max_cycle + 1):
            line = handle.readline()
            if not line:
                raise ValueError(
                    f"Retention.csv ends before cell {cell_id} reaches cycle {expected_cycle}"
                )
            cycle = int(_csv_field(line, 0))
            if cycle != expected_cycle:
                raise ValueError(
                    f"Retention.csv cycle sequence breaks at {expected_cycle}: found {cycle}"
                )
            value = float(_csv_field(line, cell_id))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"invalid 1C retention capacity at cell {cell_id}, cycle {cycle}")
            values[cycle] = value
    max_cycle_read = max(values)
    if max_cycle_read > max_cycle:
        raise AssertionError("Retention.csv reader crossed its requested causal horizon")
    return history, values, max_cycle_read


def _online_feature_names_7de(horizon_k: int) -> tuple[str, ...]:
    names = [
        "q1c_r_plus_1", "q1c_r_plus_K", "jump_J", "early_fade_1_to_K",
        "early_fade_r_to_K", "online_slope5", "online_extrap_lin_drop",
        "online_extrap_quad_drop", "online_slope_ratio", "q1c_r_plus_K_over_qstart",
    ]
    if horizon_k >= 10:
        names.append("online_curv")
    if horizon_k >= 15:
        names.append("online_slope10")
    return tuple(names)


def _online_features_7de(
    retention: Mapping[int, float], start_rpt_cycle: int, horizon_k: int, q_start_0p1c: float
) -> dict[str, float]:
    if horizon_k <= 0:
        return {}
    r = start_rpt_cycle

    def q(cycle: int) -> float:
        return float(retention[cycle])

    q_r, q_1, q_k = q(r), q(r + 1), q(r + horizon_k)
    a5 = min(5, horizon_k // 2)
    xs5 = np.arange(r + a5, r + horizon_k + 1, dtype=np.float64)
    ys5 = np.asarray([q(int(x)) for x in xs5], dtype=np.float64)
    slope5 = float(np.polyfit(xs5, ys5, 1)[0])
    extrap_linear = -slope5 * float(100 - a5)
    quadratic = np.polyfit(xs5, ys5, 2)
    f_quadratic = np.poly1d(quadratic)
    extrap_quadratic = float(f_quadratic(r + a5) - f_quadratic(r + 100))
    xs_previous = np.arange(r - 80, r + 1, dtype=np.float64)
    ys_previous = np.asarray([q(int(x)) for x in xs_previous], dtype=np.float64)
    previous_slope = float(np.polyfit(xs_previous, ys_previous, 1)[0])
    slope_ratio = slope5 / previous_slope if abs(previous_slope) > 1e-12 else 0.0
    values = {
        "q1c_r_plus_1": q_1,
        "q1c_r_plus_K": q_k,
        "jump_J": q_1 - q_r,
        "early_fade_1_to_K": q_1 - q_k,
        "early_fade_r_to_K": q_r - q_k,
        "online_slope5": slope5,
        "online_extrap_lin_drop": extrap_linear,
        "online_extrap_quad_drop": extrap_quadratic,
        "online_slope_ratio": slope_ratio,
        "q1c_r_plus_K_over_qstart": q_k / q_start_0p1c,
    }
    if horizon_k >= 10:
        half = horizon_k // 2
        xs_late = np.arange(r + half, r + horizon_k + 1, dtype=np.float64)
        ys_late = np.asarray([q(int(x)) for x in xs_late], dtype=np.float64)
        xs_early = np.arange(r + 1, r + half + 1, dtype=np.float64)
        ys_early = np.asarray([q(int(x)) for x in xs_early], dtype=np.float64)
        values["online_curv"] = float(
            np.polyfit(xs_late, ys_late, 1)[0] - np.polyfit(xs_early, ys_early, 1)[0]
        )
    if horizon_k >= 15:
        a10 = min(10, horizon_k // 2)
        xs10 = np.arange(r + a10, r + horizon_k + 1, dtype=np.float64)
        ys10 = np.asarray([q(int(x)) for x in xs10], dtype=np.float64)
        values["online_slope10"] = float(np.polyfit(xs10, ys10, 1)[0])
    if tuple(values) != _online_feature_names_7de(horizon_k):
        raise RuntimeError("7D-E online feature order differs from the Wave 4 study")
    return values


def extract_cccv_7de_online_features(
    *, cell_id: int, start_rpt_cycle: int, horizon_k: int,
    data_dir: str | Path | None = None,
) -> dict[str, float]:
    """Extract curated23 plus Wave 4 online features using only cycles <= start+K."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int) or start_rpt_cycle not in (200, 300, 400):
        raise ValueError("7D-E online features require start RPT 200, 300, or 400")
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or horizon_k <= 0:
        raise ValueError("horizon_k must be a positive integer")
    root = Path(__file__).resolve().parents[2]
    resolved_data_dir = Path(
        data_dir or os.environ.get("BETABATTERY_DATA_DIR", root / "data")
    ).expanduser().resolve()
    retention_path = resolved_data_dir / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    max_cycle = start_rpt_cycle + horizon_k
    protocols, retention, max_cycle_read = _load_retention_through_cycle(
        retention_path, cell_id=cell_id, max_cycle=max_cycle
    )
    if max_cycle_read > start_rpt_cycle + horizon_k:
        raise AssertionError("7D-E online features read beyond their declared causal horizon")
    proposed = protocols[start_rpt_cycle // 100]
    history = load_joule_observation_history(cell_id=cell_id, as_of_cycle=max_cycle,
        data_dir=resolved_data_dir, include_qv_cycles=(start_rpt_cycle - 100, start_rpt_cycle),
        include_retention_through=max_cycle)
    history = TwinObservationHistory(tuple(protocols[:start_rpt_cycle // 100]),
        history.qv_observations, history.retention_1c_ah, history.retention_1c_source,
        history.missing_cycles, max_cycle, executed_action_by_cycle=history.executed_action_by_cycle,
        cell_id=history.cell_id, trajectory_id=history.trajectory_id)
    return compute_cccv_7de_online_features_from_history(history,
        start_rpt_cycle=start_rpt_cycle, proposed_protocol_code=proposed, horizon_k=horizon_k)


def _require_real_history(history: TwinObservationHistory, cycles: Sequence[int]) -> None:
    for cycle in cycles:
        if cycle in history.missing_cycles:
            raise ValueError(f"observation cycle {cycle} is missing")
        record = history.qv_observations.get(cycle)
        if record is not None and record.source is not ObservationSource.REAL:
            raise ValueError(f"observation at cycle {cycle} is not a real observation")
        if cycle in history.retention_1c_ah:
            source = history.retention_1c_source.get(cycle)
            if source != ObservationSource.REAL.value:
                raise ValueError(f"retention at cycle {cycle} is not labelled as a real observation")


def compute_cccv_7de_online_features_from_history(
    history: TwinObservationHistory, *, start_rpt_cycle: int,
    proposed_protocol_code: str, horizon_k: int,
    require_real_observation: bool = True,
) -> dict[str, float]:
    if isinstance(start_rpt_cycle, bool) or not isinstance(start_rpt_cycle, int) or start_rpt_cycle not in (200, 300, 400):
        raise ValueError("7D-E online features require start RPT 200, 300, or 400")
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or horizon_k <= 0:
        raise ValueError("horizon_k must be a positive integer")
    if history.as_of_cycle < start_rpt_cycle + horizon_k:
        raise ValueError("history ends before requested online horizon")
    end_cycle = start_rpt_cycle + horizon_k
    needed = range(start_rpt_cycle - 80, end_cycle + 1)
    if require_real_observation:
        for cycle in (start_rpt_cycle - 100, start_rpt_cycle):
            if cycle not in history.qv_observations:
                raise ValueError(f"real Q-V observation at RPT{cycle} is missing")
        _require_real_history(history, range(start_rpt_cycle - 100, end_cycle + 1))
        actual_action = history.executed_action_in_window(start_rpt_cycle + 1, end_cycle)
        if actual_action is None:
            raise ValueError(
                "online real-observation features require a single executed action across the K-cycle window"
            )
        if actual_action != proposed_protocol_code:
            raise ValueError(
                f"cannot assimilate real K-cycle retention executed under {actual_action!r} "
                f"for proposed counterfactual action {proposed_protocol_code!r}"
            )
    curated = compute_cccv_7dc_start_features_from_history(history,
        start_rpt_cycle=start_rpt_cycle, proposed_protocol_code=proposed_protocol_code)
    if not set(needed).issubset(history.retention_1c_ah):
        raise ValueError("1C retention observations are missing within requested online horizon")
    result = dict(curated)
    result.update(_online_features_7de(history.retention_1c_ah, start_rpt_cycle, horizon_k,
        float(history.qv_observations[start_rpt_cycle].endpoint_capacity_ah)))
    return result


def extract_cccv_7de_online_k20_features(
    *, cell_id: int, start_rpt_cycle: int, data_dir: str | Path | None = None, horizon_k: int = 20
) -> dict[str, float]:
    """Backward-compatible K=20 online feature extractor (wrapper over the generalized entry)."""
    return extract_cccv_7de_online_features(
        cell_id=cell_id, start_rpt_cycle=start_rpt_cycle, horizon_k=horizon_k, data_dir=data_dir
    )


def parabolic_sei_required_static_fade_ah(
    *, dq_0_k_mag_ah: float, target_total_fade_mag_ah: float, horizon_k: int,
    q0_ah: float = PARABOLIC_SEI_Q0_AH_7DE,
) -> float:
    """First-principles parabolic SEI inversion: required static |dQ_0_100(D_K)|.

    Given the already-simulated fade magnitude ``dq_0_k_mag_ah`` (in Ah) and the
    desired total simulated fade magnitude ``target_total_fade_mag_ah``, return the
    static 0->100-cycle fade magnitude a checkpointed ``D_sei`` must reproduce so the
    remaining (100-K) cycles land on the target, under diffusion-limited SEI growth
    ``dL/dt ∝ D_SEI/L`` with start-RPT SEI equivalent capacity ``q0_ah``.
    """
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or not 0 < horizon_k < 100:
        raise ValueError("parabolic SEI inversion requires a horizon 0 < K < 100")
    for name, value in (("dq_0_k_mag_ah", dq_0_k_mag_ah), ("target_total_fade_mag_ah", target_total_fade_mag_ah), ("q0_ah", q0_ah)):
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    dq = max(0.0, float(dq_0_k_mag_ah))
    target = max(0.0, float(target_total_fade_mag_ah))
    q0 = float(q0_ah)
    if q0 <= 0.0:
        raise ValueError("q0_ah must be positive")
    if target <= dq:
        return 0.0
    fraction = (100.0 - float(horizon_k)) / 100.0
    rhs = q0 ** 2 + ((q0 + target) ** 2 - (q0 + dq) ** 2) / fraction
    return max(0.0, math.sqrt(max(rhs, q0 ** 2)) - q0)


def parabolic_sei_forward_remaining_fade_ah(
    *, dq_0_k_mag_ah: float, static_total_fade_mag_ah: float, horizon_k: int,
    q0_ah: float = PARABOLIC_SEI_Q0_AH_7DE,
) -> float:
    """First-principles parabolic SEI forward: predicted remaining |dQ(K..100)|."""
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or not 0 < horizon_k < 100:
        raise ValueError("parabolic SEI forward requires a horizon 0 < K < 100")
    for name, value in (("dq_0_k_mag_ah", dq_0_k_mag_ah), ("static_total_fade_mag_ah", static_total_fade_mag_ah), ("q0_ah", q0_ah)):
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    dq = max(0.0, float(dq_0_k_mag_ah))
    static = max(0.0, float(static_total_fade_mag_ah))
    q0 = float(q0_ah)
    if q0 <= 0.0:
        raise ValueError("q0_ah must be positive")
    fraction = (100.0 - float(horizon_k)) / 100.0
    value = (q0 + dq) ** 2 + fraction * ((q0 + static) ** 2 - q0 ** 2)
    total = math.sqrt(max(value, 0.0)) - q0
    return max(0.0, total - dq)


def extract_cccv_7de_rpt100_features(
    *, cell_id: int, data_dir: str | Path | None = None, horizon_k: int = 0
) -> dict[str, float]:
    """Extract causal RPT100 features without fabricating an RPT0 observation."""
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or horizon_k < 0:
        raise ValueError("horizon_k must be a nonnegative integer")
    root = Path(__file__).resolve().parents[2]
    resolved_data_dir = Path(
        data_dir or os.environ.get("BETABATTERY_DATA_DIR", root / "data")
    ).expanduser().resolve()
    retention_path = resolved_data_dir / "LG_MJ1" / "raw" / "retention" / "Retention.csv"
    max_cycle = 100 + horizon_k
    protocols, retention, max_cycle_read = _load_retention_through_cycle(
        retention_path, cell_id=cell_id, max_cycle=max_cycle
    )
    if max_cycle_read > 100 + horizon_k:
        raise AssertionError("RPT100 features read beyond their declared causal horizon")
    history = load_joule_observation_history(cell_id=cell_id, as_of_cycle=max_cycle,
        data_dir=resolved_data_dir, include_qv_cycles=(100,), include_retention_through=max_cycle)
    history = TwinObservationHistory(tuple(protocols[:1]), history.qv_observations,
        history.retention_1c_ah, history.retention_1c_source, history.missing_cycles, max_cycle,
        executed_action_by_cycle=history.executed_action_by_cycle,
        cell_id=history.cell_id, trajectory_id=history.trajectory_id)
    return compute_cccv_7de_rpt100_features_from_history(history,
        proposed_protocol_code=protocols[1], horizon_k=horizon_k)


def compute_cccv_7de_rpt100_features_from_history(
    history: TwinObservationHistory, *, proposed_protocol_code: str,
    horizon_k: int = 0, require_real_observation: bool = True,
) -> dict[str, float]:
    if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or horizon_k < 0:
        raise ValueError("horizon_k must be a nonnegative integer")
    if len(proposed_protocol_code) != 1 or proposed_protocol_code not in "MDH":
        raise ValueError("proposed_protocol_code must be M, D, or H")
    end = 100 + horizon_k
    if history.as_of_cycle < end:
        raise ValueError("history ends before requested RPT100 horizon")
    if 100 in history.missing_cycles:
        raise ValueError("RPT100 observation is missing")
    if require_real_observation:
        if 100 not in history.qv_observations:
            raise ValueError("real RPT100 Q-V observation is missing")
        _require_real_history(history, (100, *range(1, end + 1)))
        if horizon_k > 0:
            actual_action = history.executed_action_in_window(101, end)
            if actual_action is None:
                raise ValueError(
                    "RPT100 online real-observation features require a single executed action across the K-cycle window"
                )
            if actual_action != proposed_protocol_code:
                raise ValueError(
                    f"cannot assimilate real RPT100 K-cycle retention executed under {actual_action!r} "
                    f"for proposed counterfactual action {proposed_protocol_code!r}"
                )
    if not history.executed_protocol_history:
        raise ValueError("RPT100 features require the executed 0->100 protocol")
    if 100 not in history.qv_observations:
        raise ValueError("RPT100 Q-V observation is missing")
    if not set(range(1, end + 1)).issubset(history.retention_1c_ah):
        raise ValueError("1C retention observations are missing within requested RPT100 horizon")
    q100, v100, cap100 = _qv_record_arrays(history.qv_observations[100])
    features = _compute_rpt100_base_features_7de(q100, v100, cap100,
        history.executed_protocol_history[0] + proposed_protocol_code, history.retention_1c_ah)
    features.update(_online_features_7de(history.retention_1c_ah, 100, horizon_k, cap100))
    return features


RPT100_BASE_FEATURE_NAMES_7DE = (
    "q_start_0p1c", "v_q10", "v_q50", "v_q80", "v_q95", "band_high", "band_mid",
    "band_low", "ic_max", "ic_v", "q1c_1", "q1c_10", "q1c_50", "q1c_100",
    "fade_1c_1_to_100", "slope_1c_20_100", "curv_1c_late_early",
    "pol_gap_0p1c_minus_1c", "is_D", "is_H", "prev_is_D", "prev_is_H", "sev_delta",
)


def _compute_rpt100_base_features_7de(
    q100: np.ndarray, v100: np.ndarray, cap100: float, history: str,
    retention: Mapping[int, float],
) -> dict[str, float]:
    if len(history) < 2 or any(code not in "MDH" for code in history[:2]):
        raise ValueError("RPT100 feature extraction requires nominal 0->100 and 100->200 protocol codes")
    stats = _single_qv_stats(q100, v100)
    xs_20_100 = np.arange(20, 101, dtype=np.float64)
    ys_20_100 = np.asarray([float(retention[int(x)]) for x in xs_20_100], dtype=np.float64)
    slope_20_100 = float(np.polyfit(xs_20_100, ys_20_100, 1)[0])
    xs_20_60 = np.arange(20, 61, dtype=np.float64)
    xs_60_100 = np.arange(60, 101, dtype=np.float64)
    slope_20_60 = float(np.polyfit(xs_20_60, [retention[int(x)] for x in xs_20_60], 1)[0])
    slope_60_100 = float(np.polyfit(xs_60_100, [retention[int(x)] for x in xs_60_100], 1)[0])
    previous, current = history[0], history[1]
    severity = {"M": 0.0, "D": 1.0, "H": 2.0}
    features = {
        "q_start_0p1c": float(cap100),
        "v_q10": float(stats["v_q10"]), "v_q50": float(stats["v_q50"]),
        "v_q80": float(stats["v_q80"]), "v_q95": float(stats["v_q95"]),
        "band_high": _band_capacity(q100, v100, 3.85, 4.20),
        "band_mid": _band_capacity(q100, v100, 3.55, 3.85),
        "band_low": _band_capacity(q100, v100, 2.50, 3.55),
        "ic_max": float(stats["ic_max"]), "ic_v": float(stats["ic_v"]),
        "q1c_1": float(retention[1]), "q1c_10": float(retention[10]),
        "q1c_50": float(retention[50]), "q1c_100": float(retention[100]),
        "fade_1c_1_to_100": float(retention[1] - retention[100]),
        "slope_1c_20_100": slope_20_100,
        "curv_1c_late_early": float(slope_60_100 - slope_20_60),
        "pol_gap_0p1c_minus_1c": float(cap100 - retention[100]),
        "is_D": float(current == "D"), "is_H": float(current == "H"),
        "prev_is_D": float(previous == "D"), "prev_is_H": float(previous == "H"),
        "sev_delta": float(severity[current] - severity[previous]),
    }
    if tuple(features) != RPT100_BASE_FEATURE_NAMES_7DE:
        raise RuntimeError("7D-E RPT100 feature order differs from the Wave 4 study")
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("RPT100 features contain non-finite values")
    return features


def _read_observed_capacity(
    observations_dir: Path, *, cell_id: int, rpt_cycle: int
) -> float | None:
    report_path = observations_dir / f"cell_{cell_id}" / f"rpt_{rpt_cycle}" / "report.json"
    if not report_path.is_file():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("cell_id") != cell_id
        or report.get("nominal_checkpoint_cycles") != rpt_cycle
        or report.get("status") != "encoded_not_inferred"
    ):
        return None
    try:
        value = float(report.get("endpoint_capacity_ah"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or not 0.0 < value <= NOMINAL_CAPACITY_AH:
        return None
    return value


def load_development_experimental_fade_dataset_7dc(
    data_dir: str | Path,
    *,
    split_path: str | Path,
) -> dict[str, Any]:
    """Load Stage-1 targets/features while opening per-cell files for development only."""
    resolved_data_dir = Path(data_dir).expanduser().resolve()
    resolved_split_path = Path(split_path).expanduser().resolve()
    split_payload = json.loads(resolved_split_path.read_text(encoding="utf-8"))
    dev_ids = sorted(
        {int(value) for value in split_payload.get("cell_ids", {}).get("development", ())}
    )
    if len(dev_ids) != 57:
        raise ValueError(f"7D-C training requires exactly 57 development cells, got {len(dev_ids)}")
    observations_dir = resolved_data_dir / "LG_MJ1" / "observations"
    if not observations_dir.is_dir():
        raise FileNotFoundError(f"Joule observations directory not found: {observations_dir}")

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for cell_id in dev_ids:
        for start_rpt in (200, 300, 400):
            end_rpt = start_rpt + 100
            q_previous = _read_observed_capacity(
                observations_dir, cell_id=cell_id, rpt_cycle=start_rpt - 100
            )
            q_start = _read_observed_capacity(
                observations_dir, cell_id=cell_id, rpt_cycle=start_rpt
            )
            q_end = _read_observed_capacity(
                observations_dir, cell_id=cell_id, rpt_cycle=end_rpt
            )
            if q_previous is None or q_start is None or q_end is None:
                skipped.append({
                    "cell_id": cell_id,
                    "start_rpt_cycle": start_rpt,
                    "end_rpt_cycle": end_rpt,
                    "reason": "missing_or_unencodable_observation_capacity",
                })
                continue
            features = extract_cccv_7dc_start_features(
                cell_id=cell_id,
                start_rpt_cycle=start_rpt,
                data_dir=resolved_data_dir,
            )
            delta_q_obs_ah = float(q_end - q_start)
            prior_fade_ah = float(features["prior_fade_rate"] * NOMINAL_CAPACITY_AH)
            rows.append({
                "cell_id": cell_id,
                "start_rpt_cycle": start_rpt,
                "end_rpt_cycle": end_rpt,
                "features_23": features,
                "delta_q_obs_ah": delta_q_obs_ah,
                "prior_fade_ah": prior_fade_ah,
                "target_residual_ah": float(delta_q_obs_ah + prior_fade_ah),
            })
    return {
        "rows": rows,
        "cell_ids": dev_ids,
        "training_cell_ids": sorted({int(row["cell_id"]) for row in rows}),
        "development_cell_count": len(dev_ids),
        "interval_count": len(rows),
        "skipped_intervals": skipped,
        "source_observations": str(observations_dir),
        "source_retention": str(resolved_data_dir / "LG_MJ1" / "raw" / "retention" / "Retention.csv"),
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(features, Mapping):
        if set(features) != set(FEATURE_NAMES):
            missing = sorted(set(FEATURE_NAMES) - set(features))
            extra = sorted(set(features) - set(FEATURE_NAMES))
            raise ValueError(f"features must match the registered order; missing={missing}, extra={extra}")
        values = [features[name] for name in FEATURE_NAMES]
    else:
        values = features
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (FEATURE_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"expected {FEATURE_COUNT} finite start features")
    return result


def _normalize_contexts(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not contexts:
        raise ValueError("at least one complete training context is required")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in contexts:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("training context cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int):
            raise ValueError("training context start_rpt_cycle must be an integer")
        key = (cell_id, start_rpt)
        if key in seen:
            raise ValueError(f"duplicate training context {key}")
        seen.add(key)
        raw_features = row.get("features", row.get("start_features"))
        features = _feature_vector(raw_features)
        errors = np.asarray(row.get("errors_ah"), dtype=np.float64)
        if errors.shape != (len(CANDIDATE_GRID),) or not np.isfinite(errors).all():
            raise ValueError(f"context {key} must have 23 finite candidate errors in Ah")
        normalized.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "errors_ah": errors,
        })
    return normalized


def _cell_weights(contexts: Sequence[Mapping[str, Any]]) -> np.ndarray:
    counts: dict[int, int] = {}
    for row in contexts:
        counts[int(row["cell_id"])] = counts.get(int(row["cell_id"]), 0) + 1
    n_cells = len(counts)
    return np.asarray(
        [1.0 / (n_cells * counts[int(row["cell_id"])]) for row in contexts],
        dtype=np.float64,
    )


def _standardize(contexts: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.vstack([row["features"] for row in contexts])
    weights = _cell_weights(contexts)
    center = np.sum(x * weights[:, None], axis=0)
    variance = np.sum(((x - center) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(variance)
    zero_variance = variance == 0.0
    scale[zero_variance] = 1.0
    standardized = (x - center) / scale
    standardized[:, zero_variance] = 0.0
    return center, scale, standardized


def _fit_coefficients(
    contexts: Sequence[Mapping[str, Any]],
    *,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    n_contexts = len(contexts)
    n_candidates = len(CANDIDATE_GRID)
    n_parameters = n_candidates + FEATURE_COUNT
    design = np.zeros((n_contexts * n_candidates, n_parameters), dtype=np.float64)
    targets = np.zeros(n_contexts * n_candidates, dtype=np.float64)
    base_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_candidates, dtype=np.float64)
    for context_index, row in enumerate(contexts):
        for candidate_index in range(n_candidates):
            sample_index = context_index * n_candidates + candidate_index
            design[sample_index, candidate_index] = 1.0
            design[sample_index, n_candidates:] = standardized[context_index]
            targets[sample_index] = row["errors_ah"][candidate_index]
            sample_weights[sample_index] = base_weights[context_index] / n_candidates
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[n_candidates:, n_candidates:] += float(regularization) * np.eye(FEATURE_COUNT)
    coefficients = np.linalg.solve(gram, rhs)
    return center, scale, coefficients[:n_candidates], coefficients[n_candidates:]


def _predict_residuals(
    features: Mapping[str, float] | Sequence[float],
    *,
    center: np.ndarray,
    scale: np.ndarray,
    intercepts: np.ndarray,
    slopes: np.ndarray,
) -> np.ndarray:
    vector = _feature_vector(features)
    return intercepts + slopes @ ((vector - center) / scale)


def _weighted_cell_mae(
    contexts: Sequence[Mapping[str, Any]],
    predictions: Sequence[np.ndarray],
) -> float:
    by_cell: dict[int, list[float]] = {}
    for row, predicted in zip(contexts, predictions, strict=True):
        by_cell.setdefault(int(row["cell_id"]), []).append(
            float(np.mean(np.abs(predicted - row["errors_ah"])))
        )
    return float(np.mean([np.mean(values) for values in by_cell.values()]))


def _select_regularization(
    contexts: Sequence[Mapping[str, Any]], lambdas: Sequence[float]
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("cell-group cross-validation requires at least two training cells")
    values = sorted({float(value) for value in lambdas})
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("ridge lambdas must be finite and positive")
    scores: list[dict[str, float]] = []
    for regularization in values:
        heldout_predictions: list[np.ndarray] = []
        heldout_contexts: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [row for row in contexts if int(row["cell_id"]) != heldout_cell]
            validation = [row for row in contexts if int(row["cell_id"]) == heldout_cell]
            center, scale, intercepts, slopes = _fit_coefficients(
                training, regularization=regularization
            )
            for row in validation:
                heldout_contexts.append(row)
                heldout_predictions.append(
                    _predict_residuals(
                        row["features"], center=center, scale=scale,
                        intercepts=intercepts, slopes=slopes,
                    )
                )
        scores.append({
            "lambda": regularization,
            "cell_weighted_mae_ah": _weighted_cell_mae(heldout_contexts, heldout_predictions),
        })
    selected = min(scores, key=lambda row: (row["cell_weighted_mae_ah"], -row["lambda"]))
    return float(selected["lambda"]), scores


def cross_cell_constant_baseline(
    contexts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = _normalize_contexts(contexts)
    per_cell: dict[int, list[np.ndarray]] = {}
    for row in rows:
        per_cell.setdefault(int(row["cell_id"]), []).append(row["errors_ah"])
    scores = np.mean(
        [
            np.mean([np.abs(error) for error in per_cell[cell_id]], axis=0)
            for cell_id in sorted(per_cell)
        ],
        axis=0,
    )
    selected = int(np.argmin(scores))
    return {
        "candidate_index": selected,
        "seven_d_log10": list(CANDIDATE_GRID[selected]),
        "mean_cell_abs_error_ah_by_candidate": scores.tolist(),
    }


@dataclass(frozen=True)
class CCCVInterval7DModel:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercepts_ah: tuple[float, ...]
    slopes_ah: tuple[float, ...]
    regularization: float
    lambda_cv_scores: tuple[Mapping[str, float], ...]
    training_cell_ids: tuple[int, ...]
    training_context_count: int

    @classmethod
    def fit(
        cls,
        contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    ) -> "CCCVInterval7DModel":
        rows = _normalize_contexts(contexts)
        selected, scores = _select_regularization(rows, lambdas)
        center, scale, intercepts, slopes = _fit_coefficients(
            rows, regularization=selected
        )
        return cls(
            center=tuple(float(value) for value in center),
            scale=tuple(float(value) for value in scale),
            intercepts_ah=tuple(float(value) for value in intercepts),
            slopes_ah=tuple(float(value) for value in slopes),
            regularization=selected,
            lambda_cv_scores=tuple(scores),
            training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in rows})),
            training_context_count=len(rows),
        )

    def predict(self, features: Mapping[str, float] | Sequence[float]) -> dict[str, Any]:
        residuals = _predict_residuals(
            features,
            center=np.asarray(self.center),
            scale=np.asarray(self.scale),
            intercepts=np.asarray(self.intercepts_ah),
            slopes=np.asarray(self.slopes_ah),
        )
        selected = int(np.argmin(np.abs(residuals)))
        return {
            "predicted_residuals_ah": residuals.tolist(),
            "selected_candidate_index": selected,
            "seven_d_log10": list(CANDIDATE_GRID[selected]),
            "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model_kind": MODEL_KIND,
            "feature_order": list(FEATURE_NAMES),
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "candidate_axis_order": list(TUNED_AXIS_NAMES),
            "candidate_grid": [list(row) for row in CANDIDATE_GRID],
            "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
            "target": "Q_sim_end - Q_obs_end",
            "target_unit": "Ah",
            "standardization": {
                "fit_scope": "training cells only; equal total weight per cell",
                "center": list(self.center),
                "scale": list(self.scale),
                "zero_variance_rule": "centered to zero with scale 1",
            },
            "shared_slope_ridge": {
                "candidate_intercepts_ah": list(self.intercepts_ah),
                "shared_slopes_ah": list(self.slopes_ah),
                "lambda": self.regularization,
                "lambda_cv_scores": [dict(row) for row in self.lambda_cv_scores],
                "lambda_selection": "cell-group CV; minimum equal-cell MAE; ties choose larger lambda",
            },
            "training_cell_ids": list(self.training_cell_ids),
            "training_context_count": self.training_context_count,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DModel":
        if payload.get("schema_version") != 1 or payload.get("model_kind") != MODEL_KIND:
            raise ValueError("unsupported CCCV interval 7D model schema")
        if tuple(payload.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("CCCV interval model feature order differs from the registered order")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("CCCV interval model 7D parameter order differs from the registered prior")
        if tuple(payload.get("candidate_axis_order", ())) != TUNED_AXIS_NAMES:
            raise ValueError("CCCV interval model candidate axes differ from the registered coarse grid")
        if payload.get("candidate_grid_sha256") != CANDIDATE_GRID_SHA256:
            raise ValueError("CCCV interval model candidate grid hash differs from the registered grid")
        grid = tuple(tuple(float(value) for value in row) for row in payload.get("candidate_grid", ()))
        if grid != CANDIDATE_GRID:
            raise ValueError("CCCV interval model candidate grid differs from the registered grid")
        standardization = payload["standardization"]
        fit = payload["shared_slope_ridge"]
        model = cls(
            center=tuple(float(value) for value in standardization["center"]),
            scale=tuple(float(value) for value in standardization["scale"]),
            intercepts_ah=tuple(float(value) for value in fit["candidate_intercepts_ah"]),
            slopes_ah=tuple(float(value) for value in fit["shared_slopes_ah"]),
            regularization=float(fit["lambda"]),
            lambda_cv_scores=tuple(dict(row) for row in fit["lambda_cv_scores"]),
            training_cell_ids=tuple(int(value) for value in payload["training_cell_ids"]),
            training_context_count=int(payload["training_context_count"]),
        )
        if (
            len(model.center) != FEATURE_COUNT
            or len(model.scale) != FEATURE_COUNT
            or len(model.slopes_ah) != FEATURE_COUNT
            or len(model.intercepts_ah) != len(CANDIDATE_GRID)
            or any(not math.isfinite(value) for value in (*model.center, *model.scale, *model.slopes_ah, *model.intercepts_ah))
            or any(value <= 0.0 for value in model.scale)
        ):
            raise ValueError("CCCV interval model coefficients or scales are invalid")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV interval 7D model JSON must be an object")
        return cls.from_dict(payload)


def evaluate_loo_folds(
    contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
) -> dict[str, Any]:
    """Evaluate cell-group leave-one-out predictions against a constant grid choice."""
    rows = _normalize_contexts(contexts)
    cell_ids = sorted({int(row["cell_id"]) for row in rows})
    if len(cell_ids) < 3:
        raise ValueError("leave-one-cell-out evaluation requires at least three cells")
    folds = []
    selected_abs: list[list[float]] = []
    baseline_abs: list[list[float]] = []
    for heldout_cell in cell_ids:
        training = [row for row in rows if int(row["cell_id"]) != heldout_cell]
        validation = [row for row in rows if int(row["cell_id"]) == heldout_cell]
        model = CCCVInterval7DModel.fit(training, lambdas=lambdas)
        baseline = cross_cell_constant_baseline(training)
        validation_contexts = []
        fold_selected_abs = []
        fold_baseline_abs = []
        for row in validation:
            prediction = model.predict(row["features"])
            chosen = int(prediction["selected_candidate_index"])
            baseline_index = int(baseline["candidate_index"])
            chosen_error = float(row["errors_ah"][chosen])
            baseline_error = float(row["errors_ah"][baseline_index])
            fold_selected_abs.append(abs(chosen_error))
            fold_baseline_abs.append(abs(baseline_error))
            validation_contexts.append({
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "features": row["features"].tolist(),
                "actual_residuals_ah": row["errors_ah"].tolist(),
                "predicted_residuals_ah": prediction["predicted_residuals_ah"],
                "selected_candidate_index": chosen,
                "selected_seven_d_log10": prediction["seven_d_log10"],
                "selected_actual_error_ah": chosen_error,
                "baseline_candidate_index": baseline_index,
                "baseline_seven_d_log10": baseline["seven_d_log10"],
                "baseline_actual_error_ah": baseline_error,
            })
        selected_abs.append(fold_selected_abs)
        baseline_abs.append(fold_baseline_abs)
        folds.append({
            "heldout_cell_id": heldout_cell,
            "selected_lambda": model.regularization,
            "model_mae_ah": float(np.mean(fold_selected_abs)),
            "constant_baseline_mae_ah": float(np.mean(fold_baseline_abs)),
            "contexts": validation_contexts,
        })
    return {
        "folds": folds,
        "cell_weighted_model_mae_ah": float(np.mean([np.mean(values) for values in selected_abs])),
        "cell_weighted_constant_baseline_mae_ah": float(np.mean([np.mean(values) for values in baseline_abs])),
        "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def load_development_experimental_fade_dataset(
    data_dir: str | Path,
    *,
    split_path: str | Path,
    exclude_cell_ids: Sequence[int] = (),
) -> dict[str, Any]:
    """Load strictly causal Stage-1 development fade intervals from observations/ only.

    Reads only ``configs/internal/sbi_0p1c_real_split.json`` (development split)
    and ``data/LG_MJ1/observations/records.csv`` + per-RPT ``report.json``.
    Never accesses ``cleaned/``, DCIR, fresh Q0, validation cells, or test cells.
    """
    obs_dir = Path(data_dir).expanduser().resolve() / "LG_MJ1" / "observations"
    records_path = obs_dir / "records.csv"
    if not records_path.is_file():
        raise FileNotFoundError(f"observations records.csv not found: {records_path}")
    split_payload = json.loads(Path(split_path).expanduser().resolve().read_text(encoding="utf-8"))
    cell_sets = split_payload.get("cell_ids", {})
    dev_cells = sorted(int(v) for v in cell_sets.get("development", []))
    val_cells = set(int(v) for v in cell_sets.get("validation", []))
    test_cells = set(int(v) for v in cell_sets.get("test", []))
    if not dev_cells or (set(dev_cells) & val_cells) or (set(dev_cells) & test_cells):
        raise ValueError("registered split has empty or overlapping development cell ids")
    excluded = {int(v) for v in exclude_cell_ids}
    allowed_cells = [cid for cid in dev_cells if cid not in excluded]
    allowed_set = set(allowed_cells)

    by_cell_rpt: dict[tuple[int, int], dict[str, Any]] = {}
    history_by_cell: dict[int, str] = {}
    with records_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cid = int(row["cell_id"])
            if cid not in allowed_set:
                continue
            rpt = int(row["nominal_checkpoint_cycles"])
            key = (cid, rpt)
            if key in by_cell_rpt:
                raise ValueError(f"duplicate observations record for {key}")
            by_cell_rpt[key] = row
            member = str(row.get("source_member") or "")
            history = Path(member).parts[0] if member else ""
            if len(history) == 5 and all(code in "MDH" for code in history):
                history_by_cell.setdefault(cid, history)

    def read_obs_capacity(cid: int, rpt: int) -> float | None:
        rec = by_cell_rpt.get((cid, rpt))
        if rec is None or str(rec.get("status") or "") != "encoded_not_inferred":
            return None
        rel = str(rec.get("report") or "")
        if not rel:
            return None
        report_path = obs_dir / rel
        if not report_path.is_file():
            return None
        raw = json.loads(report_path.read_text(encoding="utf-8")).get("endpoint_capacity_ah")
        try:
            cap = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(cap) or not (0.0 < cap <= NOMINAL_CAPACITY_AH):
            return None
        return cap

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for cid in allowed_cells:
        history = history_by_cell.get(cid)
        if history is None:
            raise ValueError(f"development cell {cid} lacks a registered 5-stage M/D/H history in observations/records.csv")
        for rpt in (200, 300, 400):
            q_prev = read_obs_capacity(cid, rpt - 100)
            q_start = read_obs_capacity(cid, rpt)
            q_end = read_obs_capacity(cid, rpt + 100)
            if q_prev is None or q_start is None or q_end is None:
                skipped.append({
                    "cell_id": cid,
                    "start_rpt_cycle": rpt,
                    "end_rpt_cycle": rpt + 100,
                    "reason": "missing_or_unencodable_observation_capacity",
                })
                continue
            code = history[rpt // 100]
            if code not in ("M", "D", "H"):
                raise ValueError(f"invalid protocol code {code!r} for cell {cid} @ RPT{rpt}")
            rows.append({
                "cell_id": cid,
                "start_rpt_cycle": rpt,
                "end_rpt_cycle": rpt + 100,
                "protocol_code": code,
                "features_5d": [
                    float(code == "D"),
                    float(code == "H"),
                    float(rpt),
                    q_start / NOMINAL_CAPACITY_AH,
                    (q_prev - q_start) / NOMINAL_CAPACITY_AH,
                ],
                "delta_q_obs_ah": float(q_end - q_start),
            })
    return {
        "rows": rows,
        "cell_ids": sorted({int(r["cell_id"]) for r in rows}),
        "interval_count": len(rows),
        "skipped_intervals": skipped,
        "excluded_cell_ids": sorted(excluded),
        "source": str(records_path),
    }


def _stage1_feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(features, Mapping):
        missing = [name for name in STAGE1_FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(f"Stage-1 features missing required keys: {missing}")
        values = [features[name] for name in STAGE1_FEATURE_NAMES]
    else:
        arr = np.asarray(features, dtype=np.float64).reshape(-1)
        if arr.size not in (STAGE1_FEATURE_COUNT, FEATURE_COUNT):
            raise ValueError(
                f"expected {STAGE1_FEATURE_COUNT} or {FEATURE_COUNT} features for Stage-1, got {arr.size}"
            )
        values = arr[:STAGE1_FEATURE_COUNT]
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (STAGE1_FEATURE_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"expected {STAGE1_FEATURE_COUNT} finite Stage-1 features")
    return result


def _serialize_gbr_l1(estimator: Any) -> dict[str, Any]:
    init_const = float(np.asarray(estimator.init_.constant_, dtype=np.float64).reshape(-1)[0])
    trees: list[dict[str, Any]] = []
    for stage in estimator.estimators_:
        tree = stage[0].tree_
        trees.append({
            "children_left": [int(v) for v in tree.children_left.tolist()],
            "children_right": [int(v) for v in tree.children_right.tolist()],
            "feature": [int(v) for v in tree.feature.tolist()],
            "threshold": [float(v) for v in tree.threshold.tolist()],
            "value": [float(v) for v in tree.value.reshape(-1).tolist()],
        })
    return {
        "estimator_kind": "GradientBoostingRegressor",
        "params": dict(STAGE1_GBR_PARAMS),
        "feature_order": list(STAGE1_FEATURE_NAMES),
        "init_constant_ah": init_const,
        "learning_rate": float(estimator.learning_rate),
        "trees": trees,
    }


def _validate_gbr_l1_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("estimator_kind") != "GradientBoostingRegressor":
        raise ValueError("unsupported Stage-1 estimator_kind")
    if tuple(payload.get("feature_order", ())) != STAGE1_FEATURE_NAMES:
        raise ValueError("Stage-1 GBR feature_order differs from registered order")
    init_c = float(payload["init_constant_ah"])
    lr = float(payload["learning_rate"])
    trees = payload.get("trees")
    if not math.isfinite(init_c) or not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("invalid Stage-1 GBR scalar metadata")
    if not isinstance(trees, list) or not trees:
        raise ValueError("Stage-1 GBR payload must contain at least one tree")
    clean_trees: list[dict[str, Any]] = []
    for tree in trees:
        cl = [int(v) for v in tree["children_left"]]
        cr = [int(v) for v in tree["children_right"]]
        feat = [int(v) for v in tree["feature"]]
        thr = [float(v) for v in tree["threshold"]]
        val = [float(v) for v in tree["value"]]
        n = len(cl)
        if n == 0 or not (len(cr) == len(feat) == len(thr) == len(val) == n):
            raise ValueError("malformed Stage-1 GBR tree array lengths")
        if any(not math.isfinite(v) for v in val):
            raise ValueError("Stage-1 GBR tree contains non-finite leaf values")
        clean_trees.append({
            "children_left": cl,
            "children_right": cr,
            "feature": feat,
            "threshold": thr,
            "value": val,
        })
    return {
        "estimator_kind": "GradientBoostingRegressor",
        "params": dict(payload.get("params", STAGE1_GBR_PARAMS)),
        "feature_order": list(STAGE1_FEATURE_NAMES),
        "init_constant_ah": init_c,
        "learning_rate": lr,
        "trees": clean_trees,
    }


def _predict_gbr_l1_scalar(payload: Mapping[str, Any], x5: np.ndarray) -> float:
    x_f32 = np.asarray(x5, dtype=np.float32)
    total = float(payload["init_constant_ah"])
    lr = float(payload["learning_rate"])
    for tree in payload["trees"]:
        node = 0
        cl = tree["children_left"]
        cr = tree["children_right"]
        feat = tree["feature"]
        thr = tree["threshold"]
        while cl[node] != cr[node]:
            # sklearn DecisionTreeRegressor uses float32 feature comparison <= threshold (float64)
            if float(x_f32[feat[node]]) <= thr[node]:
                node = cl[node]
            else:
                node = cr[node]
        total += lr * float(tree["value"][node])
    return float(total)


def _fit_stage1_gbr_l1(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from sklearn.ensemble import GradientBoostingRegressor

    if not rows:
        raise ValueError("Stage-1 experimental fade fitting requires at least one interval")
    counts: dict[int, int] = {}
    for row in rows:
        cid = int(row["cell_id"])
        counts[cid] = counts.get(cid, 0) + 1
    n_cells = len(counts)
    X = np.vstack([_stage1_feature_vector(row["features_5d"]) for row in rows])
    y = np.asarray([float(row["delta_q_obs_ah"]) for row in rows], dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Stage-1 delta_q_obs_ah contains non-finite values")
    weights = np.asarray(
        [1.0 / (n_cells * counts[int(row["cell_id"])]) for row in rows],
        dtype=np.float64,
    )
    estimator = GradientBoostingRegressor(**STAGE1_GBR_PARAMS)
    estimator.fit(X, y, sample_weight=weights)
    return _serialize_gbr_l1(estimator)


def _stage1_7dc_feature_vector(features: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(features, Mapping):
        if set(features) != set(STAGE1_7DC_FEATURE_NAMES):
            missing = sorted(set(STAGE1_7DC_FEATURE_NAMES) - set(features))
            extra = sorted(set(features) - set(STAGE1_7DC_FEATURE_NAMES))
            raise ValueError(f"7D-C features must match curated23; missing={missing}, extra={extra}")
        values = [features[name] for name in STAGE1_7DC_FEATURE_NAMES]
    else:
        values = features
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (STAGE1_7DC_FEATURE_COUNT,) or not np.isfinite(result).all():
        raise ValueError(f"expected {STAGE1_7DC_FEATURE_COUNT} finite 7D-C Stage-1 features")
    return result


def _normalize_7dc_stage1_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("7D-C Stage-1 fitting requires at least one experimental interval")
    normalized: list[dict[str, Any]] = []
    for row in rows:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("7D-C Stage-1 cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int) or start_rpt not in (200, 300, 400):
            raise ValueError("7D-C Stage-1 start_rpt_cycle must be 200, 300, or 400")
        features = _stage1_7dc_feature_vector(row.get("features_23", row.get("features")))
        target = row.get("target_residual_ah")
        if target is None:
            delta_q = float(row["delta_q_obs_ah"])
            prior_fade = row.get("prior_fade_ah")
            if prior_fade is None:
                prior_fade = float(features[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")]) * NOMINAL_CAPACITY_AH
            target = delta_q + float(prior_fade)
        target = float(target)
        if not math.isfinite(target):
            raise ValueError(f"7D-C Stage-1 target is non-finite for cell {cell_id} @ RPT{start_rpt}")
        normalized.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "target_residual_ah": target,
        })
    return normalized


def _serialize_extra_trees(estimator: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    trees: list[dict[str, Any]] = []
    for fitted_tree in estimator.estimators_:
        tree = fitted_tree.tree_
        trees.append({
            "children_left": [int(value) for value in tree.children_left.tolist()],
            "children_right": [int(value) for value in tree.children_right.tolist()],
            "feature": [int(value) for value in tree.feature.tolist()],
            "threshold": [float(value) for value in tree.threshold.tolist()],
            "value": [float(value) for value in tree.value.reshape(-1).tolist()],
        })
    clean_params = {
        "criterion": str(params["criterion"]),
        "n_estimators": int(params["n_estimators"]),
        "max_depth": None if params["max_depth"] is None else int(params["max_depth"]),
        "min_samples_leaf": int(params["min_samples_leaf"]),
        "max_features": float(params["max_features"]),
        "random_state": int(params["random_state"]),
        "n_jobs": int(params["n_jobs"]),
    }
    return {
        "estimator_kind": "ExtraTreesRegressor",
        "params": clean_params,
        "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
        "trees": trees,
    }


def _validate_extra_trees_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("estimator_kind") != "ExtraTreesRegressor":
        raise ValueError("unsupported 7D-C Stage-1 estimator_kind")
    if tuple(payload.get("feature_order", ())) != STAGE1_7DC_FEATURE_NAMES:
        raise ValueError("7D-C ExtraTrees feature_order differs from curated23")
    params = dict(payload["params"])
    if params.get("criterion") != "absolute_error" or int(params.get("n_estimators", 0)) <= 0:
        raise ValueError("invalid 7D-C ExtraTrees parameters")
    clean_trees: list[dict[str, Any]] = []
    trees = payload.get("trees")
    if not isinstance(trees, list) or len(trees) != int(params["n_estimators"]):
        raise ValueError("7D-C ExtraTrees tree count differs from n_estimators")
    for tree in trees:
        arrays = {
            "children_left": [int(value) for value in tree["children_left"]],
            "children_right": [int(value) for value in tree["children_right"]],
            "feature": [int(value) for value in tree["feature"]],
            "threshold": [float(value) for value in tree["threshold"]],
            "value": [float(value) for value in tree["value"]],
        }
        n = len(arrays["children_left"])
        if n == 0 or any(len(values) != n for values in arrays.values()):
            raise ValueError("malformed 7D-C ExtraTrees tree arrays")
        if any(not math.isfinite(value) for key in ("threshold", "value") for value in arrays[key]):
            raise ValueError("7D-C ExtraTrees tree contains non-finite values")
        if any(value < -2 or value >= STAGE1_7DC_FEATURE_COUNT for value in arrays["feature"]):
            raise ValueError("7D-C ExtraTrees tree feature index is out of range")
        if any(
            child < -1 or child >= n
            for key in ("children_left", "children_right")
            for child in arrays[key]
        ):
            raise ValueError("7D-C ExtraTrees tree child index is out of range")
        clean_trees.append(arrays)
    return {
        "estimator_kind": "ExtraTreesRegressor",
        "params": {
            "criterion": str(params["criterion"]),
            "n_estimators": int(params["n_estimators"]),
            "max_depth": None if params["max_depth"] is None else int(params["max_depth"]),
            "min_samples_leaf": int(params["min_samples_leaf"]),
            "max_features": float(params["max_features"]),
            "random_state": int(params["random_state"]),
            "n_jobs": int(params["n_jobs"]),
        },
        "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
        "trees": clean_trees,
    }


def _predict_extra_trees_scalar(payload: Mapping[str, Any], features: np.ndarray) -> float:
    x = np.asarray(features, dtype=np.float32)
    total = 0.0
    for tree in payload["trees"]:
        node = 0
        children_left = tree["children_left"]
        children_right = tree["children_right"]
        while children_left[node] != children_right[node]:
            feature_index = tree["feature"][node]
            if float(x[feature_index]) <= tree["threshold"][node]:
                node = children_left[node]
            else:
                node = children_right[node]
        total += tree["value"][node]
    return float(total / len(payload["trees"]))


def _cell_weighted_mae_by_cell(
    actual: Sequence[float], predicted: Sequence[float], cell_ids: Sequence[int]
) -> float:
    by_cell: dict[int, list[float]] = {}
    for observed, forecast, cell_id in zip(actual, predicted, cell_ids, strict=True):
        by_cell.setdefault(int(cell_id), []).append(abs(float(forecast) - float(observed)))
    return float(np.mean([np.mean(values) for values in by_cell.values()]))


def _fit_stage1_7dc_extra_trees(
    rows: Sequence[Mapping[str, Any]], *, final_n_estimators: int = 200
) -> tuple[dict[str, Any], dict[str, Any]]:
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import GroupKFold

    normalized = _normalize_7dc_stage1_rows(rows)
    X = np.vstack([row["features"] for row in normalized])
    y = np.asarray([row["target_residual_ah"] for row in normalized], dtype=np.float64)
    cell_ids = np.asarray([int(row["cell_id"]) for row in normalized], dtype=np.int64)
    unique_cells = np.unique(cell_ids)
    if len(unique_cells) < 5:
        raise ValueError("7D-C ExtraTrees parameter selection requires at least five training cells")
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=cell_ids))
    candidate_scores: list[dict[str, Any]] = []
    for params in STAGE1_7DC_EXTRA_TREES_GRID:
        oof = np.full(y.shape, np.nan, dtype=np.float64)
        for train_indices, validation_indices in folds:
            training_cells = cell_ids[train_indices]
            counts = {int(cid): int(np.sum(training_cells == cid)) for cid in np.unique(training_cells)}
            weights = np.asarray(
                [1.0 / (len(counts) * counts[int(cid)]) for cid in training_cells], dtype=np.float64
            )
            estimator = ExtraTreesRegressor(**params)
            estimator.fit(X[train_indices], y[train_indices], sample_weight=weights)
            oof[validation_indices] = estimator.predict(X[validation_indices])
        score = _cell_weighted_mae_by_cell(y, oof, cell_ids)
        candidate_scores.append({"params": dict(params), "cell_weighted_mae_ah": score})
    selected = min(candidate_scores, key=lambda row: row["cell_weighted_mae_ah"])
    final_params = {**selected["params"], "n_estimators": int(final_n_estimators)}
    counts = {int(cid): int(np.sum(cell_ids == cid)) for cid in unique_cells}
    weights = np.asarray(
        [1.0 / (len(counts) * counts[int(cid)]) for cid in cell_ids], dtype=np.float64
    )
    final_estimator = ExtraTreesRegressor(**final_params)
    final_estimator.fit(X, y, sample_weight=weights)
    return _serialize_extra_trees(final_estimator, final_params), {
        "selected_params": final_params,
        "inner_5fold_scores": candidate_scores,
        "inner_cv": "GroupKFold(5), groups=whole cell, score=mean per-cell MAE",
    }


def _normalize_stage2_contexts(contexts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not contexts:
        raise ValueError("at least one Stage-2 context is required")
    n_anchors = len(ANCHOR_D_SEI_LOG10)
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in contexts:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("Stage-2 context cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int):
            raise ValueError("Stage-2 context start_rpt_cycle must be an integer")
        key = (cell_id, start_rpt)
        if key in seen:
            raise ValueError(f"duplicate Stage-2 context {key}")
        seen.add(key)
        features = _feature_vector(row.get("features", row.get("start_features")))
        delta_q_sim = np.asarray(row.get("delta_q_sim_ah"), dtype=np.float64)
        if delta_q_sim.shape != (n_anchors,) or not np.isfinite(delta_q_sim).all():
            raise ValueError(
                f"Stage-2 context {key} must have {n_anchors} finite anchor delta_q_sim_ah values"
            )
        entry: dict[str, Any] = {
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "delta_q_sim_ah": delta_q_sim,
        }
        if row.get("m1_e0_ah") is not None:
            e0_val = float(row["m1_e0_ah"])
            if not math.isfinite(e0_val):
                raise ValueError(f"Stage-2 context {key} has non-finite m1_e0_ah")
            entry["m1_e0_ah"] = e0_val
        if row.get("delta_q_obs_ah") is not None:
            obs_val = float(row["delta_q_obs_ah"])
            if not math.isfinite(obs_val):
                raise ValueError(f"Stage-2 context {key} has non-finite delta_q_obs_ah")
            entry["delta_q_obs_ah"] = obs_val
        normalized.append(entry)
    return normalized


def _fit_stage2_coefficients(
    contexts: Sequence[Mapping[str, Any]],
    *,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    n_contexts = len(contexts)
    n_anchors = len(anchor_us)
    n_params = 2 + FEATURE_COUNT  # [a, b, w_0..w_6]
    design = np.zeros((n_contexts * n_anchors, n_params), dtype=np.float64)
    targets = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    base_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    for ctx_idx, row in enumerate(contexts):
        for anc_idx, u_val in enumerate(anchor_us):
            k = ctx_idx * n_anchors + anc_idx
            design[k, 0] = 1.0
            design[k, 1] = u_val
            design[k, 2:] = standardized[ctx_idx]
            targets[k] = float(row["delta_q_sim_ah"][anc_idx])
            sample_weights[k] = base_weights[ctx_idx] / n_anchors
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[2:, 2:] += float(regularization) * np.eye(FEATURE_COUNT)
    coeff = np.linalg.solve(gram, rhs)
    return center, scale, float(coeff[0]), float(coeff[1]), coeff[2:]


def _predict_stage2_delta_q_sim(
    features: Mapping[str, float] | Sequence[float],
    *,
    u: float | np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    intercept_a: float,
    slope_b: float,
    weights_w: np.ndarray,
) -> np.ndarray | float:
    x = _feature_vector(features)
    z = (x - center) / scale
    base = float(intercept_a + weights_w @ z)
    if isinstance(u, np.ndarray):
        return base + float(slope_b) * u
    return float(base + float(slope_b) * float(u))


def _weighted_stage2_sim_mae(
    contexts: Sequence[Mapping[str, Any]],
    predictions: Sequence[np.ndarray],
) -> float:
    by_cell: dict[int, list[float]] = {}
    for row, pred in zip(contexts, predictions, strict=True):
        by_cell.setdefault(int(row["cell_id"]), []).append(
            float(np.mean(np.abs(pred - row["delta_q_sim_ah"])))
        )
    return float(np.mean([np.mean(values) for values in by_cell.values()]))


def _select_stage2_regularization(
    contexts: Sequence[Mapping[str, Any]],
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("Stage-2 nested cell-group CV requires at least two cells")
    values = sorted({float(v) for v in lambdas})
    if not values or any(not math.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError("Stage-2 ridge lambdas must be finite and positive")
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    scores: list[dict[str, float]] = []
    for reg in values:
        heldout_preds: list[np.ndarray] = []
        heldout_ctxs: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [r for r in contexts if int(r["cell_id"]) != heldout_cell]
            validation = [r for r in contexts if int(r["cell_id"]) == heldout_cell]
            center, scale, a, b, w = _fit_stage2_coefficients(training, regularization=reg)
            for row in validation:
                heldout_ctxs.append(row)
                pred = _predict_stage2_delta_q_sim(
                    row["features"],
                    u=anchor_us,
                    center=center,
                    scale=scale,
                    intercept_a=a,
                    slope_b=b,
                    weights_w=w,
                )
                heldout_preds.append(np.asarray(pred, dtype=np.float64))
        scores.append({
            "lambda": reg,
            "cell_weighted_sim_mae_ah": _weighted_stage2_sim_mae(heldout_ctxs, heldout_preds),
        })
    selected = min(scores, key=lambda item: (item["cell_weighted_sim_mae_ah"], -item["lambda"]))
    return float(selected["lambda"]), scores


def _fit_stage2_quad_coefficients(
    contexts: Sequence[Mapping[str, Any]], *, regularization: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    n_contexts = len(contexts)
    n_anchors = len(anchor_us)
    # [intercept, z_0..z_6, u, u*is_D, u*is_H, u*z_sei, u^2]
    n_params = 13
    design = np.zeros((n_contexts * n_anchors, n_params), dtype=np.float64)
    targets = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    context_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    for context_index, row in enumerate(contexts):
        is_protocol_d = float(row["features"][0])
        is_protocol_h = float(row["features"][1])
        z = standardized[context_index]
        for anchor_index, u_value in enumerate(anchor_us):
            index = context_index * n_anchors + anchor_index
            design[index, 0] = 1.0
            design[index, 1:8] = z
            design[index, 8] = u_value
            design[index, 9] = u_value * is_protocol_d
            design[index, 10] = u_value * is_protocol_h
            design[index, 11] = u_value * z[5]
            design[index, 12] = u_value * u_value
            targets[index] = float(row["delta_q_sim_ah"][anchor_index])
            sample_weights[index] = context_weights[context_index] / n_anchors
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[1:, 1:] += float(regularization) * np.eye(n_params - 1)
    coefficients = np.linalg.solve(gram, rhs)
    return center, scale, coefficients


def _predict_stage2_quad_delta_q_sim(
    features: Mapping[str, float] | Sequence[float],
    *,
    u: float | np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray | float:
    x = _feature_vector(features)
    z = (x - center) / scale
    base = float(coefficients[0] + coefficients[1:8] @ z)
    slope = float(
        coefficients[8]
        + coefficients[9] * x[0]
        + coefficients[10] * x[1]
        + coefficients[11] * z[5]
    )
    quadratic = float(coefficients[12])
    if isinstance(u, np.ndarray):
        return base + slope * u + quadratic * u**2
    value = float(u)
    return float(base + slope * value + quadratic * value**2)


def _select_stage2_quad_regularization(
    contexts: Sequence[Mapping[str, Any]], lambdas: Sequence[float] = DEFAULT_LAMBDAS
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("7D-C Stage-2 cell-group CV requires at least two cells")
    values = sorted({float(value) for value in lambdas})
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("7D-C Stage-2 ridge lambdas must be finite and positive")
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    scores: list[dict[str, float]] = []
    for regularization in values:
        predictions: list[np.ndarray] = []
        heldout_contexts: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [row for row in contexts if int(row["cell_id"]) != heldout_cell]
            validation = [row for row in contexts if int(row["cell_id"]) == heldout_cell]
            center, scale, coefficients = _fit_stage2_quad_coefficients(
                training, regularization=regularization
            )
            for row in validation:
                heldout_contexts.append(row)
                prediction = _predict_stage2_quad_delta_q_sim(
                    row["features"],
                    u=anchor_us,
                    center=center,
                    scale=scale,
                    coefficients=coefficients,
                )
                predictions.append(np.asarray(prediction, dtype=np.float64))
        scores.append({
            "lambda": regularization,
            "cell_weighted_sim_mae_ah": _weighted_stage2_sim_mae(heldout_contexts, predictions),
        })
    selected = min(scores, key=lambda row: (row["cell_weighted_sim_mae_ah"], -row["lambda"]))
    return float(selected["lambda"]), scores


def _normalize_stage2_contexts_7dd(
    contexts: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not contexts:
        raise ValueError("7D-D Stage-2 requires at least one context")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in contexts:
        cell_id = row.get("cell_id")
        start_rpt = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("7D-D Stage-2 cell_id must be a positive integer")
        if isinstance(start_rpt, bool) or not isinstance(start_rpt, int):
            raise ValueError("7D-D Stage-2 start_rpt_cycle must be an integer")
        key = (cell_id, start_rpt)
        if key in seen:
            raise ValueError(f"duplicate 7D-D Stage-2 context {key}")
        seen.add(key)
        features = _feature_vector(row.get("features", row.get("start_features")))
        delta_q_sim = np.asarray(row.get("delta_q_sim_ah"), dtype=np.float64)
        if delta_q_sim.shape != (len(EXTENDED_ANCHOR_D_SEI_LOG10),) or not np.isfinite(delta_q_sim).all():
            raise ValueError(
                f"7D-D context {key} must have {len(EXTENDED_ANCHOR_D_SEI_LOG10)} finite anchor outcomes"
            )
        entry: dict[str, Any] = {
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "features": features,
            "delta_q_sim_ah": delta_q_sim,
        }
        for name in ("m1_e0_ah", "delta_q_obs_ah"):
            if row.get(name) is not None:
                value = float(row[name])
                if not math.isfinite(value):
                    raise ValueError(f"7D-D context {key} has non-finite {name}")
                entry[name] = value
        if row.get("roster_groups") is not None:
            entry["roster_groups"] = list(row["roster_groups"])
        normalized.append(entry)
    return normalized


def _fit_stage2_cubic_coefficients(
    contexts: Sequence[Mapping[str, Any]], *, regularization: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center, scale, standardized = _standardize(contexts)
    anchor_us = np.asarray(
        [extended_dsei_log10_to_u(value) for value in EXTENDED_ANCHOR_D_SEI_LOG10],
        dtype=np.float64,
    )
    n_contexts = len(contexts)
    n_anchors = len(anchor_us)
    design = np.zeros((n_contexts * n_anchors, 17), dtype=np.float64)
    targets = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    context_weights = _cell_weights(contexts)
    sample_weights = np.zeros(n_contexts * n_anchors, dtype=np.float64)
    for context_index, row in enumerate(contexts):
        features = row["features"]
        z = standardized[context_index]
        is_d, is_h = float(features[0]), float(features[1])
        for anchor_index, u_value in enumerate(anchor_us):
            index = context_index * n_anchors + anchor_index
            u2 = u_value * u_value
            design[index] = (
                1.0,
                *z,
                u_value,
                u_value * is_d,
                u_value * is_h,
                u_value * z[5],
                u2,
                u2 * is_d,
                u2 * is_h,
                u2 * z[5],
                u2 * u_value,
            )
            targets[index] = float(row["delta_q_sim_ah"][anchor_index])
            sample_weights[index] = context_weights[context_index] / n_anchors
    weighted = design * sample_weights[:, None]
    gram = design.T @ weighted
    rhs = design.T @ (sample_weights * targets)
    gram[1:, 1:] += float(regularization) * np.eye(16)
    coefficients = np.linalg.solve(gram, rhs)
    return center, scale, coefficients


def _predict_stage2_cubic_delta_q_sim(
    features: Mapping[str, float] | Sequence[float],
    *,
    u: float | np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray | float:
    x = _feature_vector(features)
    z = (x - center) / scale
    base = float(coefficients[0] + coefficients[1:8] @ z)
    linear = float(coefficients[8] + coefficients[9] * x[0] + coefficients[10] * x[1] + coefficients[11] * z[5])
    quadratic = float(coefficients[12] + coefficients[13] * x[0] + coefficients[14] * x[1] + coefficients[15] * z[5])
    cubic = float(coefficients[16])
    value = np.asarray(u, dtype=np.float64)
    prediction = base + linear * value + quadratic * value**2 + cubic * value**3
    if isinstance(u, np.ndarray):
        return prediction
    return float(prediction)


def _select_stage2_cubic_regularization(
    contexts: Sequence[Mapping[str, Any]],
    lambdas: Sequence[float] = STAGE2_7DD_LAMBDAS,
) -> tuple[float, list[dict[str, float]]]:
    cell_ids = sorted({int(row["cell_id"]) for row in contexts})
    if len(cell_ids) < 2:
        raise ValueError("7D-D Stage-2 cell-group LOO requires at least two cells")
    values = sorted({float(value) for value in lambdas})
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("7D-D Stage-2 ridge lambdas must be finite and positive")
    anchor_us = np.asarray(
        [extended_dsei_log10_to_u(value) for value in EXTENDED_ANCHOR_D_SEI_LOG10],
        dtype=np.float64,
    )
    scores: list[dict[str, float]] = []
    for regularization in values:
        predictions: list[np.ndarray] = []
        validation_contexts: list[Mapping[str, Any]] = []
        for heldout_cell in cell_ids:
            training = [row for row in contexts if int(row["cell_id"]) != heldout_cell]
            validation = [row for row in contexts if int(row["cell_id"]) == heldout_cell]
            center, scale, coefficients = _fit_stage2_cubic_coefficients(
                training, regularization=regularization
            )
            for row in validation:
                validation_contexts.append(row)
                predictions.append(np.asarray(
                    _predict_stage2_cubic_delta_q_sim(
                        row["features"], u=anchor_us, center=center, scale=scale,
                        coefficients=coefficients,
                    ),
                    dtype=np.float64,
                ))
        scores.append({
            "lambda": regularization,
            "cell_weighted_sim_mae_ah": _weighted_stage2_sim_mae(
                validation_contexts, predictions
            ),
        })
    selected = min(scores, key=lambda row: (row["cell_weighted_sim_mae_ah"], -row["lambda"]))
    return float(selected["lambda"]), scores


@dataclass(frozen=True)
class CCCVInterval7DBModel:
    """Two-stage physics-decoupled continuous D_sei inversion model (7D-B)."""

    stage1_gbr: Mapping[str, Any]
    stage1_training_cell_ids: tuple[int, ...]
    stage1_training_interval_count: int
    stage1_skipped_intervals: tuple[Mapping[str, Any], ...]
    stage2_center: tuple[float, ...]
    stage2_scale: tuple[float, ...]
    stage2_intercept_a_ah: float
    stage2_slope_b_ah: float
    stage2_weights_w_ah: tuple[float, ...]
    stage2_regularization: float
    stage2_lambda_cv_scores: tuple[Mapping[str, float], ...]
    stage2_training_cell_ids: tuple[int, ...]
    stage2_training_context_count: int

    @classmethod
    def fit(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DBModel":
        s1_payload = _fit_stage1_gbr_l1(stage1_rows)
        s2_rows = _normalize_stage2_contexts(stage2_contexts)
        selected_lambda, cv_scores = _select_stage2_regularization(s2_rows, lambdas)
        center, scale, a, b, w = _fit_stage2_coefficients(s2_rows, regularization=selected_lambda)
        if not math.isfinite(b) or b >= 0.0:
            raise ValueError(
                f"Stage-2 D_sei response slope b must be strictly negative, got {b!r}"
            )
        return cls(
            stage1_gbr=s1_payload,
            stage1_training_cell_ids=tuple(sorted({int(r["cell_id"]) for r in stage1_rows})),
            stage1_training_interval_count=len(stage1_rows),
            stage1_skipped_intervals=tuple(dict(item) for item in stage1_skipped_intervals),
            stage2_center=tuple(float(v) for v in center),
            stage2_scale=tuple(float(v) for v in scale),
            stage2_intercept_a_ah=float(a),
            stage2_slope_b_ah=float(b),
            stage2_weights_w_ah=tuple(float(v) for v in w),
            stage2_regularization=float(selected_lambda),
            stage2_lambda_cv_scores=tuple(cv_scores),
            stage2_training_cell_ids=tuple(sorted({int(r["cell_id"]) for r in s2_rows})),
            stage2_training_context_count=len(s2_rows),
        )

    def predict_stage1_delta_q_obs_ah(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> float:
        x5 = _stage1_feature_vector(features)
        return _predict_gbr_l1_scalar(self.stage1_gbr, x5)

    def predict_stage2_delta_q_sim_ah(
        self, features: Mapping[str, float] | Sequence[float], *, u: float | np.ndarray
    ) -> float | np.ndarray:
        return _predict_stage2_delta_q_sim(
            features,
            u=u,
            center=np.asarray(self.stage2_center, dtype=np.float64),
            scale=np.asarray(self.stage2_scale, dtype=np.float64),
            intercept_a=self.stage2_intercept_a_ah,
            slope_b=self.stage2_slope_b_ah,
            weights_w=np.asarray(self.stage2_weights_w_ah, dtype=np.float64),
        )

    def predict(
        self,
        features: Mapping[str, float] | Sequence[float],
        *,
        m1_e0_ah: float,
    ) -> dict[str, Any]:
        e0 = float(m1_e0_ah)
        if not math.isfinite(e0):
            raise ValueError("m1_e0_ah must be finite")
        if not math.isfinite(self.stage2_slope_b_ah) or self.stage2_slope_b_ah >= 0.0:
            raise ValueError("Stage-2 slope b must be strictly negative")
        x7 = _feature_vector(features)
        delta_q_obs_hat_ah = self.predict_stage1_delta_q_obs_ah(x7[:STAGE1_FEATURE_COUNT])
        target_delta_q_sim_ah = float(delta_q_obs_hat_ah - e0)
        baseline_u0_ah = float(self.predict_stage2_delta_q_sim_ah(x7, u=0.0))
        u_raw = float((target_delta_q_sim_ah - baseline_u0_ah) / self.stage2_slope_b_ah)
        if u_raw < 0.0:
            u_clamped = 0.0
            saturated = True
            saturation_side = "lower"
        elif u_raw > 1.0:
            u_clamped = 1.0
            saturated = True
            saturation_side = "upper"
        else:
            u_clamped = u_raw
            saturated = False
            saturation_side = "none"
        d_sei_log10 = u_to_dsei_log10(u_clamped)
        seven_d_log10 = [float(d_sei_log10), *(float(v) for v in BASE_SEVEN_D_LOG10[1:])]
        decode_li2025_7d(seven_d_log10)
        predicted_delta_q_sim_ah = float(self.predict_stage2_delta_q_sim_ah(x7, u=u_clamped))
        return {
            "model_kind": MODEL_KIND_7DB,
            "seven_d_log10": seven_d_log10,
            "d_sei_log10": float(d_sei_log10),
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "predicted_delta_q_obs_ah": float(delta_q_obs_hat_ah),
            "m1_e0_ah": float(e0),
            "target_delta_q_sim_ah": float(target_delta_q_sim_ah),
            "predicted_delta_q_sim_ah": float(predicted_delta_q_sim_ah),
            "stage2_baseline_u0_ah": float(baseline_u0_ah),
            "stage2_slope_b_ah": float(self.stage2_slope_b_ah),
            "u_raw": float(u_raw),
            "u_clamped": float(u_clamped),
            "saturated": bool(saturated),
            "saturation_side": saturation_side,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "model_kind": MODEL_KIND_7DB,
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "base_seven_d_log10": [float(v) for v in BASE_SEVEN_D_LOG10],
            "anchor_d_sei_log10": [float(v) for v in ANCHOR_D_SEI_LOG10],
            "anchor_grid": [list(row) for row in ANCHOR_GRID_7DB],
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "sqrt_d_sei_bounds": {
                "min": float(SQRT_D_SEI_MIN),
                "max": float(SQRT_D_SEI_MAX),
            },
            "stage1": {
                "target": "Q_obs(r+100) - Q_obs(r)",
                "target_unit": "Ah",
                "feature_order": list(STAGE1_FEATURE_NAMES),
                "source_policy": "observations_only_no_cleaned_no_dcir_no_fresh_q0",
                "weighting": "equal total weight per development cell",
                "training_cell_ids": list(self.stage1_training_cell_ids),
                "training_cell_count": len(self.stage1_training_cell_ids),
                "training_interval_count": self.stage1_training_interval_count,
                "skipped_intervals": [dict(item) for item in self.stage1_skipped_intervals],
                "gbr_l1": dict(self.stage1_gbr),
            },
            "stage2": {
                "target": "Q_sim(end) - Q_sim_M1(start)",
                "target_unit": "Ah",
                "feature_order": list(FEATURE_NAMES),
                "standardization": {
                    "fit_scope": "training cells only; equal total weight per cell",
                    "center": list(self.stage2_center),
                    "scale": list(self.stage2_scale),
                    "zero_variance_rule": "centered to zero with scale 1",
                },
                "intercept_a_ah": float(self.stage2_intercept_a_ah),
                "slope_b_ah": float(self.stage2_slope_b_ah),
                "weights_w_ah": list(self.stage2_weights_w_ah),
                "lambda": float(self.stage2_regularization),
                "lambda_cv_scores": [dict(row) for row in self.stage2_lambda_cv_scores],
                "lambda_selection": "nested cell-group LOO; minimum cell-weighted sim MAE; ties choose larger lambda",
                "training_cell_ids": list(self.stage2_training_cell_ids),
                "training_cell_count": len(self.stage2_training_cell_ids),
                "training_context_count": self.stage2_training_context_count,
                "anchor_count_per_context": len(ANCHOR_D_SEI_LOG10),
            },
            "training_cell_ids": list(self.stage2_training_cell_ids),
            "training_context_count": self.stage2_training_context_count,
            "inversion_rule": "solve a + b*u + w^T*z = delta_q_obs_hat - m1_e0_ah; clamp u to [0, 1] and record saturation",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DBModel":
        if payload.get("schema_version") != 2 or payload.get("model_kind") != MODEL_KIND_7DB:
            raise ValueError("unsupported CCCV 7D-B model schema")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("7D-B model parameter order differs from registered prior")
        if payload.get("anchor_grid_sha256") != ANCHOR_GRID_7DB_SHA256:
            raise ValueError("7D-B model anchor grid hash differs from registered 4-anchor grid")
        grid = tuple(tuple(float(v) for v in row) for row in payload.get("anchor_grid", ()))
        if grid != ANCHOR_GRID_7DB:
            raise ValueError("7D-B model anchor grid differs from registered 4-anchor grid")
        s1 = payload["stage1"]
        if tuple(s1.get("feature_order", ())) != STAGE1_FEATURE_NAMES:
            raise ValueError("7D-B Stage-1 feature order differs from registered order")
        gbr = _validate_gbr_l1_payload(s1["gbr_l1"])
        s2 = payload["stage2"]
        if tuple(s2.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("7D-B Stage-2 feature order differs from registered order")
        std = s2["standardization"]
        slope_b = float(s2["slope_b_ah"])
        if not math.isfinite(slope_b) or slope_b >= 0.0:
            raise ValueError("7D-B Stage-2 slope b must be finite and strictly negative")
        model = cls(
            stage1_gbr=gbr,
            stage1_training_cell_ids=tuple(int(v) for v in s1["training_cell_ids"]),
            stage1_training_interval_count=int(s1["training_interval_count"]),
            stage1_skipped_intervals=tuple(dict(item) for item in s1.get("skipped_intervals", ())),
            stage2_center=tuple(float(v) for v in std["center"]),
            stage2_scale=tuple(float(v) for v in std["scale"]),
            stage2_intercept_a_ah=float(s2["intercept_a_ah"]),
            stage2_slope_b_ah=slope_b,
            stage2_weights_w_ah=tuple(float(v) for v in s2["weights_w_ah"]),
            stage2_regularization=float(s2["lambda"]),
            stage2_lambda_cv_scores=tuple(dict(row) for row in s2["lambda_cv_scores"]),
            stage2_training_cell_ids=tuple(int(v) for v in s2["training_cell_ids"]),
            stage2_training_context_count=int(s2["training_context_count"]),
        )
        if (
            len(model.stage2_center) != FEATURE_COUNT
            or len(model.stage2_scale) != FEATURE_COUNT
            or len(model.stage2_weights_w_ah) != FEATURE_COUNT
            or any(
                not math.isfinite(v)
                for v in (
                    *model.stage2_center,
                    *model.stage2_scale,
                    *model.stage2_weights_w_ah,
                    model.stage2_intercept_a_ah,
                    model.stage2_slope_b_ah,
                )
            )
            or any(v <= 0.0 for v in model.stage2_scale)
        ):
            raise ValueError("7D-B Stage-2 coefficients or scales are invalid")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DBModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV 7D-B model JSON must be an object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class CCCVInterval7DCModel:
    """Curated23 residual Stage-1 plus quadratic-in-u Stage-2 CCCV model."""

    stage1_extra_trees: Mapping[str, Any]
    stage1_training_cell_ids: tuple[int, ...]
    stage1_training_interval_count: int
    stage1_skipped_intervals: tuple[Mapping[str, Any], ...]
    stage1_selected_params: Mapping[str, Any]
    stage1_inner_5fold_scores: tuple[Mapping[str, Any], ...]
    stage2_center: tuple[float, ...]
    stage2_scale: tuple[float, ...]
    stage2_coefficients_ah: tuple[float, ...]
    stage2_regularization: float
    stage2_lambda_cv_scores: tuple[Mapping[str, float], ...]
    stage2_training_cell_ids: tuple[int, ...]
    stage2_training_context_count: int

    @classmethod
    def fit(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DCModel":
        normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
        stage1_payload, selection = _fit_stage1_7dc_extra_trees(normalized_stage1)
        return cls._fit_with_stage1_payload(
            normalized_stage1,
            stage1_payload,
            selection,
            stage2_contexts,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )

    @classmethod
    def _fit_with_stage1_payload(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage1_payload: Mapping[str, Any],
        stage1_selection: Mapping[str, Any],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = DEFAULT_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DCModel":
        normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
        s2_rows = _normalize_stage2_contexts(stage2_contexts)
        selected_lambda, cv_scores = _select_stage2_quad_regularization(s2_rows, lambdas)
        center, scale, coefficients = _fit_stage2_quad_coefficients(
            s2_rows, regularization=selected_lambda
        )
        return cls(
            stage1_extra_trees=_validate_extra_trees_payload(stage1_payload),
            stage1_training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in normalized_stage1})),
            stage1_training_interval_count=len(normalized_stage1),
            stage1_skipped_intervals=tuple(dict(item) for item in stage1_skipped_intervals),
            stage1_selected_params=dict(stage1_selection["selected_params"]),
            stage1_inner_5fold_scores=tuple(dict(row) for row in stage1_selection["inner_5fold_scores"]),
            stage2_center=tuple(float(value) for value in center),
            stage2_scale=tuple(float(value) for value in scale),
            stage2_coefficients_ah=tuple(float(value) for value in coefficients),
            stage2_regularization=float(selected_lambda),
            stage2_lambda_cv_scores=tuple(dict(row) for row in cv_scores),
            stage2_training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in s2_rows})),
            stage2_training_context_count=len(s2_rows),
        )

    def predict_stage1_residual_ah(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> float:
        x = _stage1_7dc_feature_vector(features)
        return _predict_extra_trees_scalar(self.stage1_extra_trees, x)

    def predict_stage2_delta_q_sim_ah(
        self,
        features: Mapping[str, float] | Sequence[float],
        *,
        u: float | np.ndarray,
    ) -> float | np.ndarray:
        return _predict_stage2_quad_delta_q_sim(
            features,
            u=u,
            center=np.asarray(self.stage2_center, dtype=np.float64),
            scale=np.asarray(self.stage2_scale, dtype=np.float64),
            coefficients=np.asarray(self.stage2_coefficients_ah, dtype=np.float64),
        )

    def _stage2_curve_parameters(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> tuple[float, float, float]:
        x = _feature_vector(features)
        center = np.asarray(self.stage2_center, dtype=np.float64)
        scale = np.asarray(self.stage2_scale, dtype=np.float64)
        coefficients = np.asarray(self.stage2_coefficients_ah, dtype=np.float64)
        z = (x - center) / scale
        base = float(coefficients[0] + coefficients[1:8] @ z)
        slope = float(
            coefficients[8]
            + coefficients[9] * x[0]
            + coefficients[10] * x[1]
            + coefficients[11] * z[5]
        )
        return base, slope, float(coefficients[12])

    @staticmethod
    def _invert_strictly_decreasing_quad(
        target: float, *, base: float, slope: float, quadratic: float
    ) -> tuple[float, float, bool, str, float, float]:
        value0 = float(base)
        value1 = float(base + slope + quadratic)
        derivative0 = float(slope)
        derivative1 = float(slope + 2.0 * quadratic)
        if not derivative0 < 0.0 or not derivative1 < 0.0:
            raise ValueError(
                "Stage-2 quadratic must be strictly decreasing on [0, 1]; "
                f"endpoint slopes are {derivative0!r}, {derivative1!r}"
            )
        if target > value0:
            raw = float((target - value0) / derivative0)
        elif target < value1:
            raw = float(1.0 + (target - value1) / derivative1)
        elif target == value0:
            raw = 0.0
        elif target == value1:
            raw = 1.0
        else:
            low, high = 0.0, 1.0
            for _ in range(80):
                mid = 0.5 * (low + high)
                predicted = base + slope * mid + quadratic * mid * mid
                if predicted > target:
                    low = mid
                else:
                    high = mid
            raw = 0.5 * (low + high)
        clamped = min(max(raw, 0.0), 1.0)
        saturated = raw < 0.0 or raw > 1.0
        side = "lower" if raw < 0.0 else "upper" if raw > 1.0 else "none"
        return raw, clamped, saturated, side, derivative0, derivative1

    def predict(
        self,
        stage1_features: Mapping[str, float] | Sequence[float],
        *,
        stage2_features: Mapping[str, float] | Sequence[float],
        m1_e0_ah: float,
    ) -> dict[str, Any]:
        e0 = float(m1_e0_ah)
        if not math.isfinite(e0):
            raise ValueError("m1_e0_ah must be finite")
        x23 = _stage1_7dc_feature_vector(stage1_features)
        x7 = _feature_vector(stage2_features)
        predicted_residual = self.predict_stage1_residual_ah(x23)
        prior_fade_ah = float(
            x23[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
        )
        delta_q_obs_hat = float(predicted_residual - prior_fade_ah)
        target_delta_q_sim = float(delta_q_obs_hat - e0)
        base, slope, quadratic = self._stage2_curve_parameters(x7)
        raw, clamped, saturated, side, derivative0, derivative1 = self._invert_strictly_decreasing_quad(
            target_delta_q_sim, base=base, slope=slope, quadratic=quadratic
        )
        d_sei_log10 = u_to_dsei_log10(clamped)
        seven_d_log10 = [float(d_sei_log10), *(float(value) for value in BASE_SEVEN_D_LOG10[1:])]
        decode_li2025_7d(seven_d_log10)
        predicted_delta_q_sim = float(self.predict_stage2_delta_q_sim_ah(x7, u=clamped))
        return {
            "model_kind": MODEL_KIND_7DC,
            "seven_d_log10": seven_d_log10,
            "d_sei_log10": float(d_sei_log10),
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "stage1_predicted_residual_ah": float(predicted_residual),
            "prior_fade_ah": prior_fade_ah,
            "predicted_delta_q_obs_ah": delta_q_obs_hat,
            "m1_e0_ah": e0,
            "target_delta_q_sim_ah": target_delta_q_sim,
            "predicted_delta_q_sim_ah": predicted_delta_q_sim,
            "stage2_baseline_u0_ah": float(base),
            "stage2_linear_slope_ah": float(slope),
            "stage2_quadratic_ah": float(quadratic),
            "stage2_derivative_u0_ah": derivative0,
            "stage2_derivative_u1_ah": derivative1,
            "u_raw": float(raw),
            "u_clamped": float(clamped),
            "saturated": bool(saturated),
            "saturation_side": side,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 3,
            "model_kind": MODEL_KIND_7DC,
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "base_seven_d_log10": [float(value) for value in BASE_SEVEN_D_LOG10],
            "anchor_d_sei_log10": [float(value) for value in ANCHOR_D_SEI_LOG10],
            "anchor_grid": [list(row) for row in ANCHOR_GRID_7DB],
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "stage1": {
                "target": "delta_q_obs_ah + prior_fade_ah",
                "inverse_target": "predicted_residual_ah - prior_fade_ah",
                "target_unit": "Ah",
                "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
                "source_policy": "causal_observations_and_retention_prefix_only_no_cleaned_no_relaxation",
                "weighting": "equal total weight per development cell",
                "training_cell_ids": list(self.stage1_training_cell_ids),
                "training_cell_count": len(self.stage1_training_cell_ids),
                "training_interval_count": self.stage1_training_interval_count,
                "skipped_intervals": [dict(row) for row in self.stage1_skipped_intervals],
                "extra_trees": dict(self.stage1_extra_trees),
                "selected_params": dict(self.stage1_selected_params),
                "inner_5fold_scores": [dict(row) for row in self.stage1_inner_5fold_scores],
                "inner_cv": "GroupKFold(5), groups=whole cell, score=mean per-cell MAE",
            },
            "stage2": {
                "target": "Q_sim(end) - Q_sim_M1(start)",
                "target_unit": "Ah",
                "feature_order": list(FEATURE_NAMES),
                "formula": "a + w^T*z + (b0 + b_D*is_D + b_H*is_H + b_sei*z_sei)*u + c*u^2",
                "coefficient_order": [
                    "intercept_a", *(f"w_{name}" for name in FEATURE_NAMES),
                    "b0", "b_D", "b_H", "b_sei", "c",
                ],
                "standardization": {
                    "fit_scope": "training cells only; equal total weight per cell",
                    "center": list(self.stage2_center),
                    "scale": list(self.stage2_scale),
                    "zero_variance_rule": "centered to zero with scale 1",
                },
                "coefficients_ah": list(self.stage2_coefficients_ah),
                "lambda": float(self.stage2_regularization),
                "lambda_cv_scores": [dict(row) for row in self.stage2_lambda_cv_scores],
                "lambda_selection": "nested cell-group LOO; minimum cell-weighted sim MAE; ties choose larger lambda",
                "training_cell_ids": list(self.stage2_training_cell_ids),
                "training_cell_count": len(self.stage2_training_cell_ids),
                "training_context_count": self.stage2_training_context_count,
                "anchor_count_per_context": len(ANCHOR_D_SEI_LOG10),
            },
            "training_cell_ids": list(self.stage2_training_cell_ids),
            "training_context_count": self.stage2_training_context_count,
            "inversion_rule": "strictly decreasing quadratic on u in [0,1]; bisection for interior target, tangent extrapolation and explicit saturation outside",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DCModel":
        if payload.get("schema_version") != 3 or payload.get("model_kind") != MODEL_KIND_7DC:
            raise ValueError("unsupported CCCV 7D-C model schema")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("7D-C model parameter order differs from registered prior")
        if payload.get("anchor_grid_sha256") != ANCHOR_GRID_7DB_SHA256:
            raise ValueError("7D-C model anchor grid hash differs from registered 4-anchor grid")
        if tuple(tuple(float(value) for value in row) for row in payload.get("anchor_grid", ())) != ANCHOR_GRID_7DB:
            raise ValueError("7D-C model anchor grid differs from registered 4-anchor grid")
        stage1 = payload["stage1"]
        if tuple(stage1.get("feature_order", ())) != STAGE1_7DC_FEATURE_NAMES:
            raise ValueError("7D-C Stage-1 feature order differs from curated23")
        extra_trees = _validate_extra_trees_payload(stage1["extra_trees"])
        stage2 = payload["stage2"]
        if tuple(stage2.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("7D-C Stage-2 feature order differs from registered 7D order")
        expected_coefficient_order = (
            "intercept_a",
            *(f"w_{name}" for name in FEATURE_NAMES),
            "b0",
            "b_D",
            "b_H",
            "b_sei",
            "c",
        )
        if tuple(stage2.get("coefficient_order", ())) != expected_coefficient_order:
            raise ValueError("7D-C Stage-2 coefficient order differs from the registered quadratic form")
        standardization = stage2["standardization"]
        center = tuple(float(value) for value in standardization["center"])
        scale = tuple(float(value) for value in standardization["scale"])
        coefficients = tuple(float(value) for value in stage2["coefficients_ah"])
        regularization = float(stage2["lambda"])
        if (
            len(center) != FEATURE_COUNT
            or len(scale) != FEATURE_COUNT
            or len(coefficients) != 13
            or any(not math.isfinite(value) for value in (*center, *scale, *coefficients, regularization))
            or any(value <= 0.0 for value in scale)
            or regularization <= 0.0
        ):
            raise ValueError("7D-C Stage-2 coefficients, scales, or lambda are invalid")
        return cls(
            stage1_extra_trees=extra_trees,
            stage1_training_cell_ids=tuple(int(value) for value in stage1["training_cell_ids"]),
            stage1_training_interval_count=int(stage1["training_interval_count"]),
            stage1_skipped_intervals=tuple(dict(row) for row in stage1.get("skipped_intervals", ())),
            stage1_selected_params=dict(stage1["selected_params"]),
            stage1_inner_5fold_scores=tuple(dict(row) for row in stage1["inner_5fold_scores"]),
            stage2_center=center,
            stage2_scale=scale,
            stage2_coefficients_ah=coefficients,
            stage2_regularization=regularization,
            stage2_lambda_cv_scores=tuple(dict(row) for row in stage2["lambda_cv_scores"]),
            stage2_training_cell_ids=tuple(int(value) for value in stage2["training_cell_ids"]),
            stage2_training_context_count=int(stage2["training_context_count"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DCModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV 7D-C model JSON must be an object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class CCCVInterval7DDModel:
    """Curated23 residual Stage-1 plus extended six-anchor cubic Stage-2."""

    stage1_extra_trees: Mapping[str, Any]
    stage1_training_cell_ids: tuple[int, ...]
    stage1_training_interval_count: int
    stage1_skipped_intervals: tuple[Mapping[str, Any], ...]
    stage1_selected_params: Mapping[str, Any]
    stage1_inner_5fold_scores: tuple[Mapping[str, Any], ...]
    stage2_center: tuple[float, ...]
    stage2_scale: tuple[float, ...]
    stage2_coefficients_ah: tuple[float, ...]
    stage2_regularization: float
    stage2_lambda_cv_scores: tuple[Mapping[str, float], ...]
    stage2_training_cell_ids: tuple[int, ...]
    stage2_training_context_count: int

    @classmethod
    def fit(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = STAGE2_7DD_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DDModel":
        normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
        stage1_payload, selection = _fit_stage1_7dc_extra_trees(normalized_stage1)
        return cls._fit_with_stage1_payload(
            normalized_stage1,
            stage1_payload,
            selection,
            stage2_contexts,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )

    @classmethod
    def _fit_with_stage1_payload(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage1_payload: Mapping[str, Any],
        stage1_selection: Mapping[str, Any],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *,
        lambdas: Sequence[float] = STAGE2_7DD_LAMBDAS,
        stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DDModel":
        normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
        normalized_stage2 = _normalize_stage2_contexts_7dd(stage2_contexts)
        selected_lambda, cv_scores = _select_stage2_cubic_regularization(
            normalized_stage2, lambdas
        )
        center, scale, coefficients = _fit_stage2_cubic_coefficients(
            normalized_stage2, regularization=selected_lambda
        )
        return cls(
            stage1_extra_trees=_validate_extra_trees_payload(stage1_payload),
            stage1_training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in normalized_stage1})),
            stage1_training_interval_count=len(normalized_stage1),
            stage1_skipped_intervals=tuple(dict(item) for item in stage1_skipped_intervals),
            stage1_selected_params=dict(stage1_selection["selected_params"]),
            stage1_inner_5fold_scores=tuple(dict(row) for row in stage1_selection["inner_5fold_scores"]),
            stage2_center=tuple(float(value) for value in center),
            stage2_scale=tuple(float(value) for value in scale),
            stage2_coefficients_ah=tuple(float(value) for value in coefficients),
            stage2_regularization=float(selected_lambda),
            stage2_lambda_cv_scores=tuple(dict(row) for row in cv_scores),
            stage2_training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in normalized_stage2})),
            stage2_training_context_count=len(normalized_stage2),
        )

    def predict_stage1_residual_ah(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> float:
        return _predict_extra_trees_scalar(
            self.stage1_extra_trees, _stage1_7dc_feature_vector(features)
        )

    def predict_stage2_delta_q_sim_ah(
        self,
        features: Mapping[str, float] | Sequence[float],
        *,
        u: float | np.ndarray,
    ) -> float | np.ndarray:
        return _predict_stage2_cubic_delta_q_sim(
            features,
            u=u,
            center=np.asarray(self.stage2_center, dtype=np.float64),
            scale=np.asarray(self.stage2_scale, dtype=np.float64),
            coefficients=np.asarray(self.stage2_coefficients_ah, dtype=np.float64),
        )

    def _stage2_curve_parameters(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> tuple[float, float, float, float]:
        x = _feature_vector(features)
        center = np.asarray(self.stage2_center, dtype=np.float64)
        scale = np.asarray(self.stage2_scale, dtype=np.float64)
        coefficients = np.asarray(self.stage2_coefficients_ah, dtype=np.float64)
        z = (x - center) / scale
        base = float(coefficients[0] + coefficients[1:8] @ z)
        linear = float(
            coefficients[8]
            + coefficients[9] * x[0]
            + coefficients[10] * x[1]
            + coefficients[11] * z[5]
        )
        quadratic = float(
            coefficients[12]
            + coefficients[13] * x[0]
            + coefficients[14] * x[1]
            + coefficients[15] * z[5]
        )
        return base, linear, quadratic, float(coefficients[16])

    @staticmethod
    def _invert_strictly_decreasing_cubic(
        target: float,
        *,
        base: float,
        linear: float,
        quadratic: float,
        cubic: float,
    ) -> tuple[float | None, float, bool, str, float, float]:
        target, base, linear, quadratic, cubic = map(
            float, (target, base, linear, quadratic, cubic)
        )
        if not all(math.isfinite(value) for value in (target, base, linear, quadratic, cubic)):
            raise ValueError("Stage-2 cubic target and coefficients must be finite")

        def derivative(u: float) -> float:
            return float(linear + 2.0 * quadratic * u + 3.0 * cubic * u * u)

        derivative0 = derivative(0.0)
        derivative1 = derivative(1.0)
        vertex = None
        if abs(cubic) > 1e-15:
            vertex = -quadratic / (3.0 * cubic)
        if (
            not derivative0 < 0.0
            or not derivative1 < 0.0
            or (vertex is not None and 0.0 < vertex < 1.0 and not derivative(vertex) < 0.0)
        ):
            raise ValueError(
                "Stage-2 cubic must be strictly decreasing on [0, 1]; "
                f"endpoint slopes are {derivative0!r}, {derivative1!r}, "
                f"interior vertex is {None if vertex is None or not 0.0 < vertex < 1.0 else derivative(vertex)!r}"
            )

        def curve(u: float) -> float:
            return float(base + linear * u + quadratic * u * u + cubic * u * u * u)

        value0 = curve(0.0)
        value1 = curve(1.0)
        if target > value0:
            raw, clamped, saturated, side = None, 0.0, True, "lower"
        elif target < value1:
            raw, clamped, saturated, side = None, 1.0, True, "upper"
        elif target == value0:
            raw, clamped, saturated, side = 0.0, 0.0, False, "none"
        elif target == value1:
            raw, clamped, saturated, side = 1.0, 1.0, False, "none"
        else:
            low, high = 0.0, 1.0
            for _ in range(80):
                mid = 0.5 * (low + high)
                if curve(mid) > target:
                    low = mid
                else:
                    high = mid
                if high - low <= 1e-12:
                    break
            raw = 0.5 * (low + high)
            clamped, saturated, side = raw, False, "none"
        return (
            None if raw is None else float(raw),
            float(clamped),
            bool(saturated),
            side,
            derivative0,
            derivative1,
        )

    def predict(
        self,
        stage1_features: Mapping[str, float] | Sequence[float],
        *,
        stage2_features: Mapping[str, float] | Sequence[float],
        m1_e0_ah: float,
    ) -> dict[str, Any]:
        e0 = float(m1_e0_ah)
        if not math.isfinite(e0):
            raise ValueError("m1_e0_ah must be finite")
        x23 = _stage1_7dc_feature_vector(stage1_features)
        x7 = _feature_vector(stage2_features)
        predicted_residual = self.predict_stage1_residual_ah(x23)
        prior_fade_ah = float(
            x23[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
        )
        predicted_delta_q_obs = float(predicted_residual - prior_fade_ah)
        target_delta_q_sim = float(predicted_delta_q_obs - e0)
        base, linear, quadratic, cubic = self._stage2_curve_parameters(x7)
        raw, clamped, saturated, side, derivative0, derivative1 = (
            self._invert_strictly_decreasing_cubic(
                target_delta_q_sim,
                base=base,
                linear=linear,
                quadratic=quadratic,
                cubic=cubic,
            )
        )
        d_sei_log10 = u_ext_to_dsei_log10(clamped)
        seven_d_log10 = [float(d_sei_log10), *(float(value) for value in BASE_SEVEN_D_LOG10[1:])]
        predicted_delta_q_sim = float(self.predict_stage2_delta_q_sim_ah(x7, u=clamped))
        return {
            "model_kind": MODEL_KIND_7DD,
            "seven_d_log10": seven_d_log10,
            "d_sei_log10": float(d_sei_log10),
            "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
            "stage1_predicted_residual_ah": float(predicted_residual),
            "prior_fade_ah": prior_fade_ah,
            "predicted_delta_q_obs_ah": predicted_delta_q_obs,
            "m1_e0_ah": e0,
            "target_delta_q_sim_ah": target_delta_q_sim,
            "predicted_delta_q_sim_ah": predicted_delta_q_sim,
            "stage2_baseline_u0_ah": float(base),
            "stage2_linear_ah": float(linear),
            "stage2_quadratic_ah": float(quadratic),
            "stage2_cubic_ah": float(cubic),
            "stage2_derivative_u0_ah": derivative0,
            "stage2_derivative_u1_ah": derivative1,
            "u_raw": raw,
            "u_ext": clamped,
            "u_clamped": clamped,
            "saturated": saturated,
            "saturation_side": side,
            "outside_registered_li2025_prior": bool(
                d_sei_log10 > REGISTERED_LI2025_D_SEI_UPPER_LOG10
            ),
            "extended_d_sei_bounds_log10": list(EXTENDED_D_SEI_BOUNDS_LOG10),
            "registered_li2025_d_sei_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 4,
            "model_kind": MODEL_KIND_7DD,
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "base_seven_d_log10": [float(value) for value in BASE_SEVEN_D_LOG10],
            "anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
            "extended_d_sei_bounds_log10": list(EXTENDED_D_SEI_BOUNDS_LOG10),
            "registered_li2025_d_sei_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
            "anchor_grid": [list(row) for row in ANCHOR_GRID_7DD],
            "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
            "outside_registered_li2025_prior_definition": "bool(d_sei_log10 > -17.0), reported per prediction",
            "prediction_telemetry": {
                "outside_registered_li2025_prior": {
                    "type": "boolean",
                    "expression": "bool(d_sei_log10 > -17.0)",
                },
                "extended_d_sei_bounds_log10": list(EXTENDED_D_SEI_BOUNDS_LOG10),
                "registered_li2025_d_sei_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            },
            "stage1": {
                "target": "delta_q_obs_ah + prior_fade_ah",
                "inverse_target": "predicted_residual_ah - prior_fade_ah",
                "target_unit": "Ah",
                "feature_order": list(STAGE1_7DC_FEATURE_NAMES),
                "source_policy": "causal_observations_and_retention_prefix_only_no_cleaned_no_relaxation",
                "weighting": "equal total weight per development cell",
                "training_cell_ids": list(self.stage1_training_cell_ids),
                "training_cell_count": len(self.stage1_training_cell_ids),
                "training_interval_count": self.stage1_training_interval_count,
                "skipped_intervals": [dict(row) for row in self.stage1_skipped_intervals],
                "extra_trees": dict(self.stage1_extra_trees),
                "selected_params": dict(self.stage1_selected_params),
                "inner_5fold_scores": [dict(row) for row in self.stage1_inner_5fold_scores],
                "inner_cv": "GroupKFold(5), groups=whole cell, score=mean per-cell MAE",
            },
            "stage2": {
                "target": "Q_sim(end) - Q_sim_M1(start)",
                "target_unit": "Ah",
                "feature_order": list(FEATURE_NAMES),
                "formula": "a + w^T*z + (b0 + b_D*is_D + b_H*is_H + b_sei*z_sei)*u + (c0 + c_D*is_D + c_H*is_H + c_sei*z_sei)*u^2 + d*u^3",
                "coefficient_order": [
                    "intercept_a", *(f"w_{name}" for name in FEATURE_NAMES),
                    "b0", "b_D", "b_H", "b_sei",
                    "c0", "c_D", "c_H", "c_sei", "d",
                ],
                "standardization": {
                    "fit_scope": "training cells only; equal total weight per cell",
                    "center": list(self.stage2_center),
                    "scale": list(self.stage2_scale),
                    "zero_variance_rule": "centered to zero with scale 1",
                },
                "coefficients_ah": list(self.stage2_coefficients_ah),
                "lambda": float(self.stage2_regularization),
                "lambda_cv_scores": [dict(row) for row in self.stage2_lambda_cv_scores],
                "lambda_selection": "nested cell-group LOO over the six extended anchors; minimum cell-weighted sim MAE; ties choose larger lambda",
                "training_cell_ids": list(self.stage2_training_cell_ids),
                "training_cell_count": len(self.stage2_training_cell_ids),
                "training_context_count": self.stage2_training_context_count,
                "anchor_count_per_context": len(EXTENDED_ANCHOR_D_SEI_LOG10),
                "anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
            },
            "training_cell_ids": list(self.stage2_training_cell_ids),
            "training_context_count": self.stage2_training_context_count,
            "inversion_rule": "analytic strict-decrease check on [0,1], then deterministic bisection to 1e-12 and explicit endpoint saturation",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DDModel":
        if payload.get("schema_version") != 4 or payload.get("model_kind") != MODEL_KIND_7DD:
            raise ValueError("unsupported CCCV 7D-D model schema")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("7D-D model parameter order differs from registered prior")
        if tuple(float(value) for value in payload.get("anchor_d_sei_log10", ())) != EXTENDED_ANCHOR_D_SEI_LOG10:
            raise ValueError("7D-D model anchor D_sei grid differs from the extended six-anchor grid")
        if tuple(tuple(float(value) for value in row) for row in payload.get("anchor_grid", ())) != ANCHOR_GRID_7DD:
            raise ValueError("7D-D model anchor grid differs from the extended six-anchor grid")
        if payload.get("anchor_grid_sha256") != ANCHOR_GRID_7DD_SHA256:
            raise ValueError("7D-D model anchor grid hash differs from the extended six-anchor grid")
        if tuple(float(value) for value in payload.get("extended_d_sei_bounds_log10", ())) != EXTENDED_D_SEI_BOUNDS_LOG10:
            raise ValueError("7D-D model extended D_sei bounds are invalid")
        if float(payload.get("registered_li2025_d_sei_upper_log10")) != REGISTERED_LI2025_D_SEI_UPPER_LOG10:
            raise ValueError("7D-D model registered Li2025 upper bound differs")
        stage1 = payload["stage1"]
        if tuple(stage1.get("feature_order", ())) != STAGE1_7DC_FEATURE_NAMES:
            raise ValueError("7D-D Stage-1 feature order differs from curated23")
        extra_trees = _validate_extra_trees_payload(stage1["extra_trees"])
        stage2 = payload["stage2"]
        if tuple(stage2.get("feature_order", ())) != FEATURE_NAMES:
            raise ValueError("7D-D Stage-2 feature order differs from registered 7D order")
        expected_order = (
            "intercept_a",
            *(f"w_{name}" for name in FEATURE_NAMES),
            "b0", "b_D", "b_H", "b_sei", "c0", "c_D", "c_H", "c_sei", "d",
        )
        if tuple(stage2.get("coefficient_order", ())) != expected_order:
            raise ValueError("7D-D Stage-2 coefficient order differs from the registered cubic form")
        standardization = stage2["standardization"]
        center = tuple(float(value) for value in standardization["center"])
        scale = tuple(float(value) for value in standardization["scale"])
        coefficients = tuple(float(value) for value in stage2["coefficients_ah"])
        regularization = float(stage2["lambda"])
        if (
            len(center) != FEATURE_COUNT
            or len(scale) != FEATURE_COUNT
            or len(coefficients) != 17
            or any(not math.isfinite(value) for value in (*center, *scale, *coefficients, regularization))
            or any(value <= 0.0 for value in scale)
            or regularization <= 0.0
        ):
            raise ValueError("7D-D Stage-2 coefficients, scales, or lambda are invalid")
        return cls(
            stage1_extra_trees=extra_trees,
            stage1_training_cell_ids=tuple(int(value) for value in stage1["training_cell_ids"]),
            stage1_training_interval_count=int(stage1["training_interval_count"]),
            stage1_skipped_intervals=tuple(dict(row) for row in stage1.get("skipped_intervals", ())),
            stage1_selected_params=dict(stage1["selected_params"]),
            stage1_inner_5fold_scores=tuple(dict(row) for row in stage1["inner_5fold_scores"]),
            stage2_center=center,
            stage2_scale=scale,
            stage2_coefficients_ah=coefficients,
            stage2_regularization=regularization,
            stage2_lambda_cv_scores=tuple(dict(row) for row in stage2["lambda_cv_scores"]),
            stage2_training_cell_ids=tuple(int(value) for value in stage2["training_cell_ids"]),
            stage2_training_context_count=int(stage2["training_context_count"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DDModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV 7D-D model JSON must be an object")
        return cls.from_dict(payload)


STAGE1_7DE_ONLINE_FEATURE_NAMES = (*STAGE1_7DC_FEATURE_NAMES, *_online_feature_names_7de(20))
STAGE1_7DE_ONLINE_K50_FEATURE_NAMES = (*STAGE1_7DC_FEATURE_NAMES, *_online_feature_names_7de(50))
STAGE1_7DE_RPT100_K0_FEATURE_NAMES = RPT100_BASE_FEATURE_NAMES_7DE
STAGE1_7DE_RPT100_K20_FEATURE_NAMES = (
    *RPT100_BASE_FEATURE_NAMES_7DE, *_online_feature_names_7de(20)
)


def _feature_vector_named(
    features: Mapping[str, float] | Sequence[float], names: Sequence[str], label: str
) -> np.ndarray:
    if isinstance(features, Mapping):
        if set(features) != set(names):
            missing = sorted(set(names) - set(features))
            extra = sorted(set(features) - set(names))
            raise ValueError(f"{label} features differ from registered order; missing={missing}, extra={extra}")
        values = [features[name] for name in names]
    else:
        values = features
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (len(names),) or not np.isfinite(result).all():
        raise ValueError(f"expected {len(names)} finite {label} features")
    return result


def _fit_extra_trees_json(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, feature_names: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.model_selection import GroupKFold

    if len(np.unique(cell_ids)) < 5:
        raise ValueError("7D-E ExtraTrees tuning requires at least five training cells")
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=cell_ids))
    scores: list[dict[str, Any]] = []
    for params in STAGE1_7DC_EXTRA_TREES_GRID:
        oof = np.full(y.shape, np.nan, dtype=np.float64)
        for train_indices, validation_indices in folds:
            train_cells = cell_ids[train_indices]
            counts = {int(cid): int(np.sum(train_cells == cid)) for cid in np.unique(train_cells)}
            weights = np.asarray(
                [1.0 / (len(counts) * counts[int(cid)]) for cid in train_cells], dtype=np.float64
            )
            estimator = ExtraTreesRegressor(**params)
            estimator.fit(X[train_indices], y[train_indices], sample_weight=weights)
            oof[validation_indices] = estimator.predict(X[validation_indices])
        scores.append({
            "params": dict(params),
            "cell_weighted_mae_ah": _cell_weighted_mae_by_cell(y, oof, cell_ids),
        })
    selected = min(scores, key=lambda row: row["cell_weighted_mae_ah"])
    final_params = {**selected["params"], "n_estimators": 200}
    counts = {int(cid): int(np.sum(cell_ids == cid)) for cid in np.unique(cell_ids)}
    weights = np.asarray(
        [1.0 / (len(counts) * counts[int(cid)]) for cid in cell_ids], dtype=np.float64
    )
    final = ExtraTreesRegressor(**final_params)
    final.fit(X, y, sample_weight=weights)
    payload = _serialize_extra_trees(final, final_params)
    payload["feature_order"] = list(feature_names)
    return payload, {"selected_params": final_params, "inner_5fold_scores": scores}


def _validate_extra_trees_json(
    payload: Mapping[str, Any], feature_names: Sequence[str], label: str
) -> dict[str, Any]:
    if payload.get("estimator_kind") != "ExtraTreesRegressor":
        raise ValueError(f"{label} estimator must be ExtraTreesRegressor")
    if tuple(payload.get("feature_order", ())) != tuple(feature_names):
        raise ValueError(f"{label} ExtraTrees feature order differs from the registered order")
    params = dict(payload.get("params", {}))
    trees = payload.get("trees")
    if not isinstance(trees, list) or not trees or len(trees) != int(params.get("n_estimators", 0)):
        raise ValueError(f"{label} ExtraTrees tree count is invalid")
    clean_trees: list[dict[str, Any]] = []
    for tree in trees:
        arrays = {
            "children_left": [int(value) for value in tree["children_left"]],
            "children_right": [int(value) for value in tree["children_right"]],
            "feature": [int(value) for value in tree["feature"]],
            "threshold": [float(value) for value in tree["threshold"]],
            "value": [float(value) for value in tree["value"]],
        }
        count = len(arrays["children_left"])
        if count == 0 or any(len(values) != count for values in arrays.values()):
            raise ValueError(f"{label} ExtraTrees tree arrays have inconsistent lengths")
        if any(not math.isfinite(value) for key in ("threshold", "value") for value in arrays[key]):
            raise ValueError(f"{label} ExtraTrees tree contains non-finite values")
        if any(value < -2 or value >= len(feature_names) for value in arrays["feature"]):
            raise ValueError(f"{label} ExtraTrees feature index is out of range")
        if any(child < -1 or child >= count for key in ("children_left", "children_right") for child in arrays[key]):
            raise ValueError(f"{label} ExtraTrees child index is out of range")
        clean_trees.append(arrays)
    if params.get("criterion") != "absolute_error":
        raise ValueError(f"{label} ExtraTrees criterion must be absolute_error")
    return {
        "estimator_kind": "ExtraTreesRegressor",
        "params": {
            "criterion": str(params["criterion"]),
            "n_estimators": int(params["n_estimators"]),
            "max_depth": None if params.get("max_depth") is None else int(params["max_depth"]),
            "min_samples_leaf": int(params["min_samples_leaf"]),
            "max_features": float(params["max_features"]),
            "random_state": int(params["random_state"]),
            "n_jobs": int(params["n_jobs"]),
        },
        "feature_order": list(feature_names),
        "trees": clean_trees,
    }


def _fit_ridge_json(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Match Wave 4 _fit_ridge: weighted standardization, GroupKFold alpha selection."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    folds = list(GroupKFold(n_splits=5).split(X, np.zeros(len(X)), groups=cell_ids))
    scores: list[dict[str, float]] = []
    for alpha in DEFAULT_LAMBDAS:
        oof = np.full(y.shape, np.nan, dtype=np.float64)
        for train_indices, validation_indices in folds:
            center, scale, standardized = _weighted_standardize_matrix(X[train_indices], cell_ids[train_indices])
            train_cells = cell_ids[train_indices]
            counts = {int(cid): int(np.sum(train_cells == cid)) for cid in np.unique(train_cells)}
            weights = np.asarray(
                [1.0 / (len(counts) * counts[int(cid)]) for cid in train_cells], dtype=np.float64
            )
            estimator = Ridge(alpha=float(alpha))
            estimator.fit(standardized, y[train_indices], sample_weight=weights)
            oof[validation_indices] = estimator.predict((X[validation_indices] - center) / scale)
        scores.append({
            "alpha": float(alpha),
            "cell_weighted_mae_ah": _cell_weighted_mae_by_cell(y, oof, cell_ids),
        })
    selected = min(scores, key=lambda row: (row["cell_weighted_mae_ah"], -row["alpha"]))
    center, scale, standardized = _weighted_standardize_matrix(X, cell_ids)
    counts = {int(cid): int(np.sum(cell_ids == cid)) for cid in np.unique(cell_ids)}
    weights = np.asarray(
        [1.0 / (len(counts) * counts[int(cid)]) for cid in cell_ids], dtype=np.float64
    )
    final = Ridge(alpha=float(selected["alpha"]))
    final.fit(standardized, y, sample_weight=weights)
    payload = {
        "estimator_kind": "StandardizedRidge",
        "feature_count": int(X.shape[1]),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coef": np.asarray(final.coef_, dtype=np.float64).reshape(-1).tolist(),
        "intercept": float(final.intercept_),
        "alpha": float(selected["alpha"]),
    }
    return payload, {"selected_params": {"alpha": float(selected["alpha"])}, "inner_5fold_scores": scores}


def _weighted_standardize_matrix(
    X: np.ndarray, cell_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = {int(cid): int(np.sum(cell_ids == cid)) for cid in np.unique(cell_ids)}
    weights = np.asarray(
        [1.0 / (len(counts) * counts[int(cid)]) for cid in cell_ids], dtype=np.float64
    )
    center = np.sum(X * weights[:, None], axis=0)
    variance = np.sum(((X - center) ** 2) * weights[:, None], axis=0)
    scale = np.sqrt(variance)
    zero_variance = variance == 0.0
    scale[zero_variance] = 1.0
    standardized = (X - center) / scale
    standardized[:, zero_variance] = 0.0
    return center, scale, standardized


def _validate_ridge_json(payload: Mapping[str, Any], feature_count: int) -> dict[str, Any]:
    if payload.get("estimator_kind") != "StandardizedRidge" or int(payload.get("feature_count", -1)) != feature_count:
        raise ValueError("7D-E Ridge payload has an unsupported estimator or feature count")
    center = [float(value) for value in payload["center"]]
    scale = [float(value) for value in payload["scale"]]
    coef = [float(value) for value in payload["coef"]]
    intercept, alpha = float(payload["intercept"]), float(payload["alpha"])
    if (
        len(center) != feature_count or len(scale) != feature_count or len(coef) != feature_count
        or any(not math.isfinite(value) for value in (*center, *scale, *coef, intercept, alpha))
        or any(value <= 0.0 for value in scale) or alpha <= 0.0
    ):
        raise ValueError("7D-E Ridge payload contains invalid weights or standardization")
    return {
        "estimator_kind": "StandardizedRidge", "feature_count": feature_count,
        "center": center, "scale": scale, "coef": coef,
        "intercept": intercept, "alpha": alpha,
    }


def _predict_ridge_json(payload: Mapping[str, Any], features: np.ndarray) -> float:
    row = np.asarray(features, dtype=np.float64).reshape(1, -1)
    return float(_predict_ridge_matrix_json(payload, row)[0])


def _predict_ridge_matrix_json(payload: Mapping[str, Any], features: np.ndarray) -> np.ndarray:
    standardized = (features - np.asarray(payload["center"], dtype=np.float64)) / np.asarray(payload["scale"], dtype=np.float64)
    return standardized @ np.asarray(payload["coef"], dtype=np.float64) + float(payload["intercept"])


def _predict_extra_trees_json(payload: Mapping[str, Any], features: np.ndarray) -> float:
    x = np.asarray(features, dtype=np.float32)
    total = 0.0
    for tree in payload["trees"]:
        node = 0
        while tree["children_left"][node] != tree["children_right"][node]:
            index = tree["feature"][node]
            node = (
                tree["children_left"][node]
                if float(x[index]) <= tree["threshold"][node]
                else tree["children_right"][node]
            )
        total += tree["value"][node]
    return float(total / len(payload["trees"]))


def _fit_ridge_et_stack_json(
    X: np.ndarray, y: np.ndarray, cell_ids: np.ndarray, feature_names: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from sklearn.model_selection import GroupKFold

    ridge, ridge_meta = _fit_ridge_json(X, y, cell_ids)
    folds = list(GroupKFold(n_splits=5).split(X, np.zeros(len(X)), groups=cell_ids))
    oof = np.full(y.shape, np.nan, dtype=np.float64)
    for train_indices, validation_indices in folds:
        fold_ridge, _ = _fit_ridge_json(X[train_indices], y[train_indices], cell_ids[train_indices])
        oof[validation_indices] = _predict_ridge_matrix_json(fold_ridge, X[validation_indices])
    residual = y - oof
    residual_trees, tree_meta = _fit_extra_trees_json(X, residual, cell_ids, feature_names)
    return {"ridge": ridge, "residual_extra_trees": residual_trees}, {
        "linear_params": ridge_meta, "tree_params": tree_meta,
        "residual_target": "target minus out-of-fold Ridge prediction",
        "inner_cv": "GroupKFold(5), groups=whole cell; Ridge alpha tuned within each OOF training fold",
    }


def _normalize_7de_rows(
    rows: Sequence[Mapping[str, Any]], *, feature_names: Sequence[str], target_name: str,
    allowed_starts: Sequence[int], label: str,
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError(f"7D-E {label} fitting requires rows")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        cell_id = row.get("cell_id")
        start = row.get("start_rpt_cycle", row.get("start_rpt"))
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError(f"7D-E {label} cell_id must be positive")
        if isinstance(start, bool) or not isinstance(start, int) or start not in allowed_starts:
            raise ValueError(f"7D-E {label} start_rpt_cycle is invalid")
        if (cell_id, start) in seen:
            raise ValueError(f"duplicate 7D-E {label} row {(cell_id, start)}")
        seen.add((cell_id, start))
        raw_features = row.get("features", row.get("features_23", row.get("features_35")))
        features = _feature_vector_named(raw_features, feature_names, label)
        target = float(row.get(target_name))
        if not math.isfinite(target):
            raise ValueError(f"7D-E {label} target is non-finite for cell {cell_id}")
        normalized.append({"cell_id": cell_id, "start_rpt_cycle": start, "features": features, "target": target})
    return normalized


def _rpt100_cubic_design_row(u: float, protocol_code: str, q_rpt100_sim_ah: float) -> np.ndarray:
    if protocol_code not in ("M", "D", "H"):
        raise ValueError("RPT100 Stage-2 protocol_code must be M, D, or H")
    if not math.isfinite(float(u)) or not 0.0 <= float(u) <= 1.0:
        raise ValueError("RPT100 Stage-2 u must lie in [0, 1]")
    if not math.isfinite(float(q_rpt100_sim_ah)) or float(q_rpt100_sim_ah) <= 0.0:
        raise ValueError("q_rpt100_sim_ah must be finite and positive")
    is_d = float(protocol_code == "D")
    is_h = float(protocol_code == "H")
    coordinate = float(u)
    return np.asarray(
        [1.0, is_d, is_h, float(q_rpt100_sim_ah), coordinate,
         coordinate * is_d, coordinate * is_h, coordinate**2,
         coordinate**2 * is_d, coordinate**2 * is_h, coordinate**3],
        dtype=np.float64,
    )


def _normalize_rpt100_stage2_anchor_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("7D-E RPT100 Stage-2 fitting requires anchor rows")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[int, float]] = set()
    anchors = set(RPT100_ANCHOR_D_SEI_LOG10)
    per_cell: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        cell_id = row.get("cell_id")
        if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
            raise ValueError("RPT100 Stage-2 cell_id must be positive")
        try:
            d_sei = float(row["d_sei_log10"])
            q_start = float(row["q_rpt100_sim_ah"])
            target = float(row["delta_q_sim_ah"])
            alpha = float(row["alpha_k20_net"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"RPT100 Stage-2 anchor row is incomplete for cell {cell_id}") from exc
        protocol_code = row.get("protocol_code")
        if d_sei not in anchors:
            raise ValueError(f"RPT100 Stage-2 anchor {d_sei!r} is outside the registered four-anchor grid")
        if (cell_id, d_sei) in seen:
            raise ValueError(f"duplicate RPT100 Stage-2 anchor {(cell_id, d_sei)}")
        if protocol_code not in ("M", "D", "H"):
            raise ValueError(f"RPT100 Stage-2 protocol_code is invalid for cell {cell_id}")
        if not all(math.isfinite(value) for value in (q_start, target, alpha)) or q_start <= 0.0 or alpha <= 0.0:
            raise ValueError(f"RPT100 Stage-2 anchor values must be finite for cell {cell_id}")
        u = (d_sei - RPT100_ANCHOR_D_SEI_LOG10[0]) / (
            RPT100_ANCHOR_D_SEI_LOG10[-1] - RPT100_ANCHOR_D_SEI_LOG10[0]
        )
        record = {
            "cell_id": cell_id,
            "d_sei_log10": d_sei,
            "protocol_code": str(protocol_code),
            "q_rpt100_sim_ah": q_start,
            "alpha_k20_net": alpha,
            "features": _rpt100_cubic_design_row(u, str(protocol_code), q_start),
            "target": target,
        }
        seen.add((cell_id, d_sei))
        normalized.append(record)
        per_cell.setdefault(cell_id, []).append(record)
    for cell_id, cell_rows in per_cell.items():
        if {row["d_sei_log10"] for row in cell_rows} != anchors or len(cell_rows) != len(anchors):
            raise ValueError(f"RPT100 Stage-2 cell {cell_id} must provide each registered anchor exactly once")
        if len({row["protocol_code"] for row in cell_rows}) != 1:
            raise ValueError(f"RPT100 Stage-2 protocol_code changes across anchors for cell {cell_id}")
        q_values = [float(row["q_rpt100_sim_ah"]) for row in cell_rows]
        if max(q_values) - min(q_values) > 1e-10:
            raise ValueError(f"RPT100 Stage-2 q_rpt100_sim_ah changes across anchors for cell {cell_id}")
    return normalized


def _fit_rpt100_stage2_coefficients(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[float, ...], float, tuple[int, ...]]:
    normalized = _normalize_rpt100_stage2_anchor_rows(rows)
    matrix = np.vstack([row["features"] for row in normalized])
    target = np.asarray([row["target"] for row in normalized], dtype=np.float64)
    regularizer = np.eye(len(RPT100_STAGE2_FEATURE_NAMES), dtype=np.float64) * RPT100_STAGE2_LAMBDA
    regularizer[0, 0] = 0.0
    coefficients = np.linalg.solve(matrix.T @ matrix + regularizer, matrix.T @ target)
    if not np.isfinite(coefficients).all():
        raise ValueError("RPT100 Stage-2 cubic_u coefficients are non-finite")
    alpha = float(np.mean([row["alpha_k20_net"] for row in normalized]))
    return (
        tuple(float(value) for value in coefficients),
        alpha,
        tuple(sorted({int(row["cell_id"]) for row in normalized})),
    )


def _rpt100_stage2_polynomial(
    coefficients: Sequence[float], *, protocol_code: str, q_rpt100_sim_ah: float,
) -> tuple[float, float, float, float]:
    if len(coefficients) != len(RPT100_STAGE2_FEATURE_NAMES):
        raise ValueError("RPT100 Stage-2 requires eleven cubic_u coefficients")
    w = np.asarray(coefficients, dtype=np.float64)
    if not np.isfinite(w).all():
        raise ValueError("RPT100 Stage-2 coefficients must be finite")
    is_d = float(protocol_code == "D")
    is_h = float(protocol_code == "H")
    q_start = float(q_rpt100_sim_ah)
    if protocol_code not in ("M", "D", "H") or not math.isfinite(q_start) or q_start <= 0.0:
        raise ValueError("RPT100 Stage-2 context requires M/D/H protocol and finite positive q_rpt100_sim_ah")
    return (
        float(w[0] + w[1] * is_d + w[2] * is_h + w[3] * q_start),
        float(w[4] + w[5] * is_d + w[6] * is_h),
        float(w[7] + w[8] * is_d + w[9] * is_h),
        float(w[10]),
    )


def _invert_rpt100_stage2_cubic(
    target: float, *, coefficients: Sequence[float], protocol_code: str,
    q_rpt100_sim_ah: float,
) -> tuple[float, float, bool, str, float, float]:
    base, linear, quadratic, cubic = _rpt100_stage2_polynomial(
        coefficients, protocol_code=protocol_code, q_rpt100_sim_ah=q_rpt100_sim_ah
    )

    def derivative(u: float) -> float:
        return linear + 2.0 * quadratic * u + 3.0 * cubic * u * u

    derivative_points = [0.0, 1.0]
    if cubic != 0.0:
        vertex = -quadratic / (3.0 * cubic)
        if 0.0 < vertex < 1.0:
            derivative_points.append(vertex)
    derivative_max = max(derivative(u) for u in derivative_points)
    if not math.isfinite(derivative_max) or derivative_max >= 0.0:
        raise ValueError("RPT100 cubic_u must be strictly decreasing over the full u in [0, 1] interval")
    target_value = float(target)
    if not math.isfinite(target_value):
        raise ValueError("RPT100 Stage-2 inversion target must be finite")

    def evaluate(u: float) -> float:
        return base + linear * u + quadratic * u * u + cubic * u * u * u

    y0, y1 = evaluate(0.0), evaluate(1.0)
    if target_value >= y0:
        return 0.0, y0, True, "lower", derivative(0.0), derivative(1.0)
    if target_value <= y1:
        return 1.0, y1, True, "upper", derivative(0.0), derivative(1.0)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if evaluate(mid) > target_value:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    return u, evaluate(u), False, "none", derivative(0.0), derivative(1.0)


@dataclass(frozen=True)
class CCCVInterval7DEModel:
    """Pure-JSON CCCV model with causal online K=20 and dedicated RPT100 stages."""

    stage1_k0_extra_trees: Mapping[str, Any]
    stage1_k20_ridge: Mapping[str, Any]
    stage1_k20_extra_trees: Mapping[str, Any]
    stage1_rpt100_k0_extra_trees: Mapping[str, Any]
    stage1_rpt100_k20_extra_trees: Mapping[str, Any]
    stage1_training_cell_ids: tuple[int, ...]
    stage1_training_interval_count: int
    stage1_k0_selected_params: Mapping[str, Any]
    stage1_k20_selected_params: Mapping[str, Any]
    stage1_rpt100_training_cell_ids: tuple[int, ...]
    stage1_rpt100_training_interval_count: int
    stage1_rpt100_k0_selected_params: Mapping[str, Any]
    stage1_rpt100_k20_selected_params: Mapping[str, Any]
    stage2_center: tuple[float, ...]
    stage2_scale: tuple[float, ...]
    stage2_coefficients_ah: tuple[float, ...]
    stage2_regularization: float
    stage2_lambda_cv_scores: tuple[Mapping[str, float], ...]
    stage2_training_cell_ids: tuple[int, ...]
    stage2_training_context_count: int
    alpha_k20_net: float = ALPHA_K20_NET_7DE
    max_downward_dex_per_cycle: float = MAX_DOWNWARD_DEX_PER_CYCLE_7DE
    rpt100_stage2_coefficients_ah: tuple[float, ...] | None = None
    rpt100_stage2_regularization: float = RPT100_STAGE2_LAMBDA
    alpha_k20_net_rpt100: float | None = None
    rpt100_stage2_training_cell_ids: tuple[int, ...] = ()
    rpt100_stage2_anchor_pool_sha256: str | None = None
    stage1_k50_ridge: Mapping[str, Any] | None = None
    stage1_k50_extra_trees: Mapping[str, Any] | None = None
    stage1_k50_selected_params: Mapping[str, Any] | None = None
    parabolic_sei_q0_ah: float = PARABOLIC_SEI_Q0_AH_7DE

    @classmethod
    def fit(
        cls,
        stage1_rows: Sequence[Mapping[str, Any]],
        stage1_k20_rows: Sequence[Mapping[str, Any]],
        rpt100_k0_rows: Sequence[Mapping[str, Any]],
        rpt100_k20_rows: Sequence[Mapping[str, Any]],
        stage2_contexts: Sequence[Mapping[str, Any]],
        *, lambdas: Sequence[float] = STAGE2_7DD_LAMBDAS,
        rpt100_stage2_anchor_rows: Sequence[Mapping[str, Any]] = (),
        rpt100_stage2_anchor_pool_sha256: str | None = None,
        include_k50: bool = True,
        stage1_k50_rows: Sequence[Mapping[str, Any]] = (),
    ) -> "CCCVInterval7DEModel":
        if include_k50 and not stage1_k50_rows:
            raise ValueError("include_k50=True requires stage1_k50_rows")
        if not include_k50 and stage1_k50_rows:
            raise ValueError("stage1_k50_rows requires include_k50=True")
        normalized_k0 = _normalize_7dc_stage1_rows(stage1_rows)
        k0_payload, k0_meta = _fit_stage1_7dc_extra_trees(normalized_k0)
        normalized_k20 = _normalize_7de_rows(
            stage1_k20_rows, feature_names=STAGE1_7DE_ONLINE_FEATURE_NAMES,
            target_name="target_residual_ah", allowed_starts=(200, 300, 400), label="K20 Stage-1",
        )
        x20 = np.vstack([row["features"] for row in normalized_k20])
        y20 = np.asarray([row["target"] for row in normalized_k20], dtype=np.float64)
        cells20 = np.asarray([row["cell_id"] for row in normalized_k20], dtype=np.int64)
        stack_payload, stack_meta = _fit_ridge_et_stack_json(
            x20, y20, cells20, STAGE1_7DE_ONLINE_FEATURE_NAMES
        )
        normalized_k50: list[dict[str, Any]] | None = None
        k50_stack_payload: dict[str, Any] | None = None
        k50_stack_meta: dict[str, Any] | None = None
        if include_k50:
            normalized_k50 = _normalize_7de_rows(
                stage1_k50_rows, feature_names=STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
                target_name="target_residual_ah", allowed_starts=(200, 300, 400), label="K50 Stage-1",
            )
            x50 = np.vstack([row["features"] for row in normalized_k50])
            y50 = np.asarray([row["target"] for row in normalized_k50], dtype=np.float64)
            cells50 = np.asarray([row["cell_id"] for row in normalized_k50], dtype=np.int64)
            k50_stack_payload, k50_stack_meta = _fit_ridge_et_stack_json(
                x50, y50, cells50, STAGE1_7DE_ONLINE_K50_FEATURE_NAMES
            )
        normalized_rpt0 = _normalize_7de_rows(
            rpt100_k0_rows, feature_names=STAGE1_7DE_RPT100_K0_FEATURE_NAMES,
            target_name="delta_q_obs_ah", allowed_starts=(100,), label="RPT100 K0 Stage-1",
        )
        normalized_rpt20 = _normalize_7de_rows(
            rpt100_k20_rows, feature_names=STAGE1_7DE_RPT100_K20_FEATURE_NAMES,
            target_name="delta_q_obs_ah", allowed_starts=(100,), label="RPT100 K20 Stage-1",
        )

        def fit_rpt(rows: Sequence[Mapping[str, Any]], names: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
            matrix = np.vstack([row["features"] for row in rows])
            target = np.asarray([row["target"] for row in rows], dtype=np.float64)
            groups = np.asarray([row["cell_id"] for row in rows], dtype=np.int64)
            return _fit_extra_trees_json(matrix, target, groups, names)

        rpt0_payload, rpt0_meta = fit_rpt(normalized_rpt0, STAGE1_7DE_RPT100_K0_FEATURE_NAMES)
        rpt20_payload, rpt20_meta = fit_rpt(normalized_rpt20, STAGE1_7DE_RPT100_K20_FEATURE_NAMES)
        normalized_stage2 = _normalize_stage2_contexts_7dd(stage2_contexts)
        selected_lambda, cv_scores = _select_stage2_cubic_regularization(normalized_stage2, lambdas)
        center, scale, coefficients = _fit_stage2_cubic_coefficients(
            normalized_stage2, regularization=selected_lambda
        )
        rpt100_coefficients: tuple[float, ...] | None = None
        rpt100_alpha: float | None = None
        rpt100_cell_ids: tuple[int, ...] = ()
        if rpt100_stage2_anchor_rows:
            rpt100_coefficients, rpt100_alpha, rpt100_cell_ids = _fit_rpt100_stage2_coefficients(
                rpt100_stage2_anchor_rows
            )
            if (
                not isinstance(rpt100_stage2_anchor_pool_sha256, str)
                or len(rpt100_stage2_anchor_pool_sha256) != 64
                or any(char not in "0123456789abcdef" for char in rpt100_stage2_anchor_pool_sha256)
            ):
                raise ValueError("7D-E RPT100 Stage-2 requires a lowercase anchor-pool SHA-256")
        elif rpt100_stage2_anchor_pool_sha256 is not None:
            raise ValueError("RPT100 Stage-2 anchor-pool SHA-256 requires anchor rows")
        return cls(
            stage1_k0_extra_trees=_validate_extra_trees_payload(k0_payload),
            stage1_k20_ridge=_validate_ridge_json(stack_payload["ridge"], len(STAGE1_7DE_ONLINE_FEATURE_NAMES)),
            stage1_k20_extra_trees=_validate_extra_trees_json(
                stack_payload["residual_extra_trees"], STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20 residual"
            ),
            stage1_rpt100_k0_extra_trees=_validate_extra_trees_json(
                rpt0_payload, STAGE1_7DE_RPT100_K0_FEATURE_NAMES, "RPT100 K0"
            ),
            stage1_rpt100_k20_extra_trees=_validate_extra_trees_json(
                rpt20_payload, STAGE1_7DE_RPT100_K20_FEATURE_NAMES, "RPT100 K20"
            ),
            stage1_training_cell_ids=tuple(sorted({row["cell_id"] for row in normalized_k0})),
            stage1_training_interval_count=len(normalized_k0),
            stage1_k0_selected_params=dict(k0_meta["selected_params"]),
            stage1_k20_selected_params={"ridge": dict(stack_meta["linear_params"]["selected_params"]),
                                        "residual_extra_trees": dict(stack_meta["tree_params"]["selected_params"])},
            stage1_rpt100_training_cell_ids=tuple(sorted({row["cell_id"] for row in normalized_rpt0})),
            stage1_rpt100_training_interval_count=len(normalized_rpt0),
            stage1_rpt100_k0_selected_params=dict(rpt0_meta["selected_params"]),
            stage1_rpt100_k20_selected_params=dict(rpt20_meta["selected_params"]),
            stage2_center=tuple(float(value) for value in center),
            stage2_scale=tuple(float(value) for value in scale),
            stage2_coefficients_ah=tuple(float(value) for value in coefficients),
            stage2_regularization=float(selected_lambda),
            stage2_lambda_cv_scores=tuple(dict(row) for row in cv_scores),
            stage2_training_cell_ids=tuple(sorted({int(row["cell_id"]) for row in normalized_stage2})),
            stage2_training_context_count=len(normalized_stage2),
            rpt100_stage2_coefficients_ah=rpt100_coefficients,
            rpt100_stage2_regularization=RPT100_STAGE2_LAMBDA,
            alpha_k20_net_rpt100=rpt100_alpha,
            rpt100_stage2_training_cell_ids=rpt100_cell_ids,
            rpt100_stage2_anchor_pool_sha256=rpt100_stage2_anchor_pool_sha256,
            stage1_k50_ridge=(
                None if k50_stack_payload is None
                else _validate_ridge_json(k50_stack_payload["ridge"], len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES))
            ),
            stage1_k50_extra_trees=(
                None if k50_stack_payload is None
                else _validate_extra_trees_json(
                    k50_stack_payload["residual_extra_trees"], STAGE1_7DE_ONLINE_K50_FEATURE_NAMES, "K50 residual"
                )
            ),
            stage1_k50_selected_params=(
                None if k50_stack_meta is None
                else {"ridge": dict(k50_stack_meta["linear_params"]["selected_params"]),
                      "residual_extra_trees": dict(k50_stack_meta["tree_params"]["selected_params"])}
            ),
        )

    def predict_stage1_delta_q_obs_ah(
        self, features: Mapping[str, float] | Sequence[float], *, horizon_k: int = 0
    ) -> float:
        if horizon_k == 0:
            x = _stage1_7dc_feature_vector(features)
            residual = _predict_extra_trees_scalar(self.stage1_k0_extra_trees, x)
            return float(residual - x[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH)
        if horizon_k == 20:
            x = _feature_vector_named(features, STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20 Stage-1")
            residual = _predict_ridge_json(self.stage1_k20_ridge, x) + _predict_extra_trees_json(
                self.stage1_k20_extra_trees, x
            )
            fade_index = STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")
            return float(residual - x[fade_index] * NOMINAL_CAPACITY_AH)
        if horizon_k == 50:
            if self.stage1_k50_ridge is None or self.stage1_k50_extra_trees is None:
                raise ValueError("7D-E K=50 Stage-1 is unavailable for this schema")
            x = _feature_vector_named(features, STAGE1_7DE_ONLINE_K50_FEATURE_NAMES, "K50 Stage-1")
            residual = _predict_ridge_json(self.stage1_k50_ridge, x) + _predict_extra_trees_json(
                self.stage1_k50_extra_trees, x
            )
            fade_index = STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")
            return float(residual - x[fade_index] * NOMINAL_CAPACITY_AH)
        raise ValueError("7D-E Stage-1 prediction supports only K=0, K=20, or K=50")

    def predict_rpt100_stage1_delta_q_obs_ah(
        self, features: Mapping[str, float] | Sequence[float], *, horizon_k: int = 0
    ) -> float:
        if horizon_k == 0:
            x = _feature_vector_named(features, STAGE1_7DE_RPT100_K0_FEATURE_NAMES, "RPT100 K0")
            model = self.stage1_rpt100_k0_extra_trees
        elif horizon_k == 20:
            x = _feature_vector_named(features, STAGE1_7DE_RPT100_K20_FEATURE_NAMES, "RPT100 K20")
            model = self.stage1_rpt100_k20_extra_trees
        else:
            raise ValueError("RPT100 Stage-1 prediction supports only K=0 or K=20")
        return _predict_extra_trees_json(model, x)

    def predict_stage1_only(
        self, features: Mapping[str, float] | Sequence[float], *, start_rpt_cycle: int, horizon_k: int = 0
    ) -> dict[str, Any]:
        if start_rpt_cycle == 100:
            delta = self.predict_rpt100_stage1_delta_q_obs_ah(features, horizon_k=horizon_k)
        elif start_rpt_cycle in (200, 300, 400):
            delta = self.predict_stage1_delta_q_obs_ah(features, horizon_k=horizon_k)
        else:
            raise ValueError("7D-E Stage-1 start RPT must be 100, 200, 300, or 400")
        return {
            "status": "stage1_only_out_of_training_rpt_range" if start_rpt_cycle == 100 else "stage1_only",
            "predicted_delta_q_obs_ah": float(delta),
            "start_rpt_cycle": int(start_rpt_cycle),
            "horizon_k": int(horizon_k),
        }

    def _require_rpt100_stage2(self) -> tuple[tuple[float, ...], float]:
        if self.rpt100_stage2_coefficients_ah is None or self.alpha_k20_net_rpt100 is None:
            raise ValueError("RPT100 Stage-2 is out_of_training_rpt_range until RPT100 domain anchors are calibrated")
        return self.rpt100_stage2_coefficients_ah, float(self.alpha_k20_net_rpt100)

    def _predict_rpt100_stage2_target(
        self, target_delta_q_sim_ah: float, *, protocol_code: str,
        q_rpt100_sim_ah: float,
    ) -> dict[str, Any]:
        coefficients, _alpha = self._require_rpt100_stage2()
        u, predicted, saturated, saturation_side, derivative0, derivative1 = (
            _invert_rpt100_stage2_cubic(
                target_delta_q_sim_ah,
                coefficients=coefficients,
                protocol_code=protocol_code,
                q_rpt100_sim_ah=q_rpt100_sim_ah,
            )
        )
        d_sei = RPT100_ANCHOR_D_SEI_LOG10[0] + u * (
            RPT100_ANCHOR_D_SEI_LOG10[-1] - RPT100_ANCHOR_D_SEI_LOG10[0]
        )
        return {
            "model_kind": MODEL_KIND_7DE,
            "rpt100_stage2_feature_order": list(RPT100_STAGE2_FEATURE_NAMES),
            "seven_d_log10": [float(d_sei), *BASE_SEVEN_D_LOG10[1:]],
            "d_sei_log10": float(d_sei),
            "u": float(u),
            "target_delta_q_sim_ah": float(target_delta_q_sim_ah),
            "predicted_delta_q_sim_ah": float(predicted),
            "stage2_derivative_u0_ah": derivative0,
            "stage2_derivative_u1_ah": derivative1,
            "saturated": bool(saturated),
            "boundary_saturated": bool(saturated),
            "saturation_side": saturation_side,
            "rpt100_anchor_d_sei_log10": list(RPT100_ANCHOR_D_SEI_LOG10),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    def predict_rpt100_k0(
        self, *, rpt100_stage1_features: Mapping[str, float] | Sequence[float],
        protocol_code: str, q_rpt100_sim_ah: float, m1_e0_ah: float,
    ) -> dict[str, Any]:
        """Resolve the RPT100 K=0 cubic_u estimate from start-only observations."""
        self._require_rpt100_stage2()
        e0 = float(m1_e0_ah)
        q_start = float(q_rpt100_sim_ah)
        if not math.isfinite(e0) or not math.isfinite(q_start):
            raise ValueError("RPT100 K0 inversion requires finite M1 residual and simulated start capacity")
        predicted_delta = self.predict_rpt100_stage1_delta_q_obs_ah(
            rpt100_stage1_features, horizon_k=0
        )
        target = predicted_delta - e0
        result = self._predict_rpt100_stage2_target(
            target, protocol_code=protocol_code, q_rpt100_sim_ah=q_start
        )
        result.update({
            "start_rpt_cycle": 100,
            "horizon_k": 0,
            "protocol_code": protocol_code,
            "q_rpt100_sim_ah": q_start,
            "m1_e0_ah": e0,
            "predicted_delta_q_obs_ah": float(predicted_delta),
        })
        return result

    def predict_rpt100_online_k20_update(
        self, *, rpt100_stage1_k20_features: Mapping[str, float] | Sequence[float],
        protocol_code: str, q_rpt100_sim_ah: float, m1_e0_ah: float,
        q_m1_ah: float, p0_ah: float, p20_ah: float, d_sei_k0_log10: float,
    ) -> dict[str, Any]:
        """Assimilate only RPT100-through-cycle-120 features and schedule the K=20 update."""
        _coefficients, alpha = self._require_rpt100_stage2()
        predicted_delta = self.predict_rpt100_stage1_delta_q_obs_ah(
            rpt100_stage1_k20_features, horizon_k=20
        )
        e0, q_start, q_m1, p0, p20, d0 = map(
            float, (m1_e0_ah, q_rpt100_sim_ah, q_m1_ah, p0_ah, p20_ah, d_sei_k0_log10)
        )
        if not all(math.isfinite(value) for value in (e0, q_start, q_m1, p0, p20, d0)):
            raise ValueError("RPT100 K20 inversion inputs must be finite")
        if not RPT100_ANCHOR_D_SEI_LOG10[0] <= d0 <= RPT100_ANCHOR_D_SEI_LOG10[-1]:
            raise ValueError("RPT100 K20 starting D_sei lies outside the calibrated anchor interval")
        b0 = p0 - q_m1
        target_cubic = b0 + ((predicted_delta - e0) - (p20 - q_m1)) / alpha
        result = self._predict_rpt100_stage2_target(
            target_cubic, protocol_code=protocol_code, q_rpt100_sim_ah=q_start
        )
        d20 = float(result["d_sei_log10"])
        if d20 < d0 - MAX_DOWNWARD_DEX_PER_CYCLE_7DE:
            n_steps = math.ceil((d0 - d20) / MAX_DOWNWARD_DEX_PER_CYCLE_7DE)
            schedule = [
                [21 + index, float(d0 + (d20 - d0) * (index + 1) / n_steps)]
                for index in range(n_steps)
            ]
            schedule[-1][1] = d20
        else:
            schedule = [[21, d20]]
        result.update({
            "start_rpt_cycle": 100,
            "assimilation_cycle_k": 20,
            "predicted_delta_q_obs_k20_ah": float(predicted_delta),
            "q_rpt100_sim_ah": q_start,
            "m1_e0_ah": e0,
            "q_m1_ah": q_m1,
            "p0_ah": p0,
            "p20_ah": p20,
            "b0_ah": b0,
            "target_cubic_rpt_ah": float(target_cubic),
            "alpha_k20_net_rpt100": alpha,
            "d_sei_k0_log10": d0,
            "d_sei_k20_log10": d20,
            "d_sei_ramp_schedule": schedule,
            "saturation_side": result["saturation_side"],
            "parameter_truth_available": False,
            "verdict_emitted": False,
        })
        return result

    def _stage2_curve_parameters(
        self, features: Mapping[str, float] | Sequence[float]
    ) -> tuple[float, float, float, float]:
        x = _feature_vector(features)
        center = np.asarray(self.stage2_center, dtype=np.float64)
        scale = np.asarray(self.stage2_scale, dtype=np.float64)
        coef = np.asarray(self.stage2_coefficients_ah, dtype=np.float64)
        z = (x - center) / scale
        base = float(coef[0] + coef[1:8] @ z)
        linear = float(coef[8] + coef[9] * x[0] + coef[10] * x[1] + coef[11] * z[5])
        quadratic = float(coef[12] + coef[13] * x[0] + coef[14] * x[1] + coef[15] * z[5])
        return base, linear, quadratic, float(coef[16])

    def predict_stage2_delta_q_sim_ah(
        self, features: Mapping[str, float] | Sequence[float], *, u: float | np.ndarray
    ) -> float | np.ndarray:
        return _predict_stage2_cubic_delta_q_sim(
            features, u=u, center=np.asarray(self.stage2_center, dtype=np.float64),
            scale=np.asarray(self.stage2_scale, dtype=np.float64),
            coefficients=np.asarray(self.stage2_coefficients_ah, dtype=np.float64),
        )

    def _invert_stage2_target(
        self, target: float, stage2_features: Mapping[str, float] | Sequence[float]
    ) -> tuple[float | None, float, bool, str, float, float, float, float, float, float]:
        base, linear, quadratic, cubic = self._stage2_curve_parameters(stage2_features)
        inversion = CCCVInterval7DDModel._invert_strictly_decreasing_cubic(
            target, base=base, linear=linear, quadratic=quadratic, cubic=cubic
        )
        return (*inversion, base, linear, quadratic, cubic)

    def predict(
        self, stage1_features: Mapping[str, float] | Sequence[float], *,
        stage2_features: Mapping[str, float] | Sequence[float], m1_e0_ah: float,
    ) -> dict[str, Any]:
        start_rpt = 100 if isinstance(stage1_features, Mapping) and "q_start_0p1c" in stage1_features else (
            int(stage1_features.get("start_rpt_cycle", 200))
            if isinstance(stage1_features, Mapping) else 200
        )
        stage1 = self.predict_stage1_only(stage1_features, start_rpt_cycle=int(
            start_rpt
        ), horizon_k=0)
        if stage1["start_rpt_cycle"] == 100:
            raise ValueError("RPT100 Stage-2 is out_of_training_rpt_range until RPT100 domain anchors are calibrated")
        e0 = float(m1_e0_ah)
        if not math.isfinite(e0):
            raise ValueError("m1_e0_ah must be finite")
        target = float(stage1["predicted_delta_q_obs_ah"] - e0)
        raw, clamped, saturated, side, derivative0, derivative1, base, linear, quadratic, cubic = (
            self._invert_stage2_target(target, stage2_features)
        )
        d_sei = u_ext_to_dsei_log10(clamped)
        return {
            "model_kind": MODEL_KIND_7DE, "seven_d_log10": [d_sei, *BASE_SEVEN_D_LOG10[1:]],
            "d_sei_log10": d_sei, "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
            "stage1_predicted_residual_ah": float(
                self.predict_stage1_delta_q_obs_ah(stage1_features) +
                _stage1_7dc_feature_vector(stage1_features)[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            ),
            "predicted_delta_q_obs_ah": float(stage1["predicted_delta_q_obs_ah"]),
            "m1_e0_ah": e0, "target_delta_q_sim_ah": target,
            "predicted_delta_q_sim_ah": float(self.predict_stage2_delta_q_sim_ah(stage2_features, u=clamped)),
            "stage2_baseline_u0_ah": base, "stage2_linear_ah": linear,
            "stage2_quadratic_ah": quadratic, "stage2_cubic_ah": cubic,
            "stage2_derivative_u0_ah": derivative0, "stage2_derivative_u1_ah": derivative1,
            "u_raw": raw, "u_ext": clamped, "u_clamped": clamped,
            "saturated": saturated, "saturation_side": side,
            "outside_registered_li2025_prior": bool(d_sei > REGISTERED_LI2025_D_SEI_UPPER_LOG10),
            "extended_d_sei_bounds_log10": list(EXTENDED_D_SEI_BOUNDS_LOG10),
            "registered_li2025_d_sei_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
            "parameter_truth_available": False, "verdict_emitted": False,
        }

    def predict_online_k20_update(
        self, *, stage1_k20_features: Mapping[str, float] | Sequence[float],
        stage2_features: Mapping[str, float] | Sequence[float], m1_e0_ah: float,
        q_m1_ah: float, p0_ah: float, p20_ah: float, d_sei_k0_log10: float,
    ) -> dict[str, Any]:
        x = _feature_vector_named(stage1_k20_features, STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20 Stage-1")
        predicted_delta = self.predict_stage1_delta_q_obs_ah(x, horizon_k=20)
        e0, q_m1, p0, p20, d0 = map(float, (m1_e0_ah, q_m1_ah, p0_ah, p20_ah, d_sei_k0_log10))
        if not all(math.isfinite(value) for value in (e0, q_m1, p0, p20, d0)):
            raise ValueError("K20 inversion inputs must be finite")
        b0 = p0 - q_m1
        dq_sim = p20 - p0
        target_total = predicted_delta - e0
        target_rem = target_total - (p20 - q_m1)
        target_cubic = b0 + target_rem / self.alpha_k20_net
        raw, clamped, saturated, side, derivative0, derivative1, base, linear, quadratic, cubic = (
            self._invert_stage2_target(target_cubic, stage2_features)
        )
        d20 = u_ext_to_dsei_log10(clamped)
        if d20 < d0 - self.max_downward_dex_per_cycle:
            n_steps = math.ceil((d0 - d20) / self.max_downward_dex_per_cycle)
            schedule = [
                [21 + index, float(d0 + (d20 - d0) * (index + 1) / n_steps)]
                for index in range(n_steps)
            ]
            schedule[-1][1] = d20
        else:
            schedule = [[21, d20]]
        ramp_values = [float(value) for _, value in schedule]
        outside = bool(max(d0, d20, *ramp_values) > REGISTERED_LI2025_D_SEI_UPPER_LOG10)
        return {
            "model_kind": MODEL_KIND_7DE, "predicted_delta_q_obs_k20_ah": predicted_delta,
            "b0_ah": b0, "dq_sim_0_20_ah": dq_sim,
            "target_total_k20_ah": target_total,
            "target_rem_20_to_term_ah": target_rem,
            "target_cubic_rpt_ah": target_cubic,
            "alpha_k20_net": self.alpha_k20_net,
            "d_sei_k0_log10": d0, "d_sei_k20_log10": d20,
            "d_sei_ramp_schedule": schedule, "saturated": saturated,
            "saturation_side": side,
            "stage2_baseline_u0_ah": base, "stage2_linear_ah": linear,
            "stage2_quadratic_ah": quadratic, "stage2_cubic_ah": cubic,
            "stage2_derivative_u0_ah": derivative0, "stage2_derivative_u1_ah": derivative1,
            "u_raw": raw, "u_ext": clamped,
            "outside_registered_li2025_prior": outside,
            "parameter_truth_available": False, "verdict_emitted": False,
        }

    def update_at_checkpoint(
        self, *,
        stage1_features: Mapping[str, float] | Sequence[float],
        stage2_features: Mapping[str, float] | Sequence[float],
        m1_e0_ah: float,
        q_m1_ah: float,
        q_probe_0_ah: float,
        q_probe_k_ah: float,
        d_sei_prev_log10: float,
        horizon_k: int,
        inversion_law: str = "parabolic_sei",
        q0_ah: float = PARABOLIC_SEI_Q0_AH_7DE,
    ) -> dict[str, Any]:
        """First-principles parabolic SEI inversion at an arbitrary checkpoint K.

        Unlike the legacy ``predict_online_k20_update`` (which uses the signed
        ``alpha_k20_net=0.7725`` linear law and stays bit-exact for Wave 4/5), this
        method computes the live simulated fade magnitude ``q_probe_0 - q_probe_k``,
        inverts the Stage-2 cubic surrogate for the required static fade, and returns
        the checkpointed ``D_sei`` plus a bounded downward ramp schedule.
        """
        if inversion_law != "parabolic_sei":
            raise ValueError("update_at_checkpoint supports only inversion_law='parabolic_sei'")
        if isinstance(horizon_k, bool) or not isinstance(horizon_k, int) or not 0 < horizon_k < 100:
            raise ValueError("update_at_checkpoint requires a horizon 0 < K < 100")
        predicted_delta = self.predict_stage1_delta_q_obs_ah(stage1_features, horizon_k=horizon_k)
        e0 = float(m1_e0_ah)
        q_m1 = float(q_m1_ah)
        q0_probe = float(q_probe_0_ah)
        qk_probe = float(q_probe_k_ah)
        d_prev = float(d_sei_prev_log10)
        if not all(math.isfinite(value) for value in (e0, q_m1, q0_probe, qk_probe, d_prev)):
            raise ValueError("update_at_checkpoint requires finite M1 and probe inputs")
        if not EXTENDED_D_SEI_BOUNDS_LOG10[0] <= d_prev <= EXTENDED_D_SEI_BOUNDS_LOG10[1]:
            raise ValueError("update_at_checkpoint starting D_sei lies outside the extended anchor interval")
        b0 = q0_probe - q_m1
        dq_0_k_mag = max(0.0, q0_probe - qk_probe)
        target_total = predicted_delta - e0
        target_probe_fade_mag = max(0.0, b0 - target_total)
        req_static_probe_fade = parabolic_sei_required_static_fade_ah(
            dq_0_k_mag_ah=dq_0_k_mag,
            target_total_fade_mag_ah=target_probe_fade_mag,
            horizon_k=horizon_k,
            q0_ah=q0_ah,
        )
        target_delta_q_sim = b0 - req_static_probe_fade
        raw, clamped, saturated, side, derivative0, derivative1, base, linear, quadratic, cubic = (
            self._invert_stage2_target(target_delta_q_sim, stage2_features)
        )
        d_k = u_ext_to_dsei_log10(clamped)
        if d_k < d_prev - self.max_downward_dex_per_cycle:
            n_steps = math.ceil((d_prev - d_k) / self.max_downward_dex_per_cycle)
            schedule = [
                [horizon_k + 1 + index, float(d_prev + (d_k - d_prev) * (index + 1) / n_steps)]
                for index in range(n_steps)
            ]
            schedule[-1][1] = d_k
        else:
            schedule = [[horizon_k + 1, d_k]]
        ramp_values = [float(value) for _, value in schedule]
        outside = bool(max(d_prev, d_k, *ramp_values) > REGISTERED_LI2025_D_SEI_UPPER_LOG10)
        return {
            "model_kind": MODEL_KIND_7DE,
            "horizon_k": int(horizon_k),
            "inversion_law": inversion_law,
            "parabolic_sei_q0_ah": float(q0_ah),
            "predicted_delta_q_obs_k_ah": float(predicted_delta),
            "m1_e0_ah": e0,
            "b0_ah": b0,
            "dq_0_k_mag_ah": dq_0_k_mag,
            "target_total_ah": target_total,
            "target_probe_fade_mag_ah": target_probe_fade_mag,
            "req_static_probe_fade_mag_ah": req_static_probe_fade,
            "target_delta_q_sim_ah": target_delta_q_sim,
            "d_sei_prev_log10": d_prev,
            "d_sei_k_log10": d_k,
            "d_sei_ramp_schedule": schedule,
            "saturated": saturated,
            "saturation_side": side,
            "stage2_baseline_u0_ah": base, "stage2_linear_ah": linear,
            "stage2_quadratic_ah": quadratic, "stage2_cubic_ah": cubic,
            "stage2_derivative_u0_ah": derivative0, "stage2_derivative_u1_ah": derivative1,
            "u_raw": raw, "u_ext": clamped,
            "outside_registered_li2025_prior": outside,
            "parameter_truth_available": False, "verdict_emitted": False,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": (
                7 if self.stage1_k50_ridge is not None
                else 6 if self.rpt100_stage2_coefficients_ah is not None else 5
            ),
            "model_kind": MODEL_KIND_7DE,
            "seven_d_parameter_order": list(PARAMETER_ORDER),
            "base_seven_d_log10": list(BASE_SEVEN_D_LOG10),
            "anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
            "extended_d_sei_bounds_log10": list(EXTENDED_D_SEI_BOUNDS_LOG10),
            "anchor_grid": [list(row) for row in ANCHOR_GRID_7DD],
            "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
            "registered_li2025_d_sei_upper_log10": REGISTERED_LI2025_D_SEI_UPPER_LOG10,
            "alpha_k20_net": self.alpha_k20_net,
            "max_downward_dex_per_cycle": self.max_downward_dex_per_cycle,
            "parabolic_sei_q0_ah": self.parabolic_sei_q0_ah,
            "stage1": {
                "k0": {"feature_order": list(STAGE1_7DC_FEATURE_NAMES), "target": "delta_q_obs_ah + prior_fade_ah",
                       "extra_trees": dict(self.stage1_k0_extra_trees), "selected_params": dict(self.stage1_k0_selected_params),
                       "training_cell_ids": list(self.stage1_training_cell_ids), "training_interval_count": self.stage1_training_interval_count},
                "k20": {"feature_order": list(STAGE1_7DE_ONLINE_FEATURE_NAMES), "target": "delta_q_obs_ah + prior_fade_ah",
                        "ridge": dict(self.stage1_k20_ridge), "residual_extra_trees": dict(self.stage1_k20_extra_trees),
                        "selected_params": dict(self.stage1_k20_selected_params),
                        "training_cell_ids": list(self.stage1_training_cell_ids), "training_interval_count": self.stage1_training_interval_count,
                        "stack": "weighted standardized Ridge plus ExtraTrees fit to cell-grouped 5-fold out-of-fold Ridge residuals"},
                "rpt100_k0": {"feature_order": list(STAGE1_7DE_RPT100_K0_FEATURE_NAMES), "target": "Q200 - Q100",
                              "extra_trees": dict(self.stage1_rpt100_k0_extra_trees), "selected_params": dict(self.stage1_rpt100_k0_selected_params),
                              "training_cell_ids": list(self.stage1_rpt100_training_cell_ids), "training_interval_count": self.stage1_rpt100_training_interval_count},
                "rpt100_k20": {"feature_order": list(STAGE1_7DE_RPT100_K20_FEATURE_NAMES), "target": "Q200 - Q100",
                               "extra_trees": dict(self.stage1_rpt100_k20_extra_trees), "selected_params": dict(self.stage1_rpt100_k20_selected_params),
                               "training_cell_ids": list(self.stage1_rpt100_training_cell_ids), "training_interval_count": self.stage1_rpt100_training_interval_count},
            },
            "stage2": {"feature_order": list(FEATURE_NAMES),
                       "coefficient_order": ["intercept_a", *(f"w_{name}" for name in FEATURE_NAMES), "b0", "b_D", "b_H", "b_sei", "c0", "c_D", "c_H", "c_sei", "d"],
                       "standardization": {"center": list(self.stage2_center), "scale": list(self.stage2_scale)},
                       "coefficients_ah": list(self.stage2_coefficients_ah), "lambda": self.stage2_regularization,
                       "lambda_cv_scores": [dict(row) for row in self.stage2_lambda_cv_scores],
                       "training_cell_ids": list(self.stage2_training_cell_ids), "training_context_count": self.stage2_training_context_count,
                       "anchor_count_per_context": 6},
            "training_cell_ids": list(self.stage2_training_cell_ids),
            "training_context_count": self.stage2_training_context_count,
            "prediction_telemetry": {"outside_registered_li2025_prior": "bool(max(d_sei_k0, d_sei_k20, *ramp_values) > -17.0)"},
            "parameter_truth_available": False, "verdict_emitted": False,
        }
        if self.stage1_k50_ridge is not None:
            if self.stage1_k50_extra_trees is None or self.stage1_k50_selected_params is None:
                raise ValueError("schema-v7 7D-E K50 Stage-1 metadata is incomplete")
            payload["stage1"]["k50"] = {
                "feature_order": list(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES),
                "target": "delta_q_obs_ah + prior_fade_ah",
                "ridge": dict(self.stage1_k50_ridge),
                "residual_extra_trees": dict(self.stage1_k50_extra_trees),
                "selected_params": dict(self.stage1_k50_selected_params),
                "training_cell_ids": list(self.stage1_training_cell_ids),
                "training_interval_count": self.stage1_training_interval_count,
                "stack": "weighted standardized Ridge plus ExtraTrees fit to cell-grouped 5-fold out-of-fold Ridge residuals",
            }
        if self.rpt100_stage2_coefficients_ah is not None:
            if self.alpha_k20_net_rpt100 is None or self.rpt100_stage2_anchor_pool_sha256 is None:
                raise ValueError("7D-E RPT100 Stage-2 metadata is incomplete")
            payload["rpt100_stage2"] = {
                "feature_order": list(RPT100_STAGE2_FEATURE_NAMES),
                "anchor_d_sei_log10": list(RPT100_ANCHOR_D_SEI_LOG10),
                "coefficient_order": list(RPT100_STAGE2_FEATURE_NAMES),
                "coefficients_ah": list(self.rpt100_stage2_coefficients_ah),
                "lambda": float(self.rpt100_stage2_regularization),
                "alpha_k20_net_rpt100": float(self.alpha_k20_net_rpt100),
                "training_cell_ids": list(self.rpt100_stage2_training_cell_ids),
                "training_anchor_count": 4 * len(self.rpt100_stage2_training_cell_ids),
                "anchor_pool_sha256": self.rpt100_stage2_anchor_pool_sha256,
                "coordinate": "u=(log10(D_sei)-(-18.25))/1.25",
                "target": "delta_q_sim_ah",
            }
        return payload

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return destination

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CCCVInterval7DEModel":
        schema_version = payload.get("schema_version")
        if schema_version not in (5, 6, 7) or payload.get("model_kind") != MODEL_KIND_7DE:
            raise ValueError("unsupported CCCV 7D-E model schema")
        if tuple(payload.get("seven_d_parameter_order", ())) != PARAMETER_ORDER:
            raise ValueError("7D-E parameter order differs from registered prior")
        if tuple(float(value) for value in payload.get("anchor_d_sei_log10", ())) != EXTENDED_ANCHOR_D_SEI_LOG10:
            raise ValueError("7D-E anchor grid differs from extended six-anchor grid")
        if tuple(float(value) for value in payload.get("extended_d_sei_bounds_log10", ())) != EXTENDED_D_SEI_BOUNDS_LOG10:
            raise ValueError("7D-E extended D_sei bounds are invalid")
        if tuple(float(value) for value in payload.get("base_seven_d_log10", ())) != BASE_SEVEN_D_LOG10:
            raise ValueError("7D-E base 7D vector differs from the registered model definition")
        if tuple(tuple(float(value) for value in row) for row in payload.get("anchor_grid", ())) != ANCHOR_GRID_7DD:
            raise ValueError("7D-E anchor vectors differ from extended six-anchor grid")
        if payload.get("anchor_grid_sha256") != ANCHOR_GRID_7DD_SHA256:
            raise ValueError("7D-E anchor hash differs from registered extended grid")
        if float(payload.get("registered_li2025_d_sei_upper_log10")) != REGISTERED_LI2025_D_SEI_UPPER_LOG10:
            raise ValueError("7D-E registered Li2025 D_sei upper bound differs")
        if float(payload.get("alpha_k20_net")) != ALPHA_K20_NET_7DE or float(payload.get("max_downward_dex_per_cycle")) != MAX_DOWNWARD_DEX_PER_CYCLE_7DE:
            raise ValueError("7D-E online constants differ from signed Wave 4 calibration")
        stage1 = payload["stage1"]
        k0, k20, rpt0, rpt20 = (stage1[name] for name in ("k0", "k20", "rpt100_k0", "rpt100_k20"))
        if (
            tuple(k0.get("feature_order", ())) != STAGE1_7DC_FEATURE_NAMES
            or tuple(k20.get("feature_order", ())) != STAGE1_7DE_ONLINE_FEATURE_NAMES
            or tuple(rpt0.get("feature_order", ())) != STAGE1_7DE_RPT100_K0_FEATURE_NAMES
            or tuple(rpt20.get("feature_order", ())) != STAGE1_7DE_RPT100_K20_FEATURE_NAMES
        ):
            raise ValueError("7D-E Stage-1 feature order differs from registered causal features")
        stage2 = payload["stage2"]
        expected_order = ("intercept_a", *(f"w_{name}" for name in FEATURE_NAMES), "b0", "b_D", "b_H", "b_sei", "c0", "c_D", "c_H", "c_sei", "d")
        if tuple(stage2.get("feature_order", ())) != FEATURE_NAMES or tuple(stage2.get("coefficient_order", ())) != expected_order:
            raise ValueError("7D-E Stage-2 feature or coefficient order is invalid")
        center = tuple(float(value) for value in stage2["standardization"]["center"])
        scale = tuple(float(value) for value in stage2["standardization"]["scale"])
        coefficients = tuple(float(value) for value in stage2["coefficients_ah"])
        regularization = float(stage2["lambda"])
        if len(center) != FEATURE_COUNT or len(scale) != FEATURE_COUNT or len(coefficients) != 17 or any(not math.isfinite(value) for value in (*center, *scale, *coefficients, regularization)) or any(value <= 0 for value in scale) or regularization <= 0:
            raise ValueError("7D-E Stage-2 coefficients or standardization are invalid")
        rpt100_coefficients: tuple[float, ...] | None = None
        rpt100_regularization = RPT100_STAGE2_LAMBDA
        rpt100_alpha: float | None = None
        rpt100_cells: tuple[int, ...] = ()
        rpt100_anchor_hash: str | None = None
        rpt100_stage2 = payload.get("rpt100_stage2")
        if schema_version in (6, 7):
            if isinstance(rpt100_stage2, Mapping):
                if (
                    tuple(rpt100_stage2.get("feature_order", ())) != RPT100_STAGE2_FEATURE_NAMES
                    or tuple(rpt100_stage2.get("coefficient_order", ())) != RPT100_STAGE2_FEATURE_NAMES
                    or tuple(float(value) for value in rpt100_stage2.get("anchor_d_sei_log10", ()))
                    != RPT100_ANCHOR_D_SEI_LOG10
                ):
                    raise ValueError("7D-E RPT100 Stage-2 feature order or anchor grid is invalid")
                rpt100_coefficients = tuple(float(value) for value in rpt100_stage2["coefficients_ah"])
                rpt100_regularization = float(rpt100_stage2["lambda"])
                rpt100_alpha = float(rpt100_stage2["alpha_k20_net_rpt100"])
                rpt100_cells = tuple(int(value) for value in rpt100_stage2["training_cell_ids"])
                rpt100_anchor_hash = rpt100_stage2.get("anchor_pool_sha256")
                if (
                    len(rpt100_coefficients) != len(RPT100_STAGE2_FEATURE_NAMES)
                    or not all(math.isfinite(value) for value in rpt100_coefficients)
                    or rpt100_regularization != RPT100_STAGE2_LAMBDA
                    or not math.isfinite(rpt100_alpha) or rpt100_alpha <= 0.0
                    or not rpt100_cells or len(set(rpt100_cells)) != len(rpt100_cells)
                    or any(cell_id <= 0 for cell_id in rpt100_cells)
                    or tuple(sorted(rpt100_cells)) != rpt100_cells
                    or rpt100_stage2.get("training_anchor_count") != 4 * len(rpt100_cells)
                    or not isinstance(rpt100_anchor_hash, str)
                    or len(rpt100_anchor_hash) != 64
                    or any(char not in "0123456789abcdef" for char in rpt100_anchor_hash)
                ):
                    raise ValueError("7D-E RPT100 Stage-2 coefficients or calibration metadata are invalid")
            elif schema_version == 6:
                raise ValueError("schema-v6 7D-E requires an explicit rpt100_stage2 section")
        elif rpt100_stage2 is not None:
            raise ValueError("schema-v5 7D-E must not declare a schema-v6 rpt100_stage2 section")
        k50_stage = stage1.get("k50")
        k50_ridge: Mapping[str, Any] | None = None
        k50_extra_trees: Mapping[str, Any] | None = None
        k50_selected_params: Mapping[str, Any] | None = None
        if schema_version == 7:
            if not isinstance(k50_stage, Mapping):
                raise ValueError("schema-v7 7D-E requires an explicit stage1.k50 section")
            if tuple(k50_stage.get("feature_order", ())) != STAGE1_7DE_ONLINE_K50_FEATURE_NAMES:
                raise ValueError("7D-E K50 feature order differs from registered causal features")
            k50_ridge = _validate_ridge_json(k50_stage["ridge"], len(STAGE1_7DE_ONLINE_K50_FEATURE_NAMES))
            k50_extra_trees = _validate_extra_trees_json(
                k50_stage["residual_extra_trees"], STAGE1_7DE_ONLINE_K50_FEATURE_NAMES, "K50 residual"
            )
            k50_selected_params = dict(k50_stage["selected_params"])
        elif k50_stage is not None:
            raise ValueError("schema-v5/v6 7D-E must not declare a schema-v7 stage1.k50 section")
        parabolic_q0 = float(payload.get("parabolic_sei_q0_ah", PARABOLIC_SEI_Q0_AH_7DE))
        if not math.isfinite(parabolic_q0) or parabolic_q0 <= 0.0:
            raise ValueError("7D-E parabolic SEI Q0 must be finite and positive")
        return cls(
            stage1_k0_extra_trees=_validate_extra_trees_payload(k0["extra_trees"]),
            stage1_k20_ridge=_validate_ridge_json(k20["ridge"], len(STAGE1_7DE_ONLINE_FEATURE_NAMES)),
            stage1_k20_extra_trees=_validate_extra_trees_json(k20["residual_extra_trees"], STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20 residual"),
            stage1_rpt100_k0_extra_trees=_validate_extra_trees_json(rpt0["extra_trees"], STAGE1_7DE_RPT100_K0_FEATURE_NAMES, "RPT100 K0"),
            stage1_rpt100_k20_extra_trees=_validate_extra_trees_json(rpt20["extra_trees"], STAGE1_7DE_RPT100_K20_FEATURE_NAMES, "RPT100 K20"),
            stage1_training_cell_ids=tuple(int(value) for value in k0["training_cell_ids"]),
            stage1_training_interval_count=int(k0["training_interval_count"]),
            stage1_k0_selected_params=dict(k0["selected_params"]),
            stage1_k20_selected_params=dict(k20["selected_params"]),
            stage1_rpt100_training_cell_ids=tuple(int(value) for value in rpt0["training_cell_ids"]),
            stage1_rpt100_training_interval_count=int(rpt0["training_interval_count"]),
            stage1_rpt100_k0_selected_params=dict(rpt0["selected_params"]),
            stage1_rpt100_k20_selected_params=dict(rpt20["selected_params"]),
            stage2_center=center, stage2_scale=scale, stage2_coefficients_ah=coefficients,
            stage2_regularization=regularization,
            stage2_lambda_cv_scores=tuple(dict(row) for row in stage2["lambda_cv_scores"]),
            stage2_training_cell_ids=tuple(int(value) for value in stage2["training_cell_ids"]),
            stage2_training_context_count=int(stage2["training_context_count"]),
            rpt100_stage2_coefficients_ah=rpt100_coefficients,
            rpt100_stage2_regularization=rpt100_regularization,
            alpha_k20_net_rpt100=rpt100_alpha,
            rpt100_stage2_training_cell_ids=rpt100_cells,
            rpt100_stage2_anchor_pool_sha256=rpt100_anchor_hash,
            stage1_k50_ridge=k50_ridge,
            stage1_k50_extra_trees=k50_extra_trees,
            stage1_k50_selected_params=k50_selected_params,
            parabolic_sei_q0_ah=parabolic_q0,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CCCVInterval7DEModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("CCCV 7D-E model JSON must be an object")
        return cls.from_dict(payload)


def _error_metrics_mah(errors_mah: Sequence[float], cell_ids: Sequence[int]) -> dict[str, Any]:
    errors = np.asarray(errors_mah, dtype=np.float64)
    if errors.size == 0:
        return {"n": 0, "mae_mah": None, "cell_weighted_mae_mah": None, "median_abs_mah": None, "p90_abs_mah": None, "lt_5mah_count": 0}
    absolute = np.abs(errors)
    by_cell: dict[int, list[float]] = {}
    for error, cell_id in zip(absolute, cell_ids, strict=True):
        by_cell.setdefault(int(cell_id), []).append(float(error))
    return {
        "n": int(errors.size),
        "mae_mah": float(np.mean(absolute)),
        "cell_weighted_mae_mah": float(np.mean([np.mean(values) for values in by_cell.values()])),
        "median_abs_mah": float(np.median(absolute)),
        "p90_abs_mah": float(np.percentile(absolute, 90)),
        "lt_5mah_count": int(np.sum(absolute < 5.0)),
        "lt_5mah_rate": float(np.mean(absolute < 5.0)),
    }


def evaluate_7dc_loo_folds(
    stage1_rows: Sequence[Mapping[str, Any]],
    stage2_contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    return_models: bool = False,
) -> dict[str, Any]:
    """Run 57-cell Stage-1 LOO and strict 18-cell dual Stage-1/Stage-2 LOO."""
    normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
    normalized_stage2 = _normalize_stage2_contexts(stage2_contexts)
    stage1_cells = sorted({int(row["cell_id"]) for row in normalized_stage1})
    stage2_cells = sorted({int(row["cell_id"]) for row in normalized_stage2})
    if len(stage1_cells) != 57:
        raise ValueError(f"7D-C Stage-1 LOO requires 57 development cells, got {len(stage1_cells)}")
    if len(stage2_cells) != 18 or len(normalized_stage2) != 30:
        raise ValueError("7D-C Stage-2 LOO requires 18 development cells and 30 contexts")
    stage1_source_by_key = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in stage1_rows
    }
    stage2_source_by_key = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in stage2_contexts
    }
    stage2_by_cell: dict[int, list[dict[str, Any]]] = {}
    for row in normalized_stage2:
        stage2_by_cell.setdefault(int(row["cell_id"]), []).append(row)
    anchor_us = np.asarray([dsei_log10_to_u(value) for value in ANCHOR_D_SEI_LOG10], dtype=np.float64)

    stage1_errors: list[float] = []
    stage1_error_cells: list[int] = []
    stage1_context_records: list[dict[str, Any]] = []
    stage2_proxy_errors: list[float] = []
    stage2_proxy_context_cells: list[int] = []
    e100_errors: list[float] = []
    e100_cells: list[int] = []
    double_loo_contexts: list[dict[str, Any]] = []
    double_loo_folds: list[dict[str, Any]] = []
    fold_models: dict[int, CCCVInterval7DCModel] = {}
    stage1_models: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    for heldout_cell in stage1_cells:
        train_stage1 = [row for row in normalized_stage1 if int(row["cell_id"]) != heldout_cell]
        heldout_stage1 = [row for row in normalized_stage1 if int(row["cell_id"]) == heldout_cell]
        stage1_payload, selection = _fit_stage1_7dc_extra_trees(train_stage1)
        stage1_models[heldout_cell] = (stage1_payload, selection)
        fold_records: list[dict[str, Any]] = []
        for normalized_row in heldout_stage1:
            key = (heldout_cell, int(normalized_row["start_rpt_cycle"]))
            source_row = stage1_source_by_key[key]
            features = normalized_row["features"]
            pred_residual = _predict_extra_trees_scalar(stage1_payload, features)
            prior_fade_ah = float(
                features[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            )
            pred_delta = float(pred_residual - prior_fade_ah)
            actual_delta = float(source_row["delta_q_obs_ah"])
            error_mah = float((pred_delta - actual_delta) * 1000.0)
            stage1_errors.append(error_mah)
            stage1_error_cells.append(heldout_cell)
            rec = {
                "cell_id": heldout_cell,
                "start_rpt_cycle": key[1],
                "actual_delta_q_obs_ah": actual_delta,
                "predicted_residual_ah": float(pred_residual),
                "prior_fade_ah": prior_fade_ah,
                "predicted_delta_q_obs_ah": pred_delta,
                "error_mAh": error_mah,
            }
            fold_records.append(rec)
            stage1_context_records.append(rec)
        if heldout_cell not in stage2_by_cell:
            continue

        train_stage2 = [row for row in normalized_stage2 if int(row["cell_id"]) != heldout_cell]
        model = CCCVInterval7DCModel._fit_with_stage1_payload(
            train_stage1,
            stage1_payload,
            selection,
            train_stage2,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )
        if heldout_cell in model.stage1_training_cell_ids or heldout_cell in model.stage2_training_cell_ids:
            raise RuntimeError(f"7D-C strict dual LOO included held-out cell {heldout_cell}")
        fold_models[heldout_cell] = model
        context_records: list[dict[str, Any]] = []
        fold_proxy_errors: list[float] = []
        fold_e100_errors: list[float] = []
        inversion_failures = 0
        for normalized_row in stage2_by_cell[heldout_cell]:
            key = (heldout_cell, int(normalized_row["start_rpt_cycle"]))
            source_row = stage2_source_by_key[key]
            source_stage1 = stage1_source_by_key[key]
            pred_anchors = np.asarray(
                model.predict_stage2_delta_q_sim_ah(normalized_row["features"], u=anchor_us),
                dtype=np.float64,
            )
            actual_anchors = np.asarray(normalized_row["delta_q_sim_ah"], dtype=np.float64)
            proxy_mae = float(np.mean(np.abs(pred_anchors - actual_anchors)))
            stage2_proxy_errors.append(proxy_mae * 1000.0)
            stage2_proxy_context_cells.append(heldout_cell)
            fold_proxy_errors.append(proxy_mae * 1000.0)
            context_rec: dict[str, Any] = {
                "cell_id": heldout_cell,
                "start_rpt_cycle": key[1],
                "roster_groups": list(source_row.get("roster_groups", ())),
                "actual_delta_q_sim_ah": actual_anchors.tolist(),
                "predicted_delta_q_sim_ah": pred_anchors.tolist(),
                "stage2_proxy_mae_mAh": float(proxy_mae * 1000.0),
            }
            try:
                prediction = model.predict(
                    source_stage1.get("features_23", source_stage1.get("features")),
                    stage2_features=normalized_row["features"],
                    m1_e0_ah=float(normalized_row["m1_e0_ah"]),
                )
                actual_delta_at_u = float(np.interp(
                    float(prediction["u_clamped"]), anchor_us, actual_anchors
                ))
                actual_e100_ah = float(
                    float(normalized_row["m1_e0_ah"])
                    + actual_delta_at_u
                    - float(normalized_row["delta_q_obs_ah"])
                )
                error_mah = actual_e100_ah * 1000.0
                context_rec.update({
                    "prediction": prediction,
                    "interpolated_actual_delta_q_sim_ah": actual_delta_at_u,
                    "actual_e100_ah": actual_e100_ah,
                    "actual_e100_mAh": error_mah,
                })
                fold_e100_errors.append(error_mah)
                e100_errors.append(error_mah)
                e100_cells.append(heldout_cell)
            except ValueError as exc:
                if not str(exc).startswith("Stage-2 quadratic must be strictly decreasing on [0, 1]"):
                    raise
                inversion_failures += 1
                context_rec["inversion_error"] = str(exc)
            context_records.append(context_rec)
            double_loo_contexts.append(context_rec)
        double_loo_folds.append({
            "heldout_cell_id": heldout_cell,
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_heldout_excluded": heldout_cell not in model.stage1_training_cell_ids,
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_heldout_excluded": heldout_cell not in model.stage2_training_cell_ids,
            "stage1_selected_params": dict(selection["selected_params"]),
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_proxy_mae_mAh": float(np.mean(fold_proxy_errors)) if fold_proxy_errors else None,
            "inversion_failure_count": inversion_failures,
            "contexts": context_records,
        })

    p1_records = [row for row in double_loo_contexts if "p1_6" in row.get("roster_groups", ())]
    p1_errors = [float(row["actual_e100_mAh"]) for row in p1_records if "actual_e100_mAh" in row]
    p1_cells = [int(row["cell_id"]) for row in p1_records if "actual_e100_mAh" in row]
    all_proxy_metrics = _error_metrics_mah(stage2_proxy_errors, stage2_proxy_context_cells)
    e100_metrics = _error_metrics_mah(e100_errors, e100_cells)
    p1_metrics = _error_metrics_mah(p1_errors, p1_cells)
    result: dict[str, Any] = {
        "model_kind": MODEL_KIND_7DC,
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "stage1_loo": {
            **_error_metrics_mah(stage1_errors, stage1_error_cells),
            "cell_count": len(stage1_cells),
            "folds": [
                {
                    "heldout_cell_id": cell_id,
                    "stage1_training_cell_count": len(stage1_models[cell_id][0].get("training_cell_ids", ()))
                    if "training_cell_ids" in stage1_models[cell_id][0]
                    else len(stage1_cells) - 1,
                    "selected_params": dict(stage1_models[cell_id][1]["selected_params"]),
                }
                for cell_id in stage1_cells
            ],
            "contexts": stage1_context_records,
        },
        "stage2_loo": {
            **all_proxy_metrics,
            "cell_count": len(stage2_cells),
            "anchor_count_per_context": len(ANCHOR_D_SEI_LOG10),
            "mae_lt_1p5_mAh": bool(all_proxy_metrics["mae_mah"] is not None and all_proxy_metrics["mae_mah"] < 1.5),
        },
        "strict_double_loo": {
            "n_contexts": len(normalized_stage2),
            "n_cells": len(stage2_cells),
            "fold_count": len(double_loo_folds),
            "stage1_and_stage2_both_exclude_heldout": all(
                row["stage1_heldout_excluded"] and row["stage2_heldout_excluded"]
                for row in double_loo_folds
            ),
            "e100_interval_weighted": e100_metrics,
            "e100_cell_weighted_mae_mAh": e100_metrics["cell_weighted_mae_mah"],
            "saturated_count": sum(
                bool(row.get("prediction", {}).get("saturated")) for row in double_loo_contexts
            ),
            "sat_upper_count": sum(
                row.get("prediction", {}).get("saturation_side") == "upper" for row in double_loo_contexts
            ),
            "sat_lower_count": sum(
                row.get("prediction", {}).get("saturation_side") == "lower" for row in double_loo_contexts
            ),
            "inversion_failure_count": sum(int(row["inversion_failure_count"]) for row in double_loo_folds),
            "all_inversion_contexts_strictly_monotone": all(
                int(row["inversion_failure_count"]) == 0 for row in double_loo_folds
            ),
            "folds": double_loo_folds,
            "contexts": double_loo_contexts,
            "p1_6": {
                **p1_metrics,
                "n_contexts": len(p1_records),
                "intervals": p1_records,
            },
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if return_models:
        result["_fold_models"] = fold_models
    return result


def evaluate_7dd_loo_folds(
    stage1_rows: Sequence[Mapping[str, Any]],
    stage2_contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = STAGE2_7DD_LAMBDAS,
    stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
    return_models: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage-1 cell LOO and strict dual LOO on the six-anchor dev pool."""
    normalized_stage1 = _normalize_7dc_stage1_rows(stage1_rows)
    normalized_stage2 = _normalize_stage2_contexts_7dd(stage2_contexts)
    stage1_cells = sorted({int(row["cell_id"]) for row in normalized_stage1})
    stage2_cells = sorted({int(row["cell_id"]) for row in normalized_stage2})
    if len(stage1_cells) != 57 or len(normalized_stage1) != 170:
        raise ValueError(
            f"7D-D Stage-1 LOO requires 57 development cells and 170 intervals, got {len(stage1_cells)} cells / {len(normalized_stage1)} intervals"
        )
    if len(stage2_cells) != 18 or len(normalized_stage2) != 30:
        raise ValueError("7D-D Stage-2 LOO requires 18 development cells and 30 contexts")
    stage1_source_by_key = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in stage1_rows
    }
    stage2_source_by_key = {
        (int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in stage2_contexts
    }
    stage2_by_cell: dict[int, list[dict[str, Any]]] = {}
    for row in normalized_stage2:
        stage2_by_cell.setdefault(int(row["cell_id"]), []).append(row)
    anchor_us = np.asarray(
        [extended_dsei_log10_to_u(value) for value in EXTENDED_ANCHOR_D_SEI_LOG10],
        dtype=np.float64,
    )
    in_prior_anchor_indices = [
        index for index, value in enumerate(EXTENDED_ANCHOR_D_SEI_LOG10)
        if value <= REGISTERED_LI2025_D_SEI_UPPER_LOG10
    ]

    stage1_errors: list[float] = []
    stage1_error_cells: list[int] = []
    stage1_context_records: list[dict[str, Any]] = []
    stage1_models: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    fold_models: dict[int, CCCVInterval7DDModel] = {}
    six_anchor_errors: list[float] = []
    six_anchor_cells: list[int] = []
    four_anchor_errors: list[float] = []
    four_anchor_cells: list[int] = []
    e100_errors: list[float] = []
    e100_cells: list[int] = []
    double_loo_contexts: list[dict[str, Any]] = []
    double_loo_folds: list[dict[str, Any]] = []

    for heldout_cell in stage1_cells:
        train_stage1 = [row for row in normalized_stage1 if int(row["cell_id"]) != heldout_cell]
        heldout_stage1 = [row for row in normalized_stage1 if int(row["cell_id"]) == heldout_cell]
        stage1_payload, selection = _fit_stage1_7dc_extra_trees(train_stage1)
        stage1_models[heldout_cell] = (stage1_payload, selection)
        for normalized_row in heldout_stage1:
            key = (heldout_cell, int(normalized_row["start_rpt_cycle"]))
            source_row = stage1_source_by_key[key]
            features = normalized_row["features"]
            predicted_residual = _predict_extra_trees_scalar(stage1_payload, features)
            prior_fade_ah = float(
                features[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            )
            predicted_delta = float(predicted_residual - prior_fade_ah)
            actual_delta = float(source_row["delta_q_obs_ah"])
            error_mah = (predicted_delta - actual_delta) * 1000.0
            stage1_errors.append(error_mah)
            stage1_error_cells.append(heldout_cell)
            stage1_context_records.append({
                "cell_id": heldout_cell,
                "start_rpt_cycle": key[1],
                "actual_delta_q_obs_ah": actual_delta,
                "predicted_residual_ah": float(predicted_residual),
                "prior_fade_ah": prior_fade_ah,
                "predicted_delta_q_obs_ah": predicted_delta,
                "error_mAh": float(error_mah),
            })
        if heldout_cell not in stage2_by_cell:
            continue

        train_stage2 = [row for row in normalized_stage2 if int(row["cell_id"]) != heldout_cell]
        model = CCCVInterval7DDModel._fit_with_stage1_payload(
            train_stage1,
            stage1_payload,
            selection,
            train_stage2,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )
        if heldout_cell in model.stage1_training_cell_ids or heldout_cell in model.stage2_training_cell_ids:
            raise RuntimeError(f"7D-D strict dual LOO included held-out cell {heldout_cell}")
        fold_models[heldout_cell] = model
        context_records: list[dict[str, Any]] = []
        fold_six_anchor_errors: list[float] = []
        fold_four_anchor_errors: list[float] = []
        inversion_failures = 0
        for normalized_row in stage2_by_cell[heldout_cell]:
            key = (heldout_cell, int(normalized_row["start_rpt_cycle"]))
            source_row = stage2_source_by_key[key]
            source_stage1 = stage1_source_by_key[key]
            predicted_anchors = np.asarray(
                model.predict_stage2_delta_q_sim_ah(normalized_row["features"], u=anchor_us),
                dtype=np.float64,
            )
            actual_anchors = np.asarray(normalized_row["delta_q_sim_ah"], dtype=np.float64)
            six_mae_mah = float(np.mean(np.abs(predicted_anchors - actual_anchors)) * 1000.0)
            four_mae_mah = float(
                np.mean(np.abs(
                    predicted_anchors[in_prior_anchor_indices]
                    - actual_anchors[in_prior_anchor_indices]
                )) * 1000.0
            )
            six_anchor_errors.append(six_mae_mah)
            six_anchor_cells.append(heldout_cell)
            four_anchor_errors.append(four_mae_mah)
            four_anchor_cells.append(heldout_cell)
            fold_six_anchor_errors.append(six_mae_mah)
            fold_four_anchor_errors.append(four_mae_mah)
            context_rec: dict[str, Any] = {
                "cell_id": heldout_cell,
                "start_rpt_cycle": key[1],
                "roster_groups": list(source_row.get("roster_groups", ())),
                "actual_delta_q_sim_ah": actual_anchors.tolist(),
                "predicted_delta_q_sim_ah": predicted_anchors.tolist(),
                "stage2_proxy_6_anchor_mae_mAh": six_mae_mah,
                "stage2_proxy_4_anchor_in_prior_mae_mAh": four_mae_mah,
            }
            try:
                prediction = model.predict(
                    source_stage1.get("features_23", source_stage1.get("features")),
                    stage2_features=normalized_row["features"],
                    m1_e0_ah=float(normalized_row["m1_e0_ah"]),
                )
                actual_delta_at_u = float(np.interp(
                    float(prediction["u_ext"]), anchor_us, actual_anchors
                ))
                actual_e100_ah = float(
                    float(normalized_row["m1_e0_ah"])
                    + actual_delta_at_u
                    - float(normalized_row["delta_q_obs_ah"])
                )
                error_mah = actual_e100_ah * 1000.0
                context_rec.update({
                    "prediction": prediction,
                    "interpolated_actual_delta_q_sim_ah": actual_delta_at_u,
                    "actual_e100_ah": actual_e100_ah,
                    "actual_e100_mAh": error_mah,
                })
                e100_errors.append(error_mah)
                e100_cells.append(heldout_cell)
            except ValueError as exc:
                if not str(exc).startswith("Stage-2 cubic must be strictly decreasing on [0, 1]"):
                    raise
                inversion_failures += 1
                context_rec["inversion_error"] = str(exc)
            context_records.append(context_rec)
            double_loo_contexts.append(context_rec)
        double_loo_folds.append({
            "heldout_cell_id": heldout_cell,
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_heldout_excluded": heldout_cell not in model.stage1_training_cell_ids,
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_heldout_excluded": heldout_cell not in model.stage2_training_cell_ids,
            "stage1_selected_params": dict(selection["selected_params"]),
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_proxy_6_anchor_mae_mAh": float(np.mean(fold_six_anchor_errors)),
            "stage2_proxy_4_anchor_in_prior_mae_mAh": float(np.mean(fold_four_anchor_errors)),
            "inversion_failure_count": inversion_failures,
            "contexts": context_records,
        })

    stage2_6_metrics = _error_metrics_mah(six_anchor_errors, six_anchor_cells)
    stage2_4_metrics = _error_metrics_mah(four_anchor_errors, four_anchor_cells)
    e100_metrics = _error_metrics_mah(e100_errors, e100_cells)
    p1_records = [row for row in double_loo_contexts if "p1_6" in row.get("roster_groups", ())]
    p1_e100_records = [row for row in p1_records if "actual_e100_mAh" in row]
    p1_e100_metrics = _error_metrics_mah(
        [float(row["actual_e100_mAh"]) for row in p1_e100_records],
        [int(row["cell_id"]) for row in p1_e100_records],
    )
    result: dict[str, Any] = {
        "model_kind": MODEL_KIND_7DD,
        "dev_cells_only": True,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "stage1_loo": {
            **_error_metrics_mah(stage1_errors, stage1_error_cells),
            "cell_count": len(stage1_cells),
            "interval_count": len(normalized_stage1),
            "folds": [
                {
                    "heldout_cell_id": cell_id,
                    "stage1_training_cell_count": len(stage1_cells) - 1,
                    "selected_params": dict(stage1_models[cell_id][1]["selected_params"]),
                }
                for cell_id in stage1_cells
            ],
            "contexts": stage1_context_records,
        },
        "stage2_loo_6_anchor": {
            **stage2_6_metrics,
            "cell_count": len(stage2_cells),
            "anchor_count_per_context": len(EXTENDED_ANCHOR_D_SEI_LOG10),
        },
        "stage2_loo_4_anchor_in_prior": {
            **stage2_4_metrics,
            "cell_count": len(stage2_cells),
            "anchor_count_per_context": len(in_prior_anchor_indices),
            "anchor_d_sei_log10": [EXTENDED_ANCHOR_D_SEI_LOG10[index] for index in in_prior_anchor_indices],
        },
        "strict_double_loo": {
            "n_contexts": len(normalized_stage2),
            "n_cells": len(stage2_cells),
            "fold_count": len(double_loo_folds),
            "stage1_and_stage2_both_exclude_heldout": all(
                row["stage1_heldout_excluded"] and row["stage2_heldout_excluded"]
                for row in double_loo_folds
            ),
            "e100_interval_weighted": e100_metrics,
            "e100_cell_weighted_mae_mAh": e100_metrics["cell_weighted_mae_mah"],
            "saturated_count": sum(
                bool(row.get("prediction", {}).get("saturated")) for row in double_loo_contexts
            ),
            "sat_upper_count": sum(
                row.get("prediction", {}).get("saturation_side") == "upper"
                for row in double_loo_contexts
            ),
            "sat_lower_count": sum(
                row.get("prediction", {}).get("saturation_side") == "lower"
                for row in double_loo_contexts
            ),
            "outside_registered_li2025_prior_count": sum(
                bool(row.get("prediction", {}).get("outside_registered_li2025_prior"))
                for row in double_loo_contexts
            ),
            "inversion_failure_count": sum(
                int(row["inversion_failure_count"]) for row in double_loo_folds
            ),
            "all_inversion_contexts_strictly_monotone": all(
                int(row["inversion_failure_count"]) == 0 for row in double_loo_folds
            ),
            "stage2_proxy_6_anchor": stage2_6_metrics,
            "stage2_proxy_4_anchor_in_prior": stage2_4_metrics,
            "folds": double_loo_folds,
            "contexts": double_loo_contexts,
            "p1_6": {
                **p1_e100_metrics,
                "n_contexts": len(p1_records),
                "saturated_count": sum(
                    bool(row.get("prediction", {}).get("saturated")) for row in p1_records
                ),
                "outside_registered_li2025_prior_count": sum(
                    bool(row.get("prediction", {}).get("outside_registered_li2025_prior"))
                    for row in p1_records
                ),
                "intervals": p1_records,
            },
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if return_models:
        result["_fold_models"] = fold_models
    return result


def load_cccv_interval_7d_model(
    path: str | Path,
) -> CCCVInterval7DModel | CCCVInterval7DBModel | CCCVInterval7DCModel | CCCVInterval7DDModel | CCCVInterval7DEModel:
    """Load legacy v1, 7D-B/C/D, or causal online 7D-E models."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("CCCV interval 7D model JSON must be an object")
    kind = payload.get("model_kind")
    if kind == MODEL_KIND_7DC:
        return CCCVInterval7DCModel.from_dict(payload)
    if kind == MODEL_KIND_7DD:
        return CCCVInterval7DDModel.from_dict(payload)
    if kind == MODEL_KIND_7DE:
        return CCCVInterval7DEModel.from_dict(payload)
    if kind == MODEL_KIND_7DB:
        return CCCVInterval7DBModel.from_dict(payload)
    if kind == MODEL_KIND:
        return CCCVInterval7DModel.from_dict(payload)
    raise ValueError(f"unsupported CCCV interval 7D model_kind: {kind!r}")


def evaluate_7db_loo_folds(
    stage1_rows: Sequence[Mapping[str, Any]],
    stage2_contexts: Sequence[Mapping[str, Any]],
    *,
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    stage1_skipped_intervals: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Strict leave-one-cell-out evaluation excluding held-out cell from BOTH Stage 1 & Stage 2."""
    s2_rows = _normalize_stage2_contexts(stage2_contexts)
    cell_ids = sorted({int(r["cell_id"]) for r in s2_rows})
    if len(cell_ids) < 3:
        raise ValueError("7D-B leave-one-cell-out evaluation requires at least three Stage-2 cells")
    anchor_us = np.asarray([dsei_log10_to_u(d) for d in ANCHOR_D_SEI_LOG10], dtype=np.float64)
    folds: list[dict[str, Any]] = []
    cell_sim_maes: list[float] = []
    cell_e100_interp_abs: list[float] = []
    all_negative_slope = True
    for heldout_cell in cell_ids:
        tr_s1 = [r for r in stage1_rows if int(r["cell_id"]) != heldout_cell]
        tr_s2 = [r for r in s2_rows if int(r["cell_id"]) != heldout_cell]
        val_s2 = [r for r in s2_rows if int(r["cell_id"]) == heldout_cell]
        model = CCCVInterval7DBModel.fit(
            tr_s1,
            tr_s2,
            lambdas=lambdas,
            stage1_skipped_intervals=stage1_skipped_intervals,
        )
        if model.stage2_slope_b_ah >= 0.0:
            all_negative_slope = False
        fold_sim_maes: list[float] = []
        fold_e100_abs: list[float] = []
        ctx_records: list[dict[str, Any]] = []
        for row in val_s2:
            pred_anchors = np.asarray(
                model.predict_stage2_delta_q_sim_ah(row["features"], u=anchor_us),
                dtype=np.float64,
            )
            sim_mae_ah = float(np.mean(np.abs(pred_anchors - row["delta_q_sim_ah"])))
            fold_sim_maes.append(sim_mae_ah)
            ctx_rec: dict[str, Any] = {
                "start_rpt_cycle": int(row["start_rpt_cycle"]),
                "actual_delta_q_sim_ah": row["delta_q_sim_ah"].tolist(),
                "predicted_delta_q_sim_ah": pred_anchors.tolist(),
                "stage2_sim_mae_ah": sim_mae_ah,
            }
            if "m1_e0_ah" in row:
                pred = model.predict(row["features"], m1_e0_ah=float(row["m1_e0_ah"]))
                ctx_rec["prediction"] = pred
                if "delta_q_obs_ah" in row:
                    # Piecewise linear interpolation in u across the 4 actual anchors
                    u_c = float(pred["u_clamped"])
                    actual_dq_interp = float(np.interp(u_c, anchor_us, row["delta_q_sim_ah"]))
                    e100_interp_ah = float(row["m1_e0_ah"] + actual_dq_interp - row["delta_q_obs_ah"])
                    ctx_rec["interpolated_actual_delta_q_sim_ah"] = actual_dq_interp
                    ctx_rec["interpolated_e100_ah"] = e100_interp_ah
                    ctx_rec["interpolated_e100_mAh"] = float(e100_interp_ah * 1000.0)
                    fold_e100_abs.append(abs(e100_interp_ah))
            ctx_records.append(ctx_rec)
        cell_sim_mae = float(np.mean(fold_sim_maes))
        cell_sim_maes.append(cell_sim_mae)
        if fold_e100_abs:
            cell_e100_interp_abs.append(float(np.mean(fold_e100_abs)))
        folds.append({
            "heldout_cell_id": heldout_cell,
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_heldout_excluded": heldout_cell not in model.stage1_training_cell_ids,
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_heldout_excluded": heldout_cell not in model.stage2_training_cell_ids,
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_slope_b_ah": model.stage2_slope_b_ah,
            "stage2_sim_mae_ah": cell_sim_mae,
            "stage2_sim_mae_mAh": float(cell_sim_mae * 1000.0),
            "contexts": ctx_records,
        })
    mean_sim_mae_ah = float(np.mean(cell_sim_maes))
    return {
        "model_kind": MODEL_KIND_7DB,
        "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
        "folds": folds,
        "stage2_cell_weighted_sim_mae_ah": mean_sim_mae_ah,
        "stage2_cell_weighted_sim_mae_mAh": float(mean_sim_mae_ah * 1000.0),
        "stage2_sim_mae_lt_5mah": bool(mean_sim_mae_ah < 0.005),
        "all_folds_negative_slope": bool(all_negative_slope),
        "cell_weighted_interpolated_e100_mae_ah": (
            float(np.mean(cell_e100_interp_abs)) if cell_e100_interp_abs else None
        ),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


__all__ = [
    "ANCHOR_D_SEI_LOG10",
    "ANCHOR_GRID_7DB",
    "ANCHOR_GRID_7DB_SHA256",
    "ANCHOR_GRID_7DD",
    "ANCHOR_GRID_7DD_SHA256",
    "BASE_SEVEN_D_LOG10",
    "CANDIDATE_GRID",
    "CANDIDATE_GRID_SHA256",
    "CCCVInterval7DBModel",
    "CCCVInterval7DCModel",
    "CCCVInterval7DDModel",
    "CCCVInterval7DEModel",
    "CCCVInterval7DModel",
    "DEFAULT_LAMBDAS",
    "FEATURE_NAMES",
    "MODEL_FILENAME",
    "MODEL_KIND",
    "MODEL_KIND_7DB",
    "MODEL_KIND_7DC",
    "MODEL_KIND_7DD",
    "MODEL_KIND_7DE",
    "RPT100_ANCHOR_D_SEI_LOG10",
    "RPT100_STAGE2_FEATURE_NAMES",
    "RPT100_STAGE2_LAMBDA",
    "EXTENDED_ANCHOR_D_SEI_LOG10",
    "EXTENDED_D_SEI_BOUNDS_LOG10",
    "REGISTERED_LI2025_D_SEI_UPPER_LOG10",
    "STAGE2_7DD_LAMBDAS",
    "STAGE1_FEATURE_NAMES",
    "STAGE1_7DC_FEATURE_NAMES",
    "STAGE1_7DE_ONLINE_K50_FEATURE_NAMES",
    "PARABOLIC_SEI_Q0_AH_7DE",
    "STAGE1_GBR_PARAMS",
    "cross_cell_constant_baseline",
    "compute_cccv_7dc_start_features_from_history",
    "compute_cccv_7de_online_features_from_history",
    "compute_cccv_7de_rpt100_features_from_history",
    "dsei_log10_to_u",
    "extended_dsei_log10_to_u",
    "evaluate_7db_loo_folds",
    "evaluate_7dc_loo_folds",
    "evaluate_7dd_loo_folds",
    "evaluate_loo_folds",
    "extract_cccv_7dc_start_features",
    "extract_cccv_7de_online_features",
    "extract_cccv_7de_online_k20_features",
    "extract_cccv_7de_rpt100_features",
    "parabolic_sei_forward_remaining_fade_ah",
    "parabolic_sei_required_static_fade_ah",
    "extract_cccv_7d_start_features",
    "load_cccv_interval_7d_model",
    "load_development_experimental_fade_dataset_7dc",
    "load_development_experimental_fade_dataset",
    "u_to_dsei_log10",
    "u_ext_to_dsei_log10",
]
