"""Fit a development-only, zero-leakage 7D predictor for Joule MSCC intervals."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identification_7d.prior import PARAMETER_ORDER, load_li2025_7d_prior


PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_RPTS = (200, 300, 400)
PROTOCOLS = ("M", "D", "H")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _resolve_input(path: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (base / candidate).resolve()


def _validate_output_dir(path: str | Path, *, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"{label} already exists; choose a new output directory: {resolved}")
    return resolved


def _capacity_ah(qv_path: str | Path, *, base: Path = PROJECT_ROOT) -> float:
    path = _resolve_input(qv_path, base=base)
    qv = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(100, 2)
    if not np.isfinite(qv).all():
        raise ValueError(f"non-finite observation Q-V: {path}")
    return float(qv[-1, 0] * 3.5)


def _previous_interval(
    row: Mapping[str, Any],
    intervals: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    cell_id = int(row["cell_id"])
    start = int(row["start_rpt_cycle"])
    matches = [
        candidate
        for candidate in intervals
        if int(candidate["cell_id"]) == cell_id
        and int(candidate["end_rpt_cycle"]) == start
    ]
    if len(matches) > 1:
        raise ValueError(f"multiple adjacent source intervals for cell_{cell_id} RPT{start}")
    return matches[0] if matches else None


def _read_first_series_object(path: Path) -> Mapping[str, Any] | None:
    """Read only ``series[0]`` from a measurement JSON, without consuming later cycles."""
    with path.open("r", encoding="utf-8") as stream:
        token = '"series"'
        window = ""
        while True:
            char = stream.read(1)
            if not char:
                return None
            window = (window + char)[-len(token) :]
            if window == token:
                break
        while True:
            char = stream.read(1)
            if not char:
                return None
            if char == "[":
                break
        while True:
            char = stream.read(1)
            if not char:
                return None
            if not char.isspace():
                if char != "{":
                    return None
                break
        chars = ["{"]
        depth = 1
        in_string = False
        escaped = False
        while depth:
            char = stream.read(1)
            if not char:
                return None
            chars.append(char)
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
        record = json.loads("".join(chars))
    if not isinstance(record, Mapping) or int(record.get("cycle_number", -1)) != 0:
        return None
    return record


def _cycle0_capacity(path: Path) -> float | None:
    record = _read_first_series_object(path)
    if record is None or record.get("status") != "completed":
        return None
    direct = record.get("discharge_capacity_ah")
    if direct is not None and math.isfinite(float(direct)):
        return float(direct)
    repeats = record.get("discharge_capacity_values_ah")
    if isinstance(repeats, list) and repeats:
        values = np.asarray(repeats, dtype=np.float64)
        if np.isfinite(values).all():
            return float(np.median(values))
    return None


def _series_identity(summary_path: Path) -> tuple[int, int] | None:
    inputs_path = summary_path.parent / "inputs.json"
    if inputs_path.is_file():
        inputs = _read_json(inputs_path)
        if "cell_id" in inputs and "start_rpt_cycle" in inputs:
            return int(inputs["cell_id"]), int(inputs["start_rpt_cycle"])
    text = str(summary_path)
    cell = re.search(r"cell[_-](\d+)", text)
    rpt = re.search(r"rpt[_-](\d+)", text)
    if cell and rpt:
        return int(cell.group(1)), int(rpt.group(1))
    return None


def _cycle0_cache(
    cache_dirs: Sequence[Path],
) -> dict[tuple[int, int], tuple[float, str]]:
    records: dict[tuple[int, int], list[tuple[float, str]]] = {}
    paths = sorted(
        {
            path.resolve()
            for directory in cache_dirs
            if directory.exists()
            for path in directory.rglob("capacity_measurement_summary.json")
        }
    )
    for path in paths:
        identity = _series_identity(path)
        if identity is None:
            continue
        capacity = _cycle0_capacity(path)
        if capacity is not None:
            records.setdefault(identity, []).append((capacity, str(path)))
    return {key: sorted(items, key=lambda item: item[1])[0] for key, items in records.items()}


def _load_endpoint_context(
    row: Mapping[str, Any],
    *,
    endpoint_root: Path,
    reload_row: Mapping[str, Any] | None,
    intervals: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    cell_id = int(row["cell_id"])
    start_rpt = int(row["start_rpt_cycle"])
    endpoint_dir = endpoint_root / f"joule_mj1_cell_{cell_id}_rpt_{start_rpt}"
    inputs_path = endpoint_dir / "inputs.json"
    tail_path = endpoint_dir / f"rpt{start_rpt}_tail.json"
    if not inputs_path.is_file() or not tail_path.is_file():
        raise FileNotFoundError(f"missing accepted RPT{start_rpt} start-state inputs or tail for cell_{cell_id}: {endpoint_dir}")
    inputs = _read_json(inputs_path)
    tail = _read_json(tail_path)
    if tail.get("status") != "completed" or tail.get("rpt_status") != "completed":
        raise ValueError(f"incomplete accepted RPT{start_rpt} start-state tail for cell_{cell_id}: {tail_path}")
    draw = inputs.get("draw_start_11d") or {}
    coords = draw.get("sampling_coordinates_11d")
    if not isinstance(coords, list) or len(coords) != 11 or not np.isfinite(np.asarray(coords, dtype=np.float64)).all():
        raise ValueError(f"RPT{start_rpt} start-state input lacks 11 finite 11D coordinates: {inputs_path}")
    coords = list(coords)
    delta = tail.get("corrected_handoff_delta") or {}
    if not isinstance(delta, Mapping):
        raise ValueError(f"RPT{start_rpt} start-state tail lacks corrected handoff deltas: {tail_path}")
    prev = _previous_interval(row, intervals)
    context: dict[str, Any] = {
        "cell_id": cell_id,
        "start_rpt_cycle": start_rpt,
        "source_protocol_code": str(row.get("source_protocol_code", "")),
        "previous_protocol_code": "" if prev is None else str(prev.get("source_protocol_code", "")),
        "q_start_ah": None,
        "reload_error_mah": None,
        "anchor_discharge_capacity_ah": tail.get("anchor_discharge_capacity_ah"),
        "anchor_delta_capacity_ah": tail.get("anchor_delta_capacity_ah"),
        "coords11": coords,
        "handoff_delta": {
            name: delta.get(name)
            for name in ("planar_sei_mol", "crack_sei_mol", "dead_mol")
        },
    }
    if reload_row is not None and reload_row.get("reload_capacity_error_ah") is not None:
        context["reload_error_mah"] = float(reload_row["reload_capacity_error_ah"]) * 1000.0
    context["q_start_ah"] = _capacity_ah(row["start_observation_qv_path"])
    return context


def _state_feature_names() -> list[str]:
    return [
        "q_start_ah",
        "reload_error_mah",
        "anchor_discharge_capacity_ah",
        "anchor_delta_capacity_ah",
        "start_rpt_scaled",
        *[f"coords11_{index}" for index in range(11)],
        "handoff_delta_planar_sei_mol",
        "handoff_delta_crack_sei_mol",
        "handoff_delta_dead_mol",
    ]


def _state_features(context: Mapping[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {
        "q_start_ah": _float_or_nan(context.get("q_start_ah")),
        "reload_error_mah": _float_or_nan(context.get("reload_error_mah")),
        "anchor_discharge_capacity_ah": _float_or_nan(context.get("anchor_discharge_capacity_ah")),
        "anchor_delta_capacity_ah": _float_or_nan(context.get("anchor_delta_capacity_ah")),
        "start_rpt_scaled": float(context.get("start_rpt_cycle", 0)) / 400.0,
    }
    coords = context.get("coords11") or []
    for index in range(11):
        values[f"coords11_{index}"] = _float_or_nan(coords[index] if index < len(coords) else None)
    deltas = context.get("handoff_delta") or {}
    for name in ("planar_sei_mol", "crack_sei_mol", "dead_mol"):
        values[f"handoff_delta_{name}"] = _float_or_nan(deltas.get(name))
    return values


def _float_or_nan(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def _q0_feature_vector(context: Mapping[str, Any]) -> np.ndarray:
    anchor_difference = (
        _float_or_nan(context.get("anchor_discharge_capacity_ah"))
        - _float_or_nan(context.get("anchor_delta_capacity_ah"))
    ) * 1000.0
    values = [
        _float_or_nan(context.get("reload_error_mah")),
        anchor_difference,
        *[_float_or_nan(value) for value in (context.get("coords11") or [None] * 11)],
        *[
            _float_or_nan((context.get("handoff_delta") or {}).get(name))
            for name in ("planar_sei_mol", "crack_sei_mol", "dead_mol")
        ],
    ]
    categorical = []
    for name, options in (
        ("source_protocol_code", PROTOCOLS),
        ("previous_protocol_code", PROTOCOLS),
    ):
        code = str(context.get(name, ""))
        categorical.extend(float(code == option) for option in options)
    stage = int(context.get("start_rpt_cycle", 0))
    categorical.extend(float(stage == option) for option in START_RPTS)
    return np.asarray([*values, *categorical], dtype=np.float64)


def _ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float, *, robust: bool = False) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    active = np.isfinite(x).any(axis=0)
    x = x[:, active]
    medians = np.asarray([np.nanmedian(column) for column in x.T], dtype=np.float64)
    missing = ~np.isfinite(x)
    filled = np.where(missing, medians, x)
    x_mean = filled.mean(axis=0)
    x_scale = filled.std(axis=0)
    x_scale[x_scale < 1e-12] = 1.0
    standardized = (filled - x_mean) / x_scale
    design = np.column_stack([np.ones(len(y)), standardized, missing.astype(np.float64)])
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    weights = np.ones(len(y), dtype=np.float64)
    coef = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(8 if robust else 1):
        lhs = design.T @ (weights[:, None] * design) + penalty
        rhs = design.T @ (weights * y)
        coef = np.linalg.solve(lhs, rhs)
        if robust:
            residual = y - design @ coef
            scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
            if scale <= 1e-12:
                break
            threshold = 1.345 * scale
            abs_residual = np.abs(residual)
            weights = np.minimum(1.0, threshold / np.maximum(abs_residual, 1e-12))
    return {
        "active": active,
        "medians": medians,
        "x_mean": x_mean,
        "x_scale": x_scale,
        "coef": coef,
        "alpha": float(alpha),
    }


def _ridge_predict(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    raw = np.asarray(x, dtype=np.float64)[:, model["active"]]
    missing = ~np.isfinite(raw)
    filled = np.where(missing, model["medians"], raw)
    standardized = (filled - model["x_mean"]) / model["x_scale"]
    design = np.column_stack([np.ones(len(raw)), standardized, missing.astype(np.float64)])
    return design @ model["coef"]


def _obs_group(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return (
        str(row["source_protocol_code"]),
        int(row["start_rpt_cycle"]),
        str(row["previous_protocol_code"]),
    )


def _fit_obs_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    use_previous: bool,
    use_cumulative: bool,
    alpha: float,
) -> dict[str, Any]:
    groups: dict[tuple[str, int, str], list[float]] = {}
    prev_groups: dict[tuple[str, int], list[float]] = {}
    stage_groups: dict[int, list[float]] = {}
    for row in rows:
        groups.setdefault(_obs_group(row), []).append(float(row["delta_q_obs_mah"]))
        prev_groups.setdefault((str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]) - 100), []).append(
            float(row["delta_q_prev_mah"])
        )
        stage_groups.setdefault(int(row["start_rpt_cycle"]), []).append(float(row["q_start_ah"]))
    baseline = {key: float(np.median(values)) for key, values in groups.items()}
    prev_medians = {key: float(np.median(values)) for key, values in prev_groups.items()}
    qstart_medians = {key: float(np.median(values)) for key, values in stage_groups.items()}
    overall = float(np.median([float(row["delta_q_obs_mah"]) for row in rows]))
    features: list[list[float]] = []
    residuals: list[float] = []
    for row in rows:
        x: list[float] = []
        if use_previous:
            key = (str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]) - 100)
            x.append(float(row["delta_q_prev_mah"]) - prev_medians.get(key, float(row["delta_q_prev_mah"])))
        if use_cumulative:
            stage = int(row["start_rpt_cycle"])
            x.append((3.20 - float(row["q_start_ah"])) * 1000.0 - (3.20 - qstart_medians[stage]) * 1000.0)
        features.append(x)
        residuals.append(float(row["delta_q_obs_mah"]) - baseline.get(_obs_group(row), overall))
    ridge = None
    if features and features[0]:
        ridge = _ridge_fit(np.asarray(features), np.asarray(residuals), alpha, robust=True)
    return {
        "baseline": baseline,
        "prev_medians": prev_medians,
        "qstart_medians": qstart_medians,
        "overall": overall,
        "use_previous": use_previous,
        "use_cumulative": use_cumulative,
        "ridge": ridge,
        "alpha": alpha,
    }


def _predict_obs(model: Mapping[str, Any], row: Mapping[str, Any]) -> float:
    prediction = float(model["baseline"].get(_obs_group(row), model["overall"]))
    if model["ridge"] is None:
        return prediction
    features: list[float] = []
    if model["use_previous"]:
        key = (str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]) - 100)
        previous = float(row["delta_q_prev_mah"])
        features.append(previous - model["prev_medians"].get(key, previous))
    if model["use_cumulative"]:
        stage = int(row["start_rpt_cycle"])
        qstart = float(row["q_start_ah"])
        features.append((3.20 - qstart) * 1000.0 - (3.20 - model["qstart_medians"][stage]) * 1000.0)
    return prediction + float(_ridge_predict(model["ridge"], np.asarray([features]))[0])


def _select_obs_model(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    if not rows:
        raise ValueError("no usable development interval rows for observed-capacity model")
    cells = sorted({int(row["cell_id"]) for row in rows})
    variants = ((False, False), (True, False), (True, True))
    candidates: list[tuple[float, bool, bool, float]] = []
    for use_previous, use_cumulative in variants:
        for alpha in RIDGE_ALPHAS if (use_previous or use_cumulative) else (1.0,):
            errors: list[float] = []
            for cell in cells:
                train = [row for row in rows if int(row["cell_id"]) != cell]
                held = [row for row in rows if int(row["cell_id"]) == cell]
                if not train or not held:
                    continue
                model = _fit_obs_model(
                    train,
                    use_previous=use_previous,
                    use_cumulative=use_cumulative,
                    alpha=alpha,
                )
                errors.extend(abs(_predict_obs(model, row) - float(row["delta_q_obs_mah"])) for row in held)
            candidates.append((float(np.mean(errors)), use_previous, use_cumulative, alpha))
    cv_mae, use_previous, use_cumulative, alpha = min(candidates, key=lambda item: (item[0], item[1], item[2], item[3]))
    model = _fit_obs_model(rows, use_previous=use_previous, use_cumulative=use_cumulative, alpha=alpha)
    return model, {
        "method": "stage_protocol_median_plus_huber_ridge_shrinkage",
        "selected_features": [
            name
            for enabled, name in (
                (use_previous, "delta_q_prev_minus_stage_protocol_median_mah"),
                (use_cumulative, "(3.20-Q_start)_minus_stage_median_mah"),
            )
            if enabled
        ],
        "alpha": alpha,
        "loo_cell_count": len(cells),
        "loo_cv_mae_mah": cv_mae,
        "training_interval_count": len(rows),
    }


def _response_raw_features(
    theta: Sequence[float],
    context: Mapping[str, Any],
    *,
    degree: int,
    prior: Sequence[Any],
) -> np.ndarray:
    return _response_feature_matrix(np.asarray([theta], dtype=np.float64), context, degree=degree, prior=prior)[0]


def _response_feature_matrix(
    theta: np.ndarray,
    context: Mapping[str, Any],
    *,
    degree: int,
    prior: Sequence[Any],
) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float64)
    center = np.asarray([item.mode for item in prior], dtype=np.float64)
    half_range = np.asarray([(item.upper - item.lower) / 2.0 for item in prior], dtype=np.float64)
    scaled = (theta - center) / half_range
    parts = [scaled]
    if degree >= 2:
        sei_drive = scaled[:, 0] - scaled[:, 1]
        parts.append(np.column_stack([sei_drive, sei_drive**2, scaled[:, 0] ** 2, scaled[:, 1] ** 2, scaled[:, 0] * scaled[:, 1]]))
    if degree >= 3:
        parts.append(scaled[:, 2:] ** 2)
    state = _state_features(context)
    state_values = np.asarray([state[name] for name in _state_feature_names()], dtype=np.float64)
    categorical = []
    for name, options in (
        ("source_protocol_code", PROTOCOLS),
        ("previous_protocol_code", PROTOCOLS),
    ):
        code = str(context.get(name, ""))
        categorical.extend(float(code == option) for option in options)
    stage = int(context.get("start_rpt_cycle", 0))
    categorical.extend(float(stage == option) for option in START_RPTS)
    repeated_state = np.broadcast_to(state_values, (len(theta), len(state_values)))
    repeated_categorical = np.broadcast_to(np.asarray(categorical, dtype=np.float64), (len(theta), len(categorical)))
    return np.column_stack([*parts, repeated_state, repeated_categorical])


def _fit_response_model(rows: Sequence[Mapping[str, Any]], *, degree: int, alpha: float, prior: Sequence[Any]) -> dict[str, Any]:
    x = np.asarray([_response_raw_features(row["theta_log10"], row["context"], degree=degree, prior=prior) for row in rows])
    y = np.asarray([float(row["dq_sim_mah"]) for row in rows], dtype=np.float64)
    return _ridge_fit(x, y, alpha)


def _predict_response(model: Mapping[str, Any], theta: Sequence[float], context: Mapping[str, Any], *, degree: int, prior: Sequence[Any]) -> float:
    x = _response_raw_features(theta, context, degree=degree, prior=prior)
    return float(_ridge_predict(model, np.asarray([x]))[0])


def _select_response_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    prior: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not rows:
        raise ValueError("no usable development P2D training particles")
    pools = sorted({str(row["pool_dir"]) for row in rows})
    candidates: list[tuple[float, int, float]] = []
    for degree in (1, 2, 3):
        for alpha in RIDGE_ALPHAS:
            pool_errors: list[float] = []
            for pool in pools:
                train = [row for row in rows if str(row["pool_dir"]) != pool]
                held = [row for row in rows if str(row["pool_dir"]) == pool]
                if not train or not held:
                    continue
                model = _fit_response_model(train, degree=degree, alpha=alpha, prior=prior)
                errors: list[float] = []
                for row in held:
                    pred = _predict_response(model, row["theta_log10"], row["context"], degree=degree, prior=prior)
                    errors.append(abs(pred - float(row["dq_sim_mah"])))
                pool_errors.append(float(np.mean(errors)))
            candidates.append((float(np.mean(pool_errors)), degree, alpha))
    cv_mae, degree, alpha = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    model = _fit_response_model(rows, degree=degree, alpha=alpha, prior=prior)
    return model, {
        "method": "development_particle_ridge_response_surface",
        "sei_growth_terms": ["(scaled_log10_D_sei-scaled_log10_V_sei)", "sei_drive_squared"],
        "polynomial_degree": degree,
        "alpha": alpha,
        "loo_pool_count": len(pools),
        "loo_grouping": "pool_dir",
        "loo_cv_pool_mae_mah": cv_mae,
        "training_particle_count": len(rows),
    }


def _triangular_sample(prior: Sequence[Any], *, n_samples: int = 32768, seed: int = 762031) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random((n_samples, len(prior)))
    values = np.empty_like(u)
    for index, item in enumerate(prior):
        lower, mode, upper = float(item.lower), float(item.mode), float(item.upper)
        split = (mode - lower) / (upper - lower)
        left = u[:, index] < split
        values[left, index] = lower + np.sqrt(u[left, index] * (upper - lower) * (mode - lower))
        values[~left, index] = upper - np.sqrt((1.0 - u[~left, index]) * (upper - lower) * (upper - mode))
    return values


def _triangular_log_density(theta: np.ndarray, prior: Sequence[Any]) -> np.ndarray:
    log_density = np.zeros(len(theta), dtype=np.float64)
    for index, item in enumerate(prior):
        lower, mode, upper = float(item.lower), float(item.mode), float(item.upper)
        x = theta[:, index]
        density = np.where(
            x <= mode,
            2.0 * (x - lower) / ((upper - lower) * (mode - lower)),
            2.0 * (upper - x) / ((upper - lower) * (upper - mode)),
        )
        log_density += np.log(np.maximum(density, 1e-300))
    return log_density


def _invert_response(
    model: Mapping[str, Any],
    context: Mapping[str, Any],
    target_dq_mah: float,
    *,
    degree: int,
    prior: Sequence[Any],
) -> tuple[list[float], float]:
    candidates = _triangular_sample(prior)
    bounds = np.asarray([[item.lower, item.upper] for item in prior], dtype=np.float64)
    if np.any(candidates < bounds[:, 0]) or np.any(candidates > bounds[:, 1]):
        raise ValueError("inverse-search draw escaped the registered 7D prior support")
    features = _response_feature_matrix(candidates, context, degree=degree, prior=prior)
    responses = _ridge_predict(model, features)
    abs_error = np.abs(responses - float(target_dq_mah))
    log_density = _triangular_log_density(candidates, prior)
    selected = min(range(len(candidates)), key=lambda index: (abs_error[index], -log_density[index], index))
    return candidates[selected].tolist(), float(responses[selected])


def _load_inputs(
    roster_path: Path,
    endpoint_reload_summary_path: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    roster_payload = _read_json(roster_path)
    intervals = [dict(row) for row in roster_payload["intervals"]]
    reload_payload = _read_json(endpoint_reload_summary_path)
    reload_rows = {
        (int(row["cell_id"]), int(row["rpt_cycle"])): dict(row)
        for row in reload_payload.get("rows", [])
    }
    return intervals, reload_rows


def _observed_training_rows(
    intervals: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    capacities: dict[tuple[int, int], float | None] = {}
    dev_rows = [
        row
        for row in intervals
        if str(row.get("cell_split", row.get("split"))) == "development"
        and int(row["start_rpt_cycle"]) in START_RPTS
    ]
    for row in intervals:
        if str(row.get("cell_split", row.get("split"))) != "development":
            continue
        key = (int(row["cell_id"]), int(row["start_rpt_cycle"]))
        if key not in capacities:
            try:
                capacities[key] = _capacity_ah(row["start_observation_qv_path"])
            except (OSError, ValueError, KeyError):
                capacities[key] = None
        end_key = (int(row["cell_id"]), int(row["end_rpt_cycle"]))
        if end_key not in capacities:
            try:
                capacities[end_key] = _capacity_ah(row["end_observation_qv_path"])
            except (OSError, ValueError, KeyError):
                capacities[end_key] = None
    rows: list[dict[str, Any]] = []
    for row in dev_rows:
        cell_id = int(row["cell_id"])
        start = int(row["start_rpt_cycle"])
        prev = _previous_interval(row, intervals)
        q_start = capacities.get((cell_id, start))
        q_end = capacities.get((cell_id, int(row["end_rpt_cycle"])))
        q_prev = None if prev is None else capacities.get((cell_id, int(prev["start_rpt_cycle"])))
        if q_start is None or q_end is None:
            continue
        previous_code = "" if prev is None else str(prev.get("source_protocol_code", ""))
        rows.append(
            {
                "cell_id": cell_id,
                "start_rpt_cycle": start,
                "source_protocol_code": str(row.get("source_protocol_code", "")),
                "previous_protocol_code": previous_code,
                "q_start_ah": q_start,
                "delta_q_obs_mah": (q_start - q_end) * 1000.0,
                "delta_q_prev_mah": (
                    (float(q_prev) - q_start) * 1000.0 if q_prev is not None else float("nan")
                ),
            }
        )
    # Missing RPT100 capacity uses the development median for the same preceding protocol stage.
    fallback: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if math.isfinite(float(row["delta_q_prev_mah"])):
            fallback.setdefault((str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]) - 100), []).append(
                float(row["delta_q_prev_mah"])
            )
    medians = {key: float(np.median(values)) for key, values in fallback.items()}
    overall = float(np.median([row["delta_q_obs_mah"] for row in rows])) if rows else 0.0
    for row in rows:
        if not math.isfinite(float(row["delta_q_prev_mah"])):
            key = (str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]) - 100)
            row["delta_q_prev_mah"] = medians.get(key, overall)
    return rows


def _load_response_training(
    diagnostic_root: Path,
    *,
    endpoint_root: Path,
    reload_rows: Mapping[tuple[int, int], Mapping[str, Any]],
    intervals: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pool_paths = sorted(
        path
        for path in diagnostic_root.glob("*n8_s44*")
        if path.is_dir() and (path / "candidate_roster.json").is_file() and (path / "fit_replay_summary.json").is_file()
    )
    training: list[dict[str, Any]] = []
    pool_metadata: list[dict[str, Any]] = []
    excluded = 0
    for pool_path in pool_paths:
        candidate_roster = _read_json(pool_path / "candidate_roster.json")
        if candidate_roster.get("cell_split") != "development":
            continue
        interval = candidate_roster.get("interval")
        if not isinstance(interval, Mapping):
            continue
        if int(interval["start_rpt_cycle"]) not in START_RPTS:
            continue
        # Validation/test fit summaries are never opened: split is checked first in candidate_roster.
        summary = _read_json(pool_path / "fit_replay_summary.json")
        cell_id = int(interval["cell_id"])
        start = int(interval["start_rpt_cycle"])
        key = (cell_id, start)
        context = _load_endpoint_context(
            interval,
            endpoint_root=endpoint_root,
            reload_row=reload_rows.get(key),
            intervals=intervals,
        )
        usable = 0
        for row in summary.get("rows", []):
            q0, q100 = _float_or_nan(row.get("q0_ah")), _float_or_nan(row.get("q100_ah"))
            theta = row.get("theta_log10")
            if (
                row.get("status") != "completed"
                or row.get("attempt_terminal") is not True
                or not np.isfinite([q0, q100]).all()
                or not isinstance(theta, list)
                or len(theta) != 7
                or not np.isfinite(np.asarray(theta, dtype=np.float64)).all()
            ):
                excluded += 1
                continue
            training.append(
                {
                    "pool_dir": pool_path.name,
                    "cell_id": cell_id,
                    "start_rpt": start,
                    "candidate_id": int(row["candidate_id"]),
                    "theta_log10": [float(value) for value in theta],
                    "q0_ah": q0,
                    "q100_ah": q100,
                    "dq_sim_mah": (q0 - q100) * 1000.0,
                    "context": context,
                    "result_dir": row.get("result_dir"),
                }
            )
            usable += 1
        pool_metadata.append(
            {
                "pool_dir": pool_path.name,
                "cell_id": cell_id,
                "start_rpt": start,
                "candidate_count": len(summary.get("rows", [])),
                "training_particle_count": usable,
            }
        )
    if not training:
        raise ValueError(f"no development n8_s44 particles found beneath {diagnostic_root}")
    training.sort(key=lambda row: (row["pool_dir"], row["candidate_id"]))
    pool_metadata.sort(key=lambda row: row["pool_dir"])
    return training, {
        "development_pool_count": len(pool_metadata),
        "development_interval_count": len({(row["cell_id"], row["start_rpt"]) for row in training}),
        "included_particle_count": len(training),
        "excluded_particle_count": excluded,
        "pools": pool_metadata,
    }


def _cycle0_training_rows(
    particles: Sequence[Mapping[str, Any]],
    *,
    endpoint_root: Path,
    intervals: Sequence[Mapping[str, Any]],
    reload_rows: Mapping[tuple[int, int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[float]] = {}
    contexts: dict[tuple[int, int], dict[str, Any]] = {}
    for particle in particles:
        identity = (int(particle["cell_id"]), int(particle["start_rpt"]))
        result_dir = particle.get("result_dir")
        if not result_dir:
            continue
        path = _resolve_input(result_dir) / "capacity_measurement_summary.json"
        if not path.is_file():
            continue
        capacity = _cycle0_capacity(path)
        if capacity is None:
            continue
        grouped.setdefault(identity, []).append(capacity)
        if identity not in contexts:
            interval = next(
                (
                    row
                    for row in intervals
                    if int(row["cell_id"]) == identity[0]
                    and int(row["start_rpt_cycle"]) == identity[1]
                ),
                None,
            )
            if interval is not None:
                contexts[identity] = _load_endpoint_context(
                    interval,
                    endpoint_root=endpoint_root,
                    reload_row=reload_rows.get(identity),
                    intervals=intervals,
                )
    return [
        {"cell_id": cell, "start_rpt": rpt, "q0_ah": float(np.median(values)), "context": contexts[(cell, rpt)]}
        for (cell, rpt), values in sorted(grouped.items())
        if (cell, rpt) in contexts
    ]


def _fit_q0_model(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not rows:
        return None, {"method": "development_cycle0_median_fallback", "training_endpoint_count": 0, "loo_cv_mae_mah": None}
    x = np.asarray([_q0_feature_vector(row["context"]) for row in rows], dtype=np.float64)
    y = np.asarray(
        [(float(row["q0_ah"]) - float(row["context"]["q_start_ah"])) * 1000.0 for row in rows],
        dtype=np.float64,
    )
    cells = sorted({int(row["cell_id"]) for row in rows})
    candidates: list[tuple[float, float]] = []
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        errors: list[float] = []
        for cell in cells:
            mask = np.asarray([int(row["cell_id"]) != cell for row in rows])
            held = ~mask
            if not mask.any() or not held.any():
                continue
            model = _ridge_fit(x[mask], y[mask], alpha, robust=True)
            errors.extend(np.abs(_ridge_predict(model, x[held]) - y[held]).tolist())
        candidates.append((float(np.mean(errors)) if errors else float("inf"), alpha))
    cv_mae, alpha = min(candidates)
    return _ridge_fit(x, y, alpha, robust=True), {
        "method": "development_cycle0_start_state_ridge",
        "target": "q0_minus_q_start_mah",
        "alpha": alpha,
        "loo_cell_count": len(cells),
        "loo_cv_mae_mah": cv_mae,
        "training_endpoint_count": len(rows),
        "training_cycle_values_used": [0],
    }


def _target_rows(
    intervals: Sequence[Mapping[str, Any]],
    *,
    target_split: str,
    reload_rows: Mapping[tuple[int, int], Mapping[str, Any]],
    endpoint_root: Path,
) -> list[dict[str, Any]]:
    targets = []
    for row in intervals:
        if str(row.get("cell_split", row.get("split"))) != target_split:
            continue
        start = int(row["start_rpt_cycle"])
        if start not in START_RPTS:
            continue
        reload_row = reload_rows.get((int(row["cell_id"]), start))
        if not reload_row or reload_row.get("status") != "completed" or reload_row.get("accepted") is not True:
            continue
        context = _load_endpoint_context(
            row,
            endpoint_root=endpoint_root,
            reload_row=reload_row,
            intervals=intervals,
        )
        targets.append({"interval": dict(row), "context": context})
    targets.sort(key=lambda item: (int(item["interval"]["cell_id"]), int(item["interval"]["start_rpt_cycle"])))
    return targets


def fit_and_export(
    *,
    roster_path: str | Path,
    endpoint_reload_summary_path: str | Path,
    endpoint_reload_root: str | Path,
    diagnostic_pools_root: str | Path,
    model_output_dir: str | Path,
    posterior_output_dir: str | Path,
    target_split: str = "validation",
    cycle0_cache_dirs: Sequence[str | Path] = (),
) -> dict[str, Any]:
    if target_split not in ("validation", "development"):
        raise ValueError("target_split must be validation or development")
    model_dir = _validate_output_dir(model_output_dir, label="model-output-dir")
    posterior_dir = _validate_output_dir(posterior_output_dir, label="posterior-output-dir")
    roster_path = _resolve_input(roster_path)
    reload_summary_path = _resolve_input(endpoint_reload_summary_path)
    endpoint_root = _resolve_input(endpoint_reload_root)
    diagnostic_root = _resolve_input(diagnostic_pools_root)
    intervals, reload_rows = _load_inputs(roster_path, reload_summary_path)
    prior = load_li2025_7d_prior()

    observed_rows = _observed_training_rows(intervals)
    response_rows, pool_info = _load_response_training(
        diagnostic_root,
        endpoint_root=endpoint_root,
        reload_rows=reload_rows,
        intervals=intervals,
    )
    cycle0_rows = _cycle0_training_rows(
        response_rows,
        endpoint_root=endpoint_root,
        intervals=intervals,
        reload_rows=reload_rows,
    )
    cache = _cycle0_cache([_resolve_input(path) for path in cycle0_cache_dirs])
    targets = _target_rows(
        intervals,
        target_split=target_split,
        reload_rows=reload_rows,
        endpoint_root=endpoint_root,
    )
    if not targets:
        raise ValueError(f"no accepted start endpoints for target split {target_split!r}")

    response_specs: dict[str, Any] = {}
    obs_specs: dict[str, Any] = {}
    q0_specs: dict[str, Any] = {}
    fitted_models: dict[
        int | None,
        tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any]],
    ] = {}
    output_posteriors: list[dict[str, Any]] = []
    for target in targets:
        interval = target["interval"]
        cell_id = int(interval["cell_id"])
        start = int(interval["start_rpt_cycle"])
        excluded_cell = cell_id if target_split == "development" else None
        if excluded_cell not in fitted_models:
            fit_obs_rows = [row for row in observed_rows if excluded_cell is None or int(row["cell_id"]) != excluded_cell]
            fit_response_rows = [row for row in response_rows if excluded_cell is None or int(row["cell_id"]) != excluded_cell]
            fit_cycle0_rows = [row for row in cycle0_rows if excluded_cell is None or int(row["cell_id"]) != excluded_cell]
            obs_model, obs_info = _select_obs_model(fit_obs_rows)
            response_model, response_info = _select_response_model(fit_response_rows, prior=prior)
            q0_model, q0_info = _fit_q0_model(fit_cycle0_rows)
            fitted_models[excluded_cell] = (
                obs_model,
                obs_info,
                response_model,
                response_info,
                q0_model,
                q0_info,
            )
        obs_model, obs_info, response_model, response_info, q0_model, q0_info = fitted_models[excluded_cell]
        fit_obs_rows = [row for row in observed_rows if excluded_cell is None or int(row["cell_id"]) != excluded_cell]
        key = (cell_id, start)
        exact_q0 = cache.get(key)
        if exact_q0 is not None:
            q0_ah, q0_path = exact_q0
            q0_source = "exact_start_cycle0_measurement"
        elif q0_model is not None:
            q0_ah = float(target["context"]["q_start_ah"]) + float(
                _ridge_predict(q0_model, np.asarray([_q0_feature_vector(target["context"])]))[0]
            ) / 1000.0
            q0_path = None
            q0_source = "start_state_ridge_fallback"
        else:
            q0_ah = float(np.median([row["q0_ah"] for row in fit_cycle0_rows])) if fit_cycle0_rows else float(target["context"]["q_start_ah"])
            q0_path = None
            q0_source = "development_cycle0_median_fallback"

        prev = _previous_interval(interval, intervals)
        q_prev = None
        if prev is not None:
            try:
                q_prev = _capacity_ah(prev["start_observation_qv_path"])
            except (OSError, ValueError, KeyError):
                q_prev = None
        q_start = float(target["context"]["q_start_ah"])
        previous_code = "" if prev is None else str(prev.get("source_protocol_code", ""))
        if q_prev is None:
            previous_group = [
                float(row["delta_q_prev_mah"])
                for row in fit_obs_rows
                if row["previous_protocol_code"] == previous_code
                and int(row["start_rpt_cycle"]) - 100 == start - 100
            ]
            delta_prev = float(np.median(previous_group)) if previous_group else 0.0
        else:
            delta_prev = (q_prev - q_start) * 1000.0
        obs_row = {
            "source_protocol_code": str(interval.get("source_protocol_code", "")),
            "previous_protocol_code": previous_code,
            "start_rpt_cycle": start,
            "q_start_ah": q_start,
            "delta_q_prev_mah": delta_prev,
        }
        dq_obs_mah = _predict_obs(obs_model, obs_row)
        target_dq_sim_mah = float(q0_ah - q_start) * 1000.0 + float(dq_obs_mah)
        theta, dq_sim_mah = _invert_response(
            response_model,
            target["context"],
            target_dq_sim_mah,
            degree=int(response_info["polynomial_degree"]),
            prior=prior,
        )
        bounds = [[float(item.lower), float(item.upper)] for item in prior]
        if any(value < bound[0] - 1e-12 or value > bound[1] + 1e-12 for value, bound in zip(theta, bounds, strict=True)):
            raise ValueError(f"inverse response left registered support for cell_{cell_id} RPT{start}")
        predicted_q100 = q0_ah - dq_sim_mah / 1000.0
        posterior = {
            "schema_version": 1,
            "purpose": "development_only_zero_leakage_mscc_7d_prediction",
            "cell_id": cell_id,
            "cell_split": target_split,
            "start_rpt_cycle": start,
            "end_rpt_cycle": int(interval["end_rpt_cycle"]),
            "action": [float(value) for value in interval["action"]],
            "theta_log10": [float(value) for value in theta],
            "parameter_source": "posterior_draw",
            "posterior_source": "frozen_development_response_surface_inverse",
            "inference_kind": "holdout_prediction",
            "seven_d_role": "holdout_frozen_prediction_draw",
            "terminal_observation_used": False,
            "fit_replay_only": False,
            "draw_index": 0,
            "predicted_q0_ah": float(q0_ah),
            "q0_source": q0_source,
            "q0_source_path": q0_path,
            "predicted_delta_q_obs_mah": float(dq_obs_mah),
            "required_delta_q_sim_mah": float(target_dq_sim_mah),
            "predicted_delta_q_sim_mah": float(dq_sim_mah),
            "predicted_q100_ah": float(predicted_q100),
            "response_inverse_abs_error_mah": float(abs(dq_sim_mah - target_dq_sim_mah)),
            "registered_7d_bounds": bounds,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        filename = f"joule_mj1_cell_{cell_id}_rpt_{start}_{int(interval['end_rpt_cycle'])}_posterior.json"
        _write_json(posterior_dir / filename, posterior)
        output_posteriors.append(posterior)
        obs_specs[f"{cell_id}:{start}"] = obs_info
        response_specs[f"{cell_id}:{start}"] = response_info
        q0_specs[f"{cell_id}:{start}"] = {**q0_info, "q0_source": q0_source, "q0_source_path": q0_path}

    manifest_rows = [
        {
            "pool_dir": row["pool_dir"],
            "cell_id": row["cell_id"],
            "start_rpt": row["start_rpt"],
            "candidate_id": row["candidate_id"],
            "theta_log10": row["theta_log10"],
            "q0_ah": row["q0_ah"],
            "q100_ah": row["q100_ah"],
            "dq_sim_mah": row["dq_sim_mah"],
        }
        for row in response_rows
    ]
    manifest = {
        "schema_version": 1,
        "source_split": "development",
        "training_rule": "all terminal completed development n8_s44 candidates with finite theta_log10, q0_ah, and q100_ah; no capacity-error or acceptance filtering",
        "training_particles": manifest_rows,
        "training_particle_count": len(manifest_rows),
        "pool_summary": pool_info,
    }
    spec = {
        "schema_version": 1,
        "model": "joule_mj1_mscc_7d_conditional_predictor_v2",
        "target_split": target_split,
        "training_split": "development",
        "terminal_observation_used": False,
        "fit_replay_only": False,
        "development_training": {
            "observed_delta_q": _select_obs_model(observed_rows)[1],
            "p2d_response": _select_response_model(response_rows, prior=prior)[1],
            "p2d_particle_pool": pool_info,
            "q0_fallback": _fit_q0_model(cycle0_rows)[1],
        },
        "q0_source_by_target_interval": q0_specs,
        "observed_delta_model_by_target_interval": obs_specs,
        "response_model_by_target_interval": response_specs,
        "target_interval_count": len(output_posteriors),
        "target_interval_keys": [
            [int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"])]
            for row in (item["interval"] for item in targets)
        ],
        "protocol_history_note": "previous protocol is read from the same-cell roster row whose end_rpt_cycle equals target start_rpt_cycle; source_protocol_history is not indexed",
        "state_feature_limitations": [
            "endpoint rpt{start}_tail.json records corrected_handoff_delta, not absolute planar_sei_mol, crack_sei_mol, or dead_mol; the response fit uses only those named handoff deltas and the available coords11",
        ],
        "parameter_order": list(PARAMETER_ORDER),
        "registered_7d_bounds": [
            {"name": item.name, "lower": float(item.lower), "mode": float(item.mode), "upper": float(item.upper)}
            for item in prior
        ],
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(model_dir / "predictor_spec.json", spec)
    _write_json(model_dir / "training_particles_manifest.json", manifest)
    return {
        "predictor_spec": spec,
        "training_particles_manifest": manifest,
        "posteriors": output_posteriors,
        "model_output_dir": str(model_dir),
        "posterior_output_dir": str(posterior_dir),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit = subparsers.add_parser("fit-and-export", help="fit development-only models and export keyed predictions")
    fit.add_argument("--roster", type=Path, required=True)
    fit.add_argument("--endpoint-reload-summary", type=Path, required=True)
    fit.add_argument("--endpoint-reload-root", type=Path, required=True)
    fit.add_argument("--diagnostic-pools-root", type=Path, required=True)
    fit.add_argument("--cycle0-cache-dirs", type=Path, nargs="*", default=[])
    fit.add_argument("--model-output-dir", type=Path, required=True)
    fit.add_argument("--posterior-output-dir", type=Path, required=True)
    fit.add_argument("--target-split", choices=("validation", "development"), default="validation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = fit_and_export(
        roster_path=args.roster,
        endpoint_reload_summary_path=args.endpoint_reload_summary,
        endpoint_reload_root=args.endpoint_reload_root,
        diagnostic_pools_root=args.diagnostic_pools_root,
        cycle0_cache_dirs=args.cycle0_cache_dirs,
        model_output_dir=args.model_output_dir,
        posterior_output_dir=args.posterior_output_dir,
        target_split=args.target_split,
    )
    predictions = result["posteriors"]
    summary = {
        "target_split": args.target_split,
        "posterior_count": len(predictions),
        "training_particle_count": result["training_particles_manifest"]["training_particle_count"],
        "predicted_delta_q_sim_mah_min": min(row["predicted_delta_q_sim_mah"] for row in predictions),
        "predicted_delta_q_sim_mah_median": float(np.median([row["predicted_delta_q_sim_mah"] for row in predictions])),
        "predicted_delta_q_sim_mah_max": max(row["predicted_delta_q_sim_mah"] for row in predictions),
        "model_output_dir": result["model_output_dir"],
        "posterior_output_dir": result["posterior_output_dir"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
