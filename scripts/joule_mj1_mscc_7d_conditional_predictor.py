"""Fit a development-only, zero-leakage 7D predictor for Joule MSCC intervals."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identification_7d.prior import PARAMETER_ORDER, load_li2025_7d_prior


PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_RPTS = (200, 300, 400)
PROTOCOLS = ("M", "D", "H")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
OBS_SHRINKAGE_WEIGHTS = (0.0, 0.15, 0.30)
SEI_INVENTORY_REFERENCE_MOL = 7.0e-4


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


@lru_cache(maxsize=1)
def _canonical_cell_splits() -> dict[int, str]:
    payload = _read_json(PROJECT_ROOT / "configs/internal/sbi_0p1c_real_split.json")
    result: dict[int, str] = {}
    for split, cell_ids in payload["cell_ids"].items():
        for cell_id in cell_ids:
            key = int(cell_id)
            if key in result:
                raise ValueError(f"cell_{key} occurs in multiple canonical splits")
            result[key] = str(split)
    return result


def _canonical_cell_split(cell_id: int) -> str:
    if type(cell_id) is not int:
        raise TypeError("cell_id must be an int")
    try:
        return _canonical_cell_splits()[cell_id]
    except KeyError as exc:
        raise ValueError(f"cell_{cell_id} is absent from the canonical real-cell split") from exc


def _validated_interval_split(interval: Mapping[str, Any], *, outer_split: str | None = None) -> str:
    cell_id = int(interval["cell_id"])
    canonical = _canonical_cell_split(cell_id)
    labels = []
    if "cell_split" in interval:
        labels.append(interval["cell_split"])
    split_label = interval.get("split")
    if split_label in ("development", "validation", "test"):
        labels.append(split_label)
    if outer_split is not None:
        labels.append(outer_split)
    if any(str(label) != canonical for label in labels):
        raise ValueError(f"split label mismatch for cell_{cell_id}: canonical={canonical!r}, labels={labels!r}")
    return canonical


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


def _read_json_string(stream: Any) -> str | None:
    chars = ['"']
    escaped = False
    while True:
        char = stream.read(1)
        if not char:
            return None
        chars.append(char)
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return str(json.loads("".join(chars)))


def _read_first_object(stream: Any) -> Mapping[str, Any] | None:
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
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
    record = json.loads("".join(chars))
    return record if isinstance(record, Mapping) else None


def _read_first_series_object(path: Path) -> Mapping[str, Any] | None:
    """Read top-level ``series[0]`` only, without consuming later cycles."""
    with path.open("r", encoding="utf-8") as stream:
        first = stream.read(1)
        while first and first.isspace():
            first = stream.read(1)
        if first != "{":
            return None
        depth = 1
        while depth:
            char = stream.read(1)
            if not char:
                return None
            if char == '"':
                key = _read_json_string(stream)
                if key is None:
                    return None
                after_token = stream.tell()
                while True:
                    next_char = stream.read(1)
                    if not next_char or not next_char.isspace():
                        break
                if next_char == ":":
                    if depth == 1 and key == "series":
                        while True:
                            next_char = stream.read(1)
                            if not next_char or not next_char.isspace():
                                break
                        if next_char != "[":
                            return None
                        while True:
                            next_char = stream.read(1)
                            if not next_char or not next_char.isspace():
                                break
                        if next_char != "{":
                            return None
                        record = _read_first_object(stream)
                        if (
                            not isinstance(record, Mapping)
                            or type(record.get("cycle_number")) is not int
                            or record.get("cycle_number") != 0
                        ):
                            return None
                        return record
                else:
                    stream.seek(after_token)
                continue
            if char in "[{":
                depth += 1
            elif char in "]}":
                depth -= 1
    return None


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


@lru_cache(maxsize=128)
def _native_checkpoint_solid_lithium(checkpoint_path: str) -> dict[str, float]:
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint

    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    solid = checkpoint.pending_handoff.target_solid_lithium
    return {
        name: float(getattr(solid, name))
        for name in ("planar_sei_mol", "crack_sei_mol", "dead_mol")
    }


def _native_solid_lithium_inventory(
    *,
    cell_id: int,
    start_rpt: int,
    endpoint_root: Path,
    endpoint_dir: Path,
    checkpoint_path: str | Path | None,
) -> dict[str, float] | None:
    roots: list[Path] = []
    configured_root = os.environ.get("BETABATTERY_RESULTS_DIR")
    if configured_root:
        roots.append(Path(configured_root).expanduser().resolve())
    roots.extend(parent for parent in (endpoint_root, *endpoint_root.parents) if parent.name == "results")
    roots = list(dict.fromkeys(roots))
    checkpoint_paths: list[Path] = []
    direct = endpoint_dir / "endpoint_checkpoint.json"
    if not roots and checkpoint_path is None and not direct.is_file():
        return None
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    if checkpoint_path is not None:
        explicit = resolve_endpoint_checkpoint_path(
            results_dir=roots[0] if roots else PROJECT_ROOT / "results",
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            checkpoint_path=checkpoint_path,
            allow_missing=True,
        )
        if explicit is not None:
            checkpoint_paths.append(explicit)
    if direct.is_file():
        checkpoint_paths.append(direct)
    if roots:
        for results_root in roots:
            path = resolve_endpoint_checkpoint_path(
                results_dir=results_root,
                cell_id=cell_id,
                start_rpt_cycle=start_rpt,
                allow_missing=True,
            )
            if path is not None:
                checkpoint_paths.append(path)
    for checkpoint_path in dict.fromkeys(checkpoint_paths):
        if (checkpoint_path.parent / "native_state.pkl").is_file():
            return _native_checkpoint_solid_lithium(str(checkpoint_path))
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
    solid_lithium = _native_solid_lithium_inventory(
        cell_id=cell_id,
        start_rpt=start_rpt,
        endpoint_root=endpoint_root,
        endpoint_dir=endpoint_dir,
        checkpoint_path=inputs.get("checkpoint_path"),
    )
    sei_inventory_source = "native_checkpoint_solid_lithium"
    if solid_lithium is None:
        sei_inventory_source = "synthetic_fallback"
        solid_lithium = {
            "planar_sei_mol": SEI_INVENTORY_REFERENCE_MOL + float(delta.get("planar_sei_mol") or 0.0),
            "crack_sei_mol": float(delta.get("crack_sei_mol") or 0.0),
            "dead_mol": float(delta.get("dead_mol") or 0.0),
        }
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
        "solid_lithium_inventory_mol": solid_lithium,
        "planar_sei_mol": float(solid_lithium["planar_sei_mol"]),
        "sei_inventory_source": sei_inventory_source,
    }
    if reload_row is not None and reload_row.get("reload_capacity_error_ah") is not None:
        context["reload_error_mah"] = float(reload_row["reload_capacity_error_ah"]) * 1000.0
    context["q_start_ah"] = _capacity_ah(row["start_observation_qv_path"])
    return context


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
    shrinkage_weight: float,
) -> dict[str, Any]:
    eligible = [
        row
        for row in rows
        if math.isfinite(float(row["delta_q_obs_mah"])) and float(row["delta_q_obs_mah"]) < 66.0
    ]
    if not eligible:
        raise ValueError("no non-rollover development intervals for observed-capacity model")
    group_values: dict[tuple[str, int, str], list[float]] = {}
    stage_values: dict[tuple[str, int], list[float]] = {}
    previous_values: dict[tuple[str, int], list[float]] = {}
    for row in eligible:
        protocol, stage, previous_protocol = _obs_group(row)
        value = float(row["delta_q_obs_mah"])
        group_values.setdefault((protocol, stage, previous_protocol), []).append(value)
        stage_values.setdefault((protocol, stage), []).append(value)
        previous = float(row["delta_q_prev_mah"])
        if math.isfinite(previous):
            previous_values.setdefault((previous_protocol, stage - 100), []).append(previous)
    group_medians = {key: float(np.median(values)) for key, values in group_values.items()}
    stage_medians = {key: float(np.median(values)) for key, values in stage_values.items()}
    previous_medians = {key: float(np.median(values)) for key, values in previous_values.items()}
    overall = float(np.median([float(row["delta_q_obs_mah"]) for row in eligible]))
    return {
        "group_medians": group_medians,
        "stage_medians": stage_medians,
        "previous_medians": previous_medians,
        "overall": overall,
        "shrinkage_weight": float(shrinkage_weight),
        "training_interval_count": len(eligible),
    }


def _predict_obs(model: Mapping[str, Any], row: Mapping[str, Any]) -> float:
    protocol, stage, previous_protocol = _obs_group(row)
    stage_median = float(model["stage_medians"].get((protocol, stage), model["overall"]))
    group_median = float(model["group_medians"].get((protocol, stage, previous_protocol), stage_median))
    prediction = 0.5 * stage_median + 0.5 * group_median
    previous = float(row.get("delta_q_prev_mah", float("nan")))
    previous_key = (previous_protocol, stage - 100)
    previous_median = model["previous_medians"].get(previous_key)
    if previous_median is not None and math.isfinite(previous):
        prediction += float(model["shrinkage_weight"]) * (previous - float(previous_median))
    return prediction


def _trimmed_mae(errors: Sequence[float], *, trim_fraction: float = 0.10) -> float:
    values = np.sort(np.asarray(errors, dtype=np.float64))
    if not len(values):
        return float("inf")
    trim = min(int(math.floor(len(values) * trim_fraction)), max(0, len(values) - 1))
    return float(np.mean(values[: len(values) - trim]))


def _select_obs_model(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    if not rows:
        raise ValueError("no usable development interval rows for observed-capacity model")
    cells = sorted({int(row["cell_id"]) for row in rows})
    candidates: list[tuple[float, float, float, float]] = []
    for weight in OBS_SHRINKAGE_WEIGHTS:
        errors: list[float] = []
        for cell in cells:
            train = [row for row in rows if int(row["cell_id"]) != cell]
            held = [row for row in rows if int(row["cell_id"]) == cell]
            if not train or not held:
                continue
            fold_model = _fit_obs_model(train, shrinkage_weight=weight)
            errors.extend(abs(_predict_obs(fold_model, row) - float(row["delta_q_obs_mah"])) for row in held)
        hit_rate = float(np.mean(np.asarray(errors) < 5.0)) if errors else 0.0
        trimmed_mae = _trimmed_mae(errors)
        candidates.append((hit_rate, trimmed_mae, float(np.mean(errors)) if errors else float("inf"), weight))
    hit_rate, trimmed_mae, cv_mae, weight = min(candidates, key=lambda item: (-item[0], item[1], item[3]))
    model = _fit_obs_model(rows, shrinkage_weight=weight)
    return model, {
        "method": "stage_and_adjacent_protocol_medians_with_cell_loo_shrinkage",
        "baseline": "0.5 * stage_median(proto,start_rpt) + 0.5 * group_median(proto,start_rpt,previous_proto)",
        "shrinkage_weight": weight,
        "loo_cell_count": len(cells),
        "loo_cv_mae_mah": cv_mae,
        "loo_cv_trimmed_mae_mah": trimmed_mae,
        "loo_cv_lt5_hit_rate": hit_rate,
        "training_interval_count": model["training_interval_count"],
    }


def _physical_response(
    theta: Sequence[float],
    context: Mapping[str, Any],
    parameters: Sequence[float],
    *,
    inventory_exponent: float,
) -> float:
    log10_a, log10_b, c_d, c_h, c_rpt = (float(value) for value in parameters)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (7,):
        raise ValueError("the physical SEI response requires seven log10 coordinates")
    planar_sei_mol = float(context["planar_sei_mol"])
    if not math.isfinite(planar_sei_mol) or planar_sei_mol <= 0:
        raise ValueError("planar_sei_mol must be finite and positive")
    d = float(theta[0]) + 17.0
    v = float(theta[1]) + 4.2
    l0 = (planar_sei_mol / SEI_INVENTORY_REFERENCE_MOL) ** inventory_exponent * 10.0 ** (0.5 * v)
    protocol = str(context.get("source_protocol_code", ""))
    log10_m = (
        c_d * float(protocol == "D")
        + c_h * float(protocol == "H")
        + c_rpt * (int(context["start_rpt_cycle"]) - 300) / 100.0
    )
    growth = 10.0**log10_b * 10.0**log10_m * 10.0**d
    return 10.0**log10_a * 10.0 ** (-v) * (math.sqrt(l0 * l0 + growth) - l0)


def _fit_physical_parameters(
    rows: Sequence[Mapping[str, Any]],
    *,
    inventory_exponent: float,
) -> np.ndarray:
    from scipy.optimize import least_squares

    theta = [np.asarray(row["theta_log10"], dtype=np.float64) for row in rows]
    contexts = [row["context"] for row in rows]
    observed = np.asarray([float(row["dq_sim_mah"]) for row in rows], dtype=np.float64)

    def residual(parameters: np.ndarray) -> np.ndarray:
        predicted = np.asarray(
            [
                _physical_response(t, context, parameters, inventory_exponent=inventory_exponent)
                for t, context in zip(theta, contexts, strict=True)
            ],
            dtype=np.float64,
        )
        return predicted - observed

    fit = least_squares(
        residual,
        x0=np.asarray([2.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64),
        bounds=(
            np.asarray([-8.0, -8.0, -4.0, -4.0, -4.0]),
            np.asarray([8.0, 8.0, 4.0, 4.0, 4.0]),
        ),
        loss="soft_l1",
        f_scale=5.0,
        max_nfev=2000,
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"physical SEI response fit failed: {fit.message}")
    parameters = np.asarray(fit.x, dtype=np.float64)
    lower = np.asarray([-8.0, -8.0, -4.0, -4.0, -4.0], dtype=np.float64)
    upper = np.asarray([8.0, 8.0, 4.0, 4.0, 4.0], dtype=np.float64)

    def objective(candidate: np.ndarray) -> float:
        scaled = residual(candidate) / 5.0
        return float(np.sum(np.sqrt(1.0 + scaled * scaled) - 1.0))

    best_loss = objective(parameters)
    steps = np.full(5, 0.1, dtype=np.float64)
    while float(np.max(steps)) >= 1e-4:
        improved = False
        for index in range(len(parameters)):
            candidates = []
            for direction in (-1.0, 1.0):
                candidate = parameters.copy()
                candidate[index] = np.clip(candidate[index] + direction * steps[index], lower[index], upper[index])
                if candidate[index] != parameters[index]:
                    candidates.append((objective(candidate), candidate[index], candidate))
            if candidates:
                candidate_loss, _, candidate = min(candidates, key=lambda item: (item[0], item[1]))
                if candidate_loss < best_loss - 1e-12:
                    parameters = candidate
                    best_loss = candidate_loss
                    improved = True
        if not improved:
            steps *= 0.5
    return parameters


def _predict_response(model: Mapping[str, Any], theta: Sequence[float], context: Mapping[str, Any]) -> float:
    return _physical_response(
        theta,
        context,
        model["parameters"],
        inventory_exponent=float(model["inventory_exponent"]),
    )


def _select_response_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    prior: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not rows:
        raise ValueError("no usable development P2D training particles")
    eligible = [
        row
        for row in rows
        if math.isfinite(float(row["dq_sim_mah"])) and float(row["dq_sim_mah"]) >= 10.0
    ]
    if not eligible:
        eligible = list(rows)
    cells = sorted({int(row["cell_id"]) for row in eligible})
    candidates: list[tuple[float, float, float, float]] = []
    for inventory_exponent in (0.75, 1.0):
        errors: list[float] = []
        for cell in cells:
            train = [row for row in eligible if int(row["cell_id"]) != cell]
            held = [row for row in eligible if int(row["cell_id"]) == cell]
            if not train or not held:
                continue
            parameters = _fit_physical_parameters(train, inventory_exponent=inventory_exponent)
            model = {"parameters": parameters, "inventory_exponent": inventory_exponent}
            errors.extend(abs(_predict_response(model, row["theta_log10"], row["context"]) - float(row["dq_sim_mah"])) for row in held)
        hit_rate = float(np.mean(np.asarray(errors) < 5.0)) if errors else 0.0
        trimmed_mae = _trimmed_mae(errors)
        candidates.append((hit_rate, trimmed_mae, float(np.mean(errors)) if errors else float("inf"), inventory_exponent))
    hit_rate, trimmed_mae, cv_mae, inventory_exponent = min(
        candidates,
        key=lambda item: (-item[0], item[1], item[3]),
    )
    parameters = _fit_physical_parameters(eligible, inventory_exponent=inventory_exponent)
    model = {"parameters": parameters.tolist(), "inventory_exponent": inventory_exponent}
    bounds = [[float(item.lower), float(item.upper)] for item in prior]
    ray = {
        "u_min": 0.0,
        "u_max": 1.0,
        "grid_points": 2001,
        "theta0_log10_start_end": [-17.45, -17.005],
        "theta1_log10_start_end": [-4.15, -4.52],
        "auxiliary_coordinates": "registered_prior_modes",
        "registered_bounds": bounds,
    }
    return model, {
        "method": "parabolic_sei_diffusion_growth",
        "fit_method": "soft_l1_least_squares_with_deterministic_coordinate_search",
        "equation": "10^log10_A * 10^-V * (sqrt(L0^2 + 10^log10_B * M * 10^D) - L0)",
        "inventory_exponent": inventory_exponent,
        "fitted_parameter_order": ["log10_A", "log10_B", "c_D", "c_H", "c_rpt"],
        "fitted_parameters": {name: float(value) for name, value in zip(("log10_A", "log10_B", "c_D", "c_H", "c_rpt"), parameters, strict=True)},
        "loo_grouping": "cell_id",
        "loo_cell_count": len(cells),
        "loo_cv_mae_mah": cv_mae,
        "loo_cv_trimmed_mae_mah": trimmed_mae,
        "loo_cv_lt5_hit_rate": hit_rate,
        "training_particle_count": len(eligible),
        "available_training_particle_count": len(rows),
        "tail_filter": "dq_sim_mah >= 10.0; all development particles used only when no particle meets threshold",
        "inverse_ray": ray,
    }


def _invert_response(
    model: Mapping[str, Any],
    context: Mapping[str, Any],
    target_dq_mah: float,
    *,
    prior: Sequence[Any],
) -> tuple[list[float], float]:
    u = np.linspace(0.0, 1.0, 2001, dtype=np.float64)
    candidates = np.broadcast_to(np.asarray([item.mode for item in prior], dtype=np.float64), (len(u), len(prior))).copy()
    candidates[:, 0] = -17.45 + 0.445 * u
    candidates[:, 1] = -4.15 - 0.370 * u
    bounds = np.asarray([[item.lower, item.upper] for item in prior], dtype=np.float64)
    if np.any(candidates < bounds[:, 0]) or np.any(candidates > bounds[:, 1]):
        raise ValueError("continuous inverse ray left the registered 7D prior support")
    responses = np.asarray([_predict_response(model, theta, context) for theta in candidates], dtype=np.float64)
    selected = int(np.argmin(np.abs(responses - float(target_dq_mah))))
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
        if _validated_interval_split(row) == "development"
        and int(row["start_rpt_cycle"]) in START_RPTS
    ]
    for row in intervals:
        if _validated_interval_split(row) != "development":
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
        interval = candidate_roster.get("interval")
        if not isinstance(interval, Mapping):
            continue
        split = _validated_interval_split(interval, outer_split=str(candidate_roster.get("cell_split", "")))
        if split != "development":
            continue
        if int(interval["start_rpt_cycle"]) not in START_RPTS:
            continue
        # Canonical cell split is checked before any fit summary is opened.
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
        if _validated_interval_split(row) != target_split:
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
        q0_offset_mah = float(q0_ah - q_start) * 1000.0
        target_dq_sim_mah = q0_offset_mah + float(dq_obs_mah)
        theta, dq_sim_mah = _invert_response(
            response_model,
            target["context"],
            target_dq_sim_mah,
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
            "posterior_source": "frozen_development_physical_sei_model_continuous_inverse",
            "inference_kind": "holdout_prediction",
            "seven_d_role": "holdout_frozen_prediction_draw",
            "terminal_observation_used": False,
            "fit_replay_only": False,
            "draw_index": 0,
            "predicted_q0_ah": float(q0_ah),
            "q0_source": q0_source,
            "q0_source_path": q0_path,
            "q0_offset_mah": float(q0_offset_mah),
            "predicted_delta_q_obs_mah": float(dq_obs_mah),
            "required_delta_q_sim_mah": float(target_dq_sim_mah),
            "predicted_delta_q_sim_mah": float(dq_sim_mah),
            "predicted_q100_ah": float(predicted_q100),
            "response_inverse_abs_error_mah": float(abs(dq_sim_mah - target_dq_sim_mah)),
            "planar_sei_mol": float(target["context"]["planar_sei_mol"]),
            "sei_inventory_source": target["context"]["sei_inventory_source"],
            "inventory_exponent": float(response_model["inventory_exponent"]),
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
        "model": "joule_mj1_mscc_7d_conditional_predictor_v3",
        "target_split": target_split,
        "training_split": "development",
        "terminal_observation_used": False,
        "fit_replay_only": False,
        "development_training": {
            "observed_delta_q": next(iter(obs_specs.values())) if obs_specs else _select_obs_model(observed_rows)[1],
            "p2d_response": next(iter(response_specs.values())) if response_specs else _select_response_model(response_rows, prior=prior)[1],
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
        "sei_inventory_source": "native checkpoint pending_handoff.target_solid_lithium; synthetic tests without native_state.pkl use the registered 0.0007 mol reference plus planar handoff delta",
        "inverse_rule": "2001-point continuous ray over registered theta0/theta1 upper-tail coordinates; theta2..theta6 fixed to registered prior modes",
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
