"""Fit a development-only, zero-leakage 7D predictor for Joule MSCC intervals."""

from __future__ import annotations

import argparse
import csv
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
# Fixed MJ1 negative-electrode volume: both coated sides of the 760 cm^2 sheet at
# 85 um (configs/cell_specs/lg_mj1_spec.py AREA/L_N). The native volume-averaged
# "Negative SEI concentration [mol.m-3]" equals planar SEI mol over this volume to
# within 2% (cell_10 RPT200: 50.48 mol/m3 vs 6.435e-4 mol -> 78434 1/m3).
NEGATIVE_ELECTRODE_VOLUME_M3 = 2.0 * 760e-4 * 85e-6
SEI_CONCENTRATION_REFERENCE_MOL_M3 = SEI_INVENTORY_REFERENCE_MOL / NEGATIVE_ELECTRODE_VOLUME_M3
SEI_ACTIVE_FRACTION_REFERENCE = 0.64
SEI_FEATURE_SOURCES = ("c_sei", "planar_sei_mol")
NATIVE_SEI_CONCENTRATION_NAME = "Negative SEI concentration [mol.m-3]"
INVERSE_GRID_POINTS = 201
INVERSE_LEVEL_TOLERANCE_MAH = 0.05
RETENTION_FEATURE_MODE = "rpt_plus_retention_strict_cutoff"
RPT_ONLY_FEATURE_MODE = "rpt_only"
RETENTION_FEATURE_NAMES = ("retention_decay_50_mah", "retention_decay_100_mah", "retention_acceleration_mah")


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


def _native_sei_concentration(checkpoint: Any) -> float:
    """Volume-averaged native ``Negative SEI concentration [mol.m-3]``.

    The state is decoded with the same scale/reference mapping used for the
    native particle fields; a missing slice is a hard error because a native
    checkpoint without the SEI state cannot support the v4 response surface.
    """
    from mscc_simulation.endpoint_initial_state import _one_variable, _physical_state

    solution = getattr(checkpoint, "native_solution", None)
    models = getattr(solution, "all_models", None)
    if not models or not getattr(solution, "all_ys", None):
        raise ValueError("native checkpoint solution lacks model/state history")
    variable, state_slice = _one_variable(models[-1], NATIVE_SEI_CONCENTRATION_NAME)
    values = np.asarray(_physical_state(solution, variable, state_slice), dtype=np.float64)
    concentration = float(np.mean(values))
    if not math.isfinite(concentration) or concentration < 0.0:
        raise ValueError("native negative SEI concentration must be finite and nonnegative")
    return concentration


@lru_cache(maxsize=128)
def _native_checkpoint_state(checkpoint_path: str) -> dict[str, float]:
    from mscc_simulation.endpoint_state import load_endpoint_checkpoint

    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    solid = checkpoint.pending_handoff.target_solid_lithium
    state = {
        name: float(getattr(solid, name))
        for name in ("planar_sei_mol", "crack_sei_mol", "dead_mol")
    }
    state["negative_sei_concentration_mol_m3"] = _native_sei_concentration(checkpoint)
    return state


def _native_checkpoint_solid_lithium(checkpoint_path: str) -> dict[str, float]:
    return _native_checkpoint_state(checkpoint_path)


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
    eps_s_n = float(coords[7])
    if not math.isfinite(eps_s_n) or eps_s_n <= 0.0:
        raise ValueError(f"RPT{start_rpt} start-state input lacks a positive finite eps_s_n at 11D index 7: {inputs_path}")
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
            "negative_sei_concentration_mol_m3": None,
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
        "negative_sei_concentration_mol_m3": solid_lithium.get("negative_sei_concentration_mol_m3"),
        "eps_s_n": eps_s_n,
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
    if model.get("feature_mode") == RETENTION_FEATURE_MODE:
        baseline = _predict_obs(model["baseline_model"], row)
        features = np.asarray([_retention_feature_vector(row)], dtype=np.float64)
        design = np.column_stack([np.asarray([baseline], dtype=np.float64), features])
        return float(_ridge_predict(model["ridge"], design)[0])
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


def _retention_feature_vector(row: Mapping[str, Any]) -> list[float]:
    return [_float_or_nan(row.get(name)) for name in RETENTION_FEATURE_NAMES]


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


def _load_retention_history(path: Path) -> dict[int, dict[int, float]]:
    """Parse the wide ``Retention.csv`` (CYC rows x cell-id columns).

    The raw table is kept cycle-keyed; every consumer must pass a cutoff and
    the strict window helper drops (and asserts against) any later cycle.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) < 3:
        raise ValueError(f"retention CSV is too short: {path}")
    header = rows[0]
    if header and not header[0].strip():
        header = header[1:]
    try:
        cell_ids = [int(text) for text in header]
    except ValueError as exc:
        raise ValueError(f"retention CSV header must list integer cell ids: {path}") from exc
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError(f"retention CSV header repeats a cell id: {path}")
    if rows[1][0].strip().upper() != "CYC":
        raise ValueError(f"retention CSV second row must begin with CYC: {path}")
    history: dict[int, dict[int, float]] = {cell_id: {} for cell_id in cell_ids}
    for raw in rows[2:]:
        cycle_text = raw[0].strip()
        if not cycle_text:
            continue
        try:
            cycle = int(cycle_text)
        except ValueError as exc:
            raise ValueError(f"retention CSV cycle label {cycle_text!r} is not an integer: {path}") from exc
        for cell_id, text in zip(cell_ids, raw[1:], strict=False):
            text = text.strip()
            if not text:
                continue
            value = float(text)
            if not math.isfinite(value):
                raise ValueError(f"retention CSV has a non-finite capacity for cell_{cell_id} cycle {cycle}")
            if cycle in history[cell_id]:
                raise ValueError(f"retention CSV repeats cell_{cell_id} cycle {cycle}")
            history[cell_id][cycle] = value
    return history


def _retention_window(series: Mapping[int, float], *, cutoff_cycle: int) -> dict[int, float]:
    """Strict D3:B cutoff: any cycle after ``cutoff_cycle`` is dropped before use."""
    if type(cutoff_cycle) is not int or cutoff_cycle < 0:
        raise ValueError("retention cutoff_cycle must be a nonnegative int")
    window = {int(cycle): float(value) for cycle, value in series.items() if int(cycle) <= cutoff_cycle}
    if any(int(cycle) > cutoff_cycle for cycle in window):
        raise AssertionError("retention window contains a cycle beyond the strict cutoff")
    return window


def _retention_features(
    history: Mapping[int, Mapping[int, float]],
    *,
    cell_id: int,
    cutoff_cycle: int,
) -> dict[str, float]:
    window = _retention_window(history.get(int(cell_id), {}), cutoff_cycle=cutoff_cycle)
    start = int(cutoff_cycle)

    def capacity(cycle: int) -> float:
        return _float_or_nan(window.get(cycle))

    q_start = capacity(start)
    q_50 = capacity(start - 50)
    q_100 = capacity(start - 100)
    decay_50 = (q_50 - q_start) * 1000.0
    decay_100 = (q_100 - q_start) * 1000.0
    acceleration = (q_50 - q_start) * 1000.0 - (q_100 - q_50) * 1000.0
    return {
        "retention_decay_50_mah": decay_50,
        "retention_decay_100_mah": decay_100,
        "retention_acceleration_mah": acceleration,
        "retention_window_max_cycle": float(max(window)) if window else float("nan"),
        "retention_cutoff_cycle": float(start),
    }


def _attach_retention_features(
    rows: Sequence[Mapping[str, Any]],
    history: Mapping[int, Mapping[int, float]],
) -> list[dict[str, Any]]:
    attached: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        record.update(
            _retention_features(
                history,
                cell_id=int(row["cell_id"]),
                cutoff_cycle=int(row["start_rpt_cycle"]),
            )
        )
        attached.append(record)
    return attached


def _fit_retention_obs_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_model: Mapping[str, Any],
    alpha: float,
) -> dict[str, Any]:
    baseline = np.asarray([_predict_obs(baseline_model, row) for row in rows], dtype=np.float64)
    features = np.asarray([_retention_feature_vector(row) for row in rows], dtype=np.float64)
    design = np.column_stack([baseline, features])
    target = np.asarray([float(row["delta_q_obs_mah"]) for row in rows], dtype=np.float64)
    return {
        "feature_mode": RETENTION_FEATURE_MODE,
        "ridge": _ridge_fit(design, target, alpha),
        "baseline_model": baseline_model,
        "alpha": float(alpha),
    }


def _select_retention_alpha(
    rows: Sequence[Mapping[str, Any]],
    *,
    shrinkage_weight: float,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> tuple[float, float]:
    """Nested cell-LOO Ridge alpha selection inside one outer fold.

    Matches ``_fit_obs_model`` by fitting on non-rollover (``< 66 mAh``) rows
    while evaluating held-out cells on all finite intervals so rollover rows
    remain in the LOO denominator.
    """
    cells = sorted({int(row["cell_id"]) for row in rows})
    scores: list[tuple[float, float]] = []
    for alpha in alphas:
        errors: list[float] = []
        for cell in cells:
            train = [
                row
                for row in rows
                if int(row["cell_id"]) != cell
                and math.isfinite(float(row["delta_q_obs_mah"]))
                and float(row["delta_q_obs_mah"]) < 66.0
            ]
            held = [
                row
                for row in rows
                if int(row["cell_id"]) == cell
                and math.isfinite(float(row["delta_q_obs_mah"]))
            ]
            if not train or not held:
                continue
            baseline_model = _fit_obs_model(train, shrinkage_weight=shrinkage_weight)
            model = _fit_retention_obs_model(train, baseline_model=baseline_model, alpha=alpha)
            errors.extend(abs(_predict_obs(model, row) - float(row["delta_q_obs_mah"])) for row in held)
        scores.append((float(np.mean(errors)) if errors else float("inf"), float(alpha)))
    return min(scores, key=lambda item: (item[0], item[1]))


def _select_retention_obs_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    shrinkage_weight: float | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Whole-cell strictly nested LOO comparison of the strict-cutoff retention model.

    The outer LOO holds out every cell once. Inside each outer fold, BOTH the
    RPT median baseline ``shrinkage_weight`` (when ``shrinkage_weight is None``)
    and the Ridge ``alpha`` are selected by inner cell-LOO using ONLY the
    remaining cells (fitting on non-rollover ``< 66 mAh`` rows without pre-fold
    imputation), and the held-out cell is scored on ALL finite intervals
    (including ``>= 66 mAh`` rollover rows).
    """
    finite_rows = [row for row in rows if math.isfinite(float(row["delta_q_obs_mah"]))]
    eligible = [row for row in finite_rows if float(row["delta_q_obs_mah"]) < 66.0]
    if not eligible:
        raise ValueError("no non-rollover development intervals for retention model")
    cells = sorted({int(row["cell_id"]) for row in finite_rows})
    retention_errors: list[float] = []
    baseline_errors: list[float] = []
    nonroll_ret_errors: list[float] = []
    nonroll_base_errors: list[float] = []
    roll_ret_errors: list[float] = []
    roll_base_errors: list[float] = []
    outer_fold_weights: list[float] = []
    nested_weight = shrinkage_weight is None
    for cell in cells:
        train_all = [row for row in finite_rows if int(row["cell_id"]) != cell]
        train_fit = [row for row in train_all if float(row["delta_q_obs_mah"]) < 66.0]
        held = [row for row in finite_rows if int(row["cell_id"]) == cell]
        if not train_fit or not held:
            continue
        if nested_weight:
            baseline_model, _ = _select_obs_model(train_all)
            fold_weight = float(baseline_model["shrinkage_weight"])
        else:
            fold_weight = float(shrinkage_weight)
            baseline_model = _fit_obs_model(train_fit, shrinkage_weight=fold_weight)
        outer_fold_weights.append(fold_weight)
        _, alpha = _select_retention_alpha(train_all, shrinkage_weight=fold_weight)
        retention_model = _fit_retention_obs_model(train_fit, baseline_model=baseline_model, alpha=alpha)
        for row in held:
            obs_value = float(row["delta_q_obs_mah"])
            base_err = abs(_predict_obs(baseline_model, row) - obs_value)
            ret_err = abs(_predict_obs(retention_model, row) - obs_value)
            baseline_errors.append(base_err)
            retention_errors.append(ret_err)
            if obs_value >= 66.0:
                roll_base_errors.append(base_err)
                roll_ret_errors.append(ret_err)
            else:
                nonroll_base_errors.append(base_err)
                nonroll_ret_errors.append(ret_err)
    retention_mae = float(np.mean(retention_errors)) if retention_errors else float("inf")
    baseline_mae = float(np.mean(baseline_errors)) if baseline_errors else float("inf")
    if nested_weight:
        baseline_model, _ = _select_obs_model(finite_rows)
        final_weight = float(baseline_model["shrinkage_weight"])
    else:
        final_weight = float(shrinkage_weight)
        baseline_model = _fit_obs_model(eligible, shrinkage_weight=final_weight)
    selected_cv, selected_alpha = _select_retention_alpha(finite_rows, shrinkage_weight=final_weight)
    model = _fit_retention_obs_model(eligible, baseline_model=baseline_model, alpha=selected_alpha)
    selected = retention_mae < baseline_mae
    info = {
        "method": "strict_cutoff_retention_ridge_on_rpt_median_baseline",
        "feature_mode": RETENTION_FEATURE_MODE if selected else RPT_ONLY_FEATURE_MODE,
        "feature_names": ["rpt_baseline_mah", *RETENTION_FEATURE_NAMES],
        "alpha_candidates": [float(alpha) for alpha in RIDGE_ALPHAS],
        "selected_alpha": selected_alpha,
        "inner_loo_cv_mae_mah": selected_cv,
        "loo_cell_count": len(cells),
        "loo_cv_mae_mah": retention_mae,
        "baseline_loo_cv_mae_mah": baseline_mae,
        "non_rollover_lt66_loo_cv_mae_mah": float(np.mean(nonroll_ret_errors)) if nonroll_ret_errors else None,
        "baseline_non_rollover_lt66_loo_cv_mae_mah": float(np.mean(nonroll_base_errors)) if nonroll_base_errors else None,
        "rollover_ge66_loo_cv_mae_mah": float(np.mean(roll_ret_errors)) if roll_ret_errors else None,
        "baseline_rollover_ge66_loo_cv_mae_mah": float(np.mean(roll_base_errors)) if roll_base_errors else None,
        "loo_cv_trimmed_mae_mah": _trimmed_mae(retention_errors),
        "loo_cv_lt5_hit_rate": float(np.mean(np.asarray(retention_errors) < 5.0)) if retention_errors else 0.0,
        "retention_model_selected": bool(selected),
        "nested_shrinkage_weight_selection": bool(nested_weight),
        "outer_fold_shrinkage_weights": sorted(set(outer_fold_weights)),
        "shrinkage_weight": final_weight,
        "training_interval_count": len(eligible),
        "evaluation_interval_count": len(retention_errors),
        "retention_cutoff_rule": "cycle <= start_rpt_cycle",
        "retention_future_cycles_excluded": True,
    }
    return (model if selected else None), info


def _sei_inventory_ratio(context: Mapping[str, Any], *, feature_source: str) -> float:
    planar_sei_mol = float(context["planar_sei_mol"])
    if not math.isfinite(planar_sei_mol) or planar_sei_mol <= 0.0:
        raise ValueError("planar_sei_mol must be finite and positive")
    if feature_source == "c_sei":
        concentration = context.get("negative_sei_concentration_mol_m3")
        if concentration is not None:
            concentration = float(concentration)
            if not math.isfinite(concentration) or concentration < 0.0:
                raise ValueError("negative_sei_concentration_mol_m3 must be finite and nonnegative")
            return concentration / SEI_CONCENTRATION_REFERENCE_MOL_M3
        return planar_sei_mol / SEI_INVENTORY_REFERENCE_MOL
    if feature_source == "planar_sei_mol":
        return planar_sei_mol / SEI_INVENTORY_REFERENCE_MOL
    raise ValueError(f"unsupported SEI feature source {feature_source!r}")


def _sei_thickness_terms(
    context: Mapping[str, Any],
    v: float,
    *,
    feature_source: str,
    inventory_exponent: float,
    v_exponent: float,
) -> tuple[float, float]:
    """Native PyBaMM PDE scale: L0 and the ``eps_s_n`` area prefactor.

    ``Negative SEI thickness`` is ``c_SEI * V_bar_SEI / a`` with
    ``a = 3 * eps_s / R``, so the thickness is proportional to the normalized
    SEI concentration, the inverse active fraction ``0.64 / eps_s_n``, and
    ``10**V``; the delithiation response carries the area factor
    ``eps_s_n / 0.64``.
    """
    eps_s_n = float(context["eps_s_n"])
    if not math.isfinite(eps_s_n) or eps_s_n <= 0.0:
        raise ValueError("eps_s_n must be finite and positive")
    ratio = _sei_inventory_ratio(context, feature_source=feature_source)
    thickness = (
        ratio**inventory_exponent
        * (SEI_ACTIVE_FRACTION_REFERENCE / eps_s_n)
        * 10.0 ** (v_exponent * v)
    )
    return float(thickness), float(eps_s_n / SEI_ACTIVE_FRACTION_REFERENCE)


def _physical_response(
    theta: Sequence[float],
    context: Mapping[str, Any],
    parameters: Sequence[float],
    *,
    feature_source: str = "planar_sei_mol",
    inventory_exponent: float = 1.0,
    v_exponent: float = 1.0,
) -> float:
    log10_a, log10_b, c_d, c_h, c_rpt = (float(value) for value in parameters)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (7,):
        raise ValueError("the physical SEI response requires seven log10 coordinates")
    d = float(theta[0]) + 17.0
    v = float(theta[1]) + 4.2
    l0, prefactor = _sei_thickness_terms(
        context,
        v,
        feature_source=feature_source,
        inventory_exponent=inventory_exponent,
        v_exponent=v_exponent,
    )
    protocol = str(context.get("source_protocol_code", ""))
    log10_m = (
        c_d * float(protocol == "D")
        + c_h * float(protocol == "H")
        + c_rpt * (int(context["start_rpt_cycle"]) - 300) / 100.0
    )
    growth = 10.0**log10_b * 10.0**log10_m * 10.0**d
    return prefactor * 10.0**log10_a * 10.0 ** (-v) * (math.sqrt(l0 * l0 + growth) - l0)


def _response_grid(
    theta0: np.ndarray,
    theta1: np.ndarray,
    context: Mapping[str, Any],
    model: Mapping[str, Any],
) -> np.ndarray:
    """Vectorized response over theta0/theta1 with the remaining coordinates fixed."""
    log10_a, log10_b, c_d, c_h, c_rpt = (float(value) for value in model["parameters"])
    d = np.asarray(theta0, dtype=np.float64) + 17.0
    v = np.asarray(theta1, dtype=np.float64) + 4.2
    eps_s_n = float(context["eps_s_n"])
    if not math.isfinite(eps_s_n) or eps_s_n <= 0.0:
        raise ValueError("eps_s_n must be finite and positive")
    ratio = _sei_inventory_ratio(context, feature_source=str(model["sei_feature_source"]))
    inventory_exponent = float(model["inventory_exponent"])
    v_exponent = float(model["v_exponent"])
    l0 = ratio**inventory_exponent * (SEI_ACTIVE_FRACTION_REFERENCE / eps_s_n) * 10.0 ** (v_exponent * v)
    prefactor = eps_s_n / SEI_ACTIVE_FRACTION_REFERENCE
    protocol = str(context.get("source_protocol_code", ""))
    log10_m = (
        c_d * float(protocol == "D")
        + c_h * float(protocol == "H")
        + c_rpt * (int(context["start_rpt_cycle"]) - 300) / 100.0
    )
    growth = 10.0**log10_b * 10.0**log10_m * 10.0**d
    return prefactor * 10.0**log10_a * 10.0 ** (-v) * (np.sqrt(l0 * l0 + growth) - l0)


def _fit_physical_parameters(
    rows: Sequence[Mapping[str, Any]],
    *,
    feature_source: str,
    inventory_exponent: float = 1.0,
    v_exponent: float = 1.0,
) -> np.ndarray:
    from scipy.optimize import least_squares

    theta = [np.asarray(row["theta_log10"], dtype=np.float64) for row in rows]
    contexts = [row["context"] for row in rows]
    observed = np.asarray([float(row["dq_sim_mah"]) for row in rows], dtype=np.float64)

    def residual(parameters: np.ndarray) -> np.ndarray:
        predicted = np.asarray(
            [
                _physical_response(
                    t,
                    context,
                    parameters,
                    feature_source=feature_source,
                    inventory_exponent=inventory_exponent,
                    v_exponent=v_exponent,
                )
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
        feature_source=str(model["sei_feature_source"]),
        inventory_exponent=float(model["inventory_exponent"]),
        v_exponent=float(model["v_exponent"]),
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
    candidates: list[tuple[float, float, float, int]] = []
    comparisons: list[dict[str, Any]] = []
    for index, feature_source in enumerate(SEI_FEATURE_SOURCES):
        errors: list[float] = []
        for cell in cells:
            train = [row for row in eligible if int(row["cell_id"]) != cell]
            held = [row for row in eligible if int(row["cell_id"]) == cell]
            if not train or not held:
                continue
            parameters = _fit_physical_parameters(train, feature_source=feature_source)
            model = {
                "parameters": parameters,
                "inventory_exponent": 1.0,
                "v_exponent": 1.0,
                "sei_feature_source": feature_source,
            }
            errors.extend(abs(_predict_response(model, row["theta_log10"], row["context"]) - float(row["dq_sim_mah"])) for row in held)
        hit_rate = float(np.mean(np.asarray(errors) < 5.0)) if errors else 0.0
        trimmed_mae = _trimmed_mae(errors)
        cv_mae = float(np.mean(errors)) if errors else float("inf")
        candidates.append((hit_rate, trimmed_mae, cv_mae, index))
        comparisons.append(
            {
                "sei_feature_source": feature_source,
                "loo_cv_mae_mah": cv_mae,
                "loo_cv_trimmed_mae_mah": trimmed_mae,
                "loo_cv_lt5_hit_rate": hit_rate,
            }
        )
    hit_rate, trimmed_mae, cv_mae, index = min(
        candidates,
        key=lambda item: (-item[0], item[1], item[2], item[3]),
    )
    feature_source = SEI_FEATURE_SOURCES[index]
    parameters = _fit_physical_parameters(eligible, feature_source=feature_source)
    model = {
        "parameters": parameters.tolist(),
        "inventory_exponent": 1.0,
        "v_exponent": 1.0,
        "sei_feature_source": feature_source,
    }
    theta0_support = [float(prior[0].lower), float(prior[0].upper)]
    theta1_support = [float(prior[1].lower), float(prior[1].upper)]
    box = {
        "theta0_log10_support": theta0_support,
        "theta1_log10_support": theta1_support,
        "grid_points": INVERSE_GRID_POINTS,
        "grid_points_per_axis": [INVERSE_GRID_POINTS, INVERSE_GRID_POINTS],
        "level_set_tolerance_mah": INVERSE_LEVEL_TOLERANCE_MAH,
        "selection_rule": "nearest standardized L2 distance to the Li2025 prior modes within the min-error + tolerance level set",
        "auxiliary_coordinates": "registered_prior_modes",
        "registered_bounds": [[float(item.lower), float(item.upper)] for item in prior],
    }
    return model, {
        "method": "parabolic_sei_diffusion_growth_native_pde_scale",
        "fit_method": "soft_l1_least_squares_with_deterministic_coordinate_search",
        "equation": "eps_s_n/0.64 * 10^log10_A * 10^-V * (sqrt(L0^2 + 10^log10_B * M * 10^D) - L0) with L0 = ratio * 0.64/eps_s_n * 10^V",
        "inventory_exponent": 1.0,
        "v_exponent": 1.0,
        "sei_feature_source": feature_source,
        "sei_feature_source_candidates": comparisons,
        "sei_concentration_reference_mol_m3": SEI_CONCENTRATION_REFERENCE_MOL_M3,
        "sei_active_fraction_reference": SEI_ACTIVE_FRACTION_REFERENCE,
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
        "inverse_box": box,
    }


def _triangular_std(spec: Any) -> float:
    lower, mode, upper = float(spec.lower), float(spec.mode), float(spec.upper)
    variance = (
        lower * lower
        + mode * mode
        + upper * upper
        - lower * mode
        - lower * upper
        - mode * upper
    ) / 18.0
    return float(math.sqrt(max(variance, 1e-24)))


def _invert_response(
    model: Mapping[str, Any],
    context: Mapping[str, Any],
    target_dq_mah: float,
    *,
    prior: Sequence[Any],
) -> tuple[list[float], float, dict[str, Any]]:
    """Deterministic 2D SEI-box inverse with explicit reachability diagnostics.

    The registered theta0/theta1 support rectangle is scanned on a fixed grid
    with the remaining five coordinates held at their Li2025 prior modes. The
    response is strictly increasing in theta0 and strictly decreasing in
    theta1, so the reachable minimum/maximum sit on the supporting rectangle
    corners ``(theta0_min, theta1_max)`` and ``(theta0_max, theta1_min)``.
    Among all grid points within ``min_error + tolerance`` of the target the
    point closest to the prior modes in triangular-standardized L2 distance is
    returned; ties fall back to the lexicographic grid order.
    """
    theta0 = np.linspace(float(prior[0].lower), float(prior[0].upper), INVERSE_GRID_POINTS, dtype=np.float64)
    theta1 = np.linspace(float(prior[1].lower), float(prior[1].upper), INVERSE_GRID_POINTS, dtype=np.float64)
    grid0, grid1 = np.meshgrid(theta0, theta1, indexing="ij")
    responses = _response_grid(grid0, grid1, context, model)
    reachable_min = float(responses[0, -1])
    reachable_max = float(responses[-1, 0])
    target = float(target_dq_mah)
    errors = np.abs(responses - target)
    min_error = float(np.min(errors))
    level = errors <= min_error + INVERSE_LEVEL_TOLERANCE_MAH
    scale0 = _triangular_std(prior[0])
    scale1 = _triangular_std(prior[1])
    distance = ((grid0 - float(prior[0].mode)) / scale0) ** 2 + ((grid1 - float(prior[1].mode)) / scale1) ** 2
    distance = np.where(level, distance, np.inf)
    best = float(np.min(distance))
    if not math.isfinite(best):
        raise ValueError("inverse level set is empty inside the registered 2D SEI box")
    flat = np.flatnonzero(distance == best)
    chosen = min(flat.tolist(), key=lambda idx: (float(grid0.flat[idx]), float(grid1.flat[idx])))
    i, j = divmod(int(chosen), responses.shape[1])
    theta = [float(grid0[i, j]), float(grid1[i, j])] + [float(item.mode) for item in prior[2:]]
    saturated = target > reachable_max or target < reachable_min
    diagnostics = {
        "reachable_dq_sim_mah_min": reachable_min,
        "reachable_dq_sim_mah_max": reachable_max,
        "inverse_saturated": bool(saturated),
        "inverse_abs_error_mah": float(abs(float(responses[i, j]) - target)),
        "level_set_point_count": int(np.count_nonzero(level)),
    }
    return theta, float(responses[i, j]), diagnostics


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
    # Leave missing RPT100 preceding deltas as NaN so _fit_obs_model and _predict_obs
    # handle missing history fold-locally without any pre-fold cross-cell imputation.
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


def _serialize_keyed_medians(values: Mapping[tuple[Any, ...], float]) -> list[list[Any]]:
    return [[*key, float(value)] for key, value in sorted(values.items())]


def _deserialize_keyed_medians(entries: Sequence[Sequence[Any]], *, arity: int) -> dict[tuple[Any, ...], float]:
    result: dict[tuple[Any, ...], float] = {}
    for entry in entries:
        if len(entry) != arity + 1:
            raise ValueError("serialized median entry has the wrong arity")
        key = tuple(entry[:arity])
        result[key] = float(entry[arity])
    return result


def _serialize_ridge(model: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "active": [bool(value) for value in np.asarray(model["active"], dtype=bool).tolist()],
        "medians": [float(value) for value in np.asarray(model["medians"], dtype=np.float64).tolist()],
        "x_mean": [float(value) for value in np.asarray(model["x_mean"], dtype=np.float64).tolist()],
        "x_scale": [float(value) for value in np.asarray(model["x_scale"], dtype=np.float64).tolist()],
        "coef": [float(value) for value in np.asarray(model["coef"], dtype=np.float64).tolist()],
        "alpha": float(model["alpha"]),
    }


def _deserialize_ridge(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "active": np.asarray(payload["active"], dtype=bool),
        "medians": np.asarray(payload["medians"], dtype=np.float64),
        "x_mean": np.asarray(payload["x_mean"], dtype=np.float64),
        "x_scale": np.asarray(payload["x_scale"], dtype=np.float64),
        "coef": np.asarray(payload["coef"], dtype=np.float64),
        "alpha": float(payload["alpha"]),
    }


def _serialize_obs_model(model: Mapping[str, Any]) -> dict[str, Any]:
    if model.get("feature_mode") == RETENTION_FEATURE_MODE:
        return {
            "feature_mode": RETENTION_FEATURE_MODE,
            "ridge": _serialize_ridge(model["ridge"]),
            "baseline_model": _serialize_obs_model(model["baseline_model"]),
            "alpha": float(model["alpha"]),
        }
    return {
        "feature_mode": RPT_ONLY_FEATURE_MODE,
        "group_medians": _serialize_keyed_medians(model["group_medians"]),
        "stage_medians": _serialize_keyed_medians(model["stage_medians"]),
        "previous_medians": _serialize_keyed_medians(model["previous_medians"]),
        "overall": float(model["overall"]),
        "shrinkage_weight": float(model["shrinkage_weight"]),
        "training_interval_count": int(model["training_interval_count"]),
    }


def _deserialize_obs_model(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("feature_mode") == RETENTION_FEATURE_MODE:
        return {
            "feature_mode": RETENTION_FEATURE_MODE,
            "ridge": _deserialize_ridge(payload["ridge"]),
            "baseline_model": _deserialize_obs_model(payload["baseline_model"]),
            "alpha": float(payload["alpha"]),
        }
    return {
        "feature_mode": RPT_ONLY_FEATURE_MODE,
        "group_medians": _deserialize_keyed_medians(payload["group_medians"], arity=3),
        "stage_medians": _deserialize_keyed_medians(payload["stage_medians"], arity=2),
        "previous_medians": _deserialize_keyed_medians(payload["previous_medians"], arity=2),
        "overall": float(payload["overall"]),
        "shrinkage_weight": float(payload["shrinkage_weight"]),
        "training_interval_count": int(payload["training_interval_count"]),
    }


def _serialize_response_model(model: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "parameters": [float(value) for value in model["parameters"]],
        "inventory_exponent": float(model["inventory_exponent"]),
        "v_exponent": float(model["v_exponent"]),
        "sei_feature_source": str(model["sei_feature_source"]),
    }


def _deserialize_response_model(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "parameters": [float(value) for value in payload["parameters"]],
        "inventory_exponent": float(payload["inventory_exponent"]),
        "v_exponent": float(payload["v_exponent"]),
        "sei_feature_source": str(payload["sei_feature_source"]),
    }


def _fit_development_bundle(
    *,
    observed_rows: Sequence[Mapping[str, Any]],
    response_rows: Sequence[Mapping[str, Any]],
    cycle0_rows: Sequence[Mapping[str, Any]],
    prior: Sequence[Any],
    excluded_cell_id: int | None,
    retention_available: bool,
) -> dict[str, Any]:
    def keep(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [row for row in rows if excluded_cell_id is None or int(row["cell_id"]) != excluded_cell_id]

    fit_obs_rows = keep(observed_rows)
    fit_response_rows = keep(response_rows)
    fit_cycle0_rows = keep(cycle0_rows)
    obs_model, obs_info = _select_obs_model(fit_obs_rows)
    obs_info = {**obs_info, "feature_mode": RPT_ONLY_FEATURE_MODE}
    if retention_available:
        retention_model, retention_info = _select_retention_obs_model(
            fit_obs_rows,
            shrinkage_weight=None,
        )
        obs_info = {
            **obs_info,
            "retention_comparison": retention_info,
            "retention_cutoff_rule": "cycle <= start_rpt_cycle",
            "retention_future_cycles_excluded": True,
        }
        if retention_model is not None:
            obs_model = retention_model
            obs_info = {
                **obs_info,
                "feature_mode": RETENTION_FEATURE_MODE,
                "selected_alpha": retention_info["selected_alpha"],
                "loo_cv_mae_mah": retention_info["loo_cv_mae_mah"],
                "loo_cv_trimmed_mae_mah": retention_info["loo_cv_trimmed_mae_mah"],
                "loo_cv_lt5_hit_rate": retention_info["loo_cv_lt5_hit_rate"],
                "baseline_loo_cv_mae_mah": retention_info["baseline_loo_cv_mae_mah"],
                "retention_model_selected": True,
            }
        else:
            obs_info = {
                **obs_info,
                "baseline_loo_cv_mae_mah": retention_info["baseline_loo_cv_mae_mah"],
                "retention_model_selected": False,
            }
    response_model, response_info = _select_response_model(fit_response_rows, prior=prior)
    q0_model, q0_info = _fit_q0_model(fit_cycle0_rows)
    q0_values = [float(row["q0_ah"]) for row in fit_cycle0_rows]
    previous_medians: dict[tuple[str, int], float] = {}
    buckets: dict[tuple[str, int], list[float]] = {}
    for row in fit_obs_rows:
        value = float(row["delta_q_prev_mah"])
        if math.isfinite(value):
            key = (str(row["previous_protocol_code"]), int(row["start_rpt_cycle"]))
            buckets.setdefault(key, []).append(value)
    for key, values in sorted(buckets.items()):
        previous_medians[key] = float(np.median(values))
    return {
        "excluded_cell_id": excluded_cell_id,
        "observed_delta_q_model": obs_model,
        "observed_delta_q_info": obs_info,
        "response_model": response_model,
        "response_info": response_info,
        "q0_model": q0_model,
        "q0_info": q0_info,
        "q0_median_fallback_ah": float(np.median(q0_values)) if q0_values else None,
        "previous_delta_medians": previous_medians,
        "training_interval_count": len(fit_obs_rows),
        "training_response_particle_count": len(fit_response_rows),
    }


def _serialize_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "excluded_cell_id": bundle["excluded_cell_id"],
        "observed_delta_q_model": _serialize_obs_model(bundle["observed_delta_q_model"]),
        "observed_delta_q_info": bundle["observed_delta_q_info"],
        "response_model": _serialize_response_model(bundle["response_model"]),
        "response_info": bundle["response_info"],
        "q0_model": None if bundle["q0_model"] is None else _serialize_ridge(bundle["q0_model"]),
        "q0_info": bundle["q0_info"],
        "q0_median_fallback_ah": bundle["q0_median_fallback_ah"],
        "previous_delta_medians": _serialize_keyed_medians(bundle["previous_delta_medians"]),
        "training_interval_count": int(bundle["training_interval_count"]),
        "training_response_particle_count": int(bundle["training_response_particle_count"]),
    }


def _deserialize_bundle(payload: Mapping[str, Any]) -> dict[str, Any]:
    excluded = payload["excluded_cell_id"]
    return {
        "excluded_cell_id": None if excluded is None else int(excluded),
        "observed_delta_q_model": _deserialize_obs_model(payload["observed_delta_q_model"]),
        "observed_delta_q_info": dict(payload["observed_delta_q_info"]),
        "response_model": _deserialize_response_model(payload["response_model"]),
        "response_info": dict(payload["response_info"]),
        "q0_model": None if payload.get("q0_model") is None else _deserialize_ridge(payload["q0_model"]),
        "q0_info": dict(payload.get("q0_info") or {}),
        "q0_median_fallback_ah": payload.get("q0_median_fallback_ah"),
        "previous_delta_medians": _deserialize_keyed_medians(payload.get("previous_delta_medians", []), arity=2),
        "training_interval_count": int(payload.get("training_interval_count", 0)),
        "training_response_particle_count": int(payload.get("training_response_particle_count", 0)),
    }


def _predict_target(
    target: Mapping[str, Any],
    *,
    intervals: Sequence[Mapping[str, Any]],
    bundle: Mapping[str, Any],
    prior: Sequence[Any],
    target_split: str,
    cache: Mapping[tuple[int, int], tuple[float, str]],
    retention_history: Mapping[int, Mapping[int, float]] | None,
) -> dict[str, Any]:
    interval = target["interval"]
    context = target["context"]
    cell_id = int(interval["cell_id"])
    start = int(interval["start_rpt_cycle"])
    obs_model = bundle["observed_delta_q_model"]
    response_model = bundle["response_model"]
    q0_model = bundle["q0_model"]
    exact_q0 = cache.get((cell_id, start))
    if exact_q0 is not None:
        q0_ah, q0_path = exact_q0
        q0_source = "exact_start_cycle0_measurement"
    elif q0_model is not None:
        q0_ah = float(context["q_start_ah"]) + float(
            _ridge_predict(q0_model, np.asarray([_q0_feature_vector(context)]))[0]
        ) / 1000.0
        q0_path = None
        q0_source = "start_state_ridge_fallback"
    elif bundle["q0_median_fallback_ah"] is not None:
        q0_ah = float(bundle["q0_median_fallback_ah"])
        q0_path = None
        q0_source = "development_cycle0_median_fallback"
    else:
        q0_ah = float(context["q_start_ah"])
        q0_path = None
        q0_source = "start_observation_fallback"

    prev = _previous_interval(interval, intervals)
    q_prev = None
    if prev is not None:
        try:
            q_prev = _capacity_ah(prev["start_observation_qv_path"])
        except (OSError, ValueError, KeyError):
            q_prev = None
    q_start = float(context["q_start_ah"])
    previous_code = "" if prev is None else str(prev.get("source_protocol_code", ""))
    if q_prev is None:
        delta_prev = float(bundle["previous_delta_medians"].get((previous_code, start), 0.0))
    else:
        delta_prev = (q_prev - q_start) * 1000.0
    obs_row: dict[str, Any] = {
        "source_protocol_code": str(interval.get("source_protocol_code", "")),
        "previous_protocol_code": previous_code,
        "start_rpt_cycle": start,
        "q_start_ah": q_start,
        "delta_q_prev_mah": delta_prev,
    }
    obs_feature_mode = str(obs_model.get("feature_mode", RPT_ONLY_FEATURE_MODE))
    if obs_feature_mode == RETENTION_FEATURE_MODE:
        if retention_history is None:
            raise ValueError("the frozen observed-capacity model requires --retention-csv for this export")
        obs_row.update(_retention_features(retention_history, cell_id=cell_id, cutoff_cycle=start))
    dq_obs_mah = _predict_obs(obs_model, obs_row)
    q0_offset_mah = float(q0_ah - q_start) * 1000.0
    target_dq_sim_mah = q0_offset_mah + float(dq_obs_mah)
    theta, dq_sim_mah, inverse = _invert_response(
        response_model,
        context,
        target_dq_sim_mah,
        prior=prior,
    )
    bounds = [[float(item.lower), float(item.upper)] for item in prior]
    if any(value < bound[0] - 1e-12 or value > bound[1] + 1e-12 for value, bound in zip(theta, bounds, strict=True)):
        raise ValueError(f"inverse response left registered support for cell_{cell_id} RPT{start}")
    predicted_q100 = q0_ah - dq_sim_mah / 1000.0
    return {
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
        "response_inverse_abs_error_mah": float(inverse["inverse_abs_error_mah"]),
        "reachable_dq_sim_mah_min": float(inverse["reachable_dq_sim_mah_min"]),
        "reachable_dq_sim_mah_max": float(inverse["reachable_dq_sim_mah_max"]),
        "inverse_saturated": bool(inverse["inverse_saturated"]),
        "inverse_level_set_point_count": int(inverse["level_set_point_count"]),
        "planar_sei_mol": float(context["planar_sei_mol"]),
        "negative_sei_concentration_mol_m3": context.get("negative_sei_concentration_mol_m3"),
        "eps_s_n": float(context["eps_s_n"]),
        "sei_inventory_source": context["sei_inventory_source"],
        "sei_feature_source": str(response_model["sei_feature_source"]),
        "inventory_exponent": float(response_model["inventory_exponent"]),
        "v_exponent": float(response_model["v_exponent"]),
        "obs_feature_mode": obs_feature_mode,
        "retention_cutoff_cycle": int(start),
        "retention_future_cycles_excluded": True,
        "registered_7d_bounds": bounds,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _write_posteriors(
    targets: Sequence[Mapping[str, Any]],
    *,
    intervals: Sequence[Mapping[str, Any]],
    bundles: Mapping[int | None, Mapping[str, Any]],
    prior: Sequence[Any],
    target_split: str,
    posterior_dir: Path,
    cache: Mapping[tuple[int, int], tuple[float, str]],
    retention_history: Mapping[int, Mapping[int, float]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    posteriors: list[dict[str, Any]] = []
    obs_specs: dict[str, Any] = {}
    response_specs: dict[str, Any] = {}
    q0_specs: dict[str, Any] = {}
    for target in targets:
        interval = target["interval"]
        cell_id = int(interval["cell_id"])
        start = int(interval["start_rpt_cycle"])
        excluded = cell_id if target_split == "development" else None
        if excluded not in bundles:
            raise ValueError(f"no frozen development bundle for excluded cell {excluded!r}")
        bundle = bundles[excluded]
        posterior = _predict_target(
            target,
            intervals=intervals,
            bundle=bundle,
            prior=prior,
            target_split=target_split,
            cache=cache,
            retention_history=retention_history,
        )
        _write_json(
            posterior_dir / f"joule_mj1_cell_{cell_id}_rpt_{start}_{int(interval['end_rpt_cycle'])}_posterior.json",
            posterior,
        )
        posteriors.append(posterior)
        key = f"{cell_id}:{start}"
        obs_specs[key] = bundle["observed_delta_q_info"]
        response_specs[key] = bundle["response_info"]
        q0_specs[key] = {
            **bundle["q0_info"],
            "q0_source": posterior["q0_source"],
            "q0_source_path": posterior["q0_source_path"],
        }
    return posteriors, obs_specs, response_specs, q0_specs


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
    retention_csv: str | Path | None = None,
) -> dict[str, Any]:
    if target_split not in ("validation", "development"):
        raise ValueError("target_split must be validation or development")
    model_dir = _validate_output_dir(model_output_dir, label="model-output-dir")
    posterior_dir = _validate_output_dir(posterior_output_dir, label="posterior-output-dir")
    roster_path = _resolve_input(roster_path)
    reload_summary_path = _resolve_input(endpoint_reload_summary_path)
    endpoint_root = _resolve_input(endpoint_reload_root)
    diagnostic_root = _resolve_input(diagnostic_pools_root)
    retention_history = None
    if retention_csv is not None:
        retention_history = _load_retention_history(_resolve_input(retention_csv))
    intervals, reload_rows = _load_inputs(roster_path, reload_summary_path)
    prior = load_li2025_7d_prior()

    observed_rows = _observed_training_rows(intervals)
    if retention_history is not None:
        observed_rows = _attach_retention_features(observed_rows, retention_history)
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

    excluded_cells = sorted(
        {
            int(target["interval"]["cell_id"]) if target_split == "development" else None
            for target in targets
        },
        key=lambda value: -1 if value is None else value,
    )
    bundles: dict[int | None, dict[str, Any]] = {}
    for excluded_cell in excluded_cells:
        bundles[excluded_cell] = _fit_development_bundle(
            observed_rows=observed_rows,
            response_rows=response_rows,
            cycle0_rows=cycle0_rows,
            prior=prior,
            excluded_cell_id=excluded_cell,
            retention_available=retention_history is not None,
        )
    output_posteriors, obs_specs, response_specs, q0_specs = _write_posteriors(
        targets,
        intervals=intervals,
        bundles=bundles,
        prior=prior,
        target_split=target_split,
        posterior_dir=posterior_dir,
        cache=cache,
        retention_history=retention_history,
    )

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
    first_bundle = bundles[excluded_cells[0]]
    observed_feature_modes = sorted(
        {str(bundle["observed_delta_q_info"]["feature_mode"]) for bundle in bundles.values()}
    )
    spec = {
        "schema_version": 1,
        "model": "joule_mj1_mscc_7d_conditional_predictor_v4",
        "target_split": target_split,
        "training_split": "development",
        "terminal_observation_used": False,
        "fit_replay_only": False,
        "development_training": {
            "observed_delta_q": first_bundle["observed_delta_q_info"],
            "p2d_response": first_bundle["response_info"],
            "p2d_particle_pool": pool_info,
            "q0_fallback": first_bundle["q0_info"],
        },
        "q0_source_by_target_interval": q0_specs,
        "observed_delta_model_by_target_interval": obs_specs,
        "response_model_by_target_interval": response_specs,
        "target_interval_count": len(output_posteriors),
        "target_interval_keys": [
            [int(row["cell_id"]), int(row["start_rpt_cycle"]), int(row["end_rpt_cycle"])]
            for row in (item["interval"] for item in targets)
        ],
        "frozen_models": [_serialize_bundle(bundles[excluded]) for excluded in excluded_cells],
        "observed_feature_modes": observed_feature_modes,
        "observed_feature_mode": observed_feature_modes[0] if len(observed_feature_modes) == 1 else "mixed",
        "retention_csv": None if retention_csv is None else str(_resolve_input(retention_csv)),
        "retention_cutoff_cycle": "start_rpt_cycle",
        "retention_cutoff_rule": "cycle <= start_rpt_cycle",
        "retention_future_cycles_excluded": True,
        "protocol_history_note": "previous protocol is read from the same-cell roster row whose end_rpt_cycle equals target start_rpt_cycle; source_protocol_history is not indexed",
        "sei_inventory_source": "native checkpoint pending_handoff.target_solid_lithium and the volume-averaged native 'Negative SEI concentration [mol.m-3]'; synthetic tests without native_state.pkl use the registered 0.0007 mol reference plus planar handoff delta",
        "sei_concentration_reference_mol_m3": SEI_CONCENTRATION_REFERENCE_MOL_M3,
        "inverse_rule": "registered theta0/theta1 support rectangle scanned on a 201x201 grid with theta2..theta6 at their registered prior modes; nearest standardized-L2 point to the prior modes inside the min-error + 0.05 mAh level set; explicit reachable min/max and saturation flag",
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


def export_frozen(
    *,
    model_spec_path: str | Path,
    roster_path: str | Path,
    endpoint_reload_summary_path: str | Path,
    endpoint_reload_root: str | Path,
    target_split: str,
    posterior_output_dir: str | Path,
    cycle0_cache_dirs: Sequence[str | Path] = (),
    retention_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Pure-inference export from a frozen development ``predictor_spec.json``.

    No model is re-fitted and no terminal observation is read; the target
    start-state context, the optional Cycle-0 cache, and (when registered)
    the strictly truncated retention history are the only inputs.
    """
    if target_split not in ("development", "validation", "test"):
        raise ValueError("target_split must be development, validation, or test")
    spec_path = _resolve_input(model_spec_path)
    if not spec_path.is_file():
        raise FileNotFoundError(f"frozen predictor spec is missing: {spec_path}")
    spec = _read_json(spec_path)
    if not isinstance(spec, Mapping):
        raise ValueError("frozen predictor spec must be a JSON object")
    if not str(spec.get("model", "")).startswith("joule_mj1_mscc_7d_conditional_predictor_"):
        raise ValueError("frozen predictor spec does not declare a registered conditional-predictor model")
    if spec.get("training_split") != "development":
        raise ValueError("frozen predictor spec must be trained on the development split only")
    if spec.get("terminal_observation_used") is not False or spec.get("fit_replay_only") is not False:
        raise ValueError("frozen predictor spec carries a leakage marker and cannot be exported")
    frozen_models = spec.get("frozen_models")
    if not isinstance(frozen_models, list) or not frozen_models:
        raise ValueError("frozen predictor spec lacks serialized development models")
    posterior_dir = _validate_output_dir(posterior_output_dir, label="posterior-output-dir")
    retention_history = None
    if retention_csv is not None:
        retention_history = _load_retention_history(_resolve_input(retention_csv))
    intervals, reload_rows = _load_inputs(_resolve_input(roster_path), _resolve_input(endpoint_reload_summary_path))
    prior = load_li2025_7d_prior()
    endpoint_root = _resolve_input(endpoint_reload_root)
    targets = _target_rows(
        intervals,
        target_split=target_split,
        reload_rows=reload_rows,
        endpoint_root=endpoint_root,
    )
    if not targets:
        raise ValueError(f"no accepted start endpoints for target split {target_split!r}")
    bundles: dict[int | None, dict[str, Any]] = {}
    for payload in frozen_models:
        bundle = _deserialize_bundle(payload)
        bundles[bundle["excluded_cell_id"]] = bundle
    cache = _cycle0_cache([_resolve_input(path) for path in cycle0_cache_dirs])
    posteriors, obs_specs, response_specs, q0_specs = _write_posteriors(
        targets,
        intervals=intervals,
        bundles=bundles,
        prior=prior,
        target_split=target_split,
        posterior_dir=posterior_dir,
        cache=cache,
        retention_history=retention_history,
    )
    return {
        "predictor_spec": dict(spec),
        "posteriors": posteriors,
        "observed_delta_model_by_target_interval": obs_specs,
        "response_model_by_target_interval": response_specs,
        "q0_source_by_target_interval": q0_specs,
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
    fit.add_argument("--retention-csv", type=Path, default=None)
    frozen = subparsers.add_parser(
        "export-frozen",
        help="pure-inference export from a frozen development predictor_spec.json",
    )
    frozen.add_argument("--model-spec", type=Path, required=True)
    frozen.add_argument("--roster", type=Path, required=True)
    frozen.add_argument("--endpoint-reload-summary", type=Path, required=True)
    frozen.add_argument("--endpoint-reload-root", type=Path, required=True)
    frozen.add_argument("--target-split", choices=("development", "validation", "test"), required=True)
    frozen.add_argument("--posterior-output-dir", type=Path, required=True)
    frozen.add_argument("--cycle0-cache-dirs", type=Path, nargs="*", default=[])
    frozen.add_argument("--retention-csv", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "fit-and-export":
        result = fit_and_export(
            roster_path=args.roster,
            endpoint_reload_summary_path=args.endpoint_reload_summary,
            endpoint_reload_root=args.endpoint_reload_root,
            diagnostic_pools_root=args.diagnostic_pools_root,
            cycle0_cache_dirs=args.cycle0_cache_dirs,
            model_output_dir=args.model_output_dir,
            posterior_output_dir=args.posterior_output_dir,
            target_split=args.target_split,
            retention_csv=args.retention_csv,
        )
        predictions = result["posteriors"]
        summary = {
            "command": args.command,
            "target_split": args.target_split,
            "posterior_count": len(predictions),
            "training_particle_count": result["training_particles_manifest"]["training_particle_count"],
            "predicted_delta_q_sim_mah_min": min(row["predicted_delta_q_sim_mah"] for row in predictions),
            "predicted_delta_q_sim_mah_median": float(np.median([row["predicted_delta_q_sim_mah"] for row in predictions])),
            "predicted_delta_q_sim_mah_max": max(row["predicted_delta_q_sim_mah"] for row in predictions),
            "observed_feature_modes": result["predictor_spec"]["observed_feature_modes"],
            "model_output_dir": result["model_output_dir"],
            "posterior_output_dir": result["posterior_output_dir"],
        }
    else:
        result = export_frozen(
            model_spec_path=args.model_spec,
            roster_path=args.roster,
            endpoint_reload_summary_path=args.endpoint_reload_summary,
            endpoint_reload_root=args.endpoint_reload_root,
            target_split=args.target_split,
            posterior_output_dir=args.posterior_output_dir,
            cycle0_cache_dirs=args.cycle0_cache_dirs,
            retention_csv=args.retention_csv,
        )
        predictions = result["posteriors"]
        summary = {
            "command": args.command,
            "target_split": args.target_split,
            "posterior_count": len(predictions),
            "predicted_delta_q_sim_mah_min": min(row["predicted_delta_q_sim_mah"] for row in predictions),
            "predicted_delta_q_sim_mah_median": float(np.median([row["predicted_delta_q_sim_mah"] for row in predictions])),
            "predicted_delta_q_sim_mah_max": max(row["predicted_delta_q_sim_mah"] for row in predictions),
            "terminal_observation_used": False,
            "posterior_output_dir": result["posterior_output_dir"],
        }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
