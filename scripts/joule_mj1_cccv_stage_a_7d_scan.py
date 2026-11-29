#!/usr/bin/env python3
"""Run the fixed 48-row Stage A CCCV 7D scan and development-only LOO fits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from project_paths import PROJECT_ROOT


SHARED_CONFIG = PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
MODEL_DIR = PROJECT_ROOT / "model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1"
TEST_CELL_IDS = (22, 43, 66)
CELL_INTERVALS = (
    (60, 200, "M"),
    (77, 200, "H"),
    (33, 300, "D"),
    (47, 300, "M"),
    (8, 400, "D"),
    (21, 400, "H"),
)
POINT_COORDINATES = {
    "prior_mode": [-18.008423, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
    "B0": [-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0],
    "S": [-17.25, -4.522879, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
    "S_D": [-17.0, -4.522879, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
    "S_V": [-17.25, -4.282255, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
    "S_cr": [-17.25, -4.522879, -7.0, -10.0, -17.525828, -8.546775, -20.0],
    "S_lam": [-17.25, -4.522879, -7.0, -10.0, -17.525828, -8.0, -24.276558],
}
POINT_ORDER = tuple(POINT_COORDINATES)
LOSS_NAMES = (
    "planar_sei_lithium_loss_mol",
    "crack_sei_lithium_loss_mol",
    "plating_lithium_loss_mol",
    "negative_lam_lithium_loss_mol",
    "positive_lam_lithium_loss_mol",
)
STRESS_NAMES = (
    "compressive_stress_pa_s_total",
    "tensile_stress_pa_s_total",
    "compressive_stress_power_integral_s_total",
    "tensile_stress_power_integral_s_total",
    "peak_compressive_stress_pa",
    "peak_tensile_stress_pa",
)
ROW_GROUP_COUNTS = {
    "nominal_7d_scan": 42,
    "lam_diagnostic_control": 2,
    "counterfactual_protocol_control": 4,
}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object in {path}")
    return dict(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _number(value: Any) -> float | None:
    return float(value) if _finite(value) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _source_contract() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    payload = _json(SHARED_CONFIG)
    rows = payload.get("cell_endpoints")
    if not isinstance(rows, list):
        raise ValueError("shared endpoint config has no cell_endpoints list")
    by_cell = {
        int(row["cell_id"]): dict(row)
        for row in rows
        if isinstance(row, Mapping) and isinstance(row.get("cell_id"), int)
    }
    if len(by_cell) != len(rows):
        raise ValueError("shared endpoint config has duplicate or malformed cell IDs")
    return payload, by_cell


def _registered_points() -> dict[str, dict[str, Any]]:
    """Load the live registered prior and verify all fixed coordinates against its box."""
    from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior
    from mscc_simulation.equation_diagnostic import B0_LOG10

    prior = load_li2025_7d_prior(DEFAULT_PRIOR_PATH)
    if len(prior) != 7:
        raise ValueError(f"registered 7D prior must have seven dimensions, got {len(prior)}")
    prior_mode = [float(spec.mode) for spec in prior]
    b0 = [float(value) for value in B0_LOG10]
    live = {"prior_mode": prior_mode, "B0": b0, **{k: list(v) for k, v in POINT_COORDINATES.items() if k not in ("prior_mode", "B0")}}
    points: dict[str, dict[str, Any]] = {}
    for name in POINT_ORDER:
        values = live[name]
        expected = POINT_COORDINATES[name]
        if len(values) != 7 or any(
            not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(values, expected)
        ):
            raise ValueError(f"registered coordinate for {name} differs from the fixed Stage A roster")
        for dim, (value, spec) in enumerate(zip(values, prior)):
            number = float(value)
            if not math.isfinite(number) or not float(spec.lower) <= number <= float(spec.upper):
                raise ValueError(
                    f"7D point {name} dimension {dim}={number} lies outside the registered closed prior"
                )
        mode = "prior_mode" if name == "prior_mode" else "b0_corner" if name == "B0" else "explicit"
        points[name] = {"name": name, "mode": mode, "values": [float(v) for v in values]}
    return points


def _resolve_checkpoints(results_dir: Path) -> dict[tuple[int, int], Path]:
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    checkpoints: dict[tuple[int, int], Path] = {}
    for cell_id, start_rpt, _ in CELL_INTERVALS:
        path = resolve_endpoint_checkpoint_path(
            results_dir=results_dir,
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            allow_missing=True,
        )
        if path is not None:
            checkpoints[(cell_id, start_rpt)] = path
    return checkpoints


def _validate_checkpoint(path: Path, cell_id: int, start_rpt: int, history: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"native RPT{start_rpt} checkpoint missing for cell {cell_id}: {path}")
    from mscc_simulation.cccv_engine import validate_nominal_cccv_checkpoint_provenance

    metadata = _json(path)
    validate_nominal_cccv_checkpoint_provenance(
        metadata,
        cell_id=cell_id,
        rpt_cycle=start_rpt,
        protocol_history=history,
        checkpoint_path=path,
        allow_mscc_upstream_diagnostic=False,
    )


def _row_id(cell_id: int, start_rpt: int, code: str, point: str, suffix: str = "") -> str:
    tail = f"_{suffix}" if suffix else ""
    return f"cell{cell_id}_r{start_rpt}_{start_rpt + 100}_{code}_{point}{tail}"


def _make_row(
    *,
    index: int,
    row_id: str,
    row_group: str,
    in_calibration_grid: bool,
    cell_id: int,
    start_rpt: int,
    nominal_code: str,
    protocol_code: str,
    counterfactual_code: str | None,
    point_name: str,
    point: Mapping[str, Any],
    checkpoint_path: Path,
    output_root: Path,
    model_dir: Path,
    history: str,
    lam_mode: str | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "row_id": row_id,
        "row_group": row_group,
        "in_calibration_grid": in_calibration_grid,
        "cell_id": cell_id,
        "start_rpt": start_rpt,
        "end_rpt": start_rpt + 100,
        "protocol_history": history,
        "nominal_protocol_code": nominal_code,
        "protocol_code": protocol_code,
        "counterfactual_protocol_code": counterfactual_code,
        "protocol_mode": "counterfactual_cccv" if counterfactual_code else "nominal_cccv",
        "is_counterfactual": counterfactual_code is not None,
        "checkpoint_path": str(checkpoint_path.expanduser().resolve()),
        "output_dir": str((output_root / f"row_{index:02d}_{row_id}").resolve()),
        "max_cycles": 100,
        "probe_every": 100,
        "eleven_d_mode": "B2",
        "eleven_d_selection": "draw0",
        "eleven_d_seed": 0,
        "eleven_d_count": 64,
        "model_dir": str(model_dir.expanduser().resolve()),
        "seven_d_point": point_name,
        "seven_d_mode": point["mode"],
        "seven_d_log10": [float(value) for value in point["values"]],
        "seven_d_source": point_name,
        "full_two_mode_rpt": False,
        "checkpoint_exported": False,
        "enable_stress_lam_telemetry": True,
        "extra_reservoir_ul": 0.0,
        "lam_mode": lam_mode,
        "lam_beta_n_log10": -8.0 if lam_mode else None,
        "volume_stress_mode": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }


def _registered_rows(
    *,
    checkpoint_by_cell_rpt: Mapping[tuple[int, int], Path],
    output_root: Path,
    model_dir: Path,
) -> list[dict[str, Any]]:
    points = _registered_points()
    _, endpoints = _source_contract()
    inputs: list[tuple[int, int, str, Path, str]] = []
    for cell_id, start_rpt, declared_code in CELL_INTERVALS:
        endpoint = endpoints.get(cell_id)
        if endpoint is None or endpoint.get("group") == "test" or cell_id in TEST_CELL_IDS:
            raise ValueError(f"Stage A 7D scan refuses unregistered or sealed test cell {cell_id}")
        history = endpoint.get("protocol_history")
        if not isinstance(history, str) or len(history) != 5:
            raise ValueError(f"shared endpoint config has no five-letter history for cell {cell_id}")
        nominal_code = history[start_rpt // 100]
        if nominal_code not in ("M", "D", "H") or nominal_code != declared_code:
            raise ValueError(
                f"registered nominal protocol {declared_code} does not match cell {cell_id} history {history}"
            )
        checkpoint = checkpoint_by_cell_rpt.get((cell_id, start_rpt))
        if checkpoint is None:
            raise FileNotFoundError(f"native RPT{start_rpt} checkpoint missing for cell {cell_id}")
        _validate_checkpoint(Path(checkpoint), cell_id, start_rpt, history)
        inputs.append((cell_id, start_rpt, nominal_code, Path(checkpoint), history))

    rows: list[dict[str, Any]] = []
    for cell_id, start_rpt, nominal_code, checkpoint, history in inputs:
        for point_name in POINT_ORDER:
            point = points[point_name]
            index = len(rows)
            rows.append(_make_row(
                index=index,
                row_id=_row_id(cell_id, start_rpt, nominal_code, point_name),
                row_group="nominal_7d_scan",
                in_calibration_grid=True,
                cell_id=cell_id,
                start_rpt=start_rpt,
                nominal_code=nominal_code,
                protocol_code=nominal_code,
                counterfactual_code=None,
                point_name=point_name,
                point=point,
                checkpoint_path=checkpoint,
                output_root=output_root,
                model_dir=model_dir,
                history=history,
            ))

    for cell_id, start_rpt, code in ((8, 400, "D"), (47, 300, "M")):
        input_row = next(item for item in inputs if item[0] == cell_id and item[1] == start_rpt)
        _, _, nominal_code, checkpoint, history = input_row
        index = len(rows)
        rows.append(_make_row(
            index=index,
            row_id=_row_id(cell_id, start_rpt, code, "S_lam", "asymmetric_stress"),
            row_group="lam_diagnostic_control",
            in_calibration_grid=False,
            cell_id=cell_id,
            start_rpt=start_rpt,
            nominal_code=nominal_code,
            protocol_code=nominal_code,
            counterfactual_code=None,
            point_name="S_lam",
            point=points["S_lam"],
            checkpoint_path=checkpoint,
            output_root=output_root,
            model_dir=model_dir,
            history=history,
            lam_mode="asymmetric_stress",
        ))

    for cell_id, start_rpt, code in ((8, 400, "M"), (8, 400, "H"), (47, 300, "D"), (47, 300, "H")):
        input_row = next(item for item in inputs if item[0] == cell_id and item[1] == start_rpt)
        _, _, nominal_code, checkpoint, history = input_row
        index = len(rows)
        rows.append(_make_row(
            index=index,
            row_id=_row_id(cell_id, start_rpt, code, "S", "counterfactual"),
            row_group="counterfactual_protocol_control",
            in_calibration_grid=False,
            cell_id=cell_id,
            start_rpt=start_rpt,
            nominal_code=nominal_code,
            protocol_code=code,
            counterfactual_code=code,
            point_name="S",
            point=points["S"],
            checkpoint_path=checkpoint,
            output_root=output_root,
            model_dir=model_dir,
            history=history,
        ))
    if len(rows) != 48 or [row["index"] for row in rows] != list(range(48)):
        raise RuntimeError("fixed Stage A 7D roster must contain ordered indices 0..47")
    if len({row["row_id"] for row in rows}) != 48:
        raise RuntimeError("fixed Stage A 7D roster has duplicate row IDs")
    return rows


def _validate_roster(
    manifest: Mapping[str, Any],
    *,
    verify_checkpoints: bool,
    manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != 48 or manifest.get("row_count") != 48:
        raise ValueError("Stage A 7D manifest must retain all 48 registered rows")
    if manifest.get("sealed_test_cells") != list(TEST_CELL_IDS):
        raise ValueError("Stage A 7D manifest sealed test cells do not match [22, 43, 66]")
    if manifest.get("group_counts") != ROW_GROUP_COUNTS:
        raise ValueError("Stage A 7D manifest group counts do not match the fixed 42/2/4 roster")
    if manifest.get("calibration_candidate_count") != 42 or manifest.get("diagnostic_control_count") != 6:
        raise ValueError("Stage A 7D manifest calibration/control counts do not match 42/6")
    if any(manifest.get(key) is not False for key in ("exact_waveform_match", "parameter_truth_available", "verdict_emitted")):
        raise ValueError("Stage A 7D manifest scientific scope flags must remain false")
    results_dir = Path(str(manifest.get("results_dir", ""))).expanduser().resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError("manifest BETABATTERY_RESULTS_DIR must already exist")
    registered_manifest_path = Path(str(manifest.get("manifest_path", ""))).expanduser().resolve()
    actual_manifest_path = registered_manifest_path if manifest_path is None else manifest_path.expanduser().resolve()
    if actual_manifest_path != registered_manifest_path:
        raise ValueError("manifest_path does not match the manifest being processed")
    output_root = actual_manifest_path.parent
    model_dir = Path(str(manifest.get("model_dir", ""))).expanduser().resolve()
    points = _registered_points()
    _, endpoints = _source_contract()
    seen_ids: set[str] = set()
    cache: set[tuple[str, int, int, str]] = set()
    checkpoint_by_interval: dict[tuple[int, int], Path] = {}
    prior = _prior()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"manifest row {index} is malformed")
        if row.get("index") != index or not isinstance(row.get("row_id"), str) or row["row_id"] in seen_ids:
            raise ValueError("manifest row indices and row IDs must be unique and ordered")
        seen_ids.add(row["row_id"])
        if row.get("cell_id") in TEST_CELL_IDS:
            raise ValueError(f"Stage A 7D scan refuses sealed test cell {row.get('cell_id')}")
        cell_id = int(row.get("cell_id", -1))
        start_rpt = int(row.get("start_rpt", -1))
        source = endpoints.get(cell_id)
        if source is None or source.get("group") == "test":
            raise ValueError(f"Stage A 7D scan refuses unregistered or sealed test cell {cell_id}")
        history = source.get("protocol_history")
        if not isinstance(history, str) or len(history) != 5:
            raise ValueError(f"shared endpoint config has no valid history for cell {cell_id}")
        nominal_code = history[start_rpt // 100]
        checkpoint = Path(str(row.get("checkpoint_path", ""))).expanduser().resolve()
        interval_key = (cell_id, start_rpt)
        prior_checkpoint = checkpoint_by_interval.get(interval_key)
        if prior_checkpoint is None:
            checkpoint_by_interval[interval_key] = checkpoint
        elif checkpoint != prior_checkpoint:
            raise ValueError(
                f"manifest row {index} checkpoint {checkpoint} differs from shared interval checkpoint {prior_checkpoint}"
            )
        output_expected = (output_root / f"row_{index:02d}_{row['row_id']}").resolve()
        expected = _expected_row(index, cell_id, start_rpt, nominal_code, history, checkpoint, output_root, model_dir, points)
        for key, value in expected.items():
            actual = row.get(key)
            if key == "seven_d_log10":
                valid = isinstance(actual, list) and len(actual) == 7 and all(
                    _finite(a)
                    and float(spec.lower) <= float(a) <= float(spec.upper)
                    and float(a) == float(b)
                    for a, b, spec in zip(actual, value, prior)
                )
            else:
                valid = actual == value
            if not valid:
                raise ValueError(f"manifest row {index} field {key} differs from the fixed registered definition")
        if Path(str(row.get("output_dir", ""))).expanduser().resolve() != output_expected:
            raise ValueError(f"manifest row {index} output directory differs from its fixed registered path")
        if verify_checkpoints and not checkpoint.is_file():
            raise FileNotFoundError(f"manifest row {index} checkpoint is missing: {checkpoint}")
        if verify_checkpoints:
            cache_key = (str(checkpoint), cell_id, start_rpt, history)
            if cache_key not in cache:
                _validate_checkpoint(checkpoint, cell_id, start_rpt, history)
                cache.add(cache_key)
        point_name = str(row.get("seven_d_point"))
        point = points.get(point_name)
        if point is None:
            raise ValueError(f"manifest row {index} has an unregistered 7D point")
        actual_values = row.get("seven_d_log10")
        if not isinstance(actual_values, list) or len(actual_values) != 7:
            raise ValueError(f"manifest row {index} does not have seven coordinates")
        if any(
            not _finite(value) or not float(spec.lower) <= float(value) <= float(spec.upper)
            for value, spec in zip(actual_values, prior)
        ):
            raise ValueError(f"manifest row {index} lies outside the registered closed 7D prior")
    expected_counts = {name: sum(row.get("row_group") == name for row in rows) for name in ROW_GROUP_COUNTS}
    if expected_counts != ROW_GROUP_COUNTS:
        raise ValueError("manifest has incorrect Stage A 7D row group counts")
    if not results_dir.is_absolute() or not output_root.is_relative_to(results_dir):
        raise ValueError("manifest path and output rows must be inside BETABATTERY_RESULTS_DIR")
    return [dict(row) for row in rows]


def _prior():
    from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior

    return load_li2025_7d_prior(DEFAULT_PRIOR_PATH)


def _expected_row(
    index: int,
    cell_id: int,
    start_rpt: int,
    nominal_code: str,
    history: str,
    checkpoint: Path,
    output_root: Path,
    model_dir: Path,
    points: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if index < 42:
        cell_index, point_index = divmod(index, 7)
        exp_cell, exp_start, exp_code = CELL_INTERVALS[cell_index]
        if (cell_id, start_rpt, nominal_code) != (exp_cell, exp_start, exp_code):
            raise ValueError(f"manifest row {index} does not match its fixed cell/interval/protocol")
        point_name = POINT_ORDER[point_index]
        return _make_row(
            index=index, row_id=_row_id(cell_id, start_rpt, nominal_code, point_name),
            row_group="nominal_7d_scan", in_calibration_grid=True, cell_id=cell_id,
            start_rpt=start_rpt, nominal_code=nominal_code, protocol_code=nominal_code,
            counterfactual_code=None, point_name=point_name, point=points[point_name],
            checkpoint_path=checkpoint, output_root=output_root, model_dir=model_dir, history=history,
        )
    if index in (42, 43):
        exp_cell, exp_start, code = ((8, 400, "D"), (47, 300, "M"))[index - 42]
        if (cell_id, start_rpt, nominal_code) != (exp_cell, exp_start, code):
            raise ValueError(f"manifest row {index} does not match its fixed LAM control cell/interval/protocol")
        point_name = "S_lam"
        return _make_row(
            index=index, row_id=_row_id(exp_cell, exp_start, code, point_name, "asymmetric_stress"),
            row_group="lam_diagnostic_control", in_calibration_grid=False, cell_id=exp_cell,
            start_rpt=exp_start, nominal_code=code, protocol_code=code, counterfactual_code=None,
            point_name=point_name, point=points[point_name], checkpoint_path=checkpoint,
            output_root=output_root, model_dir=model_dir, history=history, lam_mode="asymmetric_stress",
        )
    exp_cell, exp_start, code = ((8, 400, "M"), (8, 400, "H"), (47, 300, "D"), (47, 300, "H"))[index - 44]
    source_cell, source_start, source_code = CELL_INTERVALS[4 if exp_cell == 8 else 3]
    if (cell_id, start_rpt, nominal_code) != (source_cell, source_start, source_code):
        raise ValueError(f"manifest row {index} does not match its fixed counterfactual cell/interval")
    return _make_row(
        index=index, row_id=_row_id(exp_cell, exp_start, code, "S", "counterfactual"),
        row_group="counterfactual_protocol_control", in_calibration_grid=False, cell_id=exp_cell,
        start_rpt=exp_start, nominal_code=source_code, protocol_code=code, counterfactual_code=code,
        point_name="S", point=points["S"], checkpoint_path=checkpoint, output_root=output_root,
        model_dir=model_dir, history=history,
    )


def prepare(args: argparse.Namespace) -> Path:
    if args.data_dir is None or args.results_dir is None:
        raise ValueError("set BETABATTERY_DATA_DIR and BETABATTERY_RESULTS_DIR explicitly")
    data_dir = Path(args.data_dir).expanduser().resolve()
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not data_dir.is_dir() or not results_dir.is_dir():
        raise FileNotFoundError("configured data/results directories must already exist")
    manifest_path = Path(args.manifest).expanduser().resolve()
    if not manifest_path.is_relative_to(results_dir):
        raise ValueError("manifest must be inside BETABATTERY_RESULTS_DIR")
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing Stage A 7D manifest: {manifest_path}")
    model_dir = Path(getattr(args, "model_dir", None) or MODEL_DIR).expanduser().resolve()
    checkpoints = _resolve_checkpoints(results_dir)
    rows = _registered_rows(
        checkpoint_by_cell_rpt=checkpoints,
        output_root=manifest_path.parent,
        model_dir=model_dir,
    )
    for row in rows:
        output_dir = Path(row["output_dir"])
        if not output_dir.is_relative_to(results_dir):
            raise ValueError("row output directory must be inside BETABATTERY_RESULTS_DIR")
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing row output directory: {output_dir}")
    payload = {
        "schema_version": 1,
        "purpose": "development_only_joule_mj1_cccv_stage_a_7d_scan",
        "manifest_path": str(manifest_path),
        "row_count": 48,
        "group_counts": dict(ROW_GROUP_COUNTS),
        "calibration_candidate_count": 42,
        "diagnostic_control_count": 6,
        "sealed_test_cells": list(TEST_CELL_IDS),
        "results_dir": str(results_dir),
        "data_dir": str(data_dir),
        "model_dir": str(model_dir),
        "rows": rows,
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _validate_roster(payload, verify_checkpoints=True, manifest_path=manifest_path)
    _write_json(manifest_path, payload)
    return manifest_path


def _args_for_row(row: Mapping[str, Any], manifest: Mapping[str, Any]):
    from scripts import joule_mj1_cccv_interval as interval

    tokens = [
        "--cell-id", str(row["cell_id"]), "--start-rpt", str(row["start_rpt"]),
        "--end-rpt", str(row["end_rpt"]), "--max-cycles", str(row["max_cycles"]),
        "--checkpoint-path", str(row["checkpoint_path"]), "--eleven-d-mode", "B2",
        "--eleven-d-selection", "draw0", "--eleven-d-seed", "0", "--eleven-d-count", "64",
        "--model-dir", str(row["model_dir"]), "--seven-d-mode", str(row["seven_d_mode"]),
        "--probe-every", str(row["probe_every"]), "--data-dir", str(manifest["data_dir"]),
        "--results-dir", str(manifest["results_dir"]), "--output-dir", str(row["output_dir"]),
    ]
    if row["seven_d_mode"] == "explicit":
        tokens.extend(["--seven-d-values", *[str(value) for value in row["seven_d_log10"]]])
    if row.get("counterfactual_protocol_code"):
        tokens.extend(["--counterfactual-protocol-code", str(row["counterfactual_protocol_code"])])
    if row.get("enable_stress_lam_telemetry"):
        tokens.append("--enable-stress-lam-telemetry")
    if row.get("lam_mode"):
        tokens.extend(["--lam-mode", str(row["lam_mode"]), "--lam-beta-n-log10", str(row["lam_beta_n_log10"])])
    return interval, interval._parser().parse_args(tokens)


def _capacity_probes(report: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    values = report.get("capacity_probes")
    if not isinstance(values, list):
        return {}
    return {
        probe["cycle_index"]: probe
        for probe in values
        if isinstance(probe, Mapping)
        and isinstance(probe.get("cycle_index"), int)
        and not isinstance(probe.get("cycle_index"), bool)
    }


def _report_identity_errors(
    row: Mapping[str, Any],
    report: Mapping[str, Any],
    run_manifest: Mapping[str, Any] | None = None,
    *,
    require_run_manifest: bool = False,
) -> list[str]:
    errors: list[str] = []
    if report.get("cell_id") != row["cell_id"]:
        errors.append(f"report cell_id={report.get('cell_id')!r} != {row['cell_id']!r}")
    if report.get("start_rpt_cycle") != row["start_rpt"]:
        errors.append(f"report start_rpt_cycle={report.get('start_rpt_cycle')!r} != {row['start_rpt']!r}")
    if report.get("end_rpt_cycle") != row["end_rpt"]:
        errors.append(f"report end_rpt_cycle={report.get('end_rpt_cycle')!r} != {row['end_rpt']!r}")
    if report.get("protocol_history") != row["protocol_history"]:
        errors.append(f"report protocol_history={report.get('protocol_history')!r} != {row['protocol_history']!r}")
    if report.get("protocol_mode") != row["protocol_mode"]:
        errors.append(f"report protocol_mode={report.get('protocol_mode')!r} != {row['protocol_mode']!r}")
    if report.get("is_counterfactual") is not bool(row["is_counterfactual"]):
        errors.append("report is_counterfactual mismatch")
    if report.get("counterfactual_protocol_code") != row.get("counterfactual_protocol_code"):
        errors.append("report counterfactual_protocol_code mismatch")
    if report.get("stress_lam_telemetry_enabled") is not True:
        errors.append("report stress_lam_telemetry_enabled is not True")
    pbc = report.get("protocol_code_by_cycle")
    expected_cycles = {
        cycle: row["protocol_code"]
        for cycle in range(int(row["start_rpt"]) + 1, int(row["end_rpt"]) + 1)
    }
    if not isinstance(pbc, Mapping):
        errors.append("report lacks protocol_code_by_cycle")
    else:
        try:
            normalized_pbc = {int(k): v for k, v in pbc.items()}
        except (TypeError, ValueError):
            normalized_pbc = {}
        if normalized_pbc != expected_cycles:
            errors.append("report protocol_code_by_cycle does not match executed interval protocol")
    if "terminal_rpt" not in report:
        errors.append("report lacks terminal_rpt key")
    elif not row.get("is_counterfactual"):
        terminal = report.get("terminal_rpt")
        if isinstance(terminal, Mapping) and terminal.get("rpt_cycle") != row["end_rpt"]:
            errors.append(f"terminal_rpt rpt_cycle={terminal.get('rpt_cycle')!r} != {row['end_rpt']!r}")

    if require_run_manifest and run_manifest is None:
        errors.append("run_manifest.json is missing")
    if run_manifest is not None:
        for report_key, row_key in (
            ("cell_id", "cell_id"),
            ("start_rpt_cycle", "start_rpt"),
            ("end_rpt_cycle", "end_rpt"),
            ("max_cycles", "max_cycles"),
            ("protocol_history", "protocol_history"),
            ("protocol_mode", "protocol_mode"),
            ("counterfactual_protocol_code", "counterfactual_protocol_code"),
        ):
            if run_manifest.get(report_key) != row.get(row_key):
                errors.append(f"run_manifest {report_key} mismatch")
        if run_manifest.get("is_counterfactual") is not bool(row["is_counterfactual"]):
            errors.append("run_manifest is_counterfactual mismatch")
        if run_manifest.get("eleven_d_mode") != "B2" or run_manifest.get("eleven_d_seed") != 0:
            errors.append("run_manifest eleven_d mode/seed mismatch")
        if run_manifest.get("eleven_d_selection") not in ("draw", "draw0"):
            errors.append("run_manifest eleven_d_selection mismatch")
        if run_manifest.get("stress_lam_telemetry_enabled") is not True:
            errors.append("run_manifest stress_lam_telemetry_enabled is not True")
        manifest_ckpt = run_manifest.get("checkpoint_path")
        if (
            not isinstance(manifest_ckpt, str)
            or Path(manifest_ckpt).expanduser().resolve() != Path(row["checkpoint_path"]).expanduser().resolve()
        ):
            errors.append("run_manifest checkpoint_path mismatch")
        manifest_model_dir = run_manifest.get("model_dir")
        if (
            not isinstance(manifest_model_dir, str)
            or Path(manifest_model_dir).expanduser().resolve() != Path(row["model_dir"]).expanduser().resolve()
        ):
            errors.append("run_manifest model_dir mismatch")
        seven_d_src = run_manifest.get("seven_d_source")
        if not isinstance(seven_d_src, Mapping) or seven_d_src.get("seven_d_mode") != row["seven_d_mode"]:
            errors.append("run_manifest seven_d_mode mismatch")
        else:
            actual_7d = seven_d_src.get("seven_d_log10")
            prior = _prior()
            if not isinstance(actual_7d, list) or len(actual_7d) != 7 or any(
                not _finite(a)
                or not float(spec.lower) <= float(a) <= float(spec.upper)
                or not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
                for a, b, spec in zip(actual_7d, row["seven_d_log10"], prior)
            ):
                errors.append("run_manifest seven_d_log10 mismatch")
        diag = run_manifest.get("equation_diagnostic")
        if not isinstance(diag, Mapping):
            errors.append("run_manifest lacks equation_diagnostic")
        else:
            if (
                diag.get("extra_external_reservoir_ul") != 0.0
                or diag.get("graphite_volume_stress_mode") is not None
                or diag.get("volume_change_spec") is not None
                or diag.get("enable_stress_lam_telemetry") is not True
            ):
                errors.append("run_manifest equation_diagnostic unexpected override")
            model_opts = diag.get("model_option_overrides") or {}
            param_opts = diag.get("parameter_overrides") or {}
            if row.get("lam_mode") is None:
                if (
                    run_manifest.get("equation_diagnostic_has_physics_overrides") is not False
                    or bool(model_opts)
                    or bool(param_opts)
                ):
                    errors.append("run_manifest nominal row has unexpected physics overrides")
            elif row.get("lam_mode") == "asymmetric_stress":
                lam_opt = model_opts.get("loss of active material")
                expected_beta = 10.0 ** float(row["lam_beta_n_log10"])
                comp_rate = param_opts.get(
                    "Negative electrode LAM constant proportional term (compressive) [s-1]"
                )
                tens_rate = param_opts.get(
                    "Negative electrode LAM constant proportional term (tensile) [s-1]"
                )
                if (
                    run_manifest.get("equation_diagnostic_has_physics_overrides") is not True
                    or not isinstance(lam_opt, (list, tuple))
                    or list(lam_opt) != ["asymmetric stress-driven", "stress-driven"]
                ):
                    errors.append("run_manifest asymmetric_stress model option mismatch")
                elif not (
                    _finite(comp_rate)
                    and _finite(tens_rate)
                    and math.isclose(float(comp_rate), expected_beta, rel_tol=1e-9, abs_tol=0.0)
                    and math.isclose(float(tens_rate), expected_beta, rel_tol=1e-9, abs_tol=0.0)
                ):
                    errors.append("run_manifest asymmetric_stress LAM rate mismatch")
    return errors


def _execution_complete(
    row: Mapping[str, Any],
    report: Mapping[str, Any],
    run_manifest: Mapping[str, Any] | None = None,
    *,
    require_run_manifest: bool = False,
) -> bool:
    if _report_identity_errors(
        row, report, run_manifest, require_run_manifest=require_run_manifest
    ):
        return False
    probes = _capacity_probes(report)
    q0, q100 = probes.get(0), probes.get(100)
    core = (
        report.get("status") == "completed"
        and report.get("completed_cycles") == 100
        and report.get("named_event_passed") == 600
        and report.get("named_event_expected") == 600
        and isinstance(q0, Mapping)
        and q0.get("status") == "completed"
        and _finite(q0.get("capacity_ah"))
        and isinstance(q100, Mapping)
        and q100.get("status") == "completed"
        and _finite(q100.get("capacity_ah"))
        and "terminal_checkpoint_path" in report
        and report.get("terminal_checkpoint_path") is None
    )
    if not core:
        return False
    terminal = report.get("terminal_rpt")
    if row.get("is_counterfactual"):
        return "terminal_rpt" in report and terminal is None
    return (
        isinstance(terminal, Mapping)
        and terminal.get("status") == "completed"
        and terminal.get("rpt_cycle") == row["end_rpt"]
        and terminal.get("completed_mode_rates") == [0.1]
        and terminal.get("full_rpt_protocol_complete") is False
        and terminal.get("checkpoint_exported") is False
        and terminal.get("checkpoint_path") is None
        and all(_finite(terminal.get(key)) for key in ("q_pred_end_ah", "q_obs_end_ah", "end_error_mah"))
    )


def run_one(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _json(manifest_path)
    rows = _validate_roster(manifest, verify_checkpoints=True, manifest_path=manifest_path)
    if args.index < 0 or args.index >= 48:
        raise ValueError("--index must be in [0, 47]")
    row = rows[args.index]
    if row.get("full_two_mode_rpt") is not False or row.get("checkpoint_exported") is not False:
        raise ValueError("Stage A 7D scan requires full_two_mode_rpt=False and checkpoint_exported=False")
    output_dir = Path(row["output_dir"]).expanduser().resolve()
    results_dir = Path(manifest["results_dir"]).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("row output directory must be inside BETABATTERY_RESULTS_DIR")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite Stage A 7D row output: {output_dir}")
    interval, interval_args = _args_for_row(row, manifest)
    report = interval.run(interval_args)
    return 0 if _execution_complete(row, report) else 1


def _read_report(
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None, Path]:
    report_path = output_dir / "cccv_interval_report.json"
    manifest_path = output_dir / "run_manifest.json"
    if not report_path.is_file():
        return {"status": "missing"}, None, "report_missing", report_path
    try:
        report = _json(report_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {"status": "invalid_report"}, None, f"{type(exc).__name__}: {exc}", report_path
    run_manifest: dict[str, Any] | None = None
    manifest_error: str | None = None
    if manifest_path.is_file():
        try:
            run_manifest = _json(manifest_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            manifest_error = f"invalid_run_manifest:{type(exc).__name__}: {exc}"
    return report, run_manifest, manifest_error, report_path


def _report_metrics(
    row: Mapping[str, Any],
    report: Mapping[str, Any],
    report_error: str | None,
    report_path: Path,
    run_manifest: Mapping[str, Any] | None = None,
    *,
    require_run_manifest: bool = False,
) -> dict[str, Any]:
    terminal = report.get("terminal_rpt")
    terminal = terminal if isinstance(terminal, Mapping) else None
    identity_errors = (
        _report_identity_errors(
            row, report, run_manifest, require_run_manifest=require_run_manifest
        )
        if report_path.is_file() and report.get("status") not in ("missing", "invalid_report")
        else []
    )
    identity_mismatch = bool(identity_errors)
    q_reload = None if identity_mismatch else _number(report.get("q_reload_ah"))
    q_obs_start = None if identity_mismatch else _number(report.get("q_obs_start_ah"))
    e0 = None if q_reload is None or q_obs_start is None else 1000.0 * (q_reload - q_obs_start)
    q_pred_end = None if identity_mismatch or terminal is None else _number(terminal.get("q_pred_end_ah"))
    q_obs_end = None if identity_mismatch or terminal is None else _number(terminal.get("q_obs_end_ah"))
    e100 = None if identity_mismatch or terminal is None else _number(terminal.get("end_error_mah"))
    if not identity_mismatch and e100 is None and q_pred_end is not None and q_obs_end is not None:
        e100 = 1000.0 * (q_pred_end - q_obs_end)
    probes = {} if identity_mismatch else _capacity_probes(report)
    p0, p100 = probes.get(0), probes.get(100)
    q0 = _number(p0.get("capacity_ah")) if isinstance(p0, Mapping) and p0.get("status") == "completed" else None
    q100 = _number(p100.get("capacity_ah")) if isinstance(p100, Mapping) and p100.get("status") == "completed" else None
    complete = (
        not identity_mismatch
        and report_error is None
        and _execution_complete(
            row, report, run_manifest, require_run_manifest=require_run_manifest
        )
    )
    losses = report.get("loss_increments_cumulative_mol") if not identity_mismatch else {}
    losses = losses if isinstance(losses, Mapping) else {}
    stress = report.get("stress_lam_summary") if not identity_mismatch else None
    initial = report.get("initial_post_rpt") if not identity_mismatch else {}
    initial = initial if isinstance(initial, Mapping) else {}
    qv_start = initial.get("qv_diagnostic")
    qv_start = qv_start if isinstance(qv_start, Mapping) else {}
    qv_end = terminal.get("capacity_qv") if terminal is not None and not identity_mismatch else None
    qv_end = qv_end if isinstance(qv_end, Mapping) else {}
    checkpoint_exported = None
    terminal_path = report.get("terminal_checkpoint_path")
    if terminal_path is not None:
        checkpoint_exported = True
    elif complete and row.get("is_counterfactual"):
        checkpoint_exported = False
    elif (
        terminal is not None
        and terminal.get("checkpoint_exported") in (True, False)
        and terminal.get("checkpoint_path") is None
        and "terminal_checkpoint_path" in report
    ):
        checkpoint_exported = terminal.get("checkpoint_exported")
    status = "report_identity_mismatch" if identity_mismatch else report.get("status", "missing")
    failure_parts = [part for part in (report.get("failure_message"), report_error, "; ".join(identity_errors) or None) if part]
    failure_message = "; ".join(failure_parts) if failure_parts else None
    return {
        "index": row["index"],
        "row_id": row["row_id"],
        "row_group": row["row_group"],
        "in_calibration_grid": row["in_calibration_grid"],
        "cell_id": row["cell_id"],
        "start_rpt": row["start_rpt"],
        "end_rpt": row["end_rpt"],
        "protocol_history": row["protocol_history"],
        "protocol_code": row["protocol_code"],
        "counterfactual_protocol_code": row.get("counterfactual_protocol_code"),
        "seven_d_point": row["seven_d_point"],
        "seven_d_mode": row["seven_d_mode"],
        "seven_d_log10": list(row["seven_d_log10"]),
        "status": status,
        "failure_message": failure_message,
        "completed_cycles": report.get("completed_cycles"),
        "named_event_passed": report.get("named_event_passed"),
        "named_event_expected": report.get("named_event_expected"),
        "run_complete": complete,
        "q_reload_ah": q_reload,
        "q_obs_start_ah": q_obs_start,
        "e0_mah": e0,
        "reload_error_mah": (
            None
            if identity_mismatch
            else _number(report.get("reload_error_mah"))
            if _finite(report.get("reload_error_mah"))
            else e0
        ),
        "q_pred_end_ah": q_pred_end,
        "q_obs_end_ah": q_obs_end,
        "e100_mah": e100,
        "dq_sim_rpt_mah": None if q_reload is None or q_pred_end is None else 1000.0 * (q_reload - q_pred_end),
        "dq_obs_rpt_mah": None if q_obs_start is None or q_obs_end is None else 1000.0 * (q_obs_start - q_obs_end),
        "r_delta_mah": e0 - e100 if complete and e0 is not None and e100 is not None else None,
        "start_encoded_qv_rmse": _number(qv_start.get("encoded_qv_rmse")),
        "end_encoded_qv_rmse": _number(qv_end.get("encoded_qv_rmse")),
        "q0_probe_ah": q0,
        "q100_probe_ah": q100,
        "q0_minus_q100_probe_mah": 1000.0 * (q0 - q100) if complete and q0 is not None and q100 is not None else None,
        "loss_increments_cumulative_mol": {name: _number(losses.get(name)) for name in LOSS_NAMES},
        "stress_lam_summary": _json_safe(stress),
        "wetted_fraction_start": None if identity_mismatch else _number(report.get("wetted_fraction_start")),
        "wetted_fraction_end": None if identity_mismatch else _number(report.get("wetted_fraction_end")),
        "wetted_fraction_min": None if identity_mismatch else _number(report.get("wetted_fraction_min")),
        "throughput_capacity_total_ah": None if identity_mismatch else _number(report.get("throughput_capacity_total_ah")),
        "max_abs_li_balance_residual_mol": None if identity_mismatch else _number(report.get("max_abs_li_balance_residual_mol")),
        "max_abs_ec_balance_residual_mol": None if identity_mismatch else _number(report.get("max_abs_ec_balance_residual_mol")),
        "max_abs_pore_volume_residual_m3": None if identity_mismatch else _number(report.get("max_abs_pore_volume_residual_m3")),
        "checkpoint_exported": checkpoint_exported,
        "report_path": str(report_path) if report_path.is_file() else None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }


def _metric_delta(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    complete = left.get("run_complete") is True and right.get("run_complete") is True
    fields = (
        "r_delta_mah", "dq_sim_rpt_mah", "q0_minus_q100_probe_mah",
        "wetted_fraction_start", "wetted_fraction_end", "wetted_fraction_min",
        "throughput_capacity_total_ah",
    )
    delta: dict[str, Any] = {
        name: float(left[name]) - float(right[name])
        if complete and _finite(left.get(name)) and _finite(right.get(name)) else None
        for name in fields
    }
    delta["stress_lam_summary"] = {
        name: float(left["stress_lam_summary"][name]) - float(right["stress_lam_summary"][name])
        if complete
        and isinstance(left.get("stress_lam_summary"), Mapping)
        and isinstance(right.get("stress_lam_summary"), Mapping)
        and _finite(left["stress_lam_summary"].get(name))
        and _finite(right["stress_lam_summary"].get(name))
        else None
        for name in STRESS_NAMES
    }
    delta["loss_increments_cumulative_mol"] = {
        name: float(left["loss_increments_cumulative_mol"][name]) - float(right["loss_increments_cumulative_mol"][name])
        if complete
        and isinstance(left.get("loss_increments_cumulative_mol"), Mapping)
        and isinstance(right.get("loss_increments_cumulative_mol"), Mapping)
        and _finite(left["loss_increments_cumulative_mol"].get(name))
        and _finite(right["loss_increments_cumulative_mol"].get(name))
        else None
        for name in LOSS_NAMES
    }
    return delta


def _probe_values(report: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    probes = _capacity_probes(report)
    p0, p100 = probes.get(0), probes.get(100)
    q0 = _number(p0.get("capacity_ah")) if isinstance(p0, Mapping) else None
    q100 = _number(p100.get("capacity_ah")) if isinstance(p100, Mapping) else None
    delta = None if q0 is None or q100 is None else 1000.0 * (q0 - q100)
    return q0, q100, delta


def _step_d_comparison(path: str | Path | None, b0_row: Mapping[str, Any]) -> dict[str, Any]:
    if path is None:
        return {"status": "not_supplied", "step_d_report_path": None, "step_d": None, "b0_minus_step_d": None}
    source_path = Path(path).expanduser().resolve()
    report_path = source_path / "cccv_interval_report.json" if source_path.is_dir() else source_path
    if not report_path.is_file():
        return {"status": "missing_reference", "step_d_report_path": str(report_path), "step_d": None, "b0_minus_step_d": None}
    try:
        report = _json(report_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {"status": "invalid_reference", "step_d_report_path": str(report_path), "error": str(exc), "step_d": None, "b0_minus_step_d": None}
    if (
        report.get("cell_id") != 8
        or report.get("start_rpt_cycle") != 400
        or report.get("end_rpt_cycle") != 500
        or report.get("protocol_history") != "DMMHD"
    ):
        return {
            "status": "invalid_reference",
            "step_d_report_path": str(report_path),
            "error": "step_d reference report does not match cell 8 RPT400->500 DMMHD",
            "step_d": None,
            "b0_minus_step_d": None,
        }
    terminal = report.get("terminal_rpt")
    terminal = terminal if isinstance(terminal, Mapping) else {}
    q0, q100, qdelta = _probe_values(report)
    step = {
        "q_reload_ah": _number(report.get("q_reload_ah")),
        "q_pred_end_ah": _number(terminal.get("q_pred_end_ah")),
        "e100_mah": _number(terminal.get("end_error_mah")),
        "q0_minus_q100_probe_mah": qdelta,
    }
    fields = tuple(step)
    b0_values = {name: b0_row.get(name) for name in fields}
    deltas = {
        name: float(b0_values[name]) - float(step[name])
        if _finite(b0_values[name]) and _finite(step[name]) else None
        for name in fields
    }
    return {
        "status": "available",
        "step_d_report_path": str(report_path),
        "b0_index": b0_row.get("index"),
        "b0_row_id": b0_row.get("row_id"),
        "step_d_rpt_mode_rates": terminal.get("completed_mode_rates"),
        "b0_rpt_mode_rates": [0.1],
        "comparison_scope_note": (
            "Historical step_d used two-mode RPT [0.1, 0.5] with checkpoint export; "
            "Stage A 7D scan B0 uses single-mode [0.1] terminal RPT without checkpoint export."
        ),
        "step_d": step,
        "B0": b0_values,
        "b0_minus_step_d": deltas,
    }


def _summary_for_rows(
    *, manifest: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], output_dir: Path,
    step_d_report: str | Path | None,
) -> dict[str, Any]:
    by_index = {int(row["index"]): dict(row) for row in rows}
    single_axis: dict[str, Any] = {}
    axis_names = {"S_D": "S_D - S", "S_V": "S_V - S", "S_cr": "S_cr - S", "S_lam": "S_lam - S"}
    for cell_id, start_rpt, _ in CELL_INTERVALS:
        base = cell_id, start_rpt
        cell_rows = {
            str(row["seven_d_point"]): row
            for row in rows[:42]
            if (row["cell_id"], row["start_rpt"]) == base
        }
        single_axis[f"cell_{cell_id}_r{start_rpt}"] = {
            "S_row_id": cell_rows["S"]["row_id"],
            "effects": {
                axis_names[point]: {
                    "row_id": cell_rows[point]["row_id"],
                    "delta_vs_S": _metric_delta(cell_rows[point], cell_rows["S"]),
                }
                for point in axis_names
            },
            "B0_joint_corner_control": {
                "row_id": cell_rows["B0"]["row_id"],
                "metrics": {key: cell_rows["B0"].get(key) for key in ("r_delta_mah", "dq_sim_rpt_mah", "q0_minus_q100_probe_mah")},
            },
        }
    lam_comparisons = {}
    for control_index, nominal_index, label in ((42, 34, "cell_8_r400_D"), (43, 27, "cell_47_r300_M")):
        lam_comparisons[label] = {
            "asymmetric_stress_row": by_index[control_index],
            "nominal_S_lam_row": by_index[nominal_index],
            "delta_asymmetric_stress_minus_nominal": _metric_delta(by_index[control_index], by_index[nominal_index]),
        }
    triplets: dict[str, Any] = {}
    for label, protocol_rows in (
        ("cell_8_r400", {"M": 44, "D": 30, "H": 45}),
        ("cell_47_r300", {"M": 23, "D": 46, "H": 47}),
    ):
        results = {code: by_index[index] for code, index in protocol_rows.items()}
        score_rows = [
            {"protocol": code, "row_id": row["row_id"], "q0_minus_q100_probe_mah": row.get("q0_minus_q100_probe_mah")}
            for code, row in results.items()
            if _finite(row.get("q0_minus_q100_probe_mah"))
        ]
        ordering = [item["protocol"] for item in sorted(score_rows, key=lambda item: float(item["q0_minus_q100_probe_mah"]), reverse=True)]
        triplets[label] = {
            "protocol_rows": protocol_rows,
            "results": results,
            "ordering_by_q0_minus_q100_probe_mah_descending": ordering,
            "telemetry_and_ledger": {
                code: {
                    "stress_lam_summary": row.get("stress_lam_summary"),
                    "loss_increments_cumulative_mol": row.get("loss_increments_cumulative_mol"),
                    "wetted_fraction_start": row.get("wetted_fraction_start"),
                    "wetted_fraction_end": row.get("wetted_fraction_end"),
                    "wetted_fraction_min": row.get("wetted_fraction_min"),
                }
                for code, row in results.items()
            },
        }
    cell60_rows = [row for row in rows[:42] if row["cell_id"] == 60]
    cell60 = next((row for row in cell60_rows if _finite(row.get("e0_mah"))), cell60_rows[0])
    cell8_b0_row = next(
        row for row in rows[:42]
        if row["cell_id"] == 8 and row["seven_d_point"] == "B0" and row["row_group"] == "nominal_7d_scan"
    )
    payload = {
        "schema_version": 1,
        "purpose": "development_only_joule_mj1_cccv_stage_a_7d_scan_summary",
        "manifest_path": manifest.get("manifest_path"),
        "results_dir": manifest.get("results_dir"),
        "row_count": 48,
        "group_counts": dict(ROW_GROUP_COUNTS),
        "calibration_candidate_count": 42,
        "diagnostic_control_count": 6,
        "sealed_test_cells": list(TEST_CELL_IDS),
        "rows": [dict(row) for row in rows],
        "comparisons": {
            "single_axis_effects_vs_S": {
                "scope": "Only S_D, S_V, S_cr and S_lam at the registered spans are single-axis effects; B0 is a joint-corner control.",
                "by_cell": single_axis,
            },
            "lam_controls_vs_nominal_S_lam": lam_comparisons,
            "same_initial_S_protocol_triplets": triplets,
            "cell60_reload_offset_note": {
                "row_id": cell60["row_id"],
                "e0_mah": cell60.get("e0_mah"),
                "by_point_e0_mah": {row["seven_d_point"]: row.get("e0_mah") for row in cell60_rows},
                "registered_note_mah": -5.815,
                "note": "cell_60/R200 reload offset is listed separately and remains in every scan and LOO denominator.",
            },
            "cell8_b0_vs_step_d": _step_d_comparison(step_d_report, cell8_b0_row),
        },
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    summary_path = output_dir / "stage_a_7d_scan_summary.json"
    csv_path = output_dir / "stage_a_7d_scan_table.csv"
    if summary_path.exists() or csv_path.exists():
        raise FileExistsError(f"refusing to overwrite existing Stage A 7D aggregate outputs in {output_dir}")
    _write_json(summary_path, payload)
    pending_csv = csv_path.with_name(f".{csv_path.name}.pending")
    with pending_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "null" if value is None else json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })
    os.replace(pending_csv, csv_path)
    return payload


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _json(manifest_path)
    manifest["manifest_path"] = str(manifest_path)
    raw_rows = _validate_roster(manifest, verify_checkpoints=False, manifest_path=manifest_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    results_dir = Path(manifest["results_dir"]).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("aggregate output-dir must be inside BETABATTERY_RESULTS_DIR")
    if (output_dir / "stage_a_7d_scan_summary.json").exists() or (output_dir / "stage_a_7d_scan_table.csv").exists():
        raise FileExistsError(f"refusing to overwrite existing Stage A 7D aggregate outputs in {output_dir}")
    results = []
    for row in raw_rows:
        report, run_manifest, error, report_path = _read_report(Path(row["output_dir"]))
        results.append(
            _report_metrics(
                row,
                report,
                error,
                report_path,
                run_manifest=run_manifest,
                require_run_manifest=True,
            )
        )
    return _summary_for_rows(
        manifest=manifest,
        rows=results,
        output_dir=output_dir,
        step_d_report=getattr(args, "step_d_report", None),
    )


def _validate_summary_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = summary.get("rows")
    if summary.get("row_count") != 48 or not isinstance(rows, list) or len(rows) != 48:
        raise ValueError("Stage A 7D summary must retain all 48 registered rows")
    if any(summary.get(key) is not False for key in ("exact_waveform_match", "parameter_truth_available", "verdict_emitted")):
        raise ValueError("Stage A 7D summary scientific scope flags must remain false")
    # Rebuild canonical identities from the shared split and fixed registration, without reading reports.
    points = _registered_points()
    _, endpoints = _source_contract()
    expected_ids: list[dict[str, Any]] = []
    for index in range(48):
        if index < 42:
            cell_id, start_rpt, code = CELL_INTERVALS[index // 7]
            point_name = POINT_ORDER[index % 7]
            row_id = _row_id(cell_id, start_rpt, code, point_name)
            group, in_grid, counterfactual = "nominal_7d_scan", True, None
        elif index < 44:
            cell_id, start_rpt, code = ((8, 400, "D"), (47, 300, "M"))[index - 42]
            point_name = "S_lam"
            row_id = _row_id(cell_id, start_rpt, code, point_name, "asymmetric_stress")
            group, in_grid, counterfactual = "lam_diagnostic_control", False, None
        else:
            cell_id, start_rpt, code = ((8, 400, "M"), (8, 400, "H"), (47, 300, "D"), (47, 300, "H"))[index - 44]
            point_name = "S"
            row_id = _row_id(cell_id, start_rpt, code, point_name, "counterfactual")
            group, in_grid, counterfactual = "counterfactual_protocol_control", False, code
        history = endpoints[cell_id]["protocol_history"]
        expected_ids.append({
            "index": index, "row_id": row_id, "row_group": group,
            "in_calibration_grid": in_grid, "cell_id": cell_id,
            "start_rpt": start_rpt, "end_rpt": start_rpt + 100,
            "protocol_code": code, "counterfactual_protocol_code": counterfactual,
            "seven_d_point": point_name, "seven_d_log10": points[point_name]["values"],
            "protocol_history": history,
        })
    for index, (actual, expected) in enumerate(zip(rows, expected_ids)):
        if not isinstance(actual, Mapping):
            raise ValueError(f"summary row {index} is malformed")
        for key, value in expected.items():
            observed = actual.get(key)
            if key == "seven_d_log10":
                valid = isinstance(observed, list) and len(observed) == 7 and all(
                    _finite(a) and math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
                    for a, b in zip(observed, value)
                )
            else:
                valid = observed == value
            if not valid:
                raise ValueError(f"summary row {index} field {key} differs from the fixed registered definition")
    if summary.get("group_counts") != ROW_GROUP_COUNTS or summary.get("calibration_candidate_count") != 42 or summary.get("diagnostic_control_count") != 6:
        raise ValueError("summary calibration/control counts do not match the fixed 42/6 roster")
    if summary.get("sealed_test_cells") != list(TEST_CELL_IDS):
        raise ValueError("summary sealed test cells do not match [22, 43, 66]")
    return [dict(row) for row in rows]


def _select_point(point_rows: Mapping[str, Sequence[Mapping[str, Any]]], *, metric: str) -> tuple[str | None, float | None]:
    candidates = []
    for point in POINT_ORDER:
        values = point_rows.get(point, ())
        if not values or any(not _valid_metric(row, metric) for row in values):
            continue
        score = sum(abs(float(row[metric])) for row in values) / len(values)
        candidates.append((score, POINT_ORDER.index(point), point))
    if not candidates:
        return None, None
    score, _, name = min(candidates)
    return name, score


def _valid_metric(row: Mapping[str, Any], metric: str) -> bool:
    return row.get("run_complete") is True and _finite(row.get(metric))


def _evaluation(row: Mapping[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"status": "missing_row", "row_id": None, "run_status": "missing", "run_complete": False,
                "r_delta_mah": None, "e0_mah": None, "e100_mah": None,
                "start_encoded_qv_rmse": None, "end_encoded_qv_rmse": None,
                "strict_lt_5mah_r_delta": None, "strict_lt_5mah_e0": None, "strict_lt_5mah_e100": None}
    rd, e0, e100 = _number(row.get("r_delta_mah")), _number(row.get("e0_mah")), _number(row.get("e100_mah"))
    evaluated = row.get("run_complete") is True and rd is not None
    return {
        "status": "evaluated" if evaluated else "failed_or_missing",
        "row_id": row.get("row_id"),
        "run_status": row.get("status", "missing"),
        "run_complete": row.get("run_complete") is True,
        "r_delta_mah": rd,
        "e0_mah": e0,
        "e100_mah": e100,
        "start_encoded_qv_rmse": _number(row.get("start_encoded_qv_rmse")),
        "end_encoded_qv_rmse": _number(row.get("end_encoded_qv_rmse")),
        "strict_lt_5mah_r_delta": abs(rd) < 5.0 if evaluated else None,
        "strict_lt_5mah_e0": abs(e0) < 5.0 if row.get("run_complete") is True and e0 is not None else None,
        "strict_lt_5mah_e100": abs(e100) < 5.0 if row.get("run_complete") is True and e100 is not None else None,
    }


def _loo_metric_summary(evaluations: Sequence[Mapping[str, Any]], *, eligible_folds: int) -> dict[str, Any]:
    r_values = [abs(float(item["r_delta_mah"])) for item in evaluations if item.get("run_complete") is True and _finite(item.get("r_delta_mah"))]
    e0_values = [abs(float(item["e0_mah"])) for item in evaluations if item.get("run_complete") is True and _finite(item.get("e0_mah"))]
    end_values = [abs(float(item["e100_mah"])) for item in evaluations if item.get("run_complete") is True and _finite(item.get("e100_mah"))]
    r_hits = sum(
        item.get("run_complete") is True
        and _finite(item.get("r_delta_mah"))
        and abs(float(item["r_delta_mah"])) < 5.0
        for item in evaluations
    )
    e0_hits = sum(
        item.get("run_complete") is True
        and _finite(item.get("e0_mah"))
        and abs(float(item["e0_mah"])) < 5.0
        for item in evaluations
    )
    end_hits = sum(
        item.get("run_complete") is True
        and _finite(item.get("e100_mah"))
        and abs(float(item["e100_mah"])) < 5.0
        for item in evaluations
    )
    return {
        "eligible_folds": eligible_folds,
        "eligible_folds_denominator": 6,
        "evaluated_folds": len(r_values),
        "evaluated_folds_denominator": 6,
        "mae_abs_r_delta_mah": sum(r_values) / len(r_values) if r_values else None,
        "mae_abs_r_delta_n": len(r_values),
        "mae_abs_r_delta_expected_folds": 6,
        "mae_abs_e0_mah": sum(e0_values) / len(e0_values) if e0_values else None,
        "mae_abs_e0_n": len(e0_values),
        "mae_abs_e0_expected_folds": 6,
        "mae_abs_e100_mah": sum(end_values) / len(end_values) if end_values else None,
        "mae_abs_e100_n": len(end_values),
        "mae_abs_e100_expected_folds": 6,
        "strict_lt_5mah_r_delta_hits": {"hits": r_hits, "denominator": 6},
        "strict_lt_5mah_e0_hits": {"hits": e0_hits, "denominator": 6},
        "strict_lt_5mah_e100_hits": {"hits": end_hits, "denominator": 6},
    }


def _fit_loo(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    candidates = [dict(row) for row in rows[:42]]
    cells = tuple(cell for cell, _, _ in CELL_INTERVALS)
    by_cell_point = {
        (int(row["cell_id"]), str(row["seven_d_point"])): row
        for row in candidates
    }
    by_protocol: dict[str, list[int]] = {}
    for cell_id, _, code in CELL_INTERVALS:
        by_protocol.setdefault(code, []).append(cell_id)

    cell_loo_records = []
    cell_loo_evals = []
    for held_out in cells:
        train_cells = [cell for cell in cells if cell != held_out]
        point_rows = {
            point: [by_cell_point[(cell, point)] for cell in train_cells]
            for point in POINT_ORDER
        }
        selected, score = _select_point(point_rows, metric="r_delta_mah")
        held_row = by_cell_point.get((held_out, selected)) if selected else None
        evaluation = _evaluation(held_row)
        cell_loo_evals.append(evaluation)
        cell_loo_records.append({
            "held_out_cell_id": held_out,
            "training_cell_ids": train_cells,
            "selected_point": selected,
            "training_mae_abs_r_delta_mah": score,
            "status": "selected" if selected else "no_eligible_point",
            "evaluation": evaluation,
        })
    cell_loo = {
        "folds": cell_loo_records,
        **_loo_metric_summary(cell_loo_evals, eligible_folds=sum(record["selected_point"] is not None for record in cell_loo_records)),
    }

    protocol_records = []
    protocol_evals = []
    for held_out, _, code in CELL_INTERVALS:
        paired = next(cell for cell in by_protocol[code] if cell != held_out)
        candidates_for_pair = {
            point: [by_cell_point[(paired, point)]]
            for point in POINT_ORDER
        }
        selected, score = _select_point(candidates_for_pair, metric="r_delta_mah")
        held_row = by_cell_point.get((held_out, selected)) if selected else None
        evaluation = _evaluation(held_row)
        protocol_evals.append(evaluation)
        protocol_records.append({
            "held_out_cell_id": held_out,
            "protocol_code": code,
            "training_cell_id": paired,
            "selected_point": selected,
            "training_abs_r_delta_mah": score,
            "status": "selected" if selected else "no_eligible_point",
            "evaluation": evaluation,
        })
    same_protocol = {
        "protocol_pairs": {code: cell_ids for code, cell_ids in by_protocol.items()},
        "folds": protocol_records,
        **_loo_metric_summary(protocol_evals, eligible_folds=sum(record["selected_point"] is not None for record in protocol_records)),
    }

    reachability_records = []
    r_hits = e_hits = 0
    r_count = e_count = 0
    for cell in cells:
        own = [by_cell_point[(cell, point)] for point in POINT_ORDER]
        valid_r = [row for row in own if _valid_metric(row, "r_delta_mah")]
        valid_e = [row for row in own if row.get("run_complete") is True and _finite(row.get("e100_mah"))]
        best_r = min(valid_r, key=lambda row: (abs(float(row["r_delta_mah"])), POINT_ORDER.index(row["seven_d_point"]))) if valid_r else None
        best_e = min(valid_e, key=lambda row: (abs(float(row["e100_mah"])), POINT_ORDER.index(row["seven_d_point"]))) if valid_e else None
        r_value = _number(best_r.get("r_delta_mah")) if best_r else None
        e_value = _number(best_e.get("e100_mah")) if best_e else None
        r_hit = abs(r_value) < 5.0 if r_value is not None else None
        e_hit = abs(e_value) < 5.0 if e_value is not None else None
        r_count += r_value is not None
        e_count += e_value is not None
        r_hits += r_hit is True
        e_hits += e_hit is True
        reachability_records.append({
            "cell_id": cell,
            "best_r_delta_point": None if best_r is None else best_r["seven_d_point"],
            "best_r_delta_row_id": None if best_r is None else best_r["row_id"],
            "best_r_delta_mah": r_value,
            "strict_lt_5mah_r_delta": r_hit,
            "best_e100_point": None if best_e is None else best_e["seven_d_point"],
            "best_e100_row_id": None if best_e is None else best_e["row_id"],
            "best_e100_mah": e_value,
            "strict_lt_5mah_e100": e_hit,
        })
    reachability = {
        "scope_note": "Within-interval lower bound only; this is not generalization validation.",
        "cells": reachability_records,
        "strict_lt_5mah_r_delta_hits": {"hits": r_hits, "denominator": 6},
        "strict_lt_5mah_r_delta_evaluated": r_count,
        "strict_lt_5mah_e100_hits": {"hits": e_hits, "denominator": 6},
        "strict_lt_5mah_e100_evaluated": e_count,
    }

    selected_full, full_score = _select_point(
        {point: [by_cell_point[(cell, point)] for cell in cells] for point in POINT_ORDER},
        metric="r_delta_mah",
    )
    full_rows = [by_cell_point[(cell, selected_full)] for cell in cells] if selected_full else [None] * 6
    full_evaluations = [_evaluation(row) for row in full_rows]
    full_fit = {
        "status": "selected" if selected_full else "no_eligible_point",
        "selected_point": selected_full,
        "development_mae_abs_r_delta_mah": full_score,
        "cell_results": [
            {"cell_id": cell, **evaluation}
            for cell, evaluation in zip(cells, full_evaluations)
        ],
        "strict_lt_5mah_r_delta_hits": {
            "hits": sum(item.get("strict_lt_5mah_r_delta") is True for item in full_evaluations),
            "denominator": 6,
        },
        "strict_lt_5mah_e0_hits": {
            "hits": sum(item.get("strict_lt_5mah_e0") is True for item in full_evaluations),
            "denominator": 6,
        },
        "strict_lt_5mah_e100_hits": {
            "hits": sum(item.get("strict_lt_5mah_e100") is True for item in full_evaluations),
            "denominator": 6,
        },
    }
    return {
        "leave_one_cell_out": cell_loo,
        "same_protocol_loo": same_protocol,
        "same_interval_reachability": reachability,
        "full_six_cell_dev_fit": full_fit,
    }


def fit_loo(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "summary", None):
        source_path = Path(args.summary).expanduser().resolve()
        summary = _json(source_path)
        rows = _validate_summary_rows(summary)
        results_dir = Path(str(summary.get("results_dir", ""))).expanduser().resolve()
        if not results_dir.is_dir():
            raise ValueError("summary must name an existing BETABATTERY_RESULTS_DIR")
        source_kind = "summary"
        manifest_path = summary.get("manifest_path")
    else:
        if not getattr(args, "manifest", None):
            raise ValueError("fit-loo requires --summary or --manifest")
        source_path = Path(args.manifest).expanduser().resolve()
        manifest = _json(source_path)
        manifest["manifest_path"] = str(source_path)
        raw_rows = _validate_roster(manifest, verify_checkpoints=False, manifest_path=source_path)
        rows = []
        for row in raw_rows:
            report, run_manifest, error, report_path = _read_report(Path(row["output_dir"]))
            rows.append(
                _report_metrics(
                    row,
                    report,
                    error,
                    report_path,
                    run_manifest=run_manifest,
                    require_run_manifest=True,
                )
            )
        results_dir = Path(manifest["results_dir"]).expanduser().resolve()
        source_kind = "manifest"
        manifest_path = str(source_path)
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("fit-loo output-dir must be inside BETABATTERY_RESULTS_DIR")
    output_path = output_dir / "stage_a_7d_loo_report.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing Stage A 7D LOO report: {output_path}")
    payload = {
        "schema_version": 1,
        "purpose": "development_only_joule_mj1_cccv_stage_a_7d_loo",
        "source_kind": source_kind,
        "source_path": str(source_path),
        "manifest_path": manifest_path,
        "loo_scope": "7d_point_selection_under_fixed_upstream_weights",
        "sealed_test_cells": list(TEST_CELL_IDS),
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "calibration_candidate_count": 42,
        "diagnostic_control_count_excluded": 6,
        **_fit_loo(rows),
    }
    _write_json(output_path, payload)
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", type=Path, required=True)
    prepare_parser.add_argument("--data-dir", type=Path, default=os.environ.get("BETABATTERY_DATA_DIR"))
    prepare_parser.add_argument("--results-dir", type=Path, default=os.environ.get("BETABATTERY_RESULTS_DIR"))
    prepare_parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    run_parser = commands.add_parser("run-one")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--index", type=int, required=True)
    aggregate_parser = commands.add_parser("aggregate")
    aggregate_parser.add_argument("--manifest", type=Path, required=True)
    aggregate_parser.add_argument("--output-dir", type=Path, required=True)
    aggregate_parser.add_argument("--step-d-report", type=Path)
    loo_parser = commands.add_parser("fit-loo")
    source = loo_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--summary", type=Path)
    loo_parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        print(prepare(args))
        return 0
    if args.command == "run-one":
        return run_one(args)
    if args.command == "aggregate":
        summary = aggregate(args)
        print(json.dumps({"status": "aggregated", "rows": len(summary["rows"]), "output_dir": str(args.output_dir)}, ensure_ascii=False))
        return 0
    report = fit_loo(args)
    print(json.dumps({"status": "fit", "scope": report["loo_scope"], "output_dir": str(args.output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
