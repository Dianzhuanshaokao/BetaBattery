#!/usr/bin/env python3
"""Prepare, run, and aggregate the 14- or 15-row Stage A CCCV screen."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

from project_paths import PROJECT_ROOT


SHARED_CONFIG = PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
MODEL_DIR = PROJECT_ROOT / "model/11D/joule_mj1_phase2_n8_r1r2_atomic_svd10_s1"
TEST_CELL_IDS = (22, 43, 66)
LOSS_NAMES = (
    "planar_sei_lithium_loss_mol",
    "crack_sei_lithium_loss_mol",
    "plating_lithium_loss_mol",
    "negative_lam_lithium_loss_mol",
    "positive_lam_lithium_loss_mol",
)
_FIXED_ROW_DEFINITIONS: tuple[tuple[str, int, int, str | None, str | None, str | None], ...] = (
    ("cell60_r200_300_M", 60, 200, "M", None, None),
    ("cell77_r200_300_H", 77, 200, "H", None, None),
    ("cell33_r300_400_D", 33, 300, "D", None, None),
    ("cell47_r300_400_M", 47, 300, "M", None, None),
    ("cell8_r400_500_D", 8, 400, "D", None, None),
    ("cell21_r400_500_H", 21, 400, "H", None, None),
    ("cell8_r400_500_cf_M", 8, 400, None, "M", None),
    ("cell8_r400_500_cf_H", 8, 400, None, "H", None),
    ("cell47_r300_400_cf_D", 47, 300, None, "D", None),
    ("cell47_r300_400_cf_H", 47, 300, None, "H", None),
    ("l8_ctrl1_prior_mode", 8, 400, "D", None, "prior_mode"),
    ("l8_ctrl2_reservoir_150ul", 8, 400, "D", None, "reservoir"),
    ("l8_ctrl3_asymmetric_stress_bnm8", 8, 400, "D", None, "asymmetric_stress"),
    ("l8_ctrl4_gr_siox_composite", 8, 400, "D", None, "volume_stress"),
)
_GR_SIOX_ASYM_ROW_ID = "l8_ctrl5_gr_siox_asymmetric_stress_bnm8"


def _manifest_rows(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) not in (14, 15):
        raise ValueError("Stage A manifest must contain 14 or 15 registered rows")
    declared_count = manifest.get("row_count")
    if declared_count is not None and declared_count != len(rows):
        raise ValueError("Stage A manifest row_count does not match its rows")
    return rows


def _gr_siox_freeze_state(volume_stress_mode: str) -> tuple[bool, str | None]:
    """Bind row 13 eligibility to an explicitly frozen Gr–SiOx composite mode."""
    from mscc_simulation.equation_diagnostic import SUPPORTED_VOLUME_STRESS_MODES

    if not isinstance(volume_stress_mode, str) or not volume_stress_mode.strip():
        raise ValueError("row 13 requires a nonempty Gr–SiOx volume-stress mode name")
    mode = volume_stress_mode.strip()
    if "siox" not in mode.lower():
        raise ValueError(
            f"row 13 (l8_ctrl4_gr_siox_composite) rejects non-Gr-SiOx mode {mode!r}"
        )
    try:
        from mscc_simulation.composite_anode_mechanics import (
            FROZEN_GR_SIOX_VOLUME_SPEC,
            gr_siox_volume_change_provenance,
        )

        provenance = gr_siox_volume_change_provenance()
        if FROZEN_GR_SIOX_VOLUME_SPEC is None or provenance.get("frozen") is not True:
            return (
                False,
                "Gr–SiOx composite curve is pending freeze by both project leads "
                "(FROZEN_GR_SIOX_VOLUME_SPEC is None)",
            )
    except ImportError:
        pass
    if mode not in tuple(SUPPORTED_VOLUME_STRESS_MODES):
        return (
            False,
            f"{mode!r} is not registered in SUPPORTED_VOLUME_STRESS_MODES",
        )
    return True, None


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


def _source_contract() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    payload = _json(SHARED_CONFIG)
    rows = payload.get("cell_endpoints")
    if not isinstance(rows, list):
        raise ValueError("shared endpoint config has no cell_endpoints list")
    by_cell = {int(row["cell_id"]): dict(row) for row in rows if isinstance(row, Mapping)}
    if len(by_cell) != len(rows):
        raise ValueError("shared endpoint config has duplicate or malformed cell IDs")
    return payload, by_cell


def _registered_rows(
    *,
    checkpoint_by_cell_rpt: Mapping[tuple[int, int], Path],
    output_root: Path,
    volume_stress_mode: str,
    model_dir: Path | str | None = None,
    include_gr_siox_asym_row: bool = False,
) -> list[dict[str, Any]]:
    from mscc_simulation.equation_diagnostic import ACTION_BY_CODE, B0_LOG10

    _, endpoints = _source_contract()
    definitions = _FIXED_ROW_DEFINITIONS
    resolved_model_dir = Path(MODEL_DIR if model_dir is None else model_dir).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    for index, (name, cell_id, start_rpt, nominal_code, counterfactual_code, control) in enumerate(definitions):
        source = endpoints.get(cell_id)
        if source is None:
            raise ValueError(f"cell {cell_id} is not registered in the shared endpoint config")
        if source.get("group") == "test" or cell_id in TEST_CELL_IDS:
            raise ValueError(f"Stage A screen refuses sealed test cell {cell_id}")
        history = source.get("protocol_history")
        if not isinstance(history, str) or len(history) != 5:
            raise ValueError(f"shared endpoint config has no five-letter history for cell {cell_id}")
        if history[(start_rpt // 100)] not in ("M", "D", "H"):
            raise ValueError(f"history for cell {cell_id} has no protocol code at RPT{start_rpt}")
        expected_code = history[start_rpt // 100]
        if nominal_code is not None and nominal_code != expected_code:
            raise ValueError(
                f"screen row {index} nominal protocol {nominal_code} does not match {cell_id} history {history}"
            )
        checkpoint_path = checkpoint_by_cell_rpt.get((cell_id, start_rpt))
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise FileNotFoundError(f"native RPT{start_rpt} checkpoint missing for cell {cell_id}")
        metadata = _json(checkpoint_path)
        provenance = metadata.get("provenance")
        batch = metadata.get("batch")
        if (
            metadata.get("cell_id") != cell_id
            or metadata.get("rpt_cycle") != start_rpt
            or not isinstance(provenance, Mapping)
            or provenance.get("cell_id") != cell_id
            or provenance.get("rpt_cycle") != start_rpt
            or provenance.get("protocol_code") != history
            or provenance.get("completed_event") != f"rpt{start_rpt}_full_charge_after_soc_pulses"
            or provenance.get("state_kind") != "pybamm_solution"
            or "run_rpt_batch" not in str(provenance.get("source", ""))
            or not isinstance(batch, Mapping)
            or batch.get("cell_id") != cell_id
            or batch.get("rpt_cycle") != start_rpt
            or batch.get("history_code") != history
            or batch.get("mode_c_rate") != 0.1
            or batch.get("kind") != "full_charge"
            or batch.get("batch_index") != 17
        ):
            raise ValueError(
                f"checkpoint {checkpoint_path} cell/RPT/history does not match shared config"
            )
        row: dict[str, Any] = {
            "index": index,
            "row_id": name,
            "slice": 1 if index < 10 else 2,
            "cell_id": cell_id,
            "start_rpt": start_rpt,
            "end_rpt": start_rpt + 100,
            "protocol_history": history,
            "nominal_protocol_code": expected_code,
            "protocol_code": counterfactual_code or nominal_code,
            "counterfactual_protocol_code": counterfactual_code,
            "protocol_mode": "counterfactual_cccv" if counterfactual_code else "nominal_cccv",
            "is_counterfactual": counterfactual_code is not None,
            "run_eligibility": "ready",
            "checkpoint_path": str(checkpoint_path.resolve()),
            "output_dir": str((output_root / f"row_{index:02d}_{name}").resolve()),
            "max_cycles": 10,
            "probe_every": 10,
            "eleven_d_mode": "B2",
            "eleven_d_selection": "draw0",
            "eleven_d_seed": 0,
            "eleven_d_count": 64,
            "model_dir": str(resolved_model_dir),
            "seven_d_mode": "b0_corner",
            "seven_d_log10": [float(value) for value in B0_LOG10],
            "seven_d_source": "B0",
            "enable_stress_lam_telemetry": True,
            "extra_reservoir_ul": 0.0,
            "lam_mode": None,
            "lam_beta_n_log10": None,
            "volume_stress_mode": None,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        }
        if counterfactual_code:
            row["protocol_code"] = counterfactual_code
        if control == "prior_mode":
            row["seven_d_mode"] = "prior_mode"
            row["seven_d_log10"] = None
            row["seven_d_source"] = "registered_prior_mode"
        elif control == "reservoir":
            row["extra_reservoir_ul"] = 150.0
        elif control == "asymmetric_stress":
            row["lam_mode"] = "asymmetric_stress"
            row["lam_beta_n_log10"] = -8.0
        elif control == "volume_stress":
            frozen_ready, pending_reason = _gr_siox_freeze_state(volume_stress_mode)
            row["volume_stress_mode"] = volume_stress_mode.strip()
            if not frozen_ready:
                row["run_eligibility"] = "pending_curve_freeze"
                row["pending_reason"] = pending_reason
        if row["protocol_code"] not in ACTION_BY_CODE:
            raise ValueError(f"screen row {index} has an invalid executed protocol")
        rows.append(row)
    if len(rows) != 14:
        raise RuntimeError(f"fixed Stage A roster must have 14 rows, got {len(rows)}")
    if include_gr_siox_asym_row:
        asym_row = dict(rows[13])
        asym_row.update(
            {
                "index": 14,
                "row_id": _GR_SIOX_ASYM_ROW_ID,
                "slice": 2,
                "output_dir": str(
                    (output_root / f"row_14_{_GR_SIOX_ASYM_ROW_ID}").resolve()
                ),
                "lam_mode": "asymmetric_stress",
                "lam_beta_n_log10": -8.0,
            }
        )
        rows.append(asym_row)
    return rows


def _resolve_checkpoints(results_dir: Path) -> dict[tuple[int, int], Path]:
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    checkpoints: dict[tuple[int, int], Path] = {}
    needed = {
        (60, 200), (77, 200), (33, 300), (47, 300), (8, 400), (21, 400)
    }
    for cell_id, rpt_cycle in sorted(needed):
        path = resolve_endpoint_checkpoint_path(
            results_dir=results_dir,
            cell_id=cell_id,
            start_rpt_cycle=rpt_cycle,
            allow_missing=True,
        )
        if path is not None:
            checkpoints[(cell_id, rpt_cycle)] = path
    return checkpoints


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
        raise FileExistsError(f"refusing to overwrite existing Stage A manifest: {manifest_path}")
    output_root = manifest_path.parent
    checkpoints = _resolve_checkpoints(results_dir)
    rows = _registered_rows(
        checkpoint_by_cell_rpt=checkpoints,
        output_root=output_root,
        volume_stress_mode=args.volume_stress_mode,
        model_dir=getattr(args, "model_dir", None),
        include_gr_siox_asym_row=bool(
            getattr(args, "include_gr_siox_asym_row", False)
        ),
    )
    for row in rows:
        output_dir = Path(row["output_dir"])
        if not output_dir.is_relative_to(results_dir):
            raise ValueError("row output directory must be inside BETABATTERY_RESULTS_DIR")
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing row output directory: {output_dir}")
    payload = {
        "schema_version": 1,
        "purpose": "development_only_joule_mj1_cccv_stage_a_screen",
        "row_count": len(rows),
        "slice_counts": {"slice_1": 10, "slice_2": len(rows) - 10},
        "sealed_test_cells": list(TEST_CELL_IDS),
        "results_dir": str(results_dir),
        "data_dir": str(data_dir),
        "model_dir": str(Path(getattr(args, "model_dir", None) or MODEL_DIR).expanduser().resolve()),
        "rows": rows,
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(manifest_path, payload)
    return manifest_path


def _args_for_row(row: Mapping[str, Any], manifest: Mapping[str, Any]):
    from scripts import joule_mj1_cccv_interval as interval

    tokens = [
        "--cell-id", str(row["cell_id"]),
        "--start-rpt", str(row["start_rpt"]),
        "--end-rpt", str(row["end_rpt"]),
        "--max-cycles", str(row["max_cycles"]),
        "--checkpoint-path", str(row["checkpoint_path"]),
        "--eleven-d-mode", str(row["eleven_d_mode"]),
        "--eleven-d-selection", str(row["eleven_d_selection"]),
        "--eleven-d-seed", str(row["eleven_d_seed"]),
        "--eleven-d-count", str(row["eleven_d_count"]),
        "--model-dir", str(row["model_dir"]),
        "--seven-d-mode", str(row["seven_d_mode"]),
        "--probe-every", str(row["probe_every"]),
        "--data-dir", str(manifest["data_dir"]),
        "--results-dir", str(manifest["results_dir"]),
        "--output-dir", str(row["output_dir"]),
    ]
    if row.get("seven_d_mode") == "explicit":
        tokens.extend(["--seven-d-values", *[str(value) for value in row["seven_d_log10"]]])
    if row.get("counterfactual_protocol_code"):
        tokens.extend(["--counterfactual-protocol-code", str(row["counterfactual_protocol_code"])])
    if row.get("enable_stress_lam_telemetry"):
        tokens.append("--enable-stress-lam-telemetry")
    if row.get("extra_reservoir_ul", 0.0):
        tokens.extend(["--extra-reservoir-ul", str(row["extra_reservoir_ul"])])
    if row.get("lam_mode"):
        tokens.extend(["--lam-mode", str(row["lam_mode"])])
        tokens.extend(["--lam-beta-n-log10", str(row["lam_beta_n_log10"])])
    if row.get("volume_stress_mode"):
        tokens.extend(["--volume-stress-mode", str(row["volume_stress_mode"])])
    return interval, interval._parser().parse_args(tokens)


def _validate_execution_row(row: Mapping[str, Any], index: int) -> tuple[bool, str | None]:
    """Re-verify row identity, split seal, and any Gr–SiOx freeze gate."""
    _, endpoints = _source_contract()
    if index == 14:
        _, expected_cell, expected_start_rpt, nominal_code, counterfactual_code, _ = (
            _FIXED_ROW_DEFINITIONS[13]
        )
        name = _GR_SIOX_ASYM_ROW_ID
        control = "gr_siox_asymmetric_stress"
    elif 0 <= index < len(_FIXED_ROW_DEFINITIONS):
        name, expected_cell, expected_start_rpt, nominal_code, counterfactual_code, control = (
            _FIXED_ROW_DEFINITIONS[index]
        )
    else:
        raise ValueError(f"manifest row index {index} is outside the registered Stage A roster")
    cell_id = row.get("cell_id")
    if cell_id in TEST_CELL_IDS:
        raise ValueError(f"Stage A screen refuses sealed test cell {cell_id}")
    source = endpoints.get(cell_id) if isinstance(cell_id, int) and not isinstance(cell_id, bool) else None
    if source is None or source.get("group") == "test":
        raise ValueError(f"Stage A screen refuses unregistered or sealed test cell {cell_id!r}")
    history = source.get("protocol_history")
    expected_nominal = history[expected_start_rpt // 100]
    expected_executed = counterfactual_code or nominal_code
    expected_mode = "counterfactual_cccv" if counterfactual_code is not None else "nominal_cccv"
    checks = (
        row.get("index") == index,
        row.get("row_id") == name,
        row.get("cell_id") == expected_cell,
        row.get("start_rpt") == expected_start_rpt,
        row.get("end_rpt") == expected_start_rpt + 100,
        row.get("protocol_history") == history,
        row.get("nominal_protocol_code") == expected_nominal,
        row.get("protocol_code") == expected_executed,
        row.get("counterfactual_protocol_code") == counterfactual_code,
        row.get("protocol_mode") == expected_mode,
        row.get("is_counterfactual") is (counterfactual_code is not None),
        row.get("max_cycles") == 10,
        row.get("probe_every") == 10,
    )
    if not all(checks):
        raise ValueError(f"manifest row {index} does not match the registered fixed Stage A definition")
    if control == "prior_mode":
        if row.get("seven_d_mode") != "prior_mode" or float(row.get("extra_reservoir_ul", 0.0)) != 0.0:
            raise ValueError("manifest row 10 must run seven_d_mode='prior_mode' with 0 uL reservoir")
    elif control == "reservoir":
        if row.get("seven_d_mode") != "b0_corner" or not math.isclose(
            float(row.get("extra_reservoir_ul", 0.0)), 150.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("manifest row 11 must run B0 with +150 uL external reservoir")
    elif control == "asymmetric_stress":
        if (
            row.get("seven_d_mode") != "b0_corner"
            or float(row.get("extra_reservoir_ul", 0.0)) != 0.0
            or row.get("lam_mode") != "asymmetric_stress"
            or not math.isclose(float(row.get("lam_beta_n_log10", 0.0)), -8.0, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("manifest row 12 must run B0 with asymmetric_stress at log10 beta_n=-8")
    elif control == "volume_stress":
        frozen_ready, pending_reason = _gr_siox_freeze_state(str(row.get("volume_stress_mode") or ""))
        if not frozen_ready:
            return False, pending_reason
        if (
            row.get("seven_d_mode") != "b0_corner"
            or float(row.get("extra_reservoir_ul", 0.0)) != 0.0
            or row.get("lam_mode") is not None
            or row.get("enable_stress_lam_telemetry") is not True
        ):
            raise ValueError("manifest row 13 must run B0 with Gr–SiOx stress and telemetry")
    elif control == "gr_siox_asymmetric_stress":
        if (
            row.get("seven_d_mode") != "b0_corner"
            or float(row.get("extra_reservoir_ul", 0.0)) != 0.0
            or row.get("lam_mode") != "asymmetric_stress"
            or not math.isclose(
                float(row.get("lam_beta_n_log10", 0.0)),
                -8.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or row.get("enable_stress_lam_telemetry") is not True
        ):
            raise ValueError(
                "manifest row 14 must run B0 with Gr–SiOx and asymmetric_stress at log10 beta_n=-8"
            )
        frozen_ready, pending_reason = _gr_siox_freeze_state(
            str(row.get("volume_stress_mode") or "")
        )
        if not frozen_ready:
            return False, pending_reason
    else:
        if (
            row.get("seven_d_mode") != "b0_corner"
            or float(row.get("extra_reservoir_ul", 0.0)) != 0.0
            or row.get("lam_mode") is not None
            or row.get("volume_stress_mode") is not None
        ):
            raise ValueError(f"manifest row {index} carries unexpected Slice 2 control overrides")
    return True, None


def run_one(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _json(manifest_path)
    rows = _manifest_rows(manifest)
    if args.index < 0 or args.index >= len(rows):
        raise ValueError(f"--index must be in [0, {len(rows) - 1}]")
    row = rows[args.index]
    frozen_ready, pending_reason = _validate_execution_row(row, args.index)
    output_dir = Path(row["output_dir"]).expanduser().resolve()
    results_dir = Path(manifest["results_dir"]).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("row output directory must be inside BETABATTERY_RESULTS_DIR")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite Stage A row output: {output_dir}")
    if not frozen_ready or row.get("run_eligibility") == "pending_curve_freeze":
        _write_json(
            output_dir / "stage_a_row_status.json",
            {
                "status": "pending_curve_freeze",
                "index": args.index,
                "row_id": row["row_id"],
                "reason": pending_reason or row.get("pending_reason"),
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "exact_waveform_match": False,
            },
        )
        print(f"row {args.index} is pending_curve_freeze; no simulation was run")
        return 3
    interval, interval_args = _args_for_row(row, manifest)
    report = interval.run(interval_args)
    if args.index in (13, 14):
        return 0 if _row_complete_with_telemetry(report) else 1
    q_status, _, _, _ = _complete_q0_q10(report)
    return 0 if report.get("status") == "completed" and q_status == "complete" else 1


def _read_capacity_probes(report: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    values = report.get("capacity_probes")
    if not isinstance(values, list):
        return {}
    return {
        int(probe["cycle_index"]): probe
        for probe in values
        if isinstance(probe, Mapping) and isinstance(probe.get("cycle_index"), int)
    }


def _complete_stress_telemetry(report: Mapping[str, Any]) -> bool:
    stress = report.get("stress_lam_summary")
    if not isinstance(stress, Mapping):
        return False
    if stress.get("available_cycles") != 10 or stress.get("total_cycles") != 10:
        return False
    return all(
        _finite_metric(stress.get(name))
        for name in (
            "compressive_stress_pa_s_total",
            "tensile_stress_pa_s_total",
            "compressive_stress_power_integral_s_total",
            "tensile_stress_power_integral_s_total",
            "peak_compressive_stress_pa",
            "peak_tensile_stress_pa",
        )
    )


def _complete_q0_q10(report: Mapping[str, Any]) -> tuple[str, float | None, float | None, float | None]:
    probes = _read_capacity_probes(report)
    q0_probe = probes.get(0)
    q10_probe = probes.get(10)
    status_ok = "status" not in report or report.get("status") == "completed"
    complete = (
        status_ok
        and report.get("completed_cycles") == 10
        and report.get("named_event_passed") == 60
        and report.get("named_event_expected") == 60
        and isinstance(q0_probe, Mapping)
        and isinstance(q10_probe, Mapping)
        and q0_probe.get("status") == "completed"
        and q10_probe.get("status") == "completed"
        and _finite_metric(q0_probe.get("capacity_ah"))
        and _finite_metric(q10_probe.get("capacity_ah"))
    )
    if not complete:
        return "incomplete", None, None, None
    q0 = float(q0_probe["capacity_ah"])
    q10 = float(q10_probe["capacity_ah"])
    return "complete", q0, q10, 1000.0 * (q0 - q10)


def _row_complete_with_telemetry(report: Mapping[str, Any]) -> bool:
    q_status, _, _, _ = _complete_q0_q10(report)
    return (
        report.get("status") == "completed"
        and q_status == "complete"
        and _complete_stress_telemetry(report)
    )


def _row_result(row: Mapping[str, Any]) -> dict[str, Any]:
    output_dir = Path(row["output_dir"])
    pending_path = output_dir / "stage_a_row_status.json"
    report_path = output_dir / "cccv_interval_report.json"
    if pending_path.is_file():
        report = _json(pending_path)
    elif report_path.is_file():
        report = _json(report_path)
    elif row.get("run_eligibility") == "pending_curve_freeze":
        report = {"status": "pending_curve_freeze"}
    else:
        report = {"status": "missing"}
    q_status, q0, q10, delta = _complete_q0_q10(report)
    telemetry_complete = _complete_stress_telemetry(report)
    return {
        "index": row["index"],
        "row_id": row["row_id"],
        "slice": row["slice"],
        "cell_id": row["cell_id"],
        "start_rpt": row["start_rpt"],
        "end_rpt": row["end_rpt"],
        "protocol_history": row["protocol_history"],
        "protocol_code": row["protocol_code"],
        "protocol_mode": row["protocol_mode"],
        "run_eligibility": row.get("run_eligibility", "ready"),
        "status": report.get("status", "missing"),
        "completed_cycles": report.get("completed_cycles"),
        "named_event_passed": report.get("named_event_passed"),
        "named_event_expected": report.get("named_event_expected"),
        "q0_q10_status": q_status,
        "stress_telemetry_complete": telemetry_complete,
        "q_reload_ah": report.get("q_reload_ah"),
        "q_obs_start_ah": report.get("q_obs_start_ah"),
        "reload_error_mah": report.get("reload_error_mah"),
        "q0_ah": q0,
        "q10_ah": q10,
        "q0_minus_q10_mah": delta,
        "stress_lam_summary": report.get("stress_lam_summary"),
        "loss_increments_cumulative_mol": report.get("loss_increments_cumulative_mol"),
        "wetted_fraction_start": report.get("wetted_fraction_start"),
        "wetted_fraction_end": report.get("wetted_fraction_end"),
        "wetted_fraction_min": report.get("wetted_fraction_min"),
        "throughput_capacity_total_ah": report.get("throughput_capacity_total_ah"),
        "max_abs_li_balance_residual_mol": report.get("max_abs_li_balance_residual_mol"),
        "max_abs_ec_balance_residual_mol": report.get("max_abs_ec_balance_residual_mol"),
        "max_abs_pore_volume_residual_m3": report.get("max_abs_pore_volume_residual_m3"),
        "diagnostic_reservoir_added": report.get("diagnostic_reservoir_added"),
        "report_path": str(report_path) if report_path.is_file() else None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }


def _metric_delta(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    both_complete = (
        left.get("q0_q10_status") == "complete"
        and right.get("q0_q10_status") == "complete"
    )
    names = (
        "q0_minus_q10_mah",
        "wetted_fraction_start",
        "wetted_fraction_end",
        "wetted_fraction_min",
        "throughput_capacity_total_ah",
    )
    delta: dict[str, Any] = {}
    for name in names:
        a, b = left.get(name), right.get(name)
        delta[name] = (
            float(a) - float(b)
            if both_complete and _finite_metric(a) and _finite_metric(b)
            else None
        )
    left_stress = left.get("stress_lam_summary")
    right_stress = right.get("stress_lam_summary")
    delta["stress_lam_summary"] = {}
    for name in (
        "compressive_stress_pa_s_total",
        "tensile_stress_pa_s_total",
        "compressive_stress_power_integral_s_total",
        "tensile_stress_power_integral_s_total",
        "peak_compressive_stress_pa",
        "peak_tensile_stress_pa",
    ):
        a = left_stress.get(name) if isinstance(left_stress, Mapping) else None
        b = right_stress.get(name) if isinstance(right_stress, Mapping) else None
        delta["stress_lam_summary"][name] = (
            float(a) - float(b)
            if both_complete and _finite_metric(a) and _finite_metric(b)
            else None
        )
    left_loss = left.get("loss_increments_cumulative_mol")
    right_loss = right.get("loss_increments_cumulative_mol")
    delta["loss_increments_cumulative_mol"] = {}
    for name in LOSS_NAMES:
        a = left_loss.get(name) if isinstance(left_loss, Mapping) else None
        b = right_loss.get(name) if isinstance(right_loss, Mapping) else None
        delta["loss_increments_cumulative_mol"][name] = (
            float(a) - float(b)
            if both_complete and _finite_metric(a) and _finite_metric(b)
            else None
        )
    return delta


def _interaction_component(
    result: Mapping[str, Any], *, row_id: str, source_manifest: Path
) -> dict[str, Any]:
    stress = result.get("stress_lam_summary")
    losses = result.get("loss_increments_cumulative_mol")
    return {
        "row_id": row_id,
        "source_manifest": str(source_manifest),
        "report_path": result.get("report_path"),
        "status": result.get("status", "missing"),
        "q0_q10_status": result.get("q0_q10_status"),
        "stress_telemetry_complete": bool(result.get("stress_telemetry_complete")),
        "q0_ah": _finite_value(result.get("q0_ah")),
        "q10_ah": _finite_value(result.get("q10_ah")),
        "q0_minus_q10_mah": _finite_value(result.get("q0_minus_q10_mah")),
        "negative_lam_lithium_loss_mol": _finite_value(
            losses.get("negative_lam_lithium_loss_mol")
            if isinstance(losses, Mapping)
            else None
        ),
        "compressive_stress_power_integral_s_total": _finite_value(
            stress.get("compressive_stress_power_integral_s_total")
            if isinstance(stress, Mapping)
            else None
        ),
        "peak_compressive_stress_pa": _finite_value(
            stress.get("peak_compressive_stress_pa")
            if isinstance(stress, Mapping)
            else None
        ),
        "wetted_fraction_end": _finite_value(result.get("wetted_fraction_end")),
    }


def _finite_metric(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _finite_value(value: Any) -> float | None:
    return float(value) if _finite_metric(value) else None


def _gr_siox_interaction(
    components: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    metric_names = (
        "q0_minus_q10_mah",
        "negative_lam_lithium_loss_mol",
        "compressive_stress_power_integral_s_total",
        "peak_compressive_stress_pa",
        "wetted_fraction_end",
    )
    complete = all(
        components[index].get("status") == "completed"
        and components[index].get("q0_q10_status") == "complete"
        and components[index].get("stress_telemetry_complete") is True
        and all(_finite_metric(components[index].get(name)) for name in metric_names)
        for index in (4, 12, 13, 14)
    )
    effects: dict[str, Any] = {}
    for metric_name in metric_names:
        if not complete:
            effects[metric_name] = {
                "curve_main_effect": None,
                "lam_main_effect": None,
                "lam_under_gr_siox": None,
                "curve_under_asym_lam": None,
                "interaction": None,
            }
            continue
        y04 = float(components[4][metric_name])
        y12 = float(components[12][metric_name])
        y13 = float(components[13][metric_name])
        y14 = float(components[14][metric_name])
        effects[metric_name] = {
            "curve_main_effect": y13 - y04,
            "lam_main_effect": y12 - y04,
            "lam_under_gr_siox": y14 - y13,
            "curve_under_asym_lam": y14 - y12,
            "interaction": y14 - y13 - y12 + y04,
        }
    return {
        "status": "complete" if complete else "incomplete",
        "rows": {
            f"row_{index:02d}": dict(components[index])
            for index in (4, 12, 13, 14)
        },
        "effects": effects,
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _old_step_c_summary(path: str | Path | None, row4: Mapping[str, Any]) -> dict[str, Any]:
    if path is None:
        return {
            "status": "not_supplied",
            "reference_path": None,
            "q0_ah": None,
            "q10_ah": None,
            "q0_minus_q10_mah": None,
        }
    reference = Path(path).expanduser().resolve()
    report_path = reference / "cccv_interval_report.json" if reference.is_dir() else reference
    if not report_path.is_file():
        return {"status": "missing_reference", "reference_path": str(report_path), "q0_ah": None, "q10_ah": None, "q0_minus_q10_mah": None}
    report = _json(report_path)
    probes = _read_capacity_probes(report)
    q0_probe, q10_probe = probes.get(0), probes.get(10)
    if not isinstance(q0_probe, Mapping) or not isinstance(q10_probe, Mapping):
        return {"status": "missing_cycle_0_or_10_probe", "reference_path": str(report_path), "q0_ah": None, "q10_ah": None, "q0_minus_q10_mah": None}
    q0 = q0_probe.get("capacity_ah")
    q10 = q10_probe.get("capacity_ah")
    if not isinstance(q0, (int, float)) or not isinstance(q10, (int, float)):
        return {"status": "missing_capacity", "reference_path": str(report_path), "q0_ah": None, "q10_ah": None, "q0_minus_q10_mah": None}
    q0 = float(q0)
    q10 = float(q10)
    return {
        "status": "available",
        "reference_path": str(report_path),
        "q0_ah": q0,
        "q10_ah": q10,
        "q0_minus_q10_mah": 1000.0 * (q0 - q10),
        "row4_q0_ah": row4.get("q0_ah"),
        "row4_q10_ah": row4.get("q10_ah"),
        "row4_q0_minus_q10_mah": row4.get("q0_minus_q10_mah"),
        "row4_delta_q0_mah": (
            None if row4.get("q0_ah") is None else 1000.0 * (float(row4["q0_ah"]) - q0)
        ),
        "row4_delta_q10_mah": (
            None if row4.get("q10_ah") is None else 1000.0 * (float(row4["q10_ah"]) - q10)
        ),
        "row4_delta_q0_minus_q10_mah": (
            None
            if row4.get("q0_minus_q10_mah") is None
            else float(row4["q0_minus_q10_mah"]) - 1000.0 * (q0 - q10)
        ),
    }


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _json(manifest_path)
    rows = _manifest_rows(manifest)
    results = [_row_result(row) for row in rows]
    by_index = {int(row["index"]): row for row in results}
    reference_path = (
        Path(args.reference_manifest).expanduser().resolve()
        if getattr(args, "reference_manifest", None) is not None
        else None
    )
    reference_by_index: dict[int, dict[str, Any]] = {}
    if reference_path is not None:
        reference_manifest = _json(reference_path)
        reference_rows = _manifest_rows(reference_manifest)
        ref_raw_by_index = {int(row["index"]): row for row in reference_rows}
        anchor_indices = (13, 14) if len(rows) == 15 else (13,)
        for anchor_index in anchor_indices:
            _validate_execution_row(rows[anchor_index], anchor_index)
        shared_keys = (
            "cell_id",
            "start_rpt",
            "end_rpt",
            "checkpoint_path",
            "eleven_d_mode",
            "eleven_d_selection",
            "eleven_d_seed",
            "model_dir",
            "seven_d_mode",
        )
        for ref_index in (4, 12):
            ref_row = ref_raw_by_index.get(ref_index)
            if ref_row is None:
                raise ValueError(f"reference manifest is missing row {ref_index}")
            _validate_execution_row(ref_row, ref_index)
            ref_7d = ref_row.get("seven_d_log10")
            for anchor_index in anchor_indices:
                anchor_row = rows[anchor_index]
                for key in shared_keys:
                    if ref_row.get(key) != anchor_row.get(key):
                        raise ValueError(
                            f"reference manifest row {ref_index} differs from current manifest row {anchor_index} on {key!r}"
                        )
                anchor_7d = anchor_row.get("seven_d_log10")
                if (
                    not isinstance(ref_7d, list)
                    or not isinstance(anchor_7d, list)
                    or len(ref_7d) != 7
                    or len(anchor_7d) != 7
                    or any(
                        not _finite_metric(a)
                        or not _finite_metric(b)
                        or not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
                        for a, b in zip(ref_7d, anchor_7d)
                    )
                ):
                    raise ValueError(
                        f"reference manifest row {ref_index} differs from current manifest row {anchor_index} on 'seven_d_log10'"
                    )
        reference_by_index = {
            int(row["index"]): _row_result(row) for row in reference_rows
        }

    comparison_baseline = by_index.get(4)
    comparison_baseline_path = manifest_path
    if (
        comparison_baseline is None
        or comparison_baseline.get("q0_q10_status") != "complete"
    ) and 4 in reference_by_index:
        comparison_baseline = reference_by_index[4]
        comparison_baseline_path = reference_path  # type: ignore[assignment]
    comparisons = {
        "same_initial_b0_protocol_triplets": {
            "cell_8_r400": {
                "protocol_rows": {"M": 6, "D": 4, "H": 7},
                "results": {
                    code: by_index[index]
                    for code, index in (("M", 6), ("D", 4), ("H", 7))
                },
            },
            "cell_47_r300": {
                "protocol_rows": {"M": 3, "D": 8, "H": 9},
                "results": {
                    code: by_index[index]
                    for code, index in (("M", 3), ("D", 8), ("H", 9))
                },
            },
        },
    }
    baseline = comparison_baseline
    baseline_source = {
        "row_id": None if comparison_baseline is None else comparison_baseline.get("row_id"),
        "source_manifest": (
            None
            if comparison_baseline is None
            else str(comparison_baseline_path)
        ),
        "report_path": (
            None if comparison_baseline is None else comparison_baseline.get("report_path")
        ),
    }
    comparisons["l8_d_single_factor_controls_vs_row4"] = {
        str(index): {
            "row_id": by_index[index]["row_id"],
            "source_manifest": str(manifest_path),
            "baseline_source": baseline_source,
            "deltas": (
                _metric_delta(by_index[index], comparison_baseline)
                if comparison_baseline is not None
                else _metric_delta(by_index[index], {})
            ),
        }
        for index in range(10, 14)
        if index in by_index
    }
    if len(rows) == 15:
        interaction_components: dict[int, Mapping[str, Any]] = {}
        for index in (4, 12, 13, 14):
            result = by_index.get(index)
            source_manifest = manifest_path
            if index in (4, 12) and (
                result is None or result.get("q0_q10_status") != "complete"
            ) and index in reference_by_index:
                result = reference_by_index[index]
                source_manifest = reference_path  # type: ignore[assignment]
            if result is None:
                result = {
                    "row_id": None,
                    "report_path": None,
                    "q0_q10_status": "missing",
                    "q0_ah": None,
                    "q10_ah": None,
                    "q0_minus_q10_mah": None,
                }
            row_id = str(result.get("row_id") or rows[index].get("row_id") or f"row_{index:02d}")
            interaction_components[index] = _interaction_component(
                result, row_id=row_id, source_manifest=source_manifest
            )
        comparisons["gr_siox_2x2_interaction"] = _gr_siox_interaction(
            interaction_components
        )
    else:
        comparisons["gr_siox_2x2_interaction"] = {
            "status": "not_in_14_row_manifest"
        }
    comparisons["row4_vs_old_step_c"] = _old_step_c_summary(
        getattr(args, "old_step_c_report", None), baseline or {}
    )
    payload = {
        "schema_version": 1,
        "purpose": "development_only_joule_mj1_cccv_stage_a_screen_summary",
        "manifest_path": str(manifest_path),
        "row_count": len(rows),
        "slice_counts": {"slice_1": 10, "slice_2": len(rows) - 10},
        "rows": results,
        "comparisons": comparisons,
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    output_dir = Path(args.output_dir).expanduser().resolve()
    results_dir = Path(manifest["results_dir"]).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("aggregate output-dir must be inside BETABATTERY_RESULTS_DIR")
    summary_path = output_dir / "stage_a_screen_summary.json"
    csv_path = output_dir / "stage_a_screen_table.csv"
    if summary_path.exists() or csv_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing Stage A aggregate outputs in {output_dir}"
        )
    _write_json(summary_path, payload)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    key: (
                        "null"
                        if value is None
                        else json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (dict, list))
                        else value
                    )
                    for key, value in row.items()
                }
            )
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", type=Path, required=True)
    prepare_parser.add_argument("--data-dir", type=Path, default=os.environ.get("BETABATTERY_DATA_DIR"))
    prepare_parser.add_argument("--results-dir", type=Path, default=os.environ.get("BETABATTERY_RESULTS_DIR"))
    prepare_parser.add_argument("--volume-stress-mode", default="gr_siox_composite")
    prepare_parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    prepare_parser.add_argument("--include-gr-siox-asym-row", action="store_true")
    run_parser = commands.add_parser("run-one")
    run_parser.add_argument("--manifest", type=Path, required=True)
    run_parser.add_argument("--index", type=int, required=True)
    aggregate_parser = commands.add_parser("aggregate")
    aggregate_parser.add_argument("--manifest", type=Path, required=True)
    aggregate_parser.add_argument("--output-dir", type=Path, required=True)
    aggregate_parser.add_argument("--old-step-c-report", type=Path)
    aggregate_parser.add_argument("--reference-manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        print(prepare(args))
        return 0
    if args.command == "run-one":
        return run_one(args)
    summary = aggregate(args)
    print(json.dumps({"status": "aggregated", "rows": len(summary["rows"]), "output_dir": str(args.output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
