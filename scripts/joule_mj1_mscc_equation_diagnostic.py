#!/usr/bin/env python
"""Prepare, run, and aggregate the development-only MSCC equation diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import traceback
from typing import Any, Mapping

import numpy as np

from mscc_simulation.equation_diagnostic import (
    ACTION_BY_CODE,
    B0_LOG10,
    EquationDiagnosticSpec,
    build_equation_diagnostic_roster,
    equation_diagnostic_from_row,
)
from project_paths import PROJECT_ROOT, data_root, results_root


DIAGNOSTIC_RELATIVE = Path("MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic")
TRACK_DIRECTORIES = {
    "e1_intermediate_lam": Path("e1_intermediate_lam"),
    "e2_plating_porosity_graphite_lam": Path("e2_plating_porosity_graphite_lam"),
    "e3_mixed_sei_reservoir": Path("e3_mixed_sei_reservoir"),
    "direction_a_asym_stress_reservoir": Path("direction_a_asym_stress_reservoir"),
}
EXPECTED_CANDIDATE_COUNTS = {
    "e1_intermediate_lam": 24,
    "e2_plating_porosity_graphite_lam": 24,
    "e3_mixed_sei_reservoir": 24,
    "direction_a_asym_stress_reservoir": 33,
}
E2_SUMMARY_RELATIVE = Path(
    "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
    "e2_plating_porosity_graphite_lam/e2_summary.json"
)
ANCHOR_INPUTS = {
    "A": Path(
        "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
        "d1b_dev_11d_benchmark/n8_medoid64_s0_hash/joule_mj1_cell_9_rpt_200/inputs.json"
    ),
    "B": Path(
        "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
        "d1b_dev_11d_benchmark/n8_medoid64_s0_hash/joule_mj1_cell_17_rpt_400/inputs.json"
    ),
    "C": Path(
        "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
        "d1b_dev_11d_benchmark/n8_medoid64_s0_hash/joule_mj1_cell_23_rpt_200/inputs.json"
    ),
}
B0_CROSS_SUMMARY = Path(
    "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
    "c1b_mechanistic_audit/b0_mdh_cross_summary.json"
)
C1B_LEDGER_SUMMARY = Path(
    "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic/"
    "c1b_mechanistic_audit/c1b_ledger_decomposition.json"
)
OBSERVED_INTERVAL_LOSS_MAH = {"A": 95.485, "B": 106.729, "C": 95.642}
AMOUNT_TOLERANCE_MOL = 2e-9
VOLUME_TOLERANCE_M3 = 1e-11
_MSCC_CC_PHASES = ("cc_10_20", "cc_20_40", "cc_40_60", "cc_60_80")
_MSCC_CV_PHASE = "cv_4p2v_until_0p05c"
_MSCC_RETURN_PHASE = "return_discharge_1c_to_10pct_soc"


def _exact_voltage_event(event_name: Any, expected_voltage_v: float) -> bool:
    if not isinstance(event_name, str):
        return False
    lowered = event_name.lower()
    if (
        "voltage" not in lowered
        and "[v]" not in lowered
        and not re.search(r"\bvolts?\b", lowered)
        and not re.search(r"\bv\b|(?:\d)v\b", lowered)
    ):
        return False
    tokens = re.findall(
        r"(?<![\w.])([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\[v\]|v\b|\bvolts?\b)",
        event_name,
        flags=re.IGNORECASE,
    )
    return len(tokens) == 1 and float(tokens[0]) == expected_voltage_v


def _trace_value(trace: Mapping[str, Any], key: str) -> Any:
    value = trace.get(key)
    if value is not None:
        return value
    step_result = trace.get("step_result")
    return step_result.get(key) if isinstance(step_result, Mapping) else None


def _event_name_matches(actual: Any, expected: str) -> bool:
    return isinstance(actual, str) and actual in {expected, f"{expected} [experiment]"}


def _named_mscc_event_check(trajectory: Any) -> dict[str, Any]:
    """Validate all named MSCC steps and the exact early 4.2 V cutoff."""
    traces = trajectory if isinstance(trajectory, list) else []
    batch_metadata_expected = any(
        isinstance(trace, Mapping) and "equation_diagnostic_batch_phases" in trace
        for trace in traces
    )
    phases = [trace.get("phase") if isinstance(trace, Mapping) else None for trace in traces]
    cc_count = 0
    while cc_count < len(phases) and cc_count < len(_MSCC_CC_PHASES):
        if phases[cc_count] != _MSCC_CC_PHASES[cc_count]:
            break
        cc_count += 1
    early_cc = False
    if cc_count and isinstance(traces[cc_count - 1], Mapping):
        early_cc = _trace_value(traces[cc_count - 1], "termination_kind") == "VoltageTermination"
    expected_phases = [*_MSCC_CC_PHASES[:cc_count], _MSCC_CV_PHASE, _MSCC_RETURN_PHASE]
    phase_sequence_pass = (
        cc_count in range(1, len(_MSCC_CC_PHASES) + 1)
        and phases == expected_phases
        and (cc_count == len(_MSCC_CC_PHASES) or early_cc)
    )
    records = []
    step_passes = []
    for index, trace in enumerate(traces):
        if not isinstance(trace, Mapping):
            step_passes.append(False)
            continue
        phase = trace.get("phase")
        termination_kind = _trace_value(trace, "termination_kind")
        event_name = _trace_value(trace, "termination_event_name")
        event_completed = _trace_value(trace, "event_completed")
        passed = (
            isinstance(phase, str)
            and event_completed is True
            and trace.get("forward_status") == "completed"
        )
        if phase in _MSCC_CC_PHASES and phase in expected_phases:
            position = _MSCC_CC_PHASES.index(phase)
            target = (position + 1) * 0.2
            expected_event = f"mscc_{phase} SOC {target:g} target"
            is_early_terminal = early_cc and index == cc_count - 1
            if is_early_terminal:
                passed = passed and termination_kind == "VoltageTermination" and _exact_voltage_event(
                    event_name, 4.2
                )
            else:
                passed = passed and termination_kind == "CustomTermination" and _event_name_matches(
                    event_name, expected_event
                )
        elif phase == _MSCC_CV_PHASE:
            event_text = event_name.lower() if isinstance(event_name, str) else ""
            cutoff_match = re.search(r"<\s*(?<![\d.])0?\.175(?![\d.])", event_text) is not None
            passed = passed and termination_kind == "CurrentTermination" and cutoff_match and (
                "current" in event_text or "[a]" in event_text
            )
        elif phase == _MSCC_RETURN_PHASE:
            passed = passed and termination_kind == "CustomTermination" and _event_name_matches(
                event_name, "mscc_return_discharge SOC 0.1 target"
            )
        else:
            passed = False
        batch_phases = trace.get("equation_diagnostic_batch_phases")
        if isinstance(batch_phases, list):
            expected_batch = (
                [_MSCC_CC_PHASES[cc_count - 1], _MSCC_CV_PHASE]
                if early_cc and index in (cc_count - 1, cc_count)
                else [phase]
            )
            passed = passed and batch_phases == expected_batch
        elif batch_metadata_expected:
            passed = False
        step_passes.append(bool(passed))
        records.append({
            "phase": phase,
            "termination_event_name": event_name,
            "termination_kind": termination_kind,
            "event_completed": event_completed,
            "forward_status": trace.get("forward_status"),
            "batch_phases": batch_phases,
            "pass": bool(passed),
        })
    batch_coverage_pass = bool(phase_sequence_pass and len(records) == len(expected_phases))
    expected_forward_batches = cc_count + 2 - int(early_cc) if phase_sequence_pass else None
    return {
        "pass": bool(batch_coverage_pass and all(step_passes) and len(step_passes) == len(expected_phases)),
        "phase_sequence_pass": phase_sequence_pass,
        "batch_coverage_pass": batch_coverage_pass,
        "early_4p2v_cc_cv_batch": early_cc,
        "expected_forward_batch_count": expected_forward_batches,
        "records": records,
    }


def _stress_lam_batches_from_trajectory(
    trajectory: Any, *, expected_batch_count: int | None
) -> tuple[list[dict[str, Any]], bool]:
    traces = trajectory if isinstance(trajectory, list) else []
    records: list[dict[str, Any]] = []
    covered_indices: set[int] = set()
    coverage_pass = expected_batch_count is not None
    for terminal_index, trace in enumerate(traces):
        if not isinstance(trace, Mapping):
            coverage_pass = False
            continue
        batch_phases = trace.get("equation_diagnostic_batch_phases")
        phase = trace.get("phase")
        if not isinstance(batch_phases, list) or not batch_phases or phase != batch_phases[-1]:
            continue
        start = terminal_index - len(batch_phases) + 1
        if start < 0:
            coverage_pass = False
            continue
        actual = [
            item.get("phase") if isinstance(item, Mapping) else None
            for item in traces[start : terminal_index + 1]
        ]
        if actual != batch_phases:
            coverage_pass = False
        for index in range(start, terminal_index + 1):
            if index in covered_indices:
                coverage_pass = False
            covered_indices.add(index)
            item = traces[index]
            if not isinstance(item, Mapping) or item.get("equation_diagnostic_batch_phases") != batch_phases:
                coverage_pass = False
        summary = trace.get("equation_diagnostic_stress_lam")
        records.append({
            "batch_phases": list(batch_phases),
            "terminal_phase": phase,
            **(
                dict(summary)
                if isinstance(summary, Mapping)
                else {"status": "unavailable", "reason": "missing_stress_telemetry"}
            ),
        })
    coverage_pass = (
        coverage_pass
        and covered_indices == set(range(len(traces)))
        and len(records) == expected_batch_count
    )
    return records, coverage_pass


def _strict_nonneg_real(value: Any, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _strict_lambda(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"metal_porosity_lambda must be numeric, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or not (0.0 <= result <= 1.0):
        raise ValueError("metal_porosity_lambda must be finite and in [0, 1]")
    return result


def _require_dev_row_cell(row: Mapping[str, Any]) -> int:
    from mscc_simulation.arbitrary_rpt_runner import _require_registered_development_cell

    raw_cell = row.get("cell_id")
    if isinstance(raw_cell, (bool, np.bool_)) or not isinstance(raw_cell, (int, np.integer)):
        raise TypeError(f"row cell_id must be an integer, got {type(raw_cell).__name__}")
    cid = int(raw_cell)
    _require_registered_development_cell(cid, root=PROJECT_ROOT)
    return cid


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any, *, exclusive: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with target.open(mode, encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _results_root(override: str | Path | None = None) -> Path:
    selected = override or os.environ.get("BETABATTERY_RESULTS_DIR")
    if selected is None:
        selected = results_root()
    path = Path(selected).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"BETABATTERY_RESULTS_DIR is not a directory: {path}")
    return path


def _data_root(override: str | Path | None = None) -> Path:
    selected = override or os.environ.get("BETABATTERY_DATA_DIR")
    path = Path(selected).expanduser().resolve() if selected else Path(data_root()).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"BETABATTERY_DATA_DIR is not a directory: {path}")
    return path


def _track_root(results_path: Path, track: str) -> Path:
    try:
        subdirectory = TRACK_DIRECTORIES[track]
    except KeyError as exc:
        raise ValueError(f"unknown equation diagnostic track {track!r}") from exc
    return results_path / DIAGNOSTIC_RELATIVE / subdirectory


def _anchor_source(
    *, anchor: str, results_path: Path, data_path: Path
) -> dict[str, Any]:
    inputs_path = results_path / ANCHOR_INPUTS[anchor]
    if not inputs_path.is_file():
        raise FileNotFoundError(f"development anchor inputs are unavailable: {inputs_path}")
    inputs = _load_json(inputs_path)
    if inputs.get("split") != "development":
        raise ValueError(f"equation diagnostic anchor {anchor} is not in development")
    expected = {"A": (9, 200), "B": (17, 400), "C": (23, 200)}[anchor]
    if (int(inputs.get("cell_id", -1)), int(inputs.get("start_rpt_cycle", -1))) != expected:
        raise ValueError(f"anchor {anchor} identity differs from the frozen experiment specification")
    checkpoint = inputs.get("checkpoint_path")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"native RPT checkpoint from {inputs_path} is unavailable: {checkpoint}")
    qv_path = data_path / "LG_MJ1" / "observations" / f"cell_{expected[0]}" / f"rpt_{expected[1]}" / "observation_qv.npy"
    if not qv_path.is_file():
        raise FileNotFoundError(f"source observation Q-V is unavailable: {qv_path}")
    qv = np.asarray(np.load(qv_path, allow_pickle=False), dtype=np.float64)
    if qv.shape != (100, 2) or not np.isfinite(qv).all():
        raise ValueError(f"anchor observation Q-V is invalid: {qv_path}")
    report_path = qv_path.with_name("report.json")
    report = _load_json(report_path)
    endpoint_capacity = float(qv[-1, 0] * 3.5)
    reported_endpoint_capacity = _number(report.get("endpoint_capacity_ah"))
    if reported_endpoint_capacity is None or abs(reported_endpoint_capacity - endpoint_capacity) > 2e-6:
        raise ValueError(f"encoded Q-V endpoint differs from its source report: {report_path}")
    eleven_info = inputs.get("draw_start_11d")
    if not isinstance(eleven_info, Mapping) or len(eleven_info.get("sampling_coordinates_11d", ())) != 11:
        raise ValueError(f"anchor {anchor} does not retain its frozen 11D coordinates")
    return {
        "anchor": anchor,
        "cell_id": expected[0],
        "start_rpt_cycle": expected[1],
        "end_rpt_cycle": expected[1] + 100,
        "source_protocol": {"A": "M", "B": "D", "C": "H"}[anchor],
        "source_inputs_path": str(inputs_path),
        "checkpoint_path": str(Path(checkpoint).resolve()),
        "observation_qv_path": str(qv_path.resolve()),
        "observation_report_path": str(report_path.resolve()),
        "qv_endpoint_capacity_ah": endpoint_capacity,
        "source_report_endpoint_capacity_ah": reported_endpoint_capacity,
        "observed_interval_capacity_loss_mAh": OBSERVED_INTERVAL_LOSS_MAH[anchor],
        "source_member": report.get("source_member"),
        "source_observation_sha256": report.get("observation_sha256"),
        "native_protocol_history": inputs.get("protocol_history"),
        "eleven_d_info": dict(eleven_info),
        "source_split": "development",
    }


def _enrich_rows(
    rows: list[dict[str, Any]], *, results_path: Path, data_path: Path
) -> list[dict[str, Any]]:
    anchors = {
        label: _anchor_source(anchor=label, results_path=results_path, data_path=data_path)
        for label in sorted({str(row["anchor"]) for row in rows})
    }
    enriched = []
    for row in rows:
        enriched.append({**row, "anchor_source": anchors[str(row["anchor"])]})
    return enriched


def prepare_track(args: argparse.Namespace) -> Path:
    results_path = _results_root(args.results_dir)
    data_path = _data_root(args.data_dir)
    rows = _enrich_rows(
        build_equation_diagnostic_roster(args.track),
        results_path=results_path,
        data_path=data_path,
    )
    expected_count = EXPECTED_CANDIDATE_COUNTS[args.track]
    if len(rows) != expected_count:
        raise RuntimeError(f"track {args.track} expected {expected_count} rows, got {len(rows)}")
    output_dir = _track_root(results_path, args.track)
    manifest_path = output_dir / "experiment_manifest.json"
    payload = {
        "schema_version": 1,
        "purpose": "development_only_mscc_equation_diagnostic_experiment_matrix",
        "track": args.track,
        "candidate_count": expected_count,
        "split": "development",
        "fixed_denominator": expected_count,
        "capacity_rules": {
            "rate_order": "L100_H-L100_D > 1 mAh and L100_D-L100_M > 1 mAh",
            "curve_screen": {
                "minimum_L100_mAh": 66.0,
                "b4_minus_b1_minimum_mAh": 2.0,
                "b4_minus_b1_fraction_of_b1": 0.15,
                "minimum_adjacent_block_change_mAh": -0.1,
            },
            "strict_monotonic_points": 101,
            "baseline_start_error_limit_mAh_exclusive": 5.0,
            "branch_drift_allowance_over_B0_mAh": 2.0,
            "same_candidate_mdh_drift_range_limit_mAh": 0.5,
        },
        "ledger_tolerances": {
            "lithium_amount_mol": AMOUNT_TOLERANCE_MOL,
            "ec_and_mixing_mol": AMOUNT_TOLERANCE_MOL,
            "pore_and_volume_m3": VOLUME_TOLERANCE_M3,
        },
        "anchors": list({row["anchor"]: row["anchor_source"] for row in rows}.values()),
        "rows": rows,
        "exact_waveform_match": False,
        "source_matched": False,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }
    if args.track == "direction_a_asym_stress_reservoir":
        from mscc_simulation.graphite_mechanics_diagnostic import (
            DIRECTION_A_BETA_N_GRID,
            DIRECTION_A_RESERVOIR_UL_GRID,
            DIRECTION_A_REUSED_E2_BASELINE_IDS,
        )

        payload["full_grid_denominator"] = 36
        payload["reused_e2_baseline_count"] = 3
        payload["reused_e2_baseline_ids"] = dict(DIRECTION_A_REUSED_E2_BASELINE_IDS)
        payload["preregistered_grid"] = {
            "anchor": "B",
            "cell_id": 17,
            "start_rpt_cycle": 400,
            "end_rpt_cycle": 500,
            "actions": ["M", "D", "H"],
            "beta_n_log10": list(DIRECTION_A_BETA_N_GRID),
            "extra_external_reservoir_ul": list(DIRECTION_A_RESERVOIR_UL_GRID),
            "mechanism": "pure_graphite_asymmetric_stress",
        }
        payload["direction_a_dual_gate"] = {
            "rate_order_strict": "L100_H > L100_D > L100_M (H-D > 0 and D-M > 0)",
            "L100_window_mAh": [95.0, 107.0],
            "e1_convexity_gate": payload["capacity_rules"]["curve_screen"],
        }
    _write_json(manifest_path, payload, exclusive=True)
    return manifest_path


def _preflight_rows(track: str) -> list[dict[str, Any]]:
    e1_rows = build_equation_diagnostic_roster("e1_intermediate_lam")
    e3_rows = build_equation_diagnostic_roster("e3_mixed_sei_reservoir")
    b0_probe = {
        "candidate_id": "B0_B_D_r0_default",
        "anchor": "B",
        "cell_id": 17,
        "start_rpt_cycle": 400,
        "source_protocol": "D",
        "action_code": "D",
        "action": list(ACTION_BY_CODE["D"]),
        "seven_d_log10": list(B0_LOG10),
        "extra_external_reservoir_ul": 0.0,
        "model_option_overrides": {},
        "parameter_overrides": {},
        "track": "e1_intermediate_lam",
        "split": "development",
        "exact_waveform_match": False,
        "preflight_capacity_measurement": True,
        "default_path": True,
    }
    b0_noop = {**b0_probe, "candidate_id": "B0_B_D_r0_diagnostic_noop"}
    b0_noop["default_path"] = False
    b0_noop["equation_diagnostic"] = EquationDiagnosticSpec(
        track="e1_intermediate_lam",
        candidate_id=b0_noop["candidate_id"],
        allow_outside_registered_7d_prior=True,
    ).as_record()
    if track == "e1_intermediate_lam":
        lam_probe = next(
            row for row in e1_rows
            if row["anchor"] == "B" and row["action_code"] == "D" and row["seven_d_log10"][5] == -6.56
        )
        selected = [b0_probe, b0_noop, {**lam_probe, "candidate_id": "preflight_E1_B_D_bn-6.56"}]
    elif track == "e2_plating_porosity_graphite_lam":
        e2_rows = build_equation_diagnostic_roster("e2_plating_porosity_graphite_lam")
        lam0_b0_probe = next(
            row for row in e2_rows
            if row["anchor"] == "B"
            and row["action_code"] == "D"
            and row["theta_label"] == "B0"
            and float(row["metal_porosity_lambda"]) == 0.0
        )
        asym_probe = next(
            row for row in e2_rows
            if row["anchor"] == "B"
            and row["action_code"] == "D"
            and row["lam_mode"] == "asymmetric_stress"
        )
        stress_rxn_probe = next(
            row for row in e2_rows
            if row["anchor"] == "B"
            and row["action_code"] == "D"
            and row["lam_mode"] == "stress_and_reaction"
        )
        ai2020_probe = next(
            row for row in e2_rows
            if row["anchor"] == "B"
            and row["action_code"] == "D"
            and row.get("graphite_volume_stress_mode") == "ai2020"
        )
        selected = [
            {**lam0_b0_probe, "candidate_id": "preflight_E2_B_D_lam0_B0"},
            {**asym_probe, "candidate_id": "preflight_E2_B_D_asym_stress"},
            {**stress_rxn_probe, "candidate_id": "preflight_E2_B_D_stress_rxn"},
            {**ai2020_probe, "candidate_id": "preflight_E2_B_D_ai2020"},
        ]
    elif track == "e3_mixed_sei_reservoir":
        ec_probe = next(row for row in e3_rows if row["candidate_id"] == "EC_A_M_r0")
        vk_probe = next(row for row in e3_rows if row["candidate_id"] == "VK_B_D_r0")
        reservoir_probe = next(row for row in e3_rows if row["candidate_id"] == "B0_B_D_r25")
        selected = [
            {**ec_probe, "candidate_id": "preflight_EC_A_M_r0"},
            {**vk_probe, "candidate_id": "preflight_VK_B_D_r0"},
            {**reservoir_probe, "candidate_id": "preflight_B0_B_D_r25"},
        ]
    elif track == "direction_a_asym_stress_reservoir":
        dir_a_rows = build_equation_diagnostic_roster("direction_a_asym_stress_reservoir")
        r0_probe = next(
            row for row in dir_a_rows
            if row["candidate_id"] == "dirA_B_D_bnm6_r0_asym_stress"
        )
        r25_probe = next(
            row for row in dir_a_rows
            if row["candidate_id"] == "dirA_B_D_bnm6_r25_asym_stress"
        )
        r50_probe = next(
            row for row in dir_a_rows
            if row["candidate_id"] == "dirA_B_H_bnm6_r50_asym_stress"
        )
        selected = [
            {**r0_probe, "candidate_id": "preflight_dirA_B_D_bnm6_r0"},
            {**r25_probe, "candidate_id": "preflight_dirA_B_D_bnm6_r25"},
            {**r50_probe, "candidate_id": "preflight_dirA_B_H_bnm6_r50"},
        ]
    else:
        raise ValueError(f"unsupported equation diagnostic preflight track: {track!r}")
    for row in selected:
        row.setdefault("preflight_capacity_measurement", False)
        row["cycles"] = 1
        if "equation_diagnostic" not in row and (
            row["model_option_overrides"]
            or row["extra_external_reservoir_ul"]
            or float(row.get("metal_porosity_lambda", 1.0)) != 1.0
            or row.get("graphite_volume_stress_mode") is not None
        ):
            row["equation_diagnostic"] = equation_diagnostic_from_row(row).as_record()
    return selected


def prepare_preflight(args: argparse.Namespace) -> Path:
    results_path = _results_root(args.results_dir)
    data_path = _data_root(args.data_dir)
    rows = _enrich_rows(_preflight_rows(args.track), results_path=results_path, data_path=data_path)
    for row in rows:
        if isinstance(row.get("equation_diagnostic"), Mapping):
            row["equation_diagnostic"] = {
                **dict(row["equation_diagnostic"]),
                "candidate_id": row["candidate_id"],
            }
    output_dir = _track_root(results_path, args.track) / "preflight"
    manifest_path = output_dir / "preflight_manifest.json"
    payload = {
        "schema_version": 1,
        "purpose": "equation_diagnostic_preflight",
        "track": args.track,
        "expected_tasks": len(rows),
        "split": "development",
        "rows": rows,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(manifest_path, payload, exclusive=True)
    return manifest_path


def _spec_for_task(
    row: Mapping[str, Any], *, allow_default_path: bool = False
) -> EquationDiagnosticSpec | None:
    if row.get("default_path") is True:
        if not (
            allow_default_path
            and str(row.get("candidate_id")) == "B0_B_D_r0_default"
            and row.get("cell_id") == 17
        ):
            raise ValueError(
                "default_path=True is only permitted for the registered preflight baseline B0_B_D_r0_default"
            )
        return None
    if "default_path" in row and row.get("default_path") not in (False, None):
        raise TypeError("default_path must be boolean or None")
    stored = row.get("equation_diagnostic")
    if isinstance(stored, Mapping):
        graphite_mode = stored.get("graphite_volume_stress_mode")
        submodel_hook = None
        if graphite_mode == "ai2020":
            from mscc_simulation.graphite_mechanics_diagnostic import (
                install_graphite_volume_stress_submodel,
            )

            submodel_hook = lambda model: install_graphite_volume_stress_submodel(
                model, volume_change_mode="ai2020"
            )
        return EquationDiagnosticSpec(
            track=str(stored["track"]),
            candidate_id=str(row["candidate_id"]),
            model_option_overrides=stored.get("model_option_overrides", {}),
            parameter_overrides=stored.get("parameter_overrides", {}),
            extra_external_reservoir_ul=stored.get("extra_external_reservoir_ul", 0.0),
            metal_porosity_lambda=stored.get("metal_porosity_lambda", 1.0),
            metal_porosity_reference_profile=stored.get("metal_porosity_reference_profile"),
            graphite_volume_stress_mode=graphite_mode,
            submodel_hook=submodel_hook,
            allow_outside_registered_7d_prior=stored.get("allow_outside_registered_7d_prior", False),
            enable_stress_lam_telemetry=stored.get("enable_stress_lam_telemetry", False),
        )
    if row.get("track") in TRACK_DIRECTORIES:
        return equation_diagnostic_from_row(row)
    return None


def _resolve_and_verify_row_spec(
    row: Mapping[str, Any], *, allow_default_path: bool = False
) -> EquationDiagnosticSpec | None:
    """Validate execution spec and reject any mismatch between top-level and nested fields."""
    spec = _spec_for_task(row, allow_default_path=allow_default_path)
    if spec is None:
        return None
    if isinstance(row.get("equation_diagnostic"), Mapping) and row.get("track") in TRACK_DIRECTORIES:
        top_spec = equation_diagnostic_from_row(row)
        if (
            spec.metal_porosity_lambda != top_spec.metal_porosity_lambda
            or spec.extra_external_reservoir_ul != top_spec.extra_external_reservoir_ul
            or dict(spec.model_option_overrides) != dict(top_spec.model_option_overrides)
            or spec.graphite_volume_stress_mode != top_spec.graphite_volume_stress_mode
            or (
                "enable_stress_lam_telemetry" in row
                and spec.enable_stress_lam_telemetry != top_spec.enable_stress_lam_telemetry
            )
        ):
            raise ValueError(
                "top-level row fields disagree with nested equation_diagnostic specification"
            )
    return spec


def _candidate_result_path(task_dir: Path) -> Path:
    return task_dir / "candidate_result.json"


def _run_candidate(
    *,
    row: Mapping[str, Any],
    task_dir: Path,
    project_root: Path,
    results_path: Path,
    data_path: Path,
    cycles: int,
    full_acceptance: bool,
    allow_default_path: bool = False,
) -> dict[str, Any]:
    from mscc_simulation.arbitrary_rpt_runner import run_mscc_from_rpt

    _require_dev_row_cell(row)
    spec = _resolve_and_verify_row_spec(row, allow_default_path=allow_default_path)
    candidate_id = str(row["candidate_id"])
    if task_dir.exists():
        raise FileExistsError(f"refusing to repeat fixed equation-diagnostic candidate {task_dir}")
    task_dir.mkdir(parents=True)
    run_dir = task_dir / "run"
    started = {
        "schema_version": 1,
        "status": "running",
        "candidate_id": candidate_id,
        "track": row.get("track"),
        "cycles_requested": cycles,
        "exact_waveform_match": False,
        "equation_diagnostic": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if spec is not None:
        started["equation_diagnostic"] = spec.as_record()
    try:
        anchor = row["anchor_source"]
        start_qv = np.asarray(np.load(anchor["observation_qv_path"], allow_pickle=False), dtype=np.float32)
        if start_qv.shape != (100, 2) or not np.isfinite(start_qv).all():
            raise ValueError("anchor start observation Q-V must be finite with shape (100, 2)")
        seven_d = tuple(float(value) for value in row["seven_d_log10"])
        seven_d_info = {
            "seven_d_log10": list(seven_d),
            "seven_d_role": "explicit_prior_draw",
            "seven_d_source": "equation_diagnostic_explicit_candidate",
            "seven_d_mode": "explicit_vector",
            "diagnostic": bool(spec is not None),
            "outside_registered_7d_prior": bool(
                spec.allow_outside_registered_7d_prior if spec is not None else False
            ),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        eleven_info = dict(anchor["eleven_d_info"])
        measurement = bool(full_acceptance or row.get("preflight_capacity_measurement", False))
        action_code = row.get("action_code")
        if (
            isinstance(action_code, str)
            and action_code in ACTION_BY_CODE
            and list(row["action"]) == list(ACTION_BY_CODE[action_code])
        ):
            protocol_arg = {"mdh_protocol": action_code}
        else:
            protocol_arg = {"action_schedule": [list(row["action"]) for _ in range(int(cycles))]}
        runner_result = dict(run_mscc_from_rpt(
            cell_id=int(row["cell_id"]),
            start_rpt_cycle=int(row["start_rpt_cycle"]),
            end_rpt_cycle=int(anchor["end_rpt_cycle"]),
            cycles=int(cycles),
            **protocol_arg,
            checkpoint_path=anchor["checkpoint_path"],
            initialization_mode="native_checkpoint",
            eleven_d_source="conditional_sbi",
            eleven_d_model_dir=eleven_info.get("model_dir"),
            eleven_d_mode=str(eleven_info.get("eleven_d_mode", "in_domain_medoid")),
            eleven_d_draw_count=int(eleven_info.get("draw_count", 64)),
            eleven_d_draw_index=int(eleven_info.get("draw_index", 0)),
            eleven_d_seed=int(eleven_info.get("effective_seed", eleven_info.get("seed", 0))),
            eleven_d_seed_mode=str(eleven_info.get("seed_mode", "fixed")),
            eleven_d_info=eleven_info,
            start_observation_qv=start_qv,
            seven_d_source="explicit",
            seven_d_mode="explicit_vector",
            seven_d_inferer=lambda: dict(seven_d_info),
            seed=0,
            device="cpu",
            output_dir=run_dir,
            run_terminal_nominal_rpt=bool(full_acceptance),
            export_terminal_rpt_checkpoint=False,
            terminal_rpt_cycle=(int(row["start_rpt_cycle"]) + int(cycles)) if full_acceptance else None,
            run_per_cycle_capacity_measurement=measurement,
            capacity_measurement_repeats=1,
            require_reload_capacity_within_5mah=False,
            protocol_metadata_only=True,
            data_dir=data_path,
            results_dir=results_path,
            project_root=project_root,
            allow_outside_registered_7d_prior=bool(
                spec.allow_outside_registered_7d_prior if spec is not None else False
            ),
            equation_diagnostic=spec,
        ))
        continuation = runner_result.get("continuation")
        continuation = continuation if isinstance(continuation, Mapping) else {}
        result = {
            **started,
            "status": str(runner_result.get("status", continuation.get("status", "unknown"))),
            "runner_status": str(runner_result.get("status", "unknown")),
            "continuation_status": continuation.get("status"),
            "cell_id": int(row["cell_id"]),
            "start_rpt_cycle": int(row["start_rpt_cycle"]),
            "end_rpt_cycle": int(anchor["end_rpt_cycle"]),
            "action_code": row.get("action_code"),
            "action": list(row["action"]),
            "seven_d_log10": list(seven_d),
            "outside_registered_li2025_prior": runner_result.get("outside_registered_li2025_prior"),
            "source_inputs_path": anchor["source_inputs_path"],
            "checkpoint_path": anchor["checkpoint_path"],
            "observation_qv_path": anchor["observation_qv_path"],
            "run_dir": str(run_dir),
            "cycles_requested": cycles,
            "completed_cycles": int(continuation.get("completed_cycles", 0)),
            "capacity_measurement_expected_points": continuation.get("capacity_measurement_expected_points"),
            "capacity_measurement_completed_points": continuation.get("capacity_measurement_completed_points"),
            "capacity_measurement_status": continuation.get("capacity_measurement_status"),
            "terminal_rpt_status": (continuation.get("terminal_nominal_rpt") or {}).get("status"),
            "full_terminal_rpt_complete": (continuation.get("terminal_nominal_rpt") or {}).get("full_rpt_protocol_complete"),
            "runner_summary_path": str(run_dir / "adjacent_rpt_mscc_summary.json"),
            "parameter_truth_available": False,
            "scientific_acceptance": False,
            "verdict_emitted": False,
        }
        _write_json(_candidate_result_path(task_dir), result, exclusive=True)
        return result
    except Exception as exc:
        result = {
            **started,
            "status": "execution_failed",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "run_dir": str(run_dir),
            "cycles_requested": cycles,
            "parameter_truth_available": False,
            "scientific_acceptance": False,
            "verdict_emitted": False,
        }
        _write_json(_candidate_result_path(task_dir), result, exclusive=True)
        return result


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    results_path = _results_root(args.results_dir)
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = _load_json(manifest_path)
    if str(manifest.get("track")) != args.track:
        raise ValueError(
            f"manifest track {manifest.get('track')!r} differs from requested track {args.track!r}"
        )
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"manifest lacks rows: {manifest_path}")
    if args.index < 0 or args.index >= len(rows):
        raise IndexError(f"task index {args.index} is outside [0, {len(rows)-1}]")
    row = rows[args.index]
    track = str(manifest["track"])
    data_path = _data_root(args.data_dir)
    project_root = Path(args.project_root or PROJECT_ROOT).expanduser().resolve()
    if manifest.get("purpose") == "equation_diagnostic_preflight":
        task_dir = manifest_path.parent / str(row["candidate_id"])
        return _run_candidate(
            row=row,
            task_dir=task_dir,
            project_root=project_root,
            results_path=results_path,
            data_path=data_path,
            cycles=int(row.get("cycles", 1)),
            full_acceptance=False,
            allow_default_path=True,
        )
    task_dir = _track_root(results_path, track) / "tasks" / str(row["candidate_id"])
    return _run_candidate(
        row=row,
        task_dir=task_dir,
        project_root=project_root,
        results_path=results_path,
        data_path=data_path,
        cycles=100,
        full_acceptance=True,
        allow_default_path=False,
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _required_differential_meshes_verified(audit: Any) -> bool:
    if not isinstance(audit, Mapping):
        return False
    checks = audit.get("mesh_checks")
    if not isinstance(checks, list):
        return False
    by_domain = {
        str(item.get("domain")): item
        for item in checks
        if isinstance(item, Mapping)
    }
    required = (
        "negative electrode",
        "separator",
        "positive electrode",
        "negative particle",
        "positive particle",
    )
    return all(
        isinstance(by_domain.get(domain), Mapping)
        and by_domain[domain].get("exact_match") is True
        for domain in required
    )


def _read_task_output(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate_path = _candidate_result_path(task_dir)
    if not candidate_path.is_file():
        return {
            "status": "not_attempted_missing_candidate_output",
            "run_dir": str(task_dir / "run"),
        }, {}
    candidate = _load_json(candidate_path)
    summary_path = candidate.get("runner_summary_path")
    runner = _load_json(summary_path) if summary_path and Path(summary_path).is_file() else {}
    continuation = runner.get("continuation")
    return candidate, dict(continuation) if isinstance(continuation, Mapping) else {}


def _capacity_measurement_points(
    continuation: Mapping[str, Any], run_dir: Path
) -> tuple[list[dict[str, Any]], dict[int, float]]:
    series = continuation.get("capacity_measurement_series")
    series = series if isinstance(series, list) else []
    points: dict[int, float] = {}
    records: list[dict[str, Any]] = []
    for item in series:
        if not isinstance(item, Mapping):
            continue
        cycle = item.get("measurement_cycle_number")
        if isinstance(cycle, bool) or not isinstance(cycle, int):
            cycle = item.get("cycle_number")
        if isinstance(cycle, bool) or not isinstance(cycle, int):
            continue
        capacity = _number(item.get("discharge_capacity_ah"))
        path = item.get("result_path")
        detail = {}
        if isinstance(path, str) and (run_dir / path).is_file():
            detail = _load_json(run_dir / path)
        measurements = detail.get("measurements")
        measurements = measurements if isinstance(measurements, list) else []
        independent = bool(measurements) and all(
            value.get("state_source") == "independent_engine_fork"
            for value in measurements
            if isinstance(value, Mapping)
        )
        record = {
            "cycle": cycle,
            "status": item.get("status"),
            "discharge_capacity_ah": capacity,
            "measurement_protocol": item.get("measurement_protocol"),
            "full_nominal_rpt_complete": item.get("full_nominal_rpt_complete"),
            "independent_engine_fork": independent,
            "result_path": path,
        }
        records.append(record)
        if capacity is not None:
            points[cycle] = capacity
    return records, points


def _validate_completed_mscc_phase_sequence(
    trajectory: list[Mapping[str, Any]],
) -> tuple[bool, list[str], str | None]:
    """Validate that a completed MSCC cycle covers every required phase without skips."""
    completed_traces = [
        trace
        for trace in trajectory
        if isinstance(trace, Mapping)
        and trace.get("forward_status") == "completed"
        and isinstance(trace.get("boundary_update"), Mapping)
    ]
    phases = [str(trace.get("phase", "")) for trace in completed_traces]
    if len(phases) < 3:
        return False, phases, "fewer_than_3_completed_mscc_phases"
    if phases[-2] != _MSCC_CV_PHASE or phases[-1] != _MSCC_RETURN_PHASE:
        return False, phases, "missing_cv_or_return_discharge_phase"
    cc_phases = tuple(phases[:-2])
    if len(cc_phases) > len(_MSCC_CC_PHASES) or cc_phases != _MSCC_CC_PHASES[: len(cc_phases)]:
        return False, phases, f"non_contiguous_cc_phase_sequence:{list(cc_phases)}"
    if len(cc_phases) < len(_MSCC_CC_PHASES):
        last_cc = completed_traces[len(cc_phases) - 1]
        kind_text = str(last_cc.get("termination_kind") or "")
        event_name = _trace_value(last_cc, "termination_event_name")
        if kind_text != "VoltageTermination" or not _exact_voltage_event(event_name, 4.2):
            return False, phases, f"truncated_cc_phases_without_4p2v_cutoff:{list(cc_phases)}"
    return True, phases, None


def _merge_vonkolzenberg_cycle_audits(
    cycle_number: Any,
    segment_audits: list[tuple[str, Mapping[str, Any]]],
    *,
    expected_segment_count: int | None = None,
    expected_phases: list[str] | None = None,
    phase_sequence_error: str | None = None,
) -> dict[str, Any]:
    merged_domains = {}
    for domain in ("planar", "cracks"):
        items = [
            item
            for _phase, audit in segment_audits
            for item in audit.get("domains", [])
            if isinstance(item, Mapping) and item.get("domain") == domain
        ]
        if not items:
            merged_domains[domain] = {
                "status": "missing",
                "migration_numerator_min": None,
                "migration_denominator_min": None,
                "j_sei_local_min_a_m2": None,
                "j_sei_local_max_a_m2": None,
                "nonfinite_values": True,
                "nonpositive_migration_denominator": False,
                "reverse_sei_growth": False,
            }
            continue
        series = {
            key: [value for item in items if (value := _number(item.get(key))) is not None]
            for key in (
                "migration_numerator_min",
                "migration_denominator_min",
                "j_sei_local_min_a_m2",
                "j_sei_local_max_a_m2",
            )
        }
        merged_domains[domain] = {
            "status": "completed",
            "audited_segment_count": len(items),
            "migration_numerator_min": min(series["migration_numerator_min"]) if series["migration_numerator_min"] else None,
            "migration_denominator_min": min(series["migration_denominator_min"]) if series["migration_denominator_min"] else None,
            "j_sei_local_min_a_m2": min(series["j_sei_local_min_a_m2"]) if series["j_sei_local_min_a_m2"] else None,
            "j_sei_local_max_a_m2": max(series["j_sei_local_max_a_m2"]) if series["j_sei_local_max_a_m2"] else None,
            "nonfinite_values": any(item.get("nonfinite_values") is True for item in items),
            "nonpositive_migration_denominator": any(item.get("nonpositive_migration_denominator") is True for item in items),
            "reverse_sei_growth": any(item.get("reverse_sei_growth") is True for item in items),
        }
    audit_failures = [
        {"phase": phase, "status": audit.get("status"), "failure_reasons": audit.get("failure_reasons", [])}
        for phase, audit in segment_audits
        if audit.get("status") != "completed"
    ]
    domain_failures = [
        {"domain": domain, "condition": key}
        for domain, item in merged_domains.items()
        for key in ("nonfinite_values", "nonpositive_migration_denominator", "reverse_sei_growth")
        if item.get(key) is True
    ]
    missing_segment_audit_count = 0
    coverage_failures: list[dict[str, Any]] = []
    audited_phases = [phase for phase, _ in segment_audits]
    if phase_sequence_error is not None:
        missing_segment_audit_count = max(1, missing_segment_audit_count)
        coverage_failures.append({
            "condition": "incomplete_mscc_phase_sequence",
            "reason": phase_sequence_error,
            "observed_phases": expected_phases,
            "audited_phases": audited_phases,
        })
    if expected_phases is not None and audited_phases != expected_phases:
        missing_segment_audit_count = max(
            1, abs(len(expected_phases) - len(audited_phases)), missing_segment_audit_count
        )
        coverage_failures.append({
            "condition": "audited_phases_differ_from_executed_phases",
            "expected_phases": expected_phases,
            "audited_phases": audited_phases,
        })
    if expected_segment_count is not None:
        if expected_segment_count <= 0:
            missing_segment_audit_count = max(1, missing_segment_audit_count)
            coverage_failures.append({
                "condition": "missing_expected_substep_audits",
                "expected_segment_count": expected_segment_count,
                "audited_segment_count": len(segment_audits),
            })
        elif len(segment_audits) != expected_segment_count:
            missing_segment_audit_count = max(
                abs(expected_segment_count - len(segment_audits)), missing_segment_audit_count
            )
            coverage_failures.append({
                "condition": "incomplete_substep_audit_coverage",
                "expected_segment_count": expected_segment_count,
                "audited_segment_count": len(segment_audits),
            })
    status = (
        "candidate_failure"
        if audit_failures or domain_failures
        else "incomplete_segment_audit"
        if coverage_failures
        else "completed"
    )
    return {
        "status": status,
        "cycle": cycle_number,
        "model_option": "VonKolzenberg2020",
        "audited_segment_count": len(segment_audits),
        "expected_segment_count": expected_segment_count,
        "missing_segment_audit_count": missing_segment_audit_count,
        "failure_reasons": audit_failures + domain_failures + coverage_failures,
        "domains": merged_domains,
        "segment_audits": [
            {"phase": phase, **dict(audit)} for phase, audit in segment_audits
        ],
    }


def _lam_lli_from_degradation(degradation: Any) -> dict[str, float | None]:
    """Summarize mol-valued LAM and signed SEI-plus-net-plating increments."""
    output_keys = (
        "LAM_NE_lithium_loss_mol",
        "LAM_PE_lithium_loss_mol",
        "LLI_SEI_plus_net_plating_mol",
    )
    if not isinstance(degradation, Mapping):
        return {key: None for key in output_keys}
    lli_components = (
        "planar_sei_lithium_loss_mol",
        "crack_sei_lithium_loss_mol",
        "plating_lithium_loss_mol",
    )
    component_names = {
        "negative_lam_lithium_loss_mol",
        "positive_lam_lithium_loss_mol",
        *lli_components,
    }
    if any(name in degradation for name in component_names):
        groups = [degradation]
    else:
        groups = [
            value
            for name, value in degradation.items()
            if name != "mechanical_lam_increment_mol" and isinstance(value, Mapping)
        ]
    result: dict[str, float | None] = {}
    for output_name, source_name in (
        ("LAM_NE_lithium_loss_mol", "negative_lam_lithium_loss_mol"),
        ("LAM_PE_lithium_loss_mol", "positive_lam_lithium_loss_mol"),
    ):
        values = [_number(group.get(source_name)) for group in groups]
        result[output_name] = (
            sum(float(value) for value in values)
            if groups and all(value is not None for value in values)
            else None
        )
    lli_values = [_number(group.get(name)) for group in groups for name in lli_components]
    result["LLI_SEI_plus_net_plating_mol"] = (
        sum(float(value) for value in lli_values)
        if groups and all(value is not None for value in lli_values)
        else None
    )
    return result


def _merge_lam_lli_records(
    records: list[Mapping[str, Any]],
    *,
    expected_cycle_numbers: list[int] | None = None,
    complete_cycles: int | None = None,
) -> dict[str, Any]:
    names = (
        "LAM_NE_lithium_loss_mol",
        "LAM_PE_lithium_loss_mol",
        "LLI_SEI_plus_net_plating_mol",
    )
    cycle_numbers = [record.get("cycle_number") for record in records]
    cycle_coverage_pass = (
        expected_cycle_numbers is None
        or (
            cycle_numbers == expected_cycle_numbers
            and complete_cycles == len(expected_cycle_numbers)
        )
    )
    totals = {}
    for name in names:
        values = [_number(record.get(name)) for record in records]
        valid_values = [float(value) for value in values if value is not None]
        totals[name] = (
            sum(valid_values)
            if values
            and all(value is not None for value in values)
            and all(record.get("cycle_status") == "completed" for record in records)
            and cycle_coverage_pass
            else None
        )
        totals[f"available_partial_{name}"] = sum(valid_values) if valid_values else None
    return {
        **totals,
        "cycle_count": len(records),
        "cycle_numbers": cycle_numbers,
        "complete_cycles": complete_cycles,
        "cycle_coverage_pass": cycle_coverage_pass,
        "complete_cycle_count": sum(
            record.get("cycle_status") == "completed"
            and all(_number(record.get(name)) is not None for name in names)
            for record in records
        ),
    }


def _merge_stress_lam_records(
    records: list[Mapping[str, Any]],
    *,
    complete: bool,
    expected_batch_count: int | None = None,
    expected_cycle_numbers: list[int] | None = None,
    complete_cycles: int | None = None,
) -> dict[str, Any] | None:
    if not records and expected_batch_count is None and expected_cycle_numbers is None:
        return None
    integral_names = (
        "compressive_stress_pa_s",
        "tensile_stress_pa_s",
        "compressive_stress_power_integral_s",
        "tensile_stress_power_integral_s",
    )
    peak_names = ("peak_compressive_stress_pa", "peak_tensile_stress_pa")
    required_names = (*integral_names, *peak_names)
    valid_records = [
        record
        for record in records
        if record.get("status") == "available"
        and all(_number(record.get(name)) is not None for name in required_names)
    ]
    integrals = {
        name: sum(float(_number(record[name])) for record in valid_records)
        for name in integral_names
    }
    peaks = {
        name: max((float(_number(record[name])) for record in valid_records), default=None)
        for name in peak_names
    }
    expected_count = expected_batch_count if expected_batch_count is not None else len(records)
    batch_coverage_pass = len(records) == expected_count
    cycle_coverage_pass = True
    if expected_cycle_numbers is not None:
        actual_cycle_numbers = [
            int(record["cycle_number"])
            for record in records
            if _is_nonbool_int(record.get("cycle_number"))
        ]
        cycle_coverage_pass = (
            actual_cycle_numbers == expected_cycle_numbers
            and complete_cycles == len(expected_cycle_numbers)
        )
    all_available = (
        complete
        and batch_coverage_pass
        and cycle_coverage_pass
        and len(valid_records) == len(records)
        and bool(records)
    )
    status = "available" if all_available else "unavailable" if not valid_records else "partial"
    return {
        "status": status,
        "batch_count": len(records),
        "expected_batch_count": expected_count,
        "available_batch_count": len(valid_records),
        "unavailable_batch_count": len(records) - len(valid_records),
        "batch_coverage_pass": batch_coverage_pass,
        "cycle_coverage_pass": cycle_coverage_pass,
        "cycle_numbers": (
            [record.get("cycle_number") for record in records]
            if expected_cycle_numbers is not None
            else None
        ),
        "complete_cycles": complete_cycles,
        **{name: integrals[name] if all_available else None for name in integral_names},
        **{name: peaks[name] if all_available else None for name in peak_names},
        "available_partial_integrals": integrals if valid_records else None,
    }


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _cycle_diagnostics(
    continuation: Mapping[str, Any],
    run_dir: Path,
    *,
    initial_reservoir_volume_m3: float | None = None,
    stress_telemetry_expected: bool = False,
) -> dict[str, Any]:
    cycles = continuation.get("cycles")
    cycles = cycles if isinstance(cycles, list) else []
    records = []
    lithium_residuals = []
    ec_residuals = []
    mixing_amount_residuals = []
    volume_residuals = []
    solid_displacement_residuals = []
    full_metal_solid_values = []
    non_transport_metal_values = []
    fractions = []
    reservoir_volumes = []
    sei_records = []
    lam_lli_records = []
    stress_cycle_records = []
    for cycle in cycles:
        if not isinstance(cycle, Mapping):
            continue
        result_path = cycle.get("result_path")
        detail = _load_json(run_dir / result_path) if isinstance(result_path, str) and (run_dir / result_path).is_file() else {}
        result = detail.get("result") if isinstance(detail.get("result"), Mapping) else {}
        trajectory = result.get("trajectory")
        trajectory = trajectory if isinstance(trajectory, list) else []
        degradation_summary = _lam_lli_from_degradation(result.get("degradation"))
        lam_lli_records.append({
            **degradation_summary,
            "cycle_number": cycle.get("cycle_number"),
            "cycle_status": cycle.get("status"),
        })
        for trace in trajectory:
            if not isinstance(trace, Mapping):
                continue
            trace_boundary = trace.get("boundary_update")
            trace_diag = (
                trace_boundary.get("diagnostics")
                if isinstance(trace_boundary, Mapping)
                else None
            )
            if not isinstance(trace_diag, Mapping):
                continue
            solid_disp = _number(trace_diag.get("solid_displacement_pore_residual_m3"))
            if solid_disp is not None:
                solid_displacement_residuals.append(abs(solid_disp))
                volume_residuals.append(abs(solid_disp))
            full_metal = _number(trace_diag.get("full_metal_solid_volume_change_m3"))
            if full_metal is not None:
                full_metal_solid_values.append(full_metal)
            non_transport = _number(
                trace_diag.get("non_transport_accommodated_metal_volume_change_m3")
            )
            if non_transport is not None:
                non_transport_metal_values.append(non_transport)
        telemetry_present = any(
            isinstance(trace, Mapping)
            and (
                "equation_diagnostic_batch_phases" in trace
                or "equation_diagnostic_stress_lam" in trace
            )
            for trace in trajectory
        )
        telemetry_expected = stress_telemetry_expected or telemetry_present
        named_event_audit = _named_mscc_event_check(trajectory) if telemetry_expected else None
        expected_stress_batches = (
            named_event_audit.get("expected_forward_batch_count")
            if isinstance(named_event_audit, Mapping)
            else None
        )
        stress_batches, stress_batch_coverage = (
            _stress_lam_batches_from_trajectory(
                trajectory, expected_batch_count=expected_stress_batches
            )
            if telemetry_expected
            else ([], True)
        )
        stress_cycle = (
            _merge_stress_lam_records(
                stress_batches,
                complete=(
                    cycle.get("status") == "completed"
                    and bool(stress_batches)
                    and stress_batch_coverage
                    and named_event_audit.get("pass") is True
                ),
                expected_batch_count=expected_stress_batches,
            )
            if telemetry_expected
            else None
        )
        if stress_cycle is not None:
            stress_cycle_records.append({
                "cycle_number": cycle.get("cycle_number"),
                **stress_cycle,
            })
        elif telemetry_expected:
            stress_cycle_records.append({
                "cycle_number": cycle.get("cycle_number"),
                "status": "unavailable",
                "batch_count": 0,
                "available_batch_count": 0,
            })
        final_trace = trajectory[-1] if trajectory and isinstance(trajectory[-1], Mapping) else {}
        phase_ok, observed_phases, phase_error = _validate_completed_mscc_phase_sequence(trajectory)
        expected_audited_segments = len(observed_phases)
        segment_equation_audits = [
            (str(trace.get("phase", "unknown")), trace["equation_diagnostic"])
            for trace in trajectory
            if isinstance(trace, Mapping)
            and isinstance(trace.get("equation_diagnostic"), Mapping)
        ]
        cycle_equation_audit = (
            _merge_vonkolzenberg_cycle_audits(
                cycle.get("cycle_number"),
                segment_equation_audits,
                expected_segment_count=expected_audited_segments,
                expected_phases=observed_phases,
                phase_sequence_error=(
                    phase_error
                    if cycle.get("status") == "completed" and not phase_ok
                    else None
                ),
            )
            if segment_equation_audits
            else None
        )
        residual = _number(final_trace.get("whole_cell_lithium_balance_residual_mol"))
        if residual is not None:
            lithium_residuals.append(abs(residual))
        boundary = final_trace.get("boundary_update")
        boundary = boundary if isinstance(boundary, Mapping) else {}
        diagnostics = boundary.get("diagnostics")
        diagnostics = diagnostics if isinstance(diagnostics, Mapping) else {}
        for key in ("reaction_lithium_balance_residual_mol",):
            value = _number(diagnostics.get(key))
            if value is not None:
                lithium_residuals.append(abs(value))
        for key in (
            "reaction_ec_balance_residual_mol",
            "post_reservoir_ec_candidate_residual_mol",
        ):
            value = _number(diagnostics.get(key))
            if value is not None:
                ec_residuals.append(abs(value))
        mixed_li_value = _number(diagnostics.get("post_reservoir_lithium_candidate_residual_mol"))
        if mixed_li_value is not None:
            lithium_residuals.append(abs(mixed_li_value))
        for key in (
            "post_reservoir_volume_candidate_residual_m3",
            "physical_pore_volume_conservation_residual_m3",
        ):
            value = _number(diagnostics.get(key))
            if value is not None:
                volume_residuals.append(abs(value))
        state = boundary.get("state")
        state = state if isinstance(state, Mapping) else {}
        fraction = _number(state.get("accessible_fraction"))
        local = state.get("local") if isinstance(state.get("local"), Mapping) else {}
        reservoir = _number(local.get("reservoir_volume_m3"))
        if fraction is not None:
            fractions.append({"cycle": cycle.get("cycle_number"), "accessible_fraction": fraction})
        if reservoir is not None:
            reservoir_volumes.append({"cycle": cycle.get("cycle_number"), "remaining_volume_m3": reservoir})
        if isinstance(cycle_equation_audit, Mapping):
            sei_records.append(dict(cycle_equation_audit))
        records.append({
            "cycle": cycle.get("cycle_number"),
            "status": cycle.get("status"),
            "whole_cell_lithium_balance_residual_mol": residual,
            "diagnostics": dict(diagnostics),
            "accessible_fraction": fraction,
            "reservoir_volume_m3": reservoir,
            "equation_diagnostic": cycle_equation_audit,
            "equation_diagnostic_stress_lam_by_batch": stress_batches if stress_batches else None,
            "equation_diagnostic_stress_lam": stress_cycle,
            "equation_diagnostic_stress_batch_coverage_pass": stress_batch_coverage,
            "named_event_audit": named_event_audit,
            "degradation_lam_lli": degradation_summary,
        })
    first_fraction_drop = None
    for record in records:
        diagnostics = record["diagnostics"]
        if (
            _number(diagnostics.get("new_accessible_fraction")) is not None
            and _number(diagnostics.get("old_accessible_fraction")) is not None
            and float(diagnostics["new_accessible_fraction"])
            < float(diagnostics["old_accessible_fraction"]) - 1e-12
        ):
            first_fraction_drop = int(record["cycle"])
            break
    first_reservoir_depletion = None
    prior_reservoir = initial_reservoir_volume_m3
    for record in records:
        value = record["reservoir_volume_m3"]
        if value is not None:
            if value <= 1e-18 and prior_reservoir is not None and prior_reservoir > 1e-18:
                first_reservoir_depletion = int(record["cycle"])
                break
            prior_reservoir = value
    initial_f0 = None
    for record in records:
        if record.get("cycle") == 1:
            initial_f0 = _number(record["diagnostics"].get("old_accessible_fraction"))
            if initial_f0 is not None:
                break
    lithium_ok_cycles = sum(
        record["whole_cell_lithium_balance_residual_mol"] is not None
        and _number(record["diagnostics"].get("reaction_lithium_balance_residual_mol")) is not None
        and _number(record["diagnostics"].get("post_reservoir_lithium_candidate_residual_mol")) is not None
        for record in records
    )
    ec_ok_cycles = sum(
        _number(record["diagnostics"].get("reaction_ec_balance_residual_mol")) is not None
        and _number(record["diagnostics"].get("post_reservoir_ec_candidate_residual_mol")) is not None
        for record in records
    )
    volume_ok_cycles = sum(
        _number(record["diagnostics"].get("post_reservoir_volume_candidate_residual_m3")) is not None
        and _number(record["diagnostics"].get("physical_pore_volume_conservation_residual_m3")) is not None
        and _number(record["diagnostics"].get("solid_displacement_pore_residual_m3")) is not None
        for record in records
    )
    complete_cycles = continuation.get("completed_cycles")
    expected_cycle_numbers = (
        list(range(1, 101))
        if complete_cycles == 100 or len(cycles) >= 100
        else None
    )
    degradation_total = (
        _merge_lam_lli_records(
            lam_lli_records,
            expected_cycle_numbers=expected_cycle_numbers,
            complete_cycles=complete_cycles,
        )
        if lam_lli_records
        else None
    )
    stress_total = None
    if stress_cycle_records:
        stress_total = _merge_stress_lam_records(
            stress_cycle_records,
            complete=(
                len(stress_cycle_records) == len(records)
                and all(item.get("status") == "available" for item in stress_cycle_records)
            ),
            expected_cycle_numbers=expected_cycle_numbers,
            complete_cycles=complete_cycles,
        )
    elif stress_telemetry_expected:
        stress_total = {
            "status": "unavailable",
            "reason": "no_stress_batch_telemetry",
            "cycle_numbers": [],
            "complete_cycles": complete_cycles,
            "cycle_coverage_pass": False,
        }
    return {
        "cycles": records,
        "degradation_lam_lli_total": degradation_total,
        "degradation_channel_semantics": {
            "LAM_NE_lithium_loss_mol": {
                "unit": "mol",
                "quantity": "summed_lithium_loss_increment_from_negative_LAM",
                "dimensionless_lam_fraction": False,
            },
            "LAM_PE_lithium_loss_mol": {
                "unit": "mol",
                "quantity": "summed_lithium_loss_increment_from_positive_LAM",
                "dimensionless_lam_fraction": False,
            },
            "LLI_SEI_plus_net_plating_mol": {
                "unit": "mol",
                "quantity": "SEI_lithium_loss_increment_plus_signed_net_plating_increment",
                "plating_sign_preserved": True,
            },
        },
        "equation_diagnostic_stress_lam_total": stress_total,
        "lithium_balance_max_abs_mol": max(lithium_residuals) if lithium_residuals else None,
        "ec_mixing_balance_max_abs_mol": max(ec_residuals) if ec_residuals else None,
        "volume_balance_max_abs_m3": max(volume_residuals) if volume_residuals else None,
        "solid_displacement_pore_residual_max_abs_m3": (
            max(solid_displacement_residuals) if solid_displacement_residuals else None
        ),
        "full_metal_solid_volume_change_total_m3": (
            sum(full_metal_solid_values) if full_metal_solid_values else None
        ),
        "non_transport_accommodated_metal_volume_change_total_m3": (
            sum(non_transport_metal_values) if non_transport_metal_values else None
        ),
        "lithium_balance_residual_count": len(lithium_residuals),
        "ec_mixing_balance_residual_count": len(ec_residuals),
        "volume_balance_residual_count": len(volume_residuals),
        "lithium_balance_complete_cycles": lithium_ok_cycles,
        "ec_mixing_balance_complete_cycles": ec_ok_cycles,
        "volume_balance_complete_cycles": volume_ok_cycles,
        "ledger_tolerance_pass": bool(
            lithium_residuals
            and ec_residuals
            and volume_residuals
            and len(records) == 100
            and lithium_ok_cycles == 100
            and ec_ok_cycles == 100
            and volume_ok_cycles == 100
            and max(lithium_residuals) <= AMOUNT_TOLERANCE_MOL
            and max(ec_residuals) <= AMOUNT_TOLERANCE_MOL
            and max(volume_residuals) <= VOLUME_TOLERANCE_M3
        ),
        "accessible_fraction_by_cycle": fractions,
        "initial_accessible_fraction_f0": initial_f0,
        "reservoir_remaining_by_cycle": reservoir_volumes,
        "initial_reservoir_volume_m3": initial_reservoir_volume_m3,
        "first_accessible_fraction_drop_cycle": first_fraction_drop,
        "first_reservoir_depletion_cycle": first_reservoir_depletion,
        "vonkolzenberg_by_cycle": sei_records,
    }


def _compute_q_over_f_series(
    points: Mapping[int, float],
    *,
    initial_f0: float | None,
    fractions: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute per-cycle unit accessible capacity Q(t)/f(t) for cycles 0..100."""
    fraction_by_cycle: dict[int, float] = {}
    if initial_f0 is not None and initial_f0 > 0.0:
        fraction_by_cycle[0] = float(initial_f0)
    for item in fractions:
        cyc = item.get("cycle")
        frac = _number(item.get("accessible_fraction"))
        if isinstance(cyc, int) and not isinstance(cyc, bool) and frac is not None and frac > 0.0:
            fraction_by_cycle[cyc] = float(frac)
    series: list[dict[str, Any]] = []
    for cyc in sorted(set(points) & set(fraction_by_cycle)):
        q_val = _number(points.get(cyc))
        f_val = fraction_by_cycle.get(cyc)
        if q_val is not None and f_val is not None and f_val > 0.0:
            series.append({
                "cycle": cyc,
                "discharge_capacity_ah": q_val,
                "accessible_fraction": f_val,
                "q_over_f_ah": q_val / f_val,
            })
    by_cyc = {item["cycle"]: item["q_over_f_ah"] for item in series}
    q_over_f_0 = by_cyc.get(0)
    q_over_f_100 = by_cyc.get(100)
    q_over_f_loss = (
        (q_over_f_0 - q_over_f_100) * 1000.0
        if q_over_f_0 is not None and q_over_f_100 is not None
        else None
    )
    return {
        "initial_accessible_fraction_f0": fraction_by_cycle.get(0),
        "final_accessible_fraction_f100": fraction_by_cycle.get(100),
        "q_over_f_0_ah": q_over_f_0,
        "q_over_f_100_ah": q_over_f_100,
        "q_over_f_loss_100_mAh": q_over_f_loss,
        "q_over_f_by_cycle": series,
    }


def _capacity_curve_metrics(points: Mapping[int, float]) -> dict[str, Any]:
    expected = list(range(101))
    finite = all(index in points and math.isfinite(float(points[index])) for index in expected)
    q = [float(points[index]) for index in expected] if finite else []
    l100 = (q[0] - q[100]) * 1000.0 if finite else None
    block_losses = [
        (q[25 * index] - q[25 * (index + 1)]) * 1000.0
        for index in range(4)
    ] if finite else []
    adjacent_block_changes = [
        block_losses[index + 1] - block_losses[index]
        for index in range(3)
    ] if finite else []
    second_differences = [
        {
            "cycle": index,
            "delta2_q_mAh": (q[index + 1] - 2.0 * q[index] + q[index - 1]) * 1000.0,
        }
        for index in range(1, 100)
    ] if finite else []
    curve_applies = bool(finite and l100 is not None and l100 >= 66.0)
    curve_pass = (
        bool(
            block_losses[3] - block_losses[0] >= max(2.0, 0.15 * block_losses[0])
            and all(value >= -0.1 for value in adjacent_block_changes)
        )
        if curve_applies
        else None
    )
    return {
        "finite_101_points": finite,
        "Q0_ah": q[0] if finite else _number(points.get(0)),
        "Q25_ah": q[25] if finite else _number(points.get(25)),
        "Q50_ah": q[50] if finite else _number(points.get(50)),
        "Q75_ah": q[75] if finite else _number(points.get(75)),
        "Q100_ah": q[100] if finite else _number(points.get(100)),
        "L100_mAh": l100,
        "block_losses_b1_to_b4_mAh": block_losses,
        "adjacent_block_changes_mAh": adjacent_block_changes,
        "b4_minus_b1_mAh": block_losses[3] - block_losses[0] if finite else None,
        "curve_screen_applies": curve_applies,
        "curve_screen_pass": curve_pass,
        "per_cycle_second_differences": second_differences,
    }


def _existing_b0_rows(results_path: Path) -> list[dict[str, Any]]:
    path = results_path / B0_CROSS_SUMMARY
    if not path.is_file():
        raise FileNotFoundError(f"A2 B0 M/D/H baseline summary is unavailable: {path}")
    summary = _load_json(path)
    rows = []
    for source in summary.get("groups", []):
        if not isinstance(source, Mapping):
            continue
        cell = int(source.get("cell_id", -1))
        anchor = "A" if cell == 9 else "B" if cell == 17 else None
        action = next((code for code, vector in ACTION_BY_CODE.items() if list(source.get("protocol_action", [])) == list(vector)), None)
        if anchor is None or action is None:
            continue
        rows.append({
            "candidate_id": f"B0_{anchor}_{action}_r0_existing_A2",
            "anchor": anchor,
            "action_code": action,
            "seven_d_log10": list(source.get("theta_log10", B0_LOG10)),
            "extra_external_reservoir_ul": 0.0,
            "model_option_overrides": {},
            "q0_ah": _number(source.get("q0_ah")),
            "q100_ah": _number(source.get("q100_ah")),
            "L100_mAh": _number(source.get("delta_q_sim_mah")),
            "d_mAh": _number(source.get("cycle0_branch_drift_q0_minus_qreload_mah")),
            "q_reload_ah": _number(source.get("q_reload_ah_soc_zero_anchor")),
            "source": "A2_existing_b0_cross_summary",
            "runner_status": source.get("runner_status"),
            "capacity_measurement_completed_points": source.get("capacity_measurement_completed_points"),
            "capacity_measurement_expected_points": source.get("capacity_measurement_expected_points"),
            "terminal_rpt_status": source.get("terminal_rpt_status"),
        })
    return rows


def _existing_c1b_r07_rows(results_path: Path) -> list[dict[str, Any]]:
    path = results_path / C1B_LEDGER_SUMMARY
    if not path.is_file():
        raise FileNotFoundError(f"C1-B r07 baseline summary is unavailable: {path}")
    summary = _load_json(path)
    rows = []
    for source in summary.get("rows", []):
        if not isinstance(source, Mapping):
            continue
        if source.get("row_label") != "r07_out_gamma0_m4p602":
            continue
        cell = int(source.get("cell_id", -1))
        anchor = "A" if cell == 9 else "B" if cell == 17 else None
        action = next(
            (
                code
                for code, vector in ACTION_BY_CODE.items()
                if list(source.get("action_first", [])) == list(vector)
            ),
            None,
        )
        if anchor is None or action is None:
            continue
        rows.append({
            "candidate_id": f"r07_{anchor}_{action}_lam1_existing_C1B",
            "anchor": anchor,
            "action_code": action,
            "seven_d_log10": list(source.get("theta_log10", ())),
            "extra_external_reservoir_ul": 0.0,
            "model_option_overrides": {},
            "metal_porosity_lambda": 1.0,
            "graphite_volume_stress_mode": None,
            "q0_ah": _number(source.get("q0_ah")),
            "q100_ah": _number(source.get("q100_ah")),
            "L100_mAh": _number(source.get("delta_q_sim_mah")),
            "d_mAh": _number(source.get("cycle0_branch_drift_q0_minus_qreload_mah")),
            "q_reload_ah": _number(source.get("q_reload_ah_soc_zero_anchor")),
            "source": "C1B_existing_r07_ledger_decomposition",
            "runner_status": source.get("runner_status"),
            "capacity_measurement_completed_points": source.get("capacity_measurement_completed_points"),
            "capacity_measurement_expected_points": source.get("capacity_measurement_expected_points"),
            "terminal_rpt_status": source.get("terminal_rpt_status"),
        })
    return rows


def _row_parameters_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    raw_option = row.get("model_option_overrides") or {}
    option = {
        k: tuple(v) if isinstance(v, list) else v
        for k, v in raw_option.items()
    }
    reservoir_ul = _strict_nonneg_real(
        row.get("extra_external_reservoir_ul", 0.0), name="extra_external_reservoir_ul"
    )
    metal_lambda = _strict_lambda(row.get("metal_porosity_lambda", 1.0))
    graphite_mode = row.get("graphite_volume_stress_mode")
    if isinstance(row.get("equation_diagnostic"), Mapping):
        nested_spec = _spec_for_task(row, allow_default_path=False)
        assert nested_spec is not None
        if (
            nested_spec.metal_porosity_lambda != metal_lambda
            or nested_spec.extra_external_reservoir_ul != reservoir_ul
            or dict(nested_spec.model_option_overrides) != option
            or nested_spec.graphite_volume_stress_mode != graphite_mode
        ):
            raise ValueError(
                "top-level row fields disagree with nested equation_diagnostic specification"
            )
    return (
        str(row.get("anchor")),
        tuple(float(value) for value in row.get("seven_d_log10", ())),
        tuple(sorted((str(k), str(v)) for k, v in option.items())),
        reservoir_ul,
        metal_lambda,
        str(graphite_mode or "linear"),
    )


def _group_rate_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        action = row.get("action_code")
        if action in ACTION_BY_CODE:
            grouped[_row_parameters_key(row)][str(action)] = row
    checks = []
    for key, actions in grouped.items():
        if set(actions) != {"M", "D", "H"}:
            continue
        losses = {action: _number(actions[action].get("L100_mAh")) for action in ("M", "D", "H")}
        missing_actions = [action for action, value in losses.items() if value is None]
        loss_m, loss_d, loss_h = (losses[action] for action in ("M", "D", "H"))
        l_h_minus_d = None if missing_actions else float(loss_h) - float(loss_d)
        l_d_minus_m = None if missing_actions else float(loss_d) - float(loss_m)
        checks.append({
            "group_id": json.dumps(key, separators=(",", ":"), default=str),
            "anchor": actions["M"].get("anchor"),
            "candidate_label": actions["M"].get("candidate_id"),
            "candidate_ids": {action: actions[action].get("candidate_id") for action in ("M", "D", "H")},
            "L100_mAh": losses,
            "L100_H_minus_D_mAh": l_h_minus_d,
            "L100_D_minus_M_mAh": l_d_minus_m,
            "missing_actions": missing_actions,
            "status": "complete" if not missing_actions else "incomplete_missing_capacity",
            "pass": bool(
                not missing_actions
                and l_h_minus_d > 1.0
                and l_d_minus_m > 1.0
            ),
        })
    return checks


def _metric_row(
    row: Mapping[str, Any], *, task_root: Path, results_path: Path
) -> dict[str, Any]:
    _require_dev_row_cell(row)
    validated_spec = _resolve_and_verify_row_spec(row, allow_default_path=False)
    if validated_spec is None:
        raise ValueError("formal equation diagnostic row requires an explicit EquationDiagnosticSpec")
    metal_lambda = validated_spec.metal_porosity_lambda
    reservoir_ul = validated_spec.extra_external_reservoir_ul
    task_dir = task_root / str(row["candidate_id"])
    candidate, continuation = _read_task_output(task_dir)
    run_dir = Path(candidate.get("run_dir", task_dir / "run"))
    measurements, points = _capacity_measurement_points(continuation, run_dir)
    curve = _capacity_curve_metrics(points)
    anchor = row["anchor_source"]
    q_reload = _number(continuation.get("anchor_discharge_capacity_ah"))
    q0 = _number(points.get(0))
    d_mAh = (q0 - q_reload) * 1000.0 if q0 is not None and q_reload is not None else None
    baseline_capacity = _number(continuation.get("baseline_0p1c_discharge_capacity_ah"))
    observed = float(anchor["qv_endpoint_capacity_ah"])
    start_error = (baseline_capacity - observed) * 1000.0 if baseline_capacity is not None else None
    terminal = continuation.get("terminal_nominal_rpt")
    terminal = terminal if isinstance(terminal, Mapping) else {}
    terminal_q = _number(terminal.get("discharge_capacity_ah"))
    rpt_tail_path = run_dir / f"rpt{int(row['start_rpt_cycle'])}_tail.json"
    rpt_tail = _load_json(rpt_tail_path) if rpt_tail_path.is_file() else {}
    reservoir_injection = rpt_tail.get("equation_diagnostic_reservoir_injection")
    reservoir_after = (
        reservoir_injection.get("after")
        if isinstance(reservoir_injection, Mapping)
        else None
    )
    initial_reservoir_volume = (
        _number(reservoir_after.get("reservoir_volume_m3"))
        if isinstance(reservoir_after, Mapping)
        else None
    )
    cycle_info = _cycle_diagnostics(
        continuation,
        run_dir,
        initial_reservoir_volume_m3=initial_reservoir_volume,
        stress_telemetry_expected=validated_spec.enable_stress_lam_telemetry,
    )
    rebind_report = rpt_tail.get("engine_candidate_handoff_rebind")
    initial_state_audit = (
        rebind_report.get("candidate_initial_state_audit")
        if isinstance(rebind_report, Mapping)
        else None
    )
    differential_transfer = (
        rebind_report.get("differential_field_transfer")
        if isinstance(rebind_report, Mapping)
        else None
    )
    differential_audit = (
        differential_transfer.get("post_consistency_audit")
        if isinstance(differential_transfer, Mapping)
        else None
    )
    migration_mesh_pass = _required_differential_meshes_verified(differential_audit)
    migration_applicable = bool(
        validated_spec.model_option_overrides
        or metal_lambda != 1.0
        or validated_spec.graphite_volume_stress_mode == "ai2020"
    )
    migration_pass = None
    if migration_applicable:
        solid_deltas = (
            initial_state_audit.get("solid_lithium_delta_mol")
            if isinstance(initial_state_audit, Mapping)
            else None
        )
        pore_delta = (
            _number(initial_state_audit.get("option_migration_pore_delta_m3"))
            if isinstance(initial_state_audit, Mapping)
            else None
        )
        li_delta = (
            _number(initial_state_audit.get("electrolyte_lithium_delta_mol"))
            if isinstance(initial_state_audit, Mapping)
            else None
        )
        migration_pass = bool(
            isinstance(initial_state_audit, Mapping)
            and isinstance(rebind_report, Mapping)
            and rebind_report.get("status") == "completed"
            and migration_mesh_pass
            and pore_delta is not None
            and abs(pore_delta) <= VOLUME_TOLERANCE_M3
            and li_delta is not None
            and abs(li_delta) <= AMOUNT_TOLERANCE_MOL
            and isinstance(solid_deltas, Mapping)
            and len(solid_deltas) == 6
            and all(
                _number(value) is not None
                and abs(float(value)) <= AMOUNT_TOLERANCE_MOL
                for value in solid_deltas.values()
            )
            and initial_state_audit.get("dry_pore_volume_preserved") is True
            and initial_state_audit.get("dry_solid_inventory_preserved") is True
            and initial_state_audit.get("mechanical_lam_increment_mol_before")
            == initial_state_audit.get("mechanical_lam_increment_mol_after")
            and all(
                _number(initial_state_audit.get(name)) is not None
                for name in (
                    "external_jelly_roll_lithium_mol_preserved",
                    "external_jelly_roll_ec_mol_preserved",
                    "external_reservoir_lithium_mol_preserved",
                    "external_reservoir_ec_mol_preserved",
                )
            )
        )
    injection_applicable = reservoir_ul > 0.0
    injection_pass = None
    if injection_applicable:
        expected_volume = reservoir_ul * 1e-9
        expected_li = expected_volume * 1000.0
        expected_ec = expected_volume * 4541.0
        before = reservoir_injection.get("before") if isinstance(reservoir_injection, Mapping) else None
        after = reservoir_injection.get("after") if isinstance(reservoir_injection, Mapping) else None
        try:
            injection_pass = bool(
                isinstance(before, Mapping)
                and isinstance(after, Mapping)
                and abs(float(reservoir_injection["added_volume_m3"]) - expected_volume) <= 1e-20
                and abs(float(reservoir_injection["added_lithium_mol"]) - expected_li) <= 1e-16
                and abs(float(reservoir_injection["added_ec_mol"]) - expected_ec) <= 1e-16
                and abs(float(after["reservoir_volume_m3"]) - float(before["reservoir_volume_m3"]) - expected_volume) <= 1e-20
                and abs(float(after["reservoir_lithium_mol"]) - float(before["reservoir_lithium_mol"]) - expected_li) <= 1e-16
                and abs(float(after["reservoir_ec_mol"]) - float(before["reservoir_ec_mol"]) - expected_ec) <= 1e-16
            )
        except (KeyError, TypeError, ValueError):
            injection_pass = False
    second_by_cycle = {
        int(item["cycle"]): float(item["delta2_q_mAh"])
        for item in curve["per_cycle_second_differences"]
    }
    f_drop_cycle = cycle_info["first_accessible_fraction_drop_cycle"]
    kink_curvature = None
    if f_drop_cycle is not None:
        before_cycle = int(f_drop_cycle) - 1
        after_cycle = int(f_drop_cycle)
        kink_curvature = {
            "first_fraction_drop_cycle": int(f_drop_cycle),
            "before_cycle": before_cycle,
            "before_delta2_q_mAh": second_by_cycle.get(before_cycle),
            "after_cycle": after_cycle,
            "after_delta2_q_mAh": second_by_cycle.get(after_cycle),
        }
    complete_terminal = terminal.get("full_rpt_protocol_complete") is True and terminal.get("status") == "completed"
    independent_measurements = len(measurements) == 101 and all(
        record.get("independent_engine_fork") is True
        and record.get("status") == "completed"
        for record in measurements
    )
    strict_monotonic = bool(
        len(points) == 101
        and independent_measurements
        and all(index in points for index in range(101))
        and all(points[index + 1] - points[index] < 0.0 for index in range(100))
        and continuation.get("completed_cycles") == 100
        and complete_terminal
    )
    max_step = max(
        (float(points[index + 1] - points[index]) * 1000.0 for index in range(100) if index in points and index + 1 in points),
        default=None,
    )
    upward_steps = [
        float(points[index + 1] - points[index]) * 1000.0
        for index in range(100)
        if index in points and index + 1 in points and points[index + 1] - points[index] > 0.0
    ]
    drift_gate = bool(
        d_mAh is not None
        and start_error is not None
        and abs(start_error) < 5.0
    )
    q_over_f = _compute_q_over_f_series(
        points,
        initial_f0=cycle_info.get("initial_accessible_fraction_f0"),
        fractions=cycle_info.get("accessible_fraction_by_cycle", []),
    )
    row_result = {
        "candidate_id": row["candidate_id"],
        "track": row.get("track"),
        "anchor": row["anchor"],
        "source_protocol": row.get("source_protocol"),
        "native_protocol_history": anchor.get("native_protocol_history"),
        "source_member": anchor.get("source_member"),
        "cell_id": row["cell_id"],
        "start_rpt_cycle": row["start_rpt_cycle"],
        "action_code": row["action_code"],
        "action": row["action"],
        "seven_d_log10": row["seven_d_log10"],
        "beta_n_log10": float(row["seven_d_log10"][5]),
        "outside_registered_7d_prior_diagnostic": bool(
            row.get("allow_outside_registered_7d_prior", False)
        ),
        "outside_registered_li2025_prior": candidate.get("outside_registered_li2025_prior"),
        "extra_external_reservoir_ul": reservoir_ul,
        "model_option_overrides": row["model_option_overrides"],
        "parameter_overrides": row["parameter_overrides"],
        "metal_porosity_lambda": metal_lambda,
        "graphite_volume_stress_mode": row.get("graphite_volume_stress_mode"),
        "subgroup": row.get("subgroup"),
        "theta_label": row.get("theta_label"),
        "lam_mode": row.get("lam_mode"),
        "anode_chemistry": row.get("anode_chemistry"),
        "source_inputs_path": anchor["source_inputs_path"],
        "source_start_QV_endpoint_capacity_mAh": observed * 1000.0,
        "baseline_0p1c_discharge_capacity_ah": baseline_capacity,
        "strict_start_capacity_error_mAh": start_error,
        "anchor_discharge_capacity_ah": q_reload,
        "Q0_ah": q0,
        "Q100_independent_fork_ah": curve["Q100_ah"],
        "Q100_terminal_RPT_ah": terminal_q,
        "Q100_terminal_RPT_minus_fork_mAh": (
            None if terminal_q is None or curve["Q100_ah"] is None
            else (terminal_q - curve["Q100_ah"]) * 1000.0
        ),
        "L100_mAh": curve["L100_mAh"],
        "observed_interval_capacity_loss_mAh": anchor["observed_interval_capacity_loss_mAh"],
        "L100_minus_observed_interval_loss_mAh": (
            None if curve["L100_mAh"] is None
            else curve["L100_mAh"] - float(anchor["observed_interval_capacity_loss_mAh"])
        ),
        "first_reservoir_depletion_cycle": cycle_info["first_reservoir_depletion_cycle"],
        "first_accessible_fraction_drop_cycle": cycle_info["first_accessible_fraction_drop_cycle"],
        "initial_accessible_fraction_f0": q_over_f["initial_accessible_fraction_f0"],
        "final_accessible_fraction_f100": q_over_f["final_accessible_fraction_f100"],
        "q_over_f_0_ah": q_over_f["q_over_f_0_ah"],
        "q_over_f_100_ah": q_over_f["q_over_f_100_ah"],
        "q_over_f_loss_100_mAh": q_over_f["q_over_f_loss_100_mAh"],
        "q_over_f_by_cycle": q_over_f["q_over_f_by_cycle"],
        "capacity_points": measurements,
        "capacity_point_count": len(points),
        "independent_fork_measurement_count": sum(
            record.get("independent_engine_fork") is True for record in measurements
        ),
        "capacity_measurement_status": continuation.get("capacity_measurement_status"),
        "completed_cycles": continuation.get("completed_cycles"),
        "terminal_rpt_status": terminal.get("status"),
        "full_terminal_RPT_complete": complete_terminal,
        "max_step_delta_mAh": max_step,
        "max_upjump_mAh": max(upward_steps) if upward_steps else 0.0 if len(points) == 101 else None,
        "upward_step_count": len(upward_steps),
        "strictly_monotone_101_points": strict_monotonic,
        "block_losses_b1_to_b4_mAh": curve["block_losses_b1_to_b4_mAh"],
        "b4_minus_b1_mAh": curve["b4_minus_b1_mAh"],
        "adjacent_block_changes_mAh": curve["adjacent_block_changes_mAh"],
        "curve_screen_applies": curve["curve_screen_applies"],
        "curve_screen_pass": curve["curve_screen_pass"],
        "per_cycle_second_differences": curve["per_cycle_second_differences"],
        "branch_drift_d_mAh": d_mAh,
        "candidate_status": candidate.get("status"),
        "runner_status": candidate.get("runner_status"),
        "ledger": {
            key: cycle_info[key]
            for key in (
                "lithium_balance_max_abs_mol",
                "ec_mixing_balance_max_abs_mol",
                "volume_balance_max_abs_m3",
                "solid_displacement_pore_residual_max_abs_m3",
                "full_metal_solid_volume_change_total_m3",
                "non_transport_accommodated_metal_volume_change_total_m3",
                "lithium_balance_residual_count",
                "ec_mixing_balance_residual_count",
                "volume_balance_residual_count",
                "ledger_tolerance_pass",
            )
        },
        "cycle_diagnostics": cycle_info,
        "initial_candidate_handoff_rebind": rpt_tail.get("engine_candidate_handoff_rebind"),
        "initial_candidate_state_audit": (
            initial_state_audit
        ),
        "initial_conservation_checks": {
            "cross_option_migration_applicable": migration_applicable,
            "cross_option_migration_pass": migration_pass,
            "cross_option_mesh_pass": migration_mesh_pass if migration_applicable else None,
            "reservoir_injection_applicable": injection_applicable,
            "reservoir_injection_pass": injection_pass,
        },
        "initial_external_reservoir_injection": reservoir_injection,
        "equation_diagnostic": rpt_tail.get("equation_diagnostic"),
        "dryout_kink_curvature": kink_curvature,
        "reservoir_never_depleted_100c": (
            None
            if reservoir_ul <= 0.0
            else bool(
                continuation.get("completed_cycles") == 100
                and cycle_info["first_reservoir_depletion_cycle"] is None
                and cycle_info["reservoir_remaining_by_cycle"]
                and cycle_info["reservoir_remaining_by_cycle"][-1]["remaining_volume_m3"] > 1e-18
            )
        ),
        "run_dir": str(run_dir),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    row_result["gate_results"] = {
        "rate_order": {"applicable": False, "pass": None, "group_id": None},
        "acceleration_curve": {
            "applicable": curve["L100_mAh"] is None or bool(curve["curve_screen_applies"]),
            "screened_in_at_L100_ge_66mAh": curve["curve_screen_applies"],
            "pass": (
                False
                if curve["L100_mAh"] is None
                else curve["curve_screen_pass"]
            ),
            "status": (
                "missing_capacity_points"
                if curve["L100_mAh"] is None
                else "screened_in"
                if curve["curve_screen_applies"]
                else "screened_out_below_66mAh"
            ),
        },
        "strict_101_point_monotonicity": {
            "applicable": True,
            "pass": strict_monotonic,
            "finite_point_count": len(points),
            "independent_fork_measurement_count": row_result["independent_fork_measurement_count"],
            "complete_terminal_RPT": complete_terminal,
        },
        "start_drift_and_conservation": {
            "applicable": True,
            "pass": bool(
                drift_gate
                and cycle_info["ledger_tolerance_pass"]
                and migration_pass is not False
                and injection_pass is not False
            ),
            "d_mAh": d_mAh,
            "d_B0_mAh": None,
            "d_within_B0_plus_2mAh": None,
            "same_candidate_MDH_range_mAh": None,
            "strict_start_error_pass": bool(start_error is not None and abs(start_error) < 5.0),
            "ledger_tolerance_pass": cycle_info["ledger_tolerance_pass"],
            "cross_option_migration_pass": migration_pass,
            "cross_option_mesh_pass": migration_mesh_pass if migration_applicable else None,
            "reservoir_injection_pass": injection_pass,
        },
    }
    return row_result


def _assign_gate_groups(
    candidate_rows: list[dict[str, Any]],
    *,
    reference_rows: list[dict[str, Any]],
    track: str,
    results_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparisons: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = list(candidate_rows)
    all_rows.extend(reference_rows)
    if track == "e1_intermediate_lam":
        # The unmatched C/H B0 control is an E1 task and is included above.
        pass
    rate_checks = _group_rate_order(all_rows)
    for check in rate_checks:
        for candidate in candidate_rows:
            if candidate["candidate_id"] in check["candidate_ids"].values():
                candidate["gate_results"]["rate_order"] = {
                    "applicable": True,
                    "pass": check["pass"],
                    "group_id": check["group_id"],
                    "L100_H_minus_D_mAh": check["L100_H_minus_D_mAh"],
                    "L100_D_minus_M_mAh": check["L100_D_minus_M_mAh"],
                }
        comparisons.append(check)

    # Branch drift is compared with the exact same anchor/action B0 unless the
    # third anchor must use the paired E1 C/H B0 run.
    d_b0: dict[tuple[str, str], float] = {}
    for ref in reference_rows:
        if (
            ref.get("anchor")
            and ref.get("action_code")
            and ref.get("d_mAh") is not None
            and ref.get("seven_d_log10") == list(B0_LOG10)
            and _strict_lambda(ref.get("metal_porosity_lambda", 1.0)) == 1.0
            and not (ref.get("model_option_overrides") or {})
        ):
            d_b0[(str(ref["anchor"]), str(ref["action_code"]))] = float(ref["d_mAh"])
    if track in {"e2_plating_porosity_graphite_lam", "e3_mixed_sei_reservoir"}:
        e1_summary_path = _track_root(results_path, "e1_intermediate_lam") / "e1_summary.json"
        if e1_summary_path.is_file():
            e1_summary = _load_json(e1_summary_path)
            for ref in e1_summary.get("candidate_rows", []):
                if ref.get("anchor") == "C" and ref.get("action_code") == "H" and ref.get("seven_d_log10") == list(B0_LOG10):
                    value = _number(ref.get("branch_drift_d_mAh"))
                    if value is not None:
                        d_b0[("C", "H")] = value
    elif track == "e1_intermediate_lam":
        for candidate in candidate_rows:
            if candidate.get("anchor") == "C" and candidate.get("action_code") == "H" and candidate.get("seven_d_log10") == list(B0_LOG10):
                value = _number(candidate.get("branch_drift_d_mAh"))
                if value is not None:
                    d_b0[("C", "H")] = value
    for candidate in candidate_rows:
        key = (str(candidate.get("anchor")), str(candidate.get("action_code")))
        baseline = d_b0.get(key)
        drift = _number(candidate.get("branch_drift_d_mAh"))
        pass_value = None if baseline is None or drift is None else abs(drift) <= abs(baseline) + 2.0
        candidate["gate_results"]["start_drift_and_conservation"].update({
            "d_B0_mAh": baseline,
            "d_within_B0_plus_2mAh": pass_value,
        })
        current_pass = candidate["gate_results"]["start_drift_and_conservation"].get("pass")
        candidate["gate_results"]["start_drift_and_conservation"]["pass"] = bool(
            current_pass and pass_value is True
        )

    drift_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidate_rows:
        drift_groups[_row_parameters_key(candidate)].append(candidate)
    for group_key, values in drift_groups.items():
        actions = {item.get("action_code") for item in values}
        if actions != {"M", "D", "H"}:
            continue
        drift_by_action = {
            str(item["action_code"]): _number(item.get("branch_drift_d_mAh"))
            for item in values
        }
        missing_actions = [action for action, value in drift_by_action.items() if value is None]
        drift_values = [value for value in drift_by_action.values() if value is not None]
        spread = max(drift_values) - min(drift_values) if not missing_actions else None
        group_id = json.dumps(group_key, separators=(",", ":"), default=str)
        group_pass = bool(not missing_actions and spread is not None and spread <= 0.5)
        comparisons.append({
            "group_id": group_id,
            "kind": "same_candidate_MDH_drift_range",
            "d_mAh_by_action": drift_by_action,
            "missing_actions": missing_actions,
            "range_mAh": spread,
            "status": "complete" if not missing_actions else "incomplete_missing_branch_drift",
            "pass": group_pass,
        })
        for item in values:
            item["gate_results"]["start_drift_and_conservation"]["same_candidate_MDH_range_mAh"] = spread
            current = item["gate_results"]["start_drift_and_conservation"].get("pass")
            item["gate_results"]["start_drift_and_conservation"]["pass"] = bool(current and group_pass)
    return candidate_rows, comparisons


def _e1_reservoir_difference_in_differences(
    candidate_rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_vector: dict[tuple[float, ...], dict[float, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in [*candidate_rows, *reference_rows]:
        if row.get("anchor") != "B" or (row.get("model_option_overrides") or {}):
            continue
        vector = tuple(float(value) for value in row.get("seven_d_log10", ()))
        reservoir = _strict_nonneg_real(
            row.get("extra_external_reservoir_ul", 0.0),
            name="extra_external_reservoir_ul",
        )
        action = str(row.get("action_code"))
        if action in ACTION_BY_CODE and reservoir in (0.0, 150.0):
            by_vector[vector][reservoir][action] = row
    output = []
    for vector, by_reservoir in by_vector.items():
        zero = by_reservoir.get(0.0, {})
        added = by_reservoir.get(150.0, {})
        if set(zero) != {"M", "D", "H"} or set(added) != {"M", "D", "H"}:
            continue
        effects = {
            action: (
                float(added[action]["L100_mAh"]) - float(zero[action]["L100_mAh"])
                if added[action].get("L100_mAh") is not None
                and zero[action].get("L100_mAh") is not None
                else None
            )
            for action in ("M", "D", "H")
        }
        complete_effects = all(value is not None for value in effects.values())
        not_depleted_rows = [
            added[action].get("reservoir_never_depleted_100c") is True
            for action in ("M", "D", "H")
        ]
        output.append({
            "anchor": "B",
            "seven_d_log10": list(vector),
            "L100_150uL_minus_0uL_mAh_by_action": effects,
            "difference_in_differences_D_minus_M_mAh": (
                None if not complete_effects else float(effects["D"]) - float(effects["M"])
            ),
            "difference_in_differences_H_minus_M_mAh": (
                None if not complete_effects else float(effects["H"]) - float(effects["M"])
            ),
            "status": "complete" if complete_effects else "incomplete_missing_capacity",
            "reservoir_never_depleted_in_all_three_actions": all(not_depleted_rows),
            "reservoir_depletion_by_action": {
                action: added[action].get("cycle_diagnostics", {}).get("first_reservoir_depletion_cycle")
                for action in ("M", "D", "H")
            },
        })
    return output


def _load_direction_a_e2_baseline_rows(results_path: Path) -> list[dict[str, Any]]:
    """Load the 3 existing E2 Anchor-B asymmetric_stress (beta_n=-6.56, r0) rows without re-running."""
    from mscc_simulation.graphite_mechanics_diagnostic import DIRECTION_A_REUSED_E2_BASELINE_IDS

    e2_path = results_path / E2_SUMMARY_RELATIVE
    if not e2_path.is_file():
        raise FileNotFoundError(f"Direction A requires existing E2 baseline summary: {e2_path}")
    e2_summary = _load_json(e2_path)
    by_id = {
        str(row.get("candidate_id")): row
        for row in e2_summary.get("candidate_rows", [])
        if isinstance(row, Mapping)
    }
    baseline_rows: list[dict[str, Any]] = []
    for action_code in ("M", "D", "H"):
        cid = DIRECTION_A_REUSED_E2_BASELINE_IDS[action_code]
        source = by_id.get(cid)
        if source is None:
            raise ValueError(f"E2 baseline candidate {cid!r} missing from {e2_path}")
        if (
            source.get("candidate_status") != "completed"
            or source.get("completed_cycles") != 100
            or source.get("capacity_point_count") != 101
            or source.get("full_terminal_RPT_complete") is not True
        ):
            raise ValueError(f"E2 baseline candidate {cid!r} is incomplete")
        cd = source.get("cycle_diagnostics") if isinstance(source.get("cycle_diagnostics"), Mapping) else {}
        initial_f0 = _number(cd.get("initial_accessible_fraction_f0"))
        if initial_f0 is None and source.get("run_dir"):
            run_dir = Path(str(source["run_dir"]))
            summary_file = run_dir / "adjacent_rpt_mscc_summary.json"
            if summary_file.is_file():
                runner_doc = _load_json(summary_file)
                cycles_list = (runner_doc.get("continuation") or {}).get("cycles") or []
                if cycles_list and isinstance(cycles_list[0], Mapping):
                    c1_path = run_dir / str(cycles_list[0].get("result_path", ""))
                    if c1_path.is_file():
                        c1_doc = _load_json(c1_path)
                        traj = (c1_doc.get("result") or {}).get("trajectory") or []
                        if traj and isinstance(traj[-1], Mapping):
                            diag = ((traj[-1].get("boundary_update") or {}).get("diagnostics")) or {}
                            initial_f0 = _number(diag.get("old_accessible_fraction"))
        points = {
            int(item["cycle"]): float(item["discharge_capacity_ah"])
            for item in source.get("capacity_points", [])
            if isinstance(item, Mapping)
            and isinstance(item.get("cycle"), int)
            and not isinstance(item.get("cycle"), bool)
            and _number(item.get("discharge_capacity_ah")) is not None
        }
        q_over_f = _compute_q_over_f_series(
            points,
            initial_f0=initial_f0,
            fractions=list(cd.get("accessible_fraction_by_cycle", [])),
        )
        enriched = {
            **dict(source),
            "beta_n_log10": -6.56,
            "reused_from_e2": True,
            "reused_e2_summary_path": str(e2_path),
            "first_reservoir_depletion_cycle": cd.get("first_reservoir_depletion_cycle"),
            "first_accessible_fraction_drop_cycle": cd.get("first_accessible_fraction_drop_cycle"),
            "initial_accessible_fraction_f0": q_over_f["initial_accessible_fraction_f0"],
            "final_accessible_fraction_f100": q_over_f["final_accessible_fraction_f100"],
            "q_over_f_0_ah": q_over_f["q_over_f_0_ah"],
            "q_over_f_100_ah": q_over_f["q_over_f_100_ah"],
            "q_over_f_loss_100_mAh": q_over_f["q_over_f_loss_100_mAh"],
            "q_over_f_by_cycle": q_over_f["q_over_f_by_cycle"],
        }
        baseline_rows.append(enriched)
    return baseline_rows


def _direction_a_grid_analysis(
    candidate_rows: list[dict[str, Any]],
    e2_baseline_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Direction A 36-item grid rate order, dual-gate hits, and reservoir H-D interaction."""
    from mscc_simulation.graphite_mechanics_diagnostic import (
        DIRECTION_A_BETA_N_GRID,
        DIRECTION_A_RESERVOIR_UL_GRID,
    )

    all_grid_rows = [*e2_baseline_rows, *candidate_rows]
    expected_keys = {
        (round(float(bn), 6), round(float(res), 6), act)
        for bn in DIRECTION_A_BETA_N_GRID
        for res in DIRECTION_A_RESERVOIR_UL_GRID
        for act in ("M", "D", "H")
    }
    grid_by_key: dict[tuple[float, float, str], dict[str, Any]] = {}
    for row in all_grid_rows:
        beta_n = round(float(row["seven_d_log10"][5]), 6)
        reservoir_ul = round(float(row.get("extra_external_reservoir_ul", 0.0)), 6)
        action = str(row["action_code"])
        key = (beta_n, reservoir_ul, action)
        if key in grid_by_key:
            raise ValueError(f"duplicate Direction A grid coordinate {key}")
        grid_by_key[key] = row
    if set(grid_by_key) != expected_keys:
        missing_keys = sorted(expected_keys - set(grid_by_key))
        extra_keys = sorted(set(grid_by_key) - expected_keys)
        raise ValueError(
            f"Direction A grid coordinates mismatch expected 36-item grid: "
            f"missing={missing_keys}, extra={extra_keys}"
        )

    triplets: list[dict[str, Any]] = []
    dual_gate_hits_33_new = 0
    dual_gate_hits_36_grid = 0
    strict_rate_order_triplets = 0
    rate_order_1mah_triplets = 0
    l100_window_and_convex_rows_33 = 0
    l100_window_and_convex_rows_36 = 0
    triplet_lookup: dict[tuple[float, float], dict[str, Any]] = {}

    for beta_n in DIRECTION_A_BETA_N_GRID:
        bn_key = round(float(beta_n), 6)
        for reservoir_ul in DIRECTION_A_RESERVOIR_UL_GRID:
            res_key = round(float(reservoir_ul), 6)
            actions = {
                action: grid_by_key.get((bn_key, res_key, action))
                for action in ("M", "D", "H")
            }
            losses = {
                action: _number(actions[action].get("L100_mAh")) if actions[action] is not None else None
                for action in ("M", "D", "H")
            }
            complete_mdh = all(losses[action] is not None for action in ("M", "D", "H"))
            triplet_monotone_ok = all(
                actions[action] is not None
                and actions[action].get("candidate_status") == "completed"
                and actions[action].get("strictly_monotone_101_points") is True
                for action in ("M", "D", "H")
            )
            d_minus_m = (
                float(losses["D"]) - float(losses["M"]) if complete_mdh else None
            )
            h_minus_d = (
                float(losses["H"]) - float(losses["D"]) if complete_mdh else None
            )
            strict_order = bool(complete_mdh and h_minus_d > 0.0 and d_minus_m > 0.0)
            margin_1mah = bool(complete_mdh and h_minus_d > 1.0 and d_minus_m > 1.0)
            if strict_order:
                strict_rate_order_triplets += 1
            if margin_1mah:
                rate_order_1mah_triplets += 1

            per_action_summary: dict[str, Any] = {}
            dual_gate_actions: list[str] = []
            for action in ("M", "D", "H"):
                row = actions[action]
                l100 = losses[action]
                row_monotone_ok = bool(
                    row is not None
                    and row.get("candidate_status") == "completed"
                    and row.get("strictly_monotone_101_points") is True
                )
                in_l100_window = bool(l100 is not None and 95.0 <= l100 <= 107.0)
                convex_pass = bool(row is not None and row.get("curve_screen_pass") is True)
                window_and_convex = bool(in_l100_window and convex_pass)
                dual_pass = bool(
                    strict_order
                    and triplet_monotone_ok
                    and row_monotone_ok
                    and window_and_convex
                )
                is_reused = bool(row is not None and row.get("reused_from_e2") is True)
                if window_and_convex:
                    l100_window_and_convex_rows_36 += 1
                    if not is_reused:
                        l100_window_and_convex_rows_33 += 1
                if dual_pass:
                    dual_gate_actions.append(action)
                    dual_gate_hits_36_grid += 1
                    if not is_reused:
                        dual_gate_hits_33_new += 1
                per_action_summary[action] = {
                    "candidate_id": row.get("candidate_id") if row else None,
                    "reused_from_e2": is_reused,
                    "candidate_status": row.get("candidate_status") if row else None,
                    "strictly_monotone_101_points": (
                        row.get("strictly_monotone_101_points") if row else None
                    ),
                    "L100_mAh": l100,
                    "in_95_107_mAh_window": in_l100_window,
                    "block_losses_b1_to_b4_mAh": row.get("block_losses_b1_to_b4_mAh") if row else None,
                    "b4_minus_b1_mAh": row.get("b4_minus_b1_mAh") if row else None,
                    "adjacent_block_changes_mAh": row.get("adjacent_block_changes_mAh") if row else None,
                    "curve_screen_pass": row.get("curve_screen_pass") if row else None,
                    "first_reservoir_depletion_cycle": (
                        row.get("first_reservoir_depletion_cycle") if row else None
                    ),
                    "first_accessible_fraction_drop_cycle": (
                        row.get("first_accessible_fraction_drop_cycle") if row else None
                    ),
                    "initial_accessible_fraction_f0": (
                        row.get("initial_accessible_fraction_f0") if row else None
                    ),
                    "final_accessible_fraction_f100": (
                        row.get("final_accessible_fraction_f100") if row else None
                    ),
                    "q_over_f_0_ah": row.get("q_over_f_0_ah") if row else None,
                    "q_over_f_100_ah": row.get("q_over_f_100_ah") if row else None,
                    "q_over_f_loss_100_mAh": row.get("q_over_f_loss_100_mAh") if row else None,
                    "ledger_tolerance_pass": (
                        (row.get("ledger") or {}).get("ledger_tolerance_pass") if row else None
                    ),
                    "dual_gate_pass": dual_pass,
                }
            triplet_entry = {
                "beta_n_log10": float(beta_n),
                "extra_external_reservoir_ul": float(reservoir_ul),
                "includes_reused_e2_baseline": bool(
                    math.isclose(beta_n, -6.56, rel_tol=0.0, abs_tol=1e-12) and reservoir_ul == 0.0
                ),
                "complete_mdh": complete_mdh,
                "L100_mAh_by_action": losses,
                "D_minus_M_mAh": d_minus_m,
                "H_minus_D_mAh": h_minus_d,
                "strict_H_gt_D_gt_M": strict_order,
                "rate_order_1mAh_margin": margin_1mah,
                "dual_gate_hit_actions": dual_gate_actions,
                "dual_gate_hit_count": len(dual_gate_actions),
                "actions": per_action_summary,
            }
            triplets.append(triplet_entry)
            triplet_lookup[(bn_key, res_key)] = triplet_entry

    interaction_by_beta: list[dict[str, Any]] = []
    all_h_minus_d_deltas: list[float] = []
    for beta_n in DIRECTION_A_BETA_N_GRID:
        bn_key = round(float(beta_n), 6)
        r0 = triplet_lookup[(bn_key, 0.0)]
        r25 = triplet_lookup[(bn_key, 25.0)]
        r50 = triplet_lookup[(bn_key, 50.0)]
        h_d_0 = r0["H_minus_D_mAh"]
        h_d_25 = r25["H_minus_D_mAh"]
        h_d_50 = r50["H_minus_D_mAh"]
        d_m_0 = r0["D_minus_M_mAh"]
        d_m_25 = r25["D_minus_M_mAh"]
        d_m_50 = r50["D_minus_M_mAh"]
        delta_25 = None if h_d_0 is None or h_d_25 is None else float(h_d_25) - float(h_d_0)
        delta_50 = None if h_d_0 is None or h_d_50 is None else float(h_d_50) - float(h_d_0)
        for val in (delta_25, delta_50):
            if val is not None:
                all_h_minus_d_deltas.append(val)
        interaction_by_beta.append({
            "beta_n_log10": float(beta_n),
            "H_minus_D_r0_mAh": h_d_0,
            "H_minus_D_r25_mAh": h_d_25,
            "H_minus_D_r50_mAh": h_d_50,
            "delta_H_minus_D_r25_minus_r0_mAh": delta_25,
            "delta_H_minus_D_r50_minus_r0_mAh": delta_50,
            "D_minus_M_r0_mAh": d_m_0,
            "D_minus_M_r25_mAh": d_m_25,
            "D_minus_M_r50_mAh": d_m_50,
            "delta_D_minus_M_r25_minus_r0_mAh": (
                None if d_m_0 is None or d_m_25 is None else float(d_m_25) - float(d_m_0)
            ),
            "delta_D_minus_M_r50_minus_r0_mAh": (
                None if d_m_0 is None or d_m_50 is None else float(d_m_50) - float(d_m_0)
            ),
        })

    if len(all_h_minus_d_deltas) < 8:
        interaction_sign = "incomplete"
    elif all(val > 0.0 for val in all_h_minus_d_deltas):
        interaction_sign = "positive_increases_H_minus_D"
    elif all(val < 0.0 for val in all_h_minus_d_deltas):
        interaction_sign = "negative_decreases_H_minus_D"
    else:
        interaction_sign = "mixed"

    all_new_h_minus_d_negative = bool(
        all(
            triplet["H_minus_D_mAh"] is not None and triplet["H_minus_D_mAh"] < 0.0
            for triplet in triplets
            if not triplet["includes_reused_e2_baseline"]
        )
    )
    return {
        "full_grid_denominator": 36,
        "new_task_denominator": 33,
        "reused_e2_baseline_count": 3,
        "triplet_count": len(triplets),
        "strict_H_gt_D_gt_M_triplets": strict_rate_order_triplets,
        "rate_order_1mAh_margin_triplets": rate_order_1mah_triplets,
        "l100_95_107_and_convex_rows_in_33_new": l100_window_and_convex_rows_33,
        "l100_95_107_and_convex_rows_in_36_grid": l100_window_and_convex_rows_36,
        "dual_gate_hits_in_33_new": dual_gate_hits_33_new,
        "dual_gate_hits_in_36_grid": dual_gate_hits_36_grid,
        "all_33_new_have_H_minus_D_lt_0_and_outside_95_107_convex": bool(
            all_new_h_minus_d_negative and l100_window_and_convex_rows_33 == 0
        ),
        "reservoir_interaction_on_H_minus_D": {
            "sign_summary": interaction_sign,
            "by_beta_n": interaction_by_beta,
        },
        "triplets": triplets,
    }


def aggregate_track(args: argparse.Namespace) -> dict[str, Any]:
    results_path = _results_root(args.results_dir)
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else _track_root(results_path, args.track) / "experiment_manifest.json"
    manifest = _load_json(manifest_path)
    expected_count = EXPECTED_CANDIDATE_COUNTS[args.track]
    if str(manifest.get("track")) != args.track or manifest.get("candidate_count") != expected_count:
        raise ValueError(f"aggregate manifest does not match the frozen {expected_count}-candidate track")
    task_root = _track_root(results_path, args.track) / "tasks"
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f"aggregate requires exactly {expected_count} manifest rows")
    candidate_rows = [
        _metric_row(row, task_root=task_root, results_path=results_path)
        for row in rows
    ]
    reference_rows = _existing_b0_rows(results_path)
    e2_baseline_rows: list[dict[str, Any]] = []
    if args.track == "e2_plating_porosity_graphite_lam":
        reference_rows.extend(_existing_c1b_r07_rows(results_path))
    elif args.track == "direction_a_asym_stress_reservoir":
        e2_baseline_rows = _load_direction_a_e2_baseline_rows(results_path)
        reference_rows.extend(e2_baseline_rows)
    candidate_rows, comparisons = _assign_gate_groups(
        candidate_rows,
        reference_rows=reference_rows,
        track=args.track,
        results_path=results_path,
    )
    missing_or_failed = [
        row for row in candidate_rows
        if row.get("candidate_status") != "completed"
        or row.get("completed_cycles") != 100
        or row.get("capacity_point_count") != 101
        or row.get("full_terminal_RPT_complete") is not True
    ]
    reference_rate_checks = [
        item for item in _group_rate_order(reference_rows)
    ]
    gate_summaries = {}
    for key in (
        "rate_order",
        "acceleration_curve",
        "strict_101_point_monotonicity",
        "start_drift_and_conservation",
    ):
        applicable = [row["gate_results"][key] for row in candidate_rows if row["gate_results"][key].get("applicable")]
        gate_summaries[key] = {
            "applicable_rows": len(applicable),
            "passing_rows": sum(bool(item.get("pass")) for item in applicable),
            "all_applicable_pass": bool(applicable) and all(bool(item.get("pass")) for item in applicable),
        }
    vk_stability = []
    if args.track == "e3_mixed_sei_reservoir":
        for candidate in candidate_rows:
            if (candidate.get("model_option_overrides") or {}).get("SEI") != "VonKolzenberg2020":
                continue
            records = candidate.get("cycle_diagnostics", {}).get("vonkolzenberg_by_cycle", [])
            failures = [
                {
                    "cycle": item.get("cycle"),
                    "status": item.get("status"),
                    "failure_reasons": item.get("failure_reasons", []),
                    "audited_segment_count": item.get("audited_segment_count"),
                    "expected_segment_count": item.get("expected_segment_count"),
                }
                for item in records
                if item.get("status") != "completed"
                or int(item.get("missing_segment_audit_count", 0) or 0) > 0
                or int(item.get("audited_segment_count", 0) or 0) <= 0
                or (
                    item.get("expected_segment_count") is not None
                    and int(item.get("audited_segment_count", 0) or 0)
                    != int(item.get("expected_segment_count", 0) or 0)
                )
            ]
            audited_cycle_numbers = {
                int(item["cycle"])
                for item in records
                if isinstance(item.get("cycle"), int) and not isinstance(item.get("cycle"), bool)
            }
            missing_cycle_count = len(set(range(1, 101)) - audited_cycle_numbers)
            missing_audit_count = max(0, 100 - len(records), missing_cycle_count)
            incomplete_segment_cycles = [
                item for item in failures
                if item.get("status") not in {"candidate_failure", "audit_failed"}
            ]
            formula_failures = [
                item for item in failures
                if item.get("status") in {"candidate_failure", "audit_failed"}
            ]
            complete_100c = (
                len(records) == 100
                and missing_audit_count == 0
                and not incomplete_segment_cycles
            )
            vk_stability.append({
                "candidate_id": candidate["candidate_id"],
                "audited_cycle_count": len(records),
                "expected_cycle_count": 100,
                "formula_candidate_failure": bool(formula_failures),
                "candidate_execution_status": candidate.get("candidate_status"),
                "audit_complete_100c": complete_100c,
                "incomplete_segment_audit_cycle_count": len(incomplete_segment_cycles),
                "failed_or_unaudited_cycle_count": missing_audit_count + len(failures),
                "formula_failure_cycles": formula_failures,
                "audit_or_execution_failures": failures,
                "stability_verdict": (
                    "CANDIDATE_FAILURE"
                    if formula_failures
                    else "INCOMPLETE"
                    if not complete_100c or candidate.get("candidate_status") != "completed"
                    else "PASS"
                ),
                "pass": bool(
                    complete_100c
                    and not formula_failures
                    and candidate.get("candidate_status") == "completed"
                ),
            })
    summary = {
        "schema_version": 1,
        "purpose": "development_only_mscc_equation_diagnostic_acceptance_summary",
        "track": args.track,
        "split": "development",
        "expected_candidate_count": expected_count,
        "fixed_denominator": expected_count,
        "candidate_count": len(candidate_rows),
        "terminal_candidate_count": expected_count - len(missing_or_failed),
        "failed_or_incomplete_candidate_count": len(missing_or_failed),
        "gate_summaries": gate_summaries,
        "observed_interval_capacity_loss_mAh_by_anchor": {
            str(anchor["anchor"]): float(anchor["observed_interval_capacity_loss_mAh"])
            for anchor in manifest.get("anchors", [])
        },
        "VonKolzenberg2020_stability_audit": vk_stability,
        "slurm_job_evidence": (
            _load_json(_track_root(results_path, args.track) / "slurm_jobs.json")
            if (_track_root(results_path, args.track) / "slurm_jobs.json").is_file()
            else None
        ),
        "rate_order_triplet_comparisons": comparisons,
        "E1_reservoir_difference_in_differences": (
            _e1_reservoir_difference_in_differences(candidate_rows, reference_rows)
            if args.track == "e1_intermediate_lam"
            else []
        ),
        "direction_a_grid_analysis": (
            _direction_a_grid_analysis(candidate_rows, e2_baseline_rows)
            if args.track == "direction_a_asym_stress_reservoir"
            else None
        ),
        "reused_e2_baseline_rows": e2_baseline_rows if args.track == "direction_a_asym_stress_reservoir" else [],
        "existing_B0_reference_rate_order_checks": reference_rate_checks,
        "ledger_tolerances": {
            "lithium_amount_mol": AMOUNT_TOLERANCE_MOL,
            "ec_and_mixing_mol": AMOUNT_TOLERANCE_MOL,
            "pore_and_volume_m3": VOLUME_TOLERANCE_M3,
        },
        "candidate_rows": candidate_rows,
        "failure_or_missing_rows": [
            {"candidate_id": row["candidate_id"], "status": row.get("candidate_status"), "completed_cycles": row.get("completed_cycles"), "capacity_point_count": row.get("capacity_point_count"), "full_terminal_RPT_complete": row.get("full_terminal_RPT_complete")}
            for row in missing_or_failed
        ],
        "exact_waveform_match": False,
        "source_matched": False,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }
    summary_filename = {
        "e1_intermediate_lam": "e1_summary.json",
        "e2_plating_porosity_graphite_lam": "e2_summary.json",
        "e3_mixed_sei_reservoir": "e3_summary.json",
        "direction_a_asym_stress_reservoir": "direction_a_summary.json",
    }[args.track]
    output_path = _track_root(results_path, args.track) / summary_filename
    _write_json(output_path, summary, exclusive=True)
    return summary


def aggregate_preflight(args: argparse.Namespace) -> dict[str, Any]:
    results_path = _results_root(args.results_dir)
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else _track_root(results_path, args.track) / "preflight" / "preflight_manifest.json"
    manifest = _load_json(manifest_path)
    if manifest.get("purpose") != "equation_diagnostic_preflight":
        raise ValueError(
            f"aggregate_preflight requires purpose='equation_diagnostic_preflight', got {manifest.get('purpose')!r}"
        )
    if str(manifest.get("track")) != args.track:
        raise ValueError(
            f"preflight manifest track {manifest.get('track')!r} differs from requested track {args.track!r}"
        )
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        raise ValueError("preflight manifest rows are missing")
    root = manifest_path.parent
    records = []
    by_id = {}
    for row in rows:
        task_dir = root / str(row["candidate_id"])
        candidate, continuation = _read_task_output(task_dir)
        cycles = continuation.get("cycles")
        cycles = cycles if isinstance(cycles, list) else []
        first_cycle = cycles[0] if cycles and isinstance(cycles[0], Mapping) else {}
        run_dir = Path(candidate.get("run_dir", task_dir / "run"))
        cycle_path = run_dir / str(first_cycle.get("result_path", ""))
        cycle_detail = _load_json(cycle_path) if cycle_path.is_file() else {}
        engine_result = cycle_detail.get("result") if isinstance(cycle_detail.get("result"), Mapping) else {}
        trajectory = engine_result.get("trajectory") if isinstance(engine_result.get("trajectory"), list) else []
        named_events = [
            isinstance(trace, Mapping)
            and isinstance(trace.get("termination_event_name"), str)
            and bool(trace.get("termination_event_name"))
            and trace.get("forward_status") == "completed"
            for trace in trajectory
        ]
        named_event_pass = bool(len(named_events) == 6 and all(named_events))
        ok = (
            candidate.get("status") == "completed"
            and continuation.get("status") == "completed"
            and continuation.get("completed_cycles") == 1
        )
        entry = {
            "candidate_id": row["candidate_id"],
            "status": candidate.get("status"),
            "completed_cycles": continuation.get("completed_cycles"),
            "named_event_terminal_reason": first_cycle.get("terminal_reason"),
            "named_event_count": len(named_events),
            "named_event_pass": named_event_pass,
            "pass": bool(ok and named_event_pass),
        }
        if row.get("candidate_id") in {"B0_B_D_r0_default", "B0_B_D_r0_diagnostic_noop"}:
            series = continuation.get("capacity_measurement_series", [])
            entry["capacity_points_ah"] = [
                _number(item.get("discharge_capacity_ah")) for item in series if isinstance(item, Mapping)
            ]
            entry["anchor_discharge_capacity_ah"] = _number(continuation.get("anchor_discharge_capacity_ah"))
            entry["pass"] = bool(
                entry["pass"]
                and len(entry["capacity_points_ah"]) == 2
                and all(value is not None for value in entry["capacity_points_ah"])
            )
        _require_dev_row_cell(row)
        spec = _spec_for_task(row, allow_default_path=True)
        if row.get("model_option_overrides") or (spec is not None and spec.requires_cross_option_state_migration):
            rpt_path = Path(candidate.get("run_dir", task_dir / "run")) / f"rpt{row['start_rpt_cycle']}_tail.json"
            rpt_tail = _load_json(rpt_path) if rpt_path.is_file() else {}
            rebind = rpt_tail.get("engine_candidate_handoff_rebind")
            rebind = rebind if isinstance(rebind, Mapping) else {}
            transfer = rebind.get("differential_field_transfer")
            transfer = transfer if isinstance(transfer, Mapping) else {}
            post = transfer.get("post_consistency_audit")
            post = post if isinstance(post, Mapping) else {}
            mesh_pass = _required_differential_meshes_verified(post)
            initial_audit = rebind.get("candidate_initial_state_audit")
            initial_audit = initial_audit if isinstance(initial_audit, Mapping) else {}
            option_pore_delta = _number(initial_audit.get("option_migration_pore_delta_m3"))
            option_pore_pass = (
                option_pore_delta is not None
                and abs(option_pore_delta) <= VOLUME_TOLERANCE_M3
            )
            entry["cross_option_migration"] = {
                "status": rebind.get("status"),
                "group_count": post.get("differential_variable_group_count"),
                "differential_state_count": post.get("differential_state_count"),
                "post_consistency_status": post.get("status"),
                "required_meshes_exact_match": mesh_pass,
                "parameter_switch_pore_delta_m3": initial_audit.get("parameter_switch_pore_delta_m3"),
                "option_migration_pore_delta_m3": option_pore_delta,
                "option_migration_pore_delta_pass": option_pore_pass,
                "candidate_initial_state_audit": dict(initial_audit),
            }
            entry["pass"] = bool(
                entry["pass"]
                and rebind.get("status") == "completed"
                and post.get("status") == "verified"
                and post.get("differential_variable_group_count") == 14
                and post.get("differential_state_count") == 152
                and mesh_pass
                and option_pore_pass
            )
        if spec is not None and spec.metal_porosity_lambda == 0.0:
            trace_diags = [
                trace["boundary_update"]["diagnostics"]
                for trace in trajectory
                if isinstance(trace, Mapping)
                and isinstance(trace.get("boundary_update"), Mapping)
                and isinstance(trace["boundary_update"].get("diagnostics"), Mapping)
            ]
            solid_disp_residuals = [
                _number(diag.get("solid_displacement_pore_residual_m3")) for diag in trace_diags
            ]
            pore_occupied_values = [
                _number(diag.get("pore_occupying_metal_solid_volume_change_m3")) for diag in trace_diags
            ]
            non_transport_values = [
                _number(diag.get("non_transport_accommodated_metal_volume_change_m3"))
                for diag in trace_diags
            ]
            full_metal_values = [
                _number(diag.get("full_metal_solid_volume_change_m3")) for diag in trace_diags
            ]
            max_solid_disp = (
                max(abs(val) for val in solid_disp_residuals)
                if trace_diags and all(val is not None for val in solid_disp_residuals)
                else None
            )
            pore_occupied_total = (
                sum(pore_occupied_values)
                if trace_diags and all(val is not None for val in pore_occupied_values)
                else None
            )
            non_transport_total = (
                sum(non_transport_values)
                if trace_diags and all(val is not None for val in non_transport_values)
                else None
            )
            full_metal_total = (
                sum(full_metal_values)
                if trace_diags and all(val is not None for val in full_metal_values)
                else None
            )
            lam0_pass = bool(
                trace_diags
                and max_solid_disp is not None
                and max_solid_disp <= VOLUME_TOLERANCE_M3
                and pore_occupied_total is not None
                and all(val == 0.0 for val in pore_occupied_values)
                and non_transport_total is not None
            )
            entry["metal_porosity_decoupling"] = {
                "metal_porosity_lambda": spec.metal_porosity_lambda,
                "segment_count": len(trace_diags),
                "solid_displacement_pore_residual_max_abs_m3": max_solid_disp,
                "pore_occupying_metal_solid_volume_change_total_m3": pore_occupied_total,
                "non_transport_accommodated_metal_volume_change_total_m3": non_transport_total,
                "full_metal_solid_volume_change_total_m3": full_metal_total,
                "pass": lam0_pass,
            }
            entry["pass"] = bool(entry["pass"] and lam0_pass)
        if (row.get("model_option_overrides") or {}).get("SEI") == "VonKolzenberg2020":
            run_dir = Path(candidate.get("run_dir", task_dir / "run"))
            cycle_path = run_dir / str(first_cycle.get("result_path", ""))
            cycle_file = _load_json(cycle_path) if cycle_path.is_file() else {}
            result = cycle_file.get("result") if isinstance(cycle_file.get("result"), Mapping) else {}
            trajectory = result.get("trajectory") if isinstance(result.get("trajectory"), list) else []
            equation_audit = next(
                (trace.get("equation_diagnostic") for trace in reversed(trajectory)
                 if isinstance(trace, Mapping) and isinstance(trace.get("equation_diagnostic"), Mapping)),
                None,
            )
            entry["vonkolzenberg_audit"] = equation_audit
            entry["vonkolzenberg_audit_recorded"] = isinstance(equation_audit, Mapping)
            entry["pass"] = bool(entry["pass"] and entry["vonkolzenberg_audit_recorded"])
        if spec is not None and spec.extra_external_reservoir_ul > 0:
            rpt_path = Path(candidate.get("run_dir", task_dir / "run")) / f"rpt{row['start_rpt_cycle']}_tail.json"
            rpt_tail = _load_json(rpt_path) if rpt_path.is_file() else {}
            injection = rpt_tail.get("equation_diagnostic_reservoir_injection")
            injection = injection if isinstance(injection, Mapping) else {}
            entry["reservoir_injection"] = dict(injection)
            entry["pass"] = bool(entry["pass"] and abs(float(injection.get("added_volume_m3", -1)) - spec.extra_external_reservoir_ul * 1e-9) <= 1e-20)
        by_id[str(row["candidate_id"])] = entry
        records.append(entry)
    comparisons = []
    base = by_id.get("B0_B_D_r0_default")
    noop = by_id.get("B0_B_D_r0_diagnostic_noop")
    if base is not None and noop is not None:
        pairs = []
        for index, (left, right) in enumerate(zip(base.get("capacity_points_ah", []), noop.get("capacity_points_ah", []))):
            delta = None if left is None or right is None else (right - left) * 1000.0
            pairs.append({"point_index": index, "baseline_ah": left, "diagnostic_noop_ah": right, "delta_mAh": delta})
        anchor_delta = None
        if base.get("anchor_discharge_capacity_ah") is not None and noop.get("anchor_discharge_capacity_ah") is not None:
            anchor_delta = (noop["anchor_discharge_capacity_ah"] - base["anchor_discharge_capacity_ah"]) * 1000.0
        max_delta = max((abs(item["delta_mAh"]) for item in pairs if item["delta_mAh"] is not None), default=None)
        comparisons.append({
            "comparison": "B0_default_vs_explicit_diagnostic_noop",
            "capacity_measurement_deltas": pairs,
            "anchor_delta_mAh": anchor_delta,
            "maximum_capacity_delta_mAh": max_delta,
            "pass": bool(
                base["pass"] and noop["pass"] and len(pairs) == 2
                and max_delta is not None and max_delta <= 1e-6
                and anchor_delta is not None and abs(anchor_delta) <= 1e-6
            ),
        })
    summary = {
        "schema_version": 1,
        "purpose": "equation_diagnostic_preflight_summary",
        "track": args.track,
        "expected_tasks": len(rows),
        "completed_tasks": sum(record["pass"] for record in records),
        "preflight_pass": len(records) == len(rows) and all(record["pass"] for record in records) and all(item["pass"] for item in comparisons),
        "comparisons": comparisons,
        "slurm_job_evidence": (
            _load_json(root / "slurm_jobs.json") if (root / "slurm_jobs.json").is_file() else None
        ),
        "rows": records,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(root / "preflight_summary.json", summary, exclusive=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "prepare-preflight"):
        item = sub.add_parser(command)
        item.add_argument("--track", choices=tuple(TRACK_DIRECTORIES), required=True)
        item.add_argument("--results-dir", type=Path, default=None)
        item.add_argument("--data-dir", type=Path, default=None)
    for command in ("run-one", "aggregate", "aggregate-preflight"):
        item = sub.add_parser(command)
        item.add_argument("--track", choices=tuple(TRACK_DIRECTORIES), required=True)
        item.add_argument("--results-dir", type=Path, default=None)
        item.add_argument("--data-dir", type=Path, default=None)
        item.add_argument("--manifest", type=Path, default=None)
        if command == "run-one":
            item.add_argument("--index", type=int, required=True)
            item.add_argument("--project-root", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        print(json.dumps({"manifest": str(prepare_track(args))}, indent=2))
    elif args.command == "prepare-preflight":
        print(json.dumps({"manifest": str(prepare_preflight(args))}, indent=2))
    elif args.command == "run-one":
        print(json.dumps(run_one(args), indent=2, allow_nan=False))
    elif args.command == "aggregate":
        summary = aggregate_track(args)
        print(json.dumps({"track": summary["track"], "candidate_count": summary["candidate_count"], "terminal_candidate_count": summary["terminal_candidate_count"]}, indent=2))
    else:
        summary = aggregate_preflight(args)
        print(json.dumps({"track": summary["track"], "preflight_pass": summary["preflight_pass"], "completed_tasks": summary["completed_tasks"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
