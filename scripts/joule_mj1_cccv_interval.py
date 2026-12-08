#!/usr/bin/env python3
"""Run a nominal Joule MJ1 CCCV interval from a verified native RPT checkpoint."""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE3_11D_MODEL_DIR = PROJECT_ROOT / "model/11D/joule_mj1_stage_a_m1_conditional_11d_r1r2"
PHASE3_7D_MODEL_DIR = PROJECT_ROOT / "model/7D"
PHASE3_CAPACITY_SURROGATE = "train9_q25_local_phys_mmse_cell_equal.joblib"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"
DEFAULT_P1_6 = (
    (60, 200, 300), (77, 200, 300), (33, 300, 400),
    (47, 300, 400), (8, 400, 500), (21, 400, 500),
)
DEFAULT_VAL6 = (
    (7, 200, 300), (38, 200, 300), (12, 300, 400),
    (26, 300, 400), (5, 400, 500), (30, 400, 500),
)
DEFAULT_DEV12 = tuple(
    [(cell_id, 200, 300) for cell_id in (9, 10, 14, 29, 48, 55, 69, 79)]
    + [(cell_id, 300, 400) for cell_id in (9, 10, 13, 29, 36, 48, 50, 80)]
    + [(cell_id, 400, 500) for cell_id in (13, 14, 36, 50, 55, 69, 79, 80)]
)
GROUP_NAMES = ("p1_6", "val6", "dev12")


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a JSON object in {path}")
    return dict(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)


def _check_7dd_extended_prior_opt_in(
    prediction: Mapping[str, Any], *, allow_extended_7d_prior: bool
) -> bool:
    d_sei = float(prediction["d_sei_log10"])
    if not math.isfinite(d_sei):
        raise ValueError("7D-D predicted d_sei_log10 must be finite")
    outside = bool(d_sei > -17.0)
    if outside and not allow_extended_7d_prior:
        raise ValueError(
            "7D-D prediction is outside the registered Li2025 prior "
            "(d_sei_log10 > -17.0); pass --allow-extended-7d-prior to run this diagnostic"
        )
    return outside


def _check_7de_extended_prior_opt_in(
    prediction: Mapping[str, Any], *, allow_extended_7d_prior: bool
) -> bool:
    if "d_sei_k0_log10" in prediction and "d_sei_k20_log10" in prediction:
        d0 = float(prediction["d_sei_k0_log10"])
        d20 = float(prediction["d_sei_k20_log10"])
    elif "d_sei_prev_log10" in prediction and "d_sei_k_log10" in prediction:
        d0 = float(prediction["d_sei_prev_log10"])
        d20 = float(prediction["d_sei_k_log10"])
    else:
        raise ValueError("7D-E extended-prior check requires K0/K20 or prev/K D_sei values")
    schedule = prediction.get("d_sei_ramp_schedule")
    if not math.isfinite(d0) or not math.isfinite(d20) or not isinstance(schedule, list) or not schedule:
        raise ValueError("7D-E extended-prior check requires finite D_sei values and a non-empty ramp")
    ramp_values: list[float] = []
    for row in schedule:
        if not isinstance(row, (list, tuple)) or len(row) != 2 or not _finite_number(row[1]):
            raise ValueError("7D-E extended-prior check found a malformed ramp entry")
        ramp_values.append(float(row[1]))
    outside = bool(max(d0, d20, *ramp_values) > -17.0)
    if outside and not allow_extended_7d_prior:
        raise ValueError(
            "7D-E prediction or ramp is outside the registered Li2025 prior "
            "(any log10(D_sei) > -17.0); pass --allow-extended-7d-prior"
        )
    return outside


def _outside_registered_7d_prior(seven_d_info: Mapping[str, Any]) -> bool:
    d_values: list[float] = []
    for key in (
        "d_sei_k0_log10", "d_sei_k20_log10", "d_sei_k50_log10",
        "d_sei_k_log10", "d_sei_prev_log10", "d_sei_log10",
    ):
        value = seven_d_info.get(key)
        if _finite_number(value):
            d_values.append(float(value))
    schedule = seven_d_info.get("d_sei_ramp_schedule")
    if isinstance(schedule, list):
        d_values.extend(
            float(row[1]) for row in schedule
            if isinstance(row, (list, tuple)) and len(row) == 2 and _finite_number(row[1])
        )
    if d_values:
        return bool(max(d_values) > -17.0)
    values = seven_d_info.get("seven_d_log10")
    if not isinstance(values, (list, tuple)) or len(values) != 7:
        return False
    try:
        value = float(values[0])
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(value) and value > -17.0)


def _parse_online_assimilation_schedule(
    *, schedule_text: str | None, assimilate_at_cycle: int | None,
) -> tuple[int, ...]:
    """Resolve the mid-interval online assimilation checkpoint schedule.

    Returns one of ``()`` (open-loop K=0), ``(20,)`` (single K=20), or
    ``(20, 50)`` (dual K=20->50). The ``--assimilate-at-cycle 20`` legacy flag is
    preserved as ``(20,)``.
    """
    if schedule_text is not None:
        raw_parts = [part.strip() for part in str(schedule_text).split(",")]
        if any(not part for part in raw_parts):
            raise ValueError("--online-assimilation-schedule must be a comma-separated list of cycles")
        try:
            cycles = tuple(int(part) for part in raw_parts)
        except ValueError as exc:
            raise ValueError("--online-assimilation-schedule cycles must be integers") from exc
        if cycles not in ((0,), (20,), (20, 50)):
            raise ValueError("--online-assimilation-schedule supports only '0', '20', or '20,50'")
        return cycles
    if assimilate_at_cycle == 20:
        return (20,)
    return ()


def _online_assimilation_regime(schedule: tuple[int, ...]) -> str:
    if schedule == (20, 50):
        return "online_causal_dual_k20_k50"
    if schedule == (20,):
        return "online_causal_cycle_20"
    return "open_loop_k0"


def _seven_d_info(args: argparse.Namespace) -> dict[str, Any]:
    if args.seven_d_mode == "checkpoint":
        if args.seven_d_values is not None:
            raise ValueError("--seven-d-log10 is only valid with --seven-d-mode explicit")
        return {
            "seven_d_log10": None,
            "seven_d_role": "native_checkpoint_preserved",
            "seven_d_source": "native_checkpoint",
            "seven_d_mode": "checkpoint",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    if args.seven_d_mode == "cccv_model":
        from identification_7d.cccv_interval_model import MODEL_FILENAME

        if args.seven_d_values is not None:
            raise ValueError("--seven-d-log10 is only valid with --seven-d-mode explicit")
        if args.seven_d_model_dir is None:
            raise ValueError("--seven-d-mode cccv_model requires --seven-d-model-dir")
        return {
            "seven_d_log10": None,
            "seven_d_role": "holdout_frozen_prediction_draw",
            "seven_d_source": "cccv_interval_model",
            "seven_d_mode": "cccv_model",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    if args.seven_d_mode == "b0_corner":
        from cccv_simulation.equation_diagnostic import B0_LOG10

        values = [float(value) for value in B0_LOG10]
        role = "feasibility_seed"
        source = "b0_corner"
    elif args.seven_d_mode == "prior_mode":
        from identification_7d.prior import DEFAULT_PRIOR_PATH, load_li2025_7d_prior

        values = [float(spec.mode) for spec in load_li2025_7d_prior(DEFAULT_PRIOR_PATH)]
        role = "explicit_prior_draw"
        source = "prior_mode"
    else:
        if args.seven_d_values is None or len(args.seven_d_values) != 7:
            raise ValueError("--seven-d-mode explicit requires seven --seven-d-log10 values")
        values = [float(value) for value in args.seven_d_values]
        role = "feasibility_seed"
        source = "explicit"
    if len(values) != 7:
        raise ValueError("seven-D vector must contain exactly seven values")
    return {
        "seven_d_log10": values,
        "seven_d_role": role,
        "seven_d_source": source,
        "seven_d_mode": args.seven_d_mode,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _explicit_eleven_d_info(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.eleven_d_mode != "explicit":
        return None
    if args.eleven_d_values is None or len(args.eleven_d_values) != 11:
        raise ValueError("--eleven-d-mode explicit requires eleven --eleven-d-values")
    return {
        "sampling_coordinates_11d": [float(value) for value in args.eleven_d_values],
        "eleven_d_source": "explicit_coordinates",
        "eleven_d_mode": "explicit",
        "summary_role": "user_supplied_coordinates",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _m1_reference_capacity(data_dir: Path, *, cell_id: int, rpt_cycle: int) -> tuple[float, Path]:
    path = (
        data_dir
        / "LG_MJ1"
        / "observations"
        / f"cell_{cell_id}"
        / f"rpt_{rpt_cycle}"
        / "report.json"
    )
    report = _json(path)
    capacity = float(report["endpoint_capacity_ah"])
    if not math.isfinite(capacity) or capacity <= 0:
        raise ValueError(f"endpoint_capacity_ah must be finite and positive in {path}")
    return capacity, path


def _mean_log10_negative_sei_m(context: Any) -> float:
    import numpy as np

    solution = context.native_solution
    try:
        entries = np.asarray(solution["Negative SEI thickness [m]"].entries, dtype=np.float64)
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("start checkpoint lacks the negative-electrode SEI thickness field") from exc
    values = entries.reshape(-1) if entries.ndim == 1 else entries[..., -1].reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("start checkpoint has invalid negative-electrode SEI thickness values")
    return float(np.mean(np.log10(values)))


def _interval_key(item: Any) -> tuple[int, int, int]:
    if isinstance(item, Mapping):
        cell_id = item.get("cell_id")
        start = item.get("start_rpt_cycle", item.get("start_rpt"))
        end = item.get("end_rpt_cycle", item.get("end_rpt"))
    elif isinstance(item, (list, tuple)) and len(item) == 3:
        cell_id, start, end = item
    else:
        raise ValueError(f"invalid registered interval entry: {item!r}")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (cell_id, start, end)):
        raise ValueError(f"registered interval entry must contain three integers: {item!r}")
    if start not in (100, 200, 300, 400) or end != start + 100:
        raise ValueError(f"registered interval must be one adjacent 100-cycle interval: {item!r}")
    return cell_id, start, end


def _roster_groups(overrides_path: Path | None) -> dict[str, tuple[tuple[int, int, int], ...]]:
    groups = {
        "p1_6": tuple(_interval_key(item) for item in DEFAULT_P1_6),
        "val6": tuple(_interval_key(item) for item in DEFAULT_VAL6),
        "dev12": tuple(_interval_key(item) for item in DEFAULT_DEV12),
    }
    if overrides_path is not None:
        overrides = _json(overrides_path)
        unknown = set(overrides) - set(GROUP_NAMES)
        if unknown:
            raise ValueError(f"group override contains unsupported keys: {sorted(unknown)}")
        for name, entries in overrides.items():
            if not isinstance(entries, list):
                raise ValueError(f"group override {name} must be a JSON list")
            groups[name] = tuple(_interval_key(item) for item in entries)
    expected_counts = {"p1_6": 6, "val6": 6, "dev12": 24}
    for name, expected_count in expected_counts.items():
        if len(groups[name]) != expected_count or len(set(groups[name])) != expected_count:
            raise ValueError(f"{name} must contain exactly {expected_count} unique intervals")
    if len({cell_id for cell_id, _, _ in groups["dev12"]}) != 12:
        raise ValueError("dev12 must contain contexts from exactly 12 distinct cells")
    return groups


def _registered_interval_groups(cell_id: int, start: int, end: int) -> list[str]:
    key = (cell_id, start, end)
    groups = _roster_groups(None)
    tags = [name for name, entries in groups.items() if key in entries]
    split = _json(DEFAULT_SPLIT_PATH)["cell_ids"]
    if cell_id in split["test"]:
        tags = ["test"]
    return tags


def build_interval_roster(
    *,
    data_dir: Path,
    output_path: Path,
    groups_override_path: Path | None = None,
    split_path: Path = DEFAULT_SPLIT_PATH,
) -> dict[str, Any]:
    """Build and save the fixed 81-cell by four-interval denominator."""
    data_dir = data_dir.expanduser().resolve()
    split_path = split_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    split_payload = _json(split_path)
    cell_sets = split_payload.get("cell_ids")
    if not isinstance(cell_sets, Mapping):
        raise ValueError("registered split must contain cell_ids by split")
    split_by_cell: dict[int, str] = {}
    for split_name in ("development", "validation", "test"):
        values = cell_sets.get(split_name)
        if not isinstance(values, list):
            raise ValueError(f"registered split lacks {split_name} cell ids")
        for cell_id in values:
            if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id in split_by_cell:
                raise ValueError("registered split has malformed or overlapping cell ids")
            split_by_cell[cell_id] = split_name
    if len(split_by_cell) != 81:
        raise ValueError(f"registered split must contain 81 cells, got {len(split_by_cell)}")

    observations_dir = data_dir / "LG_MJ1" / "observations"
    records_path = observations_dir / "records.csv"
    by_cell_rpt: dict[tuple[int, int], dict[str, Any]] = {}
    with records_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["cell_id"]), int(row["nominal_checkpoint_cycles"]))
            if key in by_cell_rpt:
                raise ValueError(f"duplicate source observation record {key}")
            by_cell_rpt[key] = row

    history_by_cell: dict[int, str] = {}
    for (cell_id, _rpt), source in sorted(by_cell_rpt.items()):
        member = str(source.get("source_member") or "")
        history = Path(member).parts[0] if member else ""
        if len(history) == 5 and all(code in "MDH" for code in history):
            history_by_cell.setdefault(cell_id, history)

    groups = _roster_groups(groups_override_path)
    for group_name, entries in groups.items():
        required_split = "validation" if group_name == "val6" else "development"
        wrong = sorted({cell_id for cell_id, _start, _end in entries if split_by_cell.get(cell_id) != required_split})
        if wrong:
            raise ValueError(f"{group_name} intervals are outside the registered {required_split} split: {wrong}")
    group_rows: dict[tuple[int, int, int], list[str]] = {}
    for name, entries in groups.items():
        for key in entries:
            if key in group_rows:
                raise ValueError(f"interval {key} is assigned to multiple registered cohorts")
            group_rows[key] = [name]

    test_cells = set(int(value) for value in cell_sets["test"])
    for cell_id in test_cells:
        for start in (100, 200, 300, 400):
            key = (cell_id, start, start + 100)
            group_rows[key] = ["test"]

    def observation_record(cell_id: int, rpt: int) -> dict[str, Any]:
        raw = by_cell_rpt.get((cell_id, rpt))
        if raw is None:
            return {"status": "missing_record", "report_path": None, "endpoint_capacity_ah": None}
        rel = str(raw.get("report") or "")
        path = observations_dir / rel if rel else None
        report = _json(path) if path is not None and path.is_file() else {}
        capacity = report.get("endpoint_capacity_ah")
        try:
            capacity = float(capacity) if capacity is not None else None
        except (TypeError, ValueError):
            capacity = None
        return {
            "status": str(raw.get("status") or "unknown"),
            "quality_notes": json.loads(raw.get("quality_notes") or "[]"),
            "report_path": rel or None,
            "report_present": bool(path is not None and path.is_file()),
            "endpoint_capacity_ah": capacity,
        }

    intervals = []
    for cell_id in sorted(split_by_cell):
        history = history_by_cell.get(cell_id)
        for start in (100, 200, 300, 400):
            end = start + 100
            previous = observation_record(cell_id, start)
            following = observation_record(cell_id, end)
            protocol = history[start // 100] if history is not None and start // 100 < len(history) else None
            key = (cell_id, start, end)
            tags = list(group_rows.get(key, []))
            if split_by_cell[cell_id] == "test":
                tags = ["test"]
            intervals.append({
                "cell_id": cell_id,
                "start_rpt_cycle": start,
                "end_rpt_cycle": end,
                "split": split_by_cell[cell_id],
                "protocol_code": protocol,
                "protocol_history": history,
                "roster_groups": tags,
                "model_training": bool("p1_6" in tags or "dev12" in tags),
                "start_observation": previous,
                "end_observation": following,
                "run_status": "not_run",
            })
    if len(intervals) != 324:
        raise RuntimeError(f"fixed interval denominator must be 324, got {len(intervals)}")

    membership = {
        name: [
            {"cell_id": cell_id, "start_rpt_cycle": start, "end_rpt_cycle": end}
            for cell_id, start, end in entries
        ]
        for name, entries in groups.items()
    }
    membership["test"] = [
        {"cell_id": cell_id, "start_rpt_cycle": start, "end_rpt_cycle": start + 100}
        for cell_id in sorted(test_cells)
        for start in (100, 200, 300, 400)
    ]
    roster = {
        "schema_version": 1,
        "experiment": "joule_mj1_stage_a_cccv",
        "split_path": str(split_path),
        "data_dir": str(data_dir),
        "fixed_denominator": {"cell_count": 81, "intervals_per_cell": 4, "interval_count": 324},
        "registered_groups": membership,
        "intervals": intervals,
        "release_ready": False,
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite roster: {output_path}")
    _write_json(output_path, roster)
    return roster


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", type=int, required=True)
    parser.add_argument("--start-rpt", type=int, required=True)
    parser.add_argument("--end-rpt", type=int, required=True)
    parser.add_argument("--max-cycles", type=int, required=True)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument(
        "--eleven-d-mode",
        choices=("explicit", "snapshot_0p1c", "conditional_sbi"),
    )
    parser.add_argument(
        "--eleven-d-selection",
        choices=("draw0", "capacity_weighted_medoid", "capacity_anchored"),
    )
    parser.add_argument("--eleven-d-values", type=float, nargs=11)
    parser.add_argument("--eleven-d-seed", type=int, default=0)
    parser.add_argument("--eleven-d-count", type=int)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--capacity-surrogate", type=Path)
    parser.add_argument(
        "--seven-d-mode",
        choices=("checkpoint", "explicit", "cccv_model", "b0_corner", "prior_mode"),
        default="checkpoint",
    )
    parser.add_argument("--seven-d-values", "--seven-d-log10", dest="seven_d_values", type=float, nargs=7)
    parser.add_argument("--seven-d-model-dir", type=Path)
    parser.add_argument("--allow-extended-7d-prior", action="store_true", default=False)
    parser.add_argument("--assimilate-at-cycle", type=int, choices=(20,), default=None)
    parser.add_argument(
        "--online-assimilation-schedule",
        type=str,
        default=None,
        help="Comma-separated checkpoint cycles: '0' (open-loop), '20' (single K=20), or '20,50' (dual K=20->50).",
    )
    parser.add_argument("--probe-every", type=int, default=1)
    parser.add_argument("--collect-m2-probes", action="store_true")
    parser.add_argument("--full-two-mode-rpt", action="store_true")
    parser.add_argument("--m1-only", action="store_true")
    parser.add_argument("--source-evidence-path", type=Path)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("BETABATTERY_DATA_DIR"))
    parser.add_argument("--results-dir", type=Path, default=os.environ.get("BETABATTERY_RESULTS_DIR"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--counterfactual-protocol-code", choices=("M", "D", "H"))
    parser.add_argument("--enable-stress-lam-telemetry", action="store_true")
    parser.add_argument("--extra-reservoir-ul", type=float, default=0.0)
    parser.add_argument("--lam-mode", choices=("asymmetric_stress", "stress_and_reaction"))
    parser.add_argument("--lam-beta-n-log10", type=float)
    parser.add_argument("--volume-stress-mode", type=str)
    return parser


def _equation_diagnostic_spec(args: argparse.Namespace, seven_d_info: Mapping[str, Any]):
    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME

    requested = bool(
        args.enable_stress_lam_telemetry
        or args.extra_reservoir_ul != 0.0
        or args.lam_mode is not None
        or args.volume_stress_mode is not None
    )
    if args.lam_beta_n_log10 is not None and args.lam_mode is None:
        raise ValueError("--lam-beta-n-log10 requires --lam-mode")
    if args.volume_stress_mode not in (None, FROZEN_GR_SIOX_MODE_NAME, "ai2020"):
        raise ValueError(
            f"unsupported --volume-stress-mode {args.volume_stress_mode!r}"
        )
    if not requested:
        from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec

        return EquationDiagnosticSpec(
            track="joule_mj1_frozen_composite_mechanics",
            candidate_id=FROZEN_GR_SIOX_MODE_NAME,
            graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
            allow_outside_registered_7d_prior=bool(
                getattr(args, "allow_extended_7d_prior", False)
            ),
        )

    from identification_7d.prior import load_li2025_7d_prior
    from cccv_simulation.equation_diagnostic import (
        EquationDiagnosticSpec,
        equation_diagnostic_from_row,
    )

    graphite_mode = args.volume_stress_mode or FROZEN_GR_SIOX_MODE_NAME
    plain_frozen = (
        graphite_mode == FROZEN_GR_SIOX_MODE_NAME
        and not args.enable_stress_lam_telemetry
        and args.extra_reservoir_ul == 0.0
        and args.lam_mode is None
    )
    row = {
        "track": (
            "joule_mj1_frozen_composite_mechanics"
            if plain_frozen
            else "joule_mj1_cccv_interval"
        ),
        "candidate_id": (
            FROZEN_GR_SIOX_MODE_NAME if plain_frozen else "cccv_interval_diagnostic"
        ),
        "graphite_volume_stress_mode": graphite_mode,
        "extra_external_reservoir_ul": float(args.extra_reservoir_ul),
        "enable_stress_lam_telemetry": bool(args.enable_stress_lam_telemetry),
    }
    volume_spec = equation_diagnostic_from_row(row)
    model_options = dict(volume_spec.model_option_overrides)
    parameter_overrides = dict(volume_spec.parameter_overrides)
    if args.lam_mode is not None:
        from cccv_simulation.graphite_mechanics_diagnostic import (
            build_graphite_lam_diagnostic_spec,
        )

        vector = seven_d_info.get("seven_d_log10")
        if vector is None:
            from cccv_simulation.equation_diagnostic import B0_LOG10

            vector = B0_LOG10
        seven_d = tuple(float(value) for value in vector)
        beta_n_log10 = (
            seven_d[5]
            if args.lam_beta_n_log10 is None
            else float(args.lam_beta_n_log10)
        )
        prior = load_li2025_7d_prior()
        beta_prior = prior[5]
        if not beta_prior.lower <= beta_n_log10 <= beta_prior.upper:
            raise ValueError("--lam-beta-n-log10 lies outside the registered 7D prior")
        if not math.isclose(beta_n_log10, seven_d[5], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("--lam-beta-n-log10 must match seven_d_log10[5]")
        lam_spec = build_graphite_lam_diagnostic_spec(
            args.lam_mode, beta_n_log10=beta_n_log10
        )
        model_options.update(lam_spec["model_option_overrides"])
        parameter_overrides.update(lam_spec["parameter_updates"])

    return EquationDiagnosticSpec(
        track=volume_spec.track,
        candidate_id=volume_spec.candidate_id,
        model_option_overrides=model_options,
        parameter_overrides=parameter_overrides,
        extra_external_reservoir_ul=float(args.extra_reservoir_ul),
        metal_porosity_lambda=volume_spec.metal_porosity_lambda,
        metal_porosity_reference_profile=volume_spec.metal_porosity_reference_profile,
        graphite_volume_stress_mode=volume_spec.graphite_volume_stress_mode,
        volume_change_spec=volume_spec.volume_change_spec,
        enable_stress_lam_telemetry=bool(args.enable_stress_lam_telemetry),
        allow_outside_registered_7d_prior=bool(
            getattr(args, "allow_extended_7d_prior", False)
        ),
        submodel_hook=(
            None
            if volume_spec.volume_change_spec is not None
            else volume_spec.submodel_hook
        ),
    )


def _validate_cli_args(args: argparse.Namespace) -> tuple[dict[str, Any], Any | None, Path, Path, Path]:
    if args.data_dir is None or args.results_dir is None:
        raise ValueError("set BETABATTERY_DATA_DIR and BETABATTERY_RESULTS_DIR explicitly")
    data_dir = Path(args.data_dir).expanduser().resolve()
    results_dir = Path(args.results_dir).expanduser().resolve()
    if not data_dir.is_dir() or not results_dir.is_dir():
        raise FileNotFoundError("configured data/results directories must already exist")
    if args.start_rpt not in (100, 200, 300, 400) or args.end_rpt not in (200, 300, 400, 500):
        raise ValueError("start/end RPT must be registered adjacent milestones")
    if args.end_rpt != args.start_rpt + 100 or args.max_cycles <= 0:
        raise ValueError(
            "end RPT must immediately follow start RPT (end_rpt == start_rpt + 100) and max cycles must be positive"
        )
    if args.max_cycles > args.end_rpt - args.start_rpt:
        raise ValueError("max cycles cannot exceed the selected RPT interval length")
    if args.collect_m2_probes and args.max_cycles != args.end_rpt - args.start_rpt:
        raise ValueError("--collect-m2-probes requires the full 100-cycle interval")
    if args.probe_every <= 0:
        raise ValueError("probe-every must be positive")
    if args.seven_d_mode == "cccv_model":
        if args.seven_d_model_dir is None:
            args.seven_d_model_dir = PHASE3_7D_MODEL_DIR
        if args.eleven_d_mode is None:
            args.eleven_d_mode = "snapshot_0p1c" if args.start_rpt == 100 else "conditional_sbi"
        if args.eleven_d_mode == "conditional_sbi" and args.model_dir is None:
            args.model_dir = PHASE3_11D_MODEL_DIR
        if args.eleven_d_mode == "conditional_sbi" and (
            Path(args.model_dir).expanduser().resolve() == PHASE3_11D_MODEL_DIR.resolve()
        ):
            if args.eleven_d_selection is None:
                args.eleven_d_selection = "capacity_anchored"
            if args.eleven_d_selection == "capacity_anchored":
                if args.eleven_d_count is None:
                    args.eleven_d_count = 1024
                if args.capacity_surrogate is None:
                    args.capacity_surrogate = PHASE3_11D_MODEL_DIR / PHASE3_CAPACITY_SURROGATE
    if args.eleven_d_mode is None:
        args.eleven_d_mode = "conditional_sbi"
    if args.eleven_d_selection is None:
        args.eleven_d_selection = "draw0"
    if args.eleven_d_count is None:
        args.eleven_d_count = 64
    if args.seven_d_mode == "cccv_model":
        from identification_7d.cccv_interval_model import MODEL_FILENAME

        if args.max_cycles != 100 or args.m1_only:
            raise ValueError("cccv_model requires a full 100-cycle interval and cannot use --m1-only")
        if args.counterfactual_protocol_code is not None:
            raise ValueError("cccv_model requires the nominal history-matched M/D/H protocol")
        model_path = Path(args.seven_d_model_dir).expanduser().resolve() / MODEL_FILENAME
        if not model_path.is_file():
            raise FileNotFoundError(f"CCCV interval 7D model not found: {model_path}")
        model_payload = _json(model_path)
        if args.start_rpt == 100 and (
            model_payload.get("model_kind") != "joule_mj1_cccv_7de_online_k20_rpt100_v1"
            or model_payload.get("schema_version") not in (6, 7)
            or not isinstance(model_payload.get("rpt100_stage2"), Mapping)
        ):
            raise ValueError(
                "RPT100 cccv_model requires a schema-v6 or schema-v7 7D-E model with calibrated rpt100_stage2"
            )
        if getattr(args, "allow_extended_7d_prior", False):
            model_kind = model_payload.get("model_kind")
            from identification_7d.cccv_interval_model import MODEL_KIND_7DD, MODEL_KIND_7DE

            if model_kind not in {MODEL_KIND_7DD, MODEL_KIND_7DE}:
                raise ValueError("--allow-extended-7d-prior requires a fitted 7D-D or 7D-E model")
        from identification_7d.cccv_interval_model import MODEL_KIND_7DE

        schedule = _parse_online_assimilation_schedule(
            schedule_text=getattr(args, "online_assimilation_schedule", None),
            assimilate_at_cycle=getattr(args, "assimilate_at_cycle", None),
        )
        if schedule:
            if model_payload.get("model_kind") != MODEL_KIND_7DE:
                raise ValueError("online assimilation requires a fitted 7D-E model")
        if schedule == (20, 50):
            if args.start_rpt == 100:
                raise ValueError("online_causal_dual_k20_k50 is not supported for RPT100 intervals")
            if model_payload.get("schema_version") != 7:
                raise ValueError("online_causal_dual_k20_k50 requires a schema-v7 7D-E model")
        args.online_assimilation_schedule = schedule
    elif args.seven_d_model_dir is not None:
        raise ValueError("--seven-d-model-dir requires --seven-d-mode cccv_model")
    elif getattr(args, "allow_extended_7d_prior", False):
        raise ValueError("--allow-extended-7d-prior requires --seven-d-mode cccv_model with a 7D-D or 7D-E model")
    elif getattr(args, "assimilate_at_cycle", None) is not None:
        raise ValueError("--assimilate-at-cycle 20 requires --seven-d-mode cccv_model with a 7D-E model")
    elif getattr(args, "online_assimilation_schedule", None) is not None:
        raise ValueError("--online-assimilation-schedule requires --seven-d-mode cccv_model with a 7D-E model")
    surrogate_selections = {"capacity_weighted_medoid", "capacity_anchored"}
    if not math.isfinite(float(args.extra_reservoir_ul)) or args.extra_reservoir_ul < 0:
        raise ValueError("--extra-reservoir-ul must be finite and nonnegative")
    seven_d_info = _seven_d_info(args)
    equation_diagnostic = _equation_diagnostic_spec(args, seven_d_info)
    from cccv_simulation.cccv_engine import _checkpoint_export_diagnostic_allowed

    if args.eleven_d_mode == "conditional_sbi":
        if args.model_dir is None:
            raise ValueError("--eleven-d-mode conditional_sbi requires --model-dir")
        if args.eleven_d_seed != 0:
            raise ValueError("conditional_sbi requires --eleven-d-seed 0")
        if args.eleven_d_selection in surrogate_selections:
            if args.capacity_surrogate is None:
                raise ValueError(f"{args.eleven_d_selection} requires --capacity-surrogate")
            if args.eleven_d_count < 1:
                raise ValueError(f"{args.eleven_d_selection} requires --eleven-d-count >= 1")
    if args.eleven_d_mode == "snapshot_0p1c" and (
        args.eleven_d_selection != "draw0" or args.eleven_d_seed != 0
    ):
        raise ValueError(
            "snapshot_0p1c requires draw0 with seed 0"
        )

    if args.full_two_mode_rpt and (
        args.counterfactual_protocol_code is not None
        or not _checkpoint_export_diagnostic_allowed(equation_diagnostic)
    ):
        raise ValueError(
        "counterfactual or non-frozen physical diagnostic overrides cannot export a full two-mode nominal RPT checkpoint"
        )
    if args.seven_d_mode == "cccv_model" and (
        not _checkpoint_export_diagnostic_allowed(equation_diagnostic)
    ):
        raise ValueError("cccv_model requires the registered nominal frozen-mechanics path")
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.is_relative_to(results_dir):
        raise ValueError("output-dir must be inside BETABATTERY_RESULTS_DIR")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite CCCV output directory: {output_dir}")
    return seven_d_info, equation_diagnostic, data_dir, results_dir, output_dir


@contextmanager
def _scoped_path_env(data_dir: Path, results_dir: Path):
    previous = {
        "BETABATTERY_DATA_DIR": os.environ.get("BETABATTERY_DATA_DIR"),
        "BETABATTERY_RESULTS_DIR": os.environ.get("BETABATTERY_RESULTS_DIR"),
    }
    os.environ["BETABATTERY_DATA_DIR"] = str(data_dir)
    os.environ["BETABATTERY_RESULTS_DIR"] = str(results_dir)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _capacity_error_mah(q_sim: Any, q_obs: Any) -> float | None:
    if not _finite_number(q_sim) or not _finite_number(q_obs):
        return None
    return float((Decimal(str(q_sim)) - Decimal(str(q_obs))) * Decimal("1000"))


def _m2_probe_summary(probes: Any) -> dict[str, Any]:
    records = list(probes) if isinstance(probes, list) else []
    capacities = [row.get("capacity_ah") if isinstance(row, Mapping) else None for row in records]
    finite = len(capacities) == 101 and all(_finite_number(value) for value in capacities)
    monotone = bool(finite and all(float(capacities[index + 1]) < float(capacities[index]) for index in range(100)))
    isolated = len(records) == 101 and all(
        isinstance(row, Mapping)
        and row.get("status") == "completed"
        and row.get("fork_independent") is True
        and row.get("main_state_isolated") is True
        and row.get("branch_state_isolated") is True
        and row.get("cycle_index") == index
        for index, row in enumerate(records)
    )
    return {
        "capacities_ah": capacities,
        "probe_records": [
            {
                key: row.get(key)
                for key in (
                    "cycle_index", "absolute_cycle", "status", "capacity_ah",
                    "fork_independent", "main_state_isolated", "branch_state_isolated",
                )
            }
            for row in records if isinstance(row, Mapping)
        ],
        "probe_count": len(records),
        "all_capacities_finite": bool(finite),
        "strict_monotonic_decrease": bool(monotone),
        "isolated_probes": bool(isolated),
        "m2_pass": bool(finite and monotone and isolated),
    }


def _m3_terminal_summary(terminal: Mapping[str, Any] | None) -> dict[str, Any]:
    terminal = terminal or {}
    q_sim = terminal.get("q_pred_end_ah")
    q_obs = terminal.get("q_obs_end_ah")
    finite = _finite_number(q_sim) and _finite_number(q_obs)
    error = _capacity_error_mah(q_sim, q_obs) if finite else None
    complete = bool(
        terminal.get("status") == "completed"
        and terminal.get("full_rpt_protocol_complete") is True
        and sorted(terminal.get("completed_mode_rates") or []) == [0.1, 0.5]
    )
    return {
        "status": terminal.get("status", "not_run"),
        "full_two_mode_rpt_complete": complete,
        "q_sim_ah": float(q_sim) if finite else None,
        "q_obs_ah": float(q_obs) if finite else None,
        "e100_mAh": error,
        "m3_pass": bool(complete and finite and abs(error) < 5.0),
    }


def _boundary_conservation_pass(
    boundary: Any, *, amount_tolerance_mol: float, volume_tolerance_m3: float
) -> bool:
    if not isinstance(boundary, Mapping) or boundary.get("accepted") is not True:
        return False
    diagnostics = boundary.get("diagnostics")
    external = boundary.get("external_update")
    external_diagnostics = external.get("diagnostics") if isinstance(external, Mapping) else None
    pore_residual = (
        diagnostics.get("physical_pore_volume_conservation_residual_m3")
        if isinstance(diagnostics, Mapping) else None
    )
    if (
        not _finite_number(pore_residual)
        or abs(float(pore_residual)) > volume_tolerance_m3
        or not isinstance(external, Mapping)
        or external.get("accepted") is not True
        or not isinstance(external_diagnostics, Mapping)
    ):
        return False
    for name in (
        "reaction_lithium_balance_residual_mol",
        "reaction_ec_balance_residual_mol",
        "post_reservoir_lithium_candidate_residual_mol",
        "post_reservoir_ec_candidate_residual_mol",
    ):
        value = external_diagnostics.get(name)
        if not _finite_number(value) or abs(float(value)) > amount_tolerance_mol:
            return False
    for name in (
        "post_reservoir_volume_candidate_residual_m3",
        "solid_displacement_pore_residual_m3",
    ):
        value = external_diagnostics.get(name)
        if not _finite_number(value) or abs(float(value)) > volume_tolerance_m3:
            return False
    return True


def _continuous_conservation_pass(
    report: Mapping[str, Any], *, lithium_tolerance_mol: float, volume_tolerance_m3: float
) -> bool:
    start = report.get("start_rpt_cycle")
    end = report.get("end_rpt_cycle")
    cycles = report.get("cycle_records")
    if (
        isinstance(start, bool) or not isinstance(start, int)
        or isinstance(end, bool) or not isinstance(end, int)
        or not isinstance(cycles, list) or len(cycles) != end - start
    ):
        return False
    for offset, row in enumerate(cycles, start=1):
        if not isinstance(row, Mapping):
            return False
        residual = row.get("whole_cell_lithium_balance_residual_mol")
        boundary = row.get("boundary_update")
        dryout = row.get("dryout_observables")
        if (
            row.get("cycle_number") != start + offset
            or row.get("status") != "completed"
            or row.get("accepted_for_continuation") is not True
            or not _finite_number(residual)
            or abs(float(residual)) > lithium_tolerance_mol
            or not _boundary_conservation_pass(
                boundary,
                amount_tolerance_mol=lithium_tolerance_mol,
                volume_tolerance_m3=volume_tolerance_m3,
            )
            or not isinstance(dryout, Mapping)
            or dryout.get("physical_state_valid") is not True
        ):
            return False
    return True


def run(args: argparse.Namespace) -> dict[str, Any]:
    seven_d_info, equation_diagnostic, data_dir, results_dir, output_dir = _validate_cli_args(args)
    with _scoped_path_env(data_dir, results_dir):
        if getattr(args, "allow_extended_7d_prior", False):
            from identification_7d.prior import outside_registered_7d_prior_diagnostic

            with outside_registered_7d_prior_diagnostic():
                return _run_validated(
                    args,
                    seven_d_info=seven_d_info,
                    equation_diagnostic=equation_diagnostic,
                    data_dir=data_dir,
                    results_dir=results_dir,
                    output_dir=output_dir,
                )
        return _run_validated(
            args,
            seven_d_info=seven_d_info,
            equation_diagnostic=equation_diagnostic,
            data_dir=data_dir,
            results_dir=results_dir,
            output_dir=output_dir,
        )


def _run_validated(
    args: argparse.Namespace,
    *,
    seven_d_info: dict[str, Any],
    equation_diagnostic: Any | None,
    data_dir: Path,
    results_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:

    from cccv_simulation.cccv_checkpoint import resolve_cccv_checkpoint_path
    from cccv_simulation.config import load_p2d_runtime_config
    from cccv_simulation.cccv_engine import (
        JouleMj1CCCVEngine,
        _has_non_readonly_equation_overrides,
        validate_nominal_cccv_checkpoint_provenance,
    )
    from cccv_simulation.endpoint_target import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_default_target_assembler,
        _resolve_rpt_reference,
        load_observation_qv,
    )
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from cccv_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )
    from project_paths import PROJECT_ROOT

    checkpoint_path = resolve_cccv_checkpoint_path(
        results_dir=results_dir,
        cell_id=args.cell_id,
        rpt_cycle=args.start_rpt,
        checkpoint_path=args.checkpoint_path,
    )
    checkpoint_metadata = _json(checkpoint_path)
    provenance = checkpoint_metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("checkpoint metadata lacks source provenance")
    history = str(provenance.get("protocol_code", ""))
    source_evidence = (
        _json(Path(args.source_evidence_path).expanduser().resolve())
        if args.source_evidence_path is not None
        else None
    )
    provenance_validation = validate_nominal_cccv_checkpoint_provenance(
        checkpoint_metadata,
        cell_id=args.cell_id,
        rpt_cycle=args.start_rpt,
        protocol_history=history,
        checkpoint_path=checkpoint_path,
        source_evidence=source_evidence,
    )
    conditioned_rpt100_tail = provenance_validation.get("scope") == "conditioned_rpt100_tail"
    if args.start_rpt == 100 and args.seven_d_mode == "cccv_model" and not conditioned_rpt100_tail:
        raise ValueError("RPT100 cccv_model requires a validated conditioned_rpt100_tail checkpoint")
    if args.seven_d_mode == "checkpoint":
        from identification_7d.prior import decode_li2025_7d

        checkpoint_seven_d = checkpoint_metadata.get("seven_d_log10_values")
        decode_li2025_7d(checkpoint_seven_d)
        seven_d_info = {
            "seven_d_log10": [float(value) for value in checkpoint_seven_d],
            "seven_d_role": "native_checkpoint_preserved",
            "seven_d_source": "native_checkpoint",
            "seven_d_mode": "checkpoint",
            "checkpoint_path": str(checkpoint_path),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    start_observation = load_observation_qv(
        data_dir=data_dir, cell_id=args.cell_id, rpt_cycle=args.start_rpt
    )
    m1_reference_ah, m1_reference_path = _m1_reference_capacity(
        data_dir, cell_id=args.cell_id, rpt_cycle=args.start_rpt
    )
    eleven_d_info = _explicit_eleven_d_info(args)
    mode = "draw" if args.eleven_d_selection == "draw0" else args.eleven_d_selection
    draw_count = 1 if mode == "draw" else args.eleven_d_count
    capacity_surrogate = (
        None if args.capacity_surrogate is None else Path(args.capacity_surrogate).expanduser().resolve()
    )
    rpt100_start_mode = None
    if conditioned_rpt100_tail:
        rpt100_start_mode = "p1_capacity_bisected_tail"
        coords = provenance.get("sampling_coordinates_11d")
        if not isinstance(coords, (list, tuple)) or len(coords) != 11:
            raise ValueError("conditioned RPT100 tail lacks its P1 capacity-bisected 11D coordinates")
        eleven_d_info = {
            "sampling_coordinates_11d": [float(value) for value in coords],
            "eleven_d_source": "p1_capacity_bisected_tail",
            "cell_id": args.cell_id,
            "rpt_cycle": 100,
            "checkpoint_path": str(checkpoint_path),
            "conditioned_prefix_not_simulated": True,
            "conditional_11d_replay": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        mode, draw_count, capacity_surrogate = "draw", 1, None
    eleven_d_capture: dict[str, Any] = {}
    reference = _resolve_rpt_reference(
        cell_id=args.cell_id,
        protocol_code=history,
        data_dir=data_dir,
    )
    sim_cfg, _, domain_cfg, sim_cfg_path = load_p2d_runtime_config(
        PROJECT_ROOT / DEFAULT_SIMULATION_CONFIG, root=PROJECT_ROOT
    )
    method_contract = load_nominal_rpt_method_contract(
        PROJECT_ROOT
        / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    solver_cfg = dict(sim_cfg["solver"])

    seven_d_runtime: dict[str, Any] = {}
    if conditioned_rpt100_tail and args.start_rpt == 100 and args.seven_d_mode == "cccv_model":
        from identification_7d.cccv_interval_model import (
            CCCVInterval7DEModel, MODEL_FILENAME, load_cccv_interval_7d_model,
            extract_cccv_7de_rpt100_features,
        )

        model_path = Path(args.seven_d_model_dir).expanduser().resolve() / MODEL_FILENAME
        model = load_cccv_interval_7d_model(model_path)
        if not isinstance(model, CCCVInterval7DEModel) or model.rpt100_stage2_coefficients_ah is None:
            raise ValueError(
                "RPT100 cccv_model requires a schema-v6 or schema-v7 7D-E model with calibrated rpt100_stage2"
            )
        residual = float(provenance_validation["rpt100_capacity_bisection_residual_ah"])
        q_rpt100_sim_ah = float(m1_reference_ah) + residual
        protocol_code_rpt100_200 = history[1]
        rpt100_stage1_k0 = extract_cccv_7de_rpt100_features(
            cell_id=args.cell_id, data_dir=data_dir, horizon_k=0
        )
        stage2_features_rpt100 = {
            "protocol_code": protocol_code_rpt100_200,
            "q_rpt100_sim_ah": q_rpt100_sim_ah,
        }
        k0_prediction = model.predict_rpt100_k0(
            rpt100_stage1_features=rpt100_stage1_k0,
            protocol_code=protocol_code_rpt100_200,
            q_rpt100_sim_ah=q_rpt100_sim_ah,
            m1_e0_ah=residual,
        )
        model_payload = model.to_dict()
        seven_d_info.update({
            "seven_d_log10": list(k0_prediction["seven_d_log10"]),
            "seven_d_role": "holdout_frozen_prediction_draw",
            "seven_d_source": "cccv_interval_7de_model",
            "model_path": str(model_path),
            "model_kind": model_payload["model_kind"],
            "schema_version": model_payload["schema_version"],
            "rpt100_start_mode": rpt100_start_mode,
            "rpt100_k0_prediction": dict(k0_prediction),
            "outside_registered_li2025_prior": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        })
        seven_d_runtime.update({
            "model": model,
            "m1_e0_ah": residual,
            "q_m1_ah": float(m1_reference_ah),
            "rpt100_stage1_k0_features": rpt100_stage1_k0,
            "stage2_features": stage2_features_rpt100,
            "k0_prediction": k0_prediction,
        })

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    def target_builder(checkpoint: Any, context: Any):
        nonlocal equation_diagnostic
        start_features = None
        stage1_7dc_features = None
        if args.start_rpt >= 200 and (
            args.seven_d_mode == "cccv_model"
            or args.collect_m2_probes
            or args.full_two_mode_rpt
        ):
            from identification_7d.cccv_interval_model import extract_cccv_7d_start_features

            prior_capacity_ah, prior_capacity_path = _m1_reference_capacity(
                data_dir, cell_id=args.cell_id, rpt_cycle=args.start_rpt - 100
            )
            stage_index = args.start_rpt // 100
            if len(history) != 5 or not all(code in "MDH" for code in history):
                raise ValueError("cccv_model requires the checkpoint's five-stage M/D/H history")
            protocol_code = history[stage_index]
            start_features = extract_cccv_7d_start_features(
                protocol_code=protocol_code,
                start_rpt_cycle=args.start_rpt,
                observed_capacities_ah={
                    args.start_rpt - 100: prior_capacity_ah,
                    args.start_rpt: m1_reference_ah,
                },
                mean_log10_l_sei_m=_mean_log10_negative_sei_m(context),
                accessible_wetted_fraction=float(context.boundary.accessible_fraction),
            )
            seven_d_info.update(
                start_features=start_features,
                prior_capacity_source=str(prior_capacity_path),
            )
            seven_d_runtime["stage2_features"] = start_features

        post_m1_cccv_model = None
        post_m1_cccv_model_path: Path | None = None
        if args.seven_d_mode == "cccv_model":
            from identification_7d.cccv_interval_model import (
                CCCVInterval7DBModel,
                CCCVInterval7DCModel,
                CCCVInterval7DDModel,
                CCCVInterval7DEModel,
                MODEL_FILENAME,
                load_cccv_interval_7d_model,
            )
            from cccv_simulation.cccv_engine import _checkpoint_export_diagnostic_allowed

            model_path = (
                Path(args.seven_d_model_dir).expanduser().resolve()
                / MODEL_FILENAME
            )
            model = load_cccv_interval_7d_model(model_path)
            seven_d_runtime["model"] = model
            if args.start_rpt == 100:
                if not isinstance(model, CCCVInterval7DEModel) or model.rpt100_stage2_coefficients_ah is None:
                    raise ValueError("RPT100 cccv_model requires a schema-v6 calibrated 7D-E model")
            elif isinstance(model, CCCVInterval7DBModel):
                from identification_7d.prior import decode_li2025_7d

                post_m1_cccv_model = model
                post_m1_cccv_model_path = model_path
                ckpt_seven_d = [float(v) for v in context.seven_d_log10_values]
                decode_li2025_7d(ckpt_seven_d)
                seven_d_info.update(
                    seven_d_log10=ckpt_seven_d,
                    seven_d_role="native_checkpoint_preserved",
                    seven_d_source="cccv_interval_7db_model",
                    model_path=str(model_path),
                    model_kind=model.to_dict()["model_kind"],
                    schema_version=model.to_dict()["schema_version"],
                    anchor_grid_sha256=model.to_dict()["anchor_grid_sha256"],
                    post_m1_selection_deferred=True,
                    parameter_truth_available=False,
                    verdict_emitted=False,
                )
            elif isinstance(model, (CCCVInterval7DCModel, CCCVInterval7DDModel, CCCVInterval7DEModel)):
                from identification_7d.prior import decode_li2025_7d
                from identification_7d.cccv_interval_model import extract_cccv_7dc_start_features

                post_m1_cccv_model = model
                post_m1_cccv_model_path = model_path
                stage1_7dc_features = extract_cccv_7dc_start_features(
                    cell_id=args.cell_id,
                    start_rpt_cycle=args.start_rpt,
                    data_dir=data_dir,
                    protocol_code=protocol_code,
                )
                seven_d_runtime["stage1_k0_features"] = stage1_7dc_features
                ckpt_seven_d = [float(v) for v in context.seven_d_log10_values]
                decode_li2025_7d(ckpt_seven_d)
                seven_d_info.update(
                    seven_d_log10=ckpt_seven_d,
                    seven_d_role="native_checkpoint_preserved",
                    seven_d_source=(
                        "cccv_interval_7dd_model"
                        if isinstance(model, CCCVInterval7DDModel)
                        else "cccv_interval_7de_model"
                        if isinstance(model, CCCVInterval7DEModel)
                        else "cccv_interval_7dc_model"
                    ),
                    model_path=str(model_path),
                    model_kind=model.to_dict()["model_kind"],
                    schema_version=model.to_dict()["schema_version"],
                    anchor_grid_sha256=model.to_dict()["anchor_grid_sha256"],
                    start_features_7dc=stage1_7dc_features,
                    post_m1_selection_deferred=True,
                    parameter_truth_available=False,
                    verdict_emitted=False,
                )
            else:
                prediction = model.predict(start_features)
                seven_d_info.update(
                    seven_d_log10=prediction["seven_d_log10"],
                    seven_d_role="holdout_frozen_prediction_draw",
                    seven_d_source="cccv_interval_model",
                    model_path=str(model_path),
                    candidate_grid_sha256=prediction["candidate_grid_sha256"],
                    selected_candidate_index=prediction["selected_candidate_index"],
                    predicted_residuals_ah=prediction["predicted_residuals_ah"],
                    parameter_truth_available=False,
                    verdict_emitted=False,
                )
            equation_diagnostic = _equation_diagnostic_spec(args, seven_d_info)
            if not _checkpoint_export_diagnostic_allowed(equation_diagnostic):
                raise ValueError("cccv_model requires the registered nominal frozen-mechanics path")
        assembler, _meta = _build_default_target_assembler(
            root=PROJECT_ROOT,
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=Path(sim_cfg_path),
            prior_config_path=(PROJECT_ROOT / DEFAULT_PRIOR_CONFIG).resolve(),
            cell_id=args.cell_id,
            start_rpt_cycle=args.start_rpt,
            end_rpt_cycle=args.end_rpt,
            protocol_history=history,
            seven_d_info=seven_d_info,
            eleven_d_source=(
                args.eleven_d_mode
                if args.eleven_d_mode in {"snapshot_0p1c", "conditional_sbi"}
                else "conditional_sbi"
            ),
            eleven_d_model_dir=(
                None if args.model_dir is None else Path(args.model_dir).expanduser().resolve()
            ),
            eleven_d_mode=mode,
            eleven_d_draw_count=draw_count,
            eleven_d_draw_index=0,
            eleven_d_seed=args.eleven_d_seed,
            eleven_d_capacity_surrogate=capacity_surrogate,
            eleven_d_info=eleven_d_info,
            start_observation_qv=start_observation,
            context=context,
            rpt_reference=reference,
            equation_diagnostic=equation_diagnostic,
            dry_run=False,
        )
        if isinstance(_meta.get("draw_start_11d"), Mapping):
            eleven_d_capture.clear()
            eleven_d_capture.update(dict(_meta["draw_start_11d"]))
        target = assembler(checkpoint, context)
        rpt_run_kwargs = dict(target.rpt_run_kwargs)
        rpt_run_kwargs.update(
            m1_reference_capacity_ah=m1_reference_ah,
            m1_reference_source=str(m1_reference_path),
            m1_only=bool(args.m1_only),
            publish_progress=publish_m1_progress,
        )
        replace_kwargs: dict[str, Any] = {
            "reference": {**dict(target.reference), "protocol_code": history},
            "rpt_run_kwargs": rpt_run_kwargs,
        }
        if post_m1_cccv_model is not None and post_m1_cccv_model_path is not None:
            engine_kwargs = dict(target.engine_kwargs)
            base_candidate = engine_kwargs.get("candidate")
            if base_candidate is None:
                raise ValueError("CCCV post-M1 resolver requires base endpoint candidate")

            def _resolve_post_m1_cccv_model(rpt: Mapping[str, Any]) -> dict[str, Any]:
                nonlocal equation_diagnostic
                from identification_7d.fixed_parameters import (
                    build_endpoint_fixed_parameter_candidate,
                )
                from cccv_simulation.spatial_average import corrected_spatial_averages
                from cccv_simulation.cccv_engine import _checkpoint_export_diagnostic_allowed

                gate = rpt.get("m1_gate")
                if not isinstance(gate, Mapping) or gate.get("m1_pass") is not True:
                    raise ValueError("CCCV model post-M1 selection requires a passing M1 gate")
                q_sim_m1 = gate.get("q_sim_ah")
                q_obs_m1 = gate.get("q_obs_ah")
                if not _finite_number(q_sim_m1) or not _finite_number(q_obs_m1):
                    raise ValueError("CCCV model post-M1 selection requires finite M1 capacities")
                m1_e0_ah = float(q_sim_m1) - float(q_obs_m1)
                seven_d_runtime.update(m1_e0_ah=m1_e0_ah, q_m1_ah=float(q_obs_m1))
                if isinstance(post_m1_cccv_model, (CCCVInterval7DCModel, CCCVInterval7DDModel, CCCVInterval7DEModel)):
                    if stage1_7dc_features is None or start_features is None:
                        raise ValueError("7D-C/7D-D post-M1 selection requires both causal Stage-1 and state features")
                    prediction = post_m1_cccv_model.predict(
                        stage1_7dc_features,
                        stage2_features=start_features,
                        m1_e0_ah=m1_e0_ah,
                    )
                    seven_d_runtime["k0_prediction"] = dict(prediction)
                    if isinstance(post_m1_cccv_model, (CCCVInterval7DDModel, CCCVInterval7DEModel)):
                        predicted_d_sei = float(prediction["d_sei_log10"])
                        outside_registered = bool(predicted_d_sei > -17.0)
                        seven_d_info.update(
                            seven_d_log10=list(prediction["seven_d_log10"]),
                            d_sei_log10=predicted_d_sei,
                            outside_registered_li2025_prior=outside_registered,
                        )
                        if isinstance(post_m1_cccv_model, CCCVInterval7DEModel):
                            outside_registered = bool(predicted_d_sei > -17.0)
                            if outside_registered and not bool(getattr(args, "allow_extended_7d_prior", False)):
                                raise ValueError("7D-E K0 prediction is outside the registered Li2025 prior; pass --allow-extended-7d-prior")
                            seven_d_source = "cccv_interval_7de_model"
                        else:
                            outside_registered = _check_7dd_extended_prior_opt_in(
                                prediction,
                                allow_extended_7d_prior=bool(
                                    getattr(args, "allow_extended_7d_prior", False)
                                ),
                            )
                            seven_d_source = "cccv_interval_7dd_model"
                    else:
                        outside_registered = False
                        seven_d_source = "cccv_interval_7dc_model"
                else:
                    prediction = post_m1_cccv_model.predict(start_features, m1_e0_ah=m1_e0_ah)
                    outside_registered = False
                    seven_d_source = "cccv_interval_7db_model"
                seven_d_tuple = tuple(float(v) for v in prediction["seven_d_log10"])
                seven_d_info.update(
                    d_sei_log10=prediction.get("d_sei_log10", seven_d_tuple[0]),
                    outside_registered_li2025_prior=outside_registered,
                )
                seven_d_info.update(
                    seven_d_log10=list(seven_d_tuple),
                    seven_d_role="holdout_frozen_prediction_draw",
                    seven_d_source=seven_d_source,
                    model_path=str(post_m1_cccv_model_path),
                    post_m1_selection_deferred=False,
                    post_m1_resolved=True,
                    **{
                        k: v
                        for k, v in prediction.items()
                        if k != "seven_d_log10"
                    },
                )
                resolved_diag = _equation_diagnostic_spec(args, seven_d_info)
                if not _checkpoint_export_diagnostic_allowed(
                    resolved_diag
                ):
                    raise ValueError(
                        "CCCV post-M1 candidate violates registered nominal frozen-mechanics path"
                    )
                equation_diagnostic = resolved_diag
                sei_ref_m = float(base_candidate.parameter_values["Initial SEI thickness [m]"])
                resolved_candidate = build_endpoint_fixed_parameter_candidate(
                    source_parameter_values=base_candidate.parameter_values,
                    sampling_parameter_names=tuple(target.request.sampling_parameter_names),
                    physical_parameters_by_name=dict(target.request.physical_parameters_by_name),
                    seven_d_log10_values=seven_d_tuple,
                    seven_d_role="holdout_frozen_prediction_draw",
                    sei_reference_thickness_m=sei_ref_m,
                )

                def _resolved_forward_factory(equation_diagnostic=resolved_diag):
                    with corrected_spatial_averages():
                        return JouleMj1WettedDomainForward(
                            full_parameter_values=resolved_candidate.parameter_values,
                            log10_7d_parameters=seven_d_tuple,
                            solver=solver_factory(),
                            handoff=checkpoint.pending_handoff,
                            amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
                            volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
                            max_step_duration=solver_cfg["max_step_duration"],
                            var_pts=solver_cfg["var_pts"],
                            positive_current_candidate=True,
                            material_volume_porosity_candidate=True,
                            negative_jtot_atol_a_m2=1e-10,
                            negative_jtot_atol_allow_cv=True,
                            **(
                                {"equation_diagnostic": equation_diagnostic}
                                if equation_diagnostic is not None
                                else {}
                            ),
                        )

                return {
                    "candidate": resolved_candidate,
                    "target_candidate_forward_factory": _resolved_forward_factory,
                    "equation_diagnostic": resolved_diag,
                }

            engine_kwargs["_post_m1_candidate_resolver"] = _resolve_post_m1_cccv_model
            replace_kwargs["engine_kwargs"] = engine_kwargs
        return replace(target, **replace_kwargs)

    def forward_factory(**kwargs: Any):
        return JouleMj1WettedDomainForward(**kwargs)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=False, exist_ok=False)
    m1_capture: dict[str, Any] = {}

    def publish_m1_progress(progress: Mapping[str, Any]) -> None:
        gate = progress.get("m1_gate")
        if gate is None or m1_capture:
            return
        m1_capture.update(dict(gate))
        m1_capture["batch_record"] = progress.get("current_batch_record")
        _write_json(
            output_dir / "m1_gate.json",
            {
                **m1_capture,
            },
        )

    assimilation_schedule = tuple(getattr(args, "online_assimilation_schedule", ()) or ())
    online_assimilation = bool(assimilation_schedule)
    assimilation_regime = _online_assimilation_regime(assimilation_schedule)
    assimilation_record: dict[str, Any] = {
        "assimilation_mode": assimilation_regime,
        "assimilation_cycle_k": assimilation_schedule[-1] if assimilation_schedule else 0,
        "online_assimilation_regime": assimilation_regime,
        "online_assimilation_schedule": list(assimilation_schedule),
        "max_observed_retention_cycle": (
            args.start_rpt + assimilation_schedule[-1] if assimilation_schedule else args.start_rpt
        ),
        "max_cycle_read": (
            args.start_rpt + assimilation_schedule[-1] if assimilation_schedule else None
        ),
        "inversion_law": (
            "parabolic_sei" if assimilation_regime == "online_causal_dual_k20_k50" else None
        ),
        "parabolic_sei_q0_ah": (
            0.100 if assimilation_regime == "online_causal_dual_k20_k50" else None
        ),
        "allow_extended_7d_prior": bool(getattr(args, "allow_extended_7d_prior", False)),
    }
    manifest = {
        "status": "running",
        "purpose": "joule_mj1_cccv_interval",
        "cell_id": args.cell_id,
        "start_rpt_cycle": args.start_rpt,
        "end_rpt_cycle": args.end_rpt,
        "max_cycles": args.max_cycles,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source_validation": provenance_validation,
        "protocol_history": history,
        "eleven_d_mode": args.eleven_d_mode,
        "eleven_d_selection": mode,
        "eleven_d_count": draw_count,
        "eleven_d_seed": args.eleven_d_seed,
        "capacity_surrogate": None if capacity_surrogate is None else str(capacity_surrogate),
        "draw_start_11d": None,
        "seven_d_source": seven_d_info,
        "allow_extended_7d_prior": bool(getattr(args, "allow_extended_7d_prior", False)),
        "outside_registered_li2025_prior": _outside_registered_7d_prior(seven_d_info),
        "rpt100_start_mode": rpt100_start_mode,
        **assimilation_record,
        "protocol_mode": (
            "counterfactual_cccv"
            if args.counterfactual_protocol_code is not None
            else "nominal_cccv"
        ),
        "is_counterfactual": args.counterfactual_protocol_code is not None,
        "nominal_history_matched": args.counterfactual_protocol_code is None,
        "counterfactual_protocol_code": args.counterfactual_protocol_code,
        "equation_diagnostic": (
            None if equation_diagnostic is None else equation_diagnostic.as_record()
        ),
        "equation_diagnostic_has_physics_overrides": _has_non_readonly_equation_overrides(
            equation_diagnostic
        ),
        "stress_lam_telemetry_enabled": bool(
            getattr(equation_diagnostic, "enable_stress_lam_telemetry", False)
        ),
        "diagnostic_reservoir_added": {
            "volume_m3": float(args.extra_reservoir_ul) * 1e-9,
            "lithium_mol": float(args.extra_reservoir_ul) * 1e-9 * 1000.0,
            "ec_mol": float(args.extra_reservoir_ul) * 1e-9 * 4541.0,
        },
        "model_dir": None if args.model_dir is None else str(Path(args.model_dir).resolve()),
        "m1_reference_capacity_ah": m1_reference_ah,
        "m1_reference_source": str(m1_reference_path),
        "m1_only": bool(args.m1_only),
        "simulation_config_path": str(sim_cfg_path),
        "data_dir": str(data_dir),
        "results_dir": str(results_dir),
        "output_dir": str(output_dir),
        "exact_waveform_match": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(output_dir / "run_manifest.json", manifest)
    started = time.perf_counter()
    try:
        engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
            checkpoint_path,
            cell_id=args.cell_id,
            rpt_cycle=args.start_rpt,
            protocol_history=history,
            target_builder=target_builder,
            source_evidence=source_evidence,
            forward_factory=forward_factory,
            seven_d_source=seven_d_info,
            counterfactual_protocol_code=args.counterfactual_protocol_code,
        )
        prepared = engine.post_rpt_state
        if args.seven_d_mode == "cccv_model":
            expected_7d = seven_d_info.get("seven_d_log10")
            if (
                not isinstance(expected_7d, list)
                or len(expected_7d) != 7
                or len(engine.log10_7d_parameters) != 7
                or not all(
                    math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
                    for a, b in zip(engine.log10_7d_parameters, expected_7d, strict=True)
                )
            ):
                raise RuntimeError(
                    "CCCV engine active 7D parameters do not match resolved cccv_model 7D prediction"
                )
        m1_gate_record = prepared.rpt.get("m1_gate")
        if m1_gate_record is not None:
            m1_gate_record = {
                **dict(m1_gate_record),
                "batch_record": prepared.rpt.get("capacity_observation_record"),
            }
        manifest.update(
            draw_start_11d=dict(eleven_d_capture) if eleven_d_capture else None,
            seven_d_source=seven_d_info,
            seven_d_log10=seven_d_info.get("seven_d_log10"),
            allow_extended_7d_prior=bool(getattr(args, "allow_extended_7d_prior", False)),
            outside_registered_li2025_prior=_outside_registered_7d_prior(seven_d_info),
            equation_diagnostic=(
                None if equation_diagnostic is None else equation_diagnostic.as_record()
            ),
            equation_diagnostic_has_physics_overrides=_has_non_readonly_equation_overrides(
                equation_diagnostic
            ),
            seven_d_model_dir=(
                None if args.seven_d_model_dir is None else str(Path(args.seven_d_model_dir).resolve())
            ),
        )
        _write_json(output_dir / "run_manifest.json", manifest)
        q_reload = (prepared.qv_diagnostic or {}).get("model_capacity_ah")
        q_obs_start = (
            None
            if prepared.observation_qv is None
            else float(prepared.observation_qv[-1, 0]) * 3.5
        )
        reload_error_mah = (
            None
            if q_reload is None or q_obs_start is None
            else 1000.0 * (float(q_reload) - q_obs_start)
        )
        preparation_record = {
            "status": "completed",
            "cell_id": args.cell_id,
            "rpt_cycle": args.start_rpt,
            "rpt_batches": prepared.rpt.get("accepted_batch_count"),
            "rpt_steps": prepared.rpt.get("completed_step_count"),
            "full_rpt_protocol_complete": prepared.rpt.get("full_rpt_protocol_complete"),
            "q_reload_ah": q_reload,
            "q_obs_start_ah": q_obs_start,
            "reload_error_mah": reload_error_mah,
            "qv_diagnostic": prepared.qv_diagnostic,
            "m1_gate": m1_gate_record,
            "draw_start_11d": dict(eleven_d_capture) if eleven_d_capture else None,
            "seven_d_source": seven_d_info,
            "seven_d_log10": seven_d_info.get("seven_d_log10"),
            "rpt100_start_mode": rpt100_start_mode,
            "start_features": seven_d_info.get("start_features"),
            "candidate_projection_delta": prepared.candidate_projection_delta,
            "engine_candidate_handoff_rebind": prepared.engine_candidate_handoff_rebind,
            "initialization_semantics": getattr(prepared, "initialization_semantics", None),
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        _write_json(output_dir / "preparation.json", preparation_record)
        if m1_gate_record is not None:
            _write_json(
                output_dir / "m1_gate.json",
                m1_gate_record,
            )
        if rpt100_start_mode is not None and (
            not isinstance(m1_gate_record, Mapping)
            or m1_gate_record.get("m1_pass") is not True
        ):
            report = {
                "status": "m1_gate_failed",
                "cell_id": args.cell_id,
                "start_rpt_cycle": args.start_rpt,
                "end_rpt_cycle": args.end_rpt,
                "rpt100_start_mode": rpt100_start_mode,
                "m1_gate": m1_gate_record,
                "checkpoint_source_validation": provenance_validation,
                "seven_d_source": seven_d_info,
                "seven_d_log10": seven_d_info.get("seven_d_log10"),
                "assimilation_mode": assimilation_record["assimilation_mode"],
                "assimilation_cycle_k": assimilation_record["assimilation_cycle_k"],
                "max_observed_retention_cycle": assimilation_record["max_observed_retention_cycle"],
                "completed_cycles": 0,
                "aging_cycles": 0,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
            _write_json(output_dir / "cccv_interval_report.json", report)
            manifest.update({
                "status": report["status"],
                "report_path": str(output_dir / "cccv_interval_report.json"),
                "m1_gate": m1_gate_record,
            })
            _write_json(output_dir / "run_manifest.json", manifest)
            return report
        print(
            json.dumps(
                {
                    "status": "post_rpt_prepared",
                    "cell_id": args.cell_id,
                    "rpt_cycle": args.start_rpt,
                    "q_reload_ah": q_reload,
                    "q_obs_start_ah": q_obs_start,
                    "reload_error_mah": reload_error_mah,
                    "output_dir": str(output_dir),
                },
                ensure_ascii=False,
            )
        )
        cccv_model_chain = args.seven_d_mode == "cccv_model"
        full_two_mode_terminal = args.full_two_mode_rpt or cccv_model_chain
        run_terminal_rpt = (
            args.max_cycles == args.end_rpt - args.start_rpt
            and args.counterfactual_protocol_code is None
        )
        defer_terminal_rpt = run_terminal_rpt
        terminal_checkpoint_dir = (
            output_dir / f"rpt_{args.end_rpt}_checkpoint"
            if args.full_two_mode_rpt and not cccv_model_chain
            else None
        )
        collect_m2_probes = args.collect_m2_probes or cccv_model_chain
        probe_every = 1 if collect_m2_probes else args.probe_every
        cycle_parameter_updater = None
        if online_assimilation:
            from identification_7d.cccv_interval_model import (
                CCCVInterval7DEModel, extract_cccv_7de_online_features,
                extract_cccv_7de_online_k20_features, extract_cccv_7de_rpt100_features,
            )

            schedule_by_cycle: dict[int, float] = {}
            d_sei_prev_log10: float | None = None
            assimilation_events: list[dict[str, Any]] = []
            checkpoint_set = set(assimilation_schedule)

            def _extract_update_target_dsei(update: Mapping[str, Any]) -> float:
                value = update.get("d_sei_k_log10", update.get("d_sei_k20_log10"))
                if not _finite_number(value):
                    raise ValueError("online assimilation update lacks a finite target D_sei")
                return float(value)

            def update_d_sei_after_cycle(
                live_engine: JouleMj1CCCVEngine, cycle_index: int,
                current_probe: Mapping[str, Any], all_probes: Sequence[Mapping[str, Any]],
            ) -> Mapping[str, Any] | None:
                nonlocal schedule_by_cycle, d_sei_prev_log10
                if cycle_index in checkpoint_set:
                    model = seven_d_runtime.get("model")
                    if not isinstance(model, CCCVInterval7DEModel):
                        raise TypeError("online assimilation requires CCCVInterval7DEModel")
                    p0_matches = [row for row in all_probes if row.get("cycle_index") == 0]
                    if len(p0_matches) != 1:
                        raise ValueError("online assimilation requires exactly one completed isolated P0 probe")
                    p0_probe = p0_matches[0]
                    k_probe = current_probe
                    for label, probe, expected_cycle in (("P0", p0_probe, 0), (f"P{cycle_index}", k_probe, cycle_index)):
                        if (
                            probe.get("cycle_index") != expected_cycle
                            or probe.get("status") != "completed"
                            or probe.get("main_state_isolated") is not True
                            or probe.get("branch_state_isolated") is not True
                            or not _finite_number(probe.get("capacity_ah"))
                        ):
                            raise ValueError(f"online assimilation requires a valid completed finite isolated {label} probe")
                    stage2_features = seven_d_runtime.get("stage2_features")
                    k0_prediction = seven_d_runtime.get("k0_prediction")
                    e0 = seven_d_runtime.get("m1_e0_ah")
                    q_m1 = seven_d_runtime.get("q_m1_ah")
                    if not isinstance(stage2_features, Mapping) or not isinstance(k0_prediction, Mapping):
                        raise ValueError("online assimilation lacks its resolved K0 prediction or Stage-2 features")
                    if not _finite_number(e0) or not _finite_number(q_m1):
                        raise ValueError("online assimilation requires finite M1 capacities")
                    if d_sei_prev_log10 is None:
                        d_sei_prev_log10 = float(k0_prediction["d_sei_log10"])
                    assimilation_record.setdefault("d_sei_k0_log10", float(k0_prediction["d_sei_log10"]))
                    if args.start_rpt == 100:
                        if cycle_index != 20:
                            raise ValueError("RPT100 online assimilation supports only a single K=20 checkpoint")
                        stage1_k20_features = extract_cccv_7de_rpt100_features(
                            cell_id=args.cell_id, data_dir=data_dir, horizon_k=20,
                        )
                        update = model.predict_rpt100_online_k20_update(
                            rpt100_stage1_k20_features=stage1_k20_features,
                            protocol_code=str(stage2_features["protocol_code"]),
                            q_rpt100_sim_ah=float(stage2_features["q_rpt100_sim_ah"]),
                            m1_e0_ah=float(e0), q_m1_ah=float(q_m1),
                            p0_ah=float(p0_probe["capacity_ah"]),
                            p20_ah=float(k_probe["capacity_ah"]),
                            d_sei_k0_log10=float(k0_prediction["d_sei_log10"]),
                        )
                    elif assimilation_regime == "online_causal_dual_k20_k50":
                        stage1_k_features = extract_cccv_7de_online_features(
                            cell_id=args.cell_id, start_rpt_cycle=args.start_rpt,
                            data_dir=data_dir, horizon_k=cycle_index,
                        )
                        update = model.update_at_checkpoint(
                            stage1_features=stage1_k_features,
                            stage2_features=stage2_features,
                            m1_e0_ah=float(e0),
                            q_m1_ah=float(q_m1),
                            q_probe_0_ah=float(p0_probe["capacity_ah"]),
                            q_probe_k_ah=float(k_probe["capacity_ah"]),
                            d_sei_prev_log10=d_sei_prev_log10,
                            horizon_k=cycle_index,
                            inversion_law="parabolic_sei",
                            q0_ah=model.parabolic_sei_q0_ah,
                        )
                    else:
                        if cycle_index != 20:
                            raise ValueError("online_causal_cycle_20 supports only a single K=20 checkpoint")
                        stage1_k20_features = extract_cccv_7de_online_k20_features(
                            cell_id=args.cell_id, start_rpt_cycle=args.start_rpt,
                            data_dir=data_dir, horizon_k=20,
                        )
                        update = model.predict_online_k20_update(
                            stage1_k20_features=stage1_k20_features,
                            stage2_features=stage2_features,
                            m1_e0_ah=float(e0), q_m1_ah=float(q_m1),
                            p0_ah=float(p0_probe["capacity_ah"]),
                            p20_ah=float(k_probe["capacity_ah"]),
                            d_sei_k0_log10=float(k0_prediction["d_sei_log10"]),
                        )
                    outside_registered = _check_7de_extended_prior_opt_in(
                        update,
                        allow_extended_7d_prior=bool(getattr(args, "allow_extended_7d_prior", False)),
                    )
                    schedule = update["d_sei_ramp_schedule"]
                    if not isinstance(schedule, list) or not schedule:
                        raise ValueError(f"7D-E K{cycle_index} prediction produced an empty ramp schedule")
                    schedule_by_cycle = {int(cycle): float(value) for cycle, value in schedule}
                    d_prev_before_update = float(d_sei_prev_log10)
                    d_target = _extract_update_target_dsei(update)
                    d_sei_prev_log10 = d_target
                    update_telemetry = dict(update)
                    for reserved_key in (
                        "outside_registered_li2025_prior",
                        "parameter_truth_available",
                        "verdict_emitted",
                    ):
                        update_telemetry.pop(reserved_key, None)
                    assimilation_events.append({
                        "checkpoint_k": int(cycle_index),
                        "horizon_k": int(cycle_index),
                        "inversion_law": update.get("inversion_law", "linear_7725"),
                        "predicted_delta_q_obs_k_ah": update.get(
                            "predicted_delta_q_obs_k_ah",
                            update.get("predicted_delta_q_obs_k20_ah"),
                        ),
                        "dq_0_k_mag_ah": update.get("dq_0_k_mag_ah"),
                        "b0_ah": update.get("b0_ah"),
                        "target_total_ah": update.get("target_total_ah"),
                        "target_probe_fade_mag_ah": update.get("target_probe_fade_mag_ah"),
                        "req_static_probe_fade_mag_ah": update.get("req_static_probe_fade_mag_ah"),
                        "target_delta_q_sim_ah": update.get("target_delta_q_sim_ah"),
                        "d_sei_prev_log10": d_prev_before_update,
                        "d_sei_k_log10": d_target,
                        "d_sei_ramp_schedule": schedule,
                        "saturated": update.get("saturated"),
                        "saturation_side": update.get("saturation_side"),
                        "outside_registered_li2025_prior": outside_registered,
                        "allow_extended_7d_prior": bool(getattr(args, "allow_extended_7d_prior", False)),
                    })
                    assimilation_record.update({
                        **update_telemetry,
                        "assimilation_mode": assimilation_regime,
                        "assimilation_cycle_k": int(cycle_index),
                        "max_observed_retention_cycle": args.start_rpt + int(cycle_index),
                        "allow_extended_7d_prior": bool(getattr(args, "allow_extended_7d_prior", False)),
                        "assimilation_events": [dict(event) for event in assimilation_events],
                    })
                    if assimilation_regime == "online_causal_dual_k20_k50":
                        if cycle_index == 20:
                            assimilation_record["d_sei_k20_log10"] = d_target
                        elif cycle_index == 50:
                            assimilation_record["d_sei_k50_log10"] = d_target
                    seven_d_info.update({
                        key: value for key, value in assimilation_record.items()
                        if not key.startswith("_")
                    })
                    seven_d_info["outside_registered_li2025_prior"] = outside_registered
                next_cycle = cycle_index + 1
                scheduled_d = schedule_by_cycle.get(next_cycle)
                if scheduled_d is None:
                    return None
                from identification_7d.prior import apply_li2025_7d_parameters

                updated_seven_d = (scheduled_d, *live_engine.log10_7d_parameters[1:])
                updated_parameter_values = apply_li2025_7d_parameters(
                    live_engine.parameter_values,
                    updated_seven_d,
                    allow_outside_registered_prior=bool(getattr(args, "allow_extended_7d_prior", False)),
                )
                live_engine.log10_7d_parameters = updated_seven_d
                live_engine.parameter_values = updated_parameter_values
                return {
                    "status": "updated_for_next_cycle",
                    "cycle_index": cycle_index,
                    "parameter_update_applies_at_cycle": next_cycle,
                    "log10_d_sei": scheduled_d,
                }

            cycle_parameter_updater = update_d_sei_after_cycle
        report = engine.run_cycles(
            max_cycles=args.max_cycles,
            end_rpt_cycle=args.end_rpt,
            probe_every=probe_every,
            run_terminal_rpt=run_terminal_rpt and not defer_terminal_rpt,
            full_two_mode_rpt=args.full_two_mode_rpt and not defer_terminal_rpt,
            rpt_reference=reference,
            rpt_method_contract=method_contract,
            end_observation_qv=None,
            checkpoint_dir=None,
            cycle_parameter_updater=cycle_parameter_updater,
        )
        if defer_terminal_rpt:
            if report.get("status") == "completed" and report.get("completed_cycles") == 100:
                end_observation = load_observation_qv(
                    data_dir=data_dir, cell_id=args.cell_id, rpt_cycle=args.end_rpt
                )
                terminal, terminal_checkpoint = engine.run_terminal_rpt(
                    rpt_cycle=args.end_rpt,
                    reference=reference,
                    method_contract=method_contract,
                    observation_qv=end_observation,
                    full_two_mode=full_two_mode_terminal,
                    checkpoint_dir=terminal_checkpoint_dir,
                )
                report["terminal_rpt"] = terminal
                report["terminal_checkpoint_path"] = terminal_checkpoint
                if terminal.get("status") != "completed":
                    report["status"] = "terminal_rpt_failed"
            else:
                report["terminal_rpt"] = {
                    "status": "not_run_after_incomplete_m2",
                    "full_rpt_protocol_complete": False,
                }
        if collect_m2_probes:
            report["m2_probes"] = _m2_probe_summary(report.get("capacity_probes"))
        if full_two_mode_terminal:
            report["m3_terminal"] = _m3_terminal_summary(report.get("terminal_rpt"))
            conservation_tolerances = {
                "lithium_mol": float(domain_cfg["amount_tolerance_mol"]),
                "pore_volume_m3": float(domain_cfg["volume_tolerance_m3"]),
            }
            report["conservation_tolerances"] = conservation_tolerances
            conservation_ok = _continuous_conservation_pass(
                {
                    **report,
                    "start_rpt_cycle": args.start_rpt,
                    "end_rpt_cycle": args.end_rpt,
                },
                lithium_tolerance_mol=conservation_tolerances["lithium_mol"],
                volume_tolerance_m3=conservation_tolerances["pore_volume_m3"],
            )
            report["continuous_conservation_checks_passed"] = conservation_ok
            report["joint_m1_m2_m3_pass"] = bool(
                isinstance(m1_gate_record, Mapping)
                and m1_gate_record.get("m1_pass") is True
                and (report.get("m2_probes") or {}).get("m2_pass") is True
                and report["m3_terminal"]["m3_pass"]
                and engine.post_rpt_state.rpt.get("full_rpt_protocol_complete") is True
                and not args.m1_only
                and report.get("completed_cycles") == 100
                and conservation_ok
            )
        elif args.collect_m2_probes:
            report["m2_probes"] = _m2_probe_summary(report.get("capacity_probes"))
        if hasattr(engine, "log10_7d_parameters"):
            assimilation_record["final_seven_d_log10"] = [float(value) for value in engine.log10_7d_parameters]
        report.update({
            **assimilation_record,
            "cell_id": args.cell_id,
            "start_rpt_cycle": args.start_rpt,
            "end_rpt_cycle": args.end_rpt,
            "m1_only": bool(args.m1_only),
            "m1_gate": m1_gate_record,
            "draw_start_11d": dict(eleven_d_capture) if eleven_d_capture else None,
            "checkpoint_source_validation": provenance_validation,
            "initial_post_rpt": {
                "status": engine.post_rpt_state.status,
                "rpt_batches": engine.post_rpt_state.rpt.get("accepted_batch_count"),
                "rpt_steps": engine.post_rpt_state.rpt.get("completed_step_count"),
                "full_rpt_protocol_complete": engine.post_rpt_state.rpt.get(
                    "full_rpt_protocol_complete"
                ),
                "qv_diagnostic": engine.post_rpt_state.qv_diagnostic,
                "m1_gate": m1_gate_record,
                "zero_anchor_discharge_capacity_ah": engine.post_rpt_state.zero_anchor_discharge_capacity_ah,
                "candidate_projection_delta": engine.post_rpt_state.candidate_projection_delta,
                "engine_candidate_handoff_rebind": engine.post_rpt_state.engine_candidate_handoff_rebind,
                "equation_diagnostic": (
                    None
                    if engine.post_rpt_state.equation_diagnostic is None
                    else engine.post_rpt_state.equation_diagnostic.as_record()
                ),
                "initialization_semantics": getattr(
                    engine.post_rpt_state, "initialization_semantics", None
                ),
            },
            "seven_d_source": seven_d_info,
            "seven_d_log10": seven_d_info.get("seven_d_log10"),
            "rpt100_start_mode": rpt100_start_mode,
            "seven_d_model_schema_version": seven_d_info.get("schema_version"),
            "seven_d_mode": args.seven_d_mode,
            "outside_registered_li2025_prior": _outside_registered_7d_prior(seven_d_info),
            "start_features": seven_d_info.get("start_features"),
            "roster_groups": _registered_interval_groups(args.cell_id, args.start_rpt, args.end_rpt),
            "model_training": bool(
                any(tag in {"p1_6", "dev12"} for tag in _registered_interval_groups(args.cell_id, args.start_rpt, args.end_rpt))
            ),
            "aging_cycles": report.get("completed_cycles", 0),
            "wall_time_s": time.perf_counter() - started,
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "diagnostic_reservoir_added": manifest["diagnostic_reservoir_added"],
        })
        for cycle_record in report.get("cycle_records", []):
            cycle_path = output_dir / f"m_cycle_{int(cycle_record['cycle_number'])}.json"
            _write_json(cycle_path, cycle_record)
        _write_json(output_dir / "cccv_interval_report.json", report)
        manifest.update({
            **assimilation_record,
            "status": report["status"],
            "report_path": str(output_dir / "cccv_interval_report.json"),
            "outside_registered_li2025_prior": _outside_registered_7d_prior(seven_d_info),
            "seven_d_source": seven_d_info,
        })
    except Exception as exc:
        previous_report = locals().get("report")
        report = dict(previous_report) if isinstance(previous_report, Mapping) else {}
        report.update({
            "status": "failed",
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": __import__("traceback").format_exc(),
            "cell_id": args.cell_id,
            "start_rpt_cycle": args.start_rpt,
            "end_rpt_cycle": args.end_rpt,
            "m1_only": bool(args.m1_only),
            "draw_start_11d": dict(eleven_d_capture) if eleven_d_capture else None,
            "seven_d_source": seven_d_info,
            "seven_d_log10": seven_d_info.get("seven_d_log10"),
            "seven_d_mode": args.seven_d_mode,
            "allow_extended_7d_prior": bool(getattr(args, "allow_extended_7d_prior", False)),
            "outside_registered_li2025_prior": _outside_registered_7d_prior(seven_d_info),
            **assimilation_record,
            "start_features": seven_d_info.get("start_features"),
            "roster_groups": _registered_interval_groups(args.cell_id, args.start_rpt, args.end_rpt),
            "model_training": any(
                tag in {"p1_6", "dev12"}
                for tag in _registered_interval_groups(args.cell_id, args.start_rpt, args.end_rpt)
            ),
            "checkpoint_source_validation": provenance_validation,
            "protocol_mode": (
                "counterfactual_cccv"
                if args.counterfactual_protocol_code is not None
                else "nominal_cccv"
            ),
            "is_counterfactual": args.counterfactual_protocol_code is not None,
            "nominal_history_matched": args.counterfactual_protocol_code is None,
            "counterfactual_protocol_code": args.counterfactual_protocol_code,
            "equation_diagnostic": (
                None if equation_diagnostic is None else equation_diagnostic.as_record()
            ),
            "equation_diagnostic_has_physics_overrides": _has_non_readonly_equation_overrides(
                equation_diagnostic
            ),
            "stress_lam_telemetry_enabled": bool(
                getattr(equation_diagnostic, "enable_stress_lam_telemetry", False)
            ),
            "diagnostic_reservoir_added": manifest["diagnostic_reservoir_added"],
            "wall_time_s": time.perf_counter() - started,
            "exact_waveform_match": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        })
        if m1_capture:
            report["m1_gate"] = dict(m1_capture)
            report.setdefault("aging_cycles", 0)
            report.setdefault("completed_cycles", 0)
            report.setdefault("attempted_cycles", 0)
            report.setdefault("cycle_records", [])
            if m1_capture.get("m1_pass") is not True:
                report.update(
                    status="m1_gate_failed",
                    failure_message="strict M1 capacity gate failed; stopped before remaining RPT steps and aging",
                    traceback=None,
                )
            elif args.m1_only:
                report.update(
                    status="m1_only_complete",
                    failure_message=None,
                    traceback=None,
                )
        if args.collect_m2_probes or args.seven_d_mode == "cccv_model":
            report["m2_probes"] = _m2_probe_summary(report.get("capacity_probes"))
        if args.seven_d_mode == "cccv_model" or args.full_two_mode_rpt:
            report.setdefault("m3_terminal", _m3_terminal_summary(report.get("terminal_rpt")))
            report.setdefault("joint_m1_m2_m3_pass", False)
        _write_json(output_dir / "cccv_interval_report.json", report)
        manifest.update({
            **assimilation_record,
            "draw_start_11d": dict(eleven_d_capture) if eleven_d_capture else None,
            "status": report["status"],
            "report_path": str(output_dir / "cccv_interval_report.json"),
            "outside_registered_li2025_prior": _outside_registered_7d_prior(seven_d_info),
            "seven_d_source": seven_d_info,
        })
    _write_json(output_dir / "run_manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "cell_id": args.cell_id,
                "start_rpt_cycle": args.start_rpt,
                "last_accepted_cycle": report.get("last_accepted_cycle"),
                "q_reload_ah": report.get("q_reload_ah"),
                "q_obs_start_ah": report.get("q_obs_start_ah"),
                "reload_error_mah": report.get("reload_error_mah"),
                "named_event_passed": report.get("named_event_passed"),
                "named_event_expected": report.get("named_event_expected"),
                "max_abs_li_balance_residual_mol": report.get(
                    "max_abs_li_balance_residual_mol"
                ),
                "max_abs_ec_balance_residual_mol": report.get(
                    "max_abs_ec_balance_residual_mol"
                ),
                "max_abs_pore_volume_residual_m3": report.get(
                    "max_abs_pore_volume_residual_m3"
                ),
                "terminal_rpt": report.get("terminal_rpt"),
                "m1_gate": report.get("m1_gate"),
                "aging_cycles": report.get("aging_cycles", report.get("completed_cycles")),
                "protocol_mode": report.get("protocol_mode"),
                "is_counterfactual": report.get("is_counterfactual"),
                "nominal_history_matched": report.get("nominal_history_matched"),
                "counterfactual_protocol_code": report.get("counterfactual_protocol_code"),
                "equation_diagnostic": report.get("equation_diagnostic"),
                "diagnostic_reservoir_added": manifest.get("diagnostic_reservoir_added"),
                "exact_waveform_match": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "wall_time_s": report.get("wall_time_s"),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            default=str,
        )
    )
    return report


def _roster_rows(roster: Mapping[str, Any], split_path: Path) -> tuple[dict[tuple[int, int, int], Mapping[str, Any]], set[int], list[str]]:
    intervals = roster.get("intervals")
    issues: list[str] = []
    denominator = roster.get("fixed_denominator")
    if (
        not isinstance(intervals, list) or len(intervals) != 324
        or not isinstance(denominator, Mapping)
        or denominator.get("cell_count") != 81
        or denominator.get("intervals_per_cell") != 4
        or denominator.get("interval_count") != 324
    ):
        issues.append("roster must retain all 324 intervals")
        return {}, set(), issues
    split = _json(split_path).get("cell_ids", {})
    split_by_cell = {
        int(cell_id): name
        for name in ("development", "validation", "test")
        for cell_id in split.get(name, [])
    }
    expected_test_cells = set(int(value) for value in split.get("test", []))
    if not {22, 43, 66}.issubset(expected_test_cells):
        issues.append("registered test split does not contain the sealed cells 22, 43, and 66")
    rows: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    for row in intervals:
        if not isinstance(row, Mapping):
            issues.append("roster contains a malformed interval row")
            continue
        try:
            key = _interval_key(row)
        except ValueError:
            issues.append("roster contains an invalid cell/RPT interval identity")
            continue
        if key in rows:
            issues.append(f"roster contains duplicate interval {key}")
        rows[key] = row
        if row.get("split") != split_by_cell.get(key[0]):
            issues.append(f"roster split label differs from the registered split for {key}")
    expected = {
        (cell_id, start, start + 100)
        for cell_id in split_by_cell
        for start in (100, 200, 300, 400)
    }
    if set(rows) != expected:
        issues.append("roster does not contain each registered cell's four adjacent intervals")
    for name, count in (("p1_6", 6), ("val6", 6), ("dev12", 24)):
        selected = [row for row in rows.values() if name in row.get("roster_groups", [])]
        if len(selected) != count:
            issues.append(f"roster must explicitly mark {count} intervals in {name}")
        required_split = "validation" if name == "val6" else "development"
        if any(row.get("split") != required_split for row in selected):
            issues.append(f"roster {name} labels cross the registered {required_split} split")
    test_intervals = {
        (cell_id, start, start + 100)
        for cell_id in expected_test_cells
        for start in (100, 200, 300, 400)
    }
    if any(
        key not in rows or "test" not in rows[key].get("roster_groups", [])
        for key in test_intervals
    ):
        issues.append("roster must mark all 48 test-cell intervals as test")
    return rows, expected_test_cells, issues


def _raw_m1(report: Mapping[str, Any], roster_row: Mapping[str, Any], tol_mol: float) -> dict[str, Any]:
    gate = report.get("m1_gate")
    batch = gate.get("batch_record") if isinstance(gate, Mapping) else None
    batch_info = batch.get("batch") if isinstance(batch, Mapping) else None
    forward = batch.get("forward") if isinstance(batch, Mapping) else None
    start_observation = roster_row.get("start_observation")
    q_obs = start_observation.get("endpoint_capacity_ah") if isinstance(start_observation, Mapping) else None
    q_sim = gate.get("q_sim_ah") if isinstance(gate, Mapping) else None
    raw_capacity = None
    error = None
    passed = False
    steps = forward.get("step_results") if isinstance(forward, Mapping) else None
    raw_q_sim = None
    if isinstance(steps, list) and steps:
        try:
            from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps

            capacity, _voltage, _concatenation = concatenate_cc_cv_discharge_steps(steps)
            raw_q_sim = float(capacity[-1] - capacity[0])
        except (TypeError, ValueError, KeyError):
            raw_q_sim = None
    if (
        _finite_number(raw_q_sim) and _finite_number(q_obs)
        and 0.0 < float(raw_q_sim) <= 3.5 and 0.0 < float(q_obs) <= 3.5
    ):
        error_decimal = (Decimal(str(raw_q_sim)) - Decimal(str(q_obs))) * Decimal("1000")
        error = float(error_decimal)
        batch_residual = batch.get("whole_cell_lithium_balance_residual_mol") if isinstance(batch, Mapping) else None
        tolerances = report.get("conservation_tolerances")
        volume_tolerance = (
            tolerances.get("pore_volume_m3")
            if isinstance(tolerances, Mapping) else None
        )
        events_ok = (
            isinstance(steps, list) and bool(steps)
            and all(isinstance(step, Mapping) and step.get("event_completed") is True for step in steps)
        )
        passed = bool(
            isinstance(batch, Mapping)
            and batch.get("status") == "completed"
            and batch.get("accepted_for_continuation") is True
            and isinstance(batch_info, Mapping)
            and batch_info.get("batch_index") == 0
            and batch_info.get("kind") == "full_discharge"
            and _finite_number(batch_info.get("mode_c_rate"))
            and math.isclose(float(batch_info["mode_c_rate"]), 0.1, rel_tol=0.0, abs_tol=1e-12)
            and batch_info.get("cell_id", roster_row.get("cell_id")) == roster_row.get("cell_id")
            and batch_info.get("rpt_cycle", roster_row.get("start_rpt_cycle")) == roster_row.get("start_rpt_cycle")
            and isinstance(forward, Mapping)
            and forward.get("status") == "completed"
            and _finite_number(q_sim)
            and math.isclose(float(q_sim), float(raw_q_sim), rel_tol=0.0, abs_tol=1e-12)
            and events_ok
            and isinstance(batch.get("boundary_update"), Mapping)
            and _finite_number(volume_tolerance)
            and _boundary_conservation_pass(
                batch["boundary_update"],
                amount_tolerance_mol=tol_mol,
                volume_tolerance_m3=float(volume_tolerance),
            )
            and isinstance(batch.get("dryout_observables"), Mapping)
            and batch["dryout_observables"].get("physical_state_valid") is True
            and _finite_number(batch_residual)
            and abs(float(batch_residual)) <= tol_mol
            and abs(error_decimal) < Decimal("5.0")
            and (not _finite_number(gate.get("q_obs_ah")) or math.isclose(float(gate["q_obs_ah"]), float(q_obs), rel_tol=0.0, abs_tol=1e-12))
        )
        raw_capacity = float(raw_q_sim)
    return {"q_sim_ah": raw_capacity, "q_obs_ah": float(q_obs) if _finite_number(q_obs) else None, "e0_mAh": error, "pass": passed}


def _raw_m2(report: Mapping[str, Any], start_rpt: int) -> dict[str, Any]:
    summary = report.get("m2_probes")
    raw = report.get("capacity_probes")
    if not isinstance(raw, list) and isinstance(summary, Mapping):
        raw = summary.get("probe_records")
    raw = raw if isinstance(raw, list) else []
    capacities = [row.get("capacity_ah") if isinstance(row, Mapping) else None for row in raw]
    finite = len(raw) == 101 and all(_finite_number(value) for value in capacities)
    identity_and_isolation = len(raw) == 101 and all(
        isinstance(row, Mapping)
        and row.get("cycle_index") == index
        and row.get("absolute_cycle", start_rpt + index) == start_rpt + index
        and row.get("status") == "completed"
        and row.get("fork_independent") is True
        and row.get("main_state_isolated") is True
        and row.get("branch_state_isolated") is True
        for index, row in enumerate(raw)
    )
    monotone = bool(finite and all(float(capacities[index + 1]) < float(capacities[index]) for index in range(100)))
    cached = summary.get("capacities_ah") if isinstance(summary, Mapping) else None
    cache_matches = (
        cached is None
        or (isinstance(cached, list) and len(cached) == len(capacities)
            and all(a == b for a, b in zip(cached, capacities, strict=True)))
    )
    return {
        "capacities_ah": capacities,
        "probe_count": len(raw),
        "finite_101": finite,
        "strict_monotonic_decrease": monotone,
        "isolated": identity_and_isolation,
        "raw_summary_matches": cache_matches,
        "pass": bool(finite and monotone and identity_and_isolation and cache_matches),
    }


def _raw_m3(report: Mapping[str, Any], roster_row: Mapping[str, Any], end_rpt: int) -> dict[str, Any]:
    terminal = report.get("terminal_rpt")
    terminal = terminal if isinstance(terminal, Mapping) else {}
    end_observation = roster_row.get("end_observation")
    q_obs = end_observation.get("endpoint_capacity_ah") if isinstance(end_observation, Mapping) else None
    q_sim = terminal.get("q_pred_end_ah")
    # run_terminal_rpt stores this summary from compute_0p1c_qv_summary,
    # which concatenates CC/CV and subtracts the initial cumulative capacity.
    qv = terminal.get("capacity_qv")
    raw_q_sim = qv.get("model_capacity_ah") if isinstance(qv, Mapping) else None
    error = None
    if _finite_number(raw_q_sim) and _finite_number(q_obs):
        error = _capacity_error_mah(raw_q_sim, q_obs)
    rates = terminal.get("completed_mode_rates")
    complete = bool(
        terminal.get("status") == "completed"
        and terminal.get("rpt_cycle") == end_rpt
        and terminal.get("full_rpt_protocol_complete") is True
        and isinstance(rates, list)
        and sorted(rates) == [0.1, 0.5]
        and terminal.get("completed_step_count", 0) > 0
        and _finite_number(raw_q_sim) and _finite_number(q_obs)
        and 0.0 < float(raw_q_sim) <= 3.5 and 0.0 < float(q_obs) <= 3.5
        and _finite_number(q_sim)
        and math.isclose(float(q_sim), float(raw_q_sim), rel_tol=0.0, abs_tol=1e-12)
        and (not _finite_number(terminal.get("q_obs_end_ah")) or math.isclose(float(terminal["q_obs_end_ah"]), float(q_obs), rel_tol=0.0, abs_tol=1e-6))
    )
    return {
        "q_sim_ah": float(raw_q_sim) if _finite_number(raw_q_sim) else None,
        "q_obs_ah": float(q_obs) if _finite_number(q_obs) else None,
        "e100_mAh": error,
        "pass": bool(complete and error is not None and abs(Decimal(str(raw_q_sim)) - Decimal(str(q_obs))) * Decimal("1000") < Decimal("5.0")),
    }


def _report_seven_d_source(report: Mapping[str, Any]) -> Mapping[str, Any]:
    source = report.get("seven_d_source")
    return source if isinstance(source, Mapping) else {}


def _report_uses_7de(report: Mapping[str, Any]) -> bool:
    source = _report_seven_d_source(report)
    schema_version = report.get("seven_d_model_schema_version", source.get("schema_version"))
    return (
        report.get("model_kind") == "joule_mj1_cccv_7de_online_k20_rpt100_v1"
        or schema_version in (5, 6, 7)
        or source.get("model_kind") == "joule_mj1_cccv_7de_online_k20_rpt100_v1"
        or source.get("schema_version") in (5, 6, 7)
    )


def _is_legacy_7d_report(report: Mapping[str, Any]) -> bool:
    source = _report_seven_d_source(report)
    kind = source.get("model_kind", report.get("model_kind"))
    if kind in {
        "joule_mj1_cccv_7db_continuous_dsei_v1",
        "joule_mj1_cccv_7dc_curated23_quad_u_v1",
        "joule_mj1_cccv_7dd_curated23_ext6_cubic_u_v1",
    }:
        return True
    legacy_sources = {
        "cccv_interval_model", "cccv_interval_7db_model",
        "cccv_interval_7dc_model", "cccv_interval_7dd_model",
    }
    return source.get("seven_d_source") in legacy_sources


def _valid_7de_ramp_schedule(
    schedule: Any, *, min_cycle: int, d_sei_prev: float, d_sei_target: float,
) -> list[str]:
    """Validate a bounded downward 7D-E ramp schedule against a target D_sei."""
    if not isinstance(schedule, list) or not schedule:
        return ["online verify requires a non-empty d_sei_ramp_schedule"]
    parsed: list[tuple[int, float]] = []
    for row in schedule:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return ["online verify found a malformed d_sei_ramp_schedule entry"]
        cycle, value = row
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle <= min_cycle or not _finite_number(value):
            return ["online verify found a non-finite or invalid ramp cycle/value"]
        parsed.append((cycle, float(value)))
    issues: list[str] = []
    if any(b[0] != a[0] + 1 for a, b in zip(parsed, parsed[1:])):
        issues.append("online verify requires consecutive ramp cycle numbers")
    if any(abs(b[1] - a[1]) > 0.12 + 1e-12 for a, b in zip(parsed, parsed[1:])):
        issues.append("online verify ramp exceeds 0.12 dex per cycle")
    if parsed[-1][1] != d_sei_target:
        issues.append("online verify ramp does not end at the target D_sei")
    if d_sei_target < d_sei_prev - 0.12:
        expected_count = math.ceil((d_sei_prev - d_sei_target) / 0.12)
        expected = [
            (min_cycle + 1 + index, d_sei_target if index == expected_count - 1
             else d_sei_prev + (d_sei_target - d_sei_prev) * (index + 1) / expected_count)
            for index in range(expected_count)
        ]
        if len(parsed) != len(expected) or any(
            actual_cycle != expected_cycle or not math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1e-12)
            for (actual_cycle, actual_value), (expected_cycle, expected_value) in zip(parsed, expected, strict=False)
        ):
            issues.append("online verify downward ramp length, cycle range, or linear schedule is invalid")
    elif parsed != [(min_cycle + 1, d_sei_target)]:
        issues.append("online verify non-downward update must be a single next-cycle step")
    return issues


def _dual_checkpoint_report_issues(report: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    source = _report_seven_d_source(report)
    schema_versions = [
        container[key]
        for container, key in (
            (report, "seven_d_model_schema_version"),
            (report, "schema_version"),
            (source, "schema_version"),
        )
        if key in container
    ]
    model_kind = source.get("model_kind", report.get("model_kind"))
    if (
        model_kind != "joule_mj1_cccv_7de_online_k20_rpt100_v1"
        or not schema_versions
        or any(isinstance(value, bool) or value != 7 for value in schema_versions)
    ):
        issues.append("online_causal_dual_k20_k50 verify requires a schema-v7 7D-E report")
    if report.get("assimilation_mode") != "online_causal_dual_k20_k50":
        issues.append("online_causal_dual_k20_k50 verify requires assimilation_mode='online_causal_dual_k20_k50'")
    if report.get("online_assimilation_regime") != "online_causal_dual_k20_k50":
        issues.append("online_causal_dual_k20_k50 verify requires online_assimilation_regime='online_causal_dual_k20_k50'")
    if report.get("online_assimilation_schedule") != [20, 50]:
        issues.append("online_causal_dual_k20_k50 verify requires online_assimilation_schedule=[20, 50]")
    if report.get("inversion_law") != "parabolic_sei":
        issues.append("online_causal_dual_k20_k50 verify requires inversion_law='parabolic_sei'")
    if report.get("parabolic_sei_q0_ah") != 0.100:
        issues.append("online_causal_dual_k20_k50 verify requires parabolic_sei_q0_ah=0.100")
    start = report.get("start_rpt_cycle")
    if isinstance(start, bool) or not isinstance(start, int) or start not in (200, 300, 400):
        issues.append("online_causal_dual_k20_k50 verify requires start_rpt_cycle in {200, 300, 400}")
    else:
        if report.get("max_cycle_read") != start + 50:
            issues.append("online_causal_dual_k20_k50 verify requires max_cycle_read=start_rpt_cycle+50")
        if report.get("max_observed_retention_cycle") != start + 50:
            issues.append("online_causal_dual_k20_k50 verify requires max_observed_retention_cycle=start_rpt_cycle+50")
    for key in ("d_sei_k0_log10", "d_sei_k20_log10", "d_sei_k50_log10"):
        if not _finite_number(report.get(key)):
            issues.append(f"online_causal_dual_k20_k50 verify requires finite {key}")
    events = report.get("assimilation_events")
    events_list = events if isinstance(events, list) else []
    if (
        not isinstance(events, list)
        or len(events_list) != 2
        or any(not isinstance(event, Mapping) for event in events_list)
        or [event.get("checkpoint_k") for event in events_list] != [20, 50]
    ):
        issues.append("online_causal_dual_k20_k50 verify requires assimilation_events at K=20 and K=50")
    d0 = report.get("d_sei_k0_log10")
    d20 = report.get("d_sei_k20_log10")
    d50 = report.get("d_sei_k50_log10")
    schedule = report.get("d_sei_ramp_schedule")
    event20 = next((event for event in events_list if isinstance(event, Mapping) and event.get("checkpoint_k") == 20), {})
    if _finite_number(d20) and _finite_number(d50):
        # The top-level ramp is the final K=50 ramp; the K=20 ramp lives in assimilation_events.
        issues.extend(_valid_7de_ramp_schedule(
            schedule, min_cycle=50, d_sei_prev=float(d20), d_sei_target=float(d50)
        ))
        if event20:
            issues.extend(_valid_7de_ramp_schedule(
                event20.get("d_sei_ramp_schedule"), min_cycle=20,
                d_sei_prev=float(d0) if _finite_number(d0) else float(d20), d_sei_target=float(d20),
            ))
    outside = report.get("outside_registered_li2025_prior")
    all_values = [float(value) for value in (d0, d20, d50) if _finite_number(value)]
    for sched in (schedule, event20.get("d_sei_ramp_schedule") if isinstance(event20, Mapping) else None):
        if sched and isinstance(sched, list):
            all_values.extend(
                float(row[1]) for row in sched
                if isinstance(row, (list, tuple)) and len(row) == 2 and _finite_number(row[1])
            )
    expected_outside = bool(all_values and max(all_values) > -17.0)
    if outside is not expected_outside:
        issues.append("online_causal_dual_k20_k50 verify outside_registered_li2025_prior disagrees with K0/K20/K50/ramp values")
    if expected_outside and report.get("allow_extended_7d_prior") is not True:
        issues.append("online_causal_dual_k20_k50 verify requires --allow-extended-7d-prior when any ramp value exceeds -17.0")
    return issues


def _assimilation_report_issues(report: Mapping[str, Any], requested_mode: str) -> list[str]:
    mode = report.get("assimilation_mode")
    start = report.get("start_rpt_cycle")
    if requested_mode == "open_loop":
        if mode is None:
            if not _is_legacy_7d_report(report) or _report_uses_7de(report):
                return ["missing assimilation_mode is allowed only for legacy v1/7D-B/C/D reports"]
        elif mode != "open_loop_k0":
            return [f"open_loop verify rejects assimilation_mode={mode!r}"]
        return []
    if requested_mode == "online_causal_dual_k20_k50":
        return _dual_checkpoint_report_issues(report)
    issues: list[str] = []
    if not _report_uses_7de(report):
        issues.append("online causal cycle-20 verify requires a schema-v5 7D-E report")
    if mode != "online_causal_cycle_20":
        issues.append("online verify requires assimilation_mode='online_causal_cycle_20'")
    if report.get("assimilation_cycle_k") != 20:
        issues.append("online verify requires assimilation_cycle_k=20")
    expected_max = start + 20 if isinstance(start, int) and not isinstance(start, bool) else None
    if report.get("max_observed_retention_cycle") != expected_max:
        issues.append("online verify requires max_observed_retention_cycle=start_rpt_cycle+20")
    schedule = report.get("d_sei_ramp_schedule")
    if not isinstance(schedule, list) or not schedule:
        issues.append("online verify requires a non-empty d_sei_ramp_schedule")
        return issues
    parsed: list[tuple[int, float]] = []
    for row in schedule:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            issues.append("online verify found a malformed d_sei_ramp_schedule entry")
            return issues
        cycle, value = row
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle <= 20 or not _finite_number(value):
            issues.append("online verify found a non-finite or invalid ramp cycle/value")
            return issues
        parsed.append((cycle, float(value)))
    if any(b[0] != a[0] + 1 for a, b in zip(parsed, parsed[1:])):
        issues.append("online verify requires consecutive ramp cycle numbers")
    if any(abs(b[1] - a[1]) > 0.12 + 1e-12 for a, b in zip(parsed, parsed[1:])):
        issues.append("online verify ramp exceeds 0.12 dex per cycle")
    d0, d20 = report.get("d_sei_k0_log10"), report.get("d_sei_k20_log10")
    if not _finite_number(d0) or not _finite_number(d20):
        issues.append("online verify requires finite d_sei_k0_log10 and d_sei_k20_log10")
    else:
        d0_value, d20_value = float(d0), float(d20)
        if parsed[-1][1] != d20_value:
            issues.append("online verify ramp does not end at d_sei_k20_log10")
        if d20_value < d0_value - 0.12:
            expected_count = math.ceil((d0_value - d20_value) / 0.12)
            expected = [
                (21 + index, d20_value if index == expected_count - 1
                 else d0_value + (d20_value - d0_value) * (index + 1) / expected_count)
                for index in range(expected_count)
            ]
            if len(parsed) != len(expected) or any(
                actual_cycle != expected_cycle or not math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1e-12)
                for (actual_cycle, actual_value), (expected_cycle, expected_value) in zip(parsed, expected, strict=False)
            ):
                issues.append("online verify downward ramp length, cycle range, or linear schedule is invalid")
        elif parsed != [(21, d20_value)]:
            issues.append("online verify non-downward update must be a single cycle-21 step")
        outside = bool(max(d0_value, d20_value, *(value for _, value in parsed)) > -17.0)
        if report.get("outside_registered_li2025_prior") is not outside:
            issues.append("online verify outside_registered_li2025_prior disagrees with K0/K20/ramp values")
        if outside and report.get("allow_extended_7d_prior") is not True:
            issues.append("online verify requires --allow-extended-7d-prior when any ramp value exceeds -17.0")
    return issues


def verify_interval_reports(
    *, roster_path: Path, reports_dir: Path, split_path: Path = DEFAULT_SPLIT_PATH,
    assimilation_mode: str = "open_loop",
    cohort: str | None = None,
    expected_denominator: int | None = None,
    data_access_mode: str = "strict_dev_val_only",
) -> tuple[dict[str, Any], int]:
    if assimilation_mode not in {"open_loop", "online_causal_cycle_20", "online_causal_dual_k20_k50"}:
        raise ValueError(
            "assimilation_mode must be open_loop, online_causal_cycle_20, or online_causal_dual_k20_k50"
        )
    if data_access_mode not in {"strict_dev_val_only", "allow_test_cohort"}:
        raise ValueError("data_access_mode must be strict_dev_val_only or allow_test_cohort")
    if expected_denominator is not None and (
        isinstance(expected_denominator, bool)
        or not isinstance(expected_denominator, int)
        or expected_denominator <= 0
    ):
        raise ValueError("expected_denominator must be a positive integer")
    legacy_default_cohort = cohort is None
    if cohort is None:
        cohort_names = ["p1_6", "val6"]
    else:
        cohort_names = [name.strip() for name in cohort.split(",") if name.strip()]
        if not cohort_names:
            raise ValueError("cohort must name at least one interval group")
    roster = _json(roster_path)
    rows, test_cells, issues = _roster_rows(roster, split_path)
    reports_dir = reports_dir.expanduser().resolve()
    strict_blocks_requested_test = (
        data_access_mode == "strict_dev_val_only" and "test" in cohort_names
    )
    group_members = {
        name: [key for key, row in rows.items() if name in row.get("roster_groups", [])]
        for name in cohort_names
    }
    scoring_members = list(dict.fromkeys(key for members in group_members.values() for key in members))
    selected_cohort_keys = set() if strict_blocks_requested_test else set(scoring_members)

    paths = sorted(reports_dir.rglob("cccv_interval_report.json")) if reports_dir.is_dir() else []
    report_by_interval: dict[tuple[int, int, int], list[tuple[Path, dict[str, Any]]]] = {}
    test_forward_reports = []
    assimilation_issues: list[str] = []
    for path in paths:
        try:
            report = _json(path)
            cell_id = report.get("cell_id")
            start = report.get("start_rpt_cycle")
            end = report.get("end_rpt_cycle")
            is_test_report = isinstance(cell_id, int) and not isinstance(cell_id, bool) and cell_id in test_cells
            if is_test_report:
                test_forward_reports.append(str(path))
                if data_access_mode == "strict_dev_val_only":
                    # Enforce access policy before scoring: never admit test reports into scoring under strict mode.
                    continue
            if isinstance(cell_id, bool) or not isinstance(cell_id, int) or isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
                issues.append(f"forward report lacks a valid identity: {path}")
                continue
            key = (cell_id, start, end)
            if not strict_blocks_requested_test and (legacy_default_cohort or key in selected_cohort_keys):
                for message in _assimilation_report_issues(report, assimilation_mode):
                    assimilation_issues.append(f"{message}: {path}")
            report_by_interval.setdefault(key, []).append((path, report))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"cannot read forward report {path}: {exc}")
    issues.extend(assimilation_issues)

    ledger_distribution: dict[str, int] = {}
    start_observation_distribution: dict[str, int] = {}
    end_observation_distribution: dict[str, int] = {}
    for row in rows.values():
        for name, target in (
            ("start_observation", start_observation_distribution),
            ("end_observation", end_observation_distribution),
        ):
            observation = row.get(name)
            status = str(observation.get("status", "missing_record")) if isinstance(observation, Mapping) else "missing_record"
            target[status] = target.get(status, 0) + 1
    for key in rows:
        found = report_by_interval.get(key, [])
        status = "missing_report" if not found else "duplicate_report" if len(found) > 1 else str(found[0][1].get("status", "unknown"))
        ledger_distribution[status] = ledger_distribution.get(status, 0) + 1
    total_ledger_complete = len(rows) == 324 and not any("roster" in issue for issue in issues)
    test_zero_leak = not test_forward_reports
    interval_results: dict[tuple[int, int, int], dict[str, Any]] = {}
    for key in scoring_members if not strict_blocks_requested_test else ():
        roster_row = rows[key]
        if data_access_mode == "strict_dev_val_only" and key[0] in test_cells:
            continue
        found = report_by_interval.get(key, [])
        if len(found) != 1:
            interval_results[key] = {
                "cell_id": key[0], "start_rpt_cycle": key[1], "end_rpt_cycle": key[2],
                "report_status": "missing" if not found else "duplicate",
                "m1": {"pass": False}, "m2": {"pass": False}, "m3": {"pass": False}, "joint_pass": False,
            }
            continue
        path, report = found[0]
        tolerance = report.get("conservation_tolerances", {})
        tol_mol = tolerance.get("lithium_mol") if isinstance(tolerance, Mapping) else None
        if not _finite_number(tol_mol) or float(tol_mol) <= 0:
            tol_mol = 0.0
        m1 = _raw_m1(report, roster_row, float(tol_mol))
        m2 = _raw_m2(report, key[1])
        m3 = _raw_m3(report, roster_row, key[2])
        cycles = report.get("cycle_records")
        continuous = bool(
            isinstance(tol_mol, (float, int))
            and float(tol_mol) > 0
            and isinstance(tolerance, Mapping)
            and _finite_number(tolerance.get("pore_volume_m3"))
            and float(tolerance["pore_volume_m3"]) > 0
            and _continuous_conservation_pass(
                report,
                lithium_tolerance_mol=float(tol_mol),
                volume_tolerance_m3=float(tolerance["pore_volume_m3"]),
            )
        )
        initial = report.get("initial_post_rpt")
        initial_complete = isinstance(initial, Mapping) and initial.get("full_rpt_protocol_complete") is True
        joint = bool(
            report.get("status") == "completed"
            and report.get("m1_only") is not True
            and report.get("is_counterfactual") is not True
            and report.get("protocol_mode") in (None, "nominal_cccv")
            and initial_complete
            and isinstance(cycles, list) and len(cycles) == 100
            and report.get("completed_cycles") == 100
            and report.get("last_accepted_cycle") == key[2]
            and m1["pass"] and m2["pass"] and m3["pass"] and continuous
        )
        interval_results[key] = {
            "cell_id": key[0], "start_rpt_cycle": key[1], "end_rpt_cycle": key[2],
            "report_path": str(path), "report_status": report.get("status"),
            "m1": m1, "m2": m2, "m3": m3,
            "continuous_conservation_checks_passed": continuous,
            "joint_pass": joint,
        }
    def _compact_interval(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "cell_id": item["cell_id"],
            "start_rpt_cycle": item["start_rpt_cycle"],
            "end_rpt_cycle": item["end_rpt_cycle"],
            "report_status": item["report_status"],
            "m1": item.get("m1", {}),
            "m2": {
                key: item.get("m2", {}).get(key)
                for key in ("probe_count", "finite_101", "strict_monotonic_decrease", "isolated", "pass")
            },
            "m3": item.get("m3", {}),
            "continuous_conservation_checks_passed": item.get(
                "continuous_conservation_checks_passed", False
            ),
            "joint_pass": item.get("joint_pass") is True,
        }

    def _error_distribution(errors: list[Any]) -> dict[str, Any]:
        finite = [abs(float(value)) for value in errors if _finite_number(value)]
        if not finite:
            return {"count": 0, "mae_mAh": None, "rmse_mAh": None, "max_abs_mAh": None, "lt_5_mAh": 0, "lt_10_mAh": 0}
        mae = sum(finite) / len(finite)
        rmse = math.sqrt(sum(value * value for value in finite) / len(finite))
        return {
            "count": len(finite),
            "mae_mAh": mae,
            "rmse_mAh": rmse,
            "max_abs_mAh": max(finite),
            "lt_5_mAh": sum(1 for value in finite if value < 5.0),
            "lt_10_mAh": sum(1 for value in finite if value < 10.0),
        }

    group_summaries: dict[str, Any] = {}
    for name, members in group_members.items():
        selected = [interval_results[key] for key in members if key in interval_results]
        compact = [_compact_interval(item) for item in selected]
        group_summaries[name] = {
            "interval_count": len(members),
            "m1_pass_count": sum(item.get("m1", {}).get("pass") is True for item in selected),
            "m2_pass_count": sum(item.get("m2", {}).get("pass") is True for item in selected),
            "m3_pass_count": sum(item.get("m3", {}).get("pass") is True for item in selected),
            "joint_pass_count": sum(item.get("joint_pass") is True for item in selected),
            "intervals": compact,
        }
    selected = [interval_results[key] for key in scoring_members if key in interval_results]

    per_cell_summary: dict[str, dict[str, Any]] = {}
    m1_errors: list[Any] = []
    m3_errors: list[Any] = []
    for item in selected:
        cell_id = str(item["cell_id"])
        entry = per_cell_summary.setdefault(
            cell_id,
            {"interval_count": 0, "m1_pass_count": 0, "m2_pass_count": 0, "m3_pass_count": 0, "joint_pass_count": 0},
        )
        entry["interval_count"] += 1
        entry["m1_pass_count"] += 1 if item.get("m1", {}).get("pass") is True else 0
        entry["m2_pass_count"] += 1 if item.get("m2", {}).get("pass") is True else 0
        entry["m3_pass_count"] += 1 if item.get("m3", {}).get("pass") is True else 0
        entry["joint_pass_count"] += 1 if item.get("joint_pass") is True else 0
        m1_errors.append(item.get("m1", {}).get("e0_mAh"))
        m3_errors.append(item.get("m3", {}).get("e100_mAh"))

    scoring_expected_denominator = (
        324 if legacy_default_cohort
        else expected_denominator if expected_denominator is not None else len(scoring_members)
    )
    scoring = {
        "cohort": cohort_names,
        "expected_denominator": scoring_expected_denominator,
        "interval_count": len(scoring_members),
        "reported_interval_count": sum("report_path" in item for item in selected),
        "m1_pass_count": sum(item.get("m1", {}).get("pass") is True for item in selected),
        "m2_pass_count": sum(item.get("m2", {}).get("pass") is True for item in selected),
        "m3_pass_count": sum(item.get("m3", {}).get("pass") is True for item in selected),
        "continuous_conservation_pass_count": sum(
            item.get("continuous_conservation_checks_passed") is True for item in selected
        ),
        "joint_pass_count": sum(item.get("joint_pass") is True for item in selected),
        "intervals": [_compact_interval(item) for item in selected],
        "per_cell_summary": per_cell_summary,
        "error_distribution": {
            "m1_e0_mAh": _error_distribution(m1_errors),
            "m3_e100_mAh": _error_distribution(m3_errors),
        },
    }

    if data_access_mode == "strict_dev_val_only":
        data_access_ok = test_zero_leak and "test" not in cohort_names
    else:
        data_access_ok = True
    data_access_policy = {
        "mode": data_access_mode,
        "cohort_declared": cohort_names,
        "test_reports_present": bool(test_forward_reports),
        "test_split_sealed": test_zero_leak,
        "forward_report_count": len(test_forward_reports),
        "cohort_requests_sealed_test": "test" in cohort_names,
        "data_access_ok": data_access_ok,
    }
    if strict_blocks_requested_test:
        scoring["blocked_by_data_access_policy"] = True

    if legacy_default_cohort:
        cohort_pass = all(
            group_summaries[name]["interval_count"] == 6 and group_summaries[name]["joint_pass_count"] == 6
            for name in ("p1_6", "val6")
        )
        success = cohort_pass and total_ledger_complete and test_zero_leak and not issues
    else:
        scoring_ok = (
            bool(selected)
            and len(selected) == scoring_expected_denominator
            and all(item.get("joint_pass") is True for item in selected)
        )
        success = scoring_ok and data_access_ok and not issues
    summary = {
        "status": "verified" if success else "failed",
        "groups": group_summaries,
        "fixed_denominator": {
            "expected_intervals": 324,
            "roster_intervals": len(rows),
            "ledger_complete": total_ledger_complete,
            "report_status_distribution": ledger_distribution,
            "start_observation_status_distribution": start_observation_distribution,
            "end_observation_status_distribution": end_observation_distribution,
            "report_count": len(paths),
        },
        "test_split": {
            "registered_test_cell_ids": sorted(test_cells),
            "required_examples_present": {str(cell_id): cell_id in test_cells for cell_id in (22, 43, 66)},
            "forward_report_count": len(test_forward_reports),
            "zero_forward_reports": test_zero_leak,
        },
        "data_access_policy": data_access_policy,
        "scoring": scoring,
        "issues": issues,
        "assimilation_mode_verified": assimilation_mode,
        "release_ready": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    return summary, 0 if success else 1


def _fit_contexts_from_pool(pool_dir: Path) -> list[dict[str, Any]]:
    from identification_7d.cccv_interval_model import CANDIDATE_GRID

    if not pool_dir.is_dir():
        raise FileNotFoundError(f"7D training pool directory not found: {pool_dir}")
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    paths = sorted(pool_dir.rglob("cccv_interval_report.json"))
    if not paths:
        raise ValueError("training pool contains no cccv_interval_report.json records")
    forbidden_cells = set(int(value) for value in _json(DEFAULT_SPLIT_PATH)["cell_ids"]["test"])
    for path in paths:
        report = _json(path)
        cell_id = report.get("cell_id")
        start = report.get("start_rpt_cycle")
        end = report.get("end_rpt_cycle")
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (cell_id, start, end)):
            continue
        groups = report.get("roster_groups")
        if not isinstance(groups, list):
            groups = _registered_interval_groups(cell_id, start, end)
        if "test" in groups or cell_id in forbidden_cells:
            raise ValueError(f"training pool contains a sealed test-cell report: {path}")
        if "val6" in groups:
            raise ValueError(f"training pool contains a sealed val6 report: {path}")
        if not ({"p1_6", "dev12"} & set(groups)):
            continue
        if report.get("status") != "completed" or report.get("completed_cycles") != 100 or report.get("m1_only") is True:
            raise ValueError(f"training report is not a completed 100-cycle interval: {path}")
        terminal = report.get("terminal_rpt")
        if (
            not isinstance(terminal, Mapping)
            or terminal.get("status") != "completed"
            or terminal.get("full_rpt_protocol_complete") is not True
            or sorted(terminal.get("completed_mode_rates") or []) != [0.1, 0.5]
        ):
            raise ValueError(f"training report lacks a complete terminal two-mode RPT: {path}")
        capacity_qv = terminal.get("capacity_qv")
        q_sim = capacity_qv.get("model_capacity_ah") if isinstance(capacity_qv, Mapping) else None
        q_obs = terminal.get("q_obs_end_ah")
        if not _finite_number(q_sim) or not _finite_number(q_obs):
            raise ValueError(f"training report lacks finite raw terminal capacities: {path}")
        features = report.get("start_features")
        if not isinstance(features, Mapping):
            raise ValueError(f"training report lacks start-only CCCV features: {path}")
        seven_d = report.get("seven_d_log10")
        if seven_d is None and isinstance(report.get("seven_d_source"), Mapping):
            seven_d = report["seven_d_source"].get("seven_d_log10")
        if not isinstance(seven_d, list) or len(seven_d) != 7:
            raise ValueError(f"training report lacks its raw 7D candidate: {path}")
        vector = tuple(float(value) for value in seven_d)
        try:
            candidate_index = next(
                index for index, candidate in enumerate(CANDIDATE_GRID)
                if all(math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-10) for value, expected in zip(vector, candidate, strict=True))
            )
        except StopIteration as exc:
            raise ValueError(f"training report uses a vector outside the fixed 23-point grid: {path}") from exc
        key = (cell_id, start, end)
        record = grouped.setdefault(key, {"features": dict(features), "errors_ah": {}})
        if record["features"] != dict(features):
            raise ValueError(f"start features differ across candidates for interval {key}")
        if candidate_index in record["errors_ah"]:
            raise ValueError(f"duplicate candidate {candidate_index} for interval {key}")
        record["errors_ah"][candidate_index] = (float(q_sim) - float(q_obs))
    contexts = []
    for (cell_id, start, end), row in sorted(grouped.items()):
        if len(row["errors_ah"]) != len(CANDIDATE_GRID):
            missing = sorted(set(range(len(CANDIDATE_GRID))) - set(row["errors_ah"]))
            raise ValueError(f"training interval {(cell_id, start, end)} lacks candidate outcomes {missing}")
        contexts.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start,
            "features": row["features"],
            "errors_ah": [row["errors_ah"][index] for index in range(len(CANDIDATE_GRID))],
        })
    cells = {row["cell_id"] for row in contexts}
    p1_contexts = sum("p1_6" in _registered_interval_groups(row["cell_id"], row["start_rpt_cycle"], row["start_rpt_cycle"] + 100) for row in contexts)
    dev_contexts = sum("dev12" in _registered_interval_groups(row["cell_id"], row["start_rpt_cycle"], row["start_rpt_cycle"] + 100) for row in contexts)
    if len(cells) != 18 or p1_contexts != 6 or dev_contexts != 24 or len(contexts) != 30:
        raise ValueError("final CCCV model training requires p1_6 + dev12: 18 cells and 30 contexts")
    return contexts


def _fit_7db_stage2_contexts_from_pool(
    pool_dir: Path,
    *,
    split_path: Path = DEFAULT_SPLIT_PATH,
    development_only: bool = False,
) -> list[dict[str, Any]]:
    from identification_7d.cccv_interval_model import ANCHOR_GRID_7DB

    if not pool_dir.is_dir():
        raise FileNotFoundError(f"7D-B training pool directory not found: {pool_dir}")
    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    split_ids = _json(split_path)["cell_ids"]
    if development_only:
        allowed_cells = {int(value) for value in split_ids["development"]}
        directories = [
            directory
            for pattern in ("p1_6_cell_*", "dev12_cell_*")
            for directory in pool_dir.glob(pattern)
            if (match := re.search(r"cell_(\d+)_rpt_", directory.name))
            and int(match.group(1)) in allowed_cells
            and directory.is_dir()
        ]
        paths = sorted(
            path
            for directory in directories
            for path in directory.glob("cccv_interval_report.json")
        )
    else:
        paths = sorted(pool_dir.rglob("cccv_interval_report.json"))
    if not paths:
        raise ValueError("7D-B training pool contains no eligible cccv_interval_report.json records")
    forbidden_cells = (
        set()
        if development_only
        else set(int(v) for v in split_ids["test"]) | set(int(v) for v in split_ids["validation"])
    )
    for path in paths:
        report = _json(path)
        cell_id = report.get("cell_id")
        start = report.get("start_rpt_cycle")
        end = report.get("end_rpt_cycle")
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in (cell_id, start, end)):
            continue
        groups = report.get("roster_groups")
        if not isinstance(groups, list):
            groups = _registered_interval_groups(cell_id, start, end)
        if (
            "test" in groups
            or "val6" in groups
            or "val_new12" in groups
            or cell_id in forbidden_cells
            or (development_only and cell_id not in allowed_cells)
        ):
            raise ValueError(f"7D-B training pool contains a non-development or sealed report: {path}")
        if not ({"p1_6", "dev12"} & set(groups)):
            continue
        if report.get("status") != "completed" or report.get("completed_cycles") != 100 or report.get("m1_only") is True:
            raise ValueError(f"7D-B training report is not a completed 100-cycle interval: {path}")
        m1_gate = report.get("m1_gate")
        if not isinstance(m1_gate, Mapping) or m1_gate.get("m1_pass") is not True:
            raise ValueError(f"7D-B training report lacks a passing M1 gate: {path}")
        q_sim_m1 = m1_gate.get("q_sim_ah")
        q_obs_start = m1_gate.get("q_obs_ah")
        if not _finite_number(q_sim_m1) or not _finite_number(q_obs_start):
            raise ValueError(f"7D-B training report lacks finite M1 capacities: {path}")
        terminal = report.get("terminal_rpt")
        if (
            not isinstance(terminal, Mapping)
            or terminal.get("status") != "completed"
            or terminal.get("full_rpt_protocol_complete") is not True
            or sorted(terminal.get("completed_mode_rates") or []) != [0.1, 0.5]
        ):
            raise ValueError(f"7D-B training report lacks a complete terminal two-mode RPT: {path}")
        capacity_qv = terminal.get("capacity_qv")
        q_sim_end = capacity_qv.get("model_capacity_ah") if isinstance(capacity_qv, Mapping) else None
        q_obs_end = terminal.get("q_obs_end_ah")
        if not _finite_number(q_sim_end) or not _finite_number(q_obs_end):
            raise ValueError(f"7D-B training report lacks finite terminal capacities: {path}")
        features = report.get("start_features")
        if not isinstance(features, Mapping):
            raise ValueError(f"7D-B training report lacks start-only CCCV features: {path}")
        seven_d = report.get("seven_d_log10")
        if seven_d is None and isinstance(report.get("seven_d_source"), Mapping):
            seven_d = report["seven_d_source"].get("seven_d_log10")
        if not isinstance(seven_d, list) or len(seven_d) != 7:
            raise ValueError(f"7D-B training report lacks its raw 7D anchor vector: {path}")
        vector = tuple(float(value) for value in seven_d)
        try:
            anchor_index = next(
                index for index, anchor in enumerate(ANCHOR_GRID_7DB)
                if all(math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-10) for value, expected in zip(vector, anchor, strict=True))
            )
        except StopIteration as exc:
            raise ValueError(f"7D-B training report uses a vector outside the registered 4-anchor grid: {path}") from exc
        key = (cell_id, start, end)
        record = grouped.setdefault(
            key,
            {
                "features": dict(features),
                "roster_groups": list(groups),
                "delta_q_sim_ah": {},
                "m1_e0_ah": float(q_sim_m1) - float(q_obs_start),
                "delta_q_obs_ah": float(q_obs_end) - float(q_obs_start),
            },
        )
        if record["features"] != dict(features):
            raise ValueError(f"start features differ across anchors for interval {key}")
        if record["roster_groups"] != list(groups):
            raise ValueError(f"roster groups differ across anchors for interval {key}")
        if not math.isclose(record["m1_e0_ah"], float(q_sim_m1) - float(q_obs_start), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"M1 e0 differs across anchors for interval {key}")
        if anchor_index in record["delta_q_sim_ah"]:
            raise ValueError(f"duplicate anchor {anchor_index} for interval {key}")
        record["delta_q_sim_ah"][anchor_index] = float(q_sim_end) - float(q_sim_m1)
    contexts = []
    for (cell_id, start, end), row in sorted(grouped.items()):
        if len(row["delta_q_sim_ah"]) != len(ANCHOR_GRID_7DB):
            missing = sorted(set(range(len(ANCHOR_GRID_7DB))) - set(row["delta_q_sim_ah"]))
            raise ValueError(f"7D-B training interval {(cell_id, start, end)} lacks anchor outcomes {missing}")
        contexts.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start,
            "features": row["features"],
            "roster_groups": list(row["roster_groups"]),
            "delta_q_sim_ah": [row["delta_q_sim_ah"][index] for index in range(len(ANCHOR_GRID_7DB))],
            "m1_e0_ah": row["m1_e0_ah"],
            "delta_q_obs_ah": row["delta_q_obs_ah"],
        })
    cells = {row["cell_id"] for row in contexts}
    p1_contexts = sum("p1_6" in _registered_interval_groups(row["cell_id"], row["start_rpt_cycle"], row["start_rpt_cycle"] + 100) for row in contexts)
    dev_contexts = sum("dev12" in _registered_interval_groups(row["cell_id"], row["start_rpt_cycle"], row["start_rpt_cycle"] + 100) for row in contexts)
    if len(cells) != 18 or p1_contexts != 6 or dev_contexts != 24 or len(contexts) != 30:
        raise ValueError("7D-B Stage-2 training requires p1_6 + dev12: 18 cells, 30 contexts, 120 completed anchors")
    return contexts


def _fit_7dc_stage2_contexts_from_pool(
    pool_dir: Path, *, split_path: Path = DEFAULT_SPLIT_PATH
) -> list[dict[str, Any]]:
    """Read only p1_6/dev12 simulation reports for split development cells."""
    return _fit_7db_stage2_contexts_from_pool(
        pool_dir, split_path=split_path, development_only=True
    )


def _fit_7dd_stage2_contexts_from_pool(
    pool_dir: Path, *, split_path: Path = DEFAULT_SPLIT_PATH
) -> list[dict[str, Any]]:
    """Read only the registered 18-cell pure-dev six-anchor 7D-D pool."""
    from identification_7d.cccv_interval_model import (
        ANCHOR_GRID_7DD,
        EXTENDED_ANCHOR_D_SEI_LOG10,
    )

    if not pool_dir.is_dir():
        raise FileNotFoundError(f"7D-D training pool directory not found: {pool_dir}")
    split_ids = _json(split_path)["cell_ids"]
    allowed_cells = {int(value) for value in split_ids["development"]}
    if len(allowed_cells) != 57:
        raise ValueError(f"7D-D requires 57 development cells in split, got {len(allowed_cells)}")
    expected_contexts = {
        (int(cell_id), int(start), int(end), group)
        for group, intervals in (("p1_6", DEFAULT_P1_6), ("dev12", DEFAULT_DEV12))
        for cell_id, start, end in intervals
    }
    if len(expected_contexts) != 30 or any(cell_id not in allowed_cells for cell_id, *_ in expected_contexts):
        raise ValueError("7D-D registered Stage-2 contexts must be 30 development intervals")

    directory_pattern = re.compile(
        r"(?P<group>p1_6|dev12)_cell_(?P<cell>\d+)_rpt_(?P<start>\d+)_anc_(?P<anchor>\d+)"
    )
    selected: dict[tuple[int, int, int, str, int], Path] = {}
    for pattern in ("p1_6_cell_*", "dev12_cell_*"):
        for directory in pool_dir.glob(pattern):
            if directory.is_symlink():
                raise ValueError(f"7D-D pool run directory must not be a symlink: {directory}")
            if not directory.is_dir():
                continue
            match = directory_pattern.fullmatch(directory.name)
            if match is None:
                raise ValueError(f"7D-D pool contains a malformed p1_6/dev12 run directory: {directory}")
            cell_id = int(match.group("cell"))
            if cell_id not in allowed_cells:
                continue
            start = int(match.group("start"))
            end = start + 100
            group = match.group("group")
            anchor_index = int(match.group("anchor"))
            if (cell_id, start, end, group) not in expected_contexts:
                raise ValueError(f"7D-D pool contains an unregistered development interval: {directory}")
            if not 0 <= anchor_index < len(EXTENDED_ANCHOR_D_SEI_LOG10):
                raise ValueError(f"7D-D pool contains an anchor outside anc_0..5: {directory}")
            key = (cell_id, start, end, group, anchor_index)
            if key in selected:
                raise ValueError(f"duplicate 7D-D Stage-2 run for {key}")
            selected[key] = directory / "cccv_interval_report.json"

    expected_runs = {
        (*context, anchor_index)
        for context in expected_contexts
        for anchor_index in range(len(EXTENDED_ANCHOR_D_SEI_LOG10))
    }
    if set(selected) != expected_runs:
        missing = sorted(expected_runs - set(selected))
        extra = sorted(set(selected) - expected_runs)
        raise ValueError(
            f"7D-D pool must contain exactly 180 pure-dev anc_0..5 runs; "
            f"found {len(selected)}, missing={missing[:8]}, extra={extra[:8]}"
        )

    grouped: dict[tuple[int, int, int], dict[str, Any]] = {}
    for key, path in sorted(selected.items()):
        cell_id, start, end, expected_group, anchor_index = key
        if not path.is_file():
            raise FileNotFoundError(f"7D-D pool run report is missing: {path}")
        report = _json(path)
        if report.get("cell_id") != cell_id or report.get("start_rpt_cycle") != start or report.get("end_rpt_cycle") != end:
            raise ValueError(f"7D-D pool report identity differs from its registered directory: {path}")
        groups = report.get("roster_groups")
        if not isinstance(groups, list):
            groups = _registered_interval_groups(cell_id, start, end)
        if groups != [expected_group] or ({"test", "val6", "val_new12"} & set(groups)):
            raise ValueError(f"7D-D pool report has non-pure-development cohort tags: {path}")
        if report.get("status") != "completed" or report.get("completed_cycles") != 100 or report.get("m1_only") is True:
            raise ValueError(f"7D-D training report is not a completed 100-cycle interval: {path}")
        m1_gate = report.get("m1_gate")
        if not isinstance(m1_gate, Mapping) or m1_gate.get("m1_pass") is not True:
            raise ValueError(f"7D-D training report lacks a passing M1 gate: {path}")
        q_sim_m1 = m1_gate.get("q_sim_ah")
        q_obs_start = m1_gate.get("q_obs_ah")
        if not _finite_number(q_sim_m1) or not _finite_number(q_obs_start):
            raise ValueError(f"7D-D training report lacks finite M1 capacities: {path}")
        terminal = report.get("terminal_rpt")
        if (
            not isinstance(terminal, Mapping)
            or terminal.get("status") != "completed"
            or terminal.get("full_rpt_protocol_complete") is not True
            or sorted(terminal.get("completed_mode_rates") or []) != [0.1, 0.5]
        ):
            raise ValueError(f"7D-D training report lacks a complete terminal two-mode RPT: {path}")
        capacity_qv = terminal.get("capacity_qv")
        q_sim_end = capacity_qv.get("model_capacity_ah") if isinstance(capacity_qv, Mapping) else None
        q_obs_end = terminal.get("q_obs_end_ah")
        if not _finite_number(q_sim_end) or not _finite_number(q_obs_end):
            raise ValueError(f"7D-D training report lacks finite terminal capacities: {path}")
        features = report.get("start_features")
        if not isinstance(features, Mapping):
            raise ValueError(f"7D-D training report lacks start-only CCCV features: {path}")
        seven_d = report.get("seven_d_log10")
        if seven_d is None and isinstance(report.get("seven_d_source"), Mapping):
            seven_d = report["seven_d_source"].get("seven_d_log10")
        if not isinstance(seven_d, list) or len(seven_d) != 7:
            raise ValueError(f"7D-D training report lacks its raw extended 7D anchor vector: {path}")
        vector = tuple(float(value) for value in seven_d)
        try:
            matched_anchor = next(
                index for index, anchor in enumerate(ANCHOR_GRID_7DD)
                if all(math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-10)
                       for value, expected in zip(vector, anchor, strict=True))
            )
        except StopIteration as exc:
            raise ValueError(f"7D-D training report uses a vector outside the extended six-anchor grid: {path}") from exc
        if matched_anchor != anchor_index:
            raise ValueError(f"7D-D directory anc_{anchor_index} does not match its parameter vector: {path}")
        context_key = (cell_id, start, end)
        record = grouped.setdefault(
            context_key,
            {
                "features": dict(features),
                "roster_groups": list(groups),
                "delta_q_sim_ah": {},
                "m1_e0_ah": float(q_sim_m1) - float(q_obs_start),
                "delta_q_obs_ah": float(q_obs_end) - float(q_obs_start),
            },
        )
        if record["features"] != dict(features) or record["roster_groups"] != list(groups):
            raise ValueError(f"start features or cohort tags differ across 7D-D anchors for {context_key}")
        if not math.isclose(record["m1_e0_ah"], float(q_sim_m1) - float(q_obs_start), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"M1 e0 differs across 7D-D anchors for {context_key}")
        if matched_anchor in record["delta_q_sim_ah"]:
            raise ValueError(f"duplicate 7D-D anchor {matched_anchor} for {context_key}")
        record["delta_q_sim_ah"][matched_anchor] = float(q_sim_end) - float(q_sim_m1)

    contexts = []
    for (cell_id, start, end), row in sorted(grouped.items()):
        if len(row["delta_q_sim_ah"]) != len(EXTENDED_ANCHOR_D_SEI_LOG10):
            raise ValueError(f"7D-D context {(cell_id, start, end)} lacks one or more anc_0..5 outcomes")
        contexts.append({
            "cell_id": cell_id,
            "start_rpt_cycle": start,
            "features": row["features"],
            "roster_groups": list(row["roster_groups"]),
            "delta_q_sim_ah": [row["delta_q_sim_ah"][index] for index in range(len(EXTENDED_ANCHOR_D_SEI_LOG10))],
            "m1_e0_ah": row["m1_e0_ah"],
            "delta_q_obs_ah": row["delta_q_obs_ah"],
        })
    cells = {row["cell_id"] for row in contexts}
    p1_contexts = sum(row["roster_groups"] == ["p1_6"] for row in contexts)
    dev_contexts = sum(row["roster_groups"] == ["dev12"] for row in contexts)
    if len(cells) != 18 or p1_contexts != 6 or dev_contexts != 24 or len(contexts) != 30 or len(selected) != 180:
        raise ValueError(
            "7D-D Stage-2 requires exactly 18 development cells, 30 contexts, "
            "6 p1_6 + 24 dev12 contexts, and 180 anchor runs"
        )
    return contexts


def _detect_pool_family(pool_dir: Path) -> str:
    from identification_7d.cccv_interval_model import ANCHOR_GRID_7DB, ANCHOR_GRID_7DD

    paths = sorted(pool_dir.rglob("cccv_interval_report.json"))
    if not paths:
        raise ValueError("training pool contains no cccv_interval_report.json records")
    has_7db = False
    for path in paths:
        report = _json(path)
        seven_d = report.get("seven_d_log10")
        if seven_d is None and isinstance(report.get("seven_d_source"), Mapping):
            seven_d = report["seven_d_source"].get("seven_d_log10")
        if isinstance(seven_d, list) and len(seven_d) == 7:
            vec = tuple(float(v) for v in seven_d)
            if any(
                all(
                    math.isclose(a, b, rel_tol=0.0, abs_tol=1e-10)
                    for a, b in zip(vec, ANCHOR_GRID_7DD[index], strict=True)
                )
                for index in (4, 5)
            ):
                return "7dd"
            if math.isclose(vec[0], -17.30, rel_tol=0.0, abs_tol=1e-10) and all(
                math.isclose(a, b, rel_tol=0.0, abs_tol=1e-10)
                for a, b in zip(vec, ANCHOR_GRID_7DB[2], strict=True)
            ):
                has_7db = True
    return "7db" if has_7db else "v1"


def _fit_7de_stage1_rows(
    data_dir: Path, split_path: Path, stage1_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from identification_7d.cccv_interval_model import (
        extract_cccv_7de_online_features,
        extract_cccv_7de_online_k20_features,
        extract_cccv_7de_rpt100_features,
        _read_observed_capacity,
    )

    split = _json(split_path)["cell_ids"]
    development_ids = sorted({int(value) for value in split["development"]})
    if len(development_ids) != 57:
        raise ValueError(f"7D-E requires 57 development cells, got {len(development_ids)}")
    if len(stage1_rows) != 170:
        raise ValueError("7D-E requires the fixed 57-cell / 170-interval K0 development dataset")
    k20_rows: list[dict[str, Any]] = []
    k50_rows: list[dict[str, Any]] = []
    for row in stage1_rows:
        features = extract_cccv_7de_online_k20_features(
            cell_id=int(row["cell_id"]), start_rpt_cycle=int(row["start_rpt_cycle"]),
            data_dir=data_dir, horizon_k=20,
        )
        if any(
            not math.isclose(float(features[name]), float(row["features_23"][name]), rel_tol=0.0, abs_tol=1e-12)
            for name in row["features_23"]
        ):
            raise ValueError("K20 curated23 features differ from the registered K0 extractor")
        k20_rows.append({
            "cell_id": int(row["cell_id"]), "start_rpt_cycle": int(row["start_rpt_cycle"]),
            "features": features, "target_residual_ah": float(row["target_residual_ah"]),
            "delta_q_obs_ah": float(row["delta_q_obs_ah"]),
        })
        features_k50 = extract_cccv_7de_online_features(
            cell_id=int(row["cell_id"]), start_rpt_cycle=int(row["start_rpt_cycle"]),
            data_dir=data_dir, horizon_k=50,
        )
        if any(
            not math.isclose(float(features_k50[name]), float(row["features_23"][name]), rel_tol=0.0, abs_tol=1e-12)
            for name in row["features_23"]
        ):
            raise ValueError("K50 curated23 features differ from the registered K0 extractor")
        k50_rows.append({
            "cell_id": int(row["cell_id"]), "start_rpt_cycle": int(row["start_rpt_cycle"]),
            "features": features_k50, "target_residual_ah": float(row["target_residual_ah"]),
            "delta_q_obs_ah": float(row["delta_q_obs_ah"]),
        })

    observations_dir = data_dir / "LG_MJ1" / "observations"
    rpt100_rows: list[dict[str, Any]] = []
    skipped_rpt100: list[dict[str, Any]] = []
    for cell_id in development_ids:
        q100 = _read_observed_capacity(observations_dir, cell_id=cell_id, rpt_cycle=100)
        q200 = _read_observed_capacity(observations_dir, cell_id=cell_id, rpt_cycle=200)
        if q100 is None or q200 is None:
            skipped_rpt100.append({"cell_id": cell_id, "start_rpt_cycle": 100,
                                   "end_rpt_cycle": 200, "reason": "missing_or_unencodable_observation_capacity"})
            continue
        features_k0 = extract_cccv_7de_rpt100_features(
            cell_id=cell_id, data_dir=data_dir, horizon_k=0
        )
        features_k20 = extract_cccv_7de_rpt100_features(
            cell_id=cell_id, data_dir=data_dir, horizon_k=20
        )
        rpt100_rows.append({
            "cell_id": cell_id, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
            "features_k0": features_k0, "features_k20": features_k20,
            "delta_q_obs_ah": float(q200 - q100),
        })
    if len(rpt100_rows) != 56 or [row["cell_id"] for row in skipped_rpt100] != [75]:
        raise ValueError(
            "7D-E RPT100 training requires 56 encodable development cells and only cell_75@100 skipped"
        )
    return k20_rows, k50_rows, rpt100_rows, skipped_rpt100, {
        "development_cell_ids": development_ids,
        "development_cell_count": len(development_ids),
        "stage1_k0_interval_count": len(stage1_rows),
        "stage1_k20_interval_count": len(k20_rows),
        "stage1_k50_interval_count": len(k50_rows),
        "rpt100_interval_count": len(rpt100_rows),
        "rpt100_skipped_intervals": skipped_rpt100,
        "validation_cells_read": 0,
        "test_cells_read": 0,
        "roster_json_read": False,
    }


def _fit_7de_stage2_contexts_from_pool(pool_dir: Path, *, split_path: Path) -> list[dict[str, Any]]:
    """Load only registered p1_6/dev12 dev reports; never opens roster.json."""
    import numpy as np

    from identification_7d.cccv_interval_model import (
        EXTENDED_ANCHOR_D_SEI_LOG10,
    )

    contexts = _fit_7dd_stage2_contexts_from_pool(pool_dir, split_path=split_path)
    for context in contexts:
        cell_id = int(context["cell_id"])
        start = int(context["start_rpt_cycle"])
        groups = context.get("roster_groups")
        if not isinstance(groups, list) or len(groups) != 1 or groups[0] not in {"p1_6", "dev12"}:
            raise ValueError(f"7D-E pool has an invalid pure-development group for {(cell_id, start)}")
        p0_values: list[float] = []
        p20_values: list[float] = []
        q_m1_values: list[float] = []
        for anchor_index, _anchor in enumerate(EXTENDED_ANCHOR_D_SEI_LOG10):
            run_dir = pool_dir / f"{groups[0]}_cell_{cell_id}_rpt_{start}_anc_{anchor_index}"
            report = _json(run_dir / "cccv_interval_report.json")
            probes = report.get("capacity_probes")
            m1 = report.get("m1_gate")
            if not isinstance(probes, list) or not isinstance(m1, Mapping):
                raise ValueError(f"7D-E pure-dev anchor lacks M2 probes or M1 gate: {run_dir}")
            p0_rows = [item for item in probes if isinstance(item, Mapping) and item.get("cycle_index") == 0]
            p20_rows = [item for item in probes if isinstance(item, Mapping) and item.get("cycle_index") == 20]
            p0 = p0_rows[0] if len(p0_rows) == 1 else None
            p20 = p20_rows[0] if len(p20_rows) == 1 else None
            if any(
                not isinstance(probe, Mapping)
                or probe.get("status") != "completed"
                or probe.get("main_state_isolated") is not True
                or probe.get("branch_state_isolated") is not True
                or not _finite_number(probe.get("capacity_ah"))
                for probe in (p0, p20)
            ):
                raise ValueError(f"7D-E pure-dev anchor requires completed isolated P0/P20 probes: {run_dir}")
            if not _finite_number(m1.get("q_obs_ah")):
                raise ValueError(f"7D-E pure-dev anchor lacks a finite M1 observed capacity: {run_dir}")
            p0_values.append(float(p0["capacity_ah"]))
            p20_values.append(float(p20["capacity_ah"]))
            q_m1_values.append(float(m1["q_obs_ah"]))
        if not np.allclose(q_m1_values, q_m1_values[0], rtol=0.0, atol=1e-9):
            raise ValueError(f"7D-E M1 observed capacity differs across anchors for {(cell_id, start)}")
        context["p0_ah_by_anchor"] = p0_values
        context["p20_ah_by_anchor"] = p20_values
        context["q_m1_ah"] = q_m1_values[0]
    return contexts


def _fit_7de_rpt100_stage2_anchor_pool(
    manifest_path: Path, *, split_path: Path,
) -> tuple[list[dict[str, Any]], str, list[int]]:
    """Read the sealed 5B RPT100 anchor pool, checking its pure-development roster."""
    from identification_7d.cccv_interval_model import RPT100_ANCHOR_D_SEI_LOG10

    manifest_path = manifest_path.expanduser().resolve()
    manifest = _json(manifest_path)
    expected_cells = [8, 21, 33, 47, 60, 77]
    split = _json(split_path)
    cell_ids = split.get("cell_ids")
    development_cells = cell_ids.get("development") if isinstance(cell_ids, Mapping) else None
    validation_cells = cell_ids.get("validation") if isinstance(cell_ids, Mapping) else None
    test_cells = cell_ids.get("test") if isinstance(cell_ids, Mapping) else None
    development = {int(value) for value in development_cells or ()}
    validation = {int(value) for value in validation_cells or ()}
    test = {int(value) for value in test_cells or ()}
    if (
        manifest.get("purpose") != "Wave 5 Scheme 5B pure-dev 6x4 RPT100->200 Stage-2 domain-anchor calibration pool (registered Li2025 prior [-18.25, -17.00])"
        or manifest.get("anchor_d_sei_log10") != list(RPT100_ANCHOR_D_SEI_LOG10)
        or manifest.get("development_cells") != expected_cells
        or manifest.get("dev_cells_only") is not True
        or manifest.get("validation_cells_read") != 0
        or manifest.get("test_cells_read") != 0
        or not set(expected_cells).issubset(development)
        or set(expected_cells) & (validation | test)
    ):
        raise ValueError("RPT100 Stage-2 anchor-pool manifest is not the registered pure-development 5B pool")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != len(expected_cells) * len(RPT100_ANCHOR_D_SEI_LOG10):
        raise ValueError("RPT100 Stage-2 anchor-pool manifest must contain exactly 24 tasks")
    task_keys: set[tuple[int, int]] = set()
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task, Mapping):
            raise ValueError("RPT100 Stage-2 anchor-pool task must be an object")
        cell_id = task.get("cell_id")
        anchor_index = task.get("anchor_index")
        if (
            isinstance(cell_id, bool) or not isinstance(cell_id, int)
            or isinstance(anchor_index, bool) or not isinstance(anchor_index, int)
            or not 0 <= anchor_index < len(RPT100_ANCHOR_D_SEI_LOG10)
            or cell_id not in expected_cells
            or (cell_id, anchor_index) in task_keys
            or task.get("start_rpt") != 100 or task.get("end_rpt") != 200
            or float(task.get("d_sei_log10")) != RPT100_ANCHOR_D_SEI_LOG10[anchor_index]
        ):
            raise ValueError("RPT100 Stage-2 anchor-pool task identity is invalid")
        task_keys.add((cell_id, anchor_index))
        summary_path = Path(str(task.get("output_dir", ""))).expanduser().resolve() / "rpt100_anchor_summary.json"
        summary = _json(summary_path)
        if (
            summary.get("status") != "completed"
            or summary.get("cell_id") != cell_id
            or summary.get("start_rpt_cycle") != 100
            or summary.get("end_rpt_cycle") != 200
            or summary.get("anchor_index") != anchor_index
            or float(summary.get("d_sei_log10")) != RPT100_ANCHOR_D_SEI_LOG10[anchor_index]
            or summary.get("dev_cells_only") is not True
            or summary.get("validation_cells_read") != 0
            or summary.get("test_cells_read") != 0
            or summary.get("continuous_conservation_checks_passed") is not True
            or not isinstance(summary.get("m2"), Mapping)
            or summary["m2"].get("pass") is not True
        ):
            raise ValueError(f"RPT100 Stage-2 anchor summary is not a completed pure-dev run: {summary_path}")
        rows.append({
            "cell_id": int(cell_id),
            "d_sei_log10": float(summary["d_sei_log10"]),
            "protocol_code": str(summary["protocol_code"]),
            "q_rpt100_sim_ah": float(summary["q_rpt100_sim_ah"]),
            "delta_q_sim_ah": float(summary["delta_q_sim_ah"]),
            "alpha_k20_net": float(summary["alpha_20_net"]),
        })
    expected_keys = {
        (cell_id, anchor_index)
        for cell_id in expected_cells
        for anchor_index in range(len(RPT100_ANCHOR_D_SEI_LOG10))
    }
    if task_keys != expected_keys:
        raise ValueError("RPT100 Stage-2 anchor-pool task grid is incomplete")
    return rows, hashlib.sha256(manifest_path.read_bytes()).hexdigest(), expected_cells


def _evaluate_7de_stage1_loo(
    stage1_rows: list[dict[str, Any]], k20_rows: list[dict[str, Any]],
    k50_rows: list[dict[str, Any]], rpt100_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    import numpy as np

    from identification_7d.cccv_interval_model import (
        STAGE1_7DC_FEATURE_NAMES, STAGE1_7DE_ONLINE_FEATURE_NAMES,
        STAGE1_7DE_ONLINE_K50_FEATURE_NAMES,
        STAGE1_7DE_RPT100_K0_FEATURE_NAMES, STAGE1_7DE_RPT100_K20_FEATURE_NAMES,
        NOMINAL_CAPACITY_AH, _fit_stage1_7dc_extra_trees, _stage1_7dc_feature_vector,
        _feature_vector_named, _fit_ridge_et_stack_json, _fit_extra_trees_json,
        _predict_extra_trees_scalar, _predict_ridge_json, _predict_extra_trees_json,
        _error_metrics_mah,
    )

    cell_ids = sorted({int(row["cell_id"]) for row in stage1_rows})
    errors: dict[str, list[float]] = {key: [] for key in ("k0", "k20", "k50", "rpt100_k0", "rpt100_k20")}
    error_cells: dict[str, list[int]] = {key: [] for key in errors}
    records: dict[str, list[dict[str, Any]]] = {key: [] for key in errors}
    fold_summaries: dict[str, list[dict[str, Any]]] = {key: [] for key in errors}
    matrix_k20 = np.vstack([_feature_vector_named(row["features"], STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20") for row in k20_rows])
    target_k20 = np.asarray([float(row["target_residual_ah"]) for row in k20_rows], dtype=np.float64)
    groups_k20 = np.asarray([int(row["cell_id"]) for row in k20_rows], dtype=np.int64)
    k20_by_key = {(int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in k20_rows}
    matrix_k50 = np.vstack([_feature_vector_named(row["features"], STAGE1_7DE_ONLINE_K50_FEATURE_NAMES, "K50") for row in k50_rows])
    target_k50 = np.asarray([float(row["target_residual_ah"]) for row in k50_rows], dtype=np.float64)
    groups_k50 = np.asarray([int(row["cell_id"]) for row in k50_rows], dtype=np.int64)
    rpt0_X = np.vstack([_feature_vector_named(row["features_k0"], STAGE1_7DE_RPT100_K0_FEATURE_NAMES, "RPT100 K0") for row in rpt100_rows])
    rpt20_X = np.vstack([_feature_vector_named(row["features_k20"], STAGE1_7DE_RPT100_K20_FEATURE_NAMES, "RPT100 K20") for row in rpt100_rows])
    rpt_y = np.asarray([float(row["delta_q_obs_ah"]) for row in rpt100_rows], dtype=np.float64)
    rpt_cells = np.asarray([int(row["cell_id"]) for row in rpt100_rows], dtype=np.int64)

    for heldout in cell_ids:
        train0 = [row for row in stage1_rows if int(row["cell_id"]) != heldout]
        valid0 = [row for row in stage1_rows if int(row["cell_id"]) == heldout]
        payload0, select0 = _fit_stage1_7dc_extra_trees(train0)
        for row in valid0:
            x = _stage1_7dc_feature_vector(row["features_23"])
            residual = _predict_extra_trees_scalar(payload0, x)
            prior_fade = x[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            prediction = float(residual - prior_fade)
            error = (prediction - float(row["delta_q_obs_ah"])) * 1000.0
            errors["k0"].append(error); error_cells["k0"].append(heldout)
            records["k0"].append({"cell_id": heldout, "start_rpt_cycle": row["start_rpt_cycle"],
                                  "actual_delta_q_obs_ah": row["delta_q_obs_ah"],
                                  "predicted_delta_q_obs_ah": prediction, "error_mAh": error})
        fold_summaries["k0"].append({"heldout_cell_id": heldout, "training_cell_count": len(set(r["cell_id"] for r in train0)),
                                     "selected_params": dict(select0["selected_params"])})

        train_idx = groups_k20 != heldout
        valid_rows = [row for row in k20_rows if int(row["cell_id"]) == heldout]
        stack, stack_meta = _fit_ridge_et_stack_json(
            matrix_k20[train_idx], target_k20[train_idx], groups_k20[train_idx], STAGE1_7DE_ONLINE_FEATURE_NAMES
        )
        for row in valid_rows:
            x = _feature_vector_named(row["features"], STAGE1_7DE_ONLINE_FEATURE_NAMES, "K20")
            residual = _predict_ridge_json(stack["ridge"], x) + _predict_extra_trees_json(stack["residual_extra_trees"], x)
            prior_fade = x[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            prediction = float(residual - prior_fade)
            error = (prediction - float(row["delta_q_obs_ah"])) * 1000.0
            errors["k20"].append(error); error_cells["k20"].append(heldout)
            records["k20"].append({"cell_id": heldout, "start_rpt_cycle": row["start_rpt_cycle"],
                                   "actual_delta_q_obs_ah": row["delta_q_obs_ah"],
                                   "predicted_delta_q_obs_ah": prediction, "error_mAh": error})
        fold_summaries["k20"].append({"heldout_cell_id": heldout, "training_cell_count": int(len(np.unique(groups_k20[train_idx]))),
                                      "selected_params": stack_meta["linear_params"]["selected_params"],
                                      "residual_extra_trees": stack_meta["tree_params"]["selected_params"]})

        train_k50 = groups_k50 != heldout
        valid_k50 = [row for row in k50_rows if int(row["cell_id"]) == heldout]
        stack50, stack50_meta = _fit_ridge_et_stack_json(
            matrix_k50[train_k50], target_k50[train_k50], groups_k50[train_k50], STAGE1_7DE_ONLINE_K50_FEATURE_NAMES
        )
        for row in valid_k50:
            x = _feature_vector_named(row["features"], STAGE1_7DE_ONLINE_K50_FEATURE_NAMES, "K50")
            residual = _predict_ridge_json(stack50["ridge"], x) + _predict_extra_trees_json(stack50["residual_extra_trees"], x)
            prior_fade = x[STAGE1_7DC_FEATURE_NAMES.index("prior_fade_rate")] * NOMINAL_CAPACITY_AH
            prediction = float(residual - prior_fade)
            error = (prediction - float(row["delta_q_obs_ah"])) * 1000.0
            errors["k50"].append(error); error_cells["k50"].append(heldout)
            records["k50"].append({"cell_id": heldout, "start_rpt_cycle": row["start_rpt_cycle"],
                                   "actual_delta_q_obs_ah": row["delta_q_obs_ah"],
                                   "predicted_delta_q_obs_ah": prediction, "error_mAh": error})
        fold_summaries["k50"].append({"heldout_cell_id": heldout, "training_cell_count": int(len(np.unique(groups_k50[train_k50]))),
                                      "selected_params": stack50_meta["linear_params"]["selected_params"],
                                      "residual_extra_trees": stack50_meta["tree_params"]["selected_params"]})

        train_rpt = rpt_cells != heldout
        valid_rpt = np.flatnonzero(rpt_cells == heldout)
        if not len(valid_rpt):
            continue
        for key, matrix, names in (("rpt100_k0", rpt0_X, STAGE1_7DE_RPT100_K0_FEATURE_NAMES),
                                   ("rpt100_k20", rpt20_X, STAGE1_7DE_RPT100_K20_FEATURE_NAMES)):
            payload, meta = _fit_extra_trees_json(matrix[train_rpt], rpt_y[train_rpt], rpt_cells[train_rpt], names)
            for index in valid_rpt:
                prediction = _predict_extra_trees_json(payload, matrix[index])
                error = (prediction - float(rpt_y[index])) * 1000.0
                errors[key].append(error); error_cells[key].append(heldout)
                row = rpt100_rows[int(index)]
                records[key].append({"cell_id": heldout, "start_rpt_cycle": 100,
                                     "actual_delta_q_obs_ah": float(rpt_y[index]),
                                     "predicted_delta_q_obs_ah": prediction, "error_mAh": error})
            fold_summaries[key].append({"heldout_cell_id": heldout,
                                        "training_cell_count": int(len(np.unique(rpt_cells[train_rpt]))),
                                        "selected_params": dict(meta["selected_params"])})
    return {
        "k0": {**_error_metrics_mah(errors["k0"], error_cells["k0"]), "cell_count": len(cell_ids),
               "interval_count": len(records["k0"]), "folds": fold_summaries["k0"], "contexts": records["k0"]},
        "k20": {**_error_metrics_mah(errors["k20"], error_cells["k20"]), "cell_count": len(cell_ids),
                "interval_count": len(records["k20"]), "folds": fold_summaries["k20"], "contexts": records["k20"]},
        "k50": {**_error_metrics_mah(errors["k50"], error_cells["k50"]), "cell_count": len(cell_ids),
                "interval_count": len(records["k50"]), "folds": fold_summaries["k50"], "contexts": records["k50"]},
        "rpt100_k0": {**_error_metrics_mah(errors["rpt100_k0"], error_cells["rpt100_k0"]),
                      "cell_count": len(set(error_cells["rpt100_k0"])), "interval_count": len(records["rpt100_k0"]),
                      "folds": fold_summaries["rpt100_k0"], "contexts": records["rpt100_k0"]},
        "rpt100_k20": {**_error_metrics_mah(errors["rpt100_k20"], error_cells["rpt100_k20"]),
                       "cell_count": len(set(error_cells["rpt100_k20"])), "interval_count": len(records["rpt100_k20"]),
                       "folds": fold_summaries["rpt100_k20"], "contexts": records["rpt100_k20"]},
    }


def _fit_7de_model_family(
    *, pool_dir: Path, model_out: Path, report_out: Path, loo_models_dir: Path | None,
    data_dir: Path, split_path: Path, rpt100_anchor_pool_manifest: Path | None = None,
) -> dict[str, Any]:
    import numpy as np

    from identification_7d.cccv_interval_model import (
        ANCHOR_GRID_7DD_SHA256, EXTENDED_ANCHOR_D_SEI_LOG10,
        RPT100_ANCHOR_D_SEI_LOG10, RPT100_STAGE2_LAMBDA,
        CCCVInterval7DEModel, MODEL_KIND_7DE, _error_metrics_mah,
        _normalize_rpt100_stage2_anchor_rows, _rpt100_cubic_design_row,
        extended_dsei_log10_to_u,
        load_development_experimental_fade_dataset_7dc,
    )

    if model_out.exists() or report_out.exists():
        raise FileExistsError("refusing to overwrite 7D-E model or fit report")
    if loo_models_dir is not None and loo_models_dir.exists():
        raise FileExistsError(f"refusing to overwrite 7D-E LOO model directory: {loo_models_dir}")
    base_data = load_development_experimental_fade_dataset_7dc(data_dir, split_path=split_path)
    stage1_rows = base_data["rows"]
    k20_rows, k50_rows, rpt100_rows, skipped_rpt100, read_scope = _fit_7de_stage1_rows(data_dir, split_path, stage1_rows)
    rpt100_k0_fit_rows = [
        {"cell_id": row["cell_id"], "start_rpt_cycle": 100, "features": row["features_k0"],
         "delta_q_obs_ah": row["delta_q_obs_ah"]}
        for row in rpt100_rows
    ]
    rpt100_k20_fit_rows = [
        {"cell_id": row["cell_id"], "start_rpt_cycle": 100, "features": row["features_k20"],
         "delta_q_obs_ah": row["delta_q_obs_ah"]}
        for row in rpt100_rows
    ]
    stage2_contexts = _fit_7de_stage2_contexts_from_pool(pool_dir, split_path=split_path)
    if len(stage2_contexts) != 30 or len({int(row["cell_id"]) for row in stage2_contexts}) != 18:
        raise ValueError("7D-E Stage-2 pool must contain 30 contexts across 18 pure-development cells")
    stage1_keys = {(int(row["cell_id"]), int(row["start_rpt_cycle"])) for row in stage1_rows}
    if any((int(row["cell_id"]), int(row["start_rpt_cycle"])) not in stage1_keys for row in stage2_contexts):
        raise ValueError("7D-E Stage-2 context is absent from the development Stage-1 dataset")

    stage1_loo = _evaluate_7de_stage1_loo(stage1_rows, k20_rows, k50_rows, rpt100_rows)
    rpt100_anchor_rows: list[dict[str, Any]] = []
    rpt100_anchor_pool_sha256: str | None = None
    rpt100_anchor_cells: list[int] = []
    if rpt100_anchor_pool_manifest is not None:
        rpt100_anchor_rows, rpt100_anchor_pool_sha256, rpt100_anchor_cells = (
            _fit_7de_rpt100_stage2_anchor_pool(
                rpt100_anchor_pool_manifest, split_path=split_path
            )
        )
    model = CCCVInterval7DEModel.fit(
        stage1_rows, k20_rows, rpt100_k0_fit_rows, rpt100_k20_fit_rows, stage2_contexts,
        rpt100_stage2_anchor_rows=rpt100_anchor_rows,
        rpt100_stage2_anchor_pool_sha256=rpt100_anchor_pool_sha256,
        include_k50=True,
        stage1_k50_rows=k50_rows,
    )
    stage2_cells = sorted({int(row["cell_id"]) for row in stage2_contexts})
    stage1_by_key = {(int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in stage1_rows}
    k20_by_key = {(int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in k20_rows}
    k50_by_key = {(int(row["cell_id"]), int(row["start_rpt_cycle"])): row for row in k50_rows}
    anchor_us = np.asarray([extended_dsei_log10_to_u(value) for value in EXTENDED_ANCHOR_D_SEI_LOG10], dtype=np.float64)
    stage2_proxy_errors: list[float] = []
    stage2_proxy_cells: list[int] = []
    stage2_proxy_contexts: list[dict[str, Any]] = []
    strict_records: dict[str, list[dict[str, Any]]] = {"k0": [], "k20": []}
    strict_errors: dict[str, list[float]] = {"k0": [], "k20": []}
    strict_error_cells: dict[str, list[int]] = {"k0": [], "k20": []}
    strict_folds: dict[str, list[dict[str, Any]]] = {"k0": [], "k20": []}
    loo_model_paths: dict[str, str] = {}
    rpt100_stage2_loo_errors: list[float] = []
    rpt100_stage2_loo_cells: list[int] = []
    rpt100_stage2_loo_folds: list[dict[str, Any]] = []
    for heldout in stage2_cells:
        fold_rpt100_anchors = [
            row for row in rpt100_anchor_rows if int(row["cell_id"]) != heldout
        ] if heldout in rpt100_anchor_cells else []
        fold_model = CCCVInterval7DEModel.fit(
            [row for row in stage1_rows if int(row["cell_id"]) != heldout],
            [row for row in k20_rows if int(row["cell_id"]) != heldout],
            [row for row in rpt100_k0_fit_rows if int(row["cell_id"]) != heldout],
            [row for row in rpt100_k20_fit_rows if int(row["cell_id"]) != heldout],
            [row for row in stage2_contexts if int(row["cell_id"]) != heldout],
            rpt100_stage2_anchor_rows=fold_rpt100_anchors,
            rpt100_stage2_anchor_pool_sha256=(
                rpt100_anchor_pool_sha256 if fold_rpt100_anchors else None
            ),
            include_k50=True,
            stage1_k50_rows=[row for row in k50_rows if int(row["cell_id"]) != heldout],
        )
        if heldout in fold_model.stage1_training_cell_ids or heldout in fold_model.stage1_rpt100_training_cell_ids or heldout in fold_model.stage2_training_cell_ids:
            raise RuntimeError(f"7D-E strict double-LOO included held-out cell {heldout}")
        if loo_models_dir is not None:
            fold_path = loo_models_dir / f"cell_{heldout}" / model_out.name
            fold_model.save(fold_path)
            loo_model_paths[str(heldout)] = str(fold_path)
        if heldout in rpt100_anchor_cells:
            holdout_rows = [row for row in rpt100_anchor_rows if int(row["cell_id"]) == heldout]
            normalized_holdout_rows = _normalize_rpt100_stage2_anchor_rows(holdout_rows)
            errors = []
            for row in normalized_holdout_rows:
                u = (float(row["d_sei_log10"]) - RPT100_ANCHOR_D_SEI_LOG10[0]) / (
                    RPT100_ANCHOR_D_SEI_LOG10[-1] - RPT100_ANCHOR_D_SEI_LOG10[0]
                )
                design = _rpt100_cubic_design_row(
                    u, str(row["protocol_code"]), float(row["q_rpt100_sim_ah"])
                )
                predicted = float(np.dot(fold_model.rpt100_stage2_coefficients_ah, design))
                error_mah = 1000.0 * (predicted - float(row["target"]))
                errors.append(error_mah)
                rpt100_stage2_loo_errors.append(error_mah)
                rpt100_stage2_loo_cells.append(heldout)
            rpt100_stage2_loo_folds.append({
                "heldout_cell_id": heldout,
                "training_cell_ids": list(fold_model.rpt100_stage2_training_cell_ids),
                "training_anchor_count": 4 * len(fold_model.rpt100_stage2_training_cell_ids),
                "heldout_anchor_count": len(errors),
                "mean_absolute_error_mah": float(np.mean(np.abs(errors))),
                "errors_mah": errors,
            })
        context_rows = [row for row in stage2_contexts if int(row["cell_id"]) == heldout]
        fold_records: dict[str, list[dict[str, Any]]] = {"k0": [], "k20": []}
        for context in context_rows:
            key = (heldout, int(context["start_rpt_cycle"]))
            s1 = stage1_by_key[key]
            online = k20_by_key[key]
            features = s1["features_23"]
            x2 = context["features"]
            actual = np.asarray(context["delta_q_sim_ah"], dtype=np.float64)
            predicted_anchors = np.asarray(fold_model.predict_stage2_delta_q_sim_ah(x2, u=anchor_us), dtype=np.float64)
            proxy_mae = float(np.mean(np.abs(predicted_anchors - actual)) * 1000.0)
            stage2_proxy_errors.append(proxy_mae); stage2_proxy_cells.append(heldout)
            proxy_record = {"cell_id": heldout, "start_rpt_cycle": key[1],
                            "stage2_proxy_6_anchor_mae_mAh": proxy_mae,
                            "actual_delta_q_sim_ah": actual.tolist(),
                            "predicted_delta_q_sim_ah": predicted_anchors.tolist()}
            stage2_proxy_contexts.append(proxy_record)
            pred0 = fold_model.predict(features, stage2_features=x2, m1_e0_ah=float(context["m1_e0_ah"]))
            actual_delta = float(np.interp(float(pred0["u_ext"]), anchor_us, actual))
            error = (float(context["m1_e0_ah"]) + actual_delta - float(context["delta_q_obs_ah"])) * 1000.0
            record = {"cell_id": heldout, "start_rpt_cycle": key[1], "stage2_proxy_6_anchor_mae_mAh": proxy_mae,
                      "prediction": pred0, "interpolated_actual_delta_q_sim_ah": actual_delta, "actual_e100_mAh": error}
            strict_records["k0"].append(record); strict_errors["k0"].append(error); strict_error_cells["k0"].append(heldout); fold_records["k0"].append(record)
            p0 = float(np.interp(float(pred0["u_ext"]), anchor_us, context["p0_ah_by_anchor"]))
            p20 = float(np.interp(float(pred0["u_ext"]), anchor_us, context["p20_ah_by_anchor"]))
            update = fold_model.predict_online_k20_update(
                stage1_k20_features=online["features"], stage2_features=x2,
                m1_e0_ah=float(context["m1_e0_ah"]), q_m1_ah=float(context["q_m1_ah"]),
                p0_ah=p0, p20_ah=p20, d_sei_k0_log10=float(pred0["d_sei_log10"]),
            )
            dsei20_u = extended_dsei_log10_to_u(float(update["d_sei_k20_log10"]))
            actual_delta20 = float(np.interp(dsei20_u, anchor_us, actual))
            error20 = (float(context["m1_e0_ah"]) + actual_delta20 - float(context["delta_q_obs_ah"])) * 1000.0
            record20 = {"cell_id": heldout, "start_rpt_cycle": key[1], "stage2_proxy_6_anchor_mae_mAh": proxy_mae,
                        "prediction": update, "interpolated_actual_delta_q_sim_ah": actual_delta20, "actual_e100_mAh": error20}
            strict_records["k20"].append(record20); strict_errors["k20"].append(error20); strict_error_cells["k20"].append(heldout); fold_records["k20"].append(record20)
        for mode in ("k0", "k20"):
            strict_folds[mode].append({
                "heldout_cell_id": heldout, "stage1_k0_heldout_excluded": heldout not in fold_model.stage1_training_cell_ids,
                "stage1_k20_heldout_excluded": heldout not in fold_model.stage1_training_cell_ids,
                "stage1_rpt100_heldout_excluded": heldout not in fold_model.stage1_rpt100_training_cell_ids,
                "stage2_heldout_excluded": heldout not in fold_model.stage2_training_cell_ids,
                "context_count": len(fold_records[mode]), "contexts": fold_records[mode],
            })
    stage2_proxy_folds = [
        {
            "heldout_cell_id": heldout,
            "context_count": len([row for row in stage2_proxy_contexts if int(row["cell_id"]) == heldout]),
            "stage2_heldout_excluded": True,
            "cell_weighted_sim_mae_mAh": float(np.mean([
                row["stage2_proxy_6_anchor_mae_mAh"] for row in stage2_proxy_contexts
                if int(row["cell_id"]) == heldout
            ])),
            "contexts": [row for row in stage2_proxy_contexts if int(row["cell_id"]) == heldout],
        }
        for heldout in stage2_cells
    ]
    model.save(model_out)
    model_sha256 = hashlib.sha256(model_out.read_bytes()).hexdigest()
    stage2_proxy_metrics = _error_metrics_mah(stage2_proxy_errors, stage2_proxy_cells)
    strict_summary = {
        mode: {
            **_error_metrics_mah(strict_errors[mode], strict_error_cells[mode]),
            "n_contexts": len(strict_records[mode]), "n_cells": len(stage2_cells),
            "fold_count": len(strict_folds[mode]),
            "stage1_and_stage2_all_exclude_heldout": all(
                fold["stage1_k0_heldout_excluded"] and fold["stage1_k20_heldout_excluded"]
                and fold["stage1_rpt100_heldout_excluded"] and fold["stage2_heldout_excluded"]
                for fold in strict_folds[mode]
            ),
            "saturated_count": sum(bool(row["prediction"].get("saturated")) for row in strict_records[mode]),
            "outside_registered_li2025_prior_count": sum(bool(row["prediction"].get("outside_registered_li2025_prior")) for row in strict_records[mode]),
            "folds": strict_folds[mode], "contexts": strict_records[mode],
        } for mode in ("k0", "k20")
    }
    result = {
        "status": "completed", "model_family": "7de", "schema_version": model.to_dict()["schema_version"],
        "model_kind": MODEL_KIND_7DE, "model_path": str(model_out),
        "model_sha256": model_sha256,
        "loo_model_paths": loo_model_paths, "training_pool": str(pool_dir.resolve()),
        "stage1_source_observations": base_data["source_observations"],
        "stage1_source_retention": base_data["source_retention"],
        "stage1_training_cell_ids": list(model.stage1_training_cell_ids),
        "stage1_training_cell_count": len(model.stage1_training_cell_ids),
        "stage1_training_interval_count": model.stage1_training_interval_count,
        "stage1_skipped_intervals": list(base_data["skipped_intervals"]),
        "stage1_k0_selected_params": dict(model.stage1_k0_selected_params),
        "stage1_k20_selected_params": dict(model.stage1_k20_selected_params),
        "stage1_k50_selected_params": dict(model.stage1_k50_selected_params or {}),
        "stage1_rpt100_training_cell_ids": list(model.stage1_rpt100_training_cell_ids),
        "stage1_rpt100_training_cell_count": len(model.stage1_rpt100_training_cell_ids),
        "stage1_rpt100_training_interval_count": model.stage1_rpt100_training_interval_count,
        "stage1_rpt100_skipped_intervals": skipped_rpt100,
        "stage1_rpt100_k0_selected_params": dict(model.stage1_rpt100_k0_selected_params),
        "stage1_rpt100_k20_selected_params": dict(model.stage1_rpt100_k20_selected_params),
        "stage1_loo_k0": stage1_loo["k0"], "stage1_loo_k20": stage1_loo["k20"],
        "stage1_loo_k50": stage1_loo["k50"],
        "stage1_rpt100_k0_loo": stage1_loo["rpt100_k0"], "stage1_rpt100_k20_loo": stage1_loo["rpt100_k20"],
        "stage2_training_cell_ids": list(model.stage2_training_cell_ids),
        "stage2_training_cell_count": len(model.stage2_training_cell_ids),
        "stage2_training_context_count": model.stage2_training_context_count,
        "stage2_anchor_run_count": model.stage2_training_context_count * 6,
        "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
        "extended_anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
        "alpha_k20_net": model.alpha_k20_net,
        "max_downward_dex_per_cycle": model.max_downward_dex_per_cycle,
        "parabolic_sei_q0_ah": model.parabolic_sei_q0_ah,
        "online_assimilation_regime": "online_causal_dual_k20_k50",
        "online_assimilation_schedule": [20, 50],
        "inversion_law": "parabolic_sei",
        "stage2_selected_lambda": model.stage2_regularization,
        "stage2_lambda_cv_scores": [dict(row) for row in model.stage2_lambda_cv_scores],
        "stage2_coefficients_ah": list(model.stage2_coefficients_ah),
        "stage2_loo_6_anchor": {**stage2_proxy_metrics, "cell_count": len(stage2_cells),
                                 "anchor_count_per_context": 6, "fold_count": len(stage2_cells),
                                 "folds": stage2_proxy_folds, "contexts": stage2_proxy_contexts},
        "strict_double_loo_k0": strict_summary["k0"],
        "strict_double_loo_k20": strict_summary["k20"],
        "read_scope": read_scope,
        "dev_cells_only": True, "validation_cells_read": 0, "test_cells_read": 0,
        "roster_json_read": False, "cleaned_data_read": False,
        "parameter_truth_available": False, "verdict_emitted": False,
    }
    if rpt100_anchor_rows:
        result["rpt100_stage2"] = {
            "status": "completed",
            "feature_order": list(model.to_dict()["rpt100_stage2"]["feature_order"]),
            "anchor_d_sei_log10": list(RPT100_ANCHOR_D_SEI_LOG10),
            "lambda": RPT100_STAGE2_LAMBDA,
            "coefficients_ah": list(model.rpt100_stage2_coefficients_ah or ()),
            "alpha_k20_net_rpt100": model.alpha_k20_net_rpt100,
            "training_cell_ids": list(model.rpt100_stage2_training_cell_ids),
            "training_anchor_count": 4 * len(model.rpt100_stage2_training_cell_ids),
            "anchor_pool_manifest": str(Path(rpt100_anchor_pool_manifest).expanduser().resolve()),
            "anchor_pool_sha256": rpt100_anchor_pool_sha256,
            "strict_cell_loo_cubic_u": {
                **_error_metrics_mah(rpt100_stage2_loo_errors, rpt100_stage2_loo_cells),
                "cell_count": len(rpt100_stage2_loo_folds),
                "anchor_count_per_cell": 4,
                "fold_count": len(rpt100_stage2_loo_folds),
                "stage2_heldout_excluded": all(
                    int(fold["heldout_cell_id"]) not in fold["training_cell_ids"]
                    for fold in rpt100_stage2_loo_folds
                ),
                "folds": rpt100_stage2_loo_folds,
            },
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "roster_json_read": False,
            "cleaned_data_read": False,
        }
    _write_json(report_out, result)
    return result


def fit_7d_model(
    *,
    pool_dir: Path,
    model_out: Path,
    report_out: Path,
    loo_models_dir: Path | None = None,
    model_family: str = "auto",
    data_dir: Path | None = None,
    split_path: Path = DEFAULT_SPLIT_PATH,
    rpt100_anchor_pool_manifest: Path | None = None,
) -> dict[str, Any]:
    from identification_7d.cccv_interval_model import (
        ANCHOR_GRID_7DB_SHA256,
        ANCHOR_GRID_7DD_SHA256,
        CANDIDATE_GRID_SHA256,
        CCCVInterval7DBModel,
        CCCVInterval7DCModel,
        CCCVInterval7DDModel,
        CCCVInterval7DModel,
        MODEL_FILENAME,
        MODEL_KIND_7DB,
        MODEL_KIND_7DC,
        MODEL_KIND_7DD,
        EXTENDED_ANCHOR_D_SEI_LOG10,
        cross_cell_constant_baseline,
        evaluate_7db_loo_folds,
        evaluate_7dc_loo_folds,
        evaluate_7dd_loo_folds,
        evaluate_loo_folds,
        load_development_experimental_fade_dataset,
        load_development_experimental_fade_dataset_7dc,
    )

    resolved_pool = pool_dir.expanduser().resolve()
    model_out = model_out.expanduser().resolve()
    report_out = report_out.expanduser().resolve()
    if model_out.name != MODEL_FILENAME:
        raise ValueError(f"model-out filename must be the unique slot name {MODEL_FILENAME}")
    if model_out == report_out:
        raise ValueError("model-out and report-out must use different paths")
    if model_out.exists() or report_out.exists():
        raise FileExistsError("refusing to overwrite fitted model or report")
    loo_dir = None if loo_models_dir is None else loo_models_dir.expanduser().resolve()
    if loo_dir is not None and loo_dir.exists():
        raise FileExistsError(f"refusing to overwrite LOO fold models directory: {loo_dir}")

    family = _detect_pool_family(resolved_pool) if model_family == "auto" else model_family
    if family == "7de":
        resolved_data = (
            Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
            if data_dir is None else data_dir
        ).expanduser().resolve()
        return _fit_7de_model_family(
            pool_dir=resolved_pool, model_out=model_out, report_out=report_out,
            loo_models_dir=loo_dir, data_dir=resolved_data,
            split_path=split_path.expanduser().resolve(),
            rpt100_anchor_pool_manifest=(
                None if rpt100_anchor_pool_manifest is None
                else rpt100_anchor_pool_manifest.expanduser().resolve()
            ),
        )
    if rpt100_anchor_pool_manifest is not None:
        raise ValueError("--rpt100-anchor-pool-manifest is supported only for model-family 7de")
    if family == "7dd":
        stage2_contexts = _fit_7dd_stage2_contexts_from_pool(
            resolved_pool, split_path=split_path
        )
        resolved_data = (
            Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
            if data_dir is None
            else data_dir
        ).expanduser().resolve()
        stage1_data = load_development_experimental_fade_dataset_7dc(
            resolved_data, split_path=split_path
        )
        if stage1_data["development_cell_count"] != 57 or stage1_data["interval_count"] != 170:
            raise ValueError(
                "7D-D Stage-1 requires exactly 57 development cells and 170 intervals; "
                f"got {stage1_data['development_cell_count']} cells / {stage1_data['interval_count']} intervals"
            )
        stage1_rows = stage1_data["rows"]
        stage1_cells = set(stage1_data["cell_ids"])
        if not {int(row["cell_id"]) for row in stage2_contexts}.issubset(stage1_cells):
            raise ValueError("7D-D six-anchor pool contains a cell outside the 57 development cells")
        stage1_keys = {
            (int(row["cell_id"]), int(row["start_rpt_cycle"])) for row in stage1_rows
        }
        stage2_keys = {
            (int(row["cell_id"]), int(row["start_rpt_cycle"])) for row in stage2_contexts
        }
        if not stage2_keys.issubset(stage1_keys):
            raise ValueError("7D-D pool contains a Stage-2 context missing from Stage-1 data")
        loo = evaluate_7dd_loo_folds(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
            return_models=True,
        )
        fold_models = loo.pop("_fold_models")
        model = CCCVInterval7DDModel.fit(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
        )
        model.save(model_out)
        loo_model_paths: dict[str, str] = {}
        if loo_dir is not None:
            for heldout_cell, fold_model in sorted(fold_models.items()):
                fold_path = loo_dir / f"cell_{heldout_cell}" / MODEL_FILENAME
                fold_model.save(fold_path)
                loo_model_paths[str(heldout_cell)] = str(fold_path)
        result = {
            "status": "completed",
            "model_family": "7dd",
            "model_kind": MODEL_KIND_7DD,
            "model_path": str(model_out),
            "loo_model_paths": loo_model_paths,
            "training_pool": str(resolved_pool),
            "stage1_source_observations": stage1_data["source_observations"],
            "stage1_source_retention": stage1_data["source_retention"],
            "stage1_training_cell_ids": list(model.stage1_training_cell_ids),
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_training_interval_count": model.stage1_training_interval_count,
            "stage1_skipped_intervals": list(stage1_data["skipped_intervals"]),
            "stage1_selected_params": dict(model.stage1_selected_params),
            "stage1_inner_5fold_scores": [dict(row) for row in model.stage1_inner_5fold_scores],
            "stage2_training_cell_ids": list(model.stage2_training_cell_ids),
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_training_context_count": model.stage2_training_context_count,
            "stage2_anchor_run_count": model.stage2_training_context_count * 6,
            "anchor_grid_sha256": ANCHOR_GRID_7DD_SHA256,
            "extended_anchor_d_sei_log10": list(EXTENDED_ANCHOR_D_SEI_LOG10),
            "extended_d_sei_bounds_log10": [-17.75, -16.25],
            "registered_li2025_d_sei_upper_log10": -17.0,
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_lambda_cv_scores": [dict(row) for row in model.stage2_lambda_cv_scores],
            "stage2_coefficients_ah": list(model.stage2_coefficients_ah),
            "stage1_loo": loo["stage1_loo"],
            "stage2_loo_6_anchor": loo["stage2_loo_6_anchor"],
            "stage2_loo_4_anchor_in_prior": loo["stage2_loo_4_anchor_in_prior"],
            "strict_double_loo": loo["strict_double_loo"],
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        _write_json(report_out, result)
        return result

    if family == "7dc":
        resolved_data = (
            Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
            if data_dir is None
            else data_dir
        ).expanduser().resolve()
        stage1_data = load_development_experimental_fade_dataset_7dc(
            resolved_data, split_path=split_path
        )
        stage1_rows = stage1_data["rows"]
        stage2_contexts = _fit_7dc_stage2_contexts_from_pool(
            resolved_pool, split_path=split_path
        )
        if not {int(row["cell_id"]) for row in stage2_contexts}.issubset(
            set(stage1_data["cell_ids"])
        ):
            raise ValueError("7D-C pool contains a cell outside the registered development set")
        loo = evaluate_7dc_loo_folds(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
            return_models=True,
        )
        fold_models = loo.pop("_fold_models")
        model = CCCVInterval7DCModel.fit(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
        )
        model.save(model_out)
        loo_model_paths: dict[str, str] = {}
        if loo_dir is not None:
            for heldout_cell, fold_model in sorted(fold_models.items()):
                fold_path = loo_dir / f"cell_{heldout_cell}" / MODEL_FILENAME
                fold_model.save(fold_path)
                loo_model_paths[str(heldout_cell)] = str(fold_path)
        result = {
            "status": "completed",
            "model_family": "7dc",
            "model_kind": MODEL_KIND_7DC,
            "model_path": str(model_out),
            "loo_model_paths": loo_model_paths,
            "training_pool": str(resolved_pool),
            "stage1_source_observations": stage1_data["source_observations"],
            "stage1_source_retention": stage1_data["source_retention"],
            "stage1_training_cell_ids": list(model.stage1_training_cell_ids),
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_training_interval_count": model.stage1_training_interval_count,
            "stage1_skipped_intervals": list(stage1_data["skipped_intervals"]),
            "stage1_inner_5fold_scores": [dict(row) for row in model.stage1_inner_5fold_scores],
            "stage2_training_cell_ids": list(model.stage2_training_cell_ids),
            "stage2_training_cell_count": len(model.stage2_training_cell_ids),
            "stage2_training_context_count": model.stage2_training_context_count,
            "stage2_anchor_run_count": model.stage2_training_context_count * 4,
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "stage1_selected_params": dict(model.stage1_selected_params),
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_lambda_cv_scores": [dict(row) for row in model.stage2_lambda_cv_scores],
            "stage2_coefficients_ah": list(model.stage2_coefficients_ah),
            "stage1_loo": loo["stage1_loo"],
            "stage2_loo": loo["stage2_loo"],
            "strict_double_loo": loo["strict_double_loo"],
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        _write_json(report_out, result)
        return result

    if family == "7db":
        resolved_data = (
            Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data"))
            if data_dir is None
            else data_dir
        ).expanduser().resolve()
        stage1_data = load_development_experimental_fade_dataset(
            resolved_data, split_path=split_path
        )
        stage1_rows = stage1_data["rows"]
        stage2_contexts = _fit_7db_stage2_contexts_from_pool(
            resolved_pool, split_path=split_path
        )
        loo = evaluate_7db_loo_folds(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
        )
        model = CCCVInterval7DBModel.fit(
            stage1_rows,
            stage2_contexts,
            stage1_skipped_intervals=stage1_data["skipped_intervals"],
        )
        gates_passed = bool(
            model.stage2_slope_b_ah < 0.0
            and loo["all_folds_negative_slope"] is True
            and loo["stage2_sim_mae_lt_5mah"] is True
        )
        model.save(model_out)
        loo_model_paths: dict[str, str] = {}
        if loo_dir is not None:
            for heldout_cell in sorted({int(row["cell_id"]) for row in stage2_contexts}):
                tr_s1 = [r for r in stage1_rows if int(r["cell_id"]) != heldout_cell]
                tr_s2 = [r for r in stage2_contexts if int(r["cell_id"]) != heldout_cell]
                fold_model = CCCVInterval7DBModel.fit(
                    tr_s1,
                    tr_s2,
                    stage1_skipped_intervals=stage1_data["skipped_intervals"],
                )
                fold_path = loo_dir / f"cell_{heldout_cell}" / MODEL_FILENAME
                fold_model.save(fold_path)
                loo_model_paths[str(heldout_cell)] = str(fold_path)
        result = {
            "status": "completed",
            "model_family": "7db",
            "model_kind": MODEL_KIND_7DB,
            "model_path": str(model_out),
            "loo_model_paths": loo_model_paths,
            "training_pool": str(resolved_pool),
            "stage1_source": stage1_data["source"],
            "stage1_training_cell_ids": list(model.stage1_training_cell_ids),
            "stage1_training_cell_count": len(model.stage1_training_cell_ids),
            "stage1_training_interval_count": model.stage1_training_interval_count,
            "stage1_skipped_intervals": list(stage1_data["skipped_intervals"]),
            "training_cell_ids": list(model.stage2_training_cell_ids),
            "training_cell_count": len(model.stage2_training_cell_ids),
            "training_context_count": model.stage2_training_context_count,
            "stage2_anchor_run_count": model.stage2_training_context_count * 4,
            "anchor_grid_sha256": ANCHOR_GRID_7DB_SHA256,
            "stage2_selected_lambda": model.stage2_regularization,
            "stage2_intercept_a_ah": model.stage2_intercept_a_ah,
            "stage2_slope_b_ah": model.stage2_slope_b_ah,
            "stage2_gates_passed": gates_passed,
            "leave_one_cell_out": loo,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
        _write_json(report_out, result)
        return result

    if family != "v1":
        raise ValueError(f"unsupported --model-family: {family!r}")
    contexts = _fit_contexts_from_pool(resolved_pool)
    loo = evaluate_loo_folds(contexts)
    baseline = cross_cell_constant_baseline(contexts)
    model = CCCVInterval7DModel.fit(contexts)
    model.save(model_out)
    loo_model_paths = {}
    if loo_dir is not None:
        for heldout_cell in sorted({int(row["cell_id"]) for row in contexts}):
            training = [row for row in contexts if int(row["cell_id"]) != heldout_cell]
            fold_model = CCCVInterval7DModel.fit(training)
            fold_path = loo_dir / f"cell_{heldout_cell}" / MODEL_FILENAME
            fold_model.save(fold_path)
            loo_model_paths[str(heldout_cell)] = str(fold_path)
    result = {
        "status": "completed",
        "model_family": "v1",
        "model_path": str(model_out),
        "loo_model_paths": loo_model_paths,
        "training_pool": str(resolved_pool),
        "training_cell_ids": list(model.training_cell_ids),
        "training_cell_count": len(model.training_cell_ids),
        "training_context_count": model.training_context_count,
        "candidate_grid_sha256": CANDIDATE_GRID_SHA256,
        "selected_lambda": model.regularization,
        "leave_one_cell_out": loo,
        "constant_baseline_full_fit": baseline,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    _write_json(report_out, result)
    return result


def _verify_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recompute Stage A CCCV M1/M2/M3 gates from interval reports")
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument(
        "--assimilation-mode",
        choices=("open_loop", "online_causal_cycle_20", "online_causal_dual_k20_k50"),
        default="open_loop",
    )
    parser.add_argument(
        "--cohort",
        default=None,
        help="Optional comma-separated interval group names to score (default: p1_6,val6)",
    )
    parser.add_argument(
        "--expected-denominator",
        type=int,
        default=None,
        help="Optional positive fixed denominator overriding the scored cohort size",
    )
    parser.add_argument(
        "--data-access-mode",
        choices=("strict_dev_val_only", "allow_test_cohort"),
        default="strict_dev_val_only",
    )
    return parser


def _build_roster_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the fixed 324-interval Stage A roster")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups-json", type=Path, help="JSON object replacing selected p1_6, val6, or dev12 interval lists")
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    return parser


def _fit_7d_parser() -> argparse.ArgumentParser:
    from identification_7d.cccv_interval_model import MODEL_FILENAME

    parser = argparse.ArgumentParser(description="Fit and leave-one-cell-out evaluate the CCCV 7D interval model")
    parser.add_argument("--training-pool", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, default=PROJECT_ROOT / "model" / "7D" / MODEL_FILENAME)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--loo-models-dir", type=Path, help="Optional output directory for strict leave-one-cell-out fold models")
    parser.add_argument("--model-family", choices=("auto", "7de", "7dd", "7dc", "7db", "v1"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("BETABATTERY_DATA_DIR", PROJECT_ROOT / "data")))
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--rpt100-anchor-pool-manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "verify":
        args = _verify_parser().parse_args(arguments[1:])
        summary, status = verify_interval_reports(
            roster_path=args.roster, reports_dir=args.reports_dir, split_path=args.split,
            assimilation_mode=args.assimilation_mode,
            cohort=args.cohort,
            expected_denominator=args.expected_denominator,
            data_access_mode=args.data_access_mode,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        if status == 0:
            print("DONE")
        return status
    if arguments and arguments[0] == "build-roster":
        args = _build_roster_parser().parse_args(arguments[1:])
        roster = build_interval_roster(
            data_dir=args.data_dir,
            output_path=args.output,
            groups_override_path=args.groups_json,
            split_path=args.split,
        )
        print(json.dumps({"status": "completed", "roster_path": str(args.output.expanduser().resolve()), "interval_count": len(roster["intervals"])}, ensure_ascii=False))
        return 0
    if arguments and arguments[0] in {"fit-7d", "fit-seven-d"}:
        args = _fit_7d_parser().parse_args(arguments[1:])
        result = fit_7d_model(
            pool_dir=args.training_pool,
            model_out=args.model_out,
            report_out=args.report_out,
            loo_models_dir=args.loo_models_dir,
            model_family=args.model_family,
            data_dir=args.data_dir,
            split_path=args.split,
            rpt100_anchor_pool_manifest=args.rpt100_anchor_pool_manifest,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    args = _parser().parse_args(arguments)
    report = run(args)
    return 0 if report.get("status") in {"completed", "m1_only_complete", "m1_gate_failed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
