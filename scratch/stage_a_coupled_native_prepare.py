#!/usr/bin/env python3
"""Prepare (but never submit) the frozen Stage A native-chain array."""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_RELATIVE = Path("MSCC/joule_mj1_stage_a_nonlinear_m3")
DEV_RELATIVE = Path("coupled_191d_development")
SCORE_RELATIVE = Path("coupled_dev_calibration/calibration_score.json")
COHORT_RELATIVE = DEV_RELATIVE / "cohort_preflight.json"
CHAIN_SCRIPT = Path("scripts/joule_mj1_cccv_coupled_chain.py")
W13_SOURCE_MANIFEST_NAME = "coupled_native_w13_source_manifest.json"

CALIBRATION_CELLS = (29, 48, 50, 55, 69, 79, 80)
CALIBRATION_SEGMENTS = {
    29: (200, 300), 48: (200, 300),
    50: (300, 400), 80: (300, 400),
    55: (200, 400), 69: (200, 400), 79: (200, 400),
}
EXPECTED_GROUPS = {
    "train": (2, 3, 4, 41, 46, 52, 70, 71, 76),
    "validation": (1, 40, 81),
    "test": (),
}
FROZEN_MECHANICS = {
    "mode": "gr_siox_garrick2024_sturm2019",
    "volume_curve": "gr_siox_garrick2024_sturm2019",
    "lam_mode": "stress-driven",
}


class PrepareError(ValueError):
    pass


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PrepareError(f"missing {label}: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PrepareError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PrepareError(f"{label} root must be a JSON object: {path}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise PrepareError(f"{label} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise PrepareError(f"{label} must be finite numeric data") from exc
    if not math.isfinite(result):
        raise PrepareError(f"{label} must be finite numeric data")
    return result


def _point_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    return tuple(_number(row.get(name), name) for name in ("alpha", "tau_f_h", "tau_s_h"))  # type: ignore[return-value]


def _ledger_key(point: tuple[float, float, float]) -> str:
    return f"alpha={point[0]:g},tau_f_h={point[1]:g},tau_s_h={point[2]:g}"


def _validate_score(score: Mapping[str, Any], score_path: Path) -> dict[str, Any]:
    if score.get("status") != "scored":
        raise PrepareError(f"official calibration score is not terminal scored status: {score.get('status')!r}")
    if score.get("expected_parameter_points") != 9 or score.get("segments_per_point") != 14:
        raise PrepareError("official calibration score does not declare the registered 9-point / 14-segment grid")
    if score.get("expected_cells") != list(CALIBRATION_CELLS):
        raise PrepareError("official calibration score cell roster differs from the registered development cells")
    if score.get("manifest_errors") != []:
        raise PrepareError("official calibration score contains manifest errors")
    retention = score.get("retention_completeness")
    if not isinstance(retention, Mapping) or retention.get("missing_scalar_count") != 0:
        raise PrepareError("official calibration score lacks complete registered retention scalars")

    points = score.get("points")
    if not isinstance(points, list):
        raise PrepareError("official calibration score has no point table")
    eligible = [row for row in points if isinstance(row, Mapping) and row.get("selection_eligible") is True]
    if not eligible or score.get("complete_eligible_candidate_count") != len(eligible):
        raise PrepareError("official score has no internally consistent complete eligible winner set")
    for row in eligible:
        if (
            row.get("complete") is not True
            or row.get("segment_denominator") != 14
            or row.get("valid_segments") != 14
            or row.get("failed_or_missing_segments") != 0
        ):
            raise PrepareError("an eligible calibration point is not complete across all 14 segments")
        alpha, tau_f, tau_s = _point_key(row)
        if alpha not in (0.02, 0.05, 0.10) or tau_f not in (2.0, 4.0, 8.0) or tau_s != 20.0:
            raise PrepareError("eligible calibration point lies outside the registered candidate grid")
        _number(row.get("score"), "eligible score")

    ordered = sorted(eligible, key=lambda row: (*_point_key(row),))
    ordered = sorted(ordered, key=lambda row: _number(row.get("score"), "eligible score"))
    best = score.get("best_candidate")
    if not isinstance(best, Mapping):
        raise PrepareError("official calibration score has no best_candidate")
    winner = ordered[0]
    if _point_key(best) != _point_key(winner) or _number(best.get("score"), "best score") != _number(winner.get("score"), "winner score"):
        raise PrepareError("best_candidate does not match the minimum eligible point in the official score")
    if (
        best.get("selection_eligible") is not True
        or best.get("complete") is not True
        or best.get("segment_denominator") != 14
        or best.get("valid_segments") != 14
        or best.get("failed_or_missing_segments") != 0
    ):
        raise PrepareError("official best_candidate is not a complete 14-segment selection winner")

    ledger = score.get("segment_ledger")
    if not isinstance(ledger, Mapping):
        raise PrepareError("official calibration score has no segment ledger")
    segments = ledger.get(_ledger_key(_point_key(best)))
    if not isinstance(segments, list) or len(segments) != 14:
        raise PrepareError("official best_candidate ledger does not contain all 14 segments")
    expected = {(cell, rpt) for cell, starts in CALIBRATION_SEGMENTS.items() for rpt in starts}
    observed: set[tuple[int, int]] = set()
    for segment in segments:
        if not isinstance(segment, Mapping) or segment.get("valid") is not True:
            raise PrepareError("official best_candidate ledger contains a missing or invalid segment")
        try:
            identity = (int(segment["cell_id"]), int(segment["rpt_start"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise PrepareError("official best_candidate ledger has an invalid segment identity") from exc
        observed.add(identity)
    if observed != expected or len(observed) != 14:
        raise PrepareError("official best_candidate ledger does not match the registered 14 segment identities")

    return {
        "source_path": score_path.resolve().as_posix(),
        "status": "scored",
        "selection_rule": "official score_calibration.py best_candidate over complete 14-segment eligible points",
        "candidate_count": len(eligible),
        "alpha": _point_key(best)[0],
        "tau_f_h": _point_key(best)[1],
        "tau_s_h": _point_key(best)[2],
        "score": _number(best.get("score"), "best score"),
        "valid_segments": 14,
        "segment_denominator": 14,
    }


def _validate_cohort(cohort: Mapping[str, Any], cohort_path: Path) -> tuple[dict[str, list[int]], dict[int, str]]:
    if cohort.get("status") != "cohort_preflight_complete":
        raise PrepareError(f"cohort preflight is not complete: {cohort.get('status')!r}")
    if cohort.get("observed_capacity_used_for_cohort_selection") is not False:
        raise PrepareError("cohort preflight does not certify observation-free selection")
    if cohort.get("formal_validation_and_test_overlap_count") != 0:
        raise PrepareError("cohort preflight reports formal validation/test overlap")
    raw_groups = cohort.get("cell_groups")
    if not isinstance(raw_groups, Mapping):
        raise PrepareError("cohort preflight has no cell_groups")
    groups: dict[str, list[int]] = {}
    for name, expected_ids in EXPECTED_GROUPS.items():
        raw = raw_groups.get(name)
        if not isinstance(raw, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in raw):
            raise PrepareError(f"cohort {name} group must be a list of integer cell IDs")
        groups[name] = list(raw)
        if tuple(groups[name]) != expected_ids:
            raise PrepareError(f"cohort {name} cells differ from the fixed registered 9/3/0 roster")
    selected = [cell for name in ("train", "validation", "test") for cell in groups[name]]
    if len(selected) != 12 or len(set(selected)) != 12:
        raise PrepareError("cohort must contain exactly 12 distinct development cells")
    for field in ("calibration_cell_ids", "reserved_or_frozen_development_cell_ids"):
        raw_excluded = cohort.get(field, [])
        if not isinstance(raw_excluded, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_excluded):
            raise PrepareError(f"cohort {field} must be a list of integer cell IDs")
        overlap = set(selected) & set(raw_excluded)
        if overlap:
            raise PrepareError(f"cohort overlaps {field}: {sorted(overlap)}")

    roster_raw = cohort.get("cell_roster")
    if not isinstance(roster_raw, list):
        raise PrepareError("cohort preflight has no cell_roster")
    roster: dict[int, str] = {}
    for item in roster_raw:
        if not isinstance(item, Mapping):
            raise PrepareError("cohort cell_roster contains a malformed row")
        try:
            cell_id = int(item["cell_id"])
            history = str(item["protocol_history"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PrepareError("cohort cell_roster lacks cell_id or protocol_history") from exc
        if cell_id in roster or len(history) != 5 or any(code not in "MDH" for code in history):
            raise PrepareError(f"cohort cell {cell_id} has duplicate identity or invalid protocol history")
        roster[cell_id] = history
    if set(roster) != set(selected) or cohort.get("rpt100_source_reports_present") != 12:
        raise PrepareError("cohort preflight does not contain all 12 fixed RPT100 source registrations")

    balance = cohort.get("protocol_balance")
    if not isinstance(balance, Mapping):
        raise PrepareError("cohort preflight has no protocol balance")
    for group_name, expected_count in (("train", 3), ("validation", 1)):
        group_balance = balance.get(group_name)
        if not isinstance(group_balance, Mapping):
            raise PrepareError(f"cohort is missing {group_name} protocol balance")
        for rpt in (200, 300, 400):
            raw = group_balance.get(str(rpt))
            expected = {"M": expected_count, "D": expected_count, "H": expected_count}
            observed = {
                code: sum(roster[cell_id][rpt // 100 - 1] == code for cell_id in groups[group_name])
                for code in "MDH"
            }
            if raw != expected or observed != expected:
                raise PrepareError(f"cohort {group_name} protocol balance at RPT{rpt} is not registered")
    return groups, roster


def _read_frozen_7d(worktree: Path) -> tuple[list[float], list[str]]:
    script_path = worktree / CHAIN_SCRIPT
    config_path = worktree / "configs/internal/joule_mj1_7d_prior_margins.json"
    if not script_path.is_file() or not config_path.is_file():
        raise PrepareError(f"execution worktree lacks the chain CLI or registered 7D config: {worktree}")
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    value_node: ast.expr | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "DEFAULT_SEVEN_D" for target in node.targets):
            value_node = node.value
            break
    if value_node is None:
        raise PrepareError("chain CLI has no literal DEFAULT_SEVEN_D source")
    try:
        raw_values = ast.literal_eval(value_node)
    except (ValueError, TypeError) as exc:
        raise PrepareError("chain CLI DEFAULT_SEVEN_D is not a literal tuple/list") from exc
    if not isinstance(raw_values, (tuple, list)) or len(raw_values) != 7:
        raise PrepareError("chain CLI DEFAULT_SEVEN_D must contain seven coordinates")
    values = [_number(value, "DEFAULT_SEVEN_D") for value in raw_values]
    try:
        margins = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrepareError(f"cannot read registered 7D order {config_path}: {exc}") from exc
    if not isinstance(margins, list) or len(margins) != 7 or any(not isinstance(row, Mapping) or not row.get("name") for row in margins):
        raise PrepareError("registered 7D margin config must define seven ordered parameter names")
    return values, [str(row["name"]) for row in margins]


def _format(value: float) -> str:
    return format(value, ".12g")


def _build_sbatch(tasks: list[dict[str, Any]], *, worktree: Path, results_root: Path, log_dir: Path) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=cccv-191d-native",
        "#SBATCH --partition=CPUcompute",
        "#SBATCH --array=0-11%12",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --time=48:00:00",
        f"#SBATCH --output={log_dir.as_posix()}/%x-%A_%a.out",
        f"#SBATCH --error={log_dir.as_posix()}/%x-%A_%a.err",
        "set -euo pipefail",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
        f"export PYTHONPATH={shlex.quote(str(worktree / 'src') + ':' + str(worktree))}",
        f"export BETABATTERY_RESULTS_DIR={shlex.quote(results_root.as_posix())}",
        ': "${BETABATTERY_DATA_DIR:?set main-checkout data directory}"',
        f"cd {shlex.quote(worktree.as_posix())}",
        'case "${SLURM_ARRAY_TASK_ID:?missing array index}" in',
    ]
    for index, task in enumerate(tasks):
        lines.append(f"  {index}) exec pp {shlex.join(task['argv'])} ;;")
    lines.extend([
        '  *) echo "array index outside fixed 12-task manifest" >&2; exit 2 ;;',
        "esac",
        "",
    ])
    return "\n".join(lines)


def prepare(
    *, worktree: Path, results_root: Path, score_path: Path, cohort_path: Path,
    output_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    worktree = worktree.expanduser().resolve()
    results_root = results_root.expanduser().resolve()
    score_path = score_path.expanduser().resolve()
    cohort_path = cohort_path.expanduser().resolve()
    stage_root = results_root / STAGE_RELATIVE
    dev_root = stage_root / DEV_RELATIVE
    launch_dir = (output_dir or dev_root / "native_chain_launch").expanduser().resolve()
    native_root = dev_root / "native_chains"
    future_w13_manifest = dev_root / W13_SOURCE_MANIFEST_NAME

    if not (worktree / CHAIN_SCRIPT).is_file():
        raise PrepareError(f"execution worktree does not contain {CHAIN_SCRIPT}: {worktree}")
    try:
        launch_dir.relative_to(dev_root.resolve())
    except ValueError as exc:
        raise PrepareError("launch output must stay under the 191D development result domain") from exc
    if launch_dir == dev_root.resolve():
        raise PrepareError("launch output must use a new child directory in the development result domain")

    score = _load_object(score_path, "official calibration_score.json")
    selection = _validate_score(score, score_path)
    cohort = _load_object(cohort_path, "cohort_preflight.json")
    groups, roster = _validate_cohort(cohort, cohort_path)
    seven_d, seven_order = _read_frozen_7d(worktree)

    if launch_dir.exists() or native_root.exists() or future_w13_manifest.exists():
        raise PrepareError("refusing to overwrite an existing native-chain launch, output, or W13 manifest path")

    tasks: list[dict[str, Any]] = []
    for group_name in ("train", "validation"):
        for cell_id in groups[group_name]:
            chain_output = native_root / f"cell_{cell_id}"
            summary_path = chain_output / "chain_summary.json"
            checkpoints = {
                str(rpt): (chain_output / f"rpt_{rpt}/full_charge_checkpoint/endpoint_checkpoint.json").resolve().as_posix()
                for rpt in (200, 300, 400)
            }
            argv = [
                (worktree / CHAIN_SCRIPT).as_posix(), "chain",
                "--cell-id", str(cell_id),
                "--alpha", _format(selection["alpha"]),
                "--tau-f-h", _format(selection["tau_f_h"]),
                "--tau-s-h", _format(selection["tau_s_h"]),
                "--end-cycle", "400",
                "--run-final-rpt", "--save-checkpoints",
                "--seven-d-log10", *[_format(value) for value in seven_d],
                "--output-dir", chain_output.resolve().as_posix(),
            ]
            tasks.append({
                "array_index": len(tasks),
                "group": group_name,
                "cell_id": cell_id,
                "protocol_history": roster[cell_id],
                "alpha": selection["alpha"],
                "tau_f_h": selection["tau_f_h"],
                "tau_s_h": selection["tau_s_h"],
                "seven_d_log10_order": seven_order,
                "seven_d_log10_values": seven_d,
                "start_rpt_cycle": 100,
                "end_cycle": 400,
                "run_final_rpt": True,
                "save_checkpoints": True,
                "required_full_charge_checkpoints": checkpoints,
                "output_dir": chain_output.resolve().as_posix(),
                "chain_summary_path": summary_path.resolve().as_posix(),
                "w13_source_cell": {
                    "cell_id": cell_id,
                    "protocol_history": roster[cell_id],
                    "chain_summary_path": summary_path.resolve().as_posix(),
                },
                "argv": argv,
            })

    if len(tasks) != 12 or len({task["cell_id"] for task in tasks}) != 12:
        raise PrepareError("internal task construction did not produce 12 distinct cells")
    log_dir = launch_dir / "slurm_logs"
    sbatch_path = launch_dir / "run_native_chains.sbatch"
    manifest_path = launch_dir / "native_chain_tasks.json"
    w13_roster = [task["w13_source_cell"] for task in tasks]
    manifest = {
        "schema_version": 1,
        "status": "prepared_not_submitted",
        "purpose": "Stage A 191D development native chains",
        "source_paths": {
            "official_calibration_score": score_path.as_posix(),
            "cohort_preflight": cohort_path.as_posix(),
            "execution_worktree": worktree.as_posix(),
        },
        "calibration_selection": selection,
        "coupling_parameters_frozen": True,
        "cohort_scope": {
            "groups": groups,
            "observed_capacity_used_for_cohort_selection": False,
            "formal_validation_and_test_overlap_count": 0,
        },
        "seven_d_source": "DEFAULT_SEVEN_D in scripts/joule_mj1_cccv_coupled_chain.py",
        "seven_d_log10_order": seven_order,
        "seven_d_log10_values": seven_d,
        "results_root": results_root.as_posix(),
        "native_chain_output_root": native_root.resolve().as_posix(),
        "task_count": len(tasks),
        "tasks": tasks,
        "w13_source_manifest_mapping": {
            "planned_manifest_path": future_w13_manifest.resolve().as_posix(),
            "cell_roster": w13_roster,
            "cell_groups": groups,
            "mechanics_identity": FROZEN_MECHANICS,
            "seven_d_log10_order": seven_order,
            "seven_d_log10_values": seven_d,
            "results_root": results_root.as_posix(),
            "data_root_source": "resolve BETABATTERY_DATA_DIR when creating the W13 manifest after all chains complete",
        },
        "submission": {
            "sbatch_path": sbatch_path.resolve().as_posix(),
            "command": ["sbatch", sbatch_path.resolve().as_posix()],
            "submitted": False,
        },
    }
    sbatch_text = _build_sbatch(tasks, worktree=worktree, results_root=results_root, log_dir=log_dir)

    launch_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir()
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with sbatch_path.open("x", encoding="utf-8") as stream:
        stream.write(sbatch_text)
    return manifest_path, sbatch_path, manifest


def _synthetic_score() -> dict[str, Any]:
    winner = {
        "alpha": 0.05, "tau_f_h": 4.0, "tau_s_h": 20.0,
        "segment_denominator": 14, "valid_segments": 14,
        "failed_or_missing_segments": 0, "complete": True,
        "selection_eligible": True, "score": 0.75,
    }
    points = [dict(winner)]
    for alpha in (0.02, 0.05, 0.10):
        for tau_f in (2.0, 4.0, 8.0):
            if (alpha, tau_f) == (0.05, 4.0):
                continue
            points.append({
                "alpha": alpha, "tau_f_h": tau_f, "tau_s_h": 20.0,
                "segment_denominator": 14, "valid_segments": 13,
                "failed_or_missing_segments": 1, "complete": False,
                "selection_eligible": False, "score": None,
            })
    ledger_rows = [
        {"cell_id": cell, "rpt_start": rpt, "valid": True}
        for cell, starts in CALIBRATION_SEGMENTS.items() for rpt in starts
    ]
    return {
        "status": "scored", "expected_parameter_points": 9,
        "expected_cells": list(CALIBRATION_CELLS), "segments_per_point": 14,
        "manifest_errors": [], "retention_completeness": {"missing_scalar_count": 0},
        "complete_eligible_candidate_count": 1, "points": points,
        "best_candidate": winner,
        "segment_ledger": {_ledger_key(_point_key(winner)): ledger_rows},
    }


def _synthetic_cohort() -> dict[str, Any]:
    histories = {
        2: "DMMMD", 3: "DMMMH", 4: "DMMDM", 41: "DDDDD", 46: "DDHMM",
        52: "DDHHM", 70: "DHDHM", 71: "DHDHD", 76: "DHHDM",
        1: "DMMMM", 40: "DDDDM", 81: "DHHHH",
    }
    counts = {"train": 3, "validation": 1}
    groups = {name: list(ids) for name, ids in EXPECTED_GROUPS.items()}
    balance = {
        group: {
            str(rpt): {
                code: sum(histories[cell][rpt // 100 - 1] == code for cell in groups[group])
                for code in "DMH"
            }
            for rpt in (200, 300, 400)
        }
        for group in counts
    }
    return {
        "status": "cohort_preflight_complete",
        "observed_capacity_used_for_cohort_selection": False,
        "formal_validation_and_test_overlap_count": 0,
        "rpt100_source_reports_present": 12,
        "cell_groups": groups,
        "cell_roster": [{"cell_id": cell, "protocol_history": history} for cell, history in histories.items()],
        "protocol_balance": balance,
    }


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stage-a-native-prepare-") as temp:
        root = Path(temp)
        worktree = root / "worktree"
        (worktree / CHAIN_SCRIPT.parent).mkdir(parents=True)
        (worktree / CHAIN_SCRIPT).write_text("DEFAULT_SEVEN_D = (-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0)\n", encoding="utf-8")
        config = worktree / "configs/internal/joule_mj1_7d_prior_margins.json"
        config.parent.mkdir(parents=True)
        names = ["sei_lithium_diffusivity", "inner_outer_sei_partial_molar_volume", "dead_lithium_decay_constant", "plating_rate_constant", "positive_lam_rate", "negative_lam_rate", "negative_cracking_rate_factor"]
        config.write_text(json.dumps([{"name": name} for name in names]), encoding="utf-8")
        results = root / "results"
        stage = results / STAGE_RELATIVE
        dev = stage / DEV_RELATIVE
        calibration = stage / "coupled_dev_calibration"
        calibration.mkdir(parents=True)
        dev.mkdir(parents=True)
        score_path, cohort_path = calibration / "calibration_score.json", dev / "cohort_preflight.json"
        score_path.write_text(json.dumps(_synthetic_score()), encoding="utf-8")
        cohort_path.write_text(json.dumps(_synthetic_cohort()), encoding="utf-8")

        manifest_path, sbatch_path, manifest = prepare(
            worktree=worktree, results_root=results, score_path=score_path,
            cohort_path=cohort_path,
        )
        tasks = manifest["tasks"]
        if len(tasks) != 12 or len({row["cell_id"] for row in tasks}) != 12:
            raise AssertionError("synthetic plan did not preserve 12 unique cells")
        chosen = manifest["calibration_selection"]
        if (chosen["alpha"], chosen["tau_f_h"], chosen["tau_s_h"]) != (0.05, 4.0, 20.0):
            raise AssertionError("synthetic plan did not freeze the formal score winner")
        seven_d = manifest["seven_d_log10_values"]
        commands = []
        for line in sbatch_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"\s*(\d+)\) exec pp (.+) ;;$", line)
            if match:
                commands.append((int(match.group(1)), shlex.split(match.group(2))))
        if len(commands) != 12:
            raise AssertionError("synthetic sbatch lacks 12 direct CLI vectors")
        for index, argv in commands:
            task = tasks[index]
            if argv != task["argv"]:
                raise AssertionError("sbatch CLI vector differs from the frozen task manifest")
            if argv[argv.index("--end-cycle") + 1] != "400" or "--run-final-rpt" not in argv or "--save-checkpoints" not in argv:
                raise AssertionError("native chain must end at 400 with final RPT and checkpoints enabled")
            values_index = argv.index("--seven-d-log10") + 1
            if [_number(value, "CLI 7D") for value in argv[values_index:values_index + 7]] != seven_d:
                raise AssertionError("CLI 7D vector differs from its frozen source")
            if (float(argv[argv.index("--alpha") + 1]), float(argv[argv.index("--tau-f-h") + 1]), float(argv[argv.index("--tau-s-h") + 1])) != (chosen["alpha"], chosen["tau_f_h"], chosen["tau_s_h"]):
                raise AssertionError("CLI coupling vector differs from official score winner")
        subprocess.run(["bash", "-n", str(sbatch_path)], check=True, capture_output=True, text=True)
        w13 = manifest["w13_source_manifest_mapping"]
        if len(w13["cell_roster"]) != 12 or {row["chain_summary_path"] for row in w13["cell_roster"]} != {row["chain_summary_path"] for row in tasks}:
            raise AssertionError("W13 source mapping does not point to all 12 planned chain summaries")
        if any(set(row["required_full_charge_checkpoints"]) != {"200", "300", "400"} for row in tasks):
            raise AssertionError("W13 checkpoint map must include full-charge RPT200/300/400")

        missing_score = calibration / "missing_score.json"
        try:
            prepare(worktree=worktree, results_root=results, score_path=missing_score, cohort_path=cohort_path, output_dir=dev / "missing-output")
        except PrepareError as exc:
            if "missing official calibration_score.json" not in str(exc):
                raise
        else:
            raise AssertionError("missing official score was accepted")
        incomplete_score = calibration / "incomplete_score.json"
        incomplete_score.write_text(json.dumps({**_synthetic_score(), "status": "no_complete_candidate", "best_candidate": None}), encoding="utf-8")
        try:
            prepare(worktree=worktree, results_root=results, score_path=incomplete_score, cohort_path=cohort_path, output_dir=dev / "incomplete-output")
        except PrepareError as exc:
            if "not terminal scored status" not in str(exc):
                raise
        else:
            raise AssertionError("incomplete official score was accepted")

        return {
            "status": "passed",
            "task_count": len(tasks),
            "unique_cells": len({row["cell_id"] for row in tasks}),
            "frozen_winner": {key: chosen[key] for key in ("alpha", "tau_f_h", "tau_s_h")},
            "end_cycle": 400,
            "checkpoint_rpts": [200, 300, 400],
            "w13_source_entries": len(w13["cell_roster"]),
            "bash_syntax": "passed",
            "cli_vectors": "12 matched manifest exactly",
            "missing_and_incomplete_score": "blocked",
            "temporary_outputs_cleaned": True,
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, default=PROJECT_ROOT / "worktrees/stage_a_nonlinear_m3")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--score", type=Path, help="official calibration_score.json; defaults under the Stage A results root")
    parser.add_argument("--cohort", type=Path, help="cohort_preflight.json; defaults under the Stage A results root")
    parser.add_argument("--output-dir", type=Path, help="new launch directory under coupled_191d_development")
    parser.add_argument("--self-test", action="store_true", help="run synthetic offline checks in a cleaned temporary directory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), ensure_ascii=False, indent=2))
        return 0
    results_root = args.results_root.expanduser().resolve()
    stage_root = results_root / STAGE_RELATIVE
    score_path = args.score or (stage_root / SCORE_RELATIVE)
    cohort_path = args.cohort or (stage_root / COHORT_RELATIVE)
    try:
        manifest_path, sbatch_path, manifest = prepare(
            worktree=args.worktree, results_root=results_root,
            score_path=score_path, cohort_path=cohort_path,
            output_dir=args.output_dir,
        )
    except (PrepareError, OSError) as exc:
        print(f"preparation refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": manifest["status"],
        "task_count": manifest["task_count"],
        "selected_parameters": manifest["calibration_selection"],
        "task_manifest": manifest_path.as_posix(),
        "sbatch": sbatch_path.as_posix(),
        "submit_command_not_run": manifest["submission"]["command"],
        "w13_source_manifest_path_mapping": manifest["w13_source_manifest_mapping"]["planned_manifest_path"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
