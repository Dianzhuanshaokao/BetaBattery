#!/usr/bin/env python3
"""Read-only Issue #33 round-five source audit and preregistered scorer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cccv_simulation.round5_preregistration import (
    audit_round5_sources_and_states,
    check_60492_baseline,
    publish_audit_bundle,
    refresh_round5_audit_payload,
    score_preregistered_cohort,
)


def _read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _publish_one(path: Path, payload: dict) -> None:
    path = path.expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, pending_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pending", dir=path.parent)
    pending = Path(pending_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
        pending.unlink()
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        try:
            pending.unlink()
        except FileNotFoundError:
            pass
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit official Joule capacity-source semantics, inspect saved native checkpoints "
            "without solving, and recompute the frozen 60492 diagnostic metrics."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser(
        "run",
        help="write the three R5 source/state audit and 60492 diagnostic artifacts",
    )
    run.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
        help="read-only data root containing LG_MJ1/raw (default: BETABATTERY_DATA_DIR or ./data)",
    )
    run.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
        help="results root containing CCCV/issue33_digital_twin (default: BETABATTERY_RESULTS_DIR or ./results)",
    )
    run.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: RESULTS_ROOT/CCCV/issue33_digital_twin/round5)",
    )

    refresh = subparsers.add_parser(
        "refresh",
        help="refresh persisted R5 audit metadata into a new directory without overwriting existing outputs",
    )
    refresh.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
        help="read-only data root containing LG_MJ1/raw",
    )
    refresh.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
        help="results root containing CCCV/issue33_digital_twin",
    )
    refresh.add_argument(
        "--prior-audit",
        type=Path,
        help="existing round5_source_and_state_audit.json (default: RESULTS_ROOT/CCCV/issue33_digital_twin/round5/round5_source_and_state_audit.json)",
    )
    refresh.add_argument(
        "--output-dir",
        type=Path,
        help="new output directory; existing files are refused (default: RESULTS_ROOT/CCCV/issue33_digital_twin/round5/p2_verified_audit)",
    )

    cohort = subparsers.add_parser(
        "score-cohort",
        help="score a JSON cohort while preserving the fixed six-cell denominator",
    )
    cohort.add_argument("--input-json", type=Path, required=True, help="JSON object with an intervals array")
    cohort.add_argument("--output-json", type=Path, required=True, help="new output path; existing files are refused")
    cohort.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
        help="read-only data root containing LG_MJ1/raw",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "score-cohort":
            payload = _read_json(args.input_json)
            intervals = payload.get("intervals") if isinstance(payload, dict) else payload
            if not isinstance(intervals, list):
                raise ValueError("input JSON must be a list or contain an 'intervals' list")
            cohort_prov = payload.get("fit_selection_provenance") if isinstance(payload, dict) else None
            result = score_preregistered_cohort(
                intervals,
                repo_root=ROOT,
                data_root=args.data_root,
                cohort_fit_selection_provenance=cohort_prov,
            )
            _publish_one(args.output_json, result)
            print(json.dumps({"status": "completed", "output": str(args.output_json.resolve()),
                              "denominator": result["actual_denominator"],
                              "passed_intervals": result["passed_interval_count"]}, ensure_ascii=False))
            return 0

        results_root = args.results_root.expanduser().resolve()
        output_dir = args.output_dir.expanduser().resolve() if args.output_dir else (
            results_root / "CCCV/issue33_digital_twin/round5"
        )
        if args.command == "refresh":
            prior_audit_path = (
                args.prior_audit.expanduser().resolve()
                if args.prior_audit
                else (results_root / "CCCV/issue33_digital_twin/round5/round5_source_and_state_audit.json")
            )
            refresh_output_dir = (
                args.output_dir.expanduser().resolve()
                if args.output_dir
                else (results_root / "CCCV/issue33_digital_twin/round5/p2_verified_audit")
            )
            prior_audit = _read_json(prior_audit_path)
            audit = refresh_round5_audit_payload(
                prior_audit=prior_audit,
                results_root=results_root,
                repo_root=ROOT,
            )
            baseline = check_60492_baseline(
                results_root=results_root,
                repo_root=ROOT,
                data_root=args.data_root,
            )
            published = publish_audit_bundle(
                audit=audit,
                baseline=baseline,
                output_dir=refresh_output_dir,
            )
            print(
                json.dumps(
                    {
                        "status": "completed_round5_refresh",
                        "output_paths": [str(path) for path in published],
                        "source_rescan_performed": False,
                        "fixed_denominator": audit["fixed_denominator"],
                        "60492_passed_all_gates": baseline["passed_all_gates"],
                        **{flag: False for flag in (
                            "release_ready", "parameter_truth_available", "verdict_emitted", "exact_waveform_match"
                        )},
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        audit = audit_round5_sources_and_states(
            repo_root=ROOT,
            data_root=args.data_root,
            results_root=results_root,
        )
        baseline = check_60492_baseline(
            results_root=results_root,
            repo_root=ROOT,
            data_root=args.data_root,
        )
        published = publish_audit_bundle(audit=audit, baseline=baseline, output_dir=output_dir)
        print(
            json.dumps(
                {
                    "status": "completed_read_only_audit",
                    "output_paths": [str(path) for path in published],
                    "fixed_denominator": audit["fixed_denominator"],
                    "fixed_cell_source_rows": len(
                        audit["preregistered_six_source_checkability_only"]["cells"]
                    ),
                    "60492_passed_all_gates": baseline["passed_all_gates"],
                    "forward_simulation_performed": False,
                    "release_ready": False,
                    "parameter_truth_available": False,
                    "verdict_emitted": False,
                    "exact_waveform_match": False,
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:
        print(f"round5 diagnostic failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
