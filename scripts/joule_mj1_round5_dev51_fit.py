#!/usr/bin/env python3
"""Run the guarded, offline Round 3 Dev51 audit and Stage 1 fit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from identification_11d.dev51_clean_pool import (  # noqa: E402
    OUTPUT_FILE_NAMES,
    publish_missing_dev51_reports,
    run_dev51_clean_pool_fit,
    run_track2a_source_audit,
    TRACK2A_OUTPUT_RELATIVE,
)


DEFAULT_OUTPUT_RELATIVE = Path(
    "CCCV/issue33_digital_twin/round5/round3_dev51"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit Dev51-only 11D pools and fit the causal 7D Stage 1 model offline."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
        help="read-only data root containing LG_MJ1 observations and Retention.csv",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
        help="results root containing the audited endpoint pools",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "output directory (default: RESULTS_ROOT/CCCV/issue33_digital_twin/"
            "round5/round3_dev51)"
        ),
    )
    parser.add_argument(
        "--publish-missing-reports",
        action="store_true",
        help=(
            "read the persisted condition-scaler and 7D Stage 1 JSON files, then "
            "publish only missing dev51_pool_audit.json and dev51_round3_report.md"
        ),
    )
    parser.add_argument(
        "--audit-track2a-sources",
        action="store_true",
        help=(
            "run the offline upstream lineage audit and deterministic Dev51 "
            "RPT100→200 Track 2A manifest; submits no jobs and runs no simulations"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else results_root / DEFAULT_OUTPUT_RELATIVE
    )
    if args.audit_track2a_sources:
        if args.publish_missing_reports:
            print("--audit-track2a-sources cannot be combined with --publish-missing-reports", file=sys.stderr)
            return 2
        expected_output_dir = results_root / TRACK2A_OUTPUT_RELATIVE
        if args.output_dir and output_dir != expected_output_dir.resolve():
            print(
                "--audit-track2a-sources writes only to " + str(expected_output_dir.resolve()),
                file=sys.stderr,
            )
            return 2
        try:
            result = run_track2a_source_audit(
                data_root=args.data_root,
                results_root=results_root,
                output_dir=expected_output_dir,
                project_root=ROOT,
            )
        except FileExistsError as exc:
            print(
                json.dumps(
                    {"status": "refused_overwrite", "error": str(exc)},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                file=sys.stderr,
            )
            return 2
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0
    if args.publish_missing_reports:
        try:
            result = publish_missing_dev51_reports(output_dir)
        except FileExistsError as exc:
            print(
                json.dumps(
                    {"status": "refused_overwrite", "error": str(exc)},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                file=sys.stderr,
            )
            return 2
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0

    existing = [str(output_dir / name) for name in OUTPUT_FILE_NAMES if (output_dir / name).exists()]
    if existing:
        print(
            json.dumps(
                {"status": "refused_overwrite", "existing_outputs": existing},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )
        return 2
    try:
        summary = run_dev51_clean_pool_fit(
            data_root=args.data_root,
            results_root=results_root,
            output_dir=output_dir,
            project_root=ROOT,
        )
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
