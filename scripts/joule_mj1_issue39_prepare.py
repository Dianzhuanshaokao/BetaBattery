#!/usr/bin/env python3
"""Issue #39 offline preparation CLI: pairing plan, clean gate, diagnostics, Weibull audit.

This script performs no simulations and submits no Slurm jobs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cccv_simulation.issue39_clean_gate import (  # noqa: E402
    CleanCheckpointRejected,
    validate_clean_dev51_checkpoint,
)
from cccv_simulation.issue39_twin import (  # noqa: E402
    build_pairing_config,
    write_diagnostic_bundle,
)
from cccv_simulation.issue39_weibull import (  # noqa: E402
    audit_damage_histories,
    evaluate_whole_cell_holdout,
    fit_shared_dc,
    history_from_records,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("twin-plan", help="emit Issue #39 U0/T1/T2/T3/U3 pairing config JSON")
    plan.add_argument("--base-lam", type=float, default=None)
    plan.add_argument("--base-lam-log10", type=float, default=None)
    plan.add_argument("--f", type=float, default=0.2)
    plan.add_argument("--lambdas", default="1,3")
    plan.add_argument("--t2-ratio", type=float, default=4.0)
    plan.add_argument("--u3-recal-lam-ratio", type=float, default=None)
    plan.add_argument("--output", type=Path, default=None)

    gate = sub.add_parser("check-clean-checkpoint", help="fail-closed clean Dev51 checkpoint gate")
    gate.add_argument("--checkpoint", type=Path, required=True)
    gate.add_argument("--clean-manifest", type=Path, default=None)
    gate.add_argument("--results-root", type=Path, default=ROOT / "results")
    gate.add_argument("--project-root", type=Path, default=ROOT)
    gate.add_argument("--cell-id", type=int, default=None)
    gate.add_argument("--rpt-cycle", type=int, default=None)
    gate.add_argument("--protocol-history", default=None)
    gate.add_argument("--lineage-tier", choices=("clean_dev51", "historical_mechanism", "synthetic_reference_mechanism", "clean_dev51_cell_conditioned_11d_prior7d_mechanism"), default="clean_dev51")

    diag = sub.add_parser("write-diagnostics", help="extract CSV/JSON diagnostics from a twin ablation report")
    diag.add_argument("--report", type=Path, required=True)
    diag.add_argument("--config", type=Path, default=None)
    diag.add_argument("--output-dir", type=Path, required=True)

    audit = sub.add_parser("audit-weibull-driver", help="audit nonnegative Weibull damage histories from JSON")
    audit.add_argument("--input", type=Path, required=True)
    audit.add_argument("--required-cells", default="")

    calibrate = sub.add_parser("weibull-calibrate", help="fit shared Dc on training cells from JSON histories")
    calibrate.add_argument("--input", type=Path, required=True)
    calibrate.add_argument("--m", type=float, required=True)
    calibrate.add_argument("--phi-max", type=float, required=True)
    calibrate.add_argument("--threshold-fraction", type=float, default=0.5)
    calibrate.add_argument("--horizon-cycle", type=int, default=None)

    evaluate = sub.add_parser("weibull-evaluate", help="whole-cell holdout evaluation from JSON histories")
    evaluate.add_argument("--input", type=Path, required=True)
    evaluate.add_argument("--m", type=float, required=True)
    evaluate.add_argument("--phi-max", type=float, required=True)
    evaluate.add_argument("--threshold-fraction", type=float, default=0.5)
    evaluate.add_argument("--horizon-cycle", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "twin-plan":
        if args.base_lam is not None:
            base_lam = float(args.base_lam)
        elif args.base_lam_log10 is not None:
            base_lam = 10.0 ** float(args.base_lam_log10)
        else:
            print("error: specify --base-lam or --base-lam-log10", file=sys.stderr)
            return 2
        lambdas = [float(v) for v in args.lambdas.split(",") if v.strip()]
        config = build_pairing_config(
            base_lam,
            f=args.f,
            lambdas=lambdas,
            t2_ratio=args.t2_ratio,
            u3_recal_lam_ratio=args.u3_recal_lam_ratio,
        )
        if args.output is not None:
            output = args.output.expanduser().resolve()
            if output.exists():
                print(f"error: refusing to overwrite {output}", file=sys.stderr)
                return 2
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(config, ensure_ascii=False))
        return 0
    if args.command == "check-clean-checkpoint":
        try:
            attestation = validate_clean_dev51_checkpoint(
                args.checkpoint,
                clean_manifest_path=args.clean_manifest,
                results_root=args.results_root,
                project_root=args.project_root,
                expected_cell_id=args.cell_id,
                expected_rpt_cycle=args.rpt_cycle,
                expected_protocol_history=args.protocol_history,
                lineage_tier=args.lineage_tier,
            )
        except CleanCheckpointRejected as exc:
            print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False))
            return 3
        print(json.dumps(attestation, ensure_ascii=False))
        return 0
    if args.command == "write-diagnostics":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
        summary = write_diagnostic_bundle(report, args.output_dir, config=config)
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    if args.command == "audit-weibull-driver":
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        histories = {}
        for cell, item in payload["cells"].items():
            records = item["records"]
            histories[int(cell)] = history_from_records(
                int(cell),
                records,
                reference_scale=float(item["reference_scale"]),
                start_cycle=int(item.get("start_cycle", 0)),
            )
        required = [int(v) for v in args.required_cells.split(",") if v.strip()]
        audit = audit_damage_histories(histories, required_cells=required or None)
        print(json.dumps(audit, ensure_ascii=False))
        return 0
    if args.command == "weibull-calibrate":
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        histories = {
            int(cell): history_from_records(
                int(cell),
                item["records"],
                reference_scale=float(item["reference_scale"]),
                start_cycle=int(item.get("start_cycle", 0)),
            )
            for cell, item in payload["cells"].items()
        }
        observed = {
            int(cell): item.get("observed_knee_cycle")
            for cell, item in payload["cells"].items()
        }
        fit = fit_shared_dc(
            histories,
            observed,
            train_cells=[int(v) for v in payload["train_cells"]],
            m=args.m,
            phi_max=args.phi_max,
            threshold_fraction=args.threshold_fraction,
            horizon_cycle=args.horizon_cycle,
        )
        print(json.dumps(fit, ensure_ascii=False, indent=2))
        return 0
    if args.command == "weibull-evaluate":
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        histories = {
            int(cell): history_from_records(
                int(cell),
                item["records"],
                reference_scale=float(item["reference_scale"]),
                start_cycle=int(item.get("start_cycle", 0)),
            )
            for cell, item in payload["cells"].items()
        }
        observed = {
            int(cell): item.get("observed_knee_cycle")
            for cell, item in payload["cells"].items()
        }
        result = evaluate_whole_cell_holdout(
            histories,
            observed,
            train_cells=[int(v) for v in payload["train_cells"]],
            holdout_cells=[int(v) for v in payload["holdout_cells"]],
            m=args.m,
            phi_max=args.phi_max,
            threshold_fraction=args.threshold_fraction,
            horizon_cycle=args.horizon_cycle,
            baseline_predictions=payload.get("baseline_predictions"),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
