#!/usr/bin/env python
"""Evaluate the selected 2000-epoch endpoint posterior on a new fixed-endpoint test set."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from project_paths import PROJECT_ROOT


SELECTION_REPORT = Path("results/MSCC/endpoint_sbi_evaluation/evaluation_report.json")


def rooted(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--test-dataset", type=Path, required=True)
    result.add_argument("--prior-config", type=Path, default=Path("configs/sbi_0p1c_prior.json"))
    result.add_argument("--author-prior-config", type=Path, default=Path("configs/internal/sbi_0p1c.json"))
    result.add_argument(
        "--source-observation", type=Path,
        default=Path("data/LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy"),
    )
    result.add_argument(
        "--source-report", type=Path,
        default=Path("data/LG_MJ1/observations/cell_1/rpt_200/report.json"),
    )
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--diagnostic-seed", type=int, default=20261010)
    result.add_argument("--prior-domain-samples", type=int, default=1000)
    result.add_argument("--raw-posterior-samples", type=int, default=1000)
    result.add_argument("--max-sampling-time-s", type=float, default=600.0)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from calibration.joule_mj1_endpoint_sbi_dataset import load_endpoint_sbi_dataset
    from calibration.joule_mj1_endpoint_sbi_evaluation import (
        _CountingPosterior,
        estimate_raw_prior_domain,
        evaluate_fixed_endpoint_test,
        load_query_provenance,
        publish_evaluation,
        raw_posterior_domain_report,
        inspect_fixed_endpoint_test,
    )
    from calibration.joule_mj1_endpoint_sbi_train import EndpointSbiPosterior

    if (
        args.diagnostic_seed < 0
        or args.prior_domain_samples < 1
        or args.raw_posterior_samples < 1
        or args.max_sampling_time_s <= 0
    ):
        raise ValueError("seeds, diagnostic sample counts, and timeout must be valid positive values")
    output_dir = rooted(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")

    selection_path = rooted(SELECTION_REPORT)
    selection_report = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_model = dict(selection_report["selected_model"])
    if int(selected_model.get("epochs", -1)) != 2000:
        raise ValueError("fixed independent test uses the previously selected 2000-epoch model")
    reference_root = rooted(Path(selection_report["dataset"]["root"]))
    test_root = rooted(args.test_dataset)
    test_dataset = load_endpoint_sbi_dataset(test_root)
    reference_dataset = load_endpoint_sbi_dataset(reference_root)
    sampling_summary_path = test_root / "smoke_summary.json"
    sampling_summary = json.loads(sampling_summary_path.read_text(encoding="utf-8"))
    reference_summary_path = reference_root / "smoke_summary.json"
    reference_sampling_summary = (
        json.loads(reference_summary_path.read_text(encoding="utf-8"))
        if reference_summary_path.is_file() else None
    )
    audit = inspect_fixed_endpoint_test(
        test_dataset,
        reference_dataset,
        test_smoke_summary=sampling_summary,
        reference_smoke_summary=reference_sampling_summary,
    )
    sampling_report = sampling_summary.get("prior_report")
    if (
        sampling_summary.get("status") != "completed"
        or sampling_summary.get("sampling_mode") != "prior"
        or not isinstance(sampling_report, dict)
        or sampling_report.get("seed") is None
    ):
        raise ValueError("independent test dataset must record completed prior-mode sampling and its seed")
    if (
        int(sampling_summary.get("candidate_count_generated", -1)) != audit["attempt_denominator"]
        or int(sampling_summary.get("candidate_count_requested", -1))
        != int(test_dataset.metadata.get("candidate_count", -2))
    ):
        raise ValueError("sampling summary and test attempt metadata disagree")
    model_dir = rooted(Path(selected_model["artifact_dir"]))
    weight_path = rooted(Path(selected_model["weight_path"]))
    spec = json.loads((model_dir / "estimator_spec.json").read_text(encoding="utf-8"))
    if (
        spec.get("parameter_count") != 11
        or spec.get("observation_dim") != 200
        or spec.get("condition_dim") != 0
    ):
        raise ValueError("selected model must be the fixed 11D / 200D-QV estimator")
    selected_model["selection_evidence_path"] = display(selection_path)
    selected_model["selection_frozen"] = True
    selected_model["input_contract"] = {
        "parameter_dimension": int(spec["parameter_count"]),
        "observation_dimension": int(spec["observation_dim"]),
        "condition_dimension": int(spec["condition_dim"]),
    }
    selected_model["training_data_forward_semantics"] = audit[
        "forward_semantics_comparison"
    ]["reference"]
    if audit["forward_semantics_comparison"]["status"] == "unverified_both_missing":
        selected_model["forward_scope_note"] = (
            "This endpoint model was trained and selected against the historical reference forward. "
            "Actual initialization_semantics were not recorded, so its scores describe that legacy "
            "forward only and do not establish applicability to the corrected forward."
        )

    try:
        query = load_query_provenance(
            test_dataset,
            args.test_dataset,
            rooted(args.source_observation),
            rooted(args.source_report),
        )
    except ValueError as exc:
        query = {
            "verification_status": "query_provenance_rejected",
            "verification_error": str(exc),
            "source_identity_verified": False,
            "measured_q0_event_verified": False,
            "source_matched": False,
        }
        if audit["status"] == "independent_test_ready":
            audit["status"] = "independence_rejected_query_provenance"

    if audit["status"] != "independent_test_ready":
        report = evaluate_fixed_endpoint_test(
            None,
            test_dataset,
            reference_dataset,
            prior_report=None,
            query_provenance=query,
            selected_model=selected_model,
            shuffle_seed=args.diagnostic_seed + 1,
            test_dataset_path=display(test_root),
            reference_dataset_path=display(reference_root),
            test_smoke_summary=sampling_summary,
            reference_smoke_summary=reference_sampling_summary,
        )
        report["status"] = audit["status"]
        report["test_sampling_provenance"] = {
            "candidate_sampling_mode": sampling_summary["sampling_mode"],
            "candidate_sampling_seed": sampling_report["seed"],
            "candidate_count_requested": sampling_summary["candidate_count_requested"],
            "candidate_count_generated": sampling_summary["candidate_count_generated"],
            "sampling_summary_path": display(sampling_summary_path),
        }
        report["created_utc"] = datetime.now(timezone.utc).isoformat()
        publish_evaluation(output_dir, report, None)
        print(json.dumps({"status": report["status"], "report": display(output_dir / "evaluation_report.json")}, indent=2))
        return 2

    prior = json.loads(rooted(args.prior_config).read_text(encoding="utf-8"))
    author_prior = json.loads(rooted(args.author_prior_config).read_text(encoding="utf-8"))
    prior_report = estimate_raw_prior_domain(
        author_prior,
        prior,
        sample_count=args.prior_domain_samples,
        seed=args.diagnostic_seed,
    )
    posterior = _CountingPosterior.load(
        model_dir,
        prior,
        device="cpu",
        model_path=weight_path,
        overdraw=4.0,
        max_rounds=64,
    )
    raw_domain = raw_posterior_domain_report(
        posterior,
        test_dataset.measured_condition_qv,
        author_config=author_prior,
        registered_config=prior,
        count=args.raw_posterior_samples,
        seed=args.diagnostic_seed + 2,
        max_time_s=args.max_sampling_time_s,
    )
    report = evaluate_fixed_endpoint_test(
        posterior,
        test_dataset,
        reference_dataset,
        prior_report=prior_report,
        query_provenance=query,
        selected_model=selected_model,
        shuffle_seed=args.diagnostic_seed + 1,
        raw_posterior_domain=raw_domain,
        test_dataset_path=display(test_root),
        reference_dataset_path=display(reference_root),
        test_smoke_summary=sampling_summary,
        reference_smoke_summary=reference_sampling_summary,
    )
    report["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["device"] = "cpu"
    report["test_sampling_provenance"] = {
        "candidate_sampling_mode": sampling_summary["sampling_mode"],
        "candidate_sampling_seed": sampling_report["seed"],
        "candidate_count_requested": sampling_summary["candidate_count_requested"],
        "candidate_count_generated": sampling_summary["candidate_count_generated"],
        "sampling_summary_path": display(sampling_summary_path),
        "candidate_attempt_count": report["attempt_denominator"],
    }
    report["diagnostic_seeds"] = {
        "prior_domain": args.diagnostic_seed,
        "condition_shuffle": args.diagnostic_seed + 1,
        "raw_posterior_domain": args.diagnostic_seed + 2,
    }
    publish_evaluation(output_dir, report, None)
    print(json.dumps({
        "status": report["status"],
        "attempt_denominator": report["attempt_denominator"],
        "success_count": report["success_count"],
        "test_nll": report.get("test", {}).get("pairwise_nll", {}).get("mean"),
        "report": display(output_dir / "evaluation_report.json"),
    }, indent=2))
    return 0 if report["status"] == "independent_test_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
