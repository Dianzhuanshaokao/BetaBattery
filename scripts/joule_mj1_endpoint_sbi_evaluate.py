#!/usr/bin/env python
"""Compare endpoint SBI pairwise NLLs and export the selected real-QV draw 0."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from project_paths import PROJECT_ROOT


DEFAULT_MODELS = {
    "epochs_5000": (
        Path("results/MSCC/endpoint_sbi_train_formal1000_47042"),
        Path("model/11D/endpoint_sbi_epochs_five_thousand_47042/estimator.pt"),
    ),
    "epochs_2000": (
        Path("model/11D/endpoint_sbi_epochs_two_thousand_47045"),
        None,
    ),
}


def rooted(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("use NAME=PATH")
    name, path = text.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("use non-empty NAME=PATH")
    return name, Path(path)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dataset-root", type=Path, default=Path("results/MSCC/endpoint_sbi_prior_1000_47040"))
    result.add_argument("--model", action="append", metavar="NAME=ARTIFACT_DIR")
    result.add_argument("--weights", action="append", metavar="NAME=WEIGHT_PATH")
    result.add_argument("--prior-config", type=Path, default=Path("configs/sbi_0p1c_prior.json"))
    result.add_argument("--author-prior-config", type=Path, default=Path("configs/internal/sbi_0p1c.json"))
    result.add_argument("--source-observation", type=Path, default=Path("data/LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy"))
    result.add_argument("--source-report", type=Path, default=Path("data/LG_MJ1/observations/cell_1/rpt_200/report.json"))
    result.add_argument("--output-dir", type=Path, default=Path("results/MSCC/endpoint_sbi_evaluation"))
    result.add_argument("--sample-count", type=int, default=1000)
    result.add_argument("--raw-prior-count", type=int, default=1000)
    result.add_argument("--seed", type=int, default=20261010)
    result.add_argument("--max-prior-proposals", type=int)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from calibration.joule_mj1_endpoint_sbi_dataset import load_endpoint_sbi_dataset
    from calibration.joule_mj1_endpoint_sbi_evaluation import (
        _CountingPosterior,
        bounded_posterior_draws,
        bounded_prior_rejection_report,
        build_draw0_candidate_document,
        estimate_raw_prior_domain,
        evaluate_model_pairwise_nll,
        load_query_provenance,
        publish_evaluation,
        raw_posterior_domain_report,
        select_model_by_validation_nll,
    )
    from calibration.joule_mj1_endpoint_sbi_train import EndpointSbiPosterior
    from calibration.joule_mj1_endpoint_sbi_training import build_endpoint_training_inputs

    model_args = [named_path(item) for item in args.model] if args.model else [
        (name, paths[0]) for name, paths in DEFAULT_MODELS.items()
    ]
    if len(model_args) != 2 or len({name for name, _ in model_args}) != 2:
        raise ValueError("supply exactly two uniquely named models for the fixed 5000/2000 comparison")
    weight_args = dict(named_path(item) for item in (args.weights or []))
    if len(weight_args) != len(args.weights or []) or set(weight_args) - {name for name, _ in model_args}:
        raise ValueError("--weights entries must be unique and match declared model names")
    default_weights = {name: paths[1] for name, paths in DEFAULT_MODELS.items() if paths[1]}
    weight_args = {**default_weights, **weight_args}
    if args.sample_count < 1 or args.raw_prior_count < 1 or args.seed < 0:
        raise ValueError("sample counts must be positive and seed non-negative")
    output_dir = rooted(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")

    dataset_root = rooted(args.dataset_root)
    dataset = load_endpoint_sbi_dataset(dataset_root)
    if (dataset.success_count, dataset.train_count, dataset.validation_count) != (531, 477, 54):
        raise ValueError("evaluation requires the fixed 531-row dataset and 477/54 split")
    if int(dataset.native_condition["cell_id"]) != 1 or int(dataset.native_condition["rpt_cycle"]) != 200:
        raise ValueError("evaluation requires the fixed cell1/RPT200 endpoint dataset")

    prior = json.loads(rooted(args.prior_config).read_text(encoding="utf-8"))
    author_prior = json.loads(rooted(args.author_prior_config).read_text(encoding="utf-8"))
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior)
    if inputs["condition_dim"] != 0 or np.asarray(inputs["x_train"]).shape[1] != 200:
        raise ValueError("fixed evaluation input must be the registered 200D Q-V observation")
    query = load_query_provenance(
        dataset,
        args.dataset_root,
        rooted(args.source_observation),
        rooted(args.source_report),
    )

    domain = estimate_raw_prior_domain(
        author_prior, prior, sample_count=args.raw_prior_count, seed=args.seed
    )
    prior_sampling = bounded_prior_rejection_report(
        prior, count=args.sample_count, seed=args.seed + 1,
        max_proposals=args.max_prior_proposals,
    )
    model_results = {}
    model_artifacts = {}
    for name, relative_dir in model_args:
        artifact_dir = rooted(relative_dir)
        spec_path, report_path = artifact_dir / "estimator_spec.json", artifact_dir / "training_report.json"
        if not spec_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(f"model {name!r} needs estimator_spec.json and training_report.json")
        spec, training = json.loads(spec_path.read_text()), json.loads(report_path.read_text())
        if spec.get("observation_dim") != 200 or spec.get("parameter_count") != 11:
            raise ValueError(f"model {name!r} must use all 11D coordinates and 200D Q-V")
        if training.get("train_ids") != dataset.train_ids.tolist() or training.get(
            "validation_ids"
        ) != dataset.validation_ids.tolist():
            raise ValueError(f"model {name!r} does not use the fixed train/validation split")
        weight_path = rooted(weight_args[name]) if name in weight_args else artifact_dir / "estimator.pt"
        if not weight_path.is_file():
            raise FileNotFoundError(f"model weights not found: {weight_path}")
        posterior = EndpointSbiPosterior.load(
            artifact_dir, prior, device="cpu", model_path=weight_path
        )
        metrics = evaluate_model_pairwise_nll(
            posterior, inputs, dataset.train_ids, dataset.validation_ids,
            prior_nll=domain["prior_only_negative_log_density"],
            shuffle_seed=args.seed + 2,
        )
        raw_domain = raw_posterior_domain_report(
            posterior, dataset.measured_condition_qv,
            author_config=author_prior, registered_config=prior,
            count=args.sample_count, seed=args.seed + 3,
        )
        model_artifacts[name] = (artifact_dir, weight_path, training)
        model_results[name] = {
            "artifact_dir": display(artifact_dir), "weight_path": display(weight_path),
            "epochs": training["epochs"], "seed": training["seed"],
            "steps_per_epoch": training["steps_per_epoch"],
            "optimizer_steps": training["optimizer_steps"],
            "rows_per_epoch": training["rows_per_epoch"],
            "last_minibatch_loss_not_used_for_selection": training["final_train_loss"],
            "raw_posterior_domain": raw_domain,
            **metrics,
        }
        model_results[name]["training_nll"] = metrics["training"]["pairwise_nll"]
        model_results[name]["validation_nll"] = metrics["validation"]["pairwise_nll"]

    selected_name = select_model_by_validation_nll(model_results)
    selected_dir, selected_weights, selected_training = model_artifacts[selected_name]
    selected = _CountingPosterior.load(
        selected_dir, prior, device="cpu", model_path=selected_weights,
        overdraw=4.0, max_rounds=64,
    )
    draws, sampling = bounded_posterior_draws(
        selected, dataset.measured_condition_qv, count=args.sample_count,
        seed=args.seed + 4,
    )
    selected_metadata = {
        "name": selected_name,
        "artifact_dir": display(selected_dir),
        "weight_path": display(selected_weights),
        "epochs": selected_training["epochs"],
        "seed": selected_training["seed"],
        "validation_negative_log_density": model_results[selected_name]["validation_nll"]["mean"],
        "selection_basis": "lowest mean pairwise NLL over all 54 frozen validation rows",
        "selection_evidence_path": display(output_dir / "evaluation_report.json"),
    }
    candidate = None
    if sampling["status"] == "bounded_rejection_complete":
        candidate = build_draw0_candidate_document(
            draws[0], prior_config=prior, selected_model=selected_metadata,
            query_provenance=query,
        )

    report = {
        "schema_version": 1,
        "experiment": "SBI_endpoint_conditioned",
        "status": "endpoint_sbi_evaluation_complete" if candidate else "posterior_sampling_failed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "dataset": {
            "root": display(dataset_root), "candidate_attempts": dataset.metadata["candidate_count"],
            "successful_rows": dataset.success_count, "train_count": dataset.train_count,
            "validation_count": dataset.validation_count, "input_dim": 200,
            "condition_dim": 0, "solver_success_conditioned": True,
        },
        "query_provenance": query,
        "raw_prior_domain": domain,
        "bounded_prior_rejection_sampling": prior_sampling,
        "models": model_results,
        "selected_model": selected_metadata,
        "bounded_posterior_rejection_sampling": sampling,
        "draw_index_zero": {
            "candidate_exported": candidate is not None,
            "draw_index": 0 if candidate else None,
            "posterior_mean_used": False,
            "real_curve_residual_used_for_selection": False,
        },
        "epoch_note": (
            "Each epoch is one optimizer update on one shuffled 256-row batch from 477 training rows. "
            "Full-split train/validation NLLs above are separately recomputed pairwise; final minibatch "
            "loss is not used for model selection."
        ),
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
        "limitations": [
            "Validation is on successful synthetic forwards and is solver-success-conditioned.",
            "The stored query exactly matches the cell1/RPT200 encoded Q-V; source identity and measured Q=0 event remain unverified.",
            "NLL does not establish parameter truth, identifiability, applicability, or cross-endpoint validity.",
            "This evaluation does not execute mapping, RPT tail, preparation, or MSCC P2D.",
        ],
    }
    publish_evaluation(output_dir, report, candidate)
    print(json.dumps({
        "status": report["status"], "selected_model": selected_name,
        "validation_nll": {name: value["validation_nll"]["mean"] for name, value in model_results.items()},
        "candidate": display(output_dir / "draw0_candidate.json") if candidate else None,
        "report": display(output_dir / "evaluation_report.json"),
    }, indent=2))
    return 0 if candidate else 2


if __name__ == "__main__":
    raise SystemExit(main())
