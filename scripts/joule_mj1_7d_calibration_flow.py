"""Plan posterior sampling, SBC, and descriptive P2D replay. Execution stays gated."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_paths import data_root as _data_root, resolve_config_path, results_root as _results_root
import sys

import numpy as np

from calibration.joule_mj1_7d_calibration_flow import (
    assert_flow_execution_authorized,
    assert_training_release_allowed,
    flow_plan,
    sbc_report,
)
from calibration.joule_mj1_7d_campaign import plan_prior_draws


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("plan", "ranks", "sample", "sbc", "p2d"), required=True)
    parser.add_argument("--scope", choices=("pilot", "formal"), default="pilot")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--training-manifest", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--theta", type=Path)
    parser.add_argument("--candidate-id", type=int)
    parser.add_argument("--posterior-dir", type=Path)
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--training-config", type=Path, default=Path("configs/joule_mj1_7d_posterior.json"))
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    args = parser.parse_args(argv)
    contract = json.loads(resolve_config_path(args.config).read_text(encoding="utf-8"))
    if args.stage == "plan" and not args.execute:
        plan = flow_plan(contract)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.output_dir / "calibration_flow_plan.json", plan)
        print(json.dumps({"event": "calibration_flow_plan_written", "execution_approved": False}), flush=True)
        return 0
    if args.stage == "ranks":
        if args.theta is None or args.samples is None:
            print("ERROR: SBC ranks require --theta and --samples", file=sys.stderr)
            return 2
        report = sbc_report(np.load(args.theta), np.load(args.samples))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.output_dir / "sbc_ranks.json", report)
        print(json.dumps({
            "event": "sbc_ranks_written",
            "simulation_count": report["simulation_count"],
            "calibration_claim_allowed": report["calibration_claim_allowed"],
            "joule_parameter_truth_available": False,
        }), flush=True)
        return 0
    try:
        assert_flow_execution_authorized(contract)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.training_manifest is None:
        print("ERROR: executed calibration flow requires --training-manifest", file=sys.stderr)
        return 2
    manifest = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    try:
        assert_training_release_allowed(manifest)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.stage == "sample":
        if args.posterior_dir is None or args.observation is None:
            print("ERROR: posterior sampling requires --posterior-dir and --observation", file=sys.stderr)
            return 2
        from calibration.joule_mj1_7d_calibration_flow import sample_released_posterior
        from calibration.joule_mj1_7d_posterior import load_seven_d_posterior

        training_config = json.loads(args.training_config.read_text(encoding="utf-8"))
        posterior = load_seven_d_posterior(args.posterior_dir, config=training_config, device="cpu")
        raw = np.load(args.observation)
        drawn = sample_released_posterior(
            posterior,
            raw,
            sample_count=int(contract["posterior_sample_count"]),
            training_manifest=manifest,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.output_dir / "samples_log10.npy", drawn["samples_log10"])
        _write_json(args.output_dir / "posterior_sample.json", {
            "sample_count": drawn["sample_count"],
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "dataset_identity": "joule_adapted",
            "sbc_theta_is_simulation_label": False,
            "joule_parameter_truth_available": False,
        })
        return 0
    if args.stage == "sbc":
        if args.candidate_id is None:
            print("ERROR: SBC execution requires --candidate-id", file=sys.stderr)
            return 2
        start = int(contract["sbc_candidate_id_start"])
        count = int(contract["sbc_pilot_simulations"] if args.scope == "pilot" else contract["sbc_formal_min_simulations"])
        allowed = set(range(start, start + count))
        if args.candidate_id not in allowed:
            print(f"ERROR: SBC candidate {args.candidate_id} is outside the {args.scope} block", file=sys.stderr)
            return 2
        draw = plan_prior_draws(
            campaign_seed=int(contract["sbc_seed"]),
            candidate_ids=[args.candidate_id],
            generator_fingerprint="cell1_rpt100_draw942_sbc_simulation_label",
        )[0]
        from scripts.joule_mj1_7d_campaign import run_forward_draw

        return run_forward_draw(
            draw,
            output_dir=args.output_dir,
            data_root=args.data_root,
            results_root=args.results_root,
            simulation_config=Path(contract.get("simulation_config", "configs/joule_mj1_7d_simulation.json")),
        )
    if args.samples is None or args.candidate_id is None:
        print("ERROR: P2D replay requires --samples and --candidate-id", file=sys.stderr)
        return 2
    from calibration.joule_mj1_7d_calibration_flow import select_p2d_replay_draws

    samples = np.load(args.samples)
    count = int(contract["p2d_replay_pilot_count"] if args.scope == "pilot" else contract["p2d_replay_formal_count"])
    selected = select_p2d_replay_draws(samples, count=count, seed=int(contract["p2d_replay_seed"]))
    start = int(contract["p2d_replay_candidate_id_start"])
    offset = args.candidate_id - start
    if offset < 0 or offset >= len(selected["seven_d_log10"]):
        print("ERROR: P2D candidate id is outside the selected replay rows", file=sys.stderr)
        return 2
    draw = {
        "candidate_id": args.candidate_id,
        "seven_d_log10": selected["seven_d_log10"][offset],
        "generator_fingerprint": "posterior_draw_descriptive_p2d_replay",
        "seed_sequence": [int(contract["p2d_replay_seed"]), args.candidate_id],
    }
    from scripts.joule_mj1_7d_campaign import run_forward_draw

    return run_forward_draw(
        draw,
        output_dir=args.output_dir,
        data_root=args.data_root,
        results_root=args.results_root,
        simulation_config=Path(contract.get("simulation_config", "configs/joule_mj1_7d_simulation.json")),
    )


if __name__ == "__main__":
    raise SystemExit(main())
