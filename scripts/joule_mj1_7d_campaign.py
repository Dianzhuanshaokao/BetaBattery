"""Plan or, only after a named authorization, run one new 7D candidate forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project_paths import data_root as _data_root, resolve_config_path, results_root as _results_root
import sys
import traceback
from typing import Any, Mapping

from calibration.joule_mj1_7d_campaign import (
    assert_campaign_execution_authorized,
    plan_campaign,
    plan_prior_draws,
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_forward_draw(
    draw: Mapping[str, Any],
    *,
    output_dir: Path,
    data_root: Path | None,
    results_root: Path | None,
    simulation_config: Path,
) -> int:
    """Run one fresh-phi DFN candidate. Import the solver stack only here."""
    from degradation.joule_mj1_log_governor import NativeIcStderrThrottle, ProgressLogGovernor
    from scripts import joule_mj1_7d_simulate as simulate

    output_dir = Path(output_dir)
    terminal_path = output_dir / "terminal.json"
    if terminal_path.is_file():
        print(json.dumps({
            "event": "campaign_candidate_already_terminal",
            "candidate_id": draw["candidate_id"],
            "output_dir": str(output_dir),
            "rerun": False,
        }), flush=True)
        return 0
    if output_dir.exists() and any(output_dir.iterdir()):
        print(
            "ERROR: candidate directory exists without a terminal record; resume is not supported",
            file=sys.stderr,
        )
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    sim_contract = json.loads(simulation_config.read_text(encoding="utf-8"))
    code_hashes = {
        relative: simulate._sha256(simulate.PROJECT_ROOT / relative)
        for relative in simulate._REQUIRED_SOURCE_CODE
    }
    loaded = simulate._validate_common_source_contract(
        sim_contract,
        source_code_sha256=code_hashes,
        required_source_code=simulate._REQUIRED_SOURCE_CODE,
    )
    fixed = simulate._build_fixed_inputs(loaded, data_root=data_root, results_root=results_root)
    provenance = simulate._attach_solver_factory(fixed, loaded)
    governor = ProgressLogGovernor()

    def progress(event: Mapping[str, Any]) -> None:
        governor.emit({
            "event": "candidate_progress",
            "candidate_id": draw["candidate_id"],
            **simulate._to_json_value(event),
        })

    def persist(event: Mapping[str, Any], state: Any) -> None:
        # Shared persister: m_cycle and rpt_batch write step artifacts;
        # rpt_complete is acknowledged. Unknown kinds still raise.
        simulate._persist_accepted_step(output_dir, event, state)

    result: dict[str, Any] | None = None
    failure = None
    with NativeIcStderrThrottle(fd=2) as throttle:
        try:
            from calibration.joule_mj1_7d_simulator import simulate_cell_1_7d_candidate

            result = simulate_cell_1_7d_candidate(
                log10_7d_values=draw["seven_d_log10"],
                seven_d_role="explicit_prior_draw",
                on_accepted_step=persist,
                publish_progress=progress,
                **fixed,
            )
        except Exception:
            failure = traceback.format_exc()
        finally:
            governor.close()
        ic_seen, ic_suppressed = throttle.seen, throttle.suppressed
    trajectory = result.get("trajectory", {}) if isinstance(result, Mapping) else {}
    complete = (
        isinstance(result, Mapping)
        and result.get("status") == "completed"
        and trajectory.get("full_cell_1_trajectory_complete") is True
    )
    summary = {
        "candidate_id": draw["candidate_id"],
        "status": None if result is None else result.get("status"),
        "seven_d_log10": list(draw["seven_d_log10"]),
        "generator_fingerprint": draw["generator_fingerprint"],
        "seed_sequence": list(draw["seed_sequence"]),
        "continues_native_state": False,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "likelihood_defined": False,
        "full_cell_1_trajectory_complete": complete,
        "solver_provenance": simulate._to_json_value(provenance),
        "progress_capped_lines": governor.capped_lines,
        "progress_suppressed_identical_lines": governor.suppressed_identical_lines,
        "native_ic_lines_seen": ic_seen,
        "native_ic_lines_suppressed": ic_suppressed,
        "failure_traceback": failure,
    }
    if isinstance(result, Mapping):
        summary["prediction"] = simulate._to_json_value(result.get("prediction"))
        summary["comparison"] = simulate._to_json_value(result.get("comparison"))
    simulate._write_json_atomic(output_dir / "summary.json", summary)
    simulate._write_json_atomic(terminal_path, {
        "candidate_id": draw["candidate_id"],
        "terminal": True,
        "status": summary["status"] if failure is None else "stopped_at_candidate_exception",
        "full_cell_1_trajectory_complete": complete,
        "attempt_policy": "one_attempt_no_refill",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    })
    print(json.dumps({
        "event": "campaign_candidate_terminal",
        "candidate_id": draw["candidate_id"],
        "complete": complete,
    }), flush=True)
    return 0 if complete else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("pilot", "formal"), required=True)
    parser.add_argument("--candidate-id", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--data-root", type=Path, default=_data_root())
    parser.add_argument("--results-root", type=Path, default=_results_root())
    parser.add_argument("--simulation-config", type=Path, default=Path("configs/joule_mj1_7d_simulation.json"))
    args = parser.parse_args(argv)
    contract = json.loads(resolve_config_path(args.config).read_text(encoding="utf-8"))
    if not args.execute:
        plan = plan_campaign(contract, args.scope)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.output_dir / "campaign_plan.json", plan)
        print(json.dumps({
            "event": "campaign_plan_written",
            "scope": args.scope,
            "candidate_ids": plan["candidate_ids"],
            "execution_approved": plan["execution_approved"],
        }), flush=True)
        return 0
    if args.candidate_id is None:
        print("ERROR: --execute requires --candidate-id", file=sys.stderr)
        return 2
    try:
        assert_campaign_execution_authorized(contract)
    except PermissionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    draw = plan_prior_draws(
        campaign_seed=int(contract["campaign_seed"]),
        candidate_ids=[args.candidate_id],
        generator_fingerprint=str(contract["generator_fingerprint"]),
    )[0]
    allowed = {item["candidate_id"] for item in plan_campaign(contract, "formal")["draws"]}
    allowed.update(item["candidate_id"] for item in plan_campaign(contract, "pilot")["draws"])
    if args.candidate_id not in allowed:
        print(f"ERROR: candidate {args.candidate_id} is outside the campaign", file=sys.stderr)
        return 2
    return run_forward_draw(
        draw,
        output_dir=args.output_dir,
        data_root=args.data_root,
        results_root=args.results_root,
        simulation_config=args.simulation_config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
