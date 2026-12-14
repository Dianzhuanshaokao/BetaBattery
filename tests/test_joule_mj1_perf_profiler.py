"""Unit and lightweight integration tests for the MJ1 runtime profiler."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from cccv_simulation.perf_profiler import (
    COUNT_NAMES,
    PHASE_NAMES,
    RuntimeProfiler,
    parse_idaklu_print_stats,
    reconcile_exclusive_phases,
    solve_exclusive_breakdown,
)
from scripts import joule_mj1_perf_benchmark as bench


PYBAMMSOLVERS_060_SAMPLE = """\
Solver Stats:
\tNumber of steps = 21
\tNumber of calls to residual function = 31
\tNumber of calls to residual function in preconditioner = 0
\tNumber of linear solver setup calls = 9
\tNumber of error test failures = 1
\tMethod order used on last step = 2
\tMethod order used on next step = 2
\tInitial step size = 0.012091411612090595
\tStep size on last step = 7.837998155081067
\tStep size on next step = 15.675996310162134
\tCurrent internal time reached = 60.0
\tNumber of nonlinear iterations performed = 31
\tNumber of nonlinear convergence failures = 0
\tNumber of Jacobian evaluations = 9
"""


def test_parse_idaklu_print_stats_parses_pybammsolvers_060_and_last_block():
    parsed = parse_idaklu_print_stats(PYBAMMSOLVERS_060_SAMPLE)
    assert parsed == {
        "nsteps": 21,
        "nfevals": 31,
        "njevals": 9,
        "netfails": 1,
        "ncfn": 0,
    }

    second_block = PYBAMMSOLVERS_060_SAMPLE.replace("Number of steps = 21", "Number of steps = 42").replace(
        "Number of calls to residual function = 31", "Number of calls to residual function = 64"
    )
    parsed_last = parse_idaklu_print_stats(PYBAMMSOLVERS_060_SAMPLE + "\n" + second_block)
    assert parsed_last == {
        "nsteps": 42,
        "nfevals": 64,
        "njevals": 9,
        "netfails": 1,
        "ncfn": 0,
    }


def test_parse_idaklu_print_stats_incomplete_or_empty_returns_none():
    assert parse_idaklu_print_stats("") is None
    assert parse_idaklu_print_stats("unrelated stdout") is None
    incomplete = "\n".join(PYBAMMSOLVERS_060_SAMPLE.splitlines()[:-2])
    assert parse_idaklu_print_stats(incomplete) is None


def test_exclusive_reconciliation_and_no_double_counting():
    breakdown = solve_exclusive_breakdown(
        10.0,
        build_for_experiment_s=1.5,
        solver_setup_s=0.8,
        consistent_ic_s=0.4,
        integration_s=6.0,
    )
    assert math_close(breakdown["solve_step_other_s"], 1.3)
    phases = {
        "forward_and_model_init_s": 0.5,
        "wetted_domain_mapping_s": 0.2,
        "initial_state_audit_s": 0.3,
        "experiment_simulation_init_s": 0.1,
        "solve_build_for_experiment_s": breakdown["solve_build_for_experiment_s"],
        "solve_step_setup_s": breakdown["solve_step_setup_s"],
        "solve_step_consistent_ic_s": breakdown["solve_step_consistent_ic_s"],
        "solve_step_integration_s": breakdown["solve_step_integration_s"],
        "solve_step_other_s": breakdown["solve_step_other_s"],
        "post_solve_extraction_and_boundary_s": 0.4,
    }
    rec = reconcile_exclusive_phases(11.6, phases)
    assert math_close(rec["phase_sum_s"], 11.5)
    assert math_close(rec["unaccounted_overhead_s"], 0.1)
    assert math_close(rec["unaccounted_overhead_fraction"], 0.1 / 11.6)


def math_close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol


def test_profiler_hooks_restore_and_no_double_count_on_real_spm_experiment():
    import pybamm
    from pybamm.solvers.base_solver import BaseSolver
    from pybamm.solvers.idaklu_solver import IDAKLUSolver

    orig_sim_solve = pybamm.Simulation.solve
    orig_sim_build = pybamm.Simulation.build_for_experiment
    orig_setup = IDAKLUSolver.set_up
    orig_step = BaseSolver.step

    profiler = RuntimeProfiler()

    def base_solver_factory():
        return pybamm.IDAKLUSolver(options={"print_stats": False, "num_threads": 1, "num_solvers": 1, "compile": False})

    wrapped_factory = profiler.instrument_solver_factory(base_solver_factory)
    model = pybamm.lithium_ion.SPM()
    exp = pybamm.Experiment(["Discharge at 1C for 20 seconds", "Rest for 10 seconds"])

    with profiler:
        with profiler.item("spm_cycle", "cccv_cycle", {"cycle_number": 1}):
            solver = wrapped_factory()
            assert solver.options["print_stats"] is True
            assert solver.options["num_threads"] == 1
            assert solver.options["num_solvers"] == 1
            assert solver.options["compile"] is False
            sim = pybamm.Simulation(model, experiment=exp, solver=solver)
            sol = sim.solve(calc_esoh=False)
            assert sol is not None

    # Clean restoration check
    assert pybamm.Simulation.solve is orig_sim_solve
    assert pybamm.Simulation.build_for_experiment is orig_sim_build
    assert IDAKLUSolver.set_up is orig_setup
    assert BaseSolver.step is orig_step

    totals = profiler.totals()
    item = totals["items"][0]
    assert item["counts"]["solver_factory_count"] == 1
    assert item["counts"]["build_for_experiment_count"] == 1
    assert item["counts"]["param_process_model_count"] >= 1
    assert item["counts"]["discretise_model_count"] >= 1
    assert item["counts"]["solver_setup_count"] >= 1
    assert item["counts"]["step_solve_count"] == 2
    assert item["phase_seconds"]["solve_step_integration_s"] > 0.0
    assert item["phase_seconds"]["solve_build_for_experiment_s"] > 0.0
    assert abs(item["phase_reconciliation"]["unaccounted_overhead_fraction"]) < 0.02

    stats = item["idaklu_stats"]
    assert stats["step_attempt_count"] == 2
    assert stats["parsed_step_count"] == 2
    assert stats["parsed_step_coverage_ratio"] == 1.0
    assert stats["totals"]["nsteps"] > 0
    assert stats["totals"]["nfevals"] > 0
    assert stats["totals"]["njevals"] > 0


def test_profiler_observe_rpt_progress_handles_final_publish_and_partial_stats(monkeypatch):
    import pybamm
    import cccv_simulation.ageing_forward as ageing
    import cccv_simulation.cccv_engine as engine_mod
    import cccv_simulation.rpt_protocol as rpt
    import cccv_simulation.state_transfer as state_transfer
    import cccv_simulation.wetted_domain_forward as forward

    # Verify observe_rpt_progress opens, closes, and ignores duplicate final publish(result).
    profiler = RuntimeProfiler()
    batch_meta = {
        "batch_index": 37,
        "mode_c_rate": 0.5,
        "kind": "full_discharge",
        "soc_index": None,
        "nominal_soc_target_pct": None,
        "reference_id": "cell_8_fresh_first_logged_voltage",
    }
    with profiler:
        profiler.observe_rpt_progress({
            "status": "running",
            "current_batch": {**batch_meta, "status": "running", "accepted_for_continuation": False},
        })
        assert profiler.current_item_id == "rpt_batch_37"
        profiler.current.step_attempts.append({
            "phase": "rpt400_0p5c_full_discharge_cc_00",
            "stdout": PYBAMMSOLVERS_060_SAMPLE,
            "failed": False,
            "step_solve_wall_s": 0.1,
            "integration_time_s": 0.08,
        })
        profiler.current.step_attempts.append({
            "phase": "rpt400_0p5c_full_discharge_cv_01",
            "stdout": "missing stats block",
            "failed": False,
            "step_solve_wall_s": 0.05,
            "integration_time_s": 0.04,
        })
        profiler.observe_rpt_progress({
            "status": "running",
            "current_batch": {**batch_meta, "status": "completed", "accepted_for_continuation": True},
        })
        assert profiler.current_item_id is None
        # Final publish(result) at end of run_nominal_rpt repeats batch 37 with completed status.
        profiler.observe_rpt_progress({
            "status": "completed",
            "current_batch": {**batch_meta, "status": "completed", "accepted_for_continuation": True},
        })
        assert len(profiler.items) == 1
        item = profiler.totals()["items"][0]
        assert item["idaklu_stats"]["totals"] is None
        assert item["idaklu_stats"]["parsed_step_coverage_ratio"] == 0.5
        assert item["idaklu_stats"]["reason"] == "one_or_more_steps_did_not_emit_a_complete_parseable_stats_block"

    # Also test _phase_detail_wrapper actually wraps rebuild_boundary_and_handoff cleanly.
    called = []
    monkeypatch.setattr(engine_mod, "rebuild_boundary_and_handoff", lambda rec: (called.append(rec), ("b", "h"))[1])
    profiler2 = RuntimeProfiler()
    with profiler2:
        with profiler2.item("c1", "cccv_cycle"):
            b, h = engine_mod.rebuild_boundary_and_handoff({"ok": True})
            assert (b, h) == ("b", "h")
    assert called == [{"ok": True}]
    assert profiler2.totals()["items"][0]["detail_seconds"]["rebuild_boundary_and_handoff_s"] >= 0.0


def test_checkpoint_roundtrip_compare_and_summarize_staging(tmp_path: Path):
    @dataclass
    class DummyObj:
        val: float

    sol_a = SimpleNamespace(all_ys=[np.array([[1.0, 2.5], [3.0, 4.25]])])
    sol_b = SimpleNamespace(all_ys=[np.array([[1.0, 2.5], [3.0, 4.25]])])
    reloaded = SimpleNamespace(
        native_solution=sol_b,
        model_time_s=1234.5,
        boundary=DummyObj(0.95),
        pending_handoff=DummyObj(0.94),
        mechanical_lam_increment_mol=1.2e-5,
        seven_d_log10_values=(-17.54, -4.52, -7.0, -10.0, -17.52, -8.4, -25.0),
        sei_reference_thickness_m=4.86e-9,
    )
    cmp_ok = bench._checkpoint_roundtrip_compare(
        expected_solution=sol_a,
        expected_model_time_s=1234.5,
        expected_boundary=DummyObj(0.95),
        expected_handoff=DummyObj(0.94),
        expected_lam=1.2e-5,
        expected_seven_d=(-17.54, -4.52, -7.0, -10.0, -17.52, -8.4, -25.0),
        expected_sei_ref=4.86e-9,
        reloaded=reloaded,
    )
    assert cmp_ok["exact_match"] is True
    assert cmp_ok["native_state_max_abs_diff"] == 0.0

    # Test summarize_staging on synthetic staged files
    staging = tmp_path / "staging"
    staging.mkdir()
    phases = {k: 0.1 for k in PHASE_NAMES}
    phases["solve_step_integration_s"] = 1.0
    counts = {k: 1 for k in COUNT_NAMES}
    prof_totals = {
        "outer_wall_s": 1.9,
        "phase_seconds": phases,
        "phase_reconciliation": reconcile_exclusive_phases(1.9, phases),
        "counts": counts,
        "items": [],
        "stdout_capture": {"enabled": True},
        "idaklu_options": {"print_stats": True},
    }
    cycles_payload = {
        "benchmark": "A",
        "status": "passed",
        "vmhwm_mib": 128.0,
        "input_load_time_s": 0.2,
        "total_benchmark_wall_s": 2.5,
        "summary_timings": {
            "total_10_cycles_wall_s": 1.9,
            "cycle_1_first_timed_cycle_from_loaded_checkpoint_s": 0.3,
            "cycles_2_to_10_median_s": 0.18,
            "cycles_2_to_10_mean_s": 0.18,
            "cycles_2_to_10_min_s": 0.16,
            "cycles_2_to_10_max_s": 0.20,
        },
        "profiler_totals": prof_totals,
        "idaklu_stats_aggregate": {"parsed_step_count": 60, "step_attempt_count": 60, "parsed_step_coverage_ratio": 1.0},
        "step_phase_summary": {"slowest_step_phase": {"phase": "CC1", "step_solve_wall_total_s": 0.5, "step_solve_wall_mean_s": 0.05}},
        "archive_verification": {"all_passed": True, "max_capacity_abs_diff_ah": 0.0, "max_model_time_abs_diff_s": 0.0, "max_abs_li_residual_mol": 1e-14, "max_abs_pore_volume_residual_m3": 0.0, "per_cycle": []},
        "reconciliation_passed": True,
    }
    rpt_payload = {
        "benchmark": "B",
        "scope_note": "complete nominal two-mode RPT after counterfactual D400",
        "status": "passed",
        "vmhwm_mib": 256.0,
        "input_load_time_s": 0.3,
        "rpt_call_wall_s": 2.0,
        "checkpoint_save_time_s": 0.05,
        "checkpoint_reload_time_s": 0.04,
        "total_benchmark_wall_s": 3.0,
        "summary_timings": {
            "batches_outer_wall_sum_s": 1.9,
            "slowest_batch": {"item_id": "rpt_batch_00", "wall_time_s": 0.5},
        },
        "profiler_totals": prof_totals,
        "idaklu_stats_aggregate": {"parsed_step_count": 144, "step_attempt_count": 144, "parsed_step_coverage_ratio": 1.0},
        "step_phase_summary": {"slowest_step_phase": {"phase": "rpt400_0p1c_full_charge_cc_00", "step_solve_wall_total_s": 0.4, "step_solve_wall_mean_s": 0.4}},
        "archive_verification": {"all_batches_passed": True, "per_batch": []},
        "checkpoint_roundtrip": cmp_ok,
        "reconciliation_passed": True,
    }
    (staging / "cycles_benchmark.json").write_text(json.dumps(cycles_payload), encoding="utf-8")
    (staging / "rpt_benchmark.json").write_text(json.dumps(rpt_payload), encoding="utf-8")
    summary = bench.summarize_staging(staging)
    assert summary["status"] == "passed"
    assert (staging / "baseline_summary.json").is_file()
    assert (staging / "baseline_report.md").is_file()


def test_preflight_runs_solver_free_if_data_available():
    data_dir = Path("/home/zxsun/BetaBattery/data")
    results_dir = Path("/home/zxsun/BetaBattery/results")
    if not (
        (results_dir / bench.RPT200_CHECKPOINT_REL).is_file()
        and (results_dir / bench.PRE_RPT400_CHECKPOINT_REL).is_file()
        and (data_dir / "LG_MJ1").is_dir()
    ):
        pytest.skip("Cluster read-only inputs not present")
    res = bench.run_preflight(data_dir, results_dir)
    assert res["status"] == "passed"
    assert res["simulation_executed"] is False
    assert res["benchmark_a"]["last_accepted_cycle"] == 200
    assert res["benchmark_b"]["d400_provenance_matches_rpt400_batch0"] is True
    assert res["benchmark_b"]["expected_batch_count"] == 38
    assert res["benchmark_b"]["expected_step_count"] == 144


def test_benchmark_a_engine_accepts_run_cycle_201_202_with_mock_forward(monkeypatch):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine, _CYCLE_PHASES
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    results_dir = Path("/home/zxsun/BetaBattery/results")
    ckpt_path = results_dir / bench.RPT200_CHECKPOINT_REL
    if not ckpt_path.is_file():
        pytest.skip("Cluster read-only inputs not present")

    ck = load_endpoint_checkpoint(ckpt_path)
    comps = bench._build_cell8_runtime_components(
        ck, rpt_cycle_label=200, eleven_d_source_label="test_mock"
    )

    class StubForward(JouleMj1WettedDomainForward):
        def __init__(self, **kwargs):
            self.parameter_values = kwargs["full_parameter_values"]

        def run_coupled_m_cycle(self, **kwargs):
            cycle = int(kwargs["cycle_number"])
            assert kwargs["protocol_code"] == "M"
            assert kwargs["allow_counterfactual_transition"] is True
            t0 = 0.0
            steps = []
            for idx, phase in enumerate(_CYCLE_PHASES):
                t1 = t0 + 100.0
                steps.append({
                    "phase": phase,
                    "event_completed": True,
                    "start_time_s": t0,
                    "end_time_s": t1,
                    "discharge_capacity_change_ah": 0.5 if "discharge" in phase else -0.5,
                })
                t0 = t1
            return {
                "status": "completed",
                "accepted_for_continuation": True,
                "mechanical_lam_increment_mol": float(kwargs["mechanical_lam_increment_mol"]),
                "whole_cell_lithium_balance_residual_mol": 0.0,
                "boundary_update": {"accepted": True, "diagnostics": {"physical_pore_volume_conservation_residual_m3": 0.0}},
                "forward": {
                    "status": "completed",
                    "all_named_events_completed": True,
                    "step_results": steps,
                    "continuation_solution": ck.native_solution,
                    "continuation_state_provenance": {
                        "cell_id": 8,
                        "completed_cycle": cycle,
                        "completed_event": "m_cycle_complete",
                        "protocol_code": "M",
                        "state_kind": "pybamm_solution",
                    },
                },
            }

    import cccv_simulation.cccv_engine as engine_mod
    monkeypatch.setattr(
        engine_mod,
        "rebuild_boundary_and_handoff",
        lambda rec: (ck.boundary, ck.pending_handoff),
    )
    eng = JouleMj1CCCVEngine(
        candidate=comps["candidate"],
        state=ck.native_solution,
        boundary=ck.boundary,
        pending_handoff=ck.pending_handoff,
        mechanical_lam_increment_mol=float(ck.mechanical_lam_increment_mol),
        model_time_s=float(ck.model_time_s),
        state_provenance=dict(ck.provenance),
        protocol_history=comps["protocol_history"],
        solver_factory=comps["solver_factory"],
        var_pts=comps["var_pts"],
        amount_tolerance_mol=comps["amount_tolerance_mol"],
        volume_tolerance_m3=comps["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=comps["ec_partial_molar_volume_m3_mol"],
        max_step_duration=comps["max_step_duration"],
        forward_factory=StubForward,
        equation_diagnostic=comps["equation_diagnostic"],
        seven_d_source=comps["seven_d_source"],
        counterfactual_protocol_code="M",
        research_full_nominal_rpt_tail=True,
    )
    r201 = eng.run_cycle(201)
    assert r201["status"] == "completed", r201.get("failure_message")
    assert r201["accepted_for_continuation"] is True
    r202 = eng.run_cycle(202)
    assert r202["status"] == "completed", r202.get("failure_message")
    assert r202["accepted_for_continuation"] is True
