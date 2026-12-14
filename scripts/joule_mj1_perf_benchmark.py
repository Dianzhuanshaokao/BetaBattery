#!/usr/bin/env python3
"""Reproducible single-core runtime benchmark for MJ1 native CCCV + RPT."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.perf_profiler import COUNT_NAMES, PHASE_NAMES, RuntimeProfiler


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_RELATIVE = Path("CCCV/issue36_perf/round1_baseline")
DEFAULT_STAGING_RELATIVE = Path("CCCV/issue36_perf/.staging_round1_baseline")

P1_02_CELL8_DIR = Path("MSCC/joule_mj1_cccv_stage_a_uniform_native/p1_02/cell_8")
RPT200_CHECKPOINT_REL = P1_02_CELL8_DIR / "rpt_200/continuation_tail/endpoint_checkpoint.json"
RPT300_CYCLES_DIR_REL = P1_02_CELL8_DIR / "rpt_300"

R4_PHYS_DIR_REL = Path("CCCV/issue33_digital_twin/round4/physical_accuracy")
PRE_RPT400_CHECKPOINT_REL = R4_PHYS_DIR_REL / "pre_rpt400_state/endpoint_checkpoint.json"
RPT400_JSON_REL = R4_PHYS_DIR_REL / "rpt400.json"
PHYSICAL_RECORDS_REL = R4_PHYS_DIR_REL / "physical_records.jsonl"

TOL_CYCLE_CAP_AH = 1e-6
TOL_CYCLE_TIME_S = 1e-3
TOL_LI_RESIDUAL_MOL = 1e-12
TOL_LI_ARCHIVE_DIFF_MOL = 1e-11
TOL_PORE_RESIDUAL_M3 = 1e-15
TOL_RPT_CAP_AH = 1e-6
TOL_RPT_TIME_S = 1e-2
TOL_UNACCOUNTED_FRACTION = 0.02


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default_data_dir() -> Path:
    return Path(os.environ.get("BETABATTERY_DATA_DIR", REPO_ROOT / "data")).expanduser().resolve()


def _default_results_dir() -> Path:
    return Path(os.environ.get("BETABATTERY_RESULTS_DIR", REPO_ROOT / "results")).expanduser().resolve()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    return str(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending.{os.getpid()}")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _read_vmhwm_mib() -> float | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return float(int(parts[1]) / 1024.0)
    return None


def _git_commit_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _runtime_environment() -> dict[str, Any]:
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    return {
        "pid": os.getpid(),
        "node_name": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_affinity": affinity,
        "thread_env": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "git_commit_sha": _git_commit_sha(),
        "versions": {
            "python": platform.python_version(),
            "pybamm": _pkg_version("pybamm"),
            "pybammsolvers": _pkg_version("pybammsolvers"),
            "casadi": _pkg_version("casadi"),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
        },
    }


def _build_cell8_runtime_components(
    checkpoint: Any,
    *,
    rpt_cycle_label: int,
    eleven_d_source_label: str,
    coords_11d_override: Sequence[float] | None = None,
    protocol_history_override: str | None = None,
) -> dict[str, Any]:
    """Construct registered MJ1 cell_8 fixed candidate, solver factory, and runtime config."""
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from cccv_simulation.config import load_p2d_runtime_config
    from cccv_simulation.endpoint_target import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_cell_rpt_11d_draw_from_coords,
    )
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
    from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_endpoint_fixed_parameter_candidate,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )

    prov = dict(checkpoint.provenance)
    protocol_history = str(protocol_history_override or prov.get("protocol_code") or "DMMHD")
    raw_coords = coords_11d_override if coords_11d_override is not None else prov["sampling_coordinates_11d"]
    coords_11d = np.asarray(raw_coords, dtype=np.float64)
    prior_cfg = load_prior_config(REPO_ROOT / DEFAULT_PRIOR_CONFIG)
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(
        REPO_ROOT / DEFAULT_SIMULATION_CONFIG, root=REPO_ROOT
    )
    solver_cfg = dict(sim_cfg["solver"])
    seven_d_mode = tuple(float(v) for v in checkpoint.seven_d_log10_values)

    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    eleven_d_draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d,
        prior_config=prior_cfg,
        cell_id=8,
        rpt_cycle=rpt_cycle_label,
        protocol_history=protocol_history,
        summary_meta={"eleven_d_source": eleven_d_source_label},
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=str(
                sim_cfg.get(
                    "negative_volume_change_function",
                    "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
                )
            ),
        )
    }
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=seven_d_mode,
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    decoded = decode_endpoint_11d_candidate(coords_11d, prior_config=prior_cfg)
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=decoded.parameter_names,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        seven_d_log10_values=seven_d_mode,
        seven_d_role="explicit_prior_draw",
        sei_reference_thickness_m=float(checkpoint.sei_reference_thickness_m),
    )

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    eq_diag = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    return {
        "candidate": candidate,
        "protocol_history": protocol_history,
        "solver_factory": solver_factory,
        "var_pts": dict(solver_cfg["var_pts"]),
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        "max_step_duration": solver_cfg["max_step_duration"],
        "equation_diagnostic": eq_diag,
        "seven_d_source": {
            "role": "registered_li2025_prior_mode",
            "seven_d_log10": list(seven_d_mode),
        },
        "solver_cfg": solver_cfg,
    }


def _net_1c_discharge_capacity_ah(step_results: Sequence[Mapping[str, Any]]) -> float:
    discharge_steps = [
        step for step in step_results if step.get("direction") == "discharge"
    ]
    if (
        [step.get("phase") for step in discharge_steps] != ["discharge_CC", "discharge_CV"]
        or any(step.get("event_completed") is not True for step in discharge_steps)
    ):
        raise ValueError("cycle is missing completed discharge_CC / discharge_CV steps")
    return float(
        math.fsum(float(step["discharge_capacity_change_ah"]) for step in discharge_steps)
    )


def _elapsed_model_time_s(step_results: Sequence[Mapping[str, Any]]) -> float:
    return float(
        math.fsum(
            float(step["end_time_s"]) - float(step["start_time_s"])
            for step in step_results
        )
    )


def _summarize_step_phases(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        stats_block = item.get("idaklu_stats") or {}
        for row in stats_block.get("per_step") or ():
            phase = str(row.get("phase") or "unknown")
            grouped[phase].append(row)

    summary: dict[str, Any] = {}
    for phase, rows in grouped.items():
        walls = [float(r["step_solve_wall_s"]) for r in rows if r.get("step_solve_wall_s") is not None]
        integs = [float(r["integration_time_s"]) for r in rows if r.get("integration_time_s") is not None]
        setups = [float(r["solver_setup_s"]) for r in rows if r.get("solver_setup_s") is not None]
        ics = [float(r["consistent_ic_s"]) for r in rows if r.get("consistent_ic_s") is not None]
        stat_rows = [r["stats"] for r in rows if isinstance(r.get("stats"), Mapping)]
        stat_totals = None
        if len(stat_rows) == len(rows) and rows:
            stat_totals = {
                key: int(sum(int(st[key]) for st in stat_rows))
                for key in ("nsteps", "nfevals", "njevals", "netfails", "ncfn")
            }
        summary[phase] = {
            "count": len(rows),
            "step_solve_wall_total_s": float(math.fsum(walls)),
            "step_solve_wall_mean_s": float(statistics.fmean(walls)) if walls else None,
            "step_solve_wall_max_s": float(max(walls)) if walls else None,
            "integration_time_total_s": float(math.fsum(integs)),
            "solver_setup_total_s": float(math.fsum(setups)),
            "consistent_ic_total_s": float(math.fsum(ics)),
            "idaklu_stats_totals": stat_totals,
            "parsed_step_count": len(stat_rows),
        }
    slowest_phase = None
    if summary:
        slowest_phase_name = max(
            summary, key=lambda key: summary[key]["step_solve_wall_total_s"]
        )
        slowest_phase = {
            "phase": slowest_phase_name,
            "step_solve_wall_total_s": summary[slowest_phase_name]["step_solve_wall_total_s"],
            "step_solve_wall_mean_s": summary[slowest_phase_name]["step_solve_wall_mean_s"],
        }
    return {"by_step_phase": summary, "slowest_step_phase": slowest_phase}


def _aggregate_idaklu_totals(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    step_attempts = 0
    parsed_steps = 0
    step_failures = 0
    totals = {key: 0 for key in ("nsteps", "nfevals", "njevals", "netfails", "ncfn")}
    complete = bool(items)
    for item in items:
        st = item.get("idaklu_stats") or {}
        step_attempts += int(st.get("step_attempt_count") or 0)
        parsed_steps += int(st.get("parsed_step_count") or 0)
        step_failures += int(st.get("experiment_step_failures") or 0)
        item_totals = st.get("totals")
        if isinstance(item_totals, Mapping):
            for key in totals:
                totals[key] += int(item_totals[key])
        else:
            complete = False
    coverage = parsed_steps / step_attempts if step_attempts else 0.0
    return {
        "totals": totals if complete else None,
        "parsed_step_count": parsed_steps,
        "step_attempt_count": step_attempts,
        "parsed_step_coverage_ratio": coverage,
        "experiment_step_failures": step_failures,
        "reason": None if complete else "incomplete_idaklu_stats_coverage",
    }


def _load_rpt400_prestate_and_history(
    results_dir: Path,
) -> dict[str, Any]:
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint

    pre_ckpt_path = results_dir / PRE_RPT400_CHECKPOINT_REL
    rpt400_path = results_dir / RPT400_JSON_REL
    records_path = results_dir / PHYSICAL_RECORDS_REL

    pre_ck = load_endpoint_checkpoint(pre_ckpt_path)
    rpt400_arch = json.loads(rpt400_path.read_text(encoding="utf-8"))

    lines = records_path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    prefix_records = [
        rec for rec in records if 301 <= int(rec.get("cycle_number", -1)) <= 400
    ]
    if (
        len(prefix_records) != 100
        or [int(r["cycle_number"]) for r in prefix_records] != list(range(301, 401))
        or any(
            r.get("status") != "completed" or r.get("accepted_for_continuation") is not True
            for r in prefix_records
        )
    ):
        raise ValueError("physical_records.jsonl does not contain 100 accepted cycles 301..400")
    prefix_codes = [str(r["protocol_code"]) for r in prefix_records]
    if prefix_codes != ["H"] * 50 + ["D"] * 50:
        raise ValueError("physical_records.jsonl cycles 301..400 deviate from H50+D50")
    action_history = ["M"] * 200 + prefix_codes

    d400_record = prefix_records[-1]
    d400_prov = dict(d400_record["forward"]["continuation_state_provenance"])
    rpt_batch0_prov = dict(
        rpt400_arch["rpt"]["batches"][0]["forward"]["starting_state_provenance"]
    )
    if d400_prov != rpt_batch0_prov:
        raise ValueError(
            "D400 continuation_state_provenance does not match rpt400.json batch-0 starting provenance"
        )
    return {
        "pre_ckpt_path": pre_ckpt_path,
        "rpt400_path": rpt400_path,
        "records_path": records_path,
        "pre_checkpoint": pre_ck,
        "rpt400_archive": rpt400_arch,
        "action_history": action_history,
        "d400_starting_provenance": d400_prov,
    }


def _checkpoint_roundtrip_compare(
    *,
    expected_solution: Any,
    expected_model_time_s: float,
    expected_boundary: Any,
    expected_handoff: Any,
    expected_lam: float,
    expected_seven_d: tuple[float, ...],
    expected_sei_ref: float,
    reloaded: Any,
) -> dict[str, Any]:
    vec_before = np.asarray(expected_solution.all_ys[-1][:, -1], dtype=np.float64)
    vec_after = np.asarray(reloaded.native_solution.all_ys[-1][:, -1], dtype=np.float64)
    shape_match = vec_before.shape == vec_after.shape
    max_abs_diff = float(np.max(np.abs(vec_before - vec_after))) if shape_match else None
    model_time_diff_s = abs(float(reloaded.model_time_s) - float(expected_model_time_s))
    boundary_equal = asdict(reloaded.boundary) == asdict(expected_boundary)
    handoff_equal = asdict(reloaded.pending_handoff) == asdict(expected_handoff)
    lam_equal = float(reloaded.mechanical_lam_increment_mol) == float(expected_lam)
    seven_d_equal = tuple(reloaded.seven_d_log10_values) == tuple(expected_seven_d)
    sei_ref_equal = float(reloaded.sei_reference_thickness_m) == float(expected_sei_ref)
    exact_match = bool(
        shape_match
        and max_abs_diff == 0.0
        and model_time_diff_s == 0.0
        and boundary_equal
        and handoff_equal
        and lam_equal
        and seven_d_equal
        and sei_ref_equal
    )
    return {
        "exact_match": exact_match,
        "state_vector_length": int(vec_before.size),
        "state_vector_shape_match": shape_match,
        "native_state_max_abs_diff": max_abs_diff,
        "model_time_diff_s": model_time_diff_s,
        "boundary_equal": boundary_equal,
        "pending_handoff_equal": handoff_equal,
        "mechanical_lam_increment_mol_equal": lam_equal,
        "seven_d_log10_values_equal": seven_d_equal,
        "sei_reference_thickness_m_equal": sei_ref_equal,
    }


def run_preflight(data_dir: Path, results_dir: Path) -> dict[str, Any]:
    """Solver-free verification of all read-only inputs, constructors, and profiler hooks."""
    from cccv_simulation.ageing_forward import _m_cycle_start_provenance
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import (
        _incoming_state,
        load_nominal_rpt_method_contract,
        nominal_rpt_batch_plan,
    )
    from data_processing.mj1_raw_qv import load_rpt_reference_voltages

    # Benchmark A preflight
    rpt200_ckpt_path = results_dir / RPT200_CHECKPOINT_REL
    rpt200_ck = load_endpoint_checkpoint(rpt200_ckpt_path)
    comps_a = _build_cell8_runtime_components(
        rpt200_ck,
        rpt_cycle_label=200,
        eleven_d_source_label="p1_02_rpt200_continuation_tail",
    )
    profiler_a = RuntimeProfiler()
    wrapped_factory_a = profiler_a.instrument_solver_factory(comps_a["solver_factory"])
    engine_a = JouleMj1CCCVEngine(
        candidate=comps_a["candidate"],
        state=rpt200_ck.native_solution,
        boundary=rpt200_ck.boundary,
        pending_handoff=rpt200_ck.pending_handoff,
        mechanical_lam_increment_mol=float(rpt200_ck.mechanical_lam_increment_mol),
        model_time_s=float(rpt200_ck.model_time_s),
        state_provenance=dict(rpt200_ck.provenance),
        protocol_history=comps_a["protocol_history"],
        solver_factory=wrapped_factory_a,
        var_pts=comps_a["var_pts"],
        amount_tolerance_mol=comps_a["amount_tolerance_mol"],
        volume_tolerance_m3=comps_a["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=comps_a["ec_partial_molar_volume_m3_mol"],
        max_step_duration=comps_a["max_step_duration"],
        equation_diagnostic=comps_a["equation_diagnostic"],
        seven_d_source=comps_a["seven_d_source"],
        counterfactual_protocol_code="M",
        research_full_nominal_rpt_tail=True,
    )
    assert engine_a.counterfactual_protocol_code == "M"
    _m_cycle_start_provenance(
        dict(rpt200_ck.provenance),
        201,
        cell_id=8,
        protocol_code="M",
        history_code=comps_a["protocol_history"],
        allow_counterfactual_transition=True,
    )
    missing_archives = [
        str(results_dir / RPT300_CYCLES_DIR_REL / f"m_cycle_{c}.json")
        for c in range(201, 211)
        if not (results_dir / RPT300_CYCLES_DIR_REL / f"m_cycle_{c}.json").is_file()
    ]
    if missing_archives:
        raise FileNotFoundError(f"missing Benchmark A archives: {missing_archives}")

    # Benchmark B preflight
    b_ctx = _load_rpt400_prestate_and_history(results_dir)
    if tuple(float(v) for v in b_ctx["pre_checkpoint"].seven_d_log10_values) != tuple(
        float(v) for v in rpt200_ck.seven_d_log10_values
    ):
        raise ValueError("pre_rpt400_state 7D parameters differ from cell_8 RPT200 baseline")
    if not math.isclose(
        float(b_ctx["pre_checkpoint"].sei_reference_thickness_m),
        float(rpt200_ck.sei_reference_thickness_m),
        rel_tol=0.0,
        abs_tol=1e-18,
    ):
        raise ValueError("pre_rpt400_state SEI reference thickness differs from cell_8 RPT200 baseline")
    comps_b = _build_cell8_runtime_components(
        b_ctx["pre_checkpoint"],
        rpt_cycle_label=400,
        eleven_d_source_label="p1_02_rpt200_to_d400_preserved",
        coords_11d_override=rpt200_ck.provenance["sampling_coordinates_11d"],
        protocol_history_override="DMMHD",
    )
    assert comps_b["protocol_history"] == "DMMHD"
    reference = load_rpt_reference_voltages(8, "DMMHD", data_root=data_dir)
    method_contract = load_nominal_rpt_method_contract()
    plan = nominal_rpt_batch_plan(400, reference)
    _incoming_state(
        400,
        False,
        b_ctx["pre_checkpoint"].native_solution,
        b_ctx["d400_starting_provenance"],
        cell_id=8,
        history_code="DMMHD",
        incoming_protocol_mode="counterfactual_cccv",
    )

    # Verify profiler context install/teardown and solver option preservation (no solve!)
    import pybamm
    orig_sim_solve = pybamm.Simulation.solve
    with profiler_a:
        assert pybamm.Simulation.solve is not orig_sim_solve
        with profiler_a.item("preflight_probe", "preflight"):
            solver_inst = engine_a.solver_factory()
            assert solver_inst.options["print_stats"] is True
            assert solver_inst.options["num_threads"] == 1
            assert solver_inst.options["num_solvers"] == 1
            assert solver_inst.options["compile"] is False
    assert pybamm.Simulation.solve is orig_sim_solve

    return {
        "status": "passed",
        "simulation_executed": False,
        "environment": _runtime_environment(),
        "benchmark_a": {
            "checkpoint_path": str(rpt200_ckpt_path),
            "last_accepted_cycle": engine_a.last_accepted_cycle,
            "next_cycle_code_201": engine_a._cycle_code(201),
            "model_time_s": engine_a.model_time_s,
            "mechanical_lam_increment_mol": engine_a.mechanical_lam_increment_mol,
            "archived_cycles_verified": list(range(201, 211)),
        },
        "benchmark_b": {
            "pre_rpt400_checkpoint_path": str(b_ctx["pre_ckpt_path"]),
            "rpt400_archive_path": str(b_ctx["rpt400_path"]),
            "physical_records_path": str(b_ctx["records_path"]),
            "d400_provenance_matches_rpt400_batch0": True,
            "action_history_length": len(b_ctx["action_history"]),
            "reference_id": reference["reference_id"],
            "expected_batch_count": plan["batch_count"],
            "expected_step_count": plan["step_count"],
            "method_contract_verified": bool(method_contract),
        },
    }


def run_cycles_benchmark(
    data_dir: Path, results_dir: Path, staging_dir: Path
) -> dict[str, Any]:
    """Benchmark A: 10 consecutive nominal M cycles (201..210) on cell_8."""
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.spatial_average import corrected_spatial_averages

    del data_dir  # Benchmark A needs no new observation loading.
    bench_started = time.perf_counter()
    load_started = time.perf_counter()

    ckpt_path = results_dir / RPT200_CHECKPOINT_REL
    ck = load_endpoint_checkpoint(ckpt_path)
    comps = _build_cell8_runtime_components(
        ck,
        rpt_cycle_label=200,
        eleven_d_source_label="p1_02_rpt200_continuation_tail",
    )
    # Build components referencing rpt_200 checkpoint directly; also rebuild a second time? No, once.
    profiler = RuntimeProfiler()
    wrapped_solver_factory = profiler.instrument_solver_factory(comps["solver_factory"])
    engine = JouleMj1CCCVEngine(
        candidate=comps["candidate"],
        state=ck.native_solution,
        boundary=ck.boundary,
        pending_handoff=ck.pending_handoff,
        mechanical_lam_increment_mol=float(ck.mechanical_lam_increment_mol),
        model_time_s=float(ck.model_time_s),
        state_provenance=dict(ck.provenance),
        protocol_history=comps["protocol_history"],
        solver_factory=wrapped_solver_factory,
        var_pts=comps["var_pts"],
        amount_tolerance_mol=comps["amount_tolerance_mol"],
        volume_tolerance_m3=comps["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=comps["ec_partial_molar_volume_m3_mol"],
        max_step_duration=comps["max_step_duration"],
        equation_diagnostic=comps["equation_diagnostic"],
        seven_d_source=comps["seven_d_source"],
        counterfactual_protocol_code="M",
        research_full_nominal_rpt_tail=True,
    )
    input_load_time_s = time.perf_counter() - load_started

    cycle_records: list[dict[str, Any]] = []
    with profiler, corrected_spatial_averages():
        for cycle in range(201, 211):
            with profiler.item(
                f"cycle_{cycle}",
                "cccv_cycle",
                {
                    "cycle_number": cycle,
                    "cycle_index_in_benchmark": cycle - 200,
                    "protocol_code": "M",
                    "first_timed_cycle_from_loaded_checkpoint": cycle == 201,
                },
            ):
                rec = engine.run_cycle(cycle)
            cycle_records.append(rec)

    profiler_totals = profiler.totals()
    items = profiler_totals["items"]

    comparisons: list[dict[str, Any]] = []
    all_checks_passed = True
    for rec in cycle_records:
        cycle = int(rec["cycle_number"])
        arch_path = results_dir / RPT300_CYCLES_DIR_REL / f"m_cycle_{cycle}.json"
        arch = json.loads(arch_path.read_text(encoding="utf-8"))
        sim_steps = (rec.get("forward") or {}).get("step_results") or []
        arch_steps = (arch.get("forward") or {}).get("step_results") or []

        accepted = rec.get("status") == "completed" and rec.get("accepted_for_continuation") is True
        step_count_ok = len(sim_steps) == 6 and len(arch_steps) == 6
        events_ok = step_count_ok and all(s.get("event_completed") is True for s in sim_steps)
        terminations_match = step_count_ok and (
            [s.get("actual_termination") for s in sim_steps]
            == [s.get("actual_termination") for s in arch_steps]
        )

        sim_q = _net_1c_discharge_capacity_ah(sim_steps) if events_ok else None
        arch_q = _net_1c_discharge_capacity_ah(arch_steps)
        cap_abs_diff = abs(sim_q - arch_q) if sim_q is not None else None
        cap_ok = cap_abs_diff is not None and cap_abs_diff <= TOL_CYCLE_CAP_AH

        sim_dt = float(rec.get("completed_model_time_s") or 0.0)
        arch_dt = _elapsed_model_time_s(arch_steps)
        dt_abs_diff = abs(sim_dt - arch_dt)
        dt_ok = dt_abs_diff <= TOL_CYCLE_TIME_S

        sim_li = float(rec["whole_cell_lithium_balance_residual_mol"])
        arch_li = float(arch["whole_cell_lithium_balance_residual_mol"])
        li_abs_ok = abs(sim_li) <= TOL_LI_RESIDUAL_MOL
        li_diff = abs(sim_li - arch_li)
        li_diff_ok = li_diff <= TOL_LI_ARCHIVE_DIFF_MOL

        pore_res = float(
            rec["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]
        )
        pore_ok = abs(pore_res) <= TOL_PORE_RESIDUAL_M3

        row_ok = all(
            (accepted, step_count_ok, events_ok, terminations_match, cap_ok, dt_ok, li_abs_ok, li_diff_ok, pore_ok)
        )
        if not row_ok:
            all_checks_passed = False
        comparisons.append({
            "cycle_number": cycle,
            "passed": row_ok,
            "accepted": accepted,
            "step_count": len(sim_steps),
            "events_ok": events_ok,
            "terminations_match": terminations_match,
            "sim_1c_net_discharge_ah": sim_q,
            "archive_1c_net_discharge_ah": arch_q,
            "capacity_abs_diff_ah": cap_abs_diff,
            "sim_model_time_s": sim_dt,
            "archive_model_time_s": arch_dt,
            "model_time_abs_diff_s": dt_abs_diff,
            "sim_li_residual_mol": sim_li,
            "archive_li_residual_mol": arch_li,
            "li_residual_abs_diff_mol": li_diff,
            "pore_volume_residual_m3": pore_res,
        })

    cycle1_wall_s = float(items[0]["outer_wall_s"]) if items else None
    cycles_2_to_10 = items[1:]
    c2_10_walls = [float(it["outer_wall_s"]) for it in cycles_2_to_10]
    all_walls = [float(it["outer_wall_s"]) for it in items]
    slowest_c2_10 = max(cycles_2_to_10, key=lambda it: float(it["outer_wall_s"])) if cycles_2_to_10 else None
    slowest_all = max(items, key=lambda it: float(it["outer_wall_s"])) if items else None

    recon = profiler_totals["phase_reconciliation"]
    recon_ok = abs(float(recon["unaccounted_overhead_fraction"])) < TOL_UNACCOUNTED_FRACTION
    idaklu_agg = _aggregate_idaklu_totals(items)
    phase_breakdown = _summarize_step_phases(items)

    vmhwm_mib = _read_vmhwm_mib()
    report_start = time.perf_counter()
    payload: dict[str, Any] = {
        "benchmark": "A_nominal_m_cycles_201_210",
        "created_at_utc": _utc_now(),
        "status": "passed" if (all_checks_passed and recon_ok and len(items) == 10) else "failed",
        "cell_id": 8,
        "protocol_history": "DMMHD",
        "start_checkpoint_path": str(ckpt_path),
        "environment": _runtime_environment(),
        "vmhwm_mib": vmhwm_mib,
        "input_load_time_s": input_load_time_s,
        "cycle_count": len(items),
        "step_count": sum(c["step_count"] for c in comparisons),
        "summary_timings": {
            "total_10_cycles_wall_s": profiler_totals["outer_wall_s"],
            "all_cycles_mean_s": float(statistics.fmean(all_walls)) if all_walls else None,
            "all_cycles_median_s": float(statistics.median(all_walls)) if all_walls else None,
            "all_cycles_min_s": float(min(all_walls)) if all_walls else None,
            "all_cycles_max_s": float(max(all_walls)) if all_walls else None,
            "cycle_1_first_timed_cycle_from_loaded_checkpoint_s": cycle1_wall_s,
            "cycles_2_to_10_mean_s": float(statistics.fmean(c2_10_walls)) if c2_10_walls else None,
            "cycles_2_to_10_median_s": float(statistics.median(c2_10_walls)) if c2_10_walls else None,
            "cycles_2_to_10_min_s": float(min(c2_10_walls)) if c2_10_walls else None,
            "cycles_2_to_10_max_s": float(max(c2_10_walls)) if c2_10_walls else None,
            "cycles_2_to_10_slowest_cycle": (
                {
                    "cycle_number": slowest_c2_10["cycle_number"],
                    "wall_time_s": slowest_c2_10["outer_wall_s"],
                }
                if slowest_c2_10 is not None else None
            ),
            "overall_slowest_cycle": (
                {
                    "cycle_number": slowest_all["cycle_number"],
                    "wall_time_s": slowest_all["outer_wall_s"],
                }
                if slowest_all is not None else None
            ),
        },
        "profiler_totals": profiler_totals,
        "idaklu_stats_aggregate": idaklu_agg,
        "step_phase_summary": phase_breakdown,
        "archive_verification": {
            "all_passed": all_checks_passed,
            "max_capacity_abs_diff_ah": max(
                (c["capacity_abs_diff_ah"] for c in comparisons if c["capacity_abs_diff_ah"] is not None),
                default=None,
            ),
            "max_model_time_abs_diff_s": max(
                (c["model_time_abs_diff_s"] for c in comparisons), default=None
            ),
            "max_abs_li_residual_mol": max(
                (abs(c["sim_li_residual_mol"]) for c in comparisons), default=None
            ),
            "max_abs_li_archive_diff_mol": max(
                (c["li_residual_abs_diff_mol"] for c in comparisons), default=None
            ),
            "max_abs_pore_volume_residual_m3": max(
                (abs(c["pore_volume_residual_m3"]) for c in comparisons), default=None
            ),
            "per_cycle": comparisons,
        },
        "reconciliation_passed": recon_ok,
        "report_write_time_s": None,
        "total_benchmark_wall_s": None,
    }
    out_path = staging_dir / "cycles_benchmark.json"
    _write_json(out_path, payload)
    report_write_s = time.perf_counter() - report_start
    payload["report_write_time_s"] = report_write_s
    payload["total_benchmark_wall_s"] = time.perf_counter() - bench_started
    _write_json(out_path, payload)
    return payload


def run_rpt_benchmark(
    data_dir: Path, results_dir: Path, staging_dir: Path
) -> dict[str, Any]:
    """Benchmark B: complete nominal two-mode RPT400 after counterfactual D400 + checkpoint round-trip."""
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint, save_endpoint_checkpoint
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, run_nominal_rpt
    from cccv_simulation.spatial_average import corrected_spatial_averages
    from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps, load_rpt_reference_voltages

    bench_started = time.perf_counter()
    load_started = time.perf_counter()

    b_ctx = _load_rpt400_prestate_and_history(results_dir)
    pre_ck = b_ctx["pre_checkpoint"]
    rpt400_arch = b_ctx["rpt400_archive"]
    action_history = b_ctx["action_history"]
    d400_prov = b_ctx["d400_starting_provenance"]

    rpt200_meta = json.loads(
        (results_dir / RPT200_CHECKPOINT_REL).read_text(encoding="utf-8")
    )
    if tuple(float(v) for v in pre_ck.seven_d_log10_values) != tuple(
        float(v) for v in rpt200_meta["seven_d_log10_values"]
    ):
        raise ValueError("pre_rpt400_state 7D parameters differ from cell_8 RPT200 baseline")
    if not math.isclose(
        float(pre_ck.sei_reference_thickness_m),
        float(rpt200_meta["sei_reference_thickness_m"]),
        rel_tol=0.0,
        abs_tol=1e-18,
    ):
        raise ValueError("pre_rpt400_state SEI reference thickness differs from cell_8 RPT200 baseline")

    comps = _build_cell8_runtime_components(
        pre_ck,
        rpt_cycle_label=400,
        eleven_d_source_label="p1_02_rpt200_to_d400_preserved",
        coords_11d_override=rpt200_meta["provenance"]["sampling_coordinates_11d"],
        protocol_history_override="DMMHD",
    )
    reference = load_rpt_reference_voltages(8, "DMMHD", data_root=data_dir)
    method_contract = load_nominal_rpt_method_contract()
    input_load_time_s = time.perf_counter() - load_started

    profiler = RuntimeProfiler()
    wrapped_solver_factory = profiler.instrument_solver_factory(comps["solver_factory"])

    rpt_started = time.perf_counter()
    with profiler, corrected_spatial_averages():
        try:
            rpt_result = run_nominal_rpt(
                rpt_cycle=400,
                reference=reference,
                starting_solution=pre_ck.native_solution,
                starting_state_provenance=d400_prov,
                boundary=pre_ck.boundary,
                handoff=pre_ck.pending_handoff,
                mechanical_lam_increment_mol=float(pre_ck.mechanical_lam_increment_mol),
                full_parameter_values=comps["candidate"].parameter_values,
                log10_7d_parameters=comps["candidate"].seven_d_log10_values,
                solver_factory=wrapped_solver_factory,
                max_step_duration=comps["max_step_duration"],
                var_pts=comps["var_pts"],
                amount_tolerance_mol=comps["amount_tolerance_mol"],
                volume_tolerance_m3=comps["volume_tolerance_m3"],
                ec_partial_molar_volume_m3_mol=comps["ec_partial_molar_volume_m3_mol"],
                positive_current_candidate=True,
                material_volume_porosity_candidate=True,
                negative_jtot_atol_a_m2=1e-10,
                incoming_protocol_mode="counterfactual_cccv",
                method_contract=method_contract,
                equation_diagnostic=comps["equation_diagnostic"],
                counterfactual_action_history=action_history,
                publish_progress=profiler.observe_rpt_progress,
            )
        finally:
            if profiler._rpt_open_item_id is not None:
                profiler.finish_item(profiler._rpt_open_item_id)
                profiler._rpt_open_item_id = None
                profiler.current_item_id = None
    rpt_wall_s = time.perf_counter() - rpt_started

    profiler_totals = profiler.totals()
    items = profiler_totals["items"]

    # Cross-check against archived rpt400.json
    batches = rpt_result.get("batches") or []
    arch_batches = (rpt400_arch.get("rpt") or {}).get("batches") or []
    rpt_completed = (
        rpt_result.get("status") == "completed"
        and rpt_result.get("full_rpt_protocol_complete") is True
        and rpt_result.get("accepted_batch_count") == 38
        and rpt_result.get("completed_step_count") == 144
        and len(batches) == 38
        and len(arch_batches) == 38
    )

    batch_checks: list[dict[str, Any]] = []
    all_batches_ok = rpt_completed
    cap_by_rate: dict[str, float] = {}
    li_residuals: list[float] = []
    pore_residuals: list[float] = []

    for idx, (sim_b, arch_b) in enumerate(zip(batches, arch_batches)):
        sim_fwd = sim_b.get("forward") or {}
        arch_fwd = arch_b.get("forward") or {}
        sim_steps = sim_fwd.get("step_results") or []
        arch_steps = arch_fwd.get("step_results") or []
        accepted = sim_b.get("accepted_for_continuation") is True and sim_b.get("status") == "completed"
        steps_ok = len(sim_steps) == len(arch_steps) and all(
            s.get("event_completed") is True for s in sim_steps
        )
        term_ok = len(sim_steps) == len(arch_steps) and (
            [s.get("actual_termination") for s in sim_steps]
            == [s.get("actual_termination") for s in arch_steps]
        )
        li_res = float(sim_b["whole_cell_lithium_balance_residual_mol"])
        pore_res = float(
            sim_b["boundary_update"]["diagnostics"]["physical_pore_volume_conservation_residual_m3"]
        )
        li_residuals.append(abs(li_res))
        pore_residuals.append(abs(pore_res))
        cons_ok = abs(li_res) <= TOL_LI_RESIDUAL_MOL and abs(pore_res) <= TOL_PORE_RESIDUAL_M3
        if not (accepted and steps_ok and term_ok and cons_ok):
            all_batches_ok = False

        b_meta = sim_b["batch"]
        if b_meta["kind"] == "full_discharge" and accepted:
            q_cap, _, _ = concatenate_cc_cv_discharge_steps(sim_steps)
            cap_by_rate[str(b_meta["mode_c_rate"])] = float(q_cap[-1] - q_cap[0])
        batch_checks.append({
            "batch_index": idx,
            "kind": b_meta["kind"],
            "mode_c_rate": b_meta["mode_c_rate"],
            "step_count": len(sim_steps),
            "passed": bool(accepted and steps_ok and term_ok and cons_ok),
            "li_residual_mol": li_res,
            "pore_volume_residual_m3": pore_res,
        })

    arch_cap_by_rate = rpt400_arch.get("capacity_ah_by_rate") or {}
    cap_diffs = {}
    cap_ok = True
    for rate_key in ("0.1", "0.5"):
        sim_v = cap_by_rate.get(rate_key)
        arch_v = arch_cap_by_rate.get(rate_key)
        diff = abs(float(sim_v) - float(arch_v)) if sim_v is not None and arch_v is not None else None
        cap_diffs[rate_key] = {
            "sim_ah": sim_v,
            "archive_ah": arch_v,
            "abs_diff_ah": diff,
            "passed": diff is not None and diff <= TOL_RPT_CAP_AH,
        }
        if not cap_diffs[rate_key]["passed"]:
            cap_ok = False

    sim_rpt_time_s = float(rpt_result.get("completed_model_time_s") or 0.0)
    arch_rpt_time_s = float(rpt400_arch["model_time_delta_s"])
    rpt_time_diff_s = abs(sim_rpt_time_s - arch_rpt_time_s)
    time_ok = rpt_time_diff_s <= TOL_RPT_TIME_S

    # Checkpoint save + reload round-trip verification
    roundtrip_dir = staging_dir / "rpt_checkpoint_roundtrip"
    if roundtrip_dir.exists():
        shutil.rmtree(roundtrip_dir)

    term_prov = dict(rpt_result["continuation_state_provenance"])
    term_prov.update(
        scope="counterfactual_simulated",
        protocol_mode="counterfactual_cccv",
        is_counterfactual=True,
        checkpoint_origin="counterfactual_simulated",
        nominal_history_matched=False,
        upstream_protocol_mode="counterfactual_cccv",
        counterfactual_action_history=list(action_history),
    )
    term_model_time_s = float(pre_ck.model_time_s) + sim_rpt_time_s
    ckpt_payload = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "batch": dict(batches[-1]["batch"]),
        "solution": rpt_result["continuation_solution"],
        "boundary": rpt_result["final_boundary"],
        "handoff": rpt_result["final_handoff"],
        "mechanical_lam_increment_mol": float(rpt_result["mechanical_lam_increment_mol"]),
        "provenance": term_prov,
        "model_time_s": term_model_time_s,
        "seven_d_log10_values": tuple(comps["candidate"].seven_d_log10_values),
        "sei_reference_thickness_m": float(pre_ck.sei_reference_thickness_m),
    }

    save_started = time.perf_counter()
    saved_ckpt_path = save_endpoint_checkpoint(roundtrip_dir, ckpt_payload)
    checkpoint_save_time_s = time.perf_counter() - save_started

    reload_started = time.perf_counter()
    reloaded_ck = load_endpoint_checkpoint(saved_ckpt_path)
    checkpoint_reload_time_s = time.perf_counter() - reload_started

    roundtrip_cmp = _checkpoint_roundtrip_compare(
        expected_solution=rpt_result["continuation_solution"],
        expected_model_time_s=term_model_time_s,
        expected_boundary=rpt_result["final_boundary"],
        expected_handoff=rpt_result["final_handoff"],
        expected_lam=float(rpt_result["mechanical_lam_increment_mol"]),
        expected_seven_d=tuple(comps["candidate"].seven_d_log10_values),
        expected_sei_ref=float(pre_ck.sei_reference_thickness_m),
        reloaded=reloaded_ck,
    )

    # Batch-kind summary
    by_kind: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        key = f"{item.get('mode_c_rate')}C_{item.get('kind')}"
        by_kind[key].append(item)
    batch_kind_summary = {
        kind: {
            "batch_count": len(group),
            "wall_total_s": float(math.fsum(float(x["outer_wall_s"]) for x in group)),
            "wall_mean_s": float(statistics.fmean(float(x["outer_wall_s"]) for x in group)),
            "wall_max_s": float(max(float(x["outer_wall_s"]) for x in group)),
            "integration_total_s": float(
                math.fsum(float(x["phase_seconds"].get("solve_step_integration_s", 0.0)) for x in group)
            ),
        }
        for kind, group in by_kind.items()
    }
    slowest_batch = max(items, key=lambda x: float(x["outer_wall_s"])) if items else None

    recon = profiler_totals["phase_reconciliation"]
    recon_ok = abs(float(recon["unaccounted_overhead_fraction"])) < TOL_UNACCOUNTED_FRACTION
    all_passed = bool(
        all_batches_ok and cap_ok and time_ok and recon_ok and roundtrip_cmp["exact_match"]
    )

    vmhwm_mib = _read_vmhwm_mib()
    report_start = time.perf_counter()
    payload: dict[str, Any] = {
        "benchmark": "B_complete_two_mode_rpt400_after_counterfactual_d400",
        "scope_note": "complete nominal two-mode RPT after counterfactual D400",
        "created_at_utc": _utc_now(),
        "status": "passed" if all_passed else "failed",
        "cell_id": 8,
        "protocol_history": "DMMHD",
        "pre_rpt400_checkpoint_path": str(b_ctx["pre_ckpt_path"]),
        "rpt400_archive_path": str(b_ctx["rpt400_path"]),
        "environment": _runtime_environment(),
        "vmhwm_mib": vmhwm_mib,
        "input_load_time_s": input_load_time_s,
        "rpt_call_wall_s": rpt_wall_s,
        "checkpoint_save_time_s": checkpoint_save_time_s,
        "checkpoint_reload_time_s": checkpoint_reload_time_s,
        "batch_count": len(items),
        "step_count": int(rpt_result.get("completed_step_count") or 0),
        "summary_timings": {
            "batches_outer_wall_sum_s": profiler_totals["outer_wall_s"],
            "rpt_call_wall_s": rpt_wall_s,
            "by_batch_kind": batch_kind_summary,
            "slowest_batch": (
                {
                    "item_id": slowest_batch["item_id"],
                    "batch_index": slowest_batch.get("batch_index"),
                    "kind": slowest_batch.get("kind"),
                    "mode_c_rate": slowest_batch.get("mode_c_rate"),
                    "wall_time_s": slowest_batch["outer_wall_s"],
                }
                if slowest_batch is not None else None
            ),
        },
        "profiler_totals": profiler_totals,
        "idaklu_stats_aggregate": _aggregate_idaklu_totals(items),
        "step_phase_summary": _summarize_step_phases(items),
        "archive_verification": {
            "all_batches_passed": all_batches_ok,
            "capacity_ah_by_rate": cap_diffs,
            "sim_model_time_delta_s": sim_rpt_time_s,
            "archive_model_time_delta_s": arch_rpt_time_s,
            "model_time_abs_diff_s": rpt_time_diff_s,
            "model_time_passed": time_ok,
            "max_abs_li_residual_mol": max(li_residuals, default=None),
            "max_abs_pore_volume_residual_m3": max(pore_residuals, default=None),
            "per_batch": batch_checks,
        },
        "checkpoint_roundtrip": {
            "directory": str(roundtrip_dir),
            **roundtrip_cmp,
        },
        "reconciliation_passed": recon_ok,
        "report_write_time_s": None,
        "total_benchmark_wall_s": None,
    }
    out_path = staging_dir / "rpt_benchmark.json"
    _write_json(out_path, payload)
    report_write_s = time.perf_counter() - report_start
    payload["report_write_time_s"] = report_write_s
    payload["total_benchmark_wall_s"] = time.perf_counter() - bench_started
    _write_json(out_path, payload)
    return payload


def _phase_share_table(profiler_totals: Mapping[str, Any]) -> dict[str, Any]:
    outer = float(profiler_totals["outer_wall_s"])
    phases = profiler_totals["phase_seconds"]
    recon = profiler_totals["phase_reconciliation"]
    build_and_handoff_keys = (
        "forward_and_model_init_s",
        "wetted_domain_mapping_s",
        "initial_state_audit_s",
        "experiment_simulation_init_s",
        "solve_build_for_experiment_s",
        "solve_step_setup_s",
        "solve_step_consistent_ic_s",
        "solve_step_other_s",
        "post_solve_extraction_and_boundary_s",
    )
    build_handoff_s = math.fsum(float(phases.get(k, 0.0)) for k in build_and_handoff_keys)
    integ_s = float(phases.get("solve_step_integration_s", 0.0))
    return {
        "outer_wall_s": outer,
        "phase_seconds": dict(phases),
        "phase_fractions": {
            k: (float(phases.get(k, 0.0)) / outer if outer else 0.0) for k in PHASE_NAMES
        },
        "build_and_handoff_total_s": build_handoff_s,
        "build_and_handoff_fraction": build_handoff_s / outer if outer else 0.0,
        "integration_total_s": integ_s,
        "integration_fraction": integ_s / outer if outer else 0.0,
        "unaccounted_overhead_s": recon["unaccounted_overhead_s"],
        "unaccounted_overhead_fraction": recon["unaccounted_overhead_fraction"],
    }


def _render_markdown_summary(summary: Mapping[str, Any]) -> str:
    a = summary["benchmark_a"]
    b = summary["benchmark_b"]
    a_share = a["phase_share"]
    b_share = b["phase_share"]
    lines = [
        "# Issue #36 Round 1 Baseline Runtime Profile (`cell_8`, 1-core `CPUcompute`)",
        "",
        f"- **Status**: `{summary['status']}`",
        f"- **Git SHA**: `{summary['environment'].get('git_commit_sha')}`",
        f"- **Slurm Job ID**: `{summary['environment'].get('slurm_job_id')}` on node `{summary['environment'].get('node_name')}`",
        f"- **CPU Affinity**: `{summary['environment'].get('cpu_affinity')}`, Threads: `{summary['environment'].get('thread_env')}`",
        "",
        "## Benchmark A — 10 Nominal M Cycles (`cell_8`, Cycles 201–210, 60 Steps)",
        "",
        f"- **Total wall**: `{a['summary_timings']['total_10_cycles_wall_s']:.4f} s` (VmHWM `{a['vmhwm_mib']:.2f} MiB`)",
        f"- **Cycle 1 (first timed cycle from loaded checkpoint)**: `{a['summary_timings']['cycle_1_first_timed_cycle_from_loaded_checkpoint_s']:.4f} s`",
        f"- **Cycles 2–10**: median `{a['summary_timings']['cycles_2_to_10_median_s']:.4f} s`, mean `{a['summary_timings']['cycles_2_to_10_mean_s']:.4f} s`, min `{a['summary_timings']['cycles_2_to_10_min_s']:.4f} s`, max `{a['summary_timings']['cycles_2_to_10_max_s']:.4f} s`",
        f"- **Build + Handoff vs Integration**: `{a_share['build_and_handoff_fraction']*100:.2f}%` (`{a_share['build_and_handoff_total_s']:.4f} s`) vs `{a_share['integration_fraction']*100:.2f}%` (`{a_share['integration_total_s']:.4f} s`)",
        f"- **Reconciliation residual**: `{a_share['unaccounted_overhead_fraction']*100:.4f}%` (`{a_share['unaccounted_overhead_s']:.6f} s`)",
        f"- **Archive max diffs**: 1C cap `{a['archive_verification']['max_capacity_abs_diff_ah']:.3e} Ah`, model time `{a['archive_verification']['max_model_time_abs_diff_s']:.3e} s`, Li `{a['archive_verification']['max_abs_li_residual_mol']:.3e} mol`, pore `{a['archive_verification']['max_abs_pore_volume_residual_m3']:.3e} m3`",
        "",
        "## Benchmark B — Complete Nominal Two-Mode RPT400 after Counterfactual D400 (38 Batches, 144 Steps)",
        "",
        f"- **Batches outer wall**: `{b['summary_timings']['batches_outer_wall_sum_s']:.4f} s` (`rpt_call_wall_s={b['rpt_call_wall_s']:.4f} s`, VmHWM `{b['vmhwm_mib']:.2f} MiB`)",
        f"- **Build + Handoff vs Integration**: `{b_share['build_and_handoff_fraction']*100:.2f}%` (`{b_share['build_and_handoff_total_s']:.4f} s`) vs `{b_share['integration_fraction']*100:.2f}%` (`{b_share['integration_total_s']:.4f} s`)",
        f"- **Slowest batch**: `{b['summary_timings']['slowest_batch']}`",
        f"- **Slowest step phase**: `{b['step_phase_summary']['slowest_step_phase']}`",
        f"- **Reconciliation residual**: `{b_share['unaccounted_overhead_fraction']*100:.4f}%` (`{b_share['unaccounted_overhead_s']:.6f} s`)",
        f"- **Checkpoint save / reload**: `{b['checkpoint_save_time_s']:.4f} s` / `{b['checkpoint_reload_time_s']:.4f} s`, exact match `{b['checkpoint_roundtrip']['exact_match']}` (max_abs_diff `{b['checkpoint_roundtrip']['native_state_max_abs_diff']}`)",
        f"- **IDAKLU stats coverage**: `{b['idaklu_stats_aggregate']['parsed_step_count']}/{b['idaklu_stats_aggregate']['step_attempt_count']}` (`{b['idaklu_stats_aggregate']['parsed_step_coverage_ratio']*100:.1f}%`)",
        "",
        "## Exclusive Phase Breakdown (seconds)",
        "",
        "| Phase | Bench A (s) | Bench A (%) | Bench B (s) | Bench B (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for phase in PHASE_NAMES:
        av = a_share["phase_seconds"].get(phase, 0.0)
        ap = a_share["phase_fractions"].get(phase, 0.0) * 100.0
        bv = b_share["phase_seconds"].get(phase, 0.0)
        bp = b_share["phase_fractions"].get(phase, 0.0) * 100.0
        lines.append(f"| `{phase}` | {av:.4f} | {ap:.2f}% | {bv:.4f} | {bp:.2f}% |")
    lines.append("")
    return "\n".join(lines)


def summarize_staging(staging_dir: Path, *, output_dir: Path | None = None) -> dict[str, Any]:
    cycles_path = staging_dir / "cycles_benchmark.json"
    rpt_path = staging_dir / "rpt_benchmark.json"
    if not cycles_path.is_file() or not rpt_path.is_file():
        raise FileNotFoundError(
            f"staging directory {staging_dir} must contain cycles_benchmark.json and rpt_benchmark.json"
        )
    a_data = json.loads(cycles_path.read_text(encoding="utf-8"))
    b_data = json.loads(rpt_path.read_text(encoding="utf-8"))
    delivered_root = output_dir if output_dir is not None else staging_dir
    if isinstance(b_data.get("checkpoint_roundtrip"), dict):
        b_data = dict(b_data)
        b_data["checkpoint_roundtrip"] = {
            **b_data["checkpoint_roundtrip"],
            "directory": str(delivered_root / "rpt_checkpoint_roundtrip"),
        }

    a_share = _phase_share_table(a_data["profiler_totals"])
    b_share = _phase_share_table(b_data["profiler_totals"])

    all_passed = bool(a_data.get("status") == "passed" and b_data.get("status") == "passed")
    summary = {
        "schema_version": 1,
        "created_at_utc": _utc_now(),
        "status": "passed" if all_passed else "failed",
        "environment": _runtime_environment(),
        "tolerances": {
            "cycle_capacity_abs_diff_ah": TOL_CYCLE_CAP_AH,
            "cycle_model_time_abs_diff_s": TOL_CYCLE_TIME_S,
            "whole_cell_li_residual_mol": TOL_LI_RESIDUAL_MOL,
            "whole_cell_li_archive_diff_mol": TOL_LI_ARCHIVE_DIFF_MOL,
            "pore_volume_residual_m3": TOL_PORE_RESIDUAL_M3,
            "rpt_capacity_abs_diff_ah": TOL_RPT_CAP_AH,
            "rpt_model_time_abs_diff_s": TOL_RPT_TIME_S,
            "max_abs_unaccounted_overhead_fraction": TOL_UNACCOUNTED_FRACTION,
        },
        "benchmark_a": {
            "status": a_data["status"],
            "vmhwm_mib": a_data["vmhwm_mib"],
            "input_load_time_s": a_data["input_load_time_s"],
            "total_benchmark_wall_s": a_data["total_benchmark_wall_s"],
            "summary_timings": a_data["summary_timings"],
            "phase_share": a_share,
            "counts": a_data["profiler_totals"]["counts"],
            "idaklu_stats_aggregate": a_data["idaklu_stats_aggregate"],
            "step_phase_summary": a_data["step_phase_summary"],
            "archive_verification": {
                k: v for k, v in a_data["archive_verification"].items() if k != "per_cycle"
            },
            "stdout_capture": a_data["profiler_totals"]["stdout_capture"],
            "idaklu_options": a_data["profiler_totals"]["idaklu_options"],
            "reconciliation_passed": a_data["reconciliation_passed"],
        },
        "benchmark_b": {
            "status": b_data["status"],
            "scope_note": b_data["scope_note"],
            "vmhwm_mib": b_data["vmhwm_mib"],
            "input_load_time_s": b_data["input_load_time_s"],
            "rpt_call_wall_s": b_data["rpt_call_wall_s"],
            "checkpoint_save_time_s": b_data["checkpoint_save_time_s"],
            "checkpoint_reload_time_s": b_data["checkpoint_reload_time_s"],
            "total_benchmark_wall_s": b_data["total_benchmark_wall_s"],
            "summary_timings": b_data["summary_timings"],
            "phase_share": b_share,
            "counts": b_data["profiler_totals"]["counts"],
            "idaklu_stats_aggregate": b_data["idaklu_stats_aggregate"],
            "step_phase_summary": b_data["step_phase_summary"],
            "archive_verification": {
                k: v for k, v in b_data["archive_verification"].items() if k != "per_batch"
            },
            "checkpoint_roundtrip": b_data["checkpoint_roundtrip"],
            "stdout_capture": b_data["profiler_totals"]["stdout_capture"],
            "idaklu_options": b_data["profiler_totals"]["idaklu_options"],
            "reconciliation_passed": b_data["reconciliation_passed"],
        },
    }
    _write_json(staging_dir / "baseline_summary.json", summary)
    md_path = staging_dir / "baseline_report.md"
    pending_md = md_path.with_name(f".{md_path.name}.pending.{os.getpid()}")
    pending_md.write_text(_render_markdown_summary(summary), encoding="utf-8")
    pending_md.replace(md_path)
    return summary


def run_all(
    data_dir: Path, results_dir: Path, staging_dir: Path, output_dir: Path
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"output directory already exists and is non-empty: {output_dir}"
        )
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).resolve()
    env = dict(os.environ)
    env["BETABATTERY_DATA_DIR"] = str(data_dir)
    env["BETABATTERY_RESULTS_DIR"] = str(results_dir)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"

    for submode in ("cycles", "rpt"):
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--mode",
            submode,
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
            "--staging-dir",
            str(staging_dir),
        ]
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    summary = summarize_staging(staging_dir, output_dir=output_dir)
    if output_dir.exists():
        # Empty directory created earlier can be replaced atomically after rmdir.
        output_dir.rmdir()
    os.replace(staging_dir, output_dir)
    if summary.get("status") != "passed":
        raise RuntimeError(
            f"benchmark verification failed; inspect {output_dir / 'baseline_summary.json'}"
        )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run solver-free validation of inputs, constructors, and profiler hooks.",
    )
    parser.add_argument(
        "--mode",
        choices=("cycles", "rpt", "summarize", "all"),
        default="all",
        help="Execution mode (cycles/rpt run isolated subprocesses; all orchestrates both).",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--staging-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = (args.data_dir or _default_data_dir()).expanduser().resolve()
    results_dir = (args.results_dir or _default_results_dir()).expanduser().resolve()
    output_dir = (
        (args.output_dir or (results_dir / DEFAULT_OUTPUT_RELATIVE)).expanduser().resolve()
    )
    staging_dir = (
        (args.staging_dir or (results_dir / DEFAULT_STAGING_RELATIVE)).expanduser().resolve()
    )

    if args.preflight:
        result = run_preflight(data_dir, results_dir)
        print(json.dumps(_jsonable(result), indent=2, allow_nan=False))
        return 0
    if args.mode == "cycles":
        staging_dir.mkdir(parents=True, exist_ok=True)
        result = run_cycles_benchmark(data_dir, results_dir, staging_dir)
        print(json.dumps({"benchmark": result["benchmark"], "status": result["status"]}))
        return 0 if result["status"] == "passed" else 1
    if args.mode == "rpt":
        staging_dir.mkdir(parents=True, exist_ok=True)
        result = run_rpt_benchmark(data_dir, results_dir, staging_dir)
        print(json.dumps({"benchmark": result["benchmark"], "status": result["status"]}))
        return 0 if result["status"] == "passed" else 1
    if args.mode == "summarize":
        result = summarize_staging(staging_dir)
        print(json.dumps({"status": result["status"], "staging_dir": str(staging_dir)}))
        return 0 if result["status"] == "passed" else 1

    result = run_all(data_dir, results_dir, staging_dir, output_dir)
    print(json.dumps({"status": result["status"], "output_dir": str(output_dir)}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
