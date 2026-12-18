"""Consistency and paired-ablation experiments with official boundary updates."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.issue37_experiments import ArmSpec, _jsonable, _write_json
from cccv_simulation.issue37_official_twin import OfficialTwinExperiment
from configs.cell_specs.lg_mj1_spec import AREA
from cccv_simulation.rpt_protocol import cycle_step_list
from cccv_simulation.issue37_twin import unpack_branch_states
from cccv_simulation.step_runtime_cache import _state_variable_entries


def _state_field_diffs(branch: Any, state_a: np.ndarray, state_b: np.ndarray) -> dict[str, Any]:
    entries = _state_variable_entries(branch.built_model, state_size=state_a.size)
    max_abs = 0.0
    fields = {}
    for name, records in entries.items():
        for _variable, slices, _length in records:
            indices = np.concatenate(
                [np.arange(item.start, item.stop) for item in slices]
            )
            diff = float(np.max(np.abs(state_a[indices] - state_b[indices]))) if indices.size else 0.0
            max_abs = max(max_abs, diff)
            if diff > 1e-8:
                fields[name] = max(fields.get(name, 0.0), diff)
    extensive = {"Discharge capacity [A.h]", "Throughput capacity [A.h]"}
    local_max = max(
        (value for name, value in fields.items() if name not in extensive),
        default=0.0,
    )
    return {
        "max_abs_state_diff": max_abs,
        "max_abs_local_state_diff": local_max,
        "fields_over_1e-8": fields,
    }


def _phase_comparison(record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> dict[str, Any]:
    da = record_a["diagnostics"]
    db = record_b["diagnostics"]
    va = [b["voltage_v"] for b in da["branches"]]
    vb = [b["voltage_v"] for b in db["branches"]]
    return {
        "phase": record_a["phase"],
        "duration_a_s": record_a["duration_s"],
        "duration_b_s": record_b["duration_s"],
        "duration_abs_diff_s": abs(record_a["duration_s"] - record_b["duration_s"]),
        "dq_abs_diff_mah": abs(record_a["dq_mah"] - record_b["dq_mah"]),
        "voltage_max_abs_diff_v": max(abs(x - y) for x, y in zip(va, vb)),
        "event_completed_a": record_a["event_completed"],
        "event_completed_b": record_b["event_completed"],
    }


def _archived_cycle_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    steps = (record.get("forward") or {}).get("step_results") or []
    capacity = sum(
        float(step["discharge_capacity_change_ah"]) * 1000.0
        for step in steps
        if step.get("direction") == "discharge"
    )
    duration = sum(
        float(step["end_time_s"]) - float(step["start_time_s"]) for step in steps
    )
    boundary = record.get("boundary_update") or {}
    state = boundary.get("state") or {}
    diagnostics = boundary.get("diagnostics") or {}
    observables = record.get("dryout_observables") or {}
    return {
        "path": str(path),
        "discharge_capacity_mah": float(capacity),
        "duration_s": float(duration),
        "new_fraction": float(state.get("accessible_fraction")) if state else None,
        "dry_pore_volume_m3": float(state.get("dry_pore_volume_m3")) if state else None,
        "mechanical_lam_increment_mol": float(
            record.get("mechanical_lam_increment_mol", float("nan"))
        ),
        "whole_cell_lithium_balance_residual_mol": float(
            record.get("whole_cell_lithium_balance_residual_mol", float("nan"))
        ),
        "conserved_ec_moles_consumed_mol": diagnostics.get(
            "conserved_ec_moles_consumed_mol"
        ),
        "reaction_ec_balance_residual_mol": diagnostics.get(
            "reaction_ec_balance_residual_mol"
        ),
        "pore_volume_m3": observables.get("pore_volume_m3"),
        "loss_increments_mol": observables.get("loss_increments_mol"),
    }


def _boundary_cycle_comparison(
    p0_branch: Mapping[str, Any], p1_branches: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    p1_fractions = [float(b["new_fraction"]) for b in p1_branches]
    p1_dry = [float(b["dry_pore_after_m3"]) for b in p1_branches]
    p1_lam = [float(b["lam_after_mol"]) for b in p1_branches]
    total_fraction = sum(p1_fractions)
    return {
        "p0_new_fraction": float(p0_branch["new_fraction"]),
        "p1_new_fractions": p1_fractions,
        "p1_fraction_sum": float(total_fraction),
        "fraction_sum_abs_diff": abs(total_fraction - float(p0_branch["new_fraction"])),
        "p1_fraction_weights": [
            value / total_fraction if total_fraction else None for value in p1_fractions
        ],
        "p0_dry_pore_after_m3": float(p0_branch["dry_pore_after_m3"]),
        "p1_dry_pore_sum_m3": float(sum(p1_dry)),
        "dry_pore_sum_abs_diff_m3": abs(
            sum(p1_dry) - float(p0_branch["dry_pore_after_m3"])
        ),
        "p0_lam_after_mol": float(p0_branch["lam_after_mol"]),
        "p1_lam_sum_mol": float(sum(p1_lam)),
        "lam_sum_abs_diff_mol": abs(sum(p1_lam) - float(p0_branch["lam_after_mol"])),
        "p0_whole_cell_lithium_residual_mol": float(
            p0_branch["whole_cell_lithium_residual_mol"]
        ),
        "p1_whole_cell_lithium_residual_mol": [
            float(b["whole_cell_lithium_residual_mol"]) for b in p1_branches
        ],
        "p0_conserved_ec_moles_mol": float(
            p0_branch["external_diagnostics"].get("conserved_ec_moles_consumed_mol", 0.0)
        ),
        "p1_conserved_ec_moles_sum_mol": float(
            sum(
                float(b["external_diagnostics"].get("conserved_ec_moles_consumed_mol", 0.0))
                for b in p1_branches
            )
        ),
        "p0_pore_volume_m3": p0_branch["observables"]["pore_volume_m3"],
        "p1_pore_volumes_m3": [b["observables"]["pore_volume_m3"] for b in p1_branches],
        "p0_audit_passed": bool(p0_branch["audit"]["passed"]),
        "p1_audits_passed": [bool(b["audit"]["passed"]) for b in p1_branches],
    }


def _write_report(output_dir: Path, lines: Sequence[str]) -> None:
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_uniform_contact_match(
    *,
    checkpoint: Any,
    protocol_history: str,
    comps: Mapping[str, Any],
    data_root: Path,
    repo_root: Path,
    contact_resistances: Sequence[float],
    weights: Sequence[float],
) -> dict[str, Any]:
    """Match an initial terminal-voltage drop with a uniform series contact resistance.

    The reference point is the first registered M-cycle CC1 operating point at
    the shared checkpoint state.  Branch contact drops use physical region area
    w_i*AREA; the uniform baseline applies one resistance over full cell AREA.
    """
    base_lam = float(comps["candidate"].parameter_values[
        "Negative electrode LAM constant proportional term [s-1]"
    ])
    spec0 = cycle_step_list("M")[0]
    if spec0["control"] != "CC":
        raise ValueError("first M cycle step must be CC")
    reference_current = (
        (-1.0 if spec0["direction"] == "charge" else 1.0)
        * float(spec0["c_rate"])
        * 3.5
    )
    reference_cutoff = float(spec0["until_voltage_v"])
    p2_arm = ArmSpec(
        "p2_initial_match_probe",
        [float(w) for w in weights],
        [base_lam] * len(weights),
        contact_resistances_ohm_m2=[float(v) for v in contact_resistances],
    )
    p2 = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=p2_arm,
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    system = p2._system("CC", "charge")
    fracs = list(p2.current_fractions)
    Z_guess = p2.Z.copy()
    total_weight = sum(float(w) for w in weights)
    for i, weight in enumerate(weights):
        Z_guess[p2.branches[0].len_alg * len(weights) + i] = (
            reference_current * float(weight) / total_weight
        )
    Zc, ic = system.consistent_algebraic(
        p2.X, Z_guess, [reference_current, reference_cutoff, *fracs]
    )
    if not ic["converged"]:
        raise RuntimeError(f"P2 initial match algebraic solve failed: {ic}")
    y = np.concatenate([p2.X, Zc])
    states, _, currents = unpack_branch_states(y, n_branches=len(weights))
    p2_voltages = []
    p2_dfn_voltages = []
    for i, branch in enumerate(p2.branches):
        dfn_v = float(branch.voltage_fn(0.0, states[i], currents[i], fracs[i]))
        drop = (
            currents[i] / (float(weights[i]) * AREA)
        ) * float(contact_resistances[i])
        p2_dfn_voltages.append(dfn_v)
        p2_voltages.append(dfn_v - drop)
    terminal_v = float(np.mean(p2_voltages))
    terminal_spread = max(abs(v - terminal_v) for v in p2_voltages)
    # Uniform single-branch initial state at the same total current and no contact drop.
    p0 = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=ArmSpec("p0_initial_match_probe", [1.0], [base_lam]),
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    system0 = p0._system("CC", "charge")
    Z_guess0 = p0.Z.copy()
    Z_guess0[-1] = reference_current
    Zc0, ic0 = system0.consistent_algebraic(
        p0.X, Z_guess0, [reference_current, reference_cutoff, *p0.current_fractions]
    )
    if not ic0["converged"]:
        raise RuntimeError(f"uniform initial match algebraic solve failed: {ic0}")
    y0 = np.concatenate([p0.X, Zc0])
    states0, _, currents0 = unpack_branch_states(y0, n_branches=1)
    uniform_dfn_v = float(
        p0.branches[0].voltage_fn(
            0.0, states0[0], currents0[0], p0.current_fractions[0]
        )
    )
    uniform_contact_resistance = (
        (uniform_dfn_v - terminal_v) * AREA / reference_current
    )
    if not math.isfinite(uniform_contact_resistance) or uniform_contact_resistance < 0.0:
        raise ValueError(
            f"matched uniform contact resistance is invalid: {uniform_contact_resistance}"
        )
    return {
        "reference_protocol_step": spec0["phase"],
        "reference_current_a": float(reference_current),
        "reference_until_voltage_v": float(reference_cutoff),
        "p2_branch_currents_a": [float(v) for v in currents],
        "p2_branch_current_shares": [
            float(v / reference_current) for v in currents
        ],
        "p2_branch_dfn_voltages_v": p2_dfn_voltages,
        "p2_branch_terminal_voltages_v": p2_voltages,
        "p2_terminal_voltage_v": terminal_v,
        "p2_terminal_spread_v": float(terminal_spread),
        "uniform_dfn_voltage_v": uniform_dfn_v,
        "uniform_contact_resistance_ohm_m2": float(uniform_contact_resistance),
        "matched_initial_terminal_voltage_difference_v": float(
            (uniform_dfn_v - (reference_current / AREA) * uniform_contact_resistance)
            - terminal_v
        ),
    }


def run_official_consistency(
    *,
    checkpoint: Any,
    checkpoint_path: Path,
    protocol_history: str,
    comps: Mapping[str, Any],
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    cycles: int,
    start_cycle: int = 201,
    protocol_code: str = "M",
    archive_dir: Path | None = None,
    rest_reload_cycles: bool = True,
    rest_duration_s: float = 600.0,
    skip_rest: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    base_lam = float(comps["candidate"].parameter_values[
        "Negative electrode LAM constant proportional term [s-1]"
    ])
    p0 = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=ArmSpec("p0_official_single", [1.0], [base_lam]),
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    p1 = OfficialTwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=ArmSpec("p1_official_twin", [0.8, 0.2], [base_lam, base_lam]),
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    cycle_rows = []
    archive_rows = []
    all_start = time.perf_counter()
    for cycle in range(start_cycle, start_cycle + cycles):
        r0 = p0.run_cycle(cycle, protocol_code)
        r1 = p1.run_cycle(cycle, protocol_code)
        phase_rows = [
            _phase_comparison(a, b) for a, b in zip(r0["phases"], r1["phases"])
        ]
        y0 = np.concatenate([p0.X, p0.Z])
        y1 = np.concatenate([p1.X, p1.Z])
        s0, _, _ = unpack_branch_states(y0, n_branches=1)
        s1, _, _ = unpack_branch_states(y1, n_branches=2)
        state_diffs = [
            _state_field_diffs(p0.branches[0], s1[index], s0[0])
            for index in range(2)
        ]
        boundary_compare = _boundary_cycle_comparison(
            r0["boundary_update"]["branches"][0],
            r1["boundary_update"]["branches"],
        )
        cycle_row = {
            "cycle_number": cycle,
            "p0_discharge_capacity_mah": r0["discharge_capacity_mah"],
            "p1_discharge_capacity_mah": r1["discharge_capacity_mah"],
            "capacity_abs_diff_mah": abs(
                r0["discharge_capacity_mah"] - r1["discharge_capacity_mah"]
            ),
            "p0_duration_s": sum(p["duration_s"] for p in r0["phases"]),
            "p1_duration_s": sum(p["duration_s"] for p in r1["phases"]),
            "phase_rows": phase_rows,
            "max_phase_duration_abs_diff_s": max(
                row["duration_abs_diff_s"] for row in phase_rows
            ),
            "max_phase_dq_abs_diff_mah": max(
                row["dq_abs_diff_mah"] for row in phase_rows
            ),
            "max_phase_voltage_abs_diff_v": max(
                row["voltage_max_abs_diff_v"] for row in phase_rows
            ),
            "boundary_comparison": boundary_compare,
            "p0_boundary": r0["boundary_update"]["branches"][0],
            "p1_boundaries": r1["boundary_update"]["branches"],
            "state_diffs": state_diffs,
            "p0_wall_s": r0["wall_time_s"],
            "p1_wall_s": r1["wall_time_s"],
        }
        cycle_rows.append(cycle_row)
        if archive_dir is not None:
            archive_path = archive_dir / f"m_cycle_{cycle}.json"
            archive = _archived_cycle_summary(archive_path)
            if archive is not None:
                p0_branch = r0["boundary_update"]["branches"][0]
                archive_rows.append(
                    {
                        "cycle_number": cycle,
                        "archive": archive,
                        "model_capacity_abs_diff_mah": abs(
                            archive["discharge_capacity_mah"]
                            - r0["discharge_capacity_mah"]
                        ),
                        "model_duration_abs_diff_s": abs(
                            archive["duration_s"]
                            - sum(p["duration_s"] for p in r0["phases"])
                        ),
                        "fraction_abs_diff": abs(
                            (archive["new_fraction"] or 0.0)
                            - float(p0_branch["new_fraction"])
                        ),
                        "dry_pore_abs_diff_m3": abs(
                            (archive["dry_pore_volume_m3"] or 0.0)
                            - float(p0_branch["dry_pore_after_m3"])
                        ),
                        "lam_abs_diff_mol": abs(
                            (archive["mechanical_lam_increment_mol"] or 0.0)
                            - float(p0_branch["lam_after_mol"])
                        ),
                    }
                )
    rest_reload_report: dict[str, Any] = {}
    if rest_reload_cycles:
        rest_started = time.perf_counter()
        state_dir = output_dir / "reload_states"
        state_dir.mkdir(parents=True, exist_ok=True)
        p0_state = state_dir / "p0_after_cycles.npz"
        p1_state = state_dir / "p1_after_cycles.npz"
        p0.save_state(p0_state)
        p1.save_state(p1_state)
        p0_reload = OfficialTwinExperiment(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=ArmSpec("p0_official_single", [1.0], [base_lam]),
            comps=comps,
            data_root=data_root,
            repo_root=repo_root,
        )
        p1_reload = OfficialTwinExperiment(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=ArmSpec("p1_official_twin", [0.8, 0.2], [base_lam, base_lam]),
            comps=comps,
            data_root=data_root,
            repo_root=repo_root,
        )
        p0_reload.load_state(p0_state)
        p1_reload.load_state(p1_state)
        next_cycle = start_cycle + cycles
        p0_cont = p0.run_cycle(next_cycle, protocol_code)
        p0_cont_reload = p0_reload.run_cycle(next_cycle, protocol_code)
        p1_cont = p1.run_cycle(next_cycle, protocol_code)
        p1_cont_reload = p1_reload.run_cycle(next_cycle, protocol_code)
        reload_compare = {
            "next_cycle": next_cycle,
            "p0_capacity_abs_diff_mah": abs(
                p0_cont["discharge_capacity_mah"]
                - p0_cont_reload["discharge_capacity_mah"]
            ),
            "p1_capacity_abs_diff_mah": abs(
                p1_cont["discharge_capacity_mah"]
                - p1_cont_reload["discharge_capacity_mah"]
            ),
            "p0_fraction_abs_diff": abs(
                p0_cont["boundary_update"]["branches"][0]["new_fraction"]
                - p0_cont_reload["boundary_update"]["branches"][0]["new_fraction"]
            ),
            "p1_fractions_abs_diff": max(
                abs(a["new_fraction"] - b["new_fraction"])
                for a, b in zip(
                    p1_cont["boundary_update"]["branches"],
                    p1_cont_reload["boundary_update"]["branches"],
                )
            ),
            "p0_state_max_abs_diff": float(
                np.max(
                    np.abs(
                        np.concatenate([p0.X, p0.Z])
                        - np.concatenate([p0_reload.X, p0_reload.Z])
                    )
                )
            ),
            "p1_state_max_abs_diff": float(
                np.max(
                    np.abs(
                        np.concatenate([p1.X, p1.Z])
                        - np.concatenate([p1_reload.X, p1_reload.Z])
                    )
                )
            ),
        }
        if not skip_rest:
            p0_rest_runner = OfficialTwinExperiment(
                checkpoint=checkpoint,
                protocol_history=protocol_history,
                arm=ArmSpec("p0_official_single", [1.0], [base_lam]),
                comps=comps,
                data_root=data_root,
                repo_root=repo_root,
            )
            p1_rest_runner = OfficialTwinExperiment(
                checkpoint=checkpoint,
                protocol_history=protocol_history,
                arm=ArmSpec("p1_official_twin", [0.8, 0.2], [base_lam, base_lam]),
                comps=comps,
                data_root=data_root,
                repo_root=repo_root,
            )
            p0_rest_runner.load_state(p0_state)
            p1_rest_runner.load_state(p1_state)
            rest_label = f"rest_{float(rest_duration_s):g}s"
            p0_rest = p0_rest_runner.run_rest(float(rest_duration_s), label=rest_label)
            p1_rest = p1_rest_runner.run_rest(float(rest_duration_s), label=rest_label)
            rest_compare = _phase_comparison(p0_rest, p1_rest)
            rest_compare.update(
                {
                    "p0_final_current_a": p0_rest["diagnostics"]["branches"][0]["current_a"],
                    "p1_final_branch_currents_a": [
                        b["current_a"] for b in p1_rest["diagnostics"]["branches"]
                    ],
                    "p0_dq_mah": p0_rest["dq_mah"],
                    "p1_dq_mah": p1_rest["dq_mah"],
                }
            )
        else:
            rest_compare = None
        rest_reload_report = {
            "rest_comparison": rest_compare,
            "rest_skipped": bool(skip_rest),
            "reload_cycle_comparison": reload_compare,
            "wall_time_s": float(time.perf_counter() - rest_started),
        }
    # Gates for pass/fail; thresholds reflect solver-level tolerances.
    thresholds = {
        "capacity_abs_diff_mah": 1e-3,
        "phase_duration_abs_diff_s": 0.05,
        "phase_voltage_abs_diff_v": 1e-4,
        "fraction_sum_abs_diff": 1e-8,
        "dry_pore_sum_abs_diff_m3": 1e-14,
        "lam_sum_abs_diff_mol": 1e-10,
        "whole_cell_lithium_residual_mol": 2e-9,
        "conserved_ec_moles_abs_diff_mol": 1e-8,
        "archive_capacity_abs_diff_mah": 5e-3,
        "archive_fraction_abs_diff": 1e-8,
        "archive_dry_pore_abs_diff_m3": 1e-12,
    }
    max_capacity_diff = max(row["capacity_abs_diff_mah"] for row in cycle_rows)
    max_phase_duration = max(row["max_phase_duration_abs_diff_s"] for row in cycle_rows)
    max_phase_dq = max(row["max_phase_dq_abs_diff_mah"] for row in cycle_rows)
    max_phase_voltage = max(row["max_phase_voltage_abs_diff_v"] for row in cycle_rows)
    max_fraction_diff = max(
        row["boundary_comparison"]["fraction_sum_abs_diff"] for row in cycle_rows
    )
    max_dry_diff = max(
        row["boundary_comparison"]["dry_pore_sum_abs_diff_m3"] for row in cycle_rows
    )
    max_lam_diff = max(
        row["boundary_comparison"]["lam_sum_abs_diff_mol"] for row in cycle_rows
    )
    max_li_res = max(
        max(
            abs(row["boundary_comparison"]["p0_whole_cell_lithium_residual_mol"]),
            max(
                abs(value)
                for value in row["boundary_comparison"]["p1_whole_cell_lithium_residual_mol"]
            ),
        )
        for row in cycle_rows
    )
    max_ec_diff = max(
        abs(
            row["boundary_comparison"]["p0_conserved_ec_moles_mol"]
            - row["boundary_comparison"]["p1_conserved_ec_moles_sum_mol"]
        )
        for row in cycle_rows
    )
    all_audits = all(
        row["boundary_comparison"]["p0_audit_passed"]
        and all(row["boundary_comparison"]["p1_audits_passed"])
        for row in cycle_rows
    )
    archive_max_capacity = (
        max(row["model_capacity_abs_diff_mah"] for row in archive_rows)
        if archive_rows
        else None
    )
    archive_max_fraction = (
        max(row["fraction_abs_diff"] for row in archive_rows) if archive_rows else None
    )
    archive_max_dry = (
        max(row["dry_pore_abs_diff_m3"] for row in archive_rows) if archive_rows else None
    )
    gates = {
        "all_cycle_events_completed": all(
            row["event_completed_a"] and row["event_completed_b"]
            for cycle in cycle_rows
            for row in cycle["phase_rows"]
        ),
        "p1_capacity_consistency": bool(max_capacity_diff <= thresholds["capacity_abs_diff_mah"]),
        "p1_duration_consistency": bool(max_phase_duration <= thresholds["phase_duration_abs_diff_s"]),
        "p1_voltage_consistency": bool(max_phase_voltage <= thresholds["phase_voltage_abs_diff_v"]),
        "p1_fraction_sum": bool(max_fraction_diff <= thresholds["fraction_sum_abs_diff"]),
        "p1_dry_pore_sum": bool(max_dry_diff <= thresholds["dry_pore_sum_abs_diff_m3"]),
        "p1_lam_sum": bool(max_lam_diff <= thresholds["lam_sum_abs_diff_mol"]),
        "li_residual": bool(max_li_res <= thresholds["whole_cell_lithium_residual_mol"]),
        "ec_balance": bool(max_ec_diff <= thresholds["conserved_ec_moles_abs_diff_mol"]),
        "initial_audits": bool(
            all(a["passed"] for a in p0.initial_audits + p1.initial_audits)
            and all_audits
        ),
        "rest_reload": bool(
            not rest_reload_report
            or (
                rest_reload_report["reload_cycle_comparison"]["p0_capacity_abs_diff_mah"]
                <= thresholds["capacity_abs_diff_mah"]
                and rest_reload_report["reload_cycle_comparison"]["p1_capacity_abs_diff_mah"]
                <= thresholds["capacity_abs_diff_mah"]
                and rest_reload_report["reload_cycle_comparison"]["p0_fraction_abs_diff"]
                <= thresholds["fraction_sum_abs_diff"]
                and rest_reload_report["reload_cycle_comparison"]["p1_fractions_abs_diff"]
                <= thresholds["fraction_sum_abs_diff"]
            )
        ),
        "archive_capacity": bool(
            archive_max_capacity is None
            or archive_max_capacity <= thresholds["archive_capacity_abs_diff_mah"]
        ),
        "archive_fraction": bool(
            archive_max_fraction is None
            or archive_max_fraction <= thresholds["archive_fraction_abs_diff"]
        ),
        "archive_dry_pore": bool(
            archive_max_dry is None
            or archive_max_dry <= thresholds["archive_dry_pore_abs_diff_m3"]
        ),
    }
    passed = bool(all(gates.values()))
    payload = {
        "schema_version": 1,
        "experiment": "issue37_official_boundary_p0_p1_consistency",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "passed" if passed else "failed",
        "passed": passed,
        "gates": gates,
        "thresholds": thresholds,
        "checkpoint": str(checkpoint_path),
        "protocol_history": protocol_history,
        "protocol_code": protocol_code,
        "cell_id": int(comps["cell_id"]),
        "rpt_cycle": int(comps["rpt_cycle"]),
        "start_cycle": start_cycle,
        "cycle_count": cycles,
        "base_lam_value": base_lam,
        "initial_audits": {
            "p0": p0.initial_audits,
            "p1": p1.initial_audits,
        },
        "summary": {
            "max_capacity_abs_diff_mah": float(max_capacity_diff),
            "max_phase_duration_abs_diff_s": float(max_phase_duration),
            "max_phase_dq_abs_diff_mah": float(max_phase_dq),
            "max_phase_voltage_abs_diff_v": float(max_phase_voltage),
            "max_fraction_sum_abs_diff": float(max_fraction_diff),
            "max_dry_pore_sum_abs_diff_m3": float(max_dry_diff),
            "max_lam_sum_abs_diff_mol": float(max_lam_diff),
            "max_whole_cell_lithium_residual_mol": float(max_li_res),
            "max_conserved_ec_diff_mol": float(max_ec_diff),
            "archive_max_capacity_abs_diff_mah": archive_max_capacity,
            "archive_max_fraction_abs_diff": archive_max_fraction,
            "archive_max_dry_pore_abs_diff_m3": archive_max_dry,
            "p0_first_capacity_mah": cycle_rows[0]["p0_discharge_capacity_mah"],
            "p0_last_capacity_mah": cycle_rows[-1]["p0_discharge_capacity_mah"],
            "p1_first_capacity_mah": cycle_rows[0]["p1_discharge_capacity_mah"],
            "p1_last_capacity_mah": cycle_rows[-1]["p1_discharge_capacity_mah"],
            "p0_total_wall_s": float(sum(row["p0_wall_s"] for row in cycle_rows)),
            "p1_total_wall_s": float(sum(row["p1_wall_s"] for row in cycle_rows)),
            "total_wall_s": float(time.perf_counter() - all_start),
        },
        "rest_reload": rest_reload_report,
        "archive_cycle_comparison": archive_rows,
        "cycles": cycle_rows,
    }
    _write_json(output_dir / "consistency_report.json", payload)
    lines = [
        "# Issue #37 stage 2: official-boundary P0/P1 consistency",
        "",
        f"- Status: **{payload['status']}**",
        f"- Cell {comps['cell_id']} RPT{comps['rpt_cycle']}, protocol {protocol_history}, cycles {start_cycle}..{start_cycle + cycles - 1} ({protocol_code}).",
        f"- P0 single-branch vs P1 twin-branch (0.8/0.2, same LAM k0={base_lam:.6e} s-1).",
        "",
        "## Gates",
        "",
        "| Gate | Passed |",
        "|---|---:|",
    ]
    for name, value in gates.items():
        lines.append(f"| {name} | {bool(value)} |")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Quantity | Value |",
            "|---|---:|",
        ]
    )
    for key, value in payload["summary"].items():
        lines.append(f"| {key} | {value} |")
    if rest_reload_report:
        lines.extend(["", "## Rest and reload continuation", ""])
        rest_cmp = rest_reload_report.get("rest_comparison")
        if rest_cmp is None:
            lines.append("- rest: skipped (`--skip-rest`; rest solver was not used)")
        else:
            lines.append(
                f"- rest duration/dq: `{rest_cmp['duration_abs_diff_s']:.3e} s / {abs(rest_cmp['dq_abs_diff_mah']):.3e} mAh`"
            )
        lines.append(f"- reload cycle: `{rest_reload_report['reload_cycle_comparison']}`")
    if archive_rows:
        lines.extend(
            [
                "",
                "## P0 vs archived official cell55",
                "",
                f"- archived cycles compared: {len(archive_rows)}; max capacity diff `{archive_max_capacity:.3e} mAh`, max fraction diff `{archive_max_fraction:.3e}`, max dry pore diff `{archive_max_dry:.3e} m3`.",
            ]
        )
    _write_report(output_dir, lines)
    return payload


def run_official_ablation(
    *,
    checkpoint: Any,
    checkpoint_path: Path,
    protocol_history: str,
    comps: Mapping[str, Any],
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    cycles: int,
    start_cycle: int = 201,
    protocol_code: str = "M",
    arms: Sequence[ArmSpec],
    uniform_match_lam_scales: Sequence[float] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    base_lam = float(comps["candidate"].parameter_values[
        "Negative electrode LAM constant proportional term [s-1]"
    ])
    arm_records = []
    phase_csv_rows = []
    all_arms = list(arms) + [
        ArmSpec(f"u_uniform_scale_{scale:.8g}", [1.0], [base_lam * scale])
        for scale in uniform_match_lam_scales
    ]
    for arm in all_arms:
        arm_started = time.perf_counter()
        runner = OfficialTwinExperiment(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=arm,
            comps=comps,
            data_root=data_root,
            repo_root=repo_root,
        )
        cycle_records = []
        for cycle in range(start_cycle, start_cycle + cycles):
            record = runner.run_cycle(cycle, protocol_code)
            cycle_records.append(
                {
                    "cycle_number": cycle,
                    "discharge_capacity_mah": record["discharge_capacity_mah"],
                    "charge_capacity_mah": record["charge_capacity_mah"],
                    "wall_time_s": record["wall_time_s"],
                    "boundary_update": record["boundary_update"],
                    "end_diagnostics": record["end_diagnostics"],
                }
            )
            for phase in record["phases"]:
                diag = phase["diagnostics"]
                row = {
                    "arm": arm.name,
                    "cycle": phase["cycle_number"],
                    "phase": phase["phase"],
                    "duration_s": phase["duration_s"],
                    "dq_mah": phase["dq_mah"],
                    "total_current_a": diag["total_current_a"],
                }
                for b_index, branch in enumerate(diag["branches"]):
                    variables = branch["variables"]
                    def mean(name: str) -> float | None:
                        entry = variables.get(name)
                        return None if entry is None else entry.get("mean")
                    def minimum(name: str) -> float | None:
                        entry = variables.get(name)
                        return None if entry is None else entry.get("min")
                    row.update(
                        {
                            f"b{b_index}_fraction": branch["fraction"],
                            f"b{b_index}_current_a": branch["current_a"],
                            f"b{b_index}_voltage_v": branch["voltage_v"],
                            f"b{b_index}_dfn_voltage_v": branch.get("dfn_voltage_v"),
                            f"b{b_index}_contact_drop_v": branch.get("contact_drop_v"),
                            f"b{b_index}_contact_resistance_ohm_m2": branch.get(
                                "contact_resistance_ohm_m2"
                            ),
                            f"b{b_index}_current_share": branch.get("current_share"),
                            f"b{b_index}_active_material_mean": mean(
                                "Negative electrode active material volume fraction"
                            ),
                            f"b{b_index}_active_material_min": minimum(
                                "Negative electrode active material volume fraction"
                            ),
                            f"b{b_index}_lam_loss_mol": mean(
                                "Loss of lithium due to loss of active material in negative electrode [mol]"
                            ),
                            f"b{b_index}_plating_loss_mol": mean(
                                "Loss of lithium to negative lithium plating [mol]"
                            ),
                            f"b{b_index}_sei_loss_mol": mean(
                                "Loss of lithium to negative SEI [mol]"
                            ),
                            f"b{b_index}_dead_li_conc_mean": mean(
                                "Negative dead lithium concentration [mol.m-3]"
                            ),
                            f"b{b_index}_plating_overpotential_min": minimum(
                                "X-averaged negative electrode lithium plating reaction overpotential [V]"
                            ),
                            f"b{b_index}_neg_potential_min": minimum(
                                "X-averaged negative electrode potential [V]"
                            ),
                            f"b{b_index}_neg_porosity_mean": mean(
                                "X-averaged negative electrode porosity"
                            ),
                            f"b{b_index}_electrolyte_lithium_mol": mean(
                                "Total lithium in electrolyte [mol]"
                            ),
                        }
                    )
                phase_csv_rows.append(row)
        arm_record = arm.record(base_lam)
        arm_record.update(
            {
                "cycles": cycle_records,
                "phase_records": runner.phase_records,
                "boundary_history": runner.boundary_history,
                "initial_diagnostics": runner.initial_diagnostics,
                "final_diagnostics": runner.diagnostics(),
                "wall_time_s": float(time.perf_counter() - arm_started),
                "initial_audits": runner.initial_audits,
                "base_lam_value": base_lam,
            }
        )
        arm_records.append(arm_record)
    if phase_csv_rows:
        import csv
        fieldnames = list(phase_csv_rows[0].keys())
        for row in phase_csv_rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with (output_dir / "phase_diagnostics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(phase_csv_rows)
    payload = {
        "schema_version": 1,
        "experiment": "issue37_official_boundary_local_lam_ablation",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "completed",
        "checkpoint": str(checkpoint_path),
        "protocol_history": protocol_history,
        "protocol_code": protocol_code,
        "cell_id": int(comps["cell_id"]),
        "rpt_cycle": int(comps["rpt_cycle"]),
        "start_cycle": start_cycle,
        "cycle_count": cycles,
        "base_lam_value": base_lam,
        "arms": arm_records,
        "phase_diagnostics_csv": str(output_dir / "phase_diagnostics.csv"),
        "extra_metadata": _jsonable(dict(extra_metadata or {})),
    }
    _write_json(output_dir / "ablation_report.json", payload)
    lines = [
        "# Issue #37 stage 2: official-boundary local-LAM ablation",
        "",
        f"- Cell {comps['cell_id']} RPT{comps['rpt_cycle']}, protocol {protocol_history} cycles {start_cycle}..{start_cycle + cycles - 1} ({protocol_code}).",
        f"- Base k0 = {base_lam:.6e} s-1 (log10 {math.log10(base_lam):.4f}).",
        "",
        "| Arm | k/k0 | First cap (mAh) | Last cap (mAh) | Fade (mAh) | Wall (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_record in arm_records:
        caps = [c["discharge_capacity_mah"] for c in arm_record["cycles"]]
        lines.append(
            f"| {arm_record['name']} | {[round(v, 4) for v in arm_record['lam_ratio_to_base']]} | "
            f"{caps[0]:.3f} | {caps[-1]:.3f} | {caps[0] - caps[-1]:.4f} | {arm_record['wall_time_s']:.1f} |"
        )
    _write_report(output_dir, lines)
    return payload
