#!/usr/bin/env python
"""Track C1-B: 7D rollover reachability + orthogonal 2^4 development pools.

Two strictly development-split sub-batches share the registered MSCC
continuation (same native checkpoint handoff, solver, dry-out bookkeeping and
per-cycle 0.1C capacity measurement):

* ``rollover``  -- 2 development rollover anchors x 12 labelled 7D rows
  (5 in-box rows plus 7 explicitly labelled outside-prior diagnostic rows).
* ``orthogonal`` -- 2 development ``n8_s44`` anchors x a 16-run 2^4 fractional
  factorial design entirely inside the frozen Li2025 box, written in the same
  ``candidate_roster.json`` / ``fit_replay_summary.json`` layout the existing
  ``*n8_s44*`` development pools use.

Nothing here registers new prior support: default runner calls stay strict and
only this CLI's explicit ``--allow-outside`` rows enter the labelled scope.

Run ``prepare`` first, then one ``run-task --task-index`` per Slurm array task,
then ``aggregate`` after every task is terminal.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identification_7d.prior import (
    PARAMETER_ORDER,
    decode_li2025_7d,
    load_li2025_7d_prior,
)
from project_paths import PROJECT_ROOT, data_root, results_root

DIAGNOSTIC_RELATIVE = "MSCC/joule_mj1_mscc_capacity_acceptance/diagnostic"
ROLLOVER_SUBDIR = "c1b_7d_rollover_probe"
ORTHOGONAL_SUBDIR = "c1a_orthogonal_7d_pool"
FARADAY_C_PER_MOL = 96485.33212
MAH_PER_MOL = FARADAY_C_PER_MOL / 3.6
Q_ENCODING_SCALE_AH = 3.5

# Registered full-7D box corner used by the D4:A reachability probe.
B0_LOG10 = (-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0)

# (label, {coordinate index: log10 value}) -- every value is relative to B0.
ROLLOVER_ROWS: tuple[tuple[str, Mapping[int, float]], ...] = (
    ("r01_b0_corner", {}),
    ("r02_vsei_upper", {1: -3.920819}),
    ("r03_gamma0_lower", {2: -7.60206}),
    ("r04_kli_lower", {3: -10.60206}),
    ("r05_gamma0_kli_lower", {2: -7.60206, 3: -10.60206}),
    ("r06_out_dsei_m16p5", {0: -16.5}),
    ("r07_out_gamma0_m4p602", {2: -4.60206}),
    ("r08_out_kli_m7p602", {3: -7.60206}),
    ("r09_out_kcr_m19", {6: -19.0}),
    ("r10_out_betap_m4", {4: -4.0}),
    ("r11_out_betan_m4", {5: -4.0}),
    (
        "r12_out_synergy",
        {0: -16.7, 2: -4.60206, 3: -7.60206, 4: -6.0, 5: -6.0, 6: -19.0},
    ),
)

ROLLOVER_ANCHORS: tuple[dict[str, Any], ...] = (
    {
        "label": "cell_9_rpt_200_300",
        "cell_id": 9,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "action": (0.5, 0.5, 0.5, 0.5),
        "start_inputs": (
            f"{DIAGNOSTIC_RELATIVE}/d1b_dev_11d_benchmark/n8_medoid64_s0_hash/"
            "joule_mj1_cell_9_rpt_200/inputs.json"
        ),
        "delta_q_obs_mah": 95.485,
    },
    {
        "label": "cell_17_rpt_400_500",
        "cell_id": 17,
        "start_rpt_cycle": 400,
        "end_rpt_cycle": 500,
        "action": (2.0, 2.0, 0.5, 0.5),
        "start_inputs": (
            f"{DIAGNOSTIC_RELATIVE}/d1b_dev_11d_benchmark/n8_medoid64_s0_hash/"
            "joule_mj1_cell_17_rpt_400/inputs.json"
        ),
        "delta_q_obs_mah": 106.729,
    },
)

ORTHOGONAL_ANCHORS: tuple[dict[str, Any], ...] = (
    {
        "label": "cell_18_rpt_300_400_n8_s44_ortho16",
        "cell_id": 18,
        "start_rpt_cycle": 300,
        "end_rpt_cycle": 400,
        "candidate_id_base": 40000,
        "start_inputs": (
            "MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_model_n8_s44/"
            "joule_mj1_cell_18_rpt_300/inputs.json"
        ),
        "roster_template": (
            f"{DIAGNOSTIC_RELATIVE}/cell_18_rpt_300_400_n8_s44_tail_seed3118_16/"
            "candidate_roster.json"
        ),
    },
    {
        "label": "cell_8_rpt_400_500_n8_s44_ortho16",
        "cell_id": 8,
        "start_rpt_cycle": 400,
        "end_rpt_cycle": 500,
        "candidate_id_base": 40100,
        "start_inputs": (
            "MSCC/joule_mj1_mscc_capacity_acceptance/endpoint_reload_model_n8_s44/"
            "joule_mj1_cell_8_rpt_400/inputs.json"
        ),
        "roster_template": (
            f"{DIAGNOSTIC_RELATIVE}/cell_8_rpt_400_500_n8_s44_tail_seed3028_16/"
            "candidate_roster.json"
        ),
    },
)

ROLLOVER_ROW_COUNT = len(ROLLOVER_ROWS)
ORTHOGONAL_ROW_COUNT = 16


# --------------------------------------------------------------------------
# Paths and JSON helpers
# --------------------------------------------------------------------------


def _rooted(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def _results_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (results_root() / candidate).resolve()


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(_rooted(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return payload


def _write_json(path: str | Path, payload: Mapping[str, Any], *, overwrite: bool = True) -> Path:
    resolved = _results_path(path)
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(f".{resolved.name}.pending")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, resolved)
    return resolved


def _batch_root(batch: str) -> Path:
    subdir = ROLLOVER_SUBDIR if batch == "rollover" else ORTHOGONAL_SUBDIR
    return _results_path(f"{DIAGNOSTIC_RELATIVE}/{subdir}")


def _prior_bounds() -> tuple[np.ndarray, np.ndarray]:
    specs = load_li2025_7d_prior()
    return (
        np.asarray([spec.lower for spec in specs], dtype=np.float64),
        np.asarray([spec.upper for spec in specs], dtype=np.float64),
    )


def _within_registered_box(theta: Sequence[float]) -> bool:
    lower, upper = _prior_bounds()
    values = np.asarray(theta, dtype=np.float64)
    return bool(np.all(values >= lower) and np.all(values <= upper))


# --------------------------------------------------------------------------
# Task definitions
# --------------------------------------------------------------------------


def _start_state(anchor: Mapping[str, Any]) -> dict[str, Any]:
    start_inputs = _load_json(_results_path(anchor["start_inputs"]))
    cell_id = int(start_inputs["cell_id"])
    start_rpt = int(start_inputs["start_rpt_cycle"])
    if cell_id != int(anchor["cell_id"]) or start_rpt != int(anchor["start_rpt_cycle"]):
        raise ValueError(f"start state identity mismatch for {anchor['label']}")
    draw = start_inputs.get("draw_start_11d")
    if not isinstance(draw, Mapping) or len(draw.get("sampling_coordinates_11d", ())) != 11:
        raise ValueError(f"start state lacks an explicit 11D draw for {anchor['label']}")
    checkpoint = str(start_inputs["checkpoint_path"])
    action = tuple(float(value) for value in start_inputs["action_first"])
    return {
        "cell_id": cell_id,
        "start_rpt_cycle": start_rpt,
        "end_rpt_cycle": int(start_inputs["end_rpt_cycle"]),
        "checkpoint_path": checkpoint,
        "eleven_d_draw": dict(draw),
        "start_state_action": action,
    }


def _observation_delta_mah(cell_id: int, start_rpt: int, end_rpt: int) -> float:
    data = data_root()
    start = np.load(data / f"LG_MJ1/observations/cell_{cell_id}/rpt_{start_rpt}/observation_qv.npy")
    end = np.load(data / f"LG_MJ1/observations/cell_{cell_id}/rpt_{end_rpt}/observation_qv.npy")
    return float((float(start[-1, 0]) - float(end[-1, 0])) * Q_ENCODING_SCALE_AH * 1000.0)


def orthogonal_design_rows() -> list[dict[str, Any]]:
    """Deterministic lexicographic (-1 before +1) 2^4 fractional factorial.

    Columns: x1..x4 plus the generators x1x2x3, x1x2x4, x2x3x4.
    """
    lower, upper = _prior_bounds()
    rows: list[dict[str, Any]] = []
    for index in range(16):
        bits = [(index >> (3 - position)) & 1 for position in range(4)]
        x = [1.0 if bit else -1.0 for bit in bits]
        signs = [
            x[0],
            x[1],
            x[2],
            x[3],
            x[0] * x[1] * x[2],
            x[0] * x[1] * x[3],
            x[1] * x[2] * x[3],
        ]
        theta = [
            float(lo + (0.90 if sign > 0 else 0.10) * (hi - lo))
            for lo, hi, sign in zip(lower, upper, signs, strict=True)
        ]
        rows.append(
            {
                "design_index": index,
                "x": x,
                "signs": signs,
                "theta_log10": theta,
            }
        )
    return rows


def rollover_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for anchor_index, anchor in enumerate(ROLLOVER_ANCHORS):
        _assert_canonical_development_cell(int(anchor["cell_id"]))
        state = _start_state(anchor)
        observed = _observation_delta_mah(
            int(anchor["cell_id"]), int(anchor["start_rpt_cycle"]), int(anchor["end_rpt_cycle"])
        )
        for row_index, (label, overrides) in enumerate(ROLLOVER_ROWS):
            theta = list(B0_LOG10)
            for coordinate, value in overrides.items():
                theta[coordinate] = float(value)
            outside = not _within_registered_box(theta)
            declared_outside = label.startswith("r06") or "_out_" in label
            if outside != declared_outside:
                raise ValueError(f"{label} outside-prior label disagrees with the frozen box")
            tasks.append(
                {
                    "task_index": len(tasks),
                    "anchor_index": anchor_index,
                    "anchor": anchor["label"],
                    "row_index": row_index,
                    "row_label": label,
                    "cell_id": state["cell_id"],
                    "start_rpt_cycle": state["start_rpt_cycle"],
                    "end_rpt_cycle": state["end_rpt_cycle"],
                    "action": list(anchor["action"]),
                    "checkpoint_path": state["checkpoint_path"],
                    "eleven_d_draw": state["eleven_d_draw"],
                    "theta_log10": theta,
                    "outside_registered_li2025_prior": outside,
                    "delta_q_obs_mah": observed,
                    "reported_delta_q_obs_mah": float(anchor["delta_q_obs_mah"]),
                    "output_subdir": f"{anchor['label']}__{label}",
                }
            )
    return tasks


def orthogonal_tasks() -> list[dict[str, Any]]:
    design = orthogonal_design_rows()
    tasks: list[dict[str, Any]] = []
    for anchor_index, anchor in enumerate(ORTHOGONAL_ANCHORS):
        _assert_canonical_development_cell(int(anchor["cell_id"]))
        state = _start_state(anchor)
        template = _load_json(_results_path(anchor["roster_template"]))
        interval = dict(template["interval"])
        if int(interval["cell_id"]) != int(anchor["cell_id"]):
            raise ValueError(f"roster template cell mismatch for {anchor['label']}")
        if int(interval["start_rpt_cycle"]) != int(anchor["start_rpt_cycle"]):
            raise ValueError(f"roster template RPT mismatch for {anchor['label']}")
        action = tuple(float(value) for value in interval["action"])
        if action != state["start_state_action"]:
            raise ValueError(f"roster action differs from the start-state action for {anchor['label']}")
        for row in design:
            candidate_id = int(anchor["candidate_id_base"]) + int(row["design_index"])
            tasks.append(
                {
                    "task_index": len(tasks),
                    "anchor_index": anchor_index,
                    "anchor": anchor["label"],
                    "design_index": int(row["design_index"]),
                    "x": list(row["x"]),
                    "signs": list(row["signs"]),
                    "candidate_id": candidate_id,
                    "cell_id": state["cell_id"],
                    "start_rpt_cycle": state["start_rpt_cycle"],
                    "end_rpt_cycle": state["end_rpt_cycle"],
                    "action": list(action),
                    "checkpoint_path": state["checkpoint_path"],
                    "eleven_d_draw": state["eleven_d_draw"],
                    "theta_log10": list(row["theta_log10"]),
                    "outside_registered_li2025_prior": False,
                    "interval": interval,
                    "candidate_roster_template": template,
                    "output_subdir": f"{anchor['label']}/candidates/candidate_{candidate_id:04d}",
                }
            )
    return tasks


def batch_tasks(batch: str) -> list[dict[str, Any]]:
    return rollover_tasks() if batch == "rollover" else orthogonal_tasks()


# --------------------------------------------------------------------------
# Roster / manifest writing
# --------------------------------------------------------------------------


def orthogonal_candidate_roster(anchor: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    template = tasks[0]["candidate_roster_template"]
    interval = dict(tasks[0]["interval"])
    roster = {
        "schema_version": 1,
        "purpose": "orthogonal_2^4_inside_registered_box_development_surrogate_pool",
        "interval_key": [
            int(interval["cell_id"]),
            int(interval["start_rpt_cycle"]),
            int(interval["end_rpt_cycle"]),
        ],
        "interval": interval,
        "cell_split": "development",
        "action": [float(value) for value in interval["action"]],
        "schedule_source": interval.get("schedule_source"),
        "exact_waveform_match": interval.get("exact_waveform_match"),
        "start_observation_qv_path": interval["start_observation_qv_path"],
        "end_observation_qv_path": interval["end_observation_qv_path"],
        "checkpoint_path": None,
        "source_protocol_code": interval.get("source_protocol_code"),
        "protocol_history": interval.get("source_protocol_history"),
        "candidate_count": len(tasks),
        "inference_kind": "orthogonal_fractional_factorial_design_points",
        "terminal_observation_used_for_candidate_runs": False,
        "posterior_kernel": dict(template.get("posterior_kernel", {})),
        "source_interval_index": template.get("source_interval_index"),
        "start_state_inputs": str(anchor["start_inputs"]),
        "start_state_checkpoint_path": tasks[0]["checkpoint_path"],
        "design": {
            "kind": "2^4_fractional_factorial_inside_frozen_li2025_box",
            "base_columns": ["x1", "x2", "x3", "x4"],
            "generators": ["x1x2x3", "x1x2x4", "x2x3x4"],
            "column_map": {
                "D_sei": "x1",
                "V_sei": "x2",
                "gamma0": "x3",
                "k_Li": "x4",
                "beta_p": "x1x2x3",
                "beta_n": "x1x2x4",
                "k_cr": "x2x3x4",
            },
            "level_rule": "s=-1 -> lower+0.10*(upper-lower); s=+1 -> lower+0.90*(upper-lower)",
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "candidates": [
            {
                "candidate_index": int(task["design_index"]),
                "candidate_id": int(task["candidate_id"]),
                "candidate_role": "diagnostic_design_point",
                "candidate_source": "orthogonal_2^4_inside_registered_box_diagnostic",
                "theta_log10": list(task["theta_log10"]),
                "design_x": list(task["x"]),
                "design_signs": list(task["signs"]),
                "inside_registered_li2025_box": True,
            }
            for task in sorted(tasks, key=lambda item: int(item["design_index"]))
        ],
    }
    return roster


def prepare(batch: str) -> dict[str, Any]:
    tasks = batch_tasks(batch)
    root = _batch_root(batch)
    root.mkdir(parents=True, exist_ok=True)
    manifest_tasks = []
    for task in tasks:
        entry = {
            key: value
            for key, value in task.items()
            if key not in {"interval", "candidate_roster_template"}
        }
        entry["output_dir"] = str(root / task["output_subdir"])
        manifest_tasks.append(entry)
    if batch == "orthogonal":
        for anchor_index, anchor in enumerate(ORTHOGONAL_ANCHORS):
            anchor_tasks = [task for task in tasks if task["anchor_index"] == anchor_index]
            pool_dir = root / anchor["label"]
            roster_path = _write_json(
                pool_dir / "candidate_roster.json",
                orthogonal_candidate_roster(anchor, anchor_tasks),
            )
            for task in anchor_tasks:
                task["roster_path"] = str(roster_path)
    manifest = {
        "schema_version": 1,
        "purpose": "c1b_7d_rollover_and_orthogonal_development_diagnostic",
        "batch": batch,
        "task_count": len(tasks),
        "development_only": True,
        "registered_prior_margins_unchanged": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "tasks": manifest_tasks,
    }
    manifest_path = _write_json(root / "manifest.json", manifest)
    return {"batch": batch, "task_count": len(tasks), "manifest": str(manifest_path)}


# --------------------------------------------------------------------------
# Single-task execution
# --------------------------------------------------------------------------


def _seven_d_info(task: Mapping[str, Any]) -> dict[str, Any]:
    outside = bool(task["outside_registered_li2025_prior"])
    return {
        "seven_d_log10": [float(value) for value in task["theta_log10"]],
        "seven_d_source": "explicit",
        "seven_d_mode": (
            "c1b_outside_prior_diagnostic_probe"
            if outside
            else "c1b_inside_prior_diagnostic_probe"
        ),
        "seven_d_role": "feasibility_seed",
        "diagnostic": True,
        "outside_registered_li2025_prior": outside,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _assert_canonical_development_cell(cell_id: int) -> None:
    split_path = PROJECT_ROOT / "configs/internal/sbi_0p1c_real_split.json"
    split_doc = _load_json(split_path)
    dev_cells = {int(value) for value in split_doc["cell_ids"]["development"]}
    if int(cell_id) not in dev_cells:
        raise ValueError(
            f"C1-B diagnostic probe is development-only; canonical split rejects cell_{int(cell_id)}"
        )


def run_task(batch: str, task_index: int, *, dry_run: bool = False) -> dict[str, Any]:
    tasks = batch_tasks(batch)
    if not 0 <= int(task_index) < len(tasks):
        raise IndexError(f"task index {task_index} is outside 0..{len(tasks) - 1}")
    task = tasks[int(task_index)]
    _assert_canonical_development_cell(int(task["cell_id"]))
    root = _batch_root(batch)
    output_dir = root / task["output_subdir"]

    # Fail closed before any expensive work: the diagnostic decode must reject
    # anything non-finite or physically unrepresentable.
    decode_li2025_7d(
        task["theta_log10"],
        allow_outside_registered_prior=bool(task["outside_registered_li2025_prior"]),
    )

    from mscc_simulation.arbitrary_rpt_runner import (
        resolve_endpoint_checkpoint_path,
        run_mscc_from_rpt,
    )

    registered_checkpoint = resolve_endpoint_checkpoint_path(
        results_dir=results_root(),
        cell_id=int(task["cell_id"]),
        start_rpt_cycle=int(task["start_rpt_cycle"]),
        checkpoint_path=None,
        allow_missing=False,
    )
    if registered_checkpoint != _rooted(task["checkpoint_path"]):
        raise ValueError(
            f"start-state checkpoint {task['checkpoint_path']} is not the registered "
            f"same-phase checkpoint {registered_checkpoint}"
        )
    resolved_checkpoint = registered_checkpoint

    start_qv_path = (
        data_root()
        / f"LG_MJ1/observations/cell_{task['cell_id']}/rpt_{task['start_rpt_cycle']}/observation_qv.npy"
    )
    start_qv = np.asarray(np.load(start_qv_path, allow_pickle=False), dtype=np.float32).reshape(100, 2)
    draw = dict(task["eleven_d_draw"])
    seven_d_info = _seven_d_info(task)

    result = run_mscc_from_rpt(
        cell_id=int(task["cell_id"]),
        start_rpt_cycle=int(task["start_rpt_cycle"]),
        end_rpt_cycle=int(task["end_rpt_cycle"]),
        cycles=100,
        action=tuple(float(value) for value in task["action"]),
        checkpoint_path=resolved_checkpoint,
        initialization_mode="native_checkpoint",
        eleven_d_source="conditional_sbi",
        eleven_d_model_dir=Path(str(draw["model_dir"])),
        eleven_d_mode="draw",
        eleven_d_draw_count=1,
        eleven_d_draw_index=int(draw.get("draw_index", 0)),
        eleven_d_seed=int(draw.get("seed", 0)),
        eleven_d_info=draw,
        start_observation_qv=start_qv,
        seven_d_source="explicit",
        seven_d_inferer=lambda: dict(seven_d_info),
        seed=0,
        device="cpu",
        output_dir=output_dir,
        data_dir=data_root(),
        results_dir=results_root(),
        run_terminal_nominal_rpt=True,
        export_terminal_rpt_checkpoint=batch == "orthogonal",
        terminal_rpt_cycle=int(task["end_rpt_cycle"]),
        run_per_cycle_capacity_measurement=True,
        capacity_measurement_repeats=2 if batch == "orthogonal" else 1,
        require_reload_capacity_within_5mah=batch == "orthogonal",
        protocol_metadata_only=True,
        allow_outside_registered_7d_prior=bool(task["outside_registered_li2025_prior"]),
        dry_run=bool(dry_run),
    )
    return {
        "batch": batch,
        "task_index": int(task_index),
        "row_label": task.get("row_label") or f"design_{int(task['design_index']):02d}",
        "outside_registered_li2025_prior": bool(task["outside_registered_li2025_prior"]),
        "output_dir": str(output_dir),
        "status": result.get("status"),
    }


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


_MECHANISM_KEYS = (
    "planar_sei_lithium_loss_mol",
    "crack_sei_lithium_loss_mol",
    "plating_lithium_loss_mol",
    "negative_lam_lithium_loss_mol",
    "positive_lam_lithium_loss_mol",
)
_MECHANISM_LABELS = {
    "planar_sei_lithium_loss_mol": "planar_sei",
    "crack_sei_lithium_loss_mol": "crack_sei",
    "plating_lithium_loss_mol": "plating_net",
    "negative_lam_lithium_loss_mol": "LAM_n",
    "positive_lam_lithium_loss_mol": "LAM_p",
}


def _mechanism_budget(continuation: Mapping[str, Any]) -> dict[str, Any]:
    totals = {key: 0.0 for key in _MECHANISM_KEYS}
    completed = 0
    for cycle in continuation.get("cycles", ()):
        if cycle.get("status") != "completed":
            continue
        degradation = cycle.get("degradation")
        if not isinstance(degradation, Mapping):
            continue
        completed += 1
        for phase in ("mscc_charge", "return_discharge"):
            ledger = degradation.get(phase)
            if not isinstance(ledger, Mapping):
                continue
            for key in _MECHANISM_KEYS:
                value = ledger.get(key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    totals[key] += float(value)
    budget = {
        _MECHANISM_LABELS[key]: {
            "mol": totals[key],
            "mah": totals[key] * MAH_PER_MOL,
        }
        for key in _MECHANISM_KEYS
    }
    budget["cycles_with_ledger"] = completed
    # A truncated continuum is a partial harvest, never a 100-cycle budget.
    budget["complete_100_cycles"] = completed == 100
    return budget


def _validate_run_identity(
    output_dir: Path,
    task: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> None:
    expected_key = (
        int(task["cell_id"]),
        int(task["start_rpt_cycle"]),
        int(task["end_rpt_cycle"]),
    )
    expected_theta = np.asarray(task["theta_log10"], dtype=np.float64)
    summary_key = (
        int(summary["cell_id"]),
        int(summary["start_rpt_cycle"]),
        int(summary["end_rpt_cycle"]),
    )
    if summary_key != expected_key:
        raise ValueError(
            f"run summary interval key {summary_key} does not match expected {expected_key}: {output_dir}"
        )
    seven_d_inf = summary.get("seven_d_inference")
    if not isinstance(seven_d_inf, Mapping) or "seven_d_log10" not in seven_d_inf:
        raise ValueError(f"run summary lacks seven_d_inference.seven_d_log10: {output_dir}")
    summary_theta = np.asarray(seven_d_inf["seven_d_log10"], dtype=np.float64)
    if summary_theta.shape != (7,) or not np.allclose(summary_theta, expected_theta, atol=1e-9, rtol=0.0):
        raise ValueError(
            f"run summary seven_d_log10 {summary_theta.tolist()} does not match expected "
            f"{expected_theta.tolist()}: {output_dir}"
        )
    inputs_path = output_dir / "inputs.json"
    if inputs_path.is_file():
        inputs = _load_json(inputs_path)
        inputs_key = (
            int(inputs["cell_id"]),
            int(inputs["start_rpt_cycle"]),
            int(inputs["end_rpt_cycle"]),
        )
        if inputs_key != expected_key:
            raise ValueError(
                f"inputs.json interval key {inputs_key} does not match expected {expected_key}: {inputs_path}"
            )
        inputs_theta = np.asarray(inputs["target_interval_seven_d_log10"], dtype=np.float64)
        if inputs_theta.shape != (7,) or not np.allclose(inputs_theta, expected_theta, atol=1e-9, rtol=0.0):
            raise ValueError(
                f"inputs.json target_interval_seven_d_log10 {inputs_theta.tolist()} does not match "
                f"expected {expected_theta.tolist()}: {inputs_path}"
            )


def _capacity_by_cycle(continuation: Mapping[str, Any]) -> dict[int, float | None]:
    series = continuation.get("capacity_measurement_series")
    values: dict[int, float | None] = {}
    if isinstance(series, list):
        for entry in series:
            if not isinstance(entry, Mapping):
                continue
            cycle = entry.get("cycle_number")
            if not isinstance(cycle, int):
                continue
            raw = entry.get("discharge_capacity_ah")
            values[cycle] = (
                float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else None
            )
    return values


def _endpoint_delta_mah(
    by_cycle: Mapping[int, float | None], completed_cycles: Any
) -> tuple[float | None, float | None, bool]:
    """Return (q0, q100, is_complete_100_cycle_delta).

    A missing intermediate measurement does not invalidate the 0/100 endpoints;
    a continuation that stopped before cycle 100 does.
    """
    q0 = by_cycle.get(0)
    q100 = by_cycle.get(100)
    if q0 is None or q100 is None:
        return q0, q100, False
    complete = completed_cycles == 100
    return q0, q100, complete


def _rollover_row(task: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    summary_path = output_dir / "adjacent_rpt_mscc_summary.json"
    row: dict[str, Any] = {
        "task_index": int(task["task_index"]),
        "anchor": task["anchor"],
        "row_label": task["row_label"],
        "cell_id": int(task["cell_id"]),
        "start_rpt_cycle": int(task["start_rpt_cycle"]),
        "end_rpt_cycle": int(task["end_rpt_cycle"]),
        "action": list(task["action"]),
        "theta_log10": list(task["theta_log10"]),
        "outside_registered_li2025_prior": bool(task["outside_registered_li2025_prior"]),
        "delta_q_obs_mah": float(task["delta_q_obs_mah"]),
        "result_dir": str(output_dir),
        "runner_status": None,
        "dq_sim_mah": None,
        "dq_sim_partial_mah": None,
        "capacity_series_expected_points": 101,
        "q0_sim_ah": None,
        "q100_sim_ah": None,
        "terminal_rpt_status": None,
        "terminal_rpt_q_ah": None,
        "terminal_nominal_soh": None,
        "capacity_series_completed_points": 0,
        "mechanism_lithium_budget": None,
        "accessible_fraction_final": None,
        "first_failure": None,
        "diagnostic": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    if not summary_path.is_file():
        row["runner_status"] = "missing_summary"
        return row
    summary = _load_json(summary_path)
    _validate_run_identity(output_dir, task, summary)
    continuation = summary.get("continuation", {})
    row["runner_status"] = summary.get("status")
    by_cycle = _capacity_by_cycle(continuation)
    row["capacity_series_completed_points"] = sum(value is not None for value in by_cycle.values())
    row["capacity_measurement_missing_cycles"] = sorted(
        cycle for cycle, value in by_cycle.items() if value is None
    )
    q0, q100, complete = _endpoint_delta_mah(by_cycle, continuation.get("completed_cycles"))
    row["q0_sim_ah"] = q0
    row["q100_sim_ah"] = q100
    if q0 is not None and q100 is not None and complete:
        row["dq_sim_mah"] = (q0 - q100) * 1000.0
    elif q0 is not None:
        # The continuum stopped before cycle 100; record the span only as an
        # explicitly partial harvest, with the last cycle it actually reached.
        available = {cycle: value for cycle, value in by_cycle.items() if value is not None}
        if available:
            last_cycle = max(available)
            row["dq_sim_partial_mah"] = (q0 - available[last_cycle]) * 1000.0
            row["dq_sim_partial_last_cycle"] = last_cycle
    terminal = continuation.get("terminal_nominal_rpt")
    if isinstance(terminal, Mapping):
        row["terminal_rpt_status"] = terminal.get("status")
        row["terminal_rpt_q_ah"] = terminal.get("discharge_capacity_ah")
        row["terminal_nominal_soh"] = terminal.get("nominal_soh")
    row["mechanism_lithium_budget"] = _mechanism_budget(continuation)
    final_state = continuation.get("final_engine_state")
    if isinstance(final_state, Mapping):
        row["accessible_fraction_final"] = final_state.get("boundary_accessible_fraction")
    row["first_failure"] = continuation.get("first_failure")
    return row


def _reachability(row: Mapping[str, Any], thresholds: Sequence[float]) -> dict[str, Any]:
    budget = row.get("mechanism_lithium_budget") or {}
    complete = bool(budget.get("complete_100_cycles"))
    result: dict[str, Any] = {"complete_100_cycles": complete}
    for threshold in thresholds:
        reaching = [
            f"{name}({budget[name]['mah']:.1f}mAh)"
            for name in ("planar_sei", "crack_sei", "plating_net", "LAM_n", "LAM_p")
            if isinstance(budget.get(name), Mapping)
            and float(budget[name]["mah"]) >= float(threshold)
        ]
        result[f">={threshold:g}mAh"] = {
            "any_single_mechanism_reaches": bool(reaching),
            "mechanisms": reaching,
            "total_dq_sim_reaches": (
                None
                if row.get("dq_sim_mah") is None
                else float(row["dq_sim_mah"]) >= float(threshold)
            ),
            "mechanism_harvest_complete_100_cycles": complete,
        }
    return result


def aggregate_rollover() -> dict[str, Any]:
    tasks = rollover_tasks()
    root = _batch_root("rollover")
    rows = [_rollover_row(task, root / task["output_subdir"]) for task in tasks]
    thresholds = (66.0, 95.0, 106.0)
    for row in rows:
        row["reachability"] = _reachability(row, thresholds)
    summary = {
        "schema_version": 1,
        "purpose": "c1b_7d_rollover_reachability_diagnostic",
        "batch": "rollover",
        "task_count": len(rows),
        "completed_runs": sum(row["runner_status"] == "completed" for row in rows),
        "outside_prior_rows": sum(bool(row["outside_registered_li2025_prior"]) for row in rows),
        "thresholds_mah": list(thresholds),
        "registered_prior_margins_unchanged": True,
        "development_only": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "rows": rows,
    }
    path = _write_json(root / "c1b_rollover_reachability_summary.json", summary)
    summary["summary_path"] = str(path)
    return summary


def _orthogonal_contrasts() -> dict[str, np.ndarray]:
    design = orthogonal_design_rows()
    x = np.asarray([row["x"] for row in design], dtype=np.float64)
    return {
        "D": x[:, 0],
        "V": x[:, 1],
        "gamma0": x[:, 2],
        "k_Li": x[:, 3],
        "beta_p": x[:, 0] * x[:, 1] * x[:, 2],
        "beta_n": x[:, 0] * x[:, 1] * x[:, 3],
        "k_cr": x[:, 1] * x[:, 2] * x[:, 3],
        "DxV": x[:, 0] * x[:, 1],
        "Dxk_cr": x[:, 0] * (x[:, 1] * x[:, 2] * x[:, 3]),
        "Vxgamma0": x[:, 1] * x[:, 2],
        "Vxk_Li": x[:, 1] * x[:, 3],
        "gamma0xk_Li": x[:, 2] * x[:, 3],
    }


def _effects(values: Sequence[float], contrasts: Mapping[str, np.ndarray]) -> dict[str, float]:
    y = np.asarray(values, dtype=np.float64)
    effects: dict[str, float] = {}
    for name, signs in contrasts.items():
        plus = y[signs > 0]
        minus = y[signs < 0]
        if plus.size == 0 or minus.size == 0:
            continue
        effects[name] = float(plus.mean() - minus.mean())
    return effects


def _orthogonal_rows_for_anchor(anchor_index: int) -> list[dict[str, Any]]:
    tasks = [task for task in orthogonal_tasks() if task["anchor_index"] == anchor_index]
    root = _batch_root("orthogonal")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        output_dir = root / task["output_subdir"]
        row = {
            "design_index": int(task["design_index"]),
            "candidate_id": int(task["candidate_id"]),
            "theta_log10": list(task["theta_log10"]),
            "x": list(task["x"]),
            "signs": list(task["signs"]),
            "result_dir": str(output_dir),
            "runner_status": None,
            "dq_sim_mah": None,
            "q0_ah": None,
            "q100_ah": None,
            "mechanism_lithium_budget": None,
        }
        summary_path = output_dir / "adjacent_rpt_mscc_summary.json"
        if summary_path.is_file():
            summary = _load_json(summary_path)
            _validate_run_identity(output_dir, task, summary)
            continuation = summary.get("continuation", {})
            row["runner_status"] = summary.get("status")
            by_cycle = _capacity_by_cycle(continuation)
            q0, q100, complete = _endpoint_delta_mah(by_cycle, continuation.get("completed_cycles"))
            row["q0_ah"] = q0
            row["q100_ah"] = q100
            if q0 is not None and q100 is not None and complete:
                row["dq_sim_mah"] = (q0 - q100) * 1000.0
            row["mechanism_lithium_budget"] = _mechanism_budget(continuation)
        rows.append(row)
    return rows


def _run_registered_fit_replay_aggregator(pool_dir: Path) -> dict[str, Any]:
    """Delegate to the registered aggregator so the pool schema stays exact."""
    shared_root = results_root().parent
    script = shared_root / "scripts/joule_mj1_mscc_capacity_acceptance.py"
    if not script.is_file():
        raise FileNotFoundError(f"registered aggregator is unavailable: {script}")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(shared_root / "src"), str(shared_root)])
    summary_path = pool_dir / "fit_replay_summary.json"
    posterior_path = pool_dir / "orthogonal_pool_abc_posterior.json"
    # Re-aggregation must reflect the current on-disk set of terminal results.
    for stale in (summary_path, posterior_path):
        if stale.exists():
            stale.unlink()
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "aggregate-fit-replay",
            "--candidate-roster",
            str(pool_dir / "candidate_roster.json"),
            "--candidate-results-root",
            str(pool_dir / "candidates"),
            "--summary",
            str(summary_path),
            "--posterior",
            str(posterior_path),
        ],
        cwd=str(shared_root),
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "registered fit-replay aggregation failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    if posterior_path.is_file():
        # The registered aggregator applies its same-interval 5 mAh ABC kernel
        # to whatever roster it is given. On an orthogonal design that subset is
        # a design artifact, not a calibrated posterior; label it as such.
        posterior = _load_json(posterior_path)
        posterior.update(
            {
                "posterior_source": "diagnostic_orthogonal_design_artifact",
                "diagnostic": True,
                "orthogonal_design_artifact": True,
                "not_a_calibrated_posterior": True,
                "note": (
                    "Same-interval 5 mAh ABC support over the 16 orthogonal design points only. "
                    "The design is stratified at 10%/90% of each registered margin, so this is not "
                    "a posterior over the registered prior and must not be read as one."
                ),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }
        )
        _write_json(posterior_path, posterior)
    return _load_json(summary_path)


def aggregate_orthogonal() -> dict[str, Any]:
    tasks = batch_tasks("orthogonal")
    root = _batch_root("orthogonal")
    # Fail closed: every registered candidate must be terminal before scoring.
    missing = [
        str(root / task["output_subdir"] / "adjacent_rpt_mscc_summary.json")
        for task in tasks
        if not (root / task["output_subdir"] / "adjacent_rpt_mscc_summary.json").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} orthogonal runs are not terminal yet, e.g. {missing[:3]}")
    # Validate every candidate's run identity BEFORE invoking the registered
    # aggregator so a misplaced result can never overwrite fit_replay_summary.json.
    rows_by_anchor = [
        _orthogonal_rows_for_anchor(anchor_index)
        for anchor_index in range(len(ORTHOGONAL_ANCHORS))
    ]
    contrasts = _orthogonal_contrasts()
    anchors: list[dict[str, Any]] = []
    for anchor_index, anchor in enumerate(ORTHOGONAL_ANCHORS):
        pool_dir = root / anchor["label"]
        summary = _run_registered_fit_replay_aggregator(pool_dir)
        rows = rows_by_anchor[anchor_index]
        rows.sort(key=lambda item: item["design_index"])
        completed = [row for row in rows if row["runner_status"] == "completed" and row["dq_sim_mah"] is not None]
        anchor_payload: dict[str, Any] = {
            "anchor": anchor["label"],
            "cell_id": int(anchor["cell_id"]),
            "start_rpt_cycle": int(anchor["start_rpt_cycle"]),
            "end_rpt_cycle": int(anchor["end_rpt_cycle"]),
            "pool_dir": str(pool_dir),
            "fit_replay_summary_path": str(pool_dir / "fit_replay_summary.json"),
            "candidate_count": len(rows),
            "completed_candidates": len(completed),
            "rows": rows,
            "effects_mah": None,
            "mechanism_effects_mah": {},
        }
        if len(completed) == 16:
            anchor_payload["effects_mah"] = _effects(
                [row["dq_sim_mah"] for row in completed], contrasts
            )
            mechanism_effects: dict[str, Any] = {}
            for name in ("planar_sei", "crack_sei", "plating_net", "LAM_n", "LAM_p"):
                values = [
                    float(row["mechanism_lithium_budget"][name]["mah"])
                    for row in completed
                ]
                mechanism_effects[name] = _effects(values, contrasts)
            anchor_payload["mechanism_effects_mah"] = mechanism_effects
        else:
            anchor_payload["effects_status"] = "incomplete_design_cannot_estimate_orthogonal_effects"
        anchor_payload["fit_replay_pool_status"] = {
            key: summary.get(key)
            for key in (
                "candidate_count",
                "completed_attempts",
                "candidate_pool_terminal",
                "accepted_by_capacity_kernel",
                "posterior_status",
                "posterior_path",
            )
        }
        anchor_payload["fit_replay_pool_status"]["abc_posterior_is_orthogonal_design_artifact"] = (
            summary.get("posterior_path") is not None
        )
        anchors.append(anchor_payload)
    payload = {
        "schema_version": 1,
        "purpose": "c1b_orthogonal_2^4_7d_development_surrogate_pool",
        "batch": "orthogonal",
        "design": "2^4 fractional factorial, generators x1x2x3 / x1x2x4 / x2x3x4",
        "effects_are_inside_registered_box": True,
        "development_only": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "anchors": anchors,
    }
    path = _write_json(root / "orthogonal_2^4_effects.json", payload)
    payload["summary_path"] = str(path)
    return payload


def aggregate(batch: str) -> dict[str, Any]:
    if batch == "rollover":
        return aggregate_rollover()
    if batch == "both":
        return {"rollover": _compact(aggregate_rollover()), "orthogonal": _compact(aggregate_orthogonal())}
    return aggregate_orthogonal()


def _compact(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if key not in {"rows", "anchors"}
    } | {"rows": len(payload.get("rows", ())), "anchors": len(payload.get("anchors", ()))}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--batch", choices=("rollover", "orthogonal", "both"), required=True)

    run_parser = sub.add_parser("run-task")
    run_parser.add_argument("--batch", choices=("rollover", "orthogonal"), required=True)
    run_parser.add_argument("--task-index", type=int, required=True)
    run_parser.add_argument("--dry-run", action="store_true")

    aggregate_parser = sub.add_parser("aggregate")
    aggregate_parser.add_argument("--batch", choices=("rollover", "orthogonal", "both"), required=True)

    list_parser = sub.add_parser("list-tasks")
    list_parser.add_argument("--batch", choices=("rollover", "orthogonal"), required=True)

    args = parser.parse_args(argv)
    if args.command == "prepare":
        batches = ("rollover", "orthogonal") if args.batch == "both" else (args.batch,)
        print(json.dumps([prepare(batch) for batch in batches], indent=2))
        return 0
    if args.command == "list-tasks":
        tasks = batch_tasks(args.batch)
        print(
            json.dumps(
                [
                    {
                        key: task[key]
                        for key in (
                            "task_index",
                            "anchor",
                            "row_label",
                            "design_index",
                            "candidate_id",
                            "theta_log10",
                            "outside_registered_li2025_prior",
                            "output_subdir",
                        )
                        if key in task
                    }
                    for task in tasks
                ],
                indent=2,
            )
        )
        return 0
    if args.command == "run-task":
        print(json.dumps(run_task(args.batch, args.task_index, dry_run=args.dry_run), indent=2))
        return 0
    if args.command == "aggregate":
        print(json.dumps(aggregate(args.batch), indent=2, default=str))
        return 0
    parser.error("unhandled command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
