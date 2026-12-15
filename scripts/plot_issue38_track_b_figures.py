#!/usr/bin/env python
"""Create Figure 5 from hash-verified Issue #38 Track B Round 1 outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from identification_11d.issue38_track_b_seed import (
    CELL_ACTIONS,
    MEASURED_ROLE,
    R0_CANDIDATE_ROLE,
    R1_CANDIDATE_ROLE,
    ROOT,
    _round1_curve_arrays,
    _validate_parent_chain,
    sha256_file,
)
from data_processing.mj1_raw_qv import load_config


CELLS = (55, 71, 54)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite figure data: {path}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite figure data: {path}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _save_figure_pair(figure: plt.Figure, output_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    if png_path.exists() or svg_path.exists():
        raise FileExistsError(f"refusing to overwrite Figure 5 output: {png_path} or {svg_path}")
    outputs = []
    try:
        for target, file_format in ((png_path, "png"), (svg_path, "svg")):
            with tempfile.NamedTemporaryFile(
                prefix=f".{target.name}.", suffix=f".{file_format}", dir=output_dir, delete=False
            ) as handle:
                temporary = Path(handle.name)
            figure.savefig(temporary, format=file_format, dpi=300 if file_format == "png" else None,
                           bbox_inches="tight")
            outputs.append((temporary, target))
        for temporary, target in outputs:
            os.replace(temporary, target)
    finally:
        for temporary, _ in outputs:
            temporary.unlink(missing_ok=True)
    return png_path, svg_path


def _read_npz_curve(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as artifact:
        if "trace_values" not in artifact or "trace_columns" not in artifact:
            raise ValueError(f"trace-bearing curve artifact is incomplete: {path}")
        values = np.asarray(artifact["trace_values"], dtype=float)
        columns = [str(item) for item in artifact["trace_columns"].tolist()]
        phase = np.asarray(artifact["trace_phase"]).astype(str) if "trace_phase" in artifact else np.full(len(values), "")
        if "capacity_ah" not in columns or "voltage_v" not in columns:
            raise ValueError(f"curve artifact lacks capacity_ah or voltage_v: {path}")
        q = values[:, columns.index("capacity_ah")]
        v = values[:, columns.index("voltage_v")]
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError(f"curve artifact contains nonfinite points: {path}")
        return q, v, phase, columns


def _load_verified_cell(results_root: Path, cell_id: int) -> dict[str, Any]:
    data_dir = results_root / "data"
    manifest_path = data_dir / "prepared_manifest.json"
    manifest = _read_json(manifest_path)
    for relative, digest in manifest["prepared_data_files_sha256"].items():
        path = results_root / relative
        if sha256_file(path) != digest:
            raise ValueError(f"prepared input hash mismatch: {relative}")
    round0_root = Path(manifest["round0"]["root"])
    if not _validate_parent_chain(round0_root):
        raise ValueError("Round 0 parent chain failed during Figure 5 generation")
    if manifest.get("candidate_roles") != [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE]:
        raise ValueError("candidate role labels changed in prepared manifest")

    prepared_json = data_dir / f"cell_{cell_id}_prepared.json"
    prepared_npz = data_dir / f"cell_{cell_id}_prepared_inputs.npz"
    result_path = data_dir / f"cell_{cell_id}_result.json"
    result = _read_json(result_path)
    if result.get("candidate_role") != R1_CANDIDATE_ROLE or result.get("measurement_role") != MEASURED_ROLE:
        raise ValueError(f"candidate roles missing for cell {cell_id}")
    parents = result["parents_sha256"]
    expected_refs = {
        "prepared_manifest.json": sha256_file(manifest_path),
        f"data/cell_{cell_id}_prepared.json": sha256_file(prepared_json),
        f"data/cell_{cell_id}_prepared_inputs.npz": sha256_file(prepared_npz),
        "local_evaluation_ledger.json": sha256_file(data_dir / f"cell_{cell_id}_local/local_evaluation_ledger.json"),
    }
    for name, digest in expected_refs.items():
        if parents.get(name) != digest:
            raise ValueError(f"local result parent hash mismatch for cell {cell_id}: {name}")
    evaluation_ledger = _read_json(data_dir / f"cell_{cell_id}_local/local_evaluation_ledger.json")
    if evaluation_ledger.get("candidate_role") != R1_CANDIDATE_ROLE:
        raise ValueError(f"local evaluation ledger role mismatch for cell {cell_id}")
    if result.get("identified_curve_artifact"):
        curve_path = results_root / result["identified_curve_artifact"]
        if sha256_file(curve_path) != result.get("identified_curve_sha256"):
            raise ValueError(f"identified curve hash mismatch for cell {cell_id}")
        replay_path = results_root / result["independent_replay"]["artifact"]
        if sha256_file(replay_path) != result["independent_replay"]["artifact_sha256"]:
            raise ValueError(f"independent replay hash mismatch for cell {cell_id}")
    else:
        curve_path = None
        replay_path = None
    with np.load(prepared_npz, allow_pickle=False) as inputs:
        measured = np.asarray(inputs["measured_qv"], dtype=np.float32)
        before_qv = np.asarray(inputs["round0_before_observation_qv"], dtype=np.float32)
        before_values = np.asarray(inputs["round0_before_trace_values"], dtype=float)
        before_columns = [str(item) for item in inputs["round0_before_trace_columns"].tolist()]
        before_phase = np.asarray(inputs["round0_before_trace_phase"]).astype(str)
    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    nominal_capacity_ah = float(config["protocol"]["nominal_capacity_ah"])
    measured_q, measured_v = _round1_curve_arrays(measured, nominal_capacity_ah)
    if "capacity_ah" not in before_columns or "voltage_v" not in before_columns:
        raise ValueError("Round 0 diagnostic #36 trace missing capacity or voltage")
    before_q = before_values[:, before_columns.index("capacity_ah")]
    before_v = before_values[:, before_columns.index("voltage_v")]
    return {
        "cell_id": cell_id,
        "action": CELL_ACTIONS[cell_id],
        "manifest": manifest,
        "prepared_manifest_sha256": sha256_file(manifest_path),
        "result": result,
        "evaluation_ledger": evaluation_ledger,
        "measured_q": measured_q,
        "measured_v": measured_v,
        "before_q": before_q,
        "before_v": before_v,
        "before_phase": before_phase,
        "before_qv": before_qv,
        "nominal_capacity_ah": nominal_capacity_ah,
        "curve_path": curve_path,
        "replay_path": replay_path,
    }


def _curve_rows(cell: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cell_id = int(cell["cell_id"])
    measured_q, measured_v = cell["measured_q"], cell["measured_v"]
    curves = [
        ("measured_rpt100", MEASURED_ROLE, measured_q, measured_v, np.full(len(measured_q), "measured")),
        ("round0_diagnostic_36", R0_CANDIDATE_ROLE, cell["before_q"], cell["before_v"], cell["before_phase"]),
    ]
    if cell["curve_path"] is not None:
        q, v, phase, _ = _read_npz_curve(cell["curve_path"])
        curves.append(("round1_independent_replay", R1_CANDIDATE_ROLE, q, v, phase))
    rows: list[dict[str, Any]] = []
    for curve_name, role, q, voltage, phase in curves:
        for index, (capacity, value) in enumerate(zip(q, voltage)):
            residual = None
            if capacity >= measured_q[0] and capacity <= measured_q[-1]:
                residual = float((value - np.interp(capacity, measured_q, measured_v)) * 1000.0)
            rows.append({
                "cell_id": cell_id,
                "action": cell["action"],
                "curve": curve_name,
                "candidate_role": role,
                "point_index": index,
                "capacity_ah": float(capacity),
                "voltage_v": float(value),
                "residual_to_measured_mV": residual,
                "phase": str(phase[index]) if index < len(phase) else "",
            })
    return rows, {name: (q, v) for name, _, q, v, _ in curves}


def _common_residual(measured_q: np.ndarray, measured_v: np.ndarray, simulated_q: np.ndarray,
                     simulated_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    common = (measured_q >= simulated_q[0]) & (measured_q <= simulated_q[-1])
    q = measured_q[common]
    residual_mV = (np.interp(q, simulated_q, simulated_v) - measured_v[common]) * 1000.0
    return q, residual_mV


def _selected_start_solution(result: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """Resolve the selected optimizer endpoint by its recorded start identity."""
    optimizer = result.get("multi_start_optimizer", {})
    selected_index = optimizer.get("selected_start_index")
    if isinstance(selected_index, bool) or not isinstance(selected_index, int):
        raise ValueError("selected_start_index must be an integer")
    solutions = optimizer.get("solutions", [])
    matches = [item for item in solutions if item.get("start_index") == selected_index]
    if len(matches) != 1:
        raise ValueError(
            f"selected_start_index={selected_index} must match exactly one optimizer solution; found {len(matches)}"
        )
    selected_solution = matches[0]
    selected_theta = np.asarray(selected_solution.get("final_theta_11d"), dtype=float)
    declared_theta = np.asarray(optimizer.get("selected_theta_11d"), dtype=float)
    if (
        selected_theta.shape != (11,)
        or declared_theta.shape != (11,)
        or not np.isfinite(selected_theta).all()
        or not np.isfinite(declared_theta).all()
        or not np.allclose(selected_theta, declared_theta, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("selected optimizer coordinates disagree with the selected start solution")
    selected_objective = selected_solution.get("final_objective_J")
    declared_objective = optimizer.get("selected_optimizer_objective_J")
    if (
        selected_objective is None
        or declared_objective is None
        or not np.isfinite(float(selected_objective))
        or not np.isfinite(float(declared_objective))
        or not np.isclose(float(selected_objective), float(declared_objective), rtol=0.0, atol=1e-12)
    ):
        raise ValueError("selected optimizer objective disagrees with the selected start solution")
    return selected_solution, selected_theta


def _fig5a(cells: list[dict[str, Any]], curves: list[dict[str, tuple[np.ndarray, np.ndarray]]], out: Path) -> tuple[Path, Path]:
    colors = {"measured_rpt100": "#111111", "round0_diagnostic_36": "#d55e00", "round1_independent_replay": "#0072b2"}
    labels = {"measured_rpt100": "Measured RPT100", "round0_diagnostic_36": "Round 0 diagnostic #36", "round1_independent_replay": "Round 1 independent replay"}
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 11.0), gridspec_kw={"width_ratios": [1.65, 1.0]})
    for row, (cell, curve_set) in enumerate(zip(cells, curves)):
        result = cell["result"]
        ax_qv, ax_res = axes[row]
        measured_q, measured_v = curve_set["measured_rpt100"]
        for name in ("measured_rpt100", "round0_diagnostic_36", "round1_independent_replay"):
            if name not in curve_set:
                continue
            q, v = curve_set[name]
            ax_qv.plot(q, v, color=colors[name], lw=2.0 if name == "measured_rpt100" else 1.7,
                       label=labels[name], alpha=0.95)
            if name != "measured_rpt100":
                common_q, residual = _common_residual(measured_q, measured_v, q, v)
                ax_res.plot(common_q, residual, color=colors[name], lw=1.55,
                            label=labels[name])
        before = result.get("round0_before", {})
        after = result.get("independent_replay", {})
        before_text = "NA" if not before else f"{before.get('capacity_error_mAh', np.nan):+.1f} mAh / {before.get('common_qv_rmse_mV', np.nan):.1f} mV"
        if after.get("status") == "completed":
            after_text = f"{after['signed_capacity_error_mAh']:+.1f} mAh / {after['qv_rmse_mV_common']:.1f} mV; M1={after['m1_passed']}"
        else:
            after_text = "replay unavailable; M1=False"
        ax_qv.set_title(f"Cell {cell['cell_id']} ({cell['action']}): before {before_text}; after {after_text}", fontsize=9.5)
        ax_qv.set_ylabel("Voltage [V]")
        ax_qv.set_ylim(2.45, 4.25)
        ax_qv.grid(alpha=0.22)
        ax_qv.legend(loc="best", fontsize=7.5, frameon=False)
        ax_res.axhline(0.0, color="#444444", lw=0.8)
        ax_res.set_ylabel("Simulated − measured [mV]")
        ax_res.grid(alpha=0.22)
        ax_res.legend(loc="best", fontsize=7.0, frameon=False)
    axes[-1, 0].set_xlabel("Discharge capacity [Ah]")
    axes[-1, 1].set_xlabel("Absolute capacity [Ah], common coverage")
    fig.suptitle("Figure 5a | 11D RPT100 identification and Q–V residuals", fontsize=14, y=0.995)
    fig.text(0.5, 0.006, "Round 1 identifies the same RPT100 curve shown here; replay agreement is numerical consistency, not out-of-sample prediction.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    paths = _save_figure_pair(fig, out, "fig5a_qv_before_after")
    plt.close(fig)
    return paths


def _fig5b(cells: list[dict[str, Any]], out: Path) -> tuple[Path, Path, dict[str, Any], list[dict[str, Any]]]:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), gridspec_kw={"width_ratios": [1.1, 1.15, 1.2]})
    sensitivity_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    parameter_names = [
        "log10 D_s,n", "log10 D_s,p", "log10 k_n", "log10 k_p", "D_e", "sigma_e",
        "log10 R_f", "eps_s,n", "eps_s,p", "theta_n,init", "theta_p,init",
    ]
    ax = axes[0]
    for cell in cells:
        jac = cell["result"].get("local_identifiability", {}).get("jacobian", {})
        values = jac.get("singular_values")
        if values:
            normalized = np.asarray(values, dtype=float) / float(values[0])
            ax.plot(np.arange(1, len(values) + 1), normalized, marker="o", ms=3.5,
                    lw=1.6, label=f"{cell['cell_id']} ({cell['action']})")
            for index, value in enumerate(values, start=1):
                sensitivity_rows.append({"cell_id": cell["cell_id"], "action": cell["action"],
                                         "metric": "jacobian_singular_value", "index": index,
                                         "value": float(value), "normalized_value": float(value / values[0]),
                                         "candidate_role": R1_CANDIDATE_ROLE})
        else:
            sensitivity_rows.append({"cell_id": cell["cell_id"], "action": cell["action"],
                                     "metric": "jacobian_status", "index": None,
                                     "value": jac.get("status"), "normalized_value": None,
                                     "candidate_role": R1_CANDIDATE_ROLE})
        for profile in cell["result"].get("local_identifiability", {}).get("parameter_profiles", []):
            for sample in profile["samples"]:
                profile_rows.append({
                    "cell_id": cell["cell_id"], "action": cell["action"],
                    "parameter_index": profile["parameter_index"],
                    "parameter_name": parameter_names[profile["parameter_index"]],
                    "offset_scaled": sample["offset_scaled"],
                    "theta_value": sample["theta_value"],
                    "objective_J": sample.get("objective_J"),
                    "status": sample["status"],
                    "candidate_role": R1_CANDIDATE_ROLE,
                })
    ax.set_yscale("log")
    ax.set_xlabel("Singular-value index")
    ax.set_ylabel("Singular value / largest singular value")
    ax.set_title("Local residual Jacobian spectrum")
    ax.grid(alpha=0.22, which="both")
    ax.legend(frameon=False, fontsize=8)

    profile_matrix = np.full((11, 3), np.nan, dtype=float)
    for column, cell in enumerate(cells):
        profiles = cell["result"].get("local_identifiability", {}).get("parameter_profiles", [])
        for profile in profiles:
            center = next((item.get("objective_J") for item in profile["samples"] if item["offset_scaled"] == 0), None)
            side = [
                float(item["objective_J"]) - float(center)
                for item in profile["samples"]
                if item["offset_scaled"] != 0 and item.get("objective_J") is not None and center is not None
            ]
            if side:
                profile_matrix[int(profile["parameter_index"]), column] = max(side)
                sensitivity_rows.append({
                    "cell_id": cell["cell_id"], "action": cell["action"],
                    "metric": "largest_signed_conditional_profile_delta_J", "index": int(profile["parameter_index"]),
                    "parameter_name": parameter_names[int(profile["parameter_index"])],
                    "value": float(profile_matrix[int(profile["parameter_index"]), column]),
                    "normalized_value": None, "candidate_role": R1_CANDIDATE_ROLE,
                })
    ax = axes[1]
    masked = np.ma.masked_invalid(profile_matrix)
    finite_profiles = profile_matrix[np.isfinite(profile_matrix)]
    if finite_profiles.size:
        scale = max(float(np.max(np.abs(finite_profiles))), 0.1)
        norm = TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale)
        image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap="coolwarm", norm=norm)
    else:
        image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap="coolwarm")
    ax.set_xticks(np.arange(len(cells)), [f"{cell['cell_id']} ({cell['action']})" for cell in cells])
    ax.set_yticks(np.arange(11), parameter_names, fontsize=7.5)
    ax.set_title("Conditional profile ΔJ\n(largest signed change at ±0.05/±0.10 scale)")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("ΔJ")

    ax = axes[2]
    pair_summaries = {}
    colors = {55: "#0072b2", 71: "#d55e00", 54: "#009e73"}
    for cell in cells:
        solutions = cell["result"].get("multi_start_optimizer", {}).get("solutions", [])
        if not solutions:
            continue
        selected = cell["result"].get("multi_start_optimizer", {}).get("selected_start_index")
        selected_solution, selected_theta = _selected_start_solution(cell["result"])
        if selected_solution.get("start_index") != selected:
            raise ValueError("selected solution identity changed after selection validation")
        bounds = np.asarray([[item["low"], item["high"]] for item in _read_json(ROOT / "configs/sbi_0p1c_prior.json")["prior"]["parameters"]])
        selected_scaled = (selected_theta - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        for solution in solutions:
            vector = np.asarray(solution["final_theta_11d"], dtype=float)
            scaled = (vector - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
            distance = float(np.linalg.norm(scaled - selected_scaled) / np.sqrt(11.0))
            objective = solution.get("final_objective_J")
            if objective is None:
                continue
            marker = "*" if solution.get("start_index") == selected else "o"
            ax.scatter(distance, float(objective), s=80 if marker == "*" else 42,
                       marker=marker, color=colors[int(cell["cell_id"])],
                       edgecolor="black" if marker == "*" else "none", zorder=3)
            if marker == "*":
                offsets = {55: (6, 7), 71: (6, -10), 54: (-19, 8)}
                annotation_offset = offsets[int(cell["cell_id"])]
            else:
                annotation_offset = (3, 3)
            ax.annotate(str(solution.get("start_index")), (distance, float(objective)), xytext=annotation_offset,
                        textcoords="offset points", fontsize=7)
            sensitivity_rows.append({
                "cell_id": cell["cell_id"], "action": cell["action"],
                "metric": "multi_start_solution", "index": int(solution.get("start_index")),
                "objective_J": float(objective), "rms_scaled_prior_distance_from_best": distance,
                "selected_solution": solution.get("start_index") == selected,
                "candidate_role": R1_CANDIDATE_ROLE,
            })
        evaluations = cell["evaluation_ledger"]["evaluations"]
        all_pairs = []
        for left_index in range(len(solutions)):
            for right_index in range(left_index + 1, len(solutions)):
                left, right = solutions[left_index], solutions[right_index]
                left_theta = np.asarray(left["final_theta_11d"], dtype=float)
                right_theta = np.asarray(right["final_theta_11d"], dtype=float)
                distance = float(np.linalg.norm((left_theta - right_theta) / (bounds[:, 1] - bounds[:, 0])) / np.sqrt(11.0))
                left_eval = evaluations[int(left["final_evaluation_id"])]
                right_eval = evaluations[int(right["final_evaluation_id"])]
                left_good = bool(left_eval.get("abs_capacity_error_mAh", np.inf) < 5.0
                                  and left_eval.get("common_qv_rmse_mV", np.inf) < 10.0)
                right_good = bool(right_eval.get("abs_capacity_error_mAh", np.inf) < 5.0
                                   and right_eval.get("common_qv_rmse_mV", np.inf) < 10.0)
                pair = {
                    "start_candidate_ids": [int(left["start_candidate_id"]), int(right["start_candidate_id"])],
                    "rms_scaled_prior_distance": distance,
                    "objective_J": [float(left["final_objective_J"]), float(right["final_objective_J"])],
                    "absolute_objective_difference": abs(float(left["final_objective_J"]) - float(right["final_objective_J"])),
                    "capacity_error_mAh": [left_eval.get("capacity_error_mAh"), right_eval.get("capacity_error_mAh")],
                    "common_qv_rmse_mV": [left_eval.get("common_qv_rmse_mV"), right_eval.get("common_qv_rmse_mV")],
                    "parameter_separated_at_0p10_prior_rms": distance >= 0.10,
                    "both_meet_abs_capacity_lt_5mAh_and_qv_rmse_lt_10mV": left_good and right_good,
                    "candidate_role": R1_CANDIDATE_ROLE,
                }
                all_pairs.append(pair)
                sensitivity_rows.append({
                    "cell_id": cell["cell_id"], "action": cell["action"],
                    "metric": "multi_start_pair", "index": len(all_pairs) - 1,
                    "start_candidate_ids": pair["start_candidate_ids"],
                    "rms_scaled_prior_distance": distance,
                    "objective_J_left": pair["objective_J"][0],
                    "objective_J_right": pair["objective_J"][1],
                    "capacity_error_mAh_left": pair["capacity_error_mAh"][0],
                    "capacity_error_mAh_right": pair["capacity_error_mAh"][1],
                    "common_qv_rmse_mV_left": pair["common_qv_rmse_mV"][0],
                    "common_qv_rmse_mV_right": pair["common_qv_rmse_mV"][1],
                    "both_meet_fit_thresholds": left_good and right_good,
                    "candidate_role": R1_CANDIDATE_ROLE,
                })
        pair_summaries[str(cell["cell_id"])] = {
            "all_local_solution_pairs": all_pairs,
            "well_fitting_parameter_separated_pairs": [
                pair for pair in all_pairs
                if pair["parameter_separated_at_0p10_prior_rms"]
                and pair["both_meet_abs_capacity_lt_5mAh_and_qv_rmse_lt_10mV"]
            ],
        }
    ax.axvline(0.10, color="#555555", lw=0.9, ls="--")
    ax.axhline(2.0, color="#777777", lw=0.9, ls=":")
    ax.set_xlabel("RMS distance from best solution [prior scale]")
    ax.set_ylabel("Local solution objective J")
    ax.set_title("Multi-start parameter separation\nlabels: Round 0 start candidate")
    ax.grid(alpha=0.22)
    fig.suptitle("Figure 5b | Local sensitivity, profiles and multi-start solutions", fontsize=14, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = _save_figure_pair(fig, out, "fig5b_sensitivity_and_multisolution")
    plt.close(fig)
    return paths[0], paths[1], {"multi_start_solution_pairs": pair_summaries}, profile_rows + sensitivity_rows


def _render_report(cells: list[dict[str, Any]], figure_paths: list[Path], output_dir: Path,
                   association: dict[str, Any], multisolution: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    per_cell = {}
    lines = [
        "# Issue #38 Round 1 · Track B 11D identification",
        "",
        "Three Dev51 RPT100 observations (55/M, 71/D, 54/H) were identified with a joint capacity and common-coverage Q–V objective. The three starts came from dispersed points on the 64-draw pure-synthetic capacity/Q–V Pareto front; for cell 54, which had only two exact nondominated points, the third was the most dispersed near-front point with J no greater than eight times the best draw's J. The bounded coordinate pattern search worked in scaled prior coordinates and rejected any point outside the joint prior before the DFN call.",
        "",
        "The registered objective was `J(theta)=(delta_Q_mAh/5.0)^2+(RMSE_V_common_mV/10.0)^2`. Capacity error is the full endpoint difference; voltage RMSE uses measured points in the common measured/simulated capacity range in absolute Ah, with no tail extrapolation. The 5 mAh and 10 mV scales enter as squared residual normalizers. Uncovered measured capacity and excess simulated capacity are reported separately.",
        "",
        "Every local-search, stoichiometry-bracket, Jacobian and profile forward call first checked all 11 coordinates against the registered box, joint geometry restrictions, and 2.5–4.2 V initial OCV domain. Rejected points were retained in the evaluation ledger without clipping or solving.",
        "",
        "The empirical initial capacity brackets came from all 64 converged Round 0 draws. A second two-endpoint stoichiometry probe held the other nine coordinates fixed and rechecked geometry and OCV before each solve; its measured bracket status is reported below.",
        "",
        "| Cell | Before #36 ΔQ (mAh) | Before RMSE (mV) | After independent replay ΔQ (mAh) | After common Q–V RMSE (mV) | Uncovered / excess tail (mAh) | M1 `<5 mAh` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for cell in cells:
        result = cell["result"]
        before = result.get("round0_before", {})
        after = result.get("independent_replay", {})
        if after.get("status") == "completed":
            error = float(after["signed_capacity_error_mAh"])
            rmse = float(after["qv_rmse_mV_common"])
            tail = float(after["uncovered_measured_tail_ah"] * 1000.0 if error < 0 else after["excess_simulated_tail_ah"] * 1000.0)
            after_error = f"{error:+.3f}"
            after_rmse = f"{rmse:.2f}"
            tail_str = f"{tail:.3f}"
            passed = bool(after["m1_passed"])
        else:
            after_error, after_rmse, tail_str, passed = "NA", "NA", "NA", False
        lines.append(
            f"| {cell['cell_id']} ({cell['action']}) | {before.get('capacity_error_mAh', float('nan')):+.3f} | "
            f"{before.get('common_qv_rmse_mV', float('nan')):.2f} | {after_error} | {after_rmse} | {tail_str} | {passed} |"
        )
        bracket = result.get("stoichiometry_bracket", {}).get("fixed_other_coordinate_forward_bracket", {})
        jac = result.get("local_identifiability", {}).get("jacobian", {})
        pair_summary = multisolution.get("multi_start_solution_pairs", {}).get(str(cell["cell_id"]), {})
        per_cell[str(cell["cell_id"])] = {
            "action": cell["action"],
            "before_capacity_error_mAh": before.get("capacity_error_mAh"),
            "before_common_qv_rmse_mV": before.get("common_qv_rmse_mV"),
            "after_independent_replay": after,
            "m1_passed": bool(result.get("m1_passed", False)),
            "fixed_other_coordinate_stoichiometry_bracketed": bracket.get("capacity_bracketed_after_cpucompute_forward_solves"),
            "jacobian_singular_values": jac.get("singular_values"),
            "well_fitting_parameter_separated_solutions": result.get("local_identifiability", {}).get("well_fitting_parameter_separated_solutions", []),
            "multi_start_solution_pairs": pair_summary.get("all_local_solution_pairs", []),
            "optimizer_evaluation_counts": result.get("multi_start_optimizer", {}).get("evaluation_count"),
        }
    pair_lines = []
    for cell in cells:
        pair_summary = multisolution.get("multi_start_solution_pairs", {}).get(str(cell["cell_id"]), {})
        for pair in pair_summary.get("all_local_solution_pairs", []):
            q_error = pair["capacity_error_mAh"]
            rmse = pair["common_qv_rmse_mV"]
            pair_lines.append(
                f"- Cell {cell['cell_id']} starts {pair['start_candidate_ids'][0]} vs {pair['start_candidate_ids'][1]}: "
                f"prior-scaled RMS distance {pair['rms_scaled_prior_distance']:.3f}, "
                f"J {pair['objective_J'][0]:.2f}/{pair['objective_J'][1]:.2f}, "
                f"capacity errors {q_error[0]:+.2f}/{q_error[1]:+.2f} mAh, "
                f"common Q–V RMSE {rmse[0]:.2f}/{rmse[1]:.2f} mV. "
                f"Joint `<5 mAh` and `<10 mV` fit criterion: {pair['both_meet_abs_capacity_lt_5mAh_and_qv_rmse_lt_10mV']}."
            )
    if not pair_lines:
        pair_lines.append("- No finite multi-start pair was available for comparison.")
    lines.extend([
        "",
        "## Sensitivity and identifiability",
        "",
        f"The exploratory 64-draw prior analysis contains {association['n_converged']} converged pure-synthetic draws. It reports rank associations with capacity and the first three voltage-shape PCA scores; it is descriptive only and does not establish global sensitivity.",
        "",
        "The local Jacobian spectrum and one-factor conditional profiles describe sensitivity near the selected observation-conditioned solution. Pairwise distances and residuals below compare every finite local endpoint. A pair is called well-fitting only when both solutions meet `<5 mAh`, `<10 mV` and differ by at least 0.10 RMS prior scale.",
        "",
        *pair_lines,
        "",
        "## Scope and limitations",
        "",
        "The RPT100 curve used for identification was also used for replay scoring, so agreement is numerical consistency rather than an out-of-sample prediction. Future unseen cycles are needed to assess predictive performance. The identified parameters use the isothermal 298.15 K model and require re-verification before transfer to a non-isothermal model. Parameter truth remains unavailable; no verdict or release-ready status is emitted.",
        "",
        "## Figure files",
        "",
    ])
    lines.extend(f"- `{path.relative_to(output_dir).as_posix()}` (SHA-256 `{sha256_file(path)}`)" for path in figure_paths)
    lines.append("")
    summary = {
        "schema_version": 1,
        "experiment": "Issue #38 Round 1 Track B 11D local identification",
        "candidate_roles": [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE],
        "per_cell": per_cell,
        "sensitivity_summary": {
            "exploratory_draw_count": association["n_converged"],
            "exploratory_scope": "rank associations with pure-synthetic capacity and Q-V shape PCs; not global sensitivity",
            "multi_start_solution_pairs": multisolution.get("multi_start_solution_pairs", {}),
        },
        "limitations": [
            "same RPT100 used for fit and numerical replay; no out-of-sample prediction",
            "isothermal 298.15 K parameters require re-verification for non-isothermal transfer",
            "parameter truth unavailable; no scientific verdict or release-ready claim",
        ],
        "quality_flags": {
            "heldout_cells_excluded_verified": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
        },
    }
    return "\n".join(lines), summary


def generate_figures(results_dir: str | Path) -> dict[str, Any]:
    root = Path(results_dir).expanduser().resolve(strict=True)
    data_dir, figures_dir = root / "data", root / "figures"
    manifest = _read_json(data_dir / "prepared_manifest.json")
    if not figures_dir.is_dir():
        raise FileNotFoundError(figures_dir)
    cells = [_load_verified_cell(root, cell_id) for cell_id in CELLS]
    if any(cell["result"].get("candidate_role") != R1_CANDIDATE_ROLE for cell in cells):
        raise ValueError("each cell artifact must distinguish observation-conditioned candidates")
    curves_all = []
    rows_all = []
    for cell in cells:
        rows, curves = _curve_rows(cell)
        rows_all.extend(rows)
        curves_all.append(curves)
    qv_csv = figures_dir / "fig5a_qv_curves.csv"
    _write_csv(qv_csv, ["cell_id", "action", "curve", "candidate_role", "point_index", "capacity_ah",
                        "voltage_v", "residual_to_measured_mV", "phase"], rows_all)
    qv_json = figures_dir / "fig5a_qv_curves.json"
    _write_json(qv_json, {
        "schema_version": 1,
        "candidate_roles": [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE],
        "data_source": "Hash-verified saved Round 0 and Round 1 trace artifacts plus saved allowlisted measured RPT100 curves",
        "curves_csv_sha256": sha256_file(qv_csv),
        "curve_count": len(rows_all),
        "cells": [cell["cell_id"] for cell in cells],
    })
    fig5a_paths = list(_fig5a(cells, curves_all, figures_dir))
    fig5b_png, fig5b_svg, multisolution, sensitivity_rows = _fig5b(cells, figures_dir)
    fig5b_paths = [fig5b_png, fig5b_svg]
    sensitivity_csv = figures_dir / "fig5b_sensitivity_and_multisolution.csv"
    _write_csv(sensitivity_csv, sorted({key for row in sensitivity_rows for key in row}), sensitivity_rows)
    sensitivity_json = figures_dir / "fig5b_sensitivity_and_multisolution.json"
    _write_json(sensitivity_json, {
        "schema_version": 1,
        "candidate_role": R1_CANDIDATE_ROLE,
        "data_source": "Hash-verified local Jacobian, conditional profile, and multi-start result JSON artifacts",
        "cells": {
            str(cell["cell_id"]): {
                "jacobian": cell["result"].get("local_identifiability", {}).get("jacobian", {}),
                "parameter_profiles": cell["result"].get("local_identifiability", {}).get("parameter_profiles", []),
                "solutions": cell["result"].get("multi_start_optimizer", {}).get("solutions", []),
                "well_fitting_parameter_separated_solutions": cell["result"].get("local_identifiability", {}).get("well_fitting_parameter_separated_solutions", []),
                "all_local_solution_pairs": multisolution.get("multi_start_solution_pairs", {}).get(str(cell["cell_id"]), {}).get("all_local_solution_pairs", []),
            }
            for cell in cells
        },
    })
    association_path = data_dir / "exploratory_64_draw_associations.json"
    association = _read_json(association_path)
    report, summary = _render_report(cells, fig5a_paths + fig5b_paths, root, association, multisolution)
    summary_path = data_dir / "round1_summary.json"
    _write_json(summary_path, summary)
    report_path = root / "report.md"
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite report: {report_path}")
    report_path.write_text(report, encoding="utf-8")
    figure_files = [*fig5a_paths, *fig5b_paths, qv_csv, qv_json, sensitivity_csv, sensitivity_json, summary_path, report_path]
    manifest_path = figures_dir / "figure_manifest.json"
    _write_json(manifest_path, {
        "schema_version": 1,
        "experiment": "Issue #38 Round 1 Track B Figure 5",
        "candidate_roles": [R0_CANDIDATE_ROLE, R1_CANDIDATE_ROLE, MEASURED_ROLE],
        "prepared_manifest_sha256": sha256_file(data_dir / "prepared_manifest.json"),
        "cell_result_sha256": {str(cell["cell_id"]): sha256_file(data_dir / f"cell_{cell['cell_id']}_result.json") for cell in cells},
        "figure_data_sha256": {path.relative_to(root).as_posix(): sha256_file(path) for path in figure_files},
        "outputs": [path.relative_to(root).as_posix() for path in figure_files],
        "quality_flags": summary["quality_flags"],
        "multi_solution_summary": multisolution,
    })
    return {
        "figures_generated": [path.relative_to(root).as_posix() for path in fig5a_paths + fig5b_paths],
        "figure_data": [path.relative_to(root).as_posix() for path in [qv_csv, qv_json, sensitivity_csv, sensitivity_json, summary_path]],
        "report": report_path.relative_to(root).as_posix(),
        "figure_manifest": manifest_path.relative_to(root).as_posix(),
        "per_cell_results": summary["per_cell"],
        "sensitivity_summary": summary["sensitivity_summary"],
        "quality_flags": summary["quality_flags"],
        "sha256_verified_prepared_manifest": sha256_file(data_dir / "prepared_manifest.json"),
    }


def generate_revised_fig5(results_dir: str | Path, figure_output_dir: str | Path) -> dict[str, Any]:
    """Render only the corrected Figure 5 panels from existing Round 1 artifacts."""
    root = Path(results_dir).expanduser().resolve(strict=True)
    output = Path(figure_output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite revised Figure 5 output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cells = [_load_verified_cell(root, cell_id) for cell_id in CELLS]
    if any(cell["result"].get("candidate_role") != R1_CANDIDATE_ROLE for cell in cells):
        raise ValueError("each cell artifact must distinguish observation-conditioned candidates")
    curves_all = []
    for cell in cells:
        _rows, curves = _curve_rows(cell)
        curves_all.append(curves)
    fig5a_paths = _fig5a(cells, curves_all, output)
    fig5b_png, fig5b_svg, _multisolution, _sensitivity_rows = _fig5b(cells, output)
    paths = [*fig5a_paths, fig5b_png, fig5b_svg]
    return {
        "source_results_dir": root.as_posix(),
        "output_dir": output.as_posix(),
        "figures_generated": [
            {"path": path.as_posix(), "sha256": sha256_file(path), "format": path.suffix[1:]}
            for path in paths
        ],
        "png_dpi": 300,
        "recomputed_round1_cells": False,
        "selected_start_identity_checked": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--figure-output-dir", type=Path)
    args = parser.parse_args(argv)
    result = (
        generate_revised_fig5(args.results_dir, args.figure_output_dir)
        if args.figure_output_dir is not None
        else generate_figures(args.results_dir)
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
