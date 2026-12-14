#!/usr/bin/env python3
"""Cell-8 telemetry and conservative anode-overhang smoke for Round 5."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


TAU_HOURS = (5.0, 10.0, 20.0, 40.0, 80.0)
GAP_MAH = 25.47
GAP_MOL = 9.50e-4
FARADAY_C_PER_MOL = 96485.33212331001


def _read_inputs(args: argparse.Namespace) -> tuple[dict, Path]:
    from cccv_simulation.round5_cell8_controls import load_cell8_pre_rpt400_context

    context = load_cell8_pre_rpt400_context(
        repo_root=ROOT,
        data_root=args.data_root,
        results_root=args.results_root,
    )
    return context, Path(context["pre_path"])


def _telemetry_for_solution(
    solution,
    *,
    c_n_max_mol_m3: float,
    reference_volume_m3: float,
    protocol_step_count: int,
) -> dict:
    from cccv_simulation.anode_overhang import (
        AnodeOverhangParameters,
        AnodeOverhangState,
        extract_native_negative_stoichiometry,
        integrate_overhang_trajectory,
    )

    native = extract_native_negative_stoichiometry(
        solution, c_n_max_mol_m3=c_n_max_mol_m3
    )
    times = native["times_s"]
    theta = native["theta_n"]
    parameters_by_tau = {}
    trajectories = None
    for tau_h in TAU_HOURS:
        parameters = AnodeOverhangParameters(
            capacity_fraction=0.05,
            tau_s=tau_h * 3600.0,
            reference_active_volume_m3=reference_volume_m3,
            c_n_max_mol_m3=c_n_max_mol_m3,
        )
        final_state, diagnostics = integrate_overhang_trajectory(
            times,
            theta,
            parameters=parameters,
            initial_state=AnodeOverhangState(0.0, 0.0),
        )
        parameters_by_tau[f"{tau_h:g}"] = {
            "theta_eff": diagnostics["theta_eff"],
            "theta_overhang_if_started_at_zero": final_state.stoichiometry,
        }
        if trajectories is None:
            trajectories = diagnostics["segments"]
    points = [
        {"time_s": float(t), "theta_n": float(v)}
        for t, v in zip(times, theta, strict=True)
    ]
    return {
        "duration_s": float(times[-1] - times[0]),
        "T_s": float(times[-1] - times[0]),
        "step_count": int(protocol_step_count),
        "trajectory_interval_count": int(times.size - 1),
        "theta_n_start": float(theta[0]),
        "theta_n_end": float(theta[-1]),
        "theta_n_mean": float(
            sum(
                (times[i + 1] - times[i]) * (theta[i] + theta[i + 1]) * 0.5
                for i in range(times.size - 1)
            ) / (times[-1] - times[0])
        ),
        "theta_eff_by_tau_h": parameters_by_tau,
        "max_abs_unweighted_vs_pybamm_theta_residual": native[
            "max_abs_stoichiometry_consistency_residual"
        ],
        "max_abs_eps_weighted_vs_unweighted_diff": native[
            "max_abs_eps_weighted_vs_unweighted_diff"
        ],
        "accessible_negative_active_solid_volume_start_m3": float(
            native["accessible_negative_active_solid_volume_m3"][0]
            if np.ndim(native["accessible_negative_active_solid_volume_m3"])
            else native["accessible_negative_active_solid_volume_m3"]
        ),
        "trajectory_points": points,
        "piecewise_linear_segments": trajectories,
    }


def _adapt_pre_rpt_provenance(provenance: dict) -> dict:
    """Expose the known D400 cutoff as the preceding cycle to forward APIs."""
    result = dict(provenance)
    result.update(
        completed_event="m_cycle_complete",
        state_kind="pybamm_solution",
        completed_cycle=400,
        protocol_code="D",
        upstream_protocol_mode="counterfactual_cccv",
        is_counterfactual=True,
    )
    return result


def _run_cycle_telemetry(context: dict, protocol_code: str) -> tuple[dict, float]:
    from cccv_simulation.anode_overhang import extract_native_negative_stoichiometry
    from cccv_simulation.rpt_protocol import cycle_step_list
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    engine = context["base_engine"].fork_counterfactual(protocol_code=protocol_code)
    checkpoint = context["pre_ckpt"]
    engine._state = checkpoint.native_solution
    engine.boundary = checkpoint.boundary
    engine._pending_handoff = checkpoint.pending_handoff
    engine.mechanical_lam_increment_mol = float(checkpoint.mechanical_lam_increment_mol)
    engine._model_time_s = float(checkpoint.model_time_s)
    pre_prov = _adapt_pre_rpt_provenance(dict(checkpoint.provenance))
    pre_prov.update(
        cell_id=8,
        material_volume_porosity_candidate=True,
        positive_current_candidate=True,
    )
    engine._state_provenance = pre_prov
    engine._counterfactual_action_history = list(context["action_history"])
    forward_runner = engine._make_forward()
    completion_provenance = {
        **pre_prov,
        "cell_id": 8,
        "completed_cycle": 401,
        "completed_event": "m_cycle_complete",
        "protocol_code": protocol_code,
        "state_kind": "pybamm_solution",
        "is_counterfactual": True,
        "full_rpt_protocol_complete": False,
        "source": "r5_overhang_diagnostic_cycle_telemetry",
        "history_code": engine.protocol_history,
    }
    coupled = _run_coupled_boundary_cycle(
        forward_runner,
        cycle_number=401,
        forward_call=lambda: forward_runner._run(
            key=f"r5_overhang_telemetry_{protocol_code.lower()}",
            phase="ageing_cycle",
            cycle_number=401,
            protocol_code=protocol_code,
            specs=cycle_step_list(protocol_code),
            starting_solution=checkpoint.native_solution,
            starting_state_provenance=pre_prov,
            completion_provenance=completion_provenance,
        ),
        boundary=checkpoint.boundary,
        mechanical_lam_increment_mol=float(checkpoint.mechanical_lam_increment_mol),
        ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
    )
    if coupled.get("accepted_for_continuation") is not True:
        raise RuntimeError(f"{protocol_code} telemetry arm was not accepted: {coupled.get('status')}")
    forward_result = coupled["forward"]
    solution = forward_result["continuation_solution"].cycles[-1]
    cmax = float(
        forward_runner.parameter_values[
            "Maximum concentration in negative electrode [mol.m-3]"
        ]
    )
    reference_volume = float(
        extract_native_negative_stoichiometry(
            engine.state,
            c_n_max_mol_m3=cmax,
        )["accessible_negative_active_solid_volume_m3"][0]
    )
    result = _telemetry_for_solution(
        solution,
        c_n_max_mol_m3=cmax,
        reference_volume_m3=reference_volume,
        protocol_step_count=int(forward_result["completed_event_count"]),
    )
    result.update(
        status="completed",
        cycle_number=401,
        cell_id=8,
        protocol_code=protocol_code,
        accepted_for_continuation=True,
        lithium_balance_residual_mol=float(coupled["whole_cell_lithium_balance_residual_mol"]),
        pore_volume_residual_m3=float(
            coupled["boundary_update"].diagnostics[
                "physical_pore_volume_conservation_residual_m3"
            ]
        ),
    )
    return result, cmax


def _rpt400_telemetry(context: dict, *, c_n_max_mol_m3: float) -> dict:
    from cccv_simulation.anode_overhang import (
        extract_native_negative_stoichiometry,
        merge_coincident_trajectory_points,
    )
    from cccv_simulation.rpt_protocol import run_nominal_rpt

    checkpoint = context["pre_ckpt"]
    engine = context["base_engine"]
    start_provenance = _adapt_pre_rpt_provenance(dict(checkpoint.provenance))
    batch_samples: list[dict] = []
    time_offset = 0.0
    stitched_times: list[float] = []
    stitched_theta: list[float] = []

    def accepted_batch(record: dict, forward: dict) -> None:
        nonlocal time_offset
        solution = forward["continuation_solution"].cycles[-1]
        native = extract_native_negative_stoichiometry(
            solution,
            c_n_max_mol_m3=c_n_max_mol_m3,
        )
        times = native["times_s"]
        theta = native["theta_n"]
        local_duration = float(times[-1] - times[0])
        global_times = time_offset + (times - times[0])
        if stitched_times:
            if abs(float(theta[0]) - stitched_theta[-1]) > 2e-7:
                raise ValueError("RPT batch boundary theta is discontinuous")
        stitched_times.extend(float(v) for v in global_times)
        stitched_theta.extend(float(v) for v in theta)
        merged_times, merged_theta = merge_coincident_trajectory_points(
            stitched_times,
            stitched_theta,
            time_atol_s=1e-9,
            theta_atol=2e-7,
        )
        stitched_times[:] = merged_times.tolist()
        stitched_theta[:] = merged_theta.tolist()
        batch = record["batch"]
        batch_samples.append({
            "batch_index": int(batch["batch_index"]),
            "mode_c_rate": float(batch["mode_c_rate"]),
            "kind": str(batch["kind"]),
            "time_start_s": time_offset,
            "time_end_s": time_offset + local_duration,
            "step_count": int(forward["completed_event_count"]),
            "theta_n_start": float(theta[0]),
            "theta_n_end": float(theta[-1]),
            "theta_n_sample_count": int(theta.size),
            "max_abs_unweighted_vs_pybamm_theta_residual": float(
                native["max_abs_stoichiometry_consistency_residual"]
            ),
            "max_abs_eps_weighted_vs_unweighted_diff": float(
                native["max_abs_eps_weighted_vs_unweighted_diff"]
            ),
        })
        time_offset += local_duration

    rpt = run_nominal_rpt(
        rpt_cycle=400,
        reference=context["reference"],
        starting_solution=checkpoint.native_solution,
        starting_state_provenance=start_provenance,
        boundary=checkpoint.boundary,
        handoff=checkpoint.pending_handoff,
        mechanical_lam_increment_mol=checkpoint.mechanical_lam_increment_mol,
        full_parameter_values=engine.parameter_values,
        log10_7d_parameters=engine.log10_7d_parameters,
        solver_factory=engine.solver_factory,
        max_step_duration=engine.max_step_duration,
        var_pts=engine.var_pts,
        amount_tolerance_mol=engine.amount_tolerance_mol,
        volume_tolerance_m3=engine.volume_tolerance_m3,
        ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        negative_jtot_atol_a_m2=1e-10,
        incoming_protocol_mode="counterfactual_cccv",
        counterfactual_action_history=context["action_history"],
        on_accepted_batch=accepted_batch,
        equation_diagnostic=engine.equation_diagnostic,
    )
    if (
        rpt.get("status") != "completed"
        or rpt.get("full_rpt_protocol_complete") is not True
        or rpt.get("accepted_batch_count") != 38
        or rpt.get("completed_step_count") != 144
        or len(batch_samples) != 38
    ):
        failed_batches = []
        for batch_record in rpt.get("batches") or ():
            forward_record = batch_record.get("forward") or {}
            if (
                batch_record.get("accepted_for_continuation") is not True
                or forward_record.get("status") != "completed"
            ):
                failed_batches.append({
                    "batch_index": (batch_record.get("batch") or {}).get("batch_index"),
                    "status": batch_record.get("status"),
                    "forward_status": forward_record.get("status"),
                    "failure_message": forward_record.get(
                        "failure_message", batch_record.get("failure_message")
                    ),
                    "failure_traceback": forward_record.get(
                        "failure_traceback", batch_record.get("failure_traceback")
                    ),
                    "failure_step_diagnostic": forward_record.get(
                        "failure_step_diagnostic",
                        batch_record.get("failure_step_diagnostic"),
                    ),
                    "solver_error_event": forward_record.get(
                        "solver_error_event", batch_record.get("solver_error_event")
                    ),
                })
        failure_details = {
            "status": rpt.get("status"),
            "accepted_batch_count": rpt.get("accepted_batch_count"),
            "completed_step_count": rpt.get("completed_step_count"),
            "failure_message": rpt.get("failure_message"),
            "failure_traceback": rpt.get("failure_traceback"),
            "failure_step_diagnostic": rpt.get("failure_step_diagnostic"),
            "solver_error_event": rpt.get("solver_error_event"),
            "failed_batches": failed_batches,
        }
        raise RuntimeError(
            "RPT400 telemetry failed; full solver diagnostics follow:\n"
            + json.dumps(failure_details, ensure_ascii=False, indent=2, default=str)
        )
    reference_volume = float(
        extract_native_negative_stoichiometry(
            checkpoint.native_solution,
            c_n_max_mol_m3=c_n_max_mol_m3,
        )["accessible_negative_active_solid_volume_m3"][0]
    )
    summary = _telemetry_for_solution_arrays(
        np.asarray(stitched_times, dtype=np.float64),
        np.asarray(stitched_theta, dtype=np.float64),
        c_n_max_mol_m3=c_n_max_mol_m3,
        reference_volume_m3=reference_volume,
    )
    summary.update(
        status="completed",
        rpt_cycle=400,
        accepted_batch_count=38,
        completed_step_count=144,
        batch_telemetry=batch_samples,
        full_rpt_protocol_complete=True,
        lithium_balance_residual_mol_max_abs=max(
            abs(float(batch.get("whole_cell_lithium_balance_residual_mol", 0.0)))
            for batch in rpt["batches"]
        ),
        pore_volume_residual_m3_max_abs=max(
            abs(float(
                batch["boundary_update"]["diagnostics"][
                    "physical_pore_volume_conservation_residual_m3"
                ]
            ))
            for batch in rpt["batches"]
        ),
        max_abs_unweighted_vs_pybamm_theta_residual=max(
            item["max_abs_unweighted_vs_pybamm_theta_residual"]
            for item in batch_samples
        ),
        max_abs_eps_weighted_vs_unweighted_diff=max(
            item["max_abs_eps_weighted_vs_unweighted_diff"]
            for item in batch_samples
        ),
    )
    return summary


def _telemetry_for_solution_arrays(
    times: np.ndarray,
    theta: np.ndarray,
    *,
    c_n_max_mol_m3: float,
    reference_volume_m3: float,
) -> dict:
    from cccv_simulation.anode_overhang import (
        AnodeOverhangParameters,
        AnodeOverhangState,
        integrate_overhang_trajectory,
    )

    effective = {}
    segments = None
    for tau_h in TAU_HOURS:
        params = AnodeOverhangParameters(
            capacity_fraction=0.05,
            tau_s=tau_h * 3600.0,
            reference_active_volume_m3=reference_volume_m3,
            c_n_max_mol_m3=c_n_max_mol_m3,
        )
        _state, result = integrate_overhang_trajectory(
            times,
            theta,
            parameters=params,
            initial_state=AnodeOverhangState(0.0, 0.0),
        )
        effective[f"{tau_h:g}"] = {"theta_eff": result["theta_eff"]}
        if segments is None:
            segments = result["segments"]
    duration = float(times[-1] - times[0])
    mean = float(
        sum(
            (times[i + 1] - times[i]) * (theta[i] + theta[i + 1]) * 0.5
            for i in range(times.size - 1)
        ) / duration
    )
    return {
        "duration_s": duration,
        "T_s": duration,
        "step_count": 144,
        "trajectory_interval_count": int(times.size - 1),
        "theta_n_start": float(theta[0]),
        "theta_n_end": float(theta[-1]),
        "theta_n_mean": mean,
        "theta_eff_by_tau_h": effective,
        "trajectory_points": [
            {"time_s": float(t), "theta_n": float(v)}
            for t, v in zip(times, theta, strict=True)
        ],
        "piecewise_linear_segments": segments,
    }


def _derive_overhang_pair(
    *,
    rpt: dict,
    cycle_telemetry: dict,
    d_mean: float,
    c_n_max_mol_m3: float,
    reference_volume_m3: float,
    d_cycle_duration_s: float,
) -> dict:
    from cccv_simulation.anode_overhang import (
        AnodeOverhangParameters,
        AnodeOverhangState,
        _linear_input_update,
        integrate_overhang_trajectory,
    )

    tau_low_s, tau_high_s = 4.0 * d_cycle_duration_s, 7.0 * d_cycle_duration_s
    tau_mid_s = 5.5 * d_cycle_duration_s
    start_state_theta = d_mean
    observations_mAh = {
        "M_to_M": 21.99,
        "D_to_D": 24.43,
        "H_to_H": 38.87,
        "cell8_60492_gap": GAP_MAH,
    }
    cycle_means = {
        action: float(cycle_telemetry[action]["theta_n_mean"])
        for action in ("M", "D", "H")
    }
    scale_mAh_per_fraction_theta = (
        c_n_max_mol_m3 * reference_volume_m3 * FARADAY_C_PER_MOL / 3.6
    )
    rpt_times = np.asarray(
        [point["time_s"] for point in rpt["trajectory_points"]], dtype=np.float64
    )
    rpt_theta = np.asarray(
        [point["theta_n"] for point in rpt["trajectory_points"]], dtype=np.float64
    )

    def exact_rpt_response(tau_s: float) -> tuple[float, float]:
        theta_from_zero = 0.0
        for index in range(rpt_times.size - 1):
            theta_from_zero = _linear_input_update(
                theta_from_zero,
                float(rpt_theta[index]),
                float(rpt_theta[index + 1]),
                float(rpt_times[index + 1] - rpt_times[index]),
                tau_s,
            )
        duration = float(rpt_times[-1] - rpt_times[0])
        one_minus_decay = -math.expm1(-duration / tau_s)
        theta_eff = theta_from_zero / one_minus_decay
        theta_final = (
            math.exp(-duration / tau_s) * start_state_theta
            + one_minus_decay * theta_eff
        )
        return theta_eff, theta_final

    def fit_at_tau(tau_s: float) -> dict[str, Any]:
        theta_eff, theta_final = exact_rpt_response(tau_s)
        drive = {
            "M_to_M": cycle_means["M"] - theta_eff,
            "D_to_D": cycle_means["D"] - theta_eff,
            "H_to_H": cycle_means["H"] - theta_eff,
            "cell8_60492_gap": cycle_means["D"] - theta_final,
        }
        if any(value <= 0.0 for value in drive.values()):
            return {
                "tau_s": tau_s,
                "theta_eff_rpt": theta_eff,
                "drive": drive,
                "f_ov_required": None,
                "predicted_j_mAh": None,
                "sum_squared_error_mAh2": math.inf,
            }
        drive_values = np.asarray([drive[key] for key in observations_mAh], dtype=np.float64)
        observed_values = np.asarray(
            [observations_mAh[key] for key in observations_mAh], dtype=np.float64
        )
        scale = scale_mAh_per_fraction_theta
        denominator = scale * float(np.dot(drive_values, drive_values))
        f_raw = float(np.dot(drive_values, observed_values) / denominator)
        predicted = {
            key: scale * f_raw * drive[key]
            for key in observations_mAh
        }
        squared_error = sum(
            (predicted[key] - observations_mAh[key]) ** 2
            for key in observations_mAh
        )
        return {
            "tau_s": tau_s,
            "theta_eff_rpt": theta_eff,
            "drive": drive,
            "f_ov_required": f_raw,
            "predicted_j_mAh": predicted,
            "sum_squared_error_mAh2": squared_error,
            "theta_final_rpt": theta_final,
        }

    search_s = np.linspace(tau_low_s, tau_high_s, 201)
    search_results = [fit_at_tau(float(tau_s)) for tau_s in search_s]
    valid_results = [
        item for item in search_results
        if item["f_ov_required"] is not None and math.isfinite(item["sum_squared_error_mAh2"])
    ]
    if not valid_results:
        raise ValueError("telemetry does not support a positive M/D/H/cell-8 overhang response")
    selected_fit = min(valid_results, key=lambda item: item["sum_squared_error_mAh2"])
    tau_selected_s = float(selected_fit["tau_s"])
    raw_f_selected = float(selected_fit["f_ov_required"])
    f_selected = min(0.15, max(0.02, raw_f_selected))
    params = AnodeOverhangParameters(
        capacity_fraction=f_selected,
        tau_s=tau_selected_s,
        reference_active_volume_m3=reference_volume_m3,
        c_n_max_mol_m3=c_n_max_mol_m3,
    )

    inferred = {
        "4_cycles": fit_at_tau(tau_low_s),
        "5_5_cycles": fit_at_tau(tau_mid_s),
        "7_cycles": fit_at_tau(tau_high_s),
        "best_fit_within_range": selected_fit,
    }
    selected_theta_eff, selected_theta_final = exact_rpt_response(tau_selected_s)
    pair_records = {}
    selected_predictions = {}
    for label, observed in observations_mAh.items():
        drive = selected_fit["drive"][label]
        predicted = scale_mAh_per_fraction_theta * f_selected * drive
        pair_records[label] = {
            "observed_j_mAh": observed,
            "predicted_j_mAh_at_selected_clamped_pair": predicted,
            "residual_mAh_at_selected_clamped_pair": predicted - observed,
            "theta_drive": drive,
        }
        selected_predictions[label] = predicted

    state_after, metrics = integrate_overhang_trajectory(
        rpt_times,
        rpt_theta,
        parameters=params,
        initial_state=AnodeOverhangState.from_stoichiometry(start_state_theta, params),
    )
    state_after = replace(
        state_after,
        cumulative_exchange_to_overhang_mol=state_after.lithium_mol,
    )
    predicted_mol = params.capacity_mol * (start_state_theta - state_after.stoichiometry)
    return {
        "gap_observed_mAh": GAP_MAH,
        "gap_lithium_mol": GAP_MOL,
        "gap_conversion": "registered 25.47 mAh gap = 9.50e-4 mol; positive J is interpreted as Li released from the overhang into the active anode",
        "fit_definition": "action medians use (F/3.6)*C_ov*(theta_n_mean(action)-theta_eff_RPT); cell-8 gap uses the exact D-mean to RPT-final reservoir release; least-squares fits f_ov and selects tau_ov by minimum residual inside the 4-7 D-cycle interval",
        "relaxation_definition": "tau_ov search interval is 4-7 D-cycle durations; the midpoint fit is retained as a comparison",
        "d_cycle_duration_s": d_cycle_duration_s,
        "tau_ov_inferred_range_h": [tau_low_s / 3600.0, tau_high_s / 3600.0],
        "tau_ov_selected_h": tau_selected_s / 3600.0,
        "tau_ov_midpoint_h": tau_mid_s / 3600.0,
        "theta_eff_rpt_at_selected_tau": selected_theta_eff,
        "theta_overhang_end_from_exact_update": selected_theta_final,
        "f_ov_required_unclamped": raw_f_selected,
        "f_ov_selected_clamped": f_selected,
        "f_ov_clamp_range": [0.02, 0.15],
        "dev51_median_j_obs_mAh_by_action": {
            "M_to_M": 21.99,
            "D_to_D": 24.43,
            "H_to_H": 38.87,
        },
        "dev51_median_j_obs_lithium_mol_by_action": {
            action: value * 3.6 / FARADAY_C_PER_MOL
            for action, value in (
                ("M_to_M", 21.99),
                ("D_to_D", 24.43),
                ("H_to_H", 38.87),
            )
        },
        "pair_fit_residual_sum_squares_mAh2_unclamped": selected_fit[
            "sum_squared_error_mAh2"
        ],
        "predicted_j_by_observation_mAh": pair_records,
        "implied_pairs_by_relaxation": {
            label: {
                "tau_h": value["tau_s"] / 3600.0,
                "f_ov_required": value["f_ov_required"],
                "sum_squared_error_mAh2": (
                    value["sum_squared_error_mAh2"]
                    if math.isfinite(value["sum_squared_error_mAh2"])
                    else None
                ),
                "theta_eff_rpt": value["theta_eff_rpt"],
            }
            for label, value in inferred.items()
        },
        "parameters": params.to_dict(),
        "rpt_pre_state": AnodeOverhangState.from_stoichiometry(
            start_state_theta, params
        ).to_dict(),
        "rpt_post_state": state_after.to_dict(),
        "predicted_rpt_release_mol": predicted_mol,
        "predicted_rpt_release_mAh": predicted_mol * FARADAY_C_PER_MOL / 3600.0 * 1000.0,
        "predicted_j_by_observation_clamped_mAh": selected_predictions,
        "release_relative_error": (predicted_mol - GAP_MOL) / GAP_MOL,
    }


def _install_post_rpt_start(engine, checkpoint, *, params, state, overhang_enabled: bool) -> dict:
    from cccv_simulation.anode_overhang import project_solution_for_overhang
    from cccv_simulation.wetted_domain_forward import (
        WettedDomainHandoff,
        extract_wetted_solid_lithium,
    )

    runner = engine._make_forward()
    delta = state.lithium_mol if overhang_enabled else 0.0
    projected, projection = project_solution_for_overhang(
        checkpoint.native_solution,
        runner=runner,
        delta_overhang_lithium_mol=delta,
        target_boundary=checkpoint.boundary,
    )
    solid = extract_wetted_solid_lithium(
        projected,
        lithium_per_sei_mole=float(
            runner.parameter_values["Ratio of lithium moles to SEI moles"]
        ),
    )
    fraction = float(checkpoint.boundary.accessible_fraction)
    liquid = float(checkpoint.boundary.local.jelly_roll_lithium_mol)
    identity = WettedDomainHandoff(
        source_fraction=fraction,
        target_fraction=fraction,
        source_liquid_lithium_mol=liquid,
        target_liquid_lithium_mol=liquid,
        target_pore_volume_m3=float(checkpoint.boundary.local.pore_volume_m3),
        target_solid_lithium=solid,
    )
    engine._state = projected
    engine.boundary = checkpoint.boundary
    engine._pending_handoff = identity
    if overhang_enabled:
        engine.anode_overhang_params = params
        engine.anode_overhang_state = state
    return {
        **projection,
        "identity_handoff": {
            "source_fraction": fraction,
            "target_fraction": fraction,
            "target_solid_lithium": {
                "negative_particles_mol": solid.negative_particles_mol,
                "positive_particles_mol": solid.positive_particles_mol,
                "planar_sei_mol": solid.planar_sei_mol,
                "crack_sei_mol": solid.crack_sei_mol,
                "plated_mol": solid.plated_mol,
                "dead_mol": solid.dead_mol,
            },
        },
    }


def _cycle_capacity_ah(record: dict) -> float:
    steps = (record.get("forward") or {}).get("step_results") or []
    discharge = [
        step for step in steps
        if step.get("phase") in ("discharge_CC", "discharge_CV")
    ]
    if len(discharge) != 2:
        raise ValueError("accepted cycle must contain the two registered discharge events")
    return float(sum(float(step["discharge_capacity_change_ah"]) for step in discharge))


def _uniform_extraction_bound(context: dict, *, c_n_max_mol_m3: float) -> dict:
    """Return the strict uniform-shift extraction limit on the post-RPT state."""
    from cccv_simulation.anode_overhang import extract_native_negative_stoichiometry
    from cccv_simulation.endpoint_initial_state import extract_native_particle_fields

    checkpoint = context["post_ckpt"]
    runner = context["base_engine"]._make_forward()
    source = getattr(checkpoint.native_solution, "last_state", None) or checkpoint.native_solution
    fields = extract_native_particle_fields(
        source,
        target_model=runner.model.new_copy(),
    )
    native = extract_native_negative_stoichiometry(
        checkpoint.native_solution,
        c_n_max_mol_m3=c_n_max_mol_m3,
    )
    accessible_volume = float(
        np.asarray(native["accessible_negative_active_solid_volume_m3"], dtype=np.float64)
        .reshape(-1)[-1]
    )
    minimum_concentration = float(np.min(fields.negative_c_s_mol_m3))
    bound = accessible_volume * minimum_concentration
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError("post-RPT uniform extraction bound must be finite and positive")
    return {
        "uniform_extraction_bound_mol": bound,
        "accessible_negative_active_solid_volume_m3": accessible_volume,
        "minimum_negative_particle_concentration_mol_m3": minimum_concentration,
    }


def _paired_smoke(context: dict, pair: dict, output_dir: Path) -> dict:
    from cccv_simulation.round5_cell8_controls import _adopt_checkpoint_on_engine

    checkpoint = context["post_ckpt"]
    history = list(context["action_history"])
    arms: dict[str, Any] = {}
    for label, enabled in (("disabled", False), ("enabled", True)):
        engine = _adopt_checkpoint_on_engine(
            context["base_engine"],
            checkpoint,
            action_history=history,
        )
        state = pair["rpt_post_state_object"]
        init_record = _install_post_rpt_start(
            engine,
            checkpoint,
            params=pair["parameters_object"],
            state=state,
            overhang_enabled=enabled,
        )
        records = []
        for cycle in range(401, 406):
            record = engine.run_cycle(cycle, explicit_protocol_code="D")
            if record.get("accepted_for_continuation") is not True:
                raise RuntimeError(
                    f"{label} smoke cycle {cycle} failed: {record.get('status')} "
                    f"{record.get('failure_message')}"
                )
            q = _cycle_capacity_ah(record)
            if not math.isfinite(q):
                raise RuntimeError(f"{label} smoke cycle {cycle} has nonfinite discharge capacity")
            boundary_diagnostics = (
                record["boundary_update"].get("diagnostics") or {}
            )
            pore_residual = float(
                boundary_diagnostics["physical_pore_volume_conservation_residual_m3"]
            )
            li_residual = float(record["whole_cell_lithium_balance_residual_mol"])
            if abs(li_residual) >= 1e-12:
                raise RuntimeError(
                    f"{label} smoke cycle {cycle} lithium residual exceeds 1e-12 mol: {li_residual}"
                )
            if abs(pore_residual) > engine.volume_tolerance_m3:
                raise RuntimeError(
                    f"{label} smoke cycle {cycle} pore residual exceeds the registered tolerance: "
                    f"{pore_residual}"
                )
            anode = record.get("anode_overhang")
            if enabled and not anode:
                raise RuntimeError(
                    f"enabled smoke cycle {cycle} did not report anode-overhang exchange"
                )
            if anode and anode.get("clipping_performed") is not False:
                raise RuntimeError(f"{label} smoke cycle {cycle} reports concentration clipping")
            records.append({
                "cycle": cycle,
                "protocol_code": "D",
                "accepted_for_continuation": True,
                "Q_1c_net_discharge_ah": q,
                "whole_cell_lithium_balance_residual_mol": li_residual,
                "physical_pore_volume_conservation_residual_m3": pore_residual,
                "clipping_performed": (
                    bool(anode.get("clipping_performed")) if anode else False
                ),
                "anode_overhang": anode,
                "n_overhang_mol": (
                    float(engine.anode_overhang_state.lithium_mol)
                    if enabled else None
                ),
            })
        arms[label] = {
            "status": "completed",
            "starting_checkpoint": str(context["post_path"]),
            "overhang_enabled": enabled,
            "initial_projection": init_record,
            "initial_overhang_state": state.to_dict() if enabled else None,
            "cycle_records": records,
            "Q401_Q405_ah": [entry["Q_1c_net_discharge_ah"] for entry in records],
            "n_overhang_trajectory_mol": (
                [float(state.lithium_mol)]
                + [entry["n_overhang_mol"] for entry in records]
                if enabled
                else [None] * 6
            ),
            "max_abs_lithium_residual_mol": max(
                [abs(float(init_record["instantaneous_lithium_residual_mol"]))]
                + [abs(entry["whole_cell_lithium_balance_residual_mol"]) for entry in records]
            ),
            "max_abs_pore_residual_m3": max(
                abs(entry["physical_pore_volume_conservation_residual_m3"])
                for entry in records
            ),
            "zero_clipping": all(not entry["clipping_performed"] for entry in records),
        }
    q400 = float(context["q400_1c_ah"])
    for arm in arms.values():
        q401, *_, q405 = arm["Q401_Q405_ah"]
        arm["J401_mAh"] = 1000.0 * (q401 - q400)
        arm["J405_mAh"] = 1000.0 * (q405 - q400)
    arms["J_shift_enabled_minus_disabled_mAh"] = (
        arms["enabled"]["J401_mAh"] - arms["disabled"]["J401_mAh"]
    )
    arms["J405_shift_enabled_minus_disabled_mAh"] = (
        arms["enabled"]["J405_mAh"] - arms["disabled"]["J405_mAh"]
    )
    if not all(math.isfinite(float(arms[key])) for key in (
        "J_shift_enabled_minus_disabled_mAh",
        "J405_shift_enabled_minus_disabled_mAh",
    )):
        raise RuntimeError("paired smoke J shifts must be finite")
    return {
        "status": "completed",
        "cell_id": 8,
        "cycles": [401, 402, 403, 404, 405],
        "shared_Q400_ah": q400,
        "arms": arms,
        "QUALITY_FLAGS": {
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "sealed_test48_accessed": False,
            "heldout_cell_ids_accessed": [],
            "clipping_performed": False,
        },
    }


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _write_atomic_exclusive(path: Path, text: str) -> None:
    """Atomically publish one output without replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite output: {path}")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".pending", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite output: {path}") from None
    finally:
        temp_path.unlink(missing_ok=True)


def _render_report(payload: dict) -> str:
    tele = payload["telemetry"]
    lines = [
        "# Round 5 anode-overhang telemetry and conservative smoke",
        "",
        f"Status: `{payload['status']}`; cell: `8`; simulated model prediction only.",
        "",
        "## Native active-anode stoichiometry telemetry",
        "",
        "| Arm | T (h) | Protocol steps | Linear intervals | mean(theta_n) | start | end | theta_eff(5 h) | theta_eff(10 h) | theta_eff(20 h) | theta_eff(40 h) | theta_eff(80 h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("M", "D", "H", "RPT400"):
        arm = tele[name]
        eff = arm["theta_eff_by_tau_h"]
        lines.append(
            f"| {name} | {arm['duration_s']/3600:.9g} | {arm['step_count']} | "
            f"{arm['trajectory_interval_count']} | {arm['theta_n_mean']:.12g} | {arm['theta_n_start']:.12g} | "
            f"{arm['theta_n_end']:.12g} | "
            + " | ".join(f"{eff[f'{tau:g}']['theta_eff']:.12g}" for tau in TAU_HOURS)
            + " |"
        )
    lines.extend([
        "",
        f"Driving-sign ordering verdict: `{payload['driving_sign_hypothesis']['verdict']}`.",
        "",
        "| tau (h) | D mean(theta_n) | RPT400 theta_eff | D minus RPT400 | D drive positive | H > D > M > RPT400 |",
        "| ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    for tau in TAU_HOURS:
        key = f"{tau:g}"
        rpt_eff = float(tele["RPT400"]["theta_eff_by_tau_h"][key]["theta_eff"])
        d_mean = float(tele["D"]["theta_n_mean"])
        lines.append(
            f"| {tau:g} | {d_mean:.12g} | {rpt_eff:.12g} | {d_mean-rpt_eff:.12g} | "
            f"{str(payload['driving_sign_hypothesis']['positive_drive_by_tau_h'][key]).lower()} | "
            f"{str(payload['driving_sign_hypothesis']['by_tau_h'][key]).lower()} |"
        )
    inference = payload["implied_overhang_pair"]
    lines.extend(["", "## Implied overhang pair", ""])
    if inference.get("status") == "completed":
        lines.extend([
            f"- J gap: `{inference['gap_observed_mAh']:.6g} mAh` = `{inference['gap_lithium_mol']:.9g} mol`.",
            f"- Selected pair: `f_ov={inference['f_ov_selected_clamped']:.9g}`, `tau_ov={inference['tau_ov_selected_h']:.9g} h`; unclamped f: `{inference['f_ov_required_unclamped']:.9g}`.",
            f"- 4–7 D-cycle relaxation interval: `{inference['tau_ov_inferred_range_h'][0]:.9g}–{inference['tau_ov_inferred_range_h'][1]:.9g} h`.",
            f"- Unclamped action-fit sum of squared errors: `{inference['pair_fit_residual_sum_squares_mAh2_unclamped']:.9g} mAh^2`.",
            f"- RPT release predicted at selected pair: `{inference['predicted_rpt_release_mAh']:.9g} mAh` (relative error `{inference['release_relative_error']:.9g}`).",
            "",
            "| J observation | observed (mAh) | predicted (mAh) | residual (mAh) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for label, item in inference["predicted_j_by_observation_mAh"].items():
            lines.append(
                f"| {label} | {item['observed_j_mAh']:.9g} | "
                f"{item['predicted_j_mAh_at_selected_clamped_pair']:.9g} | "
                f"{item['residual_mAh_at_selected_clamped_pair']:.9g} |"
            )
        feasibility = inference.get("uniform_extraction_feasibility") or {}
        if "uniform_extraction_bound_mol" in feasibility:
            lines.append(
                f"- Post-RPT uniform extraction bound: `{feasibility['uniform_extraction_bound_mol']:.9g} mol`; "
                f"initial exchange `n_ov={feasibility['initial_exchange_mol']:.9g} mol`, "
                f"shift `{feasibility['concentration_shift_mol_m3']:.9g} mol m^-3`; "
                f"strictly feasible: `{str(feasibility['strictly_below_bound']).lower()}`."
            )
        else:
            lines.append(
                f"- Post-RPT uniform extraction bound was unavailable: `{feasibility.get('bound_error', 'not checked')}`."
            )
    else:
        lines.append(f"Status: `{inference.get('status')}`. {inference.get('physical_explanation', '')}")

    lines.extend(["", "## Paired D401–D405 conservative smoke", ""])
    smoke = payload["smoke"]
    if smoke.get("status") == "completed":
        lines.append(
            f"Shared Q400: `{smoke['shared_Q400_ah']:.12g} Ah`; "
            f"J401 enabled-minus-disabled: `{smoke['arms']['J_shift_enabled_minus_disabled_mAh']:.9g} mAh`."
        )
        lines.extend([
            "",
            "| Arm | Q401 | Q402 | Q403 | Q404 | Q405 | J401 | max |Li residual| (mol) | max |pore residual| (m3) | clipping |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ])
        for name in ("disabled", "enabled"):
            arm = smoke["arms"][name]
            lines.append(
                f"| {name} | "
                + " | ".join(f"{q:.12g}" for q in arm["Q401_Q405_ah"])
                + f" | {arm['J401_mAh']:.9g} | {arm['max_abs_lithium_residual_mol']:.9g} | "
                + f"{arm['max_abs_pore_residual_m3']:.9g} | {str(not arm['zero_clipping']).lower()} |"
            )
        lines.append(
            f"Enabled n_ov trajectory (mol): `{json.dumps(smoke['arms']['enabled']['n_overhang_trajectory_mol'])}`."
        )
    else:
        lines.append(
            f"Smoke status: `{payload['smoke_status']}`. "
            f"{smoke.get('physical_explanation', '')}"
        )
        feasibility = smoke.get("uniform_extraction_feasibility")
        if feasibility:
            lines.append(
                f"Post-RPT uniform extraction bound: `{feasibility['uniform_extraction_bound_mol']:.9g} mol`; "
                f"requested initial exchange: `{feasibility['initial_exchange_mol']:.9g} mol`."
            )
    lines.extend([
        "",
        "Stoichiometry checks report the unweighted PyBaMM spatial-mean residual; the epsilon-weighted minus unweighted difference is retained as a heterogeneity diagnostic.",
        "",
        "Quality flags: `parameter_truth_available=false`, `verdict_emitted=false`, `release_ready=false`, `exact_waveform_match=false`.",
        "",
    ])
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("telemetry-and-smoke",), required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_DATA_DIR", ROOT / "data")),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ.get("BETABATTERY_RESULTS_DIR", ROOT / "results")),
    )
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    global np
    args = _parser().parse_args(argv)
    if os.environ.get("SLURM_CPUS_PER_TASK") not in (None, "1"):
        raise SystemExit("SLURM_CPUS_PER_TASK must be 1 when set")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    args.data_root = args.data_root.expanduser().resolve()
    args.results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else args.results_root / "CCCV/issue33_digital_twin/round5/round3_overhang"
    )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite overhang output directory: {output_dir}")
    started = time.perf_counter()
    context, _ = _read_inputs(args)
    arms = {}
    cmax = None
    for action in ("M", "D", "H"):
        telemetry, cmax = _run_cycle_telemetry(context, action)
        arms[action] = telemetry
    d_reference_volume = arms["D"]["accessible_negative_active_solid_volume_start_m3"]
    rpt = _rpt400_telemetry(context, c_n_max_mol_m3=float(cmax))
    ordering = {
        f"{tau:g}": (
            arms["H"]["theta_n_mean"] > arms["D"]["theta_n_mean"]
            > arms["M"]["theta_n_mean"]
            > rpt["theta_eff_by_tau_h"][f"{tau:g}"]["theta_eff"]
        )
        for tau in TAU_HOURS
    }
    sign_payload = {
        "verdict": "supported_for_all_tau" if all(ordering.values()) else "not_supported_for_all_tau",
        "by_tau_h": ordering,
        "tested_relation": "theta_n_mean(H) > theta_n_mean(D) > theta_n_mean(M) > theta_eff(RPT400; tau)",
    }
    d_mean = float(arms["D"]["theta_n_mean"])
    positive_drive = {
        f"{tau:g}": (
            d_mean > float(rpt["theta_eff_by_tau_h"][f"{tau:g}"]["theta_eff"])
        )
        for tau in TAU_HOURS
    }
    sign_payload["positive_drive_by_tau_h"] = positive_drive
    sign_payload["any_positive_d_cycle_drive"] = any(positive_drive.values())

    if not any(positive_drive.values()):
        explanation = (
            "For every registered tau, theta_n_mean(D) is less than or equal to "
            "theta_eff(RPT400; tau), so the selected relaxation model has no positive "
            "D-cycle driving force for lithium release to the active anode. No overhang "
            "was installed and D401–D405 were not run."
        )
        pair = {
            "status": "no_positive_drive",
            "physical_explanation": explanation,
            "positive_drive_by_tau_h": positive_drive,
        }
        smoke_status = "skipped_no_positive_drive"
        smoke = {
            "status": smoke_status,
            "physical_explanation": explanation,
            "positive_drive_by_tau_h": positive_drive,
        }
    else:
        try:
            pair = _derive_overhang_pair(
                rpt=rpt,
                cycle_telemetry=arms,
                d_mean=d_mean,
                c_n_max_mol_m3=float(cmax),
                reference_volume_m3=float(d_reference_volume),
                d_cycle_duration_s=float(arms["D"]["duration_s"]),
            )
        except ValueError as exc:
            explanation = f"Telemetry has positive D-cycle drive, but no complete overhang fit is feasible: {exc}"
            pair = {
                "status": "no_feasible_pair",
                "physical_explanation": explanation,
                "positive_drive_by_tau_h": positive_drive,
            }
            smoke_status = "skipped_no_feasible_pair"
            smoke = {
                "status": smoke_status,
                "physical_explanation": explanation,
            }
        else:
            pair["status"] = "completed"
            try:
                feasibility = _uniform_extraction_bound(
                    context,
                    c_n_max_mol_m3=float(cmax),
                )
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                pair["uniform_extraction_feasibility"] = {
                    "strictly_below_bound": False,
                    "bound_error": f"{type(exc).__name__}: {exc}",
                }
                pair.pop("parameters_object", None)
                pair.pop("rpt_post_state_object", None)
                explanation = (
                    "The post-RPT uniform extraction bound could not be verified; "
                    "the enabled smoke was skipped. "
                    + pair["uniform_extraction_feasibility"]["bound_error"]
                )
                smoke_status = "skipped_extraction_bound_unavailable"
                smoke = {
                    "status": smoke_status,
                    "physical_explanation": explanation,
                }
            else:
                from cccv_simulation.anode_overhang import (
                    AnodeOverhangParameters,
                    AnodeOverhangState,
                )

                state = AnodeOverhangState.from_dict(pair["rpt_post_state"])
                exchange = float(state.lithium_mol)
                shift = -exchange / float(
                    feasibility["accessible_negative_active_solid_volume_m3"]
                )
                strictly_below = exchange < float(
                    feasibility["uniform_extraction_bound_mol"]
                )
                feasibility.update(
                    initial_exchange_mol=exchange,
                    concentration_shift_mol_m3=shift,
                    strictly_below_bound=strictly_below,
                    bound_margin_mol=(
                        float(feasibility["uniform_extraction_bound_mol"]) - exchange
                    ),
                )
                pair["uniform_extraction_feasibility"] = feasibility
                if not strictly_below:
                    pair.pop("parameters_object", None)
                    pair.pop("rpt_post_state_object", None)
                    explanation = (
                        "The selected initial overhang exchange is not strictly below "
                        "the post-RPT per-grid uniform extraction bound; the enabled "
                        "smoke was skipped before projection."
                    )
                    smoke_status = "skipped_exchange_exceeds_uniform_bound"
                    smoke = {
                        "status": smoke_status,
                        "physical_explanation": explanation,
                        "uniform_extraction_feasibility": {
                            key: feasibility[key]
                            for key in (
                                "uniform_extraction_bound_mol",
                                "initial_exchange_mol",
                            )
                        },
                    }
                else:
                    pair["parameters_object"] = AnodeOverhangParameters.from_dict(
                        pair["parameters"]
                    )
                    pair["rpt_post_state_object"] = state
                    smoke = _paired_smoke(context, pair, output_dir)
                    smoke["uniform_extraction_feasibility"] = feasibility
                    smoke_status = smoke["status"]
                    pair.pop("parameters_object")
                    pair.pop("rpt_post_state_object")
    payload = {
        "status": "completed",
        "task_contract_digest": "fnv1a64-utf16:bb00fce5ee0ff0ce",
        "subtask": "r5-r4-fix-p1s-and-run-overhang-slurm",
        "created_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "cell_id": 8,
        "source_checkpoints": {
            "pre_rpt400_state": str(context["pre_path"]),
            "rpt_treatment_rpt400_state": str(context["post_path"]),
        },
        "telemetry": {**arms, "RPT400": rpt},
        "driving_sign_hypothesis": sign_payload,
        "implied_overhang_pair": pair,
        "smoke_status": smoke_status,
        "smoke": smoke,
        "wall_time_s": time.perf_counter() - started,
        "QUALITY_FLAGS": {
            "simulation_executed": True,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "sealed_test48_accessed": False,
            "heldout_cell_ids_accessed": [],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    json_path = output_dir / "overhang_telemetry_and_smoke.json"
    report_path = output_dir / "overhang_telemetry_and_smoke_report.md"
    _write_exclusive(report_path, _render_report(payload))
    _write_atomic_exclusive(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    print(json.dumps({
        "status": payload["status"],
        "output_json": str(json_path),
        "output_report": str(report_path),
        "wall_time_s": payload["wall_time_s"],
        "driving_sign_hypothesis": sign_payload["verdict"],
        "smoke_status": smoke_status,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
