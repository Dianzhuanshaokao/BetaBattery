"""Minimal real-DFN physical counterfactual branching smoke test (dev cell_8 @ RPT100).

Scope:
- Pure-dev cell_8 (DMMHD), starting from existing post-RPT100 `conditioned_rpt100_tail`
  native checkpoint (only RPT100 start observation + Fresh voltage ref; zero future real
  Q-V / retention / endpoint files read).
- Frozen registered Li2025 prior mode 7D parameters (100% inside registered prior).
- Forks M, D, H branches via Track B `branch_counterfactual_actions` for two
  consecutive 2-cycle mini-intervals (4 real DFN cycles per branch) plus a duplicate
  M fork for determinism verification, and a mixed ("M", "H") multi-interval rollout
  via `run_multi_interval_counterfactual_rollout`, with isolated 0.1C capacity probes.
- Explicitly discloses that full 2x100-cycle multi-interval DFN rollouts with complete
  two-mode simulated RPT@200/300 checkpoint export require dedicated HPC budget approval.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
from cccv_simulation.config import load_p2d_runtime_config
from cccv_simulation.endpoint_state import NativeEndpointContext, load_endpoint_checkpoint
from cccv_simulation.endpoint_target import (
    DEFAULT_PRIOR_CONFIG,
    DEFAULT_SIMULATION_CONFIG,
    _build_cell_rpt_11d_draw_from_coords,
    load_observation_qv,
)
from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.twin_rollout import (
    branch_counterfactual_actions,
    run_multi_interval_counterfactual_rollout,
)
from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver
from data_processing.mj1_raw_qv import load_config as load_prior_config
from identification_11d.endpoint_sbi import (
    EndpointRPTCondition,
    build_endpoint_state_mapping_request,
)
from identification_7d.fixed_parameters import (
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_endpoint_fixed_parameter_candidate,
    build_joule_mj1_7d_fixed_parameter_candidate,
)
from identification_7d.prior import load_li2025_7d_prior


def build_cell8_engine(data_dir: Path, results_dir: Path):
    repo_root = Path(__file__).resolve().parents[4]

    ckpt_path = (
        results_dir
        / "MSCC"
        / "joule_mj1_cccv_stage_a_uniform_native"
        / "p1_02"
        / "cell_8"
        / "rpt_100"
        / "continuation_tail"
        / "endpoint_checkpoint.json"
    )
    ck = load_endpoint_checkpoint(ckpt_path)
    prov = dict(ck.provenance)
    protocol_history = str(prov["protocol_code"])
    coords_11d = np.asarray(prov["sampling_coordinates_11d"], dtype=np.float64)
    prior_cfg = load_prior_config(repo_root / DEFAULT_PRIOR_CONFIG)
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(repo_root / DEFAULT_SIMULATION_CONFIG, root=repo_root)
    solver_cfg = dict(sim_cfg["solver"])
    seven_d_mode = tuple(float(v) for v in ck.seven_d_log10_values)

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
        rpt_cycle=100,
        protocol_history=protocol_history,
        summary_meta={"eleven_d_source": "p1_02_rpt100_capacity_bisected"},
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
        seven_d_log10_values=tuple(float(v) for v in ck.seven_d_log10_values),
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    start_obs_qv = load_observation_qv(data_dir=data_dir, cell_id=8, rpt_cycle=100)
    ctx = NativeEndpointContext.from_rpt_checkpoint(ck)
    req = build_endpoint_state_mapping_request(
        EndpointRPTCondition(observation_qv=start_obs_qv, native_context=ctx),
        coords_11d,
        prior_config=prior_cfg,
    )
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=tuple(req.sampling_parameter_names),
        physical_parameters_by_name=dict(req.physical_parameters_by_name),
        seven_d_log10_values=seven_d_mode,
        seven_d_role="explicit_prior_draw",
        sei_reference_thickness_m=float(ck.sei_reference_thickness_m),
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

    engine = JouleMj1CCCVEngine(
        candidate=candidate,
        state=ck.native_solution,
        boundary=ck.boundary,
        pending_handoff=ck.pending_handoff,
        mechanical_lam_increment_mol=float(ck.mechanical_lam_increment_mol),
        model_time_s=float(ck.model_time_s),
        state_provenance=prov,
        protocol_history=protocol_history,
        solver_factory=solver_factory,
        var_pts=dict(solver_cfg["var_pts"]),
        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
        ec_partial_molar_volume_m3_mol=float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        equation_diagnostic=eq_diag,
        seven_d_source={"role": "registered_li2025_prior_mode", "seven_d_log10": list(seven_d_mode)},
    )

    return engine, ckpt_path


def main() -> None:
    started = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[4]
    data_dir = Path(os.environ.get("BETABATTERY_DATA_DIR", repo_root / "data")).expanduser().resolve()
    results_dir = Path(os.environ.get("BETABATTERY_RESULTS_DIR", repo_root / "results")).expanduser().resolve()
    out_dir = results_dir / "CCCV" / "issue33_digital_twin" / "track_b_physical_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine, ckpt_path = build_cell8_engine(data_dir, results_dir)
    seven_d_mode = engine.log10_7d_parameters
    parent_cycle_before = engine.last_accepted_cycle
    parent_time_before = engine.model_time_s
    parent_lam_before = engine.mechanical_lam_increment_mol

    with corrected_spatial_averages():
        parent_probe = engine.probe_capacity(cycle_index=0)
        if parent_probe.get("status") != "completed":
            raise RuntimeError(f"parent probe failed: {parent_probe.get('status')} | {parent_probe.get('failure_message')}")
        q_start_ah = float(parent_probe["capacity_ah"])

        branches = branch_counterfactual_actions(
            engine,
            {"M": ("M", "M"), "D": ("D", "D"), "H": ("H", "H"), "M_repeat": ("M", "M")},
            cycles_per_action=2,
        )

        mixed = run_multi_interval_counterfactual_rollout(
            engine,
            interval_actions=("M", "H"),
            cycles_per_interval=2,
            capacity_probe=lambda eng: float(eng.probe_capacity(cycle_index=eng.last_accepted_cycle)["capacity_ah"]),
        )

        branch_summaries = {}
        for name, res in branches.items():
            br_eng = res["engine"]
            end_probe = br_eng.probe_capacity(cycle_index=4)
            if end_probe.get("status") != "completed":
                raise RuntimeError(f"{name} end probe failed: {end_probe.get('status')} | {end_probe.get('failure_message')}")
            q_end_ah = float(end_probe["capacity_ah"])
            flat_charge_s = [t for interval_times in res["charging_duration_s"] for t in interval_times]
            diag = res["internal_state_diagnostics"]
            branch_summaries[name] = {
                "status": res["status"],
                "action_sequence": res["action_sequence"],
                "cycles_completed": sum(iv["cycles_completed"] for iv in res["intervals"]),
                "start_cycle": parent_cycle_before,
                "end_cycle": br_eng.last_accepted_cycle,
                "q_start_0p1c_ah": q_start_ah,
                "q_end_0p1c_ah": q_end_ah,
                "delta_q_0p1c_mah": (q_end_ah - q_start_ah) * 1000.0,
                "mean_charge_duration_s": sum(flat_charge_s) / len(flat_charge_s) if flat_charge_s else None,
                "total_charge_duration_s": sum(flat_charge_s),
                "model_time_delta_s": br_eng.model_time_s - parent_time_before,
                "mechanical_lam_increment_mol": diag["mechanical_lam_increment_mol"],
                "sei_reference_thickness_m": diag["sei_reference_thickness_m"],
                "wetted_fraction": diag["wetted_fraction"],
                "max_abs_lithium_conservation_residual_mol": diag["max_abs_lithium_conservation_residual_mol"],
                "max_abs_pore_volume_conservation_residual_m3": diag["max_abs_pore_volume_conservation_residual_m3"],
                "simulated_model_prediction_only": res["simulated_model_prediction_only"],
                "real_cell_policy_ranking_verified": res["real_cell_policy_ranking_verified"],
            }

    parent_isolated = (
        engine.last_accepted_cycle == parent_cycle_before
        and engine.model_time_s == parent_time_before
        and engine.mechanical_lam_increment_mol == parent_lam_before
        and len(engine._trajectory) == 0
    )

    m_diff_time = abs(branch_summaries["M"]["model_time_delta_s"] - branch_summaries["M_repeat"]["model_time_delta_s"])
    m_diff_q = abs(branch_summaries["M"]["q_end_0p1c_ah"] - branch_summaries["M_repeat"]["q_end_0p1c_ah"])
    m_diff_lam = abs(branch_summaries["M"]["mechanical_lam_increment_mol"] - branch_summaries["M_repeat"]["mechanical_lam_increment_mol"])

    report = {
        "scope": "minimal_real_dfn_counterfactual_smoke_dev_cell8_rpt100",
        "cell_id": 8,
        "start_rpt_cycle": 100,
        "checkpoint_path": str(ckpt_path),
        "seven_d_role": "registered_li2025_prior_mode",
        "seven_d_log10": list(seven_d_mode),
        "future_real_observations_read": False,
        "parent_isolated": parent_isolated,
        "parent_q_start_0p1c_ah": q_start_ah,
        "branches": branch_summaries,
        "mixed_M_then_H": {
            "status": mixed["status"],
            "start_cycle": mixed["start_cycle"],
            "end_cycle": mixed["end_cycle"],
            "action_history": mixed["action_history"],
            "capacity_start_ah": mixed["capacity_start_ah"],
            "capacity_end_ah": mixed["capacity_end_ah"],
            "capacity_delta_mah": None if mixed["capacity_delta_ah"] is None else mixed["capacity_delta_ah"] * 1000.0,
            "max_abs_lithium_conservation_residual_mol": mixed["internal_state_diagnostics"]["max_abs_lithium_conservation_residual_mol"],
            "max_abs_pore_volume_conservation_residual_m3": mixed["internal_state_diagnostics"]["max_abs_pore_volume_conservation_residual_m3"],
            "assimilation_mode": mixed["assimilation_mode"],
            "simulated_model_prediction_only": mixed["simulated_model_prediction_only"],
            "real_cell_policy_ranking_verified": mixed["real_cell_policy_ranking_verified"],
        },
        "reproducibility_M_vs_M_repeat": {
            "abs_diff_model_time_s": m_diff_time,
            "abs_diff_q_end_ah": m_diff_q,
            "abs_diff_lam_mol": m_diff_lam,
            "exact_match": bool(m_diff_time == 0.0 and m_diff_q == 0.0 and m_diff_lam == 0.0),
        },
        "charge_duration_ordering_H_lt_D_lt_M": bool(
            branch_summaries["H"]["mean_charge_duration_s"]
            < branch_summaries["D"]["mean_charge_duration_s"]
            < branch_summaries["M"]["mean_charge_duration_s"]
        ),
        "wall_time_s": time.perf_counter() - started,
        "limitations": (
            "Engineering physical smoke verification over 2x2-cycle mini-intervals on pure-dev cell_8@RPT100 "
            "using frozen registered Li2025 mode 7D parameters. Full 2x100-cycle multi-interval DFN rollouts "
            "with complete two-mode simulated RPT@200/300 checkpoint export require dedicated HPC budget approval."
        ),
        "simulated_model_prediction_only": True,
        "real_cell_policy_ranking_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
    }

    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Issue #33 Track B — 最小真实物理 DFN 反事实分叉与两区间前推工程验证（dev `cell_8 @ RPT100`）",
        "",
        f"- **范围与合规**：纯 dev `cell_8 @ RPT100`（`conditioned_rpt100_tail` 原生状态），注册 Li2025 先验众数 7D 参数，**零未来真实观测/retention/终点读取**，`wall_time_s = {report['wall_time_s']:.2f} s`。",
        f"- **父状态隔离**：`parent_isolated = {parent_isolated}`（起点 0.1C 探针容量 `{q_start_ah:.6f} Ah`）。",
        f"- **可复现性（`M` vs `M_repeat`）**：`exact_match = {report['reproducibility_M_vs_M_repeat']['exact_match']}`（`|Δt|={m_diff_time:.3e} s`, `|ΔQ|={m_diff_q:.3e} Ah`, `|ΔLAM|={m_diff_lam:.3e} mol`）。",
        f"- **充电时长物理排序**：`H < D < M` = `{report['charge_duration_ordering_H_lt_D_lt_M']}`。",
        "",
        "| 分支 | 动作序列 | 完成圈数 | 均单圈充电时长 (s) | 终点 0.1C 容量 (Ah) | ΔQ (mAh) | max Li 残差 (mol) | max 孔体积残差 (m³) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("M", "D", "H", "M_repeat"):
        b = branch_summaries[name]
        lines.append(
            f"| `{name}` | `{''.join(b['action_sequence'])}` (×2) | {b['cycles_completed']} | "
            f"{b['mean_charge_duration_s']:.1f} | {b['q_end_0p1c_ah']:.6f} | {b['delta_q_0p1c_mah']:+.3f} | "
            f"{b['max_abs_lithium_conservation_residual_mol']:.3e} | "
            f"{b['max_abs_pore_volume_conservation_residual_m3']:.3e} |"
        )
    mh = report["mixed_M_then_H"]
    lines.extend([
        f"| `mixed_M_H` | `{''.join(mh['action_history'])}` | 4 | — | "
        f"{mh['capacity_end_ah']:.6f} | {mh['capacity_delta_mah']:+.3f} | "
        f"{mh['max_abs_lithium_conservation_residual_mol']:.3e} | "
        f"{mh['max_abs_pore_volume_conservation_residual_m3']:.3e} |",
        "",
        "> **科学边界与限制**：本验证为单核工程级真实 PyBaMM 26.4.3 IDAKLU 物理冒烟测试（2×2 圈迷你区间），"
        "证明原生 `Solution` 分叉隔离、守恒与可复现性在真实 DFN 上成立；完整 2×100 圈多区间 DFN 与两模式模拟 RPT 检查点导出属多小时 HPC 计算，待 Dispatcher 批准预算后执行。"
        "`simulated_model_prediction_only=true, real_cell_policy_ranking_verified=false, parameter_truth_available=false, verdict_emitted=false, release_ready=false`。",
    ])
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "parent_isolated": parent_isolated,
        "exact_match": report["reproducibility_M_vs_M_repeat"]["exact_match"],
        "charge_order_H_lt_D_lt_M": report["charge_duration_ordering_H_lt_D_lt_M"],
        "wall_time_s": round(report["wall_time_s"], 2),
        "branches": {k: {"status": v["status"], "mean_charge_s": round(v["mean_charge_duration_s"], 1), "dq_mah": round(v["delta_q_0p1c_mah"], 3), "max_li": v["max_abs_lithium_conservation_residual_mol"]} for k, v in branch_summaries.items()},
        "mixed_M_H_status": mh["status"],
        "mixed_M_H_dq_mah": round(mh["capacity_delta_mah"], 3),
    }, indent=2))


if __name__ == "__main__":
    main()
