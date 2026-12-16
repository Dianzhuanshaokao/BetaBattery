#!/usr/bin/env python3
"""Wave 4 Track 4B: Pure-dev causal two-stage mid-interval (K=20) parameter-update probe.

Stage I (cycles 1..20): Standard M1 + post-RPT + 20 ageing cycles using 7D-D(K=0) D_sei_0.
Handoff at K=20: Keep exact native cycle-20 state, SEI thickness, porosity, external
reservoir, L_SEI,ref, and 11D parameters; update ONLY log10(D_sei) -> D_sei_20.
Stage II (cycles 21..100 + full two-mode terminal RPT): Continue natively from cycle 20
with D_sei_20, collecting isolated M2 probes 21..100 and terminal [0.1, 0.5] RPT.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

ROOT = Path("/home/zxsun/BetaBattery")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts import joule_mj1_cccv_interval as cli
from cccv_simulation.cccv_engine import (
    JouleMj1CCCVEngine,
    _has_non_readonly_equation_overrides,
    validate_nominal_cccv_checkpoint_provenance,
)
from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
from cccv_simulation.config import load_p2d_runtime_config
from cccv_simulation.endpoint_target import (
    DEFAULT_PRIOR_CONFIG,
    DEFAULT_SIMULATION_CONFIG,
    _build_default_target_assembler,
    _resolve_rpt_reference,
    load_observation_qv,
)
from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward,
    build_registered_idaklu_solver,
)
from identification_7d.cccv_interval_model import (
    CCCVInterval7DDModel,
    MODEL_FILENAME,
    extract_cccv_7d_start_features,
    extract_cccv_7dc_start_features,
    load_cccv_interval_7d_model,
)
from identification_7d.fixed_parameters import (
    _DRAW_TO_PARAMETER,
    _same_parameter_value,
    build_endpoint_fixed_parameter_candidate,
)
from identification_7d.prior import (
    apply_li2025_7d_parameters,
    decode_li2025_7d,
    outside_registered_7d_prior_diagnostic,
    outside_registered_7d_prior_diagnostic_active,
)


ALLOWED_PURE_DEV_CELLS = frozenset({29, 47, 60, 69})


def _assert_pure_dev_cell(cell_id: int) -> None:
    split = cli._json(ROOT / "configs/internal/sbi_0p1c_real_split.json")["cell_ids"]
    dev_set = {int(c) for c in split["development"]}
    val_set = {int(c) for c in split["validation"]}
    test_set = {int(c) for c in split["test"]}
    if (
        cell_id not in ALLOWED_PURE_DEV_CELLS
        or cell_id not in dev_set
        or cell_id in val_set
        or cell_id in test_set
    ):
        raise ValueError(f"Refusing non-pure-dev cell_id={cell_id}")


def _extract_11d_params(pv: Any) -> dict[str, Any]:
    return {
        key: pv[key]
        for targets in _DRAW_TO_PARAMETER.values()
        for key in targets
    }


def run_task(task: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    cell_id = int(task["cell_id"])
    start_rpt = int(task["start_rpt"])
    end_rpt = int(task["end_rpt"])
    handoff_k = int(task["first_update_k"])
    updates = list(task["updates"])
    d_sei_20 = float(updates[0]["d_sei_log10"])
    if not updates or int(updates[0]["cycle"]) != handoff_k:
        raise ValueError("first_update_k must match first scheduled update")
    _assert_pure_dev_cell(cell_id)

    data_dir = (ROOT / "data").resolve()
    results_dir = (ROOT / "results").resolve()
    output_dir = Path(task["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output_dir: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_path = Path(task["checkpoint_path"]).resolve()
    seven_d_model_dir = Path(task["seven_d_model_dir"]).resolve()
    model_11d_dir = Path(manifest["eleven_d_model_dir"]).resolve()
    capacity_surrogate = Path(manifest["surrogate_path"]).resolve()

    checkpoint_metadata = cli._json(checkpoint_path)
    provenance = checkpoint_metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("checkpoint metadata lacks source provenance")
    history = str(provenance.get("protocol_code", ""))
    provenance_validation = validate_nominal_cccv_checkpoint_provenance(
        checkpoint_metadata,
        cell_id=cell_id,
        rpt_cycle=start_rpt,
        protocol_history=history,
        checkpoint_path=checkpoint_path,
        source_evidence=None,
    )

    start_observation = load_observation_qv(
        data_dir=data_dir, cell_id=cell_id, rpt_cycle=start_rpt
    )
    m1_reference_ah, m1_reference_path = cli._m1_reference_capacity(
        data_dir, cell_id=cell_id, rpt_cycle=start_rpt
    )
    reference = _resolve_rpt_reference(
        cell_id=cell_id, protocol_code=history, data_dir=data_dir
    )
    sim_cfg, _, domain_cfg, sim_cfg_path = load_p2d_runtime_config(
        ROOT / DEFAULT_SIMULATION_CONFIG, root=ROOT
    )
    method_contract = load_nominal_rpt_method_contract(
        ROOT / sim_cfg["source_contracts"].get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    solver_cfg = dict(sim_cfg["solver"])

    def solver_factory():
        return build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )

    equation_diagnostic = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    seven_d_info: dict[str, Any] = {
        "seven_d_log10": None,
        "seven_d_role": "holdout_frozen_prediction_draw",
        "seven_d_source": "cccv_interval_7dd_model",
        "seven_d_mode": "cccv_model",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    eleven_d_capture: dict[str, Any] = {}
    m1_capture: dict[str, Any] = {}

    def publish_m1_progress(progress: Mapping[str, Any]) -> None:
        gate = progress.get("m1_gate")
        if gate is None or m1_capture:
            return
        m1_capture.update(dict(gate))
        m1_capture["batch_record"] = progress.get("current_batch_record")
        cli._write_json(output_dir / "m1_gate.json", dict(m1_capture))

    def target_builder(checkpoint: Any, context: Any):
        prior_capacity_ah, prior_capacity_path = cli._m1_reference_capacity(
            data_dir, cell_id=cell_id, rpt_cycle=start_rpt - 100
        )
        protocol_code = history[start_rpt // 100]
        start_features = extract_cccv_7d_start_features(
            protocol_code=protocol_code,
            start_rpt_cycle=start_rpt,
            observed_capacities_ah={
                start_rpt - 100: prior_capacity_ah,
                start_rpt: m1_reference_ah,
            },
            mean_log10_l_sei_m=cli._mean_log10_negative_sei_m(context),
            accessible_wetted_fraction=float(context.boundary.accessible_fraction),
        )
        model_path = seven_d_model_dir / MODEL_FILENAME
        model = load_cccv_interval_7d_model(model_path)
        if not isinstance(model, CCCVInterval7DDModel):
            raise TypeError(f"Expected CCCVInterval7DDModel in {model_path}")
        stage1_7dc_features = extract_cccv_7dc_start_features(
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            data_dir=data_dir,
            protocol_code=protocol_code,
        )
        ckpt_seven_d = [float(v) for v in context.seven_d_log10_values]
        decode_li2025_7d(ckpt_seven_d)
        seven_d_info.update(
            start_features=start_features,
            prior_capacity_source=str(prior_capacity_path),
            seven_d_log10=ckpt_seven_d,
            seven_d_role="native_checkpoint_preserved",
            seven_d_source="cccv_interval_7dd_model",
            model_path=str(model_path),
            model_kind=model.to_dict()["model_kind"],
            anchor_grid_sha256=model.to_dict()["anchor_grid_sha256"],
            start_features_7dc=stage1_7dc_features,
            post_m1_selection_deferred=True,
        )
        assembler, meta = _build_default_target_assembler(
            root=ROOT,
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=Path(sim_cfg_path),
            prior_config_path=(ROOT / DEFAULT_PRIOR_CONFIG).resolve(),
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            end_rpt_cycle=end_rpt,
            protocol_history=history,
            seven_d_info=seven_d_info,
            eleven_d_source="conditional_sbi",
            eleven_d_model_dir=model_11d_dir,
            eleven_d_mode="capacity_anchored",
            eleven_d_draw_count=1024,
            eleven_d_draw_index=0,
            eleven_d_seed=0,
            eleven_d_capacity_surrogate=capacity_surrogate,
            eleven_d_info=None,
            start_observation_qv=start_observation,
            context=context,
            rpt_reference=reference,
            equation_diagnostic=equation_diagnostic,
            dry_run=False,
        )
        if isinstance(meta.get("draw_start_11d"), Mapping):
            eleven_d_capture.clear()
            eleven_d_capture.update(dict(meta["draw_start_11d"]))
        target = assembler(checkpoint, context)
        rpt_run_kwargs = dict(target.rpt_run_kwargs)
        rpt_run_kwargs.update(
            m1_reference_capacity_ah=m1_reference_ah,
            m1_reference_source=str(m1_reference_path),
            m1_only=False,
            publish_progress=publish_m1_progress,
        )
        engine_kwargs = dict(target.engine_kwargs)
        base_candidate = engine_kwargs.get("candidate")
        if base_candidate is None:
            raise ValueError("CCCV post-M1 resolver requires base endpoint candidate")

        def _resolve_post_m1(rpt: Mapping[str, Any]) -> dict[str, Any]:
            gate = rpt.get("m1_gate")
            if not isinstance(gate, Mapping) or gate.get("m1_pass") is not True:
                raise ValueError("CCCV model post-M1 selection requires a passing M1 gate")
            m1_e0_ah = float(gate["q_sim_ah"]) - float(gate["q_obs_ah"])
            prediction = model.predict(
                stage1_7dc_features,
                stage2_features=start_features,
                m1_e0_ah=m1_e0_ah,
            )
            predicted_d_sei = float(prediction["d_sei_log10"])
            outside_registered = cli._check_7dd_extended_prior_opt_in(
                prediction, allow_extended_7d_prior=True
            )
            seven_d_tuple = tuple(float(v) for v in prediction["seven_d_log10"])
            seven_d_info.update(
                {k: v for k, v in prediction.items() if k != "seven_d_log10"}
            )
            seven_d_info.update(
                seven_d_log10=list(seven_d_tuple),
                d_sei_log10=predicted_d_sei,
                outside_registered_li2025_prior=outside_registered,
                seven_d_role="holdout_frozen_prediction_draw",
                seven_d_source="cccv_interval_7dd_model",
                model_path=str(model_path),
                post_m1_selection_deferred=False,
                post_m1_resolved=True,
            )
            sei_ref_m = float(base_candidate.parameter_values["Initial SEI thickness [m]"])
            resolved_candidate = build_endpoint_fixed_parameter_candidate(
                source_parameter_values=base_candidate.parameter_values,
                sampling_parameter_names=tuple(target.request.sampling_parameter_names),
                physical_parameters_by_name=dict(target.request.physical_parameters_by_name),
                seven_d_log10_values=seven_d_tuple,
                seven_d_role="holdout_frozen_prediction_draw",
                sei_reference_thickness_m=sei_ref_m,
            )

            def _resolved_forward_factory(equation_diagnostic=equation_diagnostic):
                with corrected_spatial_averages():
                    return JouleMj1WettedDomainForward(
                        full_parameter_values=resolved_candidate.parameter_values,
                        log10_7d_parameters=seven_d_tuple,
                        solver=solver_factory(),
                        handoff=checkpoint.pending_handoff,
                        amount_tolerance_mol=float(domain_cfg["amount_tolerance_mol"]),
                        volume_tolerance_m3=float(domain_cfg["volume_tolerance_m3"]),
                        max_step_duration=solver_cfg["max_step_duration"],
                        var_pts=solver_cfg["var_pts"],
                        positive_current_candidate=True,
                        material_volume_porosity_candidate=True,
                        negative_jtot_atol_a_m2=1e-10,
                        negative_jtot_atol_allow_cv=True,
                        equation_diagnostic=equation_diagnostic,
                    )

            return {
                "candidate": resolved_candidate,
                "target_candidate_forward_factory": _resolved_forward_factory,
                "equation_diagnostic": equation_diagnostic,
            }

        engine_kwargs["_post_m1_candidate_resolver"] = _resolve_post_m1
        return replace(
            target,
            reference={**dict(target.reference), "protocol_code": history},
            rpt_run_kwargs=rpt_run_kwargs,
            engine_kwargs=engine_kwargs,
        )

    def forward_factory(**kwargs: Any):
        return JouleMj1WettedDomainForward(**kwargs)

    started = time.perf_counter()
    report: dict[str, Any] = {}
    try:
        # M1 + post-RPT preparation (may resolve D_sei_0 > -17.0 for c29/c69)
        with outside_registered_7d_prior_diagnostic():
            engine = JouleMj1CCCVEngine.from_nominal_checkpoint(
                checkpoint_path,
                cell_id=cell_id,
                rpt_cycle=start_rpt,
                protocol_history=history,
                target_builder=target_builder,
                source_evidence=None,
                forward_factory=forward_factory,
                seven_d_source=seven_d_info,
            )

        prepared = engine.post_rpt_state
        m1_gate_record = dict(prepared.rpt.get("m1_gate") or {})
        m1_gate_record["batch_record"] = prepared.rpt.get("capacity_observation_record")
        cli._write_json(output_dir / "m1_gate.json", m1_gate_record)

        seven_d_0 = tuple(float(v) for v in engine.log10_7d_parameters)
        seven_d_20 = (float(updates[0]["d_sei_log10"]), *seven_d_0[1:])
        stage2_outside_prior = seven_d_20[0] > -17.0
        d_sei_0 = float(seven_d_0[0])
        if not math.isclose(d_sei_0, float(task["d_sei_0_expected"]), rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(
                f"Resolved D_sei_0={d_sei_0} differs from expected {task['d_sei_0_expected']}"
            )

        q_reload = (prepared.qv_diagnostic or {}).get("model_capacity_ah")
        q_obs_start = (
            None if prepared.observation_qv is None
            else float(prepared.observation_qv[-1, 0]) * 3.5
        )
        reload_error_mah = (
            None if q_reload is None or q_obs_start is None
            else 1000.0 * (float(q_reload) - q_obs_start)
        )
        cli._write_json(
            output_dir / "preparation.json",
            {
                "status": "completed",
                "cell_id": cell_id,
                "rpt_cycle": start_rpt,
                "q_reload_ah": q_reload,
                "q_obs_start_ah": q_obs_start,
                "reload_error_mah": reload_error_mah,
                "m1_gate": m1_gate_record,
                "draw_start_11d": dict(eleven_d_capture),
                "seven_d_0": list(seven_d_0),
                "d_sei_20_target": d_sei_20,
            },
        )

        # Stage I: cycles 1..20 with D_sei_0
        stage1_outside_prior = d_sei_0 > -17.0
        stage1_ctx = (
            outside_registered_7d_prior_diagnostic()
            if stage1_outside_prior
            else nullcontext()
        )
        with stage1_ctx:
            stage1_report = engine.run_cycles(
                max_cycles=handoff_k,
                end_rpt_cycle=end_rpt,
                probe_every=1,
                probe_at_start=True,
                run_terminal_rpt=False,
                full_two_mode_rpt=False,
            )
        if (
            stage1_report.get("status") != "completed"
            or stage1_report.get("completed_cycles") != handoff_k
            or engine.last_accepted_cycle != start_rpt + handoff_k
        ):
            raise RuntimeError(
                f"Stage I failed at cycle {engine.last_accepted_cycle}: status={stage1_report.get('status')}"
            )

        # Persist cycle records immediately so a later solver failure retains its trace.
        handoff_records: list[dict[str, Any]] = []
        all_cycle_records = list(stage1_report["cycle_records"])
        all_probes = list(stage1_report["capacity_probes"])
        for cycle_record in all_cycle_records:
            cli._write_json(output_dir / f"m_cycle_{int(cycle_record['cycle_number'])}.json", cycle_record)
        for probe in all_probes:
            cli._write_json(output_dir / f"capacity_probe_{int(probe['cycle_index']):03d}.json", probe)
        # Apply scheduled native D_sei updates at cycle boundaries. Each update
        # preserves the complete accepted physical state and changes only D_sei.
        stage2_cycle_records: list[dict[str, Any]] = []
        stage2_probes: list[dict[str, Any]] = []
        current_offset = handoff_k

        def apply_update(update: Mapping[str, Any]) -> None:
            nonlocal current_offset
            cycle_k = int(update["cycle"])
            target_d = float(update["d_sei_log10"])
            if cycle_k != current_offset:
                raise ValueError(f"Update scheduled at {cycle_k}, current native cycle is {current_offset}")
            state_before = engine._state
            prov_before = dict(engine._state_provenance)
            boundary_before = engine.boundary
            pending_before = engine._pending_handoff
            lam_before = float(engine.mechanical_lam_increment_mol)
            time_before = float(engine._model_time_s)
            lsei_ref_before = float(engine.sei_reference_thickness_m)
            pv_lsei_before = float(engine.parameter_values["Initial SEI thickness [m]"])
            params_before = _extract_11d_params(engine.parameter_values)
            seven_d_before = tuple(float(v) for v in engine.log10_7d_parameters)
            dsei_phys_before = float(engine.parameter_values["SEI lithium interstitial diffusivity [m2.s-1]"])
            seven_d_after = (target_d, *seven_d_before[1:])
            update_outside = target_d > -17.0
            scope = outside_registered_7d_prior_diagnostic() if update_outside else nullcontext()
            with scope:
                new_pv = apply_li2025_7d_parameters(engine.parameter_values, seven_d_after)
                engine.log10_7d_parameters = seven_d_after
                engine.parameter_values = new_pv
            params_after = _extract_11d_params(engine.parameter_values)
            invariants = {
                "native_state_identity_preserved": engine._state is state_before,
                "state_provenance_preserved": dict(engine._state_provenance) == prov_before,
                "boundary_identity_preserved": engine.boundary is boundary_before,
                "pending_handoff_identity_preserved": engine._pending_handoff is pending_before,
                "mechanical_lam_preserved": engine.mechanical_lam_increment_mol == lam_before,
                "model_time_preserved": engine._model_time_s == time_before,
                "sei_reference_thickness_preserved": engine.sei_reference_thickness_m == lsei_ref_before and math.isclose(float(engine.parameter_values["Initial SEI thickness [m]" ]), pv_lsei_before, rel_tol=0.0, abs_tol=1e-18),
                "eleven_d_parameters_preserved": all(_same_parameter_value(params_after[k], params_before[k]) for k in params_before),
                "other_6_7d_coordinates_preserved": engine.log10_7d_parameters[1:] == seven_d_before[1:],
                "d_sei_updated_exact": math.isclose(float(engine.parameter_values["SEI lithium interstitial diffusivity [m2.s-1]"]), 10.0 ** target_d, rel_tol=1e-12, abs_tol=0.0),
            }
            if not all(invariants.values()):
                raise RuntimeError(f"Handoff invariant check failed at K={cycle_k}: {invariants}")
            rec = {"handoff_cycle_k":cycle_k,"absolute_cycle":start_rpt+cycle_k,"stage1_d_sei_log10":seven_d_before[0],"stage2_d_sei_log10":target_d,"delta_d_sei_dex":target_d-seven_d_before[0],"stage1_outside_registered_prior":seven_d_before[0]>-17.0,"stage2_outside_registered_prior":update_outside,"dsei_phys_before_m2_s":dsei_phys_before,"dsei_phys_after_m2_s":float(engine.parameter_values["SEI lithium interstitial diffusivity [m2.s-1]" ]),"l_sei_ref_m":lsei_ref_before,"mechanical_lam_k":lam_before,"model_time_k_s":time_before,"invariants":invariants}
            handoff_records.append(rec)
            cli._write_json(output_dir / f"handoff_k{cycle_k}.json", rec)

        def run_offsets(first: int, last: int) -> None:
            active_dsei = float(engine.log10_7d_parameters[0])
            prior_scope = outside_registered_7d_prior_diagnostic() if active_dsei > -17.0 else nullcontext()
            with prior_scope:
                for offset in range(first, last + 1):
                    cycle = start_rpt + offset
                    record = engine.run_cycle(cycle)
                    record["cycle_index"] = offset
                    stage2_cycle_records.append(record)
                    cli._write_json(output_dir / f"m_cycle_{int(cycle)}.json", record)
                    if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
                        break
                    probe = engine.probe_capacity(cycle_index=offset)
                    probe["absolute_cycle"] = cycle
                    stage2_probes.append(probe)
                    cli._write_json(output_dir / f"capacity_probe_{offset:03d}.json", probe)

        for update in updates:
            k = int(update["cycle"])
            if k > current_offset:
                run_offsets(current_offset + 1, k)
                if engine.last_accepted_cycle != start_rpt + k:
                    raise RuntimeError(f"Could not reach scheduled update K={k}; last_accepted={engine.last_accepted_cycle}; task_status={stage2_cycle_records[-1].get('status') if stage2_cycle_records else None}")
                current_offset = k
            apply_update(update)
        if current_offset < 100:
            run_offsets(current_offset + 1, 100)

        terminal_rpt = None
        if len(all_cycle_records) + len(stage2_cycle_records) == 100 and engine.last_accepted_cycle == end_rpt:
            end_observation = load_observation_qv(data_dir=data_dir, cell_id=cell_id, rpt_cycle=end_rpt)
            terminal_rpt, _ = engine.run_terminal_rpt(rpt_cycle=end_rpt, reference=reference, method_contract=method_contract, observation_qv=end_observation, full_two_mode=True, checkpoint_dir=None)
        else:
            terminal_rpt = {"status":"not_run_after_incomplete_stage2","full_rpt_protocol_complete":False}

        all_cycle_records.extend(stage2_cycle_records)
        all_probes.extend(stage2_probes)
        all_probes.sort(key=lambda entry: int(entry["cycle_index"]))
        baseline_q0 = next(
            (p.get("capacity_ah") for p in all_probes if p.get("cycle_index") == 0),
            None,
        )
        for probe in all_probes:
            cap = probe.get("capacity_ah")
            probe["capacity_loss_from_probe0_mah"] = (
                None if baseline_q0 is None or cap is None
                else 1000.0 * (float(baseline_q0) - float(cap))
            )

        metrics = engine._aggregate_metrics(all_cycle_records)
        m2_summary = cli._m2_probe_summary(all_probes)
        m3_summary = cli._m3_terminal_summary(terminal_rpt)
        conservation_tolerances = {
            "lithium_mol": float(domain_cfg["amount_tolerance_mol"]),
            "pore_volume_m3": float(domain_cfg["volume_tolerance_m3"]),
        }
        status = (
            "completed"
            if len(all_cycle_records) == 100
            and all(
                r.get("status") == "completed" and r.get("accepted_for_continuation") is True
                for r in all_cycle_records
            )
            else "cycle_failed"
        )
        if status == "completed" and (terminal_rpt or {}).get("status") != "completed":
            status = "terminal_rpt_failed"

        report = {
            "status": status,
            "run_id": task["run_id"],
            "arm": task["arm"],
            "cohort": task["cohort"],
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "handoff_cycle_k": handoff_k,
            "scheduled_updates": updates,
            "protocol_history": history,
            "protocol_mode": "nominal_cccv",
            "is_counterfactual": False,
            "nominal_history_matched": True,
            "stage1_d_sei_log10": d_sei_0,
            "stage2_d_sei_log10": d_sei_20,
            "scheduled_updates": updates,
            "delta_d_sei_dex": d_sei_20 - d_sei_0,
            "seven_d_0": list(seven_d_0),
            "seven_d_20": list(seven_d_20),
            "stage1_outside_registered_prior": stage1_outside_prior,
            "stage2_outside_registered_prior": stage2_outside_prior,
            "handoff_records": handoff_records,
            "handoff_k20": handoff_records[0],
            "attempted_cycles": len(all_cycle_records),
            "completed_cycles": sum(
                r.get("status") == "completed" and r.get("accepted_for_continuation") is True
                for r in all_cycle_records
            ),
            "last_accepted_cycle": engine.last_accepted_cycle,
            "q_reload_ah": q_reload,
            "q_obs_start_ah": q_obs_start,
            "reload_error_mah": reload_error_mah,
            "m1_gate": m1_gate_record,
            "m2_probes": m2_summary,
            "m3_terminal": m3_summary,
            "terminal_rpt": terminal_rpt,
            "capacity_probes": all_probes,
            "cycle_records": all_cycle_records,
            "conservation_tolerances": conservation_tolerances,
            "initial_post_rpt": {
                "status": prepared.status,
                "rpt_batches": prepared.rpt.get("accepted_batch_count"),
                "rpt_steps": prepared.rpt.get("completed_step_count"),
                "full_rpt_protocol_complete": prepared.rpt.get("full_rpt_protocol_complete"),
            },
            **metrics,
            "wall_time_s": time.perf_counter() - started,
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        }
        conservation_ok = cli._continuous_conservation_pass(
            report,
            lithium_tolerance_mol=conservation_tolerances["lithium_mol"],
            volume_tolerance_m3=conservation_tolerances["pore_volume_m3"],
        )
        report["continuous_conservation_checks_passed"] = conservation_ok
        report["joint_m1_m2_m3_pass"] = bool(
            m1_gate_record.get("m1_pass") is True
            and m2_summary.get("m2_pass") is True
            and m3_summary.get("m3_pass") is True
            and prepared.rpt.get("full_rpt_protocol_complete") is True
            and report.get("completed_cycles") == 100
            and conservation_ok
        )

        # Write compact per-cycle records and full report
        for cycle_record in all_cycle_records:
            cli._write_json(
                output_dir / f"m_cycle_{int(cycle_record['cycle_number'])}.json",
                cycle_record,
            )
        cli._write_json(output_dir / "cccv_interval_report.json", report)
    except Exception as exc:
        report = {
            "status": "failed",
            "run_id": task["run_id"],
            "arm": task["arm"],
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "failure_message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "partial_cycle_records": list(locals().get("all_cycle_records", [])) + list(locals().get("stage2_cycle_records", [])),
            "partial_capacity_probes": list(locals().get("all_probes", [])) + list(locals().get("stage2_probes", [])),
            "partial_handoffs": list(locals().get("handoff_records", [])),
            "wall_time_s": time.perf_counter() - started,
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        }
        cli._write_json(output_dir / "cccv_interval_report.json", report)

    cli._write_json(
        output_dir / "run_manifest.json",
        {
            "status": report.get("status"),
            "run_id": task["run_id"],
            "arm": task["arm"],
            "cell_id": cell_id,
            "start_rpt_cycle": start_rpt,
            "end_rpt_cycle": end_rpt,
            "handoff_cycle_k": handoff_k,
            "scheduled_updates": updates,
            "checkpoint_path": str(checkpoint_path),
            "seven_d_model_dir": str(seven_d_model_dir),
            "stage1_d_sei_log10": report.get("stage1_d_sei_log10"),
            "stage2_d_sei_log10": d_sei_20,
            "dev_cells_only": True,
            "validation_cells_read": 0,
            "test_cells_read": 0,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        },
    )
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "run_id": task["run_id"],
                "cell_id": cell_id,
                "start_rpt_cycle": start_rpt,
                "stage1_d_sei": report.get("stage1_d_sei_log10"),
                "stage2_d_sei": d_sei_20,
                "m1_e0_mah": (report.get("m1_gate") or {}).get("e0_mAh"),
                "m2_pass": (report.get("m2_probes") or {}).get("m2_pass"),
                "m3_e100_mah": (report.get("m3_terminal") or {}).get("e100_mAh"),
                "conservation_pass": report.get("continuous_conservation_checks_passed"),
                "wall_time_s": report.get("wall_time_s"),
            }
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    args = parser.parse_args()
    manifest = cli._json(args.manifest.resolve())
    task = manifest["tasks"][args.task_index]
    run_task(task, manifest)


if __name__ == "__main__":
    main()
