"""Independent synthetic/reference protocol-matched baseline builder for Issue #39.

Builds a fresh RPT100 continuation checkpoint from the registered 11D/7D prior
reference parameters (midpoints/centers), with no contaminated pool/posterior
inputs and no test48/sealed-cell access.  Explicitly marked as a synthetic
reference mechanism baseline, not a cell-calibrated prediction.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.config import load_p2d_runtime_config
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.endpoint_state import save_endpoint_checkpoint
from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
from cccv_simulation.endpoint_target import _build_cell_rpt_11d_draw_from_coords
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from data_processing.mj1_raw_qv import (
    build_custom_rpt_reference_proxy,
    load_config as load_prior_config,
    load_rpt_reference_voltages,
)
from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
from identification_7d.fixed_parameters import (
    PyBaMMFunctionHypothesis,
    RPT100MechanisticInitialState,
    RPT100ReservoirState,
    build_endpoint_fixed_parameter_candidate,
    build_joule_mj1_7d_fixed_parameter_candidate,
)
from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver


FIXED_7D_LOG10_CENTERS = (
    -18.008423,
    -4.282255,
    -7.0,
    -10.0,
    -17.525828,
    -8.546775,
    -24.276558,
)
LINEAGE_LABEL = "issue39_synthetic_reference_fixed_prior_midpoint_not_cell_calibrated"


def fixed_11d_reference_coords(prior_config: Mapping[str, Any]) -> tuple[float, ...]:
    parameters = prior_config["prior"]["parameters"]
    return tuple(
        float((float(item["low"]) + float(item["high"])) / 2.0)
        for item in parameters
    )


def build_fixed_reference_candidate(
    *,
    repo_root: Path,
    cell_id: int,
    protocol_history: str,
    coords: Sequence[float] | None = None,
    seven_d_log10_values: Sequence[float] = FIXED_7D_LOG10_CENTERS,
    eleven_d_source: str = "issue39_synthetic_reference_prior_midpoint",
    seven_d_role: str = "explicit_prior_draw",
    parameter_source_label: str = "registered_prior_midpoints_and_centers_frozen",
) -> dict[str, Any]:
    prior_path = Path(repo_root) / "configs/sbi_0p1c_prior.json"
    prior_cfg = load_prior_config(prior_path)
    coords_array = np.asarray(
        fixed_11d_reference_coords(prior_cfg) if coords is None else coords,
        dtype=float,
    )
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(root=Path(repo_root))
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
    draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_array,
        prior_config=prior_cfg,
        cell_id=int(cell_id),
        rpt_cycle=100,
        protocol_history=str(protocol_history),
        summary_meta={"eleven_d_source": str(eleven_d_source)},
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=f"fixed registered transfer hypothesis for {parameter_source_label}",
        )
    }
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=tuple(float(v) for v in seven_d_log10_values),
        seven_d_role=str(seven_d_role),
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    decoded = decode_endpoint_11d_candidate(coords_array, prior_config=prior_cfg)
    sei_thickness = float(base_candidate.parameter_values["Initial SEI thickness [m]"])
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=decoded.parameter_names,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        seven_d_log10_values=tuple(float(v) for v in seven_d_log10_values),
        seven_d_role=str(seven_d_role),
        sei_reference_thickness_m=sei_thickness,
    )
    seed = domain_cfg["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        float(seed["accessible_fraction"]),
        float(seed["dry_pore_volume_m3"]),
        DryoutBoundary.from_seed(asdict(res_state)),
        SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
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
    return {
        "coords": coords_array,
        "seven_d_log10_values": tuple(float(v) for v in seven_d_log10_values),
        "candidate": candidate,
        "boundary": boundary,
        "solver_factory": solver_factory,
        "var_pts": dict(solver_cfg["var_pts"]),
        "max_step_duration": solver_cfg["max_step_duration"],
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
        "sei_reference_thickness_m": sei_thickness,
        "equation_diagnostic": equation_diagnostic,
        "prior_config": prior_cfg,
    }


def build_fresh_rpt100_baseline(
    *,
    cell_id: int,
    protocol_history: str,
    output_dir: Path,
    data_root: Path,
    repo_root: Path,
    coords: Sequence[float] | None = None,
    seven_d_log10_values: Sequence[float] = FIXED_7D_LOG10_CENTERS,
    lineage_label: str = LINEAGE_LABEL,
    synthetic_reference: bool = True,
    not_cell_calibrated: bool = True,
    formal_clean_dev51: bool = False,
    parameter_source_label: str = "registered prior midpoints/centers (synthetic reference, not fitted)",
    extra_provenance: Mapping[str, Any] | None = None,
    eleven_d_source: str = "issue39_synthetic_reference_prior_midpoint",
    seven_d_role: str = "explicit_prior_draw",
) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract, run_nominal_rpt

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite baseline output: {output_dir}")
    bundle = build_fixed_reference_candidate(
        repo_root=Path(repo_root),
        cell_id=int(cell_id),
        protocol_history=str(protocol_history),
        coords=coords,
        seven_d_log10_values=seven_d_log10_values,
        eleven_d_source=eleven_d_source,
        seven_d_role=seven_d_role,
        parameter_source_label=parameter_source_label,
    )
    try:
        reference = load_rpt_reference_voltages(int(cell_id), str(protocol_history), data_root=data_root)
        reference_source = "load_rpt_reference_voltages"
    except FileNotFoundError:
        reference = build_custom_rpt_reference_proxy(
            cell_id=int(cell_id), protocol_code=str(protocol_history), data_root=data_root
        )
        reference_source = "build_custom_rpt_reference_proxy"
    method_contract = load_nominal_rpt_method_contract()
    started = time.perf_counter()
    result = run_nominal_rpt(
        rpt_cycle=100,
        reference=reference,
        starting_solution=None,
        starting_state_provenance={
            "cell_id": int(cell_id),
            "rpt_cycle": 100,
            "completed_event": "rpt100_effective_full_charge_state",
            "state_kind": "parameter_values_initial_conditions",
            "state_semantics": "rpt100_effective_state_plus_explicit_7d_degradation_initial_conditions",
            "complete_7d_initial_conditions": True,
            "source": "issue39_reference_baseline.fresh_reference_features",
            "synthetic_reference": bool(synthetic_reference),
            "not_cell_calibrated": bool(not_cell_calibrated),
            "formal_clean_dev51": bool(formal_clean_dev51),
            "sampling_coordinates_11d": [float(v) for v in bundle["coords"]],
            "seven_d_log10_values": [float(v) for v in bundle["seven_d_log10_values"]],
        },
        boundary=bundle["boundary"],
        handoff=None,
        mechanical_lam_increment_mol=0.0,
        full_parameter_values=bundle["candidate"].parameter_values,
        log10_7d_parameters=bundle["seven_d_log10_values"],
        solver_factory=bundle["solver_factory"],
        max_step_duration=bundle["max_step_duration"],
        var_pts=bundle["var_pts"],
        amount_tolerance_mol=bundle["amount_tolerance_mol"],
        volume_tolerance_m3=bundle["volume_tolerance_m3"],
        ec_partial_molar_volume_m3_mol=bundle["ec_partial_molar_volume_m3_mol"],
        anchor_at_0p1c_discharge=True,
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        negative_jtot_atol_a_m2=1e-10,
        incoming_protocol_mode="m_cycle",
        method_contract=method_contract,
        equation_diagnostic=bundle["equation_diagnostic"],
    )
    elapsed = time.perf_counter() - started
    output_dir.mkdir(parents=True)
    summary = {
        "schema_version": 1,
        "cell_id": int(cell_id),
        "protocol_history": str(protocol_history),
        "rpt_cycle": 100,
        "status": result.get("status"),
        "full_rpt_protocol_complete": result.get("full_rpt_protocol_complete"),
        "accepted_batch_count": result.get("accepted_batch_count"),
        "completed_step_count": result.get("completed_step_count"),
        "completed_model_time_s": result.get("completed_model_time_s"),
        "wall_time_s": float(elapsed),
        "lineage_label": str(lineage_label),
        "synthetic_reference": bool(synthetic_reference),
        "not_cell_calibrated": bool(not_cell_calibrated),
        "formal_clean_dev51": bool(formal_clean_dev51),
        "fixed_11d_coords": [float(v) for v in bundle["coords"]],
        "fixed_7d_log10": [float(v) for v in bundle["seven_d_log10_values"]],
        "parameter_source": str(parameter_source_label),
        "reference_voltage_source": reference_source,
        "reference_id": reference.get("reference_id"),
        "parent_clean_lineage": "none (fresh synthetic parameter anchor, no pool/posterior/legacy trapping)",
    }
    if result.get("status") != "completed" or result.get("full_rpt_protocol_complete") is not True:
        summary["failure_message"] = result.get("failure_message")
        summary["failure_traceback"] = result.get("failure_traceback")
        (output_dir / "baseline_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"fresh reference RPT100 failed: {result.get('status')}")
    provenance = dict(result["continuation_state_provenance"])
    provenance.update(
        {
            "sampling_coordinates_11d": [float(v) for v in bundle["coords"]],
            "seven_d_log10_values": [float(v) for v in bundle["seven_d_log10_values"]],
            "lineage_label": str(lineage_label),
            "synthetic_reference": bool(synthetic_reference),
            "not_cell_calibrated": bool(not_cell_calibrated),
            "formal_clean_dev51": bool(formal_clean_dev51),
            "parameter_source": str(parameter_source_label),
            "reference_voltage_source": reference_source,
            "heldout_cells_excluded_verified": False,
            "test48_read": False,
            "sealed_cells_accessed": [],
        }
    )
    if extra_provenance:
        provenance.update(dict(extra_provenance))
    checkpoint_dir = output_dir / "continuation_tail"
    checkpoint_path = save_endpoint_checkpoint(
        checkpoint_dir,
        {
            "cell_id": int(cell_id),
            "rpt_cycle": 100,
            "batch": result["batches"][-1]["batch"],
            "solution": result["continuation_solution"],
            "boundary": result["final_boundary"],
            "handoff": result["final_handoff"],
            "mechanical_lam_increment_mol": result["mechanical_lam_increment_mol"],
            "provenance": provenance,
            "model_time_s": result["completed_model_time_s"],
            "seven_d_log10_values": bundle["seven_d_log10_values"],
            "sei_reference_thickness_m": bundle["sei_reference_thickness_m"],
        },
    )
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    summary["checkpoint_path"] = str(checkpoint_path)
    summary["checkpoint_json_sha256"] = digest
    summary["native_state_path"] = str(checkpoint_dir / "native_state.pkl")
    (output_dir / "baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return summary
