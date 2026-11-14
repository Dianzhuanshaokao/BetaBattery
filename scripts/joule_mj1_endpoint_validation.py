"""Run one native RPT200 checkpoint -> endpoint draw -> MSCC validation chain.

The continuation stage reads a previously saved RPT200 0.1C full-charge native
checkpoint, applies the explicit endpoint 11D draw and the fixed interval 7D
candidate, runs the RPT200 tail, prepares 10% SOC, and executes one MSCC cycle.
The interval stage remains available to create a checkpoint. This is a
single-candidate P2D validation, not a parameter-truth result or verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import traceback
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from project_paths import PROJECT_ROOT, data_root, results_root
from degradation.joule_mj1_spatial_average import corrected_spatial_averages


MSCC_ACTION = (1.5, 1.0, 0.75, 0.5)
ENDPOINT_CANDIDATE_PURPOSE = "endpoint_rpt200_qv_conditioned_11d_candidate"


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _jsonable(value: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if hasattr(value, "as_record") and callable(value.as_record):
        return _jsonable(value.as_record())
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_value": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _publish(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    os.replace(pending, path)


def _interval_entry(index: Mapping[str, Any], cell: int, start: int, end: int) -> dict[str, Any]:
    """Return the registered exact cell/start/end interval entry."""
    for entry in index.get("intervals", []):
        if (
            entry.get("cell_id") == cell
            and entry.get("start_rpt_cycle") == start
            and entry.get("end_rpt_cycle") == end
        ):
            return entry
    raise ValueError(f"interval index has no entry for cell {cell} / RPT{start}->{end}")


def _load_endpoint_candidate(
    path: str | Path, *, prior_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Load one RPT200 posterior draw for any positive cell and check its decode."""
    from calibration.joule_mj1_endpoint_sbi import decode_endpoint_11d_candidate

    payload = _load_json(path)
    version = payload.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("endpoint candidate schema_version must be 1")
    if payload.get("purpose") != ENDPOINT_CANDIDATE_PURPOSE:
        raise ValueError(
            f"endpoint candidate purpose must be {ENDPOINT_CANDIDATE_PURPOSE!r}"
        )
    cell_id, rpt_cycle = payload.get("cell_id"), payload.get("rpt_cycle")
    if (
        isinstance(cell_id, bool) or not isinstance(cell_id, int)
        or isinstance(rpt_cycle, bool) or not isinstance(rpt_cycle, int)
        or cell_id < 1 or rpt_cycle != 200
    ):
        raise ValueError("endpoint candidate must identify a positive cell / RPT200")
    draw_index = payload.get("draw_index")
    if isinstance(draw_index, bool) or not isinstance(draw_index, int) or draw_index != 0:
        raise ValueError("endpoint candidate must use posterior draw_index=0")
    query_provenance = payload.get("query_provenance")
    if not isinstance(query_provenance, Mapping):
        raise ValueError("endpoint candidate must retain query_provenance")
    query_cell = query_provenance.get("cell_id")
    query_rpt = query_provenance.get("rpt_cycle")
    if query_cell is not None and query_cell != cell_id:
        raise ValueError("endpoint candidate query cell_id differs from candidate cell_id")
    if query_rpt is not None and query_rpt != rpt_cycle:
        raise ValueError("endpoint candidate query rpt_cycle differs from candidate rpt_cycle")
    for flag in ("source_identity_verified", "measured_q0_event_verified"):
        if query_provenance.get(flag) is not False:
            raise ValueError(f"endpoint query provenance must retain {flag}=false")

    coordinates = payload.get("sampling_coordinates_11d")
    alternate_coordinates = payload.get("sampling_coordinates")
    if coordinates is None:
        coordinates = alternate_coordinates
    elif alternate_coordinates is not None and list(coordinates) != list(alternate_coordinates):
        raise ValueError("endpoint candidate coordinate fields disagree")
    candidate = decode_endpoint_11d_candidate(
        coordinates, prior_config=prior_config
    )

    supplied_physical = payload.get("physical_parameters_by_name")
    if supplied_physical is None:
        supplied_physical = payload.get("decoded_values")
    if not isinstance(supplied_physical, Mapping):
        raise ValueError("endpoint candidate must include decoded physical values by name")
    decoded = dict(candidate.physical_parameters_by_name)
    if set(supplied_physical) != set(decoded):
        raise ValueError("endpoint candidate decoded values must retain all eleven names")
    for name, expected in decoded.items():
        value = supplied_physical[name]
        if isinstance(value, bool):
            raise ValueError("endpoint candidate decoded physical values must be finite numbers")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "endpoint candidate decoded physical values must be finite numbers"
            ) from exc
        if not math.isfinite(value) or not math.isclose(
            value, expected, rel_tol=1e-12, abs_tol=1e-300
        ):
            raise ValueError(
                f"endpoint candidate {name!r} does not match registered decoding"
            )

    return {
        **payload,
        "sampling_coordinates_11d": candidate.sampling_coordinates_11d,
        "physical_parameters_by_name": decoded,
    }


def _hidden_inputs(config: Mapping[str, Any], *, data_dir: Path, results_dir: Path):
    from dataclasses import asdict

    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from degradation.joule_mj1_7d_fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        load_cell_rpt_11d_draw,
    )
    from degradation.joule_mj1_ageing_observation import load_rpt_reference_voltages
    from degradation.joule_mj1_dryout_bridge import DryoutBoundary
    from degradation.joule_mj1_rpt import load_nominal_rpt_method_contract
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary

    pilot = config["interval_pilot"]
    cell, start = int(pilot["cell_id"]), int(pilot["start_rpt_cycle"])
    history = str(pilot["protocol_history"])
    lg_root = data_dir / "LG_MJ1"
    draw = load_cell_rpt_11d_draw(
        PROJECT_ROOT,
        cell,
        start,
        summary_path=results_dir / "11D/closed_loop/posterior_summary.npz",
        records_path=lg_root / "observations/records.csv",
    )
    base = _load_json(PROJECT_ROOT / config["fixed_condition_source"]["base_pilot_config"])
    domain = _load_json(PROJECT_ROOT / config["source_contracts"]["accessible_domain_contract"])
    state = RPT100MechanisticInitialState(
        **base["mechanistic_state"]["values"],
        source_status=base["mechanistic_state"]["source_status"],
        field_provenance=base["mechanistic_state"]["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **base["reservoir_state"]["values"],
        source_status=base["reservoir_state"]["source_status"],
        field_provenance=base["reservoir_state"]["field_provenance"],
    )
    seed = domain["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        seed["accessible_fraction"],
        seed["dry_pore_volume_m3"],
        DryoutBoundary.from_seed(asdict(reservoir)),
        SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
    )
    reference = load_rpt_reference_voltages(cell, history, data_root=data_dir)
    method_contract = load_nominal_rpt_method_contract(
        PROJECT_ROOT / config["source_contracts"]["method_contract"]
    )
    solver_config = base["solver"]
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            graphite_volume_change_Ai2020,
            "PyBaMM OKane2022 Ai2020",
            "source_transfer_hypothesis",
            "Existing explicit volume-change transfer hypothesis.",
        )
    }

    def solver_factory():
        return pybamm.IDAKLUSolver(
            rtol=solver_config["rtol"], atol=solver_config["atol"]
        )

    return {
        "draw": draw,
        "state": state,
        "reservoir": reservoir,
        "boundary": boundary,
        "reference": reference,
        "method_contract": method_contract,
        "solver_config": solver_config,
        "solver_factory": solver_factory,
        "function_overrides": function_overrides,
        "plating_state_scale_mol_m3": base["plating_state_scale_mol_m3"],
        "domain": domain,
    }


def _interval_candidate(
    config: Mapping[str, Any],
    hidden: Mapping[str, Any],
    seven_d,
    *,
    seven_d_role: str | None = None,
):
    from degradation.joule_mj1_7d_fixed_parameters import (
        build_joule_mj1_7d_fixed_parameter_candidate,
    )

    if seven_d_role is None:
        seven_d_role = str(
            config.get("interval_pilot", {}).get(
                "candidate_role", "interval_posterior_mean"
            )
        )
    return build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=hidden["draw"],
        mechanistic_state=hidden["state"],
        reservoir_state=hidden["reservoir"],
        seven_d_log10_values=seven_d,
        seven_d_role=seven_d_role,
        plating_state_scale_mol_m3=hidden["plating_state_scale_mol_m3"],
        function_overrides=hidden["function_overrides"],
    )


def run_interval_stage(
    config: Mapping[str, Any],
    *,
    candidate_spec: Mapping[str, Any],
    output_dir: Path,
    data_dir: Path,
    results_dir: Path,
) -> int:
    from calibration.joule_mj1_7d_interval_runner import run_interval_candidate

    interval_config = dict(config)
    pilot = dict(interval_config["interval_pilot"])
    pilot.update({
        "candidate_id": int(candidate_spec["candidate_id"]),
        "cell_id": int(candidate_spec["cell_id"]),
        "start_rpt_cycle": int(candidate_spec["start_rpt_cycle"]),
        "end_rpt_cycle": int(candidate_spec["end_rpt_cycle"]),
        "seven_d_log10": list(candidate_spec["theta_log10"]),
        "candidate_role": candidate_spec["candidate_role"],
        "protocol_history": candidate_spec["protocol_history"],
        "protocol_code": candidate_spec["protocol_code"],
    })
    interval_config["interval_pilot"] = pilot
    output_dir.mkdir(parents=True, exist_ok=False)
    return run_interval_candidate(
        interval_config, output_dir=output_dir, data_dir=data_dir, results_dir=results_dir
    )


def _prior_names_and_config() -> tuple[tuple[str, ...], Mapping[str, Any]]:
    prior_config = _load_json(PROJECT_ROOT / "configs/sbi_0p1c_prior.json")
    names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    if len(names) != 11:
        raise ValueError("registered 11D prior must define eleven names")
    return names, prior_config


def _observed_qv(
    data_dir: Path, *, cell_id: int = 1, rpt_cycle: int = 200
) -> np.ndarray:
    path = (
        data_dir / "LG_MJ1/observations"
        / f"cell_{int(cell_id)}" / f"rpt_{int(rpt_cycle)}" / "observation_qv.npy"
    )
    values = np.load(path, allow_pickle=False)
    if values.shape != (100, 2) or values.dtype != np.float32:
        raise ValueError(
            f"cell {cell_id} / RPT{rpt_cycle} observation must be encoded float32 (100, 2)"
        )
    return values


def _load_endpoint_checkpoint(checkpoint_path: Path):
    from degradation.joule_mj1_endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"no native full-charge endpoint checkpoint: {checkpoint_path}")
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    return checkpoint, context


def _validate_endpoint_checkpoint_metadata(
    path: str | Path, *, expected_cell_id: int = 1, expected_rpt_cycle: int = 200
) -> dict[str, Any]:
    """Check one cell/RPT 0.1C full-charge checkpoint envelope."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"no RPT{expected_rpt_cycle} full-charge checkpoint: {checkpoint_path}")
    payload = _load_json(checkpoint_path)
    identity = (payload.get("cell_id"), payload.get("rpt_cycle"))
    if (
        any(isinstance(value, bool) or not isinstance(value, int) for value in identity)
        or identity != (expected_cell_id, expected_rpt_cycle)
    ):
        raise ValueError(
            f"checkpoint must identify cell {expected_cell_id} / RPT{expected_rpt_cycle}"
        )
    batch = payload.get("batch")
    if not isinstance(batch, Mapping):
        raise ValueError("checkpoint must contain its completed RPT batch metadata")
    batch_identity = (batch.get("cell_id"), batch.get("rpt_cycle"))
    if (
        any(isinstance(value, bool) or not isinstance(value, int) for value in batch_identity)
        or batch_identity != (expected_cell_id, expected_rpt_cycle)
    ):
        raise ValueError(
            f"checkpoint batch must identify cell {expected_cell_id} / RPT{expected_rpt_cycle}"
        )
    if batch.get("kind") != "full_charge" or not math.isclose(
        float(batch.get("mode_c_rate", float("nan"))), 0.1, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("checkpoint batch must be the RPT200 0.1C full-charge batch")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("checkpoint must retain native source provenance")
    expected_event = f"rpt{expected_rpt_cycle}_full_charge_after_soc_pulses"
    if provenance.get("completed_event") != expected_event:
        raise ValueError(
            f"checkpoint completed event is not the registered cell/RPT endpoint: {expected_event}"
        )
    if provenance.get("source_matched") is not False:
        raise ValueError("checkpoint source_matched status must remain false")
    if provenance.get("full_rpt_protocol_complete") is not False:
        raise ValueError("single full-charge batch must not claim a complete RPT")
    seven_d = payload.get("seven_d_log10_values")
    if not isinstance(seven_d, list) or len(seven_d) != 7:
        raise ValueError("checkpoint must retain all seven fixed interval 7D values")
    try:
        seven_d = tuple(float(value) for value in seven_d)
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint 7D values must be finite log10 coordinates") from exc
    if not all(math.isfinite(value) for value in seven_d):
        raise ValueError("checkpoint 7D values must be finite log10 coordinates")
    return {
        "path": str(checkpoint_path),
        "cell_id": payload["cell_id"],
        "rpt_cycle": payload["rpt_cycle"],
        "completed_event": provenance["completed_event"],
        "source_matched": provenance["source_matched"],
        "full_rpt_protocol_complete": provenance["full_rpt_protocol_complete"],
        "reference_id": provenance.get("reference_id"),
        "seven_d_log10_values": seven_d,
    }


def _validate_endpoint_checkpoint_context(
    context: Any, checkpoint_metadata: Mapping[str, Any]
) -> None:
    """Match the loaded native context to its cell/RPT metadata and fixed 7D."""
    expected_identity = (
        checkpoint_metadata["cell_id"], checkpoint_metadata["rpt_cycle"]
    )
    if (context.cell_id, context.rpt_cycle) != expected_identity:
        raise ValueError(
            f"native checkpoint context must identify cell {expected_identity[0]} / RPT{expected_identity[1]}"
        )
    if context.source_phase != checkpoint_metadata["completed_event"]:
        raise ValueError("native checkpoint context has the wrong full-charge endpoint phase")
    if context.soc_zero_anchor_discharge_capacity_ah is not None:
        raise ValueError("pre-discharge RPT200 checkpoint must not have an SOC zero anchor")
    if tuple(context.seven_d_log10_values) != tuple(
        checkpoint_metadata["seven_d_log10_values"]
    ):
        raise ValueError("native checkpoint context differs from checkpoint-recorded 7D")


def _run_continuation_stage(
    config: Mapping[str, Any],
    hidden: Mapping[str, Any],
    *,
    candidate_spec: Mapping[str, Any],
    endpoint_candidate_spec: Mapping[str, Any],
    checkpoint_path: Path,
    data_dir: Path,
    action: tuple[float, float, float, float],
) -> dict[str, Any]:
    from degradation.joule_mj1_endpoint_initial_state import run_endpoint_rpt_and_prepare
    from calibration.joule_mj1_endpoint_sbi import (
        EndpointRPTCondition,
        build_endpoint_state_mapping_request,
    )
    from degradation.joule_mj1_7d_fixed_parameters import (
        build_endpoint_fixed_parameter_candidate,
    )
    from degradation.joule_mj1_mscc import validate_mscc_action
    from degradation.joule_mj1_wetted_domain_forward import JouleMj1WettedDomainForward

    expected_cell_id = int(candidate_spec["cell_id"])
    expected_rpt_cycle = int(candidate_spec["end_rpt_cycle"])
    if (
        int(endpoint_candidate_spec["cell_id"]),
        int(endpoint_candidate_spec["rpt_cycle"]),
    ) != (expected_cell_id, expected_rpt_cycle):
        raise ValueError("endpoint candidate cell/RPT differs from the interval candidate")
    checkpoint, context = _load_endpoint_checkpoint(checkpoint_path)
    checkpoint_metadata = _validate_endpoint_checkpoint_metadata(
        checkpoint_path,
        expected_cell_id=expected_cell_id,
        expected_rpt_cycle=expected_rpt_cycle,
    )
    _validate_endpoint_checkpoint_context(context, checkpoint_metadata)
    if (
        endpoint_candidate_spec.get("cell_id"),
        endpoint_candidate_spec.get("rpt_cycle"),
        endpoint_candidate_spec.get("draw_index"),
    ) != (context.cell_id, context.rpt_cycle, 0):
        raise ValueError("endpoint candidate draw must pair with this native cell/RPT checkpoint")
    seven_d = tuple(float(value) for value in candidate_spec["theta_log10"])
    seven_d_role = str(candidate_spec["candidate_role"])
    if seven_d != checkpoint_metadata["seven_d_log10_values"]:
        raise ValueError("interval 7D candidate differs from the source checkpoint's fixed 7D")
    if tuple(context.seven_d_log10_values) != seven_d:
        raise ValueError("native checkpoint context differs from the configured fixed interval 7D")
    interval_candidate = _interval_candidate(
        config, hidden, seven_d, seven_d_role=seven_d_role
    )
    prior_names, prior_config = _prior_names_and_config()
    observation = _observed_qv(
        data_dir, cell_id=context.cell_id, rpt_cycle=context.rpt_cycle
    )
    condition = EndpointRPTCondition(observation_qv=observation, native_context=context)
    coordinates = tuple(
        float(value) for value in endpoint_candidate_spec["sampling_coordinates_11d"]
    )
    request = build_endpoint_state_mapping_request(
        condition, coordinates, prior_config=prior_config
    )
    if request.sampling_parameter_names != prior_names:
        raise ValueError("endpoint candidate axes differ from the registered 11D prior order")
    endpoint_candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=interval_candidate.parameter_values,
        sampling_parameter_names=request.sampling_parameter_names,
        physical_parameters_by_name=request.physical_parameters_by_name,
        seven_d_log10_values=seven_d,
        seven_d_role=seven_d_role,
        sei_reference_thickness_m=float(
            interval_candidate.parameter_values["Initial SEI thickness [m]"]
        ),
    )
    solver_config = hidden["solver_config"]
    with corrected_spatial_averages():
        target_forward = JouleMj1WettedDomainForward(
            full_parameter_values=endpoint_candidate.parameter_values,
            log10_7d_parameters=seven_d,
            solver=hidden["solver_factory"](),
            handoff=checkpoint.pending_handoff,
            amount_tolerance_mol=float(hidden["domain"]["amount_tolerance_mol"]),
            volume_tolerance_m3=float(hidden["domain"]["volume_tolerance_m3"]),
            max_step_duration=solver_config["max_step_duration"],
            var_pts=solver_config["var_pts"],
            positive_current_candidate=True,
            material_volume_porosity_candidate=True,
            negative_jtot_atol_a_m2=1e-10,
            negative_jtot_atol_allow_cv=True,
        )
    rpt_kwargs = {
        "boundary": checkpoint.boundary,
        "handoff": checkpoint.pending_handoff,
        "mechanical_lam_increment_mol": checkpoint.mechanical_lam_increment_mol,
        "full_parameter_values": endpoint_candidate.parameter_values,
        "log10_7d_parameters": seven_d,
        "solver_factory": hidden["solver_factory"],
        "max_step_duration": solver_config["max_step_duration"],
        "var_pts": solver_config["var_pts"],
        "amount_tolerance_mol": float(hidden["domain"]["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(hidden["domain"]["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(
            hidden["domain"]["ec_partial_molar_volume_m3_mol"]
        ),
        "positive_current_candidate": True,
        "material_volume_porosity_candidate": True,
        "negative_jtot_atol_a_m2": 1e-10,
        "method_contract": hidden["method_contract"],
        "observed": None,
    }
    engine_kwargs = {
        "candidate": endpoint_candidate,
        "solver_factory": hidden["solver_factory"],
        "var_pts": solver_config["var_pts"],
        "amount_tolerance_mol": float(hidden["domain"]["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(hidden["domain"]["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(
            hidden["domain"]["ec_partial_molar_volume_m3_mol"]
        ),
        "max_step_duration": solver_config["max_step_duration"],
        "seven_d_source": {
            "role": seven_d_role,
            "source": candidate_spec.get(
                "candidate_source",
                candidate_spec.get("proposal", "explicit candidate-spec seven_d_log10"),
            ),
        },
    }
    workflow = run_endpoint_rpt_and_prepare(
        request,
        forward=target_forward,
        accessible_fraction=float(checkpoint.boundary.accessible_fraction),
        reference=hidden["reference"],
        rpt_run_kwargs=rpt_kwargs,
        engine_kwargs=engine_kwargs,
    )
    corrected = workflow["corrected"]
    result: dict[str, Any] = {
        "status": workflow["status"],
        "candidate": {
            "cell_id": candidate_spec["cell_id"],
            "start_rpt_cycle": candidate_spec["start_rpt_cycle"],
            "end_rpt_cycle": candidate_spec["end_rpt_cycle"],
            "seven_d_role": candidate_spec["candidate_role"],
            "seven_d_log10": list(seven_d),
            "endpoint_draw_index": int(endpoint_candidate_spec["draw_index"]),
            "endpoint_candidate_input": dict(endpoint_candidate_spec),
            "eleven_d_sampling_coordinates": list(coordinates),
            "eleven_d_physical_values": dict(request.physical_parameters_by_name),
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "rpt_cycle": context.rpt_cycle,
            "source_phase": context.source_phase,
            "model_time_s": context.model_time_s,
            "provenance": {
                "source_matched": checkpoint_metadata["source_matched"],
                "full_rpt_protocol_complete": checkpoint_metadata[
                    "full_rpt_protocol_complete"
                ],
                "reference_id": checkpoint_metadata["reference_id"],
            },
        },
        "corrected": {
            "state_kind": corrected.state_kind,
            "delta_particle_lithium_mol": corrected.delta_particle_lithium_mol,
            "inventories_before": dict(corrected.inventories_before),
            "inventories_after": dict(corrected.inventories_after),
            "provenance": dict(corrected.provenance),
        },
        "corrected_handoff_delta": workflow.get("corrected_handoff_delta"),
        "qv_diagnostic": workflow.get("qv_diagnostic"),
    }
    if workflow["status"] != "completed":
        rpt_result = workflow.get("rpt")
        result["rpt_result"] = rpt_result
        result["rpt_status"] = (
            rpt_result.get("status") if isinstance(rpt_result, Mapping) else None
        )
        result["failure_message"] = workflow.get("failure_message")
        result["failure_traceback"] = workflow.get("failure_traceback")
        if isinstance(rpt_result, Mapping):
            result["failure_message"] = result["failure_message"] or rpt_result.get(
                "failure_message"
            )
            result["failure_traceback"] = result["failure_traceback"] or rpt_result.get(
                "failure_traceback"
            )
            batches = rpt_result.get("batches", [])
            if not isinstance(batches, (list, tuple)):
                batches = []
            for batch in reversed(batches):
                if not isinstance(batch, Mapping):
                    continue
                forward = batch.get("forward")
                for record in (batch, forward if isinstance(forward, Mapping) else {}):
                    result["failure_message"] = result["failure_message"] or record.get(
                        "failure_message"
                    )
                    result["failure_traceback"] = (
                        result["failure_traceback"]
                        or record.get("failure_traceback")
                        or record.get("traceback")
                    )
                if result["failure_message"] and result["failure_traceback"]:
                    break
        reason = "RPT200 tail did not complete"
        result["preparation"] = {"status": "not_attempted", "reason": reason}
        result["mscc_cycle"] = {"status": "not_attempted", "reason": reason}
        if result.get("qv_diagnostic") is None:
            result["qv_diagnostic_status"] = "not_attempted"
        return result
    engine = workflow["engine"]
    prepared = engine.prepare_from_rpt_endpoint()
    result["preparation"] = prepared.as_record()
    if prepared.status != "completed":
        result["status"] = "preparation_failed"
        return result
    cycle = engine.run_cycle(validate_mscc_action(action))
    result["status"] = cycle.status
    result["mscc_cycle"] = cycle.as_record()
    result["model_time_s"] = engine._model_time_s
    result["anchor_discharge_capacity_ah"] = workflow["anchor"]
    return result


def _plot(result: Mapping[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    qv = result.get("qv_diagnostic") or {}
    if qv.get("status") == "completed":
        fig, ax = plt.subplots(figsize=(6, 4))
        model = np.asarray(qv.get("model_encoded_qv", []), dtype=float)
        observed = np.asarray(qv.get("observed_encoded_qv", []), dtype=float)
        if model.shape == (100, 2) and observed.shape == (100, 2):
            ax.plot(observed[:, 0] * 3.5, observed[:, 1] * 1.7 + 2.5, label="observed")
            ax.plot(model[:, 0] * 3.5, model[:, 1] * 1.7 + 2.5, label="corrected model")
            ax.set_xlabel("discharge capacity [Ah]")
            ax.set_ylabel("terminal voltage [V]")
            ax.legend(fontsize=8)
        ax.set_title("RPT200 0.1C Q–V diagnostic (not acceptance)")
        fig.tight_layout()
        fig.savefig(plot_dir / "rpt200_qv_diagnostic.png", dpi=150)
        plt.close(fig)
    cycle_records = []
    for path in sorted(output_dir.glob("m_cycle_*.json")):
        try:
            record = _load_json(path)
            steps = record["forward"]["step_results"]
            capacity = abs(sum(
                float(step["discharge_capacity_change_ah"])
                for step in steps if step.get("direction") == "discharge"
            ))
            charge_time = sum(
                float(step["end_time_s"]) - float(step["start_time_s"])
                for step in steps if step.get("direction") == "charge"
            )
            cycle_records.append((int(record["cycle_number"]), capacity, charge_time))
        except Exception:
            continue
    if cycle_records:
        cycles = [row[0] for row in cycle_records]
        capacity = [row[1] for row in cycle_records]
        charge_time = [row[2] for row in cycle_records]
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(cycles, capacity, color="tab:blue")
        ax1.set_xlabel("cycle")
        ax1.set_ylabel("discharge capacity [Ah]", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(cycles, np.asarray(charge_time) / 3600.0, color="tab:orange")
        ax2.set_ylabel("charge time [h]", color="tab:orange")
        ax1.set_title("100→200 M-cycle capacity and charge time")
        fig.tight_layout()
        fig.savefig(plot_dir / "interval_cycle_capacity_time.png", dpi=150)
        plt.close(fig)
    cycle = result.get("mscc_cycle")
    if cycle:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        offset = 0.0
        for trace in cycle.get("trajectory", []):
            step = trace.get("step_result") or {}
            t = step.get("time_s")
            v = step.get("terminal_voltage_v")
            i = step.get("current_a")
            if t is None:
                continue
            t = np.asarray(t, dtype=float) + offset
            offset = float(t[-1]) if t.size else offset
            if v is not None:
                axes[0].plot(t, v, label=trace.get("phase"))
            if i is not None:
                axes[1].plot(t, i, label=trace.get("phase"))
        axes[0].set_ylabel("terminal voltage [V]")
        axes[1].set_ylabel("current [A]")
        axes[1].set_xlabel("model time [s]")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plot_dir / "mscc_cycle_voltage_current.png", dpi=150)
        plt.close(fig)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    if not args.dry_run and output_dir.exists():
        parser.error(f"refusing to overwrite existing validation output: {output_dir}")
    data_dir = args.data_root.expanduser().resolve()
    results_dir = args.results_root.expanduser().resolve()
    config = _load_json(args.config)
    spec = _load_json(args.candidate_spec)
    if args.stage in ("all", "continuation") and args.endpoint_candidate is None:
        parser.error("--endpoint-candidate is required for endpoint continuation")
    if args.stage == "interval" and args.endpoint_candidate is not None:
        parser.error("--endpoint-candidate is only valid for endpoint continuation")
    if args.stage == "continuation" and args.checkpoint is None:
        parser.error("--checkpoint is required for continuation from an existing checkpoint")
    if args.stage in ("all", "interval") and args.checkpoint is not None:
        parser.error("--checkpoint is only valid with --stage continuation")
    endpoint_candidate = None
    if args.endpoint_candidate is not None:
        _, prior_config = _prior_names_and_config()
        endpoint_candidate = _load_endpoint_candidate(
            args.endpoint_candidate, prior_config=prior_config
        )
        if (
            int(spec["cell_id"]), int(spec["end_rpt_cycle"])
        ) != (endpoint_candidate["cell_id"], endpoint_candidate["rpt_cycle"]):
            parser.error("endpoint candidate cell/RPT differs from the 7D interval candidate")
    checkpoint_metadata = None
    if args.stage == "continuation":
        checkpoint_metadata = _validate_endpoint_checkpoint_metadata(
            args.checkpoint,
            expected_cell_id=int(endpoint_candidate["cell_id"]),
            expected_rpt_cycle=int(endpoint_candidate["rpt_cycle"]),
        )
    action = MSCC_ACTION
    owns_output = False

    effective_config = dict(config)
    effective_pilot = dict(effective_config["interval_pilot"])
    effective_pilot.update({
        "candidate_id": int(spec["candidate_id"]),
        "cell_id": int(spec["cell_id"]),
        "start_rpt_cycle": int(spec["start_rpt_cycle"]),
        "end_rpt_cycle": int(spec["end_rpt_cycle"]),
        "seven_d_log10": list(spec["theta_log10"]),
        "candidate_role": spec["candidate_role"],
        "protocol_history": spec["protocol_history"],
        "protocol_code": spec["protocol_code"],
    })
    effective_config["interval_pilot"] = effective_pilot
    hidden = _hidden_inputs(effective_config, data_dir=data_dir, results_dir=results_dir)
    if args.dry_run:
        native_context = None
        if args.stage == "continuation":
            _, context = _load_endpoint_checkpoint(args.checkpoint.expanduser().resolve())
            _validate_endpoint_checkpoint_context(context, checkpoint_metadata)
            native_context = {
                "cell_id": context.cell_id,
                "rpt_cycle": context.rpt_cycle,
                "source_phase": context.source_phase,
                "model_time_s": context.model_time_s,
                "seven_d_log10_values": list(context.seven_d_log10_values),
            }
        print(json.dumps({
            "status": "dry_run",
            "output_dir": str(output_dir),
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "checkpoint_provenance": checkpoint_metadata,
            "native_context": native_context,
            "endpoint_candidate": endpoint_candidate,
            "interval_candidate": spec,
            "mscc_action": list(action),
            "rpt200_reference_id": hidden["reference"]["reference_id"],
            "query_provenance": (
                endpoint_candidate.get("query_provenance")
                if endpoint_candidate is not None else None
            ),
        }, indent=2, default=str))
        return 0
    result: dict[str, Any] = {"status": "running", "dry_run": False}
    try:
        if args.stage in ("all", "interval"):
            interval_dir = output_dir / "interval"
            code = run_interval_stage(
                effective_config, candidate_spec=spec, output_dir=interval_dir,
                data_dir=data_dir, results_dir=results_dir,
            )
            owns_output = True
            result["interval_return_code"] = code
            result["interval_dir"] = str(interval_dir)
            if code != 0:
                result["status"] = "interval_failed"
                _publish(output_dir / "summary.json", result)
                return code
            if args.stage == "all":
                continuation_dir = interval_dir
                checkpoint_path = interval_dir / "endpoint_full_charge/endpoint_checkpoint.json"
            else:
                result["status"] = "completed"
                _publish(output_dir / "summary.json", result)
                return 0
        else:
            checkpoint_path = args.checkpoint.expanduser().resolve()
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                output_dir.mkdir(exist_ok=False)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"refusing to overwrite existing validation output: {output_dir}"
                ) from exc
            owns_output = True
            continuation_dir = output_dir

        continuation = _run_continuation_stage(
            effective_config, hidden, candidate_spec=spec,
            endpoint_candidate_spec=endpoint_candidate,
            checkpoint_path=checkpoint_path,
            data_dir=data_dir,
            action=action,
        )
        result["continuation"] = continuation
        result["status"] = continuation["status"]
        _publish(continuation_dir / "validation_summary.json", result)
        if continuation.get("status") == "completed":
            try:
                _plot(continuation, continuation_dir)
            except Exception as exc:
                result["plot_error"] = f"{type(exc).__name__}: {exc}"
                _publish(continuation_dir / "validation_summary.json", result)
        return 0 if result["status"] == "completed" else 1
    except Exception as exc:
        result["status"] = "execution_error"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if owns_output:
            summary_dir = locals().get("continuation_dir", output_dir)
            _publish(summary_dir / "validation_summary.json", result)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json",
    )
    parser.add_argument(
        "--candidate-spec", type=Path,
        default=PROJECT_ROOT / "configs/joule_mj1_endpoint_interval_candidate.json",
    )
    parser.add_argument(
        "--endpoint-candidate", type=Path,
        help="explicit positive-cell/RPT200 endpoint posterior draw JSON (draw_index=0)",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        help="existing endpoint_checkpoint.json; required for --stage continuation",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--results-root", type=Path, default=results_root())
    parser.add_argument("--stage", choices=("all", "interval", "continuation"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
