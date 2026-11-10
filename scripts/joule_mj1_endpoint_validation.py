"""Run one real checkpoint -> RPT200 tail -> MSCC validation chain.

Stage 1 runs the registered cell-1 100->200 interval with the explicit
100->200 interval posterior-mean 7D vector and saves the RPT200 0.1C
full-charge native checkpoint. Stage 2 loads that checkpoint, applies the
explicit endpoint 11D correction, runs the RPT200 tail, prepares 10% SOC, and
runs one MSCC cycle. This is a code-path and interface validation, not a new
endpoint posterior or parameter-truth result.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from project_paths import PROJECT_ROOT, data_root, results_root


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _publish(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(pending, path)


def _interval_entry(index: Mapping[str, Any], cell: int, start: int, end: int) -> dict[str, Any]:
    for entry in index.get("intervals", []):
        if (
            entry.get("cell_id") == cell
            and entry.get("start_rpt_cycle") == start
            and entry.get("end_rpt_cycle") == end
        ):
            return entry
    raise ValueError(f"interval index has no entry for cell {cell} / RPT{start}->{end}")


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


def _interval_candidate(config: Mapping[str, Any], hidden: Mapping[str, Any], seven_d):
    from degradation.joule_mj1_7d_fixed_parameters import (
        build_joule_mj1_7d_fixed_parameter_candidate,
    )

    return build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=hidden["draw"],
        mechanistic_state=hidden["state"],
        reservoir_state=hidden["reservoir"],
        seven_d_log10_values=seven_d,
        seven_d_role="interval_posterior_mean",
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


def _observed_qv(data_dir: Path) -> np.ndarray:
    path = data_dir / "LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy"
    values = np.load(path, allow_pickle=False)
    if values.shape != (100, 2) or values.dtype != np.float32:
        raise ValueError("RPT200 observation must be encoded float32 (100, 2)")
    return values


def _load_endpoint_checkpoint(output_dir: Path):
    from degradation.joule_mj1_endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )

    checkpoint_path = output_dir / "endpoint_full_charge/endpoint_checkpoint.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"stage 1 produced no full-charge checkpoint: {checkpoint_path}")
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    return checkpoint, context


def _run_continuation_stage(
    config: Mapping[str, Any],
    hidden: Mapping[str, Any],
    *,
    candidate_spec: Mapping[str, Any],
    output_dir: Path,
    data_dir: Path,
    results_dir: Path,
    interval_index_path: Path,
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

    checkpoint, context = _load_endpoint_checkpoint(output_dir)
    if context.soc_zero_anchor_discharge_capacity_ah is None:
        # The anchor is established by the stage-2 0.1C complete discharge.
        pass
    seven_d = tuple(float(value) for value in candidate_spec["theta_log10"])
    interval_candidate = _interval_candidate(config, hidden, seven_d)
    prior_names, prior_config = _prior_names_and_config()
    observation = _observed_qv(data_dir)
    condition = EndpointRPTCondition(observation_qv=observation, native_context=context)
    interval_entry = _interval_entry(
        _load_json(interval_index_path),
        int(candidate_spec["cell_id"]),
        int(candidate_spec["start_rpt_cycle"]),
        int(candidate_spec["end_rpt_cycle"]),
    )
    coordinates = tuple(float(value) for value in interval_entry["initial_11d"]["sampling_coordinates"])
    request = build_endpoint_state_mapping_request(
        condition, coordinates, prior_config=prior_config
    )
    endpoint_candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=interval_candidate.parameter_values,
        sampling_parameter_names=request.sampling_parameter_names,
        physical_parameters_by_name=request.physical_parameters_by_name,
        seven_d_log10_values=seven_d,
        seven_d_role="interval_posterior_mean",
        sei_reference_thickness_m=float(
            interval_candidate.parameter_values["Initial SEI thickness [m]"]
        ),
    )
    solver_config = hidden["solver_config"]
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
            "role": "interval_posterior_mean",
            "source": "configs/joule_mj1_mscc_cell1_rpt200.json source.degradation.theta_log10",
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
            "eleven_d_sampling_coordinates": list(coordinates),
            "eleven_d_physical_values": dict(request.physical_parameters_by_name),
        },
        "checkpoint": {
            "path": str(output_dir / "endpoint_full_charge/endpoint_checkpoint.json"),
            "rpt_cycle": context.rpt_cycle,
            "source_phase": context.source_phase,
            "model_time_s": context.model_time_s,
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
        result["failure_message"] = workflow.get("failure_message")
        result["rpt_status"] = workflow.get("rpt", {}).get("status")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_7d_simulation.json")
    parser.add_argument("--candidate-spec", type=Path, default=PROJECT_ROOT / "configs/joule_mj1_endpoint_interval_candidate.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=data_root())
    parser.add_argument("--results-root", type=Path, default=results_root())
    parser.add_argument("--action", default="1.5,1,0.75,0.5")
    parser.add_argument(
        "--interval-index",
        type=Path,
        default=PROJECT_ROOT
        / "results/7D/interval_campaign/formal_seed7_8_per_interval_corrected/interval_index.json",
    )
    parser.add_argument("--stage", choices=("all", "interval", "continuation"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    data_dir = args.data_root.expanduser().resolve()
    results_dir = args.results_root.expanduser().resolve()
    config = _load_json(args.config)
    spec = _load_json(args.candidate_spec)
    action = tuple(float(value) for value in args.action.split(","))
    if len(action) != 4:
        raise ValueError("--action must contain four C-rates")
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
        print(json.dumps({
            "status": "dry_run",
            "output_dir": str(output_dir),
            "candidate": spec,
            "initial_11d_physical_values": list(hidden["draw"].physical_values),
            "reference_id": hidden["reference"]["reference_id"],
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
            result["interval_return_code"] = code
            result["interval_dir"] = str(interval_dir)
            if code != 0:
                result["status"] = "interval_failed"
                _publish(output_dir / "summary.json", result)
                return code
            output_dir = interval_dir
        if args.stage in ("all", "continuation"):
            continuation = _run_continuation_stage(
                effective_config, hidden, candidate_spec=spec, output_dir=output_dir,
                data_dir=data_dir, results_dir=results_dir,
                interval_index_path=args.interval_index.expanduser().resolve(),
                action=action,
            )
            result["continuation"] = continuation
            result["status"] = continuation["status"]
            _publish(output_dir / "validation_summary.json", result)
            try:
                _plot(continuation, output_dir)
            except Exception as exc:
                result["plot_error"] = f"{type(exc).__name__}: {exc}"
                _publish(output_dir / "validation_summary.json", result)
        return 0 if result["status"] == "completed" else 1
    except Exception as exc:
        result["status"] = "execution_error"
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        _publish(output_dir / "validation_summary.json", result)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
