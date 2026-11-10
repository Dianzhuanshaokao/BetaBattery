"""Load the RPT100 11D state and the registered 7D prior mode for MSCC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from degradation.joule_mj1_7d_fixed_parameters import (
    CellRPT11DDraw,
    load_cell_rpt_11d_draw,
)
from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior


@dataclass(frozen=True)
class MSCCParameterDraws:
    """Selected RPT100 11D posterior mean and corrected interval posterior draw."""

    eleven_d_draw: CellRPT11DDraw
    log10_7d_values: tuple[float, ...]
    source: Mapping[str, Any]


def _relative_path(root: Path, value: str, label: str) -> Path:
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"{label} must be relative to its explicit root")
    return root / relative


def load_mscc_parameter_draws(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
    data_root: str | Path,
    results_root: str | Path,
) -> MSCCParameterDraws:
    """Read the configured RPT100 mean and the keyed corrected posterior draw 0."""
    project_root = Path(project_root).resolve()
    data_root = Path(data_root).resolve()
    results_root = Path(results_root).resolve()
    source = config["source"]
    initial = source["initial_state"]
    degradation = source["degradation"]
    cell_id = int(source["cell_id"])
    rpt_cycle = int(source["rpt_cycle"])

    if initial["statistic"] != "posterior_mean":
        raise ValueError("the MSCC initial state must use the registered 11D posterior mean")
    if (int(initial["cell_id"]) != cell_id
            or int(initial["rpt_cycle"]) != rpt_cycle
            or initial["source_member"] != source["source_member"]):
        raise ValueError("11D initial-state selector differs from the configured cell/RPT source")
    summary_path = _relative_path(results_root, initial["summary_path"], "11D summary path")
    records_path = _relative_path(data_root, initial["records_path"], "11D records path")
    eleven_d_draw = load_cell_rpt_11d_draw(
        project_root,
        cell_id,
        rpt_cycle,
        summary_path=summary_path,
        records_path=records_path,
    )
    if (eleven_d_draw.cell_id != cell_id
            or eleven_d_draw.rpt_cycle != rpt_cycle
            or eleven_d_draw.source_member != source["source_member"]):
        raise ValueError("loaded 11D mean does not match the configured source member")

    if degradation.get("parameter_source") == "interval_posterior_mean":
        if (int(degradation.get("start_rpt_cycle", -1)) != 100
                or int(degradation.get("end_rpt_cycle", -1)) != 200
                or int(degradation.get("applicable_rpt_cycle", -1)) != 200
                or rpt_cycle != 200
                or degradation.get("candidate_role") != "interval_posterior_mean"
                or degradation.get("parameter_coordinates") != "log10"):
            raise ValueError("the inherited 7D mean must be the cell 1 RPT100 to RPT200 posterior mean")
        parameter_order = tuple(degradation["parameter_order"])
        if parameter_order != PARAMETER_ORDER:
            raise ValueError("the configured 7D parameter order differs from the registered prior")
        theta = tuple(float(value) for value in degradation["theta_log10"])
        if len(theta) != 7 or not np.isfinite(theta).all():
            raise ValueError("the inherited 7D posterior mean must be seven finite log10 values")
        return MSCCParameterDraws(
            eleven_d_draw=eleven_d_draw,
            log10_7d_values=theta,
            source={
                "eleven_d": {
                    "summary_path": str(summary_path),
                    "records_path": str(records_path),
                    "statistic": "posterior_mean",
                    "coordinate_system": "registered_sampling_coordinates_mean_decoded_to_physical",
                    "cell_id": cell_id,
                    "rpt_cycle": rpt_cycle,
                    "source_member": eleven_d_draw.source_member,
                    "parameter_semantics": eleven_d_draw.parameter_semantics,
                },
                "seven_d": {
                    "parameter_source": "interval_posterior_mean",
                    "candidate_role": "interval_posterior_mean",
                    "cell_id": cell_id,
                    "start_rpt_cycle": 100,
                    "end_rpt_cycle": 200,
                    "applicable_rpt_cycle": 200,
                    "posterior_sample_count": int(degradation["posterior_sample_count"]),
                    "posterior_seed": int(degradation["posterior_seed"]),
                    "parameter_coordinates": "log10",
                    "parameter_order": list(parameter_order),
                    "theta_log10": list(theta),
                    "parameter_truth_available": False,
                    "hidden_state": "explicit_transfer_hypothesis_not_propagated_from_rpt100",
                },
            },
        )

    if (degradation.get("parameter_source") != "registered_triangular_prior_mode"
            or degradation.get("candidate_role") != "explicit_prior_draw"
            or degradation.get("preceding_rpt_available") is not False
            or int(degradation.get("applicable_rpt_cycle", -1)) != rpt_cycle
            or degradation.get("parameter_coordinates") != "log10"):
        raise ValueError(
            "RPT100 has no preceding RPT, so an interval posterior cannot supply the MSCC 7D parameters"
        )
    parameter_order = tuple(degradation["parameter_order"])
    if parameter_order != PARAMETER_ORDER:
        raise ValueError("the configured 7D parameter order differs from the registered prior")
    prior_path = _relative_path(
        project_root, degradation["prior_margins_path"], "7D prior margins path"
    )
    modes = tuple(float(spec.mode) for spec in load_li2025_7d_prior(prior_path))
    return MSCCParameterDraws(
        eleven_d_draw=eleven_d_draw,
        log10_7d_values=modes,
        source={
            "eleven_d": {
                "summary_path": str(summary_path),
                "records_path": str(records_path),
                "statistic": "posterior_mean",
                "coordinate_system": "registered_sampling_coordinates_mean_decoded_to_physical",
                "cell_id": cell_id,
                "rpt_cycle": rpt_cycle,
                "source_member": eleven_d_draw.source_member,
                "parameter_semantics": eleven_d_draw.parameter_semantics,
            },
            "seven_d": {
                "parameter_source": "registered_triangular_prior_mode",
                "prior_margins_path": str(prior_path),
                "candidate_role": "explicit_prior_draw",
                "applicable_rpt_cycle": rpt_cycle,
                "preceding_rpt_available": False,
                "reason": degradation["reason"],
                "parameter_coordinates": "log10",
                "parameter_order": list(parameter_order),
                "theta_log10": list(modes),
                "parameter_truth_available": False,
            },
        },
    )


def build_mscc_engine_factory(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
    data_root: str | Path,
    results_root: str | Path,
):
    """Assemble the configured candidate, boundary and solver factory for the MSCC engine."""
    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from degradation.joule_mj1_7d_fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
    from degradation.joule_mj1_wetted_domain_boundary import (
        AccessibleDomainBoundary,
        DryoutBoundary,
    )

    project_root = Path(project_root).resolve()
    results_root = Path(results_root).resolve()
    source = config["source"]
    draws = load_mscc_parameter_draws(
        config,
        project_root=project_root,
        data_root=data_root,
        results_root=results_root,
    )
    hypotheses = source["hidden_state_hypotheses"]
    mechanistic_path = project_root / hypotheses["mechanistic_state_and_reservoir_config"]
    boundary_path = project_root / hypotheses["boundary_and_tolerances_config"]
    base = json.loads(mechanistic_path.read_text(encoding="utf-8"))
    domain = json.loads(boundary_path.read_text(encoding="utf-8"))

    mechanistic = RPT100MechanisticInitialState(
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

    solver_config = base["solver"]
    solver_factory = lambda: pybamm.IDAKLUSolver(
        rtol=solver_config["rtol"], atol=solver_config["atol"]
    )
    negative_volume_function = PyBaMMFunctionHypothesis(
        graphite_volume_change_Ai2020,
        "PyBaMM OKane2022 Ai2020",
        "source_transfer_hypothesis",
        "Existing explicit source-transfer hypothesis for the MJ1 negative-electrode volume change.",
    )
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draws.eleven_d_draw,
        mechanistic_state=mechanistic,
        reservoir_state=reservoir,
        seven_d_log10_values=draws.log10_7d_values,
        seven_d_role=source["degradation"]["candidate_role"],
        plating_state_scale_mol_m3=base["plating_state_scale_mol_m3"],
        function_overrides={"Negative electrode volume change": negative_volume_function},
        transfer_audit_path=results_root / source["solver"]["transfer_audit_path"],
        source_audit_path=results_root / source["li2025_source_audit_path"],
    )
    solver = {
        "kind": "IDAKLUSolver",
        "rtol": solver_config["rtol"],
        "atol": solver_config["atol"],
        "max_step_duration": solver_config["max_step_duration"],
        "var_pts": solver_config["var_pts"],
    }
    input_record = {
        "source": draws.source,
        "eleven_d_physical_values": list(draws.eleven_d_draw.physical_values),
        "seven_d_log10_values": list(draws.log10_7d_values),
        "mechanistic_state_hypothesis": asdict(mechanistic),
        "reservoir_state_hypothesis": asdict(reservoir),
        "initial_boundary": asdict(boundary),
        "mechanical_lam_increment_mol": hypotheses["mechanical_lam_increment_mol"],
        "mechanical_lam_increment_status": hypotheses["mechanical_lam_increment_status"],
        "negative_volume_change_hypothesis": hypotheses["negative_volume_change_hypothesis"],
        "li2025_source_audit_path": str(results_root / source["li2025_source_audit_path"]),
        "transfer_audit_path": str(results_root / source["solver"]["transfer_audit_path"]),
        "plating_state_scale_mol_m3": base["plating_state_scale_mol_m3"],
        "amount_tolerance_mol": domain["amount_tolerance_mol"],
        "volume_tolerance_m3": domain["volume_tolerance_m3"],
        "ec_partial_molar_volume_m3_mol": domain["ec_partial_molar_volume_m3_mol"],
        "solver": solver,
        "fixed_parameter_candidate": {
            "seven_d_role": candidate.seven_d_role,
            "eleven_d_draw_index": candidate.draw_index,
            "seven_d_parameter_source": draws.source["seven_d"]["parameter_source"],
            "parameter_keys_complete_for_audited_dfn": candidate.parameter_keys_complete_for_audited_dfn,
            "warnings": list(candidate.warnings),
            "pybamm_version": candidate.pybamm_version,
        },
    }

    def engine_factory():
        from degradation.joule_mj1_mscc import JouleMj1MSCCEngine

        return JouleMj1MSCCEngine.from_candidate(
            candidate,
            boundary=boundary,
            mechanical_lam_increment_mol=hypotheses["mechanical_lam_increment_mol"],
            solver_factory=solver_factory,
            var_pts=solver_config["var_pts"],
            amount_tolerance_mol=domain["amount_tolerance_mol"],
            volume_tolerance_m3=domain["volume_tolerance_m3"],
            ec_partial_molar_volume_m3_mol=domain["ec_partial_molar_volume_m3_mol"],
            max_step_duration=solver_config["max_step_duration"],
            seven_d_source=draws.source["seven_d"],
        )

    return engine_factory, input_record
